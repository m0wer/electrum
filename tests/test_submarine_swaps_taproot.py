# Copyright (C) 2026 The Electrum developers
# Distributed under the MIT software license, see the accompanying
# file LICENCE or http://www.opensource.org/licenses/mit-license.php
"""Tests for the Boltz v2 taproot (MuSig2) swap spend wiring in
:mod:`electrum.submarine_swaps`.

Three things are pinned down here, each with a non-circular check:

* the BIP-342 tapscript sighash added to
  :meth:`Transaction.serialize_preimage` (validated against an
  independent reference derived from the already-BIP-341-validated
  key-path sighash),
* the unilateral script-path claim/refund spend (the Schnorr signature
  must verify against the leaf key, and the control block must prove the
  leaf is committed to by the funding output),
* the cooperative MuSig2 key-path spend (the aggregate signature must
  verify against the taptweaked funding output key).
"""

import asyncio
import hashlib
import threading
from types import SimpleNamespace

import electrum_ecc as ecc

from electrum import bitcoin
from electrum.bitcoin import construct_witness, script_to_p2wsh, taproot_output_script
from electrum.boltz_v2 import (
    MuSig2CoSigner,
    SwapTreeV2,
    aggregate_swap_key,
    build_funding_output,
    cooperative_spend_request,
    parse_cooperative_spend_response,
    serialize_swap_tree,
    taptweaked_keyagg_cache,
)
from electrum.crypto import sha256
from electrum.submarine_swaps import (
    MIN_FINAL_CLTV_DELTA_FOR_CLIENT,
    SwapData,
    SwapManager,
    _construct_swap_scriptcode,
    _cooperative_spend_dm_request,
)
from electrum.transaction import (
    PartialTransaction,
    PartialTxInput,
    PartialTxOutput,
    Sighash,
    Transaction,
    TxOutpoint,
    TxOutput,
)

from . import ElectrumTestCase


# BIP-340 test-vector secret keys (same as tests/test_boltz_v2.py).
BOLTZ_SECKEY = bytes.fromhex(
    "b7e151628aed2a6abf7158809cf4f3c762e7160f38b4da56a784d9045190cfef"
)
USER_SECKEY = bytes.fromhex(
    "c90fdaa22168c234c4c6628b80dc1cd129024e088a67cc74020bbea63b14e5c9"
)
RECV_SECKEY = bytes.fromhex(
    "2bd806c97f0e00af1a1fc3328fa763a9269723c8db8fac4f93af71db186d6e90"
)

PREIMAGE = b"\xaa" * 32
PREIMAGE_HASH = sha256(PREIMAGE)
LOCKTIME = 800_000
ONCHAIN_AMOUNT = 1_000_000
FEE = 500
DUMMY_TXID = "11" * 32

# Offset of the spend_type byte inside a single-input SIGHASH_DEFAULT
# taproot sighash message: epoch(1) + hash_type(1) + nVersion(4) +
# nLockTime(4) + sha_prevouts(32) + sha_amounts(32) + sha_scriptpubkeys(32)
# + sha_sequences(32) + sha_outputs(32).
SPEND_TYPE_OFFSET = 1 + 1 + 4 + 4 + 32 + 32 + 32 + 32 + 32


def _pubkey(seckey: bytes) -> bytes:
    return ecc.ECPrivkey(seckey).get_public_key_bytes(compressed=True)


def _tagged_hash(tag: bytes, msg: bytes) -> bytes:
    """Independent BIP-340 tagged hash (does not use electrum crypto)."""
    t = hashlib.sha256(tag).digest()
    return hashlib.sha256(t + t + msg).digest()


def _ser_script(script: bytes) -> bytes:
    """Compact-size-prefixed script (BIP-342 ser_script; scripts here < 253)."""
    assert len(script) < 253
    return bytes([len(script)]) + script


BOLTZ_PUBKEY = _pubkey(BOLTZ_SECKEY)
USER_PUBKEY = _pubkey(USER_SECKEY)


def _build_tree(is_reverse: bool) -> SwapTreeV2:
    # Mirrors SwapManager.get_swap_tree: for a reverse swap the client
    # (user) is on the claim leaf; for a submarine swap it is on the refund.
    claim_pubkey = USER_PUBKEY if is_reverse else BOLTZ_PUBKEY
    refund_pubkey = BOLTZ_PUBKEY if is_reverse else USER_PUBKEY
    return SwapTreeV2.build(
        is_reverse=is_reverse,
        preimage_hash=PREIMAGE_HASH,
        claim_pubkey=claim_pubkey,
        refund_pubkey=refund_pubkey,
        locktime=LOCKTIME,
    )


def _funding_txout(tree: SwapTreeV2) -> TxOutput:
    _internal, spk = build_funding_output(
        tree=tree, boltz_pubkey=BOLTZ_PUBKEY, user_pubkey=USER_PUBKEY
    )
    return TxOutput(scriptpubkey=spk, value=ONCHAIN_AMOUNT)


def _make_swap(is_reverse: bool) -> SwapData:
    tree = _build_tree(is_reverse)
    internal, _spk = build_funding_output(
        tree=tree, boltz_pubkey=BOLTZ_PUBKEY, user_pubkey=USER_PUBKEY
    )
    swap = SwapData(
        is_reverse=is_reverse,
        locktime=LOCKTIME,
        onchain_amount=ONCHAIN_AMOUNT,
        lightning_amount=ONCHAIN_AMOUNT,
        redeem_script=_spk,  # unused by the taproot spend path
        preimage=PREIMAGE if is_reverse else None,
        prepay_hash=None,
        privkey=USER_SECKEY,
        lockup_address=tree.funding_address(internal_xonly_pubkey=internal),
        claim_to_output=None,
        funding_txid=None,
        spending_txid=None,
        is_redeemed=False,
        swap_id="swap-abc-123",
        their_pubkey=BOLTZ_PUBKEY,
    )
    swap._payment_hash = PREIMAGE_HASH
    return swap


def _funded_txin(swap: SwapData) -> PartialTxInput:
    tree = SwapManager.get_swap_tree(swap)
    txin = PartialTxInput(prevout=TxOutpoint(txid=bytes.fromhex(DUMMY_TXID), out_idx=0))
    txin.witness_utxo = _funding_txout(tree)
    return txin


def _recv_address() -> str:
    return bitcoin.pubkey_to_address("p2wpkh", _pubkey(RECV_SECKEY).hex())


def _output_xonly(merkle_root: bytes) -> bytes:
    return taptweaked_keyagg_cache(
        boltz_pubkey=BOLTZ_PUBKEY,
        user_pubkey=USER_PUBKEY,
        merkle_root=merkle_root,
    ).aggregate_xonly_pubkey()


class TestTapscriptSighash(ElectrumTestCase):
    """The BIP-342 script-path sighash must equal the (validated) key-path
    sighash with the spend_type flipped, plus the tapscript extension."""

    def _script_path_and_key_path_sighash(self, is_reverse):
        swap = _make_swap(is_reverse)
        txin = _funded_txin(swap)
        txin, locktime = SwapManager.create_claim_txin(txin=txin, swap=swap)
        txout = PartialTxOutput.from_address_and_value(
            _recv_address(), ONCHAIN_AMOUNT - FEE
        )
        tx = PartialTransaction.from_io(
            [txin], [txout], locktime=locktime or 0, version=2, BIP69_sort=False
        )
        leaf_script = txin.tap_leaf_script
        self.assertIsNotNone(leaf_script)
        script_path = tx.serialize_preimage(0)
        # Recompute the key-path form of the very same tx/input.
        txin.tap_leaf_script = None
        key_path = tx.serialize_preimage(0)
        txin.tap_leaf_script = leaf_script
        return script_path, key_path, leaf_script

    def _assert_matches_reference(self, is_reverse):
        script_path, key_path, leaf_script = self._script_path_and_key_path_sighash(
            is_reverse
        )
        # Independent reference for the tapscript extension.
        tapleaf_hash = _tagged_hash(b"TapLeaf", bytes([0xC0]) + _ser_script(leaf_script))
        ext = tapleaf_hash + b"\x00" + b"\xff\xff\xff\xff"
        self.assertEqual(0x00, key_path[SPEND_TYPE_OFFSET])  # key-path spend_type
        after_spend_type = key_path[SPEND_TYPE_OFFSET + 1:]
        expected = (
            key_path[:SPEND_TYPE_OFFSET]
            + b"\x02"  # ext_flag * 2, annex absent
            + after_spend_type
            + ext
        )
        self.assertEqual(expected, script_path)
        self.assertNotEqual(key_path, script_path)
        self.assertTrue(script_path.endswith(ext))

    def test_submarine_refund_tapscript_sighash(self):
        self._assert_matches_reference(is_reverse=False)

    def test_reverse_claim_tapscript_sighash(self):
        self._assert_matches_reference(is_reverse=True)


class TestScriptPathSpend(ElectrumTestCase):
    """Unilateral fallback spend: Schnorr sig valid against the leaf key,
    and the control block proves the leaf is committed by the funding UTXO."""

    def _spend(self, is_reverse):
        swap = _make_swap(is_reverse)
        txin = _funded_txin(swap)
        txin, locktime = SwapManager.create_claim_txin(txin=txin, swap=swap)
        txout = PartialTxOutput.from_address_and_value(
            _recv_address(), ONCHAIN_AMOUNT - FEE
        )
        tx = PartialTransaction.from_io(
            [txin], [txout], locktime=locktime or 0, version=2, BIP69_sort=False
        )
        pre_hash = tx.serialize_preimage(0)
        msg32 = _tagged_hash(b"TapSighash", pre_hash)
        sig = ecc.ECPrivkey(USER_SECKEY).schnorr_sign(msg32)
        witness = txin.make_witness(sig)
        return swap, tx, txin, msg32, sig, witness

    def _assert_leaf_committed(self, swap, txin):
        # The funding output must be the taproot of the aggregate internal
        # key tweaked by the tree containing the leaf we are spending.
        tree = SwapManager.get_swap_tree(swap)
        internal = aggregate_swap_key(
            boltz_pubkey=BOLTZ_PUBKEY, user_pubkey=USER_PUBKEY
        ).aggregate_xonly_pubkey()
        leaf_script, control_block = SwapManager._taproot_spend_items(swap)
        self.assertEqual(txin.tap_leaf_script, leaf_script)
        # control block: (parity|leaf_version) || internal_pubkey || merkle_path
        self.assertEqual(internal, control_block[1:33])
        self.assertEqual(0xC0, control_block[0] & 0xFE)
        recomputed_spk = taproot_output_script(internal, script_tree=tree.tap_tree)
        self.assertEqual(txin.witness_utxo.scriptpubkey, recomputed_spk)

    def test_reverse_claim_spend(self):
        swap, tx, txin, msg32, sig, witness = self._spend(is_reverse=True)
        # Schnorr sig verifies against the user's (claim leaf) x-only key.
        pub = ecc.ECPubkey(b"\x02" + USER_PUBKEY[1:])
        self.assertTrue(pub.schnorr_verify(sig, msg32))
        self._assert_leaf_committed(swap, txin)
        leaf_script, control_block = SwapManager._taproot_spend_items(swap)
        # claim leaf witness: sig, preimage, leaf_script, control_block
        self.assertEqual(
            construct_witness([sig, PREIMAGE, leaf_script, control_block]), witness
        )

    def test_submarine_refund_spend(self):
        swap, tx, txin, msg32, sig, witness = self._spend(is_reverse=False)
        pub = ecc.ECPubkey(b"\x02" + USER_PUBKEY[1:])
        self.assertTrue(pub.schnorr_verify(sig, msg32))
        self._assert_leaf_committed(swap, txin)
        leaf_script, control_block = SwapManager._taproot_spend_items(swap)
        # refund leaf witness: sig, leaf_script, control_block (no preimage)
        self.assertEqual(
            construct_witness([sig, leaf_script, control_block]), witness
        )
        # refund is timelocked: nLockTime set and nSequence enables it
        self.assertEqual(LOCKTIME, tx.locktime)
        self.assertEqual(0xFFFFFFFF - 2, txin.nsequence)

    def test_wrong_key_does_not_verify(self):
        swap, tx, txin, msg32, sig, witness = self._spend(is_reverse=True)
        # The server (refund) key must not satisfy the user's claim leaf.
        pub = ecc.ECPubkey(b"\x02" + BOLTZ_PUBKEY[1:])
        self.assertFalse(pub.schnorr_verify(sig, msg32))


class TestCooperativeKeyPathSpend(ElectrumTestCase):
    """Cooperative MuSig2 key-path spend: the two-round exchange with the
    swap server yields a single signature valid against the output key."""

    def _fake_manager(self, swap):
        tree = SwapManager.get_swap_tree(swap)
        merkle_root = tree.merkle_root()
        funding_txout = _funding_txout(tree)
        server_calls = []

        async def send(path, body):
            # Server side of the MuSig2 exchange: recompute the sighash from
            # the client's (unsigned) tx and answer with nonce + partial sig.
            server_calls.append((path, body))
            user_nonce = bytes.fromhex(body["pubNonce"])
            ptx = PartialTransaction.from_tx(Transaction(body["transaction"]))
            ptx.inputs()[0].witness_utxo = funding_txout
            pre_hash = ptx.serialize_preimage(0, sighash=Sighash.DEFAULT)
            msg32 = _tagged_hash(b"TapSighash", pre_hash)
            server = MuSig2CoSigner.create(
                local_seckey=BOLTZ_SECKEY,
                boltz_pubkey=BOLTZ_PUBKEY,
                user_pubkey=USER_PUBKEY,
                merkle_root=merkle_root,
                msg32=msg32,
            )
            partial = server.partial_signature(counterparty_public_nonce=user_nonce)
            return {
                "pubNonce": server.public_nonce.hex(),
                "partialSignature": partial.hex(),
            }

        mgr = SimpleNamespace(
            get_swap_tree=SwapManager.get_swap_tree,
            _get_swap_pubkeys=SwapManager._get_swap_pubkeys,
            wallet=SimpleNamespace(get_receiving_address=_recv_address),
            get_fee_for_txbatcher=lambda: FEE,
            _send_cooperative_spend_request=send,
        )
        return mgr, merkle_root, server_calls

    async def _run(self, is_reverse):
        swap = _make_swap(is_reverse)
        txin = _funded_txin(swap)
        mgr, merkle_root, server_calls = self._fake_manager(swap)
        tx = await SwapManager._create_cooperative_spend_tx(mgr, swap, txin)
        return swap, tx, merkle_root, server_calls

    async def _assert_cooperative_spend_valid(self, is_reverse, expected_path):
        swap, tx, merkle_root, server_calls = await self._run(is_reverse)
        self.assertEqual(1, len(tx.inputs()))
        self.assertEqual(1, len(tx.outputs()))
        self.assertEqual(ONCHAIN_AMOUNT - FEE, tx.outputs()[0].value)
        self.assertEqual(_recv_address(), tx.outputs()[0].address)
        # exactly one server round-trip, to the right endpoint
        self.assertEqual(1, len(server_calls))
        self.assertEqual(expected_path, server_calls[0][0])
        # witness is a single 64-byte key-path signature
        witness = tx.inputs()[0].witness
        self.assertEqual(construct_witness([witness[2:66]]), witness)
        sig = witness[2:66]
        # verify against the actual taptweaked funding output key
        pre_hash = tx.serialize_preimage(0, sighash=Sighash.DEFAULT)
        msg32 = _tagged_hash(b"TapSighash", pre_hash)
        pub = ecc.ECPubkey(b"\x02" + _output_xonly(merkle_root))
        self.assertTrue(pub.schnorr_verify(sig, msg32))

    async def test_reverse_cooperative_claim(self):
        await self._assert_cooperative_spend_valid(
            is_reverse=True, expected_path="swap/reverse/swap-abc-123/claim"
        )

    async def test_submarine_cooperative_refund(self):
        await self._assert_cooperative_spend_valid(
            is_reverse=False, expected_path="swap/submarine/swap-abc-123/refund"
        )


class TestCooperativeSpendMessages(ElectrumTestCase):
    """Pure request/response helpers for the cooperative-spend REST API."""

    NONCE = b"\x02" * 66

    def test_reverse_request_requires_preimage(self):
        path, body = cooperative_spend_request(
            swap_id="s1",
            is_reverse=True,
            pub_nonce=self.NONCE,
            tx_hex="00",
            input_index=0,
            preimage=PREIMAGE,
        )
        self.assertEqual("swap/reverse/s1/claim", path)
        self.assertEqual(PREIMAGE.hex(), body["preimage"])
        self.assertEqual(self.NONCE.hex(), body["pubNonce"])
        self.assertEqual("00", body["transaction"])
        self.assertEqual(0, body["index"])

    def test_reverse_request_without_preimage_rejected(self):
        with self.assertRaises(ValueError):
            cooperative_spend_request(
                swap_id="s1",
                is_reverse=True,
                pub_nonce=self.NONCE,
                tx_hex="00",
                input_index=0,
                preimage=None,
            )

    def test_submarine_request_forbids_preimage(self):
        with self.assertRaises(ValueError):
            cooperative_spend_request(
                swap_id="s1",
                is_reverse=False,
                pub_nonce=self.NONCE,
                tx_hex="00",
                input_index=0,
                preimage=PREIMAGE,
            )

    def test_submarine_request_shape(self):
        path, body = cooperative_spend_request(
            swap_id="s2",
            is_reverse=False,
            pub_nonce=self.NONCE,
            tx_hex="ab",
            input_index=3,
        )
        self.assertEqual("swap/submarine/s2/refund", path)
        self.assertNotIn("preimage", body)
        self.assertEqual(3, body["index"])

    def test_request_rejects_bad_nonce_length(self):
        with self.assertRaises(ValueError):
            cooperative_spend_request(
                swap_id="s1",
                is_reverse=False,
                pub_nonce=b"\x00" * 32,
                tx_hex="00",
                input_index=0,
            )

    def test_request_rejects_empty_swap_id(self):
        with self.assertRaises(ValueError):
            cooperative_spend_request(
                swap_id="",
                is_reverse=False,
                pub_nonce=self.NONCE,
                tx_hex="00",
                input_index=0,
            )

    def test_parse_response_ok(self):
        nonce = ("02" * 66)
        partial = ("03" * 32)
        pub_nonce, partial_sig = parse_cooperative_spend_response(
            {"pubNonce": nonce, "partialSignature": partial}
        )
        self.assertEqual(bytes.fromhex(nonce), pub_nonce)
        self.assertEqual(bytes.fromhex(partial), partial_sig)

    def test_parse_response_missing_field(self):
        with self.assertRaises(ValueError):
            parse_cooperative_spend_response({"pubNonce": "02" * 66})

    def test_parse_response_bad_length(self):
        with self.assertRaises(ValueError):
            parse_cooperative_spend_response(
                {"pubNonce": "02" * 66, "partialSignature": "03" * 31}
            )


# ---------------------------------------------------------------------------
# Creation flow (client side): v2 responses must be verified before anything
# is persisted, and the v2 fields (swap_id, their_pubkey) must be persisted
# so the taproot spend path becomes reachable. v1 responses keep flowing
# through the untouched v1 path.
# ---------------------------------------------------------------------------

LOCAL_HEIGHT = LOCKTIME - 80
LIGHTNING_AMOUNT = ONCHAIN_AMOUNT


def _silent_logger():
    return SimpleNamespace(
        info=lambda *a, **k: None,
        debug=lambda *a, **k: None,
        error=lambda *a, **k: None,
        warning=lambda *a, **k: None,
    )


def _fake_lnaddr(payment_hash: bytes):
    return SimpleNamespace(
        paymenthash=payment_hash,
        get_amount_sat=lambda: LIGHTNING_AMOUNT,
        get_min_final_cltv_delta=lambda: MIN_FINAL_CLTV_DELTA_FOR_CLIENT,
    )


class TestSwapCreation(ElectrumTestCase):
    """request_normal_swap / request_reverse_swap against a fake server:
    real verification and persistence, fake network/lnworker plumbing."""

    def _creation_manager(self, server):
        is_initialized = asyncio.Event()
        is_initialized.set()
        mgr = SimpleNamespace(
            logger=_silent_logger(),
            is_initialized=is_initialized,
            network=SimpleNamespace(
                get_local_height=lambda: LOCAL_HEIGHT,
                blockchain=lambda: SimpleNamespace(is_tip_stale=lambda: False),
            ),
            swaps_lock=threading.Lock(),
            _swaps={},
            _swaps_by_funding_outpoint={},
            _swaps_by_lockup_address={},
            _prepayments={},
            lnworker=SimpleNamespace(
                add_payment_info_for_hold_invoice=lambda payment_hash, **kw: None,
                get_payment_info=lambda payment_hash, direction: SimpleNamespace(
                    payment_hash=payment_hash),
                get_bolt11_invoice=lambda **kw: (
                    _fake_lnaddr(kw['payment_info'].payment_hash),
                    "lnfake:" + kw['payment_info'].payment_hash.hex(),
                ),
                _check_bolt11_invoice=lambda inv: _fake_lnaddr(
                    bytes.fromhex(inv.split(':')[1])),
            ),
            add_lnwatcher_callback=lambda swap: None,
        )
        mgr._sanity_check_swap_costs = lambda **kw: SwapManager._sanity_check_swap_costs(mgr, **kw)
        mgr._add_or_reindex_swap = lambda swap, *, is_new: SwapManager._add_or_reindex_swap(
            mgr, swap, is_new=is_new)
        mgr.add_normal_swap = lambda **kw: SwapManager.add_normal_swap(mgr, **kw)
        mgr.add_reverse_swap = lambda **kw: SwapManager.add_reverse_swap(mgr, **kw)
        transport = SimpleNamespace(send_request_to_server=server)
        return mgr, transport

    @staticmethod
    def _v2_normal_server(tamper=None):
        async def server(method, request_data):
            assert method == 'createnormalswap'
            refund_pubkey = bytes.fromhex(request_data['refundPublicKey'])
            tree = SwapTreeV2.build(
                is_reverse=False,
                preimage_hash=PREIMAGE_HASH,
                claim_pubkey=BOLTZ_PUBKEY,
                refund_pubkey=refund_pubkey,
                locktime=LOCKTIME,
            )
            internal, _ = build_funding_output(
                tree=tree, boltz_pubkey=BOLTZ_PUBKEY, user_pubkey=refund_pubkey)
            response = {
                "id": "swap-v2-normal",
                "preimageHash": PREIMAGE_HASH.hex(),
                "claimPublicKey": BOLTZ_PUBKEY.hex(),
                "timeoutBlockHeight": LOCKTIME,
                "address": tree.funding_address(internal_xonly_pubkey=internal),
                "swapTree": serialize_swap_tree(tree),
                "expectedAmount": ONCHAIN_AMOUNT,
            }
            if tamper is not None:
                tamper(response)
            return response
        return server

    @staticmethod
    def _v2_reverse_server(tamper=None):
        async def server(method, request_data):
            assert method == 'createswap'
            payment_hash = bytes.fromhex(request_data['preimageHash'])
            claim_pubkey = bytes.fromhex(request_data['claimPublicKey'])
            tree = SwapTreeV2.build(
                is_reverse=True,
                preimage_hash=payment_hash,
                claim_pubkey=claim_pubkey,
                refund_pubkey=BOLTZ_PUBKEY,
                locktime=LOCKTIME,
            )
            internal, _ = build_funding_output(
                tree=tree, boltz_pubkey=BOLTZ_PUBKEY, user_pubkey=claim_pubkey)
            response = {
                "id": "swap-v2-reverse",
                "invoice": "lnfake:" + payment_hash.hex(),
                "refundPublicKey": BOLTZ_PUBKEY.hex(),
                "lockupAddress": tree.funding_address(internal_xonly_pubkey=internal),
                "swapTree": serialize_swap_tree(tree),
                "timeoutBlockHeight": LOCKTIME,
                "onchainAmount": ONCHAIN_AMOUNT,
            }
            if tamper is not None:
                tamper(response)
            return response
        return server

    async def _request_normal(self, mgr, transport):
        return await SwapManager.request_normal_swap(
            mgr,
            transport=transport,
            lightning_amount_sat=LIGHTNING_AMOUNT,
            expected_onchain_amount_sat=ONCHAIN_AMOUNT,
        )

    async def _request_reverse(self, mgr, transport):
        return await SwapManager.request_reverse_swap(
            mgr,
            transport=transport,
            lightning_amount_sat=LIGHTNING_AMOUNT,
            expected_onchain_amount_sat=ONCHAIN_AMOUNT,
            prepayment_sat=0,
        )

    def _assert_taproot_swap_persisted(self, mgr, swap):
        self.assertTrue(swap.is_taproot)
        self.assertIs(swap, mgr._swaps[swap.payment_hash.hex()])
        self.assertIs(swap, mgr._swaps_by_lockup_address[swap.lockup_address])
        # the lockup address is the taproot funding address, and redeem_script
        # stores the funding output scriptpubkey (unused by the taproot path)
        our_pubkey = ecc.ECPrivkey(swap.privkey).get_public_key_bytes(compressed=True)
        tree = SwapManager.get_swap_tree(swap)
        _internal, spk = build_funding_output(
            tree=tree, boltz_pubkey=BOLTZ_PUBKEY, user_pubkey=our_pubkey)
        self.assertEqual(spk, swap.redeem_script)
        self.assertEqual(spk, bitcoin.address_to_script(swap.lockup_address))

    async def test_normal_swap_v2_creation_persists_v2_fields(self):
        mgr, transport = self._creation_manager(self._v2_normal_server())
        swap, invoice = await self._request_normal(mgr, transport)
        self.assertEqual("swap-v2-normal", swap.swap_id)
        self.assertEqual(BOLTZ_PUBKEY, swap.their_pubkey)
        self.assertFalse(swap.is_reverse)
        self.assertEqual(PREIMAGE_HASH, swap.payment_hash)
        self._assert_taproot_swap_persisted(mgr, swap)

    async def test_normal_swap_v2_tampered_tree_refused_nothing_persisted(self):
        def tamper(response):
            leaf = response["swapTree"]["claimLeaf"]
            out = bytearray(bytes.fromhex(leaf["output"]))
            out[-1] ^= 0x01
            leaf["output"] = out.hex()
        mgr, transport = self._creation_manager(self._v2_normal_server(tamper))
        with self.assertRaisesRegex(ValueError, "swap tree mismatch"):
            await self._request_normal(mgr, transport)
        self.assertEqual({}, mgr._swaps)
        self.assertEqual({}, mgr._swaps_by_lockup_address)

    async def test_normal_swap_v2_tampered_address_refused_nothing_persisted(self):
        def tamper(response):
            # a valid taproot address, but not the one matching our tree
            other_tree = _build_tree(is_reverse=False)
            internal, _ = build_funding_output(
                tree=other_tree, boltz_pubkey=BOLTZ_PUBKEY, user_pubkey=USER_PUBKEY)
            response["address"] = other_tree.funding_address(internal_xonly_pubkey=internal)
        mgr, transport = self._creation_manager(self._v2_normal_server(tamper))
        with self.assertRaisesRegex(ValueError, "address mismatch"):
            await self._request_normal(mgr, transport)
        self.assertEqual({}, mgr._swaps)

    async def test_normal_swap_v1_response_unchanged(self):
        async def server(method, request_data):
            assert method == 'createnormalswap'
            refund_pubkey = bytes.fromhex(request_data['refundPublicKey'])
            redeem_script = _construct_swap_scriptcode(
                payment_hash=PREIMAGE_HASH,
                locktime=LOCKTIME,
                refund_pubkey=refund_pubkey,
                claim_pubkey=BOLTZ_PUBKEY,
            )
            return {
                "preimageHash": PREIMAGE_HASH.hex(),
                "expectedAmount": ONCHAIN_AMOUNT,
                "timeoutBlockHeight": LOCKTIME,
                "address": script_to_p2wsh(redeem_script),
                "redeemScript": redeem_script.hex(),
            }
        mgr, transport = self._creation_manager(server)
        swap, invoice = await self._request_normal(mgr, transport)
        self.assertFalse(swap.is_taproot)
        self.assertIsNone(swap.swap_id)
        self.assertIsNone(swap.their_pubkey)
        self.assertEqual(script_to_p2wsh(swap.redeem_script), swap.lockup_address)
        self.assertIs(swap, mgr._swaps[PREIMAGE_HASH.hex()])

    async def test_reverse_swap_v2_creation_persists_v2_fields(self):
        mgr, transport = self._creation_manager(self._v2_reverse_server())
        swap, invoice, fee_invoice = await self._request_reverse(mgr, transport)
        self.assertEqual("swap-v2-reverse", swap.swap_id)
        self.assertEqual(BOLTZ_PUBKEY, swap.their_pubkey)
        self.assertTrue(swap.is_reverse)
        self.assertIsNone(fee_invoice)
        self.assertEqual(sha256(swap.preimage), swap.payment_hash)
        self._assert_taproot_swap_persisted(mgr, swap)

    async def test_reverse_swap_v2_tampered_tree_refused_nothing_persisted(self):
        def tamper(response):
            leaf = response["swapTree"]["refundLeaf"]
            out = bytearray(bytes.fromhex(leaf["output"]))
            out[-1] ^= 0x01
            leaf["output"] = out.hex()
        mgr, transport = self._creation_manager(self._v2_reverse_server(tamper))
        with self.assertRaisesRegex(ValueError, "swap tree mismatch"):
            await self._request_reverse(mgr, transport)
        self.assertEqual({}, mgr._swaps)
        self.assertEqual({}, mgr._swaps_by_lockup_address)

    async def test_reverse_swap_v1_response_unchanged(self):
        async def server(method, request_data):
            assert method == 'createswap'
            payment_hash = bytes.fromhex(request_data['preimageHash'])
            claim_pubkey = bytes.fromhex(request_data['claimPublicKey'])
            redeem_script = _construct_swap_scriptcode(
                payment_hash=payment_hash,
                locktime=LOCKTIME,
                refund_pubkey=BOLTZ_PUBKEY,
                claim_pubkey=claim_pubkey,
            )
            return {
                "id": payment_hash.hex(),
                "invoice": "lnfake:" + payment_hash.hex(),
                "lockupAddress": script_to_p2wsh(redeem_script),
                "redeemScript": redeem_script.hex(),
                "timeoutBlockHeight": LOCKTIME,
                "onchainAmount": ONCHAIN_AMOUNT,
            }
        mgr, transport = self._creation_manager(server)
        swap, invoice, fee_invoice = await self._request_reverse(mgr, transport)
        self.assertFalse(swap.is_taproot)
        self.assertIsNone(swap.swap_id)
        self.assertIsNone(swap.their_pubkey)
        self.assertEqual(script_to_p2wsh(swap.redeem_script), swap.lockup_address)
        self.assertIs(swap, mgr._swaps[swap.payment_hash.hex()])


class TestCooperativeSpendOverNostr(ElectrumTestCase):
    """The cooperative-spend RPC must route over nostr DMs when no HTTP
    swap server is configured, mirroring how creation requests are routed."""

    NONCE = b"\x02" * 66

    def test_dm_request_maps_reverse_claim(self):
        path, body = cooperative_spend_request(
            swap_id="swap-abc-123", is_reverse=True, pub_nonce=self.NONCE,
            tx_hex="ab", input_index=0, preimage=PREIMAGE)
        method, request_data = _cooperative_spend_dm_request(path, body)
        self.assertEqual("claimswap", method)
        self.assertEqual("swap-abc-123", request_data["id"])
        self.assertEqual(self.NONCE.hex(), request_data["pubNonce"])
        self.assertEqual("ab", request_data["transaction"])
        self.assertEqual(0, request_data["index"])
        self.assertEqual(PREIMAGE.hex(), request_data["preimage"])
        self.assertNotIn("id", body)  # original body is not mutated

    def test_dm_request_maps_submarine_refund(self):
        path, body = cooperative_spend_request(
            swap_id="swap-abc-123", is_reverse=False, pub_nonce=self.NONCE,
            tx_hex="ab", input_index=1)
        method, request_data = _cooperative_spend_dm_request(path, body)
        self.assertEqual("refundswap", method)
        self.assertEqual("swap-abc-123", request_data["id"])
        self.assertEqual(1, request_data["index"])
        self.assertNotIn("preimage", request_data)

    def test_dm_request_rejects_unknown_paths(self):
        for bad in (
            "swap/reverse/s1/refund",
            "swap/submarine/s1/claim",
            "foo/bar",
            "swap/reverse/s1/claim/x",
        ):
            with self.assertRaises(ValueError):
                _cooperative_spend_dm_request(bad, {})

    async def test_routes_via_nostr_without_http_server(self):
        sent = []

        class FakeNostrTransport:
            def __init__(self):
                self.is_connected = asyncio.Event()
                self.is_connected.set()
                self.entered = False
                self.exited = False

            async def __aenter__(self):
                self.entered = True
                return self

            async def __aexit__(self, *args):
                self.exited = True

            async def send_request_to_server(self, method, request_data):
                sent.append((method, request_data))
                return {"pubNonce": "02" * 66, "partialSignature": "03" * 32}

        transport = FakeNostrTransport()
        mgr = SimpleNamespace(
            config=SimpleNamespace(SWAPSERVER_URL=None),
            create_transport=lambda: transport,
        )
        mgr._send_cooperative_spend_request_nostr = (
            lambda path, body: SwapManager._send_cooperative_spend_request_nostr(mgr, path, body))
        path, body = cooperative_spend_request(
            swap_id="swap-abc-123", is_reverse=False, pub_nonce=self.NONCE,
            tx_hex="ab", input_index=0)
        response = await SwapManager._send_cooperative_spend_request(mgr, path, body)
        self.assertTrue(transport.entered)
        self.assertTrue(transport.exited)
        self.assertEqual(1, len(sent))
        method, request_data = sent[0]
        self.assertEqual("refundswap", method)
        self.assertEqual("swap-abc-123", request_data["id"])
        self.assertEqual(self.NONCE.hex(), request_data["pubNonce"])
        self.assertEqual("ab", request_data["transaction"])
        # the response shape is directly usable by the MuSig2 session
        parse_cooperative_spend_response(response)

    async def test_prefers_http_when_configured(self):
        posted = []

        async def http(path, body):
            posted.append((path, body))
            return {"pubNonce": "02" * 66, "partialSignature": "03" * 32}

        mgr = SimpleNamespace(
            config=SimpleNamespace(SWAPSERVER_URL="https://swapserver.example"),
            _send_cooperative_spend_request_http=http,
            create_transport=lambda: self.fail("must not create a nostr transport"),
        )
        path, body = cooperative_spend_request(
            swap_id="s1", is_reverse=False, pub_nonce=self.NONCE,
            tx_hex="ab", input_index=0)
        await SwapManager._send_cooperative_spend_request(mgr, path, body)
        self.assertEqual([(path, body)], posted)
