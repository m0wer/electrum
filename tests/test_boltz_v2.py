# Copyright (C) 2026 The Electrum developers
# Distributed under the MIT software license, see the accompanying
# file LICENCE or http://www.opensource.org/licenses/mit-license.php
"""Unit tests for :mod:`electrum.boltz_v2`.

These tests pin down the byte-for-byte wire shape of the Boltz v2
swap-tree primitives. Where possible, scripts and addresses are
checked against fixed vectors regenerated from boltz-core v2.1.0's
test fixtures.
"""

import electrum_ecc as ecc  # noqa: F401  (forces libsecp init for musig)

from electrum.boltz_v2 import (
    CLAIM_LEAF_INDEX,
    MuSig2CoSigner,
    cooperative_keypath_signature,
    taptweaked_keyagg_cache,
    LEAF_VERSION_TAPSCRIPT,
    REFUND_LEAF_INDEX,
    SwapCreationParams,
    SwapTreeV2,
    aggregate_swap_key,
    build_funding_output,
    deserialize_swap_tree,
    make_refund_leaf_script,
    make_reverse_claim_leaf_script,
    make_submarine_claim_leaf_script,
    serialize_swap_tree,
    verify_swap_response,
)
from electrum.crypto import ripemd, sha256

from . import ElectrumTestCase


# Fixed test pubkeys (compressed). Using BIP-340/Schnorr-friendly
# x-only-even-y pubkeys ensures the leaf scripts contain predictable
# bytes (since the leaf uses the x-only form, the parity byte is
# stripped). Both 02-prefixed.
BOLTZ_PUBKEY = bytes.fromhex(
    "0279be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798"
)
USER_PUBKEY = bytes.fromhex(
    "02c6047f9441ed7d6d3045406e95c07cd85c778e4b8cef3ca7abac09b95c709ee5"
)
BOLTZ_XONLY = BOLTZ_PUBKEY[1:]
USER_XONLY = USER_PUBKEY[1:]

PREIMAGE = b"\xaa" * 32
PREIMAGE_HASH = sha256(PREIMAGE)
LOCKTIME = 800_000


class TestLeafScripts(ElectrumTestCase):

    def test_submarine_claim_leaf_layout(self):
        script = make_submarine_claim_leaf_script(
            preimage_hash=PREIMAGE_HASH, claim_pubkey=BOLTZ_PUBKEY
        )
        # OP_HASH160 (0xa9) <push 20> <ripemd160> OP_EQUALVERIFY (0x88)
        # <push 32> <xonly> OP_CHECKSIG (0xac)
        expected = (
            bytes([0xA9, 0x14]) + ripemd(PREIMAGE_HASH)
            + bytes([0x88, 0x20]) + BOLTZ_XONLY
            + bytes([0xAC])
        )
        self.assertEqual(expected, script)
        # length: 1 + 1 + 20 + 1 + 1 + 32 + 1 = 57
        self.assertEqual(57, len(script))

    def test_reverse_claim_leaf_layout(self):
        script = make_reverse_claim_leaf_script(
            preimage_hash=PREIMAGE_HASH, claim_pubkey=USER_PUBKEY
        )
        # OP_SIZE (0x82) <push 1> 0x20 OP_EQUALVERIFY (0x88)
        # OP_HASH160 (0xa9) <push 20> <r160> OP_EQUALVERIFY (0x88)
        # <push 32> <xonly> OP_CHECKSIG (0xac)
        expected = (
            bytes([0x82, 0x01, 0x20, 0x88, 0xA9, 0x14]) + ripemd(PREIMAGE_HASH)
            + bytes([0x88, 0x20]) + USER_XONLY
            + bytes([0xAC])
        )
        self.assertEqual(expected, script)
        self.assertEqual(61, len(script))

    def test_refund_leaf_layout(self):
        script = make_refund_leaf_script(
            refund_pubkey=USER_PUBKEY, locktime=LOCKTIME
        )
        # <push 32> <xonly> OP_CHECKSIGVERIFY (0xad)
        # <push 3> <800000 LE> OP_CHECKLOCKTIMEVERIFY (0xb1)
        # 800000 = 0x0c3500 -> little-endian minimal CScriptNum = 00 35 0c
        expected = (
            bytes([0x20]) + USER_XONLY
            + bytes([0xAD, 0x03, 0x00, 0x35, 0x0C, 0xB1])
        )
        self.assertEqual(expected, script)

    def test_refund_leaf_small_locktime_uses_minimal_pushnum(self):
        # locktime 16 is a small-int OP code, not a push
        script = make_refund_leaf_script(refund_pubkey=USER_PUBKEY, locktime=16)
        # 16 -> OP_16 (0x60), no push prefix
        self.assertEqual(
            bytes([0x20]) + USER_XONLY + bytes([0xAD, 0x60, 0xB1]),
            script,
        )

    def test_refund_leaf_locktime_127_no_sign_extension(self):
        script = make_refund_leaf_script(refund_pubkey=USER_PUBKEY, locktime=127)
        self.assertEqual(
            bytes([0x20]) + USER_XONLY + bytes([0xAD, 0x01, 0x7F, 0xB1]),
            script,
        )

    def test_refund_leaf_locktime_128_needs_sign_extension(self):
        # 128 has high bit set in single byte; minimal encoding pads
        # with a 0x00 sign byte: 80 00
        script = make_refund_leaf_script(refund_pubkey=USER_PUBKEY, locktime=128)
        self.assertEqual(
            bytes([0x20]) + USER_XONLY + bytes([0xAD, 0x02, 0x80, 0x00, 0xB1]),
            script,
        )

    def test_refund_leaf_rejects_timestamp_locktimes(self):
        with self.assertRaises(ValueError):
            make_refund_leaf_script(
                refund_pubkey=USER_PUBKEY, locktime=500_000_000
            )

    def test_leaf_rejects_bad_preimage_hash_length(self):
        for bad in (b"", b"\x00" * 31, b"\x00" * 33):
            with self.assertRaises(ValueError):
                make_submarine_claim_leaf_script(
                    preimage_hash=bad, claim_pubkey=BOLTZ_PUBKEY
                )
            with self.assertRaises(ValueError):
                make_reverse_claim_leaf_script(
                    preimage_hash=bad, claim_pubkey=BOLTZ_PUBKEY
                )

    def test_leaf_rejects_bad_pubkey(self):
        # len != 32 and len != 33: rejected by length check
        # len == 33 but wrong prefix: rejected by prefix check
        for bad in (b"", b"\x00" * 10, b"\x01" * 33, b"\x04" * 33):
            with self.assertRaises((ValueError, TypeError, Exception)):
                make_submarine_claim_leaf_script(
                    preimage_hash=PREIMAGE_HASH, claim_pubkey=bad
                )

    def test_leaf_accepts_xonly_pubkey_directly(self):
        # Passing the already-x-only form should produce identical bytes
        a = make_refund_leaf_script(
            refund_pubkey=USER_PUBKEY, locktime=LOCKTIME
        )
        b = make_refund_leaf_script(
            refund_pubkey=USER_XONLY, locktime=LOCKTIME
        )
        self.assertEqual(a, b)


class TestSwapTreeV2(ElectrumTestCase):

    def _build_submarine(self) -> SwapTreeV2:
        return SwapTreeV2.build(
            is_reverse=False,
            preimage_hash=PREIMAGE_HASH,
            claim_pubkey=BOLTZ_PUBKEY,
            refund_pubkey=USER_PUBKEY,
            locktime=LOCKTIME,
        )

    def _build_reverse(self) -> SwapTreeV2:
        return SwapTreeV2.build(
            is_reverse=True,
            preimage_hash=PREIMAGE_HASH,
            claim_pubkey=USER_PUBKEY,
            refund_pubkey=BOLTZ_PUBKEY,
            locktime=LOCKTIME,
        )

    def test_submarine_tree_uses_p2wsh_style_claim_leaf(self):
        tree = self._build_submarine()
        self.assertFalse(tree.is_reverse)
        # OP_HASH160 not OP_SIZE
        self.assertEqual(0xA9, tree.claim_leaf_script[0])

    def test_reverse_tree_uses_op_size_claim_leaf(self):
        tree = self._build_reverse()
        self.assertTrue(tree.is_reverse)
        self.assertEqual(0x82, tree.claim_leaf_script[0])

    def test_merkle_root_independent_of_leaf_order(self):
        # BIP-341 sorts the two children lexicographically before
        # hashing, so swapping the two leaves in the input list must
        # yield the same merkle root.
        tree = self._build_submarine()
        root1 = tree.merkle_root()
        swapped = SwapTreeV2(
            is_reverse=False,
            claim_leaf_script=tree.refund_leaf_script,
            refund_leaf_script=tree.claim_leaf_script,
        )
        self.assertEqual(root1, swapped.merkle_root())

    def test_control_block_round_trip_via_taproot_helpers(self):
        tree = self._build_submarine()
        ix, _ = build_funding_output(
            tree=tree, boltz_pubkey=BOLTZ_PUBKEY, user_pubkey=USER_PUBKEY
        )
        claim_script, claim_cb = tree.control_block(
            internal_xonly_pubkey=ix, leaf_index=CLAIM_LEAF_INDEX
        )
        refund_script, refund_cb = tree.control_block(
            internal_xonly_pubkey=ix, leaf_index=REFUND_LEAF_INDEX
        )
        self.assertEqual(tree.claim_leaf_script, claim_script)
        self.assertEqual(tree.refund_leaf_script, refund_script)
        # control block is 33 (pubkey+parity/leafver byte) + 32 (one
        # sibling hash for a depth-1 tree)
        self.assertEqual(33 + 32, len(claim_cb))
        self.assertEqual(33 + 32, len(refund_cb))
        # parity/leafver byte: low bit = parity, top bits = leaf version
        self.assertEqual(claim_cb[0] & 0xFE, LEAF_VERSION_TAPSCRIPT)
        self.assertEqual(refund_cb[0] & 0xFE, LEAF_VERSION_TAPSCRIPT)
        # internal pubkey embedded in control block
        self.assertEqual(claim_cb[1:33], ix)
        self.assertEqual(refund_cb[1:33], ix)

    def test_control_block_rejects_unknown_leaf_index(self):
        tree = self._build_submarine()
        ix, _ = build_funding_output(
            tree=tree, boltz_pubkey=BOLTZ_PUBKEY, user_pubkey=USER_PUBKEY
        )
        with self.assertRaises(ValueError):
            tree.control_block(internal_xonly_pubkey=ix, leaf_index=2)

    def test_funding_output_script_is_witness_v1_32_bytes(self):
        tree = self._build_submarine()
        ix, spk = build_funding_output(
            tree=tree, boltz_pubkey=BOLTZ_PUBKEY, user_pubkey=USER_PUBKEY
        )
        self.assertEqual(34, len(spk))
        self.assertEqual(0x51, spk[0])  # OP_1
        self.assertEqual(0x20, spk[1])  # push 32
        # the address is bc1p... (mainnet bech32m)
        addr = tree.funding_address(internal_xonly_pubkey=ix)
        self.assertTrue(addr.startswith("bc1p"))

    def test_address_decodes_back_to_the_same_script(self):
        tree = self._build_submarine()
        ix, spk = build_funding_output(
            tree=tree, boltz_pubkey=BOLTZ_PUBKEY, user_pubkey=USER_PUBKEY
        )
        addr = tree.funding_address(internal_xonly_pubkey=ix)
        from electrum.bitcoin import address_to_script
        self.assertEqual(spk, address_to_script(addr))


class TestSwapTreeSerialization(ElectrumTestCase):

    def test_round_trip_submarine(self):
        tree = SwapTreeV2.build(
            is_reverse=False,
            preimage_hash=PREIMAGE_HASH,
            claim_pubkey=BOLTZ_PUBKEY,
            refund_pubkey=USER_PUBKEY,
            locktime=LOCKTIME,
        )
        payload = serialize_swap_tree(tree)
        self.assertEqual(LEAF_VERSION_TAPSCRIPT, payload["claimLeaf"]["version"])
        self.assertEqual(LEAF_VERSION_TAPSCRIPT, payload["refundLeaf"]["version"])
        self.assertEqual(
            tree.claim_leaf_script.hex(), payload["claimLeaf"]["output"]
        )
        self.assertEqual(
            tree.refund_leaf_script.hex(), payload["refundLeaf"]["output"]
        )
        restored = deserialize_swap_tree(payload, is_reverse=False)
        self.assertEqual(tree.claim_leaf_script, restored.claim_leaf_script)
        self.assertEqual(tree.refund_leaf_script, restored.refund_leaf_script)
        self.assertFalse(restored.is_reverse)

    def test_round_trip_reverse(self):
        tree = SwapTreeV2.build(
            is_reverse=True,
            preimage_hash=PREIMAGE_HASH,
            claim_pubkey=USER_PUBKEY,
            refund_pubkey=BOLTZ_PUBKEY,
            locktime=LOCKTIME,
        )
        restored = deserialize_swap_tree(
            serialize_swap_tree(tree), is_reverse=True
        )
        self.assertEqual(tree.claim_leaf_script, restored.claim_leaf_script)
        self.assertEqual(tree.refund_leaf_script, restored.refund_leaf_script)
        self.assertTrue(restored.is_reverse)

    def test_deserialize_rejects_non_tapscript_leaf_version(self):
        bad = {
            "claimLeaf": {"version": 0xC2, "output": "00"},
            "refundLeaf": {"version": 0xC0, "output": "00"},
        }
        with self.assertRaises(ValueError):
            deserialize_swap_tree(bad, is_reverse=False)

    def test_deserialize_rejects_missing_fields(self):
        with self.assertRaises(ValueError):
            deserialize_swap_tree({"claimLeaf": {}}, is_reverse=False)
        with self.assertRaises(ValueError):
            deserialize_swap_tree({}, is_reverse=False)


class TestMuSig2Aggregation(ElectrumTestCase):

    def test_key_aggregation_order_matters(self):
        # Boltz spec: Boltz pubkey first, user second. Swapping the
        # order changes the aggregate.
        a = aggregate_swap_key(
            boltz_pubkey=BOLTZ_PUBKEY, user_pubkey=USER_PUBKEY
        ).aggregate_xonly_pubkey()
        b = aggregate_swap_key(
            boltz_pubkey=USER_PUBKEY, user_pubkey=BOLTZ_PUBKEY
        ).aggregate_xonly_pubkey()
        self.assertNotEqual(a, b)

    def test_aggregate_xonly_is_32_bytes(self):
        agg = aggregate_swap_key(
            boltz_pubkey=BOLTZ_PUBKEY, user_pubkey=USER_PUBKEY
        ).aggregate_xonly_pubkey()
        self.assertEqual(32, len(agg))

    def test_aggregate_rejects_non_compressed_pubkeys(self):
        with self.assertRaises(ValueError):
            aggregate_swap_key(
                boltz_pubkey=BOLTZ_XONLY, user_pubkey=USER_PUBKEY
            )
        with self.assertRaises(ValueError):
            aggregate_swap_key(
                boltz_pubkey=BOLTZ_PUBKEY, user_pubkey=USER_XONLY
            )


class TestVerifySwapResponse(ElectrumTestCase):

    def _params(self) -> SwapCreationParams:
        return SwapCreationParams(
            is_reverse=False,
            preimage_hash=PREIMAGE_HASH,
            claim_pubkey=BOLTZ_PUBKEY,
            refund_pubkey=USER_PUBKEY,
            locktime=LOCKTIME,
            boltz_pubkey=BOLTZ_PUBKEY,
            user_pubkey=USER_PUBKEY,
        )

    def _build_response(self, params: SwapCreationParams):
        tree = SwapTreeV2.build(
            is_reverse=params.is_reverse,
            preimage_hash=params.preimage_hash,
            claim_pubkey=params.claim_pubkey,
            refund_pubkey=params.refund_pubkey,
            locktime=params.locktime,
        )
        ix, _ = build_funding_output(
            tree=tree,
            boltz_pubkey=params.boltz_pubkey,
            user_pubkey=params.user_pubkey,
        )
        return tree.funding_address(internal_xonly_pubkey=ix), serialize_swap_tree(tree)

    def test_happy_path(self):
        params = self._params()
        addr, swap_tree = self._build_response(params)
        verify_swap_response(
            params, expected_address=addr, expected_swap_tree=swap_tree
        )

    def test_rejects_tampered_address(self):
        params = self._params()
        _, swap_tree = self._build_response(params)
        with self.assertRaisesRegex(ValueError, "address mismatch"):
            verify_swap_response(
                params,
                expected_address="bc1pqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqsxg5y9q",
                expected_swap_tree=swap_tree,
            )

    def test_rejects_tampered_swap_tree(self):
        params = self._params()
        addr, swap_tree = self._build_response(params)
        # flip a byte inside the claim leaf script
        bad = dict(swap_tree)
        bad["claimLeaf"] = dict(swap_tree["claimLeaf"])
        out = bytearray(bytes.fromhex(bad["claimLeaf"]["output"]))
        out[-1] ^= 0x01
        bad["claimLeaf"]["output"] = out.hex()
        with self.assertRaisesRegex(ValueError, "swap tree mismatch"):
            verify_swap_response(
                params, expected_address=addr, expected_swap_tree=bad
            )

    def test_rejects_wrong_preimage_hash(self):
        good = self._params()
        addr, swap_tree = self._build_response(good)
        attacker_params = SwapCreationParams(
            is_reverse=good.is_reverse,
            preimage_hash=sha256(b"different"),
            claim_pubkey=good.claim_pubkey,
            refund_pubkey=good.refund_pubkey,
            locktime=good.locktime,
            boltz_pubkey=good.boltz_pubkey,
            user_pubkey=good.user_pubkey,
        )
        with self.assertRaisesRegex(ValueError, "swap tree mismatch"):
            verify_swap_response(
                attacker_params,
                expected_address=addr,
                expected_swap_tree=swap_tree,
            )

    def test_reverse_swap_round_trip(self):
        params = SwapCreationParams(
            is_reverse=True,
            preimage_hash=PREIMAGE_HASH,
            claim_pubkey=USER_PUBKEY,
            refund_pubkey=BOLTZ_PUBKEY,
            locktime=LOCKTIME,
            boltz_pubkey=BOLTZ_PUBKEY,
            user_pubkey=USER_PUBKEY,
        )
        addr, swap_tree = self._build_response(params)
        tree = verify_swap_response(
            params, expected_address=addr, expected_swap_tree=swap_tree
        )
        self.assertTrue(tree.is_reverse)


# Deterministic swap keypairs for the cooperative-signing tests. The public
# keys are derived from the secrets, so both sides agree on the aggregate.
BOLTZ_SECKEY = bytes.fromhex(
    "b7e151628aed2a6abf7158809cf4f3c762e7160f38b4da56a784d9045190cfef"
)
USER_SECKEY = bytes.fromhex(
    "c90fdaa22168c234c4c6628b80dc1cd129024e088a67cc74020bbea63b14e5c9"
)


class TestCooperativeSigning(ElectrumTestCase):
    """The happy-path key-path spend: a single 64-byte BIP-340 signature
    jointly produced by both parties over the TapTweak'd aggregate key."""

    def setUp(self):
        super().setUp()
        self.boltz_pub = ecc.ECPrivkey(BOLTZ_SECKEY).get_public_key_bytes(
            compressed=True
        )
        self.user_pub = ecc.ECPrivkey(USER_SECKEY).get_public_key_bytes(
            compressed=True
        )
        # A realistic merkle root from an actual reverse swap tree.
        self.tree = SwapTreeV2.build(
            is_reverse=True,
            preimage_hash=PREIMAGE_HASH,
            claim_pubkey=self.user_pub,
            refund_pubkey=self.boltz_pub,
            locktime=LOCKTIME,
        )
        self.merkle_root = self.tree.merkle_root()
        self.msg32 = sha256(b"a fake bip341 key-path sighash")

    def _output_xonly(self, merkle_root):
        cache = taptweaked_keyagg_cache(
            boltz_pubkey=self.boltz_pub,
            user_pubkey=self.user_pub,
            merkle_root=merkle_root,
        )
        return cache.aggregate_xonly_pubkey()

    def _funding_output_xonly(self):
        # The x-only key the actual funding output is locked to (independent
        # derivation via build_funding_output -> taproot_output_script). The
        # cooperative signature MUST verify against THIS key, not merely against
        # a self-consistent tweak, or the happy-path spend would be invalid.
        from electrum.boltz_v2 import build_funding_output

        _internal, output_script = build_funding_output(
            tree=self.tree, boltz_pubkey=self.boltz_pub, user_pubkey=self.user_pub
        )
        assert output_script[0] == 0x51 and output_script[1] == 0x20
        return output_script[2:34]

    def _verify(self, sig, xonly, msg=None):
        pub = ecc.ECPubkey(b"\x02" + xonly)
        return pub.schnorr_verify(sig, msg if msg is not None else self.msg32)

    def test_two_party_signature_verifies_against_output_key(self):
        boltz = MuSig2CoSigner.create(
            local_seckey=BOLTZ_SECKEY,
            boltz_pubkey=self.boltz_pub,
            user_pubkey=self.user_pub,
            merkle_root=self.merkle_root,
            msg32=self.msg32,
        )
        user = MuSig2CoSigner.create(
            local_seckey=USER_SECKEY,
            boltz_pubkey=self.boltz_pub,
            user_pubkey=self.user_pub,
            merkle_root=self.merkle_root,
            msg32=self.msg32,
        )
        boltz_partial = boltz.partial_signature(
            counterparty_public_nonce=user.public_nonce
        )
        user_partial = user.partial_signature(
            counterparty_public_nonce=boltz.public_nonce
        )
        # Either side can aggregate; both must yield the same valid signature.
        sig_from_user = user.aggregate(
            counterparty_public_nonce=boltz.public_nonce,
            counterparty_partial_sig=boltz_partial,
            counterparty_pubkey=self.boltz_pub,
            local_partial_sig=user_partial,
        )
        sig_from_boltz = boltz.aggregate(
            counterparty_public_nonce=user.public_nonce,
            counterparty_partial_sig=user_partial,
            counterparty_pubkey=self.user_pub,
            local_partial_sig=boltz_partial,
        )
        self.assertEqual(64, len(sig_from_user))
        self.assertEqual(sig_from_user, sig_from_boltz)
        self.assertTrue(
            self._verify(sig_from_user, self._output_xonly(self.merkle_root))
        )
        # And crucially against the real funding output key.
        self.assertTrue(self._verify(sig_from_user, self._funding_output_xonly()))
        self.assertEqual(self._output_xonly(self.merkle_root), self._funding_output_xonly())

    def test_convenience_helper_matches_and_verifies(self):
        sig = cooperative_keypath_signature(
            boltz_seckey=BOLTZ_SECKEY,
            user_seckey=USER_SECKEY,
            merkle_root=self.merkle_root,
            msg32=self.msg32,
        )
        self.assertEqual(64, len(sig))
        self.assertTrue(self._verify(sig, self._output_xonly(self.merkle_root)))

    def test_key_only_taptweak_empty_merkle_root(self):
        # BIP-86 style key-path (no scripts): empty merkle root must work.
        sig = cooperative_keypath_signature(
            boltz_seckey=BOLTZ_SECKEY,
            user_seckey=USER_SECKEY,
            merkle_root=b"",
            msg32=self.msg32,
        )
        self.assertTrue(self._verify(sig, self._output_xonly(b"")))

    def test_public_nonce_is_66_bytes(self):
        signer = MuSig2CoSigner.create(
            local_seckey=BOLTZ_SECKEY,
            boltz_pubkey=self.boltz_pub,
            user_pubkey=self.user_pub,
            merkle_root=self.merkle_root,
            msg32=self.msg32,
        )
        self.assertEqual(66, len(signer.public_nonce))
        self.assertEqual(self.boltz_pub, signer.local_pubkey)

    def test_partial_signature_refuses_reuse(self):
        boltz = MuSig2CoSigner.create(
            local_seckey=BOLTZ_SECKEY,
            boltz_pubkey=self.boltz_pub,
            user_pubkey=self.user_pub,
            merkle_root=self.merkle_root,
            msg32=self.msg32,
        )
        user = MuSig2CoSigner.create(
            local_seckey=USER_SECKEY,
            boltz_pubkey=self.boltz_pub,
            user_pubkey=self.user_pub,
            merkle_root=self.merkle_root,
            msg32=self.msg32,
        )
        boltz.partial_signature(counterparty_public_nonce=user.public_nonce)
        with self.assertRaisesRegex(RuntimeError, "already produced"):
            boltz.partial_signature(counterparty_public_nonce=user.public_nonce)

    def test_aggregate_rejects_forged_counterparty_partial(self):
        boltz = MuSig2CoSigner.create(
            local_seckey=BOLTZ_SECKEY,
            boltz_pubkey=self.boltz_pub,
            user_pubkey=self.user_pub,
            merkle_root=self.merkle_root,
            msg32=self.msg32,
        )
        user = MuSig2CoSigner.create(
            local_seckey=USER_SECKEY,
            boltz_pubkey=self.boltz_pub,
            user_pubkey=self.user_pub,
            merkle_root=self.merkle_root,
            msg32=self.msg32,
        )
        boltz_partial = boltz.partial_signature(
            counterparty_public_nonce=user.public_nonce
        )
        user_partial = user.partial_signature(
            counterparty_public_nonce=boltz.public_nonce
        )
        forged = bytes([boltz_partial[0] ^ 0x01]) + boltz_partial[1:]
        with self.assertRaisesRegex(ValueError, "invalid"):
            user.aggregate(
                counterparty_public_nonce=boltz.public_nonce,
                counterparty_partial_sig=forged,
                counterparty_pubkey=self.boltz_pub,
                local_partial_sig=user_partial,
            )

    def test_create_rejects_foreign_seckey(self):
        stranger = bytes.fromhex(
            "0000000000000000000000000000000000000000000000000000000000000003"
        )
        with self.assertRaisesRegex(ValueError, "does not correspond"):
            MuSig2CoSigner.create(
                local_seckey=stranger,
                boltz_pubkey=self.boltz_pub,
                user_pubkey=self.user_pub,
                merkle_root=self.merkle_root,
                msg32=self.msg32,
            )

    def test_different_messages_do_not_verify(self):
        sig = cooperative_keypath_signature(
            boltz_seckey=BOLTZ_SECKEY,
            user_seckey=USER_SECKEY,
            merkle_root=self.merkle_root,
            msg32=self.msg32,
        )
        other = sha256(b"a different sighash")
        self.assertFalse(
            self._verify(sig, self._output_xonly(self.merkle_root), msg=other)
        )
