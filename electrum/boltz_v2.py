# Copyright (C) 2026 The Electrum developers
# Distributed under the MIT software license, see the accompanying
# file LICENCE or http://www.opensource.org/licenses/mit-license.php
"""Boltz v2 swap protocol primitives.

This module implements the pure-logic building blocks of the Boltz v2
Taproot/MuSig2 swap protocol, byte-for-byte compatible with
``boltz-core`` v2 (Bitcoin chain only; Liquid is out of scope).

References:
    - https://api.docs.boltz.exchange/claiming-swaps.html
    - https://github.com/BoltzExchange/boltz-core/blob/v2.1.0/lib/swap/SwapTree.ts
    - https://github.com/BoltzExchange/boltz-core/blob/v2.1.0/lib/swap/ReverseSwapTree.ts
    - https://github.com/BoltzExchange/boltz-core/blob/v2.1.0/lib/swap/SwapTreeSerializer.ts
    - https://github.com/BoltzExchange/boltz-core/blob/v2.1.0/lib/swap/TaprootUtils.ts

Conventions:
    * "claim" leaf is the leaf spent by the party that ultimately holds
      the preimage and ends up with the on-chain coins.
    * "refund" leaf is the leaf spent by the party that funded the
      on-chain output, after the absolute locktime expires.
    * For Boltz v2 submarine swaps (chain to Lightning), the *user*
      funds the on-chain output. Boltz holds the claim leaf, the user
      holds the refund leaf.
    * For Boltz v2 reverse swaps (Lightning to chain), *Boltz* funds
      the on-chain output. The user holds the claim leaf, Boltz holds
      the refund leaf.
    * Public keys exchanged on the wire are 33-byte compressed
      secp256k1 points (not x-only). They are converted to x-only as
      needed inside the leaf scripts and for MuSig2 key aggregation.
    * MuSig2 key aggregation puts ``boltz_pubkey`` first, then
      ``user_pubkey`` (per Boltz docs: "Boltz's public key always
      coming first"). The aggregated key is then BIP-341 TapTweak'd
      with the merkle root of the swap tree.
    * Bitcoin chain swaps use ``LEAF_VERSION_TAPSCRIPT = 0xc0``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from electrum_ecc import ECPrivkey, ECPubkey
from electrum_ecc import musig
from electrum_ecc.util import bip340_tagged_hash

from .bitcoin import (
    construct_script,
    control_block_for_taproot_script_spend,
    opcodes,
    script_to_address,
    taproot_output_script,
    taproot_tree_helper,
    TapTree,
    TapTreeLeaf,
)
from .crypto import ripemd, sha256

LEAF_VERSION_TAPSCRIPT = 0xC0


def _to_xonly(pubkey: bytes) -> bytes:
    """Convert a 33-byte compressed pubkey to its 32-byte x-only form.

    Raises ValueError if the input is not a valid compressed pubkey.
    """
    if not isinstance(pubkey, (bytes, bytearray)):
        raise TypeError("pubkey must be bytes")
    if len(pubkey) == 32:
        return bytes(pubkey)
    if len(pubkey) != 33 or pubkey[0] not in (0x02, 0x03):
        raise ValueError("expected 33-byte compressed pubkey")
    # validate parses as a point
    ECPubkey(bytes(pubkey))
    return bytes(pubkey[1:])


def _encode_cltv(locktime: int) -> bytes:
    """Encode an absolute locktime as the minimally-encoded script
    number (CScriptNum), matching ``bip65.encode({blocks: N})`` +
    ``script.number.encode`` from bitcoinjs-lib.

    For block-height locktimes (N < 500_000_000) this is simply the
    minimal little-endian signed encoding.
    """
    if not isinstance(locktime, int):
        raise TypeError("locktime must be int")
    if locktime < 0:
        raise ValueError("locktime must be non-negative")
    if locktime >= 500_000_000:
        # Boltz swap timeouts are block heights, never unix timestamps;
        # rejecting timestamp-style locktimes guards against accidental
        # confusion at the protocol boundary.
        raise ValueError("locktime must be a block height (< 500_000_000)")
    if locktime == 0:
        return b""
    # minimal CScriptNum little-endian signed encoding
    n = locktime
    out = bytearray()
    while n > 0:
        out.append(n & 0xFF)
        n >>= 8
    if out[-1] & 0x80:
        out.append(0x00)
    return bytes(out)


def make_submarine_claim_leaf_script(
    *, preimage_hash: bytes, claim_pubkey: bytes
) -> bytes:
    """Submarine swap claim leaf (Boltz claims with preimage).

        OP_HASH160 <RIPEMD160(preimage_hash)> OP_EQUALVERIFY
        <claim_xonly> OP_CHECKSIG
    """
    if len(preimage_hash) != 32:
        raise ValueError("preimage_hash must be 32 bytes")
    claim_xonly = _to_xonly(claim_pubkey)
    return construct_script([
        opcodes.OP_HASH160,
        ripemd(preimage_hash),
        opcodes.OP_EQUALVERIFY,
        claim_xonly,
        opcodes.OP_CHECKSIG,
    ])


def make_reverse_claim_leaf_script(
    *, preimage_hash: bytes, claim_pubkey: bytes
) -> bytes:
    """Reverse swap claim leaf (user claims with preimage).

        OP_SIZE <32> OP_EQUALVERIFY
        OP_HASH160 <RIPEMD160(preimage_hash)> OP_EQUALVERIFY
        <claim_xonly> OP_CHECKSIG
    """
    if len(preimage_hash) != 32:
        raise ValueError("preimage_hash must be 32 bytes")
    claim_xonly = _to_xonly(claim_pubkey)
    return construct_script([
        opcodes.OP_SIZE,
        32,
        opcodes.OP_EQUALVERIFY,
        opcodes.OP_HASH160,
        ripemd(preimage_hash),
        opcodes.OP_EQUALVERIFY,
        claim_xonly,
        opcodes.OP_CHECKSIG,
    ])


def make_refund_leaf_script(
    *, refund_pubkey: bytes, locktime: int
) -> bytes:
    """Refund leaf, identical for submarine and reverse swaps.

        <refund_xonly> OP_CHECKSIGVERIFY <locktime> OP_CHECKLOCKTIMEVERIFY
    """
    refund_xonly = _to_xonly(refund_pubkey)
    return construct_script([
        refund_xonly,
        opcodes.OP_CHECKSIGVERIFY,
        _encode_cltv(locktime),
        opcodes.OP_CHECKLOCKTIMEVERIFY,
    ])


# index of each leaf inside the flat ``TapTree`` we build (matches
# boltz-core's ``swapLeafsToTree(claimLeaf, refundLeaf) -> [claim,
# refund]``).
CLAIM_LEAF_INDEX = 0
REFUND_LEAF_INDEX = 1


@dataclass(frozen=True)
class SwapTreeV2:
    """A Boltz v2 swap tree: two tapleaves (claim, refund) at depth 1,
    parameterised by the claim/refund pubkeys, the preimage hash and
    the absolute locktime.

    This is the in-memory representation. Wire serialisation lives in
    :func:`serialize_swap_tree` / :func:`deserialize_swap_tree`.
    """

    is_reverse: bool
    claim_leaf_script: bytes
    refund_leaf_script: bytes

    @classmethod
    def build(
        cls,
        *,
        is_reverse: bool,
        preimage_hash: bytes,
        claim_pubkey: bytes,
        refund_pubkey: bytes,
        locktime: int,
    ) -> "SwapTreeV2":
        claim = (
            make_reverse_claim_leaf_script(
                preimage_hash=preimage_hash, claim_pubkey=claim_pubkey
            )
            if is_reverse
            else make_submarine_claim_leaf_script(
                preimage_hash=preimage_hash, claim_pubkey=claim_pubkey
            )
        )
        refund = make_refund_leaf_script(
            refund_pubkey=refund_pubkey, locktime=locktime
        )
        return cls(
            is_reverse=is_reverse,
            claim_leaf_script=claim,
            refund_leaf_script=refund,
        )

    @property
    def tap_tree(self) -> TapTree:
        return [
            (LEAF_VERSION_TAPSCRIPT, self.claim_leaf_script),
            (LEAF_VERSION_TAPSCRIPT, self.refund_leaf_script),
        ]

    def merkle_root(self) -> bytes:
        _, root = taproot_tree_helper(self.tap_tree)
        return root

    def funding_output_script(self, *, internal_xonly_pubkey: bytes) -> bytes:
        """Return the witness-v1 output scriptPubKey for the swap
        locked under the MuSig2-aggregated internal key tweaked by the
        merkle root of this tree.
        """
        if len(internal_xonly_pubkey) != 32:
            raise ValueError("internal pubkey must be 32-byte x-only")
        return taproot_output_script(
            internal_xonly_pubkey, script_tree=self.tap_tree
        )

    def funding_address(
        self, *, internal_xonly_pubkey: bytes, net=None
    ) -> str:
        spk = self.funding_output_script(
            internal_xonly_pubkey=internal_xonly_pubkey
        )
        addr = script_to_address(spk, net=net)
        if addr is None:
            raise RuntimeError("could not derive taproot address")
        return addr

    def control_block(
        self, *, internal_xonly_pubkey: bytes, leaf_index: int
    ) -> Tuple[bytes, bytes]:
        """Return ``(leaf_script, control_block)`` ready to be appended
        as the last two witness stack items of a script-path spend.

        ``leaf_index`` is one of :data:`CLAIM_LEAF_INDEX` or
        :data:`REFUND_LEAF_INDEX`.
        """
        if leaf_index not in (CLAIM_LEAF_INDEX, REFUND_LEAF_INDEX):
            raise ValueError("leaf_index must be 0 (claim) or 1 (refund)")
        return control_block_for_taproot_script_spend(
            internal_pubkey=internal_xonly_pubkey,
            script_tree=self.tap_tree,
            script_num=leaf_index,
        )


# ---------------------------------------------------------------------------
# Wire serialisation (matches boltz-core SwapTreeSerializer)
# ---------------------------------------------------------------------------


def serialize_swap_tree(tree: SwapTreeV2) -> dict:
    """Serialise to the JSON shape used by the Boltz v2 REST API.

    Shape::

        {
            "claimLeaf":  {"version": <int>, "output": "<hex>"},
            "refundLeaf": {"version": <int>, "output": "<hex>"}
        }
    """
    return {
        "claimLeaf": {
            "version": LEAF_VERSION_TAPSCRIPT,
            "output": tree.claim_leaf_script.hex(),
        },
        "refundLeaf": {
            "version": LEAF_VERSION_TAPSCRIPT,
            "output": tree.refund_leaf_script.hex(),
        },
    }


def deserialize_swap_tree(payload: dict, *, is_reverse: bool) -> SwapTreeV2:
    """Inverse of :func:`serialize_swap_tree`. Validates leaf versions
    (Bitcoin only accepts ``0xc0``).
    """
    try:
        claim = payload["claimLeaf"]
        refund = payload["refundLeaf"]
    except (KeyError, TypeError):
        raise ValueError("invalid swapTree payload")
    for leaf in (claim, refund):
        if leaf.get("version") != LEAF_VERSION_TAPSCRIPT:
            raise ValueError(
                f"unexpected tapleaf version {leaf.get('version')!r}; "
                f"only {LEAF_VERSION_TAPSCRIPT:#x} is supported"
            )
    return SwapTreeV2(
        is_reverse=is_reverse,
        claim_leaf_script=bytes.fromhex(claim["output"]),
        refund_leaf_script=bytes.fromhex(refund["output"]),
    )


# ---------------------------------------------------------------------------
# MuSig2 key aggregation for Boltz v2 (boltz first, user second)
# ---------------------------------------------------------------------------


def aggregate_swap_key(
    *, boltz_pubkey: bytes, user_pubkey: bytes
) -> musig.KeyAggCache:
    """Return a MuSig2 ``KeyAggCache`` with ``boltz_pubkey`` aggregated
    first and ``user_pubkey`` second, matching the Boltz convention.

    The returned cache is NOT yet TapTweak'd; call
    :func:`apply_taptweak` (or equivalently
    ``cache.apply_xonly_tweak(merkle_root)``) before using the
    aggregate as a Taproot internal key, or call
    :func:`build_funding_output` to do both in one go.
    """
    if len(boltz_pubkey) != 33 or len(user_pubkey) != 33:
        raise ValueError(
            "pubkeys must be 33-byte compressed (matching the wire shape)"
        )
    return musig.KeyAggCache.from_pubkeys([boltz_pubkey, user_pubkey])


def build_funding_output(
    *,
    tree: SwapTreeV2,
    boltz_pubkey: bytes,
    user_pubkey: bytes,
) -> Tuple[bytes, bytes]:
    """Return ``(internal_xonly_pubkey, output_script)`` for the
    Taproot funding output of a Boltz v2 swap.

    The ``internal_xonly_pubkey`` is the MuSig2 aggregate of
    ``[boltz_pubkey, user_pubkey]``, before TapTweak. This is what is
    serialised into the control block of any script-path spend.
    """
    cache = aggregate_swap_key(
        boltz_pubkey=boltz_pubkey, user_pubkey=user_pubkey
    )
    internal_xonly = cache.aggregate_xonly_pubkey()
    output_script = tree.funding_output_script(internal_xonly_pubkey=internal_xonly)
    return internal_xonly, output_script


# ---------------------------------------------------------------------------
# Cooperative MuSig2 key-path signing (the happy-path claim/refund)
# ---------------------------------------------------------------------------
#
# The cooperative spend of a Boltz v2 swap is a Taproot *key-path* spend of the
# funding output: both parties jointly produce a single 64-byte BIP-340
# signature for the TapTweak'd MuSig2 aggregate key, and the witness is just
# that one signature. On chain it is indistinguishable from an ordinary
# single-key Taproot payment (this is the whole point of the v2 upgrade over
# the v1 HTLC scripts). The script-path leaves (:meth:`SwapTreeV2.control_block`)
# remain only as the unilateral fallback.
#
# The signing message ``msg32`` is the BIP-341 key-path sighash of the spending
# transaction; the caller computes it (electrum's Sighash machinery) and passes
# it in, so this module stays transaction-agnostic and easy to test.


def taptweaked_keyagg_cache(
    *, boltz_pubkey: bytes, user_pubkey: bytes, merkle_root: bytes
) -> musig.KeyAggCache:
    """Return the MuSig2 ``KeyAggCache`` for the *output* key of a swap.

    Aggregates ``[boltz_pubkey, user_pubkey]`` (boltz first) and applies the
    BIP-341 TapTweak so the aggregate signs for the Taproot output key
    ``Q = P + t*G``, where ``P`` is the aggregate internal key and
    ``t = tagged_hash("TapTweak", x_only(P) || merkle_root)``. This is the key
    the funding output produced by :func:`build_funding_output` /
    :func:`SwapTreeV2.funding_output_script` is locked to, so a signature under
    this cache is a valid key-path spend of that output. An empty
    ``merkle_root`` (``b""``) yields the BIP-86 key-only tweak.
    """
    if len(merkle_root) not in (0, 32):
        raise ValueError("merkle_root must be empty or 32 bytes")
    cache = aggregate_swap_key(boltz_pubkey=boltz_pubkey, user_pubkey=user_pubkey)
    internal_xonly = cache.aggregate_xonly_pubkey()
    tweak = bip340_tagged_hash(b"TapTweak", internal_xonly + merkle_root)
    cache.apply_xonly_tweak(tweak)
    return cache


class MuSig2CoSigner:
    """One party's side of a 2-of-2 MuSig2 key-path signing session.

    Usage (each party):

    1. Construct with :meth:`create`; both parties MUST pass the same
       ``boltz_pubkey``, ``user_pubkey``, ``merkle_root`` and ``msg32``.
    2. Send :attr:`public_nonce` to the counterparty and receive theirs.
    3. Call :meth:`partial_signature` with the counterparty's public nonce to
       get this party's partial signature; send it to the counterparty.
    4. Whoever needs the final signature calls :meth:`aggregate` with the
       counterparty's public nonce and partial signature.

    A single :class:`MuSig2CoSigner` instance signs for exactly one message and
    one nonce; create a fresh instance per signing attempt. Reusing a secret
    nonce across two different messages leaks the secret key, so
    :meth:`partial_signature` refuses to run twice.
    """

    def __init__(
        self,
        *,
        keyagg_cache: musig.KeyAggCache,
        local_seckey: bytes,
        local_pubkey: bytes,
        msg32: bytes,
        secnonce: musig.SecNonce,
        pubnonce: musig.PubNonce,
    ) -> None:
        self._cache = keyagg_cache
        self._local_seckey = local_seckey
        self._local_pubkey = local_pubkey
        self._msg32 = msg32
        self._secnonce = secnonce
        self._pubnonce = pubnonce
        self._signed = False

    @classmethod
    def create(
        cls,
        *,
        local_seckey: bytes,
        boltz_pubkey: bytes,
        user_pubkey: bytes,
        merkle_root: bytes,
        msg32: bytes,
        extra_input32: Optional[bytes] = None,
    ) -> "MuSig2CoSigner":
        """Build a signer and generate this party's secret/public nonce.

        ``local_seckey`` is the 32-byte secret whose public key is one of
        ``boltz_pubkey``/``user_pubkey``. ``msg32`` is the 32-byte BIP-341
        key-path sighash to sign.
        """
        if len(local_seckey) != 32:
            raise ValueError("local_seckey must be 32 bytes")
        if len(msg32) != 32:
            raise ValueError("msg32 must be 32 bytes (the BIP-341 sighash)")
        local_pubkey = ECPrivkey(local_seckey).get_public_key_bytes(compressed=True)
        if local_pubkey not in (boltz_pubkey, user_pubkey):
            raise ValueError(
                "local_seckey does not correspond to either swap pubkey"
            )
        cache = taptweaked_keyagg_cache(
            boltz_pubkey=boltz_pubkey,
            user_pubkey=user_pubkey,
            merkle_root=merkle_root,
        )
        secnonce, pubnonce = musig.nonce_gen(
            pubkey=local_pubkey,
            seckey=local_seckey,
            msg32=msg32,
            keyagg_cache=cache,
            extra_input32=extra_input32,
        )
        return cls(
            keyagg_cache=cache,
            local_seckey=local_seckey,
            local_pubkey=local_pubkey,
            msg32=msg32,
            secnonce=secnonce,
            pubnonce=pubnonce,
        )

    @property
    def public_nonce(self) -> bytes:
        """This party's 66-byte public nonce, to send to the counterparty."""
        return self._pubnonce.to_bytes()

    @property
    def local_pubkey(self) -> bytes:
        return self._local_pubkey

    def _session(self, counterparty_public_nonce: bytes) -> musig.Session:
        counterparty = musig.PubNonce(counterparty_public_nonce)
        aggnonce = musig.nonce_agg([self._pubnonce, counterparty])
        return musig.nonce_process(
            aggnonce=aggnonce, msg32=self._msg32, keyagg_cache=self._cache
        )

    def partial_signature(self, *, counterparty_public_nonce: bytes) -> bytes:
        """Return this party's partial signature (32-byte wire form).

        Raises if called more than once: a secret nonce must never be reused.
        """
        if self._signed:
            raise RuntimeError(
                "partial_signature already produced; create a fresh signer"
            )
        session = self._session(counterparty_public_nonce)
        partial = musig.partial_sign(
            secnonce=self._secnonce,
            seckey=self._local_seckey,
            keyagg_cache=self._cache,
            session=session,
        )
        self._signed = True
        return partial.to_bytes()

    def aggregate(
        self,
        *,
        counterparty_public_nonce: bytes,
        counterparty_partial_sig: bytes,
        counterparty_pubkey: bytes,
        local_partial_sig: bytes,
    ) -> bytes:
        """Combine both partial signatures into the final 64-byte BIP-340 sig.

        Verifies the counterparty's partial signature first (so a malformed or
        malicious partial sig is rejected before it can be combined into an
        invalid aggregate). ``local_partial_sig`` is the value previously
        returned by :meth:`partial_signature`.
        """
        session = self._session(counterparty_public_nonce)
        cp_nonce = musig.PubNonce(counterparty_public_nonce)
        cp_partial = musig.PartialSig(counterparty_partial_sig)
        if not musig.partial_sig_verify(
            partial_sig=cp_partial,
            pubnonce=cp_nonce,
            pubkey=counterparty_pubkey,
            keyagg_cache=self._cache,
            session=session,
        ):
            raise ValueError("counterparty partial signature is invalid")
        return musig.partial_sig_agg(
            session=session,
            partial_sigs=[
                musig.PartialSig(local_partial_sig),
                cp_partial,
            ],
        )


def cooperative_keypath_signature(
    *,
    boltz_seckey: bytes,
    user_seckey: bytes,
    merkle_root: bytes,
    msg32: bytes,
) -> bytes:
    """Produce a complete 2-of-2 MuSig2 key-path signature in one call.

    Convenience for the case where a single caller holds both secrets (tests,
    or a self-swap). Real swaps run the two-round protocol across the wire via
    :class:`MuSig2CoSigner`. Returns the 64-byte BIP-340 signature over
    ``msg32`` valid for the TapTweak'd aggregate output key.
    """
    boltz_pubkey = ECPrivkey(boltz_seckey).get_public_key_bytes(compressed=True)
    user_pubkey = ECPrivkey(user_seckey).get_public_key_bytes(compressed=True)
    boltz = MuSig2CoSigner.create(
        local_seckey=boltz_seckey,
        boltz_pubkey=boltz_pubkey,
        user_pubkey=user_pubkey,
        merkle_root=merkle_root,
        msg32=msg32,
    )
    user = MuSig2CoSigner.create(
        local_seckey=user_seckey,
        boltz_pubkey=boltz_pubkey,
        user_pubkey=user_pubkey,
        merkle_root=merkle_root,
        msg32=msg32,
    )
    boltz_partial = boltz.partial_signature(
        counterparty_public_nonce=user.public_nonce
    )
    user_partial = user.partial_signature(
        counterparty_public_nonce=boltz.public_nonce
    )
    return boltz.aggregate(
        counterparty_public_nonce=user.public_nonce,
        counterparty_partial_sig=user_partial,
        counterparty_pubkey=user_pubkey,
        local_partial_sig=boltz_partial,
    )


# ---------------------------------------------------------------------------
# Cooperative spend REST API (Boltz v2) message shapes
# ---------------------------------------------------------------------------
#
# To perform the cooperative key-path spend, the client sends its public nonce
# and the (unsigned) spending transaction to the server, which answers with its
# own public nonce and partial signature. Endpoints (relative to the Boltz v2
# API root):
#
#   * reverse swap, user claims:    POST swap/reverse/{id}/claim
#     body: {"preimage", "pubNonce", "transaction", "index"}
#   * submarine swap, user refunds: POST swap/submarine/{id}/refund
#     body: {"pubNonce", "transaction", "index"}
#
# Both answer with {"pubNonce": <hex>, "partialSignature": <hex>}.


def cooperative_spend_request(
    *,
    swap_id: str,
    is_reverse: bool,
    pub_nonce: bytes,
    tx_hex: str,
    input_index: int,
    preimage: Optional[bytes] = None,
) -> Tuple[str, dict]:
    """Return ``(api_path, json_body)`` for requesting the server's partial
    signature for a cooperative key-path spend of a Boltz v2 swap.

    For reverse swaps (user claims), ``preimage`` is mandatory: the server
    needs it to settle the Lightning HTLC, since the key-path spend does not
    reveal it on-chain. For submarine swaps (user refunds), no preimage exists.
    """
    if not swap_id:
        raise ValueError("swap_id is required for a cooperative spend")
    if len(pub_nonce) != 66:
        raise ValueError("pub_nonce must be a 66-byte MuSig2 public nonce")
    if is_reverse:
        if preimage is None or len(preimage) != 32:
            raise ValueError("reverse swap cooperative claim requires the 32-byte preimage")
        path = f"swap/reverse/{swap_id}/claim"
        body = {
            "preimage": preimage.hex(),
            "pubNonce": pub_nonce.hex(),
            "transaction": tx_hex,
            "index": input_index,
        }
    else:
        if preimage is not None:
            raise ValueError("submarine swap cooperative refund must not include a preimage")
        path = f"swap/submarine/{swap_id}/refund"
        body = {
            "pubNonce": pub_nonce.hex(),
            "transaction": tx_hex,
            "index": input_index,
        }
    return path, body


def parse_cooperative_spend_response(payload: dict) -> Tuple[bytes, bytes]:
    """Parse the server's answer to a cooperative spend request.

    Returns ``(server_public_nonce, server_partial_sig)``. Raises
    ``ValueError`` on malformed payloads.
    """
    try:
        pub_nonce = bytes.fromhex(payload["pubNonce"])
        partial_sig = bytes.fromhex(payload["partialSignature"])
    except (KeyError, TypeError, ValueError):
        raise ValueError("invalid cooperative spend response")
    if len(pub_nonce) != 66:
        raise ValueError(f"unexpected pubNonce length: {len(pub_nonce)}")
    if len(partial_sig) != 32:
        raise ValueError(f"unexpected partialSignature length: {len(partial_sig)}")
    return pub_nonce, partial_sig


# ---------------------------------------------------------------------------
# Verification helpers (client side: trust-but-verify what Boltz sent)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SwapCreationParams:
    """All ingredients needed to reconstruct a Boltz v2 swap address."""

    is_reverse: bool
    preimage_hash: bytes
    claim_pubkey: bytes
    refund_pubkey: bytes
    locktime: int
    boltz_pubkey: bytes  # the party that goes first in MuSig2 key agg
    user_pubkey: bytes  # the party that goes second


def verify_swap_response(
    params: SwapCreationParams,
    *,
    expected_address: str,
    expected_swap_tree: dict,
    net=None,
) -> SwapTreeV2:
    """Verify a Boltz v2 server response: recompute the swap tree from
    ``params`` and confirm both the address and the swapTree JSON
    match.

    Returns the reconstructed :class:`SwapTreeV2` on success; raises
    ``ValueError`` on mismatch.

    This is the client-side equivalent of v1's
    ``_check_swap_scriptcode``: it ensures the server cannot pin the
    swap address to a tree that includes scripts the client did not
    agree to.
    """
    tree = SwapTreeV2.build(
        is_reverse=params.is_reverse,
        preimage_hash=params.preimage_hash,
        claim_pubkey=params.claim_pubkey,
        refund_pubkey=params.refund_pubkey,
        locktime=params.locktime,
    )
    computed = serialize_swap_tree(tree)
    if computed != expected_swap_tree:
        raise ValueError(
            "swap tree mismatch: server-supplied tree does not match the "
            "leaves we expect from (preimage_hash, claim_pubkey, "
            "refund_pubkey, locktime)"
        )
    internal_xonly, _ = build_funding_output(
        tree=tree,
        boltz_pubkey=params.boltz_pubkey,
        user_pubkey=params.user_pubkey,
    )
    computed_addr = tree.funding_address(
        internal_xonly_pubkey=internal_xonly, net=net
    )
    if computed_addr != expected_address:
        raise ValueError(
            f"swap address mismatch: server={expected_address!r} "
            f"computed={computed_addr!r}"
        )
    return tree
