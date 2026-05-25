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

from electrum_ecc import ECPubkey
from electrum_ecc import musig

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
