"""Identify CLIP byte-BPE positions that contain only Unicode punctuation.

CLIP stores UTF-8 bytes through OpenAI's reversible ``bytes_to_unicode``
alphabet. Classification therefore happens after reconstructing and strictly
decoding the original bytes. A sequence-level helper uses source offsets when
available so split non-ASCII punctuation is classified accurately.
"""

from __future__ import annotations

import unicodedata
from functools import lru_cache
from typing import Protocol


class _ClipTokenizer(Protocol):
    all_special_ids: list[int]

    def get_vocab(self) -> dict[str, int]: ...


@lru_cache(maxsize=1)
def _byte_decoder() -> dict[str, int]:
    """Return the inverse of OpenAI CLIP/GPT-2 ``bytes_to_unicode``."""
    byte_values = list(range(ord("!"), ord("~") + 1))
    byte_values += list(range(ord("¡"), ord("¬") + 1))
    byte_values += list(range(ord("®"), ord("ÿ") + 1))
    unicode_values = byte_values.copy()
    offset = 0
    for byte_value in range(256):
        if byte_value not in byte_values:
            byte_values.append(byte_value)
            unicode_values.append(256 + offset)
            offset += 1
    return {
        chr(unicode_value): byte_value
        for byte_value, unicode_value in zip(byte_values, unicode_values, strict=True)
    }


def _clip_token_bytes(token: str) -> bytes | None:
    if token.endswith("</w>"):
        token = token[: -len("</w>")]
    decoder = _byte_decoder()
    try:
        return bytes(decoder[character] for character in token)
    except KeyError:
        return None


def _decode_clip_token(token: str) -> str | None:
    """Decode one CLIP vocabulary token, or return ``None`` for byte fragments."""
    encoded = _clip_token_bytes(token)
    if encoded is None:
        return None
    try:
        return encoded.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        return None


def _is_punctuation_text(decoded: str) -> bool:
    visible = [character for character in decoded if not character.isspace()]
    return bool(visible) and all(
        unicodedata.category(character).startswith("P") for character in visible
    )


def _is_punctuation_token(token: str) -> bool:
    decoded = _decode_clip_token(token)
    return decoded is not None and _is_punctuation_text(decoded)


@lru_cache(maxsize=8)
def punctuation_token_ids(tokenizer: _ClipTokenizer) -> frozenset[int]:
    """Return non-special vocabulary IDs made solely of Unicode punctuation.

    Currency signs, emoji, mathematical symbols, and other Unicode ``S*``
    characters remain eligible. Partial UTF-8 byte fragments require source
    offsets and are handled by ``punctuation_positions``.
    """
    special_ids = {int(token_id) for token_id in tokenizer.all_special_ids}
    return frozenset(
        int(token_id)
        for token, token_id in tokenizer.get_vocab().items()
        if int(token_id) not in special_ids and _is_punctuation_token(token)
    )


def punctuation_positions(
    tokenizer: _ClipTokenizer,
    token_ids: list[int],
    *,
    prompt: str | None = None,
    offsets: list[tuple[int, int]] | None = None,
) -> frozenset[int]:
    """Return punctuation positions, including partial UTF-8 BPE fragments.

    Per-vocabulary classification handles complete byte sequences. When a
    prompt and offsets are supplied, the source span is authoritative for
    fragment tokens. Multiple BPEs may therefore share the same punctuation
    span, as happens for CLIP's curly quotes.
    """
    if (prompt is None) != (offsets is None):
        raise ValueError("prompt and offsets must be supplied together")
    if offsets is not None and len(offsets) != len(token_ids):
        raise ValueError("offsets and token_ids must have equal length")
    punctuation_ids = punctuation_token_ids(tokenizer)
    special_ids = {int(token_id) for token_id in tokenizer.all_special_ids}
    positions: set[int] = set()
    for index, token_id in enumerate(token_ids):
        token_id = int(token_id)
        if token_id in special_ids:
            continue
        if token_id in punctuation_ids:
            positions.add(index)
            continue
        if prompt is None or offsets is None:
            continue
        start, end = offsets[index]
        if end > start and _is_punctuation_text(prompt[start:end]):
            positions.add(index)
    return frozenset(positions)
