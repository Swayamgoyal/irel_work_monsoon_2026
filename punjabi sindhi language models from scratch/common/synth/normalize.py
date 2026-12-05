"""
Phase-1-consistent text normalization for generated Phase 3 data.
============================================================================
WHY THIS MODULE EXISTS (the single most important correctness constraint in
Phase 3): each language's SentencePiece tokenizer was trained on a corpus
that had already been through that language's Phase 1 `preprocess.py`. Any
synthetic text we generate in a *different* orthographic form than that
pipeline produced will not match the learned subword inventory and will
silently fall back to raw UTF-8 bytes.

Measured on the real tokenizers, before any normalization:

    Sindhi  'کان'  (the ordinary spelling of "than")
            -> ['_', '<0xDA>', '<0xA9>', 'ان']     4 byte-fallback tokens
    Sindhi  'ڪان'  (the Phase 1 normalized form)
            -> ['_ڪان']                             1 clean token

The word "than" appears in essentially every comparative example we
generate, so getting this wrong would build the entire finetuning set on
byte-fallback garbage. `assert_tokenizer_clean()` below turns that class of
mistake into a hard failure at generation time rather than a silent quality
loss discovered after training.

The rules replicated here are character-level only — the NFC pass, the
Sindhi variant map, harakat stripping, and invisible-character removal.
The corpus-level stages (boilerplate stripping, script-purity filtering,
number removal, deduplication) are irrelevant to text we author ourselves.

Sources replicated:
    punjabi: `normalize_gurmukhi()`     (phase-1 branch, punjabi/data/preprocess.py)
    sindhi:  `normalize_sindhi_text()`  (sindhi/data/preprocess.py)
"""

import re
import unicodedata
from typing import List

# --- Punjabi: from normalize_gurmukhi() -----------------------------------
# Zero-width, BOM, and directional formatting characters.
_INVISIBLE_RE = re.compile(r"[​-‏‪-‮⁠-⁯﻿]")
_SOFT_HYPHEN = "­"

# --- Sindhi: from SINDHI_NORM_MAP + HARAKAT_RE ----------------------------
SINDHI_NORM_MAP = {
    "ك": "ڪ",  # Arabic Kaf     ك -> Sindhi Swash Kaf ڪ
    "ک": "ڪ",  # Persian Keheh  ک -> Sindhi Swash Kaf ڪ
    "ی": "ي",  # Farsi Yeh      ی -> Arabic/Sindhi Yeh ي
    "ى": "ي",  # Alef Maksura   ى -> Arabic/Sindhi Yeh ي
    "ـ": "",        # Tatweel/Kashida ـ -> removed
    "­": "",        # Soft hyphen        -> removed
}
_HARAKAT_RE = re.compile(r"[ً-ْٗ-ٰٟ]")

# A SentencePiece byte-fallback piece, e.g. '<0xDA>'.
_BYTE_PIECE_RE = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")


def normalize_punjabi(text: str) -> str:
    """
    Apply Phase 1's Gurmukhi normalization to a generated string.

    Args:
        text: Raw generated Punjabi text.

    Returns:
        The text in the same orthographic form the tokenizer was trained on.
    """
    text = _INVISIBLE_RE.sub("", text)
    text = text.replace(_SOFT_HYPHEN, "")
    return unicodedata.normalize("NFC", text)


def normalize_sindhi(text: str) -> str:
    """
    Apply Phase 1's Sindhi normalization to a generated string: NFC,
    invisible-character removal, the Arabic/Persian -> Sindhi variant map
    (critically `ک`/`ك` -> `ڪ`), and harakat stripping.

    Args:
        text: Raw generated Sindhi text.

    Returns:
        The text in the same orthographic form the tokenizer was trained on.
    """
    text = unicodedata.normalize("NFC", text)
    text = _INVISIBLE_RE.sub("", text)
    text = "".join(SINDHI_NORM_MAP.get(ch, ch) for ch in text)
    text = _HARAKAT_RE.sub("", text)
    return unicodedata.normalize("NFC", text)


_NORMALIZERS = {
    "punjabi": normalize_punjabi,
    "sindhi": normalize_sindhi,
}


def get_normalizer(language: str):
    """
    Return the Phase-1-consistent normalizer for `language`.

    Args:
        language: "punjabi" or "sindhi".

    Raises:
        KeyError: If the language has no registered normalizer — better to
            fail loudly than to emit un-normalized text.
    """
    if language not in _NORMALIZERS:
        raise KeyError(
            f"No Phase 1 normalizer registered for language {language!r}; "
            f"known languages: {sorted(_NORMALIZERS)}"
        )
    return _NORMALIZERS[language]


def byte_fallback_pieces(sp, text: str) -> List[str]:
    """
    Return the byte-fallback pieces SentencePiece emits for `text`.

    An empty list means every character of `text` was representable by the
    learned subword inventory — i.e. the text is in-distribution for this
    tokenizer.

    Args:
        sp: A loaded `SentencePieceProcessor`.
        text: The (already normalized) text to check.

    Returns:
        The list of byte-fallback pieces, e.g. `['<0xDA>', '<0xA9>']`.
    """
    return [p for p in sp.encode(text, out_type=str) if _BYTE_PIECE_RE.match(p)]


def assert_tokenizer_clean(sp, text: str, context: str = "") -> None:
    """
    Hard-fail if `text` would byte-fall-back under this tokenizer.

    Called on every rendered example during generation, so an unusable
    lexicon entry or template is caught immediately — with the offending
    string in the error message — instead of quietly degrading the whole
    finetuning set.

    Args:
        sp: A loaded `SentencePieceProcessor`.
        text: The already-normalized text to check.
        context: Optional label (template id, field name) for the error.

    Raises:
        ValueError: If any byte-fallback piece is present.
    """
    bad = byte_fallback_pieces(sp, text)
    if bad:
        raise ValueError(
            f"Text is out-of-vocabulary for this tokenizer"
            f"{f' ({context})' if context else ''}: {text!r} produced "
            f"byte-fallback pieces {bad}. Every character must be "
            f"representable by the Phase 1 subword inventory — check the "
            f"orthographic form against common/synth/normalize.py."
        )
