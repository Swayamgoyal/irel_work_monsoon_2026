"""
Turn `Example`s into padded token-id arrays with a prompt-masked loss target.
============================================================================
Sequence layout:

    <bos> {prompt} <sep> {rationale} <ans> {answer} <eos>
    |________ not supervised _______|___ supervised through <eos> ___|

Only the completion contributes to the loss. The prompt is masked out with
`-100` (PyTorch's `ignore_index`) because the model is being taught to
*produce* a derivation and answer given a question, not to model the
distribution of the questions themselves — spending capacity on
reconstructing templated premises would be wasted at 25M parameters.

`<sep>` is supplied at inference time along with the prompt, so it is not
supervised. `<ans>` IS supervised: the model must learn to emit it, since
the evaluation parses the generated text at that delimiter to recover the
answer span.

Both delimiters were reserved as user-defined symbols when the Phase 1
tokenizers were trained (`<sep>`=4, `<ans>`=6 in both languages) and never
occur in the pretraining corpus, so they are unambiguous single tokens with
no prior meaning to unlearn.
"""

from typing import List, Sequence, Tuple

import numpy as np

from common.synth.schema import Example
from common.utils.logging_setup import get_logger

logger = get_logger(__name__)

IGNORE_INDEX = -100

# Comfortably above the longest observed sequence (91 tokens, Punjabi
# test_ood) and far below the model's 256-token context ceiling, which
# learned absolute positional embeddings make a hard limit.
DEFAULT_MAX_LEN = 128


class SpecialIds:
    """
    The four special token ids this encoding depends on, read from the
    tokenizer rather than hardcoded.

    Raises:
        ValueError: If `<sep>` or `<ans>` is missing from the vocabulary —
            which would mean the tokenizer is not the Phase 1 one this
            project trained.
    """

    def __init__(self, sp):
        self.pad = sp.pad_id()
        self.bos = sp.bos_id()
        self.eos = sp.eos_id()
        self.sep = sp.piece_to_id("<sep>")
        self.ans = sp.piece_to_id("<ans>")
        unk = sp.unk_id()
        for name, tid in (("<sep>", self.sep), ("<ans>", self.ans)):
            if tid == unk or tid < 0:
                raise ValueError(
                    f"{name} is not a real token in this tokenizer (got id {tid}). "
                    "Phase 3's sequence format depends on the user-defined symbols "
                    "reserved when the Phase 1 tokenizers were trained."
                )


def encode_example(
    ex: Example, sp, ids: SpecialIds, max_len: int = DEFAULT_MAX_LEN
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Encode one example into (x, y) of length `max_len - 1`.

    Args:
        ex: The example to encode.
        sp: A loaded `SentencePieceProcessor` for this language.
        ids: Special token ids from the same tokenizer.
        max_len: Padded sequence length before the next-token shift.

    Returns:
        (x, y): `x` is the input token ids; `y` is the next-token targets
        with the prompt and all padding set to `IGNORE_INDEX`. Both have
        length `max_len - 1`.

    Raises:
        ValueError: If the example does not fit in `max_len`. Failing loudly
            is deliberate — silently truncating would cut off the answer and
            train the model on incomplete supervision.
    """
    p = sp.encode(ex.prompt, out_type=int)
    r = sp.encode(ex.rationale, out_type=int)
    a = sp.encode(ex.answer, out_type=int)

    tokens = [ids.bos] + p + [ids.sep] + r + [ids.ans] + a + [ids.eos]
    if len(tokens) > max_len:
        raise ValueError(
            f"Example {ex.uid} encodes to {len(tokens)} tokens, over max_len "
            f"{max_len}. Raise max_len (the model's ceiling is 256) or shorten "
            f"the templates."
        )

    # First supervised position in `tokens`: the token right after <sep>.
    first_supervised = 1 + len(p) + 1

    padded = tokens + [ids.pad] * (max_len - len(tokens))
    arr = np.array(padded, dtype=np.int64)
    x = arr[:-1].copy()
    y = arr[1:].copy()

    # y[i] predicts tokens[i+1]; supervise only where tokens[i+1] lies in the
    # completion span, i.e. i + 1 >= first_supervised and i + 1 < len(tokens).
    positions = np.arange(1, max_len)
    supervised = (positions >= first_supervised) & (positions < len(tokens))
    y[~supervised] = IGNORE_INDEX
    return x.astype(np.int32), y.astype(np.int32)


def encode_dataset(
    examples: Sequence[Example], sp, max_len: int = DEFAULT_MAX_LEN
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Encode a whole split.

    Args:
        examples: The examples to encode.
        sp: A loaded `SentencePieceProcessor`.
        max_len: Padded sequence length.

    Returns:
        (X, Y) arrays of shape (len(examples), max_len - 1).
    """
    ids = SpecialIds(sp)
    xs, ys = [], []
    for ex in examples:
        x, y = encode_example(ex, sp, ids, max_len)
        xs.append(x)
        ys.append(y)
    X = np.stack(xs)
    Y = np.stack(ys)
    supervised_frac = float((Y != IGNORE_INDEX).mean())
    logger.info(
        f"encoded {len(examples):,} examples -> {X.shape}; "
        f"{supervised_frac:.1%} of target positions supervised"
    )
    return X, Y


def encode_prompt(ex: Example, sp, ids: SpecialIds) -> List[int]:
    """
    The inference-time prefix: `<bos> {prompt} <sep>`. The model continues
    from here, producing a rationale, `<ans>`, and the answer.
    """
    return [ids.bos] + sp.encode(ex.prompt, out_type=int) + [ids.sep]
