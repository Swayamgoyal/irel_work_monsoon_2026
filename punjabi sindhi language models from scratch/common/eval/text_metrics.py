"""
Generation-quality metrics: corpus-level BLEU-4, chrF++, ROUGE-L (text
level), plus Distinct-1/2 and repetition rate (SentencePiece-token level)
(Phase 2 spec section 2.3, "Generation quality").
=============================================================================
Why each metric is/isn't informative here (also discussed in the report):
    - BLEU-4 rewards exact n-gram overlap with a single reference. For
      open-ended generation (many plausible continuations exist) this is
      harsh and can under-reward fluent but differently-worded output;
      it's also brittle under SentencePiece subword fragmentation, so
      scoring is done on whitespace-tokenized decoded text via
      sacrebleu's 'intl' tokenizer (script-agnostic) rather than raw
      subword pieces.
    - chrF/chrF++ compares character n-grams, which is more forgiving of
      morphological variation and small spelling/segmentation differences
      — generally more informative than BLEU for morphologically rich,
      Indic scripts.
    - ROUGE-L (recall-oriented, longest common subsequence) is lenient
      about word order and rewards partial overlap, complementing BLEU's
      strictness.
    - Distinct-1/2 and repetition rate diagnose degenerate generation
      (repetition loops), which none of the reference-based metrics above
      directly detect.
"""

import re
from typing import List

import sacrebleu
from rouge_score import rouge_scorer


class _UnicodeWordTokenizer:
    """
    rouge_score's built-in default tokenizer matches tokens with the regex
    `[a-z0-9]+` — pure ASCII. For Gurmukhi or Perso-Arabic text this
    matches nothing at all, silently reducing every ROUGE-L score to 0
    regardless of actual overlap. Python's `\\w` is Unicode-aware by
    default (matches any script's letters/digits), so this drop-in
    tokenizer is passed to `RougeScorer` explicitly instead of relying on
    the default.
    """

    _WORD_RE = re.compile(r"\w+", re.UNICODE)

    def tokenize(self, text: str) -> List[str]:
        return self._WORD_RE.findall(text.lower())


_ROUGE_SCORER = rouge_scorer.RougeScorer(
    ["rougeL"], use_stemmer=False, tokenizer=_UnicodeWordTokenizer()
)  # stemming is meaningless for Gurmukhi/Perso-Arabic text, so it is
# explicitly disabled rather than left at rouge_score's English-Porter-
# stemmer default.


def compute_bleu(hypotheses: List[str], references: List[str]) -> float:
    """Corpus-level BLEU-4 (sacrebleu default n-gram order), 'intl' tokenizer (script-agnostic)."""
    bleu = sacrebleu.corpus_bleu(hypotheses, [references], tokenize="intl")
    return bleu.score


def compute_chrf(hypotheses: List[str], references: List[str]) -> float:
    """Corpus-level chrF++ (character n-grams + up to word bigrams, word_order=2)."""
    chrf = sacrebleu.CHRF(word_order=2)
    return chrf.corpus_score(hypotheses, [references]).score


def compute_rouge_l(hypotheses: List[str], references: List[str]) -> float:
    """Mean ROUGE-L F-measure over all (hypothesis, reference) pairs."""
    scores = [
        _ROUGE_SCORER.score(ref, hyp)["rougeL"].fmeasure
        for hyp, ref in zip(hypotheses, references)
    ]
    return sum(scores) / len(scores) if scores else 0.0


def distinct_n(token_id_lists: List[List[int]], n: int) -> float:
    """
    Distinct-n: fraction of unique n-grams (of token ids) over all n-grams
    across the pooled set of generations, at the SentencePiece-token level
    — a standard diversity diagnostic (higher = more lexically varied).
    """
    all_ngrams = []
    for ids in token_id_lists:
        all_ngrams.extend(tuple(ids[i:i + n]) for i in range(len(ids) - n + 1))
    if not all_ngrams:
        return 0.0
    return len(set(all_ngrams)) / len(all_ngrams)


def repetition_rate(token_id_lists: List[List[int]], n: int = 4) -> float:
    """
    Repetition rate: 1 - distinct_n, at n=4 by default — the fraction of
    generated n-grams that are repeats of an n-gram seen elsewhere in the
    pooled generations. Higher means more repetitive/degenerate output.
    """
    return 1.0 - distinct_n(token_id_lists, n)
