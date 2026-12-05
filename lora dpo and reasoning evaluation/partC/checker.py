"""
C1 answer checker: decides whether a model's output gives the gold number.

Treats 0.05, 1/20 and 5E-02 (and ੦.੦੫ in Gurmukhi digits, \\frac{1}{20},
"1,200" with a thousands comma) as the same value: every candidate is turned
into an exact Fraction, then compared numerically.

Which number counts as "the answer"? In priority order:
    1. the last \\boxed{...}
    2. after the last answer marker (ਉੱਤਰ / Answer): the LAST number on the
       marker's line (or the first number after it, if that line has none)
    3. otherwise the last number in the whole output
so chain-of-thought working does not get mistaken for the answer.

Run:  python partC/checker.py      (runs the self-tests)
"""

import re
from fractions import Fraction

GURMUKHI_DIGITS = str.maketrans("੦੧੨੩੪੫੬੭੮੯", "0123456789")
NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
NUMBER_RE = re.compile(rf"({NUM})(?:\s*/\s*({NUM}))?")
MARKERS = ("ਉੱਤਰ", "ਜਵਾਬ", "answer", "Answer", "ANSWER")


def to_fraction(text: str):
    """'0.05' | '1/20' | '5E-02' -> Fraction(1, 20); None if not a number."""
    text = text.strip().translate(GURMUKHI_DIGITS).replace(",", "")
    m = NUMBER_RE.fullmatch(text)
    if not m:
        return None
    try:
        val = Fraction(m.group(1))
        if m.group(2):
            den = Fraction(m.group(2))
            if den == 0:
                return None
            val /= den
        return val
    except (ValueError, ZeroDivisionError):
        return None


def _numbers(text: str):
    text = text.translate(GURMUKHI_DIGITS)
    text = re.sub(r"\\[dt]?frac\{([^{}]+)\}\{([^{}]+)\}", r" \1/\2 ", text)
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)          # 1,200 -> 1200
    return [m.group(0) for m in NUMBER_RE.finditer(text)]


def extract_answer(output: str):
    """The Fraction the model committed to, or None."""
    boxed = re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", output)
    if boxed:
        nums = _numbers(boxed[-1])
        if nums:
            return to_fraction(nums[-1])
    cut = max((output.rfind(m) for m in MARKERS), default=-1)
    if cut >= 0:
        # the marker's own line; its LAST number is the result
        # ("ਉੱਤਰ: 90 + 60 = 150 ਰੁਪਏ" -> 150, not 90)
        line = output[cut:].split("\n")[0]
        nums = _numbers(line) or _numbers(output[cut:])
        if nums:
            return to_fraction(nums[-1] if _numbers(line) else nums[0])
    nums = _numbers(output)
    return to_fraction(nums[-1]) if nums else None


def same_value(a, b, rel_tol=1e-6) -> bool:
    if a is None or b is None:
        return False
    a, b = Fraction(a), Fraction(b)
    return abs(a - b) <= rel_tol * max(1, abs(b))


def is_correct(output: str, gold: str) -> bool:
    return same_value(extract_answer(output), to_fraction(gold))


def _self_test():
    g = "0.05"
    for s in ("0.05", "1/20", "5E-02", "5e-2", "੦.੦੫", "ਉੱਤਰ: 1/20 ਲੀਟਰ",
              r"so the answer is \boxed{\frac{1}{20}}", ".05", "0.050"):
        assert is_correct(s, g), s
    for s in ("0.5", "20", "1/2", "5"):
        assert not is_correct(s, g), s
    assert is_correct("2 ਹਫ਼ਤੇ = 14 ਦਿਨ, 14 x 25 = 350. ਉੱਤਰ: 350 ਰੁਪਏ", "350")
    assert is_correct("ਕੁੱਲ 1,200 ਲੀਟਰ / 40 = 30 ਮਿੰਟ", "30")
    assert is_correct("ਉੱਤਰ: ੧੯", "19")
    # found in real C1 output: the answer line shows its working
    assert is_correct("ਉੱਤਰ: 90 + 60 = 150 ਰੁਪਏ", "150")
    assert is_correct("ਉੱਤਰ:\n150", "150")
    assert extract_answer("no number here") is None
    print("checker self-tests passed: 0.05 == 1/20 == 5E-02 (and Gurmukhi / \\frac / \\boxed forms)")


if __name__ == "__main__":
    _self_test()
