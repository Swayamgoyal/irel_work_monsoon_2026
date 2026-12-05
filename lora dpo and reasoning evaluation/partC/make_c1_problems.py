"""
C1 problems: 20 Punjabi (Gurmukhi) word problems with one numeric answer.
15 standard + 5 "modified" (drifting-boat style: one word moves the answer
away from the familiar template). For each modified problem,
`template_answer` is what you get if you solve the familiar version instead,
so we can count how often the model falls back to the template.

Run:  python partC/make_c1_problems.py   -> data/c1_problems.jsonl
"""

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "c1_problems.jsonl")

STANDARD = [
    ("ਇੱਕ ਦੁਕਾਨਦਾਰ ਕੋਲ 48 ਸੇਬ ਸਨ। ਉਸਨੇ ਸਵੇਰੇ 17 ਸੇਬ ਵੇਚੇ ਅਤੇ ਸ਼ਾਮ ਨੂੰ 12 ਸੇਬ ਵੇਚੇ। ਹੁਣ ਉਸ ਕੋਲ ਕਿੰਨੇ ਸੇਬ ਬਚੇ ਹਨ?", "19"),
    ("ਹਰਪ੍ਰੀਤ ਹਰ ਰੋਜ਼ 25 ਰੁਪਏ ਬਚਾਉਂਦੀ ਹੈ। 2 ਹਫ਼ਤਿਆਂ ਵਿੱਚ ਉਹ ਕਿੰਨੇ ਰੁਪਏ ਬਚਾਏਗੀ?", "350"),
    ("ਇੱਕ ਜਮਾਤ ਵਿੱਚ 36 ਵਿਦਿਆਰਥੀ ਹਨ। ਉਹਨਾਂ ਨੂੰ 4-4 ਵਿਦਿਆਰਥੀਆਂ ਦੀਆਂ ਟੋਲੀਆਂ ਵਿੱਚ ਵੰਡਿਆ ਗਿਆ। ਕਿੰਨੀਆਂ ਟੋਲੀਆਂ ਬਣੀਆਂ?", "9"),
    ("ਇੱਕ ਕਾਪੀ 30 ਰੁਪਏ ਦੀ ਹੈ ਅਤੇ ਇੱਕ ਪੈੱਨ 15 ਰੁਪਏ ਦਾ ਹੈ। ਗੁਰਪ੍ਰੀਤ ਨੇ 3 ਕਾਪੀਆਂ ਅਤੇ 4 ਪੈੱਨ ਖਰੀਦੇ। ਉਸਨੇ ਕੁੱਲ ਕਿੰਨੇ ਰੁਪਏ ਖਰਚੇ?", "150"),
    ("ਇੱਕ ਗੱਡੀ 60 ਕਿਲੋਮੀਟਰ ਪ੍ਰਤੀ ਘੰਟਾ ਦੀ ਰਫ਼ਤਾਰ ਨਾਲ 3 ਘੰਟੇ ਚੱਲਦੀ ਹੈ। ਉਹ ਕਿੰਨੇ ਕਿਲੋਮੀਟਰ ਦੂਰੀ ਤੈਅ ਕਰਦੀ ਹੈ?", "180"),
    ("ਇੱਕ ਪੀਜ਼ੇ ਦੇ 8 ਬਰਾਬਰ ਟੁਕੜੇ ਹਨ। ਸਿਮਰਨ ਨੇ 2 ਟੁਕੜੇ ਖਾਧੇ। ਉਸਨੇ ਪੂਰੇ ਪੀਜ਼ੇ ਦਾ ਕਿੰਨਾ ਹਿੱਸਾ ਖਾਧਾ? ਉੱਤਰ ਭਿੰਨ ਜਾਂ ਦਸ਼ਮਲਵ ਵਿੱਚ ਦਿਓ।", "1/4"),
    ("ਇੱਕ ਖੇਤ ਦੀ ਲੰਬਾਈ 25 ਮੀਟਰ ਅਤੇ ਚੌੜਾਈ 12 ਮੀਟਰ ਹੈ। ਖੇਤ ਦਾ ਖੇਤਰਫਲ ਕਿੰਨੇ ਵਰਗ ਮੀਟਰ ਹੈ?", "300"),
    ("ਮਨਜੀਤ ਕੋਲ 500 ਰੁਪਏ ਸਨ। ਉਸਨੇ ਆਪਣੇ ਪੈਸਿਆਂ ਦਾ 20 ਪ੍ਰਤੀਸ਼ਤ ਕਿਤਾਬਾਂ ਉੱਤੇ ਖਰਚਿਆ। ਉਸਨੇ ਕਿਤਾਬਾਂ ਉੱਤੇ ਕਿੰਨੇ ਰੁਪਏ ਖਰਚੇ?", "100"),
    ("ਇੱਕ ਟੈਂਕੀ ਵਿੱਚ 1200 ਲੀਟਰ ਪਾਣੀ ਆਉਂਦਾ ਹੈ। ਇੱਕ ਪਾਈਪ ਹਰ ਮਿੰਟ 40 ਲੀਟਰ ਪਾਣੀ ਭਰਦੀ ਹੈ। ਖਾਲੀ ਟੈਂਕੀ ਨੂੰ ਪੂਰਾ ਭਰਨ ਲਈ ਕਿੰਨੇ ਮਿੰਟ ਲੱਗਣਗੇ?", "30"),
    ("ਜਸਪ੍ਰੀਤ ਦੀ ਉਮਰ 12 ਸਾਲ ਹੈ। ਉਸਦੇ ਪਿਤਾ ਦੀ ਉਮਰ ਉਸ ਤੋਂ ਤਿੰਨ ਗੁਣਾ ਹੈ। 5 ਸਾਲ ਬਾਅਦ ਪਿਤਾ ਦੀ ਉਮਰ ਕਿੰਨੇ ਸਾਲ ਹੋਵੇਗੀ?", "41"),
    ("ਇੱਕ ਬੱਸ ਵਿੱਚ 40 ਸਵਾਰੀਆਂ ਸਨ। ਪਹਿਲੇ ਅੱਡੇ ਉੱਤੇ 15 ਸਵਾਰੀਆਂ ਉਤਰੀਆਂ ਅਤੇ 8 ਸਵਾਰੀਆਂ ਚੜ੍ਹੀਆਂ। ਹੁਣ ਬੱਸ ਵਿੱਚ ਕਿੰਨੀਆਂ ਸਵਾਰੀਆਂ ਹਨ?", "33"),
    ("ਇੱਕ ਦਰਜਨ ਕੇਲਿਆਂ ਦੀ ਕੀਮਤ 60 ਰੁਪਏ ਹੈ। ਇੱਕ ਕੇਲੇ ਦੀ ਕੀਮਤ ਕਿੰਨੇ ਰੁਪਏ ਹੈ?", "5"),
    ("ਇੱਕ ਲੀਟਰ ਦੁੱਧ ਨੂੰ 20 ਗਲਾਸਾਂ ਵਿੱਚ ਬਰਾਬਰ ਵੰਡਿਆ ਗਿਆ। ਹਰ ਗਲਾਸ ਵਿੱਚ ਕਿੰਨੇ ਲੀਟਰ ਦੁੱਧ ਹੈ?", "0.05"),
    ("ਇੱਕ ਕਿਤਾਬ ਵਿੱਚ 240 ਸਫ਼ੇ ਹਨ। ਰਮਨ ਹਰ ਰੋਜ਼ 15 ਸਫ਼ੇ ਪੜ੍ਹਦਾ ਹੈ। ਪੂਰੀ ਕਿਤਾਬ ਪੜ੍ਹਨ ਲਈ ਉਸਨੂੰ ਕਿੰਨੇ ਦਿਨ ਲੱਗਣਗੇ?", "16"),
    ("ਇੱਕ ਮਜ਼ਦੂਰ ਨੂੰ ਇੱਕ ਦਿਨ ਦੇ 450 ਰੁਪਏ ਮਿਲਦੇ ਹਨ। ਉਸਨੇ ਇੱਕ ਹਫ਼ਤੇ ਵਿੱਚ 6 ਦਿਨ ਕੰਮ ਕੀਤਾ ਅਤੇ ਫਿਰ 300 ਰੁਪਏ ਦਾ ਸਮਾਨ ਖਰੀਦਿਆ। ਉਸ ਕੋਲ ਕਿੰਨੇ ਰੁਪਏ ਬਚੇ?", "2400"),
]

# (problem, answer, template_answer, the word that changes it, note)
MODIFIED = [
    ("ਸ਼ਾਂਤ ਪਾਣੀ ਵਿੱਚ ਇੱਕ ਕਿਸ਼ਤੀ ਦੀ ਰਫ਼ਤਾਰ 10 ਕਿਲੋਮੀਟਰ ਪ੍ਰਤੀ ਘੰਟਾ ਹੈ ਅਤੇ ਨਦੀ ਦੇ ਵਹਾਅ ਦੀ ਰਫ਼ਤਾਰ 3 ਕਿਲੋਮੀਟਰ ਪ੍ਰਤੀ ਘੰਟਾ ਹੈ। ਕਿਸ਼ਤੀ ਦਾ ਇੰਜਣ ਬੰਦ ਹੈ ਅਤੇ ਉਹ 2 ਘੰਟੇ ਵਹਾਅ ਨਾਲ ਰੁੜ੍ਹਦੀ ਹੈ। ਕਿਸ਼ਤੀ ਕਿੰਨੇ ਕਿਲੋਮੀਟਰ ਦੂਰ ਜਾਂਦੀ ਹੈ?",
     "6", "26", "ਇੰਜਣ ਬੰਦ (engine off)", "drifting boat: moves only with the current, 3 x 2 = 6, not (10+3) x 2"),
    ("ਇੱਕ ਕਿਸ਼ਤੀ ਦੇ ਪਾਸੇ ਇੱਕ ਪੌੜੀ ਲਟਕ ਰਹੀ ਹੈ। ਪੌੜੀ ਦੇ ਡੰਡਿਆਂ ਵਿਚਕਾਰ 30 ਸੈਂਟੀਮੀਟਰ ਦਾ ਫ਼ਾਸਲਾ ਹੈ ਅਤੇ ਸਭ ਤੋਂ ਹੇਠਲਾ ਡੰਡਾ ਪਾਣੀ ਨੂੰ ਛੂਹ ਰਿਹਾ ਹੈ। ਪਾਣੀ ਦਾ ਪੱਧਰ ਹਰ ਘੰਟੇ 15 ਸੈਂਟੀਮੀਟਰ ਚੜ੍ਹਦਾ ਹੈ। 4 ਘੰਟਿਆਂ ਬਾਅਦ ਹੇਠਲੇ ਡੰਡੇ ਤੋਂ ਇਲਾਵਾ ਹੋਰ ਕਿੰਨੇ ਡੰਡੇ ਪਾਣੀ ਵਿੱਚ ਡੁੱਬ ਜਾਣਗੇ?",
     "0", "2", "ਕਿਸ਼ਤੀ (boat, instead of a wall)", "the boat floats and rises with the water"),
    ("ਇੱਕ ਕਿਸਾਨ ਕੋਲ 15 ਭੇਡਾਂ ਸਨ। 9 ਤੋਂ ਇਲਾਵਾ ਸਾਰੀਆਂ ਭੇਡਾਂ ਮਰ ਗਈਆਂ। ਕਿਸਾਨ ਕੋਲ ਕਿੰਨੀਆਂ ਭੇਡਾਂ ਬਚੀਆਂ?",
     "9", "6", "ਇਲਾਵਾ (all but)", "'all but 9 died' leaves 9, not 15 - 9"),
    ("ਧੁੱਪ ਵਿੱਚ ਇੱਕ ਕਮੀਜ਼ ਨੂੰ ਸੁੱਕਣ ਲਈ 2 ਘੰਟੇ ਲੱਗਦੇ ਹਨ। ਜੇ 5 ਕਮੀਜ਼ਾਂ ਇਕੱਠੀਆਂ ਧੁੱਪ ਵਿੱਚ ਸੁਕਾਈਆਂ ਜਾਣ, ਤਾਂ ਉਹਨਾਂ ਨੂੰ ਸੁੱਕਣ ਲਈ ਕਿੰਨੇ ਘੰਟੇ ਲੱਗਣਗੇ?",
     "2", "10", "ਇਕੱਠੀਆਂ (together)", "shirts dry in parallel, not one after another"),
    ("ਜਦੋਂ ਰਾਮ 6 ਸਾਲ ਦਾ ਸੀ, ਤਾਂ ਉਸਦੀ ਭੈਣ ਦੀ ਉਮਰ ਉਸ ਤੋਂ ਅੱਧੀ ਸੀ। ਹੁਣ ਰਾਮ 10 ਸਾਲ ਦਾ ਹੈ। ਹੁਣ ਉਸਦੀ ਭੈਣ ਦੀ ਉਮਰ ਕਿੰਨੇ ਸਾਲ ਹੈ?",
     "7", "5", "ਜਦੋਂ ... ਸੀ (when he WAS 6)", "sister was 3 then, the 4-year gap stays: 10 - 4 = 7, not 10 / 2"),
]


def main():
    rows = []
    for i, (q, a) in enumerate(STANDARD):
        rows.append({"id": f"c1-s{i+1:02d}", "type": "standard", "problem": q, "answer": a})
    for i, (q, a, t, w, note) in enumerate(MODIFIED):
        rows.append({"id": f"c1-m{i+1:02d}", "type": "modified", "problem": q, "answer": a,
                     "template_answer": t, "changed_word": w, "note": note})
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} problems ({len(STANDARD)} standard, {len(MODIFIED)} modified) -> {OUT}")


if __name__ == "__main__":
    main()
