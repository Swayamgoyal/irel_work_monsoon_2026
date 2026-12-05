# LMA make-up mid-sem — Swayam Goyal (2024111012), Variant 2

Report: `report/report.pdf` (variant number on line 1).

## Setup
```bash
python -m venv .venv && .venv/Scripts/activate        # Linux/macOS: source .venv/bin/activate
pip install torch sentencepiece numpy pyyaml matplotlib transformers accelerate huggingface_hub
huggingface-cli login        # Part C2 only: google/gemma-2-2b-it is gated
```
Part A starts from the individual-project checkpoints. These are expected next to this folder in `../individual-project-Swayamgoyal/` (set `LMA_PROJECT_DIR` to override):
- `sindhi/model/checkpoints/best.pt` (Phase 2 pretrained)
- `sindhi/model/finetuned/best.pt` (Phase 3 full finetune)
- `sindhi/reasoning/data/*.jsonl` (Phase 3 data)

They are all on the project Drive. A5 also needs the Sindhi pretraining validation tokens at `data/pretrain_val/sindhi_val.bin` (the project's `val.bin`).

`common/` is an unmodified copy of the project's model, synthetic-data and evaluation code. `assets/` holds the Sindhi tokenizer and language spec.

## Part A — LoRA and DPO on Model L (Sindhi), run in this order
```bash
python partA/build_test_sets.py      # seen / unseen-entity / unseen-wording test sets -> data/test_sets/
python partA/eval_baselines.py       # pretrained + Phase 3 full-finetune scores
python partA/lora.py                 # A1: trainable-parameter counts + step-0 logit check
python partA/train_lora.py --lr_probe    # A2: LR choice on validation (r=4, 1 epoch)
python partA/train_lora.py --lr 3e-3     # A2: r = 1, 4, 16 + memory vs full finetuning
python partA/train_lora.py --lr 3e-3 --strict_ffn --ranks 16   # optional ablation: no <sep>/<ans> rows
python partA/build_pref_pairs.py     # A3: data/pref_pairs.jsonl (2,000 pairs)
python partA/dpo.py                  # A4: DPO beta = 0.1 and 1.0, figures/a4_dpo_margin.png
python partA/drift.py                # A5: pretraining-val perplexity
python partA/make_figures.py         # figures/a2_rank_sweep.png
```

## Part B — calculations
```bash
python partB/calculations.py         # every number in the written answers (partB/partB_answers.md)
```

## Part C — reasoning and judging (Qwen2.5-1.5B-Instruct, judge Gemma-2-2B-it)
```bash
python partC/make_c1_problems.py     # data/c1_problems.jsonl (20 Punjabi problems)
python partC/checker.py              # answer-checker self-tests (0.05 == 1/20 == 5E-02)
python partC/run_c1.py               # C1: direct / zero-shot CoT / self-consistency@5
python partC/sample_direct.py        # C2 helper: extra sampled direct answers
python partC/run_c2.py               # C2: judge both orders -> data/c2_pairs_with_verdicts.jsonl
```

## Outputs
| Path | Contents |
|---|---|
| `outputs/partA/*.json` | baselines, A1 counts, A2 sweep and memory, A4 DPO logs, A5 drift |
| `outputs/partC/` | C1 generations and results, C2 results |
| `data/pref_pairs.jsonl` | A3 preference pairs |
| `data/c1_problems.jsonl` | C1 problems |
| `data/c2_pairs_with_verdicts.jsonl` | C2 pairs with judge verdicts |
| `figures/` | report figures |
