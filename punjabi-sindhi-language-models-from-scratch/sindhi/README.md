# Sindhi (Model L)

**Model L** — Sindhi (Perso-Arabic script), lower-resource tier.

> Phase 1's full data-collection/scraping/preprocessing/tokenizer-training
> pipeline (scripts + intermediate bookkeeping) lives on the `phase-1`
> branch. This `phase-2` branch keeps only what Phase 2 actually consumes:
> the final tokenizer, the corpus statistics that motivated its selection,
> and the train/val/test splits (as `.txt`, gitignored — regenerate via
> `phase-1`'s pipeline — plus the `.bin` files `common/data/binarize.py`
> produces from them for training/eval).

---

## 📂 Subdirectory Overview

```
sindhi/
├── configs/
│   ├── phase1_config.yaml          # Record of Phase 1 corpus/tokenizer decisions
│   └── phase2_config.yaml          # Phase 2 architecture + training hyperparameters
├── data/
│   ├── final/                      # train.txt/val.txt/test.txt (gitignored) + .bin (gitignored)
│   │                                #   + split_metadata.json, bin_metadata.json (tracked)
│   └── stats/corpus_statistics.json  # Phase 1 corpus statistics (tracked)
├── tokenizer/
│   └── vocab/                      # Selected SentencePiece model: sindhi_sp_32000.{model,vocab}
│                                    #   (16k/48k alternatives also kept for the benchmark record)
├── model/
│   ├── gpt_model.py                 # Re-exports common/model/ (see that package's docstring)
│   └── checkpoints/                  # best.pt/latest.pt (gitignored - see root README for the
│                                     #   Google Drive link)
├── train/
│   ├── train.py                      # Pretraining entry point
│   └── logs/                          # loss_log.jsonl, loss_curve.png, raw SLURM .out/.err
└── eval/
    ├── run_intrinsic_eval.py          # PPL / BPB
    ├── run_generation_eval.py          # BLEU-4 / chrF++ / ROUGE-L / diversity
    ├── run_attention_eval.py            # Heatmaps + entropy/distance summaries
    └── results/                          # JSON outputs of the three scripts above
```

---

## 📊 Phase 1 Summary (corpus & tokenizer selection)

* **Total Clean Documents**: `3,769,528`
* **Total Clean Characters**: `2,415,587,233` (~2.42 GB)
* **Estimated Clean Tokens**: `~582,349,863` (~582.3 Million tokens)
* **Manual Collection Ratio**: **`25.11%`** *(Meets $\ge 20\%$ requirement)*
* **Splits (80 / 10 / 10)**: Train 3,015,520 docs (~465.6M tokens) · Val 377,496 docs (~58.6M tokens) · Test 376,512 docs (~58.2M tokens)

| Model Prefix | Vocab Size | Fertility | UNK Rate | Chars/Token | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `sindhi_sp_16000` | 16,000 | 1.1647 | 0.0000% | 3.967 | Evaluated |
| **`sindhi_sp_32000`** | **32,000** | **1.1174** | **0.0000%** | **4.134** | 🌟 **Selected for Phase 2** |
| `sindhi_sp_48000` | 48,000 | 1.1017 | 0.0000% | 4.193 | Evaluated |

---

## 🧠 Phase 2 Summary (pretraining & evaluation)

~25.12M-parameter decoder-only Transformer (see root `README.md` for the
full architecture description), pretrained on Ada HPC to ~500M tokens.

* **Final validation loss**: 4.11 · **Perplexity**: 105.19 · **BPB**: 1.062
* **Best generation BLEU-4 (greedy)**: 1.53

Full results, tables, and discussion are in `report/phase2_report.pdf`.
Reproduction commands are in the root `README.md`.
