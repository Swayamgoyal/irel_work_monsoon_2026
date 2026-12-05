# Punjabi (Model H)

**Model H** — Punjabi (Gurmukhi script), higher-resource tier.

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
punjabi/
├── configs/
│   ├── phase1_config.yaml          # Record of Phase 1 corpus/tokenizer decisions
│   └── phase2_config.yaml          # Phase 2 architecture + training hyperparameters
├── data/
│   ├── final/                      # train.txt/val.txt/test.txt (gitignored) + .bin (gitignored)
│   │                                #   + split_metadata.json, bin_metadata.json (tracked)
│   └── stats/corpus_statistics.json  # Phase 1 corpus statistics (tracked)
├── tokenizer/
│   └── vocab/                      # Selected SentencePiece model: punjabi_sp_32000.{model,vocab}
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

* **Total Clean Documents**: `6,894,564`
* **Total Clean Characters**: `1,961,056,809` (~1.96 GB)
* **Estimated Clean Tokens**: `~456,478,327` (~456.5 Million tokens)
* **Manual Collection Ratio**: **`20.10%`** *(Meets $\ge 20\%$ requirement)*
* **Splits (80 / 10 / 10)**: Train 5,515,651 docs (~365.2M tokens) · Val 689,456 docs (~45.6M tokens) · Test 689,457 docs (~45.7M tokens)

| Model Prefix | Vocab Size | Fertility | UNK Rate | Chars/Token | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `punjabi_sp_16000` | 16,000 | 1.2592 | 0.0000% | 4.114 | Evaluated |
| **`punjabi_sp_32000`** | **32,000** | **1.2107** | **0.0000%** | **4.279** | 🌟 **Selected for Phase 2** |
| `punjabi_sp_48000` | 48,000 | 1.1918 | 0.0000% | 4.347 | Evaluated |

---

## 🧠 Phase 2 Summary (pretraining & evaluation)

~25.12M-parameter decoder-only Transformer (see root `README.md` for the
full architecture description), pretrained on Ada HPC to ~500M tokens.

* **Final validation loss**: 3.99 · **Perplexity**: 51.47 · **BPB**: 0.529
* **Best generation BLEU-4 (greedy)**: 3.67

Full results, tables, and discussion are in `report/phase2_report.pdf`.
Reproduction commands are in the root `README.md`.
