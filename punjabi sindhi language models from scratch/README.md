Google drive link (Phase 1 large artifacts)- https://drive.google.com/drive/folders/1iwIpOMYLj1wBJQM84bzFEnGTTxr0vq-K?usp=sharing

Google drive link (Phase 2 pretrained + Phase 3 finetuned checkpoints, Phase 3 reasoning train splits, bonus ablation checkpoint in `bonus/`)- https://drive.google.com/drive/folders/1tUcoG7bjv0iTyZfbWvo-pf74lbK0qgja?usp=sharing


# Building and Analyzing Monolingual Transformer LMs — Punjabi & Sindhi

> **Course:** Language Models and Agents — Monsoon 2026  
> **Project:** Individual Project — Monolingual Transformer LMs in Two Indian Languages  
> **Author:** Swayam Goyal  

---

## 📑 Report

**[`report/final_project_report.pdf`](report/final_project_report.pdf)** — one consolidated report for the whole project.

### Branches

`main` carries the **complete project** (all three phases plus the bonus)
with a single report. The per-phase branches are kept as submitted:
`phase-1`, `phase-2`, `phase-3`, and `bonus-ablation-no-pos-emb`.

---

## 🌟 Language Selection & Overview

| Model | Language | Script | Tier | Clean Corpus Size | Est. Token Count | Manual Token Ratio |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **Model H** | **Punjabi** (ਪੰਜਾਬੀ) | Gurmukhi | Higher-resource | 1.96 GB (6.89M lines) | **~456.5 Million** | **20.10%** ✅ |
| **Model L** | **Sindhi** (سنڌي) | Arabic / Perso-Arabic | Lower-resource | 2.42 GB (3.77M lines) | **~582.3 Million** | **25.11%** ✅ |

**Justification:**
- **Punjabi (Model H)** is spoken by ~125M+ native speakers globally. Its native Gurmukhi abugida script poses unique subword tokenization challenges. We built a 456.5M token clean corpus with 20.10% manual collection from Wikipedia dumps, Wikisource books, Kavita poetry archives, and news portals.
- **Sindhi (Model L)** is an officially listed low-resource language in the 8th Schedule. Its 52-letter extended Perso-Arabic alphabet contains unique implosive consonants (ٻ, ڄ, ڳ, ڱ, ڻ, ڌ, ڇ). We assembled a 582.3M token clean corpus with 25.11% manual collection.

---

## 📂 Repository Layout

This is the **`main` branch — the complete project**: Phase 1's
data-collection and tokenizer-training code, Phase 2's Transformer
implementation and pretraining, Phase 3's reasoning finetuning, and the bonus
positional-embedding ablation, all in one tree.

```
.
├── README.md                       # Top-level project documentation & reproduction guide
├── requirements.txt                # Python dependencies
├── common/                         # Shared Phase 2 implementation (see Phase 2 section below)
├── punjabi/                        # Model H — Punjabi (Gurmukhi)
│   ├── README.md                   # Punjabi module documentation
│   ├── configs/{phase1,phase2,phase3,ablation_nopos}_config.yaml
│   ├── data/                       # Phase 1 collection/preprocessing scripts; final/ split metadata; stats/
│   ├── tokenizer/                  # training + analysis code; vocab/punjabi_sp_{16000,32000,48000} (selected: 32000)
│   ├── model/, train/, eval/       # Phase 2 (see below)
│   ├── reasoning/, finetune/       # Phase 3 (see below)
│   ├── ablation/                   # Bonus ablation (Punjabi only)
├── sindhi/                         # Model L — Sindhi (Perso-Arabic), mirrors punjabi/ above (no ablation/)
├── scripts/                        # Phase 1 pipeline runners + Ada SLURM scripts (pretrain, finetune, ablation)
└── report/                         # final_project_report.pdf, figures/{punjabi,sindhi}/
```

---

## 📊 Tokenizer Benchmark Results

### Punjabi Tokenizers (Model H):
* `punjabi_sp_16000`: Vocab = 16,000 | Fertility = **1.2592** | UNK Rate = **0.0000%** | Chars/Token = **4.114**
* **`punjabi_sp_32000` (Selected)**: Vocab = 32,000 | Fertility = **1.2107** | UNK Rate = **0.0000%** | Chars/Token = **4.279**
* `punjabi_sp_48000`: Vocab = 48,000 | Fertility = **1.1918** | UNK Rate = **0.0000%** | Chars/Token = **4.347**

### Sindhi Tokenizers (Model L):
* `sindhi_sp_16000`: Vocab = 16,000 | Fertility = **1.1647** | UNK Rate = **0.0000%** | Chars/Token = **3.967**
* **`sindhi_sp_32000` (Selected)**: Vocab = 32,000 | Fertility = **1.1174** | UNK Rate = **0.0000%** | Chars/Token = **4.134**
* `sindhi_sp_48000`: Vocab = 48,000 | Fertility = **1.1017** | UNK Rate = **0.0000%** | Chars/Token = **4.193**

---

## 🧠 Phase 2 — Model Implementation, Pretraining & Evaluation

A decoder-only (GPT-style) Transformer, implemented from PyTorch primitives
only (`nn.Linear`/`nn.Embedding`/`nn.LayerNorm`/`nn.Dropout` — no
`nn.Transformer*`, no HuggingFace model classes, no pre-built attention),
trained independently for Punjabi (Model H) and Sindhi (Model L). Both
languages share the same architecture hyperparameters below (they happen to
both use a 32k-token vocabulary from Phase 1) but are trained completely
separately — separate weights, separate data, separate optimizer state.

**Architecture** (`common/model/`, shared class definitions — see that
package's docstring for why sharing *code* here doesn't compromise the two
languages' independence): `d_model=320, n_layer=12, n_head=8, d_ff=1280,
context_length=256, dropout=0.1`, learned absolute positional embeddings,
pre-norm blocks, GELU feed-forward, tied input/output embeddings. Exact
parameter count: **25,118,080 (~25.12M)**, verified by
`GPTLanguageModel.count_parameters()` at build time. Causal masking is
implemented from first principles and empirically verified — see
`common/tests/test_causal_mask.py` and each language's
`eval/results/attention_summary.json` (`causal_mask_verification` key).

**Repository additions for Phase 2:**
```
common/                      # Shared, language-agnostic implementation
├── model/                   # GPTConfig, CausalSelfAttention, TransformerBlock, GPTLanguageModel
├── data/                    # binarize.py (txt -> uint16 memmap .bin), loader.py (batch sampling)
├── train/                   # optim.py, schedule.py, checkpoint.py, trainer.py
├── eval/                    # perplexity.py, generate.py, text_metrics.py, attention_analysis.py
├── utils/                   # seed.py, logging_setup.py, device.py (hardware-adaptive precision)
└── tests/                   # test_causal_mask.py (spec-required empirical verification)

punjabi/  (and sindhi/, mirrored)
├── configs/phase2_config.yaml   # Architecture + training hyperparameters, data/checkpoint paths
├── model/gpt_model.py            # Re-exports common/model/ classes under this language's path
├── train/train.py                # CLI entry point (loads config, calls common.train.trainer.train)
├── train/logs/                   # loss_log.jsonl, loss_curve.png (written at train time)
├── eval/run_intrinsic_eval.py    # PPL / BPB on the held-out test split
├── eval/run_generation_eval.py   # Greedy + temperature generation, BLEU/chrF++/ROUGE-L, diversity
├── eval/run_attention_eval.py    # Attention heatmaps, entropy/distance summaries
└── eval/results/                 # JSON outputs from the three eval scripts above

report/figures/{punjabi,sindhi}/  # Attention heatmaps + entropy/distance summary plots
scripts/ada_train_{punjabi,sindhi}.sh   # SLURM sbatch scripts (Ada HPC, RTX 2080 Ti nodes)
```

### Reproduction Guide (Phase 2)

```bash
# 1. Install PyTorch (CUDA build matching your machine) + eval metric libs
pip install -r requirements.txt

# 2. Binarize each language's train/val/test splits into token-id .bin files
python -m common.data.binarize --language punjabi
python -m common.data.binarize --language sindhi

# 3. Verify the architecture (parameter count + empirical causal-mask check)
python -m common.tests.test_causal_mask

# 4. Pretrain (auto-resumes from the last checkpoint if interrupted/rerun;
#    pass --fresh to start over, --target_tokens to change the token budget)
python -m punjabi.train.train
python -m sindhi.train.train

# 5. Evaluate (each writes JSON results / figures under <language>/eval/results/
#    and report/figures/<language>/)
python -m punjabi.eval.run_intrinsic_eval
python -m punjabi.eval.run_generation_eval
python -m punjabi.eval.run_attention_eval
python -m sindhi.eval.run_intrinsic_eval
python -m sindhi.eval.run_generation_eval
python -m sindhi.eval.run_attention_eval
```

The real pretraining runs execute on IIIT's Ada HPC cluster (`ssh ada`,
SLURM) rather than a local machine — see `scripts/ada_train_punjabi.sh` /
`scripts/ada_train_sindhi.sh`, submitted via `sbatch`. Both jobs
auto-resume from their last checkpoint by design, so a job that is
preempted or hits its wall-time limit can simply be resubmitted with the
same command.

### Pretrained Checkpoints (Google Drive)

Both languages' final checkpoints (`best.pt`, the model actually evaluated
in `report/final_project_report.pdf`): **https://drive.google.com/drive/folders/1tUcoG7bjv0iTyZfbWvo-pf74lbK0qgja?usp=sharing**

---

## 🧩 Phase 3 — Synthetic Reasoning Data, Finetuning & Attention Comparison

Each model is finetuned **independently** on a synthetic comparative- and
transitive-reasoning dataset generated in **its own language**, starting from
its own Phase 2 checkpoint with its own tokenizer and vocabulary unchanged.
No finetuning data is shared and the languages are never mixed.

### Synthetic dataset

Generated programmatically so ground truth is known by construction — no
existing reasoning benchmark is used. Six task types:

| Task | Form | Answer |
| :--- | :--- | :--- |
| T1 | 2 entities, one premise, direct comparison | entity |
| T2 | 3-entity ordering chain → largest/smallest | entity |
| T3 | 3-entity chain → yes/no verification of the **non-adjacent** pair | label |
| T4 | explicit quantities for 2–3 entities | entity |
| T5 | two quantities → more / less / equal | label |
| T6 | 4-entity chain (test_ood only — depth generalization) | entity |

**Sizes** (per language): 30,000 train / 3,000 val / 3,000 test_iid /
3,000 test_ood. Longest sequence is 91 tokens, well inside the model's
256-token ceiling.
The two `train.jsonl` splits are on Google Drive (link at the top), not in
git; the val/test splits and `dataset_metadata.json` are in the repo, and
`python -m <language>.reasoning.generate` rebuilds all of them from the fixed
seed.

**Leakage control — four axes held out simultaneously in `test_ood`**, each
verified by an assertion at build time, not just claimed in prose:
entity names (disjoint pools), surface templates (`split: ood` variants),
one attribute dimension (`strength`), and chain depth 4 (T6). `test_iid`
shares train's pools but is deduplicated against it by exact prompt hash, so
it measures unseen *combinations* while `test_ood` measures unseen *surface
forms and dimensions*.

**Shortcut baselines are measured, not assumed.** Premise polarity ("A is
older than B" vs "B is younger than A") and premise order are randomized
independently, which makes the first-mentioned entity uninformative by
symmetry — measured first-mention rate on T1 is **0.4965** (Punjabi) /
**0.4985** (Sindhi). Label tasks are balanced by construction. All of this is
recorded in `{language}/reasoning/data/dataset_metadata.json`.

**Vocabulary was chosen against the Phase 1 artifacts, not by intuition.**
Every string must (a) encode with zero byte-fallback pieces under that
language's tokenizer — enforced as a hard build failure by
`common/synth/normalize.assert_tokenizer_clean()` — and (b) actually occur in
that language's Phase 1 corpus. Two consequences worth knowing:

- Sindhi "than" is spelled **`ڪان`, not `کان`**. Phase 1's `SINDHI_NORM_MAP`
  folds `ک`/`ك` into `ڪ`, so the ordinary spelling byte-falls-back to 4
  tokens where the normalized form is 1. The word appears in nearly every
  example.
- **Punjabi height was dropped**: `ਨਾਲੋਂ ਲੰਮਾ` occurs **0** times in the
  corpus. Age, weight, wealth and strength are all well attested and are
  used instead — and the same four are used for Sindhi, so the H-vs-L
  comparison is not confounded by task difficulty.
- Punjabi sentences end in `.` rather than the danda `।`, and questions in
  `.` rather than `?`, because neither character is in that 32k vocabulary
  (Phase 1's cleaning removed them). Sindhi's `؟` *is* present and is used.

### Finetuning

Sequence format, using the `<sep>`/`<ans>` symbols reserved back in Phase 1
(ids 4 and 6, never emitted by the pretraining corpus):

```
<bos> {prompt} <sep> {rationale} <ans> {answer} <eos>
|______ loss masked ______|______ supervised ______|
```

Hyperparameters: batch 32, 3 epochs (2,811 steps), `max_len` 128, AdamW
(β=0.9/0.95, wd 0.1 on ≥2-D params), linear warmup + cosine decay from
**3e-5 → 3e-6** (an order of magnitude below pretraining's 3e-4 — the model
is being adapted, not trained from scratch), grad clip 1.0, seed 42.
Checkpoints use the **same resume-capable format as pretraining**; model
selection is on validation *accuracy* rather than loss.

### Results

| | Punjabi (H) pre → fine | Sindhi (L) pre → fine |
| :--- | :---: | :---: |
| `test_iid` free-generation EM | 0.000 → **0.850** | 0.000 → **0.874** |
| `test_ood` free-generation EM | 0.000 → **0.188** | 0.000 → **0.122** |
| `test_iid` constrained rank | 0.411 → 0.451 | 0.393 → 0.465 |
| `test_ood` constrained rank | 0.357 → 0.370 | 0.363 → 0.383 |

Two metrics are reported because either alone misleads. Free-generation exact
match is the honest end-to-end number but scores a pretrained checkpoint a
meaningless 0% — it has never seen the `<ans>` format. Constrained ranking
scores every candidate answer under an **identical** prefix for both models,
so the pretrained baseline is measured fairly (0.41 / 0.39, not 0), answering
the question the comparison actually cares about: was the ordering relation
already latent before finetuning?

Per-task free-generation EM, finetuned:

| Split | T1 | T2 | T3 | T4 | T5 | T6 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Punjabi `test_iid` | 1.000 | 0.830 | **0.490** | 0.930 | 1.000 | — |
| Punjabi `test_ood` | 0.214 | 0.024 | 0.470 | 0.036 | 0.386 | 0.000 |
| Sindhi `test_iid` | 1.000 | 0.860 | **0.510** | 1.000 | 1.000 | — |
| Sindhi `test_ood` | 0.000 | 0.012 | 0.313 | 0.084 | 0.325 | 0.000 |

### Reproduction Guide (Phase 3)

```bash
# 1. Generate each language's synthetic dataset (deterministic given the seed)
python -m punjabi.reasoning.generate
python -m sindhi.reasoning.generate
python -m punjabi.reasoning.generate --sample 3   # preview without writing

# 2. Finetune from the Phase 2 checkpoint (auto-resumes; --fresh to restart)
python -m punjabi.finetune.finetune
python -m sindhi.finetune.finetune

# 3. Evaluate pretrained vs finetuned, both metrics, both test splits
python -m punjabi.eval.run_reasoning_eval
python -m sindhi.eval.run_reasoning_eval

# 4. Compare attention before/after finetuning on reasoning prompts
python -m punjabi.eval.run_attention_compare
python -m sindhi.eval.run_attention_compare
```

On Ada: `sbatch scripts/ada_finetune_{punjabi,sindhi}.sh`. Those scripts pin
`--constraint=2080ti` and run a CUDA preflight assertion — nodes without that
feature carry GPUs whose driver does not match this venv's PyTorch build and
fail with CUDA error 804, and without the assertion the job silently falls
back to CPU and trains ~40× slower.

---

## 🔬 Bonus — Ablation: Removing Positional Embeddings

> Also available on its own as the **`bonus-ablation-no-pos-emb`** branch,
> built on top of `phase-3`.

Punjabi (Model H) was pretrained a second time from scratch with the learned
positional embedding table removed, and the **full Phase 2 evaluation suite**
was run on the result. Everything else is held fixed — same corpus,
tokenizer, optimizer, schedule, seed, and ~500M-token budget — so every
difference is attributable to the missing position signal.

| | Standard | Ablated | Δ |
| :--- | ---: | ---: | ---: |
| Trainable parameters | 25,118,080 | **25,036,160** | −81,920 (= 256×320) |
| Best validation loss | 3.9731 | 3.9923 | +0.0192 nats |
| Test perplexity | **51.47** | **52.43** | +1.9% |
| Test bits-per-byte | 0.5293 | 0.5318 | +0.0025 |
| Greedy BLEU-4 | **3.67** | 3.20 | −0.47 |
| Greedy repetition rate | **0.5725** | 0.6032 | +0.0307 |
| Mean attention distance | 5.0393 | **4.6497** | **−7.7%** |

**The headline:** deleting the entire positional mechanism costs only ~1.9%
perplexity. The reason is that a decoder-only model without positional
embeddings is **not** permutation-invariant — the causal mask itself carries
position information. Measured directly: a single causal attention layer's
output at the *final* position is invariant to permuting the preceding
tokens (max |Δ| = 1.0e-07, numerical noise), but at a *middle* position it is
not (5.4e-01), because each position sees a different prefix. Stacking 12
layers lets order leak back in — the NoPE effect.

What the ablated model does instead is **reorganize**: mean attention
distance falls 7.7% as it leans harder on local context, while entropy also
falls slightly (−0.02), ruling out "it just gave up and spread attention
uniformly". Behaviourally the damage concentrates in greedy decoding, where
repetition rate *rises* — detecting "I already said this" is a
position-sensitive operation.

Full analysis: **`report/final_project_report.pdf`**.

```bash
# Pretrain the ablated model (~500M tokens; 2h11m on one RTX 2080 Ti)
python -m punjabi.ablation.train_nopos
#   on Ada:  sbatch scripts/ada_ablation_nopos.sh

# Full Phase 2 eval suite against it + standard-vs-ablated comparison
bash scripts/run_ablation_eval.sh
```

---

### Finetuned Checkpoints (Google Drive)

Both languages' Phase 3 finetuned `best.pt` — the models evaluated in
`report/final_project_report.pdf`: **https://drive.google.com/drive/folders/1tUcoG7bjv0iTyZfbWvo-pf74lbK0qgja?usp=sharing**

This is the **same Drive folder** as the Phase 2 pretrained checkpoints
above, so it holds all four checkpoints (2 pretrained + 2 finetuned). Note
that pretrained and finetuned checkpoints share the filename `best.pt`, so
they are distinguishable only by their subfolder or filename prefix in that
Drive folder — the phase a checkpoint belongs to can always be confirmed
from inside the file itself, since every checkpoint embeds its full resolved
training config (`train_config`) and step count, and only the Phase 3 ones
carry a `val_accuracy` field.

Locally these live at `punjabi/model/finetuned/best.pt` and
`sindhi/model/finetuned/best.pt` (gitignored; 301,612,246 bytes each).
