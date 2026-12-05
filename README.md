# Learning how language models work, by building them

**Swayam Goyal** (2024111012), IIIT Hyderabad, Monsoon 2026

This semester I tried to understand language models from the ground up: train one myself, adapt it, give a model
access to documents, and then put one inside an agent. This repo collects that work for my Honours credits. It has
four projects, my notes on what I learned along the way, and the reading and discussions I took part in.

Each project folder has its own README with the setup and the exact commands to reproduce its results, plus a
written report.

| What | Where to start |
|---|---|
| Building small Punjabi and Sindhi language models from scratch | [report](punjabi%20sindhi%20language%20models%20from%20scratch/report/final_project_report.pdf) · [README](punjabi%20sindhi%20language%20models%20from%20scratch/README.md) |
| Adapting my Sindhi model with LoRA and DPO, and testing reasoning and LLM judges | [report](lora%20dpo%20and%20reasoning%20evaluation/report/report.pdf) · [README](lora%20dpo%20and%20reasoning%20evaluation/README.md) |
| Retrieval-augmented generation: does a re-ranker help? | [notebook](rag%20with%20cross%20encoder%20reranking/RAG_Baseline_vs_ReRanking.ipynb) · [README](rag%20with%20cross%20encoder%20reranking/README.md) |
| Stay on Task: can a small classifier keep an agent on track? (team project) | [report](stay%20on%20task%20correcting%20agent%20drift/final_report/Stay_On_Task_final_report.pdf) · [README](stay%20on%20task%20correcting%20agent%20drift/README.md) |
| What I learned: short notes on each topic, linked to these projects, plus my reading and discussions | [Markdown](learnings%20and%20reading/learnings.md) · [PDF](learnings%20and%20readings.pdf) |

---

## Punjabi and Sindhi language models from scratch

I picked one higher-resource language (Punjabi, Gurmukhi script) and one lower-resource language (Sindhi,
Perso-Arabic script) and did everything myself:

- **Data.** Collected and cleaned about 456M Punjabi and 582M Sindhi tokens, with 20 to 25% gathered by hand from
  books, poetry and news sites.
- **Tokenizers.** Trained SentencePiece tokenizers at 16k, 32k and 48k and compared them; I used 32k for both.
- **Model.** Wrote a GPT-style transformer from plain PyTorch layers (no ready-made transformer or HuggingFace model
  classes): 12 layers, 25.1M parameters. I pretrained one per language and evaluated perplexity, bits-per-byte,
  generated text and attention patterns.
- **Reasoning finetune.** Generated a synthetic reasoning dataset and finetuned both models. Exact match went from 0
  to 0.85 (Punjabi) and 0.87 (Sindhi) on familiar questions, but only 0.19 and 0.12 on unfamiliar ones, which taught
  me more than the high number did.
- **An experiment I liked.** I removed the positional embeddings entirely and perplexity got only 1.9% worse,
  because the causal mask already gives the model a sense of order.

The trained checkpoints are too large for GitHub; they are on Google Drive (links at the top of the project README).

## LoRA, DPO, reasoning and LLM judges

I went back to my Sindhi model to see how far small, cheap changes could take it, then tested reasoning on a real
instruction-tuned model.

- Wrote **LoRA** from scratch and compared ranks 1, 4 and 16 against full finetuning on three test sets (seen names,
  unseen names, unseen wording). Higher rank fit the training names better but generalised worse.
- Built 2,000 preference pairs and wrote **DPO** from scratch. It reached 100% preference accuracy on training data
  while test accuracy dropped, a clear case of optimising the wrong thing.
- Worked through the maths behind deduplication, data mixing, compute-optimal model size and LoRA memory.
- Wrote 20 Punjabi word problems, five of them with one word changed so the usual method gives the wrong answer, and
  compared direct answers, chain of thought and self-consistency. Then tested an LLM judge: it changed its verdict
  in 27% of pairs just from answer order and preferred the longer answer 77% of the time.

This builds on the Punjabi and Sindhi project. To rerun the LoRA and DPO part, put that project's Drive checkpoints back under
`sindhi/model/` in that folder and set `LMA_PROJECT_DIR` to it.

## Retrieval-augmented generation with re-ranking

Two RAG pipelines over a 260-page football rulebook (the IFAB Laws of the Game), with a local Qwen 2.5 7B model:
plain embedding search, and the same search followed by a cross-encoder re-ranker. The re-ranker rescued questions
worded differently from the rulebook. When I asked whether a player can "protect" the ball, and the rule says
"shield", the right passage moved from rank 10 to rank 1. It cost about 64 ms per query on a GPU. The notebook also
has a 40-question retrieval evaluation, latency measurements and a scaling test.

## Stay on Task (team project)

With Shuban Biswas, Ch Pavan Harshit and Aaditya Sharma. Small local agents drift off task, and a large judge model
checking every step is slow and expensive. We tested whether **Laya**, a 0.4B classifier we finetuned, could do
that job instead of a 9B reasoning judge, on 1,200 multi-turn tool-use tasks.

| | Laya (0.4B) | 9B judge |
|---|---|---|
| Tasks passed (no checker: 45.5%) | **49.2%** | 49.2% |
| Judge tokens per task | **0** | 52,672 |
| Seconds per task | **528** | 1,621 |

The small classifier matched the big judge at about a third of the time. My part: the human check of the model
annotations with Aaditya (labelling guides, blind samples, agreement scores); running the GPU experiments on the Ada
cluster, including the 1,200-task test runs with rollback and the done check; tuning the done-check threshold; and
rebuilding and fact-checking the report. The [phase plan](stay%20on%20task%20correcting%20agent%20drift/docs/phase_plan.md)
lists who did what.

## What I learned

[learnings.md](learnings%20and%20reading/learnings.md) ([PDF](learnings%20and%20readings.pdf)) is a short write-up of the
ideas that stuck with me. It covers what a language model really optimises, why data matters more than architecture,
tokenization, attention and the rest of the transformer block, linear attention, finetuning and alignment, Indian languages, evaluation, retrieval, reasoning and
agents, and for each topic where I ran into it in my own work.

## Reading and discussions

- I read **Inesh Dheer**'s (senior) paper *Reference or Model-Written Targets? Solution Hints and Independent
  Reasoning in Supervised Fine-Tuning* and tried to help him with his topic.
- I also read *All Prompts Are Created Equal?* (robustness of LLM judges, Findings of ACL 2026) and *MS-GLA:
  Multi-Scale Gated Linear Attention* (COLM 2026).
- I have been discussing ideas with **Inesh Dheer**, **Kallind Soni** and **Priyanshu Patel** on unconsciousness in AI,
  retrieval-augmented generation, the transformer architecture and other areas.

More in the last part of [learnings.md](learnings%20and%20reading/learnings.md#reading-and-discussions) (also in the [PDF](learnings%20and%20readings.pdf)).
