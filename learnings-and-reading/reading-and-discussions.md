# Reading and discussions

Some of what I learned this semester came from outside my own projects: from papers, and from discussions with Inesh Dheer,
Kallind Soni and Priyanshu Patel.

## Inesh Dheer's paper

**Reference or Model-Written Targets? Solution Hints and Independent Reasoning in Supervised Fine-Tuning**

I read this paper and tried to help Inesh with his topic.

The paper looks at *scaffolds*. When a model is trained on reasoning problems it can't solve yet, a common trick is to
show it the first part of the reference solution in the prompt. The hope is that what it learns with this help still
works once the help is removed. The paper tests that hope carefully, with supervised fine-tuning where the problems,
examples and training steps stay fixed and only the scaffold changes. It tries this on Qwen3, Gemma-3 and OLMo 3 base
models.

For Qwen3 and OLMo 3, what the model is trained to imitate decides whether it gets better or worse without the
scaffold. Training on the dataset's reference solutions made unguided accuracy drop, while training on
model-written solutions that were checked to reach the right answer made it rise. With reference solutions, how
long the scaffold stays during training decides how big the drop is. The lesson I took from it is to judge any
"training with hints" method by how the model does without the hints.

The paper is under review, so I have only described it here and not included the PDF.

## Other papers I read

- **All Prompts Are Created Equal? Evaluating Robustness of LLM Judges Against Non-Adversarial Prompt Variations**
  (Savita Bhat and Vasudeva Varma, Findings of ACL 2026). The authors rephrase each judging prompt ten ways without
  changing its meaning and see whether eight LLM judges still agree with themselves, over about 115,000 evaluations.
  What decides robustness is mostly whether the thing being judged can be checked: 0.71 accuracy on factual
  attributes against 0.19 on subjective ones. Bigger models were not more robust. This matched what I saw when my own
  small judge flipped its verdict just because I swapped the order of two answers (see `lora-dpo-and-reasoning-evaluation`).
- **MS-GLA: Multi-Scale Gated Linear Attention for Addressing Representational Bottlenecks via Multi-Temporal
  Resolution** (Prasoon Dev, Anirudh Sankar and Vasudeva Varma, COLM 2026). Linear attention keeps a fixed-size memory
  that has to hold both nearby grammar and long-range meaning at one time scale. MS-GLA gives different heads
  different time scales and learns how to combine them, and reports up to 18.9% better recall and 9.5% lower
  perplexity than plain gated linear attention at the same size. It was a good follow-up to the transformer
  architecture questions I had been discussing with Inesh and Kallind.

## Discussions with Inesh Dheer, Kallind Soni and Priyanshu Patel (MS)

Over the semester I have been discussing ideas with Inesh Dheer, Kallind Soni and Priyanshu Patel, mainly:

- unconsciousness in AI
- retrieval-augmented generation
- the transformer architecture
- other areas of language models
