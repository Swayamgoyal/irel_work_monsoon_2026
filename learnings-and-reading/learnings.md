# What I learned about language models this semester

**Swayam Goyal (2024111012), Monsoon 2026**

These are my notes on the ideas that stuck with me this semester. Most of them come from Prof. Vasudeva Varma's lectures, a few guest lectures and tutorials, and the papers we read. Just as much came from building the projects in this repo, so under each topic I've noted where I ran into the idea myself. The last part covers the papers I read and the people I discussed ideas with.

## 1. A language model only predicts the next token

- Everything rests on one task: given some text, put a probability on every possible next token. The chain rule turns scoring a whole sentence into that same guess repeated.
- That one objective quietly forces many skills: grammar, word meaning, who "she" refers to, facts, arithmetic, other languages. None of them is taught on its own.
- n-gram models give an unseen phrase zero probability. Neural models share evidence through word vectors. Transformers look at the whole context at once, and that is what made scaling possible.
- To measure a model, ask how much probability it gave to what actually happened, not whether its top guess was right. Entropy is the floor no model can beat, cross-entropy is the cost of being wrong, and perplexity is $2^{\text{cross-entropy}}$: roughly how many words the model is torn between.
- A good perplexity does not mean good text. Greedy decoding falls into loops, and top-p sampling adapts to how sure the model is. Perplexity also can't catch a fluent but false sentence, or a test set that leaked into training.

*Where I ran into it:* I reported perplexity and bits-per-byte for my Punjabi and Sindhi models, and saw greedy decoding repeat itself in both.

## 2. Data decides more than the architecture

- Raw web text is mostly boilerplate, spam, near-duplicates, the wrong language and broken encoding. Often only about 12% of a download survives cleaning.
- Near-duplicates are found with shingles, MinHash and LSH bands: two documents with similarity $s$ become candidates with probability $1-(1-s^r)^b$. Test data has to be removed before training, because afterwards it can't be undone.
- When mixing languages, sampling in proportion to $n^\alpha$ stops the big language from drowning the small one. Up to about 4 epochs over the same data is almost as good as fresh data.
- With a low-resource language, every filter costs text you can't replace. Read what a filter throws away, and repair text rather than discard it.

*Where I ran into it:* collecting and cleaning about 456M Punjabi and 582M Sindhi tokens, and later working out LSH thresholds and the mixing ratio for these two languages by hand.

## 3. Tokenization causes a lot of "reasoning" bugs

- The model never sees letters. "strawberry" arrives as about three opaque ids, so counting its r's is impossible rather than hard. Digits grouped from the left break place value, and adding commas fixed most addition errors.
- BPE merges the most frequent pairs, WordPiece the most mutually dependent ones, and Unigram starts big and prunes. SentencePiece settings such as byte fallback matter as much as the algorithm.
- Per-token perplexity is not comparable across tokenizers. Bits-per-byte is.
- Indian scripts are the hardest case. The same sentence can cost several times more tokens in Tamil or Telugu than in English, which means less context, more compute and more cost.

*Where I ran into it:* training 16k, 32k and 48k SentencePiece tokenizers for both languages and comparing their fertility. I also found that one unnormalised Sindhi letter turned a common word into byte-fallback tokens.

## 4. Attention, piece by piece

- RNNs squeeze a whole sentence into one hidden vector, need one step per word (100 words means 100 steps, however many GPU cores you have), and lose distant words as gradients vanish. Attention removes all three limits.
- Each token makes a query (what am I looking for), a key (what do I offer) and a value (what actually gets passed on). Query-key dot products give scores, softmax turns them into weights, and the output is a weighted sum of values: $\mathrm{softmax}(QK^\top/\sqrt{d_k})\,V$. Dividing by $\sqrt{d_k}$ stops large dot products from pushing softmax into regions with tiny gradients.
- Query and key are separate projections because a single vector scored against itself would always match itself best. With two, a word can ask for one thing and advertise another.
- Stacking all tokens into matrices computes every pair at once as one $n \times n$ grid. That is why attention suits GPUs, and also why its cost grows with the square of the length (section 6).
- Masks decide who sees whom: everything (encoders like BERT), only the past (GPT-style decoders), or a prefix-LM mix that is bidirectional over the prompt and causal after it. The causal mask adds $-\infty$ before the softmax so future tokens get zero weight. It is only a training trick: at inference the future does not exist yet.
- Multi-head attention runs several smaller attentions side by side, each free to track something different such as syntax or what "it" refers to, then concatenates them and mixes them with $W_O$. In cross-attention the decoder asks the questions (Q) and the encoder holds the answers (K and V).

*Where I ran into it:* my model splits attention into 8 heads of 40 dimensions, and I tested the causal mask directly instead of trusting it. I also plotted attention heatmaps and measured each head's entropy and average attention distance, which is how I saw the model without positions shift its attention 7.7% closer to each token.

## 5. The rest of the transformer block

- Residual connections add each sub-layer's input back to its output, so the signal and the gradients survive through dozens of layers.
- Layer norm rescales each token's features to zero mean and unit variance, then learns its own scale and shift ($\gamma$, $\beta$). The 2017 model normalised after the residual (post-norm), which needs careful warmup. Modern models normalise before the sub-layer (pre-norm), which is stable from the start.
- The feed-forward layer projects each token to about 4 times the width, applies a nonlinearity and projects back. If attention is how tokens talk to each other, this is where each token thinks about what it heard.
- Attention has no sense of order: "the dog bit the man" and "the man bit the dog" look the same to it. Sinusoidal or learned positions are added to the embeddings, but they have nothing to offer past the trained length. Relative schemes like RoPE and ALiBi encode the distance between tokens instead.
- Training uses teacher forcing, feeding the true previous token so one early mistake does not snowball, and label smoothing keeps the model from becoming overconfident. During generation the KV cache keeps past keys and values so each new token only computes its own. Prompt caching does the same for a prompt shared across many requests.

*Where I ran into it:* my blocks are pre-norm with a GELU feed-forward exactly 4 times wider (320 to 1280), and the input and output embeddings share weights. Because my positions are learned only up to 256, generation has to drop everything older than the last 256 tokens. The surprise was my ablation: removing positional embeddings entirely cost only 1.9% perplexity, because the causal mask already leaks order.

## 6. Linear attention: back to a recurrence

- Softmax attention compares every token with every other, so compute grows with the square of the length, and the KV cache grows with every token generated.
- Linear attention replaces the softmax with a kernel, and then the whole computation can be rewritten as an RNN with a matrix-shaped state: $S_t = S_{t-1} + k_t^\top v_t$ and $o_t = q_t S_t$. Inference needs constant memory per step, and a chunkwise form still trains in parallel. RetNet and state-space models like Mamba belong to the same family.
- Plain linear attention never forgets anything. Gated Linear Attention (GLA) adds a forget gate that depends on the input, $S_t = \mathrm{Diag}(\alpha_t)\,S_{t-1} + k_t^\top v_t$, so the model chooses what to keep.
- What I found interesting is that this brings back the RNN's old problem: one fixed-size memory has to summarise the whole history, local syntax and long-range meaning together. MS-GLA splits the heads into groups that read the sequence at different time resolutions. Coarse groups see pooled spans of tokens and specialise in long-range structure, fine groups see single tokens, and a learned layer fuses them at each step. It reports up to 18.9% better results on recall-heavy tasks and 9.5% lower average perplexity than GLA at the same parameter count.

*Where I ran into it:* I have not implemented this myself; it comes from reading the MS-GLA paper (COLM 2026, co-authored by Prof. Varma). It ties back to my own model, whose fixed 256-token window and quadratic attention are exactly the limits this line of work is trying to remove.

## 7. Finetuning changes behaviour, not knowledge

- SFT is the same next-token loss counted only on the answer tokens. It reliably changes format, style and behaviour, but it does not add facts the base model lacks.
- Full finetuning with Adam needs about 16 bytes per parameter. LoRA freezes the weights and learns a small low-rank update $BA$, with $B$ starting at zero so training begins from the exact base model.
- A low training loss can hide a model that memorised names. Test on seen entities, unseen entities and unseen wording separately, because they fail independently.
- When there is no single right answer, you collect preferences instead. RLHF fits a reward model and keeps the policy on a KL leash; DPO skips the reward model and trains on the log-ratio to a frozen reference.

*Where I ran into it:* I wrote LoRA and DPO from scratch on my Sindhi model. Higher LoRA rank fit seen names better but generalised worse. DPO reached 100% preference accuracy on training data while test accuracy dropped, and every adaptation wrecked general perplexity because nothing anchored it.

## 8. Indian languages are not "one more language"

- One script can carry many languages, and one language can be written in many scripts, including romanised and code-mixed text. A single "Hindi score" hides all of this.
- Multilingual models share a fixed capacity, so one language's gain can be another's loss. Translated benchmarks and English-trained judges can make results look better than they are.
- Judge a model on its worst language and script, not on the average.

## 9. Evaluation is the hardest part to get right

- A model has no specification, so first say exactly what you measured: the model alone, or with the prompt, retrieval, tools and the agent loop.
- A benchmark score depends on the items, the prompt format, how answers are read, the scoring rule and how scores are averaged. The same models swapped ranks on MMLU depending only on how the answer was read.
- LLM judges favour the first answer, longer answers and their own family. Run both orders, and check the judge against human labels with Cohen's kappa.
- Start from real failures, compare against honest baselines, and write a claim that could be proven wrong.

*Where I ran into it:* when I tested a small judge model on my Punjabi problems, it changed its verdict in 27% of pairs just from answer order and preferred the longer answer 77% of the time. In the agent project we fixed every threshold before touching the test set.

## 10. Retrieve for knowledge, finetune for behaviour

- Models don't know private data, recent changes or rare facts, and they can't cite. RAG turns a closed-book exam into an open-book one.
- Keyword search (BM25) catches exact names and codes, embeddings catch paraphrases, and hybrid search plus a cross-encoder re-ranker gets both recall and precision.
- An English-only index can make Indian-language text unreachable. Grounded prompts need labelled passages, a citation rule and a "say you don't know" clause.
- Most failures happen even after the right passage was retrieved. Agentic and corrective RAG let the model decide when to search, at the cost of speed and repeatability.

*Where I ran into it:* in my RAG pipeline over the football rulebook, the re-ranker moved the right chunk from rank 10 to 1 when the question said "protect" and the rulebook said "shield". It cost about 64 ms per query.

## 11. Reasoning means spending more tokens

- A transformer does a fixed amount of work per token, so writing out intermediate steps is the only way to give it more computation at answer time.
- Chain of thought, self-consistency, tree of thought and self-refine all spend more tokens. Self-refine only works when something reliable can check the answer.
- Models often recite a familiar solution instead of reading the problem. Change one word ("the boat drifts") and strong models still give the textbook answer.
- Training for reasoning uses checkable rewards where possible. GRPO compares samples within a group instead of training a critic. More thinking only amplifies what pretraining already put in the model.

*Where I ran into it:* my Punjabi word problems with one changed word got the template answer from Qwen, and chain of thought tripled accuracy for ten times the tokens.

## 12. Agents: small errors add up

- Each pass of an act-observe loop can add a small mistake, so a long task fails unless something checks each step.

*Where I ran into it:* in our team's agent project, a 0.4B classifier, used as the step checker with rollback, matched a 9B reasoning judge (49.2% pass rate each) while using no judge tokens and running about three times faster.

## Reading and discussions

Some of what I learned this semester came from outside my own projects: from papers, and from discussions with Inesh Dheer, Kallind Soni and Priyanshu Patel.

### Inesh Dheer's paper

**Reference or Model-Written Targets? Solution Hints and Independent Reasoning in Supervised Fine-Tuning**

I read this paper and tried to help Inesh with his topic.

The paper looks at *scaffolds*. When a model is trained on reasoning problems it can't solve yet, a common trick is to show it the first part of the reference solution in the prompt. The hope is that what it learns with this help still works once the help is removed. The paper tests that hope carefully, with supervised fine-tuning where the problems, examples and training steps stay fixed and only the scaffold changes. It tries this on Qwen3, Gemma-3 and OLMo 3 base models.

For Qwen3 and OLMo 3, what the model is trained to imitate decides whether it gets better or worse without the scaffold. Training on the dataset's reference solutions made unguided accuracy drop, while training on model-written solutions that were checked to reach the right answer made it rise. With reference solutions, how long the scaffold stays during training decides how big the drop is. The lesson I took from it is to judge any "training with hints" method by how the model does without the hints.

The paper is under review, so I have only described it here and not included the PDF.

### Other papers I read

- **All Prompts Are Created Equal? Evaluating Robustness of LLM Judges Against Non-Adversarial Prompt Variations** (Savita Bhat and Vasudeva Varma, Findings of ACL 2026). The authors rephrase each judging prompt ten ways without changing its meaning and see whether eight LLM judges still agree with themselves, over about 115,000 evaluations. What decides robustness is mostly whether the thing being judged can be checked: 0.71 accuracy on factual attributes against 0.19 on subjective ones. Bigger models were not more robust. This matched what I saw when my own small judge flipped its verdict just because I swapped the order of two answers (section 9).
- **MS-GLA: Multi-Scale Gated Linear Attention for Addressing Representational Bottlenecks via Multi-Temporal Resolution** (Prasoon Dev, Anirudh Sankar and Vasudeva Varma, COLM 2026). What it does is in section 6. It was a good follow-up to the transformer architecture questions I had been discussing with Inesh and Kallind.

### Discussions with Inesh Dheer, Kallind Soni and Priyanshu Patel (MS)

Over the semester I have been discussing ideas with Inesh Dheer, Kallind Soni and Priyanshu Patel, mainly:

- unconsciousness in AI
- retrieval-augmented generation
- the transformer architecture
- other areas of language models

## Sources

Lectures by Prof. Vasudeva Varma; guest lectures by Dr Vandan Mujadia (tokenization) and Dr Hrishikesh Terdalkar (multilingual and Indian language models); Kallind Soni's transformer tutorial; Ananth's RAG tutorial; Jurafsky and Martin, Chapter 3; Holtzman et al., *The Curious Case of Neural Text Degeneration*; and the papers listed under Reading and discussions.
