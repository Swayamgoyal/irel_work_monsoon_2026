# What I learned about language models this semester

**Swayam Goyal (2024111012), Monsoon 2026**

These are my notes on the ideas that stuck with me this semester. Most of them come from Prof. Vasudeva Varma's lectures, a few guest lectures and tutorials, and the papers we read. Just as much came from building the projects in this repo, so under each topic I've noted where I ran into the idea myself.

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

## 4. Inside the transformer

- RNNs squeeze a whole sentence into one vector and must run one step at a time. Attention removes both limits.
- Each token forms a query, a key and a value; attention is $\mathrm{softmax}(QK^\top/\sqrt{d})\,V$. Several heads learn different relations, residual connections keep the signal alive through depth, pre-norm trains more stably, and the feed-forward layer is where each token works on what it gathered.
- Attention has no sense of order, so position has to be added: sinusoidal, learned, or relative like RoPE and ALiBi. The decoder hides future tokens with a causal mask.

*Where I ran into it:* I wrote all of this from plain PyTorch layers (25.1M parameters). The surprise was my ablation: removing positional embeddings entirely cost only 1.9% perplexity, because the causal mask already leaks order.

## 5. Finetuning changes behaviour, not knowledge

- SFT is the same next-token loss counted only on the answer tokens. It reliably changes format, style and behaviour, but it does not add facts the base model lacks.
- Full finetuning with Adam needs about 16 bytes per parameter. LoRA freezes the weights and learns a small low-rank update $BA$, with $B$ starting at zero so training begins from the exact base model.
- A low training loss can hide a model that memorised names. Test on seen entities, unseen entities and unseen wording separately, because they fail independently.
- When there is no single right answer, you collect preferences instead. RLHF fits a reward model and keeps the policy on a KL leash; DPO skips the reward model and trains on the log-ratio to a frozen reference.

*Where I ran into it:* I wrote LoRA and DPO from scratch on my Sindhi model. Higher LoRA rank fit seen names better but generalised worse. DPO reached 100% preference accuracy on training data while test accuracy dropped, and every adaptation wrecked general perplexity because nothing anchored it.

## 6. Indian languages are not "one more language"

- One script can carry many languages, and one language can be written in many scripts, including romanised and code-mixed text. A single "Hindi score" hides all of this.
- Multilingual models share a fixed capacity, so one language's gain can be another's loss. Translated benchmarks and English-trained judges can make results look better than they are.
- Judge a model on its worst language and script, not on the average.

## 7. Evaluation is the hardest part to get right

- A model has no specification, so first say exactly what you measured: the model alone, or with the prompt, retrieval, tools and the agent loop.
- A benchmark score depends on the items, the prompt format, how answers are read, the scoring rule and how scores are averaged. The same models swapped ranks on MMLU depending only on how the answer was read.
- LLM judges favour the first answer, longer answers and their own family. Run both orders, and check the judge against human labels with Cohen's kappa.
- Start from real failures, compare against honest baselines, and write a claim that could be proven wrong.

*Where I ran into it:* when I tested a small judge model on my Punjabi problems, it changed its verdict in 27% of pairs just from answer order and preferred the longer answer 77% of the time. In the agent project we fixed every threshold before touching the test set.

## 8. Retrieve for knowledge, finetune for behaviour

- Models don't know private data, recent changes or rare facts, and they can't cite. RAG turns a closed-book exam into an open-book one.
- Keyword search (BM25) catches exact names and codes, embeddings catch paraphrases, and hybrid search plus a cross-encoder re-ranker gets both recall and precision.
- An English-only index can make Indian-language text unreachable. Grounded prompts need labelled passages, a citation rule and a "say you don't know" clause.
- Most failures happen even after the right passage was retrieved. Agentic and corrective RAG let the model decide when to search, at the cost of speed and repeatability.

*Where I ran into it:* in my RAG pipeline over the football rulebook, the re-ranker moved the right chunk from rank 10 to 1 when the question said "protect" and the rulebook said "shield". It cost about 64 ms per query.

## 9. Reasoning means spending more tokens

- A transformer does a fixed amount of work per token, so writing out intermediate steps is the only way to give it more computation at answer time.
- Chain of thought, self-consistency, tree of thought and self-refine all spend more tokens. Self-refine only works when something reliable can check the answer.
- Models often recite a familiar solution instead of reading the problem. Change one word ("the boat drifts") and strong models still give the textbook answer.
- Training for reasoning uses checkable rewards where possible. GRPO compares samples within a group instead of training a critic. More thinking only amplifies what pretraining already put in the model.

*Where I ran into it:* my Punjabi word problems with one changed word got the template answer from Qwen, and chain of thought tripled accuracy for ten times the tokens.

## 10. Agents: small errors add up

- Each pass of an act-observe loop can add a small mistake, so a long task fails unless something checks each step.

*Where I ran into it:* in our team's agent project, a 0.4B classifier, used as the step checker with rollback, matched a 9B reasoning judge (49.2% pass rate each) while using no judge tokens and running about three times faster.

## Sources

Lectures by Prof. Vasudeva Varma; guest lectures by Dr Vandan Mujadia (tokenization) and Dr Hrishikesh Terdalkar (multilingual and Indian language models); Kallind Soni's transformer tutorial; Ananth's RAG tutorial; Jurafsky and Martin, Chapter 3; Holtzman et al., *The Curious Case of Neural Text Degeneration*. Reading and discussions outside these are in `../reading-and-discussions/`.
