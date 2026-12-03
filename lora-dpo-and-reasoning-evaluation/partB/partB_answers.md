# Part B — Calculations and design (Variant 2)

All numbers are reproduced by `python partB/calculations.py`.

## B1. Near-duplicate detection (b = 50 bands, r = 2 rows)

Two documents with Jaccard similarity s agree on one MinHash row with probability s. A band of r rows matches with probability sʳ. They become candidates if **at least one** of the b bands matches:

  P(candidate) = 1 − (1 − sʳ)ᵇ

- **s = 0.8:** sʳ = 0.64 → 1 − 0.64 = 0.36 → 0.36⁵⁰ = 6.5 × 10⁻²³ → **P ≈ 1.0000**
- **s = 0.3:** sʳ = 0.09 → 1 − 0.09 = 0.91 → 0.91⁵⁰ = 0.00896 → **P = 0.9910**

**Threshold** (where the S-curve is steepest) ≈ (1/b)^(1/r) = (1/50)^(1/2) = **0.141**. The curve is very shallow with only r = 2: P(0.1) = 0.40, P(0.2) = 0.87.

**Would I use it for my low-resource corpus? No.** With a threshold of 0.14, almost every pair of documents that merely share topic words (s ≈ 0.3) becomes a candidate. The cost goes one of two ways:
- **If candidates are dropped without verification**, I throw away a large share of distinct, scarce Sindhi text. For a low-resource language, lost data is the most expensive error.
- **If every candidate is verified** with an exact Jaccard check, the number of candidate pairs explodes toward all-pairs, and LSH loses its point.

The same 100 hash functions arranged as b = 14, r = 7 give a threshold of 0.69, with P(0.8) = 0.96 and P(0.3) = 0.003: that is a near-duplicate filter. The cost on the *other* side is that a higher threshold lets some near-duplicates through. That means effectively repeated data (more epochs on those texts, more memorisation), but for a small corpus I'd accept that before deleting real text.

## B2. Mixing two languages (α = 0.7)

Phase 1 training-split token counts (`bin_metadata.json`): **Punjabi (H) n_H = 375,594,024**, **Sindhi (L) n_L = 532,508,949**, total 908,102,973.

**Sampling by size:** p_H = 375.6/908.1 = **0.414**, p_L = **0.586**.

**Temperature sampling:** qᵢ = nᵢ^α / Σⱼ nⱼ^α. n_H^0.7 = 1.005 × 10⁶, n_L^0.7 = 1.284 × 10⁶ → q_H = **0.439**, q_L = **0.561**. α < 1 flattens the distribution toward uniform: the L/H ratio shrinks from 1.418 to 1.418^0.7 = 1.277.

A twist worth stating: my "low-resource" Sindhi corpus is actually the **larger** one in tokens. So α = 0.7 moves share **toward Punjabi**, not toward Sindhi.

**500M-token budget:** Sindhi gets 0.561 × 500M = **280.4M tokens → 280.4/532.5 = 0.53 epochs** over the Model L corpus (by size: 293.2M → 0.55 epochs). Punjabi gets 219.6M → 0.58 epochs.

**Repetition.** Data-constrained scaling work (Muennighoff et al., 2023) finds that up to ~4 epochs of repeated data is almost as good as fresh data, and returns fall to near zero beyond ~16. At 0.53 epochs nothing is repeated, so the mix causes **no** repetition problem. The real cost is that each language gets only ~half the tokens it got when trained alone. In the project each model saw 500M tokens: 0.94 epochs for Sindhi, 1.33 for Punjabi.

**Was keeping them separate better? Yes, for this project.**
- The two languages use disjoint scripts (Gurmukhi vs. Perso-Arabic), so almost nothing transfers through shared subwords.
- A 25M-parameter model with one 32k vocabulary would have to split both its capacity and its vocabulary between two scripts. That gives worse fertility and fewer tokens per language.
- The project's purpose was to *compare* an H and an L model, which a shared model would confound.

A bilingual model only pays off when the languages share a script or vocabulary, or when one corpus is too small to train alone. Neither holds here.

## B3. Compute-optimal allocation (C = 6 × 10²⁰ FLOPs)

C ≈ 6ND and D = 20N → C = 120N² → N = √(C/120) = √(5 × 10¹⁸) = **2.24 × 10⁹ parameters**, D = 20N = **4.47 × 10¹⁰ tokens (≈ 44.7B)**. Check: 6 × 2.236e9 × 4.472e10 = 6.0 × 10²⁰ ✓.

**Colleague, 4× larger model at the same C:** N′ = 8.94 × 10⁹, so D′ = C/(6N′) = D/4 = **1.12 × 10¹⁰ tokens**, only 1.25 tokens per parameter.

In L(N, D) = L∞ + A/N^α + B/D^β:
- the **model term A/N^α gets better**: it is multiplied by 4^(−α)
- the **data term B/D^β gets worse**: it is multiplied by 4^β

With the Chinchilla fit (E = 1.69, A = 406.4, B = 410.7, α = 0.34, β = 0.28):

| | A/N^α | B/D^β | L |
|---|---|---|---|
| compute-optimal | 0.269 | 0.428 | **2.387** |
| 4× model | 0.168 (×0.62) | 0.631 (×1.47) | **2.489** |

The gain on the parameter term (−0.10) is smaller than the loss on the data term (+0.20). Under a fixed budget the loss is minimised when the two terms are balanced, and that balance gives ~20 tokens per parameter. The 4× model is badly **under-trained**, so the colleague is probably wrong. A bigger model only makes sense if inference cost doesn't matter and more compute is coming later.

## B4. LoRA and memory (3072 × 8192, r = 16; 1B model)

- LoRA trains A (r × k) and B (d × r): r(d + k) = 16 × (3072 + 8192) = 16 × 11,264 = **180,224 parameters**.
- The full update is d × k = **25,165,824**, so the share is 180,224 / 25,165,824 = **0.716%**.

**Why B = 0 and A ≠ 0.** With B = 0, the update BA = 0, so at step 0 the model equals the pretrained model exactly (I verify this bit-for-bit in Part A1). A is random, so the gradient ∂L/∂B = (∂L/∂h)(Ax)ᵀ is non-zero and B starts learning on step 1. A starts moving once B ≠ 0.

**If both start at zero:** ∂L/∂B ∝ Ax = 0 and ∂L/∂A ∝ Bᵀ(·) = 0. Both gradients are zero, so the adapter is stuck at a saddle point and never trains. If both were random, the model would start perturbed away from the pretrained function.

**Memory for a 1B model, fp32, before activations:**
- **Inference:** 10⁹ × 4 bytes = **4 GB** (3.73 GiB).
- **Full finetuning with Adam:** weights 4 + gradients 4 + Adam first moment 4 + Adam second moment 4 = **16 bytes/param → 16 GB** (14.9 GiB).

So training needs ~4× the memory of inference, before activations. LoRA removes almost all of the gradient and Adam terms: they exist only for A and B.

## B5. Loss masking (3 user turns, 3 assistant turns)

**Which tokens carry loss:** all tokens of **all three assistant turns**, including their end-of-turn tokens. That includes the middle turn asking for the order number. **No loss** on the system prompt or the three user turns. They are still inputs the model attends to, but the model should not be trained to *produce* user text: we don't want it imitating users, and user text is noisy and unvetted.

**Why the middle turn matters:** asking for missing information *is* correct assistant behaviour. If I score only the final assistant turn, the model never gets a gradient for asking clarifying questions. It **loses the behaviour of requesting missing information**, such as asking for the order number before acting. It then tends to answer immediately and invent order details. It also gets less supervision per conversation (one turn of signal instead of three) and learns less multi-turn consistency.

## B6. Picking an alignment method

**(i) Warmer Hindi support replies, 5,000 human preference pairs → DPO.**
- The data is already offline pairwise preferences, and "warmth" has no programmatic checker.
- DPO optimises directly on the pairs with a classification-style loss: no reward model, no sampling loop. It is cheap and stable at this data size.
- **Reward:** implicit. It is β · log(π(y|x)/π_ref(y|x)), the policy-to-reference log-ratio, and it is fit to the human preferences.

**(ii) Python functions that must pass a test file → GRPO** (PPO is the alternative).
- Correctness is **verifiable**: run the tests.
- On-policy RL lets the model learn from its own attempts, and GRPO samples a group of solutions per prompt and uses reward minus the group mean as the advantage. That means no value network, which halves the memory compared with PPO.
- **Reward:** the test runner, e.g. 1 if all tests pass (or the fraction passed), plus 0 for code that fails to compile.

**(iii) Marathi grade-school word problems with one numeric answer → GRPO.**
- Again a verifiable, binary outcome.
- GRPO's group baseline handles sparse 0/1 rewards well (this is the DeepSeekMath setup) and needs no preference labels.
- **Reward:** an answer checker that parses the final number and compares it to the gold answer numerically, the same kind of checker as in my Part C (0.05 = 1/20 = 5E-02). Optionally a small format reward for producing a parsable final answer.
