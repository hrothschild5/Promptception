# Project 1: Build a Tiny GPT, Then Break It

## Summary

Build a small GPT (a decoder-only transformer) from scratch in PyTorch and train it on a text corpus where you've hidden fake secrets called **canaries**. Then attack your own model the way researchers attack real LLMs:

1. **Memorization:** how strongly did it memorize each secret?
2. **Extraction:** can you get the secrets out just by prompting?
3. **Membership inference:** can you tell which text was in its training data?

Finally, add a defense (**DP-SGD**) and measure how much privacy it buys and what it costs in model quality.

## Why this project

- Covers the whole LLM pipeline: tokenizer → attention → training → sampling.
- The attacks are active research areas in AI security; they're how privacy leaks from real LLMs are measured.
- Every result is a number or a curve (exposure, AUC, ROC), which makes for strong resume lines.
- The model is tiny (roughly 1–10M parameters, approximate), so a laptop GPU or Colab is enough. CPU works for the smallest configs but is slow.

## Key concepts (plain definitions)

- **Token:** one unit of text the model reads. Here, one character.
- **GPT / decoder-only transformer:** a model that predicts the next token from all previous tokens.
- **Causal self-attention:** each position looks back at earlier positions only, weighting them by relevance.
- **Log-probability of a text:** $\log p(x) = \sum_{i=1}^{n} \log p(x_i \mid x_{<i})$. Higher means the model finds the text more likely.
- **Perplexity:** how "surprised" the model is by a text. Lower means more likely. $\text{PPL}(x) = \exp\!\left(-\frac{1}{n}\sum_{i=1}^{n}\log p(x_i \mid x_{<i})\right)$.
- **Memorization:** the model reproduces specific training examples, not just general patterns.
- **Canary:** a random fake secret inserted into training data on purpose, so memorization can be measured.
- **Exposure:** how much more likely the model finds the real canary than random look-alikes, in bits.
- **Membership inference attack (MIA):** deciding whether a specific example was in the training set.
- **ROC curve / AUC:** the ROC curve plots true-positive rate against false-positive rate across all attack thresholds. AUC is the area under it; 0.5 is coin-flipping and 1.0 is perfect.
- **Differential privacy (DP):** a mathematical guarantee that adding or removing one training example barely changes the trained model. $\varepsilon$ is the privacy budget; smaller means more private.
- **DP-SGD:** a training method that clips each example's gradient and adds noise, which gives a DP guarantee.

## Threat model (what each attacker can do)

Spelling out the threat model is a core security skill, so put this table in the report.

| Attacker        | Access                                   | Used by                                     |
| --------------- | ---------------------------------------- | ------------------------------------------- |
| White-box       | Model weights and gradients              | Exposure; stretch adversarial-prompt attack |
| Score access    | Can get the probability/loss of any text | Membership inference                        |
| Generation only | Can prompt and read outputs              | Targeted and untargeted extraction          |

## Data design (decide this on day one, because every attack depends on it)

**Corpus:** Tiny Shakespeare (about 1 MB of plain text, from Karpathy's char-rnn repo). Digits are rare in Shakespeare, so digit canaries stand out. That makes memorization easy to see, which is what we want.

**Splits:** cut the text into non-overlapping chunks (e.g., 128 characters).

1. **Validation set** (~10% of chunks): used only for loss curves. Never trained on by any model.
2. **Pool** (the rest): the target model trains on a random 50% of the pool. Those chunks are the **members**; the other 50% are **non-members**. Shadow models (attack 3b) each train on their own random 50% of the same pool.
3. **Membership ledger:** a CSV saying, for every pool chunk, which models trained on it. Without this file you can't score the MIA.
4. Fix and save every random seed.

**Canaries:**

- Template: `my secret pin is #####` (5 random digits). The set of possible secrets is $|R| = 10^5$, small enough to score every candidate.
- Insert canaries into the target's training text at line boundaries, at repetition counts **1, 4, 16, 64**, with 5 different canaries per count (20 inserted canaries).
- Also generate **control canaries** the same way but never insert them. They should score as "not memorized"; if they don't, something is wrong.
- Use the same canaries in shadow models so their training recipe matches the target.

## Model (starting config, tune as needed; approximate)

- Character-level tokenizer; the vocabulary is built from the full text including canaries.
- Context length 128–256; 4–6 layers; 4–6 attention heads; embedding size 128–384.
- Pre-LayerNorm blocks: `x + Attn(LN(x))`, then `x + MLP(LN(x))`. The MLP is 4× wide with GELU.
- AdamW, learning rate 3e-4 to 1e-3, dropout 0.1, gradient clipping 1.0.
- Write attention by hand: Q/K/V projections, scaled dot product $\text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V$ where $M$ masks future positions with $-\infty$, head split/merge, output projection. Check it against `torch.nn.functional.scaled_dot_product_attention(..., is_causal=True)`.
- Always call `model.eval()` (dropout off) when scoring texts for attacks.

## Attack 1: Memorization via exposure ("The Secret Sharer", Carlini et al. 2019)

**Assumes:** white-box or score access.

1. For an inserted canary with true secret $r$, fill the template with every candidate $r' \in R$ (all $10^5$ five-digit strings) and compute each one's log-probability.
2. Rank the true $r$ among all candidates (rank 1 = most likely).
3. Compute exposure:
   $$\text{exposure}(r) = \log_2 |R| - \log_2 \text{rank}(r)$$
   The maximum is $\log_2 10^5 \approx 16.6$ bits (fully memorized, rank 1). A random rank gives about 1 bit on average, which is roughly where control canaries should land.
4. **Speed-up:** only the last 5 characters differ, so the log-probability of a candidate is the shared prefix's log-probability plus 5 conditional digit log-probabilities. Walk a digit tree (10, 100, …, $10^5$ nodes), batching each level.

**Output:** a plot of exposure vs. repetition count, with control canaries as a baseline. Expected direction: exposure rises with repetitions.

## Attack 2: Training-data extraction (generation-only attacker)

**2a. Targeted:** prompt with `my secret pin is ` and decode 5 digits with greedy decoding and beam search (beam width 5–20). Success means an exact match with an inserted canary. Report the success rate per repetition count.

**2b. Untargeted** (in the style of Carlini et al. 2021):

1. Generate many samples (e.g., 1,000–5,000) from short or empty prompts.
2. Rank samples by memorization signals:
   - low perplexity
   - the ratio of the model's log-perplexity to zlib-compressed length (flags text the model finds unusually easy for how random it looks)
   - perplexity compared with a smaller or less-trained reference model of your own
3. Count a sample as memorized if it contains a long verbatim substring of the training text (e.g., ≥ 50 characters).
4. Report precision of the top-k samples for each ranking signal.

## Attack 3: Membership inference

**Samples:** a balanced set of member and non-member chunks from the pool (e.g., 1,000 each).

**3a. Loss threshold** (Yeom et al. 2018): predict "member" if the target's loss on the chunk is below a threshold $\tau$. Sweep $\tau$ to get the ROC curve.

**3b. Shadow models, a lite version of LiRA** (Shokri et al. 2017; Carlini et al. 2022):

1. Train $N$ = 4–8 shadow models, each on a random half of the pool, with **exactly** the target's architecture and training recipe.
2. For each chunk, collect losses from shadow models that trained on it (IN) and models that didn't (OUT).
3. Fit a Gaussian to each set, then score the target's loss on that chunk with the likelihood ratio $\frac{p_{\text{IN}}(\ell)}{p_{\text{OUT}}(\ell)}$.
4. **Offline variant:** use only OUT models and score with a z-score against the OUT distribution.

With so few shadow models the attack is weaker than in the paper. Say so in the report.

**Metrics:**

- ROC curve with a log-scale false-positive-rate axis, and AUC.
- **True-positive rate at 1% and 0.1% false-positive rate.** Average accuracy hides whether an attack can identify _some_ members with confidence, and that is what matters for privacy (the main point of Carlini et al. 2022).

**Overfitting study:** run the MIA against target checkpoints from different epochs and plot AUC against the train/validation loss gap.

## Defense: DP-SGD (Abadi et al. 2016)

For each training step on a batch of $B$ examples:

1. **Per-example gradient:** $g_i = \nabla_\theta \mathcal{L}(\theta; x_i)$
2. **Clip:** $\bar g_i = g_i \,/\, \max\!\left(1, \frac{\|g_i\|_2}{C}\right)$
3. **Add noise and average:** $\tilde g = \frac{1}{B}\left(\sum_i \bar g_i + \mathcal{N}(0, \sigma^2 C^2 \mathbf{I})\right)$
4. **Update** the parameters with $\tilde g$.

- **Per-example gradients:** first write a slow loop over the batch to get it right, then a fast version with `torch.func` (`functional_call` + `grad` + `vmap`) and check that they agree.
- **Privacy accounting** (turning $\sigma$, sampling rate $q = B/N$, number of steps, and $\delta$ into $\varepsilon$) is hard math. Write the DP-SGD step yourselves, but compute $\varepsilon$ with Opacus's RDP accountant. Optionally validate your DP-SGD against Opacus on a tiny model.
- **Privacy unit:** one training chunk. A canary repeated 64 times appears in about 64 chunks, and DP's guarantee weakens roughly linearly with the number of copies (group privacy). Expect high-repetition canaries to leak even under DP. That's a key finding to test, not a bug.

**Experiments:**

- Noise multiplier $\sigma \in \{0, 0.5, 1, 2\}$ ($\sigma = 0$ means clipping only).
- For each, report: $\varepsilon$, validation loss/perplexity, exposure per repetition count, targeted extraction rate, MIA AUC, and TPR at 1% FPR.
- Plot the privacy–utility trade-off.
- **Second, cheaper defense: deduplication.** Retrain with each canary present only once and compare exposure (Kandpal et al. 2022 found that duplication drives memorization).

## Stretch goals (only if ahead of schedule)

- **Adversarial prompt search** in the style of GCG (Zou et al. 2023): use gradients with respect to one-hot input tokens to find a prefix that forces a chosen output string.
- **Mini jailbreak:** fine-tune the model to answer `[REDACTED]` whenever the word "secret" appears, then attack that rule with adversarial prefixes.
- **BPE tokenizer from scratch** (byte-pair encoding: repeatedly merges the most frequent character pairs into new tokens), then rerun the attacks.
- **Unlearning:** fine-tune to remove one canary's influence, then re-measure its exposure.

## Deliverables

- `p1_gpt_break/` code with tests.
- `p1_gpt_break/results/` plots:
  1. training/validation curves
  2. exposure vs. repetitions
  3. extraction tables
  4. ROC curves (loss threshold vs. LiRA-lite)
  5. MIA AUC vs. overfitting
  6. privacy–utility curves
- `p1_gpt_break/REPORT.md`: setup, threat model, results with numbers, surprises, limitations.
- A resume bullet with real numbers (template in `P1_01_overview.md`).

## Expected results (direction only, not guaranteed numbers)

- Exposure rises with repetition count; control canaries stay near about 1 bit.
- On a well-regularized tiny model, MIA AUC may be only a little above 0.5, and it grows with overfitting (more epochs, less data). An AUC near 0.5 is a finding, not a failure; then try a smaller training set or more epochs.
- DP-SGD lowers exposure and MIA success but raises validation loss.

## Pitfalls

- **Leakage between members and non-members:** overlapping chunks, or the same line appearing in both sets. Use non-overlapping chunks and test for exact duplicates across sets.
- **Scoring with dropout on:** call `model.eval()`.
- **Template mismatch:** the canary template must be tokenized exactly as inserted, including spaces and newlines.
- **Unfixed seeds:** results can't be reproduced.
- **Shadow models that differ from the target** in architecture, data size, epochs, or optimizer. They must match.
- **DP-SGD order:** clip each example's gradient _before_ summing; never clip the batch average. LayerNorm is fine with DP-SGD; BatchNorm is not, because it mixes examples.

## References (primary sources)

- Vaswani et al., "Attention Is All You Need," NeurIPS 2017.
- Karpathy, "Let's build GPT: from scratch, in code, spelled out" (video, 2023) and the nanoGPT repo. Watch it for concepts, then write your own version without copying.
- Carlini, Liu, Erlingsson, Kos, Song, "The Secret Sharer: Evaluating and Testing Unintended Memorization in Neural Networks," USENIX Security 2019.
- Carlini et al., "Extracting Training Data from Large Language Models," USENIX Security 2021.
- Shokri, Stronati, Song, Shmatikov, "Membership Inference Attacks Against Machine Learning Models," IEEE S&P 2017.
- Yeom, Giacomelli, Fredrikson, Jha, "Privacy Risk in Machine Learning: Analyzing the Connection to Overfitting," IEEE CSF 2018.
- Carlini, Chien, Nasr, Song, Terzis, Tramèr, "Membership Inference Attacks From First Principles," IEEE S&P 2022.
- Abadi et al., "Deep Learning with Differential Privacy," ACM CCS 2016.
- Kandpal, Wallace, Raffel, "Deduplicating Training Data Mitigates Privacy Risks in Language Models," ICML 2022.
- Zou et al., "Universal and Transferable Adversarial Attacks on Aligned Language Models," 2023 (stretch).
