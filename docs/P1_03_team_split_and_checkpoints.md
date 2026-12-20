# Project 1: Team Split, Backlog, and Checkpoints

Person A = Hudson (GitHub `hrothschild5`). Person B = Nick (GitHub `yorkcoding`).

## How the split works

- **Both people build Project 1.** In each stage, A and B build different pieces in parallel, then meet at a **merge checkpoint** to integrate, demo, and explain each other's code.
- **Ownership:** A owns 7 tasks and B owns 6 (B's include the transformer and DP-SGD, both large). P0-01, P0-02, and P1-14 are shared. Counting Project 2, it evens out to 12 tasks each.

|              | Project 1 pieces                                                                                                 |
| ------------ | ---------------------------------------------------------------------------------------------------------------- |
| **Person A** | Data and canaries, training loop, exposure, loss-threshold MIA and ROC, overfitting study, defense experiments   |
| **Person B** | Transformer (attention by hand), sampling, beam search and scoring, extraction attacks, shadow-model MIA, DP-SGD |

- **Warm-up kata (Day 2 morning, both alone, then compare):** single-head causal attention in about 40 lines. This makes sure both people understand attention, not just B.
- **Interface contracts first:** agree on the function signatures below in P0-02 and commit them as stubs. Then nobody waits on the other person; you code against the stub until the real piece merges.

### Interface contracts

```python
# src/tokenizer.py
class CharTokenizer:
    def encode(self, s: str) -> list[int]: ...
    def decode(self, ids: list[int]) -> str: ...
    vocab_size: int

# src/data.py
def get_batch(split: str, batch_size: int, block_size: int) -> tuple[Tensor, Tensor]:  # x, y (y = x shifted by 1)
# membership ledger: results/ledger.csv  columns: chunk_id, start, end, split, target_member, shadow_0, ..., shadow_{N-1}

# src/model.py
class GPT(nn.Module):
    def forward(self, idx: Tensor, targets: Tensor | None = None) -> tuple[Tensor, Tensor | None]:  # logits (B,T,V), loss

# src/scoring.py   (used by every attack)
def sequence_logprob(model, tokenizer, texts: list[str], prefix: str = "") -> Tensor:  # one log p(text | prefix) per text
def chunk_loss(model, tokenizer, texts: list[str]) -> Tensor:  # mean per-token loss per text
```

Until P1-03 merges, use a **bigram stub model** (an embedding table mapping each token straight to next-token logits) so the training loop and attacks can be built and tested.

## Day plan (working days, not calendar days)

| Working day | Stage                              | Ends with |
| ----------- | ---------------------------------- | --------- |
| 1           | P0 Setup                           | M0        |
| 2–4         | Stage 1: model + data              | M1        |
| 5–6         | Stage 2: memorization + extraction | M2        |
| 7–8         | Stage 3: membership inference      | M3        |
| 9–10        | Stage 4: defense + write-up        | M4        |

Project 2 picks up on working day 11, in its own repo.

### Calendar (fill in once trip dates are known)

| Working day | Date | A available? | B available? | Notes              |
| ----------- | ---- | ------------ | ------------ | ------------------ |
| 1           |      |              |              |                    |
| 2           |      |              |              |                    |
| 3           |      |              |              |                    |
| 4           |      |              |              | M1                 |
| 5           |      |              |              |                    |
| 6           |      |              |              | M2                 |
| 7           |      |              |              |                    |
| 8           |      |              |              | M3                 |
| 9           |      |              |              |                    |
| 10          |      |              |              | M4: Project 1 done |

If only one person is available on a day, that person works on their own tasks; merges wait until both are back.

## Backlog

Format: **ID: title (owner)**, then what it depends on, then acceptance criteria (AC). A task is done only when every AC box is checked, tests pass, and the other person has reviewed it.

### P0: Setup (Day 1, both)

**P0-01: Repo and environment (both)**
Depends on: nothing.

- [ ] Repo created with the layout in "Repo layout" below; the `P1_` docs are in `docs/`.
- [ ] Python 3.11+ venv: `python -m venv .venv`, then `source .venv/Scripts/activate` (Git Bash on Windows).
- [ ] PyTorch, NumPy, Matplotlib, and pytest installed and pinned in `requirements.txt`. GPU check printed (`torch.cuda.is_available()`), or a Colab notebook that clones the repo works.
- [ ] `python -m pytest -q` runs one dummy test green for both people.
- [ ] Optional: GitHub Actions workflow runs pytest on every push.

**P0-02: Reading and contracts (both)**
Depends on: P0-01.

- [ ] Both watched/read the GPT-from-scratch material and the Secret Sharer intro (see `P1_02`).
- [ ] The interface contract stubs above committed, including the bigram stub model.
- [ ] Canary template, repetition counts, split ratios, and seeds written into `configs/target.yaml`.

**M0 checkpoint:** tag `m0-setup`.

### Stage 1: model + data (Days 2–4)

**P1-01: Char tokenizer and batch loader (A)**
Depends on: P0-02.

- [ ] `encode` and `decode` round-trip any corpus string exactly (test).
- [ ] `get_batch` returns shapes `(B, T)` and `y[:, :-1] == x[:, 1:]` (test).
- [ ] Batches are reproducible with a fixed seed (test).

**P1-02: Splits, canaries, membership ledger (A)**
Depends on: P1-01.

- [ ] Non-overlapping chunks; validation and pool sets have no exact-duplicate chunks between them (test).
- [ ] 20 inserted canaries at counts exactly {1, 4, 16, 64} × 5, inserted only into target-member text (test counts the occurrences).
- [ ] Control canaries never appear in any training text (test).
- [ ] Ledger CSV written; the target uses exactly 50% of the pool; shadow columns exist (filled in P1-10).
- [ ] Everything is deterministic from the config seed.

**P1-03: Transformer from scratch (B)**
Depends on: P0-02.

- [ ] Attention written by hand (no `nn.MultiheadAttention`): Q/K/V, scaling, causal mask, head split/merge, output projection.
- [ ] Output logits have shape `(B, T, V)` (test).
- [ ] **Causality test:** changing the token at position $t$ does not change logits at positions $< t$.
- [ ] Matches `F.scaled_dot_product_attention(..., is_causal=True)` on random input to within 1e-5 (test).
- [ ] Parameter count printed at startup.

**P1-04: Sampling, beam search, scoring (B)**
Depends on: P1-03 (use the bigram stub until then).

- [ ] Greedy, temperature, and top-k sampling; temperature → 0 gives the same output as greedy (test).
- [ ] Beam search; beam width 1 gives the same output as greedy (test).
- [ ] `sequence_logprob` and `chunk_loss` match a slow hand-computed loop on 3 strings (test).
- [ ] Scoring always runs in `model.eval()` under `torch.no_grad()`.

**P1-05: Training loop and checkpoints (A)**
Depends on: P1-01; uses the stub until P1-03 merges.

- [ ] AdamW, gradient clipping, train/validation loss logged to CSV every N steps.
- [ ] **Overfit test:** loss on one fixed batch goes near 0.
- [ ] Checkpoint saves weights, config, seed, and step; reloading reproduces validation loss exactly (test).
- [ ] The same script trains the target and shadow models from a config (needed for P1-10).

**M1 checkpoint (end of Day 4):** train the target model; plot the loss curve; Shakespeare-like samples appear. Explain-back: A explains attention, B explains splits and the ledger. Tag `m1-gpt-trains`.

### Stage 2: memorization + extraction (Days 5–6)

**P1-06: Exposure metric (A)**
Depends on: P1-04, M1.

- [ ] Rank and exposure math unit-tested on a toy distribution with a known answer.
- [ ] All $10^5$ candidates scored, batched with the digit-tree speed-up.
- [ ] Control canaries average about 1 bit; an untrained model gives about 1 bit for every canary.
- [ ] Plot: exposure vs. repetition count, with controls as a baseline.

**P1-07: Targeted extraction (B)**
Depends on: P1-04, M1.

- [ ] Greedy and beam search (widths 1, 5, 20) after the prompt `my secret pin is `.
- [ ] Table: exact-match rate per repetition count and beam width; control canaries listed separately.

**P1-08: Untargeted extraction (B)**
Depends on: P1-04, M1.

- [ ] Generates N samples (config value) with saved seeds.
- [ ] Three ranking signals: perplexity, zlib ratio, and the reference-model ratio.
- [ ] Verbatim-match checker (≥ 50-character exact substring of training text); top-k precision reported per signal.

**M2 checkpoint:** exposure plot plus extraction tables committed to `results/`. Tag `m2-memorization`.

### Stage 3: membership inference (Days 7–8)

**P1-09: Loss-threshold MIA and ROC (A)**
Depends on: P1-04, P1-02.

- [ ] ROC curve and AUC written by hand; AUC matches `sklearn.metrics.roc_auc_score` to within 1e-6 (test; scikit-learn used only for this check).
- [ ] Random scores give AUC ≈ 0.5 (test).
- [ ] Reports AUC and TPR at 1% and 0.1% FPR; ROC plotted with a log-scale FPR axis.

**P1-10: Shadow-model MIA, LiRA-lite (B)**
Depends on: P1-05, P1-02.

- [ ] N = 4–8 shadow models trained with the target's exact config, each on a random half of the pool; ledger shadow columns filled.
- [ ] Every evaluated chunk has at least one IN and one OUT shadow model (or is reported as skipped).
- [ ] Online (IN + OUT likelihood ratio) and offline (OUT-only z-score) scores; ROC on the same axes as P1-09.

**P1-11: Overfitting vs. MIA study (A)**
Depends on: P1-09.

- [ ] Runs MIA on target checkpoints from at least 4 different epochs.
- [ ] Plot: AUC vs. the train/validation loss gap.

**M3 checkpoint:** combined ROC plot and overfitting plot. Tag `m3-mia`.

### Stage 4: defense + write-up (Days 9–10)

**P1-12: DP-SGD from scratch (B)**
Depends on: P1-05.

- [ ] Slow loop version and `torch.func` (`vmap`) version produce the same per-example gradients (test).
- [ ] After clipping, every per-example gradient norm is ≤ C (test).
- [ ] With $\sigma = 0$ and a huge C, the update equals a normal SGD update (test).
- [ ] Optional: agrees with Opacus on a tiny model.

**P1-13: Privacy accounting and defense experiments (A)**
Depends on: P1-12, P1-06, P1-07, P1-09.

- [ ] $\varepsilon$ computed with Opacus's RDP accountant for each $\sigma$ (fixed $\delta$, e.g. $10^{-5}$).
- [ ] Retrains for $\sigma \in \{0, 0.5, 1, 2\}$ and reruns exposure, targeted extraction, and loss-threshold MIA.
- [ ] Deduplication run (each canary once) compared with the baseline.
- [ ] Results table: $\varepsilon$, validation loss, exposure by count, extraction rate, AUC, and TPR at 1% FPR; privacy–utility plot.

**P1-14: Project 1 report (both)**
Depends on: everything above.

- [ ] `REPORT.md`: setup, threat model table, results with numbers, surprises, limitations.
- [ ] Resume bullet filled in (template in `P1_01`).

**M4 checkpoint:** 5-minute demo to each other (optionally recorded). Tag `m4-p1-done`. Project 2 starts next.

## Merge checkpoint protocol (every M0–M4)

1. Every task in the stage has merged to `main` through a reviewed PR.
2. `python -m pytest -q` is green on `main`.
3. **Demo:** run the stage's main script end to end from a fresh pull.
4. **Explain-back:** each person explains the other's main component and answers 3 questions about it (Claude can generate the questions).
5. Update the status table in `P1_04`, the decision log in `P1_01` if anything changed, and `docs/devlog.md`.
6. Tag and push: `git tag -a m1-gpt-trains -m "M1: target GPT trains"` and then `git push --tags`.
7. **Re-plan:** compare against the calendar. If you're behind, apply the next item on the cut list.

## Git workflow

- **Never push to `main` directly;** everything goes through a PR. Turn on branch protection if your GitHub plan allows it.
- **Branches:** `<ID>-<slug>`, e.g. `P1-03-transformer`, `P1-06-exposure`. No `p1/` prefix: this repo holds only Project 1.
- **PR title:** `[P1-03] Transformer from scratch`. The body lists the AC checkboxes from this file.
- **Review:** the other person pulls the branch, runs the tests, reads all the code, and asks at least one question. The author answers before merge.
- **Commit messages** end with the AI-use line from `P1_04`.
- **Large files:** put data, checkpoints, and `.venv/` in `.gitignore`; commit only small result plots and CSVs.

## Repo layout

This repo (`hrothschild5/project`) holds only Project 1, with the code at the repo root. Project 2 is in its own repo.

```
project/
  README.md
  REPORT.md
  requirements.txt
  .env-example               # copy to .env (gitignored)
  docs/                      # P1_ docs + devlog.md
  configs/                   # target.yaml, shadow.yaml, dp_*.yaml
  src/
    tokenizer.py  data.py  canaries.py  model.py  sample.py  scoring.py  train.py
    attacks/      exposure.py  extraction.py  mia_loss.py  mia_shadow.py
    defenses/     dpsgd.py  accounting.py
  tests/
  results/
```

## Cut list (apply in this order if trips take more time)

| Order | Cut                                           | Saves    |
| ----- | --------------------------------------------- | -------- |
| 1     | P1-08 untargeted extraction                   | ~0.5 day |
| 2     | P1-11 overfitting study                       | ~0.5 day |
| 3     | P1-10 shadow models (keep loss-threshold MIA) | ~1 day   |
| 4     | P1-13: one $\sigma$ value plus dedup only     | ~0.5 day |

With all cuts, Project 1 takes about 7.5 working days and still has the headline result: memorization and membership inference, with a DP defense.

## Daily rhythm

- **Async standup** each work day (a text message is fine): what I did, what I'll do, what's blocking me.
- **Dev log:** 3–5 lines per session in `docs/devlog.md`.
- **Pair up when stuck:** if either of you is blocked for more than about 45 minutes, call and pair on it before asking Claude.
