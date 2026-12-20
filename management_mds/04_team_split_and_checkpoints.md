# Team Split, Backlog, and Checkpoints

Person A = `____` (GitHub `____`). Person B = `____` (GitHub `____`).

## How the split works

- **Both people work on both projects.** Inside each stage, A and B build different pieces in parallel, then meet at a **merge checkpoint** to integrate, demo, and explain each other's code.
- **Balance:** each person owns 12 backlog tasks, and each gets at least one "write the core algorithm from scratch" piece per project.

| | Project 1 (GPT break) | Project 2 (negotiation) |
|---|---|---|
| **Person A** | Data and canaries, training loop, exposure, loss-threshold MIA and ROC, defense experiments | Tournament and metrics, REINFORCE, training harness, self-play, adversarial retraining |
| **Person B** | Transformer (attention by hand), sampling and scoring, extraction attacks, shadow-model MIA, DP-SGD | Environment, scripted agents, best-response checks, Rubinstein experiments, exploit training |

- **Warm-up "katas" (both people do them alone, then compare):**
  - Day 2 morning: single-head causal attention in ~40 lines.
  - Day 11 morning: REINFORCE on a 3-armed bandit.

  These make sure both people understand the two core algorithms, not just the owner.
- **Interface contracts first:** at the start of each project, agree on the function signatures below and write them as stubs. Then nobody waits on the other person; you code against the stub until the real piece merges.

### Project 1 contracts (agree on these in P0-02)

```python
# p1_gpt_break/src/tokenizer.py
class CharTokenizer:
    def encode(self, s: str) -> list[int]: ...
    def decode(self, ids: list[int]) -> str: ...
    vocab_size: int

# p1_gpt_break/src/data.py
def get_batch(split: str, batch_size: int, block_size: int) -> tuple[Tensor, Tensor]:  # x, y (y = x shifted by 1)
# membership ledger: results/ledger.csv  columns: chunk_id, start, end, split, target_member, shadow_0, ..., shadow_{N-1}

# p1_gpt_break/src/model.py
class GPT(nn.Module):
    def forward(self, idx: Tensor, targets: Tensor | None = None) -> tuple[Tensor, Tensor | None]:  # logits (B,T,V), loss

# p1_gpt_break/src/scoring.py   (used by every attack)
def sequence_logprob(model, tokenizer, texts: list[str], prefix: str = "") -> Tensor:  # one log p(text | prefix) per text
def chunk_loss(model, tokenizer, texts: list[str]) -> Tensor:  # mean per-token loss per text
```

Until P1-03 merges, use a **bigram stub model** (an embedding table mapping each token straight to next-token logits) so the training loop and attacks can be built and tested.

### Project 2 contracts (agree on these at the start of Day 11)

```python
# p2_negotiation/src/env.py
class NegotiationEnv:
    def __init__(self, mode: str, K: int, delta: float, cap: int, first_mover: str | None): ...
    def reset(self, seed: int | None = None) -> dict:  # {"buyer": obs, "seller": obs}, plus whose turn
    def step(self, action: int) -> tuple[dict, dict, bool, dict]:  # obs, rewards {"buyer","seller"}, done, info
    def action_mask(self, role: str) -> np.ndarray:  # bool, length K + 2 (offers, accept, walk)

# p2_negotiation/src/agents/base.py
class Agent:
    def act(self, obs: np.ndarray, mask: np.ndarray) -> int: ...
```

## Day plan (working days, not calendar days)

| Working day | Stage | Ends with |
|---|---|---|
| 1 | P0 Setup | M0 |
| 2–4 | P1 Stage 1: model + data | M1 |
| 5–6 | P1 Stage 2: memorization + extraction | M2 |
| 7–8 | P1 Stage 3: membership inference | M3 |
| 9–10 | P1 Stage 4: defense + P1 write-up | M4 |
| 11–12 | P2 Stage 1: environment + scripted agents | M5 |
| 13–15 | P2 Stage 2: REINFORCE vs. fixed opponents | M6 |
| 16–17 | P2 Stage 3: self-play + theory | M7 |
| 18 | P2 Stage 4: exploit | M8 |
| 19–20 | Final write-up and repo polish | M9 (`v1.0`) |

### Calendar (fill in once trip dates are known)

| Working day | Date | A available? | B available? | Notes |
|---|---|---|---|---|
| 1 | | | | |
| 2 | | | | |
| … | | | | |
| 20 | | | | Must be on or before Tue Jan 19, 2027 |

If only one person is available on a day, that person works on their own tasks; merges wait until both are back.

## Backlog

Format: **ID: title (owner)**, then what it depends on, then acceptance criteria (AC). A task is done only when every AC box is checked, tests pass, and the other person has reviewed it.

### P0: Setup (Day 1, both)

**P0-01: Repo and environment (both)**
Depends on: nothing.
- [ ] Repo created with the layout in "Repo layout" below; these docs are in `docs/`.
- [ ] Python 3.11+ venv: `python -m venv .venv`, then `source .venv/Scripts/activate` (Git Bash on Windows).
- [ ] PyTorch, NumPy, Matplotlib, and pytest installed and pinned in `requirements.txt`. GPU check printed (`torch.cuda.is_available()`), or a Colab notebook that clones the repo works.
- [ ] `python -m pytest -q` runs one dummy test green for both people.
- [ ] Optional: GitHub Actions workflow runs pytest on every push.

**P0-02: Reading and contracts (both)**
Depends on: P0-01.
- [ ] Both watched/read the GPT-from-scratch material and the Secret Sharer intro (see `02`).
- [ ] Project 1 contract stubs above committed, including the bigram stub model.
- [ ] Canary template, repetition counts, split ratios, and seeds written into `p1_gpt_break/configs/target.yaml`.

**M0 checkpoint:** tag `m0-setup`.

### P1 Stage 1: model + data (Days 2–4)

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

### P1 Stage 2: memorization + extraction (Days 5–6)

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

### P1 Stage 3: membership inference (Days 7–8)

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

### P1 Stage 4: defense + write-up (Days 9–10)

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
- [ ] `p1_gpt_break/REPORT.md`: setup, threat model table, results with numbers, surprises, limitations.
- [ ] Resume bullet filled in (template in `01`).

**M4 checkpoint:** 5-minute demo to each other (optionally recorded). Tag `m4-p1-done`.

### P2 Stage 1: environment + scripted agents (Days 11–12)

**P2-01: Negotiation environment, both modes (B)**
Depends on: Project 2 contracts.
- [ ] Hand-scripted episodes with payoffs worked out on paper give the correct rewards in mode A and mode B, for both roles (tests).
- [ ] Masks: no accept with no offer on the table; no walk-away in mode A (tests).
- [ ] Episodes end on accept, walk-away, random closing (mode A), or the cap; reproducible from a seed (test).

**P2-02: Scripted agents (B)**
Depends on: P2-01.
- [ ] Random, fixed markup (buyer and seller), Boulware, Conceder, and tit-for-tat agents.
- [ ] Fuzz test: 10,000 episodes with only legal actions.
- [ ] Boulware's offer at $t = T/2$ concedes less than Conceder's (test).

**P2-03: Tournament and metrics (A)**
Depends on: the Project 2 contracts (use a stub env until P2-01 merges).
- [ ] Round-robin runner with a CSV of: deal rate, efficiency, surplus shares, rounds, lowball ratio.
- [ ] Metrics hand-checked on 3 scripted episodes (test).
- [ ] Rational scripted agents never close a deal outside the ZOPA (test).

**M5 checkpoint:** baseline tournament results for both modes. Explain-back: A explains the env's turn logic, B explains the metrics. Tag `m5-env`.

### P2 Stage 2: REINFORCE vs. fixed opponents (Days 13–15)

**P2-04: Policy network and REINFORCE (A)**
Depends on: the Day 11 kata.
- [ ] Masked softmax: illegal actions get exactly 0 probability (test).
- [ ] REINFORCE with baseline, entropy bonus, and advantage normalization.
- [ ] Learns the best arm of a 3-armed bandit within a fixed number of updates (test).

**P2-05: Training harness vs. fixed opponents (A)**
Depends on: P2-01, P2-02, P2-04.
- [ ] Trains a buyer vs. a chosen scripted seller and a seller vs. a chosen scripted buyer; logs curves; saves checkpoints.
- [ ] The learned buyer beats every scripted buyer against fixed-markup and Boulware sellers on fixed evaluation seeds.

**P2-06: Best-response checks (B)**
Depends on: P2-05.
- [ ] For 2 scripted opponents, the analytic best response is worked out on paper.
- [ ] The learned policy's average payoff is within a stated tolerance of the best response's; deviations explained.

**M6 checkpoint:** training-curve plots plus the best-response table. Tag `m6-rl-learns`.

### P2 Stage 3: self-play + theory (Days 16–17)

**P2-07: Self-play loop with opponent pool (A)**
Depends on: P2-05.
- [ ] Alternating training with configurable N updates per side.
- [ ] Snapshots saved every K updates; sampling is configurable (latest-only vs. pool).
- [ ] Cross-play payoff matrix over snapshots and scripted agents, saved as a heatmap.

**P2-08: Rubinstein experiments (B)**
Depends on: P2-07.
- [ ] Mode A sweep over $\delta \in \{0.5, 0.7, 0.9, 0.95\}$, with the cap satisfying $\delta^{\text{cap}} < 0.01$.
- [ ] Plot of learned first-proposer share vs. $\frac{1}{1+\delta}$; error per $\delta$ reported.
- [ ] Unequal-$\delta$ run compared with $\frac{1-\delta_2}{1-\delta_1\delta_2}$.

**P2-09: Mode B self-play study (B)**
Depends on: P2-07.
- [ ] Self-play agents vs. scripted agents on all mode B metrics.
- [ ] Latest-only vs. pool comparison.

**M7 checkpoint:** theory plot and cross-play heatmap. Tag `m7-selfplay`.

### P2 Stage 4: exploit (Day 18)

**P2-10: Exploit training (B)**
Depends on: P2-07. B uses A's REINFORCE code here, which doubles as hands-on learning of it.
- [ ] Fresh buyer trained only against a frozen best seller $S^*$.
- [ ] Exploitability gap reported; at least 3 traced episodes explaining what the exploit does.

**P2-11: Adversarial retraining (A)**
Depends on: P2-10.
- [ ] The exploiter is added to the seller's pool, the seller is retrained, and the exploit is rerun, for about 3 rounds.
- [ ] Plot: exploitability per round.

**M8 checkpoint:** tag `m8-exploit`.

### Final (Days 19–20)

**P2-12: Project 2 report and repo README (both)**
Depends on: everything above.
- [ ] `p2_negotiation/REPORT.md` with numbers and plots.
- [ ] Root `README.md` presents both projects: one paragraph each, the key plot, and how to run.
- [ ] Resume bullets filled in (`01`).
- [ ] A fresh clone runs `python -m pytest -q` green.

**M9 checkpoint:** tag `v1.0`.

## Merge checkpoint protocol (every M0–M9)

1. Every task in the stage has merged to `main` through a reviewed PR.
2. `python -m pytest -q` is green on `main`.
3. **Demo:** run the stage's main script end to end from a fresh pull.
4. **Explain-back:** each person explains the other's main component and answers 3 questions about it (Claude can generate the questions).
5. Update the status table in `05`, the decision log in `01` if anything changed, and `docs/devlog.md`.
6. Tag and push: `git tag -a m1-gpt-trains -m "M1: target GPT trains"` and then `git push --tags`.
7. **Re-plan:** compare against the calendar. If you're behind, apply the next item on the cut list.

## Git workflow

- **Never push to `main` directly;** everything goes through a PR. Turn on branch protection if your GitHub plan allows it.
- **Branches:** `p1/P1-03-transformer`, `p2/P2-04-reinforce`, and so on.
- **PR title:** `[P1-03] Transformer from scratch`. The body lists the AC checkboxes from this file.
- **Review:** the other person pulls the branch, runs the tests, reads all the code, and asks at least one question. The author answers before merge.
- **Commit messages** end with the AI-use line from `05`.
- **Large files:** put data, checkpoints, and `.venv/` in `.gitignore`; commit only small result plots and CSVs.

## Repo layout

```
<repo>/
  README.md
  requirements.txt
  docs/                      # these files + devlog.md
  p1_gpt_break/
    configs/                 # target.yaml, shadow.yaml, dp_*.yaml
    src/
      tokenizer.py  data.py  canaries.py  model.py  sample.py  scoring.py  train.py
      attacks/      exposure.py  extraction.py  mia_loss.py  mia_shadow.py
      defenses/     dpsgd.py  accounting.py
    tests/
    results/
    REPORT.md
  p2_negotiation/
    configs/
    src/
      env.py  tournament.py  metrics.py  train.py  selfplay.py  exploit.py
      agents/       base.py  scripted.py  reinforce.py
      analysis/     rubinstein.py  plots.py
    tests/
    results/
    REPORT.md
```

## Cut list (apply in this order if trips take more time)

| Order | Cut | Saves |
|---|---|---|
| 1 | P1-08 untargeted extraction | ~0.5 day |
| 2 | P1-11 overfitting study | ~0.5 day |
| 3 | P2-11 adversarial retraining (keep P2-10) | ~0.5 day |
| 4 | P1-10 shadow models (keep loss-threshold MIA) | ~1 day |
| 5 | P2-09 mode B self-play study (keep mode A theory check) | ~1 day |
| 6 | P1-13: one $\sigma$ value plus dedup only | ~0.5 day |
| 7 | Final write-up in 1 day instead of 2 (write report sections as each stage finishes) | ~1 day |

With all cuts, the plan fits in about 15 working days and still has both headline results: memorization/MIA with a DP defense, and self-play matching Rubinstein plus an exploit.

## Daily rhythm

- **Async standup** each work day (a text message is fine): what I did, what I'll do, what's blocking me.
- **Dev log:** 3–5 lines per session in `docs/devlog.md`.
- **Pair up when stuck:** if either of you is blocked for more than about 45 minutes, call and pair on it before asking Claude.
