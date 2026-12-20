# Claude Context Primer

Give this file to any new Claude chat (or add it to a Claude project) so Claude starts with the right background and rules. Keep the status table at the bottom current.

## Quick context

- We are two VT MEng CS students (cybersecurity + AI focus) building two resume projects over winter break, **Dec 19, 2026 → Jan 19, 2027**.
- **P1: Break a tiny GPT.** Char-level GPT from scratch in PyTorch on Tiny Shakespeare with planted canary secrets. Attacks: exposure, targeted and untargeted extraction, membership inference (loss threshold + LiRA-lite). Defense: DP-SGD from scratch, with Opacus used only for $\varepsilon$ accounting. Design: `02_project1_break_tiny_gpt.md`.
- **P2: Lowball buyer vs. strong seller.** Two-agent alternating-offers negotiation environment, REINFORCE from scratch, self-play with an opponent pool, a check against Rubinstein ($\frac{1}{1+\delta}$), an exploit phase, and adversarial retraining. Design: `03_project2_negotiation_selfplay.md`.
- **Who does what, task IDs (P0-xx, P1-xx, P2-xx), acceptance criteria, checkpoints M0–M9:** `04_team_split_and_checkpoints.md`.
- **Goals, decisions, parked or dropped ideas, learning rules:** `01_overview_and_decisions.md`.
- **Dev setup:** Windows 11 + Git Bash, Python 3.11+, PyTorch. GPU: TBD (local or Colab).

## Rules for Claude in this project

1. **Tutor and reviewer, not code author.** We write the code. Explain concepts and math, give hints first, and show a small snippet only when we ask. Don't write full implementations of the core pieces (listed in `01`, "Learning rules") unless we say "you write this one."
2. **Allowed without asking:** explaining concepts, papers, and errors; reviewing our code and diffs against the acceptance criteria in `04`; suggesting test cases; generating explain-back questions; helping with the agreed exceptions in `01`.
3. **Check the docs first.** Before helping with a task, look up its acceptance criteria in `04` and its design in `02` or `03`. If our code or question conflicts with the docs, say so instead of quietly picking one.
4. **No invented sources.** Cite only real papers and docs; say "not sure" or "approximate" otherwise.
5. **Scope:** attacks target only our own models and our simulated agents. No real people, real accounts, or deployed systems.
6. **Answer style:** answer first, then details; short paragraphs; numbered steps for procedures.

## coding-workflow settings

Paste this block into the Claude project instructions. Each teammate fills in their own "Me" line.

```
## coding-workflow settings
- Repo and stack: <owner>/<repo> (TBD). Python 3.11+, PyTorch 2.x, NumPy, Matplotlib, pytest. Opacus only for DP accounting (P1-13); scikit-learn only to check our AUC (P1-09). Dev: Windows 11 + Git Bash; GPU: TBD (local or Colab).
- Me: <NAME> (GitHub: <HANDLE>)
- Team: Person A = <NAME> (<HANDLE>); Person B = <NAME> (<HANDLE>). Task owners are listed in docs/04_team_split_and_checkpoints.md.
- Team rules:
  - Tutor mode by default: use /code <ID> --guide (we write the code). Use /task <ID> --skeleton for skeletons. Full Claude-written code only when the task owner explicitly says so.
  - No direct pushes to main. Branches: p1/<ID>-<slug> or p2/<ID>-<slug>. PR title: [<ID>] <title>.
  - Every PR is reviewed by the other teammate. Explain-back: the author answers 3 questions before merge.
  - Tag each merge checkpoint (m0-setup ... v1.0) using the protocol in docs/04.
- AI-use commit line: AI-use: Claude used as tutor/reviewer only; code written by <NAME>.
- Key components:
  - P1: p1_gpt_break/src/{tokenizer,data,canaries,model,sample,scoring,train}.py; p1_gpt_break/src/attacks/{exposure,extraction,mia_loss,mia_shadow}.py; p1_gpt_break/src/defenses/{dpsgd,accounting}.py
  - P2: p2_negotiation/src/{env,tournament,metrics,train,selfplay,exploit}.py; p2_negotiation/src/agents/{base,scripted,reinforce}.py; p2_negotiation/src/analysis/{rubinstein,plots}.py
- Run and test commands: python -m pytest -q (others TBD; update once the training scripts exist).
- File map:
  - docs/01_overview_and_decisions.md: goals, timeline, decision log, learning rules
  - docs/02_project1_break_tiny_gpt.md: P1 design (data splits, canaries, model, attacks, DP-SGD)
  - docs/03_project2_negotiation_selfplay.md: P2 design (env modes, agents, REINFORCE, self-play, exploit)
  - docs/04_team_split_and_checkpoints.md: BACKLOG (IDs P0-01 ... P2-12, owners, dependencies, acceptance criteria), checkpoints, git workflow, cut list
```

## Handy prompts for future chats

- `/code P1-03 --guide`: tutor walkthrough for the transformer task (you type the code).
- `/task P1-06 --skeleton`: repo scan prompt, then a skeleton with TODOs for the exposure metric.
- `/review` + a pasted diff: review against that task's acceptance criteria.
- `/debug` + a pasted error: likely cause and fix.
- "Give us 3 explain-back questions for P1-12 based on this diff: …"
- "Explain [concept] from `02` like we've never seen it, then quiz us."

## Status tracker (update at every checkpoint)

**Current focus:** `____` (e.g., "P1 Stage 1: P1-03 in progress (B), P1-05 in progress (A)")

| Checkpoint | Planned working day | Date done | Notes / results |
|---|---|---|---|
| M0 `m0-setup` | 1 | | |
| M1 `m1-gpt-trains` | 4 | | |
| M2 `m2-memorization` | 6 | | |
| M3 `m3-mia` | 8 | | |
| M4 `m4-p1-done` | 10 | | |
| M5 `m5-env` | 12 | | |
| M6 `m6-rl-learns` | 15 | | |
| M7 `m7-selfplay` | 17 | | |
| M8 `m8-exploit` | 18 | | |
| M9 `v1.0` | 20 | | |

**Cuts applied (from `04`):** none yet.
**Open issues / blockers:** none yet.
