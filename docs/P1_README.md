# Project 1 Docs: Break a Tiny GPT

Build a small GPT from scratch, plant fake secrets in its training data, attack it (memorization, secret extraction, membership inference), then defend it with DP-SGD.

Part of a two-project winter break plan (Dec 19, 2026 → Jan 19, 2027). Project 1 runs first, on working days 1–10. Project 2 (negotiation self-play) lives in a separate repo with its own `P2_` docs; this repo holds Project 1 only.

## Files

| File                                  | What it's for                                                                                                                              |
| ------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| `P1_01_overview.md`                   | Team, goals, timeline, topic coverage, decisions, parked ideas, learning rules, resume bullet                                              |
| `P1_02_design.md`                     | Deep dive: concepts, threat model, data and canary design, model, attacks, DP-SGD, experiments, pitfalls, references                       |
| `P1_03_team_split_and_checkpoints.md` | Who does what, interface contracts, day plan, backlog (P0-01 to P1-14) with acceptance criteria, checkpoints M0–M4, git workflow, cut list |
| `P1_04_claude_context.md`             | Primer for new Claude chats, rules for Claude, coding-workflow settings block, status tracker                                              |

## Using these with Claude

1. **New chat:** attach `P1_04_claude_context.md` plus `P1_03` (tasks) and/or `P1_02` (design).
2. **Claude project (better):** make one Claude project for Project 1, add these four files, and paste the settings block from `P1_04` into the project instructions. Then commands like `/code P1-03 --guide` find tasks by ID.
3. **Keep it current:** at each checkpoint, update the status table in `P1_04` and the decision log in `P1_01`.

## In the repo

These files live in `docs/`, along with `docs/devlog.md` for the per-session log. This repo holds only Project 1; Project 2's code and `P2_` docs are in their own repo.
