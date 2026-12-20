# Winter Break 2026–27 Projects: Docs Index

Two ML/AI security projects for a team of two, **Sat Dec 19, 2026 → Tue Jan 19, 2027**.

1. **Project 1: Break a tiny GPT.** Build a small GPT from scratch, plant fake secrets in its training data, attack it (memorization, secret extraction, membership inference), then defend it with DP-SGD.
2. **Project 2: Lowball buyer vs. strong seller.** Two reinforcement-learning agents negotiate in a simulated market, learn from each other (self-play), get checked against bargaining theory, and then get "broken" by an adversarial agent.

## Files

| File | What it's for |
|---|---|
| `01_overview_and_decisions.md` | Goals, constraints, timeline, topic coverage, which ideas were picked, parked, or dropped and why, learning rules |
| `02_project1_break_tiny_gpt.md` | Project 1 deep dive: concepts, threat model, data design, model, attacks, defense, experiments, pitfalls, references |
| `03_project2_negotiation_selfplay.md` | Project 2 deep dive: concepts, environment design, scripted agents, REINFORCE, self-play, theory checks, exploit phase, references |
| `04_team_split_and_checkpoints.md` | Who does what, day plan, backlog with task IDs and acceptance criteria, merge checkpoints, git workflow, cut list |
| `05_claude_context.md` | Short primer to give any new Claude chat, rules for how Claude should help, coding-workflow settings block, status tracker |

## Using these with Claude

1. **New chat:** attach `05_claude_context.md` plus the file for whatever you're working on (usually `04` and one project file).
2. **Claude project (better):** add all six files to a Claude project and paste the settings block from `05` into the project instructions. Then coding-workflow commands can find tasks by ID, for example `/code P1-03 --guide` (tutor mode, where you write the code).
3. **Keep it current:** at every merge checkpoint, update the status table in `05` and the decision log in `01`. Future chats only know what these files say.

## Using these in the repo

Put them in `docs/` in your repo and commit edits like code. Add `docs/devlog.md` for the per-session log (see `01`).
