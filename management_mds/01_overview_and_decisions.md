# Overview and Decisions

## Team and goal

- **Team:** two MEng CS students (Virginia Tech, Innovation Campus), with a focus on cybersecurity and AI. Fill in: Person A = `____`, Person B = `____`.
- **Goal:** resume projects that teach the most and give the most hands-on experience.
- **Main constraint:** build it ourselves. In the past we leaned on AI to write code; this time AI (Claude) is a tutor and reviewer only (see "Learning rules" below).
- **Dev setup:** Windows 11 + Git Bash. GPU access: TBD (local GPU or Google Colab).

## Timeline

- **Start:** Sat Dec 19, 2026. **Hard stop:** Tue Jan 19, 2027 (about 4.5 calendar weeks).
- **Trips:** some days unavailable. Dates TBD; map them in the calendar table in `04`.
- **Plan:** 20 working days in total: 1 setup day, 9 days for Project 1, 10 days for Project 2 (the last 2 are shared final write-up). A cut list in `04` gets this down to about 15 days if trips take more time.
- **Order:** Project 1 first, then Project 2. Project 1 builds the PyTorch and training-loop fundamentals that Project 2 reuses, and both people work on both projects.

## Topic coverage

Target topics: ML, AI (the two we care most about), cybersecurity, quantum computing.

| Project | ML | AI | Cybersecurity | Quantum |
|---|---|---|---|---|
| P1: Break a tiny GPT | Heavy (training, evaluation, stats) | Heavy (transformers, LLM behavior) | Strong (privacy attacks on models, adversarial ML, threat models, DP defense) | None |
| P2: Negotiation self-play | Heavy (policy gradients) | Heavy (multi-agent RL, game theory) | Moderate (adversarial policies, exploitability) | None |

**Honest gap:** neither project covers quantum. Optional add-on if there's slack: a 1–2 day mini-module running Grover's search in Qiskit's simulator to brute-force a tiny toy key, showing why quantum computers cut key search from $2^n$ to about $2^{n/2}$ tries. Not in the main plan.

## The two projects (summary)

**P1: Build a tiny GPT, then break it.** Write a small character-level GPT from scratch in PyTorch and train it on Tiny Shakespeare with fake secrets ("canaries") hidden in the data. Then attack it like researchers attack real LLMs:
1. measure memorization (exposure)
2. extract the secrets by prompting
3. tell which text was in the training data (membership inference)

Finally, defend it with DP-SGD and measure the privacy-vs-quality trade-off. Details: `02`.

**P2: Lowball buyer vs. strong seller.** Build a simulated market where a buyer and a seller trade offers over one item. Write REINFORCE (a basic policy-gradient RL method) from scratch and train both agents against scripted opponents, then against each other (self-play). Check the results against Rubinstein's bargaining theory, then train an adversarial buyer to exploit a frozen seller. Details: `03`.

## Decision log

| Date | Decision | Why |
|---|---|---|
| Dec 19 | P1 = break a tiny GPT | Most AI-heavy option; team preference over the cipher version |
| Dec 19 | P2 = buyer vs. seller self-play in simulation | Clean two-agent RL problem, with a game-theory answer key to check learning |
| Dec 19 | Order: P1 then P2 | P1 builds PyTorch/training fundamentals used in P2 |
| Dec 19 | Both people work on both projects, split within each | Maximizes learning; explain-back rule makes sure each person understands the other's half |
| Dec 19 | **Dropped:** ML bot that lowballs real people on Facebook Marketplace | Breaks Meta's terms (scraping, automated messages) and manipulates real people. Replaced by the simulated market in P2 |
| Dec 19 | **Parked:** ML cipher distinguisher on reduced-round Speck | Strong crypto option; swapped out for the GPT break |
| Dec 19 | **Parked:** acoustic fault detection for machines/cars | Good ML project, but no security or quantum angle |
| Dec 19 | **Parked:** auction bidding agent, red-team/blue-team ML intrusion detector, post-quantum crypto lab | Considered earlier; possible future projects |

## Parked ideas (so future chats don't re-pitch them from scratch)

- **ML cipher distinguisher:** train a neural net to tell reduced-round Speck32/64 output from random (Gohr, CRYPTO 2019); compare with a classical differential distinguisher. A related option is ML side-channel key recovery on the public ASCAD power-trace dataset. If revisited: reproducing published attacks on toy or reduced ciphers for learning is fine. Developing *new* attacks on widely deployed crypto is out of scope, and Anthropic's usage policy (Dec 2026) prohibits using Claude for that.
- **Acoustic fault detection:** convert machine sounds to spectrograms, train an autoencoder on healthy sounds only, and flag sounds it reconstructs badly. Public benchmarks: MIMII dataset, DCASE Challenge Task 2.
- **Auction bidding agent:** RL agent should rediscover truthful bidding in second-price auctions and bid shading in first-price auctions; verify revenue equivalence by simulation.
- **Red-team/blue-team ML intrusion detector:** NumPy neural net on CICIDS2017 or UNSW-NB15, adversarial evasion (FGSM/PGD), defenses, and a quantum-kernel SVM comparison.
- **Post-quantum crypto lab:** LWE encryption from scratch, a deliberately leaky C implementation, ML on timing traces, then a constant-time fix.

## Learning rules (no AI-written code)

1. **Turn off AI autocomplete** (Copilot and similar) in your editor for the whole break.
2. **Build core pieces by hand first:** attention, training loop, exposure, ROC/AUC, DP-SGD step, environment, REINFORCE. Use libraries only to *check* your version (e.g., compare against PyTorch's built-in attention or scikit-learn's AUC).
3. **Read the primary source first:** before coding a piece, read the relevant section of its paper (references in `02` and `03`).
4. **Explain-back before merge:** the reviewer explains the PR's code back to the author, and the author answers 3 questions about it. No merge until both can explain it.
5. **Dev log:** each person writes 3–5 lines per work session in `docs/devlog.md`: what you did, the bug you hit, any decision you made. It doubles as interview material.
6. **Claude is a tutor:** it explains concepts and math, gives hints, reviews diffs, and explains errors. It does not write core code. Agreed exceptions (fill in together): `________` (for example matplotlib plotting boilerplate, environment setup).

## Resume target (fill in the numbers at the end)

- "Built a GPT-style transformer from scratch in PyTorch and attacked its training-data privacy (secret extraction, membership inference); exposure of planted secrets rose from __ to __ bits as repetitions increased, and DP-SGD cut membership-inference AUC from __ to __ at a __% increase in validation loss."
- "Built a two-agent negotiation environment and trained buyer/seller agents with self-play RL (REINFORCE written from scratch); learned agents came within __% of Rubinstein bargaining predictions, and an adversarial buyer exploited a frozen seller for __% more surplus before adversarial retraining closed the gap to __%."
