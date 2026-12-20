# Project 1 Overview and Decisions

## Team and goal

- **Team:** two MEng CS students (Virginia Tech, Innovation Campus), with a focus on cybersecurity and AI. Person A = Hudson (GitHub `hrothschild5`), Person B = Nick (GitHub `yorkcoding`).
- **Goal:** resume projects that teach the most and give the most hands-on experience.
- **Main constraint:** build it ourselves. In the past we leaned on AI to write code; this time AI (Claude) is a tutor and reviewer only (see "Learning rules").
- **Dev setup:** Windows 11 + Git Bash. GPU access: both have desktop GPUs. Code and test on laptops (CPU is fine); switch to a desktop for GPU-heavy runs (target/shadow training, DP-SGD retrains). Desktops need the CUDA build of torch from pytorch.org, not the default CPU wheel.

## Timeline

- **Whole break:** Sat Dec 19, 2026 → Tue Jan 19, 2027. Trips TBD; map them in the calendar in `P1_03`.
- **Project 1:** working days 1–10. Day 1 is repo and environment setup, days 2–9 are building, and day 10 finishes the defense and write-up.
- **Project 2** follows on working days 11–20 in its own repo, with its own `P2_` docs.
- **If trips take more time:** the cut list in `P1_03` gets Project 1 down to about 7.5 working days.
- **Why Project 1 first:** it builds the PyTorch and training-loop fundamentals that Project 2 reuses. Both people work on both projects.

## Summary

Write a small character-level GPT from scratch in PyTorch and train it on Tiny Shakespeare with fake secrets ("canaries") hidden in the data. Then attack it like researchers attack real LLMs:

1. measure memorization (exposure)
2. extract the secrets by prompting
3. tell which text was in the training data (membership inference)

Finally, defend it with DP-SGD and measure the privacy-vs-quality trade-off. Full design: `P1_02_design.md`.

## Topic coverage

Target topics: ML, AI (the two we care most about), cybersecurity, quantum computing.

|           | ML                                       | AI                                 | Cybersecurity                                                                 | Quantum |
| --------- | ---------------------------------------- | ---------------------------------- | ----------------------------------------------------------------------------- | ------- |
| Project 1 | Heavy (training, evaluation, statistics) | Heavy (transformers, LLM behavior) | Strong (privacy attacks on models, adversarial ML, threat models, DP defense) | None    |

**Quantum gap:** neither project covers quantum. Optional add-on if there's slack (1–2 days, not in the plan): run Grover's search in Qiskit's simulator to brute-force a tiny toy key, showing why quantum computers cut key search from $2^n$ to about $2^{n/2}$ tries.

## Decision log

| Date   | Decision                                                                     | Why                                                                                           |
| ------ | ---------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| Dec 19 | Project 1 = break a tiny GPT                                                 | Most AI-heavy option; team preference over the ML cipher-breaker version                      |
| Dec 19 | Project 1 runs before Project 2                                              | Builds PyTorch/training fundamentals that Project 2 reuses                                    |
| Dec 19 | Both people work on both projects, split within each                         | Maximizes learning; the explain-back rule makes sure each person understands the other's half |
| Dec 19 | Opacus used only for $\varepsilon$ accounting; DP-SGD itself written by hand | Accounting math is hard and error-prone; the DP-SGD step is the learning goal                 |
| Dec 19 | **Parked:** ML cipher distinguisher on reduced-round Speck                   | Strong crypto option; swapped out for the GPT break                                           |
| Dec 20 | Project 1 and Project 2 in separate repos; Project 1's code at the repo root | Each repo holds one project, so paths and branch names need no `p1_` or `p1/` prefix          |

## Parked ideas (so future chats don't re-pitch them from scratch)

- **ML cipher distinguisher:** train a neural net to tell reduced-round Speck32/64 output from random (Gohr, CRYPTO 2019); compare with a classical differential distinguisher. A related option is ML side-channel key recovery on the public ASCAD power-trace dataset. If revisited: reproducing published attacks on toy or reduced ciphers for learning is fine. Developing _new_ attacks on widely deployed crypto is out of scope, and Anthropic's usage policy (Dec 2026) prohibits using Claude for that.
- **Red-team/blue-team ML intrusion detector:** NumPy neural net on CICIDS2017 or UNSW-NB15, adversarial evasion (FGSM/PGD), defenses, and a quantum-kernel SVM comparison.
- **Post-quantum crypto lab:** LWE encryption from scratch, a deliberately leaky C implementation, ML on timing traces, then a constant-time fix.
- **Acoustic fault detection:** convert machine sounds to spectrograms, train an autoencoder on healthy sounds only, and flag sounds it reconstructs badly. Public benchmarks: MIMII dataset, DCASE Challenge Task 2.

## Learning rules (no AI-written code)

1. **Turn off AI autocomplete** (Copilot and similar) in your editor for the whole break.
2. **Build core pieces by hand first:** tokenizer, attention, training loop, beam search, exposure, ROC/AUC, shadow-model attack, DP-SGD step. Use libraries only to _check_ your version (PyTorch's built-in attention, scikit-learn's AUC, Opacus).
3. **Read the primary source first:** before coding a piece, read the relevant section of its paper (references in `P1_02`).
4. **Explain-back before merge:** the reviewer explains the PR's code back to the author, and the author answers 3 questions about it. No merge until both can explain it.
5. **Dev log:** each person writes 3–5 lines per work session in `docs/devlog.md`: what you did, the bug you hit, any decision you made. It doubles as interview material.
6. **Claude is a tutor:** it explains concepts and math, gives hints, reviews diffs, and explains errors. It does not write core code. Agreed exceptions (fill in together): `________` (for example matplotlib plotting boilerplate, environment setup).

## Resume target (fill in the numbers at the end)

"Built a GPT-style transformer from scratch in PyTorch and attacked its training-data privacy (secret extraction, membership inference); exposure of planted secrets rose from __ to __ bits as repetitions increased, and DP-SGD cut membership-inference AUC from __ to __ at a __% increase in validation loss."
