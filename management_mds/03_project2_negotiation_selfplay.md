# Project 2: Lowball Buyer vs. Strong Seller (Self-Play Negotiation)

## Summary

Build a simulated market where a buyer agent and a seller agent bargain over one item by trading offers. Both are trained with reinforcement learning, using REINFORCE written from scratch.

1. Train each agent against fixed scripted opponents.
2. Train them against each other (self-play).
3. Check what they learned against bargaining theory.
4. "Break" a trained seller by training an adversarial buyer to exploit it, then retrain the seller to close the hole.

No real people are involved. This replaces the dropped Facebook Marketplace idea.

## Why this project

- Core AI: multi-agent RL, policy gradients, game theory.
- **Answer key:** Rubinstein's bargaining model predicts the exact split, so you can check objectively whether the agents learned the right thing.
- The exploit phase is adversarial ML (attacking a trained policy), which ties back to Project 1.
- Runs fine on CPU, so it doesn't compete with Project 1's GPU needs.

## Key concepts (plain definitions)

- **Agent / environment / episode:** the agent acts, the environment responds with an observation and a reward, and one full negotiation is an episode.
- **Policy $\pi_\theta(a \mid s)$:** a neural net giving the probability of each action in state $s$.
- **Return $G_t$:** total reward from step $t$ to the end of the episode.
- **REINFORCE (policy gradient):** raise the probability of actions that led to above-average returns:
$$\nabla_\theta J \approx \sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\,\big(G_t - b(s_t)\big)$$
  Here $b(s_t)$ is a **baseline** (e.g., average return) that reduces noise without biasing the result.
- **Entropy bonus:** a small reward for keeping the policy random enough to keep exploring.
- **Self-play:** training an agent against current or past versions of its opponent.
- **Reservation price:** walk-away price (the buyer's maximum, the seller's minimum).
- **ZOPA (zone of possible agreement):** the prices both sides would accept. If the buyer's value is below the seller's cost, it's empty and no deal is possible.
- **Subgame-perfect equilibrium (SPE):** strategies that are optimal at every point of the game, not just at the start.
- **Exploitability:** how much a best-responding opponent can gain against a fixed policy, beyond what equilibrium would give it.

## Environment design

One environment class with two modes. Use a gym-like API: `reset(seed) -> obs`, `step(action) -> obs, reward, done, info`.

**Turn structure (both modes):** players alternate turns. The first mover must make an offer. On every later turn, the player either **accepts** the standing offer or **makes a counteroffer** (which rejects it). In mode B a player may also **walk away**.

### Mode A: complete information (theory check)

- **Prices normalized to [0, 1]:** the buyer's value is 1 and the seller's cost is 0, and both know it. At price $p$, the seller gets $p$ and the buyer gets $1-p$.
- **Discounting as random closing:** after each counteroffer, the market closes with probability $1-\delta$ and both get 0. For risk-neutral agents this is equivalent to discounting by $\delta$ per round.
- **Round cap:** pick a cap where reaching it is very unlikely, $\delta^{\text{cap}} < 0.01$ (e.g., cap ≥ 90 for $\delta = 0.95$). Otherwise last-round effects distort the theory check.
- **Theory (Rubinstein 1982):** with a common $\delta$ there is a unique SPE. The first proposer gets
$$\frac{1}{1+\delta}$$
  of the surplus, and the offer is accepted immediately. If the seller proposes first, the price is $p^* = \frac{1}{1+\delta}$; if the buyer proposes first, $p^* = \frac{\delta}{1+\delta}$.
- **Unequal patience:** with $\delta_1$ for the first proposer and $\delta_2$ for the responder, the first proposer gets $\frac{1-\delta_2}{1-\delta_1\delta_2}$. The more patient player gets more, which is how a "strong seller" can emerge from patience alone.

### Mode B: incomplete information (realistic)

- **Private values:** the buyer's value $v \sim U[0,1]$ and the seller's cost $c \sim U[0,1]$. Each knows only its own. A deal is possible only if $v > c$.
- **Rules:** max $T$ rounds (e.g., 10), a per-round discount $\delta$ (or a small per-round cost), and random choice of who moves first.
- **Rewards:** the buyer gets $v - p$ and the seller $p - c$ if there's a deal; both get 0 on walk-away or timeout.
- **Metrics:**
  - deal rate (among episodes with $v > c$)
  - efficiency (realized surplus ÷ possible surplus $v - c$)
  - buyer/seller surplus shares
  - average rounds to a deal
  - lowball ratio (buyer's first offer ÷ final price)
- **Theory note (Myerson–Satterthwaite 1983):** with private values, no bargaining procedure trades efficiently every time while staying voluntary, budget-balanced, and incentive-compatible. Some missed deals where $v > c$ are expected, not a bug.

### Actions and observations

- **Actions:** price grid with $K$ bins (e.g., $K = 21$, steps of 0.05; use $K \ge 41$ in mode A so the theory value isn't stuck between bins). The action set is {offer bin $k$} ∪ {accept} ∪ {walk away}.
- **Action masking:** set the logits of illegal actions to $-\infty$ (e.g., no accepting when no offer is on the table; no walk-away in mode A).
- **Observation vector:**
  - own private value (mode B)
  - round ÷ cap
  - last own offer and last opponent offer
  - whose turn it is
  - own role
  - $\delta$
- **Policy network:** small MLP (2 hidden layers × 64), with a softmax over the masked logits. Optionally add a value head for the baseline.

**Personalities come from training, not hard-coding.** "Lowball buyer" and "strong seller" should emerge from rewards, patience ($\delta$), and opponents. Optional knobs: a concave utility for a risk-averse agent, and separate $\delta$s for each side.

## Scripted (baseline) agents

Use these as training opponents and in the evaluation tournament.

- **Random:** any legal action.
- **Fixed markup:** the seller always asks $c + m$ and accepts any offer at or above $c + m'$; a mirrored version for the buyer.
- **Time-dependent tactics** (Faratin, Sierra & Jennings 1998): offer at time $t$ is
$$p(t) = p_{\text{start}} + (p_{\text{limit}} - p_{\text{start}})\left(\frac{t}{T}\right)^{1/\beta}$$
  **Boulware** ($\beta < 1$) concedes slowly, then fast near the deadline; **Conceder** ($\beta > 1$) concedes fast early.
- **Tit-for-tat concession:** concede by the same amount the opponent just conceded.

## Training plan

1. **REINFORCE with baseline:**
   - Start with a running-mean baseline, then switch to a learned value head.
   - Add an entropy bonus.
   - Normalize advantages.
   - Use many episodes per update (e.g., 256–1,024) to tame variance.
2. **Stage 1, fixed opponents:** train the buyer vs. each scripted seller and the seller vs. each scripted buyer. Check the learned agent against the analytic best response where one is easy to compute (e.g., against fixed markup).
3. **Stage 2, self-play:**
   - Alternate training: freeze the seller and train the buyer for $N$ updates, then swap.
   - Save snapshots every $K$ updates into an **opponent pool**, and sample opponents from a mix of the latest and past snapshots. This avoids cycling and forgetting; the idea comes from fictitious play and PSRO (Lanctot et al. 2017).
   - Compare "latest-only" vs. "pool" training.
4. **Evaluation:**
   - Cross-play payoff matrix over snapshots and scripted agents (heatmap).
   - Fixed evaluation seeds.
   - Mode A theory sweep: $\delta \in \{0.5, 0.7, 0.9, 0.95\}$, plotting learned first-proposer share against $\frac{1}{1+\delta}$. Expect an approximate match; the size of the gap is itself a finding.

## Exploit phase: "break the seller"

1. Freeze the best seller $S^*$. Train a fresh buyer only against $S^*$ until it converges.
2. **Exploitability gap** = the exploiter's average payoff vs. $S^*$ minus the self-play buyer's payoff vs. $S^*$. In mode A, also compare with the theoretical buyer share.
3. Inspect what the exploiter found by tracing example episodes. For example, the seller might cave after a certain round, or over-accept one price bin.
4. **Adversarial retraining:** add the exploiter to the seller's opponent pool, retrain the seller, and re-run the exploit. Plot exploitability over about 3 rounds. This mirrors "adversarial policies" (Gleave et al. 2020).

## Optional real-data grounding (stretch)

- **CraigslistBargain** (He et al. 2018): thousands of human negotiation dialogues over Craigslist listings, with list prices. Extract offer sequences and compare human concession patterns (first-offer ratio, number of rounds) with your agents, or warm-start the buyer by imitating human offers.
- **Deal or No Deal** (Lewis et al. 2017): multi-item split negotiations. A different setup; just know it exists.
- **PPO** (Schulman et al. 2017) as an upgrade to REINFORCE once REINFORCE works.

## Deliverables

- `p2_negotiation/` code with tests.
- `p2_negotiation/results/` plots:
  1. training curves
  2. learned share vs. $\frac{1}{1+\delta}$ (and the unequal-$\delta$ version)
  3. cross-play heatmap
  4. mode B metrics vs. baselines
  5. exploitability before and after adversarial retraining
- `p2_negotiation/REPORT.md` with numbers, plus a resume bullet (template in `01`).

## Pitfalls

- **Reward bugs:** sign errors or buyer/seller mix-ups when turns alternate. Unit-test the environment with hand-scripted episodes whose payoffs you've worked out on paper.
- **Self-play instability:** both sides changing at once causes oscillation. Use the opponent pool and a lower learning rate.
- **High-variance gradients:** use a baseline, large batches, and normalized advantages.
- **Early collapse:** the policy turns deterministic before exploring. Use the entropy bonus.
- **Discretization:** the theory value may fall between price bins. Use finer bins in mode A, or compare with the nearest bin.
- **Who moves first:** fix it in mode A for the theory check; randomize it in mode B.

## References (primary sources)

- Williams, "Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning," Machine Learning, 1992 (REINFORCE).
- Sutton & Barto, *Reinforcement Learning: An Introduction*, 2nd ed., 2018 (policy-gradient chapter).
- Rubinstein, "Perfect Equilibrium in a Bargaining Model," Econometrica, 1982.
- Myerson & Satterthwaite, "Efficient Mechanisms for Bilateral Trading," Journal of Economic Theory, 1983.
- Faratin, Sierra, Jennings, "Negotiation Decision Functions for Autonomous Agents," Robotics and Autonomous Systems, 1998.
- Lanctot et al., "A Unified Game-Theoretic Approach to Multiagent Reinforcement Learning," NeurIPS 2017.
- Gleave et al., "Adversarial Policies: Attacking Deep Reinforcement Learning," ICLR 2020.
- He, Chen, Balakrishnan, Liang, "Decoupling Strategy and Generation in Negotiation Dialogues," EMNLP 2018 (CraigslistBargain).
- Lewis et al., "Deal or No Deal? End-to-End Learning for Negotiation Dialogues," EMNLP 2017.
- Schulman et al., "Proximal Policy Optimization Algorithms," 2017.
