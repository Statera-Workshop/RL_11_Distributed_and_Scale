# WG-RL-11 Distributed_and_Scale

> Reinforcement-learning working group (Statera-Workshop) · Book: Vol30 Ch09 (09_03~09_05) · Environments: HalfCheetah, MountainCar, MountainCarContinuous

Distributed agents and exploration at scale.

Model information in this README is generated from the working-group model list (Excel); each pseudocode block is copied from the header of its code file.

## Models

| ID | Algorithm | Parent → change | Code (one file per environment) | Status | WikiDocs | Book |
|---|---|---|---|---|---|---|
| G03 | Distributed PPO | F08 → synchronous gradient aggregation | [HalfCheetah](HalfCheetah/G03_DPPO.py)<br>[MountainCarContinuous](MountainCarContinuous/G03_DPPO.py) | Planned | G-03 | V30 09_03 |
| G04 | DD-PPO | G03 → decentralized all-reduce, preemption | [HalfCheetah](HalfCheetah/G04_DD_PPO.py)<br>[MountainCarContinuous](MountainCarContinuous/G04_DD_PPO.py) | Planned | G-04 | V30 09_03 |
| G05 | Asynchronous PPO | G03 → asynchronous rollouts + V-trace | [HalfCheetah](HalfCheetah/G05_APPO.py)<br>[MountainCarContinuous](MountainCarContinuous/G05_APPO.py) | Planned | G-05 | V30 09_03 |
| M01 | GORILA | E04 → actors, learners and parameter server | [MountainCar](MountainCar/M01_GORILA.py) | Planned | M-02 | V30 09_03 |
| M02 | IMPALA | F03 → actor-learner split + V-trace | [MountainCar](MountainCar/M02_IMPALA.py)<br>[MountainCarContinuous](MountainCarContinuous/M02_IMPALA.py) | Planned | M-03 | V30 09_03 |
| M03 | SEED RL | M02 → centralized inference on the learner | [MountainCar](MountainCar/M03_SEED_RL.py)<br>[MountainCarContinuous](MountainCarContinuous/M03_SEED_RL.py) | Planned | M-04 | V30 09_03 |
| M04 | Ape-X | E07 → many actors + central prioritized learner | [MountainCar](MountainCar/M04_Ape_X.py)<br>[MountainCarContinuous](MountainCarContinuous/M04_Ape_X.py) | Planned | M-05 | V30 09_03 |
| M06 | QT-Opt | E04 → continuous Q-learning with CEM argmax | [MountainCarContinuous](MountainCarContinuous/M06_QT_Opt.py) | Planned | M-07 | V30 09_03 |
| M07 | Never Give Up | L05 → episodic + life-long intrinsic reward | [MountainCar](MountainCar/M07_NGU.py) | Planned | M-08 | V30 09_04 |
| M09 | Agent57 | M07 → meta-controller over exploration levels | [MountainCar](MountainCar/M09_Agent57.py) | Planned | M-10 | V30 09_04 |

10 of 10 models have code.

## Results (report seeds 10-14)

| Run | Seeds | Solved | Mean solved episode | Final 100-episode mean | Other metrics (mean) |
|---|---|---|---|---|---|
| APPO_HalfCheetah | 5 | 0/5 | - | 1369.468 | - |
| APPO_MountainCarContinuous | 5 | 0/5 | - | -1.074 | - |
| Agent57_MountainCar | 5 | 1/5 | 1548 | -156.080 | - |
| Ape_X_MountainCar | 5 | 3/5 | 2581 | -113.004 | - |
| Ape_X_MountainCarContinuous | 5 | 0/5 | - | -11.445 | - |
| DD_PPO_HalfCheetah | 5 | 0/5 | - | 2228.965 | - |
| DD_PPO_MountainCarContinuous | 5 | 3/5 | 844 | 56.110 | - |
| DPPO_HalfCheetah | 5 | 0/5 | - | 1821.776 | - |
| DPPO_MountainCarContinuous | 5 | 2/5 | 1013 | 37.192 | - |
| GORILA_MountainCar | 5 | 0/5 | - | -161.398 | - |
| IMPALA_MountainCar | 5 | 0/5 | - | -200.000 | - |
| IMPALA_MountainCarContinuous | 5 | 0/5 | - | -60.627 | - |
| NGU_MountainCar | 5 | 1/5 | 1327 | -158.008 | - |
| QT_Opt_MountainCarContinuous | 5 | 0/5 | - | -3.331 | - |
| SEED_RL_MountainCar | 5 | 0/5 | - | -200.000 | - |
| SEED_RL_MountainCarContinuous | 5 | 0/5 | - | -33.206 | - |

Source: results/summary.csv; curves: results/curves/

## Learning check (1 seed, about 25% of the full budget)

A quick check that each model learns at all; not a benchmark result. Full tuning (seeds 0-2) and report runs (seeds 10-14) are planned for 2027.

| Run | Seed | First 10% mean | Final mean | Verdict | Basis |
|---|---|---|---|---|---|
| Agent57_MountainCar | 1 | -197.759 | -114.42 | learns | gain +83.34 |
| Ape_X_MountainCar | 1 | -200.0 | -191.8 | needs tuning (2027) | gain +8.20 |
| Ape_X_MountainCarContinuous | 1 | -7.364 | -9.619 | needs tuning (2027) | gain -2.26 |
| APPO_HalfCheetah | 1 | -220.787 | 277.346 | learns | gain +498.13 |
| APPO_MountainCarContinuous | 1 | -29.638 | -18.837 | learns | gain +10.80 |
| DD_PPO_HalfCheetah | 1 | -220.376 | 530.353 | learns | gain +750.73 |
| DD_PPO_MountainCarContinuous | 1 | -28.956 | -15.064 | learns | gain +13.89 |
| DPPO_HalfCheetah | 1 | -251.742 | 532.796 | learns | gain +784.54 |
| DPPO_MountainCarContinuous | 1 | -28.94 | -15.987 | learns | gain +12.95 |
| GORILA_MountainCar | 1 | -200.0 | -200.0 | needs tuning (2027) | gain +0.00 |
| IMPALA_MountainCar | 1 | -200.0 | -200.0 | needs tuning (2027) | gain +0.00 |
| IMPALA_MountainCarContinuous | 1 | -29.784 | -11.407 | learns | gain +18.38 |
| NGU_MountainCar | 1 | -199.367 | -122.13 | learns | gain +77.24 |
| QT_Opt_MountainCarContinuous | 1 | -12.164 | -4.19 | learns | gain +7.97 |
| SEED_RL_MountainCar | 1 | -200.0 | -200.0 | needs tuning (2027) | gain +0.00 |
| SEED_RL_MountainCarContinuous | 1 | -29.646 | -25.076 | learns | gain +4.57 |

11 of 16 runs learn. Source: results/learning_check.csv

## How to run (Windows 10, Anaconda Prompt)

```
conda activate rl
cd WG-RL-11_Distributed_and_Scale
python <Environment>\<ID>_<Algorithm>.py --seed 10
```

Each run writes `runs/<Algorithm>_<Environment>/seed<k>/` (`summary.json`, a CSV log, `curve.png`). A finished run is skipped when started again.

## Code conventions

- One file per algorithm and environment; no imports from other project modules.
- `# [PC] ...` comments inside `train()` are the matching pseudocode lines, in pseudocode order.
- Only `terminated` ends the bootstrap target; time-limit truncation (`truncated`) bootstraps. The seed is given at the first reset only.
- Judgment: 100-episode moving average of training returns >= the Gymnasium `reward_threshold` (FrozenLake uses `is_slippery=False`).
- The files are generated from shared blocks by `tools/build_single.py` in WG-RL-13; edit the generator, not the files.
- Distributed architectures are reproduced in one process: K actors (workers) are stepped in turn, each with its own environment and its own, possibly stale, copy of the parameters. The algorithmic differences (V-trace correction, stale behavior policies, prioritized replay with per-actor ε, gradient averaging, preemption of slow workers) are implemented; wall-clock parallel speed-up is not.
- NGU and Agent57 use a feed-forward Q-network with 1-step targets and uniform replay instead of R2D2's recurrent learner.

## Pseudocode

One indentation level = 4 spaces; ◀ marks a line changed relative to the parent algorithm.

### G03 Distributed PPO

Parent: F08 · Change: synchronous gradient aggregation

```text
Input  : actor-critic π, V (θ); K workers with their own environments, synchronized every iteration   ◀
    (one process: the K actors are stepped in turn, each with its own environment and its own, possibly stale, copy of θ)
Parameters : rollout length T per worker, GAE λ, PPO clip ε, epochs E, minibatches M, γ, β
for iteration = 1, … until the step budget is used do
    Each worker k collects T steps with the current θ
    Advantages by GAE(λ) per worker (bootstrap at time-limit truncation)
    for epoch = 1, E and each minibatch index m do
        each worker computes the PPO clipped-surrogate + value + entropy gradient on its own minibatch m   ◀
        average the K gradients (parameter server) and take one Adam step   ◀
end for
```

### G04 DD-PPO

Parent: G03 · Change: decentralized all-reduce, preemption

```text
Input  : actor-critic π, V (θ); K workers, decentralized (no parameter server): gradients are all-reduced (averaged)   ◀
    (one process: the K actors are stepped in turn, each with its own environment and its own, possibly stale, copy of θ)
Parameters : rollout length T per worker, preemption fraction p, GAE λ, PPO clip ε, epochs E, minibatches M
for iteration = 1, … until the step budget is used do
    Workers collect in parallel; once a fraction p of them have T steps, the others are preempted (their partial rollouts are kept)
    Advantages by GAE(λ) per worker (bootstrap at time-limit truncation)
    for epoch = 1, E and each minibatch index m do
        each worker computes the PPO clipped-surrogate + value + entropy gradient on its own minibatch m   ◀
        average the K gradients (all-reduce, no server) and take one Adam step   ◀
end for
```

### G05 Asynchronous PPO

Parent: G03 · Change: asynchronous rollouts + V-trace

```text
Input  : learner actor-critic π, V (θ); K actors with stale copies (refreshed every U learner updates)   ◀
    (one process: the K actors are stepped in turn, each with its own environment and its own, possibly stale, copy of θ)
Parameters : unroll length T, V-trace clips, PPO clip ε, epochs E, actor refresh period U, γ, β
for iteration = 1, … until the step budget is used do
    Each actor k collects an unroll of T steps with its stale policy μ, storing log μ(a | s)   ◀
    V-trace on the batch with the learner's π:  ρ_t = min(ρ̄, π/μ), c_t = min(c̄, π/μ),
        v_s = V(x_s) + Σ_t γ^{t−s} (Π_{i<t} c_i) ρ_t (r_t + γ V(x_{t+1}) − V(x_t))
    for epoch = 1, E: maximize min(r Â, clip(r, 1 ± ε) Â) with Â = ρ_t (r_t + γ v_{t+1} − V(x_t)), r = π/μ; regress V on v_s   ◀
    Refresh the actors' copies every U learner updates   ◀
end for
```

### M01 GORILA

Parent: E04 · Change: actors, learners and parameter server

```text
Input  : parameter server θ (Q-network), target θ⁻; K actors with copies refreshed every U learner steps; shared replay D   ◀
    (one process: the K actors are stepped in turn, each with its own environment and its own, possibly stale, copy of θ)
Parameters : ε schedule, γ, |B|, target period C, refresh period U
for step = 1, … until the step budget is used do
    for each actor k: ε-greedy step with its copy θ_k; store the transition in D   ◀
    Learner: minibatch from D, y = r + γ (1 − d) max_a' Q(s', a'; θ⁻), gradient of (y − Q(s, a; θ))² sent to the parameter server
    Every U learner steps: actors fetch θ; every C steps θ⁻ ← θ   ◀
end for
```

### M02 IMPALA

Parent: F03 · Change: actor-learner split + V-trace

```text
Input  : learner actor-critic π, V (θ); K actors that act with a stale copy μ = π(·; θ_old), refreshed every U learner updates   ◀
    (one process: the K actors are stepped in turn, each with its own environment and its own, possibly stale, copy of θ)
Parameters : unroll length T, V-trace clips ρ̄ = c̄ = 1, actor refresh period U, γ, β
for iteration = 1, … until the step budget is used do
    Each actor k collects an unroll of T steps with its stale policy μ, storing log μ(a | s)   ◀
    V-trace on the batch with the learner's π:  ρ_t = min(ρ̄, π/μ), c_t = min(c̄, π/μ),
        v_s = V(x_s) + Σ_t γ^{t−s} (Π_{i<t} c_i) ρ_t (r_t + γ V(x_{t+1}) − V(x_t))
    Learner step: −log π(a_t) ρ_t (r_t + γ v_{t+1} − V(x_t)) + ½ (v_s − V(x_s))² − β H(π)
    Refresh the actors' copies every U learner updates   ◀
end for
```

### M03 SEED RL

Parent: M02 · Change: centralized inference on the learner

```text
Input  : learner actor-critic π, V (θ); K actors that only step environments, actions are computed by the learner (no actor copy)   ◀
    (one process: the K actors are stepped in turn, each with its own environment and its own, possibly stale, copy of θ)
Parameters : unroll length T, V-trace clips ρ̄ = c̄ = 1, γ, β
for iteration = 1, … until the step budget is used do
    Each actor k collects an unroll of T steps with actions from the learner's current π (inference on the learner), storing log π(a | s)   ◀
    V-trace on the batch with the learner's π:  ρ_t = min(ρ̄, π/μ), c_t = min(c̄, π/μ),
        v_s = V(x_s) + Σ_t γ^{t−s} (Π_{i<t} c_i) ρ_t (r_t + γ V(x_{t+1}) − V(x_t))
    Learner step: −log π(a_t) ρ_t (r_t + γ v_{t+1} − V(x_t)) + ½ (v_s − V(x_s))² − β H(π)
    No actor copies to refresh (the learner already acted with θ)   ◀
end for
```

### M04 Ape-X

Parent: E07 · Change: many actors + central prioritized learner

```text
Input  : learner dueling Q-network θ, target θ⁻; K actors with ε_k = ε^(1 + 7k/(K−1)) and copies θ_k;   ◀
    prioritized replay D (proportional, α, β)
    (one process: the K actors are stepped in turn, each with its own environment and its own, possibly stale, copy of θ)
Parameters : n-step n, γ, |B|, α, β, target period C, refresh period U
for step = 1, … until the step budget is used do
    for each actor k: ε_k-greedy step with θ_k; form n-step transitions; compute their initial priority |δ| with θ_k; add to D   ◀
    Learner: sample by priority, double-Q n-step target y = R^(n) + γ^n Q(s_n, argmax Q(s_n; θ); θ⁻),
        importance weights (1/(N p))^β, update the priorities with the new |δ|
    Every U learner steps the actors fetch θ; every C steps θ⁻ ← θ   ◀
end for
```

### M06 QT-Opt

Parent: E04 · Change: continuous Q-learning with CEM argmax

```text
Input  : Q(s, a; θ) on continuous actions, two target networks θ₁⁻, θ₂⁻ (lagged copies); K collectors; replay D   ◀
    (one process: the K actors are stepped in turn, each with its own environment and its own, possibly stale, copy of θ)
Parameters : CEM iterations, samples, elites; γ, |B|, ε (random action probability), target periods
for step = 1, … until the step budget is used do
    for each collector k: a = CEM-argmax_a Q(s, a) (random with probability ε); store in D   ◀
    Learner: y = r + γ (1 − d) min(Q(s', a*; θ₁⁻), Q(s', a*; θ₂⁻)),  a* = CEM-argmax_a Q(s', a; θ₁⁻);  minimize (y − Q(s, a))²   ◀
    Update the lagged targets (θ₂⁻ ← θ₁⁻ ← θ) every C steps
end for
```

### M07 Never Give Up

Parent: L05 · Change: episodic + life-long intrinsic reward

```text
Input  : Q-network conditioned on the policy index j (one-hot);  embedding φ(s) trained by inverse dynamics; RND target/predictor;  N policies (β_j, γ_j)   ◀
    feed-forward network instead of R2D2's LSTM, 1-step targets with uniform replay (simplification)
    (one process: the K actors are stepped in turn, each with its own environment and its own, possibly stale, copy of θ)
Parameters : N, β_j, γ_j, kNN size k, RND modulation cap L, ε, |B|, target period C
for episode = 1, … until the step budget is used do (actors in turn)
    Policy index j for this actor's episode: fixed per actor (actor k uses j = k mod N)
    for each step do
        a = ε-greedy on Q(s, j); observe r_e, s'
        r_episodic = 1 / (√(Σ_{n ∈ kNN(φ(s'))} K(φ(s'), n)) + c) over this episode's memory;   ◀
            α = 1 + (‖RND‖ − μ)/σ;  r_i = r_episodic · clip(α, 1, L);  store (s, a, r_e, r_i, s', d, j)
        Train φ (inverse dynamics), the RND predictor and Q on a minibatch:
            y = r_e + β_j r_i + γ_j max_a' Q(s', a', j; θ⁻)
    end for
    Next actor (θ⁻ ← θ every C learner steps)
end for
```

### M09 Agent57

Parent: M07 · Change: meta-controller over exploration levels

```text
Input  : Q-network conditioned on the policy index j (one-hot) with two heads Q_e, Q_i;  embedding φ(s) trained by inverse dynamics; RND target/predictor;  N policies (β_j, γ_j)   ◀
    feed-forward network instead of R2D2's LSTM, 1-step targets with uniform replay (simplification)
    (one process: the K actors are stepped in turn, each with its own environment and its own, possibly stale, copy of θ)
Parameters : N, β_j, γ_j, kNN size k, RND modulation cap L, ε, |B|, target period C, bandit window and exploration bonus
for episode = 1, … until the step budget is used do (actors in turn)
    Policy index j for this actor's episode: sliding-window UCB bandit over the extrinsic episode returns (meta-controller)   ◀
    for each step do
        a = ε-greedy on Q_e(s, j) + β_j Q_i(s, j); observe r_e, s'
        r_episodic = 1 / (√(Σ_{n ∈ kNN(φ(s'))} K(φ(s'), n)) + c) over this episode's memory;   ◀
            α = 1 + (‖RND‖ − μ)/σ;  r_i = r_episodic · clip(α, 1, L);  store (s, a, r_e, r_i, s', d, j)
        Train φ (inverse dynamics), the RND predictor and Q on a minibatch:
            y_e = r_e + γ_j max Q_e(s', ·, j; θ⁻), y_i = r_i + γ_j max Q_i(s', ·, j; θ⁻) (separate heads)   ◀
    end for
    Update the bandit with the episode's extrinsic return   ◀
end for
```

## Sources

- Table of contents: WikiDocs 7888 (Deep Learning Bible, reinforcement learning)
- Model list: RL_Model_List.xlsx

## License

MIT (see LICENSE).
