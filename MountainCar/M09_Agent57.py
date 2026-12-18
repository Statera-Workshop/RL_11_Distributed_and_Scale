# -*- coding: utf-8 -*-
"""M09. Agent57  ·  MountainCar   (단일 파일: 다른 모듈을 import하지 않음)

계보     : NGU (Never Give Up)  →  Agent57
바뀐 것   : 외적·내적 Q 분리 + bandit meta-controller로 정책 선택
게임     : MountainCar-v0 
실행     : python MountainCar/M09_Agent57.py --seed 10          (결과: runs/Agent57_MountainCar/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
분산     : 한 프로세스에서 actor(worker) 여러 개를 차례로 돌려 분산 구조를 재현한다 (실제 병렬 아님).
           actor마다 자기 환경과 (늦게 동기화되는) 파라미터 사본을 갖는다.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — Agent57   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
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
"""

import argparse
import csv
import itertools
import json
import os
import random
import time
from collections import deque

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


NAME = "Agent57_MountainCar"
ENV_ID = "MountainCar-v0"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    hidden=128, gamma=0.99, total_steps=500000, actors=8,
    n_policies=8, emb_dim=32, lr=0.0005, beta=0.3,
    gamma_max=0.997, gamma_min=0.99, buffer_size=200000, batch_size=64,
    warmup=2000, eps=0.05, knn=10, kernel_eps=0.001,
    max_sim=8.0, rnd_cap=5.0, target_update=1000, bandit_window=90,
    bandit_eps=0.5, bandit_bonus=1.0, entropy_coef=0.01,
)

# ======================================================================
# 공통 도구 (의사코드 밖): 환경, 시드, 장치, 성공 판정, 관측 인코더, 기록·판정
# ======================================================================
def make_env():
    return gym.make(ENV_ID, **ENV_KWARGS)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(prefer):
    """cuda를 요청했는데 없으면 조용히 CPU로 바꾸지 않고 멈춘다."""
    if prefer == "auto":
        prefer = "cuda" if torch.cuda.is_available() else "cpu"
    if prefer.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("device=cuda was requested but CUDA is not available")
    return torch.device(prefer)


def is_success(terminated, reward):
    """MountainCar·Acrobot·Taxi: 목표 도달 = terminated."""
    return bool(terminated)


class ObsEncoder(nn.Module):
    """연속 관측 → observation_space의 low/high로 [-1, 1] 정규화. 범위가 ±∞인 차원은 그대로 둔다."""

    def __init__(self, space):
        super().__init__()
        low = torch.as_tensor(space.low, dtype=torch.float32)
        high = torch.as_tensor(space.high, dtype=torch.float32)
        finite = torch.isfinite(low) & torch.isfinite(high)
        self.register_buffer("center", torch.where(finite, (high + low) / 2, torch.zeros_like(low)))
        self.register_buffer("scale", torch.where(finite, (high - low) / 2, torch.ones_like(low)))
        self.out_dim = int(space.shape[0])

    def forward(self, x):
        return (x.float() - self.center) / self.scale


def to_t(x, device, dtype=torch.float32):
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)


class Recorder:
    """train.csv / eval.csv / summary.json / curve.png. 판정은 학습 episode 이동 평균."""

    def __init__(self, out_dir, name, seed, window=100):
        os.makedirs(out_dir, exist_ok=True)
        self.out_dir, self.name, self.seed, self.window = out_dir, name, seed, window
        self.threshold = gym.spec(ENV_ID).reward_threshold
        self.returns, self.evals = [], []
        self.solved_episode = self.solved_step = self.first_success_step = None
        self.t0 = time.time()
        self.f_train = open(os.path.join(out_dir, "train.csv"), "w", newline="", encoding="utf-8")
        self.w_train = csv.writer(self.f_train)
        self.w_train.writerow(["step", "episode", "return", "length", "success", "ma"])
        print(f"[run] {name} env={ENV_ID} {ENV_KWARGS} seed={seed} threshold={self.threshold} out={out_dir}", flush=True)

    def episode(self, step, ret, length, success):
        self.returns.append(ret)
        ep = len(self.returns) - 1
        if success and self.first_success_step is None:
            self.first_success_step = step
        ma = float(np.mean(self.returns[-self.window:])) if len(self.returns) >= self.window else None
        if ma is not None and self.threshold is not None and self.solved_episode is None and ma >= self.threshold:
            self.solved_episode, self.solved_step = ep, step
        self.w_train.writerow([step, ep, round(ret, 4), length, int(success), "" if ma is None else round(ma, 4)])
        if ep % 100 == 0:
            self.f_train.flush()
            print(f"[ep {ep}] step={step} return={ret:.2f} ma={ma} solved={self.solved_episode}", flush=True)

    def evaluate(self, act_greedy, step, n_episodes):
        env = make_env()
        rets, succ = [], 0
        for k in range(n_episodes):
            s, _ = env.reset(seed=self.seed + 10_000 + k)
            ret = 0.0
            while True:
                s, r, terminated, truncated, _ = env.step(act_greedy(s))
                ret += float(r)
                if terminated or truncated:
                    succ += int(is_success(terminated, r))
                    break
            rets.append(ret)
        self.evals.append((step, float(np.mean(rets)), succ / n_episodes))
        env.close()

    def close(self):
        self.f_train.close()
        with open(os.path.join(self.out_dir, "eval.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["step", "eval_return_mean", "eval_success_rate"])
            w.writerows(self.evals)
        r = np.asarray(self.returns, dtype=float)
        last = r[-self.window:] if len(r) else np.zeros(1)
        summary = dict(name=self.name, env=ENV_ID, env_kwargs=ENV_KWARGS, seed=self.seed, threshold=self.threshold,
                       episodes=len(r), solved=self.solved_episode is not None, solved_episode=self.solved_episode,
                       solved_step=self.solved_step, first_success_step=self.first_success_step,
                       final_mean=float(last.mean()), final_std=float(last.std()),
                       eval_last=self.evals[-1] if self.evals else None, wall_sec=round(time.time() - self.t0, 1))
        with open(os.path.join(self.out_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 2, figsize=(12, 4))
            ax[0].plot(r, alpha=0.3, label="return")
            if len(r) >= self.window:
                ax[0].plot(np.arange(self.window - 1, len(r)), np.convolve(r, np.ones(self.window) / self.window, "valid"), label="ma100")
            if self.threshold is not None:
                ax[0].axhline(self.threshold, color="k", ls="--", lw=0.8)
            ax[0].set_title(f"{self.name} seed{self.seed}")
            ax[0].legend()
            if self.evals:
                e = np.asarray(self.evals)
                ax[1].plot(e[:, 0], e[:, 1], label="greedy eval return")
                ax[1].legend()
            fig.tight_layout()
            fig.savefig(os.path.join(self.out_dir, "curve.png"), dpi=100)
            plt.close(fig)
        except Exception as ex:
            print(f"[plot] skipped: {ex}")
        print(f"[done] solved={summary['solved']} solved_episode={self.solved_episode} "
              f"final_mean={summary['final_mean']:.3f} wall={summary['wall_sec']}s", flush=True)
        print("RL_RUN_END status=ok", flush=True)


# ======================================================================
# 신경망 (의사코드 Input)
# ======================================================================
def mlp(i, o, hidden):
    return nn.Sequential(nn.Linear(i, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, o))


class QNet(nn.Module):
    """정책 번호 j(one-hot)를 함께 받는 Q. Agent57은 외적·내적 두 머리."""

    def __init__(self, space, n_act, n_pol, hidden):
        super().__init__()
        self.enc = ObsEncoder(space)
        d = self.enc.out_dim + n_pol
        self.qe = mlp(d, n_act, hidden)
        self.qi = mlp(d, n_act, hidden)

    def heads(self, s, j1h):
        x = torch.cat([self.enc(s), j1h], -1)
        return self.qe(x), self.qi(x)


def betas_gammas(N, beta, g_max, g_min):
    """NGU의 정책 묶음: β_0 = 0, β_{N−1} = β, 사이는 sigmoid 간격;  γ_j는 g_max에서 g_min으로."""
    b = [0.0] + [beta * float(1 / (1 + np.exp(-10 * (2 * j - (N - 2)) / (N - 2)))) for j in range(1, N - 1)] + [beta]
    g = [1 - np.exp(((N - 1 - j) * np.log(1 - g_max) + j * np.log(1 - g_min)) / (N - 1)) for j in range(N)]
    return np.asarray(b, np.float32), np.asarray(g, np.float32)


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    quick = total_steps <= 5000
    if quick:
        cfg.update(warmup=300)
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    import copy
    K, N = cfg["actors"], cfg["n_policies"]
    envs = [make_env() for _ in range(K)]
    for k, e in enumerate(envs):
        e.action_space.seed(seed + k)
    space = envs[0].observation_space
    n_act = int(envs[0].action_space.n)
    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
    eye = torch.eye(N, device=device)

    # [PC] Input  : Q-network conditioned on the policy index j (one-hot) with two heads Q_e, Q_i;  embedding φ(s) trained by inverse dynamics; RND target/predictor;  N policies (β_j, γ_j)
    q = QNet(space, n_act, N, cfg["hidden"]).to(device)
    q_targ = copy.deepcopy(q)
    emb = nn.Sequential(ObsEncoder(space), mlp(space.shape[0], cfg["emb_dim"], cfg["hidden"])).to(device)
    inv = mlp(2 * cfg["emb_dim"], n_act, cfg["hidden"]).to(device)
    rnd_t = nn.Sequential(ObsEncoder(space), mlp(space.shape[0], cfg["emb_dim"], cfg["hidden"])).to(device)
    for p in rnd_t.parameters():
        p.requires_grad_(False)
    rnd_p = nn.Sequential(ObsEncoder(space), mlp(space.shape[0], cfg["emb_dim"], cfg["hidden"])).to(device)
    opt = optim.Adam(list(q.parameters()) + list(emb.parameters()) + list(inv.parameters()) + list(rnd_p.parameters()), lr=cfg["lr"])
    # [PC] Parameters : N, β_j, γ_j, kNN size k, RND modulation cap L, ε, |B|, target period C, bandit window and exploration bonus
    beta_j, gamma_j = betas_gammas(N, cfg["beta"], cfg["gamma_max"], cfg["gamma_min"])
    beta_t, gamma_t = T(beta_j), T(gamma_j)
    cap, B = cfg["buffer_size"], cfg["batch_size"]
    buf = {"s": np.zeros((cap, space.shape[0]), np.float32), "a": np.zeros(cap, np.int64), "re": np.zeros(cap, np.float32),
           "ri": np.zeros(cap, np.float32), "s2": np.zeros((cap, space.shape[0]), np.float32), "d": np.zeros(cap, np.float32),
           "j": np.zeros(cap, np.int64)}
    ptr = size = step = 0
    dm2, rnd_mu, rnd_var = 1.0, 0.0, 1.0                                              # kNN 거리², RND 오차의 이동 평균
    window = deque(maxlen=cfg["bandit_window"])                                       # (j, 외적 반환)
    first = [True] * K
    loss = torch.zeros(())
    k = 0
    # [PC] for episode = 1, … until the step budget is used do (actors in turn)
    while step < total_steps:
        env = envs[k]
        s = env.reset(seed=seed + k)[0] if first[k] else env.reset()[0]
        first[k] = False
        # [PC] Policy index j for this actor's episode: sliding-window UCB bandit over the extrinsic episode returns (meta-controller)
        if len(window) < N or rng.random() < cfg["bandit_eps"]:
            j = int(rng.integers(N)) if len(window) >= N else len(window)
        else:
            cnt = np.array([sum(1 for jj, _ in window if jj == i) for i in range(N)], dtype=float)
            mean = np.array([np.mean([g for jj, g in window if jj == i]) if cnt[i] else 0.0 for i in range(N)])
            j = int(np.argmax(mean + cfg["bandit_bonus"] * np.sqrt(np.log(len(window)) / np.maximum(cnt, 1))))
        memory, ep_ret, ep_len = [], 0.0, 0
        # [PC] for each step do
        while True:
            # [PC] a = ε-greedy on Q_e(s, j) + β_j Q_i(s, j); observe r_e, s'
            with torch.no_grad():
                qe, qi = q.heads(T(s).unsqueeze(0), eye[j:j + 1])
                qv = qe + beta_t[j] * qi
            a = int(rng.integers(n_act)) if rng.random() < cfg["eps"] else int(qv.argmax())
            s2, r, terminated, truncated, _ = env.step(a)
            # [PC] r_episodic = 1 / (√(Σ_{n ∈ kNN(φ(s'))} K(φ(s'), n)) + c) over this episode's memory;
            with torch.no_grad():
                e2 = emb(T(s2).unsqueeze(0))[0]
                if memory:
                    d2 = ((torch.stack(memory) - e2) ** 2).sum(-1)
                    nn_d2 = torch.topk(d2, min(cfg["knn"], len(memory)), largest=False).values
                    dm2 = 0.99 * dm2 + 0.01 * float(nn_d2.mean())
                    kern = cfg["kernel_eps"] / (nn_d2 / max(dm2, 1e-8) + cfg["kernel_eps"])
                    sim = float(torch.sqrt(kern.sum())) + 1e-3
                    r_ep = 0.0 if sim > cfg["max_sim"] else 1.0 / sim
                else:
                    r_ep = 1.0
                memory.append(e2)
                err = float(((rnd_p(T(s2).unsqueeze(0)) - rnd_t(T(s2).unsqueeze(0))) ** 2).sum())
                rnd_mu = 0.99 * rnd_mu + 0.01 * err
                rnd_var = 0.99 * rnd_var + 0.01 * (err - rnd_mu) ** 2
                alpha = 1 + (err - rnd_mu) / (np.sqrt(rnd_var) + 1e-8)
                r_int = r_ep * float(np.clip(alpha, 1.0, cfg["rnd_cap"]))
            for kk, v in zip(("s", "a", "re", "ri", "s2", "d", "j"), (s, a, float(r), r_int, s2, float(terminated), j)):
                buf[kk][ptr] = v
            ptr, size, step = (ptr + 1) % cap, min(size + 1, cap), step + 1
            ep_ret += float(r)
            ep_len += 1
            s = s2
            if size >= cfg["warmup"]:
                # [PC] Train φ (inverse dynamics), the RND predictor and Q on a minibatch:
                idx = rng.integers(0, size, B)
                S, S2, A_ = T(buf["s"][idx]), T(buf["s2"][idx]), torch.as_tensor(buf["a"][idx], device=device)
                Re, Ri, Dn, J = T(buf["re"][idx]), T(buf["ri"][idx]), T(buf["d"][idx]), torch.as_tensor(buf["j"][idx], device=device)
                inv_loss = F.cross_entropy(inv(torch.cat([emb(S), emb(S2)], -1)), A_)
                rnd_loss = ((rnd_p(S2) - rnd_t(S2)) ** 2).sum(-1).mean()
                qe, qi = q.heads(S, eye[J])
                with torch.no_grad():
                    qe2, qi2 = q_targ.heads(S2, eye[J])
                    g = gamma_t[J] * (1 - Dn)
                    # [PC] y_e = r_e + γ_j max Q_e(s', ·, j; θ⁻), y_i = r_i + γ_j max Q_i(s', ·, j; θ⁻) (separate heads)
                    ye = Re + g * qe2.max(-1).values
                    yi = Ri + g * qi2.max(-1).values
                q_loss = F.smooth_l1_loss(qe.gather(1, A_.unsqueeze(1)).squeeze(1), ye) + \
                    F.smooth_l1_loss(qi.gather(1, A_.unsqueeze(1)).squeeze(1), yi)
                loss = q_loss + inv_loss + rnd_loss
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(q.parameters(), 10.0)
                opt.step()
                if step % cfg["target_update"] == 0:
                    q_targ.load_state_dict(q.state_dict())
            if terminated or truncated:
                break
        rec.episode(step, ep_ret, ep_len, is_success(terminated, r))
        # [PC] Update the bandit with the episode's extrinsic return
        window.append((j, ep_ret))
        k = (k + 1) % K
        if len(rec.returns) % 20 == 0:
            print(f"[ngu] step={step} return={ep_ret:.1f} policy={j} r_int={r_int:.3f} loss={float(loss.detach()):.4f}", flush=True)
    for e in envs:
        e.close()
    torch.save(q.state_dict(), os.path.join(out_dir, "model.pt"))
    rec.close()


# ======================================================================
# 실행
# ======================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None, help="environment step budget (default: CFG['total_steps'])")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    out = os.path.join(args.out, NAME, f"seed{args.seed}")
    if os.path.exists(os.path.join(out, "summary.json")):
        print(f"[skip] already finished: {out}")
        print("RL_RUN_END status=skipped")
    else:
        train(args.seed, args.steps or CFG["total_steps"], out, args.device, NAME)

