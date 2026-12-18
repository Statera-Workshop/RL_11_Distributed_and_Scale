# -*- coding: utf-8 -*-
"""M04. Ape-X  ·  MountainCar   (단일 파일: 다른 모듈을 import하지 않음)

계보     : PER  →  Ape-X
바뀐 것   : 여러 actor(서로 다른 ε) + 중앙 우선순위 replay learner
게임     : MountainCar-v0 
실행     : python MountainCar/M04_Ape_X.py --seed 10          (결과: runs/Ape_X_MountainCar/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
분산     : 한 프로세스에서 actor(worker) 여러 개를 차례로 돌려 분산 구조를 재현한다 (실제 병렬 아님).
           actor마다 자기 환경과 (늦게 동기화되는) 파라미터 사본을 갖는다.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — Ape-X   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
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


NAME = "Ape_X_MountainCar"
ENV_ID = "MountainCar-v0"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    hidden=128, gamma=0.99, total_steps=500000, actors=8,
    lr=0.0005, batch_size=64, buffer_size=100000, warmup=2000,
    n_step=3, eps_base=0.4, alpha=0.6, beta0=0.4,
    target_update=1000, refresh=50, learn_per_loop=2, entropy_coef=0.01,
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


class DuelingQ(nn.Module):
    def __init__(self, enc, n_act, hidden):
        super().__init__()
        self.enc = enc
        self.body = nn.Sequential(nn.Linear(enc.out_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.val, self.adv = nn.Linear(hidden, 1), nn.Linear(hidden, n_act)

    def forward(self, s):
        h = self.body(self.enc(s))
        a = self.adv(h)
        return self.val(h) + a - a.mean(-1, keepdim=True)


class Replay:
    """공유 replay. prioritized=True이면 비례 우선순위 (p^α 표본, 중요도 가중치 (1/(N p))^β)."""

    def __init__(self, cap, prioritized, alpha):
        self.cap, self.prioritized, self.alpha = cap, prioritized, alpha
        self.data, self.prio, self.ptr = [None] * cap, np.zeros(cap), 0
        self.size = 0

    def add(self, tr, priority=1.0):
        self.data[self.ptr] = tr
        self.prio[self.ptr] = (abs(priority) + 1e-6) ** self.alpha
        self.ptr, self.size = (self.ptr + 1) % self.cap, min(self.size + 1, self.cap)

    def sample(self, B, rng, beta):
        if self.prioritized:
            p = self.prio[:self.size] / self.prio[:self.size].sum()
            idx = rng.choice(self.size, B, p=p)
            w = (self.size * p[idx]) ** (-beta)
            w = w / w.max()
        else:
            idx, w = rng.integers(0, self.size, B), np.ones(B)
        cols = list(zip(*[self.data[i] for i in idx]))
        return idx, [np.asarray(c, dtype=np.float32) for c in cols], w.astype(np.float32)

    def update(self, idx, td):
        self.prio[idx] = (np.abs(td) + 1e-6) ** self.alpha


class NStep:
    """actor별 n-step 묶음: (s, a, Σ γ^i r_i, s_n, γ^k, terminated)."""

    def __init__(self, n, gamma):
        self.n, self.gamma, self.buf = n, gamma, deque()

    def push(self, s, a, r, s2, term, end):
        self.buf.append((s, a, r, s2, term))
        out = []
        while self.buf and (len(self.buf) >= self.n or end):
            R, g, last = 0.0, 1.0, None
            for (_, _, ri, s2i, ti) in self.buf:
                R += g * ri
                g *= self.gamma
                last = (s2i, ti)
                if ti:
                    break
            s0, a0 = self.buf[0][0], self.buf[0][1]
            out.append((s0, a0, R, last[0], g, float(last[1])))
            self.buf.popleft()
            if not end:
                break
        return out


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    quick = total_steps <= 5000
    if quick:
        cfg.update(actors=2, warmup=300)
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    import copy
    K = cfg["actors"]
    envs = [make_env() for _ in range(K)]
    obs = []
    for k, e in enumerate(envs):
        e.action_space.seed(seed + k)
        obs.append(e.reset(seed=seed + k)[0])
    space, act_space = envs[0].observation_space, envs[0].action_space
    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
    ep_ret, ep_len = [0.0] * K, [0] * K

    # [PC] Input  : learner dueling Q-network θ, target θ⁻; K actors with ε_k = ε^(1 + 7k/(K−1)) and copies θ_k;
    n_act = int(act_space.n)
    q = DuelingQ(ObsEncoder(space), n_act, cfg["hidden"]).to(device)
    params = list(q.parameters())
    q_targ = copy.deepcopy(q)
    copies = [copy.deepcopy(q) for _ in range(K)]
    eps_k = [cfg["eps_base"] ** (1 + 7 * k / max(1, K - 1)) for k in range(K)]                 # actor별 ε
    opt = optim.Adam(params, lr=cfg["lr"])
    D = Replay(cfg["buffer_size"], True, cfg["alpha"])                                    # 우선순위 replay
    nsteps = [NStep(cfg["n_step"], cfg["gamma"]) for _ in range(K)]
    # [PC] Parameters : n-step n, γ, |B|, α, β, target period C, refresh period U
    B, gamma = cfg["batch_size"], cfg["gamma"]
    step, learn_steps, loss = 0, 0, torch.zeros(())
    # [PC] for step = 1, … until the step budget is used do
    while step < total_steps:
        # [PC] for each actor k: ε_k-greedy step with θ_k; form n-step transitions; compute their initial priority |δ| with θ_k; add to D
        for k in range(K):
            s = obs[k]
            with torch.no_grad():
                eps = eps_k[k]
                a = int(rng.integers(n_act)) if rng.random() < eps else int(copies[k](T(s).unsqueeze(0)).argmax())
            s2, r, terminated, truncated, _ = envs[k].step(a)
            step += 1
            ep_ret[k] += float(r)
            ep_len[k] += 1
            for tr in nsteps[k].push(s, a, float(r), s2, float(terminated), terminated or truncated):
                with torch.no_grad():                                                      # 초기 우선순위: actor 사본으로 |δ|
                    qs, qn = copies[k](T(tr[0]).unsqueeze(0))[0, tr[1]], copies[k](T(tr[3]).unsqueeze(0)).max()
                    td = float(tr[2] + tr[4] * (1 - tr[5]) * qn - qs)
                D.add(tr, td)
            obs[k] = s2
            if terminated or truncated:
                rec.episode(step, ep_ret[k], ep_len[k], is_success(terminated, r))
                ep_ret[k], ep_len[k] = 0.0, 0
                obs[k] = envs[k].reset()[0]
        if D.size < cfg["warmup"]:
            continue
        for _ in range(cfg["learn_per_loop"]):
            # [PC] Learner: sample by priority, double-Q n-step target y = R^(n) + γ^n Q(s_n, argmax Q(s_n; θ); θ⁻),
            beta = min(1.0, cfg.get("beta0", 0.4) + step / total_steps * (1 - cfg.get("beta0", 0.4)))
            idx, (s_, a_, R_, s2_, g_, d_), w = D.sample(B, rng, beta)
            S, S2, Rt, G, Dn, W = T(s_), T(s2_), T(R_), T(g_), T(d_), T(w)
            Aa = torch.as_tensor(a_, device=device).long()
            with torch.no_grad():
                a_star = q(S2).argmax(-1, keepdim=True)                                       # double Q
                y = Rt + G * (1 - Dn) * q_targ(S2).gather(1, a_star).squeeze(1)
            qsa = q(S).gather(1, Aa.unsqueeze(1)).squeeze(1)
            td = y - qsa
            loss = (W * F.smooth_l1_loss(qsa, y, reduction="none")).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 10.0)
            opt.step()
            D.update(idx, td.detach().cpu().numpy())
            learn_steps += 1
        # [PC] Every U learner steps the actors fetch θ; every C steps θ⁻ ← θ
        if learn_steps % cfg["refresh"] == 0:
            for cp in copies:
                cp.load_state_dict(q.state_dict())
        if learn_steps % cfg["target_update"] == 0:
            q_targ.load_state_dict(q.state_dict())
        if learn_steps % 5000 == 0:
            print(f"[dist] step={step} learn={learn_steps} last_return={rec.returns[-1] if rec.returns else 0:.2f} "
                  f"loss={float(loss.detach()):.4f}", flush=True)
    for e in envs:
        e.close()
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

