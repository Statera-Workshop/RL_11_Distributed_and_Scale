# -*- coding: utf-8 -*-
"""G04. DD-PPO  ·  MountainCarContinuous   (단일 파일: 다른 모듈을 import하지 않음)

계보     : Distributed PPO (DPPO)  →  DD-PPO
바뀐 것   : 중앙 서버 없는 all-reduce + 느린 worker 선점
게임     : MountainCarContinuous-v0 
실행     : python MountainCarContinuous/G04_DD_PPO.py --seed 10          (결과: runs/DD_PPO_MountainCarContinuous/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
분산     : 한 프로세스에서 actor(worker) 여러 개를 차례로 돌려 분산 구조를 재현한다 (실제 병렬 아님).
           actor마다 자기 환경과 (늦게 동기화되는) 파라미터 사본을 갖는다.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — DD-PPO   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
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


NAME = "DD_PPO_MountainCarContinuous"
ENV_ID = "MountainCarContinuous-v0"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    hidden=64, gamma=0.99, total_steps=500000, actors=8,
    lr=0.0003, rollout_len=256, epochs=10, minibatches=4,
    clip=0.2, gae_lambda=0.95, preempt=0.6, log_every=10,
    entropy_coef=0.0,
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
# 신경망 (의사코드 Input): actor-critic
# ======================================================================
class ActorCritic(nn.Module):
    def __init__(self, space, act_space, hidden):
        super().__init__()
        self.enc = ObsEncoder(space)
        d = self.enc.out_dim
        out = int(act_space.shape[0])
        self.log_std = nn.Parameter(torch.full((out,), -0.5))
        self.pi = nn.Sequential(nn.Linear(d, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, out))
        self.v = nn.Sequential(nn.Linear(d, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def dist(self, s):
        x = self.pi(self.enc(s))
        return torch.distributions.Independent(torch.distributions.Normal(x, self.log_std.exp().expand_as(x)), 1)

    def value(self, s):
        return self.v(self.enc(s)).squeeze(-1)


class Actor:
    """actor(worker) 하나: 자기 환경, 현재 관측, episode 누적값. 시드는 첫 reset에만 준다."""

    def __init__(self, k, seed):
        self.env = make_env()
        self.env.action_space.seed(seed + k)
        self.s, _ = self.env.reset(seed=seed + k)
        self.ret, self.len = 0.0, 0


def run_actor(actor, net, n, device, rec, counter, low=None, high=None):
    """net(정책 사본)으로 최대 n step. 반환: dict of lists (s, a, r, s2, term, end, logp)."""
    out = {k: [] for k in ("s", "a", "r", "s2", "term", "end", "logp")}
    for _ in range(n):
        with torch.no_grad():
            d = net.dist(torch.as_tensor(np.asarray(actor.s), dtype=torch.float32, device=device).unsqueeze(0))
            a = d.sample()
            logp = float(d.log_prob(a))
        a = a[0].cpu().numpy()
        a_env = np.clip(a, low, high)
        s2, r, terminated, truncated, _ = actor.env.step(a_env)
        for k, v in zip(out, (actor.s, a, float(r), s2, float(terminated), float(terminated or truncated), logp)):
            out[k].append(v)
        actor.ret += float(r)
        actor.len += 1
        counter[0] += 1
        actor.s = s2
        if terminated or truncated:
            rec.episode(counter[0], actor.ret, actor.len, is_success(terminated, r))
            actor.s, _ = actor.env.reset()
            actor.ret, actor.len = 0.0, 0
    return out


def to_batch(rolls, device):
    """K개의 같은 길이 rollout → (K, T, ...) 텐서."""
    T = lambda x, dt=torch.float32: torch.as_tensor(np.asarray(x), dtype=dt, device=device)
    adt = torch.float32
    return {k: T([r[k] for r in rolls], adt if k == "a" else torch.float32) for k in rolls[0]}


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    quick = total_steps <= 5000
    if quick:
        cfg.update(actors=2, rollout_len=min(cfg.get("rollout_len", 64), 64), epochs=min(cfg.get("epochs", 1), 2))
    seed_everything(seed)
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    probe = make_env()
    space, act_space = probe.observation_space, probe.action_space
    low, high = act_space.low, act_space.high
    probe.close()
    import copy

    # [PC] Input  : actor-critic π, V (θ); K workers, decentralized (no parameter server): gradients are all-reduced (averaged)
    net = ActorCritic(space, act_space, cfg["hidden"]).to(device)
    K = cfg["actors"]
    actors = [Actor(k, seed) for k in range(K)]
    counter = [0]
    # [PC] Parameters : rollout length T per worker, preemption fraction p, GAE λ, PPO clip ε, epochs E, minibatches M
    gamma, beta = cfg["gamma"], cfg["entropy_coef"]
    opt = optim.Adam(net.parameters(), lr=cfg["lr"])
    speed = np.random.default_rng(seed).uniform(0.5, 1.5, K)                   # worker별 속도 (고정): 느린 worker가 선점됨
    updates = 0
    # [PC] for iteration = 1, … until the step budget is used do
    while counter[0] < total_steps:
        # [PC] Workers collect in parallel; once a fraction p of them have T steps, the others are preempted (their partial rollouts are kept)
        rng_p = np.random.default_rng(seed * 1000 + updates)
        rolls = [{k: [] for k in ("s", "a", "r", "s2", "term", "end", "logp")} for _ in range(K)]
        while sum(len(r["r"]) >= cfg["rollout_len"] for r in rolls) < cfg["preempt"] * K:
            for k in range(K):
                if len(rolls[k]["r"]) < cfg["rollout_len"] and rng_p.random() < speed[k] / 1.5:
                    step = run_actor(actors[k], net, 1, device, rec, counter, low, high)
                    for kk in step:
                        rolls[k][kk] += step[kk]
        rolls = [r for r in rolls if len(r["r"]) > 0]
        # [PC] Advantages by GAE(λ) per worker (bootstrap at time-limit truncation)
        data = []
        for ro in rolls:
            Tn = lambda x, dt=torch.float32: torch.as_tensor(np.asarray(x), dtype=dt, device=device)
            S, S2, R_, TE, EN = Tn(ro["s"]), Tn(ro["s2"]), Tn(ro["r"]), Tn(ro["term"]), Tn(ro["end"])
            Aa = Tn(ro["a"])
            with torch.no_grad():
                v, vn = net.value(S), net.value(S2)
                delta = R_ + gamma * (1 - TE) * vn - v
                adv, last = torch.zeros_like(R_), 0.0
                for t in reversed(range(len(R_))):
                    last = delta[t] + gamma * cfg["gae_lambda"] * (1 - EN[t]) * last
                    adv[t] = last
            data.append(dict(s=S, a=Aa, logp=Tn(ro["logp"]), adv=(adv - adv.mean()) / (adv.std() + 1e-8) if len(adv) > 1 else adv,
                             ret=adv + v))
        # [PC] for epoch = 1, E and each minibatch index m do
        for _ in range(cfg["epochs"]):
            parts = [torch.randperm(len(dd["adv"]), device=device).chunk(cfg["minibatches"]) for dd in data]
            for m in range(cfg["minibatches"]):
                opt.zero_grad()
                # [PC] each worker computes the PPO clipped-surrogate + value + entropy gradient on its own minibatch m
                for dd, pp in zip(data, parts):
                    if m >= len(pp):
                        continue
                    idx = pp[m]
                    d = net.dist(dd["s"][idx])
                    r_ = torch.exp(d.log_prob(dd["a"][idx]) - dd["logp"][idx])
                    surr = torch.min(r_ * dd["adv"][idx], r_.clamp(1 - cfg["clip"], 1 + cfg["clip"]) * dd["adv"][idx])
                    loss = -surr.mean() + 0.5 * ((net.value(dd["s"][idx]) - dd["ret"][idx]) ** 2).mean() - beta * d.entropy().mean()
                    (loss / len(data)).backward()                                           # 평균 = all-reduce / 서버 합산
                # [PC] average the K gradients (all-reduce, no server) and take one Adam step
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
        updates += 1
        if updates % cfg["log_every"] == 0:
            print(f"[dist] step={counter[0]} updates={updates} last_return={rec.returns[-1] if rec.returns else 0:.2f} "
                  f"loss={float(loss.detach()):.4f}", flush=True)
    for a in actors:
        a.env.close()
    torch.save(net.state_dict(), os.path.join(out_dir, "model.pt"))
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

