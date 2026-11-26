import argparse
import csv
import glob
import os
import re
import numpy as np
import torch
import torch.nn as nn
import gymnasium as gym
import arm_env  # noqa: F401  "MyArm-v0" 등록

HERE = os.path.dirname(os.path.abspath(__file__))
parser = argparse.ArgumentParser()
parser.add_argument("--models", nargs="+", required=True, help="학습된 모델 .pt (예: ../results/ddqn_n3_k3_c500_seed0_best.pt, 와일드카드 가능)")
parser.add_argument("--sigmas", type=float, nargs="+", default=[0.0, 0.1, 0.2, 0.3])
parser.add_argument("--episodes", type=int, default=100, help="σ마다 평가 판 수")
parser.add_argument("--seed0", type=int, default=5000, help="reset 시드 시작 (σ마다 같은 시작 자세)")
parser.add_argument("--out", default=os.path.join(HERE, "tables", "noise_eval.csv"))
args = parser.parse_args()

COLUMNS = ["model", "method", "n_joints", "n_bins", "copy", "seed", "sigma", "episodes",
           "success_rate", "success_drop", "final_dist_mean", "steps_mean", "return_mean"]
NAME = re.compile(r"(?P<method>[a-z0-9]+)_n(?P<n>\d+)_k(?P<k>\d+)(?:_c(?P<c>\d+))?_seed(?P<seed>\d+)")   # dqn_n3_k5_c500_seed0


def load_model(path):   # train_dqn.py와 같은 구조, 크기는 저장된 가중치에서 읽음
    sd = torch.load(path, map_location="cpu")
    s_dim, h, a_dim = sd["0.weight"].shape[1], sd["0.weight"].shape[0], sd["4.weight"].shape[0]
    model = nn.Sequential(nn.Linear(s_dim, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, a_dim))
    model.load_state_dict(sd)
    model.eval()
    n = s_dim // 2
    k = int(round(a_dim ** (1 / n)))
    if k ** n != a_dim:
        raise ValueError(f"{path}: 행동 수 {a_dim}이 n_bins^{n} 꼴이 아님")
    return model, n, k


def evaluate(model, n, k, sigma):   # 탐욕 정책으로 episodes판
    env = gym.make("MyArm-v0", n_joints=n, n_bins=k, noise_sigma=sigma)
    succ, dists, steps, rets = [], [], [], []
    for i in range(args.episodes):
        s, _ = env.reset(seed=args.seed0 + i)
        ret, t = 0.0, 0
        while True:
            with torch.no_grad():
                a = int(torch.argmax(model(torch.as_tensor(s, dtype=torch.float32))))
            s, r, terminated, truncated, info = env.step(a)
            ret += r
            t += 1
            if terminated or truncated:
                break
        succ.append(float(info["is_success"]))
        dists.append(info["distance"])
        rets.append(ret)
        if info["is_success"]:
            steps.append(t)
    env.close()
    return np.mean(succ), np.mean(dists), (np.mean(steps) if steps else None), np.mean(rets)


paths = sorted({p for pattern in args.models for p in (glob.glob(pattern) or [pattern])})
rows = []
for path in paths:
    model, n, k = load_model(path)
    m = NAME.search(os.path.basename(path))
    label = m.groupdict() if m else {}
    base = None
    for sigma in args.sigmas:
        sr, dist, st, ret = evaluate(model, n, k, sigma)
        if base is None:
            base = sr   # 첫 σ(기본 0) 대비 하락률 기준
        rows.append({"model": os.path.basename(path), "method": label.get("method", ""),
                     "n_joints": n, "n_bins": k, "copy": label.get("c") or "", "seed": label.get("seed", ""),
                     "sigma": sigma, "episodes": args.episodes, "success_rate": round(sr, 4),
                     "success_drop": round((base - sr) / base, 4) if base > 0 else "",
                     "final_dist_mean": round(dist, 4), "steps_mean": round(st, 1) if st is not None else "",
                     "return_mean": round(ret, 3)})
        print(f"{os.path.basename(path)}  σ={sigma:.2f}  성공률 {sr:.3f}  최종 거리 {dist:.3f} m", flush=True)

os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
with open(args.out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=COLUMNS)
    w.writeheader()
    w.writerows(rows)
print("저장:", args.out)
