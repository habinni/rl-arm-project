import argparse
import csv
import os
import numpy as np
import gymnasium as gym
import arm_env  # noqa: F401  "MyArm-v0" 등록
from hand_controller import run_episode

parser = argparse.ArgumentParser()
parser.add_argument("--episodes", type=int, default=200, help="조건마다 무작위 행동 판 수")
parser.add_argument("--ctrl-episodes", type=int, default=200, help="조건마다 손 제어기 판 수")
parser.add_argument("--seed0", type=int, default=20000, help="reset 시드 시작 (학습·평가 시드와 겹치지 않게)")
parser.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables", "difficulty.csv"))
args = parser.parse_args()

COLUMNS = ["n_joints", "n_bins", "n_actions", "policy", "episodes", "success_rate",
           "min_dist_mean", "min_dist_std", "steps_mean", "steps_std"]


def random_episode(env, seed):   # 무작위 행동으로 한 판, (성공 여부, 걸린 step, 최소 거리)
    _, info = env.reset(seed=seed)
    min_dist, steps = info["distance"], 0
    while True:
        _, _, terminated, truncated, info = env.step(env.action_space.sample())
        steps += 1
        min_dist = min(min_dist, info["distance"])
        if terminated or truncated:
            return info["is_success"], steps, min_dist


def summarize(n, k, policy, runs):   # 판별 결과 → CSV 한 줄
    succ = np.array([r[0] for r in runs], dtype=float)
    steps = np.array([r[1] for r in runs if r[0]], dtype=float)   # 성공한 판만
    dist = np.array([r[2] for r in runs])
    return {"n_joints": n, "n_bins": k, "n_actions": k ** n, "policy": policy, "episodes": len(runs),
            "success_rate": round(succ.mean(), 4),
            "min_dist_mean": round(dist.mean(), 4), "min_dist_std": round(dist.std(), 4),
            "steps_mean": round(steps.mean(), 1) if len(steps) else "",
            "steps_std": round(steps.std(), 1) if len(steps) else ""}


rows = []
for k in (3, 5):
    for n in (2, 3, 4):
        env = gym.make("MyArm-v0", n_joints=n, n_bins=k)
        env.action_space.seed(args.seed0)
        runs = [random_episode(env, args.seed0 + i) for i in range(args.episodes)]
        rows.append(summarize(n, k, "random", runs))
        runs = [run_episode(env, args.seed0 + i) for i in range(args.ctrl_episodes)]
        rows.append(summarize(n, k, "controller", runs))
        env.close()
        for r in rows[-2:]:
            print(f"n={n} k={k} 행동 {k ** n:>3}개 {r['policy']:<10} 성공률 {r['success_rate']:.3f}  "
                  f"최소 거리 {r['min_dist_mean']:.3f}±{r['min_dist_std']:.3f} m  "
                  f"성공 step {r['steps_mean']}±{r['steps_std']}", flush=True)

os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
with open(args.out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=COLUMNS)
    w.writeheader()
    w.writerows(rows)
print("저장:", args.out)
