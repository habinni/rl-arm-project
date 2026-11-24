"""표 방식 Q-learning (B 담당)

연속 상태(실수 벡터)를 차원마다 --state-bins 칸으로 나눠 표의 한 칸(정수 튜플)으로 바꾼 뒤
6강 Q-learning 갱신식을 그대로 쓴다.

  Q(s, a) ← Q(s, a) + α [ r + γ max_a′ Q(s′, a′) − Q(s, a) ]     (종료면 r만)

칸 경계 정하기
  관측 범위가 유한하면 그 범위를, 무한하면(속도 등) 학습 전에 무작위 행동으로 --bounds-steps 만큼 돌려
  차원마다 1~99 백분위수를 범위로 쓴다. 범위 밖 값은 맨 끝 칸에 들어간다.
  --obs-low / --obs-high 로 직접 정해도 된다.

표는 방문한 칸만 저장한다 (dict). 시작할 때 '표 전체 크기'를 출력하고, 끝날 때 '실제로 방문한 칸 수'를
출력한다 → 자유도가 늘면 표가 얼마나 커지는지 논문에 쓸 수 있다.

기록 방식과 공통 인자는 experiments/train_qnet.py 와 같다.

CSV 열: common.EpisodeLogger의 9개 열 + 맨 뒤 두 열
  visited_states : 그 판이 끝났을 때까지 방문한 상태 칸 수 (누적)
  visited_frac   : 방문한 상태 칸 수 / 전체 상태 칸 수 (state_bins^상태차원). 표를 얼마나 채웠는지

실행 예 (experiments 폴더에서)
  python ../agents/train_tabular.py --env-file ../simlab/cartpole/cartpole_env.py --env MyCartPole-v0 \
      --seed 0 --out ../results/tab_cartpole_seed0.csv
"""
import argparse
import json
import os
import random
import sys
from collections import defaultdict

import numpy as np
import gymnasium as gym

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments"))
from common import load_env_file, greedy_evaluate  # noqa: E402
from logger_plus import EpisodeLoggerPlus  # noqa: E402

p = argparse.ArgumentParser()
# 공통 인자 (train_qnet.py와 같음)
p.add_argument("--env", required=True)
p.add_argument("--env-file", default="", help="환경을 등록하는 .py 파일 (Gymnasium 내장 환경이면 생략)")
p.add_argument("--env-kwargs", default="{}", help='환경 옵션 JSON. 예: \'{"n_joints": 2, "n_bins": 5}\'')
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", required=True, help="결과 CSV 경로")
p.add_argument("--episodes", type=int, default=500)
p.add_argument("--eval-every", type=int, default=10)
p.add_argument("--eval-n", type=int, default=5)
# 하이퍼 매개변수
p.add_argument("--gamma", type=float, default=0.99)
p.add_argument("--alpha", type=float, default=0.1, help="학습률 α")
p.add_argument("--eps-decay", type=float, default=0.9999, help="매 step 곱해서 ε를 줄임")
p.add_argument("--eps-min", type=float, default=0.05)
# 상태 나누기
p.add_argument("--state-bins", type=int, default=10, help="상태 차원마다 나눌 칸 수")
p.add_argument("--bounds-steps", type=int, default=5000, help="범위 추정용 무작위 step 수")
p.add_argument("--obs-low", default="", help="차원별 하한 JSON 목록 (생략하면 자동)")
p.add_argument("--obs-high", default="", help="차원별 상한 JSON 목록 (생략하면 자동)")
args = p.parse_args()

random.seed(args.seed)
np.random.seed(args.seed)

load_env_file(args.env_file)
env_kwargs = json.loads(args.env_kwargs)
env = gym.make(args.env, **env_kwargs)
s_dim = env.observation_space.shape[0]
a_dim = env.action_space.n


def estimate_bounds():
    """유한한 관측 범위는 그대로, 무한한 차원은 무작위 행동 기록의 1~99 백분위수"""
    low = np.array(env.observation_space.low, dtype=np.float64)
    high = np.array(env.observation_space.high, dtype=np.float64)
    if np.all(np.isfinite(low)) and np.all(np.isfinite(high)) and not args.obs_low:
        return low, high
    probe = gym.make(args.env, **env_kwargs)
    obs = []
    s, _ = probe.reset(seed=10_000 + args.seed)               # 학습·평가 시드와 겹치지 않게
    for _ in range(args.bounds_steps):
        obs.append(s)
        s, _, terminated, truncated, _ = probe.step(probe.action_space.sample())
        if terminated or truncated:
            s, _ = probe.reset()
    probe.close()
    obs = np.array(obs)
    est_low, est_high = np.percentile(obs, 1, axis=0), np.percentile(obs, 99, axis=0)
    low = np.where(np.isfinite(low), low, est_low)
    high = np.where(np.isfinite(high), high, est_high)
    if args.obs_low:
        low = np.array(json.loads(args.obs_low), dtype=np.float64)
    if args.obs_high:
        high = np.array(json.loads(args.obs_high), dtype=np.float64)
    return low, high


low, high = estimate_bounds()
env.action_space.seed(args.seed)
# 차원마다 안쪽 경계 (state_bins - 1)개 → np.digitize 결과는 0 ~ state_bins-1
edges = [np.linspace(lo, hi, args.state_bins + 1)[1:-1] for lo, hi in zip(low, high)]


def discretize(s):
    return tuple(int(np.digitize(x, e)) for x, e in zip(s, edges))


Q = defaultdict(lambda: np.zeros(a_dim))                     # 방문한 칸만 저장
n_states = args.state_bins ** s_dim
table_size = n_states * a_dim
print(f"  상태 {s_dim}차원 × {args.state_bins}칸, 행동 {a_dim}개 → 표 전체 크기 {table_size:,}칸", flush=True)


def greedy(s):
    key = discretize(s)
    return int(np.argmax(Q[key])) if key in Q else 0         # 처음 보는 칸은 표를 키우지 않음


logger = EpisodeLoggerPlus(args.out, ["visited_states", "visited_frac"])
eps, best, recent = 1.0, -float("inf"), []
s, info = env.reset(seed=args.seed)
for episode in range(1, args.episodes + 1):
    if episode > 1:
        s, info = env.reset()
    key = discretize(s)
    length, ret = 0, 0.0
    while True:
        if np.random.random() < eps:                         # ε-greedy
            a = np.random.randint(a_dim)
        else:
            a = int(np.argmax(Q[key]))
        s1, r, terminated, truncated, info = env.step(a)
        key1 = discretize(s1)
        if terminated:                                       # 종료는 terminated만
            target = r
        else:
            target = r + args.gamma * np.max(Q[key1])
        Q[key][a] += args.alpha * (target - Q[key][a])       # Q-learning 갱신
        key = key1
        length += 1
        ret += float(r)
        eps = max(args.eps_min, eps * args.eps_decay)
        if terminated or truncated:
            break

    evaluation = None
    if episode % args.eval_every == 0:
        evaluation = greedy_evaluate(greedy, args.env, env_kwargs, n=args.eval_n)
        best = max(best, evaluation[0])
    logger.log(episode, length, ret, info.get("is_success"), eps, evaluation,
               extra=[len(Q), f"{len(Q) / n_states:.6g}"])
    recent.append(ret)
    if episode % 50 == 0:
        print(f"  {episode}판  최근 10판 보상 합 평균 {np.mean(recent[-10:]):.1f}  "
              f"최고 평가 {best:.1f}  ε {eps:.3f}  방문한 칸 {len(Q):,}", flush=True)
logger.close()
print(f"  방문한 상태 칸 {len(Q):,} / 전체 {n_states:,} ({len(Q) / n_states:.4%})", flush=True)
