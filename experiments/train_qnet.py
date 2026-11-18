"""Q-network 학습 (교수님 8강 train_qnet.py의 학습 루프 ①~⑧을 그대로 사용, 기록 방식만 바꿈)

교수님 코드와 다른 점
  - 수렴해도 멈추지 않고 --episodes 판을 끝까지 돈다 (교수님 9강 표처럼 "마지막 100판 평균"을 내려고)
  - --eval-every 판마다 탐험 없이 평가하고, 에피소드마다 CSV 한 줄을 남긴다
  - 환경 이름·환경 파일·하이퍼 매개변수를 인자로 받는다

실행 예 (experiments 폴더에서)
  python train_qnet.py --env-file ../simlab/cartpole/cartpole_env.py --env MyCartPole-v0 \
      --seed 0 --out ../results/qnet_cartpole_seed0.csv
"""
import argparse
import json
import random
import numpy as np
import torch
import torch.nn as nn
import gymnasium as gym
from common import load_env_file, greedy_evaluate, EpisodeLogger, to_tensor

p = argparse.ArgumentParser()
p.add_argument("--env", required=True)
p.add_argument("--env-file", default="", help="환경을 등록하는 .py 파일 (Gymnasium 내장 환경이면 생략)")
p.add_argument("--env-kwargs", default="{}", help='환경 옵션 JSON. 예: \'{"n_joints": 3, "n_bins": 5}\'')
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", required=True, help="결과 CSV 경로")
p.add_argument("--episodes", type=int, default=500)
p.add_argument("--eval-every", type=int, default=10)
p.add_argument("--eval-n", type=int, default=5)
p.add_argument("--gamma", type=float, default=0.99)
p.add_argument("--lr", type=float, default=0.01)
p.add_argument("--eps-decay", type=float, default=0.9999)
p.add_argument("--eps-min", type=float, default=0.05)
p.add_argument("--hidden", type=int, default=32)
args = p.parse_args()

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)

load_env_file(args.env_file)
env_kwargs = json.loads(args.env_kwargs)
env = gym.make(args.env, **env_kwargs)
s_dim = env.observation_space.shape[0]
a_dim = env.action_space.n


def build_network(s_dim, a_dim, h):
    return nn.Sequential(
        nn.Linear(s_dim, h), nn.ReLU(),
        nn.Linear(h, h), nn.ReLU(),
        nn.Linear(h, a_dim),
    )


model = build_network(s_dim, a_dim, args.hidden)
optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
loss_fn = nn.MSELoss()


def greedy(s):
    with torch.no_grad():
        return int(torch.argmax(model(to_tensor(s))))


logger = EpisodeLogger(args.out)
eps, best, recent = 1.0, -float("inf"), []
s, info = env.reset(seed=args.seed)
for episode in range(1, args.episodes + 1):
    if episode > 1:
        s, info = env.reset()
    length, ret = 0, 0.0
    while True:
        with torch.no_grad():
            y_ = model(to_tensor(s))                          # ① ŷ = q_w(s)
        if np.random.random() < eps:                          # ② ε-greedy
            a = np.random.randint(a_dim)
        else:
            a = int(torch.argmax(y_))
        s1, r, terminated, truncated, info = env.step(a)      # ③ 실행
        x, y = to_tensor(s), y_.clone()                       # ④ x = s, y = ŷ
        with torch.no_grad():
            y1_ = model(to_tensor(s1))                        # ⑤ ŷ' = q_w(s')
        if terminated:                                        # ⑥ y[a] ← target (종료는 terminated만)
            y[a] = r
        else:
            y[a] = r + args.gamma * y1_.max()
        loss = loss_fn(model(x), y)                           # ⑦ 한 번 갱신
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        s = s1                                                # ⑧ 다음 순간
        length += 1
        ret += float(r)
        eps = max(args.eps_min, eps * args.eps_decay)
        if terminated or truncated:
            break

    evaluation = None
    if episode % args.eval_every == 0:
        evaluation = greedy_evaluate(greedy, args.env, env_kwargs, n=args.eval_n)
        if evaluation[0] > best:                              # 평가가 가장 좋았던 신경망을 저장
            best = evaluation[0]
            torch.save(model.state_dict(), args.out[:-4] + "_best.pt")
    logger.log(episode, length, ret, info.get("is_success"), eps, evaluation)
    recent.append(ret)
    if episode % 50 == 0:
        print(f"  {episode}판  최근 10판 보상 합 평균 {np.mean(recent[-10:]):.1f}  "
              f"최고 평가 {best:.1f}  ε {eps:.3f}", flush=True)
logger.close()
