"""DQN / Double DQN 학습 (B 담당)

교수님 9강 DQN 코드(model_learning, 하이퍼 매개변수)를 그대로 따르고,
기록 방식과 인자는 experiments/train_qnet.py 와 똑같이 맞췄다.

  --memory N  : 리플레이 메모리 크기 (N개 넘으면 가장 오래된 경험부터 버림)
  --batch  B  : 한 번 학습에 메모리에서 무작위로 뽑는 경험 수
  --copy   C  : 몇 번 갱신마다 목표 신경망 w⁻ ← w 복사
  --double    : Double DQN (다음 행동은 학습 신경망이 고르고, 그 가치는 목표 신경망이 매김)

  (N, B, C) = (1, 1, 1) 이면 Q-network와 같다 (9강 표의 'Q-network' 열)

CSV 열: common.EpisodeLogger의 9개 열 + 맨 뒤 q_max
  q_max : 그 판에서 학습할 때마다 뽑은 미니배치의 max_a q_w(s, a)를 평균한 값 (학습 전 판은 빈칸)
          팔 과제는 한 판 보상 합이 10을 넘을 수 없으므로 q_max가 10을 넘으면 과대평가

실행 예 (experiments 폴더에서)
  python ../agents/train_dqn.py --env-file ../simlab/cartpole/cartpole_env.py --env MyCartPole-v0 \
      --memory 2000 --batch 64 --copy 50 --seed 0 --out ../results/dqn_cartpole_seed0.csv
"""
import argparse
import json
import os
import random
import sys
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import gymnasium as gym

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments"))
from common import load_env_file, greedy_evaluate, to_tensor  # noqa: E402
from logger_plus import EpisodeLoggerPlus  # noqa: E402

p = argparse.ArgumentParser()
# 공통 인자 (train_qnet.py와 같음)
p.add_argument("--env", required=True)
p.add_argument("--env-file", default="", help="환경을 등록하는 .py 파일 (Gymnasium 내장 환경이면 생략)")
p.add_argument("--env-kwargs", default="{}", help='환경 옵션 JSON. 예: \'{"n_joints": 3, "n_bins": 5}\'')
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", required=True, help="결과 CSV 경로")
p.add_argument("--episodes", type=int, default=500)
p.add_argument("--eval-every", type=int, default=10)
p.add_argument("--eval-n", type=int, default=5)
# 하이퍼 매개변수 (기본값 = 교수님 9강 DQN 코드)
p.add_argument("--gamma", type=float, default=0.99)
p.add_argument("--lr", type=float, default=0.001)
p.add_argument("--eps-decay", type=float, default=0.999, help="매 step 곱해서 ε를 줄임")
p.add_argument("--eps-min", type=float, default=0.05)
p.add_argument("--hidden", type=int, default=32)
# DQN 인자
p.add_argument("--memory", type=int, default=2000, help="N: 리플레이 메모리 크기")
p.add_argument("--batch", type=int, default=64, help="B: 미니배치 크기")
p.add_argument("--copy", type=int, default=50, help="C: 몇 번 갱신마다 w⁻ ← w")
p.add_argument("--double", action="store_true", help="Double DQN")
p.add_argument("--learn-start", type=int, default=None,
               help="이만큼 쌓인 뒤 학습 시작 (기본: min(3B, N), 교수님 코드와 같음)")
args = p.parse_args()

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)

load_env_file(args.env_file)
env_kwargs = json.loads(args.env_kwargs)
env = gym.make(args.env, **env_kwargs)
s_dim = env.observation_space.shape[0]
a_dim = env.action_space.n
LEARN_START = args.learn_start if args.learn_start is not None else min(3 * args.batch, args.memory)


def build_network(s_dim, a_dim, h):
    return nn.Sequential(
        nn.Linear(s_dim, h), nn.ReLU(),
        nn.Linear(h, h), nn.ReLU(),
        nn.Linear(h, a_dim),
    )


model = build_network(s_dim, a_dim, args.hidden)           # q_w  : 행동 선택 + 학습
target_model = build_network(s_dim, a_dim, args.hidden)    # q_w⁻ : target 계산 전용
target_model.load_state_dict(model.state_dict())           # 처음엔 w⁻ = w
optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
loss_fn = nn.MSELoss()


class ReplayMemory:
    """최근 N개 경험 (가득 차면 가장 오래된 것부터 버림 = deque)"""

    def __init__(self, size):
        self.buffer = deque(maxlen=size)

    def push(self, s, a, r, s1, done):
        self.buffer.append((s, a, r, s1, done))

    def sample(self, n):
        batch = random.sample(self.buffer, n)
        s, a, r, s1, d = zip(*batch)
        return (torch.as_tensor(np.array(s), dtype=torch.float32),
                torch.as_tensor(a, dtype=torch.int64),
                torch.as_tensor(r, dtype=torch.float32),
                torch.as_tensor(np.array(s1), dtype=torch.float32),
                torch.as_tensor(d, dtype=torch.float32))

    def __len__(self):
        return len(self.buffer)


memory = ReplayMemory(args.memory)


def model_learning():
    S, A, R, S1, D = memory.sample(args.batch)
    with torch.no_grad():
        Y = model(S)                                         # ŷ = q_w(s) → 훈련 목표의 바탕
        q_max = Y.max(dim=1).values.mean().item()            # 기록용: 미니배치 max_a q_w(s, a)의 평균
        Y1 = target_model(S1)                                # ŷ′ = q_w⁻(s′) ← 목표 신경망
        if args.double:                                      # Double DQN: 고르기는 q_w, 매기기는 q_w⁻
            a1 = model(S1).argmax(dim=1, keepdim=True)
            q_next = Y1.gather(1, a1).squeeze(1)
        else:                                                # DQN: max_a′ q_w⁻(s′, a′)
            q_next = Y1.max(dim=1).values
        target = R + args.gamma * q_next * (1 - D)           # 종료(D=1)면 y = r
        Y[torch.arange(len(A)), A] = target                  # 각 샘플의 y[a]만 교체
    loss = loss_fn(model(S), Y)                              # 미니배치 B개의 MSE
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item(), q_max


def greedy(s):
    with torch.no_grad():
        return int(torch.argmax(model(to_tensor(s))))


logger = EpisodeLoggerPlus(args.out, ["q_max"])
eps, best, recent, n_update = 1.0, -float("inf"), [], 0
s, info = env.reset(seed=args.seed)
for episode in range(1, args.episodes + 1):
    if episode > 1:
        s, info = env.reset()
    length, ret, q_maxes = 0, 0.0, []
    while True:
        if np.random.random() < eps:                         # ε-greedy
            a = np.random.randint(a_dim)
        else:
            a = greedy(s)
        s1, r, terminated, truncated, info = env.step(a)
        memory.push(s, a, float(r), s1, float(terminated))   # 종료 표시는 terminated만
        if len(memory) >= LEARN_START:
            _, q_max = model_learning()
            q_maxes.append(q_max)
            n_update += 1
            if n_update % args.copy == 0:                    # C번 갱신마다 w⁻ ← w
                target_model.load_state_dict(model.state_dict())
        s = s1
        length += 1
        ret += float(r)
        eps = max(args.eps_min, eps * args.eps_decay)
        if terminated or truncated:
            break

    evaluation = None
    if episode % args.eval_every == 0:
        evaluation = greedy_evaluate(greedy, args.env, env_kwargs, n=args.eval_n)
        if evaluation[0] > best:                             # 평가가 가장 좋았던 신경망을 저장
            best = evaluation[0]
            torch.save(model.state_dict(), args.out[:-4] + "_best.pt")
    q_max = round(float(np.mean(q_maxes)), 4) if q_maxes else None
    logger.log(episode, length, ret, info.get("is_success"), eps, evaluation, extra=[q_max])
    recent.append(ret)
    if episode % 50 == 0:
        print(f"  {episode}판  최근 10판 보상 합 평균 {np.mean(recent[-10:]):.1f}  "
              f"최고 평가 {best:.1f}  ε {eps:.3f}  q_max {q_max if q_max is not None else '-'}", flush=True)
logger.close()
