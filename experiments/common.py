"""실험 공통 도구 (C 담당). 학습 스크립트는 모두 이 파일의 세 가지를 써서 결과 형식을 맞춘다.

  load_env_file(path)        환경 파일(.py)을 불러와 gym.make 이름을 등록
  greedy_evaluate(...)       탐험 없이(argmax) n판 평가 → (보상 합 평균, 길이 평균, 성공률)
  EpisodeLogger(path)        에피소드마다 한 줄씩 CSV로 저장

CSV 열 (모든 학습 스크립트 공통)
  episode, length, ret, success, eps, eval_ret, eval_len, eval_success, elapsed
  - success: 그 판에서 목표 도달이면 1, 아니면 0 (환경이 info["is_success"]를 줄 때만, 없으면 빈칸)
  - eval_*: 평가한 판에만 값이 있고 나머지는 빈칸
"""
import csv
import importlib.util
import os
import time
import numpy as np
import torch
import gymnasium as gym

COLUMNS = ["episode", "length", "ret", "success", "eps",
           "eval_ret", "eval_len", "eval_success", "elapsed"]


def load_env_file(path):
    """예: load_env_file("../simlab/cartpole/cartpole_env.py") → gym.make("MyCartPole-v0") 가능"""
    if not path:
        return
    path = os.path.abspath(path)
    import sys
    sys.path.insert(0, os.path.dirname(path))        # 환경 파일이 같은 폴더의 다른 파일을 import할 수 있게
    spec = importlib.util.spec_from_file_location(os.path.basename(path)[:-3], path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)


def greedy_evaluate(act_fn, env_id, env_kwargs=None, n=5, seed0=100):
    """act_fn(s: np.ndarray) -> 행동.  평가 시드는 seed0, seed0+1, ... (학습 시드와 겹치지 않게)"""
    env = gym.make(env_id, **(env_kwargs or {}))
    rets, lens, succ = [], [], []
    for k in range(n):
        s, info = env.reset(seed=seed0 + k)
        ret, length, done = 0.0, 0, False
        while not done:
            s, r, terminated, truncated, info = env.step(act_fn(s))
            ret += float(r)
            length += 1
            done = terminated or truncated
        rets.append(ret)
        lens.append(length)
        if "is_success" in info:
            succ.append(float(info["is_success"]))
    env.close()
    return float(np.mean(rets)), float(np.mean(lens)), (float(np.mean(succ)) if succ else None)


class EpisodeLogger:
    def __init__(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.path = path
        self.start = time.time()
        self.file = open(path, "w", newline="")
        self.writer = csv.writer(self.file)
        self.writer.writerow(COLUMNS)

    def log(self, episode, length, ret, success=None, eps=None, evaluation=None):
        """evaluation = greedy_evaluate가 돌려준 (eval_ret, eval_len, eval_success) 또는 None"""
        ev = evaluation or (None, None, None)
        row = [episode, length, round(ret, 4),
               "" if success is None else int(bool(success)),
               "" if eps is None else round(eps, 4),
               "" if ev[0] is None else round(ev[0], 4),
               "" if ev[1] is None else round(ev[1], 2),
               "" if ev[2] is None else round(ev[2], 4),
               round(time.time() - self.start, 2)]
        self.writer.writerow(row)
        self.file.flush()                    # 중간에 끊겨도 그때까지의 기록은 남는다

    def close(self):
        self.file.close()


def to_tensor(s):
    return torch.as_tensor(s, dtype=torch.float32)
