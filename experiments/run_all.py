"""실험 묶음을 차례로 실행 (C 담당)

실행:  python run_all.py cartpole_check          ← 아래 EXPERIMENTS의 이름 (cartpole_check / pilot / E0 / E1 / E2)
       python run_all.py E1 --seeds 0 1 2
       python run_all.py E1 --dry                ← 실제로 돌리지 않고 명령만 출력
       python run_all.py E1 --only dqn_n3 ddqn_n3  ← 이름이 이 글자로 시작하는 실험만 (나눠 돌릴 때)
결과:  ../results/<방법>_<조건>_seed<번호>.csv   (이미 끝난 파일은 건너뛴다 → 중간에 끊겨도 이어서 가능)

실험을 추가하려면 EXPERIMENTS에 묶음을 하나 더 적는다.
  name   : 결과 파일 이름의 앞부분 (규칙: 방법_조건, 예: dqn_n3_k5)
  script : 학습 스크립트 (--env --seed --out 인자를 받고 common.EpisodeLogger로 기록해야 함)
  args   : 스크립트에 넘길 나머지 인자
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")
CARTPOLE = ["--env-file", "../simlab/cartpole/cartpole_env.py", "--env", "MyCartPole-v0"]

# ── 팔 환경과 학습 스크립트의 위치·이름 (A, B가 올린 실제 이름과 다르면 여기 네 줄만 고친다) ──
ARM_FILE = "../arm/arm_env.py"          # A: 팔 환경 파일
ARM_ID = "MyArm-v0"                     # A: gym.register 에 쓴 이름
DQN = "../agents/train_dqn.py"          # B: DQN / Double DQN (--memory --batch --copy --double)
TAB = "../agents/train_tabular.py"      # B: 표 방식 Q-learning
STATE_BINS = "6"                        # 표 방식: 상태 차원마다 나눌 칸 수 (설계 문서 기준, B 기본값은 10)
EPISODES = "500"                        # 11/22~23 시험 학습에서 정한 값으로 바꾼다


def ARM(n, k):
    """n관절, 관절당 토크 k단계 팔 환경을 가리키는 인자"""
    return ["--env-file", ARM_FILE, "--env", ARM_ID,
            "--env-kwargs", json.dumps({"n_joints": n, "n_bins": k}), "--episodes", EPISODES]


def tab(n, k):
    return ARM(n, k) + ["--state-bins", STATE_BINS]


def dqn(n, k, memory=2000, batch=64, copy=50, double=False):
    extra = ["--memory", str(memory), "--batch", str(batch), "--copy", str(copy)]
    return ARM(n, k) + extra + (["--double"] if double else [])


EXPERIMENTS = {
    # 준비 확인용: 교수님 Q-network를 카트폴에서 시드별로 돌려 본다
    "cartpole_check": [
        dict(name="qnet_cartpole", script="train_qnet.py", args=CARTPOLE + ["--episodes", "500"]),
    ],

    # 시험 학습 (11/22~23): 2관절에서 DQN이 배우는지, 난이도가 맞는지 확인
    "pilot": [
        dict(name="dqn_n2_k5", script=DQN, args=dqn(2, 5)),
        dict(name="dqn_n2_k3", script=DQN, args=dqn(2, 3)),
    ],

    # E0 구성요소 비교: 2관절·5단계에서 replay와 target network를 하나씩 넣고 뺀다
    #   (memory, batch, copy) = (1, 1, 1)이면 Q-network와 같다 — 9강
    "E0": [
        dict(name="qnet_n2_k5",   script=DQN, args=dqn(2, 5, memory=1, batch=1, copy=1)),
        dict(name="target_n2_k5", script=DQN, args=dqn(2, 5, memory=1, batch=1, copy=50)),
        dict(name="replay_n2_k5", script=DQN, args=dqn(2, 5, memory=2000, batch=64, copy=1)),
        dict(name="dqn_n2_k5",    script=DQN, args=dqn(2, 5)),            # E1과 같은 실험 → 한 번만 돈다
    ],

    # E1 자유도: 2/3/4관절 × 표 방식 / DQN / Double DQN (토크 5단계)
    #   4관절 표 방식은 표가 약 10억 칸이라 돌리지 않고 크기 계산만 보고
    "E1": [
        dict(name="tab_n2_k5",  script=TAB, args=tab(2, 5)),
        dict(name="tab_n3_k5",  script=TAB, args=tab(3, 5)),
        dict(name="dqn_n2_k5",  script=DQN, args=dqn(2, 5)),
        dict(name="dqn_n3_k5",  script=DQN, args=dqn(3, 5)),
        dict(name="dqn_n4_k5",  script=DQN, args=dqn(4, 5)),
        dict(name="ddqn_n2_k5", script=DQN, args=dqn(2, 5, double=True)),
        dict(name="ddqn_n3_k5", script=DQN, args=dqn(3, 5, double=True)),
        dict(name="ddqn_n4_k5", script=DQN, args=dqn(4, 5, double=True)),
    ],

    # E2 행동 수: 같은 관절 수에서 토크 3단계 (행동 9 / 27 / 81개)
    #   핵심 비교: dqn_n3_k5 (125개) vs dqn_n4_k3 (81개)
    "E2": [
        dict(name="dqn_n2_k3",  script=DQN, args=dqn(2, 3)),
        dict(name="dqn_n3_k3",  script=DQN, args=dqn(3, 3)),
        dict(name="dqn_n4_k3",  script=DQN, args=dqn(4, 3)),
        dict(name="ddqn_n2_k3", script=DQN, args=dqn(2, 3, double=True)),
        dict(name="ddqn_n3_k3", script=DQN, args=dqn(3, 3, double=True)),
        dict(name="ddqn_n4_k3", script=DQN, args=dqn(4, 3, double=True)),
    ],
}

p = argparse.ArgumentParser()
p.add_argument("experiment", choices=list(EXPERIMENTS))
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
p.add_argument("--dry", action="store_true")
p.add_argument("--only", nargs="*", default=[], help="이름이 이 글자로 시작하는 실험만")
args = p.parse_args()

os.makedirs(RESULTS, exist_ok=True)
runs = [r for r in EXPERIMENTS[args.experiment]
        if not args.only or any(r["name"].startswith(o) for o in args.only)]
jobs = [(run, seed) for run in runs for seed in args.seeds]      # 한 실험의 시드들은 같은 컴퓨터에서 연달아 돈다
for i, (run, seed) in enumerate(jobs, 1):
    out = os.path.join(RESULTS, f"{run['name']}_seed{seed}.csv")
    done_mark = out + ".done"                       # 끝까지 돈 실험만 표시 → 끊긴 실험은 다시 돈다
    cmd = [sys.executable, run["script"], *run["args"], "--seed", str(seed), "--out", out]
    if os.path.exists(done_mark):
        print(f"({i}/{len(jobs)}) 건너뜀 (이미 끝남): {os.path.basename(out)}")
        continue
    print(f"({i}/{len(jobs)}) 실행: {' '.join(cmd)}", flush=True)
    if args.dry:
        continue
    t0 = time.time()
    code = subprocess.call(cmd, cwd=HERE)
    if code != 0:
        print(f"   실패 (종료 코드 {code}) — 위 오류를 확인하고 다시 실행하면 이 실험부터 이어서 돈다")
        sys.exit(code)
    open(done_mark, "w").close()
    print(f"   완료 {time.time() - t0:.0f}초")
print("끝. 표와 그래프:  python summarize.py")
