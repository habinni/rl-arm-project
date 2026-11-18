"""실험 묶음을 차례로 실행 (C 담당)

실행:  python run_all.py cartpole_check          ← 아래 EXPERIMENTS의 이름
       python run_all.py cartpole_check --seeds 0 1 2
       python run_all.py cartpole_check --dry    ← 실제로 돌리지 않고 명령만 출력
결과:  ../results/<방법>_<조건>_seed<번호>.csv   (이미 끝난 파일은 건너뛴다 → 중간에 끊겨도 이어서 가능)

실험을 추가하려면 EXPERIMENTS에 묶음을 하나 더 적는다.
  name   : 결과 파일 이름의 앞부분 (규칙: 방법_조건, 예: dqn_n3_k5)
  script : 학습 스크립트 (--env --seed --out 인자를 받고 common.EpisodeLogger로 기록해야 함)
  args   : 스크립트에 넘길 나머지 인자
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")
CARTPOLE = ["--env-file", "../simlab/cartpole/cartpole_env.py", "--env", "MyCartPole-v0"]

EXPERIMENTS = {
    # 준비 확인용: 교수님 Q-network를 카트폴에서 시드별로 돌려 본다
    "cartpole_check": [
        dict(name="qnet_cartpole", script="train_qnet.py", args=CARTPOLE + ["--episodes", "500"]),
    ],
    # 아래는 팔 환경(A)과 DQN 스크립트(B)가 올라오면 채운다. 예:
    # "E0": [
    #     dict(name="qnet_n2_k5",    script="../agents/train_dqn.py", args=ARM(2, 5) + ["--memory", "1", "--batch", "1", "--copy", "1"]),
    #     dict(name="target_n2_k5",  script="../agents/train_dqn.py", args=ARM(2, 5) + ["--memory", "1", "--batch", "1", "--copy", "50"]),
    #     dict(name="replay_n2_k5",  script="../agents/train_dqn.py", args=ARM(2, 5) + ["--memory", "2000", "--batch", "64", "--copy", "1"]),
    #     dict(name="dqn_n2_k5",     script="../agents/train_dqn.py", args=ARM(2, 5) + ["--memory", "2000", "--batch", "64", "--copy", "50"]),
    # ],
}

p = argparse.ArgumentParser()
p.add_argument("experiment", choices=list(EXPERIMENTS))
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
p.add_argument("--dry", action="store_true")
args = p.parse_args()

os.makedirs(RESULTS, exist_ok=True)
jobs = [(run, seed) for run in EXPERIMENTS[args.experiment] for seed in args.seeds]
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
