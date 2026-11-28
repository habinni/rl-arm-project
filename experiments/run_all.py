"""실험 묶음을 차례로 실행 (C 담당)

실행:  python run_all.py cartpole_check          ← 아래 EXPERIMENTS의 이름 (cartpole_check / E0 / E1 / E1b / E2 / all / E4 / E5 / E6)
       python run_all.py all --keep-going        ← 본 실험 전부, 시드 5개 (밤새 돌릴 때)
       python run_all.py E1 --seeds 0 1 2
       python run_all.py E1 --dry                ← 실제로 돌리지 않고 명령만 출력
       python run_all.py E1 --only dqn_n3 ddqn_n3  ← 이름이 이 글자로 시작하는 실험만 (나눠 돌릴 때)
결과:  ../results/<방법>_<조건>_seed<번호>.csv   (이미 끝난 파일은 건너뛴다 → 중간에 끊겨도 이어서 가능)

실험을 추가하려면 EXPERIMENTS에 묶음을 하나 더 적는다.
  name   : 결과 파일 이름의 앞부분 (규칙: 방법_n관절_k토크단계_c복사주기, 예: dqn_n3_k5_c500)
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

# ── 11/23 시험 학습으로 확정한 공통 설정 (모든 조건에 똑같이 쓴다. 근거: ../results_pilot) ──
EPISODES = "2000"                       # 500판으로는 3·4관절이 배울 시간이 모자랐다
EPS_DECAY = "0.9999"                    # 매 step ε에 곱함. 약 150판에 0.05 도달 (0.999는 약 15판 만에 탐험이 끝났다)
COPIES = [50, 500]                      # target 복사 주기 C: 50은 수업 값, 500은 3·4관절이 무너지지 않은 값 → 둘 다 돌려 비교


def ARM(n, k, episodes=EPISODES, noise=0.0, goal=None):
    """n관절, 관절당 토크 k단계 팔 환경을 가리키는 인자
    noise > 0이면 학습 때부터 모터 노이즈를 넣고, goal을 주면 목표 위치를 바꾼다 (기본 목표는 (0.2, 0.4))"""
    kwargs = {"n_joints": n, "n_bins": k}
    if noise > 0:
        kwargs["noise_sigma"] = noise
    if goal is not None:
        kwargs["goal"] = list(goal)
    return ["--env-file", ARM_FILE, "--env", ARM_ID,
            "--env-kwargs", json.dumps(kwargs),
            "--episodes", str(episodes), "--eps-decay", EPS_DECAY]


def tab(n, k):
    return ARM(n, k) + ["--state-bins", STATE_BINS]


def dqn(n, k, memory=2000, batch=64, copy=50, double=False, hidden=32, episodes=EPISODES, noise=0.0, goal=None):
    extra = ["--memory", str(memory), "--batch", str(batch), "--copy", str(copy), "--hidden", str(hidden)]
    return ARM(n, k, episodes=episodes, noise=noise, goal=goal) + extra + (["--double"] if double else [])


def grid(k):
    """2/3/4관절 × DQN / Double DQN × 복사 주기 50 / 500 (토크 k단계)"""
    return [dict(name=f"{'ddqn' if double else 'dqn'}_n{n}_k{k}_c{c}", script=DQN,
                 args=dqn(n, k, copy=c, double=double))
            for double in (False, True) for n in (2, 3, 4) for c in COPIES]


EXPERIMENTS = {
    # 준비 확인용: 교수님 Q-network를 카트폴에서 시드별로 돌려 본다
    "cartpole_check": [
        dict(name="qnet_cartpole", script="train_qnet.py", args=CARTPOLE + ["--episodes", "500"]),
    ],

    # E0 구성요소 비교: 2관절·5단계에서 replay와 target network를 하나씩 넣고 뺀다 (9강 표와 같은 구성)
    #   (memory, batch, copy) = (1, 1, 1)이면 Q-network와 같다
    "E0": [
        dict(name="qnet_n2_k5",    script=DQN, args=dqn(2, 5, memory=1, batch=1, copy=1)),
        dict(name="target_n2_k5",  script=DQN, args=dqn(2, 5, memory=1, batch=1, copy=50)),
        dict(name="replay_n2_k5",  script=DQN, args=dqn(2, 5, memory=2000, batch=64, copy=1)),
        dict(name="dqn_n2_k5_c50", script=DQN, args=dqn(2, 5, copy=50)),     # E1과 같은 실험 → 한 번만 돈다
    ],

    # E1 자유도: 2/3/4관절 × 표 방식 / DQN / Double DQN (토크 5단계, 행동 25 / 125 / 625개)
    #   4관절 표 방식은 표가 약 10억 칸이라 돌리지 않고 크기 계산만 보고
    "E1": [
        dict(name="tab_n2_k5", script=TAB, args=tab(2, 5)),
        dict(name="tab_n3_k5", script=TAB, args=tab(3, 5)),
    ] + grid(5),

    # E1b 표 방식 칸 수: 2관절에서 상태 칸을 6 → 12 → 24로 늘린다 (표 크기 32,400 → 518,400 → 8,294,400칸)
    #   칸이 거칠면 정밀하게 못 움직이고, 촘촘하면 표가 커져 채우지 못한다는 것을 보려는 실험. 6칸은 E1의 tab_n2_k5
    "E1b": [
        dict(name="tab_n2_k5_b12", script=TAB, args=ARM(2, 5) + ["--state-bins", "12"]),
        dict(name="tab_n2_k5_b24", script=TAB, args=ARM(2, 5) + ["--state-bins", "24"]),
    ],

    # E2 행동 수: 같은 관절 수에서 토크 3단계 (행동 9 / 27 / 81개)
    #   핵심 비교: n3_k5 (125개) vs n4_k3 (81개)
    "E2": grid(3),

    # ── 11/28 보완 실험 (리뷰 대비). 이름의 방법 부분에 표시를 붙여 기존 결과와 섞이지 않게 한다 ──
    # E4 4관절 K5 실패 원인 가르기: Double DQN C=500이 0.27에 그친 것이
    #   신경망 용량 부족인지(은닉층 32 → 128), 학습량 부족인지(2000 → 6000 에피소드) 확인
    "E4": [
        dict(name="ddqnh128_n4_k5_c500",   script=DQN, args=dqn(4, 5, copy=500, double=True, hidden=128)),
        dict(name="ddqnep6000_n4_k5_c500", script=DQN, args=dqn(4, 5, copy=500, double=True, episodes=6000)),
    ],

    # E5 노이즈를 넣고 학습: E3와 같은 Double DQN C=500, K=3을 σ=0.3 노이즈 환경에서 학습
    #   → 학습 뒤 arm/eval_noise.py로 E3와 같은 σ에서 평가해 하락폭을 비교
    "E5": [
        dict(name=f"ddqntn03_n{n}_k3_c500", script=DQN, args=dqn(n, 3, copy=500, double=True, noise=0.3))
        for n in (2, 3, 4)
    ],

    # E6 다른 목표 위치: 결론이 목표 (0.2, 0.4) 하나에만 해당하는지 확인
    #   목표 (0.0, 0.45): 팔 뿌리에서 거리는 비슷하고(0.45 m), 시작 자세(팔이 +x 방향)에서 약 90도 돌아야 닿는 곳
    #   결론이 가장 뚜렷한 3관절 K5에서 네 설정 (이름의 g2 = 두 번째 목표)
    "E6": [
        dict(name=f"{'ddqn' if double else 'dqn'}g2_n3_k5_c{c}", script=DQN,
             args=dqn(3, 5, copy=c, double=double, goal=(0.0, 0.45)))
        for double in (False, True) for c in COPIES
    ],
}
# all = 본 실험 전부 (E0 → E1 → E1b → E2). 이름이 겹치는 실험은 한 번만 넣는다
_seen, _all = set(), []
for _key in ("E0", "E1", "E1b", "E2"):
    for _run in EXPERIMENTS[_key]:
        if _run["name"] not in _seen:
            _seen.add(_run["name"])
            _all.append(_run)
EXPERIMENTS["all"] = _all

p = argparse.ArgumentParser()
p.add_argument("experiment", choices=list(EXPERIMENTS))
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
p.add_argument("--keep-going", action="store_true", help="실패한 실험이 있어도 멈추지 않고 다음으로 (밤새 돌릴 때)")
p.add_argument("--dry", action="store_true")
p.add_argument("--only", nargs="*", default=[], help="이름이 이 글자로 시작하는 실험만")
args = p.parse_args()

os.makedirs(RESULTS, exist_ok=True)
failed = []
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
        if not args.keep_going:
            sys.exit(code)
        failed.append(os.path.basename(out))
        continue
    open(done_mark, "w").close()
    print(f"   완료 {time.time() - t0:.0f}초", flush=True)
if failed:
    print(f"실패한 실험 {len(failed)}개 (같은 명령을 다시 넣으면 이것만 다시 돈다):")
    for name in failed:
        print("  ", name)
print("끝. 표와 그래프:  python summarize.py --metric eval_success --goal 0.8 --curve success")
