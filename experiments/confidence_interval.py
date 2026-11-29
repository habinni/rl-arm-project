"""성공률의 95% 신뢰구간과 설정 간 차이 검정 (C 담당, 학습 없이 results/의 CSV만 읽는다)

질문: 표 6의 차이가 시드 운으로 생긴 것은 아닌가?

계산 (조건 하나, 설정 하나마다)
  시드별 성공률 : 마지막 100 에피소드 성공률 (표 6과 같은 값)
  95% 신뢰구간  : 평균 ± t(0.975, n-1) × 표준편차 / √n   (표본 표준편차, n = 시드 수)
  차이 검정     : Double DQN C = 500과 나머지 세 설정을 각각 비교하는 순열 검정.
                  두 설정의 시드 값을 섞어 무작위로 다시 나눈 뒤 평균 차이가
                  실제 차이 이상으로 나오는 비율을 p값으로 쓴다 (양쪽, 20,000번).
                  시드 수가 적어 정규분포를 가정하지 않으려고 t검정 대신 썼다.

실행:  python confidence_interval.py
결과:  ../results/confidence_interval.csv
"""
import csv
import glob
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")
OUT = os.path.join(RESULTS, "confidence_interval.csv")

CONDS = [(2, 3), (2, 5), (3, 3), (3, 5), (4, 3), (4, 5)]
SETTINGS = [("dqn", 50), ("dqn", 500), ("ddqn", 50), ("ddqn", 500)]
LABEL = {("dqn", 50): "DQN C=50", ("dqn", 500): "DQN C=500",
         ("ddqn", 50): "DDQN C=50", ("ddqn", 500): "DDQN C=500"}
# t(0.975, 자유도) — scipy 없이 쓰려고 표에서 옮김
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
        8: 2.306, 9: 2.262, 10: 2.228, 14: 2.145, 19: 2.093}
N_PERM = 20000
rng = np.random.default_rng(0)


def last100(path):
    with open(path) as f:
        s = [float(r["success"]) for r in csv.DictReader(f)]
    return float(np.mean(s[-100:]))


def seeds(algo, n, k, c):
    vals = {}
    for path in glob.glob(os.path.join(RESULTS, f"{algo}_n{n}_k{k}_c{c}_seed*.csv")):
        m = re.search(r"_seed(\d+)\.csv$", path)
        vals[int(m.group(1))] = last100(path)   # results/ 에는 끝난 시드만 있다
    return np.array([vals[s] for s in sorted(vals)])


def ci(x):
    n = len(x)
    half = T975[n - 1] * x.std(ddof=1) / np.sqrt(n)
    return x.mean(), max(0.0, x.mean() - half), min(1.0, x.mean() + half)


def perm_p(a, b):
    obs = abs(a.mean() - b.mean())
    pool = np.concatenate([a, b])
    hit = 0
    for _ in range(N_PERM):
        rng.shuffle(pool)
        if abs(pool[:len(a)].mean() - pool[len(a):].mean()) >= obs - 1e-12:
            hit += 1
    return (hit + 1) / (N_PERM + 1)


rows = []
print(f"{'조건':<10}{'설정':<12}{'시드':>4}{'평균':>7}{'95% 신뢰구간':>18}{'DDQN500과 차이 p':>18}")
for n, k in CONDS:
    data = {s: seeds(s[0], n, k, s[1]) for s in SETTINGS}
    best = data[("ddqn", 500)]
    for s in SETTINGS:
        x = data[s]
        if len(x) < 2:
            continue
        m, lo, hi = ci(x)
        p = "" if s == ("ddqn", 500) else perm_p(best, x)
        rows.append(dict(n=n, K=k, setting=LABEL[s], seeds=len(x), mean=round(m, 3),
                         ci_low=round(lo, 3), ci_high=round(hi, 3),
                         p_vs_ddqn500="" if p == "" else round(p, 4)))
        ptxt = "" if p == "" else ("<0.001" if p < 0.001 else f"{p:.3f}")
        print(f"{n}관절 K{k:<4}{LABEL[s]:<12}{len(x):>4}{m:>7.2f}   [{lo:.2f}, {hi:.2f}]{ptxt:>16}")
    print()

with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("저장:", OUT)
