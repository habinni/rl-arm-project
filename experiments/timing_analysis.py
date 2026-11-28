"""과대평가와 성능 붕괴의 시간 순서 분석 (C 담당, 학습 없이 results/의 CSV만 읽는다)

질문: 성능이 무너진 시드에서, q_max가 리턴 한계(10)를 넘는 일이 붕괴보다 먼저 일어났는가?

정의 (시드 하나마다)
  성공률 곡선 r(t) : 최근 100 에피소드 성공률
  최고점 t_peak    : r(t)가 가장 높은 에피소드, 그때 값 = peak
  학습 시작 t_learn : r(t)가 처음 peak의 절반 이상이 된 에피소드 (학습 전 초반의 큰 q_max는 빼기 위해)
  붕괴 t_col       : t_peak 뒤에 r(t)가 처음 peak의 절반 아래로 떨어진 에피소드
  붕괴한 시드      : peak ≥ 0.3 이고 마지막 100 에피소드 성공률 < peak의 절반
  과대평가 시작 t_q : t_learn 뒤에 q_max의 최근 20 에피소드 중앙값이 처음 10을 넘은 에피소드
  → t_q < t_col 이면 "과대평가가 붕괴보다 먼저"

실행:  python timing_analysis.py                       (기본 조건 전부, 끝난 시드 전부)
       python timing_analysis.py --conds dqn_n3_k5_c50  (조건 고르기)
"""
import argparse
import csv
import glob
import os
import re
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")
DEFAULT = ["dqn_n3_k5_c50", "dqn_n3_k5_c500", "ddqn_n3_k5_c50", "ddqn_n3_k5_c500",
           "dqn_n3_k3_c50", "dqn_n3_k3_c500", "ddqn_n3_k3_c50", "ddqn_n3_k3_c500",
           "dqn_n4_k3_c50", "dqn_n4_k3_c500", "ddqn_n4_k3_c50", "ddqn_n4_k3_c500"]

p = argparse.ArgumentParser()
p.add_argument("--conds", nargs="+", default=DEFAULT)
p.add_argument("--bound", type=float, default=10.0, help="리턴 한계 (q_max가 이걸 넘으면 과대평가)")
p.add_argument("--win", type=int, default=100, help="성공률 곡선 창 크기")
p.add_argument("--qwin", type=int, default=20, help="q_max 중앙값 창 크기")
p.add_argument("--out", default=os.path.join(RESULTS, "timing_analysis.csv"))
args = p.parse_args()


def read(path):
    succ, q = [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            succ.append(float(row["success"]))
            try:
                q.append(float(row["q_max"]))
            except (ValueError, KeyError):
                q.append(float("nan"))
    return succ, q


def rolling_mean(x, w):
    out, s = [], 0.0
    for i, v in enumerate(x):
        s += v
        if i >= w:
            s -= x[i - w]
        out.append(s / min(i + 1, w))
    return out


def rolling_median(x, w):
    out = []
    for i in range(len(x)):
        vals = [v for v in x[max(0, i - w + 1):i + 1] if v == v]   # nan 제외
        out.append(st.median(vals) if vals else float("nan"))
    return out


def analyze(succ, q):
    r = rolling_mean(succ, args.win)
    rr = r[args.win - 1:]                       # 창이 다 찬 뒤부터
    off = args.win - 1
    peak = max(rr)
    t_peak = rr.index(peak) + off
    final = sum(succ[-args.win:]) / args.win
    t_learn = next(i for i, v in enumerate(r) if i >= off and v >= peak / 2)
    t_col = next((i for i in range(t_peak, len(r)) if r[i] < peak / 2), None)
    collapsed = peak >= 0.3 and final < peak / 2 and t_col is not None
    qm = rolling_median(q, args.qwin)
    t_q = next((i for i in range(t_learn, len(qm)) if qm[i] == qm[i] and qm[i] > args.bound), None)
    return dict(peak=round(peak, 3), final=round(final, 3), t_learn=t_learn + 1, t_peak=t_peak + 1,
                t_col=(t_col + 1) if collapsed else "", t_q=(t_q + 1) if t_q is not None else "",
                collapsed=collapsed,
                q_first=("yes" if collapsed and t_q is not None and t_q < t_col else
                         "no" if collapsed else ""))


rows = []
print(f"{'조건':<18}{'시드':>4}{'최고':>7}{'마지막':>7}{'붕괴':>6}{'과대평가 시작':>12}{'붕괴 시점':>10}{'먼저?':>7}")
for cond in args.conds:
    files = sorted(glob.glob(os.path.join(RESULTS, f"{cond}_seed*.csv")),
                   key=lambda s: int(re.search(r"_seed(\d+)\.csv$", s).group(1)))
    for path in files:
        if not os.path.exists(path + ".done"):    # 아직 학습 중인 파일은 건너뛴다
            continue
        seed = int(re.search(r"_seed(\d+)\.csv$", path).group(1))
        res = analyze(*read(path))
        rows.append(dict(cond=cond, seed=seed, **res))
        print(f"{cond:<18}{seed:>4}{res['peak']:>7.2f}{res['final']:>7.2f}{'O' if res['collapsed'] else '-':>6}"
              f"{str(res['t_q']):>12}{str(res['t_col']):>10}{res['q_first']:>7}")

print("\n조건별 요약 (붕괴한 시드 중 과대평가가 먼저 시작된 시드 수, 그때 붕괴까지 걸린 에피소드 중앙값)")
for cond in args.conds:
    rs = [r for r in rows if r["cond"] == cond]
    if not rs:
        continue
    col = [r for r in rs if r["collapsed"]]
    first = [r for r in col if r["q_first"] == "yes"]
    never = [r for r in rs if r["t_q"] == ""]
    lag = [r["t_col"] - r["t_q"] for r in first]
    lag_txt = f", 붕괴까지 중앙값 {st.median(lag):.0f} 에피소드" if lag else ""
    print(f"  {cond:<18} 시드 {len(rs)}개 중 붕괴 {len(col)}개, 그중 과대평가가 먼저 {len(first)}개{lag_txt}"
          f" | 학습 뒤 과대평가가 없던 시드 {len(never)}개")

with open(args.out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["cond", "seed", "peak", "final", "t_learn", "t_peak", "t_col", "t_q",
                                      "collapsed", "q_first"])
    w.writeheader()
    w.writerows(rows)
print(f"\n저장: {args.out}")
