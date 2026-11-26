"""results 폴더의 CSV를 모아 교수님 9강 표 형식으로 정리하고 학습 곡선을 그린다 (C 담당)

실행:  python summarize.py                               ← 카트폴 기준 (평가 길이 ≥ 475면 수렴)
       python summarize.py --metric eval_success --goal 0.8 --curve success   ← 팔 환경 기준
       python summarize.py --only qnet_n2 dqn_n2         ← 이름이 이 글자로 시작하는 실험만
결과:  화면에 표, ../results/summary.csv, ../results/curves.pdf

표의 세 행 (교수님 표와 같음)
  처음 수렴한 에피소드 (수렴한 시드 수) : 평가 값이 goal 이상이 된 첫 에피소드. 시드 중 가장 빠른 것
  마지막 100판 평균 ± 표준편차          : 시드별 마지막 100판 평균을 구한 뒤, 시드 사이의 평균 ± 표준편차
  학습 시간                              : 시드 평균 (초). 판 사이가 10초 넘게 빈 구간(노트북이 잠든 시간)은 빼고 센다

추가 두 열 (배웠다가 무너지는 경우를 가려내려고 넣음)
  최고 100판   : 연속한 100판 평균 가운데 가장 높은 값. 시드 평균. "마지막 100판"보다 훨씬 높으면 배운 뒤 무너진 것
  수렴 뒤 유지 : 처음 수렴한 뒤의 평가 가운데 goal 이상인 비율. 수렴한 시드만의 평균

둘째 표 (해당 열이 CSV에 있을 때만 나옴)
  q_max 최고      : 판별 q_max(미니배치 max Q 평균)의 최댓값. 시드들의 중앙값 (발산한 시드 하나에 끌려가지 않게)
  Q 한계 넘은 판  : q_max가 --q-bound(기본 10)를 넘은 판의 비율. 시드 평균
                    팔 과제는 보상 합이 10을 넘을 수 없으므로 이 값을 넘는 Q는 과대평가다
  방문한 상태 칸  : 표 방식이 학습을 마칠 때까지 방문한 상태 칸의 비율(visited_frac). 시드 평균
"""
import argparse
import csv
import glob
import os
import re
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
p = argparse.ArgumentParser()
p.add_argument("--results", default=os.path.join(HERE, "..", "results"))
p.add_argument("--metric", default="eval_len", choices=["eval_len", "eval_ret", "eval_success"],
               help="수렴 판정에 쓰는 평가 열")
p.add_argument("--goal", type=float, default=475.0)
p.add_argument("--curve", default="length", choices=["length", "ret", "success"],
               help="마지막 100판 평균과 학습 곡선에 쓰는 열")
p.add_argument("--only", nargs="*", default=[])
p.add_argument("--window", type=int, default=10, help="학습 곡선 이동 평균 폭")
p.add_argument("--q-bound", type=float, default=10.0, help="Q 값이 넘을 수 없는 한계 (팔 과제: 성공 보너스 10)")
args = p.parse_args()


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


groups = defaultdict(dict)                                   # 이름 → {시드: 행 목록}
for path in sorted(glob.glob(os.path.join(args.results, "*_seed*.csv"))):
    m = re.match(r"(.+)_seed(\d+)\.csv$", os.path.basename(path))
    if not m or m.group(1) == "summary":
        continue
    if args.only and not any(m.group(1).startswith(o) for o in args.only):
        continue
    groups[m.group(1)][int(m.group(2))] = read(path)
if not groups:
    raise SystemExit("결과 파일이 없습니다: " + args.results)

def column(rows, key):
    """CSV에 그 열이 있으면 빈칸을 뺀 실수 목록, 없으면 빈 목록"""
    out = []
    for r in rows:
        v = r.get(key, "")
        if v not in ("", None):
            try:
                out.append(float(v))
            except ValueError:
                pass
    return out


def active_time(rows):
    """학습 시간(초). 판과 판 사이가 비정상적으로 길면(노트북이 잠든 구간) 그 간격을 보통 간격으로 바꿔서 더한다.
    돌려주는 값: (고친 시간, 기록된 시간)"""
    e = np.array([float(r["elapsed"]) for r in rows])
    gaps = np.diff(np.concatenate([[0.0], e]))
    typical = float(np.median(gaps))
    asleep = gaps > max(10.0, 50.0 * typical)          # 한 판은 길어야 1~2초 → 10초 넘게 비면 멈춰 있던 것
    gaps = np.where(asleep, typical, gaps)
    return float(gaps.sum()), float(e[-1])


rows_out, extra, slept = [], [], []
print(f"{'실험':24s} {'처음 수렴(시드)':>16s} {'마지막 100판 평균':>20s} {'최고 100판':>10s} {'수렴 뒤 유지':>12s} {'학습 시간':>10s} {'판 수':>6s}")
for name, seeds in groups.items():
    first, last100, times, n_epi, peak100, kept = [], [], [], [], [], []
    q_peak, q_over, visited = [], [], []
    for seed, rows in sorted(seeds.items()):
        hit = [int(r["episode"]) for r in rows if r[args.metric] != "" and float(r[args.metric]) >= args.goal]
        if hit:
            first.append(min(hit))
            after = [float(r[args.metric]) >= args.goal for r in rows
                     if r[args.metric] != "" and int(r["episode"]) >= min(hit)]
            kept.append(np.mean(after))
        vals = [float(r[args.curve]) for r in rows if r[args.curve] != ""]
        last100.append(np.mean(vals[-100:]) if vals else np.nan)
        if len(vals) >= 100:
            peak100.append(np.convolve(vals, np.ones(100) / 100, mode="valid").max())
        elif vals:
            peak100.append(np.mean(vals))
        fixed, recorded = active_time(rows)
        times.append(fixed)
        if recorded - fixed > 1.0:
            slept.append((f"{name}_seed{seed}", recorded, fixed))
        q = column(rows, "q_max")
        if q:
            q_peak.append(max(q))
            q_over.append(np.mean(np.array(q) > args.q_bound))
        vf = column(rows, "visited_frac")
        if vf:
            visited.append(vf[-1])
        n_epi.append(len(rows))
    conv = f"{min(first)} ({len(first)}/{len(seeds)})" if first else f"- (0/{len(seeds)})"
    mean, std = np.nanmean(last100), np.nanstd(last100)
    peak = np.mean(peak100) if peak100 else np.nan
    keep = f"{np.mean(kept):.2f}" if kept else "-"
    print(f"{name:24s} {conv:>16s} {mean:>12.2f} ± {std:<6.2f} {peak:>10.2f} {keep:>12s} {np.mean(times):>8.0f}초 {min(n_epi):>6d}")
    rows_out.append([name, min(first) if first else "", len(first), len(seeds),
                     round(mean, 3), round(std, 3), round(peak, 3), round(np.mean(kept), 3) if kept else "",
                     round(np.mean(times), 1), min(n_epi),
                     float(f"{np.median(q_peak):.4g}") if q_peak else "",
                     round(float(np.mean(q_over)), 3) if q_over else "",
                     float(f"{np.mean(visited):.4g}") if visited else ""])
    if q_peak or visited:
        extra.append((name, q_peak, q_over, visited))

if extra:
    print()
    print(f"{'실험':24s} {'q_max 최고(중앙값)':>18s} {'Q 한계 넘은 판':>14s} {'방문한 상태 칸':>14s}")
    for name, q_peak, q_over, visited in extra:
        a = f"{np.median(q_peak):.4g}" if q_peak else "-"
        b = f"{np.mean(q_over):.2f}" if q_over else "-"
        c = f"{np.mean(visited):.4f}" if visited else "-"
        print(f"{name:24s} {a:>18s} {b:>14s} {c:>14s}")

if slept:
    print()
    print(f"학습 시간을 고친 실험 {len(slept)}개 (노트북이 잠든 구간을 뺐다. 기록된 시간 → 고친 시간)")
    for name, recorded, fixed in slept:
        print(f"  {name:32s} {recorded:>7.0f}초 → {fixed:>5.0f}초")

with open(os.path.join(args.results, "summary.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["name", "first_converged_episode", "n_converged", "n_seeds",
                f"last100_{args.curve}_mean", f"last100_{args.curve}_std",
                f"peak100_{args.curve}", "kept_after_convergence", "time_sec", "episodes",
                "q_max_peak_median", "frac_episodes_q_over_bound", "visited_frac_final"])
    w.writerows(rows_out)

# 학습 곡선: 시드별 이동 평균을 구한 뒤 시드 사이의 평균(선)과 ±표준편차(띠)
plt.figure(figsize=(7, 4))
for name, seeds in groups.items():
    curves = []
    for rows in seeds.values():
        v = np.array([float(r[args.curve]) if r[args.curve] != "" else np.nan for r in rows])
        if len(v) >= args.window:
            curves.append(np.convolve(v, np.ones(args.window) / args.window, mode="valid"))
    if not curves:
        continue
    n = min(len(c) for c in curves)
    c = np.array([x[:n] for x in curves])
    x = np.arange(args.window, args.window + n)
    line, = plt.plot(x, c.mean(axis=0), label=f"{name} (n={len(curves)})")
    plt.fill_between(x, c.mean(axis=0) - c.std(axis=0), c.mean(axis=0) + c.std(axis=0),
                     color=line.get_color(), alpha=0.2, linewidth=0)
plt.xlabel("Episode")
plt.ylabel({"length": "Episode length", "ret": "Return", "success": "Success rate"}[args.curve]
           + f" ({args.window}-episode mean)")
plt.legend(fontsize=8)
plt.grid(alpha=0.3)
out = os.path.join(args.results, "curves.pdf")
plt.savefig(out, bbox_inches="tight")
print("저장:", os.path.relpath(os.path.join(args.results, "summary.csv")), ",", os.path.relpath(out))
