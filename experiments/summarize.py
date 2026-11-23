"""results 폴더의 CSV를 모아 교수님 9강 표 형식으로 정리하고 학습 곡선을 그린다 (C 담당)

실행:  python summarize.py                               ← 카트폴 기준 (평가 길이 ≥ 475면 수렴)
       python summarize.py --metric eval_success --goal 0.8 --curve success   ← 팔 환경 기준
       python summarize.py --only qnet_n2 dqn_n2         ← 이름이 이 글자로 시작하는 실험만
결과:  화면에 표, ../results/summary.csv, ../results/curves.pdf

표의 세 행 (교수님 표와 같음)
  처음 수렴한 에피소드 (수렴한 시드 수) : 평가 값이 goal 이상이 된 첫 에피소드. 시드 중 가장 빠른 것
  마지막 100판 평균 ± 표준편차          : 시드별 마지막 100판 평균을 구한 뒤, 시드 사이의 평균 ± 표준편차
  학습 시간                              : 시드 평균 (초)

추가 두 열 (배웠다가 무너지는 경우를 가려내려고 넣음)
  최고 100판   : 연속한 100판 평균 가운데 가장 높은 값. 시드 평균. "마지막 100판"보다 훨씬 높으면 배운 뒤 무너진 것
  수렴 뒤 유지 : 처음 수렴한 뒤의 평가 가운데 goal 이상인 비율. 수렴한 시드만의 평균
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

rows_out = []
print(f"{'실험':24s} {'처음 수렴(시드)':>16s} {'마지막 100판 평균':>20s} {'최고 100판':>10s} {'수렴 뒤 유지':>12s} {'학습 시간':>10s} {'판 수':>6s}")
for name, seeds in groups.items():
    first, last100, times, n_epi, peak100, kept = [], [], [], [], [], []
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
        times.append(float(rows[-1]["elapsed"]))
        n_epi.append(len(rows))
    conv = f"{min(first)} ({len(first)}/{len(seeds)})" if first else f"- (0/{len(seeds)})"
    mean, std = np.nanmean(last100), np.nanstd(last100)
    peak = np.mean(peak100) if peak100 else np.nan
    keep = f"{np.mean(kept):.2f}" if kept else "-"
    print(f"{name:24s} {conv:>16s} {mean:>12.2f} ± {std:<6.2f} {peak:>10.2f} {keep:>12s} {np.mean(times):>8.0f}초 {min(n_epi):>6d}")
    rows_out.append([name, min(first) if first else "", len(first), len(seeds),
                     round(mean, 3), round(std, 3), round(peak, 3), round(np.mean(kept), 3) if kept else "",
                     round(np.mean(times), 1), min(n_epi)])

with open(os.path.join(args.results, "summary.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["name", "first_converged_episode", "n_converged", "n_seeds",
                f"last100_{args.curve}_mean", f"last100_{args.curve}_std",
                f"peak100_{args.curve}", "kept_after_convergence", "time_sec", "episodes"])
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
