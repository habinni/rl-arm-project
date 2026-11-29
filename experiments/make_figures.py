"""논문에 넣을 그림과 표를 만든다 (C 담당)

실행:  python make_figures.py
결과:  ../figures/fig_main.pdf        조건별 성공률(위)과 Q 과대평가 비율(아래)
       ../figures/fig_curves_n3_k5.pdf  3관절·토크 5단계의 학습 곡선과 q_max 곡선 (네 방법)
       ../figures/fig_e0.pdf          2관절 구성요소 비교의 학습 곡선과 q_max 곡선
       ../figures/fig_scatter.pdf     실험 하나하나의 과대평가 비율과 성공률
       ../figures/tables.tex          논문에 붙여 넣을 LaTeX 표 세 개

그림 안의 글자는 영어로 적는다 (한글 글꼴이 없는 컴퓨터에서도 같은 그림이 나오게).
색은 방법(DQN = 파랑, Double DQN = 주황), 무늬·선 모양은 복사 주기(C=50 = 빗금·점선, C=500 = 채움·실선).
흑백으로 인쇄해도 네 가지가 구분된다.

다른 조건의 곡선을 보려면:  python make_figures.py --cond n4_k3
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
import matplotlib.ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
p = argparse.ArgumentParser()
p.add_argument("--results", default=os.path.join(HERE, "..", "results"))
p.add_argument("--out", default=os.path.join(HERE, "..", "figures"))
p.add_argument("--cond", default="n3_k5", help="학습 곡선을 그릴 조건 (예: n3_k5, n4_k3)")
p.add_argument("--q-bound", type=float, default=10.0, help="Q 값이 넘을 수 없는 한계 (성공 보너스)")
p.add_argument("--window", type=int, default=100, help="성공률 이동 평균 폭")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID = "#191919", "#666666", "#dddddd"
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "hatch.linewidth": 0.6,
    "pdf.fonttype": 42,
})

CONDS = [(2, 3), (2, 5), (3, 3), (3, 5), (4, 3), (4, 5)]            # (관절 수, 관절별 행동 개수 K)
METHODS = [("dqn", 50), ("dqn", 500), ("ddqn", 50), ("ddqn", 500)]  # (방법, 복사 주기)
NAME = {"dqn": "DQN", "ddqn": "Double DQN"}
COLOR = {"dqn": BLUE, "ddqn": ORANGE}


# ── 읽기와 통계 ──────────────────────────────────────────────────────────────
def load():
    groups = defaultdict(dict)
    for path in sorted(glob.glob(os.path.join(args.results, "*_seed*.csv"))):
        m = re.match(r"(.+)_seed(\d+)\.csv$", os.path.basename(path))
        if m:
            with open(path, newline="") as f:
                groups[m.group(1)][int(m.group(2))] = list(csv.DictReader(f))
    if not groups:
        raise SystemExit("결과 파일이 없습니다: " + args.results)
    return groups


def col(rows, key):
    out = []
    for r in rows:
        v = r.get(key, "")
        try:
            out.append(float(v) if v not in ("", None) else np.nan)
        except ValueError:
            out.append(np.nan)
    return np.array(out)


def active_time(rows):
    """학습 시간(초). 판 사이가 10초 넘게 빈 구간(노트북이 잠든 시간)은 보통 간격으로 바꿔 더한다"""
    e = col(rows, "elapsed")
    gaps = np.diff(np.concatenate([[0.0], e]))
    typical = float(np.median(gaps))
    return float(np.where(gaps > max(10.0, 50.0 * typical), typical, gaps).sum())


def stats(seeds):
    """한 조건(시드 여러 개)의 요약"""
    last, peak, first, kept, over, qpeak, times, visited = [], [], [], [], [], [], [], []
    for rows in seeds.values():
        s = col(rows, "success")
        last.append(np.nanmean(s[-100:]))
        peak.append(np.convolve(s, np.ones(100) / 100, mode="valid").max() if len(s) >= 100 else np.nanmean(s))
        ev, ep = col(rows, "eval_success"), col(rows, "episode")
        hit = ep[ev >= 0.8]
        if len(hit):
            first.append(int(hit.min()))
            after = ev[(ep >= hit.min()) & ~np.isnan(ev)]
            kept.append(np.mean(after >= 0.8))
        q = col(rows, "q_max")
        q = q[~np.isnan(q)]
        if len(q):
            over.append(np.mean(q > args.q_bound))
            qpeak.append(q.max())
        v = col(rows, "visited_frac")
        v = v[~np.isnan(v)]
        if len(v):
            visited.append(v[-1])
        times.append(active_time(rows))
    return dict(n=len(seeds), last_mean=np.mean(last), last_std=np.std(last), last_all=last,
                peak=np.mean(peak), first=min(first) if first else None, n_conv=len(first),
                kept=np.mean(kept) if kept else None, over=np.mean(over) if over else None,
                over_all=over, qpeak=np.median(qpeak) if qpeak else None,
                time=np.mean(times), visited=np.mean(visited) if visited else None)


def smooth(v, w):
    v = np.where(np.isnan(v), np.nanmean(v) if np.isfinite(np.nanmean(v)) else 0.0, v)
    return np.convolve(v, np.ones(w) / w, mode="valid")


G = load()
S = {name: stats(seeds) for name, seeds in G.items()}


def key(method, n, k, c):
    return f"{method}_n{n}_k{k}_c{c}"


def bar_style(method, c):
    """C=500은 색으로 채우고, C=50은 흰 바탕에 같은 색 빗금"""
    if c == 500:
        return dict(facecolor=COLOR[method], edgecolor=COLOR[method], linewidth=0.8)
    return dict(facecolor="white", edgecolor=COLOR[method], hatch="////", linewidth=0.8)


def line_style(method, c):
    return dict(color=COLOR[method], linestyle="-" if c == 500 else (0, (4, 2)), linewidth=1.4)


def finish(fig, name):
    path = os.path.join(args.out, name)
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.replace(".pdf", ".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("저장:", os.path.relpath(path))


# ── 그림 1: 조건별 성공률과 과대평가 비율 ────────────────────────────────────
def fig_main():
    fig, axes = plt.subplots(2, 1, figsize=(7.16, 3.9), sharex=True)
    width, x0 = 0.19, np.arange(len(CONDS))
    for ax, field, ylabel in [(axes[0], "last", "Success rate\n(last 100 episodes)"),
                              (axes[1], "over", f"Episodes with\n$q_{{max}}$ > {args.q_bound:g}")]:
        for i, (method, c) in enumerate(METHODS):
            xs = x0 + (i - 1.5) * (width + 0.015)
            vals, errs = [], []
            for n, k in CONDS:
                st = S.get(key(method, n, k, c))
                if st is None:
                    vals.append(np.nan); errs.append(0)
                elif field == "last":
                    vals.append(st["last_mean"]); errs.append(st["last_std"])
                else:
                    vals.append(st["over"] if st["over"] is not None else np.nan)
                    errs.append(np.std(st["over_all"]) if st["over_all"] else 0)
            ax.bar(xs, vals, width, **bar_style(method, c), zorder=3)
            v, e = np.array(vals, float), np.array(errs, float)
            lo, hi = np.minimum(e, v), np.minimum(e, 1.0 - v)      # 평균 ± 표준편차를 0~1 안으로 자른다
            ax.errorbar(xs, v, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.5, zorder=4)
        ax.set_ylim(0, 1.08)
        ax.set_yticks([0, 0.5, 1.0])
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color=GRID, linewidth=0.5, zorder=0)
        ax.tick_params(length=0)
    axes[1].set_xticks(x0)
    axes[1].set_xticklabels([f"{n} joints, K={k}\n({k ** n} actions)" for n, k in CONDS])
    handles = [Patch(label=f"{NAME[m]} (C = {c})", **bar_style(m, c)) for m, c in METHODS]
    axes[0].legend(handles=handles, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.02),
                   frameon=False, handlelength=1.6, columnspacing=1.4)
    fig.subplots_adjust(hspace=0.16)
    finish(fig, "fig_main.pdf")


# ── 그림 2, 3: 학습 곡선과 q_max 곡선 ────────────────────────────────────────
def curves(series, fname, title):
    """series: [(결과 이름, 범례 이름, 선 모양)]"""
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.5))
    for name, label, style in series:
        if name not in G:
            continue
        succ = [smooth(col(r, "success"), args.window) for r in G[name].values()]
        n = min(len(c) for c in succ)
        succ = np.array([c[:n] for c in succ])
        x = np.arange(args.window, args.window + n)
        axes[0].plot(x, succ.mean(axis=0), label=label, **style)
        axes[0].fill_between(x, succ.mean(axis=0) - succ.std(axis=0), succ.mean(axis=0) + succ.std(axis=0),
                             color=style["color"], alpha=0.12, linewidth=0)
        qs = [smooth(col(r, "q_max"), 20) for r in G[name].values() if not np.all(np.isnan(col(r, "q_max")))]
        if qs:
            n = min(len(c) for c in qs)
            qs = np.array([c[:n] for c in qs])
            axes[1].plot(np.arange(20, 20 + n), np.median(qs, axis=0), label=label, **style)
    axes[0].set_ylim(-0.03, 1.03)
    axes[0].set_ylabel(f"Success rate ({args.window}-episode mean)")
    axes[1].set_yscale("symlog", linthresh=args.q_bound)          # 한계까지는 그대로, 그 위는 로그
    lo_, hi_ = axes[1].get_ylim()
    cand = [-20, -10, -5, 0, 5, 10, 20, 50] + [10.0 ** e for e in range(2, 10)]
    ticks = [t for t in cand if lo_ <= t <= hi_]
    if hi_ > 1000:                                                   # 범위가 넓으면 한계 아래는 0, 10만 남긴다
        ticks = [t for t in ticks if t in (-10, 0, 10) or t >= 100]
    axes[1].yaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
    axes[1].yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axes[1].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda t, _: f"{t:g}" if abs(t) < 1000 else f"$10^{{{int(round(np.log10(abs(t))))}}}$"))
    axes[1].axhline(args.q_bound, color=MUTED, linewidth=0.8, linestyle=(0, (1, 1.5)),
                    label=f"return bound ({args.q_bound:g})")
    axes[1].set_ylabel("$q_{max}$ (median over seeds)")
    for ax in axes:
        ax.set_xlabel("Episode")
        ax.grid(color=GRID, linewidth=0.5)
        ax.tick_params(length=2)
    axes[0].set_title(title, loc="left", color=MUTED)
    axes[1].legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0), handlelength=2.4)
    fig.subplots_adjust(wspace=0.28)
    finish(fig, fname)


def fig_curves():
    n, k = re.match(r"n(\d)_k(\d)", args.cond).groups()
    series = [(key(m, n, k, c), f"{NAME[m]} (C = {c})", line_style(m, c)) for m, c in METHODS]
    curves(series, f"fig_curves_{args.cond}.pdf", f"{n} joints, K={k} ({int(k) ** int(n)} actions)")


def fig_e0():
    series = [
        ("qnet_n2_k5", "Q-network", dict(color=AQUA, linestyle=(0, (1, 1.2)), linewidth=1.4)),
        ("target_n2_k5", "Target network only", dict(color=YELLOW, linestyle=(0, (5, 1.5, 1, 1.5)), linewidth=1.4)),
        ("replay_n2_k5", "Experience replay only", dict(color=ORANGE, linestyle=(0, (4, 2)), linewidth=1.4)),
        ("dqn_n2_k5_c50", "DQN (both)", dict(color=BLUE, linestyle="-", linewidth=1.4)),
    ]
    curves(series, "fig_e0.pdf", "2 joints, K=5 (25 actions)")


# ── 그림 4: 실험 하나하나의 과대평가 비율과 성공률 ───────────────────────────
def fig_scatter():
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    for method, c in METHODS:
        xs, ys = [], []
        for n, k in CONDS:
            st = S.get(key(method, n, k, c))
            if st and st["over_all"]:
                xs += list(st["over_all"]); ys += list(st["last_all"])
        ax.scatter(xs, ys, s=16, marker="o" if method == "dqn" else "^", linewidths=0.9,
                   facecolors=COLOR[method] if c == 500 else "white", edgecolors=COLOR[method],
                   label=f"{NAME[method]} (C = {c})", zorder=3, alpha=0.9)
    ax.set_xlabel(f"Fraction of episodes with $q_{{max}}$ > {args.q_bound:g}")
    ax.set_ylabel("Success rate (last 100 episodes)")
    ax.set_xlim(-0.04, 1.04); ax.set_ylim(-0.04, 1.04)
    ax.grid(color=GRID, linewidth=0.5, zorder=0)
    ax.tick_params(length=2)
    ax.legend(frameon=False, loc="upper right", handletextpad=0.3)
    finish(fig, "fig_scatter.pdf")


# ── LaTeX 표 ─────────────────────────────────────────────────────────────────
def pm(st):
    return f"{st['last_mean']:.2f} $\\pm$ {st['last_std']:.2f}"


def conv(st):
    return f"{st['first']} ({st['n_conv']}/{st['n']})" if st["first"] is not None else f"-- (0/{st['n']})"


def sci(v):
    if v is None:
        return "--"
    if abs(v) < 1000:
        return f"{v:.1f}"
    e = int(np.floor(np.log10(abs(v))))
    return f"${v / 10 ** e:.1f}\\times10^{{{e}}}$"


def tables():
    L = ["% make_figures.py 가 만든 표. 숫자를 손으로 고치지 말고 스크립트를 다시 돌릴 것", ""]
    e0 = [("qnet_n2_k5", "Q-network"), ("target_n2_k5", "타깃 네트워크만"),
          ("replay_n2_k5", "경험 리플레이만"), ("dqn_n2_k5_c50", "DQN")]
    e0 = [(n, lab) for n, lab in e0 if n in S]
    if e0:
        L += ["% 표 1: 구성요소 비교 (2관절, 토크 5단계)",
              "\\begin{table}[t]", "\\caption{2관절(행동 25개)에서의 구성요소 비교 (시드 %d개)}" % S[e0[0][0]]["n"],
              "\\label{tab:e0}", "\\centering", "\\begin{tabular}{l" + "c" * len(e0) + "}", "\\hline",
              " & " + " & ".join(lab for _, lab in e0) + " \\\\", "\\hline",
              "처음 수렴한 에피소드 & " + " & ".join(conv(S[n]) for n, _ in e0) + " \\\\",
              "마지막 100 에피소드 성공률 & " + " & ".join(pm(S[n]) for n, _ in e0) + " \\\\",
              "$q_{max}$ 최고값 & " + " & ".join(sci(S[n]["qpeak"]) for n, _ in e0) + " \\\\",
              "학습 시간 (초) & " + " & ".join(f"{S[n]['time']:.0f}" for n, _ in e0) + " \\\\",
              "\\hline", "\\end{tabular}", "\\end{table}", ""]
    L += ["% 표 2: 조건별 성공률과 과대평가 비율",
          "\\begin{table*}[t]", "\\caption{마지막 100 에피소드 성공률(평균 $\\pm$ 표준편차)과, 괄호 안은 $q_{max}$가 한계를 넘은 에피소드의 비율. 시드 수는 칸마다 다르며 시드 열은 Double DQN ($C$ = 500) 기준}",
          "\\label{tab:main}", "\\centering", "\\begin{tabular}{lrccccc}", "\\hline",
          "관절 수, 관절별 행동 개수 $K$ & 행동 수 & 시드 & DQN ($C$ = 50) & DQN ($C$ = 500) & Double DQN ($C$ = 50) & Double DQN ($C$ = 500) \\\\", "\\hline"]
    for n, k in CONDS:
        cells = []
        for m, c in METHODS:
            st = S.get(key(m, n, k, c))
            cells.append(f"{pm(st)} ({st['over']:.2f})" if st and st["over"] is not None else (pm(st) if st else "--"))
        ns = S.get(key("ddqn", n, k, 500))
        L.append(f"{n}관절, $K$={k} & {k ** n} & {ns['n'] if ns else '--'} & " + " & ".join(cells) + " \\\\")
    L += ["\\hline", "\\end{tabular}", "\\end{table*}", ""]
    tab = [("tab_n2_k5", "2관절, 6칸", 6 ** 4), ("tab_n2_k5_b12", "2관절, 12칸", 12 ** 4),
           ("tab_n2_k5_b24", "2관절, 24칸", 24 ** 4), ("tab_n3_k5", "3관절, 6칸", 6 ** 6)]
    tab = [t for t in tab if t[0] in S]
    if tab:
        L += ["% 표 3: 표 방식", "\\begin{table}[t]", "\\caption{표 방식 Q-learning: 상태 칸 수, 방문한 상태 칸의 비율, 성공률}",
              "\\label{tab:tabular}", "\\centering", "\\begin{tabular}{lrcc}", "\\hline",
              "조건 & 상태 칸 수 & 방문한 상태 칸 & 마지막 100 에피소드 성공률 \\\\", "\\hline"]
        for name, lab, size in tab:
            st = S[name]
            vis = f"{100 * st['visited']:.1f}\\%" if st["visited"] is not None else "--"
            L.append(f"{lab} & {size:,}".replace(",", "{,}").replace("관절{,}", "관절,") + f" & {vis} & {pm(st)} \\\\")
        L += ["4관절, 6칸 & 약 168만 & \\multicolumn{2}{c}{(실행하지 않음)} \\\\", "\\hline", "\\end{tabular}", "\\end{table}", ""]
    path = os.path.join(args.out, "tables.tex")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("저장:", os.path.relpath(path))


fig_main()
fig_curves()
fig_e0()
fig_scatter()
tables()
