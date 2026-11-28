import argparse
import os
import numpy as np
import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import arm_env  # noqa: F401  "MyArm-v0" 등록
from arm_model import TOTAL_LENGTH, LINK_COLORS
from hand_controller import hand_action

HERE = os.path.dirname(os.path.abspath(__file__))
parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=0, help="시작 자세 시드")
parser.add_argument("--out", default=os.path.join(HERE, "figures", "arms"), help="확장자 없이 (.pdf, .png 둘 다 저장)")
args = parser.parse_args()


def joint_points(u):   # 관절 위치들 + 팔 끝 (x, y)
    pts = [u.data.body(f"link{i}").xpos[:2].copy() for i in range(u.n_joints)]
    return np.array(pts + [u._tip()])


def rgba(s):   # MJCF 색 문자열 → matplotlib 색
    return tuple(float(x) for x in s.split())


plt.rcParams.update({"font.size": 7, "xtick.labelsize": 6, "ytick.labelsize": 6})   # 논문 1단 폭에서 읽히는 글자 크기
fig, axes = plt.subplots(1, 3, figsize=(3.35, 1.5), sharey=True)   # 저장 시 여백 포함 약 3.5 in (IEEE 1단 폭)
for ax, n in zip(axes, (2, 3, 4)):
    env = gym.make("MyArm-v0", n_joints=n, action_mode="branch")
    u = env.unwrapped
    env.reset(seed=args.seed)
    start, tips = joint_points(u), [u._tip()]
    while True:   # 손 제어기로 목표까지 이동하며 팔 끝 궤적 기록
        _, _, terminated, truncated, info = env.step(hand_action(env))
        tips.append(u._tip())
        if terminated or truncated:
            break
    end, tips = joint_points(u), np.array(tips)

    ax.add_patch(plt.Circle((0, 0), TOTAL_LENGTH, fill=False, ls=":", lw=0.5, color="0.6"))   # 작업 공간
    ax.add_patch(plt.Circle(tuple(u.goal), u.success_radius, color="tab:red", alpha=0.35, lw=0))   # 성공 범위
    ax.plot(*u.goal, "x", color="tab:red", ms=4, mew=1, label="goal")
    ax.plot(start[:, 0], start[:, 1], "-o", color="0.75", lw=1.5, ms=2, zorder=2, label="start pose")   # 시작 자세
    ax.plot(tips[:, 0], tips[:, 1], "--", color="0.35", lw=0.6, zorder=3, label="tip path")   # 팔 끝 궤적
    for i in range(n):   # 도달 자세 (링크마다 색)
        ax.plot(end[i:i + 2, 0], end[i:i + 2, 1], "-", color=rgba(LINK_COLORS[i]), lw=2.2,
                solid_capstyle="round", zorder=4)
    ax.plot(end[:-1, 0], end[:-1, 1], "o", color="0.15", ms=2.5, zorder=5)   # 관절
    ax.plot(*end[-1], "o", color="tab:red", ms=2.2, zorder=5)   # 팔 끝
    ax.plot(0, 0, "s", color="0.15", ms=3.5, zorder=5)   # 고정 base
    ax.set_title(f"{n} joints, {len(tips) - 1} steps" + ("" if info["is_success"] else " (fail)"), fontsize=7, pad=3)
    ax.set_xlim(-0.2, 0.68)   # 팔이 움직이는 영역만
    ax.set_ylim(-0.15, 0.62)
    ax.set_aspect("equal")
    ax.set_xticks([0, 0.3, 0.6])
    ax.set_yticks([0, 0.3, 0.6])
    ax.grid(alpha=0.25, lw=0.5)
    env.close()
axes[0].set_ylabel("y [m]")
axes[1].set_xlabel("x [m]", labelpad=1)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=6, frameon=False, bbox_to_anchor=(0.5, -0.04),
           handlelength=1.8, columnspacing=1.2)
fig.tight_layout(pad=0.2, w_pad=0.4, rect=(0, 0.1, 1, 1))
os.makedirs(os.path.dirname(args.out), exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(f"{args.out}.{ext}", dpi=200, bbox_inches="tight")
print("저장:", args.out + ".pdf / .png")
