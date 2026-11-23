import argparse
import os
import numpy as np
import gymnasium as gym
import arm_env  # noqa: F401  "MyArm-v0" 등록
from arm_env import VEL_LIMIT

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=2, help="GIF용 관절 수")
parser.add_argument("--no-gif", action="store_true", help="화면 없는 PC")
args = parser.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
results = []


def check(name, cond, detail=""):   # 결과 한 줄 출력 + 기록
    print(f"[{'OK' if cond else 'X '}] {name}" + (f" — {detail}" if detail else ""))
    results.append(bool(cond))


for n in (2, 3, 4):   # 크기: 상태 2n, 행동 k^n / [k]*n
    e = gym.make("MyArm-v0", n_joints=n)
    b = gym.make("MyArm-v0", n_joints=n, action_mode="branch")
    check(f"n={n} 크기", e.observation_space.shape == (2 * n,) and e.action_space.n == 5 ** n
          and list(b.action_space.nvec) == [5] * n,
          f"상태 {e.observation_space.shape}, flat {e.action_space.n}, branch {[int(x) for x in b.action_space.nvec]}")

u = gym.make("MyArm-v0", n_joints=3).unwrapped
ok = all(  # flat ↔ branch 변환 왕복 확인
    u.branch_to_flat(u.flat_to_branch(a)) == a for a in range(5 ** 3))
check("flat ↔ branch 변환", ok, f"예: 0 → {u.flat_to_branch(0)}, 62 → {u.flat_to_branch(62)}, "
      f"124 → {u.flat_to_branch(124)}")

ef = gym.make("MyArm-v0", n_joints=3)
eb = gym.make("MyArm-v0", n_joints=3, action_mode="branch")
sf, _ = ef.reset(seed=1)
sb, _ = eb.reset(seed=1)
rng = np.random.default_rng(0)
same = True
for _ in range(50):
    a = int(rng.integers(125))
    sf, *_ = ef.step(a)
    sb, *_ = eb.step(eb.unwrapped.flat_to_branch(a))
    same &= np.allclose(sf, sb)
check("flat/branch 같은 결과", same)   # 같은 행동이면 같은 상태

def rollout(seed, sigma):   # 시드 재현성 확인용 30 step
    e = gym.make("MyArm-v0", n_joints=2, noise_sigma=sigma)
    s, _ = e.reset(seed=seed)
    e.action_space.seed(seed)
    out = []
    for _ in range(30):
        s, *_ = e.step(e.action_space.sample())
        out.append(s)
    return np.array(out)
check("시드 재현성 (σ=0.2)", np.allclose(rollout(3, 0.2), rollout(3, 0.2)))

for sigma in (0.0, 0.1, 0.2, 0.3):   # 노이즈 1+ε 평균·표준편차
    e = gym.make("MyArm-v0", n_joints=2, noise_sigma=sigma)
    e.reset(seed=0)
    sc = []
    for _ in range(2000):
        _, _, te, tr, info = e.step(24)          # 24 = 두 관절 모두 +1
        sc.append(info["noise_scale"])
        if te or tr:
            e.reset()
    sc = np.array(sc)
    check(f"노이즈 σ={sigma}", abs(sc.std() - sigma) < 0.02 and abs(sc.mean() - 1) < 0.02,
          f"1+ε 평균 {sc.mean():.3f}, 표준편차 {sc.std():.3f}")

for n in (2, 3, 4):   # 무작위 20판: 성공률·거리·최대 각속도
    e = gym.make("MyArm-v0", n_joints=n)
    e.action_space.seed(0)
    succ, dists, vmax = 0, [], 0.0
    for k in range(20):
        s, _ = e.reset(seed=k)
        while True:
            s, r, te, tr, info = e.step(e.action_space.sample())
            vmax = max(vmax, float(np.abs(e.unwrapped.data.qvel).max()))
            if te or tr:
                break
        succ += info["is_success"]
        dists.append(info["distance"])
    check(f"n={n} 무작위 20판", vmax < VEL_LIMIT,
          f"성공 {succ}/20, 최종 거리 평균 {np.mean(dists):.3f} m, 최대 각속도 {vmax:.1f} rad/s")

import itertools
for n, k in ((2, 5), (3, 5), (4, 3)):   # 한 행동만 계속 눌러서는 성공하지 못하는지 (전부 시험)
    e = gym.make("MyArm-v0", n_joints=n, n_bins=k, action_mode="branch")
    hits = 0
    for a in itertools.product(range(k), repeat=n):
        e.reset(seed=100)
        while True:
            _, _, te, tr, info = e.step(np.array(a))
            if te or tr:
                break
        hits += info["is_success"]
    check(f"n={n} k={k} 고정 행동으로 성공 안 함", hits == 0, f"성공한 고정 행동 {hits}/{k ** n}")

import mujoco
for n in (2, 3, 4):   # 도달 가능성: 손 제어기가 200 step 안에 닿는지
    e = gym.make("MyArm-v0", n_joints=n, action_mode="branch")
    u = e.unwrapped
    steps = []
    for k in range(5):
        e.reset(seed=k)
        for t in range(200):
            jac = np.zeros((3, u.model.nv))
            mujoco.mj_jacSite(u.model, u.data, jac, None, u._tip_id)
            cmd = 30 * jac[:2].T @ (u.goal - u._tip()) - 0.2 * u.data.qvel   # 야코비안 전치 + 감쇠
            a = np.argmin(  # 가장 가까운 토크 단계로 반올림
                np.abs(u.levels[None, :] - np.clip(cmd, -1, 1)[:, None]), axis=1)
            _, _, te, tr, info = e.step(a)
            if te or tr:
                break
        steps.append(t + 1 if info["is_success"] else None)
    check(f"n={n} 도달 가능 (손 제어기)", all(x is not None for x in steps), f"도달까지 step: {steps}")

if not args.no_gif:   # 무작위 행동 GIF 저장
    from PIL import Image
    e = gym.make("MyArm-v0", n_joints=args.n, render_mode="rgb_array")
    e.reset(seed=0)
    e.action_space.seed(0)
    frames = [e.render()]
    while True:
        _, _, te, tr, _ = e.step(e.action_space.sample())
        frames.append(e.render())
        if te or tr:
            break
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    path = os.path.join(HERE, "figures", f"random_n{args.n}.gif")
    imgs = [Image.fromarray(f[::2, ::2]) for f in frames[::2]]
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=40, loop=0)
    check("무작위 행동 GIF", os.path.exists(path), os.path.relpath(path, HERE))

n_ok = sum(results)
print(f"\n{'전부 통과' if n_ok == len(results) else '확인 필요'} ({n_ok}/{len(results)})")
