import numpy as np
import mujoco

KP = 30.0   # 목표 방향으로 당기는 세기
KD = 0.2    # 관절 속도 감쇠


def hand_action(env, kp=KP, kd=KD):   # 야코비안 전치 제어 → 관절별 토크 단계 번호 (branch 형식)
    u = env.unwrapped
    jac = np.zeros((3, u.model.nv))
    mujoco.mj_jacSite(u.model, u.data, jac, None, u._tip_id)
    cmd = kp * jac[:2].T @ (u.goal - u._tip()) - kd * u.data.qvel
    return np.argmin(np.abs(u.levels[None, :] - np.clip(cmd, -1, 1)[:, None]), axis=1)   # 가장 가까운 단계로 반올림


def run_episode(env, seed):   # 손 제어기로 한 판, (성공 여부, 걸린 step, 최소 거리)
    _, info = env.reset(seed=seed)
    u = env.unwrapped
    min_dist, steps = info["distance"], 0
    while True:
        a = hand_action(env)
        if u.action_mode == "flat":
            a = u.branch_to_flat(a)
        _, _, terminated, truncated, info = env.step(a)
        steps += 1
        min_dist = min(min_dist, info["distance"])
        if terminated or truncated:
            return info["is_success"], steps, min_dist
