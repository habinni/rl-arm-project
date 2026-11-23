import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces

from arm_model import make_arm_xml, GOAL

FRAME_SKIP = 2           # 0.01초 × 2 = 0.02초마다 행동 1번
VEL_LIMIT = 10.0         # 관측 각속도 범위 [rad/s] (표 방식 이산화 범위)
MAX_EPISODE_STEPS = 200  # 시간 제한 (4초)


class MyArmEnv(gym.Env):   # MuJoCo 평면 로봇팔 reaching 환경
    metadata = {"render_modes": ["rgb_array"], "render_fps": int(1 / (0.01 * FRAME_SKIP))}

    def __init__(self, n_joints=2, n_bins=5, noise_sigma=0.0, action_mode="flat",
                 goal=GOAL, success_radius=0.03, success_speed=0.5, reach_bonus=10.0, init_noise=0.05,
                 render_mode=None):
        if action_mode not in ("flat", "branch"):
            raise ValueError('action_mode는 "flat" 또는 "branch"')
        if n_bins < 2:
            raise ValueError("n_bins는 2 이상")
        self.n_joints = int(n_joints)              # 관절 수 2/3/4
        self.n_levels = int(n_bins)                # 관절당 토크 단계 수 k
        self.noise_sigma = float(noise_sigma)      # 모터 노이즈 σ
        self.action_mode = action_mode             # flat: Discrete(k^n), branch: MultiDiscrete([k]*n)
        self.goal = np.array(goal, dtype=np.float64)
        self.success_radius = float(success_radius)   # 도달 거리 기준 [m]
        self.success_speed = float(success_speed)     # 도달 속도 기준 [m/s] (돌면서 스쳐 지나가는 경우 제외)
        self.reach_bonus = float(reach_bonus)         # 도달 보너스
        self.init_noise = float(init_noise)           # 시작 자세 무작위 폭

        self.model = mujoco.MjModel.from_xml_string(make_arm_xml(self.n_joints, goal=tuple(goal)))
        self.data = mujoco.MjData(self.model)
        self.frame_skip = FRAME_SKIP
        self.dt = self.model.opt.timestep * FRAME_SKIP
        self._tip_id = self.model.site("tip").id

        self.levels = np.linspace(-1.0, 1.0, self.n_levels)   # 토크 단계 ctrl 값 (k=5: -1~1, 0.5 간격)

        n = self.n_joints
        high = np.concatenate([np.full(n, np.pi), np.full(n, VEL_LIMIT)]).astype(np.float32)
        self.observation_space = spaces.Box(-high, high, dtype=np.float32)   # [각도 n개, 각속도 n개]
        if action_mode == "flat":
            self.action_space = spaces.Discrete(self.n_levels ** n)          # 일반 DQN·표 방식용
        else:
            self.action_space = spaces.MultiDiscrete([self.n_levels] * n)    # Branching DQN용

        self.render_mode = render_mode
        self._renderer = None

    def flat_to_branch(self, a):   # flat 번호 → 관절별 단계 번호 (첫 관절이 가장 높은 자리)
        return np.array(np.unravel_index(int(a), (self.n_levels,) * self.n_joints))

    def branch_to_flat(self, a_branch):   # 관절별 단계 번호 → flat 번호
        return int(np.ravel_multi_index(tuple(int(x) for x in a_branch),
                                        (self.n_levels,) * self.n_joints))

    def _obs(self):   # 상태: [-π, π)로 감싼 각도 + 잘라낸 각속도
        theta = (self.data.qpos + np.pi) % (2 * np.pi) - np.pi
        vel = np.clip(self.data.qvel, -VEL_LIMIT, VEL_LIMIT)
        return np.concatenate([theta, vel]).astype(np.float32)

    def _tip(self):   # 팔 끝 (x, y)
        return self.data.site_xpos[self._tip_id][:2].copy()

    def _tip_speed(self):   # 팔 끝 속력 [m/s]
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, self._tip_id, vel, 0)
        return float(np.linalg.norm(vel[3:5]))

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)   # self.np_random 시드 (노이즈도 이 RNG 사용)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.np_random.uniform(-self.init_noise, self.init_noise, self.n_joints)   # 쭉 편 자세 근처
        self.data.qvel[:] = self.np_random.uniform(-self.init_noise, self.init_noise, self.n_joints)
        mujoco.mj_forward(self.model, self.data)
        dist = float(np.linalg.norm(self._tip() - self.goal))
        return self._obs(), {"distance": dist, "is_success": False, "tip": self._tip()}

    def step(self, action):
        if self.action_mode == "flat":
            idx = self.flat_to_branch(action)
        else:
            idx = np.asarray(action, dtype=int)
        cmd = self.levels[idx]   # 관절별 명령 ctrl ∈ [-1, 1]

        if self.noise_sigma > 0:   # 실제 토크 = 명령 × (1+ε), ε ~ N(0, σ²) 관절·스텝마다 독립
            eps = self.np_random.normal(0.0, self.noise_sigma, self.n_joints)
            scale = np.clip(1.0 + eps, 0.0, 2.0)   # 반대로 돌지 않게, 최대 2배
        else:
            scale = np.ones(self.n_joints)
        self.data.ctrl[:] = cmd * scale

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        tip = self._tip()
        dist = float(np.linalg.norm(tip - self.goal))
        speed = self._tip_speed()
        success = dist < self.success_radius and speed < self.success_speed   # 목표 근처에서 거의 멈춰야 성공
        reward = -dist + (self.reach_bonus if success else 0.0)   # 매 스텝 -거리, 도달 시 보너스
        info = {"distance": dist, "is_success": bool(success), "tip": tip, "tip_speed": speed,
                "torque": self.data.actuator_force.copy(), "noise_scale": scale}
        return self._obs(), float(reward), bool(success), False, info   # 도달하면 terminated

    def render(self):   # 위에서 본 그림 (rgb 배열)
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=480, width=480)
        self._renderer.update_scene(self.data, camera="top")
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


gym.register(id="MyArm-v0", entry_point=MyArmEnv, max_episode_steps=MAX_EPISODE_STEPS)   # import 시 등록


if __name__ == "__main__":   # 관절 수별 무작위 행동 한 판
    for n in (2, 3, 4):
        env = gym.make("MyArm-v0", n_joints=n)
        s, info = env.reset(seed=0)
        total, steps = 0.0, 0
        while True:
            s, r, terminated, truncated, info = env.step(env.action_space.sample())
            total += r
            steps += 1
            if terminated or truncated:
                break
        print(f"n={n}: 상태 {env.observation_space.shape}, 행동 {env.action_space}, "
              f"{steps} step, 보상 합 {total:.1f}, 마지막 거리 {info['distance']:.3f} m, "
              f"성공 {info['is_success']}")
        env.close()
