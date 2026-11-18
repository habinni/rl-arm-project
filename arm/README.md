# arm — MuJoCo 평면 로봇팔 환경 (A 담당, 초안)

```
arm/
├─ arm_model.py     팔 XML 생성 make_arm_xml(n_joints, ...) + 기본 물리 설정값
├─ arm_env.py       Gymnasium 환경 "PlanarArm-v0" (옵션: 관절 수 / 토크 단계 수 / 노이즈 / 행동 형식)
├─ test_arm_env.py  학습 전 점검 16항목 + 무작위 행동 GIF (figures/random_n2.gif)
└─ assets/          arm_model.py를 실행하면 생기는 arm_n2/3/4.xml (뷰어로 보기용)
```

## 실행 (simlab과 같은 파이썬 환경, arm 폴더 안에서)

```bash
python arm_model.py          # 2/3/4관절 XML 만들고 정보 출력
python arm_env.py            # 관절 수별 무작위 한 판
python test_arm_env.py       # 점검 + figures/random_n2.gif
python test_arm_env.py --n 4 # 4관절 GIF
mjpython -m mujoco.viewer --mjcf assets/arm_n3.xml   # (macOS) 마우스로 돌려 보기
```

## 쓰는 법 (B·C용)

```python
import gymnasium as gym
import arm_env  # "PlanarArm-v0" 등록

env = gym.make("PlanarArm-v0", n_joints=3, n_bins=5,
               noise_sigma=0.0, action_mode="flat")    # 일반 DQN: Discrete(125)
env = gym.make("PlanarArm-v0", n_joints=3, action_mode="branch")  # Branching: MultiDiscrete([5,5,5])
s, info = env.reset(seed=0)
s, r, terminated, truncated, info = env.step(a)
info["distance"], info["is_success"]     # 지표용
```

| 항목 | 값 |
|---|---|
| 상태 | [θ₁..θₙ, θ̇₁..θ̇ₙ] 2n차원, θ ∈ [−π, π), θ̇ ∈ [−10, 10] rad/s로 자름 (`observation_space`의 low/high를 이산화 범위로 쓰면 됨) |
| 행동 | 관절당 ctrl = linspace(−1, 1, k), 토크 = ctrl × 0.3 N·m. flat 번호 ↔ 관절별 번호는 `env.unwrapped.flat_to_branch / branch_to_flat` |
| 보상 | 매 step −거리, 거리 < 0.03 m면 +10 받고 종료 |
| 시간 제한 | 200 step (0.02 s × 200 = 4 s) |
| 노이즈 | 실제 토크 = 명령 × (1+ε), ε ~ N(0, σ²), 관절·step마다 독립, 1+ε ∈ [0, 2]로 자름. 시드 고정 시 재현됨 |
| 팔 | 평면, 중력 0, 전체 길이 0.6 m · 질량 0.6 kg (관절 수와 무관), 목표 (0.2, 0.4) 고정, 처음엔 x축으로 편 자세 ±0.05 |

## 초안에서 정한 값 (팀 확인 필요)

전체 길이 0.6 m, 목표 (0.2, 0.4), 도달 기준 3 cm, 보너스 +10, gear 0.3 N·m, 감쇠 0.05,
모터 관성(armature) 0.005, 적분기 implicitfast, 0.02 s마다 행동.
값은 `arm_model.py` 위쪽 상수와 `gym.make` 인자로 바꿀 수 있다.

- 감쇠·armature·implicitfast: 4관절은 끝 링크가 짧고 가벼워서, RK4 + 큰 감쇠 조합에서 시뮬레이션이 발산하는 걸 확인함 → 이 설정으로 해결.
- 손으로 짠 제어기로 2/3/4관절 모두 200 step 안에 도달함을 확인 (test_arm_env.py 7번) → 과제가 풀 수 있는 문제임.
- 노이즈가 0인 토크 단계(ctrl = 0)는 노이즈 영향을 받지 않는다 (곱셈 노이즈라서).
