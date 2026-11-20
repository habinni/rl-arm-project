# arm

MuJoCo 평면 로봇팔 reaching 환경 `MyArm-v0`

```
arm/
├─ arm_model.py     팔 XML 생성 (make_arm_xml), 물리 설정값
├─ arm_env.py       Gymnasium 환경 MyArm-v0
├─ test_arm_env.py  환경 점검 + 무작위 행동 GIF
├─ assets/          arm_n2/3/4.xml (뷰어 확인용)
└─ figures/         무작위 행동 GIF
```

## 실행 (arm 폴더에서)

```bash
python arm_model.py           # 2/3/4관절 XML 생성
python arm_env.py             # 관절 수별 무작위 행동 한 판
python test_arm_env.py        # 점검 + figures/random_n2.gif
python test_arm_env.py --n 4  # 4관절 GIF
mjpython -m mujoco.viewer --mjcf assets/arm_n3.xml   # macOS 뷰어
```

## 사용법

```python
import gymnasium as gym
import arm_env

env = gym.make("MyArm-v0", n_joints=3, n_bins=5, noise_sigma=0.1)   # Discrete(125)
env = gym.make("MyArm-v0", n_joints=3, action_mode="branch")         # MultiDiscrete([5, 5, 5])
s, info = env.reset(seed=0)
s, r, terminated, truncated, info = env.step(a)
```

## 옵션

| 인자 | 기본값 | 설명 |
|---|---|---|
| `n_joints` | 2 | 관절 수 (2 / 3 / 4) |
| `n_bins` | 5 | 관절당 토크 단계 수 k, ctrl = linspace(−1, 1, k) |
| `noise_sigma` | 0.0 | 모터 노이즈 σ |
| `action_mode` | `"flat"` | `"flat"`: Discrete(kⁿ), `"branch"`: MultiDiscrete([k]·n) |

## 환경 설정

| 항목 | 값 |
|---|---|
| 상태 | 관절 각도 n개 + 각속도 n개 (2n차원), 각도 [−π, π), 각속도 [−10, 10] rad/s |
| 행동 | 토크 = ctrl × 0.3 N·m, flat 번호 ↔ 관절별 번호 변환은 `flat_to_branch` / `branch_to_flat` |
| 보상 | 매 step −(팔 끝과 목표 거리), 성공하면 +10 후 종료 |
| 성공 | 팔 끝과 목표 거리 < 0.03 m 이고 팔 끝 속력 < 0.5 m/s |
| 종료 | 도달 시 `terminated`, 200 step(4초)이면 `truncated` |
| info | `distance`, `is_success`, `tip`, `tip_speed`, `torque`, `noise_scale` |
| 노이즈 | 실제 토크 = 명령 × (1+ε), ε ~ N(0, σ²), 관절·step마다 독립, 1+ε는 [0, 2]로 자름 |
| 팔 | 중력 없음, 전체 길이 0.6 m · 질량 0.6 kg (관절 수와 무관) |
| 목표 | (0.2, 0.4) 고정, 시작 자세는 x축으로 편 상태 ±0.05 rad |
| 물리 | timestep 0.01 s, 0.02 s마다 행동, 감쇠 0.05, armature 0.005, 적분기 implicitfast |

- 4관절은 끝 링크가 짧고 가벼워 RK4에서 발산해서 armature와 implicitfast를 사용
- 속력 조건이 없으면 한 행동만 계속 눌러 팔을 돌려도 목표를 스쳐 성공 처리됨 (3관절은 20/20). 속력 조건으로 고정 행동은 모두 실패
- 손으로 만든 제어기로 2/3/4관절 모두 200 step 안에 성공 확인 (`test_arm_env.py`)
- ctrl = 0인 단계는 곱셈 노이즈라 노이즈 영향을 받지 않음
