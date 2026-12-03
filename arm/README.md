# arm

MuJoCo 평면 로봇팔 reaching 환경 `MyArm-v0`

```
arm/
├─ arm_model.py       팔 XML 생성 (make_arm_xml), 물리 설정값
├─ arm_env.py         Gymnasium 환경 MyArm-v0
├─ hand_controller.py 비교용 손 제어기 (야코비안 전치 + 감쇠)
├─ test_arm_env.py    환경 점검 + 무작위 행동 GIF
├─ difficulty.py      환경 난이도 표 (무작위 행동, 손 제어기) → tables/difficulty.csv
├─ make_figure.py     2/3/4관절 팔 그림 → figures/arms.pdf, arms.png
├─ eval_noise.py      학습된 모델의 모터 노이즈 평가 → --out으로 지정한 CSV (논문 결과는 ../results/noise_*.csv)
├─ assets/            arm_n2/3/4.xml (뷰어 확인용)
├─ figures/           무작위 행동 GIF, 팔 그림
└─ tables/            난이도 표, 노이즈 평가 결과
```

## 실행 (arm 폴더에서)

```bash
python arm_model.py           # 2/3/4관절 XML 생성
python arm_env.py             # 관절 수별 무작위 행동 한 판
python test_arm_env.py        # 점검 + figures/random_n2.gif
python test_arm_env.py --n 4  # 4관절 GIF
python difficulty.py          # 난이도 표 (약 10초)
python make_figure.py         # 팔 그림
mjpython -m mujoco.viewer --mjcf assets/arm_n3.xml   # macOS 뷰어
```

## 사용법

```python
import gymnasium as gym
import arm_env

env = gym.make("MyArm-v0", n_joints=3, n_bins=5, noise_sigma=0.1)   # Discrete(125)
env = gym.make("MyArm-v0", n_joints=3, action_mode="branch")         # MultiDiscrete([5, 5, 5]), 손 제어기·점검용
s, info = env.reset(seed=0)
s, r, terminated, truncated, info = env.step(a)
```

## 노이즈 평가

```bash
python eval_noise.py --models ../results/ddqn_n*_k3_c500_seed*_best.pt --out ../results/noise_eval.csv
```

- 모델 크기(관절 수, 토크 단계, 은닉층)는 저장된 가중치에서 읽음 (`agents/train_dqn.py`의 신경망 구조와 같아야 함)
- σ마다 100 에피소드, 탐욕 정책, σ마다 같은 시작 자세 (reset 시드 5000~5099)
- `--sigmas`의 기본값은 0, 0.1, 0.2, 0.3이다. 논문의 평가는 0.5, 0.7, 1.0을 더해 σ = 0~1.0으로 했다 (실행 명령은 저장소 맨 위 README)
- 열: `model, method, n_joints, n_bins, copy, seed, sigma, episodes, success_rate, success_drop, final_dist_mean, steps_mean, return_mean`
- `success_drop` = (σ=0 성공률 − 해당 σ 성공률) / σ=0 성공률

## 난이도 표 열

`n_joints, n_bins, n_actions, policy(random/controller), episodes, success_rate, min_dist_mean, min_dist_std, steps_mean, steps_std`

- `min_dist`: 한 판 동안 팔 끝이 목표에 가장 가까웠던 거리
- `steps`: 성공한 판에서 성공까지 걸린 step 수

## 옵션

| 인자 | 기본값 | 설명 |
|---|---|---|
| `n_joints` | 2 | 관절 수 (2 / 3 / 4) |
| `n_bins` | 5 | 관절당 토크 단계 수 k, ctrl = linspace(−1, 1, k) |
| `noise_sigma` | 0.0 | 모터 노이즈 σ |
| `action_mode` | `"flat"` | `"flat"`: Discrete(kⁿ), `"branch"`: MultiDiscrete([k]·n). 논문의 학습 실험은 모두 `"flat"`이고, `"branch"`는 손 제어기와 환경 점검에서만 쓴다 |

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
