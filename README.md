# rl-arm-project

강화학습 수업 텀프로젝트. MuJoCo 평면 로봇 팔(2/3/4관절)이 목표 지점에 팔 끝을 가져다 대는 과제에서,
관절 수와 행동 수가 늘 때 표 방식 Q-learning / DQN / Double DQN이 어디서 왜 무너지는지 분석한다.

## 팀과 역할

| 역할 | 담당 | 폴더 |
|---|---|---|
| A 환경 | 안재호 | `arm/` |
| B 알고리즘 | 장예지 | `agents/` |
| C 실험·분석, 취합 | 권하빈 | `experiments/`, `results*/` |

## 폴더 구성

```
rl-arm-project/
├─ simlab/         교수님 제공 코드 (카트폴, 이륜차)
├─ arm/            팔 환경 MyArm-v0 (MuJoCo XML 생성, Gymnasium 환경, 점검 스크립트)
├─ agents/         학습 스크립트 (train_dqn.py: DQN·Double DQN, train_tabular.py: 표 방식)
├─ experiments/    여러 시드로 돌리고 표·그래프로 정리하는 스크립트
├─ results_pilot/  11/23 시험 학습 결과 (시드 1개, 설정을 정한 근거)
└─ results/        본 실험 결과
```

각 폴더의 자세한 설명은 그 폴더의 README를 본다 (`arm/README.md`, `experiments/README.md`).

## 실행 방법

교수님 simlab 환경(conda `simlab`)에서 실행한다.

```bash
conda activate simlab
cd experiments

python run_all.py E1 --dry     # 실제로 돌리지 않고 명령만 확인
python run_all.py E0           # 구성요소 비교 (2관절)
python run_all.py E1           # 자유도 비교 (토크 5단계)
python run_all.py E2           # 행동 수 비교 (토크 3단계)
python summarize.py --metric eval_success --goal 0.8 --curve success   # 표와 학습 곡선
```

끝난 실험은 건너뛰므로, 중간에 끊겨도 같은 명령을 다시 넣으면 이어서 돈다.

## 실험

| 묶음 | 내용 |
|---|---|
| E0 | 2관절·토크 5단계에서 Q-network / target만 / replay만 / DQN 비교 |
| E1 | 2/3/4관절 × {표 방식, DQN, Double DQN}, 토크 5단계 (행동 25 / 125 / 625개) |
| E2 | 2/3/4관절 × {DQN, Double DQN}, 토크 3단계 (행동 9 / 27 / 81개) |
| E3 | 학습된 모델에 모터 노이즈(σ = 0, 0.1, 0.2, 0.3)를 넣어 평가 |

DQN과 Double DQN은 target 복사 주기 C = 50과 500 두 가지로 모두 돌린다.

## 공통 설정

| 항목 | 값 |
|---|---|
| 에피소드 | 2000 |
| ε 감소 | 매 step ×0.9999, 최소 0.05 |
| 리플레이 메모리 / 배치 | 2000 / 64 |
| target 복사 주기 C | 50, 500 |
| 표 방식 상태 칸 수 | 차원마다 6 |
| 시드 | 0, 1, 2 |

## 결과 파일 이름

`방법_n관절수_k토크단계_c복사주기_seed번호.csv`

예: `dqn_n3_k5_c500_seed0.csv` = DQN, 3관절, 토크 5단계, 복사 주기 500, 시드 0

방법: `tab`(표 방식), `qnet`, `target`, `replay`, `dqn`, `ddqn`
