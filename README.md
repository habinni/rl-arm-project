# rl-arm-project

강화학습 수업 텀프로젝트. MuJoCo 평면 로봇 팔(2/3/4관절)이 목표 지점에 팔 끝을 가져다 대는 과제에서,
관절 수와 행동 수가 늘 때 표 방식 Q-learning / DQN / Double DQN이 어디서 어떻게 무너지는지 분석한다.

## 팀과 역할

| 역할 | 담당 | 폴더 |
|---|---|---|
| A 환경 | 안재호 | `arm/` |
| B 알고리즘 | 장예지 | `agents/` |
| C 실험·분석, 취합 | 권하빈 | `experiments/`, `results*/`, `figures/` |

## 폴더 구성

```
rl-arm-project/
├─ arm/            팔 환경 MyArm-v0 (MuJoCo XML 생성, Gymnasium 환경, 환경 난이도, 노이즈 평가, 팔 그림)
├─ agents/         학습 스크립트 (train_dqn.py: DQN·Double DQN, train_tabular.py: 표 방식)
├─ experiments/    여러 시드로 돌리고 표·그림으로 정리하는 스크립트
├─ results_pilot/  11/23 시험 학습 결과 (시드 1개, 설정을 정한 근거)
├─ results/        본 실험 결과 (CSV 155개, 노이즈 평가, summary.csv)
└─ figures/        논문 그림(PDF·PNG)과 표(tables.tex)
```

각 폴더의 자세한 설명은 그 폴더의 README를 본다 (`arm/README.md`, `experiments/README.md`).

교수님 제공 코드(`simlab/`)는 수업 자료라 저장소에 넣지 않았다. 카트폴로 학습 코드를 점검하는
`cartpole_check`를 돌릴 때만 필요하며, 수업에서 받은 `simlab/` 폴더를 저장소 맨 위에 두면 된다.

## 실행 방법

수업 환경(conda `simlab`: Python 3.12, PyTorch, MuJoCo 3.17, Gymnasium)에서 실행한다.

```bash
conda activate simlab

# 1. 학습 (E0, E1, E1b, E2를 시드 0~4로, 모두 155회)
cd experiments
python run_all.py all --dry    # 실제로 돌리지 않고 명령만 확인
python run_all.py all          # 끝난 실험은 건너뛰므로 끊겨도 같은 명령으로 이어서 돈다

# 2. 표와 그림
python summarize.py --metric eval_success --goal 0.8 --curve success   # 표, results/summary.csv
python make_figures.py                                                  # figures/ 의 그림과 tables.tex

# 3. 환경 난이도 (학습 없는 무작위 정책·손 제어기, 조건마다 200 에피소드)
cd ../arm
python difficulty.py           # arm/tables/difficulty.csv
python make_figure.py          # arm/figures/arms.pdf (손 제어기 궤적)

# 4. 모터 노이즈 평가 E3 (1번에서 저장된 Double DQN C=500, K=3 모델 15개, σ마다 100 에피소드)
python eval_noise.py --models ../results/ddqn_n*_k3_c500_seed*_best.pt \
    --sigmas 0 0.1 0.2 0.3 --out ../results/noise_ddqn_k3_c500.csv
python eval_noise.py --models ../results/ddqn_n*_k3_c500_seed*_best.pt \
    --sigmas 0.5 0.7 1.0 --out ../results/noise_ddqn_k3_c500_high.csv
```

학습된 모델 파일(`*_best.pt`)은 용량 때문에 저장소에 올리지 않았다. 4번은 1번을 먼저 돌려야 한다.

## 실험

| 묶음 | 내용 |
|---|---|
| E0 | 2관절·토크 5단계에서 Q-network / target만 / replay만 / DQN 비교 |
| E1 | 2/3/4관절 × {표 방식, DQN, Double DQN}, 토크 5단계 (행동 25 / 125 / 625개) |
| E1b | 2관절 표 방식, 차원당 칸 수 6 / 12 / 24 |
| E2 | 2/3/4관절 × {DQN, Double DQN}, 토크 3단계 (행동 9 / 27 / 81개) |
| E3 | 학습된 Double DQN(C=500, K=3) 모델에 모터 곱셈 노이즈 σ = 0~1.0 (0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0)를 넣어 평가 |

DQN과 Double DQN은 target 복사 주기 C = 50과 500 두 가지로 모두 돌린다.

## 공통 설정

| 항목 | 값 |
|---|---|
| 에피소드 | 2000 |
| 할인율 γ | 0.99 |
| ε 감소 | 1.0에서 매 step ×0.9999, 최소 0.05 |
| 리플레이 메모리 / 배치 | 2000 / 64 |
| target 복사 주기 C | 50, 500 |
| 표 방식 상태 칸 수 | 차원마다 6 |
| 시드 | 0, 1, 2, 3, 4 |

## 결과 파일 이름

`방법_n관절수_k토크단계_c복사주기_seed번호.csv`

예: `dqn_n3_k5_c500_seed0.csv` = DQN, 3관절, 토크 5단계, 복사 주기 500, 시드 0

방법: `tab`(표 방식), `qnet`, `target`, `replay`, `dqn`, `ddqn`
