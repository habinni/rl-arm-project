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
├─ results/        실험 결과 (시드별 CSV 265개, 노이즈 평가, summary.csv, 시간 순서·신뢰구간 분석)
└─ figures/        논문 그림(PDF·PNG)과 표(tables.tex)
```

각 폴더의 자세한 설명은 그 폴더의 README를 본다 (`arm/README.md`, `experiments/README.md`).

교수님 제공 코드(`simlab/`)는 수업 자료라 저장소에 넣지 않았다. 카트폴로 학습 코드를 점검하는
`cartpole_check`를 돌릴 때만 필요하며, 수업에서 받은 `simlab/` 폴더를 저장소 맨 위에 두면 된다.

## 실행 방법

Python 3.12에서 실행한다 (수업 conda 환경 `simlab`과 같은 버전). 처음 한 번은 패키지를 설치한다.

> **주의**: `results/`에는 논문에 쓴 결과 CSV가 이미 들어 있다. 저장소를 받은 직후
> `python run_all.py all`을 실행하면 전체 학습을 처음부터 다시 돌리며 이 CSV를 덮어쓴다.
> 명령만 확인하려면 `--dry`를 붙이고, 표와 그림만 다시 만들려면 2번부터 실행한다.

```bash
conda activate simlab             # 수업 환경을 쓰는 경우
pip install -r requirements.txt   # gymnasium, matplotlib, mujoco, numpy, torch (버전은 파일 참고)

# 1. 학습 (E0, E1, E1b, E2를 시드 0~4로, 모두 155회)
cd experiments
python run_all.py all --dry    # 실제로 돌리지 않고 명령만 확인
python run_all.py all          # 실행 중 끊기면 같은 명령으로 이어서 돈다 (끝난 실험은 .done 표시로 건너뜀)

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

### 보완 실험 (11/28~29)

```bash
cd experiments
python run_all.py E4           # 4관절 K5: 신경망 128 / 6000 에피소드
python run_all.py E5           # σ=0.3 노이즈 환경에서 학습
python run_all.py E6           # 다른 목표 위치 (0.0, 0.45)
python run_all.py E1 --only dqn_n3_k5 ddqn_n3_k5 --seeds 5 6 7 8 9                          # 시드 추가
python run_all.py E2 --only dqn_n3_k3 ddqn_n3_k3 dqn_n4_k3 ddqn_n4_k3 --seeds 5 6 7 8 9     # 시드 추가
python run_all.py E1 --only ddqn_n4_k5_c500 --seeds 5 6 7 8 9                               # 시드 추가

cd ../arm   # E5 모델의 노이즈 평가 (E3와 같은 방식)
python eval_noise.py --models ../results/ddqntn03_n*_k3_c500_seed*_best.pt \
    --sigmas 0 0.1 0.2 0.3 0.5 0.7 1.0 --out ../results/noise_ddqntn03_k3_c500.csv

cd ../experiments   # 과대평가와 성능 붕괴의 시간 순서 (학습 없이 CSV만 읽음)
python timing_analysis.py
python timing_analysis.py --win 20 --conds dqn_n3_k5_c50 dqn_n3_k5_c500 ddqn_n3_k5_c50 \
    --out ../results/timing_analysis_win20.csv
python confidence_interval.py   # 성공률 95% 신뢰구간과 Double DQN(C=500) 대비 순열 검정 (CSV만 읽음)
```

`noise_ddqn_k3_c500_high.csv`의 `success_drop` 열은 그 실행의 첫 σ(0.5) 대비라, 하락폭은 σ=0 성공률로 직접 계산한다.

## 실험

| 묶음 | 내용 |
|---|---|
| E0 | 2관절·토크 5단계에서 Q-network / target만 / replay만 / DQN 비교 |
| E1 | 2/3/4관절 × {표 방식, DQN, Double DQN}, 토크 5단계 (행동 25 / 125 / 625개) |
| E1b | 2관절 표 방식, 차원당 칸 수 6 / 12 / 24 |
| E2 | 2/3/4관절 × {DQN, Double DQN}, 토크 3단계 (행동 9 / 27 / 81개) |
| E3 | 학습된 Double DQN(C=500, K=3) 모델에 모터 곱셈 노이즈 σ = 0~1.0 (0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0)를 넣어 평가 |
| E4 | 4관절 K5 Double DQN(C=500)을 신경망 128-128, 또는 6000 에피소드로 학습 (실패가 용량·학습량 때문인지 확인) |
| E5 | Double DQN(C=500, K=3)을 σ = 0.3 노이즈 환경에서 학습한 뒤 E3와 같은 σ로 평가 |
| E6 | 목표를 (0.0, 0.45)로 바꿔 3관절 K5의 네 설정을 학습 (결론이 목표 하나에만 해당하는지 확인) |

3관절 이상 조건 중 결론에 쓰는 것(3관절 K3·K5, 4관절 K3, 4관절 K5 Double DQN C=500)은 시드 5~9를 추가해 시드 10개로도 확인했다.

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
| 시드 | 0, 1, 2, 3, 4 (일부 조건은 5~9 추가) |

## 결과 파일 이름

`방법_n관절수_k토크단계_c복사주기_seed번호.csv`

예: `dqn_n3_k5_c500_seed0.csv` = DQN, 3관절, 토크 5단계, 복사 주기 500, 시드 0

방법: `tab`(표 방식), `qnet`, `target`, `replay`, `dqn`, `ddqn`

보완 실험은 방법 이름에 표시를 붙인다: `ddqnh128`(신경망 128), `ddqnep6000`(6000 에피소드), `ddqntn03`(σ=0.3으로 학습), `dqng2`·`ddqng2`(두 번째 목표)
