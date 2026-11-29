# experiments — 실험 실행·평가·정리 (C 담당)

여러 시드로 학습을 돌리고, 결과 CSV를 표·그림·통계로 정리하는 스크립트. 실행 순서는 저장소 맨 위 README를 본다.

| 파일 | 하는 일 |
|---|---|
| `common.py` | 공통 도구: 환경 파일 불러오기, 탐욕 평가, 에피소드별 CSV 기록 |
| `train_qnet.py` | 교수님 8강 Q-network 학습 루프 + CSV 기록 (기준선, 카트폴 점검용) |
| `run_all.py` | 실험 묶음(E0~E6)을 시드별로 차례로 실행. 끝난 실험은 건너뛴다 (`--dry`로 명령만 확인) |
| `summarize.py` | 교수님 9강 표 형식 요약 → `../results/summary.csv`, 학습 곡선 `../results/curves.pdf` |
| `make_figures.py` | 논문 그림(`../figures/fig_*.pdf`)과 표(`../figures/tables.tex`) |
| `timing_analysis.py` | 붕괴한 시드에서 과대평가(q_max > 10) 시작과 성능 붕괴의 시간 순서 → `../results/timing_analysis*.csv` |
| `confidence_interval.py` | 성공률의 95% 신뢰구간(t 분포)과 Double DQN(C=500) 대비 순열 검정 → `../results/confidence_interval.csv` |

`timing_analysis.py`, `confidence_interval.py`, `make_figures.py`는 학습 없이 `results/`의 CSV만 읽는다.

## 결과 파일 이름

`방법_조건_c복사간격_seed번호.csv` — 예: `dqn_n3_k5_c50_seed0.csv`, `ddqn_n4_k3_c500_seed7.csv`, `tab_n2_k5_seed1.csv`

- 방법: `dqn`, `ddqn`, `tab`(표 방식), `qnet`·`target`·`replay`(E0)
- 보완 실험: `ddqnh128`(은닉층 128-128), `ddqnep6000`(6000 에피소드), `ddqntn03`(σ=0.3에서 학습), `dqng2`·`ddqng2`(목표 (0.0, 0.45))
- 열: `episode, length, ret, success, eps, eval_ret, eval_len, eval_success, elapsed, q_max`

## 카트폴 점검

```bash
python run_all.py cartpole_check          # 카트폴 Q-network 시드 0·1·2 (simlab/ 필요)
python summarize.py
```

시드 0·1·2, 500 에피소드에서 처음 수렴 350번째 (2/3), 마지막 100 에피소드 평균 115 ± 21로
교수님 9강 표의 Q-network (337 (1/5), 128 ± 36)와 같은 수준임을 확인했다.
