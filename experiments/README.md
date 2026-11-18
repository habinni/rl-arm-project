# experiments — 실험 실행·평가·정리 (C 담당)

저장소 구조 (simlab은 교수님 코드 그대로, 수정하지 않음)

```
rl-arm-project/
├─ simlab/          교수님 제공 코드
├─ arm/             팔 XML + Gymnasium 환경 (A)
├─ agents/          표 방식, DQN, Double DQN (B)
├─ experiments/     이 폴더 (C)
│   ├─ common.py        공통 도구: 환경 파일 불러오기, 탐욕 평가, CSV 기록
│   ├─ train_qnet.py    교수님 8강 Q-network 학습 루프 + CSV 기록 (기준선·형식 예시)
│   ├─ run_all.py       실험 묶음을 시드별로 차례로 실행
│   └─ summarize.py     교수님 9강 표 형식 요약 + 학습 곡선
└─ results/         결과 CSV (모델 파일 .pt 는 올리지 않음)
```

## 실행 (experiments 폴더에서, conda activate simlab 후)

```bash
python run_all.py cartpole_check          # 카트폴 Q-network 시드 0·1·2 (약 1~2분)
python summarize.py                       # 표 + ../results/curves.pdf
```

확인한 결과 (시드 0·1·2, 500판): 처음 수렴 350번째 (2/3), 마지막 100판 평균 115 ± 21.
교수님 9강 표의 Q-network (337 (1/5), 128 ± 36)와 같은 수준.

중간에 끊겨도 `run_all.py`를 다시 실행하면 끝난 실험은 건너뛰고 이어서 돈다.

## 약속 1 — 환경 (A)

- 환경 파일 하나를 불러오면 `gym.make(이름, **옵션)`이 되도록 `gym.register` 까지 넣기 (교수님 `cartpole_env.py` 방식)
- 옵션은 생성자 인자로: `n_joints`(2/3/4), `n_bins`(3/5), `noise_sigma`(0~0.3)
- 행동 공간은 `Discrete(n_bins ** n_joints)`, 관측은 실수 벡터 `Box`
- 목표에 도달해서 끝나면 `terminated=True`. 시간 제한은 `max_episode_steps`로 (→ `truncated`)
- **마지막 step의 `info`에 `is_success`(True/False)를 넣기** — 성공률을 여기서 읽는다
- 같은 시드로 `reset(seed=...)` 하면 같은 시작 상태가 나와야 함

## 약속 2 — 학습 스크립트 (B)

`train_qnet.py`를 본보기로, 아래 두 가지만 지키면 `run_all.py`와 `summarize.py`가 그대로 붙는다.

1. 인자: `--env`, `--env-file`, `--env-kwargs`(JSON), `--seed`, `--out`, `--episodes` (+ 방법별 인자: `--memory`, `--batch`, `--copy`, `--double` 등)
2. 기록: `common.EpisodeLogger`로 에피소드마다 한 줄, `--eval-every` 판마다 `common.greedy_evaluate` 결과를 같이 기록

target 계산의 종료 표시에는 `terminated`만 쓴다 (`truncated`는 종료가 아님).

## 약속 3 — 파일 이름

`방법_조건_seed번호.csv` — 예: `dqn_n3_k5_seed0.csv`, `tab_n2_k5_seed1.csv`, `ddqn_n4_k3_seed2.csv`
(`run_all.py`의 EXPERIMENTS에 `name="dqn_n3_k5"`로 적으면 자동으로 붙는다)

## 팔 환경용 요약 (환경이 올라온 뒤)

```bash
python summarize.py --metric eval_success --goal 0.8 --curve success
```

## .gitignore 에 추가할 것

```
results/*.pt
results/*.done
```
