# 지연 재연결과 ID 교환 분석

두 가지가 들어 있습니다.
1. **여러 프레임 재연결** (`relink_stream.py`): 새 ID를 5프레임 지켜본 뒤, 최근 90프레임 안에 끊긴 ID로 다시 잇고 판정 이후 프레임부터 예전 ID로 내보냅니다(online, 기본값 = TRO-SORT 최종 설정). R-grave(PR #11) 출력 뒤에 붙입니다. 처음 실험한 Delayed 설정(`--online 0 --K 10 --W 30 --max_cost 1.0`)은 출력이 9프레임 늦고, 아래 결과 표가 이 설정입니다.
2. **ID 교환 분석**: 교환을 고치는 방법들의 상한을 정답(GT)을 쓰는 오라클로 쟀습니다. 결과가 부정적이라 방법이 아니라 기록으로 남깁니다.

## 결과 (HOTA / IDF1, Delayed 설정)
online 최종 설정의 결과는 메인 README 표에 있습니다 (DanceTrack val 60.91 / 64.32).
| 데이터 | OA-SORT | + R-grave | + R-grave + 지연 재연결 |
|---|---|---|---|
| DanceTrack val 25개 (설정을 고른 곳) | 60.24 / 61.18 | 60.59 / 62.09 | **61.12 / 63.94** |
| DanceTrack train 40개 | 68.93 / 70.23 | 69.07 / 70.61 | **69.61 / 71.83** |
| SportsMOT val 45개 | 76.51 / 78.02 | 76.47 / 78.01 | **77.44 / 79.68** |

## 실행
R-grave 출력(`oa_relink_grave` 폴더, 시퀀스마다 MOT 형식 txt 하나)이 있으면 CPU만으로 돌아갑니다. `numpy`, `scipy`가 필요하고, 평가에는 TrackEval도 필요합니다.
```bash
python margin_signal/relink_stream.py --res <R-grave 출력 폴더> --seqmap <val_seqmap.txt> --out <OUT>
python margin_signal/eval_modes.py --gt_root <val> --seqmap <val_seqmap.txt> --work <WORK> --tracker R-grave=<R-grave 출력 폴더> TRO-SORT=<OUT>
python margin_signal/paired_test.py --work <WORK> --base R-grave --cmp TRO-SORT
```
기본값이 최종 설정(online, K=5, W=90, max_cost=2.0)입니다. `--max_cost -1`을 주면 아무것도 잇지 않고 입력을 그대로 내보냅니다. 검출부터 평가까지 한 번에 하려면 저장소 루트의 `scripts/run_dancetrack.sh`를 쓰세요.

## 구조
파이썬 파일은 서로 import하므로 한 폴더에 둡니다.

| 파일 | 내용 |
|---|---|
| `relink_stream.py` | **여러 프레임 재연결 (최종)** |
| `relink_delayed.py` | 처음 구현. 비용 함수를 `relink_stream.py`가 가져다 씁니다 |
| `relink_audit.py` | 새로 생긴 ID를 정답으로 분류하고 구간별로 남은 이득을 잽니다 |
| `eval_modes.py`, `paired_test.py` | TrackEval + 틀린 ID 프레임 수, 시퀀스 단위 검정 |
| `switch_anatomy.py`, `takeover_fate.py` | 교환 유형 분해 |
| `agdc.py` | 애매한 두 트랙 맞바꾸기. 파일 읽기와 GT 매칭 함수를 다른 파일이 함께 씁니다 |
| `reappear_check.py`, `reappear_swap.py` | 다시 나타난 사람의 ID 바로잡기와 오라클 |
| `cut_oracle.py` | 붙이기 전에 끊기 오라클, 실수를 섞은 오라클 |
| `log_internal_margin.py`, `compare_signals.py`, `link_signal.py` | 추적기 내부 비용 margin 기록과 신호 정확도 |
| `scripts/` | 서버에서 쓴 실행 스크립트. 경로(`/root/occ/curie`)가 고정돼 있어 기록용입니다 |
| `results/delayed_relink/` | 지연 재연결 결과 (`v2stream_*`가 최종) |
| `results/rgrave_check/` | R-grave의 train, SportsMOT 확인 |
| `results/switch_analysis/` | ID 교환 분석 |
| `docs/experiment_log.md` | 설계, 사전 판정 기준, 실패와 버그까지 적은 전체 기록 |

분석용 파일 일부는 다른 코드가 필요합니다.
- `log_internal_margin.py`, `cut_oracle.py`: HybridSORT 저장소와 PR #2의 `src/oa_sort/`. `cut_oracle.py`는 PR #11의 `occflow`도 필요합니다.
- `compare_signals.py`, `link_signal.py`: `occflow`의 `exitpred.py`. 이 파일은 아직 저장소에 없어서(연우님 H5-1 코드) 지금은 실행할 수 없고, 결과만 `results/`에 있습니다.
