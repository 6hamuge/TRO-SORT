# R-grave: 뭉침에서 사라진 트랙의 묘지 재연결 (궤적만 사용)

OA-SORT, Hybrid-SORT 같은 운동 기반 추적기에 덧붙이는 온라인 모듈이다. 학습과 외형 정보를 쓰지 않는다.
추적기가 이미 포기(삭제)한 트랙 중 **다른 사람과 겹친 채 사라진 트랙**을 잠시 보관한다. 새 검출이 그 트랙의 등속 예측 위치와 확실히 맞을 때만 옛 ID를 다시 붙인다.

## 왜 이 방법인가
1. **원인 (0단계):** ID 오류는 3명 이상이 오래 겹칠 때 몰린다. 비선형 운동은 원인이 아니었다.
2. **뭉침 안에서 더 잘 맞히기는 실패 (실험 A~E, H4):**
   - 위치·운동 정보를 연결 비용에 더 넣어도 OA-SORT를 넘지 못했다.
   - 뭉침이 풀린 직후 추적기는 이미 ID를 95% 맞힌다. 궤적으로 다시 짝지으면 80%만 맞아서, 덮어쓰면 해롭다(HOTA −8).
3. **추적기가 포기한 곳에서는 궤적이 이긴다 (오라클 재연결, `tools/oracle_relink.py`):**
   - 3명 이상 오류의 69%가 "놓친 뒤 새 ID"다.
   - 뭉침에서 놓친 트랙 후보(평균 2.46개) 중 정답을 고르는 정확도는 등속 운동 86.5%, 무작위 57.7%다.
   - 그 트랙에 추적기가 붙인 ID의 정답률은 0%다.
   - 그래서 **추적기가 포기한 트랙만** 궤적으로 다시 잇는다.

## 방법
매 프레임, Hybrid-SORT의 세 단계 연결이 모두 끝나고 새 트랙을 만들기 직전에 다음을 한다.
1. **묘지:** max_age(30)를 넘겨 삭제된 트랙 중, 마지막 관측 때 다른 트랙과 IoU ≥ 0.1로 겹쳐 있던 트랙만 60프레임 동안 보관한다.
2. **비용:** 남은 고신뢰 검출과 묘지 트랙을 비교한다.
   - 비용 = 등속 외삽 위치와 검출 중심의 거리 ÷ 높이 + |log 높이비|
   - 외삽은 최근 관측 5개 기준이고, 최대 10프레임까지다.
3. **확신할 때만 잇기:** 1등 비용 ≤ 1.0이고 2등과의 차이 ≥ 0.2일 때만 옛 ID를 붙인다.
   - 칼만 상태는 새로 시작한다. 틀려도 추적 자체가 망가지지 않게 하기 위해서다.
   - 검출은 최소 비용 순서로 처리하고, 묘지 트랙 하나는 한 번만 쓴다.
- 미래 정보를 쓰지 않는다. 설정은 사후 오라클(c_real) 값 그대로이고, val에서 튜닝하지 않았다.
- 구현: `occflow/occflow/integration/oa_flow.py`의 `_relink`, `_relink_record`. 설정: `occflow/occflow/config.py`의 `RelinkConfig`, 프리셋 `relink_grave`.

## 결과 (DanceTrack val 25개, 같은 검출, TrackEval)
| 기준 추적기 | 조건 | HOTA | AssA | IDF1 | IDSW |
|---|---|---:|---:|---:|---:|
| OA-SORT (재현) | 기준 | 60.24 | 46.08 | 61.18 | 1672 |
| | **+ R-grave** | **60.59** | **46.63** | **62.09** | 1662 |
| Hybrid-SORT | 기준 | 59.22 | 44.58 | 60.42 | 1705 |
| | **+ R-grave** | **59.57** | **45.13** | **61.26** | 1690 |

**시퀀스별** (시퀀스 단위 부트스트랩 2,000회)
| | HOTA 오름 / 내림 | HOTA 95% CI | IDF1 내림 | IDF1 95% CI |
|---|---|---|---:|---|
| OA-SORT + R-grave | 10 / 7 | [+0.05, +1.05] | **0개** | [+0.39, +1.98] |
| Hybrid-SORT + R-grave | 11 / 6 | [+0.05, +0.94] | **0개** | [+0.32, +1.68] |

- 추적 시간 증가는 +0.6%다.
- 동작 검증: 재연결 경로를 타되 모두 기권하는 설정(`oa_relink_null`, `hy_relink_null`)의 출력이 원래 추적기와 25개 시퀀스 모두 바이트 단위로 같다.

**뺀 변형 (같은 실험에서 비교)**
| 조건 | 내용 | 결과 |
|---|---|---|
| R | 목록 안(max_age 이내) 트랙도 `update`로 이음 | IDSW는 가장 많이 줄지만(1599) HOTA가 떨어진 시퀀스가 10개, Hybrid-SORT에서는 HOTA −0.13 |
| R-fresh | 목록 안 트랙도 새 칼만 상태 + 옛 ID | OA-SORT 위에서 IDF1 62.39로 가장 높지만 HOTA가 떨어진 시퀀스가 10개, Hybrid-SORT에서는 HOTA −0.12 |

목록 안 트랙은 Hybrid-SORT 3단계(OC-SORT의 OCR)가 이미 거절한 후보다. 그래서 다시 이으면 오연결 위험이 크다.

## 한계
- IDF1 +1.0 목표에는 못 미친다(+0.91, +0.84). val에서만 확인했다.
- 3명 이상 오류의 75%인 ID 교환(swap, takeover)에는 효과가 없다. 이 방법은 "끊긴 뒤 새 ID"를 줄인다.
- 사후 오라클(c_real: HOTA 60.64, IDF1 62.94)보다 이득이 작다. 사후 평가가 이득을 약 두 배 부풀린다.

## 실행
WSL Ubuntu 기준이다. 환경, 데이터, 재현 코드는 `setup_wsl.sh`로 준비한다.
```bash
bash occflow/scripts/setup_wsl.sh                 # 환경, HybridSORT, 데이터, 가중치(bytetrack_dance_model.pth.tar), 재현 코드
bash occflow/scripts/run_local.sh                 # 검출 캐시 생성 (val)
bash occflow/scripts/run_relink.sh                # OA-SORT 위: A, R-null, R, R-in, R-grave
STEP=timing bash occflow/scripts/run_relink.sh    # 추적 시간
bash occflow/scripts/run_final.sh                 # R-fresh, Hybrid-SORT 위 R-grave (동일성 검사 포함)

# 단일 시퀀스
python occflow/occflow/integration/run_oa_flow.py --repo HybridSORT --code_dir CODE_DIR \
    --det_cache DET_CACHE --output OUT --sequence dancetrack0026 \
    --modes oa_sort,oa_relink_grave,hybrid,hy_relink_grave
```

사후 오라클(동기 실험):
```bash
python occflow/tools/oracle_relink.py --gt_root data/val --res A_RESULT_DIR \
    --events A_events.csv --participations oa_sort_participations.csv --out OUT
```

## 파일
| 파일 | 내용 |
|---|---|
| `occflow/occflow/integration/oa_flow.py` | 재연결 구현 (`_relink_record`, `_relink_cost`, `_relink`) |
| `occflow/occflow/config.py` | `RelinkConfig`, 프리셋 `relink*` |
| `occflow/occflow/integration/run_oa_flow.py` | 모드 `oa_relink*`, `hy_relink*`, 추적 시간 기록 |
| `occflow/occflow/hook.py`, `history.py` | 실험 A~E에서 바뀐 부분 (`variant_prediction`). 재연결과 직접 관련은 없지만 `config.py`와 맞추려고 함께 올린다 |
| `occflow/scripts/run_relink.sh`, `run_final.sh` | 실험 실행 |
| `occflow/scripts/setup_wsl.sh`, `run_local.sh` | 가중치 이름을 `bytetrack_dance_model.pth.tar`로 수정(sha256 동일), 검출 캐시 경로 분리 |
| `occflow/tools/oracle_relink.py` | 사후 오라클 (c), (c′), c_real |
| `docs/` | 이슈 본문과 결과 댓글 (온라인 재연결, 마무리 실험) |

참고: `oa_flow.py`, `config.py`, `run_oa_flow.py`에는 방향별 BAM 실험 코드(`DBAMConfig`, `oa_dbam*` 모드)도 들어 있다. 기본값은 꺼져 있고, R-grave 결과에는 영향이 없다. 그 실험은 실패했다(HOTA −5.5).

## 관련 연구
- MotionTrack (CVPR 2023)의 Refind Module: 잃은 트랙의 최근 위치로 새 검출을 다시 찾는다. 학습 기반이다.
- StrongSORT의 AFLink: 외형 없이 시공간 정보로 트랙렛을 잇는다. 오프라인이다.
- OC-SORT의 OCR: 마지막 관측 재연결. Hybrid-SORT 3단계에 해당한다.
- R-grave는 이들의 경량 온라인판이다. 학습이 없고, 뭉침에서 사라진 트랙만 후보로 두고, 확신 조건을 넘을 때만 잇고, 칼만 상태는 새로 시작한다.
