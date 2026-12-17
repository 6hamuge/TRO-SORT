# Baseline comparison: DeepSORT, ByteTrack, OC-SORT, Hybrid-SORT

TRO-SORT를 기존 추적기와 **같은 검출 결과**로 비교한 실험입니다. 모든 방법에 같은 YOLOX 검출 캐시를 넣었으므로, 결과 차이는 연결(association) 방법에서만 나옵니다.

## 결과 요약

- TRO-SORT는 DanceTrack val과 SportsMOT val **두 데이터셋 모두에서 AssA와 IDF1이 가장 높습니다.**
- 외형(ReID)을 쓰는 DeepSORT가 가장 낮습니다. 옷이 비슷한 사람들 사이에서는 외형 특징이 오히려 연결을 방해합니다. 궤적만 쓰는 방향을 뒷받침하는 결과입니다.

### DanceTrack val (25 sequences)

| Tracker | Appearance | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | Wrong-ID frames |
| :--- | :--: | :--: | :--: | :--: | :--: | :--: | :--: | :--: |
| DeepSORT | ✓ | 45.89 | 70.87 | 29.94 | 46.68 | 87.01 | 2922 | 108,193 |
| ByteTrack | | 47.26 | 70.68 | 31.73 | 52.03 | 88.30 | 1933 | 97,467 |
| OC-SORT | | 51.98 | 77.41 | 35.02 | 51.40 | 87.29 | 1922 | 92,866 |
| Hybrid-SORT | | 59.22 | 79.04 | 44.58 | 60.42 | 89.51 | 1705 | 78,755 |
| OA-SORT (baseline) | | 60.24 | 79.12 | 46.08 | 61.18 | 89.55 | **1672** | 77,236 |
| **TRO-SORT (ours)** | | **60.91** | 78.57 | **47.43** | **64.32** | 89.49 | 1784 | **70,834** |

### SportsMOT val (45 sequences)

| Tracker | Appearance | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | Wrong-ID frames |
| :--- | :--: | :--: | :--: | :--: | :--: | :--: | :--: | :--: |
| DeepSORT | ✓ | 63.84 | 76.99 | 52.97 | 71.51 | 93.22 | 1145 | 76,014 |
| ByteTrack | | 65.96 | 77.67 | 56.04 | 75.29 | 94.62 | 970 | 67,334 |
| OC-SORT | | 72.96 | 86.89 | 61.30 | 73.78 | 93.78 | 1202 | 69,337 |
| Hybrid-SORT | | 76.12 | 87.74 | 66.08 | 77.60 | **94.90** | 852 | 60,362 |
| OA-SORT (baseline) | | 76.51 | **87.80** | 66.71 | 78.02 | 94.89 | **828** | 59,054 |
| **TRO-SORT (ours)** | | **78.45** | 87.69 | **70.21** | **81.52** | 94.80 | 1076 | **49,002** |

- **Wrong-ID frames:** GT와 1:1로 짝지은 ID가 아닌 다른 ID로 추적된 프레임 수입니다. 작을수록 좋습니다.
- **TRO-SORT의 IDSW가 높은 이유:** online 재연결은 판정 전 몇 프레임을 새 ID로 내보낸 뒤 예전 ID로 되돌립니다. 그래서 되돌리는 순간이 교체 1회로 더 세어집니다. 틀린 ID로 지낸 시간은 모든 방법 중 가장 짧습니다.

### OA-SORT 대비 차이 (95% CI, 시퀀스 부트스트랩 2,000회)

| | DanceTrack HOTA | DanceTrack IDF1 | SportsMOT HOTA | SportsMOT IDF1 |
| :--- | :--: | :--: | :--: | :--: |
| DeepSORT | −14.15 [−17.65, −10.90] | −13.91 [−18.76, −9.66] | −12.70 [−13.88, −11.57] | −6.15 [−7.79, −4.55] |
| ByteTrack | −12.77 [−17.41, −8.37] | −9.42 [−15.13, −4.13] | −10.85 [−11.93, −9.80] | −2.78 [−4.10, −1.51] |
| OC-SORT | −8.30 [−11.99, −5.08] | −10.23 [−14.47, −6.52] | −3.65 [−4.85, −2.48] | −4.18 [−5.80, −2.63] |
| **TRO-SORT** | **+0.94** [+0.27, +1.61] | **+3.19** [+1.91, +4.61] | **+2.05** [+1.50, +2.65] | **+3.61** [+2.74, +4.50] |

## 실험 설정

- **검출:** YOLOX (DanceTrack 가중치), conf 0.1. 모든 방법이 같은 검출 캐시를 씁니다.
- **출력 필터:** min_box_area 100, 모든 방법 동일.
- **추적기 코드:** [Hybrid-SORT](https://github.com/ymzis69/HybridSORT) 저장소에 들어 있는 원본 코드를 고치지 않고 씁니다. 설정은 각 방법의 DanceTrack 기본값입니다.

  | Tracker | 설정 |
  | :--- | :--- |
  | ByteTrack | track_thresh 0.6, track_buffer 30, match_thresh 0.9 |
  | OC-SORT | det_thresh 0.6, IoU 0.3, inertia 0.2, delta_t 3 |
  | DeepSORT | ByteTrack 저장소의 DeepSORT와 같은 설정. ReID는 deep_sort_pytorch의 `ckpt.t7`(Market-1501 학습), max_dist 0.1, min_conf 0.3, max_iou 0.7, max_age 30, n_init 3, nn_budget 100 |
  | Hybrid-SORT | `run_oa_flow.py --modes hybrid` (OA-SORT와 같은 실행 경로) |

- **평가:** TrackEval (HOTA, CLEAR, Identity). DetA와 MOTA는 `deta.py`로 같은 작업 폴더를 다시 채점해서 얻습니다.
### 논문 수치와 비교 (DanceTrack val)

| Tracker | 출처 | HOTA | DetA | AssA | MOTA | IDF1 |
| :--- | :--- | :--: | :--: | :--: | :--: | :--: |
| DeepSORT | DanceTrack 논문 표 4 | 45.8 | 70.9 | 29.7 | 87.1 | 46.8 |
| | 우리 | 45.89 | 70.87 | 29.94 | 87.01 | 46.68 |
| ByteTrack | DanceTrack 논문 표 4 | 47.1 | 70.5 | 31.5 | 88.2 | 51.9 |
| | 우리 | 47.26 | 70.68 | 31.73 | 88.30 | 52.03 |
| OC-SORT | DanceTrack 논문 표 4 | 52.1 | 79.8 | 35.3 | 87.3 | 51.6 |
| | 우리 | 51.98 | 77.41 | 35.02 | 87.29 | 51.40 |
| Hybrid-SORT | Hybrid-SORT 논문 표 4 | 59.3 | – | – | 89.5 | 60.6 |
| | 우리 | 59.22 | 79.04 | 44.58 | 89.51 | 60.42 |

- 네 방법 모두 HOTA, AssA, MOTA, IDF1이 논문과 0.3 이내로 같습니다. OC-SORT의 DetA만 2.4 낮지만 연결 성능(AssA)은 같습니다.
- **DeepSORT의 ReID:** Hybrid-SORT 저장소의 DeepSORT는 ReID가 MOTDT GoogLeNet으로 바뀌어 있어 HOTA 40.18이 나왔습니다(Hybrid-SORT 논문 표 7의 40.38과 같은 설정). ByteTrack 저장소와 같은 원래 ReID(`ckpt.t7`)로 바꾸면 위처럼 DanceTrack 논문 수치가 나옵니다. 표에는 이 버전을 씁니다.
- **SportsMOT:** 논문 수치는 test 세트와 SportsMOT로 학습한 검출기 기준이라, val 세트와 DanceTrack 검출기를 쓴 우리 결과와 직접 비교할 수 없습니다.

## 파일

```
baselines/
├── run_baselines.py   # ByteTrack / OC-SORT / DeepSORT(deepsort_bt) 를 검출 캐시로 실행
├── run_hybrid.sh      # Hybrid-SORT 실행 + 평가 (val | sports)
├── run_all.sh         # 세 추적기 전체 실행 + OA-SORT, TRO-SORT 와 함께 평가
├── deta.py            # DetA, MOTA 추가 채점
└── results/
    ├── dancetrack_val/
    └── sportsmot_val/
        ├── table.txt              # HOTA, AssA, IDF1, IDSW, 틀린 ID 구간 통계
        ├── metrics.json
        ├── deta.json              # DetA, MOTA
        ├── paired_vs_oasort.log   # OA-SORT 대비 부트스트랩 CI
        └── hybrid_*.json          # Hybrid-SORT 결과
```

- `results/*/table.txt`의 `online_tuned`가 최종 TRO-SORT입니다. 이 파일의 `DeepSORT`는 MOTDT ReID 버전이고, 표에 쓴 DeepSORT 결과는 `deepsort_bytetrack_*` 파일에 있습니다.
- 추적 결과 원본(.txt, 약 100MB)은 용량 때문에 올리지 않았습니다.

## 실행

`eval_modes.py`와 `paired_test.py`는 `margin_signal/`(여러 프레임 재연결 PR)에 있습니다. 경로는 환경 변수로 바꿀 수 있습니다(스크립트 상단 참고).

```shell
# DeepSORT ReID 가중치 ckpt.t7 을 HybridSORT/pretrained/ 에 둔다
# (deep_sort_pytorch 배포: https://drive.google.com/drive/folders/1xhG0kRH1EX5B9_Iz8gQJb7UNnn_riXi6)
export PY=/path/to/venv/bin/python HYBRIDSORT=/path/to/HybridSORT

bash baselines/run_all.sh smoke      # 시퀀스 1개로 동작 확인
bash baselines/run_all.sh            # ByteTrack, OC-SORT, DeepSORT 전체 + 평가
bash baselines/run_hybrid.sh val     # Hybrid-SORT, DanceTrack val
bash baselines/run_hybrid.sh sports  # Hybrid-SORT, SportsMOT val
```
