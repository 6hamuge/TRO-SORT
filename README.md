# TRO-SORT

![Python](https://img.shields.io/static/v1?label=By&message=Python&color=blue) ![Course](https://img.shields.io/static/v1?label=Computer%20Vision&message=Fall%202026&color=orange)

#### TRO-SORT는 여럿이 겹친 뒤에도 같은 사람에게 같은 ID를 지켜 주는, 궤적만 쓰는 다중 객체 추적기입니다.

> **TRO-SORT: Re-linking Lost Tracks with Box Trajectories Only**
> Computer Vision Course Project, Fall 2026

## Abstract

다중 객체 추적(MOT)은 매 프레임에서 사람을 찾고, 같은 사람에게 같은 번호(ID)를 계속 붙이는 일입니다. 군무나 스포츠처럼 비슷한 옷을 입은 사람들이 자주 겹치는 장면에서는 외형 정보가 거의 도움이 되지 않고, 겹침이 풀린 뒤 ID가 바뀌는 오류가 잦습니다.

DanceTrack에서 오류를 직접 측정해 보니 두 가지가 확인됐습니다.
- **3명 이상이 오래 겹칠 때** 오류율이 2~3배로 뛰었습니다.
- 그 오류의 **69%는 추적기가 사람을 놓친 뒤 다시 찾지 못하고 새 ID를 준 경우**였습니다.

TRO-SORT는 바로 이 순간을 고칩니다.
- 겹친 채 사라진 사람을 잠시 보관했다가(**R-grave**), 다시 나타나면 박스 궤적만으로 예전 ID를 찾아 줍니다.
- 새 ID를 몇 프레임 지켜본 뒤 더 확실하게 다시 잇습니다(**여러 프레임 재연결**).

학습도 외형 특징도 쓰지 않고, 기존 추적기 위에 그대로 덧붙여 실시간으로 동작합니다.

### Highlights

- **같은 검출 조건에서 DeepSORT, ByteTrack, OC-SORT, Hybrid-SORT, OA-SORT보다** DanceTrack과 SportsMOT 모두에서 IDF1과 AssA가 가장 높습니다.
- 베이스라인 OA-SORT 대비 **IDF1 +3.1 (DanceTrack), +3.5 (SportsMOT)**. 제안서 목표(+1.0)의 3배입니다.
- **SportsMOT 45개 시퀀스 중 43개**에서 IDF1이 올랐습니다. 틀린 ID로 추적된 시간은 **최대 17%** 줄었습니다.
- **Training-free, appearance-free, online.** 박스 위치, 속도, 크기만 씁니다.
- **Plug-and-play.** Hybrid-SORT에 붙여도 같은 효과가 납니다(IDF1 +0.84, 떨어진 시퀀스 0개).

### Pipeline

**① R-grave: 겹친 채 사라진 박스를 보관했다가, 다시 나타나면 같은 ID로 잇는다**

<p align="center"><img src="assets/fig_rgrave.png" width="800"/></p>

추적기에서 지워진 트랙 L의 마지막 중심을 $c_L$, 키를 $h_L$, 마지막 관측 5개로 구한 속도를 $v$라고 합니다. 다시 나타난 검출 $(c_{new}, h_{new})$와의 비용은 다음과 같습니다.

$$\hat{p} = c_L + v \cdot \min(\Delta t,\ 10)$$

$$C = \frac{\lVert c_{new} - \hat{p} \rVert}{h_L} + \left| \log \frac{h_{new}}{h_L} \right|$$

- 1등 비용 $C_1 \le 1.0$이고 2등과의 차이 $C_2 - C_1 \ge 0.2$일 때만 예전 ID를 붙입니다.
- **위 장면 (0047, ID 7, 43프레임 뒤):** 거리 항 0.31 + 키 항 0.37 = **C ≈ 0.69 ≤ 1.0** → ID 7 복구

**② 여러 프레임 재연결: 새 ID를 5프레임 지켜본 뒤, 예전 ID로 바꾼다**

<p align="center"><img src="assets/fig_multiframe.png" width="800"/></p>

끊긴 ID의 마지막 중심 $c_{old}$와 속도 $v_{old}$, 새 ID의 첫 중심 $c_{new}$와 처음 5프레임으로 구한 속도 $v_{new}$를 씁니다. 끊긴 궤적은 앞으로, 새 궤적은 뒤로 이어 그려서 둘 다 가까운지 봅니다.

$$d_1 = \lVert c_{old} + v_{old}\,\Delta - c_{new} \rVert, \qquad d_2 = \lVert c_{new} - v_{new}\,\Delta - c_{old} \rVert, \qquad \Delta = \min(\text{gap},\ 10)$$

$$C = \frac{d_1 + d_2}{2\,h_{old}} + \left| \log \frac{h_{new}}{h_{old}} \right|$$

- 최근 90프레임 안에 끊긴 ID가 후보입니다. $C_1 \le 2.0$이고 $C_2 - C_1 \ge 0.5$이면 판정 이후 프레임부터 예전 ID로 내보냅니다.
- **위 장면 (0047, 새 ID 23):** 후보 4개 중 ID 10이 **C₁ = 0.74**, 2등 ID 4는 C₂ = 2.13 → 차이 1.39 ≥ 0.5 → ID 10으로 교체

### Example (DanceTrack val 0047)

OA-SORT는 겹침이 풀린 뒤 새 ID(23)를 주고, TRO-SORT는 원래 ID(10)를 지킵니다. 가운데 칸의 점선은 가려진 사람의 정답 위치입니다.

<p align="center"><img src="assets/example_dancetrack0047.jpg" width="900"/></p>

## Tracking performance

모든 방법에 **같은 YOLOX 검출 결과**를 넣었으므로, 차이는 연결 방법에서만 나옵니다. 설정은 DanceTrack train에서만 골랐고, val과 SportsMOT에서는 한 번만 평가했습니다.

### Results on DanceTrack val set (25 sequences)

| Tracker | Appearance | HOTA | AssA | IDF1 | IDSW |
| :--- | :--: | :--: | :--: | :--: | :--: |
| DeepSORT | ✓ | 45.89 | 29.94 | 46.68 | 2922 |
| ByteTrack | | 47.26 | 31.73 | 52.03 | 1933 |
| OC-SORT | | 51.98 | 35.02 | 51.40 | 1922 |
| Hybrid-SORT | | 59.22 | 44.58 | 60.42 | 1705 |
| OA-SORT (reproduced, baseline) | | 60.24 | 46.08 | 61.18 | 1672 |
| **TRO-SORT (ours)** | | **60.91** | **47.43** | **64.32** | 1784 |

### Results on SportsMOT val set (45 sequences)

| Tracker | Appearance | HOTA | AssA | IDF1 | IDSW |
| :--- | :--: | :--: | :--: | :--: | :--: |
| DeepSORT | ✓ | 63.84 | 52.97 | 71.51 | 1145 |
| ByteTrack | | 65.96 | 56.04 | 75.29 | 970 |
| OC-SORT | | 72.96 | 61.30 | 73.78 | 1202 |
| Hybrid-SORT | | 76.12 | 66.08 | 77.60 | 852 |
| OA-SORT (reproduced, baseline) | | 76.51 | 66.71 | 78.02 | 828 |
| **TRO-SORT (ours)** | | **78.45** | **70.21** | **81.52** | 1076 |

### Improvement over OA-SORT

| | DanceTrack val | SportsMOT val |
| :--- | :--: | :--: |
| IDF1 (95% CI, sequence bootstrap) | **+3.19** [+1.91, +4.61] | **+3.61** [+2.74, +4.50] |
| HOTA (95% CI) | +0.94 [+0.27, +1.61] | **+2.05** [+1.50, +2.65] |
| Sequences with higher IDF1 | 20 / 25 | **43 / 45** |
| Frames tracked with a wrong ID | −8.3% | **−17.0%** |
| Wrong-ID runs longer than 50 frames | 426 → 384 | 395 → 321 |

**Notes**
- **IDSW가 늘어난 이유:** online 방식은 판정 전 몇 프레임을 새 ID로 내보냅니다. 그래서 원래 ID로 돌아오는 순간이 교체 1회로 더 세어집니다. 틀린 ID로 지낸 시간은 오히려 줄었습니다.
- **Delayed 방식:** 9프레임 지연을 허용하는 Delayed 방식(`--online 0 --K 10 --W 30 --max_cost 1.0`)은 IDSW도 줄입니다. IDF1은 DanceTrack 63.94로 표의 online 설정보다 조금 낮습니다.
  - DanceTrack: 1672 → 1599
  - SportsMOT: 828 → 698
- **OA-SORT 논문 수치:** DanceTrack val HOTA는 61.5입니다. 논문은 다른 검출을 써서 위 표와 직접 비교할 수는 없습니다.

## Method

**TRO-SORT = OA-SORT + R-grave + 여러 프레임 재연결 (online)**

### R-grave (inside the tracker)
1. 추적기가 지운 트랙 중 **다른 사람과 겹친 채(IoU ≥ 0.1) 사라진 트랙**만 최대 60프레임 동안 보관합니다.
2. 새 트랙을 만들기 직전에, 남은 고신뢰 검출을 보관 트랙의 예상 위치와 비교합니다. 예상 위치는 마지막 속도로 이어 그린 위치입니다.
   - 비용 식은 위 [Pipeline](#pipeline) ①을 보세요.
3. 1등 비용 ≤ 1.0이고 2등보다 0.2 이상 낮을 때만 예전 ID를 붙입니다. 칼만 상태는 새로 시작합니다.

### Multi-frame relink (on the tracker output)
1. 새 ID가 생기면 **K = 5**프레임 동안 궤적을 모읍니다.
2. 최근 **W = 90**프레임 안에 끊긴 ID만 후보로 봅니다.
3. **양방향 비용**으로 판정합니다. 끊긴 궤적은 앞으로, 새 궤적은 뒤로 이어 그려서 둘 다 가까운지 봅니다.
4. 1등 비용 ≤ 2.0이고 2등보다 0.5 이상 낮으면, 판정 이후 프레임부터 예전 ID로 내보냅니다. 미래 프레임은 쓰지 않습니다.

## Installation

Linux 또는 WSL2와 NVIDIA GPU가 필요합니다. 실험 환경은 WSL2 Ubuntu 24.04, Python 3.11, PyTorch 2.6 (CUDA 12.4), RTX 3060 12GB입니다. 검출기와 추적기는 [Hybrid-SORT](https://github.com/ymzis69/HybridSORT) 저장소(커밋 `396f8d3`)를 그대로 가져다 씁니다.

```shell
git clone https://github.com/6hamuge/TRO-SORT.git
cd TRO-SORT
bash occflow/scripts/setup_wsl.sh
```

`setup_wsl.sh`는 아래를 모두 `~/occ`(바꾸려면 `OCC_ROOT=...`)에 준비합니다. 단계 하나만 다시 하려면 `STEP=<단계> bash occflow/scripts/setup_wsl.sh`를 씁니다.

| 단계 | 하는 일 |
| :--- | :--- |
| `apt` | git, curl, unzip, 빌드 도구, [uv](https://github.com/astral-sh/uv) 설치 (root가 아니면 sudo 사용) |
| `repo` | Hybrid-SORT를 받아 실험에 쓴 커밋으로 고정 |
| `venv` | Python 3.11 가상환경과 패키지 (`numpy==1.23.5` 등 실험과 같은 버전) |
| `code` | `src/oa_sort/`의 OA-SORT 재현 코드를 복사 |
| `data` | DanceTrack val (약 4.2GB) |
| `weights` | Hybrid-SORT Model Zoo의 DanceTrack용 YOLOX-X (`bytetrack_dance_model.pth.tar`, sha256 `b8d1afba…3321`) |
| `trackeval` | 평가용 TrackEval 가상환경 |

가중치 자동 다운로드(Google Drive)가 막히면 [Hybrid-SORT](https://github.com/ymzis69/HybridSORT) README의 Model Zoo에서 직접 받아 `~/occ/HybridSORT/pretrained/`에 두세요.

## Data preparation

`setup_wsl.sh`가 DanceTrack val을 아래처럼 둡니다. 이미 받은 데이터가 있으면 같은 구조로 두거나 링크하면 됩니다.

```
~/occ/data
├── val/dancetrack0004/{img1, gt, seqinfo.ini} ...
└── val_seqmap.txt
```

## Tracking and evaluation

```shell
bash scripts/run_dancetrack.sh
```

DanceTrack val 25개 시퀀스에서 세 방법을 같은 검출로 돌리고 평가합니다.

1. YOLOX로 검출하고, OA-SORT와 OA-SORT + R-grave를 돌립니다. 검출은 `results_tro/det_cache`에 저장돼 다시 돌릴 때는 검출을 건너뜁니다.
2. R-grave 출력에 여러 프레임 재연결(online, K=5, W=90, max_cost=2.0)을 붙입니다. 이것이 TRO-SORT입니다.
3. TrackEval로 HOTA, AssA, IDF1, IDSW를 계산합니다.

결과는 `~/occ/results_tro/`에 생깁니다.

```
results_tro
├── runs/oa_sort/<seq>.txt            # OA-SORT (MOT 형식)
├── runs/oa_relink_grave/<seq>.txt    # + R-grave
├── runs/tro_sort/<seq>.txt           # TRO-SORT
└── eval.txt, eval/metrics.json       # 평가
```

`eval.txt`가 위 표와 같아야 합니다.

```
tracker          HOTA   AssA   IDF1  IDSW   wrongF   runM    p90  >=50
OA-SORT         60.24  46.08  61.18  1672    77236   25.3     72   426
R-grave         60.59  46.63  62.09  1662    75297   25.0     70   413
TRO-SORT        60.91  47.43  64.32  1784    70834   23.7     66   384
```

- 일부 시퀀스만: `SEQS="dancetrack0004 dancetrack0047" bash scripts/run_dancetrack.sh`
- 재연결만 따로: `python margin_signal/relink_stream.py --res <R-grave 출력 폴더> --seqmap <seqmap.txt> --out <OUT>`. 기본값이 최종 설정입니다. 검출이나 GPU 없이 CPU로 돕니다.
- 비교용 결과 파일: `results/dancetrack_val/tro_sort/`에 TRO-SORT의 시퀀스별 출력(`data/`)과 평가 결과(`eval.txt`, `metrics.json`)가 있습니다.
- 소요 시간 (RTX 3060 12GB): 설치 약 15분(데이터 다운로드 포함), `run_dancetrack.sh` 약 1시간 10분(시퀀스당 약 3분, 대부분 YOLOX 검출). 중간에 멈추면 같은 명령을 다시 실행하세요. 끝난 시퀀스는 건너뜁니다.

## Repository structure

```
├── scripts/run_dancetrack.sh       # 검출 → OA-SORT, R-grave → 재연결 → 평가 (위 Tracking)
├── src/oa_sort/                    # OA-SORT 재현 코드 (Hybrid-SORT 위에 OAO, BAM을 붙임)
├── occflow/
│   ├── scripts/setup_wsl.sh        # 환경 준비 (위 Installation)
│   ├── occflow/integration/oa_flow.py      # R-grave 구현
│   ├── occflow/integration/run_oa_flow.py  # 시퀀스 1개 실행 (검출 캐시 + 여러 모드)
│   ├── tools/, docs/               # 실패 원인 분석, 오라클 실험, 보고서
├── margin_signal/
│   ├── relink_stream.py            # 여러 프레임 재연결
│   ├── eval_modes.py               # TrackEval + 틀린 ID 프레임 수
│   └── scripts/                    # 서버 실험 기록 (경로 고정, 기록용)
├── baselines/                      # 기존 추적기 비교 (DeepSORT, ByteTrack, OC-SORT, Hybrid-SORT)
├── notebooks/                      # OA-SORT 재현 노트북 (Colab)
└── results/                        # 비교용 결과 파일
```

## Team

| 이름 | 역할 |
| :--- | :--- |
| **성유진** ([@yujinsung03](https://github.com/yujinsung03)) | OA-SORT BAM 검증, 여러 프레임 재연결 online 옵션 구현, 발표 (동기, OA-SORT, 향후 과제) |
| **정채영** ([@6hamuge](https://github.com/6hamuge)) | OA-SORT 재현, 한계 분석, 여러 프레임 재연결(Delayed) 설계, ID 교환 분석, SportsMOT 실험 |
| **이연우** ([@kieraywlee](https://github.com/kieraywlee)) | 실패 원인 분석, R-grave 설계와 구현, 재연결 설정 튜닝, 기존 추적기 비교 |

## Acknowledgement

이 프로젝트는 [Hybrid-SORT](https://github.com/ymzis69/HybridSORT), [OC-SORT](https://github.com/noahcao/OC_SORT), [ByteTrack](https://github.com/ifzhang/ByteTrack), [TrackEval](https://github.com/JonathonLuiten/TrackEval)의 코드를 바탕으로 합니다. 좋은 코드를 공개해 준 저자들께 감사드립니다.

## References

- OA-SORT · (authors TBD), CVPR 2026
- Hybrid-SORT · Yang et al., AAAI 2024
- OC-SORT · Cao et al., CVPR 2023
- ByteTrack · Zhang et al., ECCV 2022
- DeepSORT · Wojke et al., ICIP 2017
- MotionTrack · Qin et al., CVPR 2023
- DanceTrack · Sun et al., CVPR 2022
- SportsMOT · Cui et al., ICCV 2023
