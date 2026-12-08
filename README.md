# 눈 뜸·감음 이진분류 기반 눈 휴식 프로그램

웹캠 영상에서 **눈 뜸(open) / 눈 감음(closed)** 을 실시간으로 이진분류하고,
사용자가 **눈을 2초 이상 감았다 뜨는 동작을 5회** 했는지 확인하는 로컬 프로그램입니다.
서버 없이 노트북에서 동작하며(Windows·macOS·Linux), 웹캠 대신 영상 파일도 입력할 수 있습니다.

2026 컴퓨터비전응용 팀 프로젝트 · 14조 조은빛, 이장희

---

## 1. 목표와 필요성

- 화면을 오래 보면 깜빡임이 줄거나 불완전해지기 쉽고, 이는 눈 피로·안구건조와 관련됩니다.
- “20분마다 눈을 쉬세요” 같은 조언은 있지만, **실제로 눈을 감고 쉬었는지 확인해 주는 도구**는 드뭅니다.
- 이 프로그램은 카메라로 눈 상태를 분류해 **눈 감고 쉬기 5회**를 확인합니다.

| 핵심 기능 | 설명 |
|---|---|
| 실시간 눈 상태 | 양쪽 눈을 따로 분류해 뜸 / 감음 / 한쪽 눈 감김 / 얼굴 없음 표시 |
| 2초 감았다 뜨기 5회 | 2초 이상 감았다 뜨면 1회, 2초 미만은 일반 깜빡임으로 보고 세지 않음 |
| 영상 파일 입력 | 처음 보는 영상(즉석 촬영)으로 같은 판정 실행, 동작 기록 CSV 저장 |
| 데이터 수집 모드 | 키 하나로 눈 이미지를 라벨별로 저장 (누른 키가 곧 라벨) |

## 2. 소프트웨어 구성

```mermaid
flowchart LR
    A[웹캠 프레임<br>또는 영상 파일] --> B[눈 영역 검출<br>MediaPipe Face Landmarker<br>eye_crop.py]
    B --> C[CNN 분류<br>눈마다 감음 확률]
    C --> D[눈별 이동평균<br>임계값 0.6 / 0.4]
    D --> E[판정 규칙<br>session.py]
    E --> F[화면 표시<br>상태 · 감은 시간 · Count n/5]
    B -. 수집 모드 .-> G[data/raw<br>open · closed]
    G --> H[split_data.py<br>세션 단위 분할]
    H --> I[train.py<br>3개 모델 비교]
    I -. checkpoints/*.pt .-> C
```

**데이터 수집과 실시간 인식이 같은 눈 자르기 코드(`eye_crop.py`)를 씁니다.** 그래서 학습 이미지와 실제 입력이 같은 방식으로 만들어집니다.

| 파일 | 역할 |
|---|---|
| `eye_crop.py` | MediaPipe Face Landmarker(`models/face_landmarker_v1.task`)로 양쪽 눈을 정사각형으로 잘라냄. 고개를 기울여도 두 눈을 잇는 선이 수평이 되도록 돌려서 자름(기울기 보정) |
| `camera.py` | `collect`: 웹캠 데이터 수집 / `infer`: 실시간 인식 (웹캠·영상 파일) |
| `extract_video.py` | 스마트폰 등으로 찍은 영상에서 눈 이미지를 뽑아 `data/raw`에 저장 |
| `split_data.py` | 촬영 세션 단위로 train / val / test 분할 |
| `train.py` | 기본 CNN · ResNet-18 · VGG-19-BN 학습, 테스트, 조건별 평가, CPU 속도 측정 |
| `app.py`, `detector.py` | Gradio 데모 화면(웹캠·영상 파일, 소리 알림)과 프레임 판정 엔진. 너무 멀거나(눈 가로 18px 미만) 고개 각도가 크면(위아래 20°, 좌우 25°, 기울기 35° 초과) 판정을 멈추고 안내함(안전장치, 기준은 `detector.py` 맨 위) |
| `evaluate.py` | 학습 없이 저장된 모델로 테스트 데이터 채점 (다른 사람 데이터 평가용) |
| `session.py` | “2초 이상 감았다 뜨기” 횟수 판정 규칙 |
| `tests/test_session.py` | 판정 규칙 테스트 18개 |

## 3. 빠른 시작: 데모 화면만 실행하기

학습된 모델(`models/eye_resnet18.pt`, 43MB)이 저장소에 들어 있어서, 받기만 하면 바로 데모를 실행할 수 있습니다. 두 사람(p1·p2) 영상으로 학습한 모델이며, 학습 조건과 결과는 `models/eye_resnet18.json`에 있습니다.

**맥북 (macOS, 터미널)**

```bash
git clone https://github.com/janghee1112/eyesss.git
cd eyesss
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 app.py
```

**Windows (PowerShell)**

```powershell
git clone https://github.com/janghee1112/eyesss.git
cd eyesss
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

- 브라우저가 자동으로 열립니다(안 열리면 `http://127.0.0.1:7860`). **Chrome** 권장입니다.
- 처음 한 번은 브라우저가 카메라 권한을 묻습니다. 맥은 **시스템 설정 → 개인정보 보호 및 보안 → 카메라**에서 브라우저(Chrome)가 켜져 있어야 합니다.
- 카메라를 켠 뒤 카메라 아래 **‘녹음’ 버튼**을 누르면 판정이 시작됩니다(소리 녹음·영상 저장 없음). 소리를 켜 두세요.
- 이미 저장소를 받아 둔 경우에는 `git pull`로 최신 코드와 모델을 받은 뒤 실행합니다.

## 4. 설치 (학습까지 하려면)

Python 3.10 이상과 웹캠이 필요합니다(Windows 11 + Python 3.14 + MediaPipe 1.3에서 확인).
OneDrive 폴더 안에 가상환경을 만들면 수 GB가 동기화되므로, 가상환경·데이터·체크포인트는 OneDrive 밖에 두는 것을 권장합니다.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

VGG-19-BN 학습은 CPU에서 매우 느리므로 GPU(또는 Google Colab)를 권장합니다. 추론은 노트북 CPU에서 합니다.

## 5. 사용법

### 5.1 데이터 수집 (웹캠)

```bash
python camera.py collect --tag p1_glasses_none_bright
```

`o` 눈 뜸 녹화 → 눈을 뜬 채 약 10초 → `s` 멈춤, `c` 눈 감음 녹화 → 감은 채 약 10초 → `s`, `q` 종료.
3프레임마다 양쪽 눈 이미지가 `data/raw/open`, `data/raw/closed` 에 저장됩니다.

### 5.2 데이터 수집 (미리 찍은 영상)

**방법 1. 영상 하나에 라벨 하나**: 파일 이름 끝에 `_open` 또는 `_closed`를 붙입니다.

```bash
# videos/p2_noglasses_none_bright_open.mp4, videos/p2_noglasses_none_bright_closed.mp4 …
python extract_video.py videos/
```

**방법 2. 한 영상에 "눈 뜸 약 10초 → 눈 감음 약 10초"**: 목록 파일(manifest)에 영상별 조건을 적습니다.

```bash
python extract_video.py --manifest manifests/raw_1207.csv --video-dir videos/raw_1207
```

```csv
file,tag,layout,switch_s
화면 기록 2026. 12. 1. 오후 9.37 #2.mov,p1_noglasses_none_bright,open_then_closed,
```

- 뜸 → 감음 전환 시점은 MediaPipe 눈 감음 계수로 자동으로 찾습니다(영상 길이의 25~75% 구간). 틀리면 `switch_s`에 초를 직접 적습니다.
- 전환 앞뒤 0.7초, 영상 마지막 2초(녹화를 끄기 전에 눈을 뜨는 경우), 뜸 구간의 깜빡임은 `ambiguous`로 빼고 학습에 쓰지 않습니다.
- 감음 구간은 감음 계수로 거르지 않습니다. 안경 반사·어둠처럼 어려운 감음 이미지를 일부러 남기기 위해서입니다.
- 결과 요약은 `data/extract_report.csv`에 남고, 뽑힌 이미지는 사람이 검수합니다.

### 5.3 분할과 학습

```bash
python split_data.py                     # 세션(영상) 단위 70/15/15
python split_data.py --test-person p2    # p2 를 '처음 보는 사람' 테스트로
python split_data.py --test-tags p1_glasses_none_bright --val-tags p1_noglasses_hat_bright
                                         # 지정한 조건의 영상을 테스트·검증으로 ('처음 보는 조건')

python train.py                          # 3개 모델 × 시드 3개, 전체 미세조정
python train.py --freeze                 # 전이학습 모델은 본체 고정, 마지막 층만 학습
python train.py --threads 6              # CPU 코어 수 제한 (노트북 발열 줄이기)
```

결과는 `checkpoints/results.csv`(정확도, F1, CPU 추론 시간)와 `checkpoints/by_condition.csv`(안경·모자후드·조명별 점수)에 쌓입니다.

### 5.4 데모 화면 (Gradio, 권장)

```bash
python app.py                                      # 저장소의 models/eye_resnet18.pt 사용
python app.py --ckpt checkpoints/resnet18_s0.pt    # 직접 학습한 모델로 실행
```

브라우저가 열리면(내 PC 전용 주소 `127.0.0.1`, 외부 공유 링크 없음)

- **실시간 웹캠**: 카메라를 켜고 카메라 아래 ‘녹음’ 버튼을 누르면 판정을 시작합니다(소리 녹음·영상 저장 없음).
  왼쪽은 카메라, 가운데는 눈 인식(초록 = 뜸, 빨강 = 감음, 횟수 `n/5`와 2초 막대), 오른쪽은 한글 상태판입니다.
- **소리 알림**: 눈을 감으면 화면을 볼 수 없으므로 두 눈을 2초 감으면 **띵**, 성공하면 **띵동**, 5회면 멜로디,
  얼굴이 화면 밖으로 나가 취소되면 **뚜—** 소리가 납니다.
- **영상 파일 (데모)**: 처음 보는 영상을 올리면 성공 횟수, 동작 기록 표, 시간별 감음 확률 그래프를 보여 줍니다.

### 5.5 실시간 인식 (OpenCV 창)

```bash
python camera.py infer --model resnet18 --ckpt checkpoints/resnet18_s0.pt
python camera.py infer --src demo.mp4 --log events.csv    # 영상 파일 + 동작 기록
python camera.py infer --infer-every 2                    # 느린 컴퓨터: 2프레임마다 판정
```

화면에 상태(OPEN / CLOSED / ONE EYE / NO FACE), 눈별 감음 확률, 감은 시간, `Count n/5`, 처리 속도(fps, 단계별 ms)가 표시됩니다. `r` 횟수 초기화, `q` 종료.

## 6. 데이터

| 항목 | 내용 |
|---|---|
| 클래스 | open(눈동자가 절반 이상 보임) / closed(절반 미만). 애매한 이미지는 `data/raw/ambiguous`로 옮겨 제외 |
| 수집 | 조건마다 뜸 10초 + 감음 10초 영상. 노트북 웹캠 약 2/3, 스마트폰 약 1/3 |
| 조건 | 안경(착용/미착용) × 모자·후드(없음/모자/후드) × 조명(밝음/어두움/모니터 빛) |
| 파일 이름 | `사람_안경_모자후드_조명_세션_라벨_번호_눈.jpg` (예: `p1_glasses_hood_dark_1130143005_closed_00012_0.jpg`) |
| 분할 | **촬영 세션 단위**. 연속 프레임은 거의 같은 이미지라 무작위로 섞으면 테스트 성능이 부풀려짐 |
| 공개 데이터 | 참가자 촬영 데이터는 개인정보 보호를 위해 저장소에 포함하지 않음 (조건 목록 `manifests/`만 포함) |

**1차 수집 (2026-12-01, 12-03)**: 참가자 1명, 영상 18개(안경 2 × 모자·후드 3 × 조명 3, 영상마다 뜸 → 감음, 1080×720·30fps·21~26초).
눈 이미지 open 3,700장 · closed 3,176장 (애매한 1,260장 제외). 분할은 조명마다 한 영상씩 검증·테스트로 골라
학습 12개 영상(4,560장) / 검증 3개(1,162장) / 테스트 3개(1,154장)로 나눠 **처음 보는 촬영 조건**에서 평가합니다.

## 7. 모델과 학습

| 모델 | 학습 방식 | 비고 |
|---|---|---|
| 기본 CNN (Conv-BN-ReLU-Pool × 4) | 처음부터 학습, 학습률 1e-3 | 전이학습 효과를 보기 위한 기준 |
| ResNet-18 | ImageNet 사전학습, 전체 미세조정 1e-4 또는 본체 고정 3e-3 | 약 1,100만 파라미터, 실시간 후보 |
| VGG-19-BN | ImageNet 사전학습, 전체 미세조정 1e-4 또는 본체 고정 3e-3 | 약 1.4억 파라미터, 속도 확인 필요 |

공통 설정: 입력 112×112, AdamW, 코사인 학습률, 배치 32, 최대 30에폭, 검증 F1 기준 조기 종료(5에폭), 클래스 가중 손실,
증강(밝기·대비 ±40%, ±10° 회전, 좌우 반전), 시드 0·1·2 반복 후 평균 ± 표준편차.

## 8. 판정 규칙

1. 양쪽 눈을 **따로** 분류하고, 눈마다 이동평균한 감음 확률이 0.6을 넘으면 감음, 0.4 아래면 뜸으로 봅니다.
2. 두 눈 모두 감음이면 `closed`, 한쪽만이면 `mixed`(한쪽 눈 감김), 얼굴이 없으면 `unknown`.
3. 눈을 뜬 상태를 먼저 본 뒤에만 시작하고, 양눈 감음이 **연속 두 번** 관측되면 첫 관측 시각부터 잽니다.
4. 한쪽 눈이라도 뜨면 감은 시간이 끝납니다. 짧은 구간 두 개를 더하지 않습니다.
   단, 감는 도중 **0.3초 미만**의 '뜸·한쪽 뜸·얼굴 없음'은 오판(안경 반사, 어둠)으로 보고 무시합니다.
5. 양쪽 눈을 모두 뜬 것이 확인되면 2초 이상이었을 때 1회 성공, 5회면 완료.
   2초를 채운 뒤 한쪽 눈만 떴다면 나머지 눈까지 떠야 1회로 셉니다.
6. 얼굴이 0.3초 넘게 화면 밖에 있거나 관측이 끊기면(영상 0.5초, 웹캠 1초) 진행 중인 시도를 취소하고 다시 해야 합니다.
7. 시간은 프레임 수가 아니라 실제 시각(영상 파일은 영상 속 촬영 시각)으로 잽니다. 그래서 컴퓨터 속도와 무관합니다.

```bash
python -m unittest discover -s tests     # 판정 규칙 테스트
```

## 9. 실험 설계

| 실험 | 비교 | 질문 |
|---|---|---|
| A. 환경 변화 | 착용물 없는 데이터로만 학습 → 착용/미착용 테스트 | 안경·모자·후드가 성능을 얼마나 떨어뜨리나? |
| B. 데이터 다양화 | A 모델 vs 착용 데이터를 섞어 학습한 모델 | 다양한 데이터로 해결되나? |
| C. 모델 비교 | 기본 CNN · ResNet-18 · VGG-19-BN (+ 본체 고정 / 전체 미세조정) | 전이학습과 모델 깊이의 효과는? |
| D. 속도 | 모델별 CPU 추론 시간과 fps | 실시간을 만족하는 가장 정확한 모델은? |
| E. 처음 보는 사람 | `--test-person` 으로 한 사람을 테스트 전용 | 새 사용자에게도 통하나? |

평가 지표: 눈 이미지 기준 정확도·F1(감음을 양성), 혼동 행렬, 조건별 점수 / 동작 기준 실제 횟수 대비 맞힌·놓친·잘못 센 횟수(`--log`).

## 10. 1차 실험 결과 (참가자 1명, 처음 보는 촬영 조건)

같은 사람이면 기본 CNN(100%)과 ResNet-18(99.9%) 모두 거의 완벽했고, 본체를 고정한 VGG-19-BN은 92.1%로 가장 낮고 느렸습니다.
'처음 보는 사람' 평가는 두 번째 참가자 데이터로 진행합니다. [자세한 결과](results/2026-12-07_first_run/README.md)

| 모델 | 정확도 | F1(감음) | CPU 추론(눈 2장) |
|---|---:|---:|---:|
| 기본 CNN | 100.0% | 1.000 | 7.0 ms |
| ResNet-18 | 99.9% | 0.999 | 19.2 ms |
| VGG-19-BN (본체 고정) | 92.1% | 0.909 | 114.3 ms |

## 11. 예비 실험 (이전 macOS 프로토타입)

팀원이 먼저 만든 macOS 프로토타입에서 세 참가자 교차 평가를 했습니다. 파이프라인이 달라 본 실험 수치는 아니지만, 아래 설계 결정의 근거가 되었습니다. [자세한 결과](results/pilot_mac_prototype/README.md)

| 모델 · 입력 | 눈 상태 정확도 | 실제 2초 동작 맞힘 |
|---|---:|---:|
| 기본 CNN · 한 눈씩 | 75.7% | 3/7회 |
| ResNet-18 · 두 눈 한 장 | 76.2% | 2/7회 |
| **ResNet-18 · 한 눈씩** | **91.9%** | **6/7회** |

- 한 눈씩 판정 → 현재 코드도 눈마다 따로 분류
- 사전학습 모델이 소량 데이터에서 유리 → 전이학습 + 본체 고정 옵션
- 안경 조건이 가장 어려움(정면 99.0%, 안경 86.7%) → 안경·모자·후드 조건 실험
- 판정 규칙(연속 확인, 윙크 무시, 끊김 취소)과 테스트를 이 프로토타입에서 옮겨 왔습니다.

## 12. 한계

- 참여자가 팀원 몇 명뿐이라 처음 보는 사람에게는 성능이 떨어질 수 있습니다.
- 눈 피로를 진단하는 도구가 아니라 휴식 습관을 돕는 보조 도구입니다.
- 웹캠 영상은 저장하지 않고 로컬에서만 처리합니다(수집 모드에서 저장하는 것은 잘라낸 눈 이미지뿐).

## 참고문헌

1. T. Soukupová, J. Čech. [Real-Time Eye Blink Detection using Facial Landmarks](https://vision.fe.uni-lj.si/cvww2016/proceedings/papers/05.pdf). CVWW, 2016.
2. K. He et al. [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385). CVPR, 2016.
3. K. Simonyan, A. Zisserman. [Very Deep Convolutional Networks for Large-Scale Image Recognition](https://arxiv.org/abs/1409.1556). ICLR, 2015.
4. S. Ioffe, C. Szegedy. [Batch Normalization](https://proceedings.mlr.press/v37/ioffe15.html). ICML, 2015.
5. [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker). Google.
