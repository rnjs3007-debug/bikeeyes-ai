# BikeEyes AI — 자전거도로 위험요소 인식 (Detection + Segmentation)

자전거에 거치한 스마트폰이 약 1초 간격으로 찍어 3초마다 묶어 보내는 노면 사진에서 **포트홀·맨홀·물웅덩이·볼라드**를 찾고 **균열의 형상**까지 분할하는 AI 파트 저장소입니다.
2026 한이음 드림업 프로젝트 **BikeEyes**(팀 누리길)에서 기획과 AI를 맡아 데이터 구축부터 모델 선정, 학습, 서버 추론 구조까지 진행했습니다.
앱·서버·DB를 포함한 전체 서비스 코드는 팀 저장소 [maru0270/26_HC088](https://github.com/maru0270/26_HC088)에 있습니다.

- 기간: 2026.03 ~ 2026.10
- 역할: 기획 · AI 담당 (데이터 파이프라인, 라벨 검수 도구, 모델 비교·학습·평가, 서버 추론 구조 설계)
- 결과: 2026 한이음 드림업 공모전 금상(과학기술정보통신부장관상), 한국정보처리학회 ACK 2026 추계학술발표대회 논문 제1저자

| 위험요소 4종 Detection (실주행) | 선형 균열 Segmentation (실주행) |
|---|---|
| ![Detection 결과](images/4class_detection.png) | ![선형 균열 분할](images/seg_linear_result.jpg) |

## 한눈에 보기

| | 내용 |
|---|---|
| 최종 구조 | 같은 원본 이미지를 **YOLOv8m Detection(4종) → YOLOv8m-seg(균열 2종)** 순서로 서버에서 직렬 추론 |
| Detection | manhole · pothole · flood_area · bollard — **mAP@0.5 0.991**, mAP@0.5:0.95 0.835 |
| Segmentation | linear · alligator 균열 — 실촬영 원본 199장 독립 평가 **Mask mAP@0.5 0.593**, mAP@0.5:0.95 0.414 |
| 모델 비교 | YOLOv8m · YOLO11m · FCOS · RetinaNet · Faster R-CNN (+ DeepLabV3+, BiSeNetV2) |
| 데이터 | 5클래스 약 10만 장 구축 → 오염 진단 후 4클래스 재구성, 균열은 공공데이터 15,973장 → 관점·품질 정제 |


## 문제를 어떻게 풀었나

### 1. 모델 비교 — 같은 데이터, 같은 영상으로 ([docs/04](docs/04_model_comparison.md))

| 모델 | P | R | F1 | mAP@0.5 | mAP@0.5:0.95 | FPS |
|---|---|---|---|---|---|---|
| **YOLOv8m** | 0.950 | 0.933 | 0.941 | **0.963** | **0.763** | **83.3** |
| YOLO11m | 0.935 | 0.908 | 0.921 | 0.945 | 0.738 | 73.5 |
| FCOS | 0.946 | 0.931 | 0.939 | 0.956 | 0.741 | 13.34 |
| RetinaNet | 0.537 | 0.832 | 0.652 | 0.793 | 0.466 | 13.56 |
| Faster R-CNN | 0.607 | 0.939 | 0.737 | 0.912 | 0.642 | 12.66 |

5클래스 동일 데이터셋, FPS는 동일 실주행 영상(3,269프레임)·RTX 3060 12GB 기준. 정확도와 속도가 모두 가장 높은 YOLOv8m을 선정했습니다.
**모든 모델에서 crack이 최하위**(AP@0.5 0.339~0.871)였고, 이것이 이후 균열을 분리하는 근거가 됐습니다.

### 2. 라벨 오염 — 점수가 무너진 원인을 데이터에서 찾기 ([docs/02](docs/02_label_contamination.md))

- crack 원천 데이터를 교체했더니 **pothole AP@0.5가 0.991 → 0.0236**으로 붕괴
- 혼동행렬에서 **background → pothole 오탐 188,991건** 확인 → crack 원천에 섞여 들어온 **오염 pothole 박스 1,724개** 특정
- "라벨만 지우고 이미지는 유지"는 보이는 객체를 배경으로 학습시켜 전 클래스를 무너뜨림 → **이미지째(19,964장) 제외**하고 4클래스로 재구성
- 결과: 4클래스 **mAP@0.5 0.991**

![오염 전후 PR 곡선](images/label_contamination_before_after.png)

<sub>왼쪽은 오염 라벨이 섞인 5클래스 학습, 오른쪽은 오염 이미지를 뺀 4클래스 최종 학습입니다. 클래스 구성과 데이터가 함께 바뀌어 통제 비교는 아닙니다. 발표 슬라이드에서 그래프만 잘라 썼고, 그래프 위에 겹쳐 있던 다른 실험의 수치표는 지웠습니다.</sub>

<details><summary>오염을 찾은 혼동행렬 보기 (background → pothole 188,991건)</summary>

![오염 학습 혼동행렬](images/detection_confusion_matrix.png)

</details>

### 3. 균열은 박스가 아니라 형상 — Detection에서 Segmentation으로 ([docs/03](docs/03_crack_segmentation.md))

- 클래스를 linear / alligator 2종으로 재정의
- 공공데이터 15,973장 중 드론·자동차 블랙박스 시점을 빼고 자전거와 비슷한 **오토바이·도보 시점 5,123장(32%)만 사용**
- 같은 원본의 증강 형제가 train/test에 흩어지지 않도록 **원본 그룹 단위 분할**
- **SAM2**로 bbox → 폴리곤 변환, 의심 라벨 자동 분류 지표를 3번 고쳐 확정(원본 bbox 대비 채움 비율)
- **직접 만든 tkinter 검수 GUI**로 의심 3,123건 + 표본 1,147건 검수, 실촬영 미분류 920건 재검수로 351장 복원

![균열 검수 GUI](images/crack_review_gui.jpg)

<sub>[`segmentation/review_gui.py`](segmentation/review_gui.py) — SAM2 폴리곤(빨강)과 원본 bbox(파랑), 채움 비율을 보면서 선형·거북등·제외를 일괄 태그합니다. 썸네일은 학습에 사용한 공공데이터입니다(원본 파일은 저장소에 없음).</sub>
- 공공데이터로 Base 학습 → 실촬영으로 Fine-tuning → 학습에 쓰지 않은 실촬영 원본 199장으로 평가

| | P | R | F1 | Mask AP@0.5 | Mask AP@0.5:0.95 |
|---|---|---|---|---|---|
| 전체 | 0.651 | 0.567 | 0.600 | **0.593** | 0.414 |
| linear | 0.695 | 0.589 | 0.632 | 0.637 | 0.452 |
| alligator | 0.621 | 0.553 | 0.581 | 0.549 | 0.375 |

<img src="images/seg_gt_pred_iou.jpg" width="420" alt="정답과 예측 마스크 비교">

<sub>[`segmentation/visualize_yolo_predictions.py`](segmentation/visualize_yolo_predictions.py) — 평가 이미지의 정답(초록)·예측(빨강)·겹침(노랑)을 겹쳐 IoU를 확인한 예시입니다. 가는 균열은 경계가 조금만 어긋나도 IoU가 크게 떨어집니다.</sub>

## 서버 추론 구조

<details><summary>전체 서비스 구조 보기 (앱·서버·DB·대시보드는 팀원 구현, 이 저장소는 AI 파트)</summary>

![서비스 흐름](images/service_flow.png)

</details>

![알고리즘](images/algorithm.png)

- 앱은 촬영·센서 수집·전송만, AI 추론은 서버(FastAPI)에서 수행
- 같은 원본 이미지를 BBOX 모델 → Segmentation 모델 순서로 입력 (BBOX 결과를 잘라서 넘기지 않음)
- 클래스별 유효 탐지 임계값: pothole 0.50 · manhole 0.55 · flood_area 0.50 · bollard 0.55 · linear 0.40 · alligator 0.40
  (균열은 형태가 불규칙해 confidence가 구조적으로 낮게 나오므로 낮춤)
- 같은 클래스 중복 탐지는 IoU ≥ 0.50 기준으로 하나만 남김
- 예시: [`inference/test_two_models.py`](inference/test_two_models.py), [`inference/bikeeyes_yolo_inference_to_json.py`](inference/bikeeyes_yolo_inference_to_json.py)

## 저장소 구조

```text
bikeeyes-ai/
├── data_pipeline/          # AI Hub JSON → YOLO/COCO 변환, 클래스 균형, 640 변환, 4/5클래스 재구성
│   ├── gui_preprocessor/   #   PyQt5 전처리 GUI (QThread 백그라운드 처리)
│   └── notebooks/
├── data_check/             # 이미지-라벨 짝, class id, 무작위 bbox 시각화 검수 + 실행 로그
├── tools/labeling/         # 이미지 선별·라벨 확인용 GUI 도구
├── detection/
│   ├── yolo/               # YOLOv8m 4클래스 학습·영상 추론
│   ├── retinanet/          # torchvision RetinaNet 학습·F1 평가
│   ├── faster_rcnn/        # Faster R-CNN 영상 추론·속도 측정
│   ├── fcos/               # MMDetection FCOS 설정
│   └── finetune/           # 실촬영 Positive/Negative 파인튜닝 데이터셋 구성
├── segmentation/           # 균열 분할 파이프라인 step1~19, 검수 GUI, 학습 (→ segmentation/README.md)
│   ├── deeplabv3plus/
│   └── finetune/
├── inference/              # BBOX → Segmentation 직렬 추론, 오탐 점검, JSON 변환
├── results/                # 모델별 지표 csv, 혼동행렬, 학습 곡선
├── docs/                   # 01 데이터 파이프라인 / 02 라벨 오염 / 03 균열 분할 / 04 모델 비교
└── images/
```

데이터셋(AI Hub·Roboflow, 재배포 불가)과 학습 가중치는 포함하지 않았습니다. 결과 사진은 팀이 테스트베드에서 직접 촬영한 이미지이고, 균열 검수 GUI 화면의 썸네일만 학습에 쓴 공공데이터입니다.
각 스크립트 상단의 경로 설정을 환경에 맞게 바꿔서 실행합니다. YOLOv8·SAM2는 Ultralytics(AGPL-3.0) 라이브러리를 사용합니다.

## 기술 스택

Python 3.11 · PyTorch · Ultralytics 8.4 (YOLOv8m, YOLOv8m-seg, SAM2) · torchvision (Faster R-CNN, RetinaNet) · MMDetection (FCOS) · segmentation-models-pytorch (DeepLabV3+) · OpenCV · PyQt5 · tkinter · NVIDIA RTX 3060 12GB

## 논문

권아름 외 5인, 「자전거도로 위험요소 인식을 위한 형태 특성 기반 2단계 Detection–Segmentation 파이프라인」, 한국정보처리학회 ACK 2026 추계학술발표대회.

## 남은 과제

- alligator 균열은 실촬영 표본이 적어 AP가 linear보다 낮다(0.549 vs 0.637). 데이터 보강이 필요하다.
- 데이터 정제·클래스 분리·Fine-tuning이 함께 적용되어 각 요인의 개별 효과는 따로 측정하지 못했다. 같은 평가셋에서 요소별 비교가 다음 단계다.
- 직렬 추론 전체 처리 시간 측정과 병렬 처리 비교.
