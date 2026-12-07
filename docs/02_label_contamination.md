# 라벨 오염 사건 — mAP가 무너진 이유를 데이터에서 찾기

5클래스(manhole, pothole, flood_area, bollard, crack) YOLOv8m을 세 번 다시 학습하는 동안 결과가 두 번 크게 무너졌다.
모델이나 하이퍼파라미터를 먼저 바꾸지 않고, 데이터를 먼저 의심해서 원인을 찾은 기록이다.

## 1차 — 점수는 높았지만 실제 주행에서 일반화 실패

- 전체 mAP50 약 0.98, crack AP50(validation) 0.856
- 사천·진주 자전거도로 실주행 영상에서는 crack 탐지가 일관되지 않았다.
- 원인: crack 원천 데이터를 증강한 뒤에 train/val/test를 나눠서, 같은 원본에서 나온 비슷한 이미지가 양쪽에 들어갔다. validation 점수가 실제보다 높게 나왔다.

## 2차 — crack 데이터를 교체했더니 pothole이 무너짐

crack 원천 데이터를 실촬영 위주로 교체·보강하고 다시 학습했다.

| 클래스 | 1차 AP50 | 2차 AP50 |
|---|---|---|
| manhole | 0.994 | 정상 |
| flood_area | 0.99 | 정상 |
| bollard | 0.97 | 정상 |
| **pothole** | **0.991** | **0.0236** |

바꾼 건 crack 데이터뿐인데 무너진 건 pothole이었다. 모델 문제가 아니라 데이터 문제라고 보고 혼동행렬부터 확인했다.

![2차 학습 혼동행렬](../results/detection/label_contamination/run2_confusion_matrix.png)

- **background → pothole 오탐 188,991건**: 실제로는 아무것도 없는(정상 노면) 영역을 pothole로 예측하고 있었다.
- 교체한 crack 원천 데이터를 열어보니, 이미지 안에 실제로 있는 다른 객체 라벨이 함께 딸려 왔고 그중 **pothole로 잘못 태깅된 박스가 1,724개** 섞여 있었다.
- 모델은 "pothole 모양"이 아니라 "이런 도로 질감 = pothole"을 배우고 있었다.

## 3차 — "라벨만 지우기"의 부작용

가장 빠른 처리로, crack 원천 이미지는 그대로 두고 class 0/1/3 라벨 줄만 지운 `only4` 버전을 만들어 다시 학습했다.

![3차 학습 혼동행렬(정규화)](../results/detection/label_contamination/run3_confusion_matrix_normalized.png)

- pothole의 57%, manhole의 26%를 background로 놓쳤다.
- 전 클래스가 흔들렸다 (manhole 0.994 → 0.252, flood_area 0.99 → 0.073, bollard 0.97 → 0.124).

원인: 이미지 안에 pothole·manhole·bollard가 **실제로 보이는데 라벨이 없으니**, 모델은 그 객체를 "배경"으로 배운다.
라벨을 지우는 것은 데이터를 고치는 게 아니라 "이건 객체가 아니다"라는 잘못된 정답을 새로 넣는 것이었다.

## 해결 — 이미지째로 빼고, 균열은 분리

1. crack이 포함된 이미지 **19,964장을 라벨이 아니라 이미지째로 제외**하고 4클래스(manhole, pothole, flood_area, bollard)로 재구성
   - train 56,103 / val 16,078 / test 8,035장
   - 코드: [`data_pipeline/build_finetune_5class_refactored.py`](../data_pipeline/build_finetune_5class_refactored.py), [`detection/yolo/make_4class_datayaml.py`](../detection/yolo/make_4class_datayaml.py)
2. 실촬영 Positive 17장 + 정상 노면 Negative 62장(빈 라벨)으로 짧게 파인튜닝해 오탐 억제
   - AnyLabeling 클래스 순서(0=bollard, 1=flood_area, 2=manhole, 3=pothole)가 모델 순서와 달라 bbox 좌표는 유지하고 class id만 재매핑
   - 코드: [`detection/finetune/260819_retry.py`](../detection/finetune/260819_retry.py)
3. 균열(crack)은 별도 Segmentation 모델로 분리 → [03_crack_segmentation.md](03_crack_segmentation.md)

### 최종 4클래스 Detection (YOLOv8m)

| 클래스 | P | R | F1 | AP@0.5 | AP@0.5:0.95 |
|---|---|---|---|---|---|
| **전체** | 0.981 | 0.976 | 0.978 | **0.991** | 0.835 |
| manhole | 0.996 | 0.994 | 0.995 | 0.994 | 0.913 |
| pothole | 0.977 | 0.966 | 0.971 | 0.990 | 0.770 |
| flood_area | 0.978 | 0.962 | 0.970 | 0.990 | 0.839 |
| bollard | 0.974 | 0.981 | 0.977 | 0.990 | 0.820 |

AP@0.5는 클래스 간 차이가 작지만, 엄격한 IoU를 포함한 AP@0.5:0.95에서는 pothole이 가장 낮다. 위치 정밀도를 더 개선해야 할 대상이다.

## 배운 것

- **점수가 이상하면 모델보다 데이터를 먼저 본다.** 바꾼 것(crack 데이터)과 무너진 것(pothole)이 다를 때, 혼동행렬의 background 열이 원인을 가리켰다.
- **라벨만 지우는 건 정제가 아니다.** 보이는 객체에 라벨이 없으면 그 자체로 오답이 된다. 애매한 이미지는 이미지째로 뺀다.
- **확신 없는 라벨을 남기는 비용이 데이터를 버리는 비용보다 크다.** 이 기준은 이후 균열 Segmentation 데이터 검수(애매한 2,778개 일괄 제외)에도 그대로 적용했다.
