# 10만 장 데이터셋으로 모델 비교 준비하기

자전거도로 위험요소를 여러 번 재정의한 끝에 5개 클래스로 확정했다.

```text
0 manhole   1 pothole   2 flood_area   3 bollard   4 crack
```

실제로 가장 오래 걸린 건 학습이 아니라 이 데이터를 여러 모델이 같은 조건으로 읽을 수 있게 만드는 일이었다.

## 1. 원천 데이터와 클래스 매핑

- manhole·pothole·flood_area·bollard: AI Hub 자전거도로 관련 데이터
- crack: Roboflow 공개 데이터(여러 국가) + 테스트베드 직접 촬영
- AI Hub 라벨명은 데이터셋마다 표기가 제각각이었다 (`26.포트홀`, `26. 포트홀`, `포트홀` …).
  [`class_map.json`](../data_pipeline/gui_preprocessor/class_map.json)에 별칭을 모아 하나의 클래스로 통일했다.
- 원본 JSON의 픽셀 좌표 `[x, y, w, h]`를 YOLO 정규화 좌표 `class cx cy w h`로 변환했다.
- bollard는 원천이 폴리곤(semantic)이라 bbox로 변환하는 별도 처리가 필요했다
  ([`preprocess_bollard_polygon.py`](../data_pipeline/preprocess_bollard_polygon.py)).

## 2. 클래스 균형 맞추기

클래스마다 확보된 이미지 수가 1만 장 안팎부터 2만 장 이상까지 달랐다.
비교 실험에서는 클래스당 20,000장(전체 약 10만 장)으로 맞췄다. 많은 클래스는 무작위로 선택하고, 부족한 클래스는 증강으로 보충했다.

증강은 좌표를 바꾸지 않는 것(밝기·대비·색감·약한 블러·노이즈)을 중심으로 하고,
좌표가 바뀌는 좌우 반전은 bbox도 함께 변환했다. 회전·크롭은 최소화했다.

## 3. 640×640 변환과 분할

- 1920×1080 원본을 640×640으로 만들 때, 단순 리사이즈는 비율이 깨지고 크롭은 객체가 잘린다.
  가까운 crack·pothole은 화면 하단, 멀리 있는 manhole·bollard는 중앙에 있어서 크롭 방식을 하나로 고정하지 않고 비교했다.
- train 70% / val 20% / test 10% (클래스당 14,000 / 4,000 / 2,000장)
- 이미지와 라벨이 항상 같은 split에 들어가는지 매번 검사했다.

이때는 전체를 증강한 뒤에 분할했다. 이후 crack 데이터에서 같은 원본의 증강 형제가 train과 test에 흩어지는 문제를 겪고,
**원본 그룹 단위로 먼저 나누고 train에만 증강하는 방식**으로 바꿨다 ([03_crack_segmentation.md](03_crack_segmentation.md)).

## 4. YOLO와 COCO 두 형식으로

YOLOv8m·YOLO11m은 YOLO 형식(이미지별 txt), RetinaNet·Faster R-CNN·FCOS·RT-DETR·EfficientDet은 COCO 형식(JSON 하나)을 쓴다.
같은 분할을 두 형식으로 각각 변환해서, 성능 차이가 데이터가 아니라 모델 구조에서 나오도록 했다.

## 5. 전처리 GUI

수만 장을 손으로 다룰 수 없어서 PyQt5로 전처리 프로그램을 만들었다 ([`gui_preprocessor/`](../data_pipeline/gui_preprocessor)).

- 원본 이미지·JSON 불러오기 → 좌표 변환 → 640×640 생성 → YOLO txt / COCO JSON 생성
- 긴 작업은 `QThread`로 분리해서 GUI가 멈추지 않게 함
- 원본 폴더는 읽기만 하고 결과는 새 폴더에 생성
- 변환 후 샘플 미리보기, 실패 파일 로그 저장

## 6. 자동화 결과를 그대로 믿지 않기

좌표 변환 코드에 작은 오류가 있으면 수만 장이 동시에 틀린다. 그래서 변환 뒤에는 항상 검증 단계를 거쳤다.

| 검증 | 코드 | 기록 |
|---|---|---|
| 이미지-라벨 1:1 짝 | [`verify_yolo_640_image_label_match.py`](../data_check/verify_yolo_640_image_label_match.py) | |
| 무작위 30장 bbox 시각화 | [`check_random30_yolo_bbox.py`](../data_check/check_random30_yolo_bbox.py) | [139,998장 중 30장, 이상 0](../data_check/logs/check_random30_yolo_bbox_20260604_071052.txt) |
| class id 분포 | [`check_label_class_ids.py`](../data_check/check_label_class_ids.py) | |
| 최종 데이터셋 점검 | [`build_finetune_5class_refactored.py`](../data_pipeline/build_finetune_5class_refactored.py) | [train 72,816 / val 18,242 / test 9,122, 짝 불일치 0, 잘못된 줄 0](../data_check/logs/final_check_report.csv) |

## 7. 소규모 학습으로 먼저 확인

모델 하나 학습에 하루 이상 걸리기도 해서, 클래스별 100장 → 1,000장 → 5,000장 → 전체 순서로 늘리며
경로·라벨 누락·class 번호·GPU 메모리를 먼저 확인했다 (예: RT-DETR [`make_rtdetr_640_copy_safe_dataset.py`](../data_pipeline/make_rtdetr_640_copy_safe_dataset.py)).

```text
원본 분석 → 클래스 매핑 → 정제 → 수량 균형 → 증강·bbox 동기화
→ 분할 → YOLO 변환 → COCO 변환 → 샘플 시각화 검증 → 모델별 학습
```
