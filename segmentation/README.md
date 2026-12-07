# 균열(노면파손) Segmentation 파이프라인

bbox로는 균열 형상을 표현할 수 없어서([docs/04](../docs/04_model_comparison.md)) 균열만 별도 YOLOv8m-seg 모델로 분리했다.
클래스는 `0 linear(선형 균열)`, `1 alligator(거북등 균열)`.

단계 번호는 작업한 순서대로 붙였고, 실행 순서는 아래와 같다.

| 순서 | 스크립트 | 하는 일 |
|---|---|---|
| 1 | `step1_extract_testbed.py` | 파일명 규칙으로 테스트베드 실촬영(B)과 공공데이터(A) 분리 |
| 2 | `step2_split_and_organize.py` | B는 **원본 그룹 단위** 4:1:1 분할(증강 형제 누수 방지), A는 기존 split 유지 |
| 3 | `step3_fix_class_id.py` | class id 4 → 0 (5클래스 체계 → crack 단일) |
| 4 | `step4_make_datayaml.py` | 초기 data.yaml (nc=1) |
| 5 | `step6_sam_bbox_to_polygon.py` | **SAM2(sam2_b.pt)** 에 bbox를 프롬프트로 넣어 폴리곤 라벨 생성, 원본 bbox는 보존 |
| 6 | `step7_filter_raw_test_holdout.py` | test_holdout 에서 증강본 제외 → 최종 평가 전용 `test_holdout_raw_only` |
| 7 | `step8_visualize_polygons.py` | 변환 결과 무작위 시각화 (뭉텅 채워진 폴리곤 발견) |
| 8 | `step13_filter_by_viewpoint.py` | 공공데이터 촬영 관점 필터 (드론·블랙박스 제외, 15,973 → 5,123장) |
| 9 | `step9_v3_classify.py` | 원본 bbox 대비 채움 비율로 의심 라벨 자동 분류 |
| 10 | `step10_v2_generate_review_queue.py` | 의심 항목(blob_suspect + order_mismatch) 비교 이미지·manifest 생성 |
| 11 | `review_gui.py` | **tkinter 검수 GUI** — 32장 격자, 다중 선택 후 [선형]/[거북등]/[제외] 일괄 태그 |
| 12 | `step14_apply_review.py` | 검수 결과를 라벨에 반영, 제외·미분류는 이미지째 제외 목록으로 |
| 13 | `step15_generate_elongated_review.py` → `review_gui_elongated.py` → `step16_apply_elongated_review.py` | 정상 추정(elongated_normal) 항목 표본 검수 |
| 14 | `step18_extract_B_unreviewed.py` → `review_gui_b_recheck.py` → `step19_apply_B_recheck.py` | 일괄 제외된 것 중 실촬영(B)만 재검수해서 복원 |
| 15 | `step11_exclude_bad_images.py` | 최종 제외 목록 반영 → `_clean` 폴더 생성 |
| 16 | `step17_prepare_for_training.py` | 폴리곤을 `labels`로, bbox는 `labels_bbox_backup`으로, data.yaml (nc=2) |
| 17 | `train_seg_base_finetune.py` | Base(A) → Fine-tuning(B) → holdout 평가 |

## 원칙

- 원본 폴더는 읽기만 한다. 결과는 항상 새 폴더(`_viewpoint_filtered`, `_clean`, `labels_polygon` …)에 만든다.
- 라벨 일부만 지우지 않는다. 문제가 있는 인스턴스가 하나라도 있으면 이미지째 제외한다 ([docs/02](../docs/02_label_contamination.md)).
- 검수 결과는 파일 이동 대신 `review_decisions.csv`에 기록하고, 반영은 별도 스크립트로 한 번에 한다. 중간에 꺼도 이어서 할 수 있다.
- 최종 평가는 학습·증강에 쓰지 않은 실촬영 원본으로만 한다.

## 자동 분류 기준 (step9)

| 분류 | 조건 | 처리 |
|---|---|---|
| order_mismatch | 폴리곤 면적 / 원본 bbox 면적 > 1.05 | 사람 검수 |
| elongated_normal | bbox 장단변비 ≥ 3.0 | 정상 추정, 표본 검수 |
| blob_suspect | 뭉툭한 bbox + 채움 비율 ≥ 0.35 | 사람 검수 |
| ok | 뭉툭한 bbox + 채움 비율 < 0.35 | 그대로 사용 |
| unmatched | bbox 줄 수 ≠ 폴리곤 줄 수 | 별도 목록 |

## 기타

- `finetune/260819_retry_seg.py`: 실촬영 추가 데이터(linear 35개 + 정상 노면 62장) 파인튜닝용 데이터셋 생성
- `check_negative_false_positives.py`: 정상 노면 이미지에서 분할 모델 오탐 확인
- `deeplabv3plus/`: DeepLabV3+ 비교 모델 평가·영상 추론
- 결과 그래프: [`results/segmentation/`](../results/segmentation)

각 스크립트 상단의 경로 설정(`OUT_ROOT` 등)을 실행 환경에 맞게 바꿔서 사용한다.
