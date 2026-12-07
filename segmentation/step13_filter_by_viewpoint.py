"""
13단계: 공공데이터(A)를 촬영 관점(viewpoint) 기준으로 걸러낸다.

BikeEyes는 자전거 핸들에 거치한 스마트폰으로 노면을 찍는다.
공공데이터 raw_crack 은 번호 구간마다 촬영 방식이 달라서,
드론(위에서 내려다봄)·자동차 블랙박스(더 높고 빠름) 시점은 같은 균열이라도
모델이 보는 형태가 달라진다. 자전거와 관점이 비슷한 구간만 남긴다.

| 번호 구간    | 출처                    | 결정 |
|-------------|------------------------|------|
| 1 ~ 1171    | 노르웨이 자동차 블랙박스   | 제외 |
| 1172 ~ 1986 | 중국 오토바이             | 유지 |
| 1987 ~ 2769 | 중국 드론                | 제외 |
| 2770 ~ 4124 | 자동차 블랙박스           | 제외 |
| 4125 ~ 6460 | 도보 근접 촬영            | 유지 |
| 6461 ~ 9714 | 드론                    | 제외 |

증강본(aug_..._from_raw_crack{N})은 원본 번호 N을 기준으로 같은 결정을 따른다.
원본 source_A_only4_base 는 그대로 두고, 결과는 _viewpoint_filtered 폴더에 복사한다.
"""

import os
import re
import csv
import glob
import shutil
from collections import defaultdict

OUT_ROOT = r"D:\Hanium_Bike_AI\segmentation_crack"
SRC_ROOT = os.path.join(OUT_ROOT, "source_A_only4_base")
DST_ROOT = os.path.join(OUT_ROOT, "source_A_only4_base_viewpoint_filtered")
REPORT_CSV = os.path.join(OUT_ROOT, "viewpoint_filter_report.csv")

VIEWPOINT_RANGES = [
    (1, 1171, "norway_car_dashcam", False),
    (1172, 1986, "china_motorcycle", True),
    (1987, 2769, "china_drone", False),
    (2770, 4124, "car_dashcam", False),
    (4125, 6460, "walking_closeup", True),
    (6461, 9714, "drone", False),
]

LABEL_SUBDIRS = ["labels", "labels_polygon"]
IMG_EXTS = [".jpg", ".jpeg", ".png"]
RAW_NUMBER = re.compile(r"raw_crack0*(\d+)")


def lookup_range(number):
    for start, end, name, keep in VIEWPOINT_RANGES:
        if start <= number <= end:
            return name, keep
    return "out_of_range", False


def find_splits(root):
    splits = []
    for entry in sorted(os.listdir(root)):
        if os.path.isdir(os.path.join(root, entry, "images")):
            splits.append(entry)
    return splits


summary = defaultdict(lambda: {"images": 0, "keep": None})
report_rows = []
kept_total = 0
dropped_total = 0

for split in find_splits(SRC_ROOT):
    images_dir = os.path.join(SRC_ROOT, split, "images")
    kept = 0
    dropped = 0

    for img_path in sorted(glob.glob(os.path.join(images_dir, "*"))):
        if os.path.splitext(img_path)[1].lower() not in IMG_EXTS:
            continue
        stem = os.path.splitext(os.path.basename(img_path))[0]
        match = RAW_NUMBER.search(stem)
        if match is None:
            print(f"[경고] raw_crack 번호를 찾을 수 없음, 제외: {stem}")
            dropped += 1
            continue

        number = int(match.group(1))
        range_name, keep = lookup_range(number)
        summary[range_name]["images"] += 1
        summary[range_name]["keep"] = keep
        report_rows.append({"split": split, "file_stem": stem, "raw_number": number,
                            "viewpoint": range_name, "keep": int(keep)})

        if not keep:
            dropped += 1
            continue

        dst_images = os.path.join(DST_ROOT, split, "images")
        os.makedirs(dst_images, exist_ok=True)
        shutil.copy2(img_path, dst_images)
        for sub in LABEL_SUBDIRS:
            src_lbl = os.path.join(SRC_ROOT, split, sub, stem + ".txt")
            if os.path.exists(src_lbl):
                dst_lbl_dir = os.path.join(DST_ROOT, split, sub)
                os.makedirs(dst_lbl_dir, exist_ok=True)
                shutil.copy2(src_lbl, dst_lbl_dir)
        kept += 1

    print(f"  split '{split}': 유지 {kept}장 / 제외 {dropped}장")
    kept_total += kept
    dropped_total += dropped

with open(REPORT_CSV, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=["split", "file_stem", "raw_number", "viewpoint", "keep"])
    writer.writeheader()
    writer.writerows(report_rows)

print("\n===== 촬영 관점별 집계 =====")
for start, end, name, keep in VIEWPOINT_RANGES:
    print(f"  {start:>5}~{end:<5} {name:20s} {summary[name]['images']:6d}장  {'유지' if keep else '제외'}")

total = kept_total + dropped_total
ratio = kept_total / total * 100 if total else 0
print(f"\n전체 {total}장 -> 유지 {kept_total}장 ({ratio:.0f}%) / 제외 {dropped_total}장")
print(f"결과 폴더: {DST_ROOT}")
print(f"상세 기록: {REPORT_CSV}")
print("\n다음 단계: step9_v3_classify.py 를 viewpoint_filtered A + B 기준으로 다시 실행")
