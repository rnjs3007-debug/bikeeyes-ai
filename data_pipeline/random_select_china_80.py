from pathlib import Path
import shutil
import random
import csv

# =========================
# 1. 경로 설정
# =========================

plus_root = Path(
    r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\plus_data"
)

image_dir = plus_root / "images" / "china"
label_dir = plus_root / "labels" / "china"

output_root = plus_root / "select_images"
output_image_dir = output_root / "images"
output_label_dir = output_root / "labels"

output_image_dir.mkdir(parents=True, exist_ok=True)
output_label_dir.mkdir(parents=True, exist_ok=True)

# 랜덤 추출 개수
select_count = 80

# 랜덤 고정값
# 같은 결과를 다시 얻고 싶으면 그대로 둡니다.
# 매번 다르게 뽑고 싶으면 random_seed = None 으로 바꾸세요.
random_seed = 42

# 이미지 확장자
image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# 로그 파일
log_path = output_root / "random_select_china_80_log.csv"


# =========================
# 2. 이미지 / 라벨 대응 확인
# =========================

image_files = sorted([
    p for p in image_dir.iterdir()
    if p.is_file() and p.suffix.lower() in image_exts
])

label_files = sorted([
    p for p in label_dir.iterdir()
    if p.is_file() and p.suffix.lower() == ".txt"
])

image_dict = {p.stem: p for p in image_files}
label_dict = {p.stem: p for p in label_files}

image_stems = set(image_dict.keys())
label_stems = set(label_dict.keys())

matched_stems = sorted(image_stems & label_stems)
image_only_stems = sorted(image_stems - label_stems)
label_only_stems = sorted(label_stems - image_stems)

print("===== 파일 대응 확인 =====")
print(f"이미지 폴더: {image_dir}")
print(f"라벨 폴더: {label_dir}")
print(f"전체 이미지 파일 수: {len(image_files)}")
print(f"전체 라벨 txt 파일 수: {len(label_files)}")
print(f"이미지-라벨 대응 쌍 수: {len(matched_stems)}")
print(f"이미지만 있고 라벨 없는 수: {len(image_only_stems)}")
print(f"라벨만 있고 이미지 없는 수: {len(label_only_stems)}")

if len(matched_stems) < select_count:
    print("\n[중단]")
    print(f"대응되는 이미지-라벨 쌍이 {select_count}개보다 적습니다.")
    print(f"현재 대응 쌍 수: {len(matched_stems)}")
    raise SystemExit


# =========================
# 3. 랜덤 80개 선택
# =========================

if random_seed is not None:
    random.seed(random_seed)

selected_stems = random.sample(matched_stems, select_count)

print("\n===== 랜덤 선택 완료 =====")
print(f"선택된 쌍 수: {len(selected_stems)}")


# =========================
# 4. 복사본 이름 충돌 확인
# =========================

conflicts = []

for stem in selected_stems:
    image_path = image_dict[stem]
    label_path = label_dict[stem]

    target_image_path = output_image_dir / image_path.name
    target_label_path = output_label_dir / label_path.name

    if target_image_path.exists():
        conflicts.append(str(target_image_path))

    if target_label_path.exists():
        conflicts.append(str(target_label_path))

if conflicts:
    print("\n[중단]")
    print("select_images 폴더 안에 같은 이름의 파일이 이미 있습니다.")
    print("기존 파일을 삭제하거나 output 폴더명을 바꾼 뒤 다시 실행하세요.")

    for c in conflicts[:20]:
        print(c)

    print(f"충돌 파일 수: {len(conflicts)}")
    raise SystemExit


# =========================
# 5. 이미지 + 라벨 복사
# =========================

rows = []

copied_count = 0

for idx, stem in enumerate(selected_stems, start=1):
    image_path = image_dict[stem]
    label_path = label_dict[stem]

    target_image_path = output_image_dir / image_path.name
    target_label_path = output_label_dir / label_path.name

    # 원본 보존: move 아님, copy2 사용
    shutil.copy2(image_path, target_image_path)
    shutil.copy2(label_path, target_label_path)

    copied_count += 1

    rows.append({
        "index": idx,
        "stem": stem,
        "old_image": str(image_path),
        "old_label": str(label_path),
        "new_image": str(target_image_path),
        "new_label": str(target_label_path),
    })


# =========================
# 6. 로그 저장
# =========================

with open(log_path, "w", newline="", encoding="utf-8-sig") as f:
    fieldnames = [
        "index",
        "stem",
        "old_image",
        "old_label",
        "new_image",
        "new_label",
    ]
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)


# =========================
# 7. 결과 출력
# =========================

print("\n===== 작업 완료 =====")
print(f"랜덤 선택 후 복사 완료 쌍 수: {copied_count}")
print(f"복사 이미지 저장 위치: {output_image_dir}")
print(f"복사 라벨 저장 위치: {output_label_dir}")
print(f"로그 파일: {log_path}")

print("\n원본은 삭제하지 않고 그대로 보존되었습니다.")