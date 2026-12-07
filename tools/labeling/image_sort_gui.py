import os
import shutil
import tkinter as tk
from tkinter import messagebox
from pathlib import Path

from PIL import Image, ImageTk, ImageDraw


# ============================================================
# 사용자 환경 기준 기본 경로
# ============================================================
BASE_DIR = Path(r"D:\Hanium_Bike_AI\tested_data")

SOURCE_DIRS = [
    BASE_DIR / "images_raw",
    BASE_DIR / "frames_from_video",
]

SELECTED_DIR = BASE_DIR / "selected_for_labeling"

CATEGORY_DIRS = {
    "1": ("positive_pothole", "Pothole"),
    "2": ("positive_crack", "Crack"),
    "3": ("positive_both", "Both"),
    "4": ("negative", "Negative"),
    "5": ("unclear", "Unclear"),
    "6": ("exclude", "Exclude"),
}

IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]


class ImageSortGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Testbed Image Sort GUI - Crop Preview / 640 / 920")
        self.root.geometry("1400x920")
        self.root.configure(bg="#222222")

        self.image_paths = self.load_images()
        self.index = 0
        self.tk_image = None
        self.show_crop_box = True

        # 저장 옵션
        # original   : 원본 그대로 저장
        # crop_a     : Crop A만 적용해서 저장
        # crop_a_640 : Crop A 적용 후 640x640 letterbox 저장
        # crop_a_920 : Crop A 적용 후 920x920 letterbox 저장
        self.save_mode = tk.StringVar(value="original")
        self.save_mode.trace_add("write", lambda *args: self.show_image())

        self.ensure_dirs()
        self.build_ui()
        self.bind_keys()

        if not self.image_paths:
            messagebox.showerror(
                "이미지 없음",
                "images_raw 또는 frames_from_video 폴더에 이미지가 없습니다."
            )
            return

        self.show_image()

    # ------------------------------------------------------------
    # 초기 폴더 및 이미지 로드
    # ------------------------------------------------------------
    def ensure_dirs(self):
        SELECTED_DIR.mkdir(parents=True, exist_ok=True)
        for folder_name, _ in CATEGORY_DIRS.values():
            for mode in ["original", "crop_a", "crop_a_640", "crop_a_920"]:
                (SELECTED_DIR / folder_name / mode).mkdir(parents=True, exist_ok=True)

    def load_images(self):
        image_paths = []
        for src_dir in SOURCE_DIRS:
            if not src_dir.exists():
                continue

            for p in src_dir.rglob("*"):
                if p.suffix.lower() in IMAGE_EXTS:
                    image_paths.append(p)

        return sorted(image_paths)

    # ------------------------------------------------------------
    # UI 구성
    # ------------------------------------------------------------
    def build_ui(self):
        self.info_label = tk.Label(
            self.root,
            text="",
            bg="#222222",
            fg="white",
            font=("맑은 고딕", 14)
        )
        self.info_label.pack(pady=8)

        self.image_label = tk.Label(
            self.root,
            bg="#111111"
        )
        self.image_label.pack(expand=True, fill="both", padx=20, pady=8)

        # 저장 옵션 라디오 버튼
        option_frame = tk.LabelFrame(
            self.root,
            text="저장 옵션 / 미리보기 옵션",
            bg="#222222",
            fg="white",
            font=("맑은 고딕", 11)
        )
        option_frame.pack(pady=6)

        options = [
            ("원본 그대로 저장", "original"),
            ("Crop A 저장", "crop_a"),
            ("Crop A + 640×640 저장", "crop_a_640"),
            ("Crop A + 920×920 저장", "crop_a_920"),
        ]

        for i, (text, value) in enumerate(options):
            rb = tk.Radiobutton(
                option_frame,
                text=text,
                variable=self.save_mode,
                value=value,
                bg="#222222",
                fg="white",
                selectcolor="#444444",
                activebackground="#222222",
                activeforeground="white",
                font=("맑은 고딕", 10)
            )
            rb.grid(row=0, column=i, padx=12, pady=6)

        # 분류 버튼
        button_frame = tk.Frame(self.root, bg="#222222")
        button_frame.pack(pady=5)

        self.make_button(button_frame, "1. Pothole", lambda: self.classify("1"), 0)
        self.make_button(button_frame, "2. Crack", lambda: self.classify("2"), 1)
        self.make_button(button_frame, "3. Both", lambda: self.classify("3"), 2)
        self.make_button(button_frame, "4. Negative", lambda: self.classify("4"), 3)
        self.make_button(button_frame, "5. Unclear", lambda: self.classify("5"), 4)
        self.make_button(button_frame, "6. Exclude", lambda: self.classify("6"), 5)

        # 이동 및 기타 버튼
        nav_frame = tk.Frame(self.root, bg="#222222")
        nav_frame.pack(pady=4)

        self.make_button(nav_frame, "← Previous", self.prev_image, 0)
        self.make_button(nav_frame, "Next →", self.next_image, 1)
        self.make_button(nav_frame, "Crop Box ON/OFF", self.toggle_crop_box, 2)
        self.make_button(nav_frame, "Open Folder", self.open_current_folder, 3)
        self.make_button(nav_frame, "Open Selected", self.open_selected_folder, 4)

        help_text = (
            "단축키: 1 Pothole | 2 Crack | 3 Both | 4 Negative | 5 Unclear | 6 Exclude | "
            "← 이전 | → 다음 | Space 다음 | C crop 박스"
        )

        self.help_label = tk.Label(
            self.root,
            text=help_text,
            bg="#222222",
            fg="#cccccc",
            font=("맑은 고딕", 11)
        )
        self.help_label.pack(pady=6)

    def make_button(self, parent, text, command, col):
        btn = tk.Button(
            parent,
            text=text,
            command=command,
            width=16,
            height=2,
            font=("맑은 고딕", 10),
            bg="#444444",
            fg="white",
            activebackground="#666666",
            activeforeground="white"
        )
        btn.grid(row=0, column=col, padx=5, pady=5)

    def bind_keys(self):
        self.root.bind("1", lambda e: self.classify("1"))
        self.root.bind("2", lambda e: self.classify("2"))
        self.root.bind("3", lambda e: self.classify("3"))
        self.root.bind("4", lambda e: self.classify("4"))
        self.root.bind("5", lambda e: self.classify("5"))
        self.root.bind("6", lambda e: self.classify("6"))

        self.root.bind("<Right>", lambda e: self.next_image())
        self.root.bind("<Left>", lambda e: self.prev_image())
        self.root.bind("<space>", lambda e: self.next_image())
        self.root.bind("c", lambda e: self.toggle_crop_box())
        self.root.bind("C", lambda e: self.toggle_crop_box())

    # ------------------------------------------------------------
    # 이미지 전처리 함수
    # ------------------------------------------------------------
    def get_current_image_path(self):
        return self.image_paths[self.index]

    def crop_a(self, img):
        """
        Crop A 기준:
        x: 5% ~ 95%
        y: 5% ~ 72%

        목적:
        - 하단 자전거 손잡이/바퀴 영역 제거
        - 도로 중심 ROI 유지
        """
        w, h = img.size

        x1 = int(w * 0.05)
        x2 = int(w * 0.95)
        y1 = int(h * 0.05)
        y2 = int(h * 0.72)

        return img.crop((x1, y1, x2, y2))

    def letterbox_square(self, img, target_size):
        """
        비율 유지 resize 후 정사각형 padding.
        YOLO imgsz=640, imgsz=920 입력 개념과 유사한 저장 형태.
        padding 색상은 YOLO 기본값에 가까운 114 gray.
        """
        w, h = img.size
        scale = min(target_size / w, target_size / h)

        new_w = int(round(w * scale))
        new_h = int(round(h * scale))

        resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

        canvas = Image.new("RGB", (target_size, target_size), (114, 114, 114))
        pad_x = (target_size - new_w) // 2
        pad_y = (target_size - new_h) // 2

        canvas.paste(resized, (pad_x, pad_y))
        return canvas

    def draw_crop_a_box(self, img):
        """
        원본 미리보기에서 Crop A 영역을 빨간 박스로 표시.
        하단 제거 영역은 어둡게 표시.
        실제 저장에는 영향 없음.
        """
        draw_img = img.copy()
        w, h = draw_img.size

        x1 = int(w * 0.05)
        x2 = int(w * 0.95)
        y1 = int(h * 0.05)
        y2 = int(h * 0.72)

        line_width = max(4, int(w * 0.006))

        overlay = Image.new("RGBA", draw_img.size, (0, 0, 0, 0))
        overlay_draw = ImageDraw.Draw(overlay)
        overlay_draw.rectangle((0, y2, w, h), fill=(0, 0, 0, 90))

        draw_img = Image.alpha_composite(draw_img.convert("RGBA"), overlay).convert("RGB")
        draw = ImageDraw.Draw(draw_img)
        draw.rectangle((x1, y1, x2, y2), outline="red", width=line_width)

        return draw_img

    def preview_by_mode(self, img):
        """
        저장 옵션에 따라 실제 저장될 이미지와 같은 형태를 미리보기로 반환.
        """
        mode = self.save_mode.get()

        if mode == "original":
            preview = img.copy()
            if self.show_crop_box:
                preview = self.draw_crop_a_box(preview)
            return preview

        if mode == "crop_a":
            return self.crop_a(img)

        if mode == "crop_a_640":
            crop_img = self.crop_a(img)
            return self.letterbox_square(crop_img, 640)

        if mode == "crop_a_920":
            crop_img = self.crop_a(img)
            return self.letterbox_square(crop_img, 920)

        return img.copy()

    def resize_for_display(self, img, max_width=1280, max_height=640):
        w, h = img.size
        scale = min(max_width / w, max_height / h)

        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))

        return img.resize((new_w, new_h), Image.Resampling.LANCZOS)

    # ------------------------------------------------------------
    # 화면 표시
    # ------------------------------------------------------------
    def show_image(self):
        if not self.image_paths:
            return

        img_path = self.get_current_image_path()

        try:
            img = Image.open(img_path).convert("RGB")
        except Exception as e:
            messagebox.showerror("이미지 열기 오류", f"{img_path}\n\n{e}")
            self.next_image()
            return

        original_w, original_h = img.size
        img_for_display = self.preview_by_mode(img)
        preview_w, preview_h = img_for_display.size

        display_img = self.resize_for_display(img_for_display)
        self.tk_image = ImageTk.PhotoImage(display_img)
        self.image_label.configure(image=self.tk_image)

        info = (
            f"[{self.index + 1} / {len(self.image_paths)}]  "
            f"{img_path.name}  |  "
            f"원본: {original_w} x {original_h}  |  "
            f"미리보기/저장크기: {preview_w} x {preview_h}  |  "
            f"source: {img_path.parent.name}  |  "
            f"저장옵션: {self.save_mode.get()}"
        )
        self.info_label.configure(text=info)

    # ------------------------------------------------------------
    # 저장 및 분류
    # ------------------------------------------------------------
    def make_target_name(self, img_path, mode):
        stem = img_path.stem

        suffix_map = {
            "original": "_original",
            "crop_a": "_cropA",
            "crop_a_640": "_cropA_640",
            "crop_a_920": "_cropA_920",
        }
        suffix = suffix_map.get(mode, "_unknown")

        return f"{stem}{suffix}.jpg"

    def save_by_mode(self, img_path, target_dir):
        mode = self.save_mode.get()
        target_dir.mkdir(parents=True, exist_ok=True)

        target_name = self.make_target_name(img_path, mode)
        target_path = target_dir / target_name

        # 중복 파일명 방지
        if target_path.exists():
            target_name = f"{img_path.parent.name}_{target_name}"
            target_path = target_dir / target_name

        if mode == "original":
            shutil.copy2(img_path, target_path)
            return target_path

        img = Image.open(img_path).convert("RGB")

        if mode == "crop_a":
            out_img = self.crop_a(img)

        elif mode == "crop_a_640":
            crop_img = self.crop_a(img)
            out_img = self.letterbox_square(crop_img, 640)

        elif mode == "crop_a_920":
            crop_img = self.crop_a(img)
            out_img = self.letterbox_square(crop_img, 920)

        else:
            raise ValueError(f"지원하지 않는 저장 옵션: {mode}")

        out_img.save(target_path, "JPEG", quality=95, optimize=True)
        return target_path

    def classify(self, key):
        if key not in CATEGORY_DIRS:
            return

        if not self.image_paths:
            return

        img_path = self.get_current_image_path()
        folder_name, label_name = CATEGORY_DIRS[key]
        mode = self.save_mode.get()

        # 예: selected_for_labeling/positive_pothole/crop_a_640/
        target_dir = SELECTED_DIR / folder_name / mode

        try:
            saved_path = self.save_by_mode(img_path, target_dir)
            print(f"[{label_name} / {mode}] {img_path.name} -> {saved_path}")
        except Exception as e:
            messagebox.showerror("저장 오류", f"{img_path}\n\n{e}")
            return

        self.next_image()

    # ------------------------------------------------------------
    # 이동 및 기타
    # ------------------------------------------------------------
    def next_image(self):
        if not self.image_paths:
            return

        if self.index < len(self.image_paths) - 1:
            self.index += 1
            self.show_image()
        else:
            messagebox.showinfo("완료", "마지막 이미지입니다.")

    def prev_image(self):
        if not self.image_paths:
            return

        if self.index > 0:
            self.index -= 1
            self.show_image()

    def toggle_crop_box(self):
        self.show_crop_box = not self.show_crop_box
        self.show_image()

    def open_current_folder(self):
        if not self.image_paths:
            return

        folder = self.get_current_image_path().parent
        try:
            os.startfile(folder)
        except Exception as e:
            messagebox.showerror("폴더 열기 오류", str(e))

    def open_selected_folder(self):
        try:
            os.startfile(SELECTED_DIR)
        except Exception as e:
            messagebox.showerror("폴더 열기 오류", str(e))


if __name__ == "__main__":
    root = tk.Tk()
    app = ImageSortGUI(root)
    root.mainloop()
