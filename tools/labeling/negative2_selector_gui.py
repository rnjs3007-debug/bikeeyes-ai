"""
negative_2 이미지 선별 GUI 프로그램
- images 폴더의 이미지를 라벨(bbox, 있는 경우)과 함께 화면에 보여줌
- 선택(체크) 버튼 누르면 이미지+라벨을 select_images 폴더로 복사
- 마우스 버튼 클릭 / 키보드 단축키 모두 지원
    Space = 선택+복사 후 다음 / N,→ = 다음(선택안함) / P,← = 이전 / S = 선택취소
- 원본 파일은 항상 복사(shutil.copy2)만 하며 절대 수정/삭제하지 않음

사용법:
    python negative2_selector_gui.py

필요 패키지: pillow (pip install pillow --break-system-packages)
"""

import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk, ImageDraw
import os
import glob
import shutil

# ── 경로 설정 ──────────────────────────────────────────
IMAGES_DIR = r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\negative_2\images"
LABELS_DIR = r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\negative_2\labels"
OUTPUT_IMAGES_DIR = r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\negative_2\select_images"
OUTPUT_LABELS_DIR = r"D:\Hanium_Bike_AI\retry_crack\data_real_bike_road\negative_2\select_images\labels"
# ─────────────────────────────────────────────────────

CANVAS_W, CANVAS_H = 800, 800
BOX_COLOR = "#00FF00"
BOX_WIDTH = 3


class NegativeSelectorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Negative_2 이미지 선별기")
        self.root.geometry("900x980")

        os.makedirs(OUTPUT_IMAGES_DIR, exist_ok=True)
        os.makedirs(OUTPUT_LABELS_DIR, exist_ok=True)

        # 이미지 목록 로드
        exts = ("*.jpg", "*.jpeg", "*.png")
        self.files = []
        for ext in exts:
            self.files.extend(glob.glob(os.path.join(IMAGES_DIR, ext)))
            self.files.extend(glob.glob(os.path.join(IMAGES_DIR, ext.upper())))
        self.files.sort()

        if not self.files:
            messagebox.showerror("오류", f"이미지가 없습니다:\n{IMAGES_DIR}")
            root.destroy()
            return

        # 이미 선택된 파일은 재실행 시 이어서 작업 가능하도록 표시
        self.selected_set = self.load_already_selected()

        self.idx = 0

        # ── UI 구성 ──
        top_frame = ttk.Frame(root)
        top_frame.pack(pady=8)

        self.status_label = ttk.Label(top_frame, text="", font=("맑은 고딕", 12, "bold"))
        self.status_label.pack()

        self.canvas = tk.Canvas(root, width=CANVAS_W, height=CANVAS_H, bg="#222222")
        self.canvas.pack(pady=8)

        self.info_label = ttk.Label(root, text="", font=("맑은 고딕", 10))
        self.info_label.pack()

        style = ttk.Style()
        style.configure("Big.TButton", font=("맑은 고딕", 12, "bold"), padding=10)
        style.configure("Select.TButton", font=("맑은 고딕", 13, "bold"), padding=12)

        btn_frame = ttk.Frame(root)
        btn_frame.pack(pady=12)

        ttk.Button(btn_frame, text="◀ 이전\n(P / ←)", style="Big.TButton",
                   command=self.prev_image).grid(row=0, column=0, padx=8)
        self.select_btn = ttk.Button(btn_frame, text="✔ 선택 + 복사\n(Space)", style="Select.TButton",
                                      command=self.select_and_copy)
        self.select_btn.grid(row=0, column=1, padx=8)
        ttk.Button(btn_frame, text="✖ 선택 취소\n(S)", style="Big.TButton",
                   command=self.unselect).grid(row=0, column=2, padx=8)
        ttk.Button(btn_frame, text="다음 ▶\n(N / →)", style="Big.TButton",
                   command=self.next_image).grid(row=0, column=3, padx=8)

        self.count_label = ttk.Label(root, text="", font=("맑은 고딕", 11))
        self.count_label.pack(pady=4)

        # 키보드 바인딩
        root.bind("<space>", lambda e: self.select_and_copy())
        root.bind("n", lambda e: self.next_image())
        root.bind("N", lambda e: self.next_image())
        root.bind("p", lambda e: self.prev_image())
        root.bind("P", lambda e: self.prev_image())
        root.bind("s", lambda e: self.unselect())
        root.bind("S", lambda e: self.unselect())
        root.bind("<Right>", lambda e: self.next_image())
        root.bind("<Left>", lambda e: self.prev_image())

        self.show_image()

    def load_already_selected(self):
        """이미 select_images 폴더에 있는 파일명 목록 (재실행 시 이어서 작업 가능)"""
        selected = set()
        if os.path.exists(OUTPUT_IMAGES_DIR):
            for f in os.listdir(OUTPUT_IMAGES_DIR):
                if os.path.isfile(os.path.join(OUTPUT_IMAGES_DIR, f)):
                    selected.add(os.path.splitext(f)[0])
        return selected

    def get_label_path(self, img_path):
        base = os.path.splitext(os.path.basename(img_path))[0]
        return os.path.join(LABELS_DIR, base + ".txt")

    def draw_boxes(self, img, label_path):
        """YOLO 라벨(class x_center y_center w h, 정규화)을 이미지에 그림.
        negative 이미지는 라벨이 없는 경우가 많으므로 없으면 그냥 원본 그대로 반환."""
        if not os.path.exists(label_path):
            return img, 0

        draw = ImageDraw.Draw(img)
        w, h = img.size
        n_boxes = 0

        with open(label_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls, xc, yc, bw, bh = parts[:5]
                xc, yc, bw, bh = float(xc), float(yc), float(bw), float(bh)

                x1 = (xc - bw / 2) * w
                y1 = (yc - bh / 2) * h
                x2 = (xc + bw / 2) * w
                y2 = (yc + bh / 2) * h

                draw.rectangle([x1, y1, x2, y2], outline=BOX_COLOR, width=BOX_WIDTH)
                draw.text((x1, max(0, y1 - 18)), f"cls {cls}", fill=BOX_COLOR)
                n_boxes += 1

        return img, n_boxes

    def show_image(self):
        if self.idx < 0 or self.idx >= len(self.files):
            return

        img_path = self.files[self.idx]
        label_path = self.get_label_path(img_path)
        base_name = os.path.splitext(os.path.basename(img_path))[0]

        img = Image.open(img_path).convert("RGB")
        orig_w, orig_h = img.size
        img, n_boxes = self.draw_boxes(img, label_path)

        # 캔버스에 맞게 비율 유지 축소
        ratio = min(CANVAS_W / orig_w, CANVAS_H / orig_h)
        disp_w, disp_h = int(orig_w * ratio), int(orig_h * ratio)
        img_resized = img.resize((disp_w, disp_h), Image.LANCZOS)

        self.tk_img = ImageTk.PhotoImage(img_resized)
        self.canvas.delete("all")
        self.canvas.create_image(CANVAS_W // 2, CANVAS_H // 2, image=self.tk_img)

        is_selected = base_name in self.selected_set
        status_text = f"[{self.idx + 1} / {len(self.files)}]  {os.path.basename(img_path)}"
        self.status_label.config(text=status_text)

        info_text = f"원본 크기: {orig_w}x{orig_h}   |   bbox 개수: {n_boxes} (negative는 0이 정상)"
        if not os.path.exists(label_path):
            info_text += "   |   라벨 없음(정상 - negative 이미지)"
        self.info_label.config(text=info_text)

        if is_selected:
            self.select_btn.config(text="✔ 선택됨\n(다시 누르면 재복사)")
            self.canvas.config(bg="#1a3a1a")
        else:
            self.select_btn.config(text="✔ 선택 + 복사\n(Space)")
            self.canvas.config(bg="#222222")

        self.count_label.config(text=f"현재까지 선택된 이미지: {len(self.selected_set)} 장")

    def select_and_copy(self):
        img_path = self.files[self.idx]
        label_path = self.get_label_path(img_path)
        base_name = os.path.splitext(os.path.basename(img_path))[0]

        # 이미지 복사 (원본은 그대로 두고 복사만)
        shutil.copy2(img_path, os.path.join(OUTPUT_IMAGES_DIR, os.path.basename(img_path)))

        # 라벨 복사 (있는 경우만 - negative는 라벨 없을 수 있음)
        if os.path.exists(label_path):
            shutil.copy2(label_path, os.path.join(OUTPUT_LABELS_DIR, os.path.basename(label_path)))

        self.selected_set.add(base_name)
        self.next_image()

    def unselect(self):
        img_path = self.files[self.idx]
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        label_path = self.get_label_path(img_path)

        out_img = os.path.join(OUTPUT_IMAGES_DIR, os.path.basename(img_path))
        out_lbl = os.path.join(OUTPUT_LABELS_DIR, os.path.basename(label_path))

        if os.path.exists(out_img):
            os.remove(out_img)
        if os.path.exists(out_lbl):
            os.remove(out_lbl)

        self.selected_set.discard(base_name)
        self.show_image()

    def next_image(self):
        if self.idx < len(self.files) - 1:
            self.idx += 1
            self.show_image()
        else:
            messagebox.showinfo("완료", f"마지막 이미지입니다.\n총 선택: {len(self.selected_set)}장")

    def prev_image(self):
        if self.idx > 0:
            self.idx -= 1
            self.show_image()


def main():
    root = tk.Tk()
    app = NegativeSelectorApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
