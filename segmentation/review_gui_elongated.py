"""
검수용 GUI 도구 v2:
- 한 화면에 32장(4행 x 8열)을 격자로 보여준다.
- 썸네일을 클릭하면 "선택"(파란 테두리) 상태로 토글된다 (여러 장 동시 선택 가능).
- 상단의 [선형] [거북등] [제외] 버튼을 누르면, 현재 선택된 모든 사진에 그 라벨이 한번에 적용된다.
- 라벨이 적용되면 선택은 자동 해제되고, 테두리 색이 해당 라벨 색으로 바뀐다.
- 진행 상황은 review_decisions.csv 에 실시간 저장되어 중간에 꺼도 이어서 할 수 있다.
- 폴더 이동/파일 복사는 하지 않는다. 라벨은 나중에 step14에서 CSV를 읽어 한번에 반영한다.

사용법:
    pip install pillow   (이미 설치돼 있으면 생략)
    python review_gui.py

조작:
1. 사진들을 클릭해서 여러 장 선택 (파란 테두리로 표시됨)
2. 상단 버튼([선형]/[거북등]/[제외]) 클릭 -> 선택된 사진 전체에 라벨 적용 (키보드 L/A/X도 가능)
3. "다음 32장" / "이전 32장"으로 페이지 이동
"""

import os
import csv
import tkinter as tk
from tkinter import font as tkfont
from tkinter import messagebox
from PIL import Image, ImageTk

COMPARE_DIR = r"D:\Hanium_Bike_AI\segmentation_crack\_elongated_review"
MANIFEST_PATH = os.path.join(COMPARE_DIR, "manifest.csv")
DECISIONS_PATH = os.path.join(COMPARE_DIR, "review_decisions.csv")

GRID_COLS = 8
GRID_ROWS = 4
PAGE_SIZE = GRID_COLS * GRID_ROWS
THUMB_SIZE = 130

LABEL_COLOR = {
    None: "#555555",
    "linear": "#2ecc71",
    "alligator": "#e67e22",
    "exclude": "#e74c3c",
}
SELECT_COLOR = "#3498db"
LABEL_TEXT = {
    None: "미분류",
    "linear": "선형",
    "alligator": "거북등",
    "exclude": "제외",
}


def load_filenames():
    filenames = []
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            filenames.append(row["review_filename"])
    return filenames


def load_decisions():
    decisions = {}
    if os.path.exists(DECISIONS_PATH):
        with open(DECISIONS_PATH, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) == 2:
                    decisions[row[0]] = row[1] if row[1] != "None" else None
    return decisions


def save_decisions(decisions):
    with open(DECISIONS_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for fname, state in decisions.items():
            writer.writerow([fname, state])


class ReviewApp:
    def __init__(self, root):
        self.root = root
        self.root.title("crack 라벨 검수 도구 (elongated_normal 1147개 재검토)")

        # 창을 화면에 꽉 채우기 (Windows에서 최대화)
        try:
            self.root.state("zoomed")
        except tk.TclError:
            self.root.attributes("-zoomed", True)

        self.filenames = load_filenames()
        self.decisions = load_decisions()
        self.selected = set()
        self.page = 0
        self.total_pages = max(1, (len(self.filenames) + PAGE_SIZE - 1) // PAGE_SIZE)

        self.photo_refs = []
        self.cell_widgets = {}
        self.thumb_size = THUMB_SIZE  # 창 크기에 따라 동적으로 갱신됨

        top = tk.Frame(root)
        top.pack(fill="x")
        self.status_label = tk.Label(top, font=tkfont.Font(size=12))
        self.status_label.pack(side="left", padx=10, pady=5)

        nav = tk.Frame(root)
        nav.pack(fill="x")
        tk.Button(nav, text="<< 이전 32장", command=self.prev_page).pack(side="left", padx=5)
        tk.Button(nav, text="다음 32장 >>", command=self.next_page).pack(side="left", padx=5)
        tk.Button(nav, text="전체 선택", command=self.select_all).pack(side="left", padx=5)
        tk.Button(nav, text="선택 해제", command=self.deselect_all).pack(side="left", padx=5)
        tk.Button(nav, text="[전체] 미분류 -> 제외 처리", bg="#c0392b", fg="white",
                  command=self.exclude_all_unclassified).pack(side="left", padx=15)

        action_bar = tk.Frame(root, bg="#222222")
        action_bar.pack(fill="x", pady=4)
        tk.Label(action_bar, text="선택된 사진에 적용:", bg="#222222", fg="white",
                 font=tkfont.Font(size=11)).pack(side="left", padx=10)
        tk.Button(action_bar, text="선형 (L)", bg=LABEL_COLOR["linear"], fg="white",
                  font=tkfont.Font(size=12, weight="bold"),
                  command=lambda: self.apply_label("linear")).pack(side="left", padx=8, pady=6)
        tk.Button(action_bar, text="거북등 (A)", bg=LABEL_COLOR["alligator"], fg="white",
                  font=tkfont.Font(size=12, weight="bold"),
                  command=lambda: self.apply_label("alligator")).pack(side="left", padx=8, pady=6)
        tk.Button(action_bar, text="제외 (X)", bg=LABEL_COLOR["exclude"], fg="white",
                  font=tkfont.Font(size=12, weight="bold"),
                  command=lambda: self.apply_label("exclude")).pack(side="left", padx=8, pady=6)
        tk.Button(action_bar, text="미분류로 되돌리기",
                  command=lambda: self.apply_label(None)).pack(side="left", padx=8, pady=6)

        self.grid_frame = tk.Frame(root)
        self.grid_frame.pack(padx=5, pady=5, fill="both", expand=True)
        for c in range(GRID_COLS):
            self.grid_frame.columnconfigure(c, weight=1)
        for r in range(GRID_ROWS):
            self.grid_frame.rowconfigure(r, weight=1)

        root.bind("l", lambda e: self.apply_label("linear"))
        root.bind("a", lambda e: self.apply_label("alligator"))
        root.bind("x", lambda e: self.apply_label("exclude"))

        self._resize_job = None
        self.grid_frame.bind("<Configure>", self.on_resize)

        self.render_page()

    def on_resize(self, event):
        # 드래그로 창 크기를 바꾸는 동안 매 픽셀마다 다시 그리면 느려지므로
        # 짧은 지연 후 한 번만 다시 그리도록 디바운스 처리
        if self._resize_job is not None:
            self.root.after_cancel(self._resize_job)
        self._resize_job = self.root.after(200, self.recompute_thumb_size)

    def recompute_thumb_size(self):
        self._resize_job = None
        w = self.grid_frame.winfo_width()
        h = self.grid_frame.winfo_height()
        if w <= 1 or h <= 1:
            return

        new_size = max(60, min((w // GRID_COLS) - 12, (h // GRID_ROWS) - 12))
        if abs(new_size - self.thumb_size) >= 8:
            self.thumb_size = new_size
            self.render_page()

    def get_page_filenames(self):
        start = self.page * PAGE_SIZE
        end = start + PAGE_SIZE
        return self.filenames[start:end]

    def find_image_path(self, fname):
        candidate = os.path.join(COMPARE_DIR, fname)
        if os.path.exists(candidate):
            return candidate
        return None

    def render_page(self):
        for widget in self.grid_frame.winfo_children():
            widget.destroy()
        self.photo_refs.clear()
        self.cell_widgets.clear()

        page_files = self.get_page_filenames()

        for idx, fname in enumerate(page_files):
            row = idx // GRID_COLS
            col = idx % GRID_COLS

            cell = tk.Frame(self.grid_frame, bd=0, highlightthickness=4)
            cell.grid(row=row, column=col, padx=2, pady=2, sticky="nsew")

            img_path = self.find_image_path(fname)
            if img_path:
                try:
                    im = Image.open(img_path)
                    im.thumbnail((self.thumb_size, self.thumb_size))
                    photo = ImageTk.PhotoImage(im)
                    self.photo_refs.append(photo)
                    btn = tk.Label(cell, image=photo)
                    btn.pack()
                except Exception:
                    btn = tk.Label(cell, text=f"로드 실패\n{fname}", width=16, height=8)
                    btn.pack()
            else:
                btn = tk.Label(cell, text=f"파일 없음\n{fname}", width=16, height=8)
                btn.pack()

            btn.bind("<Button-1>", lambda e, f=fname: self.toggle_select(f))
            cell.bind("<Button-1>", lambda e, f=fname: self.toggle_select(f))

            self.cell_widgets[fname] = cell
            self.update_cell_border(fname)

        self.update_status()

    def update_cell_border(self, fname):
        cell = self.cell_widgets.get(fname)
        if cell is None:
            return
        if fname in self.selected:
            cell.config(highlightbackground=SELECT_COLOR, highlightcolor=SELECT_COLOR)
        else:
            state = self.decisions.get(fname)
            cell.config(highlightbackground=LABEL_COLOR[state], highlightcolor=LABEL_COLOR[state])

    def toggle_select(self, fname):
        if fname in self.selected:
            self.selected.remove(fname)
        else:
            self.selected.add(fname)
        self.update_cell_border(fname)
        self.update_status()

    def select_all(self):
        for fname in self.get_page_filenames():
            self.selected.add(fname)
            self.update_cell_border(fname)
        self.update_status()

    def deselect_all(self):
        for fname in list(self.selected):
            self.selected.discard(fname)
            self.update_cell_border(fname)
        self.update_status()

    def exclude_all_unclassified(self):
        unclassified = [f for f in self.filenames if self.decisions.get(f) is None]
        if not unclassified:
            messagebox.showinfo("알림", "이미 모든 항목이 분류되어 있습니다.")
            return

        confirm = messagebox.askyesno(
            "확인",
            f"아직 분류 안 된 {len(unclassified)}개 항목을 전부 '제외'로 처리합니다.\n"
            "되돌리려면 review_decisions.csv를 직접 수정해야 합니다.\n계속할까요?"
        )
        if not confirm:
            return

        for fname in unclassified:
            self.decisions[fname] = "exclude"
        save_decisions(self.decisions)
        self.render_page()
        messagebox.showinfo("완료", f"{len(unclassified)}개 항목을 제외 처리했습니다.")

    def apply_label(self, label):
        if not self.selected:
            return
        for fname in self.selected:
            self.decisions[fname] = label
        self.selected.clear()
        save_decisions(self.decisions)
        self.render_page()

    def update_status(self):
        done = sum(1 for v in self.decisions.values() if v is not None)
        total = len(self.filenames)
        n_selected = len(self.selected)
        self.status_label.config(
            text=(f"페이지 {self.page + 1}/{self.total_pages}   |   "
                  f"분류 완료: {done}/{total}   |   현재 선택: {n_selected}장")
        )

    def next_page(self):
        if self.page < self.total_pages - 1:
            self.selected.clear()
            self.page += 1
            self.render_page()

    def prev_page(self):
        if self.page > 0:
            self.selected.clear()
            self.page -= 1
            self.render_page()


if __name__ == "__main__":
    root = tk.Tk()
    app = ReviewApp(root)
    root.mainloop()
