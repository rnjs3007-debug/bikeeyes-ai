"""
YOLO Image-Label Selector GUI

기능 요약
- 이미지 폴더, 라벨 폴더, 저장 폴더를 각각 선택
- 이미지 한 장씩 미리보기
- ← / → 방향키로 이전/다음 이미지 이동
- Enter 또는 선택 버튼으로 현재 이미지 선택/해제
- S 또는 '이미지+라벨 복사' 버튼으로 선택 이미지와 같은 이름의 YOLO .txt 라벨 복사
- 원본 이미지/라벨은 삭제하지 않고 그대로 보존
- 저장 폴더 안에 images, labels 폴더 자동 생성
- 라벨 파일이 없으면 복사하지 않고 경고 및 missing_labels.txt 로그 기록
- 이미 저장된 파일은 덮어쓰지 않고 건너뜀
- 최근 선택한 경로를 config.json에 저장하여 다음 실행 시 자동 복원

필요 패키지
- Python 3.x
- Pillow
  설치: pip install pillow
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import List, Optional

import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk


APP_TITLE = "YOLO 이미지-라벨 선별 복사 GUI"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CONFIG_FILE = Path(__file__).with_name("selector_config.json")


class YoloImageLabelSelector:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1200x850")
        self.root.minsize(900, 650)

        self.image_dir: Optional[Path] = None
        self.label_dir: Optional[Path] = None
        self.output_dir: Optional[Path] = None

        self.image_files: List[Path] = []
        self.current_index: int = 0
        self.selected_files: set[Path] = set()
        self.copied_count: int = 0

        self.current_tk_image = None

        self._build_ui()
        self._bind_keys()
        self._load_config()
        self._refresh_path_labels()
        self._load_images_if_possible()

    # -----------------------------
    # UI 구성
    # -----------------------------
    def _build_ui(self) -> None:
        top_frame = tk.Frame(self.root, padx=10, pady=8)
        top_frame.pack(fill=tk.X)

        self.btn_image_dir = tk.Button(
            top_frame,
            text="이미지 폴더 선택",
            width=18,
            command=self.select_image_dir,
        )
        self.btn_image_dir.grid(row=0, column=0, padx=4, pady=3, sticky="w")
        self.lbl_image_dir = tk.Label(top_frame, text="이미지 폴더: 미선택", anchor="w")
        self.lbl_image_dir.grid(row=0, column=1, padx=4, pady=3, sticky="ew")

        self.btn_label_dir = tk.Button(
            top_frame,
            text="라벨 폴더 선택",
            width=18,
            command=self.select_label_dir,
        )
        self.btn_label_dir.grid(row=1, column=0, padx=4, pady=3, sticky="w")
        self.lbl_label_dir = tk.Label(top_frame, text="라벨 폴더: 미선택", anchor="w")
        self.lbl_label_dir.grid(row=1, column=1, padx=4, pady=3, sticky="ew")

        self.btn_output_dir = tk.Button(
            top_frame,
            text="저장 폴더 선택",
            width=18,
            command=self.select_output_dir,
        )
        self.btn_output_dir.grid(row=2, column=0, padx=4, pady=3, sticky="w")
        self.lbl_output_dir = tk.Label(top_frame, text="저장 폴더: 미선택", anchor="w")
        self.lbl_output_dir.grid(row=2, column=1, padx=4, pady=3, sticky="ew")

        top_frame.columnconfigure(1, weight=1)

        info_frame = tk.Frame(self.root, padx=10, pady=4)
        info_frame.pack(fill=tk.X)

        self.lbl_file_info = tk.Label(
            info_frame,
            text="현재 파일: -",
            anchor="w",
            font=("맑은 고딕", 11),
        )
        self.lbl_file_info.pack(fill=tk.X)

        self.lbl_status = tk.Label(
            info_frame,
            text="상태: 이미지 폴더를 선택하세요.",
            anchor="w",
            font=("맑은 고딕", 10),
        )
        self.lbl_status.pack(fill=tk.X)

        # 이미지 표시 영역
        self.image_frame = tk.Frame(self.root, bg="#222222", padx=10, pady=10)
        self.image_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        self.image_label = tk.Label(
            self.image_frame,
            text="이미지가 표시됩니다.",
            bg="#222222",
            fg="white",
            font=("맑은 고딕", 16),
        )
        self.image_label.pack(fill=tk.BOTH, expand=True)
        self.image_label.bind("<Configure>", lambda event: self.show_current_image())

        control_frame = tk.Frame(self.root, padx=10, pady=10)
        control_frame.pack(fill=tk.X)

        self.btn_prev = tk.Button(control_frame, text="← 이전", width=14, command=self.prev_image)
        self.btn_prev.pack(side=tk.LEFT, padx=4)

        self.btn_select = tk.Button(
            control_frame,
            text="선택 / 해제(Enter)",
            width=18,
            command=self.toggle_select_current,
        )
        self.btn_select.pack(side=tk.LEFT, padx=4)

        self.btn_copy = tk.Button(
            control_frame,
            text="이미지+라벨 복사(S)",
            width=20,
            command=self.copy_selected_current,
        )
        self.btn_copy.pack(side=tk.LEFT, padx=4)

        self.btn_next = tk.Button(control_frame, text="다음 →", width=14, command=self.next_image)
        self.btn_next.pack(side=tk.LEFT, padx=4)

        self.btn_reload = tk.Button(
            control_frame,
            text="목록 새로고침",
            width=14,
            command=self.reload_images,
        )
        self.btn_reload.pack(side=tk.LEFT, padx=4)

        self.lbl_shortcut = tk.Label(
            control_frame,
            text="단축키: ← 이전 / → 다음 / Enter 선택 / S 복사 / Space 선택해제",
            anchor="e",
        )
        self.lbl_shortcut.pack(side=tk.RIGHT, padx=4)

    def _bind_keys(self) -> None:
        self.root.bind("<Left>", lambda event: self.prev_image())
        self.root.bind("<Right>", lambda event: self.next_image())
        self.root.bind("<Return>", lambda event: self.toggle_select_current())
        self.root.bind("s", lambda event: self.copy_selected_current())
        self.root.bind("S", lambda event: self.copy_selected_current())
        self.root.bind("<space>", lambda event: self.unselect_current())

    # -----------------------------
    # 경로 선택 / 저장
    # -----------------------------
    def select_image_dir(self) -> None:
        path = filedialog.askdirectory(title="이미지 폴더 선택")
        if path:
            self.image_dir = Path(path)
            self.current_index = 0
            self.selected_files.clear()
            self._save_config()
            self._refresh_path_labels()
            self.reload_images()

    def select_label_dir(self) -> None:
        path = filedialog.askdirectory(title="라벨 폴더 선택")
        if path:
            self.label_dir = Path(path)
            self._save_config()
            self._refresh_path_labels()
            self.update_status()

    def select_output_dir(self) -> None:
        path = filedialog.askdirectory(title="저장 폴더 선택")
        if path:
            self.output_dir = Path(path)
            self._save_config()
            self._refresh_path_labels()
            self.update_status()

    def _refresh_path_labels(self) -> None:
        self.lbl_image_dir.config(text=f"이미지 폴더: {self.image_dir if self.image_dir else '미선택'}")
        self.lbl_label_dir.config(text=f"라벨 폴더: {self.label_dir if self.label_dir else '미선택'}")
        self.lbl_output_dir.config(text=f"저장 폴더: {self.output_dir if self.output_dir else '미선택'}")

    def _load_config(self) -> None:
        if not CONFIG_FILE.exists():
            return
        try:
            data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
            image_dir = data.get("image_dir")
            label_dir = data.get("label_dir")
            output_dir = data.get("output_dir")

            if image_dir and Path(image_dir).exists():
                self.image_dir = Path(image_dir)
            if label_dir and Path(label_dir).exists():
                self.label_dir = Path(label_dir)
            if output_dir:
                self.output_dir = Path(output_dir)
        except Exception:
            # config 손상 시 프로그램 실행 자체는 막지 않음
            pass

    def _save_config(self) -> None:
        data = {
            "image_dir": str(self.image_dir) if self.image_dir else "",
            "label_dir": str(self.label_dir) if self.label_dir else "",
            "output_dir": str(self.output_dir) if self.output_dir else "",
        }
        CONFIG_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    # -----------------------------
    # 이미지 목록 / 표시
    # -----------------------------
    def _load_images_if_possible(self) -> None:
        if self.image_dir and self.image_dir.exists():
            self.reload_images()

    def reload_images(self) -> None:
        if not self.image_dir or not self.image_dir.exists():
            self.image_files = []
            self.current_index = 0
            self.image_label.config(image="", text="이미지 폴더를 선택하세요.")
            self.update_status("이미지 폴더가 선택되지 않았습니다.")
            return

        self.image_files = sorted(
            [p for p in self.image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
        )
        self.current_index = min(self.current_index, max(0, len(self.image_files) - 1))

        if not self.image_files:
            self.image_label.config(image="", text="이미지 파일이 없습니다.")
            self.update_status("선택한 이미지 폴더에 지원되는 이미지 파일이 없습니다.")
            return

        self.show_current_image()
        self.update_status("이미지 목록을 불러왔습니다.")

    def show_current_image(self) -> None:
        if not self.image_files:
            return

        image_path = self.current_image_path()
        if image_path is None:
            return

        try:
            img = Image.open(image_path)
            img.thumbnail(self._get_preview_size(), Image.LANCZOS)
            self.current_tk_image = ImageTk.PhotoImage(img)
            self.image_label.config(image=self.current_tk_image, text="")
            self.update_status()
        except Exception as exc:
            self.image_label.config(image="", text=f"이미지를 열 수 없습니다.\n{image_path.name}\n{exc}")
            self.update_status(f"이미지 열기 실패: {image_path.name}")

    def _get_preview_size(self) -> tuple[int, int]:
        width = max(self.image_label.winfo_width() - 20, 400)
        height = max(self.image_label.winfo_height() - 20, 300)
        return width, height

    def current_image_path(self) -> Optional[Path]:
        if not self.image_files:
            return None
        if self.current_index < 0 or self.current_index >= len(self.image_files):
            return None
        return self.image_files[self.current_index]

    def current_label_path(self) -> Optional[Path]:
        image_path = self.current_image_path()
        if image_path is None or self.label_dir is None:
            return None
        return self.label_dir / f"{image_path.stem}.txt"

    # -----------------------------
    # 이동 / 선택 / 복사
    # -----------------------------
    def prev_image(self) -> None:
        if not self.image_files:
            return
        if self.current_index > 0:
            self.current_index -= 1
            self.show_current_image()
        else:
            self.update_status("첫 번째 이미지입니다.")

    def next_image(self) -> None:
        if not self.image_files:
            return
        if self.current_index < len(self.image_files) - 1:
            self.current_index += 1
            self.show_current_image()
        else:
            self.update_status("마지막 이미지입니다.")

    def toggle_select_current(self) -> None:
        image_path = self.current_image_path()
        if image_path is None:
            return

        if image_path in self.selected_files:
            self.selected_files.remove(image_path)
            self.update_status("현재 이미지 선택을 해제했습니다.")
        else:
            self.selected_files.add(image_path)
            self.update_status("현재 이미지를 선택했습니다. S 키 또는 복사 버튼으로 저장하세요.")

    def unselect_current(self) -> None:
        image_path = self.current_image_path()
        if image_path and image_path in self.selected_files:
            self.selected_files.remove(image_path)
            self.update_status("현재 이미지 선택을 해제했습니다.")
        else:
            self.update_status("현재 이미지는 선택 상태가 아닙니다.")

    def copy_selected_current(self) -> None:
        image_path = self.current_image_path()
        if image_path is None:
            messagebox.showwarning("경고", "복사할 이미지가 없습니다.")
            return

        if image_path not in self.selected_files:
            messagebox.showwarning("경고", "먼저 Enter 키 또는 선택 버튼으로 현재 이미지를 선택하세요.")
            return

        if self.label_dir is None or not self.label_dir.exists():
            messagebox.showwarning("경고", "라벨 폴더를 먼저 선택하세요.")
            return

        if self.output_dir is None:
            messagebox.showwarning("경고", "저장 폴더를 먼저 선택하세요.")
            return

        label_path = self.current_label_path()
        if label_path is None or not label_path.exists():
            self._write_missing_label_log(image_path)
            messagebox.showwarning(
                "라벨 파일 없음",
                f"해당 이미지의 라벨 파일이 없습니다.\n\n이미지: {image_path.name}\n필요 라벨: {image_path.stem}.txt\n\n복사하지 않았습니다.",
            )
            self.update_status("라벨 파일이 없어 복사하지 않았습니다.")
            return

        output_images_dir = self.output_dir / "images"
        output_labels_dir = self.output_dir / "labels"
        output_images_dir.mkdir(parents=True, exist_ok=True)
        output_labels_dir.mkdir(parents=True, exist_ok=True)

        dst_image = output_images_dir / image_path.name
        dst_label = output_labels_dir / label_path.name

        if dst_image.exists() or dst_label.exists():
            messagebox.showinfo(
                "중복 파일",
                f"이미 저장 폴더에 같은 파일이 있습니다.\n\n{image_path.name}\n{label_path.name}\n\n덮어쓰지 않고 건너뜁니다.",
            )
            self.selected_files.discard(image_path)
            self.update_status("이미 복사된 파일이라 건너뛰었습니다.")
            self.next_image()
            return

        try:
            shutil.copy2(image_path, dst_image)
            shutil.copy2(label_path, dst_label)
            self.copied_count += 1
            self.selected_files.discard(image_path)
            self.update_status(f"복사 완료: {image_path.name} + {label_path.name}")
            self.next_image()
        except Exception as exc:
            messagebox.showerror("복사 실패", f"파일 복사 중 오류가 발생했습니다.\n\n{exc}")
            self.update_status("복사 실패")

    def _write_missing_label_log(self, image_path: Path) -> None:
        if self.output_dir is None:
            return
        self.output_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.output_dir / "missing_labels.txt"
        label_name = f"{image_path.stem}.txt"
        with log_path.open("a", encoding="utf-8") as f:
            f.write(f"image={image_path} | missing_label={label_name}\n")

    # -----------------------------
    # 상태 표시
    # -----------------------------
    def update_status(self, message: Optional[str] = None) -> None:
        image_path = self.current_image_path()

        if image_path is None:
            self.lbl_file_info.config(text="현재 파일: -")
            self.lbl_status.config(text=f"상태: {message or '이미지 없음'}")
            return

        label_path = self.current_label_path()
        label_status = "라벨 폴더 미선택"
        if label_path is not None:
            label_status = "라벨 있음" if label_path.exists() else "라벨 없음"

        selected_status = "선택됨" if image_path in self.selected_files else "선택 안 됨"
        progress = f"{self.current_index + 1} / {len(self.image_files)}"

        self.lbl_file_info.config(
            text=(
                f"현재 파일: {image_path.name}    |    "
                f"진행: {progress}    |    "
                f"{label_status}    |    "
                f"{selected_status}    |    "
                f"복사 완료: {self.copied_count}개"
            )
        )

        if message is None:
            message = "←/→로 이동, Enter로 선택, S로 이미지+라벨 복사"
        self.lbl_status.config(text=f"상태: {message}")


def main() -> None:
    root = tk.Tk()
    app = YoloImageLabelSelector(root)
    root.mainloop()


if __name__ == "__main__":
    main()
