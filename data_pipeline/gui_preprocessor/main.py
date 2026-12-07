import sys
import os
from pathlib import Path

from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtWidgets import (
    QApplication,
    QWidget,
    QLabel,
    QPushButton,
    QFileDialog,
    QLineEdit,
    QTextEdit,
    QProgressBar,
    QVBoxLayout,
    QHBoxLayout,
    QGroupBox,
    QCheckBox,
    QSpinBox,
    QComboBox,
    QMessageBox,
    QRadioButton
)

from preprocess_core import process_split_dataset, process_raw_dataset_with_auto_split
from check_yolo_preview import create_preview_images


# ============================================================
# 1. 백그라운드 전처리 Worker
# ============================================================

class PreprocessWorker(QThread):
    """
    전처리 작업을 백그라운드에서 실행하는 QThread 클래스입니다.

    이유:
    - 이미지 전처리는 오래 걸립니다.
    - 메인 UI 스레드에서 실행하면 GUI가 멈춥니다.
    - 따라서 QThread로 분리합니다.
    """

    log_signal = pyqtSignal(str)
    progress_signal = pyqtSignal(int)
    finished_signal = pyqtSignal(dict)
    error_signal = pyqtSignal(str)

    def __init__(
        self,
        input_root,
        output_root,
        config_path,
        crop_size,
        splits,
        max_per_class,
        input_mode,
        save_yolo,
        save_coco
    ):
        super().__init__()

        self.input_root = input_root
        self.output_root = output_root
        self.config_path = config_path
        self.crop_size = crop_size
        self.splits = splits
        self.max_per_class = max_per_class
        self.input_mode = input_mode
        self.save_yolo = save_yolo
        self.save_coco = save_coco

    def update_progress(self, current, total):
        if total <= 0:
            return

        percent = int((current / total) * 100)
        self.progress_signal.emit(percent)


    def run(self):
        """
        실제 전처리 실행 부분입니다.
        """
        try:
            self.log_signal.emit("[INFO] 전처리를 시작합니다.")
            self.log_signal.emit(f"[INFO] 입력 폴더: {self.input_root}")
            self.log_signal.emit(f"[INFO] 출력 폴더: {self.output_root}")
            self.log_signal.emit(f"[INFO] crop 크기: {self.crop_size}")
            self.log_signal.emit(f"[INFO] 처리 split: {self.splits}")

            if self.max_per_class is None:
                self.log_signal.emit("[INFO] 처리 모드: 전체 처리")
            else:
                self.log_signal.emit(f"[INFO] 테스트 모드: 클래스당 {self.max_per_class}장 처리")

            
            if self.input_mode == "split":
                self.log_signal.emit("[INFO] 입력 방식: 기존 train/val/test 구조 유지")

                result = process_split_dataset(
                    input_root=self.input_root,
                    output_root=self.output_root,
                    config_path=self.config_path,
                    crop_size=self.crop_size,
                    splits=self.splits,
                    preview_every=10,
                    max_per_class=self.max_per_class,
                    save_yolo=self.save_yolo,
                    save_coco=self.save_coco,
                    progress_callback=self.update_progress
                )

            elif self.input_mode == "raw":
                self.log_signal.emit("[INFO] 입력 방식: 원본 클래스별 폴더 7:2:1 자동 분할")
                self.log_signal.emit("[INFO] 자동 분할 비율: train 70%, val 20%, test 10%")
                self.log_signal.emit("[INFO] random seed: 42")

                result = process_raw_dataset_with_auto_split(
                    input_root=self.input_root,
                    output_root=self.output_root,
                    config_path=self.config_path,
                    crop_size=self.crop_size,
                    preview_every=10,
                    max_per_class=self.max_per_class,
                    seed=42,
                    save_yolo=self.save_yolo,
                    save_coco=self.save_coco,
                    progress_callback=self.update_progress
                )

            else:
                raise ValueError(f"지원하지 않는 입력 방식입니다: {self.input_mode}")



            self.log_signal.emit("[DONE] 전처리 완료")
            self.finished_signal.emit(result)

        except Exception as e:
            self.error_signal.emit(str(e))


# ============================================================
# 2. 메인 GUI
# ============================================================

class MainWindow(QWidget):
    """
    PyQt5 기반 이미지 전처리 GUI 메인 화면입니다.
    """

    def __init__(self):
        super().__init__()

        self.setWindowTitle("AI Hub 자전거도로 이상 데이터 전처리 GUI")
        self.setMinimumSize(900, 650)

        self.base_dir = Path("D:/Hanium_Bike_AI")
        self.default_input_root = self.base_dir / "04_split"
        self.default_output_root = self.base_dir / "05_datasets" / "YOLO_GUI_640_TEST_30"
        self.config_path = self.base_dir / "03_scripts" / "gui_preprocessor" / "class_map.json"

        self.worker = None

        self.init_ui()

    # --------------------------------------------------------
    # UI 생성
    # --------------------------------------------------------

    def init_ui(self):
        main_layout = QVBoxLayout()

        # =========================
        # 입력/출력 폴더 설정
        # =========================
        path_group = QGroupBox("1. 입력 / 출력 폴더 설정")
        path_layout = QVBoxLayout()

        input_layout = QHBoxLayout()
        self.input_edit = QLineEdit(str(self.default_input_root))
        input_btn = QPushButton("입력 폴더 선택")
        input_btn.clicked.connect(self.select_input_folder)

        input_layout.addWidget(QLabel("입력 폴더"))
        input_layout.addWidget(self.input_edit)
        input_layout.addWidget(input_btn)

        output_layout = QHBoxLayout()
        self.output_edit = QLineEdit(str(self.default_output_root))
        output_btn = QPushButton("출력 폴더 선택")
        output_btn.clicked.connect(self.select_output_folder)

        output_layout.addWidget(QLabel("출력 폴더"))
        output_layout.addWidget(self.output_edit)
        output_layout.addWidget(output_btn)

        path_layout.addLayout(input_layout)
        path_layout.addLayout(output_layout)

        path_group.setLayout(path_layout)

        # =========================
        # 처리 옵션
        # =========================
        option_group = QGroupBox("2. 전처리 옵션")
        option_layout = QVBoxLayout()

        # 데이터 구조 선택
        input_mode_layout = QHBoxLayout()

        self.split_mode_radio = QRadioButton("기존 train/val/test 구조 유지")
        self.raw_mode_radio = QRadioButton("원본 클래스별 폴더 7:2:1 자동 분할")

        self.split_mode_radio.setChecked(True)

        input_mode_layout.addWidget(QLabel("데이터 구조 :"))
        input_mode_layout.addWidget(self.split_mode_radio)
        input_mode_layout.addWidget(self.raw_mode_radio)
        input_mode_layout.addStretch()



        crop_layout = QHBoxLayout()
        self.crop_combo = QComboBox()
        self.crop_combo.addItem("YOLOv8 / RT-DETR - 640x640", 640)
        self.crop_combo.addItem("EfficientDet-d3 - 896x896", 896)

        crop_layout.addWidget(QLabel("이미지 크기"))
        crop_layout.addWidget(self.crop_combo)
        crop_layout.addStretch()

                # 출력 라벨 형식 선택
        format_layout = QHBoxLayout()

        self.yolo_check = QCheckBox("YOLO txt 생성")
        self.coco_check = QCheckBox("COCO json 생성")

        self.yolo_check.setChecked(True)
        self.coco_check.setChecked(True)

        self.yolo_check.stateChanged.connect(self.update_preview_button_state)

        format_layout.addWidget(QLabel("출력 형식 :"))
        format_layout.addWidget(self.yolo_check)
        format_layout.addWidget(self.coco_check)
        format_layout.addStretch()



        split_layout = QHBoxLayout()
        self.train_check = QCheckBox("train")
        self.val_check = QCheckBox("val")
        self.test_check = QCheckBox("test")

        # 기본은 test만 선택
        self.train_check.setChecked(False)
        self.val_check.setChecked(False)
        self.test_check.setChecked(True)

        split_layout.addWidget(QLabel("처리 split : "))
        split_layout.addWidget(self.train_check)
        split_layout.addWidget(self.val_check)
        split_layout.addWidget(self.test_check)
        split_layout.addStretch()

        # 테스트 모드 체크박스 줄
        test_mode_check_layout = QHBoxLayout()
        self.test_mode_check = QCheckBox("테스트 모드 사용")
        self.test_mode_check.setChecked(True)

        test_mode_check_layout.addWidget(self.test_mode_check)
        test_mode_check_layout.addStretch()

        # 클래스당 처리 개수 줄
        max_per_class_layout = QHBoxLayout()

        self.max_per_class_spin = QSpinBox()
        self.max_per_class_spin.setMinimum(1)
        self.max_per_class_spin.setMaximum(100000)
        self.max_per_class_spin.setValue(30)

        max_per_class_layout.addWidget(QLabel("클래스당 처리 개수 :"))
        max_per_class_layout.addWidget(self.max_per_class_spin)
        max_per_class_layout.addStretch()


        option_layout.addLayout(input_mode_layout)
        option_layout.addLayout(crop_layout)
        option_layout.addLayout(format_layout)
        option_layout.addLayout(split_layout)
        option_layout.addLayout(test_mode_check_layout)
        option_layout.addLayout(max_per_class_layout)



        option_group.setLayout(option_layout)

        # =========================
        # 실행 영역
        # =========================
        run_group = QGroupBox("3. 실행")
        run_layout = QVBoxLayout()

        button_layout = QHBoxLayout()

        self.run_btn = QPushButton("전처리 실행")
        self.run_btn.clicked.connect(self.run_preprocess)

        self.preview_btn = QPushButton("bbox 미리보기 생성")
        self.preview_btn.clicked.connect(self.create_bbox_preview)
        self.preview_btn.setEnabled(True)

        self.open_output_btn = QPushButton("결과 폴더 열기")
        self.open_output_btn.clicked.connect(self.open_output_folder)

        button_layout.addWidget(self.run_btn)
        button_layout.addWidget(self.preview_btn)
        button_layout.addWidget(self.open_output_btn)
        button_layout.addStretch()

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)

        run_layout.addLayout(button_layout)
        run_layout.addWidget(self.progress_bar)

        run_group.setLayout(run_layout)

        # =========================
        # 로그창
        # =========================
        log_group = QGroupBox("4. 로그")
        log_layout = QVBoxLayout()

        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)

        log_layout.addWidget(self.log_text)
        log_group.setLayout(log_layout)

        # =========================
        # 메인 레이아웃 결합
        # =========================
        main_layout.addWidget(path_group)
        main_layout.addWidget(option_group)
        main_layout.addWidget(run_group)
        main_layout.addWidget(log_group)

        self.setLayout(main_layout)

    # --------------------------------------------------------
    # 폴더 선택
    # --------------------------------------------------------

    def select_input_folder(self):
        folder = QFileDialog.getExistingDirectory(
            self,
            "입력 폴더 선택",
            str(self.default_input_root)
        )

        if folder:
            self.input_edit.setText(folder)

    def select_output_folder(self):
        folder = QFileDialog.getExistingDirectory(
            self,
            "출력 폴더 선택",
            str(self.base_dir / "05_datasets")
        )

        if folder:
            self.output_edit.setText(folder)

    # --------------------------------------------------------
    # 로그 출력
    # --------------------------------------------------------

    def add_log(self, message):
        self.log_text.append(message)
        self.log_text.verticalScrollBar().setValue(
            self.log_text.verticalScrollBar().maximum()
        )

     # --------------------------------------------------------
    # 진행률 표시
    # --------------------------------------------------------

    def update_progress_bar(self, percent):
        self.progress_bar.setValue(percent)



        # --------------------------------------------------------
    # 출력 폴더 중복 방지용 새 폴더명 생성
    # --------------------------------------------------------

    def make_unique_output_folder(self, output_root):
        """
        출력 폴더가 이미 존재할 경우,
        뒤에 _1, _2, _3 ... 을 붙여 새 폴더명을 생성합니다.

        예:
        TEST_640_30
        TEST_640_30_1
        TEST_640_30_2
        """
        output_root = Path(output_root)

        if not output_root.exists():
            return output_root

        parent_dir = output_root.parent
        base_name = output_root.name

        index = 1

        while True:
            new_output_root = parent_dir / f"{base_name}_{index}"

            if not new_output_root.exists():
                return new_output_root

            index += 1


    # --------------------------------------------------------
    # 옵션 가져오기
    # --------------------------------------------------------

    def get_selected_splits(self):
        splits = []

        if self.train_check.isChecked():
            splits.append("train")

        if self.val_check.isChecked():
            splits.append("val")

        if self.test_check.isChecked():
            splits.append("test")

        return tuple(splits)

    # --------------------------------------------------------
    # 실행 전 검증
    # --------------------------------------------------------

    def validate_inputs(self):
        input_root = Path(self.input_edit.text())
        output_root = Path(self.output_edit.text())

        if not input_root.exists():
            QMessageBox.warning(self, "입력 오류", f"입력 폴더가 존재하지 않습니다.\n{input_root}")
            return False

        if not self.config_path.exists():
            QMessageBox.warning(self, "설정 오류", f"class_map.json 파일이 없습니다.\n{self.config_path}")
            return False

        splits = self.get_selected_splits()

        if not splits:
            QMessageBox.warning(self, "옵션 오류", "처리할 split을 최소 1개 이상 선택하세요.")
            return False
        
        if not self.yolo_check.isChecked() and not self.coco_check.isChecked():
            QMessageBox.warning(
                self,
                "출력 형식 오류",
                "YOLO txt 생성 또는 COCO json 생성 중 최소 하나는 선택해야 합니다."
            )
            return False

        
        # 입력 방식에 따라 구조 검증
        if self.split_mode_radio.isChecked():
            # 기존 split 구조: train/val/test 폴더가 있어야 함
            for split in splits:
                split_dir = input_root / split
                if not split_dir.exists():
                    QMessageBox.warning(
                        self,
                        "입력 구조 오류",
                        f"선택한 split 폴더가 없습니다.\n{split_dir}"
                    )
                    return False

        elif self.raw_mode_radio.isChecked():
            # 원본 클래스별 폴더 구조: 00_manhole, 01_pothole ... 가 있어야 함
            required_class_folders = [
                "00_manhole",
                "01_pothole",
                "02_flood_area",
                "03_box",
                "04_water_container",
                "05_kickboard",
                "06_trash_pile"
            ]

            missing_folders = []

            for folder_name in required_class_folders:
                class_dir = input_root / folder_name
                if not class_dir.exists():
                    missing_folders.append(str(class_dir))

            if missing_folders:
                QMessageBox.warning(
                    self,
                    "입력 구조 오류",
                    "원본 클래스별 폴더가 일부 없습니다.\n\n" + "\n".join(missing_folders[:5])
                )
                return False


        # 출력 폴더가 이미 있어도 여기서는 막지 않습니다.
        # 실제 실행 시 run_preprocess()에서 자동으로 새 폴더명을 생성합니다.

        return True


    # --------------------------------------------------------
    # YOLO 체크 상태에 따라 미리보기 버튼 활성화/비활성화
    # --------------------------------------------------------

    def update_preview_button_state(self):
        if self.yolo_check.isChecked():
            self.preview_btn.setEnabled(True)
        else:
            self.preview_btn.setEnabled(False)
            self.add_log("[INFO] YOLO txt 생성이 꺼져 있어 bbox 미리보기 버튼을 비활성화했습니다.")








    # --------------------------------------------------------
    # bbox 미리보기 생성
    # --------------------------------------------------------

    def create_bbox_preview(self):
        if not self.yolo_check.isChecked():
            QMessageBox.warning(
                self,
                "bbox 미리보기 불가",
                "bbox 미리보기는 YOLO txt 라벨을 기준으로 생성됩니다.\n\nYOLO txt 생성을 체크한 뒤 전처리를 실행하세요."
            )
            return

        output_root = Path(self.output_edit.text())

        if not output_root.exists():
            QMessageBox.warning(
                self,
                "출력 폴더 없음",
                f"출력 폴더가 존재하지 않습니다.\n먼저 전처리를 실행하세요.\n\n{output_root}"
            )
            return

        splits = self.get_selected_splits()

        if not splits:
            QMessageBox.warning(
                self,
                "split 선택 오류",
                "bbox 미리보기를 생성할 split을 최소 1개 이상 선택하세요."
            )
            return

        self.add_log("")
        self.add_log("========================================")
        self.add_log("bbox 미리보기 생성 시작")
        self.add_log("========================================")

        total_success = 0
        total_error = 0
        last_output_dir = None

        try:
            for split in splits:
                result = create_preview_images(
                    dataset_root=output_root,
                    split=split,
                    sample_count=30
                )

                total_success += result["success_count"]
                total_error += result["error_count"]
                last_output_dir = result["output_dir"]

                self.add_log(f"[INFO] split: {split}")
                self.add_log(f"[INFO] 미리보기 출력 폴더: {result['output_dir']}")
                self.add_log(f"[INFO] 성공 수: {result['success_count']}")
                self.add_log(f"[INFO] 오류 수: {result['error_count']}")

                if result["errors"]:
                    self.add_log("[미리보기 오류 목록]")
                    for error in result["errors"]:
                        self.add_log(error)

            QMessageBox.information(
                self,
                "bbox 미리보기 완료",
                f"bbox 미리보기 생성이 완료되었습니다.\n\n성공 수: {total_success}\n오류 수: {total_error}"
            )

            preview_root = output_root / "preview_bbox"

            if preview_root.exists():
                os.startfile(preview_root)
            elif last_output_dir is not None:
                os.startfile(last_output_dir)

        except Exception as e:
            self.add_log("[ERROR] " + str(e))
            QMessageBox.critical(
                self,
                "bbox 미리보기 오류",
                str(e)
            )





    # --------------------------------------------------------
    # 전처리 실행
    # --------------------------------------------------------

    def run_preprocess(self):
        if not self.validate_inputs():
            return

        input_root = Path(self.input_edit.text())
        output_root = Path(self.output_edit.text())

        # 출력 폴더가 이미 있으면 자동으로 새 폴더명 생성
        unique_output_root = self.make_unique_output_folder(output_root)

        if unique_output_root != output_root:
            self.output_edit.setText(str(unique_output_root))
            output_root = unique_output_root

            QMessageBox.information(
                self,
                "출력 폴더 자동 변경",
                f"기존 출력 폴더가 이미 존재하여 새 폴더로 변경했습니다.\n\n{output_root}"
            )

        crop_size = self.crop_combo.currentData()
        splits = self.get_selected_splits()

        save_yolo = self.yolo_check.isChecked()
        save_coco = self.coco_check.isChecked()


        if self.split_mode_radio.isChecked():
            input_mode = "split"
        else:
            input_mode = "raw"




        if self.test_mode_check.isChecked():
            max_per_class = self.max_per_class_spin.value()
        else:
            max_per_class = None

            reply = QMessageBox.question(
                self,
                "전체 처리 확인",
                "테스트 모드가 꺼져 있습니다.\n전체 데이터를 처리하면 매우 오래 걸릴 수 있습니다.\n\n계속 진행할까요?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No
            )

            if reply == QMessageBox.No:
                return

        self.log_text.clear()
        self.add_log("========================================")
        self.add_log("전처리 실행")
        self.add_log("========================================")

        self.run_btn.setEnabled(False)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(True)

        self.worker = PreprocessWorker(
            input_root=input_root,
            output_root=output_root,
            config_path=self.config_path,
            crop_size=crop_size,
            splits=splits,
            max_per_class=max_per_class,
            input_mode=input_mode,
            save_yolo=save_yolo,
            save_coco=save_coco
        )

        self.worker.log_signal.connect(self.add_log)
        self.worker.progress_signal.connect(self.update_progress_bar)
        self.worker.finished_signal.connect(self.on_finished)
        self.worker.error_signal.connect(self.on_error)

        self.worker.start()

    # --------------------------------------------------------
    # 완료 처리
    # --------------------------------------------------------

    def on_finished(self, result):
        self.progress_bar.setValue(100)
        self.progress_bar.setVisible(False)
        self.run_btn.setEnabled(True)

        errors = result.get("errors", [])
        warnings = result.get("warnings", [])

        self.add_log("")
        self.add_log("========================================")
        self.add_log("전처리 완료")
        self.add_log("========================================")
        self.add_log(f"data.yaml: {result.get('data_yaml')}")
        self.add_log(f"리포트: {result.get('report_path')}")
        self.add_log(f"오류 수: {len(errors)}")
        self.add_log(f"경고 수: {len(warnings)}")

        coco_paths = result.get("coco_paths", {})
        if coco_paths:
            self.add_log("[COCO JSON]")
            for split_name, coco_path in coco_paths.items():
                self.add_log(f"{split_name}: {coco_path}")

        QMessageBox.information(
            self,
            "완료",
            f"전처리가 완료되었습니다.\n\n오류 수: {len(errors)}\n경고 수: {len(warnings)}"
        )

        self.open_output_folder()

    # --------------------------------------------------------
    # 오류 처리
    # --------------------------------------------------------

    def on_error(self, error_message):
        self.progress_bar.setVisible(False)
        self.run_btn.setEnabled(True)

        self.add_log("[ERROR] " + error_message)

        QMessageBox.critical(
            self,
            "오류 발생",
            error_message
        )

    # --------------------------------------------------------
    # 결과 폴더 열기
    # --------------------------------------------------------

    def open_output_folder(self):
        output_root = Path(self.output_edit.text())

        if output_root.exists():
            os.startfile(output_root)
        else:
            QMessageBox.warning(
                self,
                "폴더 없음",
                f"출력 폴더가 존재하지 않습니다.\n{output_root}"
            )


# ============================================================
# 3. 프로그램 실행
# ============================================================

if __name__ == "__main__":
    app = QApplication(sys.argv)

    window = MainWindow()
    window.show()

    sys.exit(app.exec_())