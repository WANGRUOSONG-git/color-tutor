"""PyQt6 主界面：调色练习室。"""

from pathlib import Path
from typing import Dict

from PIL import Image
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QImage, QPixmap, QColor
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QToolBar, QComboBox, QPushButton, QLabel, QScrollArea,
    QSlider, QTableWidget, QTableWidgetItem, QHeaderView,
    QFileDialog, QMessageBox, QSizePolicy, QDialog, QDockWidget,
)

from engine import load_image, apply_adjustments, random_target
from params import (
    CATEGORIES, PARAMS, ParamDef, default_params, display_value, params_for,
)
from scorer import score_submission


STYLE = """
QMainWindow { background: #fafafa; }
QToolBar { spacing: 6px; padding: 6px; background: #ffffff; border-bottom: 1px solid #e2e2e2; }
QToolBar QLabel { padding: 0 4px; color: #333; }
QComboBox, QPushButton { padding: 5px 10px; border: 1px solid #cfcfcf; border-radius: 5px; background: #fff; color: #222; }
QComboBox QAbstractItemView { background: #ffffff; color: #222222; selection-background-color: #4a83c4; selection-color: #ffffff; border: 1px solid #cfcfcf; }
QComboBox QAbstractItemView::item { color: #222222; min-height: 22px; padding: 3px 6px; }
QPushButton:hover { background: #eef4fb; }
QDockWidget { background: #fff; }
QDockWidget::title { background: #eef1f5; color: #244; font-weight: 500;
                     text-align: center; padding: 5px; border: 1px solid #dcdcdc; }
QScrollArea { background: #fff; }
QTableWidget { background: #fff; alternate-background-color: #f8f9fb; gridline-color: #eee; }
QHeaderView::section { background: #eef1f5; padding: 5px; border: none; border-right: 1px solid #e0e0e0; }
QSlider::groove:horizontal { height: 4px; background: #dcdcdc; border-radius: 2px; }
QSlider::handle:horizontal { width: 13px; height: 13px; margin: -5px 0; border-radius: 6px; background: #4a83c4; }
"""


def pil_to_pixmap(img: Image.Image) -> QPixmap:
    data = img.tobytes("raw", "RGB")
    qim = QImage(data, img.width, img.height, img.width * 3, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qim)


class ImageLabel(QLabel):
    def __init__(self, placeholder: str = "—", min_height: int = 220):
        super().__init__()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(220, min_height)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet("background:#f2f2f2; border:1px solid #dcdcdc; border-radius:6px; color:#999;")
        self._pixmap = None
        self._placeholder = placeholder
        self.setText(placeholder)

    def set_image(self, img):
        if img is None:
            self._pixmap = None
            self.setText(self._placeholder)
            return
        self._pixmap = pil_to_pixmap(img)
        self.setText("")
        self._refresh()

    def _refresh(self):
        if self._pixmap is None:
            return
        self.setPixmap(self._pixmap.scaled(
            self.size(), Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._refresh()


class ScoreDialog(QDialog):
    """提交后弹出的评分窗口。"""

    def __init__(self, result, parent=None):
        super().__init__(parent)
        self.setWindowTitle("评分结果")
        self.resize(720, 560)
        lay = QVBoxLayout(self)

        title = QLabel(f"总分 {result.total} 分　·　等级：{result.level}　·　画面相似度 {result.similarity}%")
        title.setStyleSheet("font-size:17px; font-weight:500; color:#1d3b5c; padding:6px;")
        lay.addWidget(title)

        hint = QLabel("下表显示每个参数的软件数值与你的数值，差值越接近 0 越好。")
        hint.setStyleSheet("color:#666; padding:0 6px 4px 6px;")
        lay.addWidget(hint)

        table = QTableWidget(0, 5)
        table.setHorizontalHeaderLabels(["参数", "软件数值", "你的数值", "差值", "单项得分"])
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.setRowCount(len(result.items))
        for r, item in enumerate(result.items):
            values = [item.name, item.target_text, item.user_text,
                      f"{item.diff:+.2f}", f"{item.score:.0f}"]
            for c, text in enumerate(values):
                cell = QTableWidgetItem(text)
                cell.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if c == 4:
                    color = "#1b7a3d" if item.score >= 90 else (
                        "#b06a00" if item.score >= 60 else "#b3261e")
                    cell.setForeground(QColor(color))
                    cell.setToolTip(f"该项得分 {item.score:.0f}")
                table.setItem(r, c, cell)
        lay.addWidget(table)

        close = QPushButton("关闭")
        close.clicked.connect(self.accept)
        lay.addWidget(close, alignment=Qt.AlignmentFlag.AlignRight)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("调色练习室")
        self.resize(1440, 900)
        self.setStyleSheet(STYLE)
        self.setDockOptions(
            QMainWindow.DockOption.AllowNestedDocks
            | QMainWindow.DockOption.AllowTabbedDocks
            | QMainWindow.DockOption.AnimatedDocks)

        self.mode = CATEGORIES[0]
        self.original_image = None
        self.target_image = None
        self.user_image = None
        self.target_params: Dict[str, float] = default_params()
        self.user_params: Dict[str, float] = default_params()
        self.sliders: Dict[str, QSlider] = {}
        self.value_labels: Dict[str, QLabel] = {}
        self._updating = False

        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(120)
        self._debounce.timeout.connect(self._update_user_preview)

        self._build_ui()

    # ---------- UI 构建 ----------
    def _build_ui(self):
        # 中央区域留空，四个面板做成可拖动的停靠窗口
        self.setCentralWidget(QWidget())

        # 顶部工具栏：内容整体居中
        toolbar = QToolBar("主工具栏")
        toolbar.setMovable(False)
        toolbar.setFloatable(False)
        self.addToolBar(toolbar)

        bar = QWidget()
        bar.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.setSpacing(6)
        bl.addStretch(1)

        bl.addWidget(QLabel("练习模式："))
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(CATEGORIES)
        self.mode_combo.currentTextChanged.connect(self._on_mode_changed)
        bl.addWidget(self.mode_combo)
        try:
            from PyQt6.QtWidgets import QListView
            view = QListView()
            view.setStyleSheet(
                "QListView { background:#fff; color:#222; }"
                "QListView::item { color:#222; min-height:22px; padding:3px 6px; }"
                "QListView::item:selected { background:#4a83c4; color:#fff; }"
            )
            self.mode_combo.setView(view)
        except Exception:
            pass

        sep1 = QLabel("|")
        sep1.setStyleSheet("color:#ccc;")
        bl.addWidget(sep1)

        self.btn_start = QPushButton("生成目标图")
        self.btn_start.clicked.connect(self._on_start)
        bl.addWidget(self.btn_start)

        self.btn_submit = QPushButton("提交")
        self.btn_submit.clicked.connect(self._on_submit)
        bl.addWidget(self.btn_submit)

        sep2 = QLabel("|")
        sep2.setStyleSheet("color:#ccc;")
        bl.addWidget(sep2)

        self.btn_reset = QPushButton("重置")
        self.btn_reset.clicked.connect(self._on_reset_params)
        bl.addWidget(self.btn_reset)

        self.btn_save = QPushButton("保存")
        self.btn_save.clicked.connect(self._on_save)
        bl.addWidget(self.btn_save)

        bl.addStretch(1)
        toolbar.addWidget(bar)

        # 原图面板
        original_host = QWidget()
        ol = QVBoxLayout(original_host)
        ol.setContentsMargins(6, 6, 6, 6)
        self.lbl_original = ImageLabel("尚未导入原图", min_height=140)
        ol.addWidget(self.lbl_original, 1)
        self.btn_import = QPushButton("导入原图")
        self.btn_import.clicked.connect(self._on_import)
        ol.addWidget(self.btn_import, 0, Qt.AlignmentFlag.AlignCenter)

        # 参数面板
        param_host = QWidget()
        pl = QVBoxLayout(param_host)
        pl.setContentsMargins(6, 6, 6, 6)
        pl.addWidget(QLabel("拖动滑块调整，结果图实时预览"))
        self.param_scroll = QScrollArea()
        self.param_scroll.setWidgetResizable(True)
        self.param_area = QWidget()
        self.param_layout = QVBoxLayout(self.param_area)
        self.param_layout.setContentsMargins(4, 4, 4, 4)
        self.param_scroll.setWidget(self.param_area)
        pl.addWidget(self.param_scroll, 1)

        # 目标图 / 结果图面板
        target_host = QWidget()
        tl = QVBoxLayout(target_host)
        tl.setContentsMargins(6, 6, 6, 6)
        self.lbl_target = ImageLabel("点击「生成目标图」开始", min_height=220)
        tl.addWidget(self.lbl_target)

        result_host = QWidget()
        rl = QVBoxLayout(result_host)
        rl.setContentsMargins(6, 6, 6, 6)
        self.lbl_user = ImageLabel("在参数面板调色，这里实时预览", min_height=220)
        rl.addWidget(self.lbl_user)

        features = (QDockWidget.DockWidgetFeature.DockWidgetMovable
                    | QDockWidget.DockWidgetFeature.DockWidgetFloatable)

        self.dock_original = QDockWidget("原图", self)
        self.dock_original.setFeatures(features)
        self.dock_original.setWidget(original_host)
        self.dock_original.setMinimumWidth(240)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.dock_original)

        self.dock_params = QDockWidget("调色参数", self)
        self.dock_params.setFeatures(features)
        self.dock_params.setWidget(param_host)
        self.dock_params.setMinimumWidth(320)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.dock_params)
        self.splitDockWidget(self.dock_original, self.dock_params,
                             Qt.Orientation.Vertical)

        self.dock_target = QDockWidget("目标图", self)
        self.dock_target.setFeatures(features)
        self.dock_target.setWidget(target_host)
        self.dock_target.setMinimumWidth(280)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dock_target)

        self.dock_result = QDockWidget("结果图", self)
        self.dock_result.setFeatures(features)
        self.dock_result.setWidget(result_host)
        self.dock_result.setMinimumWidth(280)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dock_result)
        self.splitDockWidget(self.dock_target, self.dock_result,
                             Qt.Orientation.Horizontal)

        # 默认让左右两列铺满整个窗口，中央不留下空白区。
        # 用 QTimer 等布局完成后再resize，保证尺寸生效。
        from PyQt6.QtCore import QTimer as _QTimer
        _QTimer.singleShot(0, self._fit_docks)

        self.statusBar().showMessage("先在「原图」面板导入图片，再选择练习模式并点击「生成目标图」。")
        self._rebuild_param_panel()

    def _fit_docks(self):
        """按当前窗口宽度分配左右两列，占满中间区域。"""
        width = self.width()
        left = int(width * 0.54)
        right = int((width - left) / 2)
        self.resizeDocks(
            [self.dock_original, self.dock_params, self.dock_target, self.dock_result],
            [left, left, right, right],
            Qt.Orientation.Horizontal)


    def _rebuild_param_panel(self):
        while self.param_layout.count():
            item = self.param_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
        self.sliders.clear()
        self.value_labels.clear()

        groups = [c for c in CATEGORIES[:-1]] if self.mode == CATEGORIES[-1] else [self.mode]

        for category in groups:
            group = QLabel(f"【{category}】")
            group.setStyleSheet("font-weight:600; color:#244; padding-top:6px;")
            self.param_layout.addWidget(group)
            for p in params_for(category):
                row = QWidget()
                h = QHBoxLayout(row)
                h.setContentsMargins(0, 0, 0, 0)
                name = QLabel(p.name)
                name.setMinimumWidth(86)
                name.setToolTip(p.hint)

                slider = QSlider(Qt.Orientation.Horizontal)
                slider.setRange(0, 1000)
                slider.setValue(self._to_slider(p.default, p))
                slider.setToolTip(p.hint)
                slider.valueChanged.connect(lambda v, key=p.key: self._on_slider_changed(key, v))

                val = QLabel(display_value(p.key, p.default))
                val.setMinimumWidth(78)
                val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

                h.addWidget(name)
                h.addWidget(slider, 1)
                h.addWidget(val)
                self.param_layout.addWidget(row)
                self.sliders[p.key] = slider
                self.value_labels[p.key] = val
        self.param_layout.addStretch(1)

    @staticmethod
    def _to_slider(value: float, p: ParamDef) -> int:
        return round((value - p.minimum) / (p.maximum - p.minimum) * 1000)

    @staticmethod
    def _from_slider(v: int, p: ParamDef) -> float:
        raw = p.minimum + (v / 1000.0) * (p.maximum - p.minimum)
        steps = round((raw - p.default) / p.step)
        value = p.default + steps * p.step
        return round(max(p.minimum, min(p.maximum, value)), 4)

    # ---------- 交互 ----------
    def _on_mode_changed(self, mode: str):
        self.mode = mode
        self.target_params = default_params()
        self.user_params = default_params()
        self.target_image = None
        self.user_image = None
        self.lbl_target.set_image(None)
        self.lbl_user.set_image(None)
        self._rebuild_param_panel()
        self.statusBar().showMessage(f"已切换到「{mode}」。点击「生成目标图」开始练习。")

    def _on_import(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择图片", "", "图片文件 (*.png *.jpg *.jpeg *.bmp *.webp)")
        if not path:
            return
        try:
            self.original_image = load_image(path)
        except Exception as e:
            QMessageBox.critical(self, "导入失败", str(e))
            return
        self.lbl_original.set_image(self.original_image)
        self.lbl_target.set_image(None)
        self.lbl_user.set_image(None)
        self.target_image = None
        self.user_image = None
        self.target_params = default_params()
        self._on_reset_params()
        self.statusBar().showMessage(f"已导入：{Path(path).name}。点击「生成目标图」开始练习。")

    def _on_start(self):
        if self.original_image is None:
            QMessageBox.information(self, "提示", "请先导入原图。")
            return
        _, self.target_params = random_target(self.mode)
        self.target_image = apply_adjustments(self.original_image, self.target_params)
        self.lbl_target.set_image(self.target_image)
        self.user_params = default_params()
        self._on_reset_params()
        self.statusBar().showMessage(
            f"已生成目标图（{self.mode}，共 {len(params_for(self.mode))} 个参数）。"
            f"请对照它调整参数。")

    def _on_slider_changed(self, key: str, value: int):
        if self._updating:
            return
        p = PARAMS[key]
        self.user_params[key] = self._from_slider(value, p)
        self.value_labels[key].setText(display_value(key, self.user_params[key]))
        self._debounce.start()

    def _update_user_preview(self):
        if self.original_image is None:
            return
        self.user_image = apply_adjustments(self.original_image, self.user_params)
        self.lbl_user.set_image(self.user_image)

    def _on_reset_params(self):
        self._updating = True
        for p in params_for(self.mode):
            slider = self.sliders.get(p.key)
            if slider is not None:
                slider.setValue(self._to_slider(p.default, p))
                self.user_params[p.key] = p.default
                self.value_labels[p.key].setText(display_value(p.key, p.default))
        self._updating = False
        self._debounce.start()

    def _on_submit(self):
        if self.target_image is None:
            QMessageBox.information(self, "提示", "请先点击「生成目标图」。")
            return
        self._update_user_preview()
        result = score_submission(
            self.target_params, self.user_params, self.mode,
            self.target_image, self.user_image)
        ScoreDialog(result, self).exec()
        self.statusBar().showMessage(
            f"评分完成：{result.total} 分（{result.level}），画面相似度 {result.similarity}%。")

    def _on_save(self):
        if self.user_image is None:
            QMessageBox.information(self, "提示", "请先调色或提交一次。")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "保存结果图", "结果图.png", "PNG 图片 (*.png)")
        if path:
            self.user_image.save(path)
            self.statusBar().showMessage(f"已保存：{path}")


def main():
    app = QApplication([])
    app.setApplicationName("调色练习室")
    window = MainWindow()
    window.show()
    app.exec()


if __name__ == "__main__":
    main()
