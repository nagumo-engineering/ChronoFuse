"""Queue window. The inference worker runs in a child process."""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QProcess, QProcessEnvironment, QSettings, Qt, QUrl
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QFont
from PySide6.QtWidgets import (
    QButtonGroup,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QComboBox,
    QVBoxLayout,
    QWidget,
)

from app.paths import LOGS, ROOT, VIDEO_EXTENSIONS, tool

# (表示ラベル, --max-long-side に渡す値). 0 はリサイズなし。
_MAX_LONG_SIDE_OPTIONS: tuple[tuple[str, int], ...] = (
    ("720px（標準・VRAM 8GB推奨）", 720),
    ("540px（軽量・高速）", 540),
    ("1080px（高精細・VRAM 12GB以上推奨）", 1080),
    ("制限なし（オリジナル解像度・高VRAM必須）", 0),
)

_STYLE = """
QMainWindow, QWidget { background: #1c1e22; color: #e7e4dc; }
QFrame#drop {
    border: 1px dashed #8a7352;
    border-radius: 10px;
    background: #262a31;
}
QListWidget, QPlainTextEdit, QComboBox {
    background: #262a31;
    border: 1px solid #3a3f48;
    border-radius: 6px;
    padding: 4px;
}
QPushButton {
    background: #3a342c;
    border: 1px solid #8a7352;
    border-radius: 6px;
    padding: 8px 16px;
}
QPushButton:disabled { color: #8d897f; border-color: #3a3f48; }
QPushButton#run { background: #8a5a2a; color: #fff8ef; }
QProgressBar {
    border: 1px solid #3a3f48;
    border-radius: 6px;
    background: #262a31;
    text-align: center;
    height: 18px;
}
QProgressBar::chunk { background: #d4a054; border-radius: 5px; }
"""


class DropFrame(QFrame):
    def __init__(self, owner: "MainWindow") -> None:
        super().__init__()
        self.owner = owner
        self.setObjectName("drop")
        self.setAcceptDrops(True)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event: QDragEnterEvent) -> None:
        self.dragEnterEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        self.owner.add_urls(event.mimeData().urls())
        event.acceptProposedAction()


class DropList(QListWidget):
    def __init__(self, owner: "MainWindow") -> None:
        super().__init__()
        self.owner = owner
        self.setAcceptDrops(True)
        self.setSelectionMode(QListWidget.ExtendedSelection)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event: QDragEnterEvent) -> None:
        self.dragEnterEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        self.owner.add_urls(event.mimeData().urls())
        event.acceptProposedAction()


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("ChronoFuse")
        self.resize(820, 720)
        self.setStyleSheet(_STYLE)
        self.settings = QSettings("ChronoFuse", "ChronoFuse")
        self.process: QProcess | None = None
        self._stdout = ""
        self._cancel = False
        self._queue: list[Path] = []
        self._index = 0
        self._phase = "待機中"
        self._frames = ""
        self._log_path: Path | None = None

        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)

        title = QLabel("ChronoFuse")
        title.setFont(QFont("Segoe UI", 20))
        layout.addWidget(title)
        layout.addWidget(QLabel("前後のフレームを参照して、実写動画を4倍に復元します。"))

        self.drop = DropFrame(self)
        drop_layout = QVBoxLayout(self.drop)
        hint = QLabel("動画をここにドロップ\nmp4 / mov / mkv / avi / 3gp")
        hint.setAlignment(Qt.AlignCenter)
        hint.setMinimumHeight(88)
        drop_layout.addWidget(hint)
        layout.addWidget(self.drop)

        layout.addWidget(QLabel("キュー"))
        self.queue = DropList(self)
        self.queue.setMinimumHeight(140)
        layout.addWidget(self.queue)

        row = QHBoxLayout()
        self.remove_button = QPushButton("選択を外す")
        self.remove_button.clicked.connect(self.remove_selected)
        self.clear_button = QPushButton("キューを空にする")
        self.clear_button.clicked.connect(self.clear_queue)
        row.addWidget(self.remove_button)
        row.addWidget(self.clear_button)
        row.addStretch(1)
        layout.addLayout(row)

        out_row = QHBoxLayout()
        self.same_dir = QRadioButton("元のフォルダ")
        self.fixed_dir = QRadioButton("指定したフォルダ")
        group = QButtonGroup(self)
        group.addButton(self.same_dir)
        group.addButton(self.fixed_dir)
        self.same_dir.setChecked(True)
        self.browse = QPushButton("参照")
        self.browse.clicked.connect(self.choose_output)
        self.output_label = QLabel(self.settings.value("output_dir", ""))
        self.output_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        out_row.addWidget(QLabel("出力先"))
        out_row.addWidget(self.same_dir)
        out_row.addWidget(self.fixed_dir)
        out_row.addWidget(self.browse)
        out_row.addWidget(self.output_label, 1)
        layout.addLayout(out_row)
        self.fixed_dir.toggled.connect(self._refresh_output_enabled)

        chunk_row = QHBoxLayout()
        chunk_row.addWidget(QLabel("チャンク"))
        self.chunk = QComboBox()
        self.chunk.addItems(["2", "4", "8"])
        saved_chunk = str(self.settings.value("chunk_size", "4"))
        index = self.chunk.findText(saved_chunk)
        self.chunk.setCurrentIndex(index if index >= 0 else 1)
        chunk_row.addWidget(self.chunk)
        chunk_row.addWidget(QLabel("フレーム。前後2フレームは捨てて繋ぎます。"))
        chunk_row.addStretch(1)
        layout.addLayout(chunk_row)

        side_row = QHBoxLayout()
        side_row.addWidget(QLabel("入力上限解像度"))
        self.max_long_side = QComboBox()
        for label, value in _MAX_LONG_SIDE_OPTIONS:
            self.max_long_side.addItem(label, value)
        saved_side = str(self.settings.value("max_long_side", "720"))
        try:
            saved_side_value = int(saved_side)
        except ValueError:
            saved_side_value = 720
        side_index = self.max_long_side.findData(saved_side_value)
        self.max_long_side.setCurrentIndex(side_index if side_index >= 0 else 0)
        side_row.addWidget(self.max_long_side, 1)
        layout.addLayout(side_row)

        buttons = QHBoxLayout()
        self.run_button = QPushButton("実行")
        self.run_button.setObjectName("run")
        self.run_button.clicked.connect(self.start)
        self.cancel_button = QPushButton("中止")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel)
        buttons.addWidget(self.run_button)
        buttons.addWidget(self.cancel_button)
        buttons.addStretch(1)
        layout.addLayout(buttons)

        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress.setFormat("%v / %m")
        layout.addWidget(self.progress)
        self.status = QLabel("待機中")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(140)
        self.log.setPlaceholderText("ログ")
        layout.addWidget(self.log)
        self._refresh_output_enabled()

    def add_urls(self, urls: list[QUrl]) -> None:
        for url in urls:
            if not url.isLocalFile():
                continue
            path = Path(url.toLocalFile())
            if path.suffix.lower() not in VIDEO_EXTENSIONS or not path.is_file():
                continue
            if path in self._queue:
                continue
            self._queue.append(path)
            item = QListWidgetItem(str(path))
            item.setData(Qt.UserRole, str(path))
            self.queue.addItem(item)

    def remove_selected(self) -> None:
        if self._busy():
            return
        for item in self.queue.selectedItems():
            path = Path(item.data(Qt.UserRole))
            if path in self._queue:
                self._queue.remove(path)
            self.queue.takeItem(self.queue.row(item))

    def clear_queue(self) -> None:
        if self._busy():
            return
        self._queue.clear()
        self.queue.clear()

    def choose_output(self) -> None:
        current = self.settings.value("output_dir", str(ROOT))
        chosen = QFileDialog.getExistingDirectory(self, "出力フォルダ", str(current))
        if not chosen:
            return
        self.settings.setValue("output_dir", chosen)
        self.output_label.setText(chosen)
        self.fixed_dir.setChecked(True)

    def start(self) -> None:
        if self._busy():
            return
        if not self._queue:
            QMessageBox.information(self, "ChronoFuse", "動画をドロップしてください。")
            return
        if tool("ffmpeg") is None or tool("ffprobe") is None:
            QMessageBox.critical(
                self,
                "ChronoFuse",
                "ffmpeg.exe と ffprobe.exe が見つかりません。\n"
                "setup.bat を実行するか、third_party\\ffmpeg に置くか、\n"
                "PATH に追加してください。",
            )
            return
        if self.fixed_dir.isChecked():
            folder = self.output_label.text().strip()
            if not folder:
                QMessageBox.information(self, "ChronoFuse", "出力フォルダを指定してください。")
                return
            Path(folder).mkdir(parents=True, exist_ok=True)
        self.settings.setValue("chunk_size", self.chunk.currentText())
        self.settings.setValue("max_long_side", str(self._max_long_side_value()))
        self._cancel = False
        self._index = 0
        self.log.clear()
        self._open_run_log()
        self._set_running(True)
        self._start_current()

    def cancel(self) -> None:
        self._cancel = True
        self._phase = "中止しています"
        self._paint_status()
        self._append("中止しています")
        if self.process is not None and self.process.state() != QProcess.NotRunning:
            self.process.kill()

    def closeEvent(self, event) -> None:
        if self._busy():
            self._cancel = True
            if self.process is not None:
                self.process.kill()
                self.process.waitForFinished(3000)
        event.accept()

    def _start_current(self) -> None:
        source = self._queue[self._index]
        output = self._output_for(source)
        self._phase = "準備中"
        self._frames = ""
        self.progress.setRange(0, 0)
        self._paint_status(source.name)
        self._append(f"開始: {source}")
        self._append(f"出力: {output}")

        process = QProcess(self)
        process.setProgram(sys.executable)
        process.setWorkingDirectory(str(ROOT))
        process.setArguments(
            [
                "-u",
                "-m",
                "app.worker",
                "--input",
                str(source),
                "--output",
                str(output),
                "--chunk-size",
                self.chunk.currentText(),
                "--max-long-side",
                str(self._max_long_side_value()),
            ]
        )
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")
        env.insert("PYTHONNOUSERSITE", "1")
        env.insert("HF_HUB_OFFLINE", "1")
        env.insert("TRANSFORMERS_OFFLINE", "1")
        env.insert("HF_DATASETS_OFFLINE", "1")
        env.insert("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
        process.setProcessEnvironment(env)
        process.readyReadStandardOutput.connect(self._read_stdout)
        process.readyReadStandardError.connect(self._read_stderr)
        process.finished.connect(self._finished)
        process.errorOccurred.connect(self._process_error)
        self.process = process
        self._stdout = ""
        process.start()

    def _read_stdout(self) -> None:
        if self.process is None:
            return
        chunk = bytes(self.process.readAllStandardOutput()).decode("utf-8", errors="replace")
        self._stdout += chunk
        while "\n" in self._stdout:
            line, self._stdout = self._stdout.split("\n", 1)
            self._handle_line(line.strip())

    def _handle_line(self, line: str) -> None:
        if not line:
            return
        self._append(line)
        source = self._queue[self._index]
        if line.startswith("PROGRESS:"):
            current, total = _parse_progress(line.split(":", 1)[1])
            if total is None or total <= 0:
                self.progress.setRange(0, 0)
                self._frames = f"処理中: {current} フレーム"
            else:
                self.progress.setRange(0, total)
                self.progress.setValue(min(current, total))
                self._frames = f"処理中: {current}/{total} フレーム"
            self._paint_status(source.name)
        elif line.startswith("STATUS:"):
            self._phase = line.split(":", 1)[1].strip()
            self._paint_status(source.name)
        elif line.startswith("ERROR:"):
            self._phase = line.split(":", 1)[1].strip()
            self._paint_status(source.name)

    def _read_stderr(self) -> None:
        if self.process is None:
            return
        text = bytes(self.process.readAllStandardError()).decode("utf-8", errors="replace")
        if text.strip():
            self._append(text.rstrip())

    def _finished(self, exit_code: int, exit_status: QProcess.ExitStatus) -> None:
        if self.process is not None:
            self._read_stdout()
            self._read_stderr()
        if self._cancel:
            self._phase = "中止しました"
            self._paint_status()
            self._append("中止しました")
            self.progress.setRange(0, 1)
            self.progress.setValue(0)
            self._set_running(False)
            return
        crashed = exit_status != QProcess.NormalExit or exit_code != 0
        if crashed:
            self._append(f"処理が失敗しました (exit={exit_code})")
            self.progress.setRange(0, 1)
            self.progress.setValue(0)
            self._set_running(False)
            detail = self._phase
            if self._log_path is not None:
                detail = f"{detail}\n\nログ: {self._log_path}"
            QMessageBox.critical(
                self,
                "ChronoFuse",
                f"処理が失敗しました。\n{detail}",
            )
            return
        self._index += 1
        if self._index < len(self._queue):
            self._start_current()
            return
        self._phase = "すべての動画が完了しました"
        self._frames = ""
        self._paint_status()
        self._append("すべての動画が完了しました")
        self._set_running(False)

    def _process_error(self, error: QProcess.ProcessError) -> None:
        if self._cancel or error == QProcess.Crashed:
            return
        self._append(f"プロセスを起動できませんでした: {error}")

    def _output_for(self, source: Path) -> Path:
        if self.fixed_dir.isChecked():
            folder = Path(self.output_label.text().strip())
        else:
            folder = source.parent
        stem = f"{source.stem}_chronofuse.mp4"
        candidate = folder / stem
        number = 2
        while candidate.exists():
            candidate = folder / f"{source.stem}_chronofuse_{number}.mp4"
            number += 1
        return candidate

    def _paint_status(self, name: str = "") -> None:
        position = ""
        if self._queue and self._busy():
            position = f"{self._index + 1}/{len(self._queue)} 本目"
            if name:
                position = f"{position}  {name}"
        lines = [line for line in (position, self._frames, self._phase) if line]
        self.status.setText("\n".join(lines) if lines else "待機中")

    def _set_running(self, running: bool) -> None:
        self.run_button.setEnabled(not running)
        self.cancel_button.setEnabled(running)
        self.remove_button.setEnabled(not running)
        self.clear_button.setEnabled(not running)
        self.chunk.setEnabled(not running)
        self.max_long_side.setEnabled(not running)
        self.browse.setEnabled(not running)
        self.same_dir.setEnabled(not running)
        self.fixed_dir.setEnabled(not running)

    def _busy(self) -> bool:
        return self.process is not None and self.process.state() != QProcess.NotRunning

    def _max_long_side_value(self) -> int:
        data = self.max_long_side.currentData()
        try:
            return int(data)
        except (TypeError, ValueError):
            return 720

    def _append(self, text: str) -> None:
        self.log.appendPlainText(text)
        self._write_log_line(text)

    def _open_run_log(self) -> None:
        LOGS.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._log_path = LOGS / f"chronofuse_{stamp}.log"
        started = datetime.now().isoformat(timespec="seconds")
        header = (
            f"ChronoFuse run started {started}\n"
            f"queue={len(self._queue)} chunk_size={self.chunk.currentText()} "
            f"max_long_side={self._max_long_side_value()}"
        )
        try:
            self._log_path.write_text(header + "\n", encoding="utf-8")
        except OSError as exc:
            self._log_path = None
            self.log.appendPlainText(f"ログファイルを作成できませんでした: {exc}")
            return
        self._append(f"ログファイル: {self._log_path}")

    def _write_log_line(self, text: str) -> None:
        if self._log_path is None:
            return
        try:
            with self._log_path.open("a", encoding="utf-8") as handle:
                handle.write(text + "\n")
        except OSError:
            self._log_path = None

    def _refresh_output_enabled(self) -> None:
        self.output_label.setEnabled(self.fixed_dir.isChecked())


def _parse_progress(payload: str) -> tuple[int, int | None]:
    current_text, _, total_text = payload.strip().partition("/")
    try:
        current = int(current_text.strip())
    except ValueError:
        current = 0
    total_text = total_text.strip()
    if not total_text or total_text == "?":
        return current, None
    try:
        return current, int(total_text)
    except ValueError:
        return current, None
