"""dictmog desktop application.

The transcription engine remains in :mod:`dictmog`; this module is only the
cross-platform desktop shell around its current actions.
"""

from __future__ import annotations

import argparse
import math
import sqlite3
import sys
import threading
import json
import urllib.error
import urllib.request
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    from PySide6.QtCore import QLineF, QThread, QTimer, Qt, Signal
    from PySide6.QtGui import QColor, QIcon, QPainter, QPen
    from PySide6.QtWidgets import (
        QApplication,
        QDialog,
        QDialogButtonBox,
        QFileDialog,
        QFrame,
        QGroupBox,
        QHBoxLayout,
        QLabel,
        QMainWindow,
        QMessageBox,
        QComboBox,
        QCheckBox,
        QLineEdit,
        QPlainTextEdit,
        QPushButton,
        QSpinBox,
        QSplitter,
        QSizePolicy,
        QTreeWidget,
        QTreeWidgetItem,
        QVBoxLayout,
        QWidget,
    )
except ImportError as error:  # pragma: no cover - exercised on an uninstalled setup
    raise SystemExit(
        "dictmog's desktop UI requires PySide6. Install the project requirements "
        f"in .venv first ({error})."
    ) from error

from dictmog import (
    APP_DIR,
    HOTKEY_OPTIONS,
    Config,
    DictMog,
    add_model_arguments,
    check_hotkey_permissions,
    default_model,
    device_identity,
    hotkey_label,
    key_matches_hotkey,
    microphone_arg,
    resolve_microphone,
)
from history import CleanupEntry, HistoryEntry, HistoryStore
from settings import UserSettings, load_settings, save_settings, settings_path


APP_ICON = APP_DIR / {"win32": "dictmog.ico", "darwin": "dictmog.icns"}.get(sys.platform, "dictmog.svg")


def default_data_dir() -> Path:
    """Keep Windows and macOS work data outside the install directory."""
    if sys.platform == "win32":
        import os

        return Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "dictmog"
    if sys.platform == "darwin":
        return settings_path().parent
    return APP_DIR


def fetch_local_models(host: str, port: int) -> list[str]:
    """Fetch model IDs from an OpenAI-compatible local server."""
    host = host.strip()
    if not host:
        raise ValueError("Host cannot be empty")
    url = f"http://{host}:{int(port)}/v1/models"
    try:
        with urllib.request.urlopen(url, timeout=3) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as error:
        raise ConnectionError(f"Could not connect to {url}: {error.reason}") from error
    except (OSError, ValueError) as error:
        raise ConnectionError(f"Could not read models from {url}: {error}") from error

    models = payload.get("data", [])
    if not isinstance(models, list):
        raise ValueError("Server returned an invalid /v1/models response")
    model_ids = [str(model["id"]) for model in models if isinstance(model, dict) and model.get("id")]
    return model_ids


def request_cleanup(
    host: str,
    port: int,
    model: str,
    text: str,
    instructions: str,
) -> str:
    if not model:
        raise ValueError("Select a local AI model first")
    prompt = (
        "Clean up the following dictated text. Preserve its meaning and do not "
        "invent facts. Fix punctuation, grammar, filler words, and paragraphing.\n\n"
        f"Additional instructions: {instructions.strip() or 'None'}\n\n"
        f"Dictation:\n{text}"
    )
    body = json.dumps(
        {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": "You clean up dictated text faithfully. Return only the cleaned text; do not explain your reasoning.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.1,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        f"http://{host.strip()}:{int(port)}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as error:
        raise ConnectionError(f"Cleanup server request failed: {error.reason}") from error
    choices = payload.get("choices", [])
    if not choices or not isinstance(choices[0], dict):
        raise ValueError("Cleanup server returned no choices")
    choice = choices[0]
    message = choice.get("message", {})
    result: str | None = None
    if isinstance(message, dict):
        content = message.get("content")
        if isinstance(content, str):
            result = content
        elif isinstance(content, list):
            parts = [
                block.get("text", "")
                for block in content
                if isinstance(block, dict) and isinstance(block.get("text"), str)
            ]
            result = "".join(parts)
    if not result:
        # Some OpenAI-compatible servers return completion text directly.
        direct_text = choice.get("text")
        if isinstance(direct_text, str):
            result = direct_text
    if not result or not result.strip():
        keys = ", ".join(sorted(choice.keys()))
        raise ValueError(f"Cleanup server returned no usable text (choice fields: {keys})")
    if "</think>" in result:
        result = result.rsplit("</think>", 1)[-1]
    if "<think>" in result:
        result = result.split("<think>", 1)[-1]
        if "</think>" not in result:
            raise ValueError("Cleanup server returned reasoning without a final answer")
        result = result.rsplit("</think>", 1)[-1]
    if not result.strip():
        raise ValueError("Cleanup server returned reasoning but no final answer")
    return result.strip()


class Waveform(QWidget):
    """Large animated sine-wave recording indicator."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.active = False
        self.phase = 0.0
        self.level = 0.72
        self.setMinimumHeight(230)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._animate)
        self.timer.start(30)

    def set_active(self, active: bool) -> None:
        self.active = active
        self.update()

    def set_level(self, level: float) -> None:
        self.level = max(0.0, min(1.0, level))
        self.update()

    def _animate(self) -> None:
        if self.active:
            self.phase += 0.18
        self.update()

    def paintEvent(self, event: Any) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#10131a"))

        center = self.height() / 2
        width = self.width()
        amplitude = self.height() * ((0.08 + self.level * 0.34) if self.active else 0.035)
        color = QColor("#66e3c4" if self.active else "#38414f")
        pen = QPen(color, 5 if self.active else 3)
        painter.setPen(pen)

        points = []
        for x in range(0, width + 2, 3):
            progress = x / max(width, 1)
            envelope = 0.35 + 0.65 * (0.5 + 0.5 * math.sin(progress * 9.0))
            y = center + amplitude * envelope * math.sin(progress * 22.0 + self.phase)
            points.append((x, y))
        for first, second in zip(points, points[1:]):
            painter.drawLine(QLineF(first[0], first[1], second[0], second[1]))


class ModelLoader(QThread):
    loaded = Signal(object)
    failed = Signal(str)

    def __init__(self, engine: DictMog) -> None:
        super().__init__()
        self.engine = engine

    def run(self) -> None:
        try:
            self.engine.load()
            self.loaded.emit(self.engine)
        except Exception as error:
            self.failed.emit(str(error))


class CleanupWorker(QThread):
    completed = Signal(str)
    failed = Signal(str)

    def __init__(self, host: str, port: int, model: str, text: str, instructions: str) -> None:
        super().__init__()
        self.host = host
        self.port = port
        self.model = model
        self.text = text
        self.instructions = instructions

    def run(self) -> None:
        try:
            self.completed.emit(
                request_cleanup(self.host, self.port, self.model, self.text, self.instructions)
            )
        except Exception as error:
            self.failed.emit(str(error))


class AIProbe(QThread):
    result = Signal(bool, str)

    def __init__(self, host: str, port: int, model: str) -> None:
        super().__init__()
        self.host = host
        self.port = port
        self.model = model

    def run(self) -> None:
        try:
            models = fetch_local_models(self.host, self.port)
            if not models:
                self.result.emit(False, "Connected, but no model is available")
            elif self.model and self.model not in models:
                self.result.emit(False, "Selected model is not available")
            else:
                self.result.emit(bool(self.model), "Local AI ready")
        except Exception as error:
            self.result.emit(False, str(error))


class CleanupDialog(QDialog):
    def __init__(self, text: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Clean up dictation")
        self.resize(560, 360)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Dictation to clean up"))
        original = QPlainTextEdit(text)
        original.setReadOnly(True)
        original.setMaximumHeight(135)
        layout.addWidget(original)
        layout.addWidget(QLabel("Additional instructions (optional)"))
        self.instructions = QPlainTextEdit()
        self.instructions.setPlaceholderText(
            "For example: keep the casual tone, or organize this as a short meeting note."
        )
        layout.addWidget(self.instructions)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)


class DictationEditor(QDialog):
    def __init__(
        self, store: HistoryStore, entry_id: int, text: str, parent: QWidget
    ) -> None:
        super().__init__(parent)
        self.store = store
        self.entry_id = entry_id
        self.setWindowTitle("Edit dictation")
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint)
        self.resize(920, 680)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Saved edits replace the dictation and are used for future AI cleanup."))
        self.editor = QPlainTextEdit(text)
        self.editor.setAccessibleName("Dictation text")
        self.editor.setPlaceholderText("Enter dictation text to save.")
        layout.addWidget(self.editor, 1)
        self.error = QLabel()
        self.error.setWordWrap(True)
        self.error.hide()
        layout.addWidget(self.error)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        self.save_button = buttons.button(QDialogButtonBox.StandardButton.Save)
        self.editor.textChanged.connect(self._update_save_button)
        self._update_save_button()
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.editor.setFocus()

    def _update_save_button(self) -> None:
        self.save_button.setEnabled(bool(self.editor.toPlainText().strip()))

    def accept(self) -> None:
        text = self.editor.toPlainText()
        if not text.strip():
            return
        try:
            if self.store.update_text(self.entry_id, text):
                super().accept()
                return
            message = "This dictation is no longer in history."
        except sqlite3.Error as error:
            message = f"Could not save dictation: {error}"
        self.error.setText(message)
        self.error.show()


class HistoryDialog(QDialog):
    cleanup_requested = Signal(int, str)
    dictation_edited = Signal(int, str)

    def __init__(
        self,
        store: HistoryStore,
        parent: QWidget | None = None,
        allow_cleanup: bool = False,
    ) -> None:
        super().__init__(parent)
        self.store = store
        self.setWindowTitle("Dictation history")
        self.setObjectName("historyWindow")
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint)
        self.resize(1020, 660)
        self.setStyleSheet(
            """
            QDialog#historyWindow { background: #171a21; }
            QLabel#historyTitle { font-size: 26px; font-weight: 700; color: #edf2f7; }
            QLabel#historyHeading { font-size: 17px; font-weight: 700; color: #edf2f7; }
            QLabel[historyMuted="true"] { color: #9da8b8; }
            QFrame[historyPane="true"] {
                background: #10131a; border: 1px solid #2b3442; border-radius: 10px;
            }
            QFrame[historyPane="true"] QLabel { background: transparent; }
            QLineEdit#historySearch {
                background: #202630; color: #edf2f7; border: 1px solid #35404c;
                border-radius: 6px; padding: 8px;
            }
            QLineEdit#historySearch:focus { border-color: #66e3c4; }
            QTreeWidget#historyEntries, QPlainTextEdit#historyTranscript {
                background: #10131a; color: #edf2f7; border: 0; padding: 0;
                selection-background-color: #264d48; selection-color: #edf2f7;
            }
            QTreeWidget#historyEntries::item { padding: 6px 4px; }
            QTreeWidget#historyEntries::item:hover:!selected { background: #202630; }
            QPushButton[historyAction="true"] {
                background: #202630; color: #edf2f7; border: 1px solid #35404c;
                border-radius: 6px; padding: 7px 11px; font-weight: 600;
            }
            QPushButton[historyAction="true"]:hover { background: #2b3442; }
            QPushButton[historyAction="true"]:focus { border-color: #66e3c4; }
            QPushButton#historyEdit[historyAction="true"]:enabled {
                background: #66e3c4; color: #10131a;
            }
            QPushButton#historyEdit[historyAction="true"]:hover:enabled { background: #8af0d6; }
            QPushButton#historyDelete[historyAction="true"]:enabled { color: #ffaaa4; }
            QPushButton[historyAction="true"]:disabled { color: #788494; background: #171a21; }
            """
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 16)
        layout.setSpacing(12)
        title = QLabel("Dictation history")
        title.setObjectName("historyTitle")
        layout.addWidget(title)

        workspace = QSplitter(Qt.Orientation.Horizontal)
        workspace.setChildrenCollapsible(False)
        workspace.setHandleWidth(12)
        layout.addWidget(workspace, 1)

        browser = QFrame()
        browser.setProperty("historyPane", True)
        browser.setMinimumWidth(235)
        browser_layout = QVBoxLayout(browser)
        browser_layout.setContentsMargins(14, 14, 14, 14)
        workspace.addWidget(browser)
        self.search_box = QLineEdit()
        self.search_box.setObjectName("historySearch")
        self.search_box.setAccessibleName("Search dictations")
        self.search_box.setPlaceholderText("Search dictations…")
        self.search_box.setClearButtonEnabled(True)
        self.search_box.textChanged.connect(self.refresh)
        browser_layout.addWidget(self.search_box)
        self.results_label = QLabel()
        self.results_label.setProperty("historyMuted", True)
        browser_layout.addWidget(self.results_label)
        self.entries = QTreeWidget()
        self.entries.setObjectName("historyEntries")
        self.entries.setAccessibleName("Dictations and cleanup revisions")
        self.entries.setHeaderHidden(True)
        self.entries.setIndentation(16)
        self.entries.setExpandsOnDoubleClick(False)
        self.entries.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.entries.header().setStretchLastSection(True)
        self.entries.itemSelectionChanged.connect(self.show_entry)
        self.entries.itemDoubleClicked.connect(self.copy_entry)
        browser_layout.addWidget(self.entries, 1)
        self.empty_results = QLabel()
        self.empty_results.setTextFormat(Qt.TextFormat.PlainText)
        self.empty_results.setProperty("historyMuted", True)
        self.empty_results.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_results.setWordWrap(True)
        browser_layout.addWidget(self.empty_results, 1)

        reader = QFrame()
        reader.setProperty("historyPane", True)
        reader_layout = QVBoxLayout(reader)
        reader_layout.setContentsMargins(16, 14, 16, 14)
        reader_layout.setSpacing(10)
        workspace.addWidget(reader)
        workspace.setStretchFactor(0, 1)
        workspace.setStretchFactor(1, 2)
        workspace.setSizes([320, 640])
        self.entry_title = QLabel()
        self.entry_title.setObjectName("historyHeading")
        reader_layout.addWidget(self.entry_title)
        self.entry_metadata = QLabel()
        self.entry_metadata.setTextFormat(Qt.TextFormat.PlainText)
        self.entry_metadata.setProperty("historyMuted", True)
        self.entry_metadata.setWordWrap(True)
        reader_layout.addWidget(self.entry_metadata)
        self.detail = QPlainTextEdit()
        self.detail.setObjectName("historyTranscript")
        self.detail.setAccessibleName("Selected transcript")
        self.detail.setReadOnly(True)
        reader_layout.addWidget(self.detail, 1)

        selected_controls = QHBoxLayout()
        self.copy_button = QPushButton("Copy")
        self.copy_button.clicked.connect(self.copy_selected)
        self.edit_button = QPushButton("Edit")
        self.edit_button.setObjectName("historyEdit")
        self.edit_button.clicked.connect(self.edit_selected)
        self.cleanup_button = QPushButton("Clean up")
        self.cleanup_button.clicked.connect(self.request_cleanup)
        self.cleanup_button.setVisible(allow_cleanup)
        self.delete_button = QPushButton("Delete")
        self.delete_button.setObjectName("historyDelete")
        self.delete_button.clicked.connect(self.delete_selected)
        for button in (self.edit_button, self.copy_button, self.cleanup_button, self.delete_button):
            button.setProperty("historyAction", True)
            button.setAutoDefault(False)
        selected_controls.addWidget(self.edit_button)
        selected_controls.addWidget(self.copy_button)
        selected_controls.addWidget(self.cleanup_button)
        selected_controls.addStretch()
        selected_controls.addWidget(self.delete_button)
        reader_layout.addLayout(selected_controls)

        footer = QHBoxLayout()
        self.history_hint = QLabel("Double-click a dictation or revision to copy it.")
        self.history_hint.setProperty("historyMuted", True)
        footer.addWidget(self.history_hint)
        footer.addStretch()
        close_button = QPushButton("Close")
        close_button.setProperty("historyAction", True)
        close_button.setAutoDefault(False)
        close_button.clicked.connect(self.close)
        footer.addWidget(close_button)
        layout.addLayout(footer)
        self.refresh()
        self.search_box.setFocus()

    def _selected_entry(self) -> QTreeWidgetItem | None:
        return next(iter(self.entries.selectedItems()), None)

    def refresh(self) -> None:
        selected = self._selected_entry()
        role = Qt.ItemDataRole.UserRole
        selection = (selected.data(0, role + 2), selected.data(0, role + 4)) if selected else None
        expanded = {
            item.data(0, role + 2): item.isExpanded()
            for index in range(self.entries.topLevelItemCount())
            if (item := self.entries.topLevelItem(index)).childCount()
        }
        self.entries.clear()
        try:
            results = self.store.search(self.search_box.text())
            revisions = {entry.entry_id: self.store.cleanups_for(entry.entry_id) for entry in results}
        except Exception as error:
            results = []
            message = f"Could not read history: {error}"
        else:
            message = (
                "No dictations match your search." if self.search_box.text().strip()
                else "Your saved dictations will appear here."
            )
        restored = None
        for entry in results:
            item = self._add_entry(entry)
            for cleanup in revisions[entry.entry_id]:
                child = self._add_cleanup(item, entry, cleanup)
                if selection == (entry.entry_id, cleanup.cleanup_id):
                    restored = child
            item.setExpanded(expanded.get(entry.entry_id, True))
            if selection == (entry.entry_id, None):
                restored = item
        self.entries.setVisible(bool(results))
        if restored is not None:
            self.entries.setCurrentItem(restored)
            self.entries.scrollToItem(restored)
        self.empty_results.setText(message)
        self.empty_results.setVisible(not results)
        count = len(results)
        self.results_label.setText(f"{count} {'dictation' if count == 1 else 'dictations'} shown")
        self.show_entry()

    @staticmethod
    def _history_timestamp(created_at: str) -> str:
        try:
            return datetime.fromisoformat(created_at).astimezone().strftime("%b %d, %Y · %H:%M")
        except ValueError:
            return created_at

    def _add_entry(self, entry: HistoryEntry) -> QTreeWidgetItem:
        timestamp = self._history_timestamp(entry.created_at)
        preview = " ".join(entry.text.split())
        if len(preview) > 100:
            preview = preview[:100].rstrip() + "…"
        item = QTreeWidgetItem(self.entries, [f"{preview}\n{timestamp}"])
        role = Qt.ItemDataRole.UserRole
        item.setData(0, role, entry.text)
        item.setData(0, role + 1, entry.entry_id)
        item.setData(0, role + 2, entry.entry_id)
        item.setData(0, role + 3, entry.text)
        item.setData(0, role + 5, timestamp)
        return item

    def _add_cleanup(
        self, parent: QTreeWidgetItem, source: HistoryEntry, cleanup: CleanupEntry
    ) -> QTreeWidgetItem:
        timestamp = self._history_timestamp(cleanup.created_at)
        preview = " ".join(cleanup.text.split())
        if len(preview) > 100:
            preview = preview[:100].rstrip() + "…"
        item = QTreeWidgetItem(parent, [f"AI cleanup · {preview}\n{timestamp}"])
        role = Qt.ItemDataRole.UserRole
        item.setData(0, role, cleanup.text)
        item.setData(0, role + 2, source.entry_id)
        item.setData(0, role + 3, source.text)
        item.setData(0, role + 4, cleanup.cleanup_id)
        item.setData(0, role + 5, f"{timestamp} · {cleanup.model}")
        return item

    def show_entry(self) -> None:
        item = self._selected_entry()
        role = Qt.ItemDataRole.UserRole
        text = item.data(0, role) if item else None
        entry_id = item.data(0, role + 1) if item else None
        source_id = item.data(0, role + 2) if item else None
        source_text = item.data(0, role + 3) if item else None
        title = "Dictation" if entry_id is not None else "AI cleanup"
        self.entry_title.setText(title if item else "No dictation selected")
        self.entry_metadata.setText(
            item.data(0, role + 5) if item else "Choose a dictation or cleanup revision to read it here."
        )
        if self.detail.toPlainText() != (text or ""):
            self.detail.setPlainText(text or "")
        self.history_hint.setText("Double-click a dictation or revision to copy it.")
        self.copy_button.setEnabled(bool(text))
        self.edit_button.setEnabled(entry_id is not None)
        self.delete_button.setEnabled(entry_id is not None)
        self.cleanup_button.setEnabled(source_id is not None and bool(source_text))

    def edit_selected(self) -> None:
        item = self._selected_entry()
        if item is None:
            return
        entry_id = item.data(0, Qt.ItemDataRole.UserRole + 1)
        if entry_id is None:
            return
        text = item.data(0, Qt.ItemDataRole.UserRole)
        editor = DictationEditor(self.store, entry_id, text, self)
        if editor.exec() == QDialog.DialogCode.Accepted:
            self.dictation_edited.emit(entry_id, editor.editor.toPlainText())
            self.refresh()
        editor.deleteLater()

    def copy_entry(self, item: QTreeWidgetItem) -> None:
        text = item.data(0, Qt.ItemDataRole.UserRole)
        if text:
            QApplication.clipboard().setText(str(text))
            self.history_hint.setText("Copied to clipboard.")

    def copy_selected(self) -> None:
        item = self._selected_entry()
        if item is not None:
            self.copy_entry(item)

    def delete_selected(self) -> None:
        item = self._selected_entry()
        if item is None:
            return
        entry_id = item.data(0, Qt.ItemDataRole.UserRole + 1)
        if entry_id is None:
            return
        answer = QMessageBox.question(
            self,
            "Delete dictation?",
            "Delete the selected dictation from history?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.store.delete(int(entry_id))
            self.refresh()

    def request_cleanup(self) -> None:
        item = self._selected_entry()
        if item is None:
            return
        entry_id = item.data(0, Qt.ItemDataRole.UserRole + 2)
        text = item.data(0, Qt.ItemDataRole.UserRole + 3)
        if entry_id is not None and text:
            self.cleanup_requested.emit(int(entry_id), str(text))


class SettingsDialog(QDialog):
    delete_history_requested = Signal()

    def __init__(self, current: UserSettings, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("dictmog settings")
        self.setMinimumWidth(440)
        layout = QVBoxLayout(self)

        layout.addWidget(QLabel("Microphone"))
        self.microphone = QComboBox()
        self._populate_microphones(current.microphone)
        microphone_row = QHBoxLayout()
        microphone_row.addWidget(self.microphone, 1)
        refresh_microphones = QPushButton("Refresh")
        refresh_microphones.clicked.connect(
            lambda: self._populate_microphones(self.microphone.currentData())
        )
        microphone_row.addWidget(refresh_microphones)
        layout.addLayout(microphone_row)

        layout.addWidget(QLabel("Transcription language"))
        self.language = QComboBox()
        self.language.addItem("Auto-detect", None)
        self.language.addItem("English", "en")
        self.language.addItem("Spanish", "es")
        self.language.addItem("French", "fr")
        self.language.addItem("German", "de")
        self.language.addItem("Italian", "it")
        self.language.addItem("Portuguese", "pt")
        language_index = self.language.findData(current.language)
        self.language.setCurrentIndex(max(0, language_index))
        layout.addWidget(self.language)

        self.type_output = QCheckBox("Insert transcriptions at the focused cursor")
        self.type_output.setChecked(current.type_output)
        layout.addWidget(self.type_output)

        layout.addWidget(QLabel("Start/stop hotkey"))
        self.hotkey = QComboBox()
        for value, label in HOTKEY_OPTIONS.items():
            self.hotkey.addItem(label, value)
        hotkey_index = self.hotkey.findData(current.hotkey)
        self.hotkey.setCurrentIndex(max(0, hotkey_index))
        layout.addWidget(self.hotkey)

        layout.addWidget(QLabel("Local AI server (OpenAI-compatible)"))
        self.ai_enabled = QCheckBox("Enable local AI cleanup")
        self.ai_enabled.setChecked(current.local_ai_enabled)
        self.ai_enabled.toggled.connect(self._set_ai_controls_enabled)
        layout.addWidget(self.ai_enabled)
        ai_connection_row = QHBoxLayout()
        self.ai_host = QLineEdit(current.local_ai_host)
        self.ai_host.setPlaceholderText("Host, e.g. 127.0.0.1")
        ai_connection_row.addWidget(self.ai_host, 1)
        self.ai_port = QSpinBox()
        self.ai_port.setRange(1, 65535)
        self.ai_port.setValue(current.local_ai_port)
        self.ai_port.setPrefix("Port ")
        ai_connection_row.addWidget(self.ai_port)
        layout.addLayout(ai_connection_row)

        ai_model_row = QHBoxLayout()
        self.ai_model = QComboBox()
        self.ai_model.setEditable(True)
        self.ai_model.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        if current.local_ai_model:
            self.ai_model.addItem(current.local_ai_model)
        self.ai_model.setCurrentText(current.local_ai_model)
        ai_model_row.addWidget(self.ai_model, 1)
        self.refresh_models = QPushButton("Refresh models")
        self.refresh_models.clicked.connect(self._refresh_models)
        ai_model_row.addWidget(self.refresh_models)
        layout.addLayout(ai_model_row)
        self.ai_status = QLabel("Not connected")
        self.ai_status.setObjectName("hint")
        layout.addWidget(self.ai_status)
        self._set_ai_controls_enabled(current.local_ai_enabled)

        history_actions = QGroupBox("Dictation history")
        history_layout = QHBoxLayout(history_actions)
        delete_history = QPushButton("Delete all history")
        delete_history.setAutoDefault(False)
        delete_history.clicked.connect(self.delete_history_requested)
        history_layout.addWidget(delete_history)
        history_layout.addStretch()
        layout.addWidget(history_actions)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _populate_microphones(self, selected: str | int | None) -> None:
        self.microphone.clear()
        self.microphone.addItem("System default microphone", None)
        try:
            devices = [
                (index, device)
                for index, device in enumerate(__import__("sounddevice").query_devices())
                if device["max_input_channels"] > 0
            ]
        except Exception:
            devices = []
        selected_index = -1
        for index, device in devices:
            self.microphone.addItem(device["name"], index)
            identity = device_identity(index, device)
            self.microphone.setItemData(self.microphone.count() - 1, identity)
            if selected == index or selected == device["name"] or selected == identity:
                selected_index = self.microphone.count() - 1
        self.microphone.setCurrentIndex(selected_index if selected_index >= 0 else 0)

    def values(self) -> UserSettings:
        return UserSettings(
            microphone=self.microphone.currentData(),
            language=self.language.currentData(),
            type_output=self.type_output.isChecked(),
            hotkey=self.hotkey.currentData(),
            local_ai_host=self.ai_host.text().strip(),
            local_ai_port=self.ai_port.value(),
            local_ai_model=self.ai_model.currentText().strip(),
            local_ai_enabled=self.ai_enabled.isChecked(),
        )

    def _set_ai_controls_enabled(self, enabled: bool) -> None:
        for widget in (self.ai_host, self.ai_port, self.ai_model, self.refresh_models):
            widget.setEnabled(enabled)
        self.ai_status.setText("Not connected" if not enabled else self.ai_status.text())

    def _refresh_models(self) -> None:
        try:
            models = fetch_local_models(self.ai_host.text(), self.ai_port.value())
            selected = self.ai_model.currentText().strip()
            self.ai_model.clear()
            self.ai_model.addItems(models)
            if selected and selected not in models:
                self.ai_model.addItem(selected)
            self.ai_model.setCurrentText(selected if selected else (models[0] if models else ""))
            self.ai_status.setText(
                f"Connected — {len(models)} model(s) found"
                if models
                else "Connected — no models reported"
            )
        except Exception as error:
            self.ai_status.setText(str(error))


class DictMogWindow(QMainWindow):
    engine_event = Signal(str, object)
    exit_requested = Signal()
    recording_toggle_requested = Signal()
    cleanup_saved = Signal()

    def __init__(self, engine: DictMog) -> None:
        super().__init__()
        self.engine = engine
        self.user_settings = load_settings()
        self.file_picker_open = threading.Event()
        self.hotkey_listener: Any = None
        self.hotkey_thread: threading.Thread | None = None
        self.loading: ModelLoader | None = None
        self.settings_dialog: SettingsDialog | None = None
        self.ai_probe: AIProbe | None = None
        self.cleanup_worker: CleanupWorker | None = None
        self.ai_available = False
        self.latest_entry_id: int | None = engine.last_entry_id
        self.setWindowTitle("dictmog")
        self.setWindowIcon(QIcon(str(APP_ICON)))
        self.setMinimumSize(650, 610)
        self.resize(780, 720)
        self.setStyleSheet(
            """
            QMainWindow, QWidget { background: #171a21; color: #edf2f7; }
            QLabel#title { font-size: 30px; font-weight: 700; }
            QLabel#deviceBadge { background: #202630; color: #9da8b8; border: 1px solid #35404c; border-radius: 9px; padding: 3px 9px; font-size: 11px; font-weight: 700; }
            QLabel#subtitle { color: #9da8b8; font-size: 14px; }
            QLabel#status { color: #66e3c4; font-size: 18px; font-weight: 600; }
            QLabel#hint { color: #7f8b9c; font-size: 13px; }
            QFrame#card { background: #10131a; border: 1px solid #2b3442; border-radius: 14px; }
            QPlainTextEdit { background: #10131a; border: 1px solid #2b3442; border-radius: 10px; padding: 9px; }
            QPushButton { background: #66e3c4; color: #10131a; border: 0; border-radius: 9px; padding: 11px 20px; font-weight: 700; }
            QPushButton:hover { background: #8af0d6; }
            QPushButton:disabled { background: #35404c; color: #7f8b9c; }
            """
        )
        self._build_ui()
        self.engine.set_event_handler(self._engine_event)
        application = QApplication.instance()
        application.applicationStateChanged.connect(self._application_state_changed)
        self._application_state_changed(application.applicationState())
        self.exit_requested.connect(self.close)
        self.recording_toggle_requested.connect(self._toggle_recording)
        self.level_timer = QTimer(self)
        self.level_timer.timeout.connect(lambda: self.waveform.set_level(self.engine.audio_level))
        self.level_timer.start(45)
        self._set_loading(True)
        self.loading = ModelLoader(engine)
        self.loading.loaded.connect(self._model_ready)
        self.loading.failed.connect(self._model_failed)
        self.loading.start()

    def _application_state_changed(self, state: Qt.ApplicationState) -> None:
        if state == Qt.ApplicationState.ApplicationActive:
            self.engine.typing_paused.set()
        else:
            self.engine.typing_paused.clear()

    def _build_ui(self) -> None:
        root = QWidget()
        layout = QVBoxLayout(root)
        layout.setContentsMargins(34, 28, 34, 28)
        layout.setSpacing(16)

        title = QLabel("dictmog")
        title.setObjectName("title")
        header = QHBoxLayout()
        header.addWidget(title)
        header.addStretch()
        device = {"cuda": "GPU", "mlx": "GPU (MLX)", "cpu": "CPU"}[self.engine.config.device_type]
        badge = QLabel(device)
        badge.setObjectName("deviceBadge")
        badge.setToolTip(f"Transcription device: {device}")
        badge.setAccessibleName(f"Transcription device: {device}")
        header.addWidget(badge)
        layout.addLayout(header)
        subtitle = QLabel("Private, local voice dictation")
        subtitle.setObjectName("subtitle")
        layout.addWidget(subtitle)

        card = QFrame()
        card.setObjectName("card")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(18, 18, 18, 18)
        self.waveform = Waveform()
        card_layout.addWidget(self.waveform)
        self.status = QLabel("Loading transcription model…")
        self.status.setObjectName("status")
        self.status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        card_layout.addWidget(self.status)
        layout.addWidget(card, 1)

        self.transcript = QPlainTextEdit()
        self.transcript.setReadOnly(True)
        self.transcript.setPlaceholderText("Your latest transcription will appear here.")
        self.transcript.setMinimumHeight(105)
        layout.addWidget(self.transcript)
        self.cleanup_button = QPushButton("Clean up latest dictation")
        self.cleanup_button.setVisible(False)
        self.cleanup_button.clicked.connect(self._clean_latest)
        layout.addWidget(self.cleanup_button)

        controls = QHBoxLayout()
        self.record_button = QPushButton("Start recording")
        self.record_button.setMinimumHeight(46)
        self.record_button.clicked.connect(self._toggle_recording)
        controls.addWidget(self.record_button)
        self.upload_button = QPushButton("Upload file")
        self.upload_button.setToolTip("Transcribe an iPhone Voice Memo (.m4a) locally")
        self.upload_button.setMinimumHeight(46)
        self.upload_button.clicked.connect(self._upload_file)
        controls.addWidget(self.upload_button)
        self.history_button = QPushButton("History")
        self.history_button.setEnabled(False)
        self.history_button.setMinimumHeight(46)
        self.history_button.clicked.connect(self._show_history)
        controls.addWidget(self.history_button)
        self.settings_button = QPushButton("Settings")
        self.settings_button.setEnabled(False)
        self.settings_button.setMinimumHeight(46)
        self.settings_button.clicked.connect(self._show_settings)
        controls.addWidget(self.settings_button)
        layout.addLayout(controls)

        self.hint = QLabel(f"{self.hotkey_label()} starts/stops dictation  •  Esc exits")
        self.hint.setObjectName("hint")
        self.hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.hint)
        self.setCentralWidget(root)

    def _set_loading(self, loading: bool) -> None:
        self.record_button.setEnabled(not loading)
        self.record_button.setText("Loading…" if loading else "Start recording")
        self.upload_button.setEnabled(not loading)

    def _model_ready(self, engine: DictMog) -> None:
        del engine
        self._set_loading(False)
        self.history_button.setText("History")
        self.history_button.setEnabled(True)
        self.settings_button.setEnabled(True)
        self.status.setText(f"Ready — press {self.hotkey_label()} or click Start recording")
        self._start_hotkeys()
        self._probe_ai()

    def _model_failed(self, message: str) -> None:
        self._set_loading(False)
        self.history_button.setEnabled(True)
        self.history_button.setText("History")
        self.settings_button.setEnabled(True)
        self.status.setText("Could not load model")
        self.hint.setText(message)
        self.record_button.setEnabled(False)
        self.upload_button.setEnabled(False)

    def _engine_event(self, event: str, **payload: Any) -> None:
        self.engine_event.emit(event, payload)

    def _on_engine_event(self, event: str, payload: object) -> None:
        data = payload if isinstance(payload, dict) else {}
        if event == "recording":
            active = bool(data.get("active"))
            self.waveform.set_active(active)
            self.status.setText(
                f"Recording… press {self.hotkey_label()} to stop" if active else "Ready"
            )
            self.record_button.setText("Stop recording" if active else "Start recording")
            self.upload_button.setEnabled(not active)
        elif event == "processing":
            self.waveform.set_active(False)
            self.status.setText("Transcribing locally…")
            self.record_button.setEnabled(False)
            self.upload_button.setEnabled(False)
        elif event == "transcript":
            text = str(data.get("text", ""))
            if text:
                self.transcript.setPlainText(text)
                self.latest_entry_id = data.get("entry_id")
                self._update_cleanup_visibility()
            elif data.get("imported"):
                self.hint.setText("No speech detected.")
        elif event == "error":
            self.status.setText("Something went wrong")
            self.hint.setText(str(data.get("message", "Unknown error")))
        elif event == "ready":
            self.status.setText(f"Ready — press {self.hotkey_label()} or click Start recording")
            self.record_button.setEnabled(True)
            self.record_button.setText("Start recording")
            self.upload_button.setEnabled(not self.engine.recording and not self.engine.processing)

    def _toggle_recording(self) -> None:
        if self.file_picker_open.is_set():
            return
        if self.engine.recording:
            self.engine.stop_recording()
        else:
            self.engine.start_recording()

    def _upload_file(self) -> None:
        self.file_picker_open.set()
        try:
            filename, _ = QFileDialog.getOpenFileName(
                self, "Upload an iPhone Voice Memo", "", "iPhone Voice Memos (*.m4a *.M4A)"
            )
        finally:
            self.file_picker_open.clear()
        if not filename:
            return
        self.hint.setText(f"{self.hotkey_label()} starts/stops dictation  •  Esc exits")
        try:
            self.engine.import_voice_memo(Path(filename))
        except (ValueError, RuntimeError) as error:
            self.hint.setText(str(error))

    def hotkey_label(self) -> str:
        return hotkey_label(self.engine.config.hotkey)

    def _probe_ai(self) -> None:
        if not self.engine.config.local_ai_enabled:
            self.ai_available = False
            self.cleanup_button.setVisible(False)
            return
        if self.ai_probe is not None and self.ai_probe.isRunning():
            return
        self.ai_available = False
        self.cleanup_button.setVisible(False)
        self.ai_probe = AIProbe(
            self.engine.config.local_ai_host,
            self.engine.config.local_ai_port,
            self.engine.config.local_ai_model,
        )
        self.ai_probe.result.connect(self._ai_probe_result)
        self.ai_probe.start()

    def _ai_probe_result(self, available: bool, message: str) -> None:
        if not self.engine.config.local_ai_enabled:
            self.ai_available = False
            self.cleanup_button.setVisible(False)
            return
        self.ai_available = available
        self.cleanup_button.setVisible(available and bool(self.latest_entry_id))
        if available:
            self.hint.setText(f"{self.hotkey_label()} starts/stops dictation  •  Local AI ready")

    def _update_cleanup_visibility(self) -> None:
        self.cleanup_button.setVisible(self.ai_available and bool(self.latest_entry_id))

    def _clean_latest(self) -> None:
        if (
            self.latest_entry_id is None
            or not self.ai_available
            or (self.cleanup_worker is not None and self.cleanup_worker.isRunning())
        ):
            return
        self._start_cleanup(int(self.latest_entry_id), self.transcript.toPlainText())

    def _start_cleanup(self, entry_id: int, text: str) -> None:
        if self.cleanup_worker is not None and self.cleanup_worker.isRunning():
            return
        dialog = CleanupDialog(text, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        instructions = dialog.instructions.toPlainText().strip()
        self.cleanup_button.setEnabled(False)
        self.status.setText("Cleaning up locally…")
        self.cleanup_worker = CleanupWorker(
            self.engine.config.local_ai_host,
            self.engine.config.local_ai_port,
            self.engine.config.local_ai_model,
            text,
            instructions,
        )
        self.cleanup_worker.completed.connect(
            lambda result: self._cleanup_completed(entry_id, result, instructions)
        )
        self.cleanup_worker.failed.connect(self._cleanup_failed)
        self.cleanup_worker.finished.connect(self._cleanup_finished)
        self.cleanup_worker.start()

    def _cleanup_completed(self, entry_id: int, text: str, instructions: str) -> None:
        revision = self.engine.history.add_cleanup(
            entry_id,
            text,
            instructions,
            self.engine.config.local_ai_model,
        )
        if revision is None:
            self.status.setText("Cleanup not saved: the dictation was deleted")
            return
        self.cleanup_saved.emit()
        self.status.setText("Cleanup saved as a separate revision")

    def _cleanup_failed(self, message: str) -> None:
        self.ai_available = False
        self.cleanup_button.setVisible(False)
        self.status.setText("Cleanup failed")
        self.hint.setText(message)

    def _cleanup_finished(self) -> None:
        self.cleanup_button.setEnabled(self.ai_available)
        self.cleanup_worker = None

    def _show_history(self) -> None:
        dialog = HistoryDialog(self.engine.history, self, self.ai_available)
        dialog.cleanup_requested.connect(self._history_cleanup_requested)
        dialog.dictation_edited.connect(self._history_dictation_edited)
        self.cleanup_saved.connect(dialog.refresh)
        dialog.exec()

    def _history_dictation_edited(self, entry_id: int, text: str) -> None:
        if entry_id == self.latest_entry_id:
            self.transcript.setPlainText(text)

    def _history_cleanup_requested(self, entry_id: int, text: str) -> None:
        if not self.ai_available:
            self.status.setText("Connect a local AI model before requesting cleanup")
            return
        if self.cleanup_worker is not None and self.cleanup_worker.isRunning():
            self.status.setText("A cleanup request is already in flight")
            return
        self._start_cleanup(entry_id, text)

    def _show_settings(self) -> None:
        if self.engine.recording or self.engine.processing:
            self.status.setText("Finish the current dictation before changing settings")
            return
        if self.settings_dialog is not None:
            self.settings_dialog.raise_()
            self.settings_dialog.activateWindow()
            return

        try:
            self.settings_dialog = SettingsDialog(self.user_settings, self)
            self.settings_dialog.setWindowModality(Qt.WindowModality.ApplicationModal)
            self.settings_dialog.delete_history_requested.connect(self._delete_all_history)
            self.settings_dialog.accepted.connect(self._apply_settings)
            self.settings_dialog.finished.connect(self._settings_dialog_closed)
            self.settings_dialog.show()
            self.settings_dialog.raise_()
            self.settings_dialog.activateWindow()
        except Exception as error:
            self.settings_dialog = None
            self.status.setText("Could not open settings")
            self.hint.setText(str(error))

    def _settings_dialog_closed(self) -> None:
        self.settings_dialog = None

    def _delete_all_history(self) -> None:
        parent = self.settings_dialog
        answer = QMessageBox.question(
            parent,
            "Delete all history?",
            "This permanently deletes all saved dictations and their AI cleanup revisions. Continue?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            self.engine.history.delete_all()
        except sqlite3.Error as error:
            QMessageBox.warning(parent, "Could not delete history", str(error))
            return
        self.latest_entry_id = None
        self.transcript.clear()
        self._update_cleanup_visibility()
        QMessageBox.information(parent, "History deleted", "All dictation history was deleted.")

    def _apply_settings(self) -> None:
        if self.settings_dialog is None:
            return
        updated = self.settings_dialog.values()
        try:
            from dictmog import resolve_microphone

            microphone = resolve_microphone(updated.microphone)
            self.engine.microphone = microphone
            self.engine.config = replace(
                self.engine.config,
                microphone=updated.microphone,
                language=updated.language,
                type_output=updated.type_output,
                hotkey=updated.hotkey,
                local_ai_host=updated.local_ai_host,
                local_ai_port=updated.local_ai_port,
                local_ai_model=updated.local_ai_model,
                local_ai_enabled=updated.local_ai_enabled,
            )
            if updated.type_output and self.engine.keyboard is None:
                from pynput.keyboard import Controller

                self.engine.keyboard = Controller()
            elif not updated.type_output:
                self.engine.keyboard = None
            self.user_settings = updated
            save_settings(updated)
            self.hint.setText(f"{self.hotkey_label()} starts/stops dictation  •  Esc exits")
            self.status.setText("Settings saved")
            self._probe_ai()
            self._update_cleanup_visibility()
        except Exception as error:
            self.hint.setText(f"Could not save settings: {error}")

    def _start_hotkeys(self) -> None:
        def listen() -> None:
            hotkey_down = False

            def on_press(key: Any) -> bool | None:
                nonlocal hotkey_down
                if self.file_picker_open.is_set():
                    return None
                if key == keyboard.Key.esc:
                    self.exit_requested.emit()
                    return False
                if key_matches_hotkey(key, self.engine.config.hotkey, keyboard) and not hotkey_down:
                    hotkey_down = True
                    self.recording_toggle_requested.emit()
                return None

            def on_release(key: Any) -> None:
                nonlocal hotkey_down
                if key_matches_hotkey(key, self.engine.config.hotkey, keyboard):
                    hotkey_down = False

            try:
                check_hotkey_permissions()
                from pynput import keyboard

                with keyboard.Listener(on_press=on_press, on_release=on_release) as listener:
                    self.hotkey_listener = listener
                    listener.join()
            except Exception as error:
                self._engine_event("error", message=f"Global hotkey unavailable: {error}")

        self.hotkey_thread = threading.Thread(target=listen, name="dictmog-hotkeys", daemon=True)
        self.hotkey_thread.start()

    def closeEvent(self, event: Any) -> None:
        if self.engine.recording:
            self.engine.stop_recording()
        if self.hotkey_listener is not None:
            self.hotkey_listener.stop()
        if self.loading is not None and self.loading.isRunning():
            self.loading.wait(1000)
        if self.engine.worker is not None and self.engine.worker.is_alive():
            self.engine.worker.join(timeout=2)
        event.accept()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="dictmog desktop application")
    parser.add_argument("--microphone", type=microphone_arg, default=None)
    add_model_arguments(parser, default_device="cpu" if sys.platform == "win32" else "cuda")
    parser.add_argument("--language")
    parser.add_argument("--output-dir", type=Path, default=default_data_dir() / "recordings")
    parser.add_argument("--history-db", type=Path, default=default_data_dir() / "dictmog-history.sqlite3")
    parser.add_argument("--no-type", action="store_true")
    parser.add_argument("--hotkey", choices=tuple(HOTKEY_OPTIONS), default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    saved_settings = load_settings()
    configured_microphone = args.microphone if args.microphone is not None else saved_settings.microphone
    if args.microphone is None and isinstance(configured_microphone, str):
        # Migrate old numeric host-API identities and persist the stable form.
        try:
            microphone_index = resolve_microphone(configured_microphone)
            configured_microphone = (
                device_identity(microphone_index)
                if microphone_index is not None
                else None
            )
        except ValueError:
            configured_microphone = None
        if saved_settings.microphone != configured_microphone:
            saved_settings.microphone = configured_microphone
            save_settings(saved_settings)
    config = Config(
        microphone=configured_microphone,
        sample_rate=args.sample_rate,
        model_name=args.model or default_model(args.device_type),
        device_type=args.device_type,
        compute_type=args.compute_type,
        language=args.language if args.language is not None else saved_settings.language,
        output_dir=args.output_dir.expanduser().resolve(),
        history_db=args.history_db.expanduser().resolve(),
        type_output=not args.no_type and saved_settings.type_output,
        typing_interval=0.001,
        hotkey=args.hotkey if args.hotkey is not None else saved_settings.hotkey,
        local_ai_host=saved_settings.local_ai_host,
        local_ai_port=saved_settings.local_ai_port,
        local_ai_model=saved_settings.local_ai_model,
        local_ai_enabled=saved_settings.local_ai_enabled,
    )
    app = QApplication(sys.argv)
    app.setApplicationName("dictmog")
    app.setDesktopFileName("dictmog")
    app.setWindowIcon(QIcon(str(APP_ICON)))
    window = DictMogWindow(DictMog(config))
    window.engine_event.connect(window._on_engine_event)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
