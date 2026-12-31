"""Small, platform-neutral user settings store for dictmog."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


def default_microphone() -> int | None:
    return None if os.name == "nt" or sys_platform() == "darwin" else 10


@dataclass
class UserSettings:
    microphone: str | int | None = field(default_factory=default_microphone)
    language: str | None = None
    type_output: bool = True
    hotkey: str = "alt_r"
    local_ai_host: str = "127.0.0.1"
    local_ai_port: int = 8080
    local_ai_model: str = ""
    local_ai_enabled: bool = False


def settings_path() -> Path:
    if os.name == "nt":
        root = Path(os.environ.get("APPDATA", Path.home()))
    elif sys_platform() == "darwin":
        root = Path.home() / "Library" / "Application Support"
    else:
        root = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return root / "dictmog" / "settings.json"


def sys_platform() -> str:
    # Kept behind a function to make platform selection easy to replace later.
    import sys

    return sys.platform


def load_settings() -> UserSettings:
    try:
        data: dict[str, Any] = json.loads(settings_path().read_text())
        return UserSettings(
            microphone=data.get("microphone", default_microphone()),
            language=data.get("language"),
            type_output=bool(data.get("type_output", True)),
            hotkey=str(data.get("hotkey", "alt_r")),
            local_ai_host=str(data.get("local_ai_host", "127.0.0.1")),
            local_ai_port=int(data.get("local_ai_port", 8080)),
            local_ai_model=str(data.get("local_ai_model", "")),
            local_ai_enabled=bool(data.get("local_ai_enabled", False)),
        )
    except (OSError, ValueError, TypeError):
        return UserSettings()


def save_settings(settings: UserSettings) -> None:
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(settings), indent=2) + "\n")
