"""Local, push-to-dictate speech transcription.

Right Alt starts and stops a recording. Once Faster-Whisper has transcribed the
audio, the result is typed into whichever application currently has focus.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import sounddevice as sd
import soundfile as sf

from history import HistoryStore


APP_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = "deepdml/faster-whisper-large-v3-turbo-ct2"
HOTKEY_OPTIONS = {
    "alt_r": "Right Alt",
    "ctrl_r": "Right Ctrl",
    "f8": "F8",
    "f9": "F9",
    "f10": "F10",
}
_dll_directory_handles: list[Any] = []


@dataclass(frozen=True)
class Config:
    microphone: str | int | None
    sample_rate: int
    model_name: str
    device_type: str
    compute_type: str
    language: str | None
    output_dir: Path
    history_db: Path
    type_output: bool
    typing_interval: float
    hotkey: str = "alt_r"
    local_ai_host: str = "127.0.0.1"
    local_ai_port: int = 8080
    local_ai_model: str = ""
    local_ai_enabled: bool = False


def microphone_arg(value: str) -> str | int:
    """Allow either a PortAudio device index or part of a device name."""
    try:
        return int(value)
    except ValueError:
        return value


def device_identity(index: int, device: dict[str, Any] | None = None) -> str:
    """Return an identity that does not depend on PortAudio's numeric indexes."""
    device = device or sd.query_devices(index)
    host_api = sd.query_hostapis()[device["hostapi"]]
    return f"{host_api['name']}::{device['name']}"


def resolve_microphone(requested: str | int | None) -> int | None:
    """Resolve a microphone name fragment to an input-capable device index."""
    if requested is None or isinstance(requested, int):
        return requested

    needle = requested.casefold()
    # Older versions stored the numeric host-API index (for example
    # ``0::Blue Microphones``). Keep those settings usable during migration.
    legacy_device_name = requested.split("::", 1)[1] if "::" in requested else ""
    matches = []
    for index, device in enumerate(sd.query_devices()):
        if device["max_input_channels"] <= 0:
            continue
        identity = device_identity(index, device).casefold()
        device_name = device["name"].casefold()
        if (
            needle == identity
            or needle == device_name
            or needle in device_name
            or legacy_device_name.casefold() == device_name
        ):
            matches.append(index)
    if not matches:
        raise ValueError(f"No input device contains {requested!r}; use --list-devices")
    if len(matches) > 1:
        names = ", ".join(f"{index}: {sd.query_devices(index)['name']}" for index in matches)
        raise ValueError(f"Microphone name is ambiguous ({names}); use its numeric index")
    return matches[0]


def transcript_text(segments: Any) -> str:
    """Join Whisper segments without retaining its decorative whitespace."""
    return " ".join(segment.text.strip() for segment in segments if segment.text.strip())


def key_matches_hotkey(key: Any, hotkey: str, keyboard_module: Any) -> bool:
    """Match configured hotkey names without exposing pynput to settings."""
    if hotkey == "alt_r" and os.name == "nt":
        # Windows keyboard layouts may report the physical Right Alt as AltGr.
        alt_gr = getattr(keyboard_module.Key, "alt_gr", None)
        if alt_gr is not None and key == alt_gr:
            return True
    key_map = {
        "alt_r": keyboard_module.Key.alt_r,
        "ctrl_r": keyboard_module.Key.ctrl_r,
        "f8": keyboard_module.Key.f8,
        "f9": keyboard_module.Key.f9,
        "f10": keyboard_module.Key.f10,
    }
    return key == key_map.get(hotkey, keyboard_module.Key.alt_r)


def preload_cuda_libraries() -> None:
    """Make pip-installed NVIDIA libraries visible to CTranslate2."""
    try:
        import nvidia.cublas
        import nvidia.cudnn
    except ImportError:
        return

    library_dirs = []
    for package in (nvidia.cublas, nvidia.cudnn):
        root = Path(package.__path__[0])
        library_dirs.append(root / ("bin" if os.name == "nt" else "lib"))
    if os.name == "nt":
        # CTranslate2 may use the standard Windows DLL search path rather than
        # the directories registered with add_dll_directory.
        current_path = os.environ.get("PATH", "")
        existing_paths = current_path.split(os.pathsep) if current_path else []
        known_paths = {os.path.normcase(os.path.normpath(path)) for path in existing_paths}
        new_paths = []
        for directory in library_dirs:
            if directory.is_dir():
                _dll_directory_handles.append(os.add_dll_directory(str(directory)))
                normalized = os.path.normcase(os.path.normpath(str(directory)))
                if normalized not in known_paths:
                    new_paths.append(str(directory))
                    known_paths.add(normalized)
        if new_paths:
            os.environ["PATH"] = os.pathsep.join([*new_paths, *existing_paths])
        return
    current = os.environ.get("LD_LIBRARY_PATH", "")
    os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(
        [*(str(path) for path in library_dirs), current]
    ).rstrip(os.pathsep)

    # LD_LIBRARY_PATH is normally read when the process starts. Preloading here
    # also supports launching directly from an already-active virtualenv.
    for pattern in ("libcublas.so.12", "libcudnn.so.9"):
        for directory in library_dirs:
            candidate = directory / pattern
            if candidate.exists():
                ctypes.CDLL(str(candidate), mode=ctypes.RTLD_GLOBAL)
                break


class DictMog:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.microphone = resolve_microphone(config.microphone)
        self.history = HistoryStore(config.history_db)
        self.model: Any = None
        self.keyboard: Any = None
        self.stream: sd.InputStream | None = None
        self.audio_frames: list[np.ndarray] = []
        self.audio_lock = threading.Lock()
        self.state_lock = threading.Lock()
        self.recording = False
        self.processing = False
        self.hotkey_down = False
        self.worker: threading.Thread | None = None
        self.audio_level = 0.0
        self.last_transcript = ""
        self.last_entry_id: int | None = None
        self.last_language = ""
        self.last_error = ""

    def _notify(self, event: str, **payload: Any) -> None:
        """Publish engine state for a GUI without coupling the engine to it."""
        del event, payload

    def set_event_handler(self, handler: Any) -> None:
        """Set a callable receiving ``(event_name, **payload)`` notifications."""
        self._notify = handler

    def load(self) -> None:
        if self.config.device_type == "cuda":
            preload_cuda_libraries()

        from faster_whisper import WhisperModel

        print("Loading dictmog...")
        print(f"Loading model: {self.config.model_name}")
        self.model = WhisperModel(
            self.config.model_name,
            device=self.config.device_type,
            compute_type=self.config.compute_type,
        )

        if self.config.type_output:
            from pynput.keyboard import Controller

            self.keyboard = Controller()

    def audio_callback(self, indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        del frames, time_info
        if status:
            print(f"Audio status: {status}", file=sys.stderr)
        self.audio_level = min(1.0, float(np.sqrt(np.mean(indata * indata))) * 8.0)
        with self.audio_lock:
            self.audio_frames.append(indata.copy())

    def start_recording(self) -> None:
        with self.state_lock:
            if self.recording:
                return
            if self.processing:
                print("Still transcribing the previous recording.")
                return
            with self.audio_lock:
                self.audio_frames.clear()
            self.audio_level = 0.0

            try:
                self.stream = sd.InputStream(
                    device=self.microphone,
                    samplerate=self.config.sample_rate,
                    channels=1,
                    dtype="float32",
                    callback=self.audio_callback,
                )
                self.stream.start()
                self.recording = True
            except Exception as error:
                self.stream = None
                self.last_error = str(error)
                self._notify("error", message=self.last_error)
                print(f"Recording error: {error}", file=sys.stderr)
                return

        self._notify("recording", active=True)
        print(f"\nRecording... Press {HOTKEY_OPTIONS.get(self.config.hotkey, 'Right Alt')} to stop.")

    def stop_recording(self) -> None:
        with self.state_lock:
            if not self.recording or self.stream is None:
                return
            self.recording = False
            self.processing = True
            stream, self.stream = self.stream, None

        try:
            stream.stop()
            stream.close()
        except Exception as error:
            print(f"Stream error: {error}", file=sys.stderr)

        with self.audio_lock:
            frames = self.audio_frames.copy()
            self.audio_frames.clear()

        if not frames:
            print("No audio captured.")
            with self.state_lock:
                self.processing = False
            self._notify("ready")
            return

        audio = np.concatenate(frames, axis=0)
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        recording_path = self.config.output_dir / f"dictation-{timestamp}.wav"
        sf.write(recording_path, audio, self.config.sample_rate)

        print(f"Captured {len(audio) / self.config.sample_rate:.2f} seconds")
        print(f"Saved: {recording_path}")
        self._start_transcription(
            recording_path,
            from_microphone=True,
            duration_seconds=len(audio) / self.config.sample_rate,
        )

    def import_voice_memo(self, audio_file: Path) -> None:
        if audio_file.suffix.casefold() != ".m4a":
            raise ValueError("Choose an iPhone Voice Memo (.m4a).")
        with self.state_lock:
            if self.model is None:
                raise RuntimeError("The transcription model is not ready.")
            if self.recording or self.processing:
                raise RuntimeError("Wait for the current recording or transcription to finish.")
            self.processing = True
        self._start_transcription(audio_file, from_microphone=False)

    def _start_transcription(
        self, audio_file: Path, *, from_microphone: bool, duration_seconds: float | None = None
    ) -> None:
        print("Transcribing...")
        self.worker = threading.Thread(
            target=self.transcribe,
            args=(audio_file,),
            kwargs={"from_microphone": from_microphone, "duration_seconds": duration_seconds},
            name="dictmog-transcription",
        )
        self._notify("processing", path=str(audio_file))
        self.worker.start()

    def transcribe(
        self, audio_file: Path, *, from_microphone: bool, duration_seconds: float | None = None
    ) -> None:
        try:
            options: dict[str, Any] = {"beam_size": 5, "vad_filter": True}
            if self.config.language:
                options["language"] = self.config.language
            segments, info = self.model.transcribe(str(audio_file), **options)
            text = transcript_text(segments)

            if not text:
                self.last_transcript = ""
                self._notify("transcript", text="", language=info.language, imported=not from_microphone)
                print("No speech detected.")
                return

            self.last_transcript = text
            self.last_language = info.language
            duration = info.duration if duration_seconds is None else duration_seconds
            entry = self.history.add(text, info.language, duration)
            self.last_entry_id = entry.entry_id
            self._notify("transcript", text=text, language=info.language, entry_id=entry.entry_id)
            print(f"\n{text}\nLanguage: {info.language}")
            if from_microphone and self.keyboard is not None:
                self.type_text(text + " ")
                print("Typed at cursor.")
        except Exception as error:
            self.last_error = str(error)
            self._notify("error", message=self.last_error)
            print(f"Transcription error: {error}", file=sys.stderr)
        finally:
            if from_microphone:
                try:
                    audio_file.unlink(missing_ok=True)
                except OSError as error:
                    print(f"Could not delete recording {audio_file}: {error}", file=sys.stderr)
            with self.state_lock:
                self.processing = False
            self._notify("ready")
            print("Ready for next recording.\n")

    def type_text(self, text: str) -> None:
        # A tiny interval prevents some Electron applications from dropping
        # simulated key events during long dictations.
        for character in text:
            self.keyboard.type(character)
            if self.config.typing_interval:
                time.sleep(self.config.typing_interval)

    def run(self) -> None:
        from pynput import keyboard

        self.load()
        microphone_name = sd.query_devices(self.microphone, "input")["name"]
        print(f"Microphone: {microphone_name}")
        print("\ndictmog ready.")
        print(f"{HOTKEY_OPTIONS.get(self.config.hotkey, 'Right Alt')}: start / stop recording")
        print("Esc: exit\n")

        def on_press(key: Any) -> bool | None:
            if key == keyboard.Key.esc:
                if self.recording:
                    self.stop_recording()
                print("\nExiting dictmog...")
                return False
            if key_matches_hotkey(key, self.config.hotkey, keyboard) and not self.hotkey_down:
                self.hotkey_down = True
                if self.recording:
                    self.stop_recording()
                else:
                    self.start_recording()
            return None

        def on_release(key: Any) -> None:
            if key_matches_hotkey(key, self.config.hotkey, keyboard):
                self.hotkey_down = False

        with keyboard.Listener(on_press=on_press, on_release=on_release) as listener:
            listener.join()

        if self.worker is not None and self.worker.is_alive():
            print("Waiting for the final transcription...")
            self.worker.join()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-devices", action="store_true", help="list audio devices and exit")
    parser.add_argument(
        "--microphone",
        type=microphone_arg,
        default=microphone_arg(os.environ.get("DICTMOG_MICROPHONE", "10")),
        help="input device index or unique name fragment (default: 10)",
    )
    parser.add_argument("--sample-rate", type=int, default=44100)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device-type", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--compute-type", default="int8_float32")
    parser.add_argument("--language", help="lock transcription language, such as en")
    parser.add_argument("--output-dir", type=Path, default=APP_DIR / "recordings")
    parser.add_argument("--history-db", type=Path, default=APP_DIR / "dictmog-history.sqlite3")
    parser.add_argument("--no-type", action="store_true", help="print transcription without typing it")
    parser.add_argument("--hotkey", choices=tuple(HOTKEY_OPTIONS), default="alt_r")
    parser.add_argument("--typing-interval", type=float, default=0.001)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.list_devices:
        print(sd.query_devices())
        return 0

    config = Config(
        microphone=args.microphone,
        sample_rate=args.sample_rate,
        model_name=args.model,
        device_type=args.device_type,
        compute_type=args.compute_type,
        language=args.language,
        output_dir=args.output_dir.expanduser().resolve(),
        history_db=args.history_db.expanduser().resolve(),
        type_output=not args.no_type,
        typing_interval=max(0.0, args.typing_interval),
        hotkey=args.hotkey,
    )
    try:
        DictMog(config).run()
    except Exception as error:
        print(f"dictmog could not start: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\ndictmog stopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
