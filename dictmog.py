"""Local, push-to-dictate speech transcription.

Right Alt (Right Option on macOS) starts and stops a recording. Once Whisper
has transcribed the audio, the result is typed into the focused application.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import sounddevice as sd
import soundfile as sf

from history import HistoryStore
from settings import settings_path


APP_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = "deepdml/faster-whisper-large-v3-turbo-ct2"
DEFAULT_MLX_MODEL = "mlx-community/whisper-large-v3-turbo"
HOTKEY_OPTIONS = {
    "alt_r": "Right Option" if sys.platform == "darwin" else "Right Alt",
    "ctrl_r": "Right Control" if sys.platform == "darwin" else "Right Ctrl",
    "f8": "F8",
    "f9": "F9",
    "f10": "F10",
}
_dll_directory_handles: list[Any] = []


@dataclass(frozen=True)
class Config:
    microphone: str | int | None
    sample_rate: int | None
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


def hotkey_label(hotkey: str) -> str:
    return HOTKEY_OPTIONS.get(hotkey, HOTKEY_OPTIONS["alt_r"])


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


class MlxWhisper:
    # The cached model must stay on the same thread as its MLX streams.
    _worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dictmog-mlx")

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._worker.submit(self._load).result()

    def _load(self) -> None:
        import mlx.core as mx
        from mlx_whisper.transcribe import ModelHolder

        if not mx.metal.is_available():
            raise RuntimeError("MLX cannot access the Apple GPU. Use native Python or launch with --device-type cpu.")
        with mx.stream(mx.gpu):
            # Warm the same model cache used by mlx_whisper.transcribe.
            ModelHolder.get_model(self.model_name, mx.float16)

    def transcribe(self, audio_file: Path, language: str | None) -> tuple[str, str, float]:
        from faster_whisper.audio import decode_audio
        from faster_whisper.vad import VadOptions, collect_chunks, get_speech_timestamps
        from mlx_whisper.audio import SAMPLE_RATE

        # Pass decoded samples to MLX so WAV and M4A work without an ffmpeg executable.
        audio = decode_audio(str(audio_file), sampling_rate=SAMPLE_RATE)
        duration = len(audio) / SAMPLE_RATE
        speech = get_speech_timestamps(audio, VadOptions(), sampling_rate=SAMPLE_RATE)
        if not speech:
            return "", language or "", duration
        chunks, _ = collect_chunks(audio, speech, sampling_rate=SAMPLE_RATE)
        text, detected_language = self._worker.submit(self._decode, np.concatenate(chunks), language).result()
        return text, detected_language, duration

    def _decode(self, audio: np.ndarray, language: str | None) -> tuple[str, str]:
        import mlx.core as mx
        from mlx_whisper import transcribe

        with mx.stream(mx.gpu):
            result = transcribe(audio, path_or_hf_repo=self.model_name, language=language)
        return result["text"].strip(), result["language"]


class DictMog:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.microphone = resolve_microphone(config.microphone)
        self.history = HistoryStore(config.history_db)
        self.model: Any = None
        self.keyboard: Any = None
        self.typing_paused = threading.Event()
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
        print("Loading dictmog...")
        print(f"Loading model: {self.config.model_name}")
        if self.config.device_type == "mlx":
            self.model = MlxWhisper(self.config.model_name)
        else:
            if self.config.device_type == "cuda":
                preload_cuda_libraries()
            from faster_whisper import WhisperModel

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
        print(f"\nRecording... Press {hotkey_label(self.config.hotkey)} to stop.")

    def stop_recording(self) -> None:
        with self.state_lock:
            if not self.recording or self.stream is None:
                return
            self.recording = False
            self.processing = True
            stream, self.stream = self.stream, None
            sample_rate = self.config.sample_rate
            if sample_rate is None:
                sample_rate = round(stream.samplerate)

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
        sf.write(recording_path, audio, sample_rate)

        duration = len(audio) / sample_rate
        print(f"Captured {duration:.2f} seconds")
        print(f"Saved: {recording_path}")
        self._start_transcription(
            recording_path,
            from_microphone=True,
            duration_seconds=duration,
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
            if self.config.device_type == "mlx":
                text, language, audio_duration = self.model.transcribe(audio_file, self.config.language)
            else:
                options: dict[str, Any] = {"beam_size": 5, "vad_filter": True}
                if self.config.language:
                    options["language"] = self.config.language
                segments, info = self.model.transcribe(str(audio_file), **options)
                text, language, audio_duration = transcript_text(segments), info.language, info.duration

            if not text:
                self.last_transcript = ""
                self._notify("transcript", text="", language=language, imported=not from_microphone)
                print("No speech detected.")
                return

            self.last_transcript = text
            self.last_language = language
            duration = audio_duration if duration_seconds is None else duration_seconds
            entry = self.history.add(text, language, duration)
            self.last_entry_id = entry.entry_id
            self._notify("transcript", text=text, language=language, entry_id=entry.entry_id)
            print(f"\n{text}\nLanguage: {language}")
            if from_microphone and self.type_text(text + " "):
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

    def type_text(self, text: str) -> bool:
        if self.keyboard is None or self.typing_paused.is_set():
            return False
        if sys.platform == "darwin":
            from HIServices import AXIsProcessTrusted

            if not AXIsProcessTrusted():
                raise RuntimeError("Enable Accessibility for Dictmog or its host app to type at the cursor.")
        # A tiny interval prevents some Electron applications from dropping
        # simulated key events during long dictations.
        for character in text:
            keyboard = self.keyboard
            if keyboard is None or self.typing_paused.is_set():
                return False
            keyboard.type(character)
            if self.config.typing_interval:
                time.sleep(self.config.typing_interval)
        return True

    def run(self) -> None:
        from pynput import keyboard

        check_hotkey_permissions()
        self.load()
        microphone_name = sd.query_devices(self.microphone, "input")["name"]
        print(f"Microphone: {microphone_name}")
        print("\ndictmog ready.")
        print(f"{hotkey_label(self.config.hotkey)}: start / stop recording")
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


def check_hotkey_permissions() -> None:
    if sys.platform == "darwin":
        from Quartz import CGPreflightListenEventAccess

        if not CGPreflightListenEventAccess():
            raise RuntimeError("Enable Input Monitoring for Dictmog or its host app, then relaunch.")


def add_model_arguments(parser: argparse.ArgumentParser, *, default_device: str) -> None:
    macos = sys.platform == "darwin"
    parser.add_argument("--sample-rate", type=int, default=None if macos else 44100)
    parser.add_argument("--model", help="model repo or local path in the selected backend's format")
    parser.add_argument(
        "--device-type", choices=("mlx", "cpu") if macos else ("cuda", "cpu"),
        default="mlx" if macos else default_device,
    )
    parser.add_argument("--compute-type", default="int8_float32", help="Faster-Whisper compute type (CPU/CUDA)")


def default_model(device_type: str) -> str:
    return DEFAULT_MLX_MODEL if device_type == "mlx" else DEFAULT_MODEL


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-devices", action="store_true", help="list audio devices and exit")
    default_microphone = os.environ.get("DICTMOG_MICROPHONE", None if sys.platform == "darwin" else "10")
    parser.add_argument(
        "--microphone",
        type=microphone_arg,
        default=microphone_arg(default_microphone) if default_microphone is not None else None,
        help="input device index or unique name fragment",
    )
    add_model_arguments(parser, default_device="cuda")
    data_dir = settings_path().parent if sys.platform == "darwin" else APP_DIR
    parser.add_argument("--language", help="lock transcription language, such as en")
    parser.add_argument("--output-dir", type=Path, default=data_dir / "recordings")
    parser.add_argument("--history-db", type=Path, default=data_dir / "dictmog-history.sqlite3")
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
        model_name=args.model or default_model(args.device_type),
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
