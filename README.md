# dictmog

dictmog is a local desktop push-to-dictate application. It records from your
microphone, transcribes locally with Faster-Whisper, and types the result into
the currently focused application. The desktop shell is Python/PySide6; the
transcription engine remains in `dictmog.py`.

## Current support

This version is for **Ubuntu/Linux with an NVIDIA CUDA-capable GPU**. The
installer, CUDA dependencies, X11 integration, and global keyboard handling are
currently Linux-focused. macOS, Windows, Wayland-only sessions, and
non-NVIDIA CPU-only installations are not supported yet.

## Run

The launcher uses the project’s existing virtual environment:

```bash
./run.sh
```

To make Ubuntu’s application launcher and taskbar use the dictmog icon, install
the included desktop entry for your user account:

```bash
mkdir -p ~/.local/share/applications
cp dictmog.desktop ~/.local/share/applications/dictmog.desktop
update-desktop-database ~/.local/share/applications 2>/dev/null || true
```

After installing it, launch **dictmog** from the Applications overview. The
desktop entry uses the project’s current absolute path, so update `Exec` and
`Icon` in `dictmog.desktop` if the project directory moves.

The window shows a large animated waveform while recording. Click **Start
recording** or press the configured hotkey, speak, and press it again. The
transcription appears in the window and is typed at the focused cursor. Press
**Esc** to exit. Audio files are deleted after each transcription attempt.

Completed transcriptions are stored locally in `dictmog-history.sqlite3`, a
SQLite database inside the project directory. The **History** button opens a
searchable list with a short preview. Clicking an entry expands its full text;
double-clicking copies that text to the clipboard. Individual entries can be
deleted, and **Delete all history** requires confirmation. No audio is retained.

The **Settings** button currently controls the microphone, transcription
language, cursor insertion, and start/stop hotkey. Microphones are saved by
host API and device name rather than volatile device index. Settings are stored
per user and survive restarts; the default hotkey is Right Alt.

Settings also accepts an OpenAI-compatible local AI server. For the current
llama.cpp setup, use host `127.0.0.1`, port `8080`, then press **Refresh
models** to populate the model selector from `/v1/models`.

## Setup

For a new supported Ubuntu computer, run the included installer from the
project directory:

```bash
./install.sh
```

It installs the required Ubuntu libraries, creates or reuses `.venv`, installs
the Python dependencies, and registers dictmog in the application menu. Use
`./install.sh --no-system-deps` when the system libraries are already present,
or `./install.sh --no-desktop` when application-menu integration is not wanted.

On Ubuntu X11, install Qt’s XCB cursor library once. This is a system package,
not a Python package:

```bash
sudo apt update
sudo apt install libxcb-cursor0
```

Then install the Python runtime dependencies into the existing `.venv`:

```bash
.venv/bin/python -m pip install -r requirements.txt
```

The Faster-Whisper model is downloaded and cached locally on its first run.
An NVIDIA driver and CUDA-capable GPU are required for the current build.
The SQLite history database is created automatically on first launch.

## Options

```bash
./run.sh --microphone 10
./run.sh --microphone "part of device name"
./run.sh --language en
./run.sh --no-type
```

The current microphone can be inspected with the engine’s diagnostic command:

```bash
.venv/bin/python dictmog.py --list-devices
```
