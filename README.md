# dictmog

Dictmog is a free, open-source desktop dictation app built with privacy in
mind. It transcribes speech on your computer and can type the result directly
into the app you’re using. Your transcript history is stored locally, and
Dictmog collects no telemetry or personal data about you.

There’s no account to create and no subscription to pay for. Install Dictmog,
download the speech model once, and you’re ready to run your entire dictation
workflow offline.

## Features

- **Live dictation:** Use a global hotkey or the on-screen controls to record
  and optionally type the transcription at the focused cursor.
- **Voice Memo import:** Click **Upload file** to transcribe an iPhone Voice
  Memo (`.m4a`) locally without modifying the original.
- **Local history:** Search, copy, and edit saved transcriptions.
- **Optional AI cleanup:** Revise transcripts using a local AI server.

## Current support

- **macOS 15 or later, Apple silicon (M-series):** GPU transcription via Apple
  MLX (Metal), with an optional CPU backend. Intel Macs are not supported.
- **Ubuntu/Linux:** X11 with NVIDIA CUDA. Wayland-only sessions are not supported.
- **Windows x64:** CPU transcription or optional NVIDIA CUDA.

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
transcription appears in the window and can be typed into another app at the
focused cursor. Dictmog never automatically types into its own window. Press
**Esc** to exit. Temporary microphone recordings are deleted after each
transcription attempt.

To transcribe an iPhone Voice Memo, transfer its `.m4a` file to your computer
and click **Upload file** on the main screen. Dictmog transcribes the file
locally and saves the text in History without typing it at the cursor. The
original file is not changed or deleted. Only `.m4a` files are accepted.

Completed transcriptions are stored locally in `dictmog-history.sqlite3`. See
the platform setup below for its location. The **History** button opens a
searchable list beside a transcript pane. Cleanup revisions are grouped under
their dictation. Select an entry to read it, or double-click to copy its text.
Select a dictation and choose **Edit** to open a larger, resizable editor. Remove
any unwanted text and click **Save** before running AI cleanup, or **Cancel** to keep the saved text
unchanged. Individual entries can be deleted in History. To permanently remove
all dictations and their cleanup revisions, open **Settings → Delete all
history** and confirm. Dictmog does not keep a copy of the audio.

The **Settings** button currently controls the microphone, transcription
language, cursor insertion, and start/stop hotkey. Microphones are saved by
host API and device name rather than volatile device index. Settings are stored
per user and survive restarts; the default hotkey is Right Alt (Right Option on
macOS).

Settings also accepts an OpenAI-compatible local AI server. For the current
llama.cpp setup, first enable **local AI cleanup**, then use host `127.0.0.1`,
port `8080`, and press **Refresh models** to populate the model selector from
`/v1/models`. Local AI is disabled by default and is never contacted until it
is explicitly enabled.

Cleanup is optional and manual. When the selected local model is reachable, a
**Clean up** action appears for the latest dictation and in History. Cleanup uses
the current saved dictation text and saves its result as a separate revision with
its additional instructions. Only one cleanup request runs at a time.

## Setup

### macOS (Apple silicon)

Use a Mac with an Apple M-series chip, macOS 15 or later, and native ARM64
Python 3.12. Check the chip and macOS version in **Apple menu → About This
Mac**. In a Terminal not running under Rosetta, run from the project directory:

```bash
./install.sh
./run.sh
```

The Bash installer creates `.venv`, installs the macOS dependencies, and
checks audio decoding and Metal GPU execution. It adds **Dictmog.app** to
`~/Applications` with the Dictmog icon. Open it from Finder or use `./run.sh`.
Use `--no-desktop` to skip the Finder launcher. The installer does not need
`sudo`, extra Homebrew packages, or a separate `ffmpeg` executable. If Python
3.12 is not on your `PATH`, use `PYTHON=/path/to/python3.12 ./install.sh`.
If you move the project directory, rerun the installer to update the launcher.

In **System Settings → Privacy & Security**, allow **Microphone** access when
prompted, **Input Monitoring** for the global hotkey, and **Accessibility**
for typing into other apps. Enable permissions for Dictmog or the application
hosting it (for example, Terminal) as identified by macOS, then quit and reopen
it. If you skip keyboard permissions, you can still use the recording buttons
and copy the transcript.
Use `./run.sh --no-type` to disable automatic typing.

The first launch downloads the MLX Whisper Large v3 Turbo model from Hugging
Face if it is not already cached. Transcription then runs locally on the GPU;
the app displays **GPU (MLX)**. To use the CPU instead, run
`./run.sh --device-type cpu`; it uses a separate Faster-Whisper model. If you
pass `--model`, choose the model format for the selected backend.

Settings, history, and temporary recordings are stored in
`~/Library/Application Support/dictmog`. To recheck GPU availability without
downloading a model, run `.venv/bin/python verify_audio_decode.py --mlx`.

### Windows (x64)

Use an organization-approved 64-bit Python 3.12 installation. From PowerShell
in the project directory, run `./install.ps1`. The installer creates `.venv`,
installs the Windows dependency set, checks imports, and adds a per-user Start
Menu shortcut with the Dictmog icon. Rerun the installer to update an existing
shortcut. It needs no administrator rights. If your organization blocks
PowerShell scripts, follow its approved script-signing or deployment process;
the installer does not change execution policy.

Use `./install.ps1 -Gpu` only on a machine with a compatible NVIDIA driver.
This installs the pinned Windows CUDA libraries and configures the shortcut for
CUDA inference. Without `-Gpu`, Windows uses CPU inference. `-NoDesktop` skips
the Start Menu entry. For a company-provided wheel directory, use
`./install.ps1 -Wheelhouse 'C:\path\to\approved-wheels'`; pip will then use
only that directory. The wheelhouse must contain all direct and transitive
dependencies. For a fully reproducible deployment, provide a complete
hash-pinned requirements file with `-LockFile 'C:\path\to\windows.lock'`,
ideally together with `-Wheelhouse`. Prepare separate CPU and GPU lock files
for Python 3.12 x64 using your organization's approved package source. The
included Windows requirements pin direct dependencies, but transitive packages
are resolved at installation time unless a lock file is supplied.

The virtual environment isolates Python packages. Python, the Microsoft Visual
C++ runtime, a working microphone and audio driver, and (for GPU use) a
compatible NVIDIA GPU and driver are system prerequisites. The default install
needs access to PyPI or your organization's Python package index; an approved
wheelhouse can be used instead. The speech model downloads from Hugging Face
on first launch unless it is already cached, so allow that download or prefill
the cache on machines without internet access. Windows settings are under
`%APPDATA%`, while history and temporary recordings are under
`%LOCALAPPDATA%\dictmog`.
For diagnostics, run `.\.venv\Scripts\python.exe app.py` from PowerShell.

### Ubuntu/Linux

Have Python 3, a working microphone, an X11 desktop session, and an
NVIDIA GPU with its driver available. The installer uses `sudo` to install
Ubuntu packages unless `--no-system-deps` is set, and needs access to a Python
package index. The speech model also needs a first-run download from Hugging
Face unless it is already cached.

For a new supported Ubuntu computer, run the included installer from the
project directory:

```bash
./install.sh
```

It installs the required Ubuntu libraries, creates or reuses `.venv`, installs
the Python dependencies, and registers dictmog in the application menu. Use
`./install.sh --no-system-deps` when the system libraries are already present,
or `./install.sh --no-desktop` when application-menu integration is not wanted.

The SQLite history database is created inside the project directory on first
launch.

### Agentic installation prompt

Copy the prompt below into a coding agent that has access to this project and
the computer where you want to install dictmog:

```text
Install dictmog on this computer using the instructions in README.md. First,
identify the operating system, CPU architecture, Python version, graphics
hardware, available microphone, and any organization-approved package source.
Check what is already installed before changing the system.

On macOS, require an Apple silicon Mac, macOS 15 or later, and native arm64
Python 3.12 (not Rosetta). Use install.sh from a native terminal; set PYTHON
to the approved Python 3.12 executable if needed. Do not use sudo. Run
./run.sh or open Dictmog.app from ~/Applications to use the default MLX GPU
backend. If Microphone, Input Monitoring, or Accessibility access is missing
or requested, ask me to grant it to Dictmog or its host app in System Settings
and relaunch. Do not
bypass the permissions. If you cannot open a local desktop session, report
which interactive checks I need to do.

On Windows x64, use an approved Python 3.12 x64 installation. Check for the
Microsoft Visual C++ runtime and working audio drivers. Use install.ps1 to
create the project .venv and install dependencies. Use -Gpu only if a compatible
NVIDIA GPU and driver are present; otherwise use the default CPU mode. If an
approved wheelhouse or complete hash-locked requirements file is available,
pass it with -Wheelhouse or -LockFile. Use -NoDesktop if I do not want a Start
Menu shortcut.

On supported Ubuntu/Linux, check for Python 3, an X11 desktop session, a
working microphone, and an NVIDIA GPU and driver. Use install.sh; it installs
the required Ubuntu packages and Python dependencies into .venv. Use
--no-system-deps only if those packages are already installed, and
--no-desktop if I do not want an application launcher.

The installers cannot provide Python itself on macOS or Windows, hardware
drivers, the Windows Visual C++ runtime, or access to package and model
downloads. Use the organization's approved methods for those prerequisites.
Do not bypass company script or software policies. If a required prerequisite
is unavailable, tell me exactly what is missing and stop at that step.

After installing, run dependency checks, launch the app, and verify microphone
capture, transcription, global hotkey, typing into another app, and (if
selected) GPU inference. The speech model may need its first download from
Hugging Face or a prefilled cache. Report what passed, what could not be tested,
and any remaining setup I need to do.
```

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
