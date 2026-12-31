#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
platform="$(uname -s)"
requirements="requirements.txt"
default_python="python3"
if [[ "$platform" == "Darwin" ]]; then
    requirements="requirements-macos.txt"
    if command -v python3.12 >/dev/null 2>&1; then
        default_python="python3.12"
    fi
fi
python_command="${PYTHON:-$default_python}"
install_desktop=1
install_system=1

usage() {
    cat <<'EOF'
Usage: ./install.sh [options]

Options:
  --no-system-deps   Do not install Ubuntu system packages with sudo.
  --no-desktop       Do not install the application launcher.
  -h, --help         Show this help.
EOF
}

while (($#)); do
    case "$1" in
        --no-system-deps) install_system=0 ;;
        --no-desktop) install_desktop=0 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done

if [[ "$install_system" == 1 && "$platform" == "Linux" && -x "$(command -v apt-get || true)" ]]; then
    if ! command -v sudo >/dev/null 2>&1; then
        echo "sudo is required to install Ubuntu system dependencies." >&2
        echo "Re-run with --no-system-deps if they are already installed." >&2
        exit 1
    fi
    sudo apt-get update
    sudo apt-get install -y libxcb-cursor0 libportaudio2 libsndfile1 python3-venv
fi

if ! command -v "$python_command" >/dev/null 2>&1; then
    echo "Python interpreter not found: $python_command" >&2
    exit 1
fi

venv_python="$project_dir/.venv/bin/python"
if [[ "$platform" == "Darwin" ]]; then
    check_python="$python_command"
    if [[ -x "$venv_python" ]]; then
        check_python="$venv_python"
    fi
    "$check_python" - <<'PY'
import platform
import sys

if (
    platform.machine() != "arm64"
    or not platform.mac_ver()[0]
    or int(platform.mac_ver()[0].split(".")[0]) < 15
    or sys.version_info[:2] != (3, 12)
):
    raise SystemExit(
        "Dictmog requires macOS 15+ on Apple silicon with native arm64 Python 3.12. "
        "If .venv uses a different interpreter, move it aside and rerun the installer."
    )
PY
fi

if [[ ! -x "$venv_python" ]]; then
    "$python_command" -m venv "$project_dir/.venv"
fi

"$venv_python" -m pip install -r "$project_dir/$requirements"
if [[ "$platform" == "Darwin" ]]; then
    "$venv_python" -m pip check
    "$venv_python" "$project_dir/verify_audio_decode.py" --mlx
else
    "$venv_python" "$project_dir/verify_audio_decode.py"
fi

if [[ "$install_desktop" == 1 && "$platform" == "Linux" ]]; then
    data_dir="${XDG_DATA_HOME:-$HOME/.local/share}"
    applications_dir="$data_dir/applications"
    mkdir -p "$applications_dir"

    # Escape replacement characters for sed while retaining spaces in paths.
    escaped_dir=$(printf '%s' "$project_dir" | sed 's/[&|]/\\&/g')
    sed \
        -e "s|^Exec=.*|Exec=$escaped_dir/run.sh|" \
        -e "s|^Icon=.*|Icon=$escaped_dir/dictmog.svg|" \
        "$project_dir/dictmog.desktop" > "$applications_dir/dictmog.desktop"

    if command -v update-desktop-database >/dev/null 2>&1; then
        update-desktop-database "$applications_dir" >/dev/null 2>&1 || true
    fi
    echo "Installed dictmog in the application menu."
elif [[ "$install_desktop" == 1 && "$platform" == "Darwin" ]]; then
    bundle="$HOME/Applications/Dictmog.app/Contents"
    mkdir -p "$bundle/MacOS" "$bundle/Resources"
    cp "$project_dir/dictmog.icns" "$bundle/Resources/"
    printf '#!/bin/bash\nexec %q "$@"\n' "$project_dir/run.sh" > "$bundle/MacOS/dictmog"
    chmod +x "$bundle/MacOS/dictmog"
    cat > "$bundle/Info.plist" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "https://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key>
    <string>Dictmog</string>
    <key>CFBundleIdentifier</key>
    <string>io.github.stephenmetzger99.dictmog</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleExecutable</key>
    <string>dictmog</string>
    <key>CFBundleIconFile</key>
    <string>dictmog.icns</string>
    <key>CFBundleVersion</key>
    <string>1</string>
    <key>LSMinimumSystemVersion</key>
    <string>15.0</string>
    <key>NSMicrophoneUsageDescription</key>
    <string>Dictmog uses the microphone to transcribe your speech locally.</string>
</dict>
</plist>
EOF
    echo "Installed Dictmog in $HOME/Applications."
fi

echo "dictmog installation complete. Launch it with: $project_dir/run.sh"
