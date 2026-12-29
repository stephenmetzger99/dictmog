#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_command="${PYTHON:-python3}"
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

if [[ "$install_system" == 1 && "$(uname -s)" == "Linux" && -x "$(command -v apt-get || true)" ]]; then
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
if [[ ! -x "$venv_python" ]]; then
    "$python_command" -m venv "$project_dir/.venv"
fi

"$venv_python" -m pip install -r "$project_dir/requirements.txt"
"$venv_python" "$project_dir/verify_audio_decode.py"

if [[ "$install_desktop" == 1 && "$(uname -s)" == "Linux" ]]; then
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
fi

echo "dictmog installation complete. Launch it with: $project_dir/run.sh"
