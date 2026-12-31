# Install dictmog for the current Windows user. Requires approved Python 3.12 x64.
param(
    [switch]$Gpu,
    [switch]$NoDesktop,
    [string]$Wheelhouse = "",
    [string]$LockFile = ""
)

$ErrorActionPreference = 'Stop'
$projectDir = $PSScriptRoot
$venvDir = Join-Path $projectDir '.venv'
$venvPython = Join-Path $venvDir 'Scripts\python.exe'
$requirements = Join-Path $projectDir 'requirements-windows.txt'
$gpuRequirements = Join-Path $projectDir 'requirements-windows-gpu.txt'

function Invoke-Checked([string]$Executable, [string[]]$Arguments) {
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed (exit $LASTEXITCODE): $Executable $($Arguments -join ' ')"
    }
}

if (-not (Test-Path $venvPython)) {
    if (Test-Path $venvDir) {
        throw 'An incompatible .venv already exists. Use a clean project directory for the Windows installation.'
    }
    $launcher = Get-Command py -ErrorAction SilentlyContinue
    if ($launcher) {
        $basePython = & py -3.12 -c 'import sys; print(sys.executable)' 2>$null
    } else {
        $basePython = & python -c 'import sys; print(sys.executable)' 2>$null
    }
    if ($LASTEXITCODE -ne 0 -or -not $basePython) {
        throw 'Python 3.12 x64 is required. Install an organization-approved copy and rerun this installer.'
    }
    Invoke-Checked $basePython @('-c', "import sys,struct; assert sys.version_info[:2] == (3,12) and struct.calcsize('P') == 8, 'Python 3.12 x64 required'")
    Invoke-Checked $basePython @('-m', 'venv', $venvDir)
}

Invoke-Checked $venvPython @('-c', "import sys,struct; assert sys.version_info[:2] == (3,12) and struct.calcsize('P') == 8, 'Recreate .venv with Python 3.12 x64'")
$pipArgs = @('-m', 'pip', 'install', '--disable-pip-version-check', '--no-input', '--only-binary=:all:')
if ($Wheelhouse) {
    $resolvedWheelhouse = (Resolve-Path $Wheelhouse).Path
    $pipArgs += @('--no-index', '--find-links', $resolvedWheelhouse)
}
if ($LockFile) {
    # A complete, hash-locked requirements file pins transitive wheels too.
    $resolvedLockFile = (Resolve-Path $LockFile).Path
    Invoke-Checked $venvPython ($pipArgs + @('--require-hashes', '-r', $resolvedLockFile))
} else {
    Invoke-Checked $venvPython ($pipArgs + @('-r', $requirements))
    if ($Gpu) {
        Invoke-Checked $venvPython ($pipArgs + @('-r', $gpuRequirements))
    }
}
Invoke-Checked $venvPython @('-m', 'pip', 'check')
Invoke-Checked $venvPython @('-c', "import PySide6, faster_whisper, sounddevice, soundfile, pynput, ctranslate2; print('dictmog dependencies import successfully')")
Invoke-Checked $venvPython @((Join-Path $projectDir 'verify_audio_decode.py'))
if ($Gpu) {
    Invoke-Checked $venvPython @('-c', "import nvidia.cublas, nvidia.cudnn; print('NVIDIA Python libraries import successfully')")
}

if (-not $NoDesktop) {
    $menuDir = Join-Path ([Environment]::GetFolderPath('Programs')) 'dictmog'
    New-Item -ItemType Directory -Force -Path $menuDir | Out-Null
    $shortcutPath = Join-Path $menuDir 'dictmog.lnk'
    $shell = New-Object -ComObject WScript.Shell
    $shortcut = $shell.CreateShortcut($shortcutPath)
    $shortcut.TargetPath = Join-Path $venvDir 'Scripts\pythonw.exe'
    $shortcut.Arguments = '"' + (Join-Path $projectDir 'app.py') + '"' + $(if ($Gpu) { ' --device-type cuda' } else { '' })
    $shortcut.WorkingDirectory = $projectDir
    $shortcut.IconLocation = (Join-Path $projectDir 'dictmog.ico') + ',0'
    $shortcut.Description = 'dictmog local dictation'
    $shortcut.Save()
    Write-Host "Start Menu shortcut: $shortcutPath"
}

Write-Host 'dictmog installation complete.'
Write-Host "For diagnostics: & `"$venvPython`" `"$(Join-Path $projectDir 'app.py')`""
