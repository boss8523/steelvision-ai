$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

function Find-Python {
    param([string[]]$Candidates, [string]$Probe)
    foreach ($candidate in $Candidates) {
        if ($candidate -and (Test-Path -LiteralPath $candidate -PathType Leaf)) {
            try {
                & $candidate -c $Probe 2>$null
                if ($LASTEXITCODE -eq 0) { return $candidate }
            } catch { continue }
        }
    }
}

$probe = 'import flask, numpy, onnxruntime, PIL, waitress'
$version = 'import sys; sys.exit(not (sys.version_info >= (3, 12) and sys.maxsize > 2**32))'
$venv = Join-Path $PSScriptRoot '.venv-steelvision/Scripts/python.exe'
$python = Find-Python @($venv, '.venv/Scripts/python.exe') $probe
if (-not $python) {
    $candidates = @(
        (Join-Path $env:LOCALAPPDATA 'Programs/Python/Python312/python.exe'),
        (Join-Path $env:LOCALAPPDATA 'Python/pythoncore-3.12-64/python.exe'),
        (Join-Path $env:LOCALAPPDATA 'Python/pythoncore-3.14-64/python.exe')
    )
    $launcher = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($launcher) {
        try {
            $registered = & $launcher.Source -3.12 -c 'import sys; print(sys.executable)' 2>$null
            if ($LASTEXITCODE -eq 0) { $candidates += $registered }
        } catch { }
    }
    $base = Find-Python $candidates $version
    if (-not $base) { throw 'Install 64-bit Python 3.12, then run Start-SteelVision.bat again.' }
    if (Test-Path -LiteralPath '.deps/onnxruntime' -PathType Container) {
        $originalPath = $env:PYTHONPATH
        $env:PYTHONPATH = (Resolve-Path '.deps').Path
        $python = Find-Python @($base) $probe
        if (-not $python) { $env:PYTHONPATH = $originalPath }
    }
    if (-not $python) {
        Write-Host 'Installing SteelVision dependencies. The first launch may take a few minutes.'
        & $base -m venv --clear .venv-steelvision
        if ($LASTEXITCODE -ne 0) { throw 'Python could not create the SteelVision environment.' }
        & $venv -m pip install -r requirements.txt
        if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed. Check the error above and try again.' }
        $python = $venv
    }
}
$port = if ($env:PORT) { $env:PORT } else { '8000' }
Write-Host "Open http://127.0.0.1:$port after startup. Close this window to stop SteelVision."
& $python -u app.py
exit $LASTEXITCODE
