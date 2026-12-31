$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    $Python = Join-Path $PSScriptRoot '.venv312\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
        & py -3.12 -m venv .venv312
        if ($LASTEXITCODE -ne 0) { throw 'Could not create a Python 3.12 environment.' }
    }
    & $Python -c "import sys; sys.exit(sys.version_info[:2] != (3,12))"
    if ($LASTEXITCODE -ne 0) { throw 'The environment must use Python 3.12.' }
    & $Python -m pip install -r requirements-rq5.txt .
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
    & $Python -m pip check
    if ($LASTEXITCODE -ne 0) { throw 'Dependency conflict.' }
    & $Python check_project.py
    if ($LASTEXITCODE -ne 0) { throw 'Project tests failed.' }
    & $Python -m rq5plus check
    if ($LASTEXITCODE -ne 0) { throw "External verification failed." }
    & $Python -m evaluation.verify
    if ($LASTEXITCODE -ne 0) { throw "Release verification failed." }
} finally {
    Pop-Location
}
