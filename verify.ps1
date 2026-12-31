$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    $Python = (Resolve-Path -LiteralPath '.\.venv312\Scripts\python.exe').Path
    & $Python -m pip check
    if ($LASTEXITCODE -ne 0) { throw 'Check package dependencies.' }
    & $Python check_project.py
    if ($LASTEXITCODE -ne 0) { throw 'Offline tests failed.' }
    foreach ($Module in @('rq5plus', 'evaluation.verify', 'evaluation.notebooks')) {
        & $Python -m $Module
        if ($LASTEXITCODE -ne 0) { throw "Verification failed in $Module" }
    }
    Write-Host 'Release checks passed.' -ForegroundColor Green
} finally {
    Pop-Location
}
