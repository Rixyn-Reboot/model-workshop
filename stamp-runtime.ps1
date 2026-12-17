# Stamp the engine source hash into the runtime bundle so make-release.ps1
# can tell when the engine source changed since the runtime was built.
# Run this after rebuilding the PyInstaller runtime (rare: only when the
# engine's Python changes). Without the stamp the release script refuses
# to build a zip, because it cannot tell whether the runtime is current.
$ErrorActionPreference = 'Stop'
$ws = Split-Path -Parent $MyInvocation.MyCommand.Path
$dir = Join-Path $ws 'dist\release\Model Workshop\runtime\_internal'
if (-not (Test-Path $dir)) { throw 'runtime bundle not found - build the PyInstaller runtime first' }
$hash = (Get-FileHash (Join-Path $ws 'ModelWorkshop\model_workshop.py') -Algorithm SHA256).Hash
$json = '{"engine_sha256":"' + $hash + '","stamped":"' + (Get-Date).ToString('s') + '"}'
[System.IO.File]::WriteAllText((Join-Path $dir 'mw-engine-stamp.json'), $json, (New-Object System.Text.UTF8Encoding($false)))
Write-Host ('runtime stamped with engine sha256 ' + $hash)