# Build the Windows release zip from current sources.
#
# Why this script exists: the zip used to be assembled by hand, and hand
# assembly is how stale pieces sneak in (an exe or an embedded page left
# behind from an older build). Every piece below is copied from what was
# just built, the phone page embedded in the engine runtime is refreshed
# from the repo copy, and the finished zip is verified against the sources.
# If any test fails, no zip is produced.
#
# Usage:  pwsh -File make-release.ps1 [-Version '3.3']
# The PyInstaller runtime in dist\release\Model Workshop\runtime must
# already exist (it carries Python + torch and changes rarely); this
# script only refreshes the exe and the embedded page inside it.
param([string]$Version = '3.3.1')

$ErrorActionPreference = 'Stop'
$ws = Split-Path -Parent $MyInvocation.MyCommand.Path
$stage = Join-Path $ws 'dist\release\Model Workshop'
$zipPath = Join-Path $ws ("dist\Model-Workshop-{0}-Windows.zip" -f $Version)

Write-Host '== gate: theme suite =='
Push-Location (Join-Path $ws 'ModelWorkshop')
python test_themes.py 2>&1 | Select-String -Pattern 'theme tests:' | ForEach-Object { Write-Host $_ }
$gate = $LASTEXITCODE
Pop-Location
if ($gate -ne 0) { throw 'test_themes failed - refusing to build a release' }

Write-Host '== gate: a11y / phone / cloudwatch harnesses =='
foreach ($t in 'mw-a11y-test.mjs', 'mw-phone-test.mjs', 'mw-cloudwatch-test.mjs') {
  Push-Location $ws
  node $t 2>&1 | Select-String -Pattern 'RESULT' | ForEach-Object { Write-Host $_ }
  $rc = $LASTEXITCODE
  Pop-Location
  if ($rc -ne 0) { throw "$t failed - refusing to build a release" }
}

Write-Host '== gate: runtime engine freshness =='
$stampPath = Join-Path $stage 'runtime\_internal\mw-engine-stamp.json'
$srcHash = (Get-FileHash (Join-Path $ws 'ModelWorkshop\model_workshop.py') -Algorithm SHA256).Hash
$stamped = $null
if (Test-Path $stampPath) {
  try { $stamped = (Get-Content $stampPath -Raw | ConvertFrom-Json).engine_sha256 } catch { $stamped = $null }
}
if (-not $stamped) { throw 'runtime engine stamp missing - run stamp-runtime.ps1 after building the PyInstaller runtime' }
if ($stamped -ne $srcHash) { throw 'engine source changed since the runtime was stamped - rebuild the PyInstaller runtime, then run stamp-runtime.ps1' }

Write-Host '== build desktop exe =='
Push-Location (Join-Path $ws 'Model Workshop - Tauri')
cmd /c 'call C:\BuildTools\VC\Auxiliary\Build\vcvars64.bat && npx tauri build 2>&1' | Select-Object -Last 2 | ForEach-Object { Write-Host $_ }
$rc = $LASTEXITCODE
Pop-Location
if ($rc -ne 0) { throw 'tauri build failed' }

Write-Host '== assemble staging folder =='
$exeBuilt = Join-Path $ws 'Model Workshop - Tauri\src-tauri\target\release\model-workshop-tauri.exe'
$emb = Join-Path $stage 'runtime\_internal\index.html'
if (-not (Test-Path $emb)) { throw 'runtime bundle missing in staging - build the PyInstaller runtime first' }
Copy-Item $exeBuilt (Join-Path $stage 'Model Workshop.exe') -Force
Copy-Item (Join-Path $ws 'Model Workshop - Tauri\WebView2Loader.dll') (Join-Path $stage 'WebView2Loader.dll') -Force
Copy-Item (Join-Path $ws 'ModelWorkshop\index.html') $emb -Force

Write-Host '== compress =='
if (Test-Path $zipPath) { Remove-Item $zipPath -Force }
Compress-Archive -Path $stage -DestinationPath $zipPath

Write-Host '== verify zip against sources =='
Add-Type -AssemblyName System.IO.Compression.FileSystem
$zip = [System.IO.Compression.ZipFile]::OpenRead($zipPath)
$e = $zip.Entries | Where-Object { $_.FullName -eq 'Model Workshop\runtime\_internal\index.html' }
$exeEntry = $zip.Entries | Where-Object { $_.FullName -eq 'Model Workshop\Model Workshop.exe' }
$tmp = Join-Path $env:TEMP 'mw-release-check.html'
[System.IO.Compression.ZipFileExtensions]::ExtractToFile($e, $tmp, $true)
$zip.Dispose()
if ((Get-FileHash $tmp).Hash -ne (Get-FileHash (Join-Path $ws 'ModelWorkshop\index.html')).Hash) {
  Remove-Item $tmp -Force
  throw 'embedded phone page does not match the repo page'
}
Remove-Item $tmp -Force
if ($exeEntry.Length -ne (Get-Item $exeBuilt).Length) { throw 'bundled exe does not match the fresh build' }
Write-Host ("release zip ready: " + $zipPath)