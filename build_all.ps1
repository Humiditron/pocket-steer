<#
.SYNOPSIS
  Builds Word Gremlin-ready voice packs for every *_raw folder staged in .\assets.
.DESCRIPTION
  Discovers all *_raw directories under -AssetsDir, validates (and repairs stale)
  wav_path entries in each manifest.jsonl against the local WAVs, runs voice-build.exe
  into .\dist\<skin_id>\voice, and prints a per-speaker build summary.
.EXAMPLE
  .\build_all.ps1
  .\build_all.ps1 -Only cybernetic,gremlin
  .\build_all.ps1 -BuildRust
#>
param(
  [string]$AssetsDir = ".\assets",
  [string]$DistDir   = ".\dist",
  [string[]]$Only    = @(),
  [switch]$BuildRust
)

$ErrorActionPreference = "Stop"

$repoRoot   = (Get-Location).Path
$assetsPath = (Resolve-Path $AssetsDir).Path
$voiceBuild = Join-Path $repoRoot ".venv\Scripts\voice-build.exe"
$pythonExe  = Join-Path $repoRoot ".venv\Scripts\python.exe"
$engineExe  = Join-Path $repoRoot "target\release\emotion-mlp-lab.exe"

if ($BuildRust) {
  Write-Host "`n=== Building Rust runtime (cargo build --release) ===" -ForegroundColor Cyan
  cargo build --release
  if ($LASTEXITCODE -ne 0) {
    throw "cargo build --release failed with exit code $LASTEXITCODE"
  }
}

foreach ($req in @($voiceBuild, $pythonExe, $engineExe)) {
  if (-not (Test-Path $req)) {
    throw "Required binary not found: $req"
  }
}

$rawDirs = Get-ChildItem -Path $assetsPath -Directory |
  Where-Object { $_.Name -like "*_raw" } |
  Sort-Object Name

if ($Only.Count -gt 0) {
  $wanted = $Only | ForEach-Object { $_.Trim().ToLowerInvariant() }
  $rawDirs = $rawDirs | Where-Object {
    $skin = ($_.Name -replace '_raw$', '').ToLowerInvariant()
    $wanted -contains $skin
  }
}

if ($rawDirs.Count -eq 0) {
  throw "No matching *_raw directories found in $assetsPath"
}

Write-Host "`n=== Found $($rawDirs.Count) raw voice pack(s) in $assetsPath ===" -ForegroundColor Cyan
$results = @()

foreach ($dir in $rawDirs) {
  $skinId   = ($dir.Name -replace '_raw$', '').ToLowerInvariant()
  $manifest = Join-Path $dir.FullName "manifest.jsonl"
  $outDir   = Join-Path (Join-Path $repoRoot $DistDir) $skinId

  if (-not (Test-Path $manifest)) {
    throw "Missing manifest.jsonl in $($dir.FullName)"
  }

  # Repair stale wav_path entries in place when the referenced file is missing
  # but <dir>\<id>.wav exists locally. Fails loudly if any WAV is truly missing.
  $fixPy = @'
import json, sys
from pathlib import Path

raw_dir = Path(sys.argv[1])
mpath = raw_dir / "manifest.jsonl"
lines = [l for l in mpath.read_text(encoding="utf-8").splitlines() if l.strip()]
updated = 0
missing = []
out_lines = []
for line in lines:
    row = json.loads(line)
    wp = Path(row["wav_path"])
    if not wp.is_file():
        local_wav = raw_dir / f"{row['id']}.wav"
        if not local_wav.is_file():
            missing.append(row["id"])
        else:
            row["wav_path"] = str(local_wav)
            updated += 1
    out_lines.append(json.dumps(row, ensure_ascii=False))
if missing:
    raise SystemExit(f"Missing {len(missing)} WAV(s) in {raw_dir}: {missing[:5]}")
if updated > 0:
    mpath.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    print(f"  Repaired {updated} stale wav_path entries in {mpath.name}")
'@
  $fixPy | & $pythonExe - $dir.FullName
  if ($LASTEXITCODE -ne 0) {
    throw "Manifest check failed for $($dir.FullName)"
  }

  Write-Host "`n=== Building [$skinId] from $($dir.Name) -> $outDir ===" -ForegroundColor Green
  $sw = [System.Diagnostics.Stopwatch]::StartNew()
  & $voiceBuild --input $dir.FullName --skin-id $skinId --out $outDir
  $sw.Stop()
  if ($LASTEXITCODE -ne 0) {
    throw "voice-build failed for '$skinId' with exit code $LASTEXITCODE"
  }

  $results += [PSCustomObject]@{
    Skin    = $skinId
    Source  = $dir.Name
    OutDir  = (Join-Path $outDir "voice")
    Seconds = [Math]::Round($sw.Elapsed.TotalSeconds, 1)
  }
}

Write-Host "`n=== ALL BUILDS COMPLETE ===" -ForegroundColor Cyan
$results | Format-Table -AutoSize
