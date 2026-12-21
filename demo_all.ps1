<#
.SYNOPSIS
  Renders 11-emotion demo clips for every built voice pack under .\dist.
.DESCRIPTION
  Discovers all dist\<name>\voice\voice_manifest.json packs, stages their
  anchor.safetensors and head_b.safetensors into profiles\<skin_id>\tensors,
  synthesizes 11 emotion WAVs per speaker into <DemoDir>\<name>\<axis>.wav,
  and plays each clip unless -NoPlay is specified.
.EXAMPLE
  .\demo_all.ps1
  .\demo_all.ps1 -NoPlay
  .\demo_all.ps1 -Only cybernetic,gremlin -NoPlay
#>
param(
  [string]$DistDir = ".\dist",
  [string]$DemoDir = ".\demo_clips",
  [string[]]$Only  = @(),
  [switch]$NoPlay
)

$ErrorActionPreference = "Stop"

$repoRoot  = (Get-Location).Path
$distPath  = (Resolve-Path $DistDir).Path
$engineExe = Join-Path $repoRoot "target\release\emotion-mlp-lab.exe"

if (-not (Test-Path $engineExe)) {
  throw "Rust engine not found: $engineExe (run 'cargo build --release' first)"
}

$distDirs = Get-ChildItem -Path $distPath -Directory |
  Where-Object { Test-Path (Join-Path $_.FullName "voice\voice_manifest.json") } |
  Sort-Object Name

if ($Only.Count -gt 0) {
  $wanted = $Only | ForEach-Object { $_.Trim().ToLowerInvariant() }
  $distDirs = $distDirs | Where-Object { $wanted -contains $_.Name.ToLowerInvariant() }
}

if ($distDirs.Count -eq 0) {
  throw "No built voice packs (voice\voice_manifest.json) found in $distPath"
}

$lines = [ordered]@{
  neutral    = "The build finished cleanly and every check came back green."
  happy      = "Everything clicked into place on the very first run!"
  amused     = "Honestly, watching that bug trip over itself was kind of funny."
  excited    = "Wait until you hear how fast the new pipeline runs."
  curious    = "Wait, what happens if we push that threshold a little higher?"
  empathetic = "I know that took forever to track down, take a breather."
  sad        = "I really hoped that fix would hold, and it hurts that it did not."
  annoyed    = "I already fixed that config twice today, why is it back?"
  angry      = "Stop touching the defaults without checking the log first!"
  skeptical  = "Sure, it passed once, but let us see it survive a real load."
  sarcastic  = "Oh brilliant, another twenty command line flags to memorize."
}

$demoRoot = (New-Item -ItemType Directory -Force -Path (Join-Path $repoRoot $DemoDir)).FullName
Write-Host "`n=== Demoing $($distDirs.Count) voice pack(s) -> $demoRoot ===" -ForegroundColor Cyan

$summary = @()

foreach ($dir in $distDirs) {
  $name         = $dir.Name
  $voiceDir     = Join-Path $dir.FullName "voice"
  $manifestPath = Join-Path $voiceDir "voice_manifest.json"
  $anchorSrc    = Join-Path $voiceDir "anchor.safetensors"
  $headBSrc     = Join-Path $voiceDir "head_b.safetensors"

  foreach ($req in @($manifestPath, $anchorSrc, $headBSrc)) {
    if (-not (Test-Path $req)) {
      throw "Required voice file not found for '$name': $req"
    }
  }

  $manifest = Get-Content $manifestPath -Raw | ConvertFrom-Json
  $skinId   = [string]$manifest.skin_id
  $outDir   = (New-Item -ItemType Directory -Force -Path (Join-Path $demoRoot $name)).FullName

  # Stage tensors for emotion-mlp-lab.exe
  $tensorDir = Join-Path $repoRoot (Join-Path "profiles" (Join-Path $skinId "tensors"))
  New-Item -ItemType Directory -Force -Path $tensorDir | Out-Null
  Copy-Item $anchorSrc (Join-Path $tensorDir "${skinId}_100m_v2.safetensors") -Force
  Copy-Item $headBSrc  (Join-Path $tensorDir "${skinId}_hybrid_100m_v2.safetensors") -Force

  $baseAlpha       = [double]$manifest.inference.hybrid_alpha
  $defaultBuresMix = if ($null -ne $manifest.inference.bures_mix) { [double]$manifest.inference.bures_mix } else { 1.0 }
  $jobs            = @()

  foreach ($axis in $manifest.emotion_axes) {
    $tune     = $manifest.emotion_tuning.$axis
    $buresMix = if ($null -ne $tune.bures_mix) { [double]$tune.bures_mix } else { $defaultBuresMix }
    $pct      = if ($axis -eq "neutral") { 50 } else { [Math]::Min(100, [Math]::Max(1, [int][Math]::Round(75 * $tune.intensity_scale))) }

    $jobs += (@{
      out_wav        = Join-Path $outDir "$axis.wav"
      tagged_text    = "[<$axis $pct%> $($lines[$axis])]"
      steer_mode     = $manifest.inference.steer_mode
      hybrid_mode    = $manifest.inference.hybrid_mode
      hybrid_alpha   = [Math]::Round($baseAlpha * $tune.hybrid_alpha_scale, 4)
      bures_mix      = $buresMix
      hook_layer     = [int]$manifest.inference.hook_layer
      master_profile = "raw-clone"
      temp           = [double]$tune.temp
      seed           = [int]$manifest.inference.rng.seed
    } | ConvertTo-Json -Compress)
  }

  $jobsPath = Join-Path $outDir "jobs.jsonl"
  [System.IO.File]::WriteAllLines($jobsPath, $jobs, [System.Text.UTF8Encoding]::new($false))

  Write-Host "`n=== Synthesizing [$name] ($($jobs.Count) emotes) -> $outDir ===" -ForegroundColor Green
  $sw = [System.Diagnostics.Stopwatch]::StartNew()
  & $engineExe speak-batch $jobsPath --profile $skinId --tts-model 100m-v2 --quant f32 --rng pcg32
  $sw.Stop()
  if ($LASTEXITCODE -ne 0) {
    throw "emotion-mlp-lab.exe speak-batch failed for '$name' with exit code $LASTEXITCODE"
  }

  if (-not $NoPlay) {
    foreach ($axis in $manifest.emotion_axes) {
      $t  = $manifest.emotion_tuning.$axis
      $bm = if ($null -ne $t.bures_mix) { [double]$t.bures_mix } else { $defaultBuresMix }
      Write-Host "`n[$name | $axis] intensity=$($t.intensity_scale) alpha_scale=$($t.hybrid_alpha_scale) bures_mix=$bm temp=$($t.temp)" -ForegroundColor Cyan
      (New-Object System.Media.SoundPlayer (Join-Path $outDir "$axis.wav")).PlaySync()
    }
  }

  $summary += [PSCustomObject]@{
    Dist    = $name
    Skin    = $skinId
    Clips   = $jobs.Count
    DemoDir = $outDir
    Seconds = [Math]::Round($sw.Elapsed.TotalSeconds, 1)
  }
}

Write-Host "`n=== ALL DEMOS COMPLETE ===" -ForegroundColor Cyan
$summary | Format-Table -AutoSize
