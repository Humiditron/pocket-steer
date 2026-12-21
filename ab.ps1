param(
  [string]$DistName = "gremlin_v2"
)

$ErrorActionPreference = "Stop"

$voiceDir = Join-Path ".\dist" (Join-Path $DistName "voice")
$manifestPath = Join-Path $voiceDir "voice_manifest.json"
$anchorSrc = Join-Path $voiceDir "anchor.safetensors"
$headBSrc = Join-Path $voiceDir "head_b.safetensors"

foreach ($req in @($manifestPath, $anchorSrc, $headBSrc)) {
  if (-not (Test-Path $req)) {
    throw "Required voice file not found: $req"
  }
}

$manifest = Get-Content $manifestPath -Raw | ConvertFrom-Json
$skinId = [string]$manifest.skin_id
$outDir = (New-Item -ItemType Directory -Force -Path (Join-Path ".\demo_clips_nudge" $DistName)).FullName

# Stage tensors from dist\<DistName>\voice into profiles\<skinId>\tensors
$tensorDir = Join-Path ".\profiles" (Join-Path $skinId "tensors")
New-Item -ItemType Directory -Force -Path $tensorDir | Out-Null
Copy-Item $anchorSrc (Join-Path $tensorDir "${skinId}_100m_v2.safetensors") -Force
Copy-Item $headBSrc (Join-Path $tensorDir "${skinId}_hybrid_100m_v2.safetensors") -Force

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

$jobs = foreach ($axis in $lines.Keys) {
  $pct = if ($axis -eq "neutral") { 50 } else { 75 }
  @{
    out_wav        = Join-Path $outDir "$axis.wav"
    tagged_text    = "[<$axis $pct%> $($lines[$axis])]"
    steer_mode     = "bures"
    hybrid_mode    = "nudge-only"
    hybrid_alpha   = 0.55
    hook_layer     = 3
    master_profile = "raw-clone"
    temp           = 0.40
    seed           = 42
  } | ConvertTo-Json -Compress
}

$jobsPath = Join-Path $outDir "jobs.jsonl"
[System.IO.File]::WriteAllLines($jobsPath, $jobs, [System.Text.UTF8Encoding]::new($false))

.\target\release\emotion-mlp-lab.exe speak-batch $jobsPath `
  --profile $skinId --tts-model 100m-v2 --quant f32 --rng pcg32
if ($LASTEXITCODE -ne 0) {
  throw "emotion-mlp-lab.exe speak-batch failed with exit code $LASTEXITCODE"
}

foreach ($axis in $lines.Keys) {
  Write-Host "`n[$DistName | $axis] (nudge-only, temp=0.40)" -ForegroundColor Green
  (New-Object System.Media.SoundPlayer (Join-Path $outDir "$axis.wav")).PlaySync()
}
