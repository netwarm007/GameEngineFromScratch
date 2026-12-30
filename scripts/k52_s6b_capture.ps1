# K-52 S6b engine NPR capture harness.
# Usage: powershell -File s6b-capture.ps1 -Exe <viewer exe name> -Tag <baseline|color1>
# Views are framed to match Asset/Characters/p01/mesh/s15_cameras.json (Blender ORTHO
# ortho_scale -> engine perspective fov fitted to the same vertical extent at the same
# distance; the engine has no ortho camera, the difference is documented in the record).
param(
    [string]$Exe = "Viewer-baseline.exe",
    [string]$Tag = "baseline",
    [string]$Only = ""
)
$Only = @($Only -split ',' | Where-Object { $_ })

$ErrorActionPreference = "Continue"
$root = "D:\GameEngineFromScratch.worktrees\k52-s6b"
$assetOut = Join-Path $root "build/Asset/Characters/p01/mesh"
$outDir = Join-Path $root "build/s6b-out/$Tag"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

$views = [ordered]@{
    front = @{ loc = "4,0,0.85";    tgt = "0,0,0.85";    fov = 0.4556 }
    side  = @{ loc = "0,4,0.85";    tgt = "0,0,0.85";    fov = 0.4556 }
    back  = @{ loc = "-4,0,0.85";   tgt = "0,0,0.85";    fov = 0.4556 }
    head  = @{ loc = "3,0,1.47";    tgt = "0.05,0,1.47"; fov = 0.1146 }
    boot  = @{ loc = "0,4,0.12";    tgt = "0,0,0.12";    fov = 0.12436 }
}

foreach ($name in $views.Keys) {
    if ($Only.Count -and ($Only -notcontains $name)) { continue }
    $v = $views[$name]
    Push-Location $root
    python scripts/export_p01_ogex.py --npr --no-anim --out-dir $assetOut `
        --cam-loc $v.loc --cam-target $v.tgt --cam-fov $v.fov 2>&1 |
        Select-String "S15_OGEX_EXPORT" | ForEach-Object { "  export: $_" }
    $src = Join-Path $assetOut "p01_noanim_npr.ogex"
    $dst = Join-Path $assetOut "p01_$Tag`_$name.ogex"
    Move-Item -Force $src $dst
    $sha = (Get-FileHash $dst -Algorithm SHA256).Hash.Substring(0, 16)
    "  ogex $dst sha=$sha"
    Pop-Location

    Push-Location (Join-Path $root "build/Asset")
    Remove-Item Env:\GEFS_SCREENSHOT_WAIT_FOR -ErrorAction SilentlyContinue
    $png = Join-Path $outDir "npr_$name.png"
    $env:GEFS_SCREENSHOT_PATH = $png
    $log = Join-Path $outDir "npr_$name.log"
    $err = Join-Path $outDir "npr_$name.err"
    & (Join-Path $root "build/Viewer/$Exe") "Characters/p01/mesh/p01_$Tag`_$name.ogex" `
        -screenshot $png 1> $log 2> $err
    "  capture $png exit=$LASTEXITCODE"
    Pop-Location
}
