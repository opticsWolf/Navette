param(
    [Parameter(Mandatory=$true)][string]$Name,
    [string]$SourceDir = "C:\Users\Main\orca\workspaces\Navette\perf-pass3",
    [switch]$Aligned
)
$ErrorActionPreference = "Stop"
$snapDir = "D:\navette_perf_forensics\pass3\snaps\$Name"
$targetDir = if ($Aligned) { "D:\navette_perf_forensics\pass3\target-aligned" } else { "$SourceDir\target" }

Push-Location $SourceDir
$env:CARGO_TARGET_DIR = $targetDir
if ($Aligned) {
    $env:RUSTFLAGS = "-C llvm-args=-align-all-functions=6 -C llvm-args=-align-all-nofallthru-blocks=5"
} else {
    $env:RUSTFLAGS = ""
}
cargo build --release -p navette-py
if ($LASTEXITCODE -ne 0) { Pop-Location; exit $LASTEXITCODE }

if (Test-Path $snapDir) { Remove-Item -Recurse -Force $snapDir }
New-Item -ItemType Directory -Force -Path "$snapDir\src" | Out-Null
Copy-Item -Recurse -Force "$SourceDir\src\navette" "$snapDir\src\navette"
Copy-Item -Force "$targetDir\release\_navette.dll" "$snapDir\src\navette\_navette.pyd"
Pop-Location
Write-Output "Built snapshot: $snapDir (aligned=$Aligned)"
