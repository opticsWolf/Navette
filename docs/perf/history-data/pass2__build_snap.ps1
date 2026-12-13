param(
    [Parameter(Mandatory=$true)][string]$Name,
    [switch]$Aligned
)
$ErrorActionPreference = "Stop"
$worktree = "C:\Users\Main\orca\workspaces\Navette\perf-pass2"
$snapDir = "D:\navette_perf_forensics\pass2\snaps\$Name"
$targetDir = if ($Aligned) { "D:\navette_perf_forensics\pass2\target-aligned" } else { "$worktree\target" }

Push-Location $worktree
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
Copy-Item -Recurse -Force "$worktree\src\navette" "$snapDir\src\navette"
Copy-Item -Force "$targetDir\release\_navette.dll" "$snapDir\src\navette\_navette.pyd"
Pop-Location
Write-Output "Built snapshot: $snapDir (aligned=$Aligned)"
