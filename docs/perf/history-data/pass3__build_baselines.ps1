$ErrorActionPreference = "Stop"
& D:\navette_perf_forensics\pass3\build_snap.ps1 -Name "c586130" -SourceDir "C:\Users\Main\orca\workspaces\Navette\perf-pass3" -Aligned

$wt = "D:\navette_perf_forensics\pass3\wt-snap"
if (Test-Path $wt) { git worktree remove --force $wt }
git worktree add --detach $wt db7c08a
try {
    & D:\navette_perf_forensics\pass3\build_snap.ps1 -Name "db7c08a" -SourceDir $wt -Aligned
    Push-Location $wt
    git checkout --detach 07ca063
    Pop-Location
    & D:\navette_perf_forensics\pass3\build_snap.ps1 -Name "07ca063" -SourceDir $wt -Aligned
} finally {
    git worktree remove --force $wt
}
Write-Output "All 3 baseline snapshots built."
