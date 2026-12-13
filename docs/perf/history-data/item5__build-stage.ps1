param([Parameter(Mandatory=$true)][string]$Label)
$ErrorActionPreference = 'Stop'
$root = 'D:\navette_perf_forensics\item5'
$tree = Join-Path $root 'tree'
$snapshot = Join-Path $root $Label
$files = @('rust/navette/src/smatrix/synthesis/evaluator.rs','rust/navette/src/smatrix/synthesis/structure.rs','rust/navette/src/smatrix/solver.rs','rust/navette/src/smatrix/optics_core.rs','rust/navette/src/smatrix/coherent_block.rs','rust/navette/src/lsq/pool.rs')
foreach ($file in $files) {
    $source = Join-Path (Join-Path $snapshot 'files') $file
    if (Test-Path $source) {
        Copy-Item -LiteralPath $source -Destination (Join-Path $tree $file)
        (Get-Item -LiteralPath (Join-Path $tree $file)).LastWriteTimeUtc = [DateTime]::UtcNow
    }
}
Set-Location $tree
$env:CARGO_TARGET_DIR=Join-Path $root 'target'
cargo build --release --locked -p navette-py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
if (-not (Test-Path (Join-Path $snapshot 'src'))) { Copy-Item src -Destination $snapshot -Recurse }
Copy-Item (Join-Path $env:CARGO_TARGET_DIR 'release\_navette.dll') (Join-Path $snapshot 'src\navette\_navette.pyd')
