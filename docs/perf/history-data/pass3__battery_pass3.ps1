$ErrorActionPreference = "Continue"
Set-Location "C:\Users\Main\orca\workspaces\Navette\perf-pass3"
$py = ".\.venv-p3\Scripts\python.exe"
$fail = @()
function Step($name, [scriptblock]$cmd) {
  Write-Output "=== $name"
  $out = & $cmd 2>&1
  $code = $LASTEXITCODE
  $out | Select-String -Pattern 'test result|passed|failed|error\[|^error|warning:|FAILED|Error|relicense:' | Select-Object -Last 12 | ForEach-Object { $_.Line }
  Write-Output "--- exit=$code"
  if ($code -ne 0) { $script:fail += $name }
}
Step "fmt" { cargo fmt --all -- --check }
Step "clippy" { cargo clippy --workspace --all-targets -- -D warnings }
Step "clippy all-features" { cargo clippy --workspace --all-targets --all-features -- -D warnings }
Step "cargo test" { cargo test --workspace }
Step "cargo test all-features" { cargo test -p navette --lib --all-features }
Step "cargo doc test" { cargo test --doc --workspace }
Step "pytest validation" { & $py -m pytest validation -q -p no:cacheprovider }
Step "tool relicense_headers.py" { & $py tools\relicense_headers.py --check }
Get-ChildItem tools\check_*.py | ForEach-Object { $f = $_.FullName; Step "tool $($_.Name)" { & $py $f } }
Get-ChildItem validation\review\*.py | ForEach-Object { $f = $_.FullName; Step "review $($_.Name)" { & $py $f } }
Get-ChildItem examples\*.py | ForEach-Object { $f = $_.FullName; Step "example $($_.Name)" { & $py $f } }
Write-Output "=== bench fingerprint"
Push-Location validation\benches\synthesis
& "..\..\..\.venv-p3\Scripts\python.exe" -c "import struct, bench_eval; m = bench_eval.measure(repeats=1, inner=1)['merit']; print(repr(m), struct.pack('<d', m).hex())"
Pop-Location
Write-Output "FAILED STEPS: $($fail -join ', ')"
