#!/usr/bin/env bash
# Build one bisect tree with forced code alignment into bisect/<rev>_al.
# Usage: build_aligned.sh <rev>
set -euo pipefail
rev="$1"
root=/d/navette_rebench
src="$root/bisect/$rev"
dst="$root/bisect/${rev}_al"
rm -rf "$dst"
cp -r "$src" "$dst"
rm -f "$dst/src/navette/_navette.pyd"
export CARGO_TARGET_DIR="$root/target-${rev}-al"
# 64-byte function alignment, 32-byte alignment of jump-target blocks.
export RUSTFLAGS="-C llvm-args=-align-all-functions=6 -C llvm-args=-align-all-nofallthru-blocks=5"
cd "$dst"
cargo build --release -p navette-py > "$root/logs/build_${rev}_al.log" 2>&1
cp "$CARGO_TARGET_DIR/release/_navette.dll" "$dst/src/navette/_navette.pyd"
echo "built $dst"
