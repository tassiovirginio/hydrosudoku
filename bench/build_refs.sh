#!/usr/bin/env bash
# Builds upstream reference binaries (tdoku and optionally fastdoku) for
# same-machine head-to-head benchmarking against hydrosudoku.
#
#   TDOKU_DIR=/path/to/tdoku FASTDOKU_DIR=/path/to/fastdoku ./bench/build_refs.sh
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
out="$here/out"
mkdir -p "$out"

cxx="${CXX:-clang++}"

if [ -n "${TDOKU_DIR:-}" ] && [ -f "$TDOKU_DIR/src/solver_dpll_triad_simd.cc" ]; then
    case "$(uname -m)" in
        x86_64 | amd64)
            common=(-O3 -march=native -std=c++17 -DNDEBUG -w -I"$TDOKU_DIR/include" -I"$TDOKU_DIR/src")
            link=()
            probe="$(mktemp -d)"
            printf 'int main(){return 0;}\n' > "$probe/t.cc"
            if "$cxx" -flto -fuse-ld=lld "$probe/t.cc" -o "$probe/t" >/dev/null 2>&1; then
                link+=(-fuse-ld=lld)
            fi
            rm -rf "$probe"
            for src in solver_dpll_triad_simd util; do
                "$cxx" "${common[@]}" -flto -c "$TDOKU_DIR/src/$src.cc" -o "$out/$src.o"
            done
            "$cxx" "${common[@]}" -flto "${link[@]}" "$here/tdoku_bench.cc" \
                "$out/solver_dpll_triad_simd.o" "$out/util.o" -o "$out/tdoku_bench"
            echo "built $out/tdoku_bench ($("$cxx" --version | head -n 1))"
            ;;
        *)
            echo "tdoku SIMD layer is x86-64 only; skipping on $(uname -m)"
            ;;
    esac
else
    echo "TDOKU_DIR not set or invalid; skipping tdoku build"
fi

if [ -n "${FASTDOKU_DIR:-}" ] && [ -f "$FASTDOKU_DIR/Cargo.toml" ]; then
    (cd "$FASTDOKU_DIR" && cargo build --release)
    cp "$FASTDOKU_DIR/target/release/fastdoku" "$out/fastdoku"
    echo "copied $out/fastdoku"
else
    echo "FASTDOKU_DIR not set or invalid; skipping fastdoku build"
fi
