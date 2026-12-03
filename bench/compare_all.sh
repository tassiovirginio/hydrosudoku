#!/usr/bin/env bash
# Head-to-head comparison: hydrosudoku vs fastdoku vs tdoku on the official
# tdoku corpora under identical protocol (pinned single core, best-of-N,
# bit-identical solution checksum verification).
#
#   DATA=/path/to/tdoku/data [CORE=0] ./bench/compare_all.sh
set -uo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$here/.."
data="${DATA:-$root/../tdoku/data}"
core="${CORE:-0}"

hydro="${HYDRO_BIN:-$root/target/release/hydrosudoku}"
fast="${FASTDOKU_BIN:-$here/out/fastdoku}"
tdoku="${TDOKU_BIN:-$here/out/tdoku_bench}"

pin=()
if command -v taskset >/dev/null 2>&1; then
    pin=(taskset -c "$core")
fi

sets=(
    "puzzles0_kaggle:5:100000"
    "puzzles7_serg_benchmark:5:10000"
    "puzzles1_unbiased:3:1000000"
    "puzzles2_17_clue:5:49158"
    "puzzles3_magictour_top1465:5:1465"
    "puzzles4_forum_hardest_1905:1:2135371"
    "puzzles5_forum_hardest_1905_11+:3:48766"
    "puzzles6_forum_hardest_1106:5:375"
)

echo "host: $(uname -s) $(uname -m) | pinned core: $core"
echo "--------------------------------------------------------------------------------"
for spec in "${sets[@]}"; do
    f="${spec%%:*}"; rest="${spec#*:}"; rounds="${rest%%:*}"; limit="${rest#*:}"
    path="$data/$f"
    [ -f "$path" ] || continue
    echo "=== $f (rounds=$rounds, limit=$limit) ==="
    printf "  %-16s " "hydro auto:"
    "${pin[@]}" "$hydro" bench "$path" --rounds "$rounds" --limit "$limit" --engine auto
    printf "  %-16s " "hydro triad:"
    "${pin[@]}" "$hydro" bench "$path" --rounds "$rounds" --limit "$limit" --engine triad
    if [ -x "$fast" ]; then
        printf "  %-16s " "fastdoku auto:"
        "${pin[@]}" "$fast" bench "$path" --rounds "$rounds" --limit "$limit" --engine auto
    fi
    if [ -x "$tdoku" ]; then
        printf "  %-16s " "tdoku:"
        "${pin[@]}" "$tdoku" "$path" --rounds "$rounds" --limit "$limit"
    fi
done
