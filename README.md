# HydroSudoku V9 (`hydrosudoku`)

A zero-dependency, complete 9×9 Sudoku solver, uniqueness prover, solution counter, and minimal puzzle generator in Rust — built as **Generation V9** of the [HydroSudoku (9×9×9 Hydraulic-Magnetic Cube)](https://zenodo.org/records/24756696) research lineage (`DOI: 10.5281/zenodo.24756696`) and as a direct, reproducible technical response to both [**`t-dillon/tdoku`**](https://github.com/t-dillon/tdoku) and [**`rocketbombs/fastdoku`**](https://github.com/rocketbombs/fastdoku).

<p align="center">
  <a href="https://tassiovirginio.github.io/hydrosudoku/">
    <img src="docs/preview-3d.gif" alt="HydroSudoku V9 — Interactive 3D Hydraulic-Magnetic Cube Visualizer (click to launch)" width="840" />
  </a>
  <br />
  <sub><b>Click the animation to launch the live 3D visualizer:</b> <a href="https://tassiovirginio.github.io/hydrosudoku/">tassiovirginio.github.io/hydrosudoku</a> · standalone zero-dependency HTML in <a href="docs/index.html"><code>docs/index.html</code></a></sub>
</p>

**Key results on Linux x86-64 (Intel Core i7-12700, pinned P-core, non-PGO parity, identical LTO & `-march=native`):**

- **`hydrosudoku auto` beats `fastdoku auto` on all 8/8 full `tdoku` corpora** (**+2.0% to +6.7%** faster across every regime from trivial to extreme).
- **`hydrosudoku triad` beats Clang-21 LTO `tdoku` on all 8/8 full corpora** (**+1.4% to +11.7%** faster) — whereas on Linux SysV ABI (where Windows XMM callee-save artifacts vanish), `fastdoku` trails Clang-21 LTO `tdoku` on `magictour`, `hardest_1905`, and `hardest_11+`.
- **`hydrosudoku auto` beats `tdoku` on 6/8 full corpora and ties `hardest_1905` within 0.2%** (**1.80×** on `kaggle`, **1.64×** on `17_clue`, **1.57×** on `unbiased`, **1.08×** on `hardest_1106`, and faster on `hardest_11+`; on `hardest_1905` `15.241` vs `15.210 µs` and `magictour` `4.356` vs `4.092 µs`, the ~320–345 ns front-end deferral probe accounts for the gap, while `hydrosudoku triad` wins both outright at `14.896 µs` and `4.034 µs`).
- **Bit-identical verification:** 100% checksum agreement with both `tdoku` and `fastdoku` across all 7 full uniquely-solvable corpora (**3,335,135** verified solutions), plus exhaustive table proofs, SIMD vocabulary verification against a scalar model, and cross-validation against a zero-`unsafe` reference oracle (`--engine baseline`).

## Head-to-Head Results

Same machine, same pinned P-core (`taskset -c 0`), same corpora, same in-memory best-of-N harness, same rolling checksum.
**Hardware & toolchains:** Intel Core i7-12700 (Alder Lake, AVX2 + BMI2, no AVX-512), Linux x86-64, `rustc 1.100.0` (fat LTO, `codegen-units=1`, `-C target-cpu=native`), `clang++ 21.1.8` (`-O3 -march=native -flto`). No PGO for any solver.

Single-threaded latency (time to first solution, ordered easy → extreme; **bold** marks fastest overall, *italics* marks fastest hybrid `auto`):

| Corpus | Puzzles | **hydro `auto`** | **hydro `triad`** | fastdoku `auto` | `tdoku` (Clang LTO) | `tdoku+fastpath`\* | hydro `auto` vs fastdoku | hydro `triad` vs `tdoku` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `puzzles0_kaggle` | 100,000 | ***427.7 ns*** | 693.7 ns | 456.3 ns | 769.0 ns | 814.8 ns | **1.07×** (+6.7%) | **1.11×** (+10.9%) |
| `puzzles7_serg_benchmark` | 10,000 | ***1.110 µs*** | 1.248 µs | 1.141 µs | 1.325 µs | 1.319 µs | **1.03×** (+2.8%) | **1.06×** (+6.2%) |
| `puzzles1_unbiased` | 1,000,000 | ***1.237 µs*** | 1.746 µs | 1.262 µs | 1.942 µs | 2.033 µs | **1.02×** (+2.0%) | **1.11×** (+11.2%) |
| `puzzles2_17_clue` | 49,158 | ***1.301 µs*** | 1.906 µs | 1.338 µs | 2.130 µs | 2.244 µs | **1.03×** (+2.8%) | **1.12×** (+11.7%) |
| `puzzles3_magictour_top1465` | 1,465 | *4.356 µs* | **4.034 µs** | 4.574 µs | 4.092 µs | 4.199 µs | **1.05×** (+5.0%) | **1.01×** (+1.4%) |
| `puzzles4_forum_hardest_1905` | 2,135,371 | *15.241 µs* | **14.896 µs** | 15.935 µs | 15.210 µs | 15.564 µs | **1.05×** (+4.6%) | **1.02×** (+2.1%) |
| `puzzles5_forum_hardest_1905_11+` | 48,766 | *18.049 µs* | **17.696 µs** | 18.787 µs | 18.178 µs | 18.617 µs | **1.04×** (+4.1%) | **1.03×** (+2.7%) |
| `puzzles6_forum_hardest_1106` | 375 | *27.126 µs* | **26.647 µs** | 28.164 µs | 29.169 µs | 29.969 µs | **1.04×** (+3.8%) | **1.09×** (+9.5%) |

\* `tdoku+fastpath` is `fastdoku`'s hot/cold-split copy of `tdoku`. On Linux SysV ABI (where vector registers are already caller-saved), forcing the split adds call overhead and runs slower than upstream `tdoku` on 7/8 corpora. Full `puzzles4_forum_hardest_1905` (2,135,371 puzzles, checksum `8a6679b11bb7f94b` across all five binaries) was timed after full untimed verification + warmup (`--rounds 1`, ~32–34 s per timed pass).

### Multithreaded Throughput (16 threads, Intel i7-12700)

| Corpus | Puzzles | Latency / puzzle | Throughput |
|---|---:|---:|---:|
| `puzzles0_kaggle` | 100,000 | **43.4 ns** | **23.06M/s** |
| `puzzles1_unbiased` | 1,000,000 | **118.5 ns** | **8.44M/s** |
| `puzzles2_17_clue` | 49,158 | **136.6 ns** | **7.32M/s** |
| `puzzles4_forum_hardest_1905` | 2,135,371 | **2.179 µs** | **458.9K/s** |
| `puzzles5_forum_hardest_1905_11+` | 48,766 | **2.049 µs** | **487.9K/s** |

## What's New in HydroSudoku V9

Building on HydroSudoku V1–V8, `tdoku`'s box-major triad representation, and `fastdoku`'s hybrid routing insights, V9 introduces **seven platform-agnostic microarchitectural and algorithmic improvements** — all verified by controlled ablations in [INVESTIGATIONS.md](INVESTIGATIONS.md):

1. **Carry-Save Adder (CSA) bit-sliced DPLL digit selection (`src/triad.rs`):** Replaces the 5-step serial `vpshufb` rotate-and-accumulate chain (~28 vector ops, 12+ cycles critical path) in `choose_band_and_value` with two 3-input scalar Full Adders over the 6 9-bit lane masks already in GPRs, yielding exact `count == 2`, `count == 3`, and `count >= 4` masks in 14 scalar ALU ops + `blsi` with zero shuffle-port contention.
2. **Fused 256-bit band triad-assertion (`src/triad.rs`):** Replaces 2× `swap_halves` + 6× 128-bit `vpshufb` + 4× `vpor` + 2× `vpandn` in `band_eliminate_body` with 2× 256-bit `vpshufb` reading peers 0 and 2 directly from lanes `0..2` of each 128-bit half + 2× 128-bit `vpshufb` for peer 1 (9 ops instead of 15).
3. **Off-critical-path positive triad messaging (`src/simd_x86.rs`, `src/triad.rs`):** Exploits the algebraic fact that horizontal positive triads of `new_box_elims` depend *only* on `across_rows` and vertical positive triads *only* on `cols`, assembling `hv_pos` via 1-cycle `vpblendd` in parallel with `ROT1/ROT2` and `which_nonzero`.
4. **First-solution tail-call specialization (`search_one`, `src/triad.rs`):** For `limit == 1`, eliminates the `Solver` struct, per-node `num_solutions == limit` checks, and the 768-byte `TState` solution copy, enabling right-branch tail recursion alongside 32-byte aligned inline AVX2 state copying (`TState::copy_inline`).
5. **4-Bit-Slice SIMD solution extraction (`src/subband.rs`):** Folds each band's 9 digit subbands into 4 binary bit-slices (`b0..b3` spelling `1..=9`) and expands only 4 masks in AVX2/NEON instead of 9 (**2.3× fewer vector ops**).
6. **Zero-copy `run_into` + propagation-solved fast path + zero-loop band partitioning (`src/subband.rs`):** Writes directly into the caller's `[u8; 81]` buffer (keeping `Outcome` in 24 bytes of registers, zero `sret` copies), skips `Solver` + `descend` + two 108-byte `poss` copies whenever propagation solves the puzzle outright (100% of `kaggle`, 73% of `17_clue`), and derives `clue_cells[0..3]` straight from the 81-bit `(lo, hi)` SIMD clue mask in 4 bit ops.
7. **Zero-waste augmented handoff (`subband` → `triad`):** On deferral, passes pre-scanned `(lo, hi)` clue bitmasks — and, whenever `subband` deduced additional solved cells prior to deferral, passes the augmented clue grid instead of discarding that work (cutting `magictour_top1465` `auto` latency by ~105 ns).

## Architecture & Engines

| Engine | Flag | Role |
|---|---|---|
| **Hybrid Router** | `--engine auto` (default) | Runs `subband` propagation to fixpoint; finishes easy/medium puzzles directly, or hands off pre-scanned/augmented state to `triad` if `> 50` cells remain or the 16-guess safety valve trips. |
| **Box-Major Triad SIMD** | `--engine triad` | 4×4 matrix of 9-bit candidate sets per box + 6-config S3 bands; AVX2 on x86-64, NEON on aarch64. Fastest on hard and extreme corpora. |
| **Exact-Closure Subband** | `--engine subband` | 27-bit band-by-digit bitboards with exact S3 closure tables, BMI2 `pext` (portable fallback), dirty worklist, and 4-bit-slice extraction. Fastest on easy/typical puzzles. |
| **Safe Reference Oracle** | `--engine baseline` | Plain cell-mask backtracking with zero `unsafe`, retained as an independent correctness oracle. |

The library also exports `Cube4Bit` (`[u64; 9]`, 72 bytes), preserving compatibility with HydroSudoku V1–V8's 4-bit piston representation.

## Usage

```bash
cargo build --release
cargo test --release
```

CLI subcommands:

```bash
hydrosudoku solve <file|->    # solve 81-char lines (. or 0 = blank, - = stdin)
hydrosudoku check <file|->    # classify unique / multiple / unsolvable + verify
hydrosudoku bench <file> [--rounds N] [--threads N] [--limit N] [--engine auto|triad|subband|baseline]
hydrosudoku gen <count> [--seed N]   # generate minimal unique puzzles
```

Quick standalone check using bundled Norvig hard lists:

```bash
./target/release/hydrosudoku check data/top95.txt
./target/release/hydrosudoku check data/hardest11.txt
./target/release/hydrosudoku bench data/top95.txt --rounds 5 --engine auto
```

Portable (non-AVX2/non-BMI2) verification:

```bash
cargo test --release --config 'build.rustflags=[]' --config 'build.rustdocflags=[]'
```

### Reproducing the Head-to-Head Comparison

```bash
# Clone tdoku (and unzip data.zip) and fastdoku
TDOKU_DIR=/path/to/tdoku FASTDOKU_DIR=/path/to/fastdoku ./bench/build_refs.sh
DATA=/path/to/tdoku/data CORE=0 ./bench/compare_all.sh
```

## Verification & Correctness

- `cargo test --release` executes 12 test suites verifying:
  - Exhaustive 512-entry exact-closure, forced-minirow, column-single, and neighbor-pointing tables.
  - `shrink_band` against its scalar definition across all 1- and 2-bit masks plus 200,000 random masks.
  - Every SIMD primitive (`popcounts9`, `row_peers`, `col_peers`, `clear_low_bit`, `minpos_after_sub`, `band_config_counts`, and off-critical-path `pos_triad_message_from_row_col`) directly against a scalar model.
  - `choose_digit_csa` against brute-force per-digit counting across 50,000 random 6-lane configurations.
  - Fused 256-bit `BAND_ASSERT_SHUF1/2` against the 6-shuffle reference across 2,000 random vectors.
  - Three-way cross-validation (`baseline` vs `subband` vs `triad`) across unique, minimal, multi-solution, and contradictory puzzles.
- All 7 uniquely-solvable `tdoku` corpora match `tdoku` and `fastdoku` bit-for-bit on checksums.

## Attribution & License

Licensed under **BSD-2-Clause** — see [LICENSE](LICENSE) and [NOTICE](NOTICE) for full attribution to `t-dillon/tdoku` (Tom Dillon), `JCZSolve` (zhouyundong_2012, champagne, JasonLion), `rocketbombs/fastdoku`, Peter Norvig, and the HydroSudoku V1–V8 paper (`DOI: 10.5281/zenodo.24756696`).
