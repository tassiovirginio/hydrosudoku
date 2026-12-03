# Investigations & Controlled Ablation Log (HydroSudoku V9)

Engineering record behind [HydroSudoku V9 (`hydrosudoku`)](README.md): what changed relative to both [`t-dillon/tdoku`](https://github.com/t-dillon/tdoku) and [`rocketbombs/fastdoku`](https://github.com/rocketbombs/fastdoku), how each optimization performed under pinned single-core measurements, and which plausible optimizations were **measured and rejected**.

**Measurement discipline:**
- Machine: Intel Core i7-12700 (Alder Lake, AVX2 + BMI2, Linux x86-64), pinned to P-core 0 (`taskset -c 0`).
- Compilers: `rustc 1.100.0` (`opt-level=3`, `lto="fat"`, `codegen-units=1`, `-C target-cpu=native`), `clang++ 21.1.8` (`-O3 -march=native -flto`). No PGO for any binary.
- Validity gate: No optimization is accepted unless every unit test, SIMD vocabulary test, and solution checksum across all uniquely-solvable corpora remains **bit-identical** to `tdoku` and `fastdoku`.

---

## 1. The Linux SysV Baseline Reality Check

`fastdoku`'s headline margins on hard corpora (+16% to +25% over upstream `tdoku` on Windows) come largely from two **Windows x64 ABI** mitigations: a hot/cold split avoiding callee-saved `xmm6`–`xmm15` spills and `extern "sysv64"` on `band_eliminate_full`.

Under Linux x86-64 (where SysV ABI is already the default and all 16 vector registers are caller-saved), compiling upstream `tdoku` with Clang 21 + LTO reverses the picture on hard corpora:

| Corpus | `tdoku` (Clang 21 LTO) | `tdoku+fastpath` | `fastdoku auto` | `hydrosudoku triad` | `hydrosudoku auto` |
|---|---:|---:|---:|---:|---:|
| `puzzles3_magictour_top1465` | 4.092 µs | 4.199 µs | 4.574 µs | **4.034 µs** | 4.356 µs |
| `puzzles4_forum_hardest_1905` (2.13M) | 15.210 µs | 15.564 µs | 15.935 µs | **14.896 µs** | 15.241 µs |
| `puzzles5_forum_hardest_1905_11+` | 18.178 µs | 18.617 µs | 18.787 µs | **17.696 µs** | 18.049 µs |
| `puzzles6_forum_hardest_1106` | 29.169 µs | 29.969 µs | 28.164 µs | **26.647 µs** | 27.126 µs |

`tdoku+fastpath` is **2%–6% slower** than upstream `tdoku` on Linux because the forced `noinline` boundary adds call overhead without avoiding any spills. Beating both `tdoku` and `fastdoku` on Linux therefore requires genuinely better work per node and per deduction — not ABI workarounds.

---

## 2. Optimizations That Earned Their Place

### 2.1 Box-Major Triad Engine (`src/triad.rs`, `src/simd_x86.rs`)

Together, the four V9 triad optimizations put `hydrosudoku triad` **+3.3% to +5.5% ahead of `fastdoku triad`** and **+1.4% to +11.7% ahead of Clang-21 LTO `tdoku`** on every corpus (8/8 sweep):

1. **Carry-Save Adder (CSA) bit-sliced 6-lane counter (`choose_digit_csa`):**
   - Both `tdoku` and `fastdoku` count per-digit multiplicities across a band's 6 configuration lanes via a 5-step serial `vpshufb` rotate-and-accumulate chain (~28 vector ops, 12+ cycles latency).
   - Because `band_config_counts` already moves each band's two `u64` halves into GPRs for `popcnt`, unpacking the 6 9-bit lane masks and applying two 3-input scalar Full Adders produces the exact 3-bit count `(b2, b1, b0)` for all 9 digits in parallel:
     - `count == 2`: `(!b2) & b1 & (!b0)`
     - `count == 3`: `(!b2) & b1 & b0`
     - `count >= 4`: `b2`
   - Total: 14 scalar ALU ops + `blsi` + `vpbroadcastw`, zero vector shuffle-port contention, 100% identical branch choices (verified across 50,000 random configurations).

2. **Fused 256-bit band triad-assertion (`BAND_ASSERT_SHUF1/2`):**
   - In `band_eliminate_body`, `asserting` holds peer 0 in low-half lanes `0..2`, peer 1 in low-half lanes `4..6`, and peer 2 in high-half lanes `0..2`.
   - Upstream `tdoku` and `fastdoku` execute 2× `swap_halves` + 6× 128-bit `vpshufb` + 4× `vpor` + 2× `vpandn` (15 ops).
   - Reading peers 0 and 2 directly from lanes `0..2` of each 128-bit half via two 256-bit `vpshufb` shuffles plus two 128-bit shuffles for peer 1 collapses this to 9 ops with zero `swap_halves` (verified against the 6-shuffle formula across 2,000 random vectors).

3. **Off-critical-path positive triad messaging (`pos_triad_message_from_row_col`):**
   - In `assertions_to_eliminations`, `hv_pos` only reads lanes `3, 7, 11` (horizontal positive triads) and `12, 13, 14` (vertical positive triads) of `new_box_elims`.
   - Algebraically, because `cell_only` is masked to the 3×3 submatrix, lanes `3, 7, 11` depend *only* on `across_rows` and lanes `12, 13, 14` depend *only* on `cols = cell_only.column_unions()` — neither depends on `ROT1/ROT2` or `which_nonzero`.
   - Building `h_pos` from `across_rows` and blending it into `cols` via 1-cycle `vpblendd` takes the entire box-wide rotation and `which_nonzero` off the `hv_pos → band_elims` critical path.

4. **32-byte aligned `TState` + inline AVX2 copy + `search_one` tail-call specialization:**
   - Aligning `Band` and `TState` to 32 bytes eliminates split cache-line loads/stores; `copy_inline` emits 24 aligned `vmovdqa` load/store pairs (zero PLT `memcpy` calls).
   - For `limit == 1`, `search_one` drops the `Solver` struct, per-node `num_solutions == limit` branches, and the 768-byte `TState` solution copy (extracting directly at the leaf and tail-calling the right branch).
   - Measured impact on deep search: `hardest_11+` `17.764 → 17.692 µs`, `hardest_1106` `26.918 → 26.519 µs` (**−1.5%**).

### 2.2 Exact-Closure Subband Engine (`src/subband.rs`) & Hybrid Router (`src/main.rs`)

Together, these cut `puzzles0_kaggle` from `456.3 ns` (`fastdoku`) down to **`427.7 ns` (+6.7%)**, `puzzles2_17_clue` from `1.338 µs` to **`1.301 µs` (+2.8%)**, `puzzles1_unbiased` from `1.262 µs` to **`1.237 µs` (+2.0%)**, and `puzzles3_magictour_top1465` from `4.574 µs` to **`4.356 µs` (+5.0%)**:

5. **4-Bit-Slice SIMD solution extraction (`extract`):**
   - Each solved cell has exactly one digit `1..=9`. Folding each band's 9 subbands into 4 binary bit-slices (`b0..b3`) reduces the vector expansion loop from 9 iterations (162 AVX2 ops) to **4 iterations (69 AVX2 ops — 2.3× fewer vector ops)**, with the same optimization mirrored on ARM64 NEON.

6. **Zero-copy `run_into` + propagation-solved fast path + zero-loop band partitioning:**
   - Passing `out: Option<&mut [u8; 81]>` directly into `run_into` shrinks `Outcome` from 96 bytes (`sret` hidden pointer + double 81-byte copies) to **24 bytes returned in registers**.
   - Checking `if state.is_solved()` right after `full_update()` bypasses `Solver` initialization, `descend`, and two 108-byte `poss` copies on 100% of `kaggle`, 73% of `17_clue`, and 40% of `unbiased`.
   - Deriving `clue_cells[0..3]` directly from `(orig_lo, orig_hi)` in 4 shift/mask ops eliminates the 27-iteration `clue_cells` fold loop and fuses duplicate-clue `unit_bits` validation into the subband build loop.

7. **Zero-waste augmented handoff (`DeferredInOut`):**
   - On deferral, `subband` always passes pre-scanned `(lo, hi)` masks to `triad` (zero 81-byte rescan).
   - Whenever `subband` deduced at least one new solved cell prior to deferring (`newly_any != 0`), it writes the augmented clue grid into the caller's unused `out` buffer so `triad` starts strictly closer to the solution instead of discarding `subband`'s propagation work.
   - Measured impact: `magictour_top1465` `auto` dropped **`4.459 → 4.354 µs` (−105 ns)**, `17_clue` dropped **`1.316 → 1.299 µs`**, and `kaggle` dropped **`429.0 → 426.0 ns`** (zero overhead on the non-deferral path).

---

## 3. What Looked Promising and Lost (Rejected by Measurement)

Every rejected idea below was implemented, verified for correctness, benchmarked on the same pinned P-core, and reverted:

| Experiment | Expected win | Measured result | Root cause |
|---|---|---|---|
| **Subband solved-cell delta guard** (`let newly_solved = solved & unsolved[band]; if newly_solved == 0 { return }`) + eager `unsolved` clear in `naked_singles` | Skip redundant AVX2 `sweep_band` on subbands whose clues keep `FORCED & COL_SINGLE != 0` | **+7.6% faster on `serg`** (`1.054 vs 1.134 µs`), but **−24 ns on `kaggle`**, **−73 ns on `17_clue`**, **−459 ns on `magictour`**, **−2.1 µs on `hardest_11+`** | Turning the single biased `solved_mr == 0` guard into a second `newly_solved == 0` branch created a ~50/50 mispredicting branch on every propagation-heavy puzzle; only multi-solution `serg` had biased re-visits. |
| **Overlapping direct AVX2 stores in `extract`** (writing 32 bytes straight to `out[0..32]` and `out[27..59]` without a 32-byte stack buffer) | Save two 27-byte `copy_from_slice` calls | **−51 ns slower on `kaggle`** (`515 vs 464 ns`) | Disassembly (`objdump -d`) showed LLVM SROA shattering the overlapping `[u8; 81]` aggregate into ~35 unaligned 1/2/4/8-byte scalar loads/stores with severe store-forwarding stalls. Restoring the clean 32-byte buffer dropped `kaggle` straight to `427.7 ns`. |
| **Guarding 2nd `configurations_to_positive_triads` in `band_eliminate_body`** (`if configs.intersects(elims)`) | Skip 2× 256-bit `vpshufb` when triad-count==3 eliminated nothing | **−170 ns slower on `magictour`** (`4.089 → 4.259 µs`) and **−93 ns slower on `hardest_11+`** | Branch misprediction cost exceeded the 3-cycle unconditional vector shuffle. |
| **Pure scalar `cmov` band-minimum loop** in `choose_band_and_value` (replacing `band_config_counts` + `vphminposuw`) | Avoid stack assembly + `phminposuw` + reloading `best_band` | **−138 ns slower on `magictour`** (`4.089 → 4.227 µs`), neutral on `hardest_11+`, slightly better on `hardest_1106` | `vphminposuw` finds the minimum of all 6 bands in 1 instruction versus a 6-step serial `cmp/cmov` chain. Reverted to `vphminposuw` + CSA. |
