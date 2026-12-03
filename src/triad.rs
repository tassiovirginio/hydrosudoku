//! HydroSudoku V9 Box-Major Triad DPLL SIMD Engine.
//!
//! Architecture lineage:
//! - Box-as-4×4-matrix of 9-bit candidate sets with negative triad margins and
//!   6-configuration S3 band representation: Tom Dillon (`t-dillon/tdoku`, BSD-2-Clause).
//! - Algebraic hidden-single scan, assertion-exit box fixpoint, const-specialized
//!   peer dispatch, hot/cold propagation split, and pair-branch ordering:
//!   `rocketbombs/fastdoku` (BSD-2-Clause) & HydroSudoku V8.
//! - HydroSudoku V9 innovations implemented and verified here:
//!   1. Carry-Save Adder (CSA) bit-sliced 6-lane counter in `choose_band_and_value`
//!      (replaces 5 serial vector shuffles + 19 vector ops with 14 scalar ALU ops).
//!   2. Fused 256-bit band triad-assertion shuffles (`BAND_ASSERT_SHUF1/2`),
//!      eliminating both `swap_halves` and 2 vector shuffles per `band_eliminate`.
//!   3. Off-critical-path positive triad messaging (`pos_triad_message_from_row_col`),
//!      bypassing box-wide rotation and `which_nonzero` latency via 1-cycle `vpblendd`.
//!   4. 32-byte aligned `TState` with explicit inline AVX2 state copy (zero `memcpy`).
//!   5. Direct handoff entry point (`run_with_masks`) reusing pre-scanned clue masks.

use crate::simd::{
    band_config_counts, c16, c16_bytes, c8, ALL, CELLS_3X3, C16, C8, S0, S1, S2, S3, S4, S5, S6,
    XX,
};

// ---------------------------------------------------------------------------
// Compile-time lookup tables
// ---------------------------------------------------------------------------

static PEER_X_ELEM_TO_CONFIG_MASK: [[[u16; 8]; 4]; 3] = [
    [
        [0, ALL, ALL, ALL, 0, ALL, 0, 0],
        [ALL, 0, ALL, ALL, ALL, 0, 0, 0],
        [ALL, ALL, 0, 0, ALL, ALL, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
    ],
    [
        [ALL, ALL, 0, ALL, ALL, 0, 0, 0],
        [0, ALL, ALL, 0, ALL, ALL, 0, 0],
        [ALL, 0, ALL, ALL, 0, ALL, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
    ],
    [
        [ALL, 0, ALL, 0, ALL, ALL, 0, 0],
        [ALL, ALL, 0, ALL, 0, ALL, 0, 0],
        [0, ALL, ALL, ALL, ALL, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
    ],
];

static TRIADS_SHIFT0: [[u16; 8]; 3] = [
    [S4, S5, S6, S6, S4, S5, XX, XX],
    [S5, S6, S4, S5, S6, S4, XX, XX],
    [S6, S4, S5, S4, S5, S6, XX, XX],
];
static TRIADS_SHIFT1: [[u16; 8]; 3] = [
    [S5, S6, S4, S4, S5, S6, XX, XX],
    [S6, S4, S5, S6, S4, S5, XX, XX],
    [S4, S5, S6, S5, S6, S4, XX, XX],
];
static TRIADS_SHIFT2: [[u16; 8]; 3] = [
    [S6, S4, S5, S5, S6, S4, XX, XX],
    [S4, S5, S6, S4, S5, S6, XX, XX],
    [S5, S6, S4, S6, S4, S5, XX, XX],
];

/// Fused 256-bit shuffle controls for `band_eliminate_body`:
/// - Low 128-bit half reads peer 0 directly from lanes `0..2` (no `swap_halves`).
/// - High 128-bit half reads peer 2 directly from lanes `0..2` (no `swap_halves`).
static BAND_ASSERT_SHUF1: [u16; 16] = [
    S1, S2, S0, S0, S1, S2, XX, XX,
    S0, S1, S2, S1, S2, S0, XX, XX,
];
static BAND_ASSERT_SHUF2: [u16; 16] = [
    S2, S0, S1, S1, S2, S0, XX, XX,
    S1, S2, S0, S2, S0, S1, XX, XX,
];

const fn pair16(t: &[[u16; 8]; 3]) -> [[u16; 16]; 9] {
    let mut out = [[0u16; 16]; 9];
    let mut i = 0;
    while i < 3 {
        let mut j = 0;
        while j < 3 {
            let mut k = 0;
            while k < 8 {
                out[i * 3 + j][k] = t[i][k];
                out[i * 3 + j][8 + k] = t[j][k];
                k += 1;
            }
            j += 1;
        }
        i += 1;
    }
    out
}

#[repr(C, align(32))]
struct AlignedPairTable([[u16; 16]; 9]);

static TRIADS_SHIFT0_16: AlignedPairTable = AlignedPairTable(pair16(&TRIADS_SHIFT0));
static TRIADS_SHIFT1_16: AlignedPairTable = AlignedPairTable(pair16(&TRIADS_SHIFT1));
static TRIADS_SHIFT2_16: AlignedPairTable = AlignedPairTable(pair16(&TRIADS_SHIFT2));

static SHUFFLE_CONFIGS_TO_TRIADS: [[u16; 16]; 2] = [
    [S0, S1, S2, XX, S2, S0, S1, XX, S1, S2, S0, XX, XX, XX, XX, XX],
    [S4, S5, S3, XX, S5, S3, S4, XX, S3, S4, S5, XX, XX, XX, XX, XX],
];

static POS_TRIADS_TO_CANDIDATES: [[[u16; 16]; 2]; 2] = [
    [
        [S0, S0, S0, S1, S1, S1, S1, S2, S2, S2, S2, S0, S3, S3, S3, S3],
        [S0, S0, S0, S2, S1, S1, S1, S0, S2, S2, S2, S1, S3, S3, S3, S3],
    ],
    [
        [S0, S1, S2, S3, S0, S1, S2, S3, S0, S1, S2, S3, S1, S2, S0, S3],
        [S0, S1, S2, S3, S0, S1, S2, S3, S0, S1, S2, S3, S2, S0, S1, S3],
    ],
];

static BOX_MINIMUMS: [u16; 16] = [1, 1, 1, 6, 1, 1, 1, 6, 1, 1, 1, 6, 6, 6, 6, 0];
static LANE3_ALL: [u16; 8] = [0, 0, 0, ALL, 0, 0, 0, 0];

const fn build_cell_assignment_elims() -> [[[u16; 16]; 16]; 9] {
    let mut t = [[[0u16; 16]; 16]; 9];
    let cells = [0usize, 1, 2, 4, 5, 6, 8, 9, 10];
    let mut ci = 0;
    while ci < 9 {
        let i = cells[ci];
        let mut v = 0;
        while v < 9 {
            let mut j = 0;
            while j < 15 {
                t[v][i][j] = if j == i {
                    ALL ^ (1 << v)
                } else if j / 4 < 3 && j % 4 < 3 {
                    1 << v
                } else if j / 4 == i / 4 || j % 4 == i % 4 {
                    1 << v
                } else {
                    0
                };
                j += 1;
            }
            v += 1;
        }
        ci += 1;
    }
    t
}

static CELL_ASSIGNMENT_ELIMS: [[[u16; 16]; 16]; 9] = build_cell_assignment_elims();

const DIV3: [usize; 9] = [0, 0, 0, 1, 1, 1, 2, 2, 2];
const MOD3: [usize; 9] = [0, 1, 2, 0, 1, 2, 0, 1, 2];
const BOX_PEERS: [[[usize; 3]; 3]; 2] = [
    [[0, 1, 2], [3, 4, 5], [6, 7, 8]],
    [[0, 3, 6], [1, 4, 7], [2, 5, 8]],
];

// ---------------------------------------------------------------------------
// 32-byte aligned state (768 bytes = 24 AVX2 vectors)
// ---------------------------------------------------------------------------

#[repr(C, align(32))]
#[derive(Copy, Clone)]
struct Band {
    configurations: C8,
    eliminations: C8,
}

#[repr(C, align(32))]
#[derive(Copy, Clone)]
struct TState {
    /// `bands[0][idx]` horizontal, `bands[1][idx]` vertical (contiguous `[Band; 6]`).
    bands: [[Band; 3]; 2],
    boxen: [C16; 9],
    asserted: [C16; 9],
}

impl TState {
    #[inline]
    unsafe fn new() -> TState {
        let init = [ALL, ALL, ALL, ALL, ALL, ALL, 0, 0];
        TState {
            bands: [[Band { configurations: c8(&init), eliminations: C8::zero() }; 3]; 2],
            boxen: [C16::all(ALL); 9],
            asserted: [C16::all(0); 9],
        }
    }

    #[inline(always)]
    unsafe fn band(&mut self, vertical: usize, idx: usize) -> &mut Band {
        self.bands.get_unchecked_mut(vertical).get_unchecked_mut(idx)
    }

    /// Explicit aligned 32-byte inline copy (24 AVX2 vectors, zero PLT `memcpy` calls).
    #[inline(always)]
    unsafe fn copy_inline(&self) -> TState {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            use core::arch::x86_64::*;
            let mut dst = core::mem::MaybeUninit::<TState>::uninit();
            let s = self as *const TState as *const __m256i;
            let d = dst.as_mut_ptr() as *mut __m256i;
            let mut i = 0usize;
            while i < 24 {
                let v0 = _mm256_load_si256(s.add(i));
                let v1 = _mm256_load_si256(s.add(i + 1));
                let v2 = _mm256_load_si256(s.add(i + 2));
                let v3 = _mm256_load_si256(s.add(i + 3));
                _mm256_store_si256(d.add(i), v0);
                _mm256_store_si256(d.add(i + 1), v1);
                _mm256_store_si256(d.add(i + 2), v2);
                _mm256_store_si256(d.add(i + 3), v3);
                i += 4;
            }
            dst.assume_init()
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            *self
        }
    }
}

// ---------------------------------------------------------------------------
// Box <-> Band message passing
// ---------------------------------------------------------------------------

#[inline(always)]
unsafe fn configurations_to_positive_triads(configurations: C8) -> C16 {
    let tmp = C16::dup(configurations);
    tmp.shuffle(c16(&SHUFFLE_CONFIGS_TO_TRIADS[0]))
        .or(tmp.shuffle(c16(&SHUFFLE_CONFIGS_TO_TRIADS[1])))
}

#[inline(always)]
unsafe fn positive_triads_to_box_candidates(triads: C8, orientation: usize) -> C16 {
    let with_all = triads.or(c8(&LANE3_ALL));
    let tmp = C16::dup(with_all);
    tmp.shuffle(c16(&POS_TRIADS_TO_CANDIDATES[orientation][0]))
        .or(tmp.shuffle(c16(&POS_TRIADS_TO_CANDIDATES[orientation][1])))
}

#[inline(always)]
unsafe fn assertions_to_eliminations(
    assertions: C16,
    box_i: usize,
    box_j: usize,
    box_eliminations: &mut C16,
    h_band_eliminations: &mut C8,
    v_band_eliminations: &mut C8,
) {
    let cell_only = assertions.and(c16(&CELLS_3X3));
    let t = cell_only.or(cell_only.shift_rows_up2());
    let across_rows = t.or(t.shift_rows_up1());
    let cols = cell_only.column_unions();

    // Off-critical-path positive triad message: only depends on `across_rows` and `cols`,
    // executing in parallel with `box_unions_from_cols` and `which_nonzero`.
    let hv_pos = C16::pos_triad_message_from_row_col(across_rows, cols);
    let hv_neg = assertions.triad_message();

    let new_box_elims = cell_only
        .box_unions_from_cols(cols)
        .or(across_rows)
        .or(cell_only.which_nonzero());
    *box_eliminations = new_box_elims.xor(cell_only);

    let idx = box_j * 3 + box_i;
    let new_elims = hv_neg
        .shuffle(c16(TRIADS_SHIFT0_16.0.get_unchecked(idx)))
        .or(hv_pos.shuffle(c16(TRIADS_SHIFT1_16.0.get_unchecked(idx))))
        .or(hv_pos.shuffle(c16(TRIADS_SHIFT2_16.0.get_unchecked(idx))));
    *h_band_eliminations = h_band_eliminations.or(new_elims.get_lo());
    *v_band_eliminations = v_band_eliminations.or(new_elims.get_hi());
}

#[inline(always)]
unsafe fn box_restrict<const FROM_VERTICAL: usize>(
    state: &mut TState,
    box_idx: usize,
    candidates: C16,
) -> bool {
    if state.boxen.get_unchecked(box_idx).subset_of(candidates) {
        return true;
    }
    box_restrict_full::<FROM_VERTICAL>(state, box_idx, candidates)
}

#[inline(always)]
unsafe fn box_restrict_full<const FROM_VERTICAL: usize>(
    state: &mut TState,
    box_idx: usize,
    candidates: C16,
) -> bool {
    if !box_fixpoint(state, box_idx, candidates) {
        return false;
    }
    let box_i = *DIV3.get_unchecked(box_idx);
    let box_j = *MOD3.get_unchecked(box_idx);
    if FROM_VERTICAL != 0 {
        band_eliminate::<0>(state, box_i, box_j) && band_eliminate::<1>(state, box_j, box_i)
    } else {
        band_eliminate::<1>(state, box_j, box_i) && band_eliminate::<0>(state, box_i, box_j)
    }
}

#[inline(always)]
unsafe fn box_fixpoint(state: &mut TState, box_idx: usize, candidates: C16) -> bool {
    let mut eliminating = state.boxen.get_unchecked(box_idx).and_not(candidates);
    let box_i = *DIV3.get_unchecked(box_idx);
    let box_j = *MOD3.get_unchecked(box_idx);
    let box_minimums = c16(&BOX_MINIMUMS);

    let mut cells = *state.boxen.get_unchecked(box_idx);
    let mut asserted = *state.asserted.get_unchecked(box_idx);
    loop {
        cells = cells.and_not(eliminating);
        let counts = cells.popcounts9();
        if counts.any_less_than(box_minimums) {
            return false;
        }
        let triggered = counts.which_equal(box_minimums);
        let row_peers = cells.row_peers();
        let col_peers = cells.col_peers();
        let assertions = cells.and_not(row_peers.and(col_peers).and_not(triggered));
        if assertions.subset_of(asserted) {
            break;
        }
        asserted = assertions;

        let mut h_elims = state.bands.get_unchecked(0).get_unchecked(box_i).eliminations;
        let mut v_elims = state.bands.get_unchecked(1).get_unchecked(box_j).eliminations;
        assertions_to_eliminations(
            assertions,
            box_i,
            box_j,
            &mut eliminating,
            &mut h_elims,
            &mut v_elims,
        );
        state.bands.get_unchecked_mut(0).get_unchecked_mut(box_i).eliminations = h_elims;
        state.bands.get_unchecked_mut(1).get_unchecked_mut(box_j).eliminations = v_elims;
    }
    *state.boxen.get_unchecked_mut(box_idx) = cells;
    *state.asserted.get_unchecked_mut(box_idx) = asserted;
    true
}

#[inline(never)]
unsafe fn seed_box_assertions(state: &mut TState, box_idx: usize) -> bool {
    box_fixpoint(state, box_idx, C16::all(ALL))
}

#[inline(always)]
unsafe fn band_eliminate<const VERTICAL: usize>(
    state: &mut TState,
    band_idx: usize,
    from_peer: usize,
) -> bool {
    let band = state.band(VERTICAL, band_idx);
    if !band.configurations.intersects(band.eliminations) {
        return true;
    }
    band_eliminate_full::<VERTICAL>(state, band_idx, from_peer)
}

#[cfg(target_arch = "x86_64")]
unsafe extern "sysv64" fn band_eliminate_full<const VERTICAL: usize>(
    state: &mut TState,
    band_idx: usize,
    from_peer: usize,
) -> bool {
    band_eliminate_body::<VERTICAL>(state, band_idx, from_peer)
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn band_eliminate_full<const VERTICAL: usize>(
    state: &mut TState,
    band_idx: usize,
    from_peer: usize,
) -> bool {
    band_eliminate_body::<VERTICAL>(state, band_idx, from_peer)
}

#[inline(always)]
unsafe fn band_eliminate_body<const VERTICAL: usize>(
    state: &mut TState,
    band_idx: usize,
    from_peer: usize,
) -> bool {
    let band = state.band(VERTICAL, band_idx);
    let mut configs = band.configurations.and_not(band.eliminations);

    let triads = configurations_to_positive_triads(configs);
    let counts = triads.popcounts9();

    // Fused 256-bit band triad-assertion: peers 0 and 2 are shuffled in parallel
    // straight from lanes 0..2 of each 128-bit half (zero `swap_halves`).
    let asserting = triads.and(counts.which_equal(C16::all(3)));
    let p02 = asserting
        .shuffle(c16(&BAND_ASSERT_SHUF1))
        .or(asserting.shuffle(c16(&BAND_ASSERT_SHUF2)));
    let lo = asserting.get_lo();
    let p1 = lo
        .shuffle(c8(&TRIADS_SHIFT1[1]))
        .or(lo.shuffle(c8(&TRIADS_SHIFT2[1])));
    let elims = p02.get_lo().or(p02.get_hi()).or(p1);
    configs = configs.and_not(elims);

    state.band(VERTICAL, band_idx).configurations = configs;
    let triads = configurations_to_positive_triads(configs);

    match from_peer {
        0 => band_forward::<VERTICAL, 0>(state, band_idx, triads),
        1 => band_forward::<VERTICAL, 1>(state, band_idx, triads),
        _ => band_forward::<VERTICAL, 2>(state, band_idx, triads),
    }
}

#[inline(always)]
unsafe fn band_forward<const VERTICAL: usize, const FROM: usize>(
    state: &mut TState,
    band_idx: usize,
    triads: C16,
) -> bool {
    let box_peers = BOX_PEERS.get_unchecked(VERTICAL).get_unchecked(band_idx);
    const fn nxt<const F: usize>(k: usize) -> usize {
        (F + k) % 3
    }
    let (p0, p1, p2) = (nxt::<FROM>(1), nxt::<FROM>(2), FROM);
    box_restrict::<VERTICAL>(
        state,
        *box_peers.get_unchecked(p0),
        positive_triads_to_box_candidates(peer_triad(triads, p0), VERTICAL),
    ) && box_restrict::<VERTICAL>(
        state,
        *box_peers.get_unchecked(p1),
        positive_triads_to_box_candidates(peer_triad(triads, p1), VERTICAL),
    ) && box_restrict::<VERTICAL>(
        state,
        *box_peers.get_unchecked(p2),
        positive_triads_to_box_candidates(peer_triad(triads, p2), VERTICAL),
    )
}

#[inline(always)]
unsafe fn peer_triad(triads: C16, p: usize) -> C8 {
    if p == 0 {
        triads.get_lo()
    } else if p == 1 {
        triads.get_lo().swap_halves()
    } else {
        triads.get_hi()
    }
}

// ---------------------------------------------------------------------------
// DPLL Branching with CSA Bit-Sliced 6-Lane Counter
// ---------------------------------------------------------------------------

const NONE: u32 = u32::MAX;

/// Carry-Save Adder (CSA) bit-sliced counter over the 6 9-bit configuration lanes
/// packed in `(lo, hi)`: returns `(lowest_digit_bit_mask, is_exact_pair)`.
///
/// Replaces 5 serial vector shuffles + 19 vector bitwise ops with 14 scalar ALU
/// ops + 1 `blsi`, completely eliminating shuffle-port contention at branch nodes.
#[inline(always)]
fn choose_digit_csa(lo: u64, hi: u64) -> (u16, bool) {
    let c0 = (lo & 0xFFFF) as u32;
    let c1 = ((lo >> 16) & 0xFFFF) as u32;
    let c2 = ((lo >> 32) & 0xFFFF) as u32;
    let c3 = (lo >> 48) as u32;
    let c4 = (hi & 0xFFFF) as u32;
    let c5 = ((hi >> 16) & 0xFFFF) as u32;

    // Full adder 1: (c0, c1, c2) -> (s0, k0)
    let x0 = c0 ^ c1;
    let s0 = x0 ^ c2;
    let k0 = (c0 & c1) | (c2 & x0);

    // Full adder 2: (c3, c4, c5) -> (s1, k1)
    let x1 = c3 ^ c4;
    let s1 = x1 ^ c5;
    let k1 = (c3 & c4) | (c5 & x1);

    // Combine into 3-bit exact count (b2, b1, b0) per digit in parallel (0..=6).
    let b0 = s0 ^ s1;
    let c01 = s0 & s1;
    let xk = k0 ^ k1;
    let b1 = xk ^ c01;
    let b2 = (k0 & k1) | (c01 & xk);

    let only_two = (!b2) & b1 & (!b0);
    if only_two != 0 {
        ((only_two & only_two.wrapping_neg()) as u16, true)
    } else {
        let only_three = (!b2) & b1 & b0;
        let mask = if only_three != 0 { only_three } else { b2 };
        ((mask & mask.wrapping_neg()) as u16, false)
    }
}

#[inline(always)]
unsafe fn choose_band_and_value(state: &TState) -> (u32, C8, bool) {
    let counts = band_config_counts([
        state.bands[0][0].configurations,
        state.bands[0][1].configurations,
        state.bands[0][2].configurations,
        state.bands[1][0].configurations,
        state.bands[1][1].configurations,
        state.bands[1][2].configurations,
    ]);
    let config_minpos = counts.minpos_after_sub(10);
    if config_minpos & 0xFF00 != 0 {
        return (NONE, C8::zero(), false);
    }
    let best_band = config_minpos >> 16;
    let configurations = (*(state.bands.as_ptr() as *const Band).add(best_band as usize))
        .configurations;
    let (lo, hi) = configurations.to_u64_pair();
    let (digit_bit, pair) = choose_digit_csa(lo, hi);
    (best_band, C8::all(digit_bit), pair)
}

/// Specialized first-solution search (`limit == 1`):
/// - Returns `bool` in a register (no `Solver` struct, no `num_solutions`/`limit` checks).
/// - Extracts directly into `out` at the leaf (eliminates the 768-byte `TState` copy).
/// - Right branch tail-calls `search_one`.
#[inline(always)]
unsafe fn branch_one<const VERTICAL: usize>(
    band_idx: usize,
    value_mask: C8,
    pair: bool,
    state: &mut TState,
    out: *mut u8,
) -> bool {
    #[cfg(feature = "stats")]
    GUESSES.fetch_add(1, core::sync::atomic::Ordering::Relaxed);

    let value_configurations = state.band(VERTICAL, band_idx).configurations.and(value_mask);
    let assignment_elims = value_configurations.clear_low_bit();
    let negation_elims = value_configurations.xor(assignment_elims);
    let (first, second) = if pair {
        (negation_elims, assignment_elims)
    } else {
        (assignment_elims, negation_elims)
    };
    let mut copy = state.copy_inline();
    {
        let b = copy.band(VERTICAL, band_idx);
        b.eliminations = b.eliminations.or(first);
    }
    if band_eliminate::<VERTICAL>(&mut copy, band_idx, 0) && search_one(&mut copy, out) {
        return true;
    }
    {
        let b = state.band(VERTICAL, band_idx);
        b.eliminations = b.eliminations.or(second);
    }
    band_eliminate::<VERTICAL>(state, band_idx, 0) && search_one(state, out)
}

unsafe fn search_one(state: &mut TState, out: *mut u8) -> bool {
    let (band, value_mask, pair) = choose_band_and_value(state);
    if band == NONE {
        if !out.is_null() {
            extract_solution_ptr(state, out);
        }
        return true;
    }
    if band < 3 {
        branch_one::<0>(band as usize, value_mask, pair, state, out)
    } else {
        branch_one::<1>(band as usize - 3, value_mask, pair, state, out)
    }
}

struct Solver {
    limit: u64,
    num_solutions: u64,
    solution: core::mem::MaybeUninit<TState>,
    #[cfg(feature = "stats")]
    guesses: u64,
}

impl Solver {
    #[inline(always)]
    unsafe fn branch_on_band_and_value<const VERTICAL: usize>(
        &mut self,
        band_idx: usize,
        value_mask: C8,
        pair: bool,
        state: &mut TState,
    ) {
        #[cfg(feature = "stats")]
        {
            self.guesses += 1;
        }
        let value_configurations = state.band(VERTICAL, band_idx).configurations.and(value_mask);
        let assignment_elims = value_configurations.clear_low_bit();
        let negation_elims = value_configurations.xor(assignment_elims);
        let (first, second) = if pair {
            (negation_elims, assignment_elims)
        } else {
            (assignment_elims, negation_elims)
        };
        let mut copy = state.copy_inline();
        {
            let b = copy.band(VERTICAL, band_idx);
            b.eliminations = b.eliminations.or(first);
        }
        if band_eliminate::<VERTICAL>(&mut copy, band_idx, 0) {
            self.count_solutions(&mut copy);
            if self.num_solutions == self.limit {
                return;
            }
        }
        {
            let b = state.band(VERTICAL, band_idx);
            b.eliminations = b.eliminations.or(second);
        }
        if band_eliminate::<VERTICAL>(state, band_idx, 0) {
            self.count_solutions(state);
        }
    }

    unsafe fn count_solutions(&mut self, state: &mut TState) {
        let (band, value_mask, pair) = choose_band_and_value(state);
        if band == NONE {
            self.num_solutions += 1;
            if self.num_solutions == self.limit {
                self.solution.write(state.copy_inline());
            }
        } else if band < 3 {
            self.branch_on_band_and_value::<0>(band as usize, value_mask, pair, state);
        } else {
            self.branch_on_band_and_value::<1>(band as usize - 3, value_mask, pair, state);
        }
    }
}

// ---------------------------------------------------------------------------
// Initialization and extraction
// ---------------------------------------------------------------------------

const BOX_INDEXING: [[u8; 6]; 81] = build_box_indexing();
const ROW_COL_OF: [[u8; 2]; 81] = build_row_col();

const fn build_row_col() -> [[u8; 2]; 81] {
    let mut t = [[0u8; 2]; 81];
    let mut cell = 0;
    while cell < 81 {
        t[cell] = [(cell / 9) as u8, (cell % 9) as u8];
        cell += 1;
    }
    t
}

static ROW_BCAST: [u8; 32] = build_bcast(true);
static COL_BCAST: [u8; 32] = build_bcast(false);

const fn build_bcast(by_row: bool) -> [u8; 32] {
    let mut t = [0u8; 32];
    let mut b = 0;
    while b < 32 {
        let lane = b / 2;
        let idx = if by_row { lane / 4 } else { lane % 4 };
        t[b] = (2 * idx + b % 2) as u8;
        b += 1;
    }
    t
}

const fn build_box_indexing() -> [[u8; 6]; 81] {
    let mut t = [[0u8; 6]; 81];
    let mut cell = 0;
    while cell < 81 {
        let box_i = cell / 27;
        let box_j = (cell % 9) / 3;
        let elem_i = (cell / 9) % 3;
        let elem_j = cell % 3;
        t[cell] = [
            box_i as u8,
            box_j as u8,
            (box_i * 3 + box_j) as u8,
            elem_i as u8,
            elem_j as u8,
            (elem_i * 4 + elem_j) as u8,
        ];
        cell += 1;
    }
    t
}

#[inline(always)]
unsafe fn init_clue(state: &mut TState, cell: usize, digit: u8) {
    let value = (digit - 1) as usize;
    let ix = BOX_INDEXING.get_unchecked(cell);
    let (box_i, box_j) = (ix[0] as usize, ix[1] as usize);
    let bx = ix[2] as usize;
    let (elem_i, elem_j) = (ix[3] as usize, ix[4] as usize);
    let elem = ix[5] as usize;
    *state.boxen.get_unchecked_mut(bx) = state.boxen.get_unchecked(bx).and_not(c16(
        CELL_ASSIGNMENT_ELIMS.get_unchecked(value).get_unchecked(elem),
    ));
    let candidate = C8::all(1 << value);
    {
        let b = state.band(0, box_i);
        b.eliminations = c8(PEER_X_ELEM_TO_CONFIG_MASK.get_unchecked(box_j).get_unchecked(elem_i))
            .and(candidate)
            .or(b.eliminations);
    }
    {
        let b = state.band(1, box_j);
        b.eliminations = c8(PEER_X_ELEM_TO_CONFIG_MASK.get_unchecked(box_i).get_unchecked(elem_j))
            .and(candidate)
            .or(b.eliminations);
    }
}

#[inline]
unsafe fn seed_peer_eliminations(
    state: &mut TState,
    row_digits: &[u16; 12],
    col_digits: &[u16; 12],
) {
    let row_ctrl = c16_bytes(&ROW_BCAST);
    let col_ctrl = c16_bytes(&COL_BCAST);
    let cells_only = c16(&CELLS_3X3);
    let one = C16::all(1);
    for bx in 0..9 {
        let rp = row_digits.as_ptr().add(*DIV3.get_unchecked(bx) * 3);
        let cp = col_digits.as_ptr().add(*MOD3.get_unchecked(bx) * 3);
        let r = (rp as *const u64).read_unaligned();
        let c = (cp as *const u64).read_unaligned();
        let spread = C16::splat_u64(r)
            .shuffle(row_ctrl)
            .or(C16::splat_u64(c).shuffle(col_ctrl));
        let cells = *state.boxen.get_unchecked(bx);
        let settled = cells.popcounts9().which_equal(one);
        *state.boxen.get_unchecked_mut(bx) =
            cells.and_not(spread.and(cells_only).and_not(settled));
    }
}

unsafe fn init_and_propagate_masks(
    state: &mut TState,
    clues: &[u8; 81],
    mut lo: u64,
    mut hi: u32,
) -> bool {
    let mut row_digits = [0u16; 12];
    let mut col_digits = [0u16; 12];
    while lo != 0 {
        let cell = lo.trailing_zeros() as usize;
        lo &= lo - 1;
        let digit = *clues.get_unchecked(cell);
        init_clue(state, cell, digit);
        let rc = ROW_COL_OF.get_unchecked(cell);
        let bit = 1u16 << (digit - 1);
        *row_digits.get_unchecked_mut(rc[0] as usize) |= bit;
        *col_digits.get_unchecked_mut(rc[1] as usize) |= bit;
    }
    while hi != 0 {
        let cell = 64 + hi.trailing_zeros() as usize;
        hi &= hi - 1;
        let digit = *clues.get_unchecked(cell);
        init_clue(state, cell, digit);
        let rc = ROW_COL_OF.get_unchecked(cell);
        let bit = 1u16 << (digit - 1);
        *row_digits.get_unchecked_mut(rc[0] as usize) |= bit;
        *col_digits.get_unchecked_mut(rc[1] as usize) |= bit;
    }
    seed_peer_eliminations(state, &row_digits, &col_digits);
    for bx in 0..9 {
        if !seed_box_assertions(state, bx) {
            return false;
        }
    }
    band_eliminate::<0>(state, 0, 1)
        && band_eliminate::<1>(state, 0, 1)
        && band_eliminate::<0>(state, 1, 2)
        && band_eliminate::<1>(state, 1, 2)
        && band_eliminate::<0>(state, 2, 0)
        && band_eliminate::<1>(state, 2, 0)
}

#[cold]
#[inline(never)]
unsafe fn extract_solution_ptr(state: &TState, out: *mut u8) {
    for bx in 0..9 {
        let rows = state.boxen[bx].extract_rows_u64();
        let base = DIV3[bx] * 27 + MOD3[bx] * 3;
        for r in 0..3 {
            let row = rows[r];
            let off = base + 9 * r;
            *out.add(off) = (row & 0xFFFF).trailing_zeros() as u8 + 1;
            *out.add(off + 1) = ((row >> 16) & 0xFFFF).trailing_zeros() as u8 + 1;
            *out.add(off + 2) = ((row >> 32) & 0xFFFF).trailing_zeros() as u8 + 1;
        }
    }
}

#[cold]
#[inline(never)]
unsafe fn extract_solution(state: &TState, out: &mut [u8; 81]) {
    extract_solution_ptr(state, out.as_mut_ptr());
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

#[cfg(feature = "stats")]
use crate::GUESSES;

/// Run Triad using pre-scanned clue bitmasks `(lo, hi)` and write solution
/// directly into `out` if provided (zero-rescan, zero-sret-copy).
pub fn run_into_with_masks(
    clues: &[u8; 81],
    lo: u64,
    hi: u32,
    limit: u64,
    out: Option<&mut [u8; 81]>,
) -> u64 {
    unsafe {
        let mut state = TState::new();
        if !init_and_propagate_masks(&mut state, clues, lo, hi) {
            return 0;
        }
        if limit == 1 {
            let out_ptr = match out {
                Some(buf) => buf.as_mut_ptr(),
                None => core::ptr::null_mut(),
            };
            return u64::from(search_one(&mut state, out_ptr));
        }
        let mut solver = Solver {
            limit,
            num_solutions: 0,
            solution: core::mem::MaybeUninit::uninit(),
            #[cfg(feature = "stats")]
            guesses: 0,
        };
        solver.count_solutions(&mut state);
        #[cfg(feature = "stats")]
        GUESSES.fetch_add(solver.guesses, core::sync::atomic::Ordering::Relaxed);
        if solver.num_solutions == limit {
            if let Some(buf) = out {
                extract_solution(solver.solution.assume_init_ref(), buf);
            }
        }
        solver.num_solutions
    }
}

pub fn solve_into(clues: &[u8; 81], out: &mut [u8; 81]) -> bool {
    let (lo, hi) = unsafe { crate::clue_scan::clue_masks(clues) };
    run_into_with_masks(clues, lo, hi, 1, Some(out)) > 0
}

pub fn solve_grid(clues: &[u8; 81]) -> Option<[u8; 81]> {
    let (lo, hi) = unsafe { crate::clue_scan::clue_masks(clues) };
    let mut out = [0u8; 81];
    if run_into_with_masks(clues, lo, hi, 1, Some(&mut out)) > 0 {
        Some(out)
    } else {
        None
    }
}

pub fn count_solutions(clues: &[u8; 81], limit: u64) -> u64 {
    let (lo, hi) = unsafe { crate::clue_scan::clue_masks(clues) };
    run_into_with_masks(clues, lo, hi, limit, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn next_u64(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    #[test]
    fn csa_digit_selection_matches_brute_force() {
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..50_000 {
            let mut lanes = [0u16; 6];
            for x in &mut lanes {
                *x = (next_u64(&mut rng) as u16) & ALL;
            }
            // Ensure at least one digit has count >= 2 (valid unfixed band).
            let mut cnt = [0u32; 9];
            for &m in &lanes {
                for d in 0..9 {
                    if m & (1 << d) != 0 {
                        cnt[d] += 1;
                    }
                }
            }
            let want_two = (0..9).find(|&d| cnt[d] == 2);
            let want_three = (0..9).find(|&d| cnt[d] == 3);
            let want_four = (0..9).find(|&d| cnt[d] >= 4);
            let Some((want_d, want_pair)) = want_two
                .map(|d| (d, true))
                .or_else(|| want_three.map(|d| (d, false)))
                .or_else(|| want_four.map(|d| (d, false)))
            else {
                continue;
            };

            let lo = (lanes[0] as u64)
                | ((lanes[1] as u64) << 16)
                | ((lanes[2] as u64) << 32)
                | ((lanes[3] as u64) << 48);
            let hi = (lanes[4] as u64) | ((lanes[5] as u64) << 16);
            let (got_mask, got_pair) = choose_digit_csa(lo, hi);
            assert_eq!(got_mask, 1u16 << want_d);
            assert_eq!(got_pair, want_pair);
        }
    }

    #[test]
    fn fused_band_assert_shuffles_match_reference() {
        let mut rng = 0x1337_c0de_cafe_babeu64;
        for _ in 0..2000 {
            let mut a = [0u16; 16];
            for x in &mut a {
                *x = (next_u64(&mut rng) as u16) & ALL;
            }
            unsafe {
                let asserting = c16(&a);
                let lo = asserting.get_lo();
                let hi = asserting.get_hi();
                // Reference 6-shuffle computation
                let ref_elims = lo
                    .swap_halves()
                    .shuffle(c8(&TRIADS_SHIFT1[0]))
                    .or(lo.swap_halves().shuffle(c8(&TRIADS_SHIFT2[0])))
                    .or(lo.shuffle(c8(&TRIADS_SHIFT1[1])))
                    .or(lo.shuffle(c8(&TRIADS_SHIFT2[1])))
                    .or(hi.swap_halves().shuffle(c8(&TRIADS_SHIFT1[2])))
                    .or(hi.swap_halves().shuffle(c8(&TRIADS_SHIFT2[2])));
                // Fused 256-bit computation
                let p02 = asserting
                    .shuffle(c16(&BAND_ASSERT_SHUF1))
                    .or(asserting.shuffle(c16(&BAND_ASSERT_SHUF2)));
                let p1 = lo
                    .shuffle(c8(&TRIADS_SHIFT1[1]))
                    .or(lo.shuffle(c8(&TRIADS_SHIFT2[1])));
                let fast_elims = p02.get_lo().or(p02.get_hi()).or(p1);
                assert_eq!(fast_elims.to_u64_pair(), ref_elims.to_u64_pair());
            }
        }
    }
}
