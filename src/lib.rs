//! HydroSudoku V9 — Hybrid Exact-Closure Subband + Box-Major Triad SIMD Solver.
//!
//! Engines (all cross-validated against each other in the test suite):
//! - `triad`: Box-major 4×4-of-9-bit-sets DPLL SIMD engine (AVX2 on x86-64,
//!   NEON on aarch64) with CSA bit-sliced branch selection, fused 256-bit band
//!   triad-assertion, and off-critical-path positive triad messaging.
//! - `subband`: Exact-closure JCZSolve-family bitboard engine with zero-loop
//!   band partitioning, solved-cell delta guard, eager naked-single clearing,
//!   and 4-bit-slice SIMD solution extraction.
//! - `baseline`: Compact, zero-`unsafe` cell-mask solver used as an independent
//!   correctness oracle.
//! - `Cube4Bit`: HydroSudoku's 72-byte 4-bit-per-piston binary representation
//!   (`9 × u64`) from the V1–V8 Hydraulic-Magnetic Cube lineage.

pub mod subband;

mod clue_scan;

#[cfg(triad_engine)]
mod simd;

#[cfg(triad_engine)]
pub mod triad;

/// True when the SIMD `triad` engine is compiled for this target.
pub const HAS_TRIAD: bool = cfg!(triad_engine);

/// Hybrid router threshold: if `subband` leaves more than this many unsolved
/// cells at the first guess point, hand off to `triad`.
pub const HYBRID_MAX_UNSOLVED: u32 = 50;

/// Hybrid safety valve: if `subband` exceeds this many branch decisions,
/// hand off to `triad`.
pub const HYBRID_GUESS_BUDGET: u32 = 16;

#[cfg(feature = "stats")]
pub static GUESSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub const ALL: u16 = 0x1FF;

// ---------------------------------------------------------------------------
// HydroSudoku 4-Bit Cube Representation (`[u64; 9]`, 72 bytes)
// ---------------------------------------------------------------------------

/// Compact 72-byte 4-bit binary encoding of a 9×9 Sudoku grid (one nibble
/// `0..=9` per cell, 9 nibbles = 36 bits per row).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cube4Bit {
    pub rows: [u64; 9],
}

impl Cube4Bit {
    pub fn from_grid(grid: &[u8; 81]) -> Self {
        let mut rows = [0u64; 9];
        for r in 0..9 {
            let mut acc = 0u64;
            for c in 0..9 {
                acc |= ((grid[r * 9 + c] & 0xF) as u64) << (c * 4);
            }
            rows[r] = acc;
        }
        Self { rows }
    }

    pub fn to_grid(&self) -> [u8; 81] {
        let mut grid = [0u8; 81];
        for r in 0..9 {
            let row = self.rows[r];
            for c in 0..9 {
                grid[r * 9 + c] = ((row >> (c * 4)) & 0xF) as u8;
            }
        }
        grid
    }
}

// ---------------------------------------------------------------------------
// Parsing, formatting, and validation
// ---------------------------------------------------------------------------

/// Parse an 81-character Sudoku line (`1..=9` for clues, `.` or `0` for blanks).
pub fn parse_line(line: &str) -> Option<[u8; 81]> {
    let mut g = [0u8; 81];
    let mut i = 0;
    for ch in line.bytes() {
        match ch {
            b'1'..=b'9' => {
                if i >= 81 {
                    return None;
                }
                g[i] = ch - b'0';
                i += 1;
            }
            b'0' | b'.' => {
                if i >= 81 {
                    return None;
                }
                i += 1;
            }
            b' ' | b'\t' | b'\r' | b'\n' => {}
            _ => return None,
        }
    }
    if i == 81 { Some(g) } else { None }
}

pub fn grid_to_line(grid: &[u8; 81]) -> String {
    grid.iter()
        .map(|&d| if d == 0 { '.' } else { (b'0' + d) as char })
        .collect()
}

/// Verify that `sol` is a complete valid Sudoku solution consistent with `clues`.
pub fn is_valid_solution(sol: &[u8; 81], clues: &[u8; 81]) -> bool {
    let mut row_m = [0u16; 9];
    let mut col_m = [0u16; 9];
    let mut box_m = [0u16; 9];
    for i in 0..81 {
        let d = sol[i];
        if !(1..=9).contains(&d) {
            return false;
        }
        if clues[i] != 0 && clues[i] != d {
            return false;
        }
        let bit = 1u16 << (d - 1);
        let r = i / 9;
        let c = i % 9;
        let b = (r / 3) * 3 + c / 3;
        row_m[r] |= bit;
        col_m[c] |= bit;
        box_m[b] |= bit;
    }
    row_m.iter().all(|&m| m == ALL)
        && col_m.iter().all(|&m| m == ALL)
        && box_m.iter().all(|&m| m == ALL)
}

// ---------------------------------------------------------------------------
// Engine entry points
// ---------------------------------------------------------------------------

pub fn subband_solve_grid(clues: &[u8; 81]) -> Option<[u8; 81]> {
    subband::solve_grid(clues)
}

pub fn subband_count_solutions(clues: &[u8; 81], limit: u64) -> u64 {
    subband::count_solutions(clues, limit)
}

#[cfg(triad_engine)]
pub fn triad_solve_grid(clues: &[u8; 81]) -> Option<[u8; 81]> {
    triad::solve_grid(clues)
}

#[cfg(triad_engine)]
pub fn triad_count_solutions(clues: &[u8; 81], limit: u64) -> u64 {
    triad::count_solutions(clues, limit)
}

// ---------------------------------------------------------------------------
// Safe zero-`unsafe` reference oracle (`baseline`)
// ---------------------------------------------------------------------------

const PEERS: [[u8; 20]; 81] = build_peers();
const UNITS: [[u8; 9]; 27] = build_units();

const fn build_peers() -> [[u8; 20]; 81] {
    let mut p = [[0u8; 20]; 81];
    let mut c = 0;
    while c < 81 {
        let (r, col) = (c / 9, c % 9);
        let mut n = 0;
        let mut i = 0;
        while i < 81 {
            if i != c {
                let (ir, ic) = (i / 9, i % 9);
                if ir == r || ic == col || (ir / 3 == r / 3 && ic / 3 == col / 3) {
                    p[c][n] = i as u8;
                    n += 1;
                }
            }
            i += 1;
        }
        c += 1;
    }
    p
}

const fn build_units() -> [[u8; 9]; 27] {
    let mut u = [[0u8; 9]; 27];
    let mut r = 0;
    while r < 9 {
        let mut c = 0;
        while c < 9 {
            u[r][c] = (r * 9 + c) as u8;
            u[9 + c][r] = (r * 9 + c) as u8;
            c += 1;
        }
        r += 1;
    }
    let mut b = 0;
    while b < 9 {
        let (br, bc) = ((b / 3) * 3, (b % 3) * 3);
        let mut i = 0;
        while i < 9 {
            u[18 + b][i] = ((br + i / 3) * 9 + bc + i % 3) as u8;
            i += 1;
        }
        b += 1;
    }
    u
}

#[derive(Clone)]
struct RefState {
    cand: [u16; 81],
}

impl RefState {
    fn new() -> Self {
        Self { cand: [ALL; 81] }
    }

    fn assign(&mut self, cell: usize, bit: u16) -> bool {
        let other = self.cand[cell] & !bit;
        if self.cand[cell] & bit == 0 {
            return false;
        }
        if other == 0 {
            return true;
        }
        self.cand[cell] = bit;
        for &p in &PEERS[cell] {
            let pi = p as usize;
            if self.cand[pi] & bit != 0 {
                self.cand[pi] &= !bit;
                let rem = self.cand[pi];
                if rem == 0 {
                    return false;
                }
                if rem.is_power_of_two() && !self.assign(pi, rem) {
                    return false;
                }
            }
        }
        true
    }

    fn propagate_hidden(&mut self) -> bool {
        loop {
            let mut progress = false;
            for unit in &UNITS {
                let mut seen_once = 0u16;
                let mut seen_more = 0u16;
                let mut all_present = 0u16;
                for &c in unit {
                    let m = self.cand[c as usize];
                    seen_more |= seen_once & m;
                    seen_once |= m;
                    all_present |= m;
                }
                if all_present != ALL {
                    return false;
                }
                let unique = seen_once & !seen_more;
                if unique != 0 {
                    for &c in unit {
                        let ci = c as usize;
                        let hit = self.cand[ci] & unique;
                        if hit != 0 && !self.cand[ci].is_power_of_two() {
                            if !hit.is_power_of_two() {
                                return false;
                            }
                            if !self.assign(ci, hit) {
                                return false;
                            }
                            progress = true;
                        }
                    }
                }
            }
            if !progress {
                return true;
            }
        }
    }

    fn search(&mut self, limit: u64, count: &mut u64, first: &mut Option<[u8; 81]>) {
        if !self.propagate_hidden() {
            return;
        }
        let mut best = None;
        let mut best_n = 10u32;
        for i in 0..81 {
            let n = self.cand[i].count_ones();
            if n > 1 && n < best_n {
                best_n = n;
                best = Some(i);
                if n == 2 {
                    break;
                }
            }
        }
        let Some(cell) = best else {
            if first.is_none() {
                let mut g = [0u8; 81];
                for i in 0..81 {
                    g[i] = self.cand[i].trailing_zeros() as u8 + 1;
                }
                *first = Some(g);
            }
            *count += 1;
            return;
        };
        let mut bits = self.cand[cell];
        while bits != 0 {
            let b = bits & bits.wrapping_neg();
            bits &= bits - 1;
            let mut next = self.clone();
            if next.assign(cell, b) {
                next.search(limit, count, first);
                if *count >= limit {
                    return;
                }
            }
        }
    }
}

pub fn baseline_count_and_solve(clues: &[u8; 81], limit: u64) -> (u64, Option<[u8; 81]>) {
    let mut st = RefState::new();
    for (i, &d) in clues.iter().enumerate() {
        if d != 0 && !st.assign(i, 1u16 << (d - 1)) {
            return (0, None);
        }
    }
    let mut count = 0u64;
    let mut first = None;
    st.search(limit, &mut count, &mut first);
    (count, first)
}

pub fn baseline_solve_grid(clues: &[u8; 81]) -> Option<[u8; 81]> {
    baseline_count_and_solve(clues, 1).1
}

pub fn baseline_count_solutions(clues: &[u8; 81], limit: u64) -> u64 {
    baseline_count_and_solve(clues, limit).0
}

// ---------------------------------------------------------------------------
// Minimal unique puzzle generator
// ---------------------------------------------------------------------------

pub struct Rng(pub u64);

impl Rng {
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn shuffle<T>(&mut self, s: &mut [T]) {
        for i in (1..s.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            s.swap(i, j);
        }
    }
}

fn fill_random(grid: &mut [u8; 81], pos: usize, rng: &mut Rng) -> bool {
    if pos == 81 {
        return true;
    }
    let mut used = 0u16;
    for &p in &PEERS[pos] {
        let d = grid[p as usize];
        if d != 0 {
            used |= 1u16 << (d - 1);
        }
    }
    let mut digits = [1u8, 2, 3, 4, 5, 6, 7, 8, 9];
    rng.shuffle(&mut digits);
    for d in digits {
        if used & (1u16 << (d - 1)) == 0 {
            grid[pos] = d;
            if fill_random(grid, pos + 1, rng) {
                return true;
            }
        }
    }
    grid[pos] = 0;
    false
}

/// Generate a random minimal unique 9×9 Sudoku puzzle.
pub fn generate_puzzle(rng: &mut Rng) -> [u8; 81] {
    let mut grid = [0u8; 81];
    assert!(fill_random(&mut grid, 0, rng));
    let mut order: [usize; 81] = core::array::from_fn(|i| i);
    rng.shuffle(&mut order);
    for pos in order {
        let saved = grid[pos];
        grid[pos] = 0;
        if subband_count_solutions(&grid, 2) != 1 {
            grid[pos] = saved;
        }
    }
    grid
}

// ---------------------------------------------------------------------------
// Cross-validation tests across all engines
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const HARD_CASES: &[&str] = &[
        "53..7....6..195....98....6.8...6...34..8.3..17...2...6.6....28....419..5....8..79",
        "1....7.9..3..2...8..96..5....53..9...1..8...26....4...3......1..4......7..7...3..",
        "8..........36......7..9.2...5...7.......457.....1...3...1....68..85...1..9....4..",
        ".......1.4.........2...........5.4.7..8...3....1.9....3..4..2...5.1........8.6...",
        "4.....8.5.3..........7......2.....6.....8.4......1.......6.3.7.5..2.....1.4......",
    ];

    #[test]
    fn all_engines_agree_on_hard_cases_and_cube4bit_roundtrip() {
        for &line in HARD_CASES {
            let clues = parse_line(line).unwrap();
            let cube = Cube4Bit::from_grid(&clues);
            assert_eq!(cube.to_grid(), clues);

            let sol_base = baseline_solve_grid(&clues).expect("baseline solve");
            assert!(is_valid_solution(&sol_base, &clues));
            assert_eq!(baseline_count_solutions(&clues, 2), 1);

            let sol_sb = subband_solve_grid(&clues).expect("subband solve");
            assert_eq!(sol_sb, sol_base);
            assert_eq!(subband_count_solutions(&clues, 2), 1);

            #[cfg(triad_engine)]
            {
                let sol_tr = triad_solve_grid(&clues).expect("triad solve");
                assert_eq!(sol_tr, sol_base);
                assert_eq!(triad_count_solutions(&clues, 2), 1);
            }
        }
    }

    #[test]
    fn cross_validate_random_unique_multi_and_unsat() {
        let mut rng = Rng(0x243f_6a88_85a3_08d3);
        for _ in 0..80 {
            let mut p = generate_puzzle(&mut rng);
            let c_base = baseline_count_solutions(&p, 2);
            let c_sb = subband_count_solutions(&p, 2);
            assert_eq!(c_base, 1);
            assert_eq!(c_sb, 1);
            let s_base = baseline_solve_grid(&p).unwrap();
            let s_sb = subband_solve_grid(&p).unwrap();
            assert_eq!(s_sb, s_base);
            #[cfg(triad_engine)]
            {
                assert_eq!(triad_count_solutions(&p, 2), 1);
                assert_eq!(triad_solve_grid(&p).unwrap(), s_base);
            }

            // Drop 1 clue -> must become multi-solution (minimal puzzle).
            let pos = (0..81).find(|&i| p[i] != 0).unwrap();
            let saved = p[pos];
            p[pos] = 0;
            assert_eq!(subband_count_solutions(&p, 2), 2);
            #[cfg(triad_engine)]
            assert_eq!(triad_count_solutions(&p, 2), 2);
            p[pos] = saved;

            // Inject a contradiction -> 0 solutions everywhere.
            let empty = (0..81).find(|&i| p[i] == 0).unwrap();
            let row_start = (empty / 9) * 9;
            if let Some(conflict_digit) = (row_start..row_start + 9).map(|i| p[i]).find(|&d| d != 0)
            {
                p[empty] = conflict_digit;
                assert_eq!(baseline_count_solutions(&p, 2), 0);
                assert_eq!(subband_count_solutions(&p, 2), 0);
                #[cfg(triad_engine)]
                assert_eq!(triad_count_solutions(&p, 2), 0);
            }
        }
    }
}
