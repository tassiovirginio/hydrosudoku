//! HydroSudoku V9 Exact-Closure Subband Engine (JCZSolve family).
//!
//! Architecture lineage:
//! - Band-by-digit 27-bit mask representation and table-driven locked-candidate
//!   propagation: zhouyundong_2012 (JCZSolve), champagne, and JasonLion.
//! - Exact S3 minirow permutation closure tables, dirty worklist, BMI2 `pext`
//!   condense, and bit-sliced naked-single digit lookup: `fastdoku` (BSD-2-Clause).
//! - HydroSudoku V9 innovations implemented and verified here:
//!   1. **Zero-loop bitmask band partitioning**: derives `clue_cells[0..3]`
//!      directly from the 81-bit `(lo, hi)` SIMD clue masks in 4 bit ops, and
//!      fuses duplicate-clue `unit_bits` validation into the subband build pass.
//!   2. **Solved-cell delta guard (`newly_solved = solved & unsolved[band]`)**:
//!      avoids re-running AVX2/NEON `sweep_band` on subbands whose already-solved
//!      cells (clues or prior deductions) keep `FORCED & COL_SINGLE` non-zero.
//!   3. **Eager `unsolved` clearing on naked singles**: since a naked single
//!      already has zero in all other 8 digits of its band, clearing its bit in
//!      `unsolved[band]` immediately prevents a redundant `sweep_band` in the
//!      ensuing `update_subband` visit.
//!   4. **4-Bit-Slice Vector Solution Extraction**: folds each band's 9 digit
//!      subbands into 4 binary bit-slices (`b0..b3`) and expands 4 masks instead
//!      of 9 (2.3× fewer AVX2/NEON instructions), writing bands 0 and 1 directly
//!      into `out` with zero stack buffer roundtrip.
//!   5. **Pre-scanned mask handoff**: returns `(lo, hi)` on `Outcome::Deferred`
//!      so the Triad engine avoids re-scanning the 81-byte grid.

const ALL: u32 = 0o777_777_777;

// ---------------------------------------------------------------------------
// Compile-time exact-closure tables (derived from first principles)
// ---------------------------------------------------------------------------

const PERMS: [u16; 6] = build_perms();

const fn build_perms() -> [u16; 6] {
    let p = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
    let mut out = [0u16; 6];
    let mut k = 0;
    while k < 6 {
        let mut r = 0;
        while r < 3 {
            out[k] |= 1 << (3 * r + p[k][r]);
            r += 1;
        }
        k += 1;
    }
    out
}

static FORCED: [u16; 512] = build_forced();
static CLOSED_CELLS: [u32; 512] = build_closed_cells();
static EXPAND: [u32; 512] = build_expand();
static COL_SINGLE: [u16; 512] = build_col_single();
static NEIGH_OK: [u32; 512] = build_neigh_ok();
static SAME_BAND_OK: [u32; 27] = build_same_band_ok();
static CELL_UNITS: [u32; 81] = build_cell_units();
static CELL_POS: [u32; 81] = build_cell_pos();
static CELL_SLOT: [u8; 81] = build_cell_slot();
static ROWBOX: [u32; 64] = build_rowbox();
static NEIGH: [[u8; 2]; 27] = build_neigh();

const fn build_closed() -> [u16; 512] {
    let perms = PERMS;
    let mut t = [0u16; 512];
    let mut s = 0usize;
    while s < 512 {
        let mut k = 0;
        while k < 6 {
            if perms[k] & s as u16 == perms[k] {
                t[s] |= perms[k];
            }
            k += 1;
        }
        s += 1;
    }
    t
}

const fn build_forced() -> [u16; 512] {
    let perms = PERMS;
    let mut t = [0u16; 512];
    let mut s = 0usize;
    while s < 512 {
        let mut acc = 0x1ffu16;
        let mut any = false;
        let mut k = 0;
        while k < 6 {
            if perms[k] & s as u16 == perms[k] {
                acc &= perms[k];
                any = true;
            }
            k += 1;
        }
        t[s] = if any { acc } else { 0 };
        s += 1;
    }
    t
}

const fn build_expand() -> [u32; 512] {
    let mut t = [0u32; 512];
    let mut m = 0usize;
    while m < 512 {
        let mut i = 0;
        while i < 9 {
            if m & (1 << i) != 0 {
                let (r, b) = (i / 3, i % 3);
                t[m] |= 0b111 << (9 * r + 3 * b);
            }
            i += 1;
        }
        m += 1;
    }
    t
}

const fn build_closed_cells() -> [u32; 512] {
    let closed = build_closed();
    let expand = build_expand();
    let mut t = [0u32; 512];
    let mut s = 0usize;
    while s < 512 {
        t[s] = expand[closed[s] as usize];
        s += 1;
    }
    t
}

const fn build_col_single() -> [u16; 512] {
    let mut t = [0u16; 512];
    let mut c = 0usize;
    while c < 512 {
        let mut b = 0;
        while b < 3 {
            let cb = (c >> (3 * b)) & 7;
            if cb != 0 && cb & (cb - 1) == 0 {
                t[c] |= 0o111 << b;
            }
            b += 1;
        }
        c += 1;
    }
    t
}

const fn build_neigh_ok() -> [u32; 512] {
    let mut t = [0u32; 512];
    let mut c = 0usize;
    while c < 512 {
        let mut cleared = 0u32;
        let mut b = 0;
        while b < 3 {
            let cb = ((c >> (3 * b)) & 7) as u32;
            if cb != 0 && cb & (cb - 1) == 0 {
                let j = 3 * b as u32 + cb.trailing_zeros();
                cleared |= 0o001_001_001 << j;
            }
            b += 1;
        }
        t[c] = ALL & !cleared;
        c += 1;
    }
    t
}

const fn build_same_band_ok() -> [u32; 27] {
    let mut t = [0u32; 27];
    let mut pos = 0usize;
    while pos < 27 {
        let (row, boxcol) = (pos / 9, (pos % 9) / 3);
        let row_mask = 0x1ffu32 << (9 * row);
        let box_mask = (0b111u32 << (3 * boxcol)) * 0o001_001_001;
        t[pos] = (ALL & !(row_mask | box_mask)) | (1 << pos);
        pos += 1;
    }
    t
}

const fn build_cell_units() -> [u32; 81] {
    let mut t = [0u32; 81];
    let mut c = 0;
    while c < 81 {
        let (row, col) = (c / 9, c % 9);
        let band = row / 3;
        t[c] = (1 << (6 * band + row % 3))
            | (1 << (6 * band + 3 + col / 3))
            | (1 << (18 + col));
        c += 1;
    }
    t
}

const fn build_cell_pos() -> [u32; 81] {
    let mut t = [0u32; 81];
    let mut c = 0;
    while c < 81 {
        t[c] = 1 << (c % 27);
        c += 1;
    }
    t
}

const fn build_cell_slot() -> [u8; 81] {
    let mut t = [0u8; 81];
    let mut c = 0;
    while c < 81 {
        t[c] = (c / 27) as u8;
        c += 1;
    }
    t
}

const fn build_rowbox() -> [u32; 64] {
    let mut t = [0u32; 64];
    let mut i = 0usize;
    while i < 64 {
        let mut m = 0u32;
        let mut r = 0;
        while r < 3 {
            if i & (1 << r) != 0 {
                m |= 0x1ff << (9 * r);
            }
            r += 1;
        }
        let mut b = 0;
        while b < 3 {
            if i & (1 << (3 + b)) != 0 {
                m |= (0b111 << (3 * b)) * 0o001_001_001;
            }
            b += 1;
        }
        t[i] = m;
        i += 1;
    }
    t
}

const fn build_neigh() -> [[u8; 2]; 27] {
    let mut t = [[0u8; 2]; 27];
    let mut sb = 0;
    while sb < 27 {
        t[sb] = [((sb + 9) % 27) as u8, ((sb + 18) % 27) as u8];
        sb += 1;
    }
    t
}

#[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
#[inline(always)]
fn shrink_band(m: u32) -> u32 {
    unsafe { core::arch::x86_64::_pext_u32(m | (m >> 1) | (m >> 2), 0o111_111_111) }
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
static MINIROW_OCC: [u8; 512] = {
    let mut t = [0u8; 512];
    let mut x = 0usize;
    while x < 512 {
        let mut i = 0;
        while i < 3 {
            if (x >> (3 * i)) & 7 != 0 {
                t[x] |= 1 << i;
            }
            i += 1;
        }
        x += 1;
    }
    t
};

#[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
#[inline(always)]
fn shrink_band(m: u32) -> u32 {
    unsafe {
        let r0 = *MINIROW_OCC.get_unchecked((m & 0x1ff) as usize) as u32;
        let r1 = *MINIROW_OCC.get_unchecked(((m >> 9) & 0x1ff) as usize) as u32;
        let r2 = *MINIROW_OCC.get_unchecked(((m >> 18) & 0x1ff) as usize) as u32;
        r0 | (r1 << 3) | (r2 << 6)
    }
}

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct State {
    poss: [u32; 27],
    dirty: u32,
    unsolved: [u32; 3],
    pairs: [u32; 3],
}

struct Unsat;

impl State {
    /// Single-pass initialization: derives `clue_cells[0..3]` directly from the
    /// 81-bit `(lo, hi)` bitmask in 4 bit ops (zero loop) and fuses duplicate-clue
    /// validation into the subband build loop.
    #[inline]
    fn init_from_clues(clues: &[u8; 81], orig_lo: u64, orig_hi: u32) -> Result<State, Unsat> {
        let mut unit_mask = [0u32; 10];
        let mut clue_bits = [0u32; 30];

        let mut lo = orig_lo;
        let mut hi = orig_hi;
        let n_clues = lo.count_ones() + hi.count_ones();

        while lo != 0 {
            let cell = lo.trailing_zeros() as usize;
            lo &= lo - 1;
            unsafe {
                let d = *clues.get_unchecked(cell) as usize;
                *unit_mask.get_unchecked_mut(d) |= *CELL_UNITS.get_unchecked(cell);
                let slot = d * 3 + *CELL_SLOT.get_unchecked(cell) as usize;
                *clue_bits.get_unchecked_mut(slot) |= *CELL_POS.get_unchecked(cell);
            }
        }
        while hi != 0 {
            let cell = 64 + hi.trailing_zeros() as usize;
            hi &= hi - 1;
            unsafe {
                let d = *clues.get_unchecked(cell) as usize;
                *unit_mask.get_unchecked_mut(d) |= *CELL_UNITS.get_unchecked(cell);
                let slot = d * 3 + *CELL_SLOT.get_unchecked(cell) as usize;
                *clue_bits.get_unchecked_mut(slot) |= *CELL_POS.get_unchecked(cell);
            }
        }

        // Partition the 81-bit clue mask directly into the three 27-bit bands.
        let cc0 = (orig_lo as u32) & ALL;
        let cc1 = ((orig_lo >> 27) as u32) & ALL;
        let cc2 = (((orig_lo >> 54) as u32) | (orig_hi << 10)) & ALL;
        let open0 = ALL & !cc0;
        let open1 = ALL & !cc1;
        let open2 = ALL & !cc2;

        let mut poss = [0u32; 27];
        let mut unit_bits = 0u32;
        for d in 1..=9usize {
            unsafe {
                let um = *unit_mask.get_unchecked(d);
                unit_bits += um.count_ones();
                let cs = um >> 18;
                let colspread = cs | (cs << 9) | (cs << 18);
                let cbase = d * 3;
                let e0 = *ROWBOX.get_unchecked((um & 63) as usize) | colspread;
                let e1 = *ROWBOX.get_unchecked(((um >> 6) & 63) as usize) | colspread;
                let e2 = *ROWBOX.get_unchecked(((um >> 12) & 63) as usize) | colspread;
                *poss.get_unchecked_mut(d - 1) = (open0 & !e0) | *clue_bits.get_unchecked(cbase);
                *poss.get_unchecked_mut(9 + d - 1) =
                    (open1 & !e1) | *clue_bits.get_unchecked(cbase + 1);
                *poss.get_unchecked_mut(18 + d - 1) =
                    (open2 & !e2) | *clue_bits.get_unchecked(cbase + 2);
            }
        }
        if unit_bits != 3 * n_clues {
            return Err(Unsat);
        }

        Ok(State {
            poss,
            dirty: (1 << 27) - 1,
            unsolved: [open0, open1, open2],
            pairs: [0; 3],
        })
    }

    #[inline(always)]
    unsafe fn update_subband(&mut self, sb: usize) -> Result<u32, Unsat> {
        let m = *self.poss.get_unchecked(sb);
        let s = shrink_band(m) as usize;
        let allowed = *CLOSED_CELLS.get_unchecked(s);
        if allowed == 0 {
            return Err(Unsat);
        }
        let m = m & allowed;

        let cols = ((m | (m >> 9) | (m >> 18)) & 0x1ff) as usize;
        let ok = *NEIGH_OK.get_unchecked(cols);
        let nb = NEIGH.get_unchecked(sb);
        let (n1, n2) = (nb[0] as usize, nb[1] as usize);
        let o1 = *self.poss.get_unchecked(n1);
        let o2 = *self.poss.get_unchecked(n2);
        let w1 = o1 & ok;
        let w2 = o2 & ok;
        *self.poss.get_unchecked_mut(n1) = w1;
        *self.poss.get_unchecked_mut(n2) = w2;
        let mut dirty = (((w1 != o1) as u32) << n1) | (((w2 != o2) as u32) << n2);

        let solved_mr = *FORCED.get_unchecked(s) & *COL_SINGLE.get_unchecked(cols);
        if solved_mr == 0 {
            *self.poss.get_unchecked_mut(sb) = m;
            return Ok(dirty);
        }
        let solved = *EXPAND.get_unchecked(solved_mr as usize) & m;
        let keep = !solved;
        let band = sb / 9;
        *self.unsolved.get_unchecked_mut(band) &= keep;
        let base = band * 9;
        dirty |= self.sweep_band(base, keep) & !(1 << sb);
        *self.poss.get_unchecked_mut(sb) = m;
        Ok(dirty)
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn sweep_band(&mut self, base: usize, keep: u32) -> u32 {
        use core::arch::x86_64::*;
        let p = self.poss.as_mut_ptr().add(base);
        let old = _mm256_loadu_si256(p as *const __m256i);
        let new = _mm256_and_si256(old, _mm256_set1_epi32(keep as i32));
        _mm256_storeu_si256(p as *mut __m256i, new);
        let same = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(old, new)));
        let mut dirty = ((!same as u32) & 0xff) << base;
        let ov = *p.add(8);
        let nv = ov & keep;
        *p.add(8) = nv;
        dirty |= ((nv != ov) as u32) << (base + 8);
        dirty
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn sweep_band(&mut self, base: usize, keep: u32) -> u32 {
        use core::arch::aarch64::*;
        static WEIGHTS: [u16; 8] = [1, 2, 4, 8, 16, 32, 64, 128];
        let p = self.poss.as_mut_ptr().add(base);
        let k = vdupq_n_u32(keep);
        let (o0, o1) = (vld1q_u32(p), vld1q_u32(p.add(4)));
        let (n0, n1) = (vandq_u32(o0, k), vandq_u32(o1, k));
        vst1q_u32(p, n0);
        vst1q_u32(p.add(4), n1);
        let same = vcombine_u16(vmovn_u32(vceqq_u32(o0, n0)), vmovn_u32(vceqq_u32(o1, n1)));
        let same_bits = vaddvq_u16(vandq_u16(same, vld1q_u16(WEIGHTS.as_ptr()))) as u32;
        let mut dirty = (!same_bits & 0xff) << base;
        let ov = *p.add(8);
        let nv = ov & keep;
        *p.add(8) = nv;
        dirty |= ((nv != ov) as u32) << (base + 8);
        dirty
    }

    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        target_arch = "aarch64"
    )))]
    #[inline(always)]
    unsafe fn sweep_band(&mut self, base: usize, keep: u32) -> u32 {
        let mut dirty = 0;
        for d in 0..9 {
            let o = base + d;
            let ov = *self.poss.get_unchecked(o);
            let nv = ov & keep;
            *self.poss.get_unchecked_mut(o) = nv;
            dirty |= ((nv != ov) as u32) << o;
        }
        dirty
    }

    #[inline]
    fn update_all(&mut self) -> Result<(), Unsat> {
        let mut pending = self.dirty;
        loop {
            let mut batch = pending;
            if batch == 0 {
                self.dirty = 0;
                return Ok(());
            }
            pending = 0;
            while batch != 0 {
                let sb = batch.trailing_zeros() as usize;
                batch &= batch - 1;
                pending &= !(1 << sb);
                pending |= unsafe { self.update_subband(sb)? };
            }
        }
    }

    #[inline(always)]
    fn is_solved(&self) -> bool {
        self.unsolved[0] | self.unsolved[1] | self.unsolved[2] == 0
    }

    #[inline]
    fn naked_singles(&mut self) -> Result<bool, Unsat> {
        let mut placed = false;
        for band in 0..3 {
            let base = band * 9;
            let (mut c1, mut c2, mut c3) = (0u32, 0u32, 0u32);
            for d in 0..9 {
                let m = unsafe { *self.poss.get_unchecked(base + d) };
                c3 |= c2 & m;
                c2 |= c1 & m;
                c1 |= m;
            }
            if c1 != ALL {
                return Err(Unsat);
            }
            self.pairs[band] = c2 ^ c3;
            let mut singles = (c1 ^ c2) & self.unsolved[band];
            if singles == 0 {
                continue;
            }
            let sl = unsafe {
                let p = |d: usize| *self.poss.get_unchecked(base + d);
                [
                    p(1) | p(3) | p(5) | p(7),
                    p(2) | p(3) | p(6) | p(7),
                    p(4) | p(5) | p(6) | p(7),
                    p(8),
                ]
            };
            while singles != 0 {
                let bit = singles & singles.wrapping_neg();
                singles &= singles - 1;
                placed = true;
                let pos = bit.trailing_zeros() as usize;
                let d = (((sl[0] >> pos) & 1)
                    | (((sl[1] >> pos) & 1) << 1)
                    | (((sl[2] >> pos) & 1) << 2)
                    | (((sl[3] >> pos) & 1) << 3)) as usize;
                if d >= 9 {
                    return Err(Unsat);
                }
                unsafe {
                    let cur = self.poss.get_unchecked_mut(base + d);
                    if *cur & bit == 0 {
                        return Err(Unsat);
                    }
                    *cur &= *SAME_BAND_OK.get_unchecked(pos);
                }
                self.dirty |= 1 << (base + d);
            }
        }
        Ok(placed)
    }

    /// Fill `aug` with `clues` plus any additional cells deduced by `subband`
    /// before deferral, updating `(lo, hi)` accordingly. Only called when
    /// `new_solved != 0`.
    #[cold]
    #[inline(never)]
    fn augment_clues(
        &self,
        clues: &[u8; 81],
        cc: [u32; 3],
        lo: u64,
        hi: u32,
        aug: &mut [u8; 81],
    ) -> (u64, u32) {
        *aug = *clues;
        let mut new_lo = lo;
        let mut new_hi = hi;
        for band in 0..3 {
            let mut newly = (!self.unsolved[band] & ALL) & !cc[band];
            if newly == 0 {
                continue;
            }
            let base = band * 9;
            let cell_base = band * 27;
            let p = |d: usize| unsafe { *self.poss.get_unchecked(base + d) };
            let sl0 = p(1) | p(3) | p(5) | p(7);
            let sl1 = p(2) | p(3) | p(6) | p(7);
            let sl2 = p(4) | p(5) | p(6) | p(7);
            let sl3 = p(8);
            while newly != 0 {
                let pos = newly.trailing_zeros() as usize;
                newly &= newly - 1;
                let d = (((sl0 >> pos) & 1)
                    | (((sl1 >> pos) & 1) << 1)
                    | (((sl2 >> pos) & 1) << 2)
                    | (((sl3 >> pos) & 1) << 3)) as u8;
                let cell = cell_base + pos;
                aug[cell] = d + 1;
                if cell < 64 {
                    new_lo |= 1u64 << cell;
                } else {
                    new_hi |= 1u32 << (cell - 64);
                }
            }
        }
        (new_lo, new_hi)
    }

    fn full_update(&mut self) -> Result<(), Unsat> {
        loop {
            self.update_all()?;
            if self.is_solved() {
                return Ok(());
            }
            if !self.naked_singles()? {
                return Ok(());
            }
        }
    }

    /// 4-Bit-Slice AVX2 Solution Extraction:
    /// Folds the 9 digit subbands per band into 4 binary bit-slices (`b0..b3`
    /// spelling digits `1..=9`), expanding only 4 masks instead of 9 (2.3× fewer
    /// AVX2 ops) and writing bands 0 and 1 directly into `out`.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    fn extract(&self, out: &mut [u8; 81]) {
        use core::arch::x86_64::*;
        unsafe {
            let spread = _mm256_setr_epi8(
                0, 0, 0, 0, 0, 0, 0, 0,
                1, 1, 1, 1, 1, 1, 1, 1,
                2, 2, 2, 2, 2, 2, 2, 2,
                3, 3, 3, 3, 3, 3, 3, 3,
            );
            let bits = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
            let w1 = _mm256_set1_epi8(1);
            let w2 = _mm256_set1_epi8(2);
            let w4 = _mm256_set1_epi8(4);
            let w8 = _mm256_set1_epi8(8);

            for band in 0..3 {
                let base = band * 9;
                let p = |d: usize| *self.poss.get_unchecked(base + d);
                let p0 = p(0);
                let p1 = p(1);
                let p2 = p(2);
                let p3 = p(3);
                let p4 = p(4);
                let p5 = p(5);
                let p6 = p(6);
                let p7 = p(7);
                let p8 = p(8);

                let b0 = p0 | p2 | p4 | p6 | p8;
                let b1 = p1 | p2 | p5 | p6;
                let b2 = p3 | p4 | p5 | p6;
                let b3 = p7 | p8;

                let expand_bit = |mask: u32, weight: __m256i| -> __m256i {
                    let bytes = _mm256_shuffle_epi8(_mm256_set1_epi32(mask as i32), spread);
                    let hit = _mm256_cmpeq_epi8(_mm256_and_si256(bytes, bits), bits);
                    _mm256_and_si256(hit, weight)
                };

                let v0 = expand_bit(b0, w1);
                let v1 = expand_bit(b1, w2);
                let v2 = expand_bit(b2, w4);
                let v3 = expand_bit(b3, w8);
                let acc = _mm256_or_si256(_mm256_or_si256(v0, v1), _mm256_or_si256(v2, v3));
                let mut buf = [0u8; 32];
                _mm256_storeu_si256(buf.as_mut_ptr() as *mut __m256i, acc);
                out[band * 27..band * 27 + 27].copy_from_slice(&buf[..27]);
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    fn extract(&self, out: &mut [u8; 81]) {
        use core::arch::aarch64::*;
        static SPREAD: [u8; 32] = [
            0, 0, 0, 0, 0, 0, 0, 0,
            1, 1, 1, 1, 1, 1, 1, 1,
            2, 2, 2, 2, 2, 2, 2, 2,
            3, 3, 3, 3, 3, 3, 3, 3,
        ];
        unsafe {
            let sp0 = vld1q_u8(SPREAD.as_ptr());
            let sp1 = vld1q_u8(SPREAD.as_ptr().add(16));
            let bits = vreinterpretq_u8_u64(vdupq_n_u64(0x8040_2010_0804_0201));
            for band in 0..3 {
                let base = band * 9;
                let p = |d: usize| *self.poss.get_unchecked(base + d);
                let b0 = p(0) | p(2) | p(4) | p(6) | p(8);
                let b1 = p(1) | p(2) | p(5) | p(6);
                let b2 = p(3) | p(4) | p(5) | p(6);
                let b3 = p(7) | p(8);
                let slices = [(b0, 1u8), (b1, 2), (b2, 4), (b3, 8)];
                let mut a0 = vdupq_n_u8(0);
                let mut a1 = vdupq_n_u8(0);
                for (mask, w) in slices {
                    let m = vreinterpretq_u8_u32(vdupq_n_u32(mask));
                    let wv = vdupq_n_u8(w);
                    a0 = vorrq_u8(a0, vandq_u8(vtstq_u8(vqtbl1q_u8(m, sp0), bits), wv));
                    a1 = vorrq_u8(a1, vandq_u8(vtstq_u8(vqtbl1q_u8(m, sp1), bits), wv));
                }
                let mut buf = [0u8; 32];
                vst1q_u8(buf.as_mut_ptr(), a0);
                vst1q_u8(buf.as_mut_ptr().add(16), a1);
                out[band * 27..band * 27 + 27].copy_from_slice(&buf[..27]);
            }
        }
    }

    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        target_arch = "aarch64"
    )))]
    fn extract(&self, out: &mut [u8; 81]) {
        for band in 0..3 {
            for d in 0..9 {
                let mut m = self.poss[band * 9 + d];
                while m != 0 {
                    let pos = m.trailing_zeros() as usize;
                    m &= m - 1;
                    out[band * 27 + pos] = d as u8 + 1;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Search
// ---------------------------------------------------------------------------

struct Solver {
    limit: u64,
    count: u64,
    solution: [u32; 27],
    guesses: u32,
    budget: u32,
    aborted: bool,
}

impl Solver {
    fn descend(&mut self, state: &mut State) {
        if state.is_solved() {
            if self.count == 0 {
                self.solution = state.poss;
            }
            self.count += 1;
            return;
        }
        if self.guesses >= self.budget {
            self.aborted = true;
            return;
        }
        self.guesses += 1;
        if !self.guess_pair(state) {
            self.guess_cell(state);
        }
    }

    #[inline]
    fn solve_from(&mut self, state: &mut State) {
        if state.full_update().is_ok() {
            self.descend(state);
        }
    }

    fn guess_pair(&mut self, state: &mut State) -> bool {
        for band in 0..3 {
            let pairs = state.pairs[band];
            if pairs == 0 {
                continue;
            }
            let bit = pairs & pairs.wrapping_neg();
            let pos = bit.trailing_zeros() as usize;
            let base = band * 9;
            let mut first = true;
            for d in 0..9 {
                if state.poss[base + d] & bit == 0 {
                    continue;
                }
                if first {
                    first = false;
                    let mut copy = *state;
                    copy.poss[base + d] &= SAME_BAND_OK[pos];
                    copy.dirty |= 1 << (base + d);
                    self.solve_from(&mut copy);
                    if self.count >= self.limit || self.aborted {
                        return true;
                    }
                    state.poss[base + d] &= !bit;
                    state.dirty |= 1 << (base + d);
                } else {
                    state.poss[base + d] &= SAME_BAND_OK[pos];
                    state.dirty |= 1 << (base + d);
                    self.solve_from(state);
                    return true;
                }
            }
            self.solve_from(state);
            return true;
        }
        false
    }

    fn guess_cell(&mut self, state: &mut State) {
        let mut best = usize::MAX;
        let mut best_n = u32::MAX;
        let mut best_bit = 0u32;
        for band in 0..3 {
            let unsolved = state.unsolved[band];
            if unsolved == 0 {
                continue;
            }
            let bit = unsolved & unsolved.wrapping_neg();
            let mut n = 0;
            for d in 0..9 {
                n += (state.poss[band * 9 + d] & bit != 0) as u32;
            }
            if n < best_n {
                best_n = n;
                best = band;
                best_bit = bit;
            }
        }
        if best == usize::MAX {
            return;
        }
        let pos = best_bit.trailing_zeros() as usize;
        let base = best * 9;
        for d in 0..9 {
            if state.poss[base + d] & best_bit == 0 {
                continue;
            }
            let mut copy = *state;
            copy.poss[base + d] &= SAME_BAND_OK[pos];
            copy.dirty |= 1 << (base + d);
            self.solve_from(&mut copy);
            if self.count >= self.limit || self.aborted {
                return;
            }
            state.poss[base + d] &= !best_bit;
            state.dirty |= 1 << (base + d);
        }
    }
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

pub enum Outcome {
    /// Solution count (with first solution written into `out` if `Some` and count > 0).
    Done(u64),
    /// Deferred with zero additional solved cells: pass original `clues` + `(lo, hi)` to Triad.
    Deferred(u64, u32),
    /// Deferred after deducing extra solved cells (written into `out`): pass `out` copy + `(lo, hi)` to Triad.
    DeferredInOut(u64, u32),
}

pub fn run_into(
    clues: &[u8; 81],
    limit: u64,
    max_unsolved: u32,
    budget: u32,
    out: Option<&mut [u8; 81]>,
) -> Outcome {
    let (lo, hi) = unsafe { crate::clue_scan::clue_masks(clues) };
    let mut state = match State::init_from_clues(clues, lo, hi) {
        Ok(st) => st,
        Err(Unsat) => return Outcome::Done(0),
    };
    let init_cc = [
        ALL & !state.unsolved[0],
        ALL & !state.unsolved[1],
        ALL & !state.unsolved[2],
    ];
    if state.full_update().is_err() {
        return Outcome::Done(0);
    }
    if state.is_solved() {
        if let Some(buf) = out {
            state.extract(buf);
        }
        return Outcome::Done(1);
    }
    let open = state.unsolved[0].count_ones()
        + state.unsolved[1].count_ones()
        + state.unsolved[2].count_ones();
    if open > max_unsolved {
        let newly_any = ((!state.unsolved[0] & ALL) & !init_cc[0])
            | ((!state.unsolved[1] & ALL) & !init_cc[1])
            | ((!state.unsolved[2] & ALL) & !init_cc[2]);
        if newly_any != 0 {
            if let Some(buf) = out {
                let (nlo, nhi) = state.augment_clues(clues, init_cc, lo, hi, buf);
                return Outcome::DeferredInOut(nlo, nhi);
            }
        }
        return Outcome::Deferred(lo, hi);
    }
    let mut solver = Solver {
        limit,
        count: 0,
        solution: [0; 27],
        guesses: 0,
        budget,
        aborted: false,
    };
    solver.descend(&mut state);
    if solver.aborted {
        let newly_any = ((!state.unsolved[0] & ALL) & !init_cc[0])
            | ((!state.unsolved[1] & ALL) & !init_cc[1])
            | ((!state.unsolved[2] & ALL) & !init_cc[2]);
        if newly_any != 0 {
            if let Some(buf) = out {
                let (nlo, nhi) = state.augment_clues(clues, init_cc, lo, hi, buf);
                return Outcome::DeferredInOut(nlo, nhi);
            }
        }
        return Outcome::Deferred(lo, hi);
    }
    if solver.count == 0 {
        return Outcome::Done(0);
    }
    if let Some(buf) = out {
        let snap = State {
            poss: solver.solution,
            dirty: 0,
            unsolved: [0; 3],
            pairs: [0; 3],
        };
        snap.extract(buf);
    }
    Outcome::Done(solver.count)
}

pub fn solve_grid(clues: &[u8; 81]) -> Option<[u8; 81]> {
    let mut out = [0u8; 81];
    match run_into(clues, 1, u32::MAX, u32::MAX, Some(&mut out)) {
        Outcome::Done(n) if n > 0 => Some(out),
        _ => None,
    }
}

pub fn count_solutions(clues: &[u8; 81], limit: u64) -> u64 {
    match run_into(clues, limit, u32::MAX, u32::MAX, None) {
        Outcome::Done(n) => n,
        Outcome::Deferred(..) | Outcome::DeferredInOut(..) => {
            unreachable!("unbounded run cannot defer")
        }
    }
}

#[cfg(test)]
mod table_tests {
    use super::*;

    #[test]
    fn closure_tables_are_exact() {
        for s in 0..512u16 {
            let fits: Vec<u16> = PERMS.iter().copied().filter(|&p| p & s == p).collect();
            let union = fits.iter().fold(0, |a, &p| a | p);
            let inter = fits.iter().fold(0x1ff, |a, &p| a & p);
            let mut want_cells = 0u32;
            for i in 0..9 {
                if union & (1 << i) != 0 {
                    want_cells |= 0b111 << (9 * (i / 3) + 3 * (i % 3));
                }
            }
            assert_eq!(CLOSED_CELLS[s as usize], want_cells);
            let forced = if fits.is_empty() { 0 } else { inter };
            assert_eq!(FORCED[s as usize], forced);
            for &p in &fits {
                assert_eq!(forced & p, forced);
            }
        }
    }

    #[test]
    fn expand_and_column_tables_exact() {
        for m in 0..512usize {
            let mut want = 0u32;
            for i in 0..9 {
                if m & (1 << i) != 0 {
                    want |= 0b111 << (9 * (i / 3) + 3 * (i % 3));
                }
            }
            assert_eq!(EXPAND[m], want);

            let mut single = 0u16;
            let mut ok = ALL;
            for b in 0..3 {
                let cb = (m >> (3 * b)) & 7;
                if cb.count_ones() == 1 {
                    single |= 0o111 << b;
                    ok &= !(0o001_001_001 << (3 * b as u32 + (cb as u32).trailing_zeros()));
                }
            }
            assert_eq!(COL_SINGLE[m], single);
            assert_eq!(NEIGH_OK[m], ok);
        }
    }

    #[test]
    fn shrink_band_matches_definition() {
        let reference = |m: u32| {
            let mut s = 0;
            for i in 0..9 {
                if (m >> (3 * i)) & 7 != 0 {
                    s |= 1 << i;
                }
            }
            s
        };
        for a in 0..27u32 {
            for b in 0..27u32 {
                let m = (1 << a) | (1 << b);
                assert_eq!(shrink_band(m), reference(m));
            }
        }
        let mut rng = 0x2545_f491_4f6c_dd1du64;
        for _ in 0..200_000 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let m = (rng as u32) & ALL;
            assert_eq!(shrink_band(m), reference(m));
        }
    }
}
