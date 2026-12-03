//! Branchless SIMD clue scanning for 81-byte grids (`0` = blank, `1..=9` = clue).
//!
//! Comparing full vectors against zero and iterating over set bits makes the
//! control flow depend only on the number of clues, avoiding per-cell branch
//! mispredictions on random clue layouts.

/// Return `(lo, hi)` bitmasks of non-zero cells in `clues`:
/// - `lo` holds cells `0..64`
/// - `hi` holds cells `64..81` in its low 17 bits
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
pub(crate) unsafe fn clue_masks(clues: &[u8; 81]) -> (u64, u32) {
    use core::arch::x86_64::*;
    let zero = _mm256_setzero_si256();
    let p = clues.as_ptr();
    let m0 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(
        _mm256_loadu_si256(p as *const __m256i),
        zero,
    )) as u32;
    let m1 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(
        _mm256_loadu_si256(p.add(32) as *const __m256i),
        zero,
    )) as u32;
    let m2 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(
        _mm256_loadu_si256(p.add(49) as *const __m256i),
        zero,
    )) as u32;
    (!(m0 as u64 | ((m1 as u64) << 32)), (!m2 >> 15) & 0x1ffff)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(crate) unsafe fn clue_masks(clues: &[u8; 81]) -> (u64, u32) {
    use core::arch::aarch64::*;
    static WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    let w = vld1q_u8(WEIGHTS.as_ptr());
    let p = clues.as_ptr();
    let chunk = |base: usize| -> u64 {
        let v = vld1q_u8(p.add(base));
        let bits = vandq_u8(vtstq_u8(v, v), w);
        (vaddv_u8(vget_low_u8(bits)) as u64) | ((vaddv_u8(vget_high_u8(bits)) as u64) << 8)
    };
    let lo = chunk(0) | (chunk(16) << 16) | (chunk(32) << 32) | (chunk(48) << 48);
    let hi = (chunk(64) as u32) | (((*clues.get_unchecked(80) != 0) as u32) << 16);
    (lo, hi)
}

#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "avx2"),
    target_arch = "aarch64"
)))]
#[inline(always)]
pub(crate) unsafe fn clue_masks(clues: &[u8; 81]) -> (u64, u32) {
    let mut lo = 0u64;
    let mut hi = 0u32;
    for cell in 0..64 {
        lo |= ((*clues.get_unchecked(cell) != 0) as u64) << cell;
    }
    for cell in 64..81 {
        hi |= ((*clues.get_unchecked(cell) != 0) as u32) << (cell - 64);
    }
    (lo, hi)
}

#[cfg(test)]
mod tests {
    #[test]
    fn clue_masks_matches_scalar_reference() {
        let mut rng = 0x243f_6a88_85a3_08d3u64;
        for _ in 0..2000 {
            let mut grid = [0u8; 81];
            let (mut want_lo, mut want_hi) = (0u64, 0u32);
            for (cell, slot) in grid.iter_mut().enumerate() {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                if rng & 3 == 0 {
                    *slot = ((rng >> 40) as u8 % 9) + 1;
                    if cell < 64 {
                        want_lo |= 1 << cell;
                    } else {
                        want_hi |= 1 << (cell - 64);
                    }
                }
            }
            assert_eq!(unsafe { super::clue_masks(&grid) }, (want_lo, want_hi));
        }
    }
}
