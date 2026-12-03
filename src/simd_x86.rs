//! AVX2 backend for the Box-Major Triad SIMD vocabulary (`C8` = `__m128i`,
//! `C16` = `__m256i`).

use core::arch::x86_64::*;

use super::{S0, S1, S2, S3, S4, S5, S6, S7, XX};

#[repr(C, align(16))]
#[derive(Copy, Clone)]
pub(crate) struct C8(pub(crate) __m128i);

#[repr(C, align(32))]
#[derive(Copy, Clone)]
pub(crate) struct C16(pub(crate) __m256i);

#[inline(always)]
pub(crate) unsafe fn c8(a: &[u16; 8]) -> C8 {
    C8(_mm_loadu_si128(a.as_ptr() as *const __m128i))
}

#[inline(always)]
pub(crate) unsafe fn c16(a: &[u16; 16]) -> C16 {
    C16(_mm256_loadu_si256(a.as_ptr() as *const __m256i))
}

#[inline(always)]
pub(crate) unsafe fn c16_bytes(a: &[u8; 32]) -> C16 {
    C16(_mm256_loadu_si256(a.as_ptr() as *const __m256i))
}

impl C8 {
    #[inline(always)]
    pub(crate) unsafe fn all(v: u16) -> C8 {
        C8(_mm_set1_epi16(v as i16))
    }
    #[inline(always)]
    pub(crate) unsafe fn zero() -> C8 {
        C8(_mm_setzero_si128())
    }
    #[inline(always)]
    pub(crate) unsafe fn and(self, o: C8) -> C8 {
        C8(_mm_and_si128(self.0, o.0))
    }
    #[inline(always)]
    pub(crate) unsafe fn or(self, o: C8) -> C8 {
        C8(_mm_or_si128(self.0, o.0))
    }
    #[inline(always)]
    pub(crate) unsafe fn xor(self, o: C8) -> C8 {
        C8(_mm_xor_si128(self.0, o.0))
    }
    /// `self & !o`
    #[inline(always)]
    pub(crate) unsafe fn and_not(self, o: C8) -> C8 {
        C8(_mm_andnot_si128(o.0, self.0))
    }
    #[inline(always)]
    pub(crate) unsafe fn shuffle(self, ctrl: C8) -> C8 {
        C8(_mm_shuffle_epi8(self.0, ctrl.0))
    }
    /// Swap the two 64-bit halves (`[0..3, 4..7] -> [4..7, 0..3]`).
    #[inline(always)]
    pub(crate) unsafe fn swap_halves(self) -> C8 {
        C8(_mm_shuffle_epi32::<0x4E>(self.0))
    }
    #[inline(always)]
    pub(crate) unsafe fn intersects(self, o: C8) -> bool {
        _mm_testz_si128(self.0, o.0) == 0
    }
    /// Clear the lowest set bit across the 128-bit vector (5 XMM ops, branchless).
    #[inline(always)]
    pub(crate) unsafe fn clear_low_bit(self) -> C8 {
        let zero = _mm_setzero_si128();
        let nz = _mm_cmpgt_epi64(self.0, zero);
        let mask = _mm_andnot_si128(_mm_slli_si128::<8>(nz), nz);
        C8(_mm_and_si128(self.0, _mm_add_epi64(self.0, mask)))
    }
    /// `(min_val, lane_idx)` after wrapping subtraction of `floor`, via `phminposuw`.
    #[inline(always)]
    pub(crate) unsafe fn minpos_after_sub(self, floor: u16) -> u32 {
        let adj = _mm_sub_epi16(self.0, _mm_set1_epi16(floor as i16));
        _mm_cvtsi128_si32(_mm_minpos_epu16(adj)) as u32
    }
    /// Extract the two 64-bit halves into GPRs (`(lo, hi)`).
    #[inline(always)]
    pub(crate) unsafe fn to_u64_pair(self) -> (u64, u64) {
        (
            _mm_cvtsi128_si64(self.0) as u64,
            _mm_extract_epi64::<1>(self.0) as u64,
        )
    }
}

#[inline(always)]
pub(crate) unsafe fn band_config_counts(bands: [C8; 6]) -> C8 {
    let total = |v: C8| {
        let (lo, hi) = v.to_u64_pair();
        (lo.count_ones() + hi.count_ones()) as u16
    };
    c8(&[
        total(bands[0]),
        total(bands[1]),
        total(bands[2]),
        total(bands[3]),
        total(bands[4]),
        total(bands[5]),
        0xFFFF,
        0xFFFF,
    ])
}

impl C16 {
    #[inline(always)]
    pub(crate) unsafe fn all(v: u16) -> C16 {
        C16(_mm256_set1_epi16(v as i16))
    }
    #[inline(always)]
    pub(crate) unsafe fn splat_u64(v: u64) -> C16 {
        C16(_mm256_set1_epi64x(v as i64))
    }
    #[cfg(test)]
    #[inline(always)]
    pub(crate) unsafe fn from_parts(lo: C8, hi: C8) -> C16 {
        C16(_mm256_set_m128i(hi.0, lo.0))
    }
    #[inline(always)]
    pub(crate) unsafe fn dup(v: C8) -> C16 {
        C16(_mm256_broadcastsi128_si256(v.0))
    }
    #[inline(always)]
    pub(crate) unsafe fn get_lo(self) -> C8 {
        C8(_mm256_castsi256_si128(self.0))
    }
    #[inline(always)]
    pub(crate) unsafe fn get_hi(self) -> C8 {
        C8(_mm256_extracti128_si256::<1>(self.0))
    }
    #[inline(always)]
    pub(crate) unsafe fn and(self, o: C16) -> C16 {
        C16(_mm256_and_si256(self.0, o.0))
    }
    #[inline(always)]
    pub(crate) unsafe fn or(self, o: C16) -> C16 {
        C16(_mm256_or_si256(self.0, o.0))
    }
    #[inline(always)]
    pub(crate) unsafe fn xor(self, o: C16) -> C16 {
        C16(_mm256_xor_si256(self.0, o.0))
    }
    /// `self & !o`
    #[inline(always)]
    pub(crate) unsafe fn and_not(self, o: C16) -> C16 {
        C16(_mm256_andnot_si256(o.0, self.0))
    }
    #[inline(always)]
    pub(crate) unsafe fn shuffle(self, ctrl: C16) -> C16 {
        C16(_mm256_shuffle_epi8(self.0, ctrl.0))
    }
    #[inline(always)]
    pub(crate) unsafe fn subset_of(self, o: C16) -> bool {
        _mm256_testc_si256(o.0, self.0) != 0
    }
    #[inline(always)]
    pub(crate) unsafe fn which_equal(self, o: C16) -> C16 {
        C16(_mm256_cmpeq_epi16(self.0, o.0))
    }
    #[inline(always)]
    pub(crate) unsafe fn which_nonzero(self) -> C16 {
        C16(_mm256_cmpgt_epi16(self.0, _mm256_setzero_si256()))
    }
    #[inline(always)]
    pub(crate) unsafe fn any_less_than(self, o: C16) -> bool {
        let lt = _mm256_cmpgt_epi16(o.0, self.0);
        _mm256_movemask_epi8(lt) != 0
    }
    /// Exact 9-bit per-lane popcount (`0..=9`) in 4 cycles latency (no `vpmaddubsw`).
    #[inline(always)]
    pub(crate) unsafe fn popcounts9(self) -> C16 {
        let lut = _mm256_setr_epi8(
            0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
            0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        );
        let mask4 = _mm256_set1_epi16(0x000F);
        let c0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(self.0, mask4));
        let c1 = _mm256_shuffle_epi8(lut, _mm256_srli_epi16::<4>(self.0));
        let hi = _mm256_srli_epi16::<8>(self.0);
        C16(_mm256_add_epi16(_mm256_add_epi16(c0, c1), hi))
    }
    #[inline(always)]
    pub(crate) unsafe fn shift_rows_up1(self) -> C16 {
        C16(_mm256_slli_epi64::<16>(self.0))
    }
    #[inline(always)]
    pub(crate) unsafe fn shift_rows_up2(self) -> C16 {
        C16(_mm256_slli_epi64::<32>(self.0))
    }
    /// Per lane, union of the other three elements in its matrix row.
    #[inline(always)]
    pub(crate) unsafe fn row_peers(self) -> C16 {
        static ROT1: [u16; 16] =
            [S1, S2, S3, S0, S5, S6, S7, S4, S1, S2, S3, S0, S5, S6, S7, S4];
        static ROT3: [u16; 16] =
            [S3, S0, S1, S2, S7, S4, S5, S6, S3, S0, S1, S2, S7, S4, S5, S6];
        let r1 = C16(_mm256_shuffle_epi8(self.0, c16(&ROT1).0));
        let r2 = C16(_mm256_shuffle_epi32::<0xB1>(self.0));
        let r3 = C16(_mm256_shuffle_epi8(self.0, c16(&ROT3).0));
        r1.or(r2).or(r3)
    }
    /// Per lane, union of the other three elements in its matrix column
    /// (three parallel cross-lane permutes into a 2-level OR tree: 5-cycle latency).
    #[inline(always)]
    pub(crate) unsafe fn col_peers(self) -> C16 {
        let c1 = C16(_mm256_permute4x64_epi64::<0x39>(self.0));
        let c2 = C16(_mm256_permute4x64_epi64::<0x4E>(self.0));
        let c3 = C16(_mm256_permute4x64_epi64::<0x93>(self.0));
        c1.or(c2).or(c3)
    }
    /// Fold all 4 matrix rows together per column: every row holds each column's union.
    #[inline(always)]
    pub(crate) unsafe fn column_unions(self) -> C16 {
        let half = self.or(self.swap_row_pairs());
        half.or(half.swap_rows_in_pair())
    }
    /// Given `cols = self.column_unions()`, spread each column across the 3×3 cell
    /// submatrix while leaving row 3 (vertical triads) holding the per-column union.
    #[inline(always)]
    pub(crate) unsafe fn box_unions_from_cols(self, cols: C16) -> C16 {
        let _ = self;
        static ROT1: [u16; 16] =
            [S1, S2, S0, S3, S5, S6, S4, S7, S1, S2, S0, S3, S4, S5, S6, S7];
        static ROT2: [u16; 16] =
            [S2, S0, S1, S3, S6, S4, S5, S7, S2, S0, S1, S3, S4, S5, S6, S7];
        cols.or(cols.shuffle(c16(&ROT1)))
            .or(cols.shuffle(c16(&ROT2)))
    }
    /// Gather triad lanes into band-message positions:
    /// low 128-bit half lanes 4..6 = matrix lanes 3, 7, 11 (horizontal triads);
    /// high 128-bit half lanes 4..6 = matrix lanes 12, 13, 14 (vertical triads).
    #[inline(always)]
    pub(crate) unsafe fn triad_message(self) -> C16 {
        static MSG_A: [u16; 16] = [
            XX, XX, XX, XX, S3, S7, XX, XX,
            S0, S1, S2, S3, S4, S5, S6, S7,
        ];
        static MSG_B: [u16; 16] = [
            XX, XX, XX, XX, XX, XX, S3, XX,
            XX, XX, XX, XX, XX, XX, XX, XX,
        ];
        self.shuffle(c16(&MSG_A))
            .or(self.swap_row_pairs().shuffle(c16(&MSG_B)))
    }
    /// Off-critical-path positive triad message: builds horizontal positive triads
    /// directly from `across_rows` and keeps vertical positive triads from `cols`
    /// via 1-cycle `vpblendd`, bypassing `ROT1/ROT2` and `which_nonzero` latency.
    #[inline(always)]
    pub(crate) unsafe fn pos_triad_message_from_row_col(across_rows: C16, cols: C16) -> C16 {
        static H_LO: [u16; 8] = [XX, XX, XX, XX, S3, S7, XX, XX];
        static H_HI: [u16; 8] = [XX, XX, XX, XX, XX, XX, S3, XX];
        let h_lo = across_rows.get_lo().shuffle(c8(&H_LO));
        let h_hi = across_rows.get_hi().shuffle(c8(&H_HI));
        let h_pos = h_lo.or(h_hi);
        C16(_mm256_blend_epi32::<0x0F>(
            cols.0,
            _mm256_castsi128_si256(h_pos.0),
        ))
    }
    #[inline(always)]
    unsafe fn swap_row_pairs(self) -> C16 {
        C16(_mm256_permute2x128_si256::<0x01>(self.0, self.0))
    }
    #[inline(always)]
    unsafe fn swap_rows_in_pair(self) -> C16 {
        C16(_mm256_shuffle_epi32::<0x4E>(self.0))
    }
    #[inline(always)]
    pub(crate) unsafe fn extract_rows_u64(self) -> [u64; 4] {
        let mut q = [0u64; 4];
        _mm256_storeu_si256(q.as_mut_ptr() as *mut __m256i, self.0);
        q
    }
}
