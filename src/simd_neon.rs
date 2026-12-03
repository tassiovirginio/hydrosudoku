//! ARM64 NEON backend for the Box-Major Triad SIMD vocabulary (`C8` = `uint16x8_t`,
//! `C16` = pair of `uint16x8_t`).

use core::arch::aarch64::*;

use super::{S0, S1, S2, S3, S4, S5, S6, S7, XX};

#[repr(C, align(16))]
#[derive(Copy, Clone)]
pub(crate) struct C8(pub(crate) uint16x8_t);

#[repr(C, align(32))]
#[derive(Copy, Clone)]
pub(crate) struct C16 {
    pub(crate) lo: C8,
    pub(crate) hi: C8,
}

#[inline(always)]
pub(crate) unsafe fn c8(a: &[u16; 8]) -> C8 {
    C8(vld1q_u16(a.as_ptr()))
}

#[inline(always)]
pub(crate) unsafe fn c16(a: &[u16; 16]) -> C16 {
    C16 {
        lo: C8(vld1q_u16(a.as_ptr())),
        hi: C8(vld1q_u16(a.as_ptr().add(8))),
    }
}

#[inline(always)]
pub(crate) unsafe fn c16_bytes(a: &[u8; 32]) -> C16 {
    C16 {
        lo: C8(vreinterpretq_u16_u8(vld1q_u8(a.as_ptr()))),
        hi: C8(vreinterpretq_u16_u8(vld1q_u8(a.as_ptr().add(16)))),
    }
}

impl C8 {
    #[inline(always)]
    pub(crate) unsafe fn all(v: u16) -> C8 {
        C8(vdupq_n_u16(v))
    }
    #[inline(always)]
    pub(crate) unsafe fn zero() -> C8 {
        C8(vdupq_n_u16(0))
    }
    #[inline(always)]
    pub(crate) unsafe fn and(self, o: C8) -> C8 {
        C8(vandq_u16(self.0, o.0))
    }
    #[inline(always)]
    pub(crate) unsafe fn or(self, o: C8) -> C8 {
        C8(vorrq_u16(self.0, o.0))
    }
    #[inline(always)]
    pub(crate) unsafe fn xor(self, o: C8) -> C8 {
        C8(veorq_u16(self.0, o.0))
    }
    #[inline(always)]
    pub(crate) unsafe fn and_not(self, o: C8) -> C8 {
        C8(vbicq_u16(self.0, o.0))
    }
    #[inline(always)]
    pub(crate) unsafe fn shuffle(self, ctrl: C8) -> C8 {
        C8(vreinterpretq_u16_u8(vqtbl1q_u8(
            vreinterpretq_u8_u16(self.0),
            vreinterpretq_u8_u16(ctrl.0),
        )))
    }
    #[inline(always)]
    pub(crate) unsafe fn swap_halves(self) -> C8 {
        C8(vextq_u16::<4>(self.0, self.0))
    }
    #[inline(always)]
    pub(crate) unsafe fn intersects(self, o: C8) -> bool {
        vmaxvq_u32(vreinterpretq_u32_u16(vandq_u16(self.0, o.0))) != 0
    }
    #[inline(always)]
    pub(crate) unsafe fn clear_low_bit(self) -> C8 {
        let u = vreinterpretq_u64_u16(self.0);
        let lo_zero = vceqzq_u64(u);
        let sub_lo = vdupq_n_u64(1);
        let borrow = vextq_u64::<1>(vdupq_n_u64(0), vshrq_n_u64::<63>(lo_zero));
        let dec = vsubq_u64(u, vcombine_u64(vget_low_u64(sub_lo), vget_high_u64(borrow)));
        C8(vreinterpretq_u16_u64(vandq_u64(u, dec)))
    }
    #[inline(always)]
    pub(crate) unsafe fn minpos_after_sub(self, floor: u16) -> u32 {
        static IDX: [u16; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
        let adj = vsubq_u16(self.0, vdupq_n_u16(floor));
        let shifted = vqshlq_n_u16::<3>(adj);
        let tagged = vorrq_u16(shifted, vld1q_u16(IDX.as_ptr()));
        let m = vminvq_u16(tagged);
        let lane = (m & 7) as u32;
        let val = vgetq_lane_u16(adj, 0) as u32;
        let _ = val;
        let mut arr = [0u16; 8];
        vst1q_u16(arr.as_mut_ptr(), adj);
        (lane << 16) | (arr[lane as usize] as u32)
    }
    #[inline(always)]
    pub(crate) unsafe fn to_u64_pair(self) -> (u64, u64) {
        let u = vreinterpretq_u64_u16(self.0);
        (vgetq_lane_u64::<0>(u), vgetq_lane_u64::<1>(u))
    }
}

#[inline(always)]
pub(crate) unsafe fn band_config_counts(bands: [C8; 6]) -> C8 {
    let pop = |v: C8| -> uint16x8_t { vpaddlq_u8(vcntq_u8(vreinterpretq_u8_u16(v.0))) };
    let p01 = vpaddq_u16(pop(bands[0]), pop(bands[1]));
    let p23 = vpaddq_u16(pop(bands[2]), pop(bands[3]));
    let p45 = vpaddq_u16(pop(bands[4]), pop(bands[5]));
    let s03 = vpaddq_u16(p01, p23);
    let s45 = vpaddq_u16(p45, vdupq_n_u16(0xFFFF));
    let out = vpaddq_u16(s03, s45);
    static SENTINEL: [u16; 8] = [0, 0, 0, 0, 0, 0, 0xFFFF, 0xFFFF];
    C8(vorrq_u16(out, vld1q_u16(SENTINEL.as_ptr())))
}

impl C16 {
    #[inline(always)]
    pub(crate) unsafe fn all(v: u16) -> C16 {
        let h = C8::all(v);
        C16 { lo: h, hi: h }
    }
    #[inline(always)]
    pub(crate) unsafe fn splat_u64(v: u64) -> C16 {
        let h = C8(vreinterpretq_u16_u64(vdupq_n_u64(v)));
        C16 { lo: h, hi: h }
    }
    #[inline(always)]
    pub(crate) unsafe fn from_parts(lo: C8, hi: C8) -> C16 {
        C16 { lo, hi }
    }
    #[inline(always)]
    pub(crate) unsafe fn dup(v: C8) -> C16 {
        C16 { lo: v, hi: v }
    }
    #[inline(always)]
    pub(crate) unsafe fn get_lo(self) -> C8 {
        self.lo
    }
    #[inline(always)]
    pub(crate) unsafe fn get_hi(self) -> C8 {
        self.hi
    }
    #[inline(always)]
    pub(crate) unsafe fn and(self, o: C16) -> C16 {
        C16 { lo: self.lo.and(o.lo), hi: self.hi.and(o.hi) }
    }
    #[inline(always)]
    pub(crate) unsafe fn or(self, o: C16) -> C16 {
        C16 { lo: self.lo.or(o.lo), hi: self.hi.or(o.hi) }
    }
    #[inline(always)]
    pub(crate) unsafe fn xor(self, o: C16) -> C16 {
        C16 { lo: self.lo.xor(o.lo), hi: self.hi.xor(o.hi) }
    }
    #[inline(always)]
    pub(crate) unsafe fn and_not(self, o: C16) -> C16 {
        C16 { lo: self.lo.and_not(o.lo), hi: self.hi.and_not(o.hi) }
    }
    #[inline(always)]
    pub(crate) unsafe fn shuffle(self, ctrl: C16) -> C16 {
        C16 { lo: self.lo.shuffle(ctrl.lo), hi: self.hi.shuffle(ctrl.hi) }
    }
    #[inline(always)]
    pub(crate) unsafe fn subset_of(self, o: C16) -> bool {
        let diff = vorrq_u16(vbicq_u16(self.lo.0, o.lo.0), vbicq_u16(self.hi.0, o.hi.0));
        vmaxvq_u32(vreinterpretq_u32_u16(diff)) == 0
    }
    #[inline(always)]
    pub(crate) unsafe fn which_equal(self, o: C16) -> C16 {
        C16 { lo: C8(vceqq_u16(self.lo.0, o.lo.0)), hi: C8(vceqq_u16(self.hi.0, o.hi.0)) }
    }
    #[inline(always)]
    pub(crate) unsafe fn which_nonzero(self) -> C16 {
        C16 { lo: C8(vtstq_u16(self.lo.0, self.lo.0)), hi: C8(vtstq_u16(self.hi.0, self.hi.0)) }
    }
    #[inline(always)]
    pub(crate) unsafe fn any_less_than(self, o: C16) -> bool {
        let lt = vorrq_u16(vcltq_u16(self.lo.0, o.lo.0), vcltq_u16(self.hi.0, o.hi.0));
        vmaxvq_u32(vreinterpretq_u32_u16(lt)) != 0
    }
    #[inline(always)]
    pub(crate) unsafe fn popcounts9(self) -> C16 {
        C16 {
            lo: C8(vpaddlq_u8(vcntq_u8(vreinterpretq_u8_u16(self.lo.0)))),
            hi: C8(vpaddlq_u8(vcntq_u8(vreinterpretq_u8_u16(self.hi.0)))),
        }
    }
    #[inline(always)]
    pub(crate) unsafe fn shift_rows_up1(self) -> C16 {
        C16 {
            lo: C8(vreinterpretq_u16_u64(vshlq_n_u64::<16>(vreinterpretq_u64_u16(self.lo.0)))),
            hi: C8(vreinterpretq_u16_u64(vshlq_n_u64::<16>(vreinterpretq_u64_u16(self.hi.0)))),
        }
    }
    #[inline(always)]
    pub(crate) unsafe fn shift_rows_up2(self) -> C16 {
        C16 {
            lo: C8(vreinterpretq_u16_u64(vshlq_n_u64::<32>(vreinterpretq_u64_u16(self.lo.0)))),
            hi: C8(vreinterpretq_u16_u64(vshlq_n_u64::<32>(vreinterpretq_u64_u16(self.hi.0)))),
        }
    }
    #[inline(always)]
    pub(crate) unsafe fn row_peers(self) -> C16 {
        static ROT1: [u16; 8] = [S1, S2, S3, S0, S5, S6, S7, S4];
        static ROT3: [u16; 8] = [S3, S0, S1, S2, S7, S4, S5, S6];
        let r1c = c8(&ROT1);
        let r3c = c8(&ROT3);
        let half = |x: C8| -> C8 {
            let r1 = x.shuffle(r1c);
            let r2 = C8(vreinterpretq_u16_u32(vrev64q_u32(vreinterpretq_u32_u16(x.0))));
            let r3 = x.shuffle(r3c);
            r1.or(r2).or(r3)
        };
        C16 { lo: half(self.lo), hi: half(self.hi) }
    }
    #[inline(always)]
    pub(crate) unsafe fn col_peers(self) -> C16 {
        let e0 = C8(vextq_u16::<4>(self.lo.0, self.hi.0));
        let e1 = C8(vextq_u16::<4>(self.hi.0, self.lo.0));
        let both = e0.or(e1);
        C16 { lo: both.or(self.hi), hi: both.or(self.lo) }
    }
    #[inline(always)]
    pub(crate) unsafe fn column_unions(self) -> C16 {
        let half = self.lo.or(self.hi);
        let cols = half.or(half.swap_halves());
        C16 { lo: cols, hi: cols }
    }
    #[inline(always)]
    pub(crate) unsafe fn box_unions_from_cols(self, cols: C16) -> C16 {
        let _ = self;
        let c = cols.lo.0;
        let b1 = vorrq_u16(c, vreinterpretq_u16_u32(vrev64q_u32(vreinterpretq_u32_u16(c))));
        let box_all = vorrq_u16(b1, vrev32q_u16(b1));
        let cell_mask = c16(&super::CELLS_3X3);
        let b_vec = C16 { lo: C8(box_all), hi: C8(box_all) };
        b_vec.and(cell_mask).or(cols.and_not(cell_mask))
    }
    #[inline(always)]
    pub(crate) unsafe fn triad_message(self) -> C16 {
        static IDX: [u8; 16] = [
            0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
            6, 7, 14, 15, 22, 23, 0xFF, 0xFF,
        ];
        let pair = uint8x16x2_t(
            vreinterpretq_u8_u16(self.lo.0),
            vreinterpretq_u8_u16(self.hi.0),
        );
        let h_lo = C8(vreinterpretq_u16_u8(vqtbl2q_u8(pair, vld1q_u8(IDX.as_ptr()))));
        C16 { lo: h_lo, hi: self.hi }
    }
    #[inline(always)]
    pub(crate) unsafe fn pos_triad_message_from_row_col(across_rows: C16, cols: C16) -> C16 {
        C16 { lo: across_rows.triad_message().lo, hi: cols.hi }
    }
    #[inline(always)]
    pub(crate) unsafe fn extract_rows_u64(self) -> [u64; 4] {
        let (r0, r1) = self.lo.to_u64_pair();
        let (r2, r3) = self.hi.to_u64_pair();
        [r0, r1, r2, r3]
    }
}
