//! Semantic SIMD vector vocabulary for the Box-Major Triad engine (`C8` = 8×u16,
//! `C16` = 16×u16 = 4×4 matrix of 9-bit candidate sets).
//!
//! Dispatches to `simd_x86` (AVX2) or `simd_neon` (ARM64 NEON) and validates
//! every vector primitive directly against a scalar mathematical specification.

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[path = "simd_x86.rs"]
mod backend;

#[cfg(target_arch = "aarch64")]
#[path = "simd_neon.rs"]
mod backend;

pub(crate) use backend::{band_config_counts, c16, c16_bytes, c8, C16, C8};

/// All 9 digits (`0b1_1111_1111`).
pub(crate) const ALL: u16 = 0x01FF;

/// Mask covering the 3×3 cell submatrix (excluding negative triad margins).
pub(crate) static CELLS_3X3: [u16; 16] = [
    ALL, ALL, ALL, 0,
    ALL, ALL, ALL, 0,
    ALL, ALL, ALL, 0,
    0,   0,   0,   0,
];

// Byte-shuffle selectors addressing 16-bit lane `k` inside a 128-bit half.
pub(crate) const S0: u16 = 0x0100;
pub(crate) const S1: u16 = 0x0302;
pub(crate) const S2: u16 = 0x0504;
pub(crate) const S3: u16 = 0x0706;
pub(crate) const S4: u16 = 0x0908;
pub(crate) const S5: u16 = 0x0B0A;
pub(crate) const S6: u16 = 0x0D0C;
pub(crate) const S7: u16 = 0x0F0E;
pub(crate) const XX: u16 = 0xFFFF;

#[cfg(test)]
mod tests {
    use super::*;

    fn next_u64(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    fn rand_c16_arr(s: &mut u64) -> [u16; 16] {
        let mut a = [0u16; 16];
        for x in &mut a {
            *x = (next_u64(s) as u16) & ALL;
        }
        a
    }

    fn rand_c8_arr(s: &mut u64) -> [u16; 8] {
        let mut a = [0u16; 8];
        for x in &mut a {
            *x = (next_u64(s) as u16) & ALL;
        }
        a
    }

    fn to_arr16(v: C16) -> [u16; 16] {
        let rows = unsafe { v.extract_rows_u64() };
        let mut out = [0u16; 16];
        for r in 0..4 {
            for c in 0..4 {
                out[r * 4 + c] = ((rows[r] >> (16 * c)) & 0xFFFF) as u16;
            }
        }
        out
    }

    fn to_arr8(v: C8) -> [u16; 8] {
        let full = to_arr16(unsafe { C16::from_parts(v, C8::zero()) });
        let mut out = [0u16; 8];
        out.copy_from_slice(&full[..8]);
        out
    }

    #[test]
    fn popcounts9_exact_on_all_512_patterns() {
        for base in (0..512u16).step_by(16) {
            let mut a = [0u16; 16];
            let mut want = [0u16; 16];
            for i in 0..16 {
                a[i] = base + i as u16;
                want[i] = a[i].count_ones() as u16;
            }
            let got = to_arr16(unsafe { c16(&a).popcounts9() });
            assert_eq!(got, want);
        }
    }

    #[test]
    fn row_and_col_peers_match_definition() {
        let mut rng = 0x1234_5678_9abc_def1u64;
        for _ in 0..500 {
            let a = rand_c16_arr(&mut rng);
            let v = unsafe { c16(&a) };
            let got_r = to_arr16(unsafe { v.row_peers() });
            let got_c = to_arr16(unsafe { v.col_peers() });
            let mut want_r = [0u16; 16];
            let mut want_c = [0u16; 16];
            for r in 0..4 {
                for c in 0..4 {
                    for k in 0..4 {
                        if k != c {
                            want_r[r * 4 + c] |= a[r * 4 + k];
                        }
                        if k != r {
                            want_c[r * 4 + c] |= a[k * 4 + c];
                        }
                    }
                }
            }
            assert_eq!(got_r, want_r);
            assert_eq!(got_c, want_c);
        }
    }

    #[test]
    fn off_critical_path_pos_triads_matches_triad_message() {
        let mut rng = 0xfeed_face_cafe_beefu64;
        for _ in 0..1000 {
            let raw = rand_c16_arr(&mut rng);
            let mut cells = [0u16; 16];
            for i in 0..16 {
                cells[i] = raw[i] & CELLS_3X3[i];
            }
            unsafe {
                let ca = c16(&cells);
                let t = ca.or(ca.shift_rows_up2());
                let across_rows = t.or(t.shift_rows_up1());
                let cols = ca.column_unions();
                let new_box_elims = ca
                    .box_unions_from_cols(cols)
                    .or(across_rows)
                    .or(ca.which_nonzero());

                let ref_msg = to_arr16(new_box_elims.triad_message());
                let fast_msg = to_arr16(C16::pos_triad_message_from_row_col(across_rows, cols));
                // Only lanes 4..7 (horizontal triads) and 12..15 (vertical triads) are read by TRIADS_SHIFT.
                assert_eq!(&fast_msg[4..7], &ref_msg[4..7], "horizontal pos triads mismatch");
                assert_eq!(&fast_msg[12..15], &ref_msg[12..15], "vertical pos triads mismatch");
            }
        }
    }

    #[test]
    fn clear_low_bit_and_minpos_match_scalar() {
        let mut rng = 0xdead_beef_0123_4567u64;
        for _ in 0..1000 {
            let mut a = rand_c8_arr(&mut rng);
            a[6] = 0;
            a[7] = 0;
            let got = to_arr8(unsafe { c8(&a).clear_low_bit() });
            let mut want = a;
            for lane in &mut want {
                if *lane != 0 {
                    *lane &= *lane - 1;
                    break;
                }
            }
            assert_eq!(got, want);
        }

        for _ in 0..500 {
            let mut bands = [unsafe { C8::zero() }; 6];
            let mut counts = [0u16; 6];
            for b in 0..6 {
                let mut a = rand_c8_arr(&mut rng);
                a[6] = 0;
                a[7] = 0;
                bands[b] = unsafe { c8(&a) };
                counts[b] = a.iter().map(|x| x.count_ones() as u16).sum();
            }
            let got_counts = to_arr8(unsafe { band_config_counts(bands) });
            assert_eq!(&got_counts[..6], &counts);

            let mp = unsafe { band_config_counts(bands).minpos_after_sub(10) };
            let mut best_v = u16::MAX;
            let mut best_i = 0u32;
            for i in 0..6 {
                let adj = counts[i].wrapping_sub(10);
                if adj < best_v {
                    best_v = adj;
                    best_i = i as u32;
                }
            }
            if counts.iter().all(|&c| c < 10) {
                assert_ne!(mp & 0xFF00, 0);
            } else {
                assert_eq!(mp & 0xFFFF, best_v as u32);
                assert_eq!(mp >> 16, best_i);
            }
        }
    }
}
