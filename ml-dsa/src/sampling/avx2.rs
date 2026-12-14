//! Algorithm 14 `CoeffFromThreeBytes` over a SHAKE128 block with AVX2 intrinsics.
//!
//! Eight candidates are compared with `q` at once and the accepted ones are moved to the front
//! of the vector through a table, as the reference AVX2 implementation does.

use super::{BLOCK_BYTES, CANDIDATES};
use crate::algebra::BaseField;
#[cfg(target_arch = "x86")]
use core::arch::x86 as arch;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64 as arch;
use module_lattice::Field;

use arch::{
    _mm_loadl_epi64, _mm256_and_si256, _mm256_castsi256_ps, _mm256_cmpgt_epi32,
    _mm256_cvtepu8_epi32, _mm256_loadu_si256, _mm256_movemask_ps, _mm256_permute4x64_epi64,
    _mm256_permutevar8x32_epi32, _mm256_set1_epi32, _mm256_setr_epi8, _mm256_shuffle_epi8,
    _mm256_storeu_si256,
};

/// For each set of accepted lanes, their indices in ascending order.
const COMPACT: [[u8; 8]; 256] = {
    let mut table = [[0; 8]; 256];
    let mut mask = 0;
    while mask < 256 {
        let (mut lane, mut n) = (0, 0);
        while lane < 8 {
            if mask >> lane & 1 == 1 {
                table[mask][n] = lane;
                n += 1;
            }
            lane += 1;
        }
        mask += 1;
    }
    table
};

/// Candidates in a vector, the bytes they are read from, and the vectors in a block.
const LANES: usize = 8;
const STEP: usize = 3 * LANES;
#[allow(clippy::integer_division_remainder_used, reason = "public constant")]
const VECTORS: usize = CANDIDATES / LANES;

/// Writes the candidates of `block` that are below `q` to the front of `out`, in order, and
/// returns how many there are. The rest of `out` is unspecified.
#[target_feature(enable = "avx2,popcnt")]
#[allow(unsafe_code, reason = "loads from and stores to references")]
#[allow(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "an eight-bit mask and its bit count"
)]
pub(super) fn accept(block: &[u8; BLOCK_BYTES], out: &mut [u32; CANDIDATES + LANES]) -> usize {
    const { assert!(VECTORS * LANES == CANDIDATES && STEP * (VECTORS - 1) + 32 <= BLOCK_BYTES) };

    // Three bytes to each 32-bit lane, once the middle eight bytes are in both halves.
    let spread = _mm256_setr_epi8(
        0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1, //
        4, 5, 6, -1, 7, 8, 9, -1, 10, 11, 12, -1, 13, 14, 15, -1,
    );
    let low_23_bits = _mm256_set1_epi32(0x7f_ffff);
    let q = _mm256_set1_epi32(BaseField::Q.cast_signed());

    let mut n = 0;
    for bytes in block.chunks(STEP).take(VECTORS) {
        // SAFETY: the assertion above keeps all 32 bytes inside `block`.
        let bytes = unsafe { _mm256_loadu_si256(bytes.as_ptr().cast()) };
        let bytes = _mm256_permute4x64_epi64(bytes, 0b10_01_01_00);
        let z = _mm256_and_si256(_mm256_shuffle_epi8(bytes, spread), low_23_bits);
        let below_q = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(q, z)));
        let below_q = usize::from(below_q as u8);

        // SAFETY: a table entry is eight bytes.
        let order = unsafe { _mm_loadl_epi64(COMPACT[below_q].as_ptr().cast()) };
        let front = _mm256_permutevar8x32_epi32(z, _mm256_cvtepu8_epi32(order));
        // SAFETY: at most `CANDIDATES - LANES` lanes were accepted before this vector, so its
        // eight lanes fit.
        unsafe { _mm256_storeu_si256(out[n..n + LANES].as_mut_ptr().cast(), front) };
        n += below_q.count_ones() as usize;
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accept_matches_scalar() {
        if !super::super::avx2_cpuid::get() {
            return;
        }
        let mut state = 0x6578_7061_6e64_u64;
        for round in 0..2000 {
            let mut block = [0u8; BLOCK_BYTES];
            for byte in &mut block {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                // High bytes in some rounds, so that many or all candidates are rejected.
                let high = [0xff, 0xf0, 0, 0][round & 3];
                *byte = high | state.to_be_bytes()[0];
            }
            let (mut simd, mut scalar) = ([0; CANDIDATES + LANES], [0; CANDIDATES + LANES]);
            // SAFETY: AVX2 and POPCNT support was detected above.
            #[allow(unsafe_code)]
            let n = unsafe { accept(&block, &mut simd) };
            assert_eq!(n, super::super::accept_scalar(&block, &mut scalar));
            assert_eq!(simd[..n], scalar[..n]);
        }
    }
}
