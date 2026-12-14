//! Algorithms 41, 42 and 45 with AVX2 intrinsics.
//!
//! The arithmetic of the transforms is the portable one. The layers shorter than a vector move their operands
//! into whole vectors first, which the compiler does not do by itself, and the inverse leaves
//! its sums unreduced: they at most double per layer, and `2^8 q < 2^31`. The products of a row
//! are summed at full width and reduced once, where the portable code reduces each of them.

use crate::algebra::{BaseField, NttPolynomial, Polynomial};
#[cfg(target_arch = "x86")]
use core::arch::x86 as arch;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64 as arch;
use module_lattice::{
    Field,
    montgomery::{self, MontgomeryField},
};

use arch::{
    __m256i, _mm256_add_epi32, _mm256_add_epi64, _mm256_blend_epi32, _mm256_loadu_si256,
    _mm256_mul_epi32, _mm256_mullo_epi32, _mm256_permute2x128_si256, _mm256_set1_epi32,
    _mm256_setzero_si256, _mm256_shuffle_epi32, _mm256_srai_epi32, _mm256_srli_epi64,
    _mm256_sub_epi32, _mm256_sub_epi64, _mm256_unpackhi_epi32, _mm256_unpackhi_epi64,
    _mm256_unpacklo_epi32, _mm256_unpacklo_epi64,
};

const Q: i32 = BaseField::Q.cast_signed();

/// `x mod q` in `[-(q - 1) / 2, (q - 1) / 2]`, for `x < q`.
#[allow(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "x is below q, which is below 2^23"
)]
const fn centered(x: u64) -> i32 {
    let q = BaseField::Q as u64;
    assert!(x < q);
    if x > (q - 1) >> 1 {
        x as i32 - Q
    } else {
        x as i32
    }
}

/// `zeta^BitRev8(i) * R mod q` for `zeta = 1753`, centered.
#[allow(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "indices below 256, and `From` is not const"
)]
#[allow(clippy::integer_division_remainder_used, reason = "constant")]
const ZETAS: [i32; 256] = {
    let q = BaseField::Q as u64;
    let r = BaseField::MONTGOMERY.r_mod_q() as u64;
    let mut pow = [0u64; 256];
    let (mut acc, mut i) = (1, 0);
    while i < 256 {
        pow[i] = acc;
        acc = (acc * 1753) % q;
        i += 1;
    }
    assert!(acc == q - 1);

    let mut out = [0; 256];
    let mut i = 0;
    while i < 256 {
        out[i] = centered((pow[(i as u8).reverse_bits() as usize] * r) % q);
        i += 1;
    }
    out
};

const ZETAS_QINV: [i32; 256] = {
    let mut out = [0; 256];
    let mut i = 0;
    while i < 256 {
        out[i] = BaseField::MONTGOMERY.qinv_multiple(ZETAS[i]);
        i += 1;
    }
    out
};

/// `2^-8 * R mod q`, the final scaling of `NTT^-1` in Montgomery form.
#[allow(clippy::as_conversions, reason = "lossless, and `From` is not const")]
#[allow(clippy::integer_division_remainder_used, reason = "constant")]
const INV_NTT_SCALE: i32 = {
    let q = BaseField::Q as u64;
    // `2^-1 = (q + 1) / 2`.
    let half = (q + 1) >> 1;
    let (mut scale, mut i) = (BaseField::MONTGOMERY.r_mod_q() as u64, 0);
    while i < 8 {
        scale = (scale * half) % q;
        i += 1;
    }
    centered(scale)
};

/// Coefficients in vectors of eight.
type Vectors = [__m256i; 32];

/// Factors of a layer shorter than a vector, for one pair of vectors each.
struct Lanes {
    zeta: [[i32; 8]; 16],
    zeta_qinv: [[i32; 8]; 16],
}

impl Lanes {
    /// Takes the factors from `first` on, upwards or downwards, each for `repeat` lanes.
    #[allow(clippy::integer_division_remainder_used, reason = "constant")]
    const fn new(first: usize, repeat: usize, descending: bool) -> Self {
        let mut out = Self {
            zeta: [[0; 8]; 16],
            zeta_qinv: [[0; 8]; 16],
        };
        let mut pair = 0;
        while pair < 16 {
            let mut lane = 0;
            while lane < 8 {
                let offset = pair * (8 / repeat) + lane / repeat;
                let k = if descending {
                    first - offset
                } else {
                    first + offset
                };
                out.zeta[pair][lane] = ZETAS[k];
                out.zeta_qinv[pair][lane] = ZETAS_QINV[k];
                lane += 1;
            }
            pair += 1;
        }
        out
    }
}

const NTT_LEN_4: Lanes = Lanes::new(32, 4, false);
const NTT_LEN_2: Lanes = Lanes::new(64, 2, false);
const NTT_LEN_1: Lanes = Lanes::new(128, 1, false);
const NTT_INVERSE_LEN_1: Lanes = Lanes::new(255, 1, true);
const NTT_INVERSE_LEN_2: Lanes = Lanes::new(127, 2, true);
const NTT_INVERSE_LEN_4: Lanes = Lanes::new(63, 4, true);

#[allow(unsafe_code, reason = "reinterprets plain data")]
fn load(input: &[module_lattice::Elem<BaseField>; 256]) -> Vectors {
    let f: [i32; 256] = core::array::from_fn(|i| input[i].0.cast_signed());
    // SAFETY: both types are 1024 bytes without padding, and every bit pattern is valid. The
    // lanes of a vector are in memory order.
    unsafe { core::mem::transmute(f) }
}

#[allow(unsafe_code, reason = "reinterprets plain data")]
fn store(v: Vectors) -> [i32; 256] {
    // SAFETY: as in `load`.
    unsafe { core::mem::transmute(v) }
}

/// The factors of pair `i` of a short layer.
#[allow(unsafe_code, reason = "loads from references")]
#[inline]
#[target_feature(enable = "avx2")]
fn lanes(table: &Lanes, i: usize) -> (__m256i, __m256i) {
    // SAFETY: each reference is valid for eight values.
    unsafe {
        (
            _mm256_loadu_si256(table.zeta[i].as_ptr().cast()),
            _mm256_loadu_si256(table.zeta_qinv[i].as_ptr().cast()),
        )
    }
}

/// The same factor in every lane.
#[inline]
#[target_feature(enable = "avx2")]
fn broadcast(k: usize) -> (__m256i, __m256i) {
    (
        _mm256_set1_epi32(ZETAS[k]),
        _mm256_set1_epi32(ZETAS_QINV[k]),
    )
}

/// `fqmul` on eight values: `(a * b - (a * b_qinv mod R) * q) / R`, which is exact. AVX2 has
/// no high multiply for 32-bit lanes, so the even and the odd lanes are multiplied to 64 bits
/// separately.
#[inline]
#[target_feature(enable = "avx2")]
fn multiply(a: __m256i, (b, b_qinv): (__m256i, __m256i)) -> __m256i {
    let q = _mm256_set1_epi32(Q);
    // The quotient in the high half of each 64-bit lane.
    let quotient = |a: __m256i, b: __m256i, b_qinv: __m256i| {
        _mm256_sub_epi64(
            _mm256_mul_epi32(a, b),
            _mm256_mul_epi32(_mm256_mul_epi32(a, b_qinv), q),
        )
    };
    let even = quotient(a, b, b_qinv);
    let odd = quotient(
        _mm256_srli_epi64::<32>(a),
        _mm256_srli_epi64::<32>(b),
        _mm256_srli_epi64::<32>(b_qinv),
    );
    _mm256_blend_epi32::<0b1010_1010>(_mm256_srli_epi64::<32>(even), odd)
}

/// `BaseField::reduce` on eight values.
#[inline]
#[target_feature(enable = "avx2")]
fn reduce(a: __m256i) -> __m256i {
    let t = _mm256_srai_epi32::<23>(_mm256_add_epi32(a, _mm256_set1_epi32(1 << 22)));
    _mm256_sub_epi32(a, _mm256_mullo_epi32(t, _mm256_set1_epi32(Q)))
}

/// `(a + b * zeta, a - b * zeta)`. Values grow by less than `q`.
#[inline]
#[target_feature(enable = "avx2")]
fn butterfly(a: __m256i, b: __m256i, zeta: (__m256i, __m256i)) -> (__m256i, __m256i) {
    let t = multiply(b, zeta);
    (_mm256_add_epi32(a, t), _mm256_sub_epi32(a, t))
}

/// `(a + b, (b - a) * zeta)`. The sum at most doubles, and the product is in `(-q, q)`.
#[inline]
#[target_feature(enable = "avx2")]
fn inverse_butterfly(a: __m256i, b: __m256i, zeta: (__m256i, __m256i)) -> (__m256i, __m256i) {
    (
        _mm256_add_epi32(a, b),
        multiply(_mm256_sub_epi32(b, a), zeta),
    )
}

/// Swaps the high half of `a` with the low half of `b`. Its own inverse.
#[inline]
#[target_feature(enable = "avx2")]
fn swap_halves(a: __m256i, b: __m256i) -> (__m256i, __m256i) {
    (
        _mm256_permute2x128_si256::<0x20>(a, b),
        _mm256_permute2x128_si256::<0x31>(a, b),
    )
}

/// Swaps the odd quarters of `a` with the even quarters of `b`. Its own inverse.
#[inline]
#[target_feature(enable = "avx2")]
fn swap_quarters(a: __m256i, b: __m256i) -> (__m256i, __m256i) {
    (_mm256_unpacklo_epi64(a, b), _mm256_unpackhi_epi64(a, b))
}

/// Gathers the even eighths of `a` and `b` in the first result and the odd ones in the second.
#[inline]
#[target_feature(enable = "avx2")]
fn split_eighths(a: __m256i, b: __m256i) -> (__m256i, __m256i) {
    let a = _mm256_shuffle_epi32::<0b11_01_10_00>(a);
    let b = _mm256_shuffle_epi32::<0b11_01_10_00>(b);
    (_mm256_unpacklo_epi32(a, b), _mm256_unpackhi_epi32(a, b))
}

/// Inverse of [`split_eighths`].
#[inline]
#[target_feature(enable = "avx2")]
fn join_eighths(a: __m256i, b: __m256i) -> (__m256i, __m256i) {
    swap_quarters(_mm256_unpacklo_epi32(a, b), _mm256_unpackhi_epi32(a, b))
}

/// One NTT layer of blocks of `2 * WIDTH` vectors.
#[inline]
#[target_feature(enable = "avx2")]
fn ntt_layer<const WIDTH: usize>(v: &mut Vectors, k: &mut usize) {
    for block in v.chunks_exact_mut(2 * WIDTH) {
        let zeta = broadcast(*k);
        *k += 1;

        let (lo, hi) = block.split_at_mut(WIDTH);
        for (a, b) in lo.iter_mut().zip(hi) {
            (*a, *b) = butterfly(*a, *b, zeta);
        }
    }
}

/// One inverse NTT layer of blocks of `2 * WIDTH` vectors.
#[inline]
#[target_feature(enable = "avx2")]
fn ntt_inverse_layer<const WIDTH: usize>(v: &mut Vectors, k: &mut usize) {
    for block in v.chunks_exact_mut(2 * WIDTH) {
        let zeta = broadcast(*k);
        *k -= 1;

        let (lo, hi) = block.split_at_mut(WIDTH);
        for (a, b) in lo.iter_mut().zip(hi) {
            (*a, *b) = inverse_butterfly(*a, *b, zeta);
        }
    }
}

/// Algorithm 41: `NTT`.
#[target_feature(enable = "avx2")]
pub(super) fn ntt(input: &Polynomial) -> NttPolynomial {
    let mut v = load(&input.0.0);
    let mut k = 1;

    // Eight layers take canonical values to below `9q < 2^31`.
    ntt_layer::<16>(&mut v, &mut k);
    ntt_layer::<8>(&mut v, &mut k);
    ntt_layer::<4>(&mut v, &mut k);
    ntt_layer::<2>(&mut v, &mut k);
    ntt_layer::<1>(&mut v, &mut k);

    for (i, pair) in v.chunks_exact_mut(2).enumerate() {
        let (a, b) = swap_halves(pair[0], pair[1]);
        let (a, b) = butterfly(a, b, lanes(&NTT_LEN_4, i));

        let (a, b) = swap_quarters(a, b);
        let (a, b) = butterfly(a, b, lanes(&NTT_LEN_2, i));

        let (a, b) = split_eighths(a, b);
        let (a, b) = butterfly(a, b, lanes(&NTT_LEN_1, i));

        let (a, b) = join_eighths(a, b);
        let (a, b) = swap_quarters(a, b);
        (pair[0], pair[1]) = swap_halves(a, b);
    }

    for x in &mut v {
        *x = reduce(*x);
    }
    NttPolynomial::new(montgomery::canonicalize::<BaseField>(&store(v)))
}

/// Algorithm 42: `NTT^-1`.
#[target_feature(enable = "avx2")]
pub(super) fn ntt_inverse(input: &NttPolynomial) -> Polynomial {
    let mut v = load(&input.0.0);

    // Canonical values at most double in each of the eight layers: `2^8 (q - 1) < 2^31`.
    for (i, pair) in v.chunks_exact_mut(2).enumerate() {
        let (a, b) = swap_halves(pair[0], pair[1]);
        let (a, b) = swap_quarters(a, b);
        let (a, b) = split_eighths(a, b);
        let (a, b) = inverse_butterfly(a, b, lanes(&NTT_INVERSE_LEN_1, i));

        let (a, b) = join_eighths(a, b);
        let (a, b) = inverse_butterfly(a, b, lanes(&NTT_INVERSE_LEN_2, i));

        let (a, b) = swap_quarters(a, b);
        let (a, b) = inverse_butterfly(a, b, lanes(&NTT_INVERSE_LEN_4, i));

        (pair[0], pair[1]) = swap_halves(a, b);
    }

    let mut k = 31;
    ntt_inverse_layer::<1>(&mut v, &mut k);
    ntt_inverse_layer::<2>(&mut v, &mut k);
    ntt_inverse_layer::<4>(&mut v, &mut k);
    ntt_inverse_layer::<8>(&mut v, &mut k);
    ntt_inverse_layer::<16>(&mut v, &mut k);

    let scale = (
        _mm256_set1_epi32(INV_NTT_SCALE),
        _mm256_set1_epi32(BaseField::MONTGOMERY.qinv_multiple(INV_NTT_SCALE)),
    );
    for x in &mut v {
        *x = multiply(*x, scale);
    }
    Polynomial::new(montgomery::canonicalize::<BaseField>(&store(v)))
}

/// Coefficients `8 * i` to `8 * i + 7`.
#[allow(unsafe_code, reason = "loads from a reference")]
#[inline]
#[target_feature(enable = "avx2")]
fn coefficients(f: &NttPolynomial, i: usize) -> __m256i {
    let lanes: [i32; 8] = core::array::from_fn(|j| f.0.0[8 * i + j].0.cast_signed());
    // SAFETY: the reference is valid for eight values.
    unsafe { _mm256_loadu_si256(lanes.as_ptr().cast()) }
}

/// The products of the even lanes and of the odd lanes, at 64 bits.
#[inline]
#[target_feature(enable = "avx2")]
fn widening_multiply(a: __m256i, b: __m256i) -> (__m256i, __m256i) {
    (
        _mm256_mul_epi32(a, b),
        _mm256_mul_epi32(_mm256_srli_epi64::<32>(a), _mm256_srli_epi64::<32>(b)),
    )
}

/// `a / R mod q` in `(-q, q)` for the even and the odd lanes `a` of eight 64-bit values with
/// `|a| < 2^31 q`.
#[inline]
#[target_feature(enable = "avx2")]
fn montgomery_reduce(even: __m256i, odd: __m256i) -> __m256i {
    let q = _mm256_set1_epi32(Q);
    let qinv = _mm256_set1_epi32(BaseField::MONTGOMERY.qinv_multiple(1));
    // The quotient in the high half of each 64-bit lane.
    let quotient = |a: __m256i| _mm256_sub_epi64(a, _mm256_mul_epi32(_mm256_mul_epi32(a, qinv), q));
    _mm256_blend_epi32::<0b1010_1010>(_mm256_srli_epi64::<32>(quotient(even)), quotient(odd))
}

/// `sum_j a[j] * b[j]`, less `c * d` for a `minus` of `(c, d)`: Algorithm 45 over a row.
#[target_feature(enable = "avx2")]
pub(super) fn dot_minus(
    a: &[NttPolynomial],
    b: &[NttPolynomial],
    minus: Option<(&NttPolynomial, &NttPolynomial)>,
) -> NttPolynomial {
    const R2: i32 = BaseField::MONTGOMERY.r2();

    assert_eq!(a.len(), b.len(), "operands must have the same length");
    // Each product is below `q^2`, so the sums stay below `2^31 q`.
    assert!(a.len() < montgomery::pointwise_max_terms::<BaseField>());

    let r2 = (
        _mm256_set1_epi32(R2),
        _mm256_set1_epi32(BaseField::MONTGOMERY.qinv_multiple(R2)),
    );
    let mut v: Vectors = [_mm256_setzero_si256(); 32];
    for (i, v) in v.iter_mut().enumerate() {
        let (mut even, mut odd) = (_mm256_setzero_si256(), _mm256_setzero_si256());
        for (a, b) in a.iter().zip(b) {
            let term = widening_multiply(coefficients(a, i), coefficients(b, i));
            even = _mm256_add_epi64(even, term.0);
            odd = _mm256_add_epi64(odd, term.1);
        }
        if let Some((c, d)) = minus {
            let term = widening_multiply(coefficients(c, i), coefficients(d, i));
            even = _mm256_sub_epi64(even, term.0);
            odd = _mm256_sub_epi64(odd, term.1);
        }
        // The sum over `R`, then times `R`.
        *v = multiply(montgomery_reduce(even, odd), r2);
    }
    NttPolynomial::new(montgomery::canonicalize::<BaseField>(&store(v)))
}

#[cfg(test)]
#[allow(unsafe_code, reason = "tests")]
#[allow(clippy::integer_division_remainder_used, reason = "tests")]
mod tests {
    use super::super::{avx2_cpuid, dot_minus_inner, ntt_inner, ntt_inverse_inner};
    use super::*;
    use crate::algebra::Elem;
    use hybrid_array::Array;

    /// Polynomials with every coefficient at an end of the range, then pseudorandom ones.
    fn inputs() -> impl Iterator<Item = [u32; 256]> {
        let mut state = 0x6e74_745f_6176_7832_u64;
        let ends = [[0; 256], [BaseField::Q - 1; 256]];
        ends.into_iter().chain((0..200).map(move |round| {
            core::array::from_fn(|i| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                let x = u32::try_from(state >> 33).expect("31 bits") % BaseField::Q;
                // Mix in the largest value, at positions that change with the round.
                if (i + round) % 7 == 0 {
                    BaseField::Q - 1
                } else {
                    x
                }
            })
        }))
    }

    #[test]
    fn ntt_matches_portable() {
        if !avx2_cpuid::get() {
            return;
        }
        for f in inputs() {
            let f = Polynomial::new(Array::from_fn(|i| Elem::new(f[i])));
            // SAFETY: AVX2 support was detected above.
            assert_eq!(unsafe { ntt(&f) }, ntt_inner(&f));
        }
    }

    #[test]
    fn ntt_inverse_matches_portable() {
        if !avx2_cpuid::get() {
            return;
        }
        for f in inputs() {
            let f = NttPolynomial::new(Array::from_fn(|i| Elem::new(f[i])));
            // SAFETY: AVX2 support was detected above.
            assert_eq!(unsafe { ntt_inverse(&f) }, ntt_inverse_inner(&f));
        }
    }

    #[test]
    fn dot_minus_matches_portable() {
        if !avx2_cpuid::get() {
            return;
        }
        let f: [NttPolynomial; 16] = {
            let mut inputs = inputs().chain(inputs());
            core::array::from_fn(|_| {
                let f = inputs.next().expect("enough inputs");
                NttPolynomial::new(Array::from_fn(|i| Elem::new(f[i])))
            })
        };
        // Rows of the largest values first, then mixed ones.
        for start in 0..8 {
            for len in 0..8 {
                let (a, b) = (&f[start..start + len], &f[start + 1..start + 1 + len]);
                for minus in [None, Some((&f[start + 7], &f[start + 8]))] {
                    // SAFETY: AVX2 support was detected above.
                    let product = unsafe { dot_minus(a, b, minus) };
                    assert_eq!(product, dot_minus_inner(a, b, minus));
                }
            }
        }
    }
}
