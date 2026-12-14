use crate::{
    algebra::{BaseField, Elem, Int, NttMatrix, NttPolynomial, NttVector, Polynomial, Vector},
    crypto::{G, H},
    param::{Eta, MaskSamplingSize},
};
use ctutils::{CtLt, CtSelect};
use hybrid_array::Array;
use keccak::{Backend, BackendClosure, Keccak, ParLanes1600};
use module_lattice::{ArraySize, Field, Truncate};
#[cfg(feature = "zeroize")]
use zeroize::Zeroize;

// Algorithm 13 BytesToBits
fn bit_set(z: &[u8], i: usize) -> bool {
    let bit_index = i & 0x07;
    let byte_index = i >> 3;
    z[byte_index] & (1 << bit_index) != 0
}

// Algorithm 14 CoeffFromThreeBytes
fn coeff_from_three_bytes(b: [u8; 3]) -> Option<Elem> {
    let b0: Int = b[0].into();
    let b1: Int = b[1].into();
    let b2: Int = b[2].into();

    let b2p = if b2 > 127 { b2 - 128 } else { b2 };

    let z = (b2p << 16) + (b1 << 8) + b0;
    (z < BaseField::Q).then_some(Elem::new(z))
}

// Algorithm 15 CoeffFromHalfByte
fn coeff_from_half_byte(b: u8, eta: Eta) -> Option<Elem> {
    match eta {
        Eta::Two if b < 15 => {
            let b = Int::from(b);
            let sub = Int::ct_select(&10, &Int::ct_select(&5, &0, b.ct_lt(&5)), b.ct_lt(&10));
            Some(Elem::new(2) - Elem::new(b - sub))
        }
        Eta::Four if b < 9 => Some(Elem::new(4) - Elem::new(b.into())),
        _ => None,
    }
}

fn coeffs_from_byte(z: u8, eta: Eta) -> (Option<Elem>, Option<Elem>) {
    (
        coeff_from_half_byte(z & 0x0F, eta),
        coeff_from_half_byte(z >> 4, eta),
    )
}

// Algorithm 29 SampleInBall
pub(crate) fn sample_in_ball(rho: &[u8], tau: usize) -> Polynomial {
    const ONE: Elem = Elem::new(1);
    const MINUS_ONE: Elem = Elem::new(BaseField::Q - 1);

    let mut c = Polynomial::default();
    let mut ctx = H::default().absorb(rho);

    let mut s = [0u8; 8];
    ctx.squeeze(&mut s);

    // h = bytes_to_bits(s)
    let mut j = [0u8];
    for i in (256 - tau)..256 {
        ctx.squeeze(&mut j);
        while usize::from(j[0]) > i {
            ctx.squeeze(&mut j);
        }

        let j = usize::from(j[0]);
        c.0[i] = c.0[j];
        c.0[j] = if bit_set(&s, i + tau - 256) {
            MINUS_ONE
        } else {
            ONE
        };
    }

    c
}

// Algorithm 30 RejNTTPoly
fn rej_ntt_poly(rho: &[u8], r: u8, s: u8) -> NttPolynomial {
    let mut j = 0;
    let mut ctx = G::default().absorb(rho).absorb(&[s]).absorb(&[r]);
    let mut a = NttPolynomial::default();

    // Squeeze 840 bytes (5 SHAKE128 blocks) in a single call rather than 3 bytes
    // at a time.  The rejection probability is ~0.098%, so 280 candidates are
    // almost always sufficient while requiring the same 5 Keccak-f permutations.
    let mut buf = [0u8; 840];
    ctx.squeeze(&mut buf);

    for chunk in buf.chunks_exact(3) {
        if let Some(x) = coeff_from_three_bytes([chunk[0], chunk[1], chunk[2]]) {
            a.0[j] = x;
            j += 1;
            if j == 256 {
                break;
            }
        }
    }

    // Fallback: astronomically unlikely (~10^-44), but required for correctness.
    let mut tmp = [0u8; 3];
    while j < 256 {
        ctx.squeeze(&mut tmp);
        if let Some(x) = coeff_from_three_bytes(tmp) {
            a.0[j] = x;
            j += 1;
        }
    }
    #[cfg(feature = "zeroize")]
    {
        buf.zeroize();
        tmp.zeroize();
    }
    a
}

// Algorithm 31 RejBoundedPoly
fn rej_bounded_poly(rho: &[u8], eta: Eta, r: u16) -> Polynomial {
    let mut j = 0;
    let mut ctx = H::default().absorb(rho).absorb(&r.to_le_bytes());
    let mut a = Polynomial::default();

    // The reference implementation uses 136 bytes (1 SHAKE256 block) for eta=2 and 272 bytes (2 blocks) for eta=4.
    let mut buf = [0u8; 272];
    ctx.squeeze(&mut buf);

    for &byte in &buf {
        let (z0, z1) = coeffs_from_byte(byte, eta);
        if let Some(x) = z0 {
            a.0[j] = x;
            j += 1;
            if j == 256 {
                break;
            }
        }
        if let Some(x) = z1 {
            a.0[j] = x;
            j += 1;
            if j == 256 {
                break;
            }
        }
    }

    // Fallback: astronomically unlikely, but required for correctness.
    let mut tmp = [0u8; 1];
    while j < 256 {
        ctx.squeeze(&mut tmp);
        let (z0, z1) = coeffs_from_byte(tmp[0], eta);
        if let Some(x) = z0 {
            a.0[j] = x;
            j += 1;
        }
        if j < 256 {
            if let Some(x) = z1 {
                a.0[j] = x;
                j += 1;
            }
        }
    }
    #[cfg(feature = "zeroize")]
    {
        buf.zeroize();
        tmp.zeroize();
    }
    a
}

/// SHAKE128 rate in 64-bit words.
const G_RATE: usize = 21;

/// SHAKE128 blocks squeezed per polynomial before falling back to [`rej_ntt_poly`].
const G_BLOCKS: usize = 5;

/// Three-byte candidates in a SHAKE128 block.
#[allow(clippy::integer_division_remainder_used, reason = "public constant")]
const CANDIDATES: usize = 8 * G_RATE / 3;

/// A SHAKE128 block and a word of padding, so that each candidate is one 32-bit load.
const BLOCK_BYTES: usize = 8 * (G_RATE + 1);

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    target_feature = "sse2"
))]
mod avx2;

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    target_feature = "sse2"
))]
cpufeatures::new!(avx2_cpuid, "avx2", "popcnt");

/// Algorithm 14 `CoeffFromThreeBytes` for every candidate of `block`. Those below `q` are
/// written to the front of `out`, in order, without a branch on each: nearly all of them are.
/// Returns how many there are; the rest of `out` is unspecified.
fn accept_scalar(block: &[u8; BLOCK_BYTES], out: &mut [u32; CANDIDATES + 8]) -> usize {
    let mut n = 0;
    for i in 0..CANDIDATES {
        let bytes = block[3 * i..3 * i + 4].try_into().expect("4 bytes");
        let z = Int::from_le_bytes(bytes) & 0x7f_ffff;
        out[n] = z;
        n += usize::from(z < BaseField::Q);
    }
    n
}

/// [`accept_scalar`], eight candidates at a time where the CPU has AVX2.
fn accept(block: &[u8; BLOCK_BYTES], out: &mut [u32; CANDIDATES + 8]) -> usize {
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "sse2"
    ))]
    if avx2_cpuid::get() {
        // SAFETY: AVX2 and POPCNT support was detected above.
        #[allow(unsafe_code)]
        return unsafe { avx2::accept(block, out) };
    }
    accept_scalar(block, out)
}

/// Samples the polynomials of `ExpandA` in row-major order, as many at a time as the Keccak
/// backend permutes in parallel.
struct ExpandA<'a, I> {
    rho: &'a [u8],
    columns: u8,
    polys: I,
}

impl<'a, I: Iterator<Item = &'a mut NttPolynomial>> BackendClosure for ExpandA<'_, I> {
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn call_once<B: Backend>(self) {
        let par_f1600 = B::get_par_f1600_lanes();
        let mut seed = [0u64; 4];
        for (word, chunk) in seed.iter_mut().zip(self.rho.chunks_exact(8)) {
            *word = u64::from_le_bytes(chunk.try_into().expect("chunk is 8 bytes"));
        }
        // Row and column of the next polynomial.
        let (mut r, mut s) = (0u8, 0u8);

        let (columns, mut polys) = (self.columns, self.polys);
        loop {
            // The next polynomials of the matrix, one per Keccak state.
            let mut group: Array<Option<&mut NttPolynomial>, B::ParSize1600> =
                Array::from_fn(|_| polys.next());
            if group[0].is_none() {
                break;
            }

            // Absorb `rho || s || r` with the SHAKE128 padding, all in the first block. Lane `i`
            // holds word `i` of every state.
            let mut lanes: ParLanes1600<B> = core::array::from_fn(|_| Array::default());
            for (lane, word) in lanes.iter_mut().zip(seed) {
                *lane = Array::from_fn(|_| word);
            }
            lanes[G_RATE - 1] = Array::from_fn(|_| 0x80 << 56);
            let mut index = Array::<(u8, u8), B::ParSize1600>::default();
            for (word, index) in lanes[4].iter_mut().zip(index.iter_mut()) {
                *index = (r, s);
                *word = u64::from(s) | (u64::from(r) << 8) | (0x1f << 16);
                s += 1;
                if s == columns {
                    (r, s) = (r + 1, 0);
                }
            }

            let mut filled = Array::<usize, B::ParSize1600>::default();
            for _ in 0..G_BLOCKS {
                par_f1600(&mut lanes);
                for (k, (a, j)) in group
                    .iter_mut()
                    .flatten()
                    .zip(filled.iter_mut())
                    .enumerate()
                {
                    // The rate and a word of padding, so that each candidate is one 32-bit load.
                    let mut block = [0u8; BLOCK_BYTES];
                    for (chunk, lane) in block.chunks_exact_mut(8).zip(&lanes[..G_RATE]) {
                        chunk.copy_from_slice(&lane[k].to_le_bytes());
                    }
                    let mut accepted = [0; CANDIDATES + 8];
                    let n = accept(&block, &mut accepted);
                    let n = n.min(256 - *j);
                    for (a, z) in a.0[*j..*j + n].iter_mut().zip(accepted) {
                        *a = Elem::new(z);
                    }
                    *j += n;
                }
            }

            // Astronomically unlikely (~10^-44), but required for correctness.
            for ((a, j), (r, s)) in group
                .iter_mut()
                .flatten()
                .zip(filled.iter())
                .zip(index.iter())
            {
                if *j < 256 {
                    **a = rej_ntt_poly(self.rho, *r, *s);
                }
            }
        }
    }
}

// Algorithm 32 ExpandA
pub(crate) fn expand_a<K: ArraySize, L: ArraySize>(rho: &[u8]) -> NttMatrix<K, L> {
    // Sampled in place: the matrix is 30 KiB for ML-DSA-65, and moving it costs as much as
    // a tenth of the sampling.
    let mut matrix = NttMatrix::from_fn(|_| NttVector::default());
    Keccak::new().with_backend(ExpandA {
        rho,
        columns: Truncate::truncate(L::USIZE),
        polys: matrix.polynomials_mut(),
    });
    matrix
}

// Algorithm 33 ExpandS
//
// We only do half of the algorithm here, because it's inconvenient to return two vectors of
// different sizes.  So the caller has to call twice:
//
//    let s1 = Vector::<K>::expand_s(rho, 0);
//    let s2 = Vector::<L>::expand_s(rho, L::USIZE);
pub(crate) fn expand_s<K: ArraySize>(rho: &[u8], eta: Eta, base: usize) -> Vector<K> {
    Vector::new(Array::from_fn(|r| {
        let r = Truncate::truncate(r + base);
        rej_bounded_poly(rho, eta, r)
    }))
}

// Algorithm 34 ExpandMask
pub(crate) fn expand_mask<K, Gamma1>(rho: &[u8], mu: u16) -> Vector<K>
where
    K: ArraySize,
    Gamma1: MaskSamplingSize,
{
    Vector::new(Array::from_fn(|r| {
        let r: u16 = Truncate::truncate(r);
        let v = expand_mask_xof::<Gamma1>(rho, mu + r);

        Gamma1::unpack(&v)
    }))
}

/// Expand one mask polynomial's seed before decoding it into coefficients.
#[inline]
pub(crate) fn expand_mask_xof<Gamma1: MaskSamplingSize>(
    rho: &[u8],
    nonce: u16,
) -> Array<u8, Gamma1::SampleSize> {
    H::default()
        .absorb(rho)
        .absorb(&nonce.to_le_bytes())
        .squeeze_new::<Gamma1::SampleSize>()
}

#[cfg(test)]
#[allow(clippy::as_conversions)]
#[allow(clippy::cast_possible_truncation)]
mod test {
    use super::*;
    use hybrid_array::typenum::{U16, U256};

    fn max_abs_1(p: &Polynomial) -> bool {
        p.0.iter()
            .all(|x| x.0 == 0 || x.0 == 1 || x.0 == BaseField::Q - 1)
    }

    fn hamming_weight(p: &Polynomial) -> usize {
        p.0.iter().filter(|x| x.0 != 0).count()
    }

    // Verify that SampleInBall returns a polynomial with the following properties:
    //   a. All coefficients are from {-1, 0, 1}
    //   b. Hamming weight is exactly tau
    //
    // We test 256 samples for each value of
    #[test]
    fn test_sample_in_ball() {
        for tau in 1..65 {
            for seed in 0_usize..255 {
                let rho = ((tau as u16) << 8) + (seed as u16);
                let p = sample_in_ball(&rho.to_be_bytes(), tau);
                assert_eq!(hamming_weight(&p), tau);
                assert!(max_abs_1(&p));
            }
        }
    }

    // Verify that RejNTTPoly produces samples that are in the proper range, and roughly uniform.
    // For the "roughly uniform" criterion,
    #[test]
    fn test_rej_ntt_poly() {
        let sample: Array<Array<Elem, U256>, U16> = Array::from_fn(|i| {
            let i = i as u8;
            let rho = [i; 32];
            rej_ntt_poly(&rho, i, i + 1).0
        });

        let sample = sample.as_flattened();

        let all_in_range = sample.iter().all(|x| x.0 < BaseField::Q);
        assert!(all_in_range);

        // TODO measure uniformity
    }

    #[test]
    fn test_sample_cbd() {
        let rho = [0; 32];

        // Eta = 2
        let sample = rej_bounded_poly(&rho, Eta::Two, 0).0;
        let all_in_range = sample.iter().map(|x| *x + Elem::new(2)).all(|x| x.0 < 5);
        assert!(all_in_range);
        // TODO measure uniformity

        // Eta = 4
        let sample = rej_bounded_poly(&rho, Eta::Four, 0).0;
        let all_in_range = sample.iter().map(|x| *x + Elem::new(4)).all(|x| x.0 < 9);
        assert!(all_in_range);
        // TODO measure uniformity
    }
}
