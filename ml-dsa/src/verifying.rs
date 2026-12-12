//! ML-DSA signature verification.

use crate::{
    B32, B64, EncodedVerifyingKey, MlDsaParams, MuBuilder, Signature,
    algebra::{Elem, NttMatrix, NttVector, Polynomial, Vector},
    crypto::H,
    ntt::{Ntt, NttInverse},
    param::{ParameterSet, SpecD, VerifyingKeySize},
    sampling::{expand_a, sample_in_ball},
};
use common::{Key, KeyExport, KeyInit, KeySizeUser};
use hybrid_array::typenum::Unsigned;
use module_lattice::MaybeBox;
use shake::Shake256;
use signature::{DigestVerifier, Error, MultipartVerifier};

/// An ML-DSA verification key.
#[derive(Clone, Debug, PartialEq)]
pub struct VerifyingKey<P: ParameterSet> {
    /// Public seed used to deterministically re-expand `A_hat`.
    rho: B32,

    /// High bits of the public key polynomial `t`.
    t1: MaybeBox<Vector<P::K>>,

    /// Precomputed expanded values.
    precomputed_values: MaybeBox<PrecomputedValues<P>>,
}

/// Cached values derived from `rho` and `t1` at key construction time to avoid re-expanding them
/// when verifying signatures.
#[derive(Clone, Debug, PartialEq)]
struct PrecomputedValues<P: ParameterSet> {
    /// Expanded public matrix in NTT domain.
    A_hat: NttMatrix<P::K, P::L>,

    /// `2ᵈ ⋅ t1` which can be reused in signature verification.
    t1_2d_hat: NttVector<P::K>,

    /// Hash of the encoded public key, used to bind messages to the key this was precomputed from.
    tr: B64,
}

impl<P: MlDsaParams> PrecomputedValues<P> {
    fn new(t1: &Vector<P::K>, tr: B64, A_hat: NttMatrix<P::K, P::L>) -> Self {
        // The coefficients of `t1` are below 2^10, so `t1 * 2^d` stays below `q` for d = 13 and
        // needs no reduction.
        let t1_2d: Vector<P::K> = Vector::new(
            t1.0.iter()
                .map(|f| {
                    Polynomial::new(f.0.iter().map(|x| Elem::new(x.0 << SpecD::U32)).collect())
                })
                .collect(),
        );
        let t1_2d_hat = t1_2d.ntt();

        Self {
            A_hat,
            t1_2d_hat,
            tr,
        }
    }
}

impl<P: MlDsaParams> VerifyingKey<P> {
    pub(crate) fn new(rho: B32, t1: Vector<P::K>, A_hat: NttMatrix<P::K, P::L>, tr: B64) -> Self {
        let precomputed_values = PrecomputedValues::new(&t1, tr, A_hat);

        Self {
            rho,
            t1: MaybeBox::new(t1),
            precomputed_values: MaybeBox::new(precomputed_values),
        }
    }

    #[inline]
    fn new_expand_a(rho: B32, t1: Vector<P::K>, tr: B64) -> Self {
        let A_hat = expand_a(&rho);
        Self::new(rho, t1, A_hat, tr)
    }

    /// Returns `tr`, the hash of the encoded key.
    pub(crate) fn hash_encoding(rho: &B32, t1: &Vector<P::K>) -> B64 {
        let enc = Self::encode_internal(rho, t1);
        H::default().absorb(&enc).squeeze_new()
    }

    /// Computes µ according to FIPS 204 for use in `ML-DSA.Sign` and `ML-DSA.Verify`.
    ///
    /// # Errors
    /// Returns [`Error`] if the context string is more than 255 bytes long or the given `Mp`
    /// returns one. An oversized context is rejected before `Mp` is called.
    pub fn compute_mu<F: FnOnce(&mut Shake256) -> Result<(), Error>>(
        &self,
        Mp: F,
        ctx: &[u8],
    ) -> Result<B64, Error> {
        if ctx.len() > 255 {
            return Err(Error::new());
        }

        let mut mu = MuBuilder::new(&self.precomputed_values.tr, ctx);
        Mp(mu.as_mut())?;
        Ok(mu.finish())
    }

    /// Implementation of Algorithm 8: `ML-DSA.Verify_internal` algorithm from FIPS 204.
    ///
    /// It does not include the domain separator that distinguishes between the normal and
    /// pre-hashed cases, and it does not separate the context string from the rest of the message.
    pub fn verify_internal(&self, M: &[u8], sigma: &Signature<P>) -> bool
    where
        P: MlDsaParams,
    {
        let mu = MuBuilder::internal(&self.precomputed_values.tr, &[M]);
        self.raw_verify_mu(&mu, sigma)
    }

    pub(crate) fn raw_verify_mu(&self, mu: &B64, sigma: &Signature<P>) -> bool
    where
        P: MlDsaParams,
    {
        // Reconstruct w
        let c = sample_in_ball(&sigma.c_tilde, P::TAU);

        let z_hat = sigma.z.ntt();
        let c_hat = c.ntt();
        let wp_approx = self
            .precomputed_values
            .A_hat
            .mul_sub(&z_hat, &c_hat, &self.precomputed_values.t1_2d_hat)
            .ntt_inverse();
        let w1p = sigma.h.use_hint(&wp_approx);

        let w1p_tilde = P::encode_w1(&w1p);
        let cp_tilde = H::default()
            .absorb(mu)
            .absorb(&w1p_tilde)
            .squeeze_new::<P::Lambda>();

        sigma.c_tilde == cp_tilde
    }

    /// Implementation of Algorithm 3: `ML-DSA.Verify` from FIPS 204.
    pub fn verify_with_context(&self, M: &[u8], ctx: &[u8], sigma: &Signature<P>) -> bool {
        self.raw_verify_with_context(&[M], ctx, sigma)
    }

    /// Implementation of Algorithm 3: `ML-DSA.Verify` from FIPS 204 with a pre-computed μ.
    pub fn verify_mu(&self, mu: &B64, sigma: &Signature<P>) -> bool {
        self.raw_verify_mu(mu, sigma)
    }

    fn raw_verify_with_context(&self, M: &[&[u8]], ctx: &[u8], sigma: &Signature<P>) -> bool {
        if ctx.len() > 255 {
            return false;
        }

        let mu = MuBuilder::new(&self.precomputed_values.tr, ctx).message(M);
        self.verify_mu(&mu, sigma)
    }

    pub(crate) fn encode_internal(rho: &B32, t1: &Vector<P::K>) -> EncodedVerifyingKey<P> {
        let t1_enc = P::encode_t1(t1);
        P::concat_vk(rho.clone(), t1_enc)
    }

    /// Encode the key in a fixed-size byte array.
    ///
    /// Implementation of Algorithm 22: `pkEncode` from FIPS 204.
    #[must_use]
    pub fn encode(&self) -> EncodedVerifyingKey<P> {
        Self::encode_internal(&self.rho, &self.t1)
    }

    /// Decode the key from an appropriately sized byte array.
    ///
    /// Implementation of Algorithm 23: `pkDecode` from FIPS 204.
    pub fn decode(enc: &EncodedVerifyingKey<P>) -> Self {
        let (rho, t1_enc) = P::split_vk(enc);
        let t1 = P::decode_t1(t1_enc);
        let tr = H::default().absorb(enc).squeeze_new();
        Self::new_expand_a(rho.clone(), t1, tr)
    }
}

impl<P: MlDsaParams> KeySizeUser for VerifyingKey<P> {
    type KeySize = VerifyingKeySize<P>;
}

impl<P: MlDsaParams> KeyInit for VerifyingKey<P> {
    fn new(key: &Key<Self>) -> Self {
        Self::decode(key)
    }
}

impl<P: MlDsaParams> KeyExport for VerifyingKey<P> {
    fn to_bytes(&self) -> Key<Self> {
        self.encode()
    }
}

impl<P: MlDsaParams> core::hash::Hash for VerifyingKey<P> {
    fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        self.encode().hash(state);
    }
}

impl<P: MlDsaParams> signature::Verifier<Signature<P>> for VerifyingKey<P> {
    fn verify(&self, msg: &[u8], signature: &Signature<P>) -> Result<(), Error> {
        self.multipart_verify(&[msg], signature)
    }
}

impl<P: MlDsaParams> MultipartVerifier<Signature<P>> for VerifyingKey<P> {
    fn multipart_verify(&self, msg: &[&[u8]], signature: &Signature<P>) -> Result<(), Error> {
        self.raw_verify_with_context(msg, &[], signature)
            .then_some(())
            .ok_or(Error::new())
    }
}

impl<P: MlDsaParams> DigestVerifier<Shake256, Signature<P>> for VerifyingKey<P> {
    fn verify_digest<F: Fn(&mut Shake256) -> Result<(), Error>>(
        &self,
        f: F,
        signature: &Signature<P>,
    ) -> Result<(), Error> {
        let mut mu = MuBuilder::new(&self.precomputed_values.tr, &[]);
        f(mu.as_mut())?;
        let mu = mu.finish();

        self.raw_verify_mu(&mu, signature)
            .then_some(())
            .ok_or(Error::new())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::print_stdout, clippy::as_conversions)]
mod stage_profile {
    extern crate std;
    use super::*;
    use crate::param::*;
    use crate::{Keypair, MlDsa65, SigningKey};
    use hybrid_array::Array;
    use std::{hint::black_box, println, time::Instant, vec::Vec};

    fn med<T>(mut f: impl FnMut() -> T) -> f64 {
        let iters = 2000;
        let mut r: Vec<f64> = (0..21)
            .map(|_| {
                let t = Instant::now();
                for _ in 0..iters {
                    black_box(f());
                }
                t.elapsed().as_nanos() as f64 / f64::from(iters)
            })
            .collect();
        r.sort_by(f64::total_cmp);
        r[10] / 1000.0
    }

    #[test]
    #[ignore = "timing harness"]
    #[allow(deprecated)]
    fn stages() {
        type P = MlDsa65;
        let m = [7u8; 32];
        let ctx = [9u8; 32];
        let kp = SigningKey::<P>::from_seed(&Array::default());
        let vk = kp.verifying_key();
        let sig = kp.expanded_key().sign_deterministic(&m, &ctx).unwrap();
        let vk_bytes = vk.encode();
        let sig_bytes = sig.encode();

        let mut rows: Vec<(&str, f64)> = Vec::new();
        // Public key
        let (rho, t1_enc) = P::split_vk(&vk_bytes);
        rows.push(("pk: decode t1", med(|| P::decode_t1(black_box(t1_enc)))));
        let t1 = P::decode_t1(t1_enc);
        rows.push((
            "pk: ExpandA",
            med(|| expand_a::<<P as ParameterSet>::K, <P as ParameterSet>::L>(black_box(rho))),
        ));
        let a_hat = expand_a::<<P as ParameterSet>::K, <P as ParameterSet>::L>(rho);
        rows.push((
            "pk: NTT(t1 * 2^d)",
            med(|| (Elem::new(1 << 13) * black_box(&t1)).ntt()),
        ));
        let t1_2d_hat = (Elem::new(1 << 13) * &t1).ntt();
        rows.push((
            "pk: tr = H(pk)",
            med(|| -> B64 { H::default().absorb(black_box(&vk_bytes)).squeeze_new() }),
        ));
        let tr: B64 = H::default().absorb(&vk_bytes).squeeze_new();
        rows.push((
            "pk: total decode",
            med(|| VerifyingKey::<P>::decode(black_box(&vk_bytes))),
        ));
        // Signature
        rows.push((
            "sig: decode",
            med(|| Signature::<P>::decode(black_box(&sig_bytes)).unwrap()),
        ));
        // Verify
        rows.push((
            "v: mu",
            med(|| MuBuilder::new(black_box(&tr), &ctx).message(&[&m])),
        ));
        let mu = MuBuilder::new(&tr, &ctx).message(&[&m]);
        rows.push((
            "v: SampleInBall",
            med(|| sample_in_ball(black_box(&sig.c_tilde), P::TAU)),
        ));
        let c = sample_in_ball(&sig.c_tilde, P::TAU);
        rows.push(("v: NTT(z)", med(|| black_box(&sig.z).ntt())));
        let z_hat = sig.z.ntt();
        rows.push(("v: NTT(c)", med(|| black_box(&c).ntt())));
        let c_hat = c.ntt();
        rows.push(("v: A * z", med(|| black_box(&a_hat) * black_box(&z_hat))));
        let az = &a_hat * &z_hat;
        rows.push((
            "v: c * t1",
            med(|| black_box(&c_hat) * black_box(&t1_2d_hat)),
        ));
        let ct1 = &c_hat * &t1_2d_hat;
        rows.push(("v: sub", med(|| black_box(&az) - black_box(&ct1))));
        let diff = &az - &ct1;
        rows.push(("v: inverse NTT", med(|| black_box(&diff).ntt_inverse())));
        let wp = diff.ntt_inverse();
        rows.push(("v: UseHint", med(|| sig.h.use_hint(black_box(&wp)))));
        let w1p = sig.h.use_hint(&wp);
        rows.push(("v: encode w1", med(|| P::encode_w1(black_box(&w1p)))));
        let w1t = P::encode_w1(&w1p);
        rows.push((
            "v: H(mu || w1)",
            med(|| {
                H::default()
                    .absorb(black_box(&mu))
                    .absorb(&w1t)
                    .squeeze_new::<<P as ParameterSet>::Lambda>()
            }),
        ));
        rows.push((
            "v: total verify (decoded key and sig)",
            med(|| vk.verify_with_context(&m, &ctx, black_box(&sig))),
        ));
        rows.push((
            "total: decode key + decode sig + verify",
            med(|| {
                let vk = VerifyingKey::<P>::decode(black_box(&vk_bytes));
                let sig = Signature::<P>::decode(&sig_bytes).unwrap();
                vk.verify_with_context(&m, &ctx, &sig)
            }),
        ));
        for (name, us) in rows {
            println!("STAGE {name:<42} {us:8.2} us");
        }
    }
}
