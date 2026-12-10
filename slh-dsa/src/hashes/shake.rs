use core::fmt::Debug;

use crate::address::{Address, WotsHash};
use crate::fors::ForsParams;
use crate::hashes::HashSuite;
use crate::hypertree::HypertreeParams;
use crate::wots::WotsParams;
use crate::xmss::XmssParams;
use crate::{ParameterSet, PkSeed, SkPrf, SkSeed};
use ::shake::Shake256;
use digest::{ExtendableOutput, Update};
use hybrid_array::typenum::consts::{U16, U30, U32};
use hybrid_array::typenum::{U24, U34, U39, U42, U47, U49};
use hybrid_array::{Array, ArraySize};
use keccak::{Backend, BackendClosure, Keccak, ParState1600, State1600};
use typenum::{U, Unsigned};

#[cfg(feature = "pkcs8")]
use const_oid::db::fips205;

/// SHAKE256 rate in 64-bit words.
const RATE: usize = 17;

/// Reads little-endian words from `bytes`, whose length is a multiple of eight.
#[inline(always)]
#[allow(clippy::inline_always)]
fn load(bytes: &[u8], words: &mut [u64]) {
    for (word, chunk) in words.iter_mut().zip(bytes.chunks_exact(8)) {
        *word = u64::from_le_bytes(chunk.try_into().expect("chunk is 8 bytes"));
    }
}

/// Writes `words` to `bytes` in little-endian order.
#[inline(always)]
#[allow(clippy::inline_always)]
fn store(words: &[u64], bytes: &mut [u8]) {
    for (chunk, word) in bytes.chunks_exact_mut(8).zip(words) {
        chunk.copy_from_slice(&word.to_le_bytes());
    }
}

/// The Keccak state that absorbs `PK.seed || ADRS || M` for a message of `msg` words, with the
/// SHAKE256 padding in place and the address and message words still zero.
///
/// `n`, the address and the message are whole words, and the input is at most 4 * 32 = 128
/// bytes, so it always fits in a single block.
fn template(pk_seed: &[u64; 4], n: usize, msg: usize) -> State1600 {
    let mut state = State1600::default();
    state[..n].copy_from_slice(&pk_seed[..n]);
    state[n + ADRS + msg] = 0x1f;
    state[RATE - 1] ^= 0x80 << 56;
    state
}

/// Length of an address in words.
const ADRS: usize = 4;

/// Where the message of each hash in a [`Many`] batch comes from.
enum Input<'a, N: ArraySize> {
    /// The output slot itself, which is overwritten (`F`).
    InPlace,
    /// The same bytes for every hash (`PRF` with `SK.seed`).
    Fixed(&'a [u8]),
    /// Two adjacent values per hash (`H`).
    Pairs(&'a [Array<u8, N>]),
}

/// Independent single-block hashes under one address with a per-hash adjustment, as many at a
/// time as the backend supports.
struct Many<'a, N: ArraySize, A, S> {
    pk_seed: &'a [u64; 4],
    adrs: &'a A,
    at: S,
    input: Input<'a, N>,
    out: &'a mut [Array<u8, N>],
}

impl<N: ArraySize, A: Address + Clone, S: Fn(&mut A, usize)> BackendClosure for Many<'_, N, A, S> {
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn call_once<B: Backend>(self) {
        let par_f1600 = B::get_par_f1600();
        let n = N::USIZE / 8;
        let msg = n + ADRS;
        let template = template(
            self.pk_seed,
            n,
            if matches!(self.input, Input::Pairs(_)) {
                2 * n
            } else {
                n
            },
        );
        let mut states = ParState1600::<B>::default();
        let mut adrs = self.adrs.clone();
        let mut first = 0;

        for group in self.out.chunks_mut(B::ParSize1600::USIZE) {
            for (i, (state, out)) in states.iter_mut().zip(group.iter()).enumerate() {
                let i = first + i;
                (self.at)(&mut adrs, i);
                *state = template;
                load(adrs.as_ref(), &mut state[n..msg]);
                match self.input {
                    Input::InPlace => load(out, &mut state[msg..msg + n]),
                    Input::Fixed(m) => load(m, &mut state[msg..msg + n]),
                    Input::Pairs(pairs) => {
                        load(&pairs[2 * i], &mut state[msg..msg + n]);
                        load(&pairs[2 * i + 1], &mut state[msg + n..msg + 2 * n]);
                    }
                }
            }
            par_f1600(&mut states);
            for (state, out) in states.iter().zip(group.iter_mut()) {
                store(&state[..n], out);
            }
            first += group.len();
        }
    }
}

/// Independent hashes of `PK.seed || ADRS || M` for messages of any one length, as many at a time
/// as the backend supports.
struct Sponges<'a, N: ArraySize, L: ArraySize, A, S> {
    pk_seed: &'a [u64; 4],
    adrs: &'a A,
    at: S,
    m: &'a [Array<Array<u8, N>, L>],
    out: &'a mut [Array<u8, N>],
}

impl<N: ArraySize, L: ArraySize, A: Address + Clone, S: Fn(&mut A, usize)> BackendClosure
    for Sponges<'_, N, L, A, S>
{
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn call_once<B: Backend>(self) {
        let par_f1600 = B::get_par_f1600();
        let n = N::USIZE / 8;
        let msg = n + ADRS;
        // The input in words, which the padding follows.
        let len = msg + L::USIZE * n;
        let blocks = len / RATE + 1;
        let mut states = ParState1600::<B>::default();
        let mut adrs_words = Array::<[u64; ADRS], B::ParSize1600>::default();
        let mut adrs = self.adrs.clone();
        let mut first = 0;

        for (group, m) in self
            .out
            .chunks_mut(B::ParSize1600::USIZE)
            .zip(self.m.chunks(B::ParSize1600::USIZE))
        {
            for (i, (state, words)) in states.iter_mut().zip(adrs_words.iter_mut()).enumerate() {
                (self.at)(&mut adrs, first + i);
                load(adrs.as_ref(), words);
                *state = State1600::default();
            }
            for block in 0..blocks {
                for ((state, adrs), m) in states.iter_mut().zip(adrs_words.iter()).zip(m) {
                    let m = m.as_flattened();
                    for (word, i) in state[..RATE].iter_mut().zip((block * RATE)..=len) {
                        *word ^= if i < n {
                            self.pk_seed[i]
                        } else if i < msg {
                            adrs[i - n]
                        } else if i < len {
                            let at = 8 * (i - msg);
                            u64::from_le_bytes(m[at..at + 8].try_into().expect("8 bytes"))
                        } else {
                            0x1f
                        };
                    }
                    if block == blocks - 1 {
                        state[RATE - 1] ^= 0x80 << 56;
                    }
                }
                par_f1600(&mut states);
            }
            for (state, out) in states.iter().zip(group.iter_mut()) {
                store(&state[..n], out);
            }
            first += group.len();
        }
    }
}

/// A WOTS+ chain being advanced in one of the parallel Keccak states.
struct Lane {
    chain: usize,
    adrs: WotsHash,
    hash: u32,
    left: u32,
}

/// Advances WOTS+ chains, as many at a time as the backend supports.
///
/// Each parallel state advances one chain by one step per permutation, and the value of a chain
/// stays in its state as words between steps. A state whose chain is finished picks up the next
/// pending chain, so chains of different lengths keep the states full.
struct Chains<'a, N: ArraySize, S> {
    pk_seed: &'a [u64; 4],
    adrs: &'a WotsHash,
    at: S,
    vals: &'a mut [Array<u8, N>],
    start: &'a [u32],
    steps: &'a [u32],
}

impl<N: ArraySize, S: Fn(&mut WotsHash, usize)> BackendClosure for Chains<'_, N, S> {
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn call_once<B: Backend>(self) {
        let par_f1600 = B::get_par_f1600();
        let n = N::USIZE / 8;
        let msg = n + ADRS;
        let template = template(self.pk_seed, n, n);
        let mut states = ParState1600::<B>::default();
        let mut lanes = Array::<Option<Lane>, B::ParSize1600>::default();
        let mut next = 0;

        loop {
            let mut busy = false;
            for (lane, state) in lanes.iter_mut().zip(states.iter_mut()) {
                if lane.is_none() {
                    while next < self.vals.len() && self.steps[next] == 0 {
                        next += 1;
                    }
                    if next < self.vals.len() {
                        let mut adrs = self.adrs.clone();
                        (self.at)(&mut adrs, next);
                        load(&self.vals[next], &mut state[..n]);
                        *lane = Some(Lane {
                            chain: next,
                            adrs,
                            hash: self.start[next],
                            left: self.steps[next],
                        });
                        next += 1;
                    }
                }
                if let Some(lane) = lane {
                    lane.adrs.hash_adrs.set(lane.hash);
                    let mut value = [0u64; 4];
                    value[..n].copy_from_slice(&state[..n]);
                    *state = template;
                    load(lane.adrs.as_ref(), &mut state[n..msg]);
                    state[msg..msg + n].copy_from_slice(&value[..n]);
                    busy = true;
                }
            }
            if !busy {
                break;
            }

            par_f1600(&mut states);

            for (slot, state) in lanes.iter_mut().zip(states.iter()) {
                if let Some(lane) = slot {
                    lane.hash += 1;
                    lane.left -= 1;
                    if lane.left == 0 {
                        store(&state[..n], &mut self.vals[lane.chain]);
                        *slot = None;
                    }
                }
            }
        }
    }
}

/// Implementation of the component hash functions using SHAKE256
///
/// Follows section 11.1 of FIPS-205
#[derive(Debug, Clone)]
pub struct Shake<N, M> {
    _n: core::marker::PhantomData<N>,
    _m: core::marker::PhantomData<M>,
    cached_hasher: Shake256,
    /// `PK.seed` as the first `N / 8` words of a Keccak state, for the hashes that are computed
    /// directly on Keccak states.
    pk_seed: [u64; 4],
    keccak: Keccak,
}

impl<N: ArraySize, M: ArraySize> HashSuite for Shake<N, M>
where
    N: Debug + Clone + PartialEq + Eq,
    M: Debug + Clone + PartialEq + Eq,
{
    type N = N;
    type M = M;

    fn new_from_pk_seed(pk_seed: &PkSeed<Self::N>) -> Self {
        let mut seed = [0u64; 4];
        load(pk_seed.as_ref(), &mut seed);

        Self {
            _n: core::marker::PhantomData,
            _m: core::marker::PhantomData,
            cached_hasher: Shake256::default().chain(pk_seed.as_ref()),
            pk_seed: seed,
            keccak: Keccak::new(),
        }
    }

    fn prf_msg(
        sk_prf: &SkPrf<Self::N>,
        opt_rand: &Array<u8, Self::N>,
        msg: &[&[impl AsRef<[u8]>]],
    ) -> Array<u8, Self::N> {
        let mut hasher = Shake256::default()
            .chain(sk_prf.as_ref())
            .chain(opt_rand.as_slice());
        msg.iter()
            .copied()
            .flatten()
            .for_each(|msg_part| hasher.update(msg_part.as_ref()));
        let mut output = Array::<u8, Self::N>::default();
        hasher.finalize_xof_into(&mut output);
        output
    }

    fn h_msg(
        rand: &Array<u8, Self::N>,
        pk_seed: &PkSeed<Self::N>,
        pk_root: &Array<u8, Self::N>,
        msg: &[&[impl AsRef<[u8]>]],
    ) -> Array<u8, Self::M> {
        let mut hasher = Shake256::default()
            .chain(rand.as_slice())
            .chain(pk_seed.as_ref())
            .chain(<Array<u8, N> as AsRef<[u8]>>::as_ref(pk_root));
        msg.iter()
            .copied()
            .flatten()
            .for_each(|msg_part| hasher.update(msg_part.as_ref()));
        let mut output = Array::<u8, Self::M>::default();
        hasher.finalize_xof_into(&mut output);
        output
    }

    fn prf_sk(&self, sk_seed: &SkSeed<Self::N>, adrs: &impl Address) -> Array<u8, Self::N> {
        let hasher = self
            .cached_hasher
            .clone()
            .chain(adrs.as_ref())
            .chain(sk_seed.as_ref());
        let mut output = Array::<u8, Self::N>::default();
        hasher.finalize_xof_into(&mut output);
        output
    }

    fn t<L: ArraySize>(
        &self,
        adrs: &impl Address,
        m: &Array<Array<u8, Self::N>, L>,
    ) -> Array<u8, Self::N> {
        let mut hasher = self.cached_hasher.clone().chain(adrs.as_ref());
        m.iter().for_each(|x| hasher.update(x.as_slice()));
        let mut output = Array::<u8, Self::N>::default();
        hasher.finalize_xof_into(&mut output);
        output
    }

    fn h(
        &self,
        adrs: &impl Address,
        m1: &Array<u8, Self::N>,
        m2: &Array<u8, Self::N>,
    ) -> Array<u8, Self::N> {
        let hasher = self
            .cached_hasher
            .clone()
            .chain(adrs.as_ref())
            .chain(m1.as_slice())
            .chain(m2.as_slice());
        let mut output = Array::<u8, Self::N>::default();
        hasher.finalize_xof_into(&mut output);
        output
    }

    fn f(&self, adrs: &impl Address, m: &Array<u8, Self::N>) -> Array<u8, Self::N> {
        let hasher = self
            .cached_hasher
            .clone()
            .chain(adrs.as_ref())
            .chain(m.as_slice());
        let mut output = Array::<u8, Self::N>::default();
        hasher.finalize_xof_into(&mut output);
        output
    }

    fn prf_sk_many<A: Address + Clone>(
        &self,
        sk_seed: &SkSeed<Self::N>,
        adrs: &A,
        at: impl Fn(&mut A, usize),
        out: &mut [Array<u8, Self::N>],
    ) {
        self.keccak.with_backend(Many {
            pk_seed: &self.pk_seed,
            adrs,
            at,
            input: Input::Fixed(sk_seed.as_ref()),
            out,
        });
    }

    fn f_many<A: Address + Clone>(
        &self,
        adrs: &A,
        at: impl Fn(&mut A, usize),
        vals: &mut [Array<u8, Self::N>],
    ) {
        self.keccak.with_backend(Many {
            pk_seed: &self.pk_seed,
            adrs,
            at,
            input: Input::InPlace,
            out: vals,
        });
    }

    fn h_many<A: Address + Clone>(
        &self,
        adrs: &A,
        at: impl Fn(&mut A, usize),
        pairs: &[Array<u8, Self::N>],
        out: &mut [Array<u8, Self::N>],
    ) {
        self.keccak.with_backend(Many {
            pk_seed: &self.pk_seed,
            adrs,
            at,
            input: Input::Pairs(pairs),
            out,
        });
    }

    fn t_many<A: Address + Clone, L: ArraySize>(
        &self,
        adrs: &A,
        at: impl Fn(&mut A, usize),
        m: &[Array<Array<u8, Self::N>, L>],
        out: &mut [Array<u8, Self::N>],
    ) {
        self.keccak.with_backend(Sponges {
            pk_seed: &self.pk_seed,
            adrs,
            at,
            m,
            out,
        });
    }

    fn f_chains(
        &self,
        adrs: &WotsHash,
        at: impl Fn(&mut WotsHash, usize),
        vals: &mut [Array<u8, Self::N>],
        start: &[u32],
        steps: &[u32],
    ) {
        self.keccak.with_backend(Chains {
            pk_seed: &self.pk_seed,
            adrs,
            at,
            vals,
            start,
            steps,
        });
    }
}

// TODO: Consolidate parameters between Shake and SHA2 instances

/// SHAKE256 at L1 security with small signatures
pub type Shake128s = Shake<U16, U30>;
impl WotsParams for Shake128s {
    type WotsMsgLen = U<32>;
    type WotsSigLen = U<35>;
}
impl XmssParams for Shake128s {
    type HPrime = U<9>;
}
impl HypertreeParams for Shake128s {
    type D = U<7>;
    type H = U<63>;
}
impl ForsParams for Shake128s {
    type K = U<14>;
    type A = U<12>;
    type MD = U<{ (12 * 14usize).div_ceil(8) }>;
}
impl ParameterSet for Shake128s {
    const NAME: &'static str = "SLH-DSA-SHAKE-128s";

    #[cfg(feature = "pkcs8")]
    const ALGORITHM_OID: pkcs8::ObjectIdentifier = fips205::ID_SLH_DSA_SHAKE_128_S;
}

/// SHAKE256 at L1 security with fast signatures
pub type Shake128f = Shake<U16, U34>;
impl WotsParams for Shake128f {
    type WotsMsgLen = U<32>;
    type WotsSigLen = U<35>;
}
impl XmssParams for Shake128f {
    type HPrime = U<3>;
}
impl HypertreeParams for Shake128f {
    type D = U<22>;
    type H = U<66>;
}
impl ForsParams for Shake128f {
    type K = U<33>;
    type A = U<6>;
    type MD = U<25>;
}
impl ParameterSet for Shake128f {
    const NAME: &'static str = "SLH-DSA-SHAKE-128f";

    #[cfg(feature = "pkcs8")]
    const ALGORITHM_OID: pkcs8::ObjectIdentifier = fips205::ID_SLH_DSA_SHAKE_128_F;
}

/// SHAKE256 at L3 security with small signatures
pub type Shake192s = Shake<U24, U39>;
impl WotsParams for Shake192s {
    type WotsMsgLen = U<{ 24 * 2 }>;
    type WotsSigLen = U<{ 24 * 2 + 3 }>;
}
impl XmssParams for Shake192s {
    type HPrime = U<9>;
}
impl HypertreeParams for Shake192s {
    type D = U<7>;
    type H = U<63>;
}
impl ForsParams for Shake192s {
    type K = U<17>;
    type A = U<14>;
    type MD = U<{ (14 * 17usize).div_ceil(8) }>;
}
impl ParameterSet for Shake192s {
    const NAME: &'static str = "SLH-DSA-SHAKE-192s";

    #[cfg(feature = "pkcs8")]
    const ALGORITHM_OID: pkcs8::ObjectIdentifier = fips205::ID_SLH_DSA_SHAKE_192_S;
}

/// SHAKE256 at L3 security with fast signatures
pub type Shake192f = Shake<U24, U42>;
impl WotsParams for Shake192f {
    type WotsMsgLen = U<{ 24 * 2 }>;
    type WotsSigLen = U<{ 24 * 2 + 3 }>;
}
impl XmssParams for Shake192f {
    type HPrime = U<3>;
}
impl HypertreeParams for Shake192f {
    type D = U<22>;
    type H = U<66>;
}
impl ForsParams for Shake192f {
    type K = U<33>;
    type A = U<8>;
    type MD = U<{ (33 * 8usize).div_ceil(8) }>;
}
impl ParameterSet for Shake192f {
    const NAME: &'static str = "SLH-DSA-SHAKE-192f";

    #[cfg(feature = "pkcs8")]
    const ALGORITHM_OID: pkcs8::ObjectIdentifier = fips205::ID_SLH_DSA_SHAKE_192_F;
}

/// SHAKE256 at L5 security with small signatures
pub type Shake256s = Shake<U32, U47>;
impl WotsParams for Shake256s {
    type WotsMsgLen = U<{ 32 * 2 }>;
    type WotsSigLen = U<{ 32 * 2 + 3 }>;
}
impl XmssParams for Shake256s {
    type HPrime = U<8>;
}
impl HypertreeParams for Shake256s {
    type D = U<8>;
    type H = U<64>;
}
impl ForsParams for Shake256s {
    type K = U<22>;
    type A = U<14>;
    type MD = U<{ (14 * 22usize).div_ceil(8) }>;
}
impl ParameterSet for Shake256s {
    const NAME: &'static str = "SLH-DSA-SHAKE-256s";

    #[cfg(feature = "pkcs8")]
    const ALGORITHM_OID: pkcs8::ObjectIdentifier = fips205::ID_SLH_DSA_SHAKE_256_S;
}

/// SHAKE256 at L5 security with fast signatures
pub type Shake256f = Shake<U32, U49>;
impl WotsParams for Shake256f {
    type WotsMsgLen = U<{ 32 * 2 }>;
    type WotsSigLen = U<{ 32 * 2 + 3 }>;
}
impl XmssParams for Shake256f {
    type HPrime = U<4>;
}
impl HypertreeParams for Shake256f {
    type D = U<17>;
    type H = U<68>;
}
impl ForsParams for Shake256f {
    type K = U<35>;
    type A = U<9>;
    type MD = U<{ (35 * 9usize).div_ceil(8) }>;
}
impl ParameterSet for Shake256f {
    const NAME: &'static str = "SLH-DSA-SHAKE-256f";

    #[cfg(feature = "pkcs8")]
    const ALGORITHM_OID: pkcs8::ObjectIdentifier = fips205::ID_SLH_DSA_SHAKE_256_F;
}

#[cfg(test)]
mod tests {
    use super::*;
    use hex_literal::hex;
    fn prf_msg<H: HashSuite>() {
        let sk_prf = SkPrf(Array::<u8, H::N>::from_fn(|_| 0));
        let opt_rand = Array::<u8, H::N>::from_fn(|_| 1);
        let msg = [2u8; 32];

        let expected = hex!("bc5c062307df0a41aeeae19ad655f7b2");

        let result = H::prf_msg(&sk_prf, &opt_rand, &[&[msg]]);

        assert_eq!(result.as_slice(), expected);
    }

    #[test]
    fn prf_msg_16_30() {
        prf_msg::<Shake128f>();
    }
}
