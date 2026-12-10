use super::bools::*;
use super::*;

/// The tables below have small integer keys; SipHash dominated run time.
pub(super) type Map<K, V> = HashMap<K, V, BuildHasherDefault<Fx>>;
pub(super) type Set<K> = HashSet<K, BuildHasherDefault<Fx>>;

/// FxHash's multiply-rotate step.
#[derive(Default)]
pub(super) struct Fx(u64);

impl Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0.rotate_left(26)
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }

    fn write_u32(&mut self, n: u32) {
        self.write_u64(u64::from(n));
    }

    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0.rotate_left(5) ^ n).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
}

pub(super) const TERMINAL: u32 = u32::MAX;
pub(super) const MAX_NODES: usize = 1 << 21;
/// Case splits [`Bools::meet`] makes before it gives up.
pub(super) const MAX_MEET: usize = 1 << 16;
/// Conditions [`Meets`] keeps; past that, they are searched anew.
pub(super) const MAX_MEETS: usize = 1 << 18;

/// What [`Bools::meet`] found out about one [`Bools`], for its later calls:
/// the conditions no lane satisfies.
#[derive(Debug, Default)]
pub struct Meets {
    /// (only looked up in and added to, never walked: its hash orders nothing)
    pub(super) none: HashSet<Box<[u32]>, BuildHasherDefault<FxWords>>,
}

/// [`Fx`] eight bytes a step: a condition set of [`Meets`] is hashed as one slice, which
/// [`Fx`] takes a byte at a time.
#[derive(Default)]
pub(super) struct FxWords(Fx);

impl Hasher for FxWords {
    fn finish(&self) -> u64 {
        self.0.finish()
    }

    fn write(&mut self, bytes: &[u8]) {
        let mut words = bytes.chunks_exact(8);
        for w in &mut words {
            self.0
                .write_u64(u64::from_le_bytes(w.try_into().expect("eight bytes")));
        }
        let rest = words.remainder();
        if !rest.is_empty() {
            let mut last = [0; 8];
            last[..rest.len()].copy_from_slice(rest);
            self.0.write_u64(u64::from_le_bytes(last));
        }
    }

    fn write_u32(&mut self, n: u32) {
        self.0.write_u32(n);
    }

    fn write_u64(&mut self, n: u64) {
        self.0.write_u64(n);
    }

    fn write_usize(&mut self, n: usize) {
        self.0.write_usize(n);
    }
}

/// Bits of a node number in a slot of [`Bools::unique`] (every node number is below
/// `MAX_NODES`); the hash bits above them tell most other nodes apart without reading them.
pub(super) const NODE_BITS: u32 = MAX_NODES.trailing_zeros();
const _: () = assert!(MAX_NODES.is_power_of_two() && NODE_BITS < 32);
/// Slots in a fresh `unique` table; it doubles when more than half full.
pub(super) const UNIQUE_MIN: usize = 1 << 8;

/// The hash of a node (variable, low, high) for [`Bools::unique`]: its low bits pick the
/// first slot to look at, its top bits go into the slot.
#[inline]
pub(super) fn unique_hash(v: u32, lo: Bool, hi: Bool) -> u64 {
    // (node numbers fit in `NODE_BITS`; a variable past the bits left only shares a hash)
    let k = u64::from(lo.0) | u64::from(hi.0) << NODE_BITS | u64::from(v) << (2 * NODE_BITS);
    // MurmurHash3's finalizer: every bit of the key moves every bit of the hash.
    let k = (k ^ k >> 33).wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    let k = (k ^ k >> 33).wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    k ^ k >> 33
}

/// The slot of node `b` of hash `h` in [`Bools::unique`].
#[inline]
pub(super) fn unique_slot(h: u64, b: Bool) -> u32 {
    ((h >> (32 + NODE_BITS)) as u32) << NODE_BITS | b.0
}

/// Slots in a fresh `ite` cache ([`Bools::memo`]), kept small as most shaders never fill it:
/// it grows 4x when an eighth full, up to `MEMO_MAX`.
pub(super) const MEMO_MIN: usize = 1 << 8;
/// Cap on the lossy `ite` cache (16 bytes a slot, so 16 MiB at most).
pub(super) const MEMO_MAX: usize = 1 << 20;

/// The slot of `ite(f, g, h)` in a [`Bools::memo`] of `len` slots.
#[inline]
pub(super) fn memo_slot(f: Bool, g: Bool, h: Bool, len: usize) -> usize {
    let x = (u64::from(f.0) | u64::from(g.0) << 32).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ u64::from(h.0).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    ((x ^ x >> 29) as usize) & (len - 1)
}
