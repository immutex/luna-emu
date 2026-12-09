//! Non-cryptographic fast hasher for trusted internal keys (pointers, addresses,
//! descriptor/resource indices) where SipHash overhead dominates hot loops.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

/// Single-multiply-xorshift hasher for integer/pointer keys.
#[derive(Default)]
pub struct FastHasher(u64);

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for chunk in chunks.by_ref() {
            self.write_u64(u64::from_ne_bytes(chunk.try_into().unwrap()));
        }
        for &b in chunks.remainder() {
            self.write_u64(u64::from(b));
        }
    }

    #[inline]
    fn write_u64(&mut self, x: u64) {
        let h = (self.0 ^ x ^ (x >> 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 = h ^ (h >> 29);
    }

    #[inline]
    fn write_usize(&mut self, x: usize) {
        self.write_u64(x as u64);
    }

    #[inline]
    fn write_u32(&mut self, x: u32) {
        self.write_u64(u64::from(x));
    }

    #[inline]
    fn write_u8(&mut self, x: u8) {
        self.write_u64(u64::from(x));
    }
}

pub type FastHash = BuildHasherDefault<FastHasher>;
pub type FastMap<K, V> = HashMap<K, V, FastHash>;
pub type FastSet<K> = HashSet<K, FastHash>;

#[cfg(test)]
mod tests {
    use super::{FastMap, FastSet};

    #[test]
    fn fast_map_and_set_round_trip() {
        let mut map = FastMap::default();
        map.insert((0x1000usize, 42u32), "ok");
        assert_eq!(map.get(&(0x1000, 42)), Some(&"ok"));

        let mut set = FastSet::default();
        assert!(set.insert(0xDEAD_BEEFu64));
        assert!(!set.insert(0xDEAD_BEEFu64));
        assert!(set.contains(&0xDEAD_BEEFu64));
    }
}
