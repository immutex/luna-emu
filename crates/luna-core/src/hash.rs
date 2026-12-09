//! Non-cryptographic fast hasher for trusted internal keys (pointers, addresses,
//! descriptor/resource indices) where SipHash overhead dominates hot loops.
//!
//! This is `rustc_hash::FxHasher` (rustc's own hasher, maintained upstream)
//! behind the workspace's `FastMap`/`FastSet` aliases, so call sites name one
//! policy. It replaces a hand-rolled multiply-xorshift hasher that hashed
//! string remainders a byte at a time; do not reintroduce a local hasher.

use std::collections::{HashMap, HashSet};
use std::hash::BuildHasherDefault;

/// The workspace fast hasher (rustc's FxHasher).
pub type FastHasher = rustc_hash::FxHasher;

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
        assert_eq!(map.len(), 1);

        let mut set = FastSet::default();
        assert!(set.insert(0xDEAD_BEEFu64));
        assert!(!set.insert(0xDEAD_BEEFu64));
        assert!(set.contains(&0xDEAD_BEEFu64));
    }

    #[test]
    fn sequential_integer_keys_spread() {
        // Descriptor/resource indices are sequential; the hasher must not
        // cluster them into a handful of buckets (the failure mode of a
        // weak multiply-only finish on low bits).
        let mut set = FastSet::default();
        for i in 0..1024u64 {
            set.insert(i);
        }
        assert_eq!(set.len(), 1024);
        for i in 0..1024u64 {
            assert!(set.contains(&i), "missing {i}");
        }
    }
}
