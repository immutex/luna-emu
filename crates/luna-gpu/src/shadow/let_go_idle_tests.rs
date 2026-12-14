use super::idle::batch_shadow_chunks;
use super::winlookup::LOOSE_LEN;
use super::*;

#[test]
fn let_go_idle_empty_loose_len_skips_loose_lock() {
    struct RestoreLooseLen(usize);
    impl Drop for RestoreLooseLen {
        fn drop(&mut self) {
            LOOSE_LEN.store(self.0, Ordering::Release);
        }
    }
    let map = LOOSE.lock_or_poison();
    let _restore = RestoreLooseLen(LOOSE_LEN.swap(0, Ordering::AcqRel));
    assert_eq!(LOOSE_LEN.load(Ordering::Acquire), 0);

    // Hold `LOOSE` across `let_go_idle()`: proves lock-free `LOOSE_LEN == 0`
    // short-circuits without touching `LOOSE` or stalling on memory queries.
    let_go_idle();
    drop(_restore);
    drop(map);
}

#[test]
fn batch_shadow_chunks_caps_batches_at_16mib_and_preserves_all_items() {
    let mut empty_out: Vec<(usize, Vec<u64>)> = Vec::new();
    batch_shadow_chunks(
        Vec::<u64>::new(),
        |&x| x,
        |b, items| empty_out.push((b, items)),
    );
    assert!(empty_out.is_empty());

    // 5 items of 6 MiB each -> chunks of [12 MiB, 12 MiB, 6 MiB].
    const MIB: u64 = 1024 * 1024;
    let items = vec![6 * MIB, 6 * MIB, 6 * MIB, 6 * MIB, 6 * MIB];
    let mut batches = Vec::new();
    batch_shadow_chunks(items, |&x| x, |b, v| batches.push((b, v)));
    assert_eq!(
        batches,
        vec![
            (12 * MIB as usize, vec![6 * MIB, 6 * MIB]),
            (12 * MIB as usize, vec![6 * MIB, 6 * MIB]),
            (6 * MIB as usize, vec![6 * MIB]),
        ]
    );

    // An oversized > 16 MiB item becomes its own solo batch without splitting peers.
    let mixed = vec![4 * MIB, 20 * MIB, 8 * MIB, 8 * MIB];
    let mut mixed_batches = Vec::new();
    batch_shadow_chunks(mixed, |&x| x, |b, v| mixed_batches.push((b, v)));
    assert_eq!(
        mixed_batches,
        vec![
            (4 * MIB as usize, vec![4 * MIB]),
            (20 * MIB as usize, vec![20 * MIB]),
            (16 * MIB as usize, vec![8 * MIB, 8 * MIB]),
        ]
    );
}
