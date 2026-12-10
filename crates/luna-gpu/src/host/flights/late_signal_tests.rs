use super::{Late, Line, settle_late_signal};
use crate::object::{self, S_OK, This};

#[test]
fn late_signal_retains_fence_until_settled_or_dropped() {
    let make_fence = |initial: u64| -> This {
        let mut out: This = std::ptr::null();
        assert_eq!(
            crate::fence::create(
                std::ptr::null(),
                initial,
                0,
                &crate::fence::FENCE_IIDS[0],
                &mut out,
            ),
            S_OK
        );
        out
    };
    let release_com = |obj: This| -> u32 {
        let rel: extern "system" fn(This) -> u32 =
            unsafe { std::mem::transmute(*(*obj).table().add(2)) };
        rel(obj)
    };
    let refs = |obj: This| -> u32 {
        object::add_ref(obj);
        release_com(obj)
    };

    let mut line = Line::new();
    let f1 = make_fence(0);
    let f2 = make_fence(0);
    let f3 = make_fence(0);

    // Idle line does not enqueue or retain.
    assert!(!line.push_signal(f1, 7));
    assert_eq!(refs(f1), 1);

    // While a flight is settling, late signals retain their fence.
    line.settling = true;
    assert!(line.push_signal(f1, 7));
    assert_eq!(refs(f1), 2);
    assert!(line.push_signal(f2, 9));
    assert_eq!(refs(f2), 2);

    // Title releases f1 before settle: the deferred Late::Signal keeps it alive.
    assert_eq!(release_com(f1), 1);
    assert_eq!(crate::fence::value(f1), 0);

    // Settle both signals: f1 is written safely then freed on drop; f2 reaches 9 and drops to 1.
    for item in line.line.drain(..) {
        match item {
            Late::Signal(fence, value) => settle_late_signal(fence, value),
            _ => unreachable!("only Late::Signal items queued"),
        }
    }
    assert_eq!(crate::fence::value(f2), 9);
    assert_eq!(refs(f2), 1);
    assert_eq!(release_com(f2), 0);

    // Dropping an unsettled Late::Signal also releases its fence reference.
    assert!(line.push_signal(f3, 11));
    assert_eq!(refs(f3), 2);
    line.line.clear();
    assert_eq!(refs(f3), 1);
    assert_eq!(release_com(f3), 0);
}
