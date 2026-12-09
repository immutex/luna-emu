use super::check::*;
use super::drawn::*;
use super::held::*;
use super::hosted::*;
use super::linger::*;
use super::lookup::*;
use super::objects::*;
use super::queue::*;
use super::registry::*;
use super::reporting::*;
use super::shapes::*;
use super::uploads::*;
use super::*;

use super::{READ, with_runs};

#[test]
fn with_runs_shrinks_oversized_tls_read_buffer() {
    let (len, _) = with_runs(0, 5 << 20, &[], super::Reader::Thread, |buf| buf.len());
    assert_eq!(len, 5 << 20);
    READ.with(|read| assert!(read.borrow().capacity() <= (4 << 20)));

    let (small_len, _) = with_runs(0, 1024, &[], super::Reader::Thread, |buf| buf.len());
    assert_eq!(small_len, 1024);
    READ.with(|read| {
        let cap = read.borrow().capacity();
        assert!((1024..=(4 << 20)).contains(&cap), "unexpected cap {cap}");
    });
}
