//! VALU, DPP, 64-bit, 16-bit/packed16, integer, and compare instruction lowering.

use super::*;

#[path = "alu/compare.rs"]
mod compare;
#[path = "alu/half.rs"]
mod half;
#[path = "alu/integer.rs"]
mod integer;
#[path = "alu/packed.rs"]
mod packed;
#[path = "alu/src64.rs"]
mod src64;
#[path = "alu/valu16.rs"]
mod valu16;
#[path = "alu/valuhead.rs"]
mod valuhead;
#[path = "alu/valuop.rs"]
mod valuop;
