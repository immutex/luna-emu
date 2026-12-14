//! One-to-one SSA form of a native program (decision 0003, step 1).
//!
//! Every machine instruction becomes one [`Inst`], except scheduling-only
//! ones (`s_nop`, `s_waitcnt*`, `s_inst_prefetch`...), which are dropped.
//! Each register dword is a variable: a read names the [`Value`] it sees, a
//! write defines a new one, and [`Phi`]s merge values where control flow
//! joins. Nothing is raised: an instruction keeps its opcode and decoded
//! fields, so its exact semantics stay with it.
//!
//! Implicit operands are explicit: SCC, M0, and EXEC, which every vector
//! instruction reads. A write to a VGPR also reads the register's old value,
//! because lanes disabled in EXEC keep it.
//!
//! M0-relative VGPR access (`v_movrels/d/sd_b32`, `v_swaprel_b32`) names its
//! operand's whole possible range: from the encoded register up to the
//! program's VGPR count, all read (and all written, for a destination).

use crate::ShaderError;
mod build;
mod effects;
mod leftovers;
mod live;
mod order;
mod regset;
mod rename;
mod strip;
mod types;
mod unspill;
mod ways;
mod webs;

pub use build::build;
#[cfg(test)]
pub(crate) use build::build_on;
pub(crate) use effects::operand_reads;
pub(crate) use leftovers::Left;
pub(crate) use leftovers::left;
pub(crate) use order::{dominates, idoms, irreducible_edge, reverse_postorder, rpo_index};
pub(crate) use regset::NONE;
pub(crate) use rename::{inst_of, rebuilt, thread_edges};
pub(crate) use strip::{
    gone_on, note_still_wide, stall_guard_off, with_flag, with_gone, without_early_outs,
    without_stall_guard,
};
pub use types::{Block, EXEC, Exit, Inst, M0, PARKED, Phi, Program, Reg, Successors, VCC, Value};
pub(crate) use ways::{Way, ways, without_skips};
#[cfg(test)]
mod tests;
use crate::gfx10::{self, Fields, Flow, Instruction, Operand};
