use super::lanes::*;
use super::listed::*;
use super::lookup::*;
use super::memory::*;
use super::synth::*;
use super::types::*;
use super::walk::*;
use super::*;

pub(super) fn check_all(
    entry: &Entry,
    native: &crate::NativeProgram,
    p: &Program,
) -> Result<Plan, String> {
    if p.wave64 {
        return Err("a wave64 program (the sites are read for wave32)".into());
    }
    let first = first_ordinal(entry.hash);
    // Spare VGPRs: above every register the program names.
    let mut spare = p.vgprs.max(highest_vgpr(p).map_or(0, |v| u16::from(v) + 1));
    let st = crate::structure::structure(p).map_err(|e| format!("structurisation: {e}"))?;
    // The resources as the program translates with its walks (its per-lane loops proven
    // there are lowered as one pass). Untracked, none is taken as proven.
    let res = crate::resource::track(p, &native.layout, native.stage, Some(&st)).ok();
    let mut sites: Vec<Planned> = Vec::new();
    let mut walks: Vec<Vec<bool>> = Vec::new();
    let mut ranges: Vec<Option<Range>> = Vec::new();
    for (k, site) in entry.sites.iter().enumerate() {
        let at = |why: String| format!("site {k} (E {:#x}): {why}", site.entry);
        let w = check_site(site, p).map_err(at)?;
        meanings_check(site).map_err(at)?;
        if let Some(m) = site.pair
            && (m == k || entry.sites.get(m).is_none_or(|o| o.pair != Some(k)))
        {
            return Err(at("pair: the other site does not name this one".into()));
        }
        let range = match &site.body {
            Some(body) => Some(check_body(site, body, p, &w).map_err(at)?),
            None => None,
        };
        let vcc = match &range {
            Some(r) => vcc_keeper(p, &w, r).map_err(at)?,
            None => None,
        };
        walks.push(w);
        ranges.push(range.clone());
        if site.body.is_some() && spare + u16::from(SPARES) > 256 {
            return Err("no spare VGPR for the queries".into());
        }
        let fields = match site.pair {
            Some(m) if m < k => sites[m].fields,
            _ => spare as u8 + COMMITTED_FIELDS,
        };
        let (e, x) = (
            block_at(p, site.entry).unwrap_or(0),
            block_at(p, site.exit).unwrap_or(0),
        );
        sites.push(Planned {
            ordinal: first + k as u32,
            site,
            spare: spare as u8,
            fields,
            e,
            x,
            body: range,
            vcc,
        });
        spare += u16::from(SPARES);
    }
    // Two sites must not share blocks.
    for a in 0..walks.len() {
        for b in a + 1..walks.len() {
            if walks[a].iter().zip(&walks[b]).any(|(x, y)| *x && *y) {
                return Err(format!("sites {a} and {b}: the walks overlap"));
            }
        }
    }
    let ends: Vec<End> = entry
        .sites
        .iter()
        .zip(&ranges)
        .zip(&sites)
        .map(|((site, body), planned)| End {
            e: block_at(p, site.entry).unwrap_or(0),
            x: block_at(p, site.exit).unwrap_or(0),
            site,
            body: body.clone(),
            vcc_kept: planned.vcc.is_some(),
        })
        .collect();
    // EXEC at X as the query leaves it.
    for (k, (w, end)) in walks.iter().zip(&ends).enumerate() {
        if !exec_kept(p, w, end.e, end.x) {
            return Err(format!(
                "site {k} (E {:#x}): EXEC at X: X does not set it and the walk may leave it other than at E",
                end.site.entry
            ));
        }
    }
    if program_views(entry.sites).len() > usize::from(RTAS_VIEWS) {
        return Err(format!(
            "more structure views than the {RTAS_VIEWS} structure slots"
        ));
    }
    let mut lanes = Lanes::new(p, &st, res.as_ref())?;
    lanes.set_walks(&walks);
    let checked = lane_checks(entry, p, &mut lanes, &walks, &ends, &ranges);
    // (a condition built after the table of nodes filled up is wrong, and may have let a
    // check pass or fail)
    if lanes.b.overflowed() {
        return Err(TOO_LARGE.into());
    }
    checked?;
    Ok(Plan { sites })
}

/// The checks made on the lane conditions of `lanes`: check 4, the reads of the node pointers
/// a walk leaves, and [`memory_check`].
pub(super) fn lane_checks(
    entry: &Entry,
    p: &Program,
    lanes: &mut Lanes,
    walks: &[Vec<bool>],
    ends: &[End],
    ranges: &[Option<Range>],
) -> Result<(), String> {
    // 4. What a walk defines (in a site with a body: its part outside the body) and a lane
    // may read after its X, with every walk a query: only its listed outputs; and what such
    // a walk defines and its body reads: only the candidate registers.
    // EXEC at X is the query's (checked above).
    // The code kept outside the walks runs on the substituted program, where the walks'
    // conditions no longer exist: its guards must not name them ([`Lanes::set_walks`] takes
    // them out of its reach).
    for b in 0..p.blocks.len() {
        if lanes.walk_of[b].is_some() || lanes.index[b] == usize::MAX {
            continue;
        }
        for i in 0..p.blocks[b].insts.len() {
            if let Some(g) = lanes.guards[b][i]
                && lanes.forget_walks(g) != g
            {
                return Err(format!(
                    "the code at {:#x} outside the walks runs under a condition a walk makes",
                    p.blocks[b].insts[i].machine.offset
                ));
            }
        }
    }
    let (live, at_c) = lane_live_in(p, lanes, ends, &|_, _| false)?;
    for (k, (w, end)) in walks.iter().zip(ends).enumerate() {
        let defined = walk_defs(p, w, end.body.as_ref(), end.vcc_kept);
        let x = x_reach(lanes, k, end.x);
        let read = live[end.x].iter().find(|(r, reads)| {
            **r != Reg::S(EXEC)
                && defined.contains(r)
                && !end.site.output(**r)
                && may_read(lanes, x, reads)
        });
        if let Some((r, _)) = read {
            return Err(format!(
                "site {k} (E {:#x}): live out: {r:?}, which the walk defines, may be read after X and is not listed",
                end.site.entry
            ));
        }
        if let Some(range) = &end.body {
            let into = |r: &Reg, reads: &Reads| {
                *r != Reg::S(EXEC)
                    && defined.contains(r)
                    && !end.site.candidate(*r)
                    && reads.keys().any(|&b| b == ANYWHERE || range.blocks[b])
            };
            if let Some(r) = at_c[k]
                .iter()
                .find(|(r, reads)| into(r, reads))
                .map(|(r, _)| r)
            {
                return Err(format!(
                    "site {k} (E {:#x}): live into the body: {r:?}, which the walk defines, is read in the body and is not a candidate register",
                    end.site.entry
                ));
            }
        }
    }
    // A node pointer a walk leaves is read after X only by the committed-status test
    // and, in a program that lists field loads, by address arithmetic ([`memory_check`]
    // follows where that goes).
    let fields = entry
        .sites
        .iter()
        .any(|s| !s.loads.is_empty() || s.body.is_some());
    let pointers: HashSet<Reg> = entry
        .sites
        .iter()
        .flat_map(|s| {
            s.outputs
                .iter()
                .filter(|o| o.1.pointer())
                .map(|o| Reg::V(o.0))
        })
        .collect();
    let skip = |inst: &Inst, r: Reg| {
        pointers.contains(&r)
            && (status_test(inst, r)
                || fields && data_sources(inst).is_some_and(|d| d.contains(&r)))
    };
    let other = lane_live_in(p, lanes, ends, &skip)?.0;
    for (k, end) in ends.iter().enumerate() {
        let site = end.site;
        let hit: Vec<Reg> = site
            .outputs
            .iter()
            .filter(|o| o.1 == Meaning::Hit)
            .map(|o| Reg::V(o.0))
            .collect();
        if hit.len() != 1 {
            return Err(format!(
                "site {k} (E {:#x}): not exactly one hit output",
                site.entry
            ));
        }
        if site
            .outputs
            .iter()
            .filter(|o| o.1 == Meaning::CommittedTOrEntry)
            .count()
            > 1
        {
            return Err(format!(
                "site {k} (E {:#x}): more than one committed-t output",
                site.entry
            ));
        }
        let x = x_reach(lanes, k, end.x);
        for &(reg, meaning) in site.outputs.iter().filter(|o| o.1.pointer()) {
            if other[end.x]
                .get(&Reg::V(reg))
                .is_some_and(|reads| may_read(lanes, x, reads))
            {
                let what = if meaning == Meaning::Hit {
                    "hit"
                } else {
                    "instance"
                };
                return Err(format!(
                    "site {k} (E {:#x}): {what} output {:?} may be read after X other than by the committed-status test",
                    site.entry,
                    Reg::V(reg)
                ));
            }
        }
    }
    memory_check(entry, p, lanes, walks, ranges).map_err(|why| format!("structure memory: {why}"))
}

/// The meanings a site may give: a site without a body only the hit, zero and the
/// committed t, and no field loads (its query gives no more); a body's candidate registers
/// no committed t, and exactly one candidate node pointer to the triangle. Each register
/// has one meaning: no output twice, no candidate register twice, none both (an output
/// takes its value at E where the query misses, and the edge into the body writes the
/// candidate registers), and the decision register is no output (the body writes it). It
/// may be a candidate register: the body computes the decision from its candidates, and J
/// reads the value the body leaves at J ([`commit_check`]), whatever the register held at C.
pub(super) fn meanings_check(site: &Site) -> Result<(), String> {
    use Meaning::*;
    let bad = match &site.body {
        None => site
            .outputs
            .iter()
            .find(|o| !matches!(o.1, Hit | Zero | CommittedTOrEntry))
            .map(|o| o.1),
        Some(body) => site
            .outputs
            .iter()
            .find(|o| o.1 == T)
            .or_else(|| body.candidates.iter().find(|o| o.1 == CommittedTOrEntry))
            .map(|o| o.1),
    };
    if let Some(m) = bad {
        return Err(format!("meanings: {m:?} where this site cannot give it"));
    }
    if site.body.is_none() && !site.loads.is_empty() {
        return Err("meanings: field loads at a site without a candidate body".into());
    }
    let twice = |list: &[(u8, Meaning)]| {
        list.iter()
            .enumerate()
            .any(|(i, a)| list[..i].iter().any(|b| b.0 == a.0))
    };
    if twice(site.outputs) {
        return Err("meanings: an output listed twice".into());
    }
    if let Some(body) = &site.body {
        if twice(body.candidates) {
            return Err("meanings: a candidate register listed twice".into());
        }
        if let Some(c) = body.candidates.iter().find(|c| site.output(Reg::V(c.0))) {
            return Err(format!(
                "meanings: v{} is both an output and a candidate register",
                c.0
            ));
        }
        if site.output(Reg::V(body.decision)) {
            return Err("meanings: the decision register is an output".into());
        }
        if body.candidates.iter().filter(|c| c.1 == Hit).count() != 1 {
            return Err("meanings: not exactly one candidate triangle pointer".into());
        }
    }
    Ok(())
}

/// The instruction at `offset`, if exactly one has it: (block, index).
pub(super) fn unique_inst(p: &Program, offset: usize) -> Option<(usize, usize)> {
    let mut at = p
        .blocks
        .iter()
        .enumerate()
        .flat_map(|(b, block)| {
            block
                .insts
                .iter()
                .enumerate()
                .map(move |(i, inst)| (b, i, inst))
        })
        .filter(|(_, _, inst)| inst.machine.offset == offset)
        .map(|(b, i, _)| (b, i));
    let first = at.next()?;
    at.next().is_none().then_some(first)
}

/// The checks of a body: from C to J it is entered only at C and left only to J,
/// inside the walk; it holds no node test and no LDS access; it writes its decision
/// register and no output register. Its instructions.
pub(super) fn check_body(
    site: &Site,
    body: &Body,
    p: &Program,
    w: &[bool],
) -> Result<Range, String> {
    // (a block's first instruction may be one the IR drops, `s_nop`: then the block's start)
    let at = |o: usize| unique_inst(p, o).or_else(|| block_at(p, o).map(|b| (b, 0)));
    let c = at(body.c).ok_or("body: no single instruction or block at C")?;
    let j = at(body.j).ok_or("body: no single instruction or block at J")?;
    if !w[c.0] || !w[j.0] {
        return Err("body: C or J outside the walk".into());
    }
    if block_at(p, site.entry).is_some_and(|e| e == c.0 || e == j.0) {
        return Err("body: C or J in E's block".into());
    }
    let mut blocks = vec![false; p.blocks.len()];
    blocks[c.0] = true;
    if c.0 == j.0 {
        if j.1 <= c.1 {
            return Err("body: J before C in one block".into());
        }
    } else {
        let mut work: Vec<usize> = p.blocks[c.0].exit.successors().to_vec();
        while let Some(b) = work.pop() {
            if b == c.0 {
                return Err("body: a way back to C inside the body".into());
            }
            if !blocks[b] {
                blocks[b] = true;
                if b != j.0 {
                    work.extend(p.blocks[b].exit.successors());
                }
            }
        }
        if !blocks[j.0] {
            return Err("body: J is not reached from C".into());
        }
        for (b, block) in p.blocks.iter().enumerate().filter(|(b, _)| blocks[*b]) {
            if !w[b] {
                return Err("body: it leaves the walk".into());
            }
            if b != c.0 && block.preds.iter().any(|&q| !blocks[q]) {
                return Err("body: entered other than at C".into());
            }
        }
    }
    let range = Range { c, j, blocks };
    let r = &range;
    let insts = || {
        p.blocks.iter().enumerate().flat_map(move |(b, block)| {
            block
                .insts
                .iter()
                .enumerate()
                .filter(move |(i, _)| r.contains(b, *i))
                .map(|(_, inst)| inst)
        })
    };
    for inst in insts() {
        if inst.name().starts_with("image_bvh") {
            return Err(format!("body: a node test at {:#x}", inst.machine.offset));
        }
        if matches!(inst.fields, Fields::Ds { .. }) {
            return Err(format!("body: an LDS access at {:#x}", inst.machine.offset));
        }
        // (on the host the lanes in a body need not share a candidate, as the console's
        // did)
        if matches!(inst.fields, Fields::Smem { .. }) {
            return Err(format!("body: a scalar load at {:#x}", inst.machine.offset));
        }
        if across_lanes(inst) {
            return Err(format!(
                "body: a cross-lane operation at {:#x} ({})",
                inst.machine.offset,
                inst.name()
            ));
        }
        if let Some(&(r, _)) = inst.writes.iter().find(|w| site.output(w.0)) {
            return Err(format!(
                "body: it writes the output {r:?} at {:#x}",
                inst.machine.offset
            ));
        }
    }
    if !insts().any(|i| i.write(Reg::V(body.decision)).is_some()) {
        return Err("body: it does not write its decision register".into());
    }
    commit_check(body, p, &range)?;
    Ok(range)
}

/// Whether `inst` makes a lane's value from other lanes': a cross-lane read (DPP, lane reads
/// and writes, permutes, a lane count), a lane mask turned into a number, a sample whose
/// level of detail comes from neighbouring lanes.
pub(super) fn across_lanes(inst: &Inst) -> bool {
    let name = inst.name();
    match &inst.fields {
        Fields::Valu(v) => {
            v.dpp.is_some()
                || [
                    "v_readlane",
                    "v_readfirstlane",
                    "v_writelane",
                    "v_permlane",
                    "v_mbcnt",
                ]
                .iter()
                .any(|p| name.starts_with(p))
        }
        Fields::Sop { .. } => [
            "s_bcnt",
            "s_ff0",
            "s_ff1",
            "s_flbit",
            "s_quadmask",
            "s_wqm",
            "s_bitreplicate",
        ]
        .iter()
        .any(|p| name.starts_with(p)),
        Fields::Image { .. } => {
            let tokens: Vec<&str> = name.split('_').collect();
            (name.starts_with("image_sample") || name.starts_with("image_gather4"))
                && !tokens.iter().any(|t| matches!(*t, "l" | "lz" | "d" | "cd"))
        }
        _ => false,
    }
}

/// J: the walk after J takes the candidate's triangle pointer (its candidate
/// register of meaning [`Meaning::Hit`]) by a select whose lane mask is a compare of the
/// decision register's value at J with a constant, under J's EXEC; which side of the select
/// the candidate is on and the compare's kind give the values that commit, which must be the
/// table's. The candidate's pointer is the one the edge into the body gives: neither the body
/// nor the walk from J to the select writes it.
pub(super) fn commit_check(body: &Body, p: &Program, range: &Range) -> Result<(), String> {
    let Some(&(cand, _)) = body.candidates.iter().find(|c| c.1 == Meaning::Hit) else {
        return Err("commit: no candidate triangle pointer".into());
    };
    let (jb, ji) = range.j;
    let insts = &p.blocks[jb].insts;
    let mut select = None;
    for (k, inst) in insts.iter().enumerate().skip(ji) {
        if inst.name() == "v_cndmask_b32"
            && let Fields::Valu(v) = &inst.fields
            && v.src[..2].contains(&Operand::Vector {
                reg: cand,
                dwords: 1,
            })
        {
            select = Some((k, inst, v));
            break;
        }
        if inst.write(Reg::V(cand)).is_some() || inst.write(Reg::S(EXEC)).is_some() {
            return Err(format!(
                "commit: J's block writes the candidate pointer or EXEC at {:#x} before its select",
                inst.machine.offset
            ));
        }
    }
    let Some((k, select, v)) = select else {
        return Err(
            "commit: no select of the candidate's triangle pointer in J's block from J on".into(),
        );
    };
    let plain = |v: &crate::gfx10::Valu| {
        v.abs == 0
            && v.neg == 0
            && v.opsel == 0
            && !v.clamp
            && v.omod == 0
            && v.sdwa.is_none()
            && v.dpp.is_none()
    };
    let this = Operand::Vector {
        reg: cand,
        dwords: 1,
    };
    if !plain(v) || v.src[0] == v.src[1] {
        return Err(format!(
            "commit: the select at {:#x} is not a plain choice of the candidate's pointer",
            select.machine.offset
        ));
    }
    // (true: the candidate where the mask is set)
    let on_set = v.src[1] == this;
    let mask = match v.src.get(2) {
        Some(&Operand::Scalar { code, .. }) => Reg::S(code),
        _ => Reg::S(crate::ir::VCC),
    };
    let m = select
        .read(mask)
        .ok_or("commit: the select's mask is not read")?;
    let Some((cb, ci, cmp)) = p
        .blocks
        .iter()
        .enumerate()
        .flat_map(|(b, block)| {
            block
                .insts
                .iter()
                .enumerate()
                .map(move |(i, inst)| (b, i, inst))
        })
        .find(|(_, _, inst)| inst.writes.iter().any(|w| w.1 == m))
    else {
        return Err(format!(
            "commit: the mask of the select at {:#x} is not an instruction's",
            select.machine.offset
        ));
    };
    let Fields::Valu(cv) = &cmp.fields else {
        return Err("commit: the select's mask is not a compare".into());
    };
    let eq = match cmp.name() {
        "v_cmp_eq_u32" | "v_cmp_eq_i32" => true,
        "v_cmp_ne_u32" | "v_cmp_ne_i32" => false,
        _ => {
            return Err(format!(
                "commit: the select's mask comes from {} at {:#x}, not an equality compare",
                cmp.name(),
                cmp.machine.offset
            ));
        }
    };
    let d = Operand::Vector {
        reg: body.decision,
        dwords: 1,
    };
    let value = match &cv.src[..] {
        [a, c] | [c, a] if *a == d && plain(cv) => constant(c),
        _ => None,
    };
    let Some(value) = value else {
        return Err(format!(
            "commit: the compare at {:#x} is not of the decision register with a constant",
            cmp.machine.offset
        ));
    };
    // The decision register's value the compare reads is the one at J.
    let read = cmp
        .read(Reg::V(body.decision))
        .ok_or("commit: the compare does not read the decision register")?;
    let at_j = if (cb, ci) == range.j {
        true
    } else if cb == jb && ci > ji && ci < k {
        !insts[ji..ci]
            .iter()
            .any(|i| i.write(Reg::V(body.decision)).is_some())
    } else {
        range.contains(cb, ci) && body_value_at_j(p, range, Reg::V(body.decision)) == Some(read)
    };
    if !at_j {
        return Err(format!(
            "commit: the compare at {:#x} does not read the decision register's value at J",
            cmp.machine.offset
        ));
    }
    // (the candidate's pointer as the edge into the body gives it)
    if range_insts(p, range).any(|i| i.write(Reg::V(cand)).is_some()) {
        return Err("commit: the body writes the candidate's triangle pointer".into());
    }
    let commit = if eq == on_set {
        Commit::Eq(value)
    } else {
        Commit::Ne(value)
    };
    if commit != body.commit {
        return Err(format!(
            "commit: the walk commits where the decision register is {commit:?}, the table says {:?}",
            body.commit
        ));
    }
    Ok(())
}
