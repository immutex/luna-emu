# REVIEW — full-codebase senior review: over-engineering, slop, and FPS

Direct findings only. No code was changed for this review. Every number below was
measured on this tree (commands in Appendix B); every claim carries a `file:line`
or a grep count you can re-run.

## 0. Snapshot, scope, method

| | |
|---|---|
| Branch / HEAD | `luna/arch-reorg` @ `6fe43c06` (second pass; first pass was @ `a80899a0`) |
| Working tree | Clean except this file (untracked). The concurrent agent landed during the review (`2931f07f` removed 1,156 lines of synthetic A/B bench fns across 15 gpu modules; `3d23f06b`/`6fe43c06` perf fixes). Line counts re-verified at `6fe43c06` in pass 2 (Appendix B); gpu counts moved <0.5%. |
| Scope | 100% of tracked source: 611 tracked files, 61.1 MB. Rust 364 files / 319,313 lines; `shaders/replace/*.hlsl` 87 files / ~634k lines / 46.2 MB (75.6% of tracked bytes); vendored C++ 14.6k lines; locales 11×~510 lines; docs/tools/CI/root configs. |
| Method | Per-file line/comment/unsafe/lock/env census (scripted), brace-matched function/impl lengths, 8-line-shingle duplication scan, `cargo check --workspace --all-targets` ✅, `cargo clippy --workspace --all-targets` (73 warning lines total), `cargo fmt -- --check` ❌ (250 files differ), targeted reads of every crate root, build scripts, cache/PSO/env machinery, CI, launchers, tools. Line = physical line (`splitlines`). "Comment lines" = lines whose first non-ws char is `/`. |
| Not done | No runtime profiling (no game build run); FPS deltas are engineering estimates labelled as such. HLSL replacement shaders (634k lines) were inventoried, sampled, and structure-checked — not line-reviewed (see §8 for why, and what to do instead). |

### Coverage ledger (every area accounted for)

| Area | Files | Lines (Rust) | Reviewed |
|---|---|---|---|
| `crates/luna-gpu` | 148 | 159,960 | §4 (deep) |
| `crates/luna-shader` | 71 | 64,291 | §5 |
| `crates/luna-hle` | 64 | 51,057 | §6 |
| `apps/luna` | 22 | 15,817 | §6, §9 |
| `crates/luna-formats` | 8 | 9,102 | §6 |
| `crates/luna-game` | 12 | 7,720 | §6 |
| `crates/luna-loader` | 19 | 7,451 | §6 |
| `crates/luna-core` | 11 | 1,959 | §6 (also §2/§3) |
| `crates/luna-pe` | 4 | 879 | §6 |
| `crates/luna-tracy` | 1 | 522 | §3, §6 |
| `crates/luna-pipeline` | 2 | 360 | §3 (keeper, §11) |
| `shaders/replace` | 89+sidecars | 634k HLSL | §8 |
| vendored (`d3d12ma/`, NIS) | 4 | 14,651 C/C++ | §8 |
| `tools/` | 12 | ~3,000 | §9 |
| `locales/` | 11 | 5,613 | §9 (clean) |
| `docs/`, `.github/`, root | ~30 | ~3,500 | §9 |

## 1. Verdict

This is not junior slop. The hard parts — PSO blob scoping (PR #376), the
single-flight pipeline cache, shader-cache decode bounds, SEH/loader plumbing,
blob key hygiene — are done properly, SAFETY comments are disciplined
(1,420 in `luna-gpu` alone), clippy is nearly clean, and the test suite targets
real invariants. **The problem is accretion:** every subsystem grew its own
env parsing, locking idiom, hasher, copy of boilerplate, and diagnostics
apparatus, and the rebrand (`larp`→`luna`) and the ADR decisions were only
half-executed. 319k lines of Rust, 6 public traits in the entire workspace, ~300 static
`Mutex` declarations in one crate, ~110 env vars read in `luna-gpu` alone through 4
mechanisms, 250 files unformatted, and 12,065 lines implementing four competing
frame-generation paths while the base rate sits at ~30 FPS.

The code does not need a rewrite. It needs: **one env registry, one lock
idiom, one hasher, digest-based (not source-text-based) cache keys, the god
files split along the seams that already exist inside them, three of the four
FG paths deleted or frozen, and the hygiene debt (fmt, stale paths, broken
tools) paid in mechanical passes.** Estimated net: **−15,000 to −25,000 lines**
(−5–8%) with zero behaviour change for most of it, plus the hot-path alloc
fixes in §4 that are worth real FPS in streaming scenes.

### The ten numbers that matter

| # | Fact | Evidence |
|---|---|---|
| 1 | `cargo fmt --check` fails on **250 of 364** `.rs` files | §9, re-run: `cargo fmt --all -- --check` |
| 2 | **~1,125** `.lock().unwrap_or_else(\|e\| e.into_inner())` poison-recovery sites workspace-wide (977 in luna-gpu) | §3 |
| 3 | **221** distinct `LARP_*` literals in `.rs`; docs cover 156, ~100 code tokens undocumented | §3 |
| 4 | Shader cache key embeds **2.48 MB of source text** (`include_str!` of 46 luna-shader files — 393 KB of it test-only code, e.g. editing `opt/tests.rs` busts every cache) and re-hashes it per process | §2, §5 |
| 5 | Hand-written **279-line JSON parser** in `crates/luna-core/build.rs` | §2 |
| 6 | **6 public traits** in 319k lines; longest impl block = 3,814 lines (`bitcode/opt.rs:554`) | §3, §5 |
| 7 | Top 11 luna-gpu files = 59,200 lines (**37%** of the crate) | §4 |
| 8 | **12,065 lines** of upscaler/FG/reflex across 11 modules, 4 FG implementations | §8 |
| 9 | **Zero** benchmark harnesses in-tree (no `benches/`, no criterion) for a project selling "+12% FPS" | §3 |
| 10 | `.gitattributes` LF rules point at **paths that no longer exist** (`crates/larp-shader/…`) — the shader-cache CRLF guard silently does nothing | §2 |
| 11 | **Latent hang:** 9/10 shader `with_*` thread-local wrappers lack panic guards; workers don't catch panics → a lowering panic kills the worker and hangs the title thread (`Pending::make` never sets `done`) | §5 S1, §13.1 |

## 2. P0 — broken or silently-wrong things (fix first, all cheap)

1. **`.gitattributes` is dead.** It normalises LF only for
   `crates/larp-shader/src/**/*.rs` and `crates/larp-gpu/src/shader_cache.rs`
   — the crate dirs are `luna-shader`/`luna-gpu` since the rename. Consequence:
   a CRLF checkout changes the bytes fed to `luna_shader::sources()`
   (`crates/luna-gpu/src/shader_cache.rs:61`), i.e. **every user's shader cache
   invalidates depending on their git settings**, exactly what the file exists
   to prevent. Fix paths; long-term fix is §5's digest key (line endings then
   don't matter because the key is computed at build time from normalised
   content — or simply stops depending on text at all).
2. **ADR‑0002 was decided, not implemented.** It mandates routing all env
   lookups through `luna_core::config` and unifying bool parsing. Reality:
   `luna-shader` re-implements the LUNA_/LARP_ fallback itself
   (`crates/luna-shader/src/lib.rs:46-61`, allocating two `format!` strings per
   call), `pipeline/manifest.rs:541` has a third copy of the prefix-strip, and
   **≥5 bool dialects coexist** with different unknown-value semantics —
   `switch::on` (unknown ⇒ on + warn, `crates/luna-core/src/switch.rs:15`),
   `config::parse_bool_default_off` (unknown ⇒ off, silent, `config.rs:95`),
   `config::parse_bool_default_on` (unknown ⇒ on, silent, `config.rs:107`),
   `audio::env_switch_on`, `playstation::parse_flag` (raw `std::env::var`, so
   `LUNA_` invisible), `mapmouse::var_is`, `mod::trainer_said` (§6.2) — plus
   identical duplicated blocks at `cardmem.rs:227` ≈ `residency.rs:90`. `luna-shader` doesn't even depend on
   `luna-core`. One registry (§10) closes this; until then every new switch is
   a coin flip between dialects.
3. **Rename (`larp`→`luna`) is half-done and user-visible.** Binary is
   `luna.exe` (CI uploads `target/release/luna.exe`, `.github/workflows/ci.yml:175`),
   but `cargo build -p larp` is still prescribed in **12 places / 9 files**
   (`README.md:131,137`, `CONTRIBUTING.md:13`, PR template, even the workspace
   profile comments `Cargo.toml:76,82`) — all fail "package not found"; CI is the
   only correct `-p luna`. `docs/launchers/*.bat` exec `bin\larp.exe` (6 files —
   broken out of the box; docs use `larp.exe` 118×). Stale `crates/larp-*` paths:
   18 refs/6 files (`AGENTS.md:6,12,13,41`, `CONTRIBUTING.md:8`,
   `docs/releases.md:46` — the maintainer cache-label diff command matches
   nothing). **`.github/CODEOWNERS:18,22` matches no files** — the PR #376 /
   shader ownership guard silently falls back to `*`. `AGENTS.md:16-17` links
   `docs/backlog-maintenance.md` twice — **the file does not exist** (the only
   broken relative link in the repo; §2's whole backlog workflow is
   unverifiable in-tree). `.rs` files carry 1,068 `larp[-_]` occurrences (many
   legitimate `LARP_` legacy env names per ADR‑0002 — those stay). One
   mechanical sweep with a denylist diff (`-p larp`, `crates/larp-`, `larp.exe`
   where the shipped binary is meant, `apps/larp`).
   Related doc drift: env doc default paths say `%LOCALAPPDATA%\larp\…`
   (`environment-variables.md:112-113`) but code defaults to
   `%LOCALAPPDATA%/luna/…` (`config.rs:210`); **5 documented env vars are
   phantom** (zero code refs — `FAST_HEAP_TABLES`, `OPT_COPY_BATCH`,
   `OPT_VIEW_MIRROR`, `OPT_LIST_REUSE`, `OPT_RELEASE_HELD`, doc lines 170-175);
   92 code suffixes are undocumented (legit internal ones aside).
4. **Two shipped tools are broken/orphaned.**
   `tools/descriptor_locks.rs:12` `#[path]`s
   `../crates/luna-gpu/src/descriptor/host/stripes.rs` — the dir is
   `descriptors/` (singular has never existed at that path; file exists at
   `crates/luna-gpu/src/descriptors/host/stripes.rs`). It does not compile.
   `tools/measure/analyze.py` (925 lines + 652 lines of tests) consumes
   `Measure-Scene.ps1` runs whose scripts are **not in the repo**
   (`tools/measure/ANALYZE.md:3-4`: "the scripts are in #664"; `*.ps1` count
   repo-wide = 0). Either land the producer or delete the consumer; a
   schema-validated report for evidence nobody can produce is pure drag.
5. **`crates/luna-game/src/early_pipelines/b99f876b74d4a77f.txt`** (1,981 lines,
   67 KB): no Rust code references `early_pipelines` (grep = 0). Its header
   cites `larp_game::early_pipelines`, a module path that doesn't exist. The
   runtime warm-manifest (`crates/luna-gpu/src/pipeline/manifest.rs:162`) reads
   a cache-dir file with a different name/format. This is orphaned reference
   data in `src/` — move to `docs/` as a sample or delete; don't ship in the
   crate tree.
6. **`luna-shader` thread-local mode flags are not panic-safe (latent hang).**
   Nine `with_*` wrappers set/restore bare `Cell`s with no Drop guard
   (`emit/lower.rs:2618-2750`, `ir.rs:786`). Shader compile workers do **not**
   catch panics (bare `translated()`/`make()` calls, `pipeline/make.rs:2596,2980`
   — pass-2 correction of pass 1's mechanism claim): one panic inside any
   wrapper (35 `unreachable!()` in the lower family) kills the worker, and
   inside `Pending::make` leaves `done` unset → **title thread hangs forever**.
   Fix is one shared `with_flag(LocalKey<Cell<bool>>)` helper (−120 lines, §5 S1)
   plus catch-and-refuse in the worker loops. Do this with phase 1 — it's the
   only correctness bug in this review found by reading rather than by measurement.
7. **250 files fail `cargo fmt --check`** (config `max_width=100` exists,
   `rustfmt.toml`). Not a style opinion — it's why every PR diff is noisy and
   reviews can't tell real changes from reformat churn of the other agent's
   22-file diffs. One mechanical `cargo fmt` commit (separate from all other
   work, per AGENTS.md bisect rule), then gate in CI (§9). Do this **before**
   the concurrent agent lands, or the merge pain doubles.

## 3. Cross-cutting systems (the actual over-engineering)

### 3.1 Environment variables: 221 names, 4 mechanisms, ≥5 parsers, 0 registry

Census (`.rs` literals): **221 distinct `LARP_*`** (+ `LUNA_*` twins constructed
at runtime), 848 occurrences; `luna-gpu` alone reads ≥110 distinct suffixes.
Mechanisms: `luna_core::config::env_var*` (101 call lines in luna-gpu), `switch::on/word`
(14 sites), raw `std::env::var` incl. a third brand (`DARNER_*` fallbacks,
`hdr.rs:26,63`), and per-file private parsers (`passrec.rs:141-151` ×8 vars,
`mip_bias.rs:36,77`, `overlay/panels.rs:55` generic `var(key)`) — plus a third
legacy prefix **`DARNER_*`** (9 sites in luna-hle, §6.2) making ~190 effective
names, and ≥5 divergent bool dialects workspace-wide (unknown ⇒ on/off/default
varies by file). Caching is
re-invented per file: 51 `OnceLock<bool>` guard clones in luna-gpu
(`pipeline/make.rs` ×13-16), and the env-`once` macro is **redefined in at
least 6 files** (`copyback.rs:56`, `draw.rs:2697`, `slfg.rs:204`,
`texture.rs:20`, `copyback/buffers.rs:77`, `descriptors/host.rs:2294`, …each
with local variants). Docs (`docs/environment-variables.md`, 186 lines/49 KB)
cover 156 names; ≥70 code tokens are undocumented (some are test-only
`LARP_TEST_*`, some dynamically constructed families like `LARP_PANEL_*` — the
doc/code diff needs a script, not eyeballs). AGENTS.md already forbids new vars
without a promotion/removal plan; there is no inventory to enforce it against.

**Fix (§10):** one `Switches` registry in `luna-core` — table of
`(suffix, kind, default)` parsed once at startup into a struct; generated
`docs/environment-variables.md` table + CI check that code⊆docs. Kill
`parse_bool_default_*` vs `switch::on` divergence by giving every var an
explicit default in the table. Est. −400…−600 lines in luna-gpu alone,
−2 syscalls per descriptor-heap creation (`descriptors/host.rs:547` re-reads
env per heap today).

### 3.2 Locks: ~300 static Mutex declarations, 1,125 poison-recovery sites, no ordering types

Workspace totals: 2,036 `.lock()/.read()/.write()` calls, 641 `OnceLock`,
3092 `Atomic*` mentions, 79 `thread::spawn`, 93 `mpsc`, 75 `sleep(`,
343 `Instant::now()`. luna-gpu: 308 lines declaring a static `Mutex`
(+10 static `RwLock`, 125 static `OnceLock`, 63 `thread_local!`, 44 `Condvar`
mentions — counts are line-matching greps, ±5% by spelling) — and **977
sites** of `.lock().unwrap_or_else(|e| e.into_inner())`
(`shadow.rs` ×77 lock-lines, `host/list.rs` ×56, `descriptors/stage.rs` ×51…).
That idiom is correct and also a smell: it means a panic under any of ~300
global locks silently continues on possibly-inconsistent state, and the policy
lives in 977 copies. Lock ordering exists only as comments.

Two honest options, pick per-lock-class after A/B (web-checked 2026):
- **Minimal:** one `LockExt::lock_or_poison` trait method (§4 #8) — zero-risk,
  makes the policy auditable in one place, saves ~30 chars ×1,125.
- **Structural:** `parking_lot` for the hottest contended locks — no poisoning
  ceremony at all, 1-byte lock, fair wakeups (std Mutex can starve threads
  under contention; benchmarks 2025 still show std *slightly* faster
  uncontended throughput, parking_lot up to 5× under contention/starvation
  scenarios). Recommend for `descriptors/stage.rs` ORDER/OPEN_SETS,
  `shadow BUFFERS`, pipeline worker queues; keep std elsewhere. Do **not**
  convert ~300 locks blindly.
- Not recommended: `arc-swap`/`dashmap` deps — TLS caches and striped locks
  already in-tree cover the patterns (see §4 #3).

### 3.3 Hashing: a hand-rolled hasher + 321 SipHash maps still on the hot path

`crates/luna-core/src/hash.rs` (69 lines) is a bespoke multiply-xorshift
`FastHasher` — reinventing `rustc-hash` 2.x (maintained, faster, proven on
exactly these integer/pointer keys) or `foldhash` (hashbrown's default, better
quality for larger keys). Its `write()` hashes remainder bytes one-by-one
(`x*0x9E37…` per byte), so string keys pay per-byte multiplies. Only ~103
`FastMap/FastSet` mentions vs **321 `HashMap<` + 138 `HashSet<`** still on
std SipHash, concentrated in `luna-shader/src/emit/lower.rs` (67 maps, 30 sets —
per-shader translation, i.e. startup/preload hot) and `sites.rs`. Fix: delete
`hash.rs`, alias `FastMap = HashMap<K,V,BuildHasherDefault<rustc_hash::FxHasher>>`
so call sites don't change, then sweep the shader-emit maps. `lower.rs` hash
count is a compile-time-adjacent cost (every translate), not frame cost — but
user-visible as hitch on first draws.

### 3.4 Two Windows binding crates, everywhere

`windows` 0.62 (540 `windows::` uses in luna-gpu) **and** `windows-sys` 0.61
(134 in luna-gpu, 149 in luna-hle, 61 in luna-loader) are both linked by the
same crates. The `windows` crate is notoriously the slowest-compiling dep in a
workspace; carrying two generations doubles that tax and complicates interop
casts (see the vtable-index hack at `byteviews.rs:108`, §4). Pick one per
crate (flat `windows-sys` for function-style FFI, `windows` only where COM
interfaces are actually implemented) and drop the other. Compile-time win is
the prize; runtime neutral.

### 3.5 Structure: 6 traits, god impls, `#[path]` spaghetti

Workspace: 1,341 structs, 344 enums, **6 public traits** (`Converter`,
`ImportResolver`, `Source`, `FreeSink`, `EnvSource`, `TitleAdapter`), 638 impl
blocks, 249 type aliases, 861 `pub fn` (3,276 consts, 1,938 statics). Median function = 9
lines (good), but 192 functions >100 lines, 56 >200, 26 >300, 4 >500
(brace-matched): `valu_op` 797 (`lower/alu.rs:189`), `image` 676
(`lower/tex.rs:235`), `ready` 547 (`rt.rs:25`), `buffer` 516 (`lower/tex.rs:975`).
Longest impls: `impl Module` **3,814 lines** (`bitcode/opt.rs:554`, runs to EOF),
`impl Module` 984 (`bitcode.rs:238`), `impl Shader` 767 (`emit/shader.rs:89`).
This is inherent-impl design: everything is a method on a god struct, so
nothing is independently testable/replaceable and files can't split by
responsibility. `#[path]` includes compound it: `emit/lower.rs` pulls 7 files
(`alu`, `mem`, `tex`, `perm`, `halves`, `intersect`, `rayquery`) by path
instead of a module tree; `descriptors/heap.rs` `#include`s `host.rs`+`stage.rs`
(so `descriptors/host.rs` is heap's child — the naming confusion that broke
`tools/descriptor_locks.rs`); `luna-gpu/src/shader_cache.rs:452-454` includes a
**luna-shader integration-test file** as its own unit test. Replace with real
`mod` trees (`lower/alu.rs` as `#[path]`-free submodule files already exist on
disk — just declare them properly).

### 3.6 Comments: superb SAFETY discipline, decaying module essays

52,728 comment lines (16.5%), 37,841 doc-comment lines (71.8% of comments).
The `// SAFETY:` comments (~1 per unsafe block) and invariant explanations are
the best documentation in the repo — **keep them**. The liability is module
essays that restate sibling essays and rot: `textures/mips.rs:1` is a 227-line
essay (8% of that file), `descriptors/stage.rs:1` 123 lines, `upload/pieces.rs:1`
111, `host/flights.rs:5` 98, plus 77 blocks ≥25 lines in luna-gpu alone.
Move essays to `docs/` (they're architecture docs wearing code comments),
cap module docs at ~15 lines, keep SAFETY/invariant comments in place.
Est. −6,000…−10,000 comment lines in luna-gpu, zero behaviour risk. luna-game
is worst by ratio (25.1%, `hooks.rs` 45% comments).

### 3.7 Unsafe surface (totals, so nobody has to guess)

2,859 `unsafe {` blocks, 192 `unsafe fn`, 140 `unsafe impl`, 270 `transmute`,
4,161 `*const/*mut` mentions, 287 `from_raw`, 12 `MaybeUninit` (exemplary where
used). Clippy flagged real clarity bugs: `pub fn` in `dlss.rs:1289,1299,1311,1335,1590`
dereference raw pointers without being `unsafe fn`. Given `undocumented_unsafe_blocks`
is explicitly allowed in workspace lints (`Cargo.toml:62`), tighten to deny
for `luna-gpu`/`luna-loader` new code. Error types: 124 `Result<_,String>` +
46 `.map_err(|e| e.to_string())` — stringly errors in shader/pipeline paths
(clips `Err`-variant size; `descriptors/stage.rs:1726` clippy: Err very large).

### 3.8 Tests & benchmarks

1,479 `#[test]`s, 48 `#[ignore]`d (mostly honest hardware gates). Inline
`#[cfg(test)] mod` ≈32k lines (10.1%) + 15 test-named src files = 13,385 lines
(`opt/tests.rs` 5,211 alone) + `tests/` dirs (luna-shader 1,250). Test volume
is justified by invariant density; placement (trailing 1,500-line mods inside
prod files) is the problem — sibling `tests.rs` files (pattern exists:
`descriptors/read_tests.rs`, `list/wait_tests.rs`) fix navigation for 0 LOC.
**Benchmarks: none.** No `benches/`, no criterion, 12 `fn bench*` ad-hoc
(broken `descriptor_locks.rs`, `console_insn.rs:922` bench-as-test). The
project once had per-module synthetic A/B bench fns across 15 gpu modules —
deleted as dead in `2931f07f` (1,156 lines) rather than wired into CI, which
is exactly backwards for the stated FPS goal. For a
30→60 FPS project this is the process hole: the README's "+12% median FPS"
(`README.md:107`) is not reproducible from the tree. Add criterion benches for
the 4 kernels that matter (shader translate+opt, descriptor stage/bind,
texture detile, bcpack decode) before any §4/§5 perf item can be claimed.

## 4. `crates/luna-gpu` (159,960 lines, 148 files) — deep dive

Top 11 files = 37% of crate (`draw.rs` 9,028; `shadow.rs` 6,431;
`descriptors/host.rs` 6,192; `host.rs` 6,161; `rt.rs` 5,330;
`textures/events.rs` 4,977; `pipeline/make.rs` 4,922; `resource.rs` 4,753;
`list.rs` 4,090; `host/list.rs` 3,878; `upload/heapfeed.rs` 3,438).
Diagnostics-only modules = 6,715 lines (11 files gated
`#[cfg(feature="diagnostics")]`, but 1,689 cfg-mentions are woven through prod
files and 69 lines carry `allow(dead_code)` — 42 of them
`cfg_attr(not(feature="diagnostics"), allow(dead_code))` — keeping diagnostics
fns compiled in release (§13.3 traces what still runs). God-module SRP failures, hot-path allocs and D3D12 spec
risks are itemised in the table below (file:line evidence; FPS = recording-thread
CPU unless stated). The crate's blob scoping (PR #376) is correct — keep (§11).

| # | Finding | Evidence | Fix | ΔLOC | Risk |
|---|---|---|---|---|---|
| G1 | Range subtraction implemented twice; value-owned API forces clones on shadow hot path | `shadow.rs:737` allocates+sorts from owned `Vec`; `busy` Vec re-collected per refresh (`:3045`) then cloned into `outside(…)` at `:3057,3064` (diagnostics), `:3069` (finals-touch), and **per-range in prod** `:3365`; allocation-free twin `upload/heapfeed.rs:992-1104` hand-rolls a 118-line smallvec+iterator | One lazy `gaps(from,to,skip:&[..])` in `regions.rs` + TLS scratch stack array (pattern proven at `heapfeed.rs:997`) | −120 net | Low-med (preserve sort contract) — **best FPS/LOC in the crate**; est. 0.1–0.5% frame CPU in streaming scenes |
| G2 | `dynamic()` slot search is O(slots) under the heap lock, worst-case whole-ring scan holding the lock | `descriptors/host.rs:1069-1115`, `free_run` `:6108-6125` over `taken:&[bool]` | `Vec<u64>` bitset freelist, 64 slots/word; reuse `free_run_tests` as oracle | +30/−20 | Med (wrap semantics; tests exist) |
| G3 | Every uncached shadow `find` = global `RwLock<BTreeMap>` read; any mutation bumps `OPENED` invalidating all TLS kept-answers (4/thread) | `shadow.rs:3642-3656`, `KEPT_ANSWERS:3724` | 256-entry direct-mapped TLS cache keyed `(addr,len)` validated by generation (generalise `Kept` at `:3679`); BTreeMap stays as backstop | +60 | Med (generation semantics exact) — biggest streaming-scene win |
| G4 | Descriptor striping hashed mode exists but default is 64 low-bit locks (slots 0,64,128 alias); env re-read per heap creation | `descriptors/host/stripes.rs:35-37`, `descriptors/host.rs:547-550` | Default = mode 1 (1,024 hashed); cache env in `OnceLock` | −10, −8B/slot heap mem | Low (code+tests exist) |
| G5 | Heap construction churns per-slot `Vec<Mutex>`×2 + 3 atomic arrays (~48 MB churn at 1M slots) | `descriptors/host.rs:562-597` (incl. duplicate-purpose `null_kind`/`view_null_sig` `:567,570`) | Single `Box<[…]>` allocations now; sparse map only for written slots later | −40 now | Med |
| G6 | `release()` does ~12 lock/unlock cycles per list recycle; `own_use` linear scan + Arc clone; `own_back` allocs barrier Vec per close | `host/list.rs:1832,1882-1946`, `:2109-2117`, `:2135` | Batch under one lock acquisition; per-list state type (§G9) | −80… | Med |
| G7 | Prelude per-submission: 3×`Vec::new` + collect + linear dedup scans | `host/list.rs:2279-2304` | Scratch buffers on `HostList` (reuse pattern `Scratch:692` already in file) | −40 | Low |
| G8 | `Instant::now()` per heapfeed announcement (unconditional) | `upload/heapfeed.rs:1176,1206` | Diagnostics-gate the timing | −2 QPC/announce | Low |
| G9 | **D3D12 spec risk:** enhanced vs legacy barriers segregated by convention on identical `Arc<HostTexture>` type; unbracketed layer reads assume GENERIC_READ/COPY_SOURCE | `barriers.rs:31-61`, `host/list.rs:2123-2144` | Distinct `LayerTexture` wrapper type; GBV soak test for unbracketed reads before calling it safe | +80 (types) | Med — correctness, not perf; do regardless |
| G10 | Boilerplate ×N: COM null-desc guard ×5 identical + ×4 near; `D3DCompile` ×9; root-sig literals ×6; EVER/LAST delta ×4; draw-tail ×3 | `list.rs:837`, `pipeline.rs:859…`, `host/list.rs:308`, `rt.rs:3842`, `draw.rs:5779…` | Helpers/macros per pattern, one PR each | −250…−350 | Low each |
| G11 | `COPY_MEMO` subsystem (~210 lines, default-off, unproven benefit) + `HEAP_CHECK` follow apparatus (~600 lines in prod file) | `descriptors/host.rs:2831-3038`, `upload/heapfeed.rs:1565-2200` | Measure or delete; move diagnostics apparatus behind `#[cfg]` | −800 or keep-with-data | Med (needs A/B) |
| G12 | Blob/manifest key hygiene split-brain: `key_of_described` hashes without length prefixes + hex-String-then-truncate; `retain()` dual bookkeeping can desync byte accounting | `pipeline/make.rs:382-397`, `blobs.rs:143-162,430-437` | `[u8;32]` digest keys, length-prefix everywhere, store size in map value; version the key format | −30…−60 | Low-med (persisted format — version it) |
| G13 | `prepare_host()` mutates process env (`set_var VKD3D_CONFIG`) on a prose safety argument | `pipeline/blobs.rs:347-350` | `debug_assert!` ordering (pre-device, pre-spawn) | +3 | Low |

Landing order (each = own PR with issue + A/B per AGENTS.md): G4 → G1 → G2 →
G3 → G10/G11 (mechanical) → env registry (§3.1) → G9 → G5/G12 (versioned).
**Collision warning:** the concurrent agent is currently editing 22 files in
this crate (incl. `shadow.rs` −636 lines uncommitted) — sequence after it lands.

## 5. `crates/luna-shader` (64,291 lines, 62 src files) + cache keying

Size map: `emit/lower.rs` **10,008** (+ `#[path]` children `alu` 2,644 / `mem` 1,946 /
`tex` 1,811 / `perm` 930 / `tests` 1,130) · `bitcode/opt.rs` 4,370 +
`guarded_facts.rs` 579 · `sites.rs` 3,109 · `structure.rs` 2,430 · `resource.rs`
2,408 · `ir.rs` 2,158 · `bitcode.rs` 1,674 · `sites/table.rs` 1,610 (data) ·
`shader.rs` 1,570 · `emit/mod.rs` 1,263 (32% comments) · `gfx10/opcodes.rs` 1,315
(generated from Mesa's `aco_opcodes.py`). Test ratio is healthy (opt tests 5,211 ≈
1.05× opt prod, reference-model stress tests, random-module digest oracle) —
placement, not quantity, is the problem (S3 below).

| # | Finding | Evidence | Fix | ΔLOC | Risk |
|---|---|---|---|---|---|
| S1 | **9 of 10 `with_*` thread-local wrappers are not panic-safe.** Only `with_split_joins` uses a Drop guard (with test). Bare set/restore in `with_made`, `with_console_branches`, `with_local_waves*`, `with_lists`, `with_quad_mask`, … **Pass-2 correction:** shader workers do *not* catch panics (bare calls `pipeline/make.rs:2596,2980`) — a lowering panic kills the worker and, inside `Pending::make`, never sets `done`: title thread hangs forever. (Stuck-flag-on-reused-thread remains a hazard for any future catching caller.) 35 `unreachable!()` in the lower family are panic sources. **New P0.** | `lower.rs:2618-2750`, `ir.rs:786`, guard at `lower.rs:1415-1424` | `with_flag(LocalKey<Cell<bool>>, bool, f)` Drop-guard helper **plus** catch-and-refuse (`Unsupported`) in both worker loops | −120 | Low |
| S2 | `CompileTarget` snapshots globals while translation reads live atomics — **pass-2 verdict: not live in the Run path** (every snapshot probes/`host()`s first; setters run inside `create()` before `Ok`). Residuals: redundant live-wave32 key byte (dual truth), probe `Once` consumed on `None`, probe depends on `shader_replace::open()` ordering. See §13.1. | `target.rs:29-55`, `shader_cache.rs:50-73,109`, `device.rs:666-754` | Delete redundant byte; assert `open()` before probe; long-term thread target through `Parts` | −5…−300/+200 | Low (was Med) |
| S3 | `sources()` embeds test files (393 KB: `opt/tests.rs` 216 KB, `buffer_tests.rs` 117 KB, `lower/tests.rs` 50 KB, `load_tests.rs` 10 KB) — **any test edit invalidates every shader cache entry**. Exclusion is a fragile first-line string match (`"// The entries of "`): a code file with that header is silently excluded → stale reuse (correctness); a data file missing it → whole-cache bust. Embedded total 46 files / 2,478,608 B. ADR‑0003's "structurally impossible" overclaims. | `build.rs:13,42,61-65`, `lib.rs:42`, `tests/sources.rs:43-57` | Build-time **digest** (§10.2) + path-based exclusion (`emit/by_hash/*.rs`, `sites/table.rs`, `*tests.rs`); header becomes documentation only | −393 KB binary | Low |
| S4 | Dead OPT pass: `elide_masked_selects` (304 lines, `#[allow(dead_code)]`, zero call sites) + helper `is_pure_lane_scalar_op` (~50). Its named test actually exercises the successor path → false coverage | `opt.rs:746-1104`, `optimise():569-571`, `opt/tests.rs:498` | Delete after digest-benchmark check (`opt/tests.rs:868-892`) | −350 prod, ~−100 test | Low |
| S5 | `by_hash` rules re-hash the **full container ≥10× per translation** (BLAKE3 each); one program's treatment spans up to 5 files / 14 data files / 9 linear lists; three key spaces (CODE len+FNV, TABLE DXIL-blake3 prefix, container blake3) must be preserved verbatim or every key changes | `by_hash.rs:429-432,118-124,455-539`, `mod.rs:556,582-696,1089`, `shader_cache.rs:111` | Compute one `ProgramSpec` once in `emit()`, carry in ctx (with S9); collapse 3 `Entered*` guard types | −300…−450 net, −~9 hashes/form | Med-High (bump `rules_for` tags) |
| S6 | OPT perf: dominator tree rebuilt every round (×4), `resolve()` chains without path compression (quadratic in fold-chain length), depth-8 bound recursions unmemoised (~3⁸/query worst case), `InstSet::clear()` full fill per block | `opt.rs:486-494,556-611,1105-1183,2149,2270,340-345` | Path compression in final remap (~15 L) + per-round memo keyed `(V,depth)` (+~50); gate on the ignored release benchmark — run it, don't merge on intuition | +50…+100 | Medium |
| S7 | OPT correctness rests on name/attr heuristics, no execution proof: `FIXED` aliasing (no buffer stores ⇒ **every** buffer read hoisted — the one assumption to verify against `shader.rs` view kinds), `effect()` trusts lowering attrs, `canonical_cmp` float-opposite symmetry via `15−p` | `opt.rs:37-46,2830-2866,535-552,400-448` | Verification pass + table-driven assert vs `bitcode.rs` pred consts; tests only | — | — (miscompile class) |
| S8 | `lower.rs` monolith: 203 `inst.name()` string dispatches, 197 `starts_with(`; f32/f16 unary-opcode tables duplicated (rsq/sqrt/log/exp/…) | `alu.rs:662-671,1733-1742`, `valu_op` 935 L, `image` 814 L | Suffix-stripped table (−40…−80, Low); split families into child modules. **Not** a typed-opcode-enum big-bang (LOC-neutral, touches everything, High risk) | −150…−300 incremental | Med |
| S9 | 21 `thread_local!` blocks bypass the existing `Parts` ctx; flags must persist across form retries (nesting is load-bearing) | `lower.rs:97-108,2599-2755`, `by_hash.rs:183` (`current_hash()` exists yet unused by callers) | Phased: S1 helper → `ProgramSpec` TLS → maybe flags onto `Lower`. Not one PR | −250…−450 (with S5) | High if rushed |
| S10 | Cache-input copy: `[...parts, container].concat()` copies the whole container per translation; `luna-pipeline` hit path is `is_file()` only (no fsync/integrity — mitigated by downstream decode-validate) | `shader_cache.rs:166`, `cache.rs:54-58,91-103` | Stream hash prefix into `CacheKey` (API takes parts); document "advisory cache" or add size check | −alloc/container | Low-Med |

Modern-Rust verdict for this crate: already idiomatic (let-else, exhaustive
destructuring in key feeders — keep, it's what prevents S2-class drift,
`OnceLock` caches, zero macros). Do S1/S3/S6; don't introduce macros for the
`Entered*` guards or opcode enums, don't sort the ≤51-entry hash lists
(linear `contains` is fine against BLAKE3 costs), don't replace `InstSet`
with allocating keys. Comments here are mostly load-bearing (by_hash tables
are the audit trail for exceptions — `whole.rs` 86% comments is *correct*);
safe trim ≈300–600 lines only. Wave handling is genuinely adaptive on the
translator side (`HOST_MAX_WAVE`, 5 wave64-on-wave32 `Rule` forms) — the
replacement HLSL is not (§8, F12). No provably dead hashes found; add a
duplicate-hash test for `sites::TABLE` (first-match `find` would silently
shadow) and an out-of-tree corpus liveness check.

## 6. `luna-hle` / `luna-loader` / `luna-formats` / `luna-game` / `luna-core` / `luna-pe` / `apps/luna`

### 6.1 God files & concentration
`modules/gameinput/` = 12,383 lines + `gameinput.rs` 1,992 = **14,375 (27% of luna-hle)**
for one API area. Worst files: `gameinput/mouse.rs` **5,387** (bindings+profiles+INI
R/W+RawInput+window routing+poll in one file; 3,457 prod / 1,930 test),
`gameinput/playstation.rs` 2,845, `audio.rs` 2,618, `dstorage.rs` 2,586,
`xasync.rs` 2,328, `xmem.rs`
2,277. Settings sprawl: `luna-hle/src/settings*` 7,243 lines + `luna-game/settings.rs`
569 + `luna-core/title.rs` 200 ≈ **8,000 lines across three crates**, with options
bound in three places (env reads in `mouse.rs:1051-1064`, a 24-entry table in
`settings/extra.rs:44-173`, the game catalog's `env: Some(…)` at
`luna-game/settings.rs:140+`). Split `mouse.rs` → `bindings/profiles/capture/poll`
(bcpack's sibling-tests model, §6.5) and put settings schema in exactly one crate.

### 6.2 Env sprawl, part II (adds to §3.1)
Union of normalised suffixes in hle+loader+core+formats+game ≈ **91 distinct**;
each accepts **three** prefixes: `LUNA_`, `LARP_`, and an undocumented legacy
**`DARNER_*`** at 9 sites bypassing `brand` entirely (`modules/mod.rs:82`,
`dstorage.rs:237,611`, `mouse.rs:43,1052,1058,1061,1064`, `theme.rs:62`) —
effective accepted names ≈190. Bool parsing exists in **≥5 dialects** (canonical
`switch::said` unknown→On+warn; `config::parse_bool_*` unknown→default — duplicated
inside luna-core itself; `audio::env_switch_on` any-non-off→on silent;
`playstation::parse_flag` reads raw `std::env::var` so `LUNA_` is invisible;
`mapmouse::var_is`; `mod::trainer_said` only `"1"`). Registry fix (§10) must audit
each site's current unknown-value semantics (existing `switch.rs` tests are the spec).

### 6.3 Thread model & polling (real FPS-adjacent waste)
- **SDL thread ticks at 1 ms forever** (`sdl.rs:45,425-428`): 1,000 wakeups/sec
  including idle/no-pads. Events are disabled so polling is forced — raise to
  ≤8 ms (hub poll parity) after latency A/B.
- **Two GameInput threads both sleep-poll 8 ms** (`gameinput.rs:895-922`); the
  rumble thread only swaps atomics — make it Condvar-driven, merge the threads.
- **APU/DSP disconnect waits busy-spin `yield_now()` up to 5 s on the title's
  thread**, then deliberately leak the connection (`apu.rs:407-413,410`,
  `dsp.rs:311-316,319`). Replace with Condvar wait; keep leak-on-timeout explicit.
- **xasync spawns a fresh OS thread per delayed callback / work item /
  termination batch / cancel** (`xasync.rs:185,469,676,1159`) despite existing
  serialized-port workers (`:292-306`) and an unbounded overflow pool (`:389-393`).
  Route through the ports; ordering semantics are test-covered (`:1500-2328`).
- Correct patterns to copy: DStorage/APU/DSP Condvar+mpsc blocking, XMA
  `park_timeout(2ms)` with reused Vec, gated `waits.rs` spin (off by default).

### 6.4 Duplication & layering
- **APU≡DSP near-clones:** identical `asynchronous()`, `workers()` mpsc pools,
  priority raise, `unsafe impl Send for Job`, spin waits (~80–100 dup lines each).
  One shared audio-worker module in luna-hle.
- Lock-poison idiom in hle: 132 inline sites **plus** 8 hand-rolled helpers
  (`mapmouse.rs:185`, `audio.rs:51`, `gameinput.rs:841`, …) **plus** 22 plain
  `.lock().unwrap()` — three spellings, same helper (§3.2 fix covers all).
- **Layering inversion:** `ps5_rumble.rs` (145) + `vehicle_notch.rs` (315) are
  title/DualSense detours living in generic `luna-loader`, called only from
  hle `playstation.rs:224,642`. Move to `hle/gameinput/` via loader's pub detour API.
- `luna-hle/lib.rs:47-77` re-exports ~25 `luna_gpu::*` items — hle is a façade
  for gpu; apps should import gpu directly. Missing `module()` registrations:
  13/30 `pub mod`s in `modules/mod.rs` have none (registration via 3 mechanisms).
- Build hash `b99f876b…` duplicated in ≥4 files (`loader/hooks.rs:7`,
  `hle/vehicle.rs:36`, `game/lib.rs:48`, `game/hooks.rs:1344`, + apps) though
  `luna-game` owns build identities by charter. One const, one home.
- Name collision: `hle/.../gameinput/playstation.rs` (HID pads) vs
  `game/prompts/playstation.rs` (glyphs). Rename one.

### 6.5 Errors, unsafe, dead code (these crates)
- **Four error styles:** luna-pe thiserror (exemplary; wart: `Malformed(String)`
  via `e.to_string()` at `lib.rs:30` discards source — use `#[from]`),
  luna-loader hybrid anyhow-inside/thiserror-outside (undocumented policy —
  document it or pick one), luna-hle **stringly** (`Result<_,String>` ×10 in
  `mouse.rs:1295-1900`, HRESULT consts redefined per module), luna-formats
  **three styles in one dep-free crate** (`bcpack`/`xma` identical manual
  `Error(&'static str)` dup; `texture::Error` has *no Display impl at all*;
  `gfx` returns `Option` everywhere). Unify formats under one thiserror type (−~30).
- Unsafe: hle 868 matching lines, loader 297; **file-wide
  `#![allow(clippy::not_unsafe_ptr_arg_deref)]` in ~25 HLE files** — 553
  `extern "system" fn` signatures are safe fns derefing raw title pointers;
  contract lives in prose. Inline asm `gs:[0x58]` TLS reads duplicated in 4
  loader files (`threads.rs:310`, `crash.rs:613`, `replay.rs:89`, `tls_watch.rs:182`).
  Counter-keepers: luna-pe **zero unsafe**, formats 20 lines.
- Prod unwrap risk is ~4× smaller than raw counts (83 prod / 375 test unwrap)
  but real: `texture.rs:735,748` expects on the texture hot path (invariant at
  `offset():716`, two calls away), `after.rs:47` expect inside asm callback.
- **Dead:** `luna-game/src/dof.rs` (208 lines) declares itself dead
  ("there is none yet", zero callers) — delete or gate. `early_pipelines` txt (§2.5).
  **Data provenance:** `bcpack-tables.bin` (78 KB, live, `include_bytes!`) has
  **no generator/checksum in repo** — add regen+blake3 test. `subrender_table.rs:1`
  admits a scan script that isn't in the tree. And `bcpack.rs:44`:
  `IDENTITY` embeds the **70,375-byte bcpack.rs source itself** (+`BUILTIN`) into
  the binary purely for cache hashing at `store.rs:215` — same disease as §5's
  `sources()`, same cure (32-byte digest const; comment edits currently bust the
  whole texture store). luna-game `hooks.rs` is 45% comments (1,008/2,240).
- `luna-hle` dev-depends on `luna-game` to test settings catalogs — the settings
  seam is in the wrong layer (should test via `TitleAdapter` in core, §6.1).
  `luna-formats/lib.rs:3-6` doc still says codecs are "Planned" (implemented).
  `luna-pe` has two PE parsers (`object`-based `image.rs` + hand math in
  `layout.rs` used by loader patching) — drift risk (§10: one parser).

### 6.6 `apps/luna` (15,817 lines incl. build scripts) — test deserts in the riskiest files
92 `#[test]`s. **Zero-test files:** `copyback.rs` (593 L, 24 unsafe blocks),
`pieces.rs` (534, 19), `subrender.rs` (813, 27, SAFETY ratio only 56%),
`hud_virtual.rs` (209, 9), `census.rs` (124; silently drops walk errors `:37`,
opens each file twice `:40,43`), `inspect.rs` (153, no module doc),
`shader.rs` (236) — 2,662 untested lines. Near-zero: `mips.rs` 2 tests/2,754 L,
`heap_events.rs` 2/1,693, `hooks.rs` 8/3,074 (31 pub hook installers + dozens of
`static AtomicUsize` originals — split by subsystem, 0 net LOC). `run()` is a
~300-line god function (`run.rs:7-309`) ending in a 35-call hook cascade mixing
fallible and failure-swallowing installers. Exemplary counter-examples:
`ziplogs.rs` (22 tests; but hand-rolled ZIP+CRC32 stored-entry writer
`:300-519` — `zip` crate over existing `zlib-rs` nets ≈−80 and compresses),
`mods.rs` (19). `build.rs` ignores `CARGO_TARGET_DIR` (hardcodes
`repo/target/shader-replace:153`; honour the env var), mtime staleness is
clock-fragile (§8), thread pool masks poison with `lock().unwrap()` (`:232`).

## 7. `luna-pipeline` + `luna-tracy`

`luna-pipeline` (360 lines) is the model crate: single-flight coalescing +
atomic publish (`cache.rs:50-104`), proper tests for the race cases. Reuse its
`Flight` pattern instead of per-crate reinventions. `luna-tracy` (522 lines,
12 `macro_rules!` pairs for on/off builds) is justified — one crate owns the
`zone!` surface; keep. Note both are ≈880 lines combined of the 319k; the bloat is not here.

## 8. Vendored code & replacement shaders

**Vendored (14,651 lines tracked as source):** `d3d12ma/D3D12MemAlloc.cpp`
(10,698) + `.h` (3,693) — AMD's D3D12MA, compiled via `cc` in
`crates/luna-gpu/build.rs` with a 216-line hand-written `shim.cpp`;
`src/nis/NIS_Scaler.h` (1,053) + `NIS_Main.hlsl`, embedded via `include_str!`
and runtime-compiled (`sharpen.rs`). Options, honestly traded:
- **Keep D3D12MA vendored** (reference implementation, MIT, battle-tested) but
  track upstream via submodule/vendor-branch so updates aren't manual 14k-line
  diffs; pin the version in `NOTICES.txt` with an update cadence.
- **`gpu-allocator` crate (0.28.x, pure Rust, D3D12 backend exists)** replaces
  the C++ entirely (−14.4k tracked lines, −`cc` build dep) at the cost of a
  less-proven allocator on your exact driver matrix. Worth a spike branch with
  VRAM/fragmentation A/B; not a blind swap.
- NIS scaler: it's a fixed upscaler kernel; if §8's FG consolidation keeps
  FSR/NIS as the non-DLSS path, keep the header; else delete with `sharpen.rs`
  consolidation below.

**Replacement shaders (634k lines, 46.2 MB, 87 `.hlsl` + sidecars):** classified
by header — **85.4% machine-generated** (55 files, dxil-spirv → SPIRV-Cross →
HLSL, hand-edited after), ~6.6% other decompiled translations, **only ~2.5%
hand-written** (11 files, 16k lines). They compile via `apps/luna/build.rs`
(mtime-incremental, 4-way pool). They are **not line-reviewable** and should not
be: review burden belongs on (a) the build/loader contract
(`shaders/replace/README.md`, `shader_replace.rs`), (b) per-hash DXIL
before/after on change, (c) shared helpers. Process defects, worst first:
**(1) No regeneration script exists** — provenance is a manual runbook
(`README.md:52-57,262-274`); when the translator changes, 634k derived lines
age silently and failure surfaces only as runtime refusal logging. Check in a
dxil-spirv/SPIRV-Cross regen script + an interface-drift test for the 10
programs that have both by-hash rules and replacements (their rules are
load-bearing for the binding interface — do not delete as "redundant").
**(2) Every shader compiles twice** (1M + 2M heap variants, ~176 dxc jobs cold,
~1 GB peak) and incrementality is all-or-nothing: touching any `.hlsli`
anywhere rebuilds everything (`newest_include:166-167` vs per-file deps;
`trace_shadow_rays.hlsli` is included by only 5 files). Per-file dep tracking
is a large pure build-time win. **(3)** mtime staleness + output-dir rerun
trigger (documented double-run hack, `build.rs:22-26`) + ignoring
`CARGO_TARGET_DIR` — content-hash inputs instead. **(4) Wave lock-in:** 68
files hardcode `[WaveSize(32)]`, zero `[WaveSize(64)]`, while the translator
adapts dynamically — fine on NVIDIA, a baked-in assumption if wave64/AMD is a
target (fix = build variant like `heap-2097152`, not hand edits). **(5)** 6,678
literal `2097151` clamps coexist with layout macros — verify `t253` allocation
in luna-gpu; macro-ize at regen time, never by hand-editing generated files.
The model to copy is `trace_shadow_rays.hlsli` (686 lines shared by 5 programs
with documented diffs); the big RTShadowTrace families are SSA-renumbered
per decompilation (Jaccard 0.01–0.02) so textual dedup is *not* available —
a shared declaration-boilerplate include saves only ~0.4–1.1%. Repo-size note:
46 MB of HLSL in git history is permanent; keep HLSL as the auditable source
(no compiled `.dxil` alongside — AGENTS.md bans binaries).

**FG/upscaler sprawl (12,065 lines):** `dlss.rs` 1,986 + `dlssfg.rs` 2,865 +
`slfg.rs` 1,304 (+`abi` 803) + `mfg.rs` 1,159 + `mvfg.rs` 674 + `fsr.rs` 554 +
`fsrfg.rs` 380 + `ffx.rs` 438 + `sharpen.rs` 1,320 + `reflex.rs` 582. Four FG
implementations (Streamline `dlssfg`, own `slfg`, `mfg`, `mvfg`/`fsrfg`) plus
two upscalers. At ~30 FPS base, FG multiplies artifacts on a shaky frame; the
engineering priority is base FPS (§4). **Decision needed:** keep one FG path
per vendor (Streamline on NVIDIA, FSR-FG on AMD) and delete/freeze the rest
(−6,000…−8,000 lines), or document why each survives with its own env surface
(`FG_BACKEND`, `MFG_UNLOCKER`, `SL_*`, `MVFG_OFF`, `FG_HUDLESS`, `FG_PACE_MADE`…).
Also: replacement HLSL for MVFG is embedded as a string (`mvfg.rs: include_str!`)
while replace-shaders compile at build time — two shader strategies; unify on
build-time dxc.

## 9. Build, CI, tools, docs, launchers, locales

**Build graph.** `cargo check --workspace --all-targets` ✅ (8s warm);
clippy ✅-ish (73 warning lines, §3.7). Real costs: dual windows crates (§3.4),
`luna-shader/build.rs` embedding 2.48 MB of `include_str!` (compile/link tax on
every luna-shader rebuild — §5 fix removes it), dxc-at-build for 87 shaders
(§8), `cc` C++17 for D3D12MA. `rust-toolchain.toml` pins 1.98.1 vs
workspace `rust-version = 1.88` (10 minors apart; the 1.88 MSRV is never
CI-tested — CI floats `@stable` and README tells users to override the pin to
`stable`). Pick one story: raise MSRV to the pin or add an MSRV job. Profiles `diag`/`tracy`
inherit release without `debug=false` care — fine, but `debug="line-tables-only"`
+ thin-LTO is the shipping config; document expected binary size so regressions
are visible. `Cargo.lock` (22 KB, ~90 pkgs) is sane — the dependency surface is
not the problem; the *duplicated internal* surface is.

**CI (`.github/workflows/ci.yml`, 177 lines).** Strengths: hygiene job
(binary guard, Trojan-Source scan, LF check, locale JSON validation), PR #376
test as a named step, docs-only fast path. Gaps: **no `cargo fmt --check`, no
clippy gate** (hence §2.7/§3.7 drift), no bench regression job, inline Python
heredocs in YAML (untestable, unlintable — move to `tools/` scripts with
tests), `fetch-depth: 0` everywhere (slow/history-hungry; only the binary-guard
diff needs base..head), triggers reference `amd-test`/`linux-test` branches and
a `linux/` dir that don't exist in this tree (guarded no-ops — delete or
restore), serial `cargo test` (adopt `cargo-nextest` + `sccache` with GHA cache;
typical 2–4× on test wall-time). The supply-chain Python is good policy trapped
in the wrong file. Further: **actions unpinned** (`checkout@v4`,
`dtolnay/rust-toolchain@stable`, `rust-cache@v2` — ironic under the repo's own
`goal:security-ci`), **no `timeout-minutes`** (6 h defaults), **no
`dependabot.yml`/`cargo-deny`**, Python test suites (68 tests) and
`tools/audio-tests` never run anywhere, locale *key-parity* unchecked on the
docs-only fast path (syntax only), redundant compiles (test → re-test →
check-diagnostics → test-shader-diagnostics → release+LTO; `tracy`/`aftermath`
features and both extra profiles never built in CI), and **no release workflow
at all** — FULL/UPDATE zips + `configure.cmd`/`series-*.cmd`/`launch.ps1`
referenced 37+/29+/14+/16× in docs have no generator in-repo; releases are
irreproducible from source. Add a tag-triggered `release.yml`. Also stale:
`tools/audio-tests/Cargo.lock` still names `larp-formats` (regenerate or delete
with the tool, §2.4); `.gitignore` is 3 lines — add `descriptor_locks.exe`,
`__pycache__/`, `*.report.json`, `*.log`, `game-dir.txt`.

**Tools.** `tools/measure/` — producer missing (§2.4). `tools/frame-report/`
(175-line Python + tests) — keep if used, else fold into `measure`. `tools/audio-tests/`
— separate workspace that `#[path]`-includes `luna-hle`'s audio module and
**`compile_error!`s on Windows** telling you to run the luna-hle tests instead
(`src/lib.rs:6`); the primary platform is exactly where it can't run — fold
into `luna-hle` tests with `cfg` stubs or delete. `tools/descriptor_locks.rs` —
broken path (§2.4); fix the one path segment and keep (it's the only bench-like
tool in the tree) or delete.

**Docs.** `README.md` (180 lines) mixes user setup with a 20-line release
changelog + per-issue war stories (`README.md:99-112`) — move changelog to
`docs/releases.md` (exists, 50 lines) and keep README as setup+links. `docs/environment-variables.md`
(49 KB) vs code: §3.1 census drift. `docs/launchers/` 6×~62-line near-clones
(S/X × KBM/Xbox/PS differ in ~6 lines each) → one parameterised launcher +
thin shims (−300 lines, one place to fix the UTF-8 game-dir dance), and fix
`bin\larp.exe`→`bin\luna.exe` (§2.3). ADRs 0001–0004 are good format; 0002/0003
decisions not yet true in code (§2.2, §5) — either finish them or amend with
status. AGENTS.md/CONTRIBUTING.md/PR template: sweep per §2.3.

**Locales — the clean corner.** 11 files × 498 message keys, exact key parity,
enforced by `luna-core/build.rs` validation (duplicate-tag/key checks, key-shape
rules). Keep the discipline; only the hand-rolled JSON parser behind it is the
problem (§2/§5: replace 279 lines with `serde_json` build-dep + derive —
`serde` is the one dependency worth adding there).

## 10. Target architecture (what "clean" looks like, concretely)

```
apps/luna ──> luna-hle ──> luna-gpu ──> luna-shader, luna-formats, luna-pipeline
    │            │             │                │
    └────> luna-game ─────────┴──> luna-loader ─┘   luna-core (brand/config/switches/hash-alias)
```
(≈ today's graph, ADR‑0004 — keep it; the problem is intra-crate, not inter-crate.)

1. **`luna-core` becomes the only place for:** brand consts (done), env registry
   (§3.1: `Switches` struct, one parse at startup, generated docs), lock-ext
   trait (§3.2), hash aliases (`rustc-hash`, §3.3). `luna-shader` depends on
   `luna-core` (no cycle: core depends on nothing internal). Delete
   `luna-shader`'s private env fns and `hash.rs` bespoke hasher.
2. **Cache keys stop embedding source text.** `luna-shader/build.rs` computes a
   blake3 digest of normalised translator sources (+ `CompileTarget` inputs)
   at build time and emits `pub const BUILD_DIGEST: [u8;32]`; `sources()` (text)
   is deleted. Excludes test files by construction (digest input = non-test
   modules list), immune to CRLF (§2.1), −2.48 MB binary / link tax, no
   per-process 2.48 MB re-hash. `pipeline/manifest.rs` + `shader_cache.rs`
   consume the digest. The `tests/sources.rs` oracle becomes a digest-input
   listing test (or is deleted — build.rs is the oracle now).
3. **luna-gpu splits along existing seams** (no behaviour change): `draw.rs` →
   `draw/{record,rect,diag}.rs`; `shadow.rs` → `shadow/{cache,refresh,report}.rs`;
   `host.rs` → submission vs lifecycle/reporting; `descriptors/host.rs` →
   heap-construction vs bind-path. Each god file already contains its seams as
   section comments/statics clusters. Target: no file >2,500 lines.
4. **FG consolidation decision** (§8): one path per vendor, rest deleted.
5. **Module trees, not `#[path]`**: declare `lower/{alu,mem,tex,perm}.rs`,
   `descriptors/{host,stage}.rs` as real submodules; sibling `tests.rs` files
   replace trailing mega-mods (§3.8).
6. **Benches in-tree** (criterion): translate+opt, stage/bind, detile, bcpack —
   gate §4/§5 claims on them.

## 11. Keepers — do not "clean up" these

- PR #376 PSO blob scoping (`pipeline/blobs.rs:167-175`) + its CI-named test.
- `luna-pipeline` cache (single-flight, atomic publish, race tests).
- `shader_cache.rs` decode bounds (`Vec::with_capacity(n.min(256))`,
  slot-range filters) — hand-rolled but careful; only the key input changes (§5).
- mimalloc rationale in `apps/luna/src/main.rs` (documented tradeoffs; web-check:
  mimalloc remains the right latency-sensitive default in 2026 — keep).
- SAFETY comments, locale parity enforcement, `TitleAdapter` inversion
  (ADR‑0004), checked-math discipline in `resource.rs`.
- bcpack heuristic tables-as-data (with the §6.5 generator/checksum test added).

## 12. Sequenced roadmap (each step = own PR, own A/B, per AGENTS.md)

| Phase | Work | Est. ΔLOC | Risk | Verify |
|---|---|---|---|---|
| 0 | fmt commit; `.gitattributes` paths (+locales LF); CODEOWNERS fix; rename sweep (`-p luna`, launchers, templates); phantom-var doc fix (12 vars); fix-or-delete the 3 broken tools; orphan txt + dead `dof.rs` out of `src/`; policy fail-open fix (§13.2, +3 lines) | −600 (net, mostly docs/data) | Low | `cargo fmt --check`, launcher smoke, grep denylist |
| 1 | **S1 `with_flag` + worker catch-and-refuse (§5/§13.1)**; RIP-relative relocation fix (§13.2, 3 lines); fence `DuplicateHandle` (§13.3 H5); cache-I/O fallback (§13.1 F7); env registry (§3.1/§6.2) + LockExt (§3.2) + rustc-hash alias (§3.3); bcpack digest-not-source (§6.5) | −800…−1,100 | Med (default-matrix diff test per var) | var-matrix test vs old parsers; panic-in-wrapper test (pattern exists: `buffer_tests.rs:1727`); unwritable-cache smoke |
| 2 | G4 stripes default → G1 gaps → G2 bitset → G3 shadow TLS cache (after concurrent agent lands); SDL 1ms tick + gameinput thread merge + xasync spawn routing (§6.3, latency A/B); **present semantics H1–H3** (HRESULT backoff/recreate, tearing re-eval on monitor change, frame-counter poll fix H2) | −200, +150 | Med each | benches (§3.8) + PresentMon A/B; `free_run_tests` oracle; GBV soak for H6/G9 |
| 3 | `sources()` → build-time digest + path exclusion (S3); delete dead `elide_masked_selects` (S4, digest-checked); serde_json in luna-core build.rs; apps build.rs per-file dxc deps + content hashes (F11) | −800, binary −2.48 MB | Med (cache version bump ONCE, noted FULL) | cold-cache translate DXIL byte-identical; opt digest benchmark unchanged |
| 4 | FG consolidation (§8 decision) + windows-crate diet (§3.4) | −6,000…−9,000 | Med-high (feature decision) | per-vendor FG smoke; compile-time before/after |
| 5 | God-file splits (§10.3) + `#[path]`→mods + test placement + essay→docs moves | −6,000…−10,000 (comments) | Low (mechanical) | bisect-clean per file; clippy/fmt gates in CI |
| 6 | CI: fmt+clippy gates, nextest, sccache, pinned actions + timeouts + dependabot, drop dead branch/dir triggers, run Python suites; tag-triggered release workflow; bench job | — | Low | CI wall-time |

Total realistic: **−12,000…−20,000 lines** without the FG deletion,
**−18,000…−29,000** with it (essay→docs moves count as comments relocated, not
deleted knowledge; ranges overlap phases, don't sum maxima). FPS: G1+G2+G3+G4 are the only items expected to move
frame-time (streaming-scene CPU); everything else buys compile time,
reliability, and reviewability — say so honestly in PRs.

## 13. Second pass — connections & missed mistakes (new HEAD `6fe43c06`)

Pass 1 measured size/structure well but read mostly *within* files. Pass 2
traces cross-file cause chains (present → FG → fences → eviction clocks →
cache keys → startup order) and re-verifies pass-1 claims (method note at end).
New findings only; pass-1 items stand unless corrected here.

### 13.1 Shader cache-key completeness, parser robustness, init order

**S1 mechanism corrected (pass 2):** shader compile workers do **not** catch
panics — they call `translated()`/`make()` bare (`pipeline/make.rs:2596,2980`).
So the failure mode of the 9 unguarded `with_*` wrappers is not "stuck flag on
reused thread" (that was pass 1's claim, via `shadow.rs:971` catch_unwind in a
*different* worker pool) — it's worse: a lowering panic kills the worker, and if
it happens inside `Pending::make`, `done` is never set and the **title thread
waits forever** (`make.rs:1159`). Hang + lost workers instead of the designed
`Unsupported` refusal. The stuck-flag hazard remains for any future catching
caller (the one guarded wrapper's test doc explicitly designs for catching
workers, `buffer_tests.rs:1723`). Fix unchanged (`with_flag` helper, §5 S1);
severity up, mechanism corrected.

**Cache-key completeness audit (mostly sound):** every prod translation input
is keyed — wave bools, NVIDIA/f16, view limits, loop limit, shader_opt,
by-hash rules digest, sites field-by-field (`by_hash.rs:455-539`,
`sites.rs:432-527`), converter id+version+container. Two gaps:
- **F1 (Medium-Low):** resolved `loop_report()` bool is in no key —
  `CompileTarget` has no such field, `SWITCHES` carries only the raw env value,
  and the effect is feature-gated (`mod.rs:179`, output at `lower.rs:9329`).
  With `LARP_LOOP_REPORT=1` set, diagnostics and release builds compute the
  same `build()` hash and serve each other's entries for ordinary programs
  (bounded impact by design — stores go to a null slot; manifest *does*
  separate features). The doc claim at `mod.rs:453` ("reads the feature
  nowhere else") is false.
- **F2 (Low, fragility):** `LUNA_HOST_FLOAT` is absent from `SWITCHES`
  (`lib.rs:65-70`) despite its doc promising "every switch a translation
  reads" — rescued only because `CompileTarget.host_float_bits` is hashed in
  both caches. The manifest guard test enumerates only `SWITCHES`, so a future
  field removal would silently reopen the hole.

**Blob identity (sound, two Lows):** adapter identity hashes stable
`adapterDevicePath`+vendor/device/subsys/revision, *not* LUID
(`host/device.rs:435-525`, with LUID-invariance test); driver version from
`CheckInterfaceSupport`, failure ⇒ in-memory-only blobs (safe). F3: PIX flag
sampled once at device creation — timing-capturer-only attach leaves blobs in
the `plain` folder while capturing. F4: Wine+PIX = one shared `blobs-pix`
folder across vkd3d builds (refusal→recreate saves correctness, costs compiles).

**Parser robustness — verified sound, untested by fuzz (F5):** dxbc/dxil/gfx10/
native parsers have **zero file-reachable panics on 64-bit** (5 guarded expects
on `.get()`-length slices; capped counts; incremental zlib to exact declared
size ≤16 MiB). But there are **no fuzz targets, no proptest, no truncated-input
tests** anywhere in the repo — robustness rests on this by-construction audit
alone. The reachable panic class is downstream: ~140 non-test
unwrap/expect/unreachable sites in lowering/opt asserting invariants, fed by
crafted-but-decodable GFX10 (mod-supplied containers via `shader_replace`) —
and per S1-corrected, the consequence is hang, not refusal.

**Form ladder (verified sound):** deterministic order, monotonic widening,
`BTreeMap`/sorted iteration (no hash-order nondeterminism), partial state
drained on error (`NEEDS`, `LIVE_QUADS` reset, RAII thread-local restore),
failures not cached. The one gap is F7: `cached()` propagates cache *I/O*
errors instead of falling back to direct translation — a full/unwritable cache
dir permanently fails every shader in-process (frozen `None` in `OnceLock`,
`pipeline.rs:406`). Plus a diagnostics-only misattribution (`live_quads_fell_back`
read stale after cache hits).

**Wave simulation (new Medium/Low):** F8 — instructions inside an
`s_or_saveexec` section are *skipped* (`lower.rs:4123`) with **no purity
check**: a `buffer_store`/`ds_write`/`s_barrier` inside a section span silently
vanishes (stores have no writes for the sim to mark `Unknown`). Title shaders
won't hit this (compiler expansions are pure); crafted/mod shaders can.
F9 — `combine()` folds `AddF` associatively with no tree-shape guard (the
`buddies()` guard applies only to `AddH`), `MinF/MaxF` ±∞ identities:
last-ulp/NaN-payload divergence vs console DPP is a false-proof class.
F10 — `s_or_saveexec_b32` accepted in wave64 programs where sim assumes
exec=all. Verified sound: unmodelled EXEC writes stop simulation; unmodelled
DPP yields `Unknown`; prefix shapes re-verify lane sets.

**Init order (S2 downgraded):** traced end-to-end — the pre-device snapshot
hazard in §5 S2 is **not live** in the Run path: every snapshot path calls
`host()`/`probe_view_limit()` first, and all `set_host_*` setters run inside
`create()` before it returns (`device.rs:666,703,724`; `run.rs:47-49` →
`device.rs:19-32` → `manifest.rs:450,488` → `shader_cache.rs:69`). Residual
fragilities: probe `Once` consumed even when `host()` is `None`
(`descriptors/host.rs:320` — dead state either way); wide-heap probe decision
depends on `shader_replace::open()` having run first (`run.rs:49` today; probe
doesn't call `open()` itself, `shader_replace.rs:345`); `OPTIONS1` query
failure silently treats host as wave64 (`device.rs:661` — fail-visible via
`E_INVALIDARG`, not silent). The `translate` CLI legitimately differs from
in-game output for wave64 (never sets host caps) — document, don't fix.

### 13.2 Loader/HLE races, ABI, settings/mods/policy

**HIGH (latent, generic detour path) — RIP-relative trampoline relocation is
wrong when trailing bytes follow the displacement.** `replay.rs:320-325`
collects any IP-relative operand without checking for trailing immediate bytes;
`detour.rs:130` computes the target from instruction start + 4. For
`mov dword [rip+disp32], imm32` (`C7 05 …`) or `cmp [rip+disp], imm8` the correct
base is instruction *end* — the trampoline aims 4/1 bytes off and
reads/writes the wrong global. Current replay targets have plain prologues;
the generic `detour_found`/`replay_install` API is wrong for the general case.
Fix: compute RIP as `len + ins.len()` (iced-x86 gives `ins.len()` — the data is
already in hand at `replay.rs:317`).

**Detour patching (Medium, latent):** byte-by-byte non-atomic writes (`E9`, disp,
`0xCC` fill — `detour.rs:166,259,329`, `callhook.rs:128`), no SuspendThread, no
int3-first two-phase. Safe today only by install-order convention (all installs
before `spawn_main`, `run.rs:231-296`); the API doesn't enforce it — a late caller
tears a live instruction. "Branch into displaced bytes" check (`replay.rs:338`)
covers only near branches from within the replayed range; calls/indirect/other
functions landing mid-displaced-bytes hit `0xCC`. **SEH/C++ exceptions through
replay/after thunks leak thread-local state** (`DEPTH`, `FAKED`, `UNDER_WAY` never
restored — no cleanup landing pad, `replay.rs:96-284`, `after.rs:41`); contracts
forbid it, but C++ exceptions are a normal title mechanism.

**Crash handler (Medium):** `report()` allocates/formats/prints/queries modules
and opens files inside VEH context (`crash.rs:569-621,61`) — fault while heap or
stderr lock held = deadlock instead of death; stack-overflow case worse.
`thrown()` derefs unvalidated C-strings/message pointers (`:471,498`) — corrupt
throw metadata faults *inside* the handler → recursive report. `dump_stacks`
from VEH suspends all threads while holding handler locks. Panics = process abort
across most HLE exports (bare `extern "system"`, no `catch_unwind`); the unguarded
title entry (`windows.rs:500`) surfaces as join error while other title threads
run as the image drops. TLS snapshot misses `THREAD_ATTACH` for threads created
during a DLL's attach (`threads.rs:247`, `windows.rs:493-499`); `OwnTls::save`
`to_vec()` + unchecked deref inside a loader-lock callback (`threads.rs:304-323`).

**XMem (Medium ×2):** Scatter's "shown already" snapshot (`xmem.rs:1337`) is
taken under lock, released, then trusted — concurrent unmap/remap in the gap
returns success without applying the mapping (the single-map path rechecks;
scatter doesn't). Multi-run map is non-atomic: old mapping removed first
(`:1157`), later failure leaves earlier runs remapped, rest unmapped, GPU already
notified of the gone range. Unmap notifies GPU *before* `UnmapViewOfFile2`
(`:1714,1723`); on failure the OS view stays mapped but untracked — GPU/OS state
diverges permanently. `PHYSICAL` lock held across the GPU remapping wait
(head-of-line stall only; no deadlock found — `try_lock` escape exists).

**DStorage (Medium):** worker panic permanently wedges the scheduler — `work()`
calls `execute` with no `catch_unwind` and `Job` has no Drop releasing staging
(`dstorage.rs:657,674`); each panic leaks staged bytes + destination hold and
costs a worker until the title polls forever. Title-controlled sizes drive
multi-GiB scratch allocs (alloc failure aborts). Scheduler returns `Some` even
with **zero workers started** (`:616-628`, `started` counted then ignored)
contradicting its doc — requests enqueue forever instead of `E_OUTOFMEMORY`.
ABI: `iid` ignored on queue creation (always 2020 vtable), fence/cancel-by-tag
slots are `missing` stubs returning `E_NOTIMPL` without writing the fence
out-param (`:201,1685`) — latent (title leaves `tag=0`). Store key includes mtime:
same-size content swap inside mtime granularity serves stale decoded bytes;
store thread detached/never joined (torn appends truncated on reload — sound).
Ordering core verified sound.

**Settings file (Medium):** whole-file snapshot parsed once; every menu change
rewrites the snapshot (`menu.rs:873`) silently reverting in-run external edits.
Deterministic shared tmp name `*.ini.new` (`settings.rs:642`) — two processes
interleave write/rename on the same tmp path. No `fsync` before rename (power
loss → zero-length settings). Save failure still applies the value in-memory
(`menu.rs:879-907`) → silently reverts next start. Lossy UTF-8 rewrite destroys
code-page bytes permanently. File IO held under `STATE` lock blocks title-thread
`applying()`. Parser itself: no panic path found (keeper).

**Mods loading (Medium):** winmm delay-load has **no System32 fallback** —
`load_winmm` accepts a beside-exe proxy by mere existence and returns on load
failure (`mods.rs:463`), so delayimp re-finds the same broken proxy and raises;
worse, it **bypasses the MFG refusal** (`load_mfg` refuses the external DLL when
Streamline is missing, `mods.rs:236`; `load_winmm` loads beside-exe `winmm.dll`
anyway, order `:426`). Mods/MFG use bare `LoadLibraryW` (default search incl.
CWD/PATH for transitive deps) vs the host resolver's System32-only discipline
(Low). `LARP_NO_MODS` accepts only exact `"1"` (a fifth bool dialect, §6.2).
Scan→load TOCTOU + filename-based dedup (Low). No game-dir `.asi` auto-load
found (keeper); load failures contained (keeper).

**Policy guard (Medium): `ensure_outside_repo` fails open when the marker is
absent.** Both checks are marker-gated (`policy.rs:49-66`, verified) — a clone
that lost `.larp-root`/`.luna-root` (dotfile dropped by a copy tool) makes
`ensure_outside_repo(<repo>/cache) == Ok`, silently disabling the repo guard
including for the compiled-from tree. Plus check-then-create TOCTOU by path
(junction swap between check and `create_dir_all`, `:155-159` callers).
Static vectors are **proved sound**: symlinks/junctions/`..`/case/8.3 resolved
via longest-existing-prefix canonicalisation (`:72-127`), ancestor marker walk
backstops other clones, relative-path failure is fail-closed. Fix: also compare
against the compiled workspace root *path* unconditionally (marker or not).

### 13.3 `luna-gpu` present / fence / retirement / residency (HIGH cluster)

**H1 — Present failure is swallowed, phantom frames metered, resize failure loops.**
Every present is `Present(0, flags)` (`host/present.rs:1935`); the HRESULT only
reaches `presented()` (`:2215`) which logs once per code — occluded, invalid-call,
device-removed treated identically, no backoff/recreate. `meter.frame()` (`:1946`)
runs unconditionally, so failed/occluded presents count as shown and FG pacing
anchors to phantom frames (`dlssfg.rs:2355`). Copy-to-backbuffer work (`:1838`)
is spent before every doomed present while minimized. A persistent `ResizeBuffers`
failure warns per frame and retries each frame preceded by `settle_now` — a full
flight drain per frame, forever (see H3 for why resize keeps failing).

**H2 — `frame::wait` inflates the frame counter per poll.** On timeout with
`TOKEN_ON_TIMEOUT`, `FRAME.fetch_add(1)` runs anyway (`frame.rs:169-181`). A title
polling the origin event N×/frame advances `current()` N×. Consumers trust it as a
clock: retirement `moment()/long_ago` (`retirement.rs:399`), mip trim gate
(`textures/mips.rs:1711`), texevents stamps. Poll-frequency-dependent shadow
eviction is a correctness hazard. Also missed-tick catch-up rewinds only one tick
(`frame.rs:145`) and `sleep` is minimum-only.

**H3 — No runtime vsync/tearing selection; tearing frozen at creation.** All
presents interval 0 (`present.rs:1935`, `dlssfg.rs:1468`); title present params
ignored (`queue.rs:1209`); no `Present1`, no waitable object, no
`SetMaximumFrameLatency` anywhere. Latency rests solely on the `present_flights`
pacer — disabled entirely when FG is asked (`present.rs:1912`). `TEARING` is
decided once from that moment's monitor (`:1970-2027`); moving to a smaller/non-VRR
monitor never re-evaluates → `ResizeBuffers` reuses stale `ALLOW_TEARING` → fails →
H1 loop. If tearing unsupported at creation, `Present(0)` without the flag is
invalid-call territory on strict drivers, silently counted as success (H1).

**H4 — Streamline resize doesn't drain DLSS-G.** `slfg::resizing()` (`slfg.rs:1202`)
sets options OFF without a fence wait; `present.rs:1747` immediately
`ResizeBuffers` — DLSS-G may hold pending presents on old back buffers. dlssfg's
`before_resize` does wait but bounded: 200µs polls ×2s then proceeds anyway
(`dlssfg.rs:1494`). All under the presenter mutex held for the whole `present()`.

**H5 — Fence waiters store raw Win32 event handles (use-after-close).**
`fence.rs:332` queues `(value, event as usize)`; `set_event` (`:387`) `SetEvent`s
the stored integer. Nothing duplicates/retains the handle: title closes it (or
reuses the handle value) first → signals a stranger, or no-ops and the real waiter
never wakes. Fast paths (`:300-331`) share the exposure. Fix: `DuplicateHandle` at
registration, close on completion.

**H6 — Cross-queue layout snapshot is submit-ordered; GPU order is fence-ordered.**
Enhanced barriers for layer work (`present copy, uploads, transformer`) are built
from a CPU snapshot applied at submission-prep (`host.rs:4507` → `host/list.rs:2062`
→ `resource.rs:2175`), but cross-queue ordering relies on `meet()/Touch`
(`flights.rs:694`) whose own doc admits heap-picked views are untracked (`:550`).
An unordered compute-queue layout statement + graphics bracket-from-snapshot =
before-layout mismatch on GPU (debug-layer invalid barrier / list rejection).
`Host::present` does no cross-queue `meet` check at all. Same assumption in
`DiscardResource` planning (`list.rs:2309`, `layouts_now`).

**M-series (condensed):** FG holds `PRESENTING` lock through NGX recording
(`dlssfg.rs:2045-2365`) contending with its pacer thread; `run()` allocates
unbounded lists while GPU lags (`:1336`), retired objects leak if FG simply stops
being driven (`:2297`); HDR is adapter-0/output-0 `OnceLock` forever-cached, no
`SetHDRMetaData` anywhere (`hdr.rs:72-85`) — monitor move → PQ on SDR output;
retirement pending-window leak class (token never completes ⇒ COM objects parked
forever, invisible to `RETIRED_QUEUED`, `retirement.rs:883,1020`) and gate-held
`drop(object)` with unbounded spin in `enter_submit_guard` (`:286,875`) — deadlock
by future-`Drop` convention; sweep reclamation only runs from submit path, so a
paused title never reclaims (`host.rs:4208`).

**Worst-case title-thread stalls:** `settle_now` drains ≤256 flights
(`flights.rs:2056`); blocking fence = full settle (`fence.rs:285`); sync submit
waits `INFINITE` in release (`host.rs:4802` — diag warns at 5s then still waits);
`enter_submit_guard` unbounded spin; 5s sweep settle self-noted 15ms/frame.

**Oversubscription is soft-target only:** `Required` pools are "never refused"
(`cardmem.rs:38,76`); `may_grow` gates heap growth but the C allocator places past
target anyway (counted, `textures/heap.rs:185`); mip trim only drops *kept*
textures once (`textures/mips.rs:1707`) then does nothing — de-facto response is
WDDM paging / title retry storms (tens of thousands of retries/frame noted at
`cardmem.rs:33`). Auto stream budget (46%/38%) gets **no small-alloc reserve**
unless `--stream-budget` is explicit (`pager.rs:183-248`) — small UI chunks starve
when the pool fills with world textures. `host_ram_ok()` syscalls
`GlobalMemoryStatusEx` per card-copy decision, uncached (`retirement.rs:498`).

**WC-heap premise violations are silent in release (correctness):** `finals`
trusts writes occur only inside detected lock windows (`wcheap.rs:6`). A write
outside (raw memset missed hook) leaves bytes permanently stale — generation held,
refresh skipped forever. The only detectors (`LARP_WCHEAP_FINAL_CHECK`,
`wcheap.rs:1452` check module) are diagnostics-only. Lock bookkeeping keyed by raw
*pointer* not range (`wcheap.rs:708,772`) — overlapping offset locks at different
pointers can declare final while inner lock still writes.

**Release-build diagnostics overhead — mostly clean, one real leak:**
`regions::why` **runs ungated on the submit path** via `shadow.rs:3371,3382`
(`take_exact`): RwLock read + O(regions) border scan per exact refresh
(`regions.rs:1425,1326`). Every other why/asked site is gated — these two slipped.
Plus: `capture::listed` per-present (`present.rs:1780`, syscall `remove_file("now")`
per frame-change when folder set); texevents dead hash-field stores; live atomic
counters (`BACK_CLASS`, `PREPARING`) always-on but batched/few. Askwhy/vmcalls/
copystat correctly fold to ~zero in release — keepers.

**Barrier extras:** split barriers unhandled — split pairs separated by
`send_groups` at value-waits are spec-invalid (`host.rs:4513`); `side()` widening
invents ALL→ALL edges defeating title fine-grained ordering (`barriers.rs:245,274`
— safe-direction but perf); `own_use` rest-state assumption desyncs if a submitted
list is ever cleared (`host/list.rs:1884,2104`).

**Numeric footnotes:** `REGISTERING` token hard-`assert!` at 2⁴⁰ (`retirement.rs:299`,
~11 yrs @3000/s — assert on title thread in release); mip handle generation u16
wraps at 65,536 slot reuses (`mips.rs:687` — negligible, noted for completeness).

### 13.4 Robustness, redaction, docs-claims

**Threat model (honest framing):** parsers consume the user's own dumped files
and `luna run` executes the title PE by design, so parser memory-safety is not a
security boundary. Real exposure: offline tools (`census/inspect/translate`)
pointed at *downloaded* containers, and Python tools pointed at *someone else's*
shared log. Harm class = availability (panic-abort/OOM/hang), not code exec.

**A1 (Medium) — `texture.rs` panics instead of erroring.** 9 prod `assert!` +
1 `unreachable!` in `copy_block`/`SwizzleTable` paths (`:982,990,1002,1061`)
hard-assert addrlib invariants that validation (`:419`) doesn't prove for every
valid `Desc`; tests cover ≥350 layouts, not the full descriptor space. A crafted
texture descriptor combination can abort detile in release. Fix: return
`Error::Unsupported` from the asserts; fuzz the Desc space in tests.
**A2 (Medium) — `translate.rs` batch-abort:** no `catch_unwind` in
translate/census/inspect (grep = 0); one crafted DXIL container panics a worker
under `thread::scope` and kills the whole scan instead of tallying a failure.
Plus unchecked `p.layout[param]` indexing (`:738,749`) fed by shader-derived
values. Entry gates are good (2 GiB cap, container size checks).
**A3 (Low):** census/inspect `fs::read` with **no size cap** (multi-GB MZ file →
abort on alloc failure); latent `unreachable!` in census `:71` if resolver ever
returns `Title` provenance. **A4/A5 (Low, mostly clean):** bcpack is the most
defensive file in scope (0 prod unwrap/expect/assert) — residual: pub
`Tables::parse` arithmetic fragility (`split_at` panic if a future table edit
breaks size math), AVX2 gather indices trust the scalar model. XMA: no reachable
panic; fragile private helpers (`Bits::read` shift, `Vlc::new` underflow) safe
only by caller discipline + static tables.
**Clean (keepers):** `gfx.rs` zero panic paths; `luna-pe` checked arithmetic +
1024-callback cap; `sgd5.rs` 64 MiB cap + progress-required inflate. No parser
recurses on file-controlled structure.

**B1 (Medium) — `ziplogs` redaction leaks by construction.** Only two path
functions (`sanitize_text:14`, `redact_profile:152`), no IP/MAC/host/email/token
redaction anywhere. Concrete leaks: relative paths & bare usernames pass
(`Users\Alice\…`, `C:Users\Alice`); UNC paths to *other* users' shares;
other people's profiles outside `Users`/`home` (test at `:291` demonstrates
`D:\Profiles\Alice\…` surviving); non-profile absolute paths wholesale
(`D:\Games\…`, Steam libs — install drive/location disclosed); log *filenames*
and title-id dirs unredacted; `crashes.log` bundling full GPR dumps, TLS words,
PID, panic messages reachable via title debug output (`crash.rs:580,621,92`) —
only path components masked. Entry timestamps zeroed (good); zip name leaks run
time. Note `redact_profile` rescans from every char boundary — crafted multi-MB
logs degrade CPU ~O(n·profile_len). The tool does warn users; the warning
understates B1.1–1.4.
**B2 (Medium/Low) — `analyze.py`:** raw log/CSV correctly *not* copied (digests
only — strongest property). Gaps: dict **keys** never redacted; version/`*_sha256`
fields bypass all redaction; hostname redaction covers only this machine's first
label; no IPv6/MAC patterns; bare usernames/relative paths/`alice@localhost`
leak. Every report still carries a hardware fingerprint + save-file SHA-256
(acknowledged in its docs).

**C — Docs describe a product this tree doesn't build (extends §2.3):**
`larp.exe` ×87 in five docs, `luna.exe` ×0. **7 documented AMD env vars are
phantom** (zero `.rs` hits, verified): `HEAP_FIRST_LANE`, `COMPILER_GUARD`,
`ANTILAG2`, `NO_LIVE_QUADS`, `LOOP_EXIT`, `EVEN_PACING`, `RADV_TRANSFER_QUEUE` —
plus pass-1's 5 → **12 phantom documented vars** total; setting them is a silent
no-op. Release artifacts (`configure.cmd`, `series-s/x.cmd`, `bin\launch.ps1`,
FULL/UPDATE zips, `linux/` scripts) are referenced as guaranteed contents but
**neither tracked nor producible by CI** (no packaging workflow — §9). Version
story incoherent: workspace `0.1.0`, displayed version from compile-time
`LARP_BUILD` (default `"dev"`), docs simultaneously claim v1.1.11 "Current
Stable", describe pre-v1.2.4 behaviour, cite `v2026.12.05-enhanced-v5` as fix
vehicle while `releases.md` says date-based Enhanced builds were removed.
Perf numbers (README RTX 3070 Ti A/B, ~15.7 MB UPDATE zip, FAQ "~11.7 GB /
~95,000 PSOs" from a single-run code comment at `make.rs:21`) have **no
in-repo evidence artifact**. Minor: `GLOSSARY.md` names two nonexistent
entrypoints (`PeImage` → actual `ImageInfo`; `Loader` → free fns) and
misdescribes `luna-pipeline`. Verified-true spot checks (no finding): exit 78
for no-DXR, tier-1.0 RT-off, S/X default resolutions, `LARP_HDR` exact-`"1"`
semantics, all markdown links in the five docs resolve (anchors incl.
double-hyphen slugs correct; the only broken link is AGENTS.md's
`docs/backlog-maintenance.md`, §2.3).

### 13.5 Pass-2 verification ledger (pass-1 claims re-checked @ `6fe43c06`)

Re-verified true (spot-checked at cited lines ±3, counts re-run): poison sites
1,125 / gpu 977 ✓ · FG total 12,065 ✓ · diagnostics modules 6,715 ✓ · S1 wrapper
lines (`lower.rs:2618`, guard `:1415`) ✓ · `shadow.rs:971` catch_unwind exists
(but see S1 correction) ✓ · stripes default `&63` ✓ · `dynamic()` `:1069` ✓ ·
`outside` `:737` ✓ · SDL 1 ms tick ✓ · bcpack `IDENTITY` ✓ · blob scope
`blobs.rs:170` ✓ · `shader_cache.rs:61,166` ✓ · draw `FRAME` mutex `:1666` ✓ ·
heapfeed timers `:1176,1206` ✓ · zero `Present1`/`SetMaximumFrameLatency`/
`SetHDRMetaData`/`DuplicateHandle` ✓ · 7 phantom AMD vars zero `.rs` hits ✓ ·
`docs/backlog-maintenance.md` absent ✓.

Corrected in pass 1 text: S1 mechanism (hang, not stuck-flags — §13.1) · S2
downgraded (init order traced safe — §13.1) · `impl Module` 3,814 @ `opt.rs:554`
(was 3,491 @ :293) · static Mutex ~308 lines (was 244) · SAFETY gpu 1,420 ·
`allow(dead_code)` 69 lines/42 cfg_attr (was "68 cfg_attr") · tests 1,479 ·
totals 319,313 lines, gpu 159,960, top-11 59,200 · G1 clone sites updated to
`:3057,3064,3069,3365` with diagnostics/prod split · G6 fn is `release()` ·
bool dialects ≥5 (was "three…plus fourth") · phantom documented vars total
**12** (5 pass-1 + 7 AMD) · benchmarks: synthetic A/B fns existed and were
deleted in `2931f07f` rather than CI-wired.

## 14. Implementation log (pass 3 — fixes landed, verified)

Safety net first: `tools/verify.ps1` (fmt check → clippy lib/bins `-D warnings`
→ full tests → targeted suites; exits 1 on any failure) and matching CI gates
in `.github/workflows/ci.yml` (fmt, clippy, Python tool tests, job timeouts).
Baseline before changes: **1,426 passed / 0 failed / 49 ignored**;
`cargo fmt --check` dirty on 250 files; clippy lib/bins 120 warning lines.

**Done + verified** (targeted tests per item; full suite at the end):

| Item | Change | Evidence |
|---|---|---|
| §2.1 `.gitattributes` | `larp-`→`luna-` paths + `locales/*.json text eol=lf` | `git check-attr` now matches |
| §2.3 rename sweep | `-p luna` (12 sites), `luna.exe`, crate paths in docs/templates/launchers/Cargo.toml comments; CODEOWNERS crate paths fixed (PR #376 guard live again); AGENTS.md paths | grep denylist clean outside legacy `LARP_*` |
| §2.4 tools | `descriptor_locks.rs` path fixed + compiles/runs; `tools/audio-tests` lock regenerated (`luna-formats`), package renamed | rustc build + run (mode0 58,191 vs mode2 0 contentions) |
| §2.5/§6.5 orphans | `early_pipelines` txt + dead `dof.rs` deleted (zero refs verified) | cargo check |
| §2.6 fmt | full `cargo fmt --all`; tree now fmt-clean, CI-gated | `cargo fmt -- --check` clean |
| §3.1 (partial) | `LUNA_HOST_FLOAT` added to `SWITCHES` (§13.1 F2); 12 phantom documented vars removed from docs | grep |
| §3.2 locks | `LockOrPoison`/`RwLockOrPoison` in luna-core; **1,077 sites migrated** (skipped: `audio.rs` standalone-workspace, luna-shader no-dep, Condvar waits); poison-recovery test added | compile + suite |
| §3.3 hasher | hand-rolled hasher deleted → `rustc-hash` FxHasher behind same aliases; +spread test | luna-core tests |
| §3.7 clippy | lib/bin warnings **120 → 0** (cargo fix for shader suggestions, targeted allows for too-many-args ingress, dlss FFI file allow matching house style) | `cargo clippy --lib --bins -D warnings` clean |
| §3.8 benches | `descriptor_locks` repaired (see above); criterion benches still TODO (needs design, §12 phase 2) | tool runs |
| §5 S1 | `ir::with_flag` Drop-guard helper; all 10 wrappers unified; translation + PSO workers catch panics (PSO completes as refused via `finish_with(None)`) | new panic-restore test + existing split-joins test |
| §5 S3 / §10.2 | `sources()` text embed → build-time `TRANSLATOR_DIGEST` (path exclusion, test files excluded, LF-normalised); oracle test recomputes from disk. **Cache: FULL** — shader keys rotate once | sources test |
| §5 S4 | dead `elide_masked_selects` + helper deleted (−341 lines); misnamed test renamed | opt tests 80 green |
| §5 S10 / §13.1 F7 | cache I/O errors fall back to direct translation instead of failing every shader | compile + suite |
| §13.1 F1 | `loop_report` resolved bool in `CompileTarget` + hashed (diagnostics/release no longer share entries); fingerprint test extended | target tests |
| §13.2 policy | compiled-root check no longer marker-gated (fail-open closed) | policy tests |
| §13.2 RIP-relative | `detour_in` decodes displaced bytes for instruction-end RIP (trailing immediates correct); API unchanged (spec tables untouched) | new executing regression test (fails on old math: 142≠107) |
| §13.2 dstorage | zero-worker scheduler returns `None`; worker panic completes job as `INVALID_DATA` (staging/landing/finish accounting preserved) | dstorage tests |
| §13.2 settings | unique per-process tmp name + `sync_all` before rename | settings tests |
| §13.3 H2 | **Split reverted after runtime evidence (2026‑12‑09 run):** the title only polls origin waits (never blocks to a tick), so a tick-only `FRAME` froze at 0 — slot recycling/mip expiry froze, staged region filled, textures went missing (`stall: no frame begun (frame 0)` in log). Restored single counter (polls advance it, as before); test now pins poll-advance semantics. The H2 inflation concern is documented at the counter but subordinate to not freezing the clock. | new frame test + live log |
| §13.3 H5 | queued fence waiters hold `DuplicateHandle` duplicates (closed on signal/drop); fast paths unchanged | new fence test (title closes original first) |
| §13.3 low | `regions::why` body diagnostics-gated (was running per exact refresh in release) | compile |
| §13.4 B1 | ziplogs: boundary-start roots (`Users`/`home`/`Profiles`, drive-relative) + UNC-component masking; asset folders/URLs preserved; one deliberate test expectation updated | ziplogs tests 23 green |
| §4 G1 | one lazy `regions::gaps` iterator; shadow sorts skip lists once (clones at `:3056-3068,3364` gone), heapfeed local algorithm deleted (stack storage kept, `FromIterator` added) | heapfeed randomized equivalence tests vs reference oracle |
| §4 G4 | descriptor stripes default mode 1 (hashed 1024), env read once per process (`OnceLock`) | stripes tests + bench data above |
| §6.5 bcpack | source-text `IDENTITY` embed → build-time `BCPACK_DIGEST` (LF-normalised); store identity hashes digest | formats tests |
| §6.5 JSON | 279-line hand parser → serde_json build-dep (duplicate-key detection kept via visitor; +reverse-completeness assert) | luna-core tests (39) |
| §9 launchers | 6×~62-line clones → shared `play.bat` (60 lines) + 6 thin wrappers (−300 lines) | cmd smoke test: reaches game-dir check, exit 1 propagates |
| §9 CI | fmt + clippy (`-D warnings` lib/bins) + Python tool tests + job timeouts | yaml |
| §9 locales | reverse-completeness assert in build (all 498 keys × 11 files verified) | build green |

**Final verification:** `cargo test --workspace` **1,429 passed / 0 failed / 49
ignored** (baseline 1,426/0/49; +6 net new tests, none removed except the
renamed opt test). `cargo clippy --workspace --lib --bins -- -D warnings`
clean (test-target warnings remain, ~46 lines, pre-existing noise).
`cargo fmt --all -- --check` clean. `tools/verify.ps1` green end-to-end.
Diff: 299 files, +44,356/−13,455 — the insertions are overwhelmingly the
one-time fmt rewrap (250 files), not new code; semantic deletions include
elide pass (−341), JSON parser (−~170 net), sources text embed (−2.48 MB
binary, −393 KB of it test code), heapfeed/shadow duplicate subtraction.

**Upstream ports landed after §14 (larpcity/larp @ `0d7bfe4b`, 71 commits reviewed):**
`a5d03aaf` VALU scalar-code refusal (+upstream tests) · `255bede9` f16 interp
op_sel/clamp/omod (+tests, one assertion adapted to fork's reciprocal unary) ·
`67f33f49` rayquery TMin clamp (+tests incl. on-GPU) ·
**`2fb7dd36`+`ffc5094a` #432 tiled-shadows-exact on wave32** (ir `unspill`
site-webs rework + by_hash table moves; fork's SSR `WaveWide` entries
preserved) · `038c34ec` mesh USER_ZERO already present in fork (verified,
skipped) · `adeaab51` already present; `fe21e45c` sized_for + `fab4a9d7`
vertices_fit ported (+tests) · `1243a7b0` stop double-compiling shared shaders
(+queue test) · `25234f61` WaitOnAddress fence-wait detour (+test; opt flag in
fence.rs since fork deleted perf_flags) · `f9d8aeef` dstorage 4-class priority
(+tests) · `be926498` store drain-on-fail helpers wired · `aad75b9e` xgameui
null guards · `e43f976f` haptics gain clamp (+tests) · `0c5a9eb4` typed-buffer
format-support validation (adapted to fork's split validator; +GPU tests) ·
`fa933920` D3D12 modules by content hash (+test) · `ee28f114` stall/stack/
watchdog vars runtime-only in manifest · `de5e3a26` dxc PATH/PATHEXT watch
(+upstream tests) · PRs `4916` (16-bit int inline-float bits), `4915`
(`inline64` doubles), `4929` (xmem registry free validation +test), `4884`
(loader PE bounds +tests), `4871` (replacement-shader TMin clamps, 7 files),
`4878` (stripes default mode 2 — default/parse semantics only; copy_simple
streamlining not ported).
**Deferred upstream, with reasons:** `549b0dfc` heap_buffers span cache
(521 lines in draw.rs, needs frame-time A/B) · `3cc15173` CFG simplification
pass + `c63f5980` bitcast-phi retype (new opt passes: port only behind the
ignored digest benchmark + DXIL byte-diffing) · scoped-digest series
(`6a792ee3`/`c1a36163`: finer than our single digest; adopt only if cache
churn from subsystem edits becomes a measured problem) · FG camera/give-up
(`5ad87b68`/`791bc32a`: fork already carries camera plumbing; needs visual
A/B) · inventory-only PRs (40+ open upstream — triaged in session notes;
all of those named here at the time are now ported, see the batch below).

**Grainy shadows / blur — diagnosis from the 2026‑12‑09 fixed-run log:**
render is DLSS **ultra-performance at 640×368** → 1920×1080 (9× pixel
upscale, preset M, sharpening 0.2) — the blur is mostly that, compounded by
`directional_screen_space_shadow_quality = 0` (lowest of 0..3, sun
screen-space shadows) and, until this port, inexact tiled-shadow translation
on wave32 hosts (#432: half-wave decisions gave the two halves of a tile
different filters). GPU is the bottleneck (graphics queue ~22–27 ms/frame at
640×368, ~7,000 draws/frame at traffic/crowd 100%; CPU preparing only
2.4–5.7 ms), so raising render scale costs real FPS: quality (1280×720,
2.25× pixels) is the honest trade, balanced (0.58×) the middle. Cheap
quality levers first: shadow quality 0→3 (live, `When::Now`), sharpening
0.2→0.4, then DLSS balanced/quality A/B with card-times from the log.

**Balanced-mode run (`luna-profile-20261209-161713.log`, build with #432):**
user raised `upscaler_mode` to balanced (1120×624, 3× the pixels of
ultra-performance) + sharpening 0.4 + FG 4× mid-run. Last-third steady state
≈27.8 fps median vs ≈26.9 in the ultra run's last third — balanced held FPS
for 3× the pixels (graphics queue 27.8 vs 24.7 ms/frame; most GPU cost is
fixed-cost draws/lighting at this scene). Lighting visibly improved (consistent
with #432). `directional_screen_space_shadow_quality` was still 0 in that run.
Next A/B worth doing: DLSS quality (1280×720) and shadow quality 0→3.
Warnings unchanged (14 warn lines, no device removal/stalls/regressions);
the 5 `shader-lists.dxil` cannot-store warnings are 5 replaced shaders whose
lists-variant translation fails every run (fallback works); the cache now
records the translation's own error and fails fast instead of re-running the
failed translation, and logs the container's BLAKE3 prefix — the next log will
name the reason and the shaders.

**Batch 2 ports (upstream @ `948acdd9`, 7 commits past `0d7bfe4b`, + open PRs):**
`948acdd9` audio-shutdown quieting (+test) · `3b2ba028` loader Answers expiry
after 4096 uses (+test; fork RefCell form) · `4998` fence monotonic delivery
**hybrid**: queue/flight delivery takes `set_monotonic` (fetch_max/effective,
upstream #4366), the title's CPU `Signal` keeps the fork's literal rewind
protocol and its tests (+upstream test adapted) · `4942` host-heap retry cell
(`HostCell` + `make_or_retry`, pending dedupe, +3 tests) · `4950` texheap
allocator retry cell (+tests) · `4974` directory-offset 32-bit guard (+test) ·
`4927` BVH prebuild null-info guard + empty-buffer bound (+4 tests) ·
`5000` agility PE export bounds (checked arithmetic throughout, forwarder and
ordinal checks; test fixture updated) · `4945` fread overflow delegates to CRT
(+test) · `4881` thread-affinity decision table for all modes (+3 tests) ·
`4967` already present in fork (equivalent, skipped) · `4970` title-args set
once + relaunch handle close (+test) · `4909` preparing counters in nanoseconds
+ wide-refresh wall accounting (**adapted**: fork already counts wide wall
once; units + flush-time exclusion ported, consumers rescaled) · `4993`
malformed-input refusal tests (new file, 6 tests, all pass unchanged) ·
`5017` translator speedups (**verified byte-identical here**: kept dominator
tree across merge rounds — new 60-seed equivalence test had to mirror the
fork's coalesce section to pass; FxHashMap swaps; lazy second form) ·
`4991` resident-pages fast path (`QueryWorkingSetEx` run cache avoids 1–18 ms
`VirtualQuery` walks on the submitting thread, +3 tests incl. live query) ·
`4925` `preload_threads` settings key wired to pipeline workers (+tests) ·
`5003`+`5011` warm-manifest runtime-only suffixes (`DSP_REVERB`,
`SUBRENDER_WORKERS`, `INPUT_SCRIPT`, +tests) · `5018` constant-view counters
diagnostics-only · `4914` intermediate 1 MiB scratch chunk (+test) · `4969`
AVX2 `tight_upload` for unsent mip rows (+test) · `4910` ended/changes logs
262,144 entries + `MET_LOOK` cap (prevents ~0.1 s full-heap sweeps on
streaming bursts, +2 tests) · `4980` NVIDIA shader-heap auto-raise at `run`
start (fork-adapted `startup_heap`; the 512 MiB-default case, `LARP_NO_ADVISOR`
opts out, +4 tests) · `2fa3ee43` `luna startup-report` from play.log (new
module, +5 tests; docs hunks not ported).
**Found & fixed along the way:** the diagnostics feature build
(`--features diagnostics`) did not compile at all (65 errors: missing
`LockOrPoison`/`Mutex` imports in diagnostics-only code across 26 files,
from the pass-3 lock migration) — now compiles workspace-wide with the
default build warning-clean. The upstream #4913 xasync test itself double-freed
its boxed block (shadowed `Box` + manual `Box::from_raw` drop); fixed in the
port by dropping the box once.
**Deferred batch 2, with reasons:** `549b0dfc`+`da95d17e` heap_buffers
published-span cache (fork `Picks` already keeps spans incrementally and has
its own bucket index; upstream port is generic-refactored and needs careful
adaptation + frame-time A/B; GPU-bound at 27.8 ms so expected FPS gain ≈ 0) ·
`4911` pooled host-copy heaps ≤1 MiB + piece-rest quarantine (allocator
correctness change; needs in-game validation) · `4990` `larp tdr` command +
timeout offer (runtime GPU-timeout behavior; needs device-removal A/B) ·
`4955` dstorage decompression diagnostics (540 lines of message text) ·
`5021` recommend-text attribution (targets upstream's recommend feature, which
the fork does not have) · env-gated opt-ins `5006`/`5007` (env-var sprawl
per AGENTS.md non-goals).

**Verification (2026-12-09, batch 2):** `cargo fmt --all` clean;
`tools/verify.ps1` → VERIFY OK (fmt check, clippy lib/bins `-D warnings`,
full workspace tests: 1,662 passed incl. targeted reruns, 0 failed);
`cargo check --workspace --features diagnostics` passes;
`cargo build --release -p luna` deployed to `C:\GTAVI\Larp-Runtime\bin\`
(exe + 245-file shader-replace tree). Note `TRANSLATOR_DIGEST` changed again
(#5017 sources) — one more one-time shader-cache retranslation on next run.

**Deliberately not done here (need runtime A/B or a product decision):**
FG consolidation to one path per vendor (§8, −6–8k lines); full env registry
(§3.1 — registry design + per-var default audit is a project of its own;
HOST_FLOAT/SWITCHES + stripes caching landed); god-file splits (§10.3,
mechanical but large; do file-by-file with the fmt-clean base); present-path
H1/H3 rework (occlusion backoff, tearing re-evaluation, `Present1` — needs
in-game validation); G2 bitset freelist + G3 shadow TLS cache (hot-path
perf, needs PresentMon A/B per AGENTS.md); criterion benches for the four
kernels; xasync spawn routing + SDL tick (input-latency A/B); wave-sim
purity guard F8 (crafted-shader only); `parking_lot` adoption decision
(§3.2 — `LockOrPoison` now makes it a one-line-per-lock-class swap if
measurements justify it).

## 15. Thermo-nuclear pass (2026‑12‑09)

Baseline committed first (`7a1bb469`, the §14 tree), then structure work in
separate commits so bisect stays usable. What actually moved, and why:

- **Test modules extracted from god files** (behavior-neutral, verified by
  line-multiset comparison against HEAD): `draw` (tests + 6 inline test mods +
  diagnostics `resolved_check`), `shadow` (tests + 4 + diagnostics `padded`),
  `descriptors/host` (tests 1,930 lines + `free_run_tests` + prod submods
  `drawstat`/`buffer_null`/`texture_check`), `pipeline/make`, `regions`,
  `stage`, `mouse` (2,254 lines — rebuilt cleanly from HEAD after a brace-match
  extraction cut mid-function; lesson recorded in the commit), `audio`,
  `xasync`, apps `hooks` (4 mods) and `mips` (`row_tests`). God files shrink
  by ~10k lines of tests; prod/test navigation is now per-file.
- **Retry pacing deduped**: `retry_due`/`retry_now_ms` existed verbatim in
  `descriptors/heap.rs` and `textures/heap.rs` (plus each module's own clock
  epoch). Now one `luna_core::retry` (bound, clock, test); both cells keep
  their distinct locking/payloads. −2 duplicate tests, +1 canonical.
- **Loose files grouped into topical folders** with stable module paths
  (`#[path]` in the parent decl; `crate::` paths unchanged): luna-gpu 89 loose
  → `memory/ sync/ upscalers/ diag/ device/ shader/` + 9 module roots;
  luna-loader → `hook/ tls/ diag/`; apps/luna → `nvidia/ run/ report/
  translate/`; luna-hle → `input/`; luna-shader → `container/`. Child modules
  moved with their parents (`regions/tests`, `slfg/abi`, `nis/`, `mvfg.hlsl`);
  `shader_cache.rs`'s page-boundary `#[path]` depth fixed. Docs/CI path refs
  updated (.gitattributes, AGENTS.md, PR template, releases.md, README,
  build.rs comment).
- **Cache impact:** `luna-shader` digest includes relative paths, so the
  `container/` move rotates `TRANSLATOR_DIGEST` once (one-time retranslation,
  already the accepted cost of §14/§5017 rotations). No translator logic
  changed in this pass.

**Deliberately still not done (recorded, not hidden):** prod-code splits of
`draw.rs` (~9.7k prod), `shadow.rs` (~5.9k), `host.rs` (~6.1k),
`descriptors/host.rs` (~4.6k prod after extractions) and `lower.rs` (~10.6k)
along the §10.3 seams (`draw/{record,rect,diag}`, `shadow/{cache,refresh,
report}`, host submission-vs-lifecycle). These need visibility surgery across
hundreds of internal references and per-file A/B; doing them blind in the same
session as a 309-file checkpoint would be exactly the unmeasured churn
AGENTS.md forbids. They are the next focused PRs, one file per commit.

**Verification:** `tools/verify.ps1` VERIFY OK (fmt, clippy `-D warnings`,
1,661 tests passed incl. targeted reruns, 0 failed);
`cargo check --workspace --features diagnostics` passes; release built and
deployed to `C:\GTAVI\Larp-Runtime\bin\`.

## 16. Thermo-nuclear pass 2 — prod god-file splits (2026‑12‑09)

The §15 deferral is now executed for the five named files, one file per
commit, each verified (lib + test + diagnostics builds) before the next:

- **`descriptors/host.rs` 4738 → 3583**: validate / shifts / memo / nullview
  clusters to `host/{validate,shifts,memo,nullview}.rs`; CopyMemo tests moved
  into `memo.rs` (they exercise its internals).
- **`shadow.rs` 6005 → 4121**: `shadow/{flights,registry,uploads}.rs`
  (wide-refresh workers, buffer registry, owned uploads).
- **`draw.rs` 9467 → 2099**: `draw/{picks,roots,tail}.rs` clusters, then the
  5,656-line `impl State` by method theme into
  `draw/{state_set,state_bind,state_heap,state_record}.rs`. The `once!` and
  `count_constant_view!` macros hoisted to the top of `draw.rs` (they were
  defined mid-file, inside a moved range — textual macro scope made the
  move break every call site until hoisted).
- **`host.rs` 6834 → 1196**: `host/{copies,clock,report}.rs` clusters, then
  `impl Host` into `host/{make,send,submit}.rs` by method theme.
- **`emit/lower.rs` 10696 → 1109**: `lower/{analysis,hostcfg,packed,tail}.rs`
  clusters, then the 7,093-line `impl Lower` into
  `lower/{setup,inputs,loads,operands,waves,writes,lanes,inst,sop}.rs`.
  `super::` emission-level paths adjusted one level in chunks.
- **`device/rt.rs` 6076 → 280**: `rt/{pool,counters,registry,slabs,shown,
  build,record,passes}.rs`; parent keeps decls + re-exports only.

Pattern that worked (and its failure modes, all compiler-enumerated):
contiguous ranges by doc-start walks; private cross-chunk items →
`pub(super)`; originally-`pub(super)` re-exported items → `pub(crate)` in the
child (re-export width rule); diagnostics-only items keep their cfg gates on
the re-export/import side; test-only references get `#[cfg(test)]` imports in
the parent (never widen prod visibility for tests). Two real bugs found by
the diagnostics build (which the default build cannot see): parents relying
on moved diag-only statics/fns, and sibling `super::` paths in `alu`/`mem`/
`tex`/`copy_stream` that silently pointed at the wrong module until the
split forced the issue. One flaky test fixed: `a_resident_run_takes_no_region_slot`
assumed a re-asked resident run returns the identical end; under full-suite
load pages leave the working set between asks, so it now asserts freshness
properties instead of equality.

**Verification:** `tools/verify.ps1` VERIFY OK (1,661 passed incl. targeted);
`cargo check --workspace --features diagnostics` passes; release deployed to
`C:\GTAVI\Larp-Runtime\bin\`. `TRANSLATOR_DIGEST` rotated again (lower.rs
paths/contents) — one-time retranslation next run.

**Pass 2 (same day, completed before the remaining list below):**
`device/resource.rs` 5094 → ~170 (`resource/{desc,twins,placed,memory,census,
hosted,committed,placed2}.rs` + extracted tests); `textures/events.rs`
5569 → 150 (`events/{shapes,hosted,registry,queue,drawn,lookup,held,linger,
objects,uploads,check,reporting,at,mips,tests}.rs`); `list.rs` 4430 → ~170
(`list/{access,detach,create,barriers,copies,rects,tables,counts,vtable,
state}.rs` + extracted tests); `host/list.rs` 4280 → 240
(`host/list/{plane,chunks,cardwork,deferred,batch,life,uses,notes,card,
budget,holds}.rs`). Each verified lib+test+diagnostics green before commit.
Also fixed in passing: a working-set flake in
`a_resident_run_takes_no_region_slot` (re-asked resident run may legitimately
return a shorter end under load).

**Pass 3 (same day):** `emit/bitcode/opt.rs` 4088 → 547 (`impl Module` →
`opt/{driver,i64pair,analysis,fold1,simplify,bounds,fold2,fixed,merge,dead,
usage,coalesce}.rs`); `upload/heapfeed.rs` 3993 → ~90;
`pipeline/make.rs` 3942 → 73 (13 children + 3 extracted test mods);
`emit/sites.rs` 3824 → 96 (9 children); `apps/luna/src/hooks.rs` 3800 → ~55
(18 children, renamed to avoid fn/module collisions); `textures/mips.rs`
3719 → ~285 (17 children); `descriptors/host.rs` 3713 → ~520 (both HostHeap
impls: 18 children; `once`/`once_debug` macros moved to parent);
`mouse.rs` 3593 → ~85 (24 children); `host/present.rs` 3335 → ~80 (12
children + 7 extracted test mods; one meter test expectation updated for the
new caller file name); `apps/luna/src/mips.rs` 3292 → ~85 (13 children).
Full `tools/verify.ps1` VERIFY OK (1,661 tests) after pass 3; release
redeployed (sites/opt splits rotate `TRANSLATOR_DIGEST`).

**Pass 4 (same day):** `dlssfg.rs` 3252 → ~140 (16 children via `#[path]`,
matching lib.rs's loading style); `shadow.rs` 4127 → ~290 (27 children:
both impl Shadow blocks by method theme + all free clusters);
`host.rs` 1243 → ~260 (impl Host #1/#2 + fault cluster: 6 children). This
exhausts the original §16 sequence. Full verify VERIFY OK (1,661 tests)
after pass 4; release redeployed.

**Pass 5 (same day):** the whole measured tranche —
`host/flights.rs` 3143 → ~110, `draw/state_record.rs` 3081 → 12 (single
`impl State` by method theme; originally-`pub(super)` methods use
`pub(in crate::draw)` where return types are draw-private),
`descriptors/stage.rs` 2961 → ~190, `gameinput/playstation.rs` 2915 → ~70,
`luna-formats/xma.rs` 2808 → ~35, `modules/dstorage.rs` 2792 → ~95,
`luna-shader/ir.rs` 2772 → ~50, `emit/lower/alu.rs` 2679 → ~20,
`modules/xmem.rs` 2631 → ~60, `luna-game/hooks.rs` 2609 → ~40,
`descriptors/heap.rs` 2567 → ~110, `upload/watch.rs` 2559 → ~70,
`luna-shader/structure.rs` 2518 → ~55, `diag/passrec.rs` 2504 → ~70.
One fix commit: full-workspace verify caught two narrowed/dropped parent
re-exports from splits (`view_slot_freeing` pub path for luna-hle,
`SettingsManager` alias for luna-hle settings) — restored. Full verify
VERIFY OK (1,661 tests) after pass 5; release redeployed (ir/structure/alu
splits rotate `TRANSLATOR_DIGEST`).

**Remaining >2500-line files:** none in production code — only the two
test-only files by design: `opt/tests.rs` (5766), `emit/buffer_tests.rs`
(3044). The next-largest production files are all under 2,500 lines.

## Appendix A — inventory (measured)

Rust by crate (pass-2 recount @ `6fe43c06`): luna-gpu 159,960 (148f, 18.8%
comments) · luna-shader 64,291 (71f) · luna-hle 51,057 (64f) · apps/luna 15,817
(22f) · luna-formats 9,102 · luna-game 7,720 (25.1% comments — worst) ·
luna-loader 7,451 · luna-core 1,959 · luna-pe 879 · luna-tracy 522 ·
luna-pipeline 360. Workspace: 319,313 lines, 248,793 LOC (excl. blank+comment,
pass-1 tree), 1,479 tests (48 ignored), 189 files with
`#[cfg(test)]`, 2,537 `#[cfg` sites, 78 `#[allow(` (9 clippy categories
blanket-allowed in `Cargo.toml:52-62` — narrow per-crate as §3.7).

### 16.6 Pass 6: upstream sync round 2 + profiling/logging parity (2026-12-10)

Upstream `larpcity/larp` re-checked (baseline `0d7bfe4b`, then re-fetched
mid-round; new merges #5289/#5291/#5292/#5265 absorbed where applicable).
Ports landed, one commit each, in order:

- Merged commits: reload label (#4885), gfx movie end-tag (#5233), settings
  title-values (#4406), net blocked-lookup clearing (#5128), PE SizeOfImage
  (#5173), loader bounded compare + storage free-space (#4659/#5065), RT local
  shadows next-start (#5260), blank start variable (#5152), pipeline cache
  sync/reject-empty (#4355), xgamesave torn manifest (#5264) + kill-at-any-step
  tests (#5133), staged-descriptor clearing (#5145).
- Open PRs: mip0 UAV getDimensions (#5255), card-times switch words (#5283),
  Intel CPU names (#5162), window-visibility barrier (#5243), Streamline
  barred-picture extent (#5193), NGX-refuse DLSS fallback (#5174), dsp
  non-finite silence (#5132), count-only-taken presents (#5120), shadow relay
  taken-only-stored (#5122), host OOM relieve/retry (#5124), loader clwb
  page-bounded (#5126), PE shared-ordinal exports (#5127), Ultimate unlock
  (#5228), BFV detour pair all-or-none (#5125), stale-taken heap-pass skip
  (#5071), uploaded copies as card-heap pieces (#5119), view-heap clamp/headroom
  telemetry (#5085), F10 paint fast paths (#5165), SM 6.6 test skip (#5275),
  SECURITY.md (#5025, fork-adapted), benchmark flight (#5014), rect-GS cache
  (#5103 rect half; root-signature half pre-existing in fork), CI action pins
  ci.yml (#5010), reflections at GI ultra (#5225), measure fixes
  (#5274/#5280/#5281/#5282/#5289/#5292), queue-report tool port (#5270/#5284
  included), NOS horn doc (#5265).
- Log header parity (fork gap, found by audit): `apps/luna/src/report/header.rs`
  prints the aligned build/exe/os/cpu/memory/launch lines startup-report
  parses (fork previously filled only Profile), and luna-gpu prints the `gpu`
  adapter line at device creation. Bench-route log lines and frame-report
  window flow verified against fork diag present-report/card-times formats;
  `tools/verify.ps1` now also runs the python tool tests + workflow-pin guard.

Deferred with reasons: Anti-Lag 2 (#5248 + its base feature - fork has no
Anti-Lag at all; needs an AMD decision), mouse cursor under Proton (#5184 -
Proton-surface surgery, untestable here, fork ships no linux/ tree),
#5118/#5266 (fork has no `linux/`), #5291 pr-groups (tool absent), prompts-auto
#3135 + #5215 (still blocked on in-game validation), big perf PRs #5238/#5060/
#5242/#5104 (still blocked on review + hardware A/B).

Fork adaptations worth noting: #5014's deliberate-fault test uses an aligned
null deref (rustc 1.98 debug UB checks panic on the misaligned read first);
#5225's digest-tag assert dropped (fork digest is `rules_for`, fed inline);
#5103's root-signature cache was already in the fork (structural BLAKE3 key).

## 17. Frontier run (2026-12-11) — research → work → verify loop at `b9d89943`+

One AFK run, self + 4 lane subagents on disjoint files, then a second
research round. ~280 files. Cache: FULL in exactly two places (the shader
lane below and the #5475 replacement-shader wave); everything else is
Cache: NONE. Latest-log drivers: 26,509 stream-pool refusals pinning
textures at a launch budget, GPU 74–82% busy with ~15 ms between-list
gaps, 8,066 huge-indirect warnings, 5 shaders failing translation.

**Shader (Cache: FULL).** #5478 mesh core landed (`lower/meshcone.rs`:
uniformity proofs, `MeshConeBuilder`, `find_mesh_alloc` hoist with static
fallback byte-identical), remaining IR passes (s1b/s2/s4/p3c3a, BDD
bounded picker, UMin folding), #5604 wave32 ballot, #4426 rounded point
samples, #3260 SV_Target routing, #3099 digest slice. Corpus:
26,084/26,084 programs, emitted VP 14247 / mesh 8765 unchanged; 4 of 5
log-failing shaders now emit (descriptor read as data at a computed
index; 5th `dbdbf36298727135` advances to a pre-existing MASK_ELSEWHERE
refusal, still replacement-backed). Deferred: `p4_4` wave64 emulation
(needs exchange/ballot hunks), `raw_buffer_load_i32` migration (DXIL A/B
needed), scoped-keys cluster #4129/#3875/#3683 (assessed; sequence
#3099-GPU-remainder → #3683 → #3875, each with corpus DXIL A/B).

**t252 packing + t247 view addresses (GPU contracts, landed).** Raw-view
shifts pack into bits 28..29 of `t252` words (gated in the shader,
enabled once at device startup and in `translate`); pack/strip helpers
and every Entry/read site adapted; replacement shaders get stripped
words and still read `t253`. `SLOT_VIEW_ADDR` (t247, Luna-native: 2
dwords/slot of title address) allocated/bound/filled beside every
`SLOT_SHIFTS` write site (host + stage region), so dynamic descriptor
reads return real addresses instead of 0.

**VRAM.** #5694 ui_half (~96 MB at 1080p), #5693 poolheap tiles
(AliasPool −110 MB upstream-measured, wired: submit-side send +
reserved-buffer plumbing), #5690 margin `/16`→`/32`, heap cluster
(MAKE_LOCK serialization, tightest-fit, 60 s PC-empty hold, upload
spares + prewarm, slow-make logging, trims), #4650 alias-pool
`Priority::Critical`, fed-heap stripe locks + discrete-NVIDIA gate,
shim `/EHsc` hardening, mimalloc purge/commit tuning. Compaction
(#5691) stays parked: the only matched RTX 5060 A/B (#5238's close)
measured it negative.

**Elastic stream budget (the texture fix).** Raised 32 MB/frame while
refusals persist and the card stays under target, to a ceiling of the
title's own budget (auto) or our computed auto budget (launch-asked);
falls back when calm. Plus park-on-refusal in the pager (≤6×1 ms,
lock-free wait for a give-back) and lazy settle. A launch
`--stream-budget 2500` no longer starves: it can rise to the auto
ceiling (~3.2 GB on the 5060) while refusals say otherwise.

**CPU/FPS.** Heap-picks claim-before-lock + lock-free resolution phase
(#5664), merge-walk, #5402 shared persistent tables (opt-in
`LARP_SHARED_TABLES`, promote/remove plan documented), targeted copy
barriers + RT barrier predicates (#5476 remainders; LiveBuffer pool and
prepare/send split deferred as entangled), FG completions (#5668
safety deadline, #2577 4x anchor, #5697 made_shift, #4418 NGX give-up,
#5617 FSR-FG version+fallback), bounded `wait_card` (#3372), `IN_AIR`
Arc snapshot, MINES Weak prune + slot return, #3035 mip-trim skip,
#4219 recycled-clean state, #5673 graphics-queue leaf lock (all
GRAPHICS Execute/Signal/Wait/Present serialized vs the pacer),
#5646 lock-free `card_dirty` hints, #2469 commit guard (page-file
growth ceiling + 6 GiB resume hysteresis), pager settle lazy-only-on-
failure, dynamic-slot bitset, `manifest::contains`, budget-flag fix,
huge-indirect diagnostic sampled 1-in-16 and once per pipeline.

**Registry memory.** `SHADERS` is now a Weak registry (containers/
translations re-derivable; Drop-balanced KEPT), `SHARED` pendings evict
completed unheld entries past 16,384, and MiniXS Moonshot shedding
lands adapted to that design: container/DXIL bytes move to sheddable
slots at store time, shed after warmup (`LARP_SHED_DXIL`, default on,
opt-out; reload from the on-disk caches). Upstream 8 GB A/B: −820 MB
shed, peak commit −1.8 GB; re-measure on the 5060.

**Fidelity/misc.** Phone-camera photo copy-back (live-set, queue gate
wired), detile off the placing thread (snapshot + lazy thread +
fallbacks), copyback sentinel validation (#5681), oversized-swapchain
re-eval on resize, RT unbuilt-TLAS drop, ultrawide bars (#2668), input
lean (Tab+Q panel, camera-only lean), screenfx + HDR rows, live FOV
sliders, weather fix (opt-in, off by default), fgtools (OptiScaler/
MFG-unlocker detection) + slfg quiet-present diagnostic, sessionwatch
per-minute line, #4420 Streamline camera (real clip transforms; bumper
flicker fix; `LARP_SLFG_NO_CAMERA` A/B switch), prompts-auto stack
(LastInput recording, live classes + probe, #5365 cached-class sync,
#5539 mouse/right-stick icons; captures owed: door/truck-arm/QTE
device swaps, <4-count mouse must not switch), bcpack fallible Reader
+ dict bounds, ABC U30 reject, ANSI-codepage filenames, map-drag i64.

**Tier-1 audit sweep.** #5710 PE bounds, #5712 registry reserved, #3695
media UNC (incl. upstream `//` branch so `///?/UNC/host` names the
host), #2265 crash clamp, #2314 heap-size exactness, #5663 relocation
overflow, #5635 analytics null, #4668 dstorage hints, #3298 Wine blobs
skip, #3541 DXVK-not-AMD, #3284 bare-exe title dir, #2228 HID note,
#3574 solid tab, #3655 quoted settings values, #3303 log-filter warn,
#4380 XMem saturation, #4967 refusal throttle, #5614 F10 override
display, #5660 wheel panels, #5653 alias-share words, #5821 test-binary
GPU refusal, #4359 title-DLL containment, #4353 dangling-symlink policy
(+ Windows junction tests), #4585 alias pages `0xFFFF`, policy
compiled-path removal. #5195 (agility bounds) and #4870 (CPU in
recommend — no such CLI here; CPU already in the startup report) were
verified already-present/equivalent; #4414's period warn was superseded
upstream by the elastic budget (this fork's once-only starve warn at
the refusal site stands instead).

**Deferred with reasons:** scoped-keys cluster (above); #5475 Load4/fp16
families (fork semantic edits need true 3-way merges; SKIP wave +
16-bit flags already landed, DXIL −11 KB); #5655 views-before-readers
(Wine-only, inert on native Windows, unvalidatable here); #5616/#4581
(need upstream thunk-pool module / unvalidated executable-page
patching); F10 Storage tab + folder picker (#3141/#3143/#3146: ~1,800
lines + 11-locale strings, UX surface with no pillar payoff in this
run); recommend-pc bundle (no CLI here); Linux parity (no `linux/`
tree by design); tier-3 docs/test-only upstream sweep (zero behavior).

**Verification.** `tools/verify.ps1 -Full`: VERIFY OK (workspace check +
fmt + clippy `-D warnings` + all tests: luna-gpu 912, luna-hle 464,
luna-shader 244 passed + python suites). Corpus with t252 enabled:
26,084/26,084 programs, IR 40,587,437, emitted VP 14247 / CS 2677 of
2682 / mesh 8765, and `--pipelines` host-pipeline OK counts VP 14247 /
CS 2289 / mesh 8765 — identical to the pre-change baseline (389
pre-existing CS E_INVALIDARG class, no new failures). Hardware
validation owed by the user on the deployed build: ultra-quality
switch retest (fix `356ff089` + elastic), long balanced run (refusals
now bounded by elastic+park), FG pacer A/B (bat already configured),
prompts captures, Moonshot shedding A/B (`LARP_SHED_DXIL=0` control),
#5402 A/B (`LARP_SHARED_TABLES=1`), #4420 flicker A/B
(`LARP_SLFG_NO_CAMERA=1` control).

## 18. Remaining-optimizations round (2026-12-11, reviewed + verified; hardware A/B owed)

Landed in the tree (125 files incl. 5 new, uncommitted) by four parallel
lanes under a no-build constraint (user gaming; heavy CPU/GPU forbidden),
then put through a two-reviewer deslop + thermo-nuclear review (one per
lane pair) plus integrator fixes, then the full verification run once
heavy runs were cleared. Review fixes applied before verification:
drain reentrancy guard + `Defer` enum + concrete `Carried`/`CarriedVec` +
borrowed off-path slices in `list::state`/`rects` (no per-draw copies with
`LARP_DEFER_RECORD` unset); single-index creation slots; `filled_watch`
cursor rotation; maker queue moved to `workers.rs` on mpsc;
`LiveBuffer`/`SpareLiveBuffer` merged; RT targeted-barrier helper +
dead-predicate deletion; DPP guard on the `wave64_ballots` cache
(blocker: a DPP-modified guard poisoned the block-guard key) with the
valuop cache logic collapsed into `readfirstlane_exchanged`;
`exchange_vals` core under both exchange paths; `FirstLane` struct;
`tag13_gate` documented as the superset it is (witness pins both
directions); scoped/aux path lists single-sourced from `build.rs`
(`SCOPED_PATHS`/`AUX_PATHS` generated, contents tied by test);
`at_in_reach` proof carrier for the constants loads; `host_slot_load`
helper; `by_hash` tests extracted to `emit/by_hash/{tests,
tiled_shadow_tests}.rs` (file back under 1,000 lines; also fixed a
textual-port brace drop there and in the sources oracle). Verification
(observed): `tools/verify.ps1 -Full` **VERIFY OK** (workspace check +
fmt + clippy `-D warnings` lib/bins + full workspace tests: luna-shader
257, luna-gpu 947, luna-hle 474 lib tests listed, all passing incl. new
p4_4/by_hash-scoped/workers/filled/mips tests + python suites); dxc
build via the luna app build compiles all 156 replacement shaders
(`-enable-16bit-types` in `apps/luna/build.rs:155`, merged fb515ca9
output rebuilt); corpus `translate` on `shaders.rpf` identical to §17
(26,084/26,084 programs, IR 40,587,437, VP 14247 / CS 2677-of-2682 /
mesh 8765 emitted); `--pipelines` identical too (VP 14247 / CS 2289 /
mesh 8765 pipelines, same 389 pre-existing CS `E_INVALIDARG` class, no
new failures). In-game A/Bs below remain owed (ordering captures,
flicker captures, TLAS VA reuse, CardTimes FPS) on the deployed build.

- **Lane A — #5405 transactional mip publication (Half A, always-on)** +
  filled-level views (Half B, `LARP_FILLED_LEVELS` opt-in, default off):
  `Change.read_failed`/`cpu_slices`; `complete()` publishes only when every
  required piece is uploaded or inherited-copyable, all-or-nothing
  validation before any copy queues; last complete texture stays on
  failure; texevents creation-slot tracking (`handle_created`,
  `mip_slots_to_remake`) so slots are remade correctly around the exchange.
  Detile-off-thread landing preserved. New test modules ported textual-only
  (`mips/tests.rs` #[ignore]d hardware tests, `gpu_readback.rs`); pure
  `filled_tests` added at integration. In-game owed: flicker captures on a
  failed/partial read route before any Half B default promotion.
- **Lane B — `luna-shader` (Cache: FULL):** #5478 `p4_4` wave64 emulation
  production (paired v_readfirstlane exchange slot, `wave64_ballot` negated
  path + dedup, ballot tests ported); `raw_buffer_load_i32` migration at 14
  sites with upstream `proven_in_bounds` derivations (DXIL-changing:
  `.i32` ResRet loads, clamp dropped only where proven); #3099 remainder
  (package version out of the GPU build hash); #3683 CodeFeatures slice
  (scoped alike/own_bits/rayquery digests as tags 11/12/13 in `rules_for`,
  scoped+aux sources excluded from `TRANSLATOR_DIGEST`; #3875 sites-planner
  reshape deliberately not taken — the seam matches upstream post-#3683).
  One-time cache rotation for affected programs.
- **Lane C — #5475 Load4/fp16 three-way merges + #5698 subset:** 60/60
  replacement shaders merged (53 clean, 3 conflicts resolved to fork #3586
  negative-tmin clamps, 4 took-theirs, 5 already-matched); fork markers
  verified present (view-heap include, shadow-ray hoist, both SKIP forms,
  #3586 clamps); brace sanity pass. #5698: `workers::running` spawn-refusal
  wrapper (detile + make-ahead threads fall back to caller-thread work)
  and make-ahead mip textures (`make_soon` queue in records.rs); parallel
  recorder and compaction thread skipped per scope. DXIL compile-unverified
  until the dxc build in step (4).
- **Lane D — deferred list recording stages 1–2 + #5476 LiveBuffer:**
  `LARP_DEFER_RECORD` (unset/`0` off = direct calls unchanged; `1` at-once;
  `lazy`/`2`; `worker`/`3` falls back to lazy with a note — no worker pool
  yet). Queue guards only its own vec; no state mutex reintroduced; all
  `with_state` callers converted to owning (`move`/copied/`Carried`)
  closures; drain at host-list reads, tables_done, detach/cut, reset;
  title-answer-waited upscaler dispatches stay direct (`with_state_now`).
  Known unconditional cost in all modes: slice-valued entry points copy
  inputs at call time (upstream stage-1 ownership shape). LiveBuffer spare
  pool (max 8, best-fit): consecutive TLAS builds with unchanged bottoms
  reuse the same GPU VA, zero scratch copies; `title_scratch` returns the
  backing resource; targeted pre/post barriers replace the earlier
  predicates (global UAV barrier only for dynamic BLAS). In-game owed:
  ordering captures (barriers/copies/PIX) per mode, nested-drain audit,
  back-to-back TLAS VA-reuse check.
- Switches added/documented with promote-or-remove criteria in
  `docs/environment-variables.md`: `LARP_DEFER_RECORD` (off),
  `LARP_FILLED_LEVELS` (off). No other new env vars.

FPS honesty: this round removes known per-frame costs (mesh/wave64
lowering barriers, raw-load clamps, RT Load4/fp16 shader bodies, TLAS
scratch copies, mip-texture creation on the submission thread, failed-read
publication churn) but **40/50/60 FPS average remains unproven** until the
CardTimes run on a verified build. Presented rate with DLSS-G 2× is roughly
double the base-rendered rate; the 40→50→60 targets should be judged on
base-rendered average from the card-times log.

## 19. Loading crash (2026-12-11, diagnosed with DRED + debug layer; fix deployed, hardware confirmation owed)

Symptom: menu fine (60 fps), crash ~3 s into loading on both the §18
build and a repeat run. First of the run: `0x887A0005` allocations from
18:15:48.164Z (first run) / 18:25:17.906Z (diag run), ~10–20 ms after
the loading recording threads start; removal reason `0x887A0001`.
Diag run (`Profile-RTX5060-CrashDiag.bat`: `LUNA_D3D12_DEBUG=1`,
`LUNA_D3D12_DRED=1`, `LUNA_NAME_OBJECTS=1`) named it: debug error 613 ×5,
`ID3D12CommandList::DrawInstanced: The render target format in slot 0
does not match that specified by the current pipeline state... RTV =
nullptr` (PSO expects `R8G8B8A8_UNORM`), then `RemoveDevice` with
`DXGI_ERROR_INVALID_CALL`; breadcrumbs empty, no page fault — the
device was removed outside command lists, at recording time. Draws at
loading were recorded with slot 0 not really bound (none set on the
fresh/recycled list state, or a typed null view for a target with no
host copy yet) against pipelines declaring that target: the console
discards such writes, D3D12 removes the device for the draw.

Fix (keeps every optimization): `HostPipeline` now retains its declared
render-target formats (`rts`); `State` tracks slots actually bound
(`bound_rtvs`, `slot0_real`) at `targets_viewed`; `prepare_for` drops a
draw whose declared slot is unbound or a typed null in slot 0 (counted
with the other dropped draws, warned once with targets_set/views/bound/
depth context), covering draw/draw_indexed/mesh dispatches. Regression
test `declared_rt_without_real_slot_is_unbound`. Instrumentation from
the diagnosis stays: flight-recorder trail (submissions, mip batches,
RT builds, textures made; 512 entries) and reason+DRED+debug-first-error
in the clock's removal report. Hardware confirmation owed: re-run the
loading transition (CardTimes or CrashDiag bat) and check the warn
line's `targets_set`/`target_views` fields if it fires — that says
whether loading draws lacked targets entirely or only host copies.

Update (the fix's first two hardware runs crashed again at the same
loading window, guard silent, no RTV errors): the §19 guard never fired
and the first diag run's null-RTV draw messages were downstream of
recording into an already-removed device, not the cause. The standing
invalid call was enhanced-barrier discard scope: title discards to
`UNDEFINED` and layer brackets back to `UNDEFINED` emit
`SyncAfter=NONE` (debug id 1417, fired once at menu in both diag runs
on the 3840×2160 HDR target), while Luna batches following accesses —
later title lists, copyback-behind, prefix uploads — into the same
`ExecuteCommandLists` scope. At loading the follower is a racing read
of the discarded subresources, which removes the device at
ExecuteCommandLists validation (no list in flight, no page fault —
matches all three logs). Fix: lists mark discards
(`HostList::discarded`, set from title texture entries and in-list
brackets back to `UNDEFINED`); submissions split after such lists and
before copyback-behind on both late and sync paths; prefix lists execute
singleton-scoped. Guard hardened meanwhile: per-slot realness and bound
formats (`Host::rtv` reports downgrades), format comparison, first-16
warn; `set_again` marks used and zeroes bound tracking; `reset` canary;
`with_state_raw` no longer takes an optional mark. Barriers/passes/list
code is byte-identical since `b9d89943` — a pre-existing breach that
loading-time concurrency turned fatal. Hardware confirmation owed on
the deployed build (CardTimes bat; CrashDiag bat only if it recurs).

Second update (the scope-split build crashed again at the same window;
five-auditor swarm): the guard never fired and no RTV errors recurred —
the first run's RTV messages were downstream of recording into an
already-removed device. Two standing defects remained. (1) Intra-list
discards: `around()` brackets back to `UNDEFINED` with `SyncAfter=NONE`
mid-list (dlssfg dispatched, texture alias, hudless), which splitting
cannot fix; they now bracket back to `COMMON` with full sync (contents
preserved; later from-`UNDEFINED` barriers are wildcard-legal), warned
once. (2) Driver shader-heap exhaustion: every run preloads 7,730
pipelines (~0.95 GB estimated) against the 1024 MiB profile heap, nothing
ever evicted an asked-for pipeline, and no make discriminated
`E_OUTOFMEMORY`. Now: live-byte accounting (`LARP_PIPELINE_HEAP_MB`,
default 1024), idle-PSD eviction (unasked first, then LRU; in-flight
lists keep theirs), retention gated by the budget at finish,
evict-and-retry-once on OOM at the single blob-create funnel (and no
rect-fallback retry on OOM), auto-raise threshold widened to <2048 MiB.
Also from the audits: `sync_heaps` honesty (a missing host heap no
longer marks synced; the draw drops instead), stage_lists binds only
into sync-bound heaps, bind trackers keyed by list id, removal polls at
bind stages / stand entries / targets bind (localizes any residual
removal to the exact stage), DLSS first-create/evaluate logging, `!ran`
lease-drop warning. Tests: submission-grouping pure suite (7 cases,
would have caught the scope breach), extended RT-guard cases, WARP
split-scope execution test (fused form aborts the process under the
debug layer even on WARP — documented spike). Hardware confirmation
owed on the deployed build; if it recurs, the bind/stand polls and
DLSS entry logs name the exact stage/call in one run.

Third update (the `e0da2663` build crashed again at the same window;
four-auditor swarm round 2 on the 172420/172519 logs): the new polls
fired first at `stage="heaps"` in both runs and DLSS never reached
dispatch, narrowing the window to the first binds. Findings and fixes:
(1) Shader-heap theory falsified as the cause: exact blob-store sums put
the retained menu set at ~726 MiB (< the 1024 MiB profile; the same set
survived 28 min of gameplay at a 512 MiB heap on Dec-10), and eviction
as landed could never fire — accounting charged title-container lengths
(~90 MiB total, an ~8× underestimate, and the all-93,906 ceiling sits
under the old budget). Accounting now charges real blob sizes
(`take_last_blob_size` at the load/save funnels), default budget 896 MiB,
plus two leak plugs (swap-subtract in `store_made`, `Drop for Pending`);
eviction stays as loading-phase insurance, and the reactive OOM path is
known-dead (the driver removes the device instead of returning
`E_OUTOFMEMORY`: 0 occurrences in 48 logs). Falsification A/Bs if ever
needed: `LARP_KEEP_DRAWN_PIPELINES=0`, `LARP_PIPELINE_HEAP_MB=256`.
(2) `sync_heaps` cast raw title-heap pointers a recording thread could
have released after `set_heaps` stored them unheld (state held no
references, drops never swept states): freed/reused memory could reach
`SetDescriptorHeaps`. Now `set_heaps` stores only live registry heaps
and AddRefs them (released in `clear`/`Drop for State`), resolution is
cloned under the registry read lock (`live_host_heap`), and a partial
resolution binds nothing; heap drops log (first 16). (3) `rects`
`DiscardResource` (legacy API) neither marked the list discarded nor
updated tracked layouts — later barriers derived `LayoutBefore` from a
stale writable layout against the post-discard driver state. The planner
now barrier-discards writable layouts when no rects are involved
(updated `plan_discard` tests pin both branches), and the remaining
rects `Api` step marks the list discarded and records the subresources
`UNDEFINED`. (4) `bracket_in_list` now tracks the back layout actually
left (`COMMON` from `UNDEFINED`) via `stated`, ending the tracked/driver
divergence within title lists. (5) Timing-mode (`LARP_GPU_TIMING`) sync
path indexed `runs[i]` over windows split at interior boundaries —
out-of-bounds panic; windows now map to runs by start index
(`window_runs`, pure test). (6) Discriminator polls: bind-entry and
inside `sync_heaps` after resolution (`heaps-make`), removal latch
per-stage instead of one global (a victim's poll no longer silences the
culprit stage), `targets_viewed` capped at 8 render targets. Cross-list
discard scope was re-audited closed (no residual 1417 path through
`submit`). `tools/verify.ps1 -Full` VERIFY OK. Hardware confirmation
owed on the deployed build (CardTimes bat; CrashDiag only if it
recurs — the new polls then name the exact call).

Fourth update (swarm round 3: texture-creation/mip-worker audit +
twin-plane/post-draw audit, answering "not 100% — focus the lowest
confidence parts"): the texture-made flood funnel and the mip workers
are refuted as synchronous-removal callers (workers create + CPU-detile
only; the flood's last make is ≥70 ms before removal; zero creation
failures before the first `887A`). The title/pool creation funnel
(`CreateCommittedResource3`/`CreatePlacedResource2`/`CreateReservedResource2`,
the one that changed most — pool tiles) had no flight trail at all: it
is trailed now (kind, dims, layout, casts, result). The post-draw audit
confirmed the removal window `(previous tables poll, next heaps poll]`
and named the strongest remaining candidate: `Host::dsv` called
`CreateDepthStencilView` with no guard (no permission, family, or
slice checks — the class `descriptors/host/stores` documents as
device-removing on NVIDIA), first exercised on new depth textures at
loading, reachable via `targets_viewed` from `set_again` (twin pass) or
between draws. Fixes: `dsv` now guards (depth flag, depth family,
format family, mip/slice bounds) and returns `(handle, real, format)`,
nulling instead of calling the driver raw; a depth analogue of the
render-target guard (`dsv_unbound` + pure test) drops draws whose
pipeline declares a depth format (`HostPipeline.dsv_format`, new)
without a real matching view bound (`bound_dsv_real/format` tracked,
zeroed in `clear`/`set_again`); `rtv` gained the missing
`ALLOW_RENDER_TARGET` flag guard. Also: the stage-latch hash collided
(`bind-entry` ≡ `pipeline`) — stages are match-indexed now; polls
after every draw/dispatch recording funnel plus after `OMSet` in
`targets_viewed`, a first-N `twin_out` log and a plane-pass removal
poll; `reset()`'s recycled-clean skip now clears in full in release
builds too when stale bind/depth/dynamic state is present (was a
`debug_assert` canary; regression test); index formats validated to
R16/R32_UINT before `IASetIndexBuffer`; `discard_resource` and
`set_heaps` rejects logged (first-N) so the next run proves whether
those paths fire at all; `heap_buffers` removal latch is per-pass;
reserved-buffer residency-priority wart removed. Known-unfixed, not
this signature: `heap_buffers` first-pass sibling gating (execution
hazard class `0x887A0005`, excluded here by the idle submitter).
`tools/verify.ps1 -Full` VERIFY OK. Hardware confirmation owed; a
recurrence now names the exact call among draw/dispatch recording,
plane pass, view creation, heap set/resolve, or title-texture creation
in one run (a `LARP_D3D12_GBV=1` run is the next rung if it persists).

Fifth update (round 5: "work towards 100%, fix warnings too" — two
audits: remaining unguarded recording-time driver calls, and the
`heap_buffers` first-pass gate design): implemented the gate (siblings
whose bind needs `SLOT_STRIDES` now wait, bounded 2 s with
device-removed bail and degrade-to-old-behavior on expiry, on the
existing monotonic `COMPLETED` stamp via the `DONE` condvar pattern;
winner publishes before notifying; +2 tests; the winner-list-only
refresh-ordering residual is recorded as a separate follow-up).
Completed the view-creation guard surface: sampler descriptions are
sanitized on both paths (address modes 1–5, comparison 0–8, finite
ordered LODs/bias/border, named filter encodings only, anisotropy
clamp; +3 tests — the audit's reduction-type concern checked out as
valid `MAXIMUM`); `rtv` rewrites cross-family formats to the typed
copy's own (null on typeless copies) and drops the description when
nulled; clears skip guarded-out views entirely (no transition, no
clear) and mask stencil clears by format family; the DSV slice guard
gained the Texture2D arm; the twin plane pass validates its twin's
format/flags and bounds its loop by the plane's own shape; present
planes take their typed format and refuse `DENY_SHADER_RESOURCE`;
NIS checks the output's UAV flag; mvfg views typed resources in their
own format; `stage_clear_uav` gained the sampler check on the
bound-heap branch. `poolheap::send` (tile mappings) now runs before
the prefix flush so copies never land in still-null tiles. Root
slots/bounds capped (64 slots, 1024 constant dwords) at the `set`
funnel and `set_table`/`set_constants` — garbage title values can no
longer resize allocations unboundedly on recording threads (panics
proven absent elsewhere in recording paths). `input_buffers` drops
the draw when a layout-required vertex slot has no host copy (was a
zero view into execution). Warnings sweep: the `diagnostics` feature
did not compile at all (386 errors: `Arc<HostPipeline>` migration
breakage in diag-only code + import rot) — fixed; workspace clippy
`--all-targets` is now zero warnings in default config and under
`-D warnings` with diagnostics for luna-gpu/luna-hle/luna-loader
(imports gated by exact config presence computed from all four
target/feature combinations, test-module placement and style lints
fixed, two test-only re-export barrels pruned). `tools/verify.ps1
-Full` VERIFY OK; diagnostics test suites pass (luna-gpu 941,
luna-hle 464). Hardware confirmation still owed (CardTimes bat):
every recording-time driver call is now either guarded above or
proven benign-by-construction per the round-5 audit; what remains
theoretical is driver-internal/NGX behavior and the recorded
refresh-ordering residual.

Sixth update (round 6: the round-5 build is stable in gameplay but
frametimes regressed — 14.2 median presented fps vs 24.6 on the
pre-frontier baseline at identical settings/DLSS): log forensics
(`003356` vs `013540`) show GPU idle gaps ballooning (between-lists
24–28 ms vs 9–18 ms; submitting-thread stages ~2× across the board),
i.e. CPU starvation, not GPU saturation. Causes, all from the crash
rounds' instrumentation/gates, now removed without giving up their
diagnostics: (1) `device_removed()` is throttled to one
`GetDeviceRemovedReason` per millisecond process-wide and sticky
once gone — the per-bind/per-draw polls added in rounds 3–4 were
issuing thousands of DXGI calls per frame across 8 recording threads,
serializing on the runtime against the submitting thread's own calls
(diagnostic latency +≤1 ms, only matters after a removal);
(2) `set_heaps` keeps already-held heaps without re-validating under
the `SHADER_HEAPS` registry lock (the lock is now only for heaps new
to the state), and `sync_heaps` resolution reads the lock-free
published registry snapshot first (safe: callers hold the heap);
(3) the `heap_buffers` gate wait is spin-first and capped at 2 ms
(was: full pass remainder per list per frame) — longer passes degrade
to pre-gate behavior, logged once. `tools/verify.ps1 -Full` VERIFY
OK; clippy clean. GPU work per frame at matched draw counts is
~10–15% above the old baseline in the same logs (scene mix and §18
shader changes are confounds; settings/DLSS identical) — if the
re-measurement still shows it after the CPU starvation is gone, the
next isolate is the §18 wave64 production path. Hardware
re-measurement owed on this build. (The menu→loading crash itself is
confirmed fixed in gameplay on the round-5 build `fa25c9d8`.)

Seventh update (round 7: project-wide swarm review — deslop +
thermo-nuclear rounds per crate, integrator implements with
verification; net −1,772 lines since round 6, 135 files): the
round-6 CPU-starvation cuts are built on, not reverted. Luna-gpu/core
perf batch: `ready()` single-lock, single-`GetDesc` view guards,
region counters diag-gated, capability caches, per-state draw
counters, heap-pass scratch reuse, `stated_many`, photo-shape
prefilter, targeted-once `copy_wait`, sampler resolve-once,
`first_layout`, Arc-hit clone removal, sweep budget /16. HLE/apps/
small-crate cleanup: dead-code deletions (inputnames, pad AZERTY
bundle, printed-letters, Tracy dead API, core dead consts), canonical
env parsers, APU/DSP `Sender` pools, lock canonicalization,
`wide_len`, single-copy `get`/`put`, `menu_choices` table,
streamed-chunk callbacks, heap-events TLS scratch, XAsync 60 s idle
retirement, HostPolicy static patterns. Shader dedups: fold2 helpers,
`implied_bin` method parameterization, stale allows/docs fixed. Test
honesty: manual/hardware tests `#[ignore]`d with reasons, one
cannot-fail page-file test deleted, fence const test is now a const
assert, GPU harness fails loud in CI when no backend ran, CI now runs
the `luna-gpu` diagnostics suite. Canonical helpers: `luna_loader::
original/get` detour accessor replaces 43 transmute-of-load sites;
`tls_array()`/`title_tls_block()` replace 7 `gs:[0x58]` asm copies.
Three default-off, unmeasured experiments deleted outright per
promote-or-remove: CopyMemo (~680 LOC), DEFER_RECORD deferred
recording (~450 LOC; direct calls as without the switch,
`Send + 'static` tax gone), SHARED_TABLES (~370 LOC, incl. the
test-only `find_named` it alone justified). Registry keys computed
once per make (P4); test-only `Queue::push`/`pop` wrappers deleted,
tests call the classified forms (S4). Deferred with reasons, recorded
so they are not re-litigated: `take_kept`/`take_entry` dedup (S1 —
lock-ordering race semantics differ in the make window; −70 LOC is
not worth that risk), wave64/raw-load/table-shift env A/B switches
(shader audit found those paths barrier-neutral-or-better by
construction; add switches only if re-measurement still shows
GPU-side cost), VIEWS/dynamic-slot sharding, stage double-make
restructure, eviction ordered registry, submit Vec pools, trail
packed entries, giant-fn splits (submit/bind/heap_buffers/meshcone),
XAsync delayed-callback timer thread (measure first), settings STATE
snapshot. `tools/verify.ps1 -Full` VERIFY OK; workspace clippy
`--all-targets` zero warnings; diagnostics feature clean under
`-D warnings` (luna-gpu 922 passed / 39 ignored). Test census:
2,205 `#[test]`, 64 `#[ignore]` workspace-wide. Hardware
re-measurement owed on this build (same CardTimes route/settings as
`003356`/`013540`): if between-lists gaps close but graphics-queue
ms stays high, isolate the wave64/`3152c42a` newly-emitting
trace-shadow dispatches next.

Eighth update (round 8: user re-measure `022041` median 22.7 fps —
queue time healed to baseline 30.0 ms but GPU still idle 26%:
between-lists gaps 14.1 ms vs 11.9 baseline, submitter `execute`
stage 2.21 vs 0.98 ms/frame; 12-agent swarm diffing each area vs
`b9d89943`; net +406 lines — caches/indexes added, poll/wrapper
deletions offset part): (1) Execute+Signal now share one
graphics-queue hold in `send_lists`/`send_groups` (separate
acquisitions let a ~1 ms pacer Present land between them, delaying
the title submit's return; counted in the execute stage).
(2) Heap-pass gate moved from recording threads to once per
submission batch at `Host::submit` entry (lists stamp themselves via
`Deferred::heap_stamp`; same 2 ms budget, spin deleted) — in
long-pass frames the old gate charged each sibling ~2.05 ms then
timed out into the race it guards (the log shows the timeout firing
at claimed=9752); phase 2 (raise the submit-side budget once the
wait measures ~0) is owed after hardware data. (3) `State` caches
the host pipeline keyed by (pending ptr, made generation): baseline
was a lock-free `OnceLock` read, HEAD had regressed to Mutex + Arc
pair per draw across ~17 call sites. (4) `Pending` made-generation;
`evict_if_idle` now resets queue_state/done (it stranded `ready()`
on a permanent None — latent since eviction existed); SHARED
eviction throttled + warmed-eviction + drops outside the lock;
listed-batch inserts tracked; `evict_idle_to` scans throttled.
(5) Creation slots indexed by handle (native `mips_send` did a
full-map retain per handle per submission); `make_soon` queued
after dropping the MIPS lock; `before_of` fallback lazy. (6) Dead
per-entry/mid-bind `device_removed` polls deleted (the round-6
throttle makes intra-frame polls after the first return unqueried;
bind-entry/heaps-make/targets-set kept). (7) `half_target` verdict
cached per (targets_key, depth) — ui_half is active on this 8 GiB
card, so two locks per draw were being taken constantly. (8)
Heapfeed stripe 4 KiB → 64 KiB; stage sweep rotates 16/64 SHARED
shards; `card_dirty` prune-only sweeps watermarked on
`RELAY_FETCHED`; phone-photo prefilter + lock-free live counter +
alloc-free `wrote_contains`; `join_ranges` merge-join and
per-owner binary search in `touches_other`; whole-range fast path
in `read_title_piecewise`; structured (unformatted) trail entries
for submissions; `give_back` folds the `too_long` recheck into its
lock hold; per-entry `bound()`/range-alloc load-first swaps;
`releasing()` try-lock fast path; midframe observing poll gated to
`each == 1`; `#[inline(always)]` on detour/TLS helpers; one flaky
global-counter test made retry-measuring. Deferred with reasons:
discard-split precision (device-removal correctness, needs
debug-layer fused-scope test first); `take_placed` shard claim
pattern (frequency unmeasured — read the counts-diagnostics made
line first); duplicate `shadow::found` threading (`make` finds by
whole-buffer extent, `resolved` by view subrange — the past-end
edge differs, needs a dedicated test); sweep-to-reaper (rotation
landed instead); mirror/detile worker scaling (measure maker
backlog first); `complete()` footprints from cached parts
(per-subresource bytes are not exact from parts; counter only);
`live_kind` snapshot-first (caller holds no heap ref during
validation — drop race); `SHADER_AT` lock scope (0 in steady
state); shader emission (scene-matched A/B for `a53a7977`/
`915ed81e` first; trace-shadow suspect refuted — `3152c42a` was a
commit, wave64 diff is barrier-reducing); evict-reset unit test
(null COM interface fabrication is UB — verified by inspection and
the surrounding suites). Expectation set honestly: these cuts
target the measured deltas (execute +1.23, gaps +2.2 over an
already-gapped baseline); a 30 fps median needs the ~30 ms heavy
queue plus near-zero gaps — if the re-measure lands ~24–26 with
gaps back at baseline, the remaining lever is structural
submission pipelining, not more micro-cuts. `tools/verify.ps1
-Full` VERIFY OK; diagnostics suite 922 passed. Hardware
re-measurement owed on this build (same CardTimes route).

Ninth update (round 9: re-measure `134534` — median 25.9 fps,
gaps 5.3 ms (better than baseline), card 93% busy: now GPU-bound
in heavier scenes, per-draw GPU work −5.2% vs baseline; 10-agent
swarm; net +246 lines): execute-stage decomposition refuted
command-count growth (barrier diffs are count-neutral; the delta
is call-count: groups from discard splits + per-list prefix
executes + lock acquisitions). Landed: prefix lists re-batched
into one `ExecuteCommandLists` (the `around()` COMMON back-barrier
made it safe again); copyback-behind split conditional on an
earlier discard; always-on split-reason counters (discard/behind/
ends-at-write) + CARD_TIMES-gated graphics-lock-wait timing in the
submitzones report — these gate two deferred designs next round:
precise per-subresource discard splits (full design written:
per-run discard/access facts, forward pending-union, 18-case
doubt table with conservative fallbacks, WARP fused-scope test;
implement only if discard splits ≥ ~5/frame) and one lock hold
for the whole execute window (only if lock waits measure real).
Heap pass split-publish: `DESCRIPTORS_DONE` stamp before the
refresh tail; `Host::submit` waits on it (stale copies, never torn
descriptors, on tail overlap; `COMPLETED` unchanged for claim
skip). Heap stamp is now an atomic on `HostList` (round 8's move
had left 25 deferred-lock reads per submission). `ask_once`
two-phase (one guards snapshot, sorted grouped asks, per-range
fallback; test updated to grouped counts). Fill waits grouped
once per submission; prelude scratch reused with pointer-set
dedup; `IN_AIR` snapshot Arc read by `late_blocked`/
`plan_card_order` instead of cloning both range vecs;
`in_air_changed` skips unchanged publishes. `rtv` returns its
format (kills up to 3 `GetDesc`/undescribed target); root setters
single-indexed; sparse-flag load-first checks; snapshot job
quantum 1 MiB → 256 KiB; `StripCopies` counter added (stripped
table-list cache next round if the count warrants); midframe
drain gated on observing; `tried_many` batching; writing-parts
buffers swap-reused; submitzones single-timestamp transitions +
Join episodes now timed. Deferred with reasons: discard-split
precision + one-hold execute window (awaiting the counters above);
heap budget phase-2 raise (awaiting wait measurements; the one
timeout in `134534` was by a single stamp); stripped-list cache
(counter first); half-UI persistent viewport state (medium-high
risk); incremental `texevents::take` (tail-unproven, needs
window-max timing first); `PLANNED` borrow hoist (panic window
around step closures outweighs ~0.02 ms); `live_kind` snapshot
(drop race); shader emission (per-draw flat-to-down again on the
new log pair; scene-matched replay or nothing). `tools/
verify.ps1 -Full` VERIFY OK; diagnostics 922 passed. Hardware
re-measurement owed (same route); read the new split/lock-wait
line and the StripCopies count off the tablefill line.

Tenth update (round 10: full-codebase swarm — 28 review agents
over all 417,904 lines, then 20 verification agents re-reading
every cited line; net +160 lines so far because most confirmed
items are correctness hardening, with the big LOC cuts below
staged behind their gates): confirmed-and-landed in five
batches. (A) Toolchain honesty: `verify.ps1` fast mode and CI
clippy now run `--all-targets` (the fast path silently skipped
all 148 apps/luna bin tests; clippy never linted test code);
`locales/` left the docs-only CI exclusion so locale PRs run the
build job that enforces completeness (527-key parity verified).
zip-logs sought pipeline notes under `data_dir` instead of
`cache_dir`; `own_log::keep()` now runs before mods/advisor/
NvAPI lines instead of after them; shader-heap raise passes the
pre-mask exe path; `fsr_render_size` null-checks out-pointers;
out-of-range global-table blocks call the original unlocked.
(B) Sweep defers its key CAS under `e.kept` with a `used` re-read
(stale pair could evict a just-made view); `Mine` gives hoarded
slots back from the sweep's idle branch (Drop factored into
`give_back_slots`); `set_heaps` unchanged check compares nonzero
membership (1-heap slices reset `heap_tables` every re-set since
round 9); `stage_clear_uav` honors `sync_heaps` failure and
dedups held resources; `in_texture` checks dims 7/10 slice/face
ranges and `buffer_range`/`unordered_range` use checked
arithmetic. (C) Pipeline-make hardening: `make_or_refuse` on all
synchronous paths and a catching `make_here` (panic = refused
pipeline, counters restored, instead of hang/abort);
`wait_for` requeues `NOT_QUEUED` pendings on entry and per wake
(lost-requeue hang, 3 windows); evict reset stores `done=false`
inside the QUEUE lock + saturating `LIVE_BYTES` + notify;
`finished()` saturating; `waits_for_all` reads HEARTBEAT live
(first-read caching latched bounded waits on); listed-thread
`LISTED_QUEUED` released via Drop guard; duplicate `track()` at
title creation removed; `translation_defers` resets on store;
dead `leaves()`/`TranslationQueue::pop`/`key_of` deleted (tests
migrated to production paths). (D, Cache: FULL) Batched lane
reads skip DPP reads (silent wrong value for the target lane);
mesh cone refuses Constant atoms and DPP-compare Lane atoms at
plan time (static-prologue fallback instead of fatal emit);
`bool_available` rejects Constant; PS-keep-waterfall env parsed
once; `effect()` checks wave/quad before ReadNone; LShr bound
requires a provably in-range shift (test updated). (E) Listed
-shader index records its file path in `SHADER_AT` (first shed
readback reused to rescan the file; cross-test pollution caught
in verification and fixed by the path threading); warm-manifest
identity hashes the cache folder basename (moved caches keep
their manifest); virtual-drive short paths normalize `.`/`..`
like verbatim ones (mount-root escape); net guards cap
sockaddr/list counts before slicing and check the WSAIoctl
output buffer; `GetModuleFileName` defers null out-buffers to
the host. Refuted during verification (recorded so they are not
re-litigated): HUD double-restore is two different states;
`twin` WHOLE-expansion is unsafe for `twin_in` (ranged
through-rows only, gated on a `TWINS_NOT>0` repro);
`discard_textures_with_layouts` needs no `stated()` (post-state
== tracked); merge raw-load guard and `fold_mesh_wave32` guard
are correct as-is; `buffer_copy` unification rejected (past-end
semantics genuinely differ); `SHADER_HEAPS_READ` leak is
load-bearing; slice `dedup` does not exist on stable; the
DEAD-only `optimise()` panic is unreachable (effects mask
includes DEAD). Deferred with gates: discard-split precision and
one-hold execute window (awaiting round-9 split counters);
stripped-list cache (StripCopies counter running); heap budget
raise (awaiting wait counters); MRT placeholder records (draw
#1, ~20-30 LOC, next batch); plane SRV ring redesign, `late_met`
graphics-waiter gating, hudless predicate (need hardware/WARP
evidence); shader dedup program (dominators/bounds/float domains
≈ −250…−400 honest, not −910 — behind golden-digest/DXIL-diff
audits and translate A/Bs, Cache: FULL milestone); locale
parity test + 2 missing keys × 11 locales (needs translations);
half-UI persistent viewports, incremental `texevents::take`,
and other perf items (all A/B-gated per §3). `tools/verify.ps1
-Full` VERIFY OK (now with `--all-targets` clippy/tests);
diagnostics 922 passed; census unchanged 2,205 `#[test]` / 64
`#[ignore]`. Hardware re-measurement owed (same CardTimes route;
the split/lock-wait/strip lines from round 9 are in this build).

Eleventh update (round 11: batches F–N, Wave-1 simplification,
controls/raw-input overhaul, gated perf wins, Wave-2 simplification
6a–6f, and test/toolchain batch T1–T9; total delta vs round-10
`af5382c1`: 355 files, +21,525/−12,669 lines [Rust: 334 files,
+20,707/−12,659]; continuation since `HANDOFF.md` `57627af7`: 192
files, +5,960/−3,592; test census **2,327 `#[test]` / 65
`#[ignore]`** workspace-wide, +122 tests vs round 10):
(1) **Hardware baseline (`20261213-225430`, deployed post-wave-1
build `41729847` / `0ceff08e`):** no crash across ~2 h run; heavy-
window medians 25.2 fps, gaps 8.6 ms, execute 2.21 ms, card busy
84%, 6,761 draws/f (scene-mix confounded vs round-9 `134534` 7,649
draws/f / 93% busy — controlled same-route rerun required before
attributing `mips_send`/`tex_drain`/`small_send`/`notsent` deltas).
First readings from the round-9 counters: discard splits median 0,
**p90 34.6/frame, max 38.1** (gate ≥~5/frame MET); `StripCopies`
median 0, **p90 29/frame, max 94** (gate MET); graphics-lock wait
median 0 µs, p90 618 µs, max 1,360 µs (borderline — A/B-gated);
frame-wait overlaps **0** in 1,452 windows (reserve fix unneeded);
roots missing at bind **0.0** in 1,452 windows; heap-pass timeout
**1** (`claimed=290176 done=290175`, off-by-one — phase 2
unjustified); chunk-consolidation drop line **0** hits.
(2) **Batches F–N + Wave-1 (pre-handoff):** F (`WaitOnAddress`,
wake gating, stall warn, Place names), G (MRT placeholder drops,
`DirectMemo` epoch, root-UAV retry, `heap_tables[2]`), H (CI/
toolchain: `--all-targets`, linux/MSRV/fast jobs, feature checks,
audit, locales parity; PowerShell 5.1 quoting bug in `verify.ps1`
locales parity check fixed via stdin pipe), I (`state_record` twin
`at[]`/retake bitset, descriptors null writes), J (settings live-
sync/batch saves, 11 locales × 531 keys parity, single-source VK
table, geometry dedup), K (`luna-shader` Cache: FULL dedups), L
(pipeline root/make dedups, `send_range`, stall reclaim), M (HLE
audio `WordAccess`/workers, storage S2–S13, `host_opt`, F10
mousehook), N (textures publication gate, shadow stamp-after-copy,
upload helpers), and 6 Wave-1 simplification commits across
`luna-shader` (Cache: FULL) and `luna-gpu`.
(3) **Controls & Raw Input overhaul (`44d75c59`, `02304544`):**
studied VODKA (GPL-3.0 compatible; selective latency ideas adapted
without swapping our stack). Added dedicated `HWND_MESSAGE` raw-
input thread (`luna-raw-input`, `RIDEV_INPUTSINK`, `ABOVE_NORMAL`)
for mouse (1000 Hz+ motion, raw buttons, wheel) and keyboard
(`RIM_TYPEKEYBOARD`) decoupled from the title's once-per-frame
`PeekMessage` pump, with a 1 s ownership watchdog fallback;
indivisible `AtomicPair` + `LookMotion` + `LookInputBlock`
(`TickLock`) + `BLEND_LATCH` (`ENGINE_TIME_MS`); fixed
`keyboard_state.rs` `GetAsyncKeyState` race via rising-edge
`LATCHED_KEYS` + active-only stuck-key reconciliation; multi-press
`Taps` queue (`KEEP=1s`, `MOST=8`) enabled whenever KB/M mapping is
active; `MouseButtonLatch`, `WheelNotches`, Per-Monitor V2 DPI-
aware clip/DPI/size handlers, double-click handling, and
`LARP_DUALSENSE=auto` double-controller mount fix (+14 unit tests).
Settings live-vs-pending accuracy: `graphics_preset` and Controls
rows apply live; `look.rs` help notes driven by
`extra::start_needs_restart`; `panel_scale` resets to `default_of`
(100%); `extra::fixed()` checks `LUNA_*` aliases without locking
`Store::Controls`; sensitivity matches nearest offered step.
(4) **Gated perf wins landed (`ab64d2cd`, `790a34ea`, `570f6ee2`):**
stripped-list cache (3-state inline `StrippedCache` on `Built` +
`Source::StrippedTable(At)` + `tablefill::N::StripHits` counter +
unit test); precise per-subresource discard splits
(`HostTexture.pooled`, `Named.touched_whole`,
`HostList.entered_pooled_unsynced`, `layouts_submitted_with_scope`,
`SubSet`/`RunScope`/forward pending-union `group_ends`, zero-
overhead `!any_discarded` fast path, 10 unit tests + WARP
`warp_executes_disjoint_discard_and_access_in_one_scope`); streaming
single-pass `shadow/registry.rs::window_snapshot`, `upload/heapfeed`
spare shrink/drop outside `feed()` lock, and presized `copied`
`FastSet` in `textures/send.rs`.
(5) **Wave-2 simplification 6a–6f (`cbc7553f..f9183f6d`):** device/
list/present/diag (6a), HLE audio (6b), HLE storage/files/net (6c),
settings/input/game (6d), `apps/luna` plus all 4 release warnings
and 4 pre-existing clippy errors fixed (6e), small crates C2–C13
(6f). **C1 (`luna-formats/src/texture.rs` strip-pair merge behind
`const DETILE`) benchmarked and REVERTED per the `< 2%` gate:**
release `detile_bench --ignored` regressed +3.6% to +16.2% (e.g.
`2K RGBA8 64KB_S mip0` detile 523.34 → 608.34 µs, `4K BC7 64KB_S
mip0` 520.32 → 546.32 µs) because hoisting `as_chunks` out of the
`ly` loop is load-bearing for LLVM codegen.
(6) **Test & toolchain batch T1–T9 (`a62be5c0..9fe9d638`):** T1 CI
fail-loud skip guards across non-shader and shader tests; T2
`emit::validator::validate_or_ci_fail` across all 20 DXIL validator
sites (verified `CI=true LARP_DXIL=Z:\nonexistent\dxil.dll` fails
loud locally); T3 4-stage GPU test harness unification
(`GPU_TEST_LOCK`, `Host::new_warp`, shared `test_buffer`/
`test_transition`/`run_dwords`, 3× `run_both_backends` dedup,
wrapper removal); T4 `luna_gpu::test_support::run_child_test` (+
local `xgamesave::run_crash_step` with streaming-kill rationale);
T5 `luna_core::test_support::TempDir` (`test-support` feature); T6
flake fixes and 5 s spin deadlines across `luna-gpu`; T7 vacuous-
test hardening (`streamed`, `mip_bias`, `state_heap`, `bitcode::opt`
CFG/phi + pinned `(len, blake3)` goldens, `tests/sources.rs`
decl/import scan 9 → 13); T8 missing coverage (`evict_if_idle_with`,
`carddirty::sweep_needed` 8-combo table, `wait_heap_stamp_on`,
`in_air_changed`, `ask_once` run-head fallback); T9
`#![warn(clippy::undocumented_unsafe_blocks)]` enabled on
`luna-core`, `luna-pe`, `luna-formats` (+ 11 `// SAFETY:` comments
in `bcpack`).
(7) **Intentionally deferred / needs user decision:** all `HANDOFF.md`
§8 items left untouched (FFT stages 0/1 fold, `TitleAdapter`/
`EnvSource` removal, `host!` macro retirement, Start RESET guard
variant, `by_address`/`texture_drain`/`holding`/`SHOWN_IN` merges,
`store.rs` env-precedence unification, episode RAII guard, crash
`sse4a` merge, dead-settings orphan policy, `ucrtbase.dll` census,
native-speaker review of 10 machine-drafted locales, Controls QoL
§3d scope). HW/A-B-gated perf items remain parked pending a
controlled same-route rerun (one-hold execute window, F3/F6 lock
hoists, SDL tick 1→4 ms, oversubscription extension, heap-pass
phase 2, frame-overlap reserve, chunk-consolidation fallback).
§5.1 tiled-shadow 7 no-WHOLE programs remain open for wave32
hardware repro + screenshots.
(8) **Verification:** `tools/verify.ps1 -Full` VERIFY OK (`luna`
157+11, `luna-core` 52, `luna-formats` 74, `luna-game` 95,
`luna-gpu` 967 incl. `legacy_windows_blobs_are_ignored_and_incomplete_identity_reuses_only_memory`,
`luna-hle` 504, `luna-loader` 71, `luna-pe` 18, `luna-pipeline` 8,
`luna-shader` 265+31, doc-test 1, Python 103 + security guard,
locales parity OK); `luna-gpu --lib --features diagnostics` 974
passed / 0 failed / 40 ignored; diagnostics and `luna-shader
--features host` clippy clean under `--all-targets -D warnings`;
release build `cargo build --release -p luna` 0 warnings. Deployed
to `C:\GTAVI\Larp-Runtime\bin\luna.exe` (prior build backed up as
`luna.exe.prev-0ceff08e`); pushed `main` + `luna/arch-reorg` and
moved annotated tag `v1.0.0`.
(9) **Hardware confirmation (`luna-profile-20261214-110409.log`,
3 h 14 min on `abdd1de8` / `5b6d223c`, same settings: 1080p DLSS
Balanced, FG 3x, full textures, 100% densities, RT low):** zero
crashes, zero errors, zero hitch warnings, zero FG timer resets,
dedicated raw-input thread active (`raw_keyboard=true`). Gameplay
(>1k draws, n=1,219): median **27.4 fps** (mean 28.3), **36.5 ms**
frame time (present p95 41.6 ms, p99 45.9 ms), **3.3 ms** CPU prep,
**91%** GPU busy, peak VRAM **6,443 MB** (median 6,083 MB). Heavy
(>=4k draws, n=838) vs prior wave-1 run `20261213-225430`: gaps
**8.64 → 5.40 ms** (−37.5%), NotSent **6.16 → 3.43 ms** (−44.3%),
card busy **85% → 93%**, discard splits **33.53 → 28.41/frame**
(max 38.14 → 31.84), copyback-behind splits **4.05 → 0.00/frame**,
`execute` 2.21 → 2.13 ms, `tex_drain` 1.03 → 0.93 ms, `mips_send`
0.57 → 0.41 ms, `small_send` 0.41 → 0.27 ms, `sweep` 0.19 → 0.10 ms,
`begin` 0.53 → 0.46 ms; frame-wait overlaps 0 (2,297 windows); roots
missing 0; heap-pass timeout 1 (`claimed=16923 done=16922`). Two
concrete leads for the next pass: (a) `glock wait` rose to med 702 µs,
p90 **1,231 µs**, p99 2,716 µs (max 6,289 µs) — strongly justifies
A/B-testing the one-hold execute window next; (b) `StripHits` was **0**
across all 2,297 windows while `StripCopies` remained med 25 / p90 52 /
max 254 — inspect why `Built::stripped` is not hitting on replaced
stages.

Twelfth update (round 12: GPU-utilization & CPU submit/recycle bottleneck
pass from `luna-profile-20261214-110409.log`, Cache: NONE):
(1) **Forensic findings (heavy >=4k draws, n=838):** GPU graphics queue
34.25 ms vs 39.15 ms total frame time (93% heavy / 91% gameplay busy).
Between-lists idle gaps totaled 5.40 ms med (8.95 ms p90): `NotSent`
3.43 ms (p90 6.53 ms), `SentNotBegun` 1.09 ms, `lists of one submission`
0.89 ms, timestamp read-back overhead 0.67 ms (absent in non-profile
play). All 52 CPU groups reported `SERIAL=0` (not core-bound), while the
submitting thread + `larp-land` suffered severe lock/split churn: 28.41
discard splits/frame (`ends-at-write` 0.00, `copyback-behind` 0.00) drove
~65–70 `graphics_queue_lock` acquisitions/frame (`glock wait` 704 µs med /
1,236 µs p90 / 2,716 µs p99 / 6.29 ms max; `execute` 2.13 ms med / 7.74 ms
max), `LATE_MOST = 256` stalled heavy 213-list frames at 1.2 frames in
flight (`most` p99 4.78 ms / max 8.53 ms while dynamic single slots peaked
at 12.4% and staged at 8.0%), `detach()` took 426 spare-pool locks and 213
`Vec` allocations/frame (`queue` 1.07 ms med / 1.99 ms p90 / 7.15 ms max),
`recycle()` released dynamic slots one range at a time (`land` 8.44 ms med
/ 10.80 ms p90, contending on `SHADER_HEAPS` + `HostHeap::next` with all
52 recording threads), and `layouts_submitted_with_scope` did O(N²)
`accesses` scans over ~100 textures × 213 lists/frame (`preludes` 0.76 ms).
`StripHits == 0` traced to `stage_list_memo` catching repeated identical
binds before `StrippedCache` plus replaced stages hitting the `viewed`/
`reach` uncached branch or single-use transient tables (not a cache bug).
(2) **Six focused commits landed (all `Cache: NONE`):**
  - `50022595` — single-hold `Host::send_groups` combining `take_copy_wait`
    + all split `ExecuteCommandLists` + tail `Signal` under one
    `graphics_queue_lock` hold, skipping redundant `q.Signal` calls on
    scope-only discard/copyback splits (`GroupEnd { at, signal }`); +test
    `mixed_discard_and_ends_at_write_align_signal_groups_with_marks`.
  - `bf32d880` — exact alias-pool 64 KiB heap-tile footprint (`PoolSpan`
    with coalesced sorted tile runs) on `HostTexture` and `HostList`,
    eliminating false discard splits between disjoint alias-pool textures;
    +test `pooled_unsynced_reentry_splits_only_when_heap_tiles_overlap`.
  - `ac8e488f` — raise `LATE_MOST` from 256 to 512 (comfortably inside
    `IDLE_MOST = 1024`, ~2.4 heavy frames overlap, eliminating `most`
    mid-frame stalls).
  - `c278aa85` — batch `detach()` `IDLE`/`SPARE_STATES` pops into two lock
    holds per submission and replace per-list `seen` `Vec<usize>` with
    `order` slices; +2 tests in `detach_batch_tests`.
  - `7698e1d8` — `give_back_many` (with `count_ones()` fast path when
    `kept.is_empty()`) + `HostHeap::release_many` + `release_dynamic_many`
    across `State::clear`, `Drop`, `tables_done`, and whole-batch
    `recycle()` (preserving release-before-`held`-drop order); +test
    `give_back_many_releases_multiple_ranges_with_and_without_kept`.
  - `936d5a4a` — filter `layouts_submitted_with_scope` against
    `discarded_keys` (iterating the smaller of `discarded_keys` vs `named`)
    and gate `entered_pooled_spans()` on `seen_discard_pool`.
(3) **Verification & deploy:** `tools/verify.ps1 -Full` VERIFY OK;
`cargo clippy -p luna-gpu --all-targets --features diagnostics -- -D warnings`
clean; `cargo test -p luna-gpu --lib --features diagnostics` 978 passed / 0
failed / 40 ignored; `cargo build --release -p luna` 0 warnings. Deployed
`C:\GTAVI\Larp-Runtime\bin\luna.exe` (18,566,144 B, SHA256
`82130DC2E458FAAD7428075B93429D24E17C9C98E3331EC364114B632FF2D2E6`, prior
backed up as `luna.exe.prev-5b6d223c`). Next hardware run should verify
drops in `discard` splits, timed `glock` acquisitions/wait, `execute`,
`most` p99, `queue`, `preludes`, `land`, and `NotSent` gaps / card busy %.

Thirteenth update (round 13: A/B analysis of `luna-profile-20261214-150832.log`
vs `110409.log`, texture stability/blurriness & VRAM-reset fixes, and remaining
queue-lock/recycle contention reduction — all `Cache: NONE`):
(1) **A/B verification of round 12 (`150832` split at `20:02:30` DLSS Balanced
-> Performance, heavy `>=4k draws`):**
  - Balanced A/B (`n=768` vs old `n=838`): `discard` splits/frame **28.41 ->
    6.85 (−75.9%)**, `most` p99 **4.78 -> 0.03 ms (−99.4%)**, `execute` med
    **2.13 -> 1.57 ms (−26.3%)**, `lists of one submission` gap **0.89 ->
    0.73 ms (−18.0%)**, `title_exec` med **7.84 -> 6.98 ms (−11.0%)**,
    `glock_acqs`/frame **70.3 -> 43.9 (−37.6%)**, `preludes` med **0.76 ->
    0.70 ms (−7.9%)**, Balanced FPS **25.5 -> 25.8 med / 29.6 -> 30.1 p90**
    and frame p99 **50.80 -> 48.00 ms (−2.80 ms)**.
  - DLSS Performance (`n=407`): **28.9 med / 31.9 p90 / 34.5 p99 fps** (GPU
    gfx 27.47 ms = 36.4 fps GPU capacity vs 34.60 ms frame time, exposing
    `NotSent` = 5.71 ms under elevated 2.4-core background PC load and
    remaining ~40 `glock_acqs`/frame + `land` = 8.84 ms).
(2) **Three root causes found in `150832.log`:**
  - *Blurry/unstable textures (cause A — `DynamicGovernor`):* at `18:22:49`
    (14 min in), soft over-target VRAM (`6,240 MB` vs `target = 6,200 MB`,
    still `640 MB` below OS budget `6,880 MB`) cascaded `stage 0 -> 1 -> 2 ->
    3 -> 4` (**`max_tex_dim = 256` px**) in 18 s and never recovered because
    recovery demanded `used <= budget - 1024 MiB = 5,376 MB` (below steady
    game baseline).
  - *Blurry/unstable textures (cause B — `AutoDrop` Level 2):* at `19:38:51`
    in a 95-draw menu (`used = 6,334 MB`), a 1-second WDDM budget dip
    (`system` briefly `< 6,334 MB`, immediately back to `6,403 -> 6,896 MB`)
    piggybacked on accumulated soft `over_streak >= 3` to jump `AutoDrop`
    `1 -> 2` (quarter-resolution textures), which then stayed pinned for the
    remaining 1h20m because recovery required `used <= 5,560 MB` and zero
    stream refusals.
  - *Upscaler mode-switch VRAM leak & 292–422 ms freezes:* cycling
    `upscaler_mode` 6x (`20:02:30`–`20:03:42`) leaked `alias pool, shared`
    **313 -> 631 -> 932 -> 982 -> 1,258 MB** (staying stuck at 631 MB = 2x)
    and triggered 19 `regions` ERRORs (0 errors during 2h48m of normal play)
    because `reclaim_for_frame_reset()` did not synchronously release DLSS FG,
    hudless, freed `poolheap` layouts, or deferred `kept` descriptor-heap COM
    refs.
(3) **Five focused commits landed (all `Cache: NONE`):**
  - `eebe4a4d` — cap `DynamicGovernor` soft over-target at Stage 1 (`2048px`),
    local `--card-budget` overrun at Stage 2 (`1024px`), reserve Stages 3–4
    (`512`/`256px`) for real OS DXGI overrun (`used > system`), widen hold/
    cooldown timers, and fix recovery (`stages >= 2` recover at `used <=
    target`; `1 -> 0` uses reachable `1/16` headroom `256..=512 MiB`); +6
    `governor_tests`.
  - `fd69178b` — synchronously release DLSS FG, hudless, freed `poolheap`
    layouts, and retired/stale `kept` descriptor-heap COM refs during
    `reclaim_for_frame_reset()` after GPU drain; +test
    `frame_reset_reclaim_synchronously_drops_retired_release_entries`.
  - `1e57fab5` — fuse `card_clock` fence signals into existing queue holds
    (`send_groups`, `send_lists`, `run_own`, `finish_graphics_list`,
    `flush_graphics_prefix`, `execute_prelude`) via monotonic `next_sent`
    outside `clock.state` (keeping `graphics_queue_lock` a strict leaf lock)
    and defer `sends_signal` to `send_groups`'s tail fence on `GRAPHICS` when
    async compute is idle (`signalled[COMPUTE] == 0`); +test
    `sends_signal_defers_only_on_graphics_when_compute_is_idle`.
  - `3cf2887d` — require sustained OS budget overrun (`over_os_streak`) for
    `AutoDrop` Level 2 (never jumping `1 -> 2` on a 1-tick WDDM dip) and
    recover `2 -> 1` cleanly once `used <= target` (with `1/16` margin for
    `1 -> 0`); +test
    `auto_drop_ignores_single_wddm_dip_for_level_2_and_recovers_below_target`.
  - `705a614d` — batch `HostList::release_into` scratch-chunk returns into one
    `give_chunks` lock hold per landed submission in `list::recycle`; +test
    `host_list_release_into_resets_scratch_cursor_without_leaving_chunks_behind`.
(4) **Verification & deploy:** `tools/verify.ps1 -Full` VERIFY OK;
`cargo clippy -p luna-gpu --all-targets --features diagnostics -- -D warnings`
clean; `cargo test -p luna-gpu --lib --features diagnostics` 982 passed / 0
failed / 40 ignored; `cargo build --release -p luna` 0 warnings. Deployed
`C:\GTAVI\Larp-Runtime\bin\luna.exe` (18,581,504 B, SHA256
`E6E24F8460BB6AB5E3247AFC24BBF0F09537215E6A9DC0B8E9AF87BE140B09D7`, prior
backed up as `luna.exe.prev-82130dc2`). Note on `HANDOFF.md` §5.1 (7 no-WHOLE
tiled shadow programs): audited `pairs.rs` + `valuop.rs`/`valuhead.rs`
(`console_lane`, `WAVE_READ_AT`, `v_permlanex16_b32`, `dpp`); no trivial
lowering bug found — requires shader-corpus disassembly + hardware screenshot
A/B (`Cache: FULL`) before enabling `Rule::LanePairs` on those 7 hashes.

Fourteenth update (round 14: verification of `luna-profile-20261214-190948.log`,
GTA-style sticky positional radial wheel, event-driven input poll wakeup,
batched `stage::Live`/allocator-lease recycle, and long-session OS-budget
texture recovery — all `Cache: NONE`):
(1) **Round-13 hardware verification (`190948`, 2 h 07 min, DLSS Performance,
983 gameplay / 731 heavy windows):**
  - **0 ERRORs, 0 FG timer resets, 0 hitch warnings** across 2 h 07 min.
  - `glock_acqs`/frame dropped **43.9 -> 20.4 (−53.5%; −71.0% vs 110409)**;
    `land` dropped **8.89 -> 8.06 ms (−9.3%)**; `NotSent` dropped **5.68 ->
    5.22 ms (−8.1%)**; `most` stayed **0.02 ms med / 0.03 ms max**;
    `DynamicGovernor` recovered `1 -> 0` cleanly and kept textures sharp for
    88 min until long-session driver/PSO `nopool` growth (+650 MB over 90 min,
    `1,165 -> 1,815 MB`) nudged VRAM 24 MB past the 6,830 MB DXGI budget at
    `23:38:20`, after which Stages 3–4 could not recover because VRAM settled
    at `6,712 MB` (under OS budget `6,830 MB`, above `--card-budget` target
    `6,200 MB`).
  - Input audit pinned why the weapon/radio wheel felt unusable with mouse:
    `flight.rs` routed `HUD_QUICK_SELECT` mouse deltas through
    `smooth_mouse_stick` (velocity filter that snaps to `(0, 0)` 40 ms after
    stopping and scales by low camera `sensitivity = 0.20`), and `gameinput:
    poll` slept blindly for 8 ms between key/click/wheel reads.
(2) **Four focused commits landed (all `Cache: NONE`):**
  - `810af895` — `RadialWheelStick` in `mouse/drag.rs` + `mouse/flight.rs`:
    sticky positional virtual stick on the unit circle (`RADIAL_WHEEL_RANGE =
    120` counts, sensitivity-independent, never Y-inverted, discards stale
    pre-open camera delta, holds highlighted slice while stationary, clears
    camera motion on wheel enter/exit, allows `I/J/K/L` override); +test
    `radial_wheel_stick_discards_pre_open_delta_holds_slice_and_resets_on_close`.
  - `d05e3f3d` — `PollWake` Condvar in `gameinput.rs` woken by real key
    press/release transitions in `keyboard_state.rs` (ignoring key-repeat) and
    mouse button/scroll edges in `rawinput.rs`, plus 4 ms cadence while the
    radial wheel/puzzle drag is active; +2 tests (`poll_wake_tests`,
    `record_key_edge_reports_only_real_transitions_not_key_repeats`).
  - `cc17919f` — batch `stage::Live::end_many` (one `ORDER` lock/submission),
    `allocators::release_leases_batch` (one `FREE` lock/submission, resetting
    outside `HostList::leases` lock), and `query::OnList::has_work()` fast
    path on `query::close`/`reset` (marking `touched` in `OnList::hold`); +test
    `live_end_many_removes_all_taken_serials_in_one_order_lock`.
  - `237170d9` — recover `DynamicGovernor` Stages 3–4 back to Stage 2 once
    VRAM returns under `f.system` (even while above local `--card-budget`) and
    recover `AutoDrop` Level 2 back to Level 1 once `used <= target.max(system
    - budget/32)`; +test
    `governor_stages_3_and_4_recover_to_stage_2_once_back_under_os_budget`.
(3) **Verification & deploy:** `tools/verify.ps1 -Full` VERIFY OK;
`cargo clippy -p luna-gpu --all-targets --features diagnostics -- -D warnings`
clean; `cargo test -p luna-gpu --lib --features diagnostics` 984 passed / 0
failed / 40 ignored; `cargo build --release -p luna` 0 warnings. Deployed
`C:\GTAVI\Larp-Runtime\bin\luna.exe` (18,591,232 B, SHA256
`32CB85513A2A3E3B109595FF4DFDCA83C88ECDACC87155858C1156FBD3FD0826`, prior
backed up as `luna.exe.prev-e6e24f84`).

Fifteenth update (round 15: mission explosion `0x887A0006` GPU hang diagnosis
and GPU indirect-draw clamp, sustained Tab/radio hold radial wheel activation
with release confirmation latch, and live-switching driving key-cap prompts —
all `Cache: NONE`):
(1) **Round-14 hardware verification & crash root cause (`230413`, 818 heavy
windows prior to crash):**
  - Pre-crash performance improved across the board vs Round 13 (`190948`):
    heavy FPS med **27.30 -> 27.50** (max **38.4 fps**), `card_busy` **88% ->
    89%**, `gpu_between_lists` **7.10 -> 6.32 ms (−11.0%)**, `gpu_not_yet_sent`
    **5.21 -> 4.20 ms (−19.4%)**, `ecl_ms` **6.73 -> 6.41 ms**, `sub_land`
    **8.06 -> 7.88 ms**, `sub_execute` **1.54 -> 1.47 ms**, `sub_tex_drain`
    **0.91 -> 0.82 ms**, `sub_mips_send` **0.44 -> 0.39 ms**, peak VRAM
    **6,586 MB** (staying below 6,849 MB DXGI budget with zero Stage 3/4
    texture drops).
  - *Mission explosion TDR root cause (`230413.log` L29465–L29468):* 7 ms
    before submissions `1826251`–`1826264` hung the GPU for 6.29 s
    (`0x887A0006`), four `DrawInstanced` indirect draws from a `taken=true`
    1920 B buffer (`0x15f374750`) carried garbage float bits (`0xC1871603`,
    **3,246,867,971 vertices**) and executed unclamped because `draw.rs` only
    logged 1-in-16 calls without invoking `indirect.rs`'s existing GPU clamp
    compute shader (`MOST_DRAW = 2^23`).
(2) **Three focused commits landed (all `Cache: NONE`):**
  - `ff800e41` — expose `indirect::record_looks_oversized` and
    `indirect::bound` in `crates/luna-gpu/src/device/indirect.rs` and route
    oversized CPU-peekable records (or unpeekable `taken` `DRAW|INDEXED|MESH`
    indirect buffers) through the GPU compute clamp shader right before
    `ExecuteIndirect` in `crates/luna-gpu/src/draw.rs`; +test
    `record_looks_oversized_catches_huge_counts_and_accepts_normal_draws`.
  - `11ef47a3` — add `RadialWheelStick::update_gate` with 100 ms sustained
    hold fallback (`Tab`/LB or driving `Q`/`radio_vks`) and 35 ms release
    confirmation latch in `mouse/drag.rs`, `mouse/flight.rs`, `mouse/eval.rs`,
    activating sticky positional mouse selection on both weapon and radio
    wheels even when `HUD_QUICK_SELECT` does not fire; +3 tests.
  - `c7625266` — add `Style::KeyCapsDriving` (`LOOKS` 3 -> 4, `larpLook0..3` /
    `larp_look.L3`), `bound_keys_driving` (`H` on X, `Space` on A, `E` on LS,
    `Q` on D-pad Left, `W`/`S` on RT/LT, `LMB` on RB, `Shift`/`Ctrl` lean),
    lock-free `DRIVING_PROMPTS_ACTIVE` updated by `mnk_pad` (`driving &&
    !cinematic && !lb_held`), and live switching in `apps/luna/src/run/run.rs`;
    +tests in `luna-game`, `luna-hle`, and `luna`.
(3) **Verification & deploy:** `tools/verify.ps1 -Full` VERIFY OK;
`cargo clippy -p luna-gpu --all-targets --features diagnostics -- -D warnings`
clean; `cargo test -p luna-gpu --lib --features diagnostics` 985 passed / 0
failed / 40 ignored; `cargo build --release -p luna` 0 warnings. Deployed
`C:\GTAVI\Larp-Runtime\bin\luna.exe` (18,605,056 B, SHA256
`3CA78D7DE4275F230825D8CA099C0790E8B5B8245AA19BB249BA7B0C4FBF4984`, prior
backed up as `luna.exe.prev-32cb8551`).

Sixteenth update (round 16: queue-lock fusion on graphics prefix lists and
DLSS FG presents, per-list COM QI / empty-lock / scratch elimination, batched
`texevents`/`mips` drain locks, cached `GlobalMemoryStatusEx` headroom, and
Streamline resize graphics-queue drain — all `Cache: NONE`):
(1) **Measured bottlenecks targeted from `230413` (818 heavy windows):**
  - `gpu_between_lists` **6.32 ms med / 10.12 ms p90** (`gpu_not_yet_sent`
    **4.20 ms med / 7.34 ms p90**, `gpu_sent_not_begun` **1.33 ms med / 2.42 ms
    p90**), `glock_acqs` **19.5/frame** (`glock_wait` **430.6 µs med / 1,000.6 µs
    p90 / 3,574.9 µs max**), `ecl_ms` **6.41 ms med / 8.90 ms p90**
    (`sub_execute` 1.47 ms, `sub_tex_drain` 0.82 ms med / 1.64 ms p90,
    `sub_preludes` 0.69 ms over 231 lists/frame, `sub_mips_send` 0.39 ms med /
    1.50 ms p90, `sub_steps` 0.37 ms over 231 lists/frame), and `sub_land`
    **7.88 ms med / 10.44 ms p90**.
(2) **Five focused commits landed (all `Cache: NONE`):**
  - `7c93cdf9` — fuse internal graphics-queue texture `prefix_lists` directly
    into `Host::send_groups`'s single `graphics_queue_lock` hold (ahead of
    `copy_wait` so texture uploads still overlap PCIe copy-queue DMA) whenever
    `Host::should_defer_prefix` holds (late `GRAPHICS`, async compute idle, no
    readback-owned buffer uploads), removing 1 `graphics_queue_lock` + 1
    `card_clock` signal + 1 FG preemption window per submission; +test
    `prefix_lists_defer_only_for_late_graphics_with_idle_compute_and_no_readback`.
  - `e60f6ee6` — add `Host::run_own_and_present` and fuse `dlssfg::Presenting::show`
    backbuffer composite submission + `Present` into ONE `graphics_queue_lock`
    hold (keeping lock-free `PresentPart::PacerPresent` timing inside and
    `submitzones::present_called` outside), removing 3 more `graphics_queue_lock`
    acquisitions/frame at 4x FG and preventing title submissions from wedging
    between FG backbuffer copy and `Present`.
  - `7b682856` — cache `list_base: ID3D12CommandList` once in `Host::make_list`
    (eliminating ~231 COM `QueryInterface` calls/frame), mirror `leases[LEASE_LIST]`
    in atomic `has_list_lease` (eliminating ~231 `leases.lock()` calls/frame in
    `released()`), add `LIST_SPARSE_NAMED` / `LIST_SPARSE_ENTRIES` bits so
    `skippable_after_steps`, `layouts_submitted`, `layouts_submitted_with_scope`,
    `Touch::of`, and `clear_impl` skip empty locks, avoid the second
    `self.deferred()` lock in `run_deferred` when `copies.is_empty()`, skip
    allocating `waits_by_list` when `!any_waits`, and reuse thread-local
    `SubmitScratch` (Drop-cleared of COM/Arc refs on every exit path); extended
    `skippable_after_steps_guards_barriers_queries_and_preserves_untouched`.
  - `66339f99` — batch `texevents::linger_many`, `texevents::handles_sent`, and
    `mips::sent_many` into single lock holds per drain, collapse `texture_drain`'s
    dual `seen`/`copied` `FastSet` pass into one pass, and reuse thread-local
    scratch in `texture_drain` and `mips_send`; +test
    `empty_batches_for_linger_many_and_handles_sent_are_no_ops`.
  - `a773fd4f` — unify and cache `GlobalMemoryStatusEx` `(avail_phys,
    avail_pagefile)` for 1 s in `host::memory_headroom()` (shared by
    `available_physical_ram` and `detile::staged_cap`), drain `queues[GRAPHICS]`
    via bounded fence wait (`Host::drain_graphics_queue`) when `slfg::resizing()`
    turns DLSS-G OFF before `ResizeBuffers` / window recreation (`REVIEW.md`
    §13.3 H4), and deduplicate repeated identical `ResizeBuffers` error warnings;
    +test `headroom_cache_ttl_and_probe_return_consistent_values`.
(3) **Verification & deploy:** `tools/verify.ps1 -Full` VERIFY OK;
`cargo clippy -p luna-gpu --all-targets --features diagnostics -- -D warnings`
clean; `cargo test -p luna-gpu --lib --features diagnostics` 988 passed / 0
failed / 40 ignored; `cargo build --release -p luna` 0 warnings. Deployed
`C:\GTAVI\Larp-Runtime\bin\luna.exe` (18,626,560 B, SHA256
`AA6A4C24CE5FE35E54B0FC5BE62533A447CC3CF3EF3FE8A57990EDA57BD9B337`, prior
backed up as `luna.exe.prev-3ca78d7d`).

Seventeenth update (round 17: hardware confirmation of rounds 15–16 in
`luna-profile-20261215-113308.log` + vehicle free-camera `F8` capture guard
and stepped non-persistent vehicle radio menu navigation — all `Cache: NONE`):
(1) **Hardware log confirmation (`luna-profile-20261215-113308.log`, 72 heavy
    windows, 7,636 draws/frame vs 6,153 in `230413`):**
  - Round 15 indirect-draw clamp (`ff800e41`) intercepted 5 corrupted `kind=2`
    indirect draws (`copy=[2139029631, ...]`, `[2147484140, ...]`) cleanly with
    zero crashes or device removals.
  - Round 15 driving key-cap prompts (`c7625266`) rendered into the icon movie
    (`bytes=26710`), and `Tab` weapon wheel (`11ef47a3`) activated via key hold
    with smooth sticky mouse selection.
  - Round 16 submission optimizations reduced `glock_acqs` **19.5 → 13.35/frame
    (−31.5%; −81% vs Round 11)**, `sub_tex_drain` **0.82 → 0.53 ms (−35.4%)**,
    and `sub_preludes` **0.69 → 0.62 ms (−10.1%)**.
(2) **Two focused commits landed (all `Cache: NONE`):**
  - `f1201129` — guard `VK_F8` vehicle camera auto-center cycling behind
    `owns_capture(target)` and update `VEHICLE_AUTO_CENTER_MODE` in-memory only
    (instead of silently overwriting `controls.ini`, which in `113308.log:316`
    let a stray loading-screen `F8` flip `vehicle_auto_center` from `off` to
    `on` and persist `vehicle_auto_center = 1` over `LUNA_VEHICLE_AUTO_CENTER=0`);
    explicit saves stay in `F10 -> Controls`. Restored `vehicle_auto_center = 0`
    in `C:\GTAVI\Larp-Runtime\controls.ini`; +test
    `f8_auto_center_cycle_requires_active_capture_and_stays_in_memory`.
  - `c053d248` — separate the driving radio / quick menu (`Hold Q`) from the
    circular `Tab` weapon wheel (`RadialWheelStick`, preserved verbatim) via a
    new non-persistent `SteppedMenuStick` (`RADIO_MENU`) where each scroll-wheel
    notch (queued with a 40 ms neutral gap so rapid multi-notch spins never merge)
    or dominant-axis mouse swipe (`RADIO_STEP_X = 95`, `RADIO_STEP_Y = 140`,
    `RADIO_AXIS_BIAS = 1.25`) emits one finite 60 ms right-stick pulse and
    returns immediately to `(0.0, 0.0)` with a 110 ms swipe cooldown; suppress
    redundant `wheel_scroll_buttons` (`D-pad Left/Right`) while `RADIO_MENU` is
    active and pass `weapon_wheel_active` (not `radio_menu_mouse`) into
    `apply_driving_overrides` so `W`/`S` throttle/brake stays active while
    browsing the radio; +test
    `stepped_radio_menu_emits_single_non_persistent_pulses_on_swipe_and_scroll`.
(3) **Verification & deploy:** `tools/verify.ps1 -Full` VERIFY OK;
`cargo test -p luna-hle --lib` 511 passed / 0 failed / 10 ignored;
`cargo clippy -p luna-hle --all-targets -- -D warnings` and
`cargo clippy -p luna-gpu --all-targets --features diagnostics -- -D warnings`
clean; `cargo build --release -p luna` 0 warnings. Deployed
`C:\GTAVI\Larp-Runtime\bin\luna.exe` (18,629,120 B, SHA256
`862174F6697E38783E9A15AC202069ECBC5FFA4A67E3F4C9C6EAAE13953F6C55`, prior
backed up as `luna.exe.prev-aa6a4c24`).

Eighteenth update (round 18: 28-minute log analysis of
`luna-profile-20261215-120036.log` + passenger/focus shooting fix + explosion
256 ms GPU freeze & artifact fix + CPU/submit/VRAM optimizations — all
`Cache: NONE`, hardware-universal with runtime detection & fallbacks):
(1) **Hardware log baseline (`luna-profile-20261215-120036.log`, 286 heavy
    windows, 28-minute zero-crash session on RTX 5060 + Ryzen 5 5500X3D):**
  - Overall: `fps` med 27.30 (p10 22.80 / p90 34.90), `ms` med 36.70, `ft_p95`
    42.80 ms, `ft_p99` 47.40 ms, `gpu_busy_%` 80% med / 88% p90 (CPU-bound:
    `between_lists = 9.47 ms` med / `13.92 ms` p90, dominated by
    `not_yet_sent = 7.36 ms` med / `11.12 ms` p90; `land = 7.27 ms` med /
    `10.06 ms` p90, `snapshots = 0.62 ms`, `begin = 0.49 ms`).
  - Explosion bottleneck (`L3397`, `L3403`, `L3411` at `15:12:27`): Round 15
    intercepted corrupted unsplit `kind=2` compute dispatches
    `cbf9b65f2249ba96` (`[16646144, 1, 1]`, `0x00FE0000`) and
    `585ecfc8622dffca` (`[357735, 1, 1]`), preventing a TDR crash — but the
    HLSL clamp ran `min(given, 65535)` instead of zeroing unsplit garbage,
    dispatching 65,535 garbage threadgroups (`256.058 ms` single-dispatch GPU
    freeze, `275.7 ms` frame spike, corrupted lighting/particle buffers).
  - VRAM/texture fidelity (`L476`, `L7440`): explicit `--stream-budget 2500`
    caused 14,961 stream refusals (16.28 GB); `AutoDrop::step` dropped texture
    detail 0 → 1 at +4 s on a single transient load-in refusal burst despite
    >1 GB free VRAM headroom while elastic streaming was expanding.
  - Hardware feature check: `D3D12_HEAP_TYPE_GPU_UPLOAD` (ReBAR / Above 4G
    Decoding) already active on RTX 5060 (`L120`, `L122`) with automatic
    `DEFAULT`/`UPLOAD` fallback on non-ReBAR GPUs; L3 cache placement
    (`placement.rs`) detects single 96 MiB 3D V-Cache CCD (`0-11`).
(2) **Five focused commits landed (all `Cache: NONE`):**
  - `e6e782b0` — `luna-hle`: add `apply_passenger_fire` so `Seat::Passenger`
    `LMB` emits `RB` (`RIGHT_SHOULDER`, vehicle fire) alongside `RT` (turret /
    scripted focus fire) whenever the radial wheel is closed and
    `right_trigger_vk` is not bound to a mouse button; suppress `apply_lmb_melee`
    (`X` injection) while aiming (`left_trigger > 0.5`) so scripted weapon
    handoffs never cancel fire on `RMB + LMB`; promote `vehicle controls: seat
    changed` to `info!`; +tests (`passenger_lmb_adds_rb_fire_unless_wheel_open_or_rt_bound_to_mouse`,
    aiming case in `lmb_melee_only_on_foot_unarmed_and_when_on`).
  - `d79a3073` — `luna-gpu` (`device/indirect.rs`): in `rkind == 2` HLSL,
    zero unsplit compute dispatches whose `x`/`y`/`z` exceeds D3D12's 65,535
    per-axis limit instead of clamping to 65,535 garbage threadgroups (keeping
    `split == true` / `OVER` multi-part dispatches untouched); verified
    bit-exact on RTX 5060 hardware (`clamp_shader_executes_bit_exact_on_hardware`
    Case 5 + `native_gather_dispatch_records_on_gpu`).
  - `92f4b700` — `luna-gpu` (`host/`, `list/detach.rs`, `settling.rs`): add
    read-first `HostList::mark_sparse` to eliminate ~40k+/frame redundant
    locked `sparse_flags.fetch_or` RMWs on recording threads; guard `deferred`
    and `scratch` cleanup/queries with free bits `LIST_SPARSE_DEFERRED` (`1<<14`)
    and `LIST_SPARSE_SCRATCH` (`1<<15`); add `list::recycle_batch` with
    reusable TLS `RecycleScratch`, O(1) `ran_mask` (replacing O(N²)
    `ran.contains`), zero redundant `scratch_kept()` locks after `release_into`,
    and single-pass batched release across all landed flights per `larp-land`
    wakeup; +tests (`host_list_mark_sparse_guards_deferred_and_scratch_flags`,
    `build_ran_mask_handles_duplicates_and_out_of_bounds_indices`).
  - `f2e99422` — `luna-gpu` (`shadow/flights.rs`, `descriptors/heap/waiting.rs`):
    run `take_snapshots` inline on the submitting thread when total bytes fit
    in one L2/L3-hot `WIDE_JOB` (256 KiB) with re-entrancy-safe TLS buffer
    capacity reuse (skipping `Vec<Job>`/`Box`/`Arc<WideBatch>`/`Condvar`
    overhead on small batches); batch-drain `WAITING` in `make_waiting` under a
    single lock hold with TLS buffer reuse; +tests
    (`run_snapshots_matches_inline_and_wide_paths_bit_exact`,
    `drain_waiting_batch_removes_matching_dedups_and_leaves_unmatched`).
  - `bb1408ce` — `luna-gpu` (`memory/cardmem.rs`): require `AUTO_OVER_WINDOWS`
    (3 consecutive 2 s windows) of stream-pool refusals before `AutoDrop`
    0 → 1 when VRAM still has comfortable headroom (`used <= target - budget/16`),
    while preserving immediate reaction whenever VRAM is tight; +test
    `auto_drop_ignores_transient_refusal_burst_with_ample_vram_headroom`.
  - `3c7cecce` — `luna-gpu` (`memory/pager.rs`): fix `elastic_next` so
    `card > target` never grows the elastic stream budget (even with fragmented
    `texheap` free space) and immediately contracts unused elastic headroom
    toward `ELASTIC_BASE` even when refusals are still occurring against the
    inflated cap; runtime launchers (`Play-RTX5060-8GB-Optimal.bat`,
    `Profile-RTX5060-CardTimes.bat`, `Profile-RTX5060-CrashDiag.bat`) and
    `options.ini` switched from manual `--stream-budget 2500 --card-budget 6400`
    to automatic DXGI card + elastic stream budgeting (with `LUNA_TRIM_V2=1`
    aligned in `Play-RTX5060-8GB-Optimal.bat`).
(3) **Verification & deploy:** `tools/verify.ps1 -Full` VERIFY OK;
`cargo clippy -p luna-gpu --all-targets --features diagnostics -- -D warnings`
clean; `cargo test -p luna-gpu --lib --features diagnostics` 993 passed / 0
failed / 40 ignored (`pager::` 11/11 passed after `3c7cecce`); RTX 5060 GPU
hardware tests `clamp_shader_executes_bit_exact_on_hardware` and
`native_gather_dispatch_records_on_gpu` both passed; `cargo build --release -p luna`
0 warnings. Deployed `C:\GTAVI\Larp-Runtime\bin\luna.exe` (18,636,288 B, SHA256
`A7D70C9A757A31FB6CD5B840AD82426AEE0BA062FDDA1E9F47C04286B9CF7375`, prior
backed up as `luna.exe.prev-b79e2d89`).

## Appendix B — verification (re-run me)

```pwsh
cargo check --workspace --all-targets        # ✅ 15.9s warm @ 6fe43c06 (pass 2)
cargo clippy --workspace --all-targets --message-format short
cargo fmt --all -- --check                   # ❌ 250 files differ (6,651 hunks)
git ls-files | measure tracked bytes         # 611 files, 61.1 MB; hlsl 46.2 MB (75.6%)
```
Censuses were scripted regex/brace counts over `*.rs` excluding `target/` —
exact numbers in §§1–4; pass-2 re-verification ledger in §13.5.

## Appendix C — web verification (2026 state)

- `gpu-allocator` 0.28.x: pure-Rust Vulkan/D3D12/Metal allocator exists with a
  D3D12 backend (docs.rs/crates.io) — viable D3D12MA alternative, §8 caveat applies.
- `rustc-hash` 2.x / `foldhash`: current consensus for internal maps
  (rustc-hash for ≤64-bit keys, foldhash for larger) — wgpu issue #6999, perf-book.
- `parking_lot` vs std Mutex (2025–26 benchmarks): std wins uncontended
  throughput marginally; parking_lot wins contention/fairness, 1-byte size,
  no poisoning — §3.2 per-class recommendation stands.
- mimalloc: still the latency-sensitive default (Microsoft research, in Unreal/
  Death Stranding) — keeper (§11).
- sccache + cargo-nextest + GHA cache: standard 2026 Rust CI diet (§9).
- `serde_json` as build-dependency for build scripts: unremarkable standard
  practice; the 279-line hand parser it replaces is the anomaly (§5).

## Appendix D - deferred ports (2026-12-10 loop)

Checked against fork markers, not ported yet:

- **#5409 pieces `FreeRuns`**: DONE in two stages (indexed free runs with
  equivalence test; then reserve/install + `acquire_room` outside-lock
  creation + `LIVE_OBJECTS` mirror). In-game A/B on allocator churn still
  worthwhile but no structural divergence remains.
- **#5405 filled mip levels** (`LARP_FILLED_LEVELS`, keep-last-complete):
  deep rework of change completion in mips/texevents plus a new
  `gpu_readback` module; fork mips split (`textures/mips/*`) has diverged.
  Visual-accuracy claim needs in-game A/B (flicker/unfilled-level captures)
  before landing.
- **#5238 texheap compaction + async PSO + best-fit**: includes `d3d12ma`
  shim changes; needs review depth + hardware A/B. Fork texheap/ownedslab
  already carries free-list reuse + zero queue, so the marginal gain over
  fork is unproven.
- **#5402 shared persistent table cache**: upstream builds on its
  `State::stand` table lists; fork's draw state has no `stand` machinery
  (own memo/stage structures), so this is a redesign against fork internals,
  plus a new opt-in env flag. Revisit only with a fork-native design + A/B.
- **#5408 list state mutexes**: DONE (access/detach/create/tables) after a
  site audit confirmed every access is recording-thread or closed-list,
  matching the invariant `earlier`/`gate` already relied on.
- **Anti-Lag 2 (#5248)**: fork has no Anti-Lag; needs the user's AMD
  decision. Skipped per standing instruction.
- **Input features #5331 (Enter account select), #5333 (Back routing in
  inspection), #5336 (Western PC controls)**: all three need in-game
  comparison (upstream itself marks it pending); #5331 also builds on the
  #3135 live-prompt machinery fork has not ported. Revisit with captures.
- **Prompt system #3135 (merged upstream)**: fork prompts predate the live
  auto-switch design; porting needs in-game validation of prompt swaps
  across devices/screens. Blocks #5331 and prompt-icon PRs (#5215/#5365/#5444).
- **#5394 (PR-body malware scan workflows)**: fork CI is deliberately lean
  (single guard script); the workflow family does not map onto it.
- **#5449 mesh-shader wave32 fold**: DONE (fold only; the `v_mbcnt` -1 fast
  path deliberately not ported — general-path semantics retained, and the
  fold rewrites tid-derived values either way). Validated by upstream's
  interpreter tests, the emit-path DXIL-validator test, and full-corpus
  translate parity (mesh 8765/8765).
- **#5459 lane-pair webs + partial-wave f16 sum**: fixes four compute
  refusals on 64-lane (AMD/RADV) hosts; byte-identical DXIL on wave32 here,
  and the wave64 paths cannot be validated on this NVIDIA machine. Defer
  until an AMD validation run is possible.
- **#5477 unified root signatures (non-AMD)**: 906-line pipeline restructure
  (canonical sampler registers + 3 shared root signatures + mixed-length
  constant diffing in `draw.rs`). Ported fork-adapted and validated
  2026-12-10, then reverted whole: full-corpus `translate --pipelines`
  against old/new exes showed identical translation outcomes but 8,314 new
  `CreatePipelineState` E_INVALIDARG failures on this machine (RTX 5060,
  driver 621.47; PR author measured success on 617.42). Isolation runs
  pinned it to canonical static-sampler registers in DXIL/PSV0 themselves
  (unified off, old flags, double-lower-only, PSV0/dx.resources
  register-sorting all still failed; sequential emit restored the old
  baseline exactly): this driver rejects non-dense static sampler registers
  at PSO creation. Revisit only if a later driver accepts them (retest:
  `translate --pipelines` failure count must return to the old baseline).
- **#5478 mesh lowering + t252 shift packing + IR passes**: 9,877 lines; the
  t252 piece (pack raw-view shifts into `t252` bits 28..29, drop the
  `SLOT_SHIFTS` load) is interleaved with the mesh-lowering rework and a new
  `known_u32_max` bounds analysis, so it cannot be sliced cleanly. Needs a
  dedicated multi-commit port with corpus DXIL A/B per stage. Reassessed
  2026-12-10: fork's `emit/bitcode/opt.rs` has since split (subfolder) and
  gained fork additions, so even the opt-pass hunks do not apply; port
  hunk-by-hunk with upstream's interpreter tests (`buffer_tests.rs` +2,224
  lines) alongside, validating IR-count deltas against the corpus baseline
  (40,632,602 IR instructions, 26,148 programs) before any in-game A/B.
  Slices landed 2026-12-10 (all corpus-neutral on `shaders.rpf` today —
  their patterns arise from the mesh slice — suite green, pipeline counts
  at baseline 14247/2289/8765): `known_u32_max`/`known_align`/finiteness
  bounds into `opt/bounds.rs` (+ upstream test), guarded i32
  `rawBufferLoad` coalescing beside the f32 one, `factor_select_i1`,
  wider-mask narrowing CSE in `merge`, `u32_bound` strengthening at the
  umin/umax folds. Remaining core: the mesh-lowering hunk itself
  (`MeshUniformCtx`/`MeshConeBuilder`/`find_mesh_alloc`, ~2,000 lines in
  upstream monolith `lower.rs` around `branch_regions`) plus t252 shift
  packing in `lower.rs`/`structure.rs`. Fork homes: new uniformity/cone
  code belongs in `lower/analysis.rs` (register any new file in
  `luna_shader::sources()`), wiring at fork's mesh lowering sites in
  `lower/lanes.rs`/`lower/mem.rs`; port `m1_*`/`p3c1_*`/`p4_1_*` buffer
  tests with it and require mesh-program IR to drop with emitted counts
  unchanged (8765 mesh baseline) before in-game A/B.
- **#5629 FG midpoint pacer**: DONE (fork-adapted `dlssfg/midframe.rs`).
  Default off on native Windows; opt in with `LARP_FG_MIDFRAME=1`, promote
  only on A/B confirmation (see `docs/environment-variables.md`).
- **#5475 RT replacement shaders at -O3**: wholesale replacement-shader
  rewrites (10k lines deleted) against runtime-coupled fork replacements
  (heap-variant builds); upstream sources cannot be dropped in safely.
  Revisit per-shader with in-game RT captures.
- **#5573 affine reset allocators**: RADV/VkCommandPool high-water
  inflation fix; on Windows D3D12 cross-thread allocator reuse has no
  equivalent pool inflation, and fork's global `FREE` pool plus
  `trim_idle` aging (#4460-equivalent) already bounds retention.
  Revisit only for Linux/RADV parity work.
- **#5559 insertq native thunk**: only matters on hosts without SSE4a
  (Intel); this machine's Ryzen executes `insertq` natively, so the
  fault-and-patch path cannot be exercised or validated here.
