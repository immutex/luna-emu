# HANDOFF — luna-emu round 11 continuation

*Written 2026-12-14 at HEAD `41729847` on `luna/arch-reorg` (local only — **not pushed**;
remote `immutex/luna-emu` `main` + tag `v1.0.0` are still at round-10 `af5382c1`).
Read `AGENTS.md` first (hard invariants below), then `REVIEW.md` §19 (rounds 1–10
detail; the eleventh update is owed). This file is the complete pending-work list
as of the wave-1 simplification integration. The user's newest priorities are
**controls quality/latency (incl. raw mouse input, VODKA comparison)**, then
FPS/fidelity/optimization, then remaining cleanup.*

## 0. TL;DR state

- **Deployed exe:** `C:\GTAVI\Larp-Runtime\bin\luna.exe` is the **post-wave-1**
  build (18,493,952 B, SHA256 `0CEFF08EC7B8F107DFD828045484CDAB45153E060C91BC5D0B1148476D7C588F`,
  built 2026-12-13 21:23 from `41729847`). Round-10 exe backed up as
  `luna.exe.prev-8c7fe6b5`; older `.prev-8ae8a203` also kept.
- **Code:** all round-11 implementer batches F–N + wave-1 simplification
  (6 areas) are committed locally. **Not pushed, not tagged, no full
  `verify.ps1 -Full` run yet for the combined tree.** First next step for a
  cautious agent: push current HEAD so work can't be lost, or fold the push
  into the final deploy step below — either way, do not let local-only commits
  accumulate further without a remote copy.
- **Working tree:** clean except untracked harness artifacts `.agents/` and
  `skills-lock.json` (skill-system files, not repo content — ignore them, do
  not commit). Stale temp worktrees may exist under
  `C:\Users\mutex\AppData\Local\Temp\opencode\` (`larp-verify` at `bb85224d`) —
  harmless; remove with `git worktree remove --force` when convenient.
- **Latest hardware run:** `luna-profile-20261213-225430.log` (analyzed, numbers
  in §2). No crash. That run was on the deployed post-wave-1 build above.
- **User's machine:** RTX 5060 8 GiB, driver 621.47, Windows 11. `ui_half`
  ("half-UI") is active on this card. User hardware-tests via the CardTimes
  bat and expects the agent to **read counter values directly from log files**
  (do not ask the user to relay numbers). Same route/settings every run or
  comparisons are meaningless (see §2 caveat).

## 1. Hard invariants (AGENTS.md — never violate)

- **PSO blob scoping** (`crates/luna-gpu/src/pipeline/blobs.rs`): never weaken
  per-adapter/per-driver/per-PIX scoping. Test
  `legacy_windows_blobs_are_ignored_and_incomplete_identity_reuses_only_memory`
  must pass.
- **Platform gating:** AMD-only / Linux/Wine-only workarounds behind
  `is_amd()`/`on_wine()` or `amd-test`/`linux-test` targets. Never break
  Windows NVIDIA `main`. (Driver 621.47 rejects non-dense static sampler
  registers — unified root signatures remain blocked/reverted, don't retry.)
- **No binaries/copyrighted assets** in repo. Promo/shader sources under
  `shaders/replace/` are **untracked local files required by the `luna` build
  script** — a fresh worktree/clone build fails without them. Build in the
  main tree; never share `CARGO_TARGET_DIR` across worktrees (stale
  build-script `CARGO_MANIFEST_DIR` poisoning cost us an hour: if the build
  script reports a wrong-tree path, `cargo clean -p luna` + touch
  `apps/luna/build.rs`).
- **Pure LF** on `linux/*.sh|env` (tree currently absent; rules already in
  `.gitattributes` + CI CR scan). **Valid `locales/*.json`** (key parity also
  CI-checked now).
- **Shader cache milestones:** `Cache: NONE` vs `PARTIAL`/`FULL` per AGENTS.md.
  Translator hashing is automatic (`build.rs collect_rs` → `TRANSLATOR_DIGEST`
  / `luna_shader::sources()`); exempt-by-path data tables are
  `emit/by_hash/*.rs` + `emit/sites/table.rs` (keyed per-program by
  `rules_for`); exempt-by-name `*test*` files / `#[cfg(test)]` modules.
  **Converse hazard: new logic under `emit/by_hash/` is never hashed** — put
  logic in hashed modules. `SCOPED`/`AUX` lists must match in `build.rs` and
  `lib.rs` (`scoped_sources()`/`aux_sources()`), same order. Any shader-source
  change rotates the digest → expect one-time retranslation; batch shader
  changes into one Cache: FULL commit and keep DXIL goldens green.
- **PR gates (AGENTS.md §3):** one focused change per PR/commit for bisect;
  regression test with every code/bugfix change; perf/shader/GPU changes need
  before/after measured evidence (same input path/cache state); state net LOC
  and any new `LARP_*` flags (default: add none). "Should this land?" gate
  before line-by-line review. Honest verification only — never check boxes
  you didn't run.

## 2. Baselines — read this before touching perf

Same parser (`agg0220.py`: heavy windows = ≥4000 draws/frame, stage medians)
on all logs. Parsers were in `%TEMP%\opencode\` (`agg0220.py`, `meters.py`,
`perf2.py`, `newlines3.py`, `newlines4.py`) — Temp may not persist; recreate
from the patterns in REVIEW.md/logs if missing. Log format: UTF-16LE with ANSI
codes; meter line regex `(\d+\.\d+) fps, ([\d.]+) ms/frame .*?(\d+) draws/frame`.

| Run (build) | FPS med | Gaps med | Execute med | Card busy | Draws/f |
|---|---:|---:|---:|---:|---:|
| `20261211-013540` pre-frontier baseline | 23.4–24.6 | 11.9 ms | **0.98 ms** | — | — |
| `20261212-022041` round 8 | 22.4 | 14.1 ms | 2.21 ms | — | — |
| `20261212-134534` round 9 | 25.9 | 5.3 ms | 2.52 ms | 93% | 7,649 |
| **`20261213-225430` round 11 wave-1 (deployed)** | **25.2** | **8.6 ms** | **2.21 ms** | 84% | 6,761 |

**Caveats, honestly:** the latest run is a ~2 h session with different scene
mix (fewer draws/frame, lower card busy) — FPS/gap deltas vs round 9 are
confounded. Before attributing anything to code, force a **same-route
rerun** (same route/settings/cache state) and compare stage-by-stage.

Stage medians, latest vs round-9 baseline: `mips_send` 0.14→0.57,
`tex_drain` 0.69→1.03, `small_send` 0.13→0.41, `sweep` 0.11→0.19,
`begin` 0.41→0.53, `snapshots` 0.60→0.72, `notsent` 3.4→6.2; `preludes`
0.61→0.58, `steps` 0.42→0.33, `ask_once` 0.10→0.08 (flat/down); `execute`
improved. Investigate the up-stages first under a controlled rerun —
candidates: batch-N publication gate / `tex_drain` copied-set filter,
wave-1 `send`/`submit` restructuring, or pure scene mix. Do not "fix" on
uncontrolled data.

### First readings from new instrumentation (latest log)

- **Submission splits** (first log carrying them): discard median 0 but
  **p90 34.6/frame, max 38.1** in heavy windows; copyback-behind p90 4.4,
  max 6.0; ends-at-write always 0. → **Discard-split precision gate (≥~5/frame)
  is MET** — implement it (design noted in REVIEW §19 round-9 notes).
- **Graphics-lock wait:** median 0 µs/frame, **p90 618 µs/frame, max 1,360**.
  → One-hold execute window is borderline-justified; A/B it, don't land blind.
- **Frame-wait overlap (F13):** **0 overlaps, max 1 in flight** in all 1,452
  windows → tick-reserve race did not occur; no fix needed.
- **Roots missing at a bind:** **0.0 in all 1,452 windows** → missing-root
  `continue` is dead in practice; keep the instrumented skip (dropping draws
  instead is now evidence-backed if ever wanted, but unnecessary).
- **StripCopies:** median 0, **p90 29/frame, max 94** → stripped-list cache
  is worth implementing (gate was this counter).
- **Heap-pass timeout:** exactly **1** (`claimed=290176 done=290175`, off-by-
  one shape, same as baseline) → **do not** raise heap-pass budget (phase 2
  still unjustified).
- 1 shader translation failure WARN (fallback, run continued); dropped
  (no pipeline) median 0, max 3/frame.

## 3. CONTROLS overhaul (user's top priority — read carefully)

User reports: controls feel **janky**; **some controls don't work properly**;
actions sometimes **don't happen immediately / are delayed and quirky** in
game; mouse input is **not raw** and raw input is wanted; plus QoL features.
Reference implementation to study for *ideas*: **VODKA
(https://github.com/skuza-oss/vodka)** — but the user explicitly says our
build is **more optimized on their PC than VODKA**, so the goal is *improve
our feel*, not replace our stack with VODKA's. Check VODKA's license before
porting any code (inspiration vs copy); measure perf before/after any port
so we don't regress FPS/execute/gaps.

### 3a. Audit every control path end-to-end (before changing anything)

Map and test each of these against actual in-game behavior (user can confirm
feel; use logs/stats for timing):

- **Mouse look:** current path is *not* raw input. Trace it fully:
  `crates/luna-hle/src/input/mousehook.rs` (batch-J RPM snapshot rewrite:
  `copy_from_title` + `hud_snapshot`, thread-local scratch, 8 ms poll via
  `gameinput.rs POLL`, camera-thread live fallback with 50 ms stale cache),
  `modules/gameinput/mouse/{store,flight,paths,setters,ini,save}.rs`,
  `mousehook` callers, sensitivity/invert application points. Identify every
  smoothing/accumulation/quantization step between physical mouse delta and
  camera turn actually presented.
- **Raw Input implementation (wanted):** register `RIDEV_RAW` (and
  `RIDEV_NOLEGACY` where appropriate) for mouse on the title window, consume
  `WM_INPUT` deltas directly, decide integration point that bypasses the
  current snapshot/poll path for look deltas while keeping the radial-wheel
  HUD detection working (snapshot path may remain for HUD state). Handle:
  pointer lock/no-cursor modes, multi-monitor/DPI (PerMonitorV2 awareness
  already handled in present code), focus loss, alt-tab, resolution/mode
  switches, and coexist-with-hook behavior (we detour title input functions —
  raw deltas must not double-apply with hooked `GetCursorPos`/clip paths).
  A/B it behind the existing settings machinery if a toggle helps testing,
  with a promote-or-remove plan per AGENTS §3 (no permanent env sprawl).
- **Controller (XInput + SDL):** `modules/gameinput.rs` hub (8 ms `POLL`),
  `sdl.rs` (1 ms `TICK`, snapshot has **no timestamp** — staleness invisible
  today), XInput path, `stats.rs` timing report (`age`, `since_poll`,
  `interval`, `to_pickup`, `to_present`, `behind`). Audit per-action latency:
  button → hub detection → title-visible state → presented frame. Look for
  quantization to frame ticks / frame-event waits causing "action happens a
  beat late" feel.
- **Keyboard:** `mouse/vk.rs` single-source `NAMED` table (batch J), rebind
  normalization, `KeyboardDriving` mode, key-repeat handling, mapping of
  NKRO/ghosting irrelevant — check scan-vs-char handling and any polling
  quantization in the keyboard path.
- **Settings-affecting-live controls (verify each actually takes effect
  immediately, in-game, with no restart and no one-frame lag beyond physics):**
  sensitivity (mouse store, tolerance-matched in Start menu `current()`),
  invert_y, wheel_invert, vehicle_auto_center (Off/Auto/On — check feel per
  mode, steering curves, return-to-center speed), keyboard-driving binds.
  Start-tab Controls now route through mouse live setters (`extra.rs`
  `controls_value`/`set`); classic tab (`menu.rs apply_control_edit`) has its
  own setters — audit both for divergence (the wave-2 simplification audit
  found the vehicle idx↔mode mapping written 3× in menu.rs in a *third*
  order `[Off,Auto,On]` vs repr `On=0,Auto=1,Off=2` vs STARTS order — do not
  unify orders blindly, it changes menu behavior; see wave-2 settings list).
- **Deferred-effect settings (by design, but check UX):** Menu-store Start
  options apply at next start with a `pending` indicator (baseline compare in
  `look.rs`); user-perceived "I changed it and nothing happened" may be this.
  Verify pending flags are accurate for every Start row (wave-1 didn't audit
  each row's live-vs-deferred truth — do it; controls rows must never show
  pending since they're live).
- **Triggers/haptics/rumble:** `install_dualsense_triggers` (run.rs),
  `ds_trigger_strength`/`ds_lightbar`/`ds_haptics`/`haptics_gain` Start
  options, rumble condvar wake (batch J), `stats::rumble` counts. Audit
  trigger thresholds/curves and rumble latency (set → motor).
- **Radial wheel / HUD-dependent mouse modes:** mousehook snapshot refresh
  (8 ms poll, RPM ≤64 KiB) and live fallback; check mode flapping between
  cursor and look modes, stale-cache 50 ms threshold, and any input swallowed
  during mode switches.
- **Prompts/glyphs:** `luna-game/src/prompts.rs` icon layout (`label()` now
  single-row; FourWay geometry pinned by tests) — verify on-screen prompts
  match actual working bindings after any remapping changes.

### 3b. Latency/quirks investigation (the "delayed actions" complaint)

Suspects to instrument (temporary, revert-before-land instrumentation is the
house pattern from the SDL-tick spec): SDL snapshot age (add `at` timestamp
temporarily), hub detection delay, mouse delta age (poll-thread vs camera
thread consumption), action→physics-tick quantization, frame-event wait
tick alignment (`sync/frame.rs` waits land on tick boundaries — an action
recorded just after a tick waits a full tick), present pacing
(frame-generation/presenter), and the 8 ms hub poll vs 1 ms SDL tick vs
title's own poll. Existing stats (`to_present` in frames) are the baseline;
extend measurement, don't guess. Gate for any tick change (e.g. SDL 1→4 ms
or hub poll rework) is the pre-registered one in §4.

### 3c. VODKA comparison checklist (study, measure, port selectively)

Fetch and read VODKA's input stack; tabulate against ours: polling
architecture (threads, periods, event-driven vs poll), raw-input usage,
deadzone handling (axial vs radial, inner/outer, response curves),
sensitivity/accel curves, trigger handling, keyboard handling, per-frame
batching, and any frame-pacing tricks. For each idea: (1) does it address a
measured jank/latency item above, (2) what's its CPU cost (our advantage is
perf — re-measure FPS/execute/gaps after), (3) license/attribution if code
is ported. Explicitly do **not** swap stacks wholesale.

### 3d. QoL features to consider (user asked for "some QoL" — propose, don't sprawl)

Candidates to evaluate with the user: per-axis sensitivity (X/Y separate),
mouse acceleration toggle/curve, deadzone configurator (inner/outer per
stick), response-curve presets (linear/aggressive/precise), controller
polling-rate selector, invert options per mode (on-foot vs vehicle vs
flying), FOV-independent look sensitivity, hold-vs-toggle for driving aids,
rumble intensity slider, trigger threshold/curve presets, keybind export/
import (share.rs already exports settings — verify controls round-trip),
and a "reset controls to defaults" action. Every new option needs: settings
catalog entry + locale keys ×11 (parity test enforces), live-apply check,
and a promote-or-remove plan if env-gated.

### 3e. Controls acceptance protocol

Same-route hardware runs with `LARP_CARD_TIMES` + DEBUG logging; report
input stats (`age`/`to_pickup`/`to_present`/`behind`, snapshot-age p50/p95
if instrumented) before/after per change; user feel-checks each build
(jank is ultimately user-judged — ask, don't assume numbers capture it).
Never regress: FPS median, gaps, execute stage vs the §2 baseline table
under the *same* route content.

## 4. FPS / bottlenecks / optimization (from latest log)

In priority order, each needs same-route A/B evidence before landing
(AGENTS §3: measured numbers or it parks):

1. **Discard-split precision** — gate met (p90 34.6/frame). Design is in
   REVIEW.md §19 (round-9 notes) — implement precision splits at discard
   boundaries; success = discard splits/frame and execute ms down on same
   route, no visual change.
2. **Stripped-list cache** — gate met (StripCopies p90 29/frame). Cache the
   stripped table lists so `binds rebuilt a replaced stage's table list
   stripped of its packed shifts` stops recomputing per bind. Success =
   StripCopies work displaced by cache hits in logs, execute/begin down.
3. **Gaps/notsent regression investigation** — gaps 5.3→8.6 ms med,
   notsent 3.4→6.2. First: controlled same-route rerun to confirm it's real
   vs scene mix. Then profile the up-stages (`mips_send`, `tex_drain`,
   `small_send`, `snapshots`, `begin`) — batch-N publication gate and
   wave-1 `send`/`submit` restructuring are the prime suspects to A/B
   (e.g. by reverting-growth analysis, not blind reverts).
4. **Execute stage 2.21 ms vs 0.98 pre-frontier baseline** — root cause
   established earlier as call-count growth (splits/prefix re-batch/locks),
   not command count and not GPU per-kind cost (per-draw was −5.2%). Levers
   in order: discard-split precision (#1), stripped-list cache (#2),
   one-hold execute window (graphics-lock wait p90 618 µs/frame — A/B with
   the lock-wait counter live), prefix re-batch tuning.
5. **Texture upload path** — `tex_drain` 1.03 ms + `mips_send` 0.57 ms
   medians are now material. Profile: incremental `texevents::take`
   (deferred earlier pending window-max timing — measure first),
   `filled_watch` cost, publication-gate overhead from batch N, and the
   F3 MIPS-lock hoist (A/B gate: `mips: a loaded level's image` zone p95 +
   frame p99, ≥60 s/route; snapshot-clone design + arena-reuse caveat needs
   reviewer sign-off recorded in the audit spec).
6. **F6 EVENT-lock hoist** — A/B gate (`texture events: a view placed` zone
   p95 + `EVENT_US`), keep `SERIAL`+decision under lock.
7. **SDL tick 1→4 ms** — measurement spec only so far (temporary `at`
   timestamp instrumentation, revert before land; gates: age p95 ≤4.5 ms,
   Δmedian detection ≤+2 ms, Δp95 ≤+3.5 ms, `to_present`/`behind`
   unchanged). Now overlaps §3 controls work — do them together.
8. **Oversubscription gate extension** — pre-registered protocol exists
   (add `TRANSLATORS_PEAK` + 250 ms overlap sampler in progress loop; adopt
   only on ≥5% wall-to-`wait_until_all_made` improvement with no p99
   regression). Snapshot-first design was rejected (drop race) — don't
   revive it.
9. **Heap-pass budget phase 2** — *not* justified (1 timeout/run). Leave.
10. **Frame-overlap reserve fix** — not needed (0 overlaps proven). Leave.
11. **Chunk-consolidation one-shot fallback** — spec'd in full (wave-10
    state-record audit), HW-gated: first grep the latest log for
    `could not be put in one scratch chunk`; land only if it fires.
12. **Half-UI persistent viewport state**, **plane SRV ring pool redesign**,
    **`late_met` graphics-waiter gating**, **hudless predicate** — all
    deferred pending hardware/WARP evidence; medium-high risk, A/B or park.
13. **WARP-spike-gated barrier semantics** — UNDEFINED-side passthrough,
    twin NONE-drop widening, `read_first` unification. All need WARP
    evidence first; do not land on reasoning alone.
14. **SHARED/Pending/LRU follow-ups** if execute doesn't drop: SHARED
    shard count, `changed()` bboxes are done (batch I span), pop_graphics
    key set is done (batch L) — re-measure before more.

## 5. Graphics fidelity (user asked for higher fidelity — investigate, evidence-first)

Pillar rules (AGENTS `goal:visual-accuracy`): confirmed bug + before/after
screenshots, hardware A/B. Investigation list, in suggested order:

1. **Tiled shadow dark blocks** — `stripped_gone.rs` comment documents it:
   the seven no-WHOLE shadow programs (lane-moving code: DPP rows,
   `v_permlanex16_b32`, `v_readlane_b32`) have no rule; on 32-lane hosts lane
   pairs "draw dark tile-sized blocks for them on foliage, fences and
   clothes… why is still open." This is a known, named fidelity bug. Start
   here: reproduce on wave32 hardware path, capture before/after.
2. **Batch-N publication gate visual check** — failed detiles now read
   null views instead of blank-but-complete textures (by design). Screenshot-
   compare streaming-heavy scenes for missing/black textures, pop-in changes.
3. **Batch-G MRT placeholder drops** — draws declaring formats in
   placeholder slots are now correctly dropped (were wrong-texture writes).
   Check for newly-missing transparencies/MRT effects that were previously
   "wrong but present."
4. **Batch-I twin last-wins** — duplicate-slot layouts with differing
   classes now take the last entry's kind (was first). Visual check on
   scenes using such layouts (rare; the change is a correctness fix).
5. **Scheduling/lighting regressions from perf work** — any stage-time win
   in §4 must be screenshot-checked (shadow/lighting/reflection/upscaler).
   `ui_half` is active on the user's RTX 5060 — upscaler quality/perf
   (DLSS vs FSR path, `mip_bias`, sharpening) is fair game for A/Bs with
   screenshots + p99.
6. **Rect-GS key invariance** — comment now correctly scopes the claim to
   *signatures* (`host.rs` rect-GS cache); the `lists`-variant
   signature-invariance assumption is named residual risk. If rect-GS
   artifacts appear, that's the first suspect (key change would be
   Cache: FULL + corpus A/B).
7. **Deferred shader fidelity items** — wave64/raw-load/table-shift env
   A/B switches (audit found barrier-neutral-or-better by construction;
   add only if re-measurement shows GPU-side cost); float-domain
   unification (`canonical_cmp`/`opposite`/`float_nonneg_info`, ~−500 LOC)
   needs golden-digest + wave32/wave64 corpus A/B before any landing.
8. **HUDless/frame-generation composite** — verify with the MRT placeholder
   change (hudless now correctly skips draws that will be dropped); check
   FG artifacts (tearing/ghosting) on the user's card.

## 6. Wave-2 simplification implementation (audits complete, not yet implemented)

All 12 simplification audits are done (reports were delivered in-session;
summaries below are the actionable residue). Wave 1 (draw, host, pipeline,
textures, shader×2) is committed. **Wave 2 = the six areas below.** Each
candidate: preserve behavior exactly, regression test per change, commit per
area. Items marked ⚠ needs user decision — do not land without asking.

### 6a. Device/list/present/diag (≈ −124 LOC)
Order: (1) collapse `with_state`/`with_state_now`/`with_state_raw` chain +
inline `host_list_raw` (−18, low); (2) `resource.rs` cfg tautology →
`any(test, diagnostics)` (−7); (3) delete copystat's 4 never-written
counters + dead `count()` (−12, diag-only — the surface's only true dead
code, grep-proven); (4) present pacing branch collapse + inline prune
(−13); (5) `with_per_monitor_dpi` helper (−12, low-med, needs Alt+Enter/
resize smoke); then (6) nullviews `take_totals`/`count_into` (−30, diag,
add in-module test); (7) detach `close_part` extraction (−16, pix mock
tests pin sequences); (9) `MappingCall` single-variant enum → fn
(−11 total, cross-crate — coordinate with HLE); (8) `take_host` prelude
(−8, med — add mock test first; `detach` must-not-take-gate edge dictates
the bool); micros: `ValueWait::read_raw` (−5), verbatim `env_on` helper
(−3 — deliberately NOT `parse_bool_default_off`, which accepts `"yes"`),
root-export tail (−4), `answer()` early return (−4).
Rejected: `SHOWN_IN`/`PRESENT_WINDOW` merge ⚠, deleting `PRIVATE_LEN`/
`NAMED_LEN`/`HAS_WAITED` mirrors (lock-avoidance fast paths), `recycle`
pre-check removal (lock order), `copystat::log` split (0 LOC churn),
generic vtable builder (slot comments are ABI docs), Console `OnceLock`.

### 6b. HLE audio (≈ −20 + readability; ⚠ FFT item)
Landable: `channels()`/`rate()` as `WordAccess` defaults (−8);
`num_partitions` mirror removal + inline `ring_next` (−6); pitch-sanitize
dedup (−5); worker-dispatch helper + delete `threads()`/`asynchronous()`
wrappers (−10); single write-layout dispatcher (−4).
Readability (+LOC): flatten `decode()` god fn (flush_tail/resolve_loop_next
extractions), extract `convert()` ingest phase, explicit loop replacing
`pump_with` retain-closure, DSP `JobInput` enum.
⚠ **Needs decision:** folding hand-unrolled FFT stages 0/1 into the generic
loop (−19) — changes signed-zero bits and adds mul-by-0/1 flops; requires a
`to_bits` old-vs-new harness + the ignored bench, and the user's call on
zero-sign equivalence. Dead-code verdict: none (snapshot's unused-looking
lock parameter *is* the mechanism — keep; `Converter.input_head` is a tested
perf feature — keep).

### 6c. HLE storage/files/net (≈ −95…−110)
Order: (2) one shared `proc_not_found` (−18; WSA `wsa_error(127)` excluded);
(3) xasync drain flatten (−12, pinned by composite-terminate test);
(1) `wide_or_narrow` helper for 10 A/W dispatches in `files.rs`
(−25…−35, closures not macro); (4)+(5) placement `chosen()` warn collapse +
QueryApiImpl dead conjunct/`text()` reuse (−11); (6) dstorage `close_lane`
Read closure (−6); then (7) `queue()` single lane lookup (−5…−8, med —
proof must be re-read on final code), (8) xg copy prelude extraction (−6,
add tile→detile roundtrip test first).
⚠ **Needs decision:** (9) retire `host!` macro (−7) — only 2 fatal-by-design
sites remain (GetCurrentProcess/Thread); converting those to graceful stubs
was explicitly rejected (silently unbinds threads). Rejected: capping
`wide_len` at files/factory readers (behavior change via `FileId::of`),
fresh Terminate-code dedupes (just landed), removing test-seam helpers,
full `copy_into`/`copy_from` merge, `Lanes::start` simplification.
S5 timer-thread/pool-cap remains **design-only** (design recorded in the
batch-M report: global timer thread + BinaryHeap, pool cap 64, spawn
degradation table — implement only after review).

### 6d. Settings/input/game (≈ −220)
Order: (1) `look::act_on` unification via `values_of`+`set_to` (−55, med —
traps: See RESET→index 2 not 0, Heap must clamp not cycle, graphics_preset
special first; Start RESET no-op rewrite must be preserved or flagged ⚠);
(2) classic Controls `saved()` helper + vehicle-order table (−32 — menu
order `[Off,Auto,On]` is a distinct third order, do not unify with repr/
STARTS orders); (3) `share.rs` bool dedup + delete `start_needs_restart`
wrappers (−35, strongest round-trip tests); (4) `choice_value()` extraction
(−14); (5) `extra::set_inner` single println tail (−18);
(6) quick bundle ≈−61: `set_language`=`select_index`, `PadState::axes()`,
`tabs()` star-match + `action_row`, mouse bool-setter helper, `QUALITY`
single-source (core const `pub`), misplaced doc comment.
Dead: `stop_playstation_rumble` wrapper (−11, zero prod callers — retarget
2 tests), `TitleAdapter::name` (removal ⚠ ADR 0004).
⚠ **Needs decision:** TitleAdapter removal (ADR 0004, −22), EnvSource/
MapEnv removal (ADR 0002, −20 — closure form), `store.rs` env-precedence
unification (changes LUNA_/LARP_ winner), Start RESET guard variant.
God-function splits (`look::view` 482 lines, `paint` 393) deferred — they
cost lines; do dedups first. EnvSpec table remains PARKED (compiler-forced
friction is desired; see REVIEW).

### 6e. Apps/tools (≈ −35 + hazard fix)
Bundle first: 5 identity `Choice::Mapped` rows → `Allowed` + delete dead
`menu_choices` derivation (`debug_assert_eq!` pair; keep the `data_subdir`
call — its side effects are load-bearing) (−9, zero-risk).
Then: heap_events `ORIGINALS[row]` → 17 named statics (≈0 LOC, removes the
file's only silent-transmute-misalignment hazard); lift all-or-none
preflight (`first_different`) beside `install_replacements` (−8±4, error
strings stay at sites); shared `scan_files` walk plumbing for shader-info +
translate (−9±5, census deliberately excluded, golden stdout/stderr
compare); `run()` decomposition (+5 honest, land prompts/resolution first,
hooks extraction last — `run.rs` was heavily edited in batch J, re-check).
Micros: fgtools `route()` allocation removal, inspect imports closure,
globaltables double-load hoist, tally printing extraction.
Rejected: generalizing bvh `place_all` ⚠ (half-placed semantics differ per
group), preamble helper, `MENU_VARS` test-table dedup (mirror *is* the pin),
splitting `subrender::place` (ordered 3→5→4 by necessity), env-word
vocabulary unification (behavior change). Dead: none.

### 6f. Small crates (≈ −260 ranked, overlaps 6d C6 — count once)
Order: (C1) texture strip-pair merge behind `const DETILE` (−60, med —
**bench gate: per-case median delta <2% on `detile_bench --ignored`
(incl. 256B cases) or reject**); (C2) one `Mip` constructor (−25, low);
(C3) detour `page_slot` extraction (−20, low); (C4) crash/console-insn
helper reuse `cmp_flags`/`gpr`/generic reader (−32, low-med + new
flag-vector test); (C5) `Target::in_block` as `matches!` (−25, low-med —
future-variant silence mitigated by `layer_default` exhaustiveness);
(C6) `set_language`=`select_index` (−8, **same item as 6d quick bundle —
do once**); (C7) PE layout readers/constants incl. new
`OPT_SIZE_OF_IMAGE` (−8); (C8) reuse `Aligned16`/`thread_start_address`
(−14); (C9) delete `write_u16/u32/u64` forwarders (−9); (C10) stub template
+ reuse `detour_found` (−10, needs new byte-pin test); (C11) detour check/
publish helpers (−14, med); (C12) slot-write raw helper (−9, med);
(C13) delete dead `dir::IAT` + `replayed()`/`REPLAYED` (−8, grep-proven,
re-verify at land time).
Rejected: EnvSource→closure ⚠ (ADR 0002), `parse_bool`/`switch::said`
merge (empty-string semantics differ), inlining `all_or_none` (sole
rollback-order pin), `unwind_into`/`unwind_copy` merge, pipeline `Flight`
redesign (RAII ordering is load-bearing), slice-based `relocate::layout`
(changes one-page safety contract), Tracy `fine()`→`OnceLock` (hot path),
crash `sse4a` merge (High-half semantics differ — correctness decision ⚠).

### 6g. Wave-1 leftovers explicitly skipped (don't redo the analysis)
`mips_send` collector merge (HW-gated), `by_address` handles-only ⚠,
`written_at` unify (would kill the pure `readback_ready` test),
bufobj decision split (high risk), `PieceInfo` struct, `Loading` Phase
enum, `texture_drain` seen/copied fold ⚠, F3/F6 lock hoists (A/B gates),
`holding`/`holding_span` merge ⚠, `apply_repl` follow-ups beyond wave 1,
episode-machine RAII guard ⚠ (panic-path `IN_WAIT` leak fix — behavior
change on panic path only, needs sign-off).

## 7. Tests/toolchain batch (T1–T8 spec'd, mostly not implemented)

Full specs were produced by a dedicated audit agent (in-session report;
key shapes below). Batch H (toolchain) already landed: verify.ps1 exit-code
propagation + security-guard/locales-parity steps, CI pinned toolchain,
tracy/aftermath/diag checks, linux-subset + MSRV-1.88-subset + fast-profile
dispatch jobs, cargo-audit, locales parity + linux CR scans, `clippy.toml`
msrv, `windows-core` dep removal, `.gitattributes` LF rules. **Remaining:**

- **T1 CI-assert-before-skip rollout** (~65 lines): canonical
  `assert!(env CI is_none, "...did not run")` inside every silent-skip test
  (mods MFG var, hle extra fixed-display, look MENU_SHOT ignored, convolution
  AVX2 gate, shader perm/rayquery `ran==0`, buffer_tests lanes, 6 WARP
  barrier skips, 2 ignored host upload tests). Good patterns:
  `luna-loader/windows.rs:879`, `buffer_tests.rs:1078`. Risk: CI runners
  must actually have SM6.6/WARP/dxil.dll — that's the point; first CI run
  validates.
- **T2 `validate_or_ci_fail` helper** in `emit/validator.rs` (NOT host.rs —
  cfg-gating) + 17 sites (lower/tests ×4, buffer_tests ×12, shader.rs
  closure) + optional 18th in perm.rs. Net ≈−50. CI needs dxil.dll (SDK on
  GH windows-latest has it; bogus `LARP_DXIL` must fail in CI mode locally
  via `CI=true`).
- **T3 GPU harness unification, staged:** Stage 0 one-line lanes lock →
  `GPU_TEST_LOCK`; Stage 1 `Host::new_warp` single constructor (−70);
  Stage 2 shared `run_dwords` + collapse 3× `run_both_backends` (−160,
  behind Stage-1 tests); Stage 3 wrapper deletion (−60). One stage per
  commit, GPU-box test runs per stage. Do Stage 0+1 first.
- **T4 child-runner helper:** new `crates/luna-gpu/src/test_support.rs`
  `run_child_test` + 5 site migrations (host switch/timing, meter ×2,
  descriptors null-desc with `--ignored` arg); xgamesave streaming-kill
  child is *not* expressible — local extraction only, with reason.
- **T5 shared `TempDir`:** `luna-core` `test-support` feature +
  `test_support::TempDir` (Deref<Path> is load-bearing); pilot =
  `created.rs` seed_tests (delete 9 manual `remove_dir_all` lines — also
  fixes panic-path leaks). Follow-ups: windows.rs/policy.rs migrations;
  store.rs keeps its READER-clearing wrapper (do not flatten); cache.rs
  TestDir lowest priority. (`#[cfg(test)]` in luna-core alone does NOT
  propagate to dependent crates' tests — feature required.)
- **T6 flake fixes:** blobs `Timed` delta asserts (tradeoff: weakens
  outside-`in_play` equality check — stated in spec); mock-global removal
  (`UNEXPECTED_MOCK_CALLS` — per-instance failures already attribute);
  HDR serial lock + restore guard; harvest shared serial lock in
  `wait_test_support` (**not** prev-delta — wrong for `fetch_max`
  counters, audit corrected this); stage `moved` vacuous assert deletion;
  `let_go_idle` swap-under-lock (all `LOOSE_LEN` stores are under `LOOSE`
  — serial-lock alternative rejected); `FREED_COUNT` delta; deadlines for
  unbounded test spins (state_heap/meter/streamed patterns in queue_tests/
  audio tests); fence `short_while` poll — **DONE in wave-1 host batch**;
  retirement `wait_for_flag` 2s→5s+sleep poll (done partially? wave-1
  pipeline agent bumped two helpers 2s→30s — unify on the 5s pattern).
- **T7 vacuous tests:** opt zero-assert test (add reached/phi asserts —
  verify by running, don't guess phi survival under ALL); flags-noop
  golden (FIRST/0 must be byte-identical no-ops; DEAD/FOLD golden
  len+blake3 pinned from first run); DESCRIPTORS_DONE param-atomics
  refactor (HeapPass `begin_on` + field; sibling test uses real `finish()`;
  extract `heap_pass_stamp/claimed` — coordinate with T6.8 deadline in the
  same hunk); streamed positive-count accumulators (assert seen>0, don't
  raise to %); `mip_bias` pure `adjust_with_mode` extraction; sources-scan
  hardening (import/declaration-line pinning, expected_refs 9→13;
  bare-identifier scan rejected — false-positive flood).
- **T8 missing coverage:** `evict_if_idle` decision+accounting extraction
  with param-atomics (zeroed-com fake HostPipeline explicitly rejected as
  UB); `card_dirty prune_only_due` pure predicate + 8-combo truth table;
  `wait_heap_stamp(done,stamp)` param (with T7.3); `in_air_changed`
  ptr_eq snapshot/restore guard test; ask-grouping boundary tests
  (GAP/MAX joins/splits — the GAP/MAX half landed in batch N via
  `each_ahead_group`; run-head view branch case may remain).
- **T9 leftovers:** `undocumented_unsafe_blocks` flip is staged per-crate
  (`clippy.toml` msrv done; ~350 sites workspace-wide by heuristic count —
  gpu 179 / hle 126 / loader 43 / shader 3; run the real lint to size it,
  flip clean crates first: core/pe/formats). MSRV job expansion to
  workspace only after lockfile is 1.88-clean (documented path).

Also from final-verify experience: release build currently emits **4
warnings in the `luna` bin** (find and fix; `verify.ps1` runs clippy
`-D warnings` on all targets). And `cargo fmt --all -- --check` at HEAD
fails on a pre-existing line under this rustfmt version (per wave-1
bitcode agent) — investigate before any wholesale reformat; format only
touched files.

## 8. Needs-user-decision list (do not land without asking)

1. FFT stages 0/1 fold (zero-sign bits + bench) — §6b.
2. TitleAdapter removal (ADR 0004) / EnvSource-MapEnv removal (ADR 0002).
3. `host!` macro retirement (intent signal vs −7 LOC).
4. Start RESET guard variant (preserve rewrite vs suppress).
5. `by_address` handles-only (missing-entry delta), `texture_drain`
   seen/copied fold (barrier edge), `holding`/`holding_span` merge
   (CAP_HITS sites), `SHOWN_IN`/`PRESENT_WINDOW` merge (lifecycle differs).
6. `store.rs` env-precedence unification (LUNA_ vs LARP_ winner changes).
7. Episode RAII guard in `wait_for` (fixes panic-path `IN_WAIT` leak —
   behavior change on panic path only).
8. crash `sse4a` vs console Extrq/Insertq merge (SDM semantics question).
9. Dead-settings orphan-line policy: strip vs comment-out-on-first-save
   (option (c) recommended in audit; interim wording already landed —
   do NOT delete a `Setting` from the catalog without this policy).
10. `ucrtbase.dll` census question (needs title PE census; no binary in repo).
11. Locale draft translations (10 locales × `ultimate_unlock` +
    `volumetrics_quality`, machine-drafted in batch J) — **native-speaker
    review required before release**; key parity passes, terminology risk
    remains.
12. Controls QoL scope (§3d candidates) — pick with user before building.

## 9. Deferred-with-gates (evidence required before landing)

- Discard-split precision — **gate now met** (§2), implement.
- Stripped-list cache — **gate now met** (§2), implement.
- One-hold execute window — borderline (p90 618 µs); A/B with counter live.
- F3 MIPS-lock hoist / F6 EVENT hoist — Tracy zone p95 + frame p99 A/Bs,
  ≥60 s/route; F3 arena-reuse-overwrite caveat needs recorded sign-off.
- SDL tick 1→4 ms — measurement spec in §4.7 (temporary instrumentation).
- Oversubscription extension — pre-registered protocol §4.8.
- Chunk-consolidation fallback — grep latest log for the drop line first.
- Plane SRV ring, `late_met` gating, hudless predicate, half-UI persistent
  viewports, incremental `texevents::take`, settings STATE snapshot,
  SHARED sharding, fence/OS counters, WARP barrier semantics, shader
  float-domain unification, wave64/raw-load/table-shift switches —
  all remain gated on hardware/WARP/corpus evidence per REVIEW.md §19.
  Do not re-litigate without new evidence; the rejected list in REVIEW.md
  (HUD double-restore, twin WHOLE-expansion, `buffer_copy` unify,
  `SHADER_HEAPS_READ` leak, slice `dedup`, DEAD-only panic) stands.

## 10. Workflow lessons (how this session ran — replicate)

- **Swarm pattern that works:** read-only review agents → verification
  agents (re-read every cited line; expect ~15% of claims refuted/corrected)
  → integrator batches A–N + wave-1, each batch: targeted tests → full
  crate suite → clippy `-D warnings` → diagnostics check → scoped commit
  (never `git add -A` across agent areas; agents must not commit).
- **Agent hygiene:** give each agent a private `CARGO_TARGET_DIR`
  (`%TEMP%\opencode\sub-target-<area>`) — shared-target contention and
  hung test binaries cost hours. **Hung-test drill:** if a `luna_gpu-*`
  test process spins with huge CPU, it's a real infinite loop (the stall
  slot bug was one — fixed in batch L): kill only your own process tree,
  fix, rerun. Check `Get-Process` before assuming a slow build.
- **Provider errors are frequent:** relaunch with "review the partial diff
  first, complete/fix rather than redo" — it worked 4×. Agents must not
  run `cargo fmt --all` in a shared tree (reformats others' in-flight
  files); integrator formats touched files at commit time.
- **Verification corrections that changed plans** (keep): fence wake gating
  is `!= prev` not `>`; `slice::dedup` doesn't exist on stable;
  `complete()` cached-footprint counters are not exact; `live_kind`
  snapshot-first is unsafe (drop race); duplicate `shadow::found`
  threading rejected; wave64 diff is barrier-reducing by construction.
- **Commits are local until pushed.** Current local HEAD `41729847` is
  ~20 commits ahead of remote `af5382c1`. Push soon (see §0).

## 11. Final integration checklist (when remaining work lands)

1. `tools/verify.ps1 -Full` (check + fmt + clippy `--all-targets -D
   warnings` + workspace tests + targeted + python tools + security guard
   + locales parity). Fix the 4 luna-bin warnings and any fmt drift in
   touched files only.
2. `cargo test -p luna-gpu --lib --features diagnostics` + shader suite.
3. Recount `#[test]`/`#[ignore]` and Rust LOC vs `af5382c1` (last count
   pre-wave-2: 224 files, +11,988/−6,833 vs baseline, i.e. net +5,155 —
   mostly tests/hardening; wave-1 simplifications already included in
   HEAD; recount after wave-2/T-batch).
4. Update REVIEW.md §19 with the eleventh update (round 11: swarm +
   verification + batches F–N + wave-1 + wave-2/T/controls as landed,
   gated items with reasons, latest-log numbers from §2).
5. Commit handoff follow-ups, push `main` + `luna/arch-reorg`, move
   annotated tag `v1.0.0`, release-build, deploy to
   `C:\GTAVI\Larp-Runtime\bin\luna.exe` backing up current as
   `luna.exe.prev-0ceff08e`.
6. Ask user to re-run the same CardTimes route; read the new log directly;
   decide discard-split/strip-cache/one-hold follow-ups from its counters.

## 12. Key files map

- `REVIEW.md` §19 — master record (rounds 1–10; eleventh update owed).
- `C:\GTAVI\Larp-Runtime\logs\luna-profile-*.log` — hardware evidence.
  Latest: `20261213-225430.log`. Baselines: `20261212-134534.log`,
  `20261212-022041.log`, `20261211-013540.log`.
- `C:\GTAVI\Larp-Runtime\Profile-RTX5060-CrashDiag.bat` — diagnostic
  (debug+DRED) bat if a crash recurs; use `bin\luna.exe zip-logs` for
  support bundles (`LARP_D3D12_DRED=1` for `0x887A0005/6` hangs).
- `crates/luna-gpu/src/host/submit.rs` — execute window, groups, heap gate.
- `crates/luna-gpu/src/draw/state_heap.rs` — heap pass, split-publish.
- `crates/luna-gpu/src/pipeline/blobs.rs` — **invariant file, do not weaken**.
- `crates/luna-shader/src/emit/by_hash/` — data tables (never logic);
  `build.rs` hashing + `tests/sources.rs` oracle.
- `crates/luna-hle/src/settings/` + `modules/gameinput/` +
  `src/input/mousehook.rs` — controls/settings surface for §3.
- `tools/verify.ps1` — full gate (now `--all-targets`).
- Parser scripts (recreate if Temp was cleared): stage-median aggregator
  and meter parser patterns are documented in REVIEW.md Appendix B;
  split/lock-wait tails are at the end of `the submitting thread by stage`
  lines (`submission groups split per frame: discard …, copyback-behind …,
  ends-at-write …; graphics-lock wait … µs/frame`); frame-wait overlap
  lines start `frame waits (LARP_CARD_TIMES):`; tablefill tail carries
  `… binds rebuilt a replaced stage's table list stripped of its packed
  shifts; roots missing at a bind …`.
