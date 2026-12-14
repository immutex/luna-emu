//! Pipeline states. Both descriptions start as on PC: the root signature,
//! then the shader stages (five for graphics, one for compute); streams
//! carry the rest of the graphics state as subobjects of the standard
//! types.
//!
//! Host pipelines are made on a pipeline's first draw, not at creation:
//! The title creates some 60,000 pipelines in its first 20
//! seconds and draws with a few dozen (decision 0007, step 3). Shader
//! containers are shared by content hash and translated once, on first
//! use (decision 0003).
//!
//! shortcut: only vertex plus pixel pipelines from streams and compute
//! pipelines get host pipelines; mesh, tessellation and geometry stages,
//! and the plain graphics description, keep their containers only. The 32-byte
//! packet after the header stays zero: titles only copy it inline, which
//! our null command-list limits keep from running.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use luna_core::LockOrPoison as _;
use std::collections::HashMap;
use std::mem::offset_of;
use std::sync::{Arc, Mutex, OnceLock, Weak};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, PIPELINE, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const PIPELINE_IIDS: [Iid; 4] = [
    guid(
        0x765a30f3,
        0xf624,
        0x4c6f,
        [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
pub(crate) struct Bytecode {
    code: *const u8,
    size: usize,
}

#[repr(C)]
pub(crate) struct GraphicsHead {
    root: This,
    /// Vertex, pixel, domain, hull, geometry.
    stages: [Bytecode; 5],
}

#[repr(C)]
pub(crate) struct ComputeHead {
    root: This,
    stage: Bytecode,
}

pub(crate) const TRANSLATION_UNTRANSLATED: u8 = 0;
pub(crate) const TRANSLATION_TRANSLATING: u8 = 1;
pub(crate) const TRANSLATION_DONE: u8 = 2;

/// Incremented whenever any shader finishes translating ([`TRANSLATION_DONE`]).
pub(crate) static TRANSLATION_DONE_SEQ: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Which translation of a shader a stage runs: its own, its quad mask
/// variant, or the one reading every table constant view through the
/// lists. A stage that is both quad and lists-promoted runs quad (the
/// precedence the old `(quad, lists)` pair had); the kind never enters a
/// cache key or a name.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum TranslationKind {
    Plain,
    Quad,
    Lists,
}

impl TranslationKind {
    /// This kind with a lists promotion applied or not: quad still wins.
    pub(crate) fn with_lists(self, lists: bool) -> Self {
        match (self, lists) {
            (Self::Quad, _) => Self::Quad,
            (_, true) => Self::Lists,
            (kind, false) => kind,
        }
    }
}

/// A shader container a title passed, shared by every pipeline with the
/// same bytes.
pub(crate) struct Shader {
    pub(crate) stage: &'static str,
    /// The first 8 bytes of its BLAKE3, as logged.
    pub(crate) hash: String,
    /// The full content hash, for caches keyed by exact shader identity.
    pub(crate) full_hash: [u8; 32],
    container: ContainerSlot,
    translated: OnceLock<Option<Translated>>,
    /// A pixel program's quad mask variant ([`Shader::quad_translated`]).
    quad: OnceLock<Option<Translated>>,
    /// Whether its code can store anything ([`Shader::stores_anything`]).
    stores_any: OnceLock<bool>,
    /// Whether it is a stage of the ray-tracing structure builder
    /// ([`Shader::builder_shader`]).
    builder_shader: OnceLock<bool>,
    /// Part of the title's culling chain (`crate::cullfirst`): its pipelines
    /// are never skipped and are waited for however long they take.
    pub(crate) cull: bool,
    /// Translation lifecycle (`TRANSLATION_UNTRANSLATED` / `TRANSLATING` / `DONE`).
    translation_state: std::sync::atomic::AtomicU8,
    /// Whether this shader was already claimed for the CPU pre-translation pool.
    prequeued: std::sync::atomic::AtomicBool,
    /// Its translation that reads every table constant view through the lists
    /// ([`Shader::lists_translated`]).
    lists: OnceLock<Option<Translated>>,
}

impl std::fmt::Debug for Shader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.stage, self.hash)
    }
}

/// A container's bytes, let go once they are stored in `created-shaders.bin`
/// ([`Shader::mark_persisted`]) and read back from that file when a
/// translation asks for them again ([`created::load_shader_bytes`]).
/// Upstream MiniXS Moonshot v3 shedding (`179d80e6`), adapted to Luna's
/// Weak registry and Drop-balanced [`KEPT`] counters (see `Drop for
/// Shader`): the bytes are in a Mutex slot so they can be let go through
/// a shared `&Shader` (the `OnceLock` translations themselves are never
/// taken out — only the bytes they hold, in `Translated::dxil`).
pub(crate) struct ContainerSlot {
    len: usize,
    bytes: Mutex<Option<Arc<[u8]>>>,
    persisted: std::sync::atomic::AtomicBool,
}

impl ContainerSlot {
    fn new(bytes: &[u8]) -> Self {
        Self {
            len: bytes.len(),
            bytes: Mutex::new(Some(Arc::from(bytes))),
            persisted: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// No container (a quad mask stage, a test's shader).
    pub(crate) fn empty() -> Self {
        Self {
            len: 0,
            bytes: Mutex::new(None),
            persisted: std::sync::atomic::AtomicBool::new(true),
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }
}

/// Whether containers are let go once stored (always outside tests, whose
/// shaders have no cache folder to read them back from).
static RELEASE_CONTAINERS: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(!cfg!(test));

/// Whether translated DXIL blobs are shed once warmup finishes (default
/// on, as upstream; `LARP_SHED_DXIL=0` disables). Documented in
/// `docs/environment-variables.md` (`LARP_SHED_DXIL` row: opt-out for
/// A/B; remove the switch once the shed path has soaked a release).
fn shed_dxil_enabled_from(val: Option<&str>) -> bool {
    !val.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no"
        )
    })
}

fn shed_dxil_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| shed_dxil_enabled_from(luna_core::config::env_var("SHED_DXIL").as_deref()))
}

static WARMUP_SHED_ACTIVE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

pub(crate) fn warmup_shed_active() -> bool {
    WARMUP_SHED_ACTIVE.load(std::sync::atomic::Ordering::Acquire)
}

/// Drops translated DXIL bytecodes from non-replaced shaders once warmup
/// has finished, reclaiming the translations' host code while keeping
/// binding metadata (`host`, `used`, stores flags) resident. Late
/// pipelines reload DXIL on demand from the on-disk shader cache without
/// re-pinning it ([`Shader::dxil_bytes`]). Called at warmup's end (the
/// hold release in `pipeline::make::progress`, beside its phase publish;
/// idempotent, and pipelines made later re-shed after use through
/// `host`'s shed-after guard while [`warmup_shed_active`]).
pub(crate) fn shed_dxil() {
    if !shed_dxil_enabled() || !crate::shader_cache::cache_present() {
        return;
    }
    WARMUP_SHED_ACTIVE.store(true, std::sync::atomic::Ordering::Release);
    let snapshot: Vec<Arc<Shader>> = {
        let guard = SHADERS.lock_or_poison();
        guard
            .as_ref()
            .map(|(map, _)| map.values().filter_map(Weak::upgrade).collect())
            .unwrap_or_default()
    };
    let mut count = 0u64;
    let mut freed = 0u64;
    for s in &snapshot {
        for kind in [
            TranslationKind::Plain,
            TranslationKind::Quad,
            TranslationKind::Lists,
        ] {
            if let Some(bytes) = s.shed_dxil_if_safe(kind) {
                count += 1;
                freed += bytes;
            }
        }
    }
    if count > 0 {
        tracing::info!(
            count,
            freed_mb = format_args!("{:.1}", freed as f64 / (1024.0 * 1024.0)),
            "shader translations: shed DXIL blobs after warmup (reloaded from shader cache on demand)"
        );
    }
}

/// Every container seen, by full content hash. Weak: a container whose
/// last strong holder (a pipeline being made or drawn with) is gone is
/// let go — its bytes and translations are re-derivable (the title hands
/// them again at creation, the caches on disk hold the translations) —
/// where before the table kept every container and up to three
/// translations of it for the whole run. Insertion prunes dead entries
/// once the table grows past [`SHADERS_PRUNE_AT`].
static SHADERS: Mutex<Option<(HashMap<[u8; 32], Weak<Shader>>, usize)>> = Mutex::new(None);
const SHADERS_PRUNE_AT: usize = 32_768;
/// Growth past the last prune before the table is pruned again.
const SHADERS_PRUNE_GROWTH: usize = 4096;

/// Whether a table of `len` entries, last pruned at `last_prune_len`
/// entries, is due a prune: past [`SHADERS_PRUNE_AT`] and grown by
/// [`SHADERS_PRUNE_GROWTH`] since.
fn prune_due(len: usize, last_prune_len: usize) -> bool {
    len > SHADERS_PRUNE_AT && len >= last_prune_len.saturating_add(SHADERS_PRUNE_GROWTH)
}

/// For the memory lines: containers kept now and their bytes, translations
/// kept now and the bytes of their host code (live counts: incremented at
/// creation/translation, decremented by [`Shader`]'s `Drop`).
static KEPT: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// What the shader table keeps in memory: containers and their bytes,
/// translations and their bytes.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn kept() -> [u64; 4] {
    use std::sync::atomic::Ordering::Relaxed;
    [
        KEPT[0].load(Relaxed),
        KEPT[1].load(Relaxed),
        KEPT[2].load(Relaxed),
        KEPT[3].load(Relaxed),
    ]
}

/// The shared container for `bytes`.
fn shader(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
    shader_hashed(stage, bytes, blake3::hash(bytes))
}

/// `full` was computed from these bytes, not from a pipeline's short recorded name.
fn shader_hashed(stage: &'static str, bytes: &[u8], full: blake3::Hash) -> Arc<Shader> {
    {
        let mut shaders = SHADERS.lock_or_poison();
        let (map, _) = shaders.get_or_insert_with(|| (HashMap::new(), 0));
        if let Some(shader) = map.get(full.as_bytes()).and_then(Weak::upgrade) {
            return shader;
        }
    }
    // The cull scan walks the whole container: done outside the lock.
    // Never construct a candidate `Arc<Shader>` out here: the loser of
    // the recheck below would drop it, and `Drop` would subtract the
    // `KEPT` counters it never incremented (wrapping them). Only the
    // winner, constructed under the lock, increments them.
    let cull = crate::cullfirst::of_container(stage, bytes);
    let mut shaders = SHADERS.lock_or_poison();
    let (map, last_prune_len) = shaders.get_or_insert_with(|| (HashMap::new(), 0));
    if let Some(shader) = map.get(full.as_bytes()).and_then(Weak::upgrade) {
        return shader;
    }
    if prune_due(map.len(), *last_prune_len) {
        map.retain(|_, weak| weak.upgrade().is_some());
        *last_prune_len = map.len();
    }
    KEPT[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    KEPT[1].fetch_add(bytes.len() as u64, std::sync::atomic::Ordering::Relaxed);
    let shader = Arc::new(Shader {
        stage,
        cull,
        hash: full.to_hex()[..16].to_owned(),
        full_hash: *full.as_bytes(),
        container: ContainerSlot::new(bytes),
        translated: OnceLock::new(),
        quad: OnceLock::new(),
        stores_any: OnceLock::new(),
        builder_shader: OnceLock::new(),
        translation_state: std::sync::atomic::AtomicU8::new(TRANSLATION_UNTRANSLATED),
        prequeued: std::sync::atomic::AtomicBool::new(false),
        lists: OnceLock::new(),
    });
    map.insert(*full.as_bytes(), Arc::downgrade(&shader));
    shader
}

impl Drop for Shader {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        // Container bytes still held (not let go by `mark_persisted`, which
        // decremented KEPT[0]/[1] when it took them): balance them here.
        let held_container = self
            .container
            .bytes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|b| b.len() as u64);
        if let Some(bytes) = held_container {
            KEPT[0].fetch_sub(1, Relaxed);
            KEPT[1].fetch_sub(bytes, Relaxed);
        }
        // Each translation whose DXIL slot still holds its bytes (not shed:
        // `shed_dxil_if_safe` decremented KEPT[2]/[3] when it took them).
        for cell in [&self.translated, &self.quad, &self.lists] {
            if let Some(Some(t)) = cell.get()
                && let Some(bytes) = t.dxil.lock().unwrap_or_else(|e| e.into_inner()).as_ref()
            {
                KEPT[2].fetch_sub(1, Relaxed);
                KEPT[3].fetch_sub(bytes.len() as u64, Relaxed);
            }
        }
    }
}

/// A translated shader and the console resources its code reads.
pub(crate) struct Translated {
    pub(crate) host: luna_shader::emit::HostShader,
    pub(crate) used: Vec<luna_shader::UsedResource>,
    /// Whether the shader's code can store to buffer memory ([`program_store_flags`]);
    /// true when its code is not known.
    pub(crate) stores: bool,
    /// Whether it can store through raw addresses ([`program_store_flags`]);
    /// true when its code is not known.
    pub(crate) stores_by_address: bool,
    /// Whether it can store to textures through unordered access
    /// ([`program_store_flags`]); true when its code is not known.
    pub(crate) stores_images: bool,
    /// A compute program's thread-group size on the console (`numthreads`;
    /// a host group runs one console group, whatever its own size).
    pub(crate) threads: Option<[u32; 3]>,
    /// Its code is a replacement's (`crate::shader_replace`), not the translation's.
    pub(crate) replaced: bool,
    /// Host DXIL bytecode, moved out of `host.dxil` when the translation is
    /// stored ([`Translated::store_dxil`]) so it can be shed after warmup
    /// ([`shed_dxil`]) and reloaded from the on-disk shader cache on demand
    /// ([`Shader::dxil_bytes`]); `host.dxil` itself is empty from then on,
    /// so nothing reads it directly any more.
    dxil: Mutex<Option<Arc<[u8]>>>,
}

impl Translated {
    /// Moves `host.dxil` into the sheddable slot and records its bytes in
    /// `KEPT` (balanced by [`Shader`]'s `Drop`, or by shedding).
    fn store_dxil(&mut self) {
        let bytes: Arc<[u8]> = Arc::from(std::mem::take(&mut self.host.dxil));
        let len = bytes.len() as u64;
        *self.dxil.lock().unwrap_or_else(|e| e.into_inner()) = Some(bytes);
        KEPT[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        KEPT[3].fetch_add(len, std::sync::atomic::Ordering::Relaxed);
    }
}

impl Shader {
    /// Its container's size in bytes.
    pub(crate) fn container_len(&self) -> usize {
        self.container.len
    }

    /// Its container's bytes: the ones held, or read back from
    /// `created-shaders.bin` once let go. None when they cannot be read back.
    pub(crate) fn container_bytes(&self) -> Option<Arc<[u8]>> {
        if let Some(bytes) = self
            .container
            .bytes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            return Some(Arc::clone(bytes));
        }
        if self.container.len == 0 {
            return Some(Arc::from(&[][..]));
        }
        let short = u64::from_be_bytes(self.full_hash[..8].try_into().expect("8 bytes"));
        created::load_shader_bytes(short)
    }

    #[cfg(test)]
    pub(crate) fn container_vec(&self) -> Vec<u8> {
        self.container_bytes().expect("container bytes").to_vec()
    }

    /// Its container is stored in `created-shaders.bin`: the shader table
    /// lets go of its bytes (read back if a translation asks again), and
    /// `KEPT[0]/[1]` are decremented here instead of in `Drop`, exactly
    /// once (the slot's `take` is the guard).
    pub(crate) fn mark_persisted(&self) {
        use std::sync::atomic::Ordering;
        self.container.persisted.store(true, Ordering::Release);
        if !RELEASE_CONTAINERS.load(Ordering::Relaxed) {
            return;
        }
        let taken = self
            .container
            .bytes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(bytes) = taken {
            KEPT[0].fetch_sub(1, Ordering::Relaxed);
            KEPT[1].fetch_sub(bytes.len() as u64, Ordering::Relaxed);
        }
    }

    /// The container's bytes for a translation, said once per shader when
    /// they cannot be read back.
    fn bytes_for_translation(&self, what: &str) -> Option<Arc<[u8]>> {
        let bytes = self.container_bytes();
        if bytes.is_none() {
            tracing::warn!(
                stage = self.stage,
                hash = %self.hash,
                what,
                "shader: its container's bytes were let go and could not be read back from created-shaders.bin"
            );
        }
        bytes
    }

    /// Host DXIL bytecode for pipeline creation: returns the held buffer,
    /// or reloads it from the on-disk shader cache once shed (without
    /// re-pinning). `kind` names the translation slot, as
    /// `host::translation` picks it. A replaced translation is never shed,
    /// so its held bytes are always the ones returned here.
    pub(crate) fn dxil_bytes(&self, kind: TranslationKind) -> Option<Arc<[u8]>> {
        let t = match kind {
            TranslationKind::Quad => self.quad_translated()?,
            TranslationKind::Lists => self.lists_translated()?,
            TranslationKind::Plain => self.translated()?,
        };
        if let Some(bytes) = t.dxil.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            return Some(Arc::clone(bytes));
        }
        let container = self.bytes_for_translation("dxil reload")?;
        let reloaded = match kind {
            TranslationKind::Quad => crate::shader_cache::host_shader_quad_masked(&container),
            TranslationKind::Lists => crate::shader_cache::host_shader_with_lists(&container),
            TranslationKind::Plain => crate::shader_cache::host_shader(&container),
        };
        match reloaded {
            Ok(host) => Some(Arc::from(host.dxil)),
            Err(e) => {
                tracing::warn!(
                    stage = self.stage,
                    hash = %self.hash,
                    quad = kind == TranslationKind::Quad,
                    lists = kind == TranslationKind::Lists,
                    error = %e,
                    "shader: shed DXIL could not be reloaded from shader cache"
                );
                None
            }
        }
    }

    /// Sheds this shader's held DXIL bytes in one translation slot when
    /// they can be safely reloaded from the on-disk shader cache
    /// (non-synthetic, non-replaced). Returns bytes freed; `KEPT[2]/[3]`
    /// are decremented here instead of in `Drop`, exactly once.
    pub(crate) fn shed_dxil_if_safe(&self, kind: TranslationKind) -> Option<u64> {
        if self.container.len == 0 || !shed_dxil_enabled() || !crate::shader_cache::cache_present()
        {
            return None;
        }
        let slot = match kind {
            TranslationKind::Quad => &self.quad,
            TranslationKind::Lists => &self.lists,
            TranslationKind::Plain => &self.translated,
        };
        let t = slot.get()?.as_ref()?;
        if t.replaced {
            return None;
        }
        let taken = t.dxil.lock().unwrap_or_else(|e| e.into_inner()).take()?;
        let len = taken.len() as u64;
        KEPT[2].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        KEPT[3].fetch_sub(len, std::sync::atomic::Ordering::Relaxed);
        Some(len)
    }

    /// Whether its code can store anything a later pass, a later frame or
    /// the title's CPU may read: a store or atomic to a buffer, to title
    /// memory by address, or to a texture through unordered access
    /// ([`program_store_flags`]); true when its
    /// code is not known. From the translation when that is made, else from
    /// the console programs alone, so asking makes no translation.
    /// Whether this shader is a stage of the ray-tracing structure
    /// builder ([`of_builder`]): compute only, decided from its
    /// container once and kept. Where the container's bytes cannot be
    /// read back, `false` without keeping the answer, so a later ask
    /// (the bytes stored by then) can still decide it.
    pub(crate) fn builder_shader(&self) -> bool {
        if self.stage != "compute" {
            return false;
        }
        if let Some(&built) = self.builder_shader.get() {
            return built;
        }
        let Some(bytes) = self.container_bytes() else {
            return false;
        };
        *self
            .builder_shader
            .get_or_init(|| container_is_builder(&bytes))
    }

    pub(crate) fn stores_anything(&self) -> bool {
        *self.stores_any.get_or_init(|| match self.translated.get() {
            Some(Some(t)) => t.stores || t.stores_by_address || t.stores_images,
            _ => match self.container_bytes() {
                Some(bytes) => container_stores(&bytes),
                None => true,
            },
        })
    }

    pub(crate) fn translation_state(&self) -> u8 {
        self.translation_state
            .load(std::sync::atomic::Ordering::Acquire)
    }

    pub(crate) fn claim_prequeue(&self) -> bool {
        !self
            .prequeued
            .swap(true, std::sync::atomic::Ordering::Relaxed)
            && self.translation_state() == TRANSLATION_UNTRANSLATED
    }

    #[cfg(test)]
    pub(crate) fn set_translation_state_for_test(&self, state: u8) {
        self.translation_state
            .store(state, std::sync::atomic::Ordering::Release);
        if state == TRANSLATION_DONE {
            TRANSLATION_DONE_SEQ.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
    }

    /// The translation, made on first use; a shader that does not
    /// translate is logged once.
    pub(crate) fn translated(&self) -> Option<&Translated> {
        timed_state(
            &self.translated,
            &self.translation_state,
            &TRANSLATION_DONE_SEQ,
            || {
                let container = self.bytes_for_translation("translation")?;
                let container: &[u8] = &container;
                let zone = luna_tracy::zone!("shader translation", "{} {}", self.stage, self.hash);
                // A program with a replacement: its views read as the replacement's code reads
                // them, through the lists (`shader_replace::has`).
                let lists = crate::shader_replace::has(&self.hash, self.stage);
                let mut done = translate(container, false, lists);
                drop(zone);
                // A program that does not translate, with a replacement whose interface is made
                // from the console layout (`shader_replace::without_translation`).
                let mut without = false;
                if let Err(e) = &done
                    && let Some(t) = untranslated(container, &self.hash, self.stage)
                {
                    tracing::debug!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        "shader: does not translate, its replacement is used without a translation"
                    );
                    done = Ok(t);
                    without = true;
                }
                // `LARP_SHADER_SAVE=<dir>`: each shader as the title gave it (`.cdxil`) and as
                // translated (`.dxil`), by the hash crash reports name it with
                if let Some(dir) = luna_core::config::env_var_os("SHADER_SAVE") {
                    let dir = std::path::PathBuf::from(dir);
                    let _ = std::fs::create_dir_all(&dir);
                    let stem = format!("{}.{}", self.hash, self.stage);
                    let _ = std::fs::write(dir.join(format!("{stem}.cdxil")), container);
                    if let Ok(t) = &done {
                        let _ = std::fs::write(dir.join(format!("{stem}.dxil")), &t.host.dxil);
                    }
                }
                // Our own code for the program in place of the translation's, its bindings the
                // translation's (`shader_replace`); after the save, which keeps the translator's
                // output.
                match &mut done {
                    Ok(t) => {
                        let applied =
                            crate::shader_replace::apply(&self.hash, self.stage, &mut t.host);
                        t.replaced = applied.is_some();
                        if without && applied.is_none() {
                            done =
                                Err("it does not translate, and its replacement was refused"
                                    .to_owned());
                        }
                    }
                    Err(_) => crate::shader_replace::untranslated(&self.hash, self.stage),
                }
                if let Ok(t) = &mut done {
                    crate::halves::translated(&self.hash, self.stage, &t.host);
                    #[cfg(feature = "diagnostics")]
                    if let [made, left] = t.host.lds_meetings
                        && made + left > 0
                    {
                        use std::sync::atomic::Ordering::Relaxed;
                        LDS_MEETINGS[0].fetch_add(1, Relaxed);
                        LDS_MEETINGS[1].fetch_add(u64::from(made), Relaxed);
                        LDS_MEETINGS[2].fetch_add(u64::from(left), Relaxed);
                        tracing::debug!(
                            hash = %self.hash,
                            made,
                            left,
                            "console waves in two host waves: LDS meetings made, and left out where no LDS write lies \
                             since they met"
                        );
                    }
                    t.store_dxil();
                }
                match &done {
                    Ok(t) => tracing::trace!(
                        stage = self.stage,
                        hash = %self.hash,
                        user_data = t.host.user_data.len(),
                        samplers = t.host.samplers.len(),
                        "shader: translated"
                    ),
                    Err(e) => tracing::warn!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        "shader: does not translate, its pipelines' draws are dropped"
                    ),
                }
                if let Some(e) = luna_shader::emit::live_quads_fell_back() {
                    tracing::debug!(
                        hash = %self.hash,
                        error = %e,
                        "killed lanes: leave at the kill in this program, which does not translate with them going on \
                         with their quad"
                    );
                }
                #[cfg(feature = "diagnostics")]
                if done.is_ok() && self.stage == "pixel" {
                    let kills = luna_shader::emit::live_quad_kills(container);
                    if kills > 0 {
                        use std::sync::atomic::Ordering::Relaxed;
                        LIVE_QUADS[0].fetch_add(1, Relaxed);
                        LIVE_QUADS[1].fetch_add(kills as u64, Relaxed);
                        tracing::trace!(hash = %self.hash, kills, "killed lanes go on with their quad");
                    }
                }
                #[cfg(feature = "diagnostics")]
                if done.is_ok() {
                    use std::sync::atomic::Ordering::Relaxed;
                    for (k, n) in luna_shader::emit::lane_reads(container)
                        .into_iter()
                        .enumerate()
                    {
                        if n > 0 {
                            LANE_READS[2 * k].fetch_add(1, Relaxed);
                            LANE_READS[2 * k + 1].fetch_add(n as u64, Relaxed);
                        }
                    }
                }
                done.ok()
            },
        )
    }

    /// A pixel program's quad mask variant, made on first use: its translation
    /// that begins by killing the pixels the draw's quad sample mask leaves out
    /// and is depth-tested after it runs
    /// (`luna_shader::emit::translate_quad_masked`). None for other stages, for
    /// a program that does not translate, and for one whose code is a
    /// replacement's (a replacement has no variant): its draws with a quad
    /// sample mask are drawn whole. Each is said once.
    pub(crate) fn quad_translated(&self) -> Option<&Translated> {
        timed(&self.quad, || {
            if self.stage != "pixel" || self.translated()?.replaced {
                if self.stage == "pixel" {
                    tracing::warn!(
                        hash = %self.hash,
                        "quad mask variant: none for a replaced pixel program, its draws with a quad sample \
                         mask are drawn whole"
                    );
                }
                return None;
            }
            let container = self.bytes_for_translation("quad mask variant")?;
            let container: &[u8] = &container;
            let zone = luna_tracy::zone!("shader translation (quad mask variant)", "{}", self.hash);
            let done = translate(container, true, false);
            drop(zone);
            match done {
                Ok(mut t) => {
                    let first = depth_first(container);
                    let stores = t.stores || t.stores_images;
                    tracing::trace!(
                        hash = %self.hash,
                        depth_tested_first_on_the_console = first,
                        stores,
                        "quad mask variant: translated"
                    );
                    #[cfg(feature = "diagnostics")]
                    crate::draw::quad_variant_translated(first, stores);
                    t.store_dxil();
                    Some(t)
                }
                Err(e) => {
                    tracing::warn!(
                        hash = %self.hash,
                        error = %e,
                        "quad mask variant: does not translate, draws with a quad sample mask are drawn whole"
                    );
                    None
                }
            }
        })
    }

    /// The translation that reads every table constant view through the lists
    /// (`luna_shader::emit::translate_with_lists`), made on first use: for a
    /// pipeline whose stages' root SRVs of those views pass the root signature's
    /// 64 dwords (`host::bindings`).
    pub(crate) fn lists_translated(&self) -> Option<&Translated> {
        timed(&self.lists, || {
            let container = self.bytes_for_translation("lists translation")?;
            match translate(&container, false, true) {
                Ok(mut t) => {
                    t.store_dxil();
                    Some(t)
                }
                Err(e) => {
                    tracing::warn!(hash = %self.hash, error = %e, "shader: no translation through the lists");
                    None
                }
            }
        })
    }
}

/// The time taken to have a shader's translation (or its quad mask
/// variant's), in ns since the start: by the thread that made it (with the
/// cache's read and the console program's parse; a variant's includes its
/// program's translation where that was made for it), and by threads that
/// waited for another's to be made. Read by the "host pipelines: all made" line.
pub(crate) static TRANSLATION_NS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// `cell`'s translation, made by `init` on first use, its time counted in
/// [`TRANSLATION_NS`] unless it was there already. `publish` runs outside
/// the lock, only where the translation was made here.
fn timed_core(
    cell: &OnceLock<Option<Translated>>,
    init: impl FnOnce() -> Option<Translated>,
    publish: impl FnOnce(),
) -> Option<&Translated> {
    if let Some(t) = cell.get() {
        return t.as_ref();
    }
    let began = std::time::Instant::now();
    let mut made_here = false;
    let t = cell.get_or_init(|| {
        made_here = true;
        init()
    });
    if made_here {
        publish();
    }
    let ns = u64::try_from(began.elapsed().as_nanos()).unwrap_or(u64::MAX);
    TRANSLATION_NS[usize::from(!made_here)].fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
    t.as_ref()
}

/// [`timed_core`] without a publish.
fn timed(
    cell: &OnceLock<Option<Translated>>,
    init: impl FnOnce() -> Option<Translated>,
) -> Option<&Translated> {
    timed_core(cell, init, || {})
}

fn timed_state<'a>(
    cell: &'a OnceLock<Option<Translated>>,
    state: &std::sync::atomic::AtomicU8,
    done_seq: &std::sync::atomic::AtomicU64,
    init: impl FnOnce() -> Option<Translated>,
) -> Option<&'a Translated> {
    struct ResetOnUnwind<'a>(&'a std::sync::atomic::AtomicU8, bool);
    impl Drop for ResetOnUnwind<'_> {
        fn drop(&mut self) {
            if !self.1 {
                self.0.store(
                    TRANSLATION_UNTRANSLATED,
                    std::sync::atomic::Ordering::Release,
                );
            }
        }
    }
    timed_core(
        cell,
        move || {
            state.store(
                TRANSLATION_TRANSLATING,
                std::sync::atomic::Ordering::Release,
            );
            let mut reset = ResetOnUnwind(state, false);
            let result = init();
            reset.1 = true;
            result
        },
        move || {
            state.store(TRANSLATION_DONE, std::sync::atomic::Ordering::Release);
            done_seq.fetch_add(1, std::sync::atomic::Ordering::Release);
        },
    )
}

/// Whether the console depth-tests the pixel program of `container` before it
/// runs (its depth control's test-before-the-program bit, 12, with no depth,
/// stencil or coverage export, bits 0 to 2 and 8). For the diagnostics'
/// counts: the translation declares such a program early depth and stencil
/// to the host unless its outputs' kinds forbid it (`luna_shader`
/// `lower::early_depth`), and its quad mask variant does not.
fn depth_first(container: &[u8]) -> bool {
    use luna_shader::{Container, FourCC, HwStage, native::StageIo};
    let Some(programs) = Container::parse(container)
        .ok()
        .and_then(|c| luna_shader::native_programs(c.part(FourCC::DXIL)?.data).ok())
    else {
        return false;
    };
    programs.iter().any(|p| {
        matches!((p.stage, &p.io), (HwStage::Ps, StageIo::Ps { db_shader_control, .. })
            if db_shader_control & 1 << 12 != 0 && db_shader_control & (0b111 | 1 << 8) == 0)
    })
}

/// The pixel stage of the quad mask variant of a pipeline that has none, for
/// its first stage `first` (`luna_shader::emit::quad_mask_ps`): it reads
/// nothing of the title's and stores nothing.
pub(crate) fn quad_mask_stage(first: &Shader) -> Option<Arc<Shader>> {
    let first_dxil = first.dxil_bytes(TranslationKind::Plain)?;
    let mut host = match luna_shader::emit::quad_mask_ps(&first_dxil) {
        Ok(host) => host,
        Err(e) => {
            tracing::warn!(first = %first.hash, error = %e, "quad mask variant: no pixel stage made");
            return None;
        }
    };
    let dxil: Arc<[u8]> = Arc::from(std::mem::take(&mut host.dxil));
    KEPT[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    KEPT[3].fetch_add(dxil.len() as u64, std::sync::atomic::Ordering::Relaxed);
    let translated = OnceLock::new();
    let _ = translated.set(Some(Translated {
        host,
        used: Vec::new(),
        stores: false,
        stores_by_address: false,
        stores_images: false,
        threads: None,
        replaced: false,
        dxil: Mutex::new(Some(dxil)),
    }));
    Some(Arc::new(Shader {
        stage: "pixel",
        cull: false,
        // (not a program's hash: nothing is found by it)
        hash: format!("{}-quad-mask", first.hash),
        full_hash: [0; 32],
        container: ContainerSlot::empty(),
        translated,
        quad: OnceLock::new(),
        stores_any: OnceLock::new(),
        builder_shader: OnceLock::new(),
        translation_state: std::sync::atomic::AtomicU8::new(TRANSLATION_DONE),
        prequeued: std::sync::atomic::AtomicBool::new(true),
        lists: OnceLock::new(),
    }))
}

/// For a program that does not translate, what its replacement binds when
/// the folder has one with an interface (`shader_replace::without_translation`),
/// and the console resources its code reads, as [`translate`] gives them.
fn untranslated(container: &[u8], hash: &str, stage: &str) -> Option<Translated> {
    use luna_shader::{Container, FourCC};
    let c = Container::parse(container).ok()?;
    let programs = luna_shader::native_programs(c.part(FourCC::DXIL)?.data).ok()?;
    use luna_shader::HwStage;
    let native = programs.iter().find(|p| {
        matches!(
            p.stage,
            HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs
        )
    })?;
    let host = crate::shader_replace::without_translation(hash, stage, native)?;
    Some(native_half(host, programs))
}

/// The translation of `container`, or with `quad_masked` its quad mask variant
/// (`luna_shader::emit::translate_quad_masked`), or with `lists` the one that
/// reads every table constant view through the lists
/// (`luna_shader::emit::translate_with_lists`).
fn translate(container: &[u8], quad_masked: bool, lists: bool) -> Result<Translated, String> {
    use luna_shader::{Container, FourCC};
    // The translation depends on it (a view index past a capped heap).
    crate::descriptor::host::probe_view_limit();
    let c = Container::parse(container).map_err(|e| e.to_string())?;
    let programs = match c.part(FourCC::DXIL) {
        Some(part) => luna_shader::native_programs(part.data).map_err(|e| e.to_string())?,
        None => Vec::new(),
    };
    let host = if quad_masked {
        crate::shader_cache::host_shader_quad_masked(container)?
    } else if lists {
        crate::shader_cache::host_shader_with_lists(container)?
    } else {
        crate::shader_cache::host_shader(container)?
    };
    Ok(native_half(host, programs))
}

/// [`Shader::stores_anything`] of a container not translated: whether its
/// console programs can store anything ([`programs_store`]); true when
/// they cannot be read, as [`translate`] takes a container without them.
fn container_stores(container: &[u8]) -> bool {
    use luna_shader::{Container, FourCC};
    let Ok(c) = Container::parse(container) else {
        return true;
    };
    let Some(part) = c.part(FourCC::DXIL) else {
        return true;
    };
    let Ok(programs) = luna_shader::native_programs(part.data) else {
        return true;
    };
    programs_store(&programs)
}

/// Whether any of `programs` can store anything ([`program_store_flags`]);
/// true for none, as
/// [`native_half`] counts it.
fn programs_store(programs: &[luna_shader::NativeProgram]) -> bool {
    programs.is_empty()
        || programs.iter().any(|p| {
            let (s, a, i) = program_store_flags(p);
            s || a || i
        })
}

/// [`Translated`] of `host` and the console programs of its container.
fn native_half(
    host: luna_shader::emit::HostShader,
    programs: Vec<luna_shader::NativeProgram>,
) -> Translated {
    use luna_shader::HwStage;
    let (mut stores, mut stores_by_address, mut stores_images) = (false, false, false);
    for p in &programs {
        let (s, a, i) = program_store_flags(p);
        stores |= s;
        stores_by_address |= a;
        stores_images |= i;
    }
    if programs.is_empty() {
        stores = true;
        stores_by_address = true;
        stores_images = true;
    }
    let threads = programs.iter().find_map(|p| match p.io {
        luna_shader::native::StageIo::Cs(cs) => Some(cs.threads),
        _ => None,
    });
    let used = programs
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs
            )
        })
        .map(|p| p.used)
        .unwrap_or_default();
    Translated {
        host,
        used,
        stores,
        stores_by_address,
        stores_images,
        threads,
        replaced: false,
        dxil: Mutex::new(None),
    }
}

/// The console's ray-tracing structure builder (`XboxBvhBuilder.dll`; its programs are the
/// ones with a spilled user-data table) never runs: its calls are answered by host structures
/// (`crate::bvh`), so its stages are dispatched only when those calls are not hooked. Its
/// pipelines are created by the DLL as any other; none gets a host pipeline, and a dispatch of
/// one is dropped (`draw.rs`).
/// Whether `shaders` are a pipeline of the structure builder.
fn of_builder(shaders: &[Arc<Shader>]) -> bool {
    let [shader] = shaders else { return false };
    shader.builder_shader()
}

/// Whether `container` is a structure builder stage's: a compute
/// program with a spilled user-data table ([`Shader::builder_shader`]).
fn container_is_builder(container: &[u8]) -> bool {
    use luna_shader::{Container, FourCC};
    let Ok(c) = Container::parse(container) else {
        return false;
    };
    c.part(FourCC::DXIL)
        .and_then(|part| luna_shader::native_programs(part.data).ok())
        .is_some_and(|programs| programs.iter().any(luna_shader::spill::is_spilled))
}

/// Whether the title's pipeline `this` is one of the structure builder's.
pub(crate) fn is_builder(this: This) -> bool {
    !this.is_null() && pipeline(this).builder
}

/// The three store flags of one console program in a single GFX10 decode
/// pass (cold translation decodes every program once per pipeline anyway;
/// three passes tripled that):
/// - `stores`: buffer, typed-buffer, scalar-memory, flat or global store or
///   atomic (excluding scratch), an indirect jump, or undecodable code.
///   Stores to textures (image instructions) and to the program's own
///   scratch memory do not count: neither reaches a buffer's host copy.
/// - `stores_by_address`: scalar-memory, flat or global store or atomic
///   (excluding scratch), an indirect jump, or undecodable code: writes
///   through a raw address (title memory by address, `memory.rs`).
/// - `stores_images`: image store or atomic, or undecodable code.
fn program_store_flags(program: &luna_shader::NativeProgram) -> (bool, bool, bool) {
    use luna_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return (true, true, true);
    };
    let (mut stores, mut stores_by_address, mut stores_images) = (false, false, false);
    for i in &code {
        let name = i.name();
        match i.encoding {
            Encoding::Smem | Encoding::Flat | Encoding::Global => {
                if name.is_none_or(|n| {
                    (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
                }) {
                    stores = true;
                    stores_by_address = true;
                }
            }
            Encoding::Mubuf | Encoding::Mtbuf => {
                if name.is_none_or(|n| {
                    (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
                }) {
                    stores = true;
                }
            }
            Encoding::Sop1 => {
                if name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64")) {
                    stores = true;
                    stores_by_address = true;
                }
            }
            Encoding::Mimg => {
                if name.is_none_or(|n| n.contains("store") || n.contains("atomic")) {
                    stores_images = true;
                }
            }
            _ => {}
        }
        if stores && stores_by_address && stores_images {
            break;
        }
    }
    (stores, stores_by_address, stores_images)
}

#[repr(C)]
struct Pipeline {
    object: Object,
    packet: [u32; 8],
    /// Each used stage's container.
    shaders: Vec<Arc<Shader>>,
    /// Whether a list has bound it yet (its shaders are logged then).
    bound: std::sync::atomic::AtomicBool,
    /// What its host pipeline is made from, and the host pipeline once made
    /// (by a worker: the title may release the pipeline meanwhile).
    host: Arc<make::Pending>,
    /// Its quad mask variant's ([`quad_pipeline`]): the one queued at the
    /// start if the list had it (`make::listed`), else queued when a draw
    /// first asks for it.
    quad: OnceLock<Arc<make::Pending>>,
    /// One of the ray-tracing structure builder's ([`of_builder`]): never made nor run.
    builder: bool,
}
const _: () = assert!(offset_of!(Pipeline, packet) == 0x10);

/// Stage names, in description order.
const GRAPHICS_STAGES: [&str; 5] = ["vertex", "pixel", "domain", "hull", "geometry"];

fn pipeline<'a>(this: This) -> &'a Pipeline {
    // SAFETY: the title passes one of our pipelines.
    unsafe { &*this.cast::<Pipeline>() }
}

/// List method: logs each pipeline's shaders the first time a list binds
/// it, so a run lists the shaders its frames need first.
pub(crate) fn bound(this: This) {
    if this.is_null() {
        return;
    }
    let p = pipeline(this);
    if p.bound.load(std::sync::atomic::Ordering::Relaxed)
        || p.bound.swap(true, std::sync::atomic::Ordering::Relaxed)
    {
        return;
    }
    let frame = crate::frame::current();
    for shader in &p.shaders {
        tracing::trace!(pipeline = ?this, frame, stage = shader.stage, size = shader.container_len(), hash = %shader.hash, "pipeline: first bind");
    }
}

/// The host pipeline of a title pipeline; `None` if one of its shaders does
/// not translate, the host refuses it, or it is still being made (its first
/// use starts that, see [`make`]).
pub(crate) fn host_pipeline(this: This) -> Option<Arc<host::HostPipeline>> {
    if this.is_null() {
        return None;
    }
    make::ready(&pipeline(this).host)
}

/// `(pending pointer, made generation)` of a title pipeline's host
/// pipeline: a draw state's cache key for [`host_pipeline`] (the pointer
/// is stable while the cache holds its `Arc<Pending>`, the generation
/// bumps on every store/evict).
pub(crate) fn pending_key(this: This) -> Option<(usize, u64)> {
    if this.is_null() {
        return None;
    }
    let p = pipeline(this);
    Some((Arc::as_ptr(&p.host) as usize, p.host.made_generation()))
}

/// The pending a title pipeline's host pipeline is made from (cloned
/// once when a draw state fills its pipeline cache).
pub(crate) fn pending_arc(this: This) -> Option<Arc<make::Pending>> {
    if this.is_null() {
        None
    } else {
        Some(pipeline(this).host.clone())
    }
}

/// The quad mask variant of a title pipeline's host pipeline: its pixel
/// program's variant in place of the program (`Shader::quad_translated`), or a
/// pixel stage that kills by the mask where it has none, and the sample mask
/// all enabled (the quad mask takes the pipeline's place). Queued on first use;
/// `None` while it is being made, or if it cannot be made.
pub(crate) fn quad_pipeline(this: This) -> Option<Arc<host::HostPipeline>> {
    if this.is_null() {
        return None;
    }
    let p = pipeline(this);
    make::ready(
        p.quad
            .get_or_init(|| make::shared(make::Pending::quad_of(&p.host))),
    )
}

/// Host pipelines queued and not made yet.
pub(crate) fn making() -> u64 {
    make::waiting()
}

/// Host pipelines, for the performance panel: made (compiled by the
/// driver) and loaded from the library since the start; being made now (our
/// translation and the driver's compile), and queued and not made yet.
pub(crate) fn host_counts() -> [u64; 4] {
    [
        blobs::made(),
        blobs::loaded(),
        make::making_now(),
        make::waiting(),
    ]
}

/// Draws and dispatches dropped since the last [`take_drops`], by reason
/// (diagnostics).
#[cfg(feature = "diagnostics")]
static DROPS: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);

/// Shader hashes as printed in the pipeline diagnostics.
fn parse_skip_hashes(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|hash| !hash.is_empty())
        .filter_map(|hash| {
            if hash.len() == 16 && hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                Some(hash.to_ascii_lowercase())
            } else {
                tracing::warn!(
                    hash,
                    "LARP_SKIP_PIPELINES: expects 16-digit shader hashes, this one is ignored"
                );
                None
            }
        })
        .collect()
}

fn skipped_shader(shaders: &[Arc<Shader>]) -> Option<&str> {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    let hashes = HASHES.get_or_init(|| {
        let value = luna_core::config::env_var_result("SKIP_PIPELINES").unwrap_or_default();
        parse_skip_hashes(&value)
    });
    if hashes.is_empty() {
        return None;
    }
    // The culling chain is never skipped: draws would read another frame's counts.
    if crate::cullfirst::on() && shaders.iter().any(|shader| shader.cull) {
        return None;
    }
    shaders
        .iter()
        .find(|shader| hashes.contains(&shader.hash))
        .map(|shader| shader.hash.as_str())
}

pub(crate) fn is_skipped(this: This) -> bool {
    !this.is_null() && skipped_shader(&pipeline(this).shaders).is_some()
}

/// Counts a draw or dispatch of `this` intentionally skipped or dropped
/// for want of a host pipeline (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn note_drop(this: This) {
    let why = if this.is_null() {
        Some("no pipeline set".to_owned())
    } else {
        let p = pipeline(this);
        skipped_shader(&p.shaders)
            .map(|hash| format!("skipped shader {hash}"))
            .or_else(|| {
                let why = make::missing(&p.host);
                if why.as_deref() == Some("being made") {
                    make::note_dropped(&p.host);
                }
                why
            })
    };
    if let Some(why) = why {
        note_why_of(this, why);
    }
}

/// Counts a draw or dispatch dropped for `why` (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn note_why(why: String) {
    note_why_of(std::ptr::null_mut(), why);
}

/// [`note_why`] for a draw or dispatch of `this`: its listing line names
/// the pipeline's programs (and whether they are the structure builder's).
#[cfg(feature = "diagnostics")]
pub(crate) fn note_why_of(this: This, why: String) {
    crate::capture::op(0, || {
        let mut line = format!("DROPPED {why}");
        if !this.is_null() {
            let p = pipeline(this);
            for shader in &p.shaders {
                line.push_str(" | ");
                line.push_str(&shader.hash);
                if p.builder {
                    line.push_str(" (the structure builder's)");
                }
            }
        }
        line
    });
    let mut drops = DROPS.lock_or_poison();
    *drops
        .get_or_insert_with(HashMap::new)
        .entry(why)
        .or_default() += 1;
}

/// The drops counted since the last call, most first (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn take_drops() -> Vec<(String, u64)> {
    let drops = DROPS.lock_or_poison().take();
    let mut drops: Vec<(String, u64)> = drops.into_iter().flatten().collect();
    // Frame reports only show the first 40 reasons. Keep ties ordered so
    // a HashMap iteration order change cannot change which reasons appear.
    drops.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    drops
}

/// The stage's container, if it has one.
fn copy(stage: &'static str, code: &Bytecode) -> Option<Arc<Shader>> {
    if code.code.is_null() || code.size == 0 {
        return None;
    }
    // SAFETY: the title passes `size` bytes of shader code.
    Some(shader(stage, unsafe {
        std::slice::from_raw_parts(code.code, code.size)
    }))
}

fn hand_out(
    shaders: Vec<Arc<Shader>>,
    graphics: Option<Arc<host::GraphicsState>>,
    mut record: created::Record,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::trace!(?shaders, "pipeline: created");
    let host = make::Pending::new(shaders.clone(), graphics);
    let builder = of_builder(&shaders);
    // The structure builder's are never made; every other is queued for
    // the workers now, and listed for the next start.
    let host = if builder || shaders.is_empty() {
        Arc::new(host)
    } else {
        for s in &shaders {
            record.shader(s);
        }
        created::note(host.key(), &record, &shaders);
        make::created(host)
    };
    let quad = OnceLock::new();
    let pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        host,
        quad,
        builder,
        shaders,
        bound: std::sync::atomic::AtomicBool::new(false),
    });
    object::hand_out(PIPELINE, pipeline, iid, &PIPELINE_IIDS, out)
}

/// Device method.
pub(crate) extern "system" fn create_graphics(
    _: This,
    desc: *const GraphicsHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let stages = GRAPHICS_STAGES.iter().zip(&desc.stages);
    let shaders = stages.filter_map(|(s, c)| copy(s, c)).collect();
    hand_out(shaders, None, created::Record::new(false), iid, out)
}

/// Device method.
pub(crate) extern "system" fn create_compute(
    _: This,
    desc: *const ComputeHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    hand_out(
        copy("compute", &desc.stage).into_iter().collect(),
        None,
        created::Record::new(false),
        iid,
        out,
    )
}

/// Device method 0x1f0: the plain compute description plus console
/// extensions `(desc, extension count, extensions, iid, out)`.
/// shortcut: the extensions (console shader settings) are ignored, as is
/// the rest of the description.
pub(crate) extern "system" fn create_compute_x(
    this: This,
    desc: *const ComputeHead,
    _extensions: u32,
    _extended: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    create_compute(this, desc, iid, out)
}

/// A pipeline described as a stream: its size and the subobjects, each a
/// type then its data, padded to 8 bytes before the next subobject.
#[repr(C)]
pub(crate) struct StreamDesc {
    size: usize,
    stream: *const u8,
}

/// A subobject type's size (type included), and the stage it is if it is a
/// shader. The console numbers amplification and mesh shaders 23 and 24
/// (PC: 24 and 25); its own types from 25 on are not sized yet.
fn subobject(kind: u32) -> Option<(usize, Option<&'static str>)> {
    let stage = |name| Some((24, Some(name)));
    match kind {
        1 => stage("vertex"),
        2 => stage("pixel"),
        3 => stage("domain"),
        4 => stage("hull"),
        5 => stage("geometry"),
        6 => stage("compute"),
        23 => stage("amplification"),
        24 => stage("mesh"),
        0 => Some((16, None)),
        12 | 19 => Some((24, None)),
        7 | 15 => Some((40, None)),
        8 => Some((336, None)),
        10 => Some((48, None)),
        11 => Some((56, None)),
        17 => Some((16, None)),
        21 => Some((64, None)),
        22 => Some((32, None)),
        9 | 13 | 14 | 16 | 18 | 20 => Some((8, None)),
        _ => None,
    }
}

/// Bytes of a subobject the reader uses, excluding its trailing alignment.
/// Blend and sample-description subobjects are padded to 8 bytes for the next
/// subobject, but the final subobject need not include that padding.
fn subobject_data_size(kind: u32, padded_size: usize) -> usize {
    let data_size = match kind {
        8 => std::mem::size_of::<windows::Win32::Graphics::Direct3D12::D3D12_BLEND_DESC>(),
        17 => std::mem::size_of::<windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC>(),
        _ => return padded_size,
    };
    4 + data_size
}

/// The exclusive end of a subobject. A missing alignment tail is allowed
/// only when the subobject's data ends exactly at the end of the stream.
fn subobject_end(at: usize, padded_size: usize, data_size: usize, total: usize) -> Option<usize> {
    let data_end = at.checked_add(data_size)?;
    let padded_end = at.checked_add(padded_size)?;
    if padded_end <= total {
        Some(padded_end)
    } else {
        (data_end == total).then_some(data_end)
    }
}
/// Device method: a pipeline from a stream; the shaders are kept, and the
/// graphics state for the host pipeline.
pub(crate) extern "system" fn create_stream(
    _: This,
    desc: *const StreamDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.stream.is_null() {
        return E_INVALIDARG;
    }
    let mut shaders = Vec::new();
    let mut graphics = host::GraphicsState::default();
    let mut record = created::Record::new(true);
    let mut at = 0;
    while desc
        .size
        .checked_sub(at)
        .is_some_and(|remaining| remaining >= 8)
    {
        // SAFETY: inside the stream the title passes.
        let kind = unsafe { desc.stream.add(at).cast::<u32>().read_unaligned() };
        let Some((size, stage)) = subobject(kind) else {
            tracing::warn!(
                kind,
                at,
                "pipeline subobject: of unknown size, the rest of the description is ignored"
            );
            break;
        };
        let data_size = subobject_data_size(kind, size);
        let Some(end) = subobject_end(at, size, data_size, desc.size) else {
            tracing::warn!(
                kind,
                at,
                size,
                data_size,
                total = desc.size,
                "pipeline subobject: truncated, the description is rejected"
            );
            return E_INVALIDARG;
        };
        if let Some(stage) = stage {
            // SAFETY: `subobject_end` checked that the 24-byte shader
            // subobject fits in `desc.stream`, with its `Bytecode` at +8.
            let code = unsafe { desc.stream.add(at + 8).cast::<Bytecode>().read_unaligned() };
            shaders.extend(copy(stage, &code));
        }
        // SAFETY: the subobject's data bytes, `data_size`, were checked above.
        unsafe {
            if graphics.read(kind, desc.stream.add(at)) {
                record.subobject(kind, desc.stream.add(at), data_size);
            }
        }
        at = end;
    }
    hand_out(shaders, Some(Arc::new(graphics)), record, iid, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &PIPELINE_IIDS).then_some(this);
    object::answer(PIPELINE, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Pipeline>(this)
}

/// IUnknown 3, object 4, device child 1, pipeline 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<PIPELINE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

mod blobs;
pub(crate) use blobs::{WindowsIdentity, set_windows_identity};
mod created;
pub(crate) mod host;
mod make;
mod manifest;
pub(crate) mod samplers;

/// Has the blobs' writer append to the lists of the title's creations
/// (`blobs::save_soon`); called by the host's sweep.
pub(crate) fn save_lists_soon() {
    blobs::save_soon();
}

/// The pipelines' part of the report when the host device is removed
/// (`blobs::removal_note`).
pub(crate) fn removal_note() -> String {
    blobs::removal_note()
}

/// `dump` prints every thread's stack (`luna_loader::dump_stacks`); the
/// stall observer calls it once a run, at its second report of a stall
/// (`crate::stall`).
pub fn stacks_at_stall(dump: fn()) {
    crate::stall::stacks_with(dump);
}

pub(crate) use make::Pending;
pub use make::configure_graphics_pipeline_residency;
pub use make::configure_preload_threads;

/// Keeps compiled host pipelines, and the list of the pipelines the title
/// creates, in `dir` (a folder of the cache) across runs.
pub fn use_pipeline_cache(dir: std::path::PathBuf) {
    blobs::use_pipeline_cache(dir);
}

/// The title's watchdog heartbeat is at `at` (`luna_loader::watchdog_heartbeat`):
/// while the title's threads wait for pipelines it is fed ([`make`]).
pub fn feed_watchdog_at(at: usize) {
    make::feed_watchdog_at(at);
}

/// Whether the title is kept at its menu while its pipelines are made
/// (`make::holding_input`).
pub fn holding_input() -> bool {
    make::holding_input()
}

/// Holds the calling title thread until every queued pipeline is made
/// (`make::wait_until_all_made`).
pub fn wait_until_all_made() {
    make::wait_until_all_made();
}

/// The detour that calls [`wait_until_all_made`] is placed
/// (`make::render_phases_hooked`).
pub fn render_phases_hooked() {
    make::render_phases_hooked();
}

/// Before the host device is made (`blobs::prepare_host`).
pub(crate) fn prepare_host() {
    blobs::prepare_host();
}

/// At the end of a run: the pipelines' blobs still queued are written
/// (`blobs::end`), and the title's creations the lists on disk lack
/// (`created::save`).
pub fn save_pipeline_cache() {
    blobs::end();
    blobs::save_created();
}

/// The diagnostics report's line of the pipeline blobs (`blobs::report`).
#[cfg(feature = "diagnostics")]
pub(crate) fn blobs_report() {
    blobs::report();
}

/// Pixel programs translated (or taken from the cache) whose killed lanes go on with their
/// quad, and their kills (`luna_shader::emit::live_quad_kills`).
#[cfg(feature = "diagnostics")]
static LIVE_QUADS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Compute programs translated (or taken from the cache), not replaced, whose console waves run
/// as two host waves that meet around their LDS accesses, with their meetings made and left out
/// (`luna_shader::emit::HostShader::lds_meetings`).
#[cfg(feature = "diagnostics")]
static LDS_MEETINGS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The diagnostics report's line of [`LDS_MEETINGS`].
#[cfg(feature = "diagnostics")]
pub(crate) fn lds_meetings_report() {
    use std::sync::atomic::Ordering::Relaxed;
    tracing::debug!(
        "compute programs whose console waves are two host waves meeting around their LDS accesses: {} \
         translated since the start, {} meetings made in them and {} left out where no LDS write lies since \
         they met (each named in a line \"console waves in two host waves\")",
        LDS_MEETINGS[0].load(Relaxed),
        LDS_MEETINGS[1].load(Relaxed),
        LDS_MEETINGS[2].load(Relaxed)
    );
}

/// Programs translated (or taken from the cache) that read other lanes as the console's lanes, and
/// those instructions, by kind (`luna_shader::emit::lane_reads`): pixel reads within a quad,
/// compute samples with implicit derivatives, `ds_bpermute_b32` in a compute wave of 64.
#[cfg(feature = "diagnostics")]
static LANE_READS: [std::sync::atomic::AtomicU64; 6] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// The diagnostics report's line of [`LANE_READS`].
#[cfg(feature = "diagnostics")]
pub(crate) fn lane_reads_report() {
    use std::sync::atomic::Ordering::Relaxed;
    let n = |k: usize| LANE_READS[k].load(Relaxed);
    tracing::debug!(
        "cross-lane reads as the console's, translated since the start: pixel programs reading within their \
         quads through quad operations (helper lanes included) {} ({} reads); compute programs sampling by \
         gradients from their quads {} ({} samples); compute programs permuting within each half of a wave of \
         64 {} ({} permutes)",
        n(0),
        n(1),
        n(2),
        n(3),
        n(4),
        n(5)
    );
}

/// The diagnostics report's line of [`LIVE_QUADS`].
#[cfg(feature = "diagnostics")]
pub(crate) fn live_quads_report() {
    use std::sync::atomic::Ordering::Relaxed;
    tracing::debug!(
        "pixel programs whose killed lanes go on with their quad (structure::live_quad_sources): {} \
         translated since the start, {} kills in them (each named in a line \"killed lanes go on \
         with their quad\")",
        LIVE_QUADS[0].load(Relaxed),
        LIVE_QUADS[1].load(Relaxed)
    );
}

pub(crate) fn note_gameplay_frames(frames: u64) {
    make::note_gameplay_frames(frames);
}

pub(crate) fn note_non_gameplay_window() {
    make::note_non_gameplay_window();
}

#[cfg(test)]
mod stream_tests {
    use super::{
        PIPELINE_IIDS, StreamDesc, create_stream, release, subobject_data_size, subobject_end,
    };

    #[test]
    fn create_stream_reads_unaligned_shader_bytecode_without_ub() {
        // Place a 24-byte vertex shader subobject (kind = 1, empty Bytecode at +8)
        // at unaligned offsets (+1 and +4) inside an aligned backing buffer.
        #[repr(align(8))]
        struct Backing([u8; 32]);

        for offset in [1usize, 4usize] {
            let mut backing = Backing([0u8; 32]);
            let subobject = &mut backing.0[offset..offset + 24];
            subobject[0..4].copy_from_slice(&1u32.to_le_bytes()); // vertex shader

            let desc = StreamDesc {
                size: 24,
                stream: subobject.as_ptr(),
            };
            let mut out: crate::object::This = std::ptr::null_mut();
            let hr = create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut out);
            assert_eq!(hr, 0, "offset {offset}: expected S_OK");
            assert!(!out.is_null());
            assert_eq!(release(out), 0);
        }
    }

    #[test]
    fn stream_subobject_bounds_allow_only_missing_final_padding() {
        // Blend (336 padded, 332 read) and sample description (16 padded,
        // 12 read) may omit their final 4-byte alignment tail.
        assert_eq!(subobject_data_size(8, 336), 332);
        assert_eq!(subobject_data_size(17, 16), 12);
        assert_eq!(subobject_end(0, 336, 332, 336), Some(336));
        assert_eq!(subobject_end(0, 336, 332, 332), Some(332));
        assert_eq!(subobject_end(0, 16, 12, 12), Some(12));

        // Rasterizer's 48 bytes are its 4-byte type plus 44-byte data, not
        // trailing padding; other subobjects have no optional tail either.
        assert_eq!(subobject_data_size(10, 48), 48);
        assert_eq!(subobject_data_size(9, 8), 8);
        assert_eq!(subobject_end(0, 48, 48, 48), Some(48));
        assert_eq!(subobject_end(0, 8, 8, 8), Some(8));
        assert_eq!(subobject_end(8, 8, 8, 16), Some(16));

        // Partial padding is not enough to start another subobject.
        assert_eq!(subobject_end(0, 336, 332, 333), None);
        assert_eq!(subobject_end(0, 336, 332, 335), None);
        assert_eq!(subobject_end(0, 336, 332, 331), None);
        assert_eq!(subobject_end(0, 16, 12, 13), None);
        assert_eq!(subobject_end(0, 16, 12, 15), None);

        // Checked arithmetic still rejects wrapped offsets and ends.
        assert_eq!(subobject_end(usize::MAX, 8, 4, usize::MAX), None);
        assert_eq!(subobject_end(usize::MAX - 3, 8, 4, usize::MAX), None);
    }
}

#[cfg(test)]
mod store_flags_tests {
    use luna_shader::gfx10::{Encoding, decode};
    use luna_shader::{HwStage, NativeProgram, native::StageIo};

    use super::program_store_flags;

    fn ref_stores(program: &NativeProgram) -> bool {
        let Ok(code) = decode(&program.code) else {
            return true;
        };
        code.iter().any(|i| {
            let name = i.name();
            match i.encoding {
                Encoding::Mubuf
                | Encoding::Mtbuf
                | Encoding::Smem
                | Encoding::Flat
                | Encoding::Global => name.is_none_or(|n| {
                    (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
                }),
                Encoding::Sop1 => name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64")),
                _ => false,
            }
        })
    }

    fn ref_stores_by_address(program: &NativeProgram) -> bool {
        let Ok(code) = decode(&program.code) else {
            return true;
        };
        code.iter().any(|i| {
            let name = i.name();
            match i.encoding {
                Encoding::Smem | Encoding::Flat | Encoding::Global => name.is_none_or(|n| {
                    (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
                }),
                Encoding::Sop1 => name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64")),
                _ => false,
            }
        })
    }

    fn ref_stores_images(program: &NativeProgram) -> bool {
        let Ok(code) = decode(&program.code) else {
            return true;
        };
        code.iter().any(|i| {
            matches!(i.encoding, Encoding::Mimg)
                && i.name()
                    .is_none_or(|n| n.contains("store") || n.contains("atomic"))
        })
    }

    fn program_of(words: &[u32]) -> NativeProgram {
        let mut code = Vec::with_capacity(words.len() * 4);
        for w in words {
            code.extend_from_slice(&w.to_le_bytes());
        }
        NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 4,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::None,
            code,
        }
    }

    #[test]
    fn unified_store_flags_match_three_separate_checks() {
        const S_ENDPGM: u32 = (0x17F << 23) | (0x001 << 16);
        const S_MOV_B32: u32 = (0x17D << 23) | (0x003 << 8) | 0x80;
        const S_SETPC_B64: u32 = (0x17D << 23) | (0x020 << 8);
        const S_SWAPPC_B64: u32 = (0x17D << 23) | (0x021 << 8);

        let mubuf_load = [(0x38 << 26) | (0x00c << 18), 0];
        let mubuf_store = [(0x38 << 26) | (0x01c << 18), 0];
        let mtbuf_store = [(0x3A << 26) | (0x004 << 16), 0];
        let smem_load = [0x3D << 26, 0];
        let smem_store = [(0x3D << 26) | (0x010 << 18), 0];
        let smem_scratch_store = [(0x3D << 26) | (0x015 << 18), 0];
        let global_load = [(0x37 << 26) | (2 << 14) | (0x00c << 18), 0];
        let global_store = [(0x37 << 26) | (2 << 14) | (0x01c << 18), 0];
        let scratch_store = [(0x37 << 26) | (1 << 14) | (0x01c << 18), 0];
        let mimg_load = [0x3C << 26, 0];
        let mimg_store = [(0x3C << 26) | (0x008 << 18), 0];
        let unknown_mubuf = [(0x38 << 26) | (0x07f << 18), 0];
        let unknown_mimg = [(0x3C << 26) | (0x07f << 18), 0];

        let samples: &[(&[u32], (bool, bool, bool))] = &[
            (&[S_MOV_B32, S_ENDPGM], (false, false, false)),
            (
                &[mubuf_load[0], mubuf_load[1], S_ENDPGM],
                (false, false, false),
            ),
            (
                &[mubuf_store[0], mubuf_store[1], S_ENDPGM],
                (true, false, false),
            ),
            (
                &[mtbuf_store[0], mtbuf_store[1], S_ENDPGM],
                (true, false, false),
            ),
            (
                &[smem_load[0], smem_load[1], S_ENDPGM],
                (false, false, false),
            ),
            (
                &[smem_store[0], smem_store[1], S_ENDPGM],
                (true, true, false),
            ),
            (
                &[smem_scratch_store[0], smem_scratch_store[1], S_ENDPGM],
                (false, false, false),
            ),
            (
                &[global_load[0], global_load[1], S_ENDPGM],
                (false, false, false),
            ),
            (
                &[global_store[0], global_store[1], S_ENDPGM],
                (true, true, false),
            ),
            (
                &[scratch_store[0], scratch_store[1], S_ENDPGM],
                (false, false, false),
            ),
            (
                &[mimg_load[0], mimg_load[1], S_ENDPGM],
                (false, false, false),
            ),
            (
                &[mimg_store[0], mimg_store[1], S_ENDPGM],
                (false, false, true),
            ),
            (
                &[
                    mubuf_store[0],
                    mubuf_store[1],
                    mimg_store[0],
                    mimg_store[1],
                    S_ENDPGM,
                ],
                (true, false, true),
            ),
            (&[S_SETPC_B64], (true, true, false)),
            (&[S_SWAPPC_B64, S_ENDPGM], (true, true, false)),
            (
                &[unknown_mubuf[0], unknown_mubuf[1], S_ENDPGM],
                (true, false, false),
            ),
            (
                &[unknown_mimg[0], unknown_mimg[1], S_ENDPGM],
                (false, false, true),
            ),
            // Truncated / undecodable (runs past end without s_endpgm)
            (&[S_MOV_B32], (true, true, true)),
        ];

        for &(words, expected) in samples {
            let prog = program_of(words);
            let actual = program_store_flags(&prog);
            let reference = (
                ref_stores(&prog),
                ref_stores_by_address(&prog),
                ref_stores_images(&prog),
            );
            assert_eq!(actual, reference, "mismatch for {words:x?}");
            assert_eq!(actual, expected, "unexpected flags for {words:x?}");
        }

        // Unaligned byte length -> decode error -> (true, true, true).
        let mut unaligned = program_of(&[S_ENDPGM]);
        unaligned.code.push(0);
        assert_eq!(program_store_flags(&unaligned), (true, true, true));
        assert_eq!(
            program_store_flags(&unaligned),
            (
                ref_stores(&unaligned),
                ref_stores_by_address(&unaligned),
                ref_stores_images(&unaligned)
            )
        );
    }
}

#[cfg(test)]
mod shader_registry_tests {
    use super::*;

    #[test]
    fn a_container_is_shared_while_held() {
        use std::sync::atomic::{AtomicU64, Ordering};
        static N: AtomicU64 = AtomicU64::new(0);
        let bytes = format!(
            "weak-registry-test-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        );
        let a = shader("pixel", bytes.as_bytes());
        let b = shader("pixel", bytes.as_bytes());
        assert!(Arc::ptr_eq(&a, &b), "the live container is shared");
        // Let go: the weak entry no longer upgrades (its counters are
        // balanced by `Shader`'s Drop, not asserted here: other tests
        // create containers in parallel).
        drop(a);
        drop(b);
        let c = shader("pixel", bytes.as_bytes());
        assert_eq!(c.hash, a_hash(bytes.as_bytes()));
    }

    fn a_hash(bytes: &[u8]) -> String {
        blake3::hash(bytes).to_hex()[..16].to_owned()
    }

    #[test]
    fn shed_dxil_flag_parser_defaults_on_and_accepts_off_values() {
        assert!(shed_dxil_enabled_from(None));
        assert!(shed_dxil_enabled_from(Some("1")));
        assert!(shed_dxil_enabled_from(Some("true")));
        assert!(!shed_dxil_enabled_from(Some("0")));
        assert!(!shed_dxil_enabled_from(Some("off")));
        assert!(!shed_dxil_enabled_from(Some(" FALSE ")));
    }

    #[test]
    fn store_dxil_moves_host_dxil_into_sheddable_slot() {
        // `KEPT` is process-global and sibling tests translate in
        // parallel: retry the measure until a quiet window, still
        // asserting exact accounting when one is found.
        for _ in 0..50 {
            let mut t = Translated {
                host: luna_shader::emit::HostShader {
                    stage: luna_shader::HwStage::Ps,
                    dxil: vec![1, 2, 3, 4],
                    user_data: Vec::new(),
                    samplers: Vec::new(),
                    static_samplers: Vec::new(),
                    root_cbvs: Vec::new(),
                    root_srvs: Vec::new(),
                    root_uavs: Vec::new(),
                    root_indexed_views: Vec::new(),
                    half_views: Vec::new(),
                    half_accesses: 0,
                    lds_meetings: [0; 2],
                    constant_reads: Vec::new(),
                    slot_views: Vec::new(),
                    direct_constants: Vec::new(),
                },
                used: Vec::new(),
                stores: false,
                stores_by_address: false,
                stores_images: false,
                threads: None,
                replaced: false,
                dxil: Mutex::new(None),
            };
            let before = kept();
            t.store_dxil();
            assert!(t.host.dxil.is_empty());
            assert_eq!(
                t.dxil.lock().unwrap_or_else(|e| e.into_inner()).as_deref(),
                Some(&[1u8, 2, 3, 4][..])
            );
            let after = kept();
            // Shed round-trip accounting: taking the slot decrements exactly once.
            let taken = t
                .dxil
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
                .unwrap();
            KEPT[2].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
            KEPT[3].fetch_sub(taken.len() as u64, std::sync::atomic::Ordering::Relaxed);
            if after[2] == before[2] + 1 && after[3] == before[3] + 4 && kept() == before {
                return;
            }
        }
        panic!("dxil shed accounting never matched in 50 tries (parallel tests perturb KEPT)");
    }

    #[test]
    fn a_marked_container_keeps_its_len_without_bytes() {
        // `mark_persisted` in tests never drops the bytes
        // (`RELEASE_CONTAINERS` is false under cfg(test)), so the held
        // bytes and the length agree; outside tests the bytes go and
        // only the length stays for `container_bytes` reloads.
        let s = shader("pixel", b"shed-slot-test-container");
        assert_eq!(s.container_len(), b"shed-slot-test-container".len());
        s.mark_persisted();
        assert!(
            s.container
                .persisted
                .load(std::sync::atomic::Ordering::Acquire)
        );
        assert_eq!(
            s.container_bytes().expect("bytes").len(),
            b"shed-slot-test-container".len()
        );
    }

    #[test]
    fn prune_due_throttles_past_the_growth_boundary() {
        assert!(!prune_due(SHADERS_PRUNE_AT, 0));
        assert!(prune_due(SHADERS_PRUNE_AT + 1, 0));
        let last = SHADERS_PRUNE_AT + 1;
        assert!(!prune_due(last + SHADERS_PRUNE_GROWTH - 1, last));
        assert!(prune_due(last + SHADERS_PRUNE_GROWTH, last));
        assert!(
            !prune_due(1_000_000, usize::MAX),
            "saturating, never wraps due"
        );
    }

    #[test]
    fn builder_shader_gates_on_compute_and_never_caches_unreadable_bytes() {
        // No spilled (structure-builder) container fixture exists in-tree,
        // so the true case cannot be exercised here; the gate, the
        // no-cache-on-unreadable rule and the cached parse are covered.
        let make = |stage: &'static str| {
            Arc::new(Shader {
                stage,
                cull: false,
                hash: "0123456789abcdef".to_owned(),
                full_hash: *blake3::hash(stage.as_bytes()).as_bytes(),
                container: ContainerSlot {
                    len: 9,
                    bytes: Mutex::new(None),
                    persisted: std::sync::atomic::AtomicBool::new(false),
                },
                translated: OnceLock::new(),
                quad: OnceLock::new(),
                stores_any: OnceLock::new(),
                builder_shader: OnceLock::new(),
                translation_state: std::sync::atomic::AtomicU8::new(TRANSLATION_UNTRANSLATED),
                prequeued: std::sync::atomic::AtomicBool::new(false),
                lists: OnceLock::new(),
            })
        };
        // Not compute: false without touching the container or the cache.
        let pixel = make("pixel");
        assert!(!pixel.builder_shader());
        assert!(pixel.builder_shader.get().is_none());
        // Compute with unreadable bytes: false, and not cached.
        let compute = make("compute");
        assert!(!compute.builder_shader());
        assert!(compute.builder_shader.get().is_none());
        // Bytes readable (not a container): the parse decides false and
        // the answer is kept.
        *compute
            .container
            .bytes
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(Arc::from(&b"nope-nope"[..]));
        assert!(!compute.builder_shader());
        assert_eq!(compute.builder_shader.get(), Some(&false));
    }

    #[test]
    fn timed_state_publishes_done_and_resets_on_panic() {
        use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
        // Success: init observes TRANSLATING; publish lands outside.
        let cell: OnceLock<Option<Translated>> = OnceLock::new();
        let state = AtomicU8::new(TRANSLATION_UNTRANSLATED);
        let seq = AtomicU64::new(0);
        assert!(
            timed_state(&cell, &state, &seq, || {
                assert_eq!(state.load(Ordering::Acquire), TRANSLATION_TRANSLATING);
                None
            })
            .is_none()
        );
        assert_eq!(state.load(Ordering::Acquire), TRANSLATION_DONE);
        assert_eq!(seq.load(Ordering::Acquire), 1);

        // Panic: the state resets to untranslated and nothing is kept.
        let cell: OnceLock<Option<Translated>> = OnceLock::new();
        let state = AtomicU8::new(TRANSLATION_UNTRANSLATED);
        let seq = AtomicU64::new(0);
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = timed_state(&cell, &state, &seq, || {
                assert_eq!(state.load(Ordering::Acquire), TRANSLATION_TRANSLATING);
                panic!("translation blew up");
            });
        }));
        assert!(panicked.is_err());
        assert_eq!(state.load(Ordering::Acquire), TRANSLATION_UNTRANSLATED);
        assert_eq!(seq.load(Ordering::Acquire), 0);
        assert!(cell.get().is_none());
    }
}
