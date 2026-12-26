//! The host's two queues. The title has one graphics queue and four
//! compute queues, ordered against each other only by its own fences (its
//! value waits and bottom-of-pipe writes, and its queue fences). Its
//! graphics queue's submissions run on host queue [`GRAPHICS`], those of
//! its compute queues on [`COMPUTE`], one host queue for the four, in the
//! order they are submitted.
//!
//! The copies into buffers in the card's memory that a title event says
//! are final and that no list still to run depends on as they were (the
//! fed graphics heap, buffer objects, taken buffers, the pieces' bytes)
//! go to the copy queue (`crate::host::Host::copy_send`, `pieces_send`);
//! every submission's
//! queue goes behind its fence, and neither host queue waits for the other
//! on their account. Everything else of the layer's own that goes to the
//! card ahead of a submission's lists (the readback objects' bytes,
//! textures, the sends to copies in the card's memory, the card copies
//! between host copies) goes to [`GRAPHICS`],
//! whichever queue the lists run on: those sends are numbered and ordered
//! on one queue (`crate::shadow`'s notes on the relay, `QUEUE_ORDER` in `crate::host`),
//! and the relay's fetch of card copies' pieces is ordered among them
//! there. A submission's lists run on its own host queue with their
//! preludes (the fills on the card), the copies behind them and the compare
//! of copies in the card's memory.
//!
//! The two queues are ordered against each other by host fence waits
//! (`ID3D12CommandQueue::Wait` on the other queue's fence, at a value
//! already signalled), each placed by `crate::host::Host::order`, only
//! where something asks ([`WHY_TITLE`] to [`WHY_FETCH`]), the same way
//! round for both queues where the reason is what both lists touch:
//! - a value wait of the title's that a flight's bottom-of-pipe write
//!   meets;
//! - a title list with a wait for earlier work: behind everything sent to
//!   the other queue before it;
//! - a texture or a range of a host copy both touch, one writing it, or
//!   what the layer's copies on the card, its compare or its fills read
//!   and the other writes, or two compares;
//! - a texture a submission does not write that the layer's copy of a
//!   texture read back takes to the copy layout and back: behind a flight
//!   of the other queue that names it, and, as a flight may read it
//!   through a view picked from a heap (not tracked), behind every flight
//!   of the other queue unless the newest names it (`crate::host`
//!   `untold`);
//! - the other way round, a flight of the other queue whose copy back
//!   takes a texture to the copy layout and back, which the submission
//!   does not name and may reach through a view picked from a heap: behind
//!   the whole flight, where the title's waits put the submission behind a
//!   mark inside it (the copy back follows the flight's marks) or the
//!   flight does not write the texture (`crate::host` `bracketed`). The
//!   layout changes the title's barriers state order nothing here: they
//!   stand where they stand on the console (`crate::barriers`), and the
//!   title orders them by its fences;
//! - the layer's sends to the graphics queue: one goes behind every
//!   compute flight the card may still run (what their shaders read
//!   through views picked from a heap is not tracked); compute lists go
//!   behind every send before them (the graphics queue's fence is
//!   signalled behind a submission's sends), so a compute submission with
//!   sends of its own goes behind everything sent to the graphics queue
//!   before it;
//! - the relay's fetch of card copies' pieces (on the graphics queue,
//!   behind every compute flight sent before it): compute lists sent after
//!   it go behind it, so that it never reads a piece a later flight is
//!   writing.
//!
//! Settles and the title's fence waits order the queues on the CPU: what
//! they wait for has run.

use windows::Win32::Graphics::Direct3D12::{D3D12_COMMAND_LIST_TYPE, D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_DIRECT};

/// The host queue of the title's graphics queue, of the layer's own sends,
/// presents and synchronous submissions.
pub(crate) const GRAPHICS: usize = 0;
/// The host queue of the title's compute queues.
pub(crate) const COMPUTE: usize = 1;

/// Pure gate for whether real `D3D12_COMMAND_LIST_TYPE_COMPUTE` queue mode may run.
/// Disabled whenever `LARP_ONE_QUEUE=1` or `!late` (e.g. `LARP_GPU_TIMING=1`).
pub(crate) const fn real_compute_queue_enabled(asked: bool, one_queue: bool, late: bool) -> bool {
    asked && !one_queue && late
}

/// Validates and resolves the host submission queue when real compute queues may be active.
///
/// - When `!late`: refuses to force `COMPUTE` lists onto `GRAPHICS`.
/// - When `late && requested == COMPUTE && real_compute`:
///   - all-`DIRECT` runs (e.g. heap-ahead helper lists) reroute to `GRAPHICS` (counted);
///   - true mixed `DIRECT` + `COMPUTE` runs fail loudly instead of sending `COMPUTE` lists to `GRAPHICS`.
/// - When `late && requested == GRAPHICS && real_compute`: refuses any `COMPUTE` list.
pub(crate) fn choose_submission_queue(
    late: bool,
    requested: usize,
    real_compute: bool,
    has_runs: bool,
    all_compute: bool,
    all_direct: bool,
) -> Result<usize, &'static str> {
    if !late {
        if real_compute && has_runs && !all_direct {
            return Err("non-late submission received COMPUTE command lists while real compute queue is active");
        }
        return Ok(GRAPHICS);
    }
    if !real_compute || !has_runs {
        return Ok(requested);
    }
    if requested == COMPUTE {
        if all_direct {
            record_compute_fallback_direct(FALLBACK_MIXED_LIST);
            return Ok(GRAPHICS);
        }
        if !all_compute {
            record_compute_fallback_direct(FALLBACK_MIXED_LIST);
            return Err("mixed DIRECT and COMPUTE command lists in a single submission");
        }
        Ok(COMPUTE)
    } else if !all_direct {
        Err("COMPUTE command list routed to GRAPHICS host queue")
    } else {
        Ok(GRAPHICS)
    }
}

/// Whether `LARP_REAL_COMPUTE_QUEUE` is active (read once, disabled when
/// `LARP_ONE_QUEUE=1` or `!host::late()` / `LARP_GPU_TIMING=1`).
pub fn real_compute_queue() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let asked = crate::perf_flags::flag_on_default_on(std::env::var("LARP_REAL_COMPUTE_QUEUE").ok().as_deref());
        let one_q = one();
        let late = crate::host::late();
        let on = real_compute_queue_enabled(asked, one_q, late);
        tracing::info!(
            on,
            real_compute_queue = on,
            asked,
            one_queue = one_q,
            late,
            "host queues: compute queue type configured (LARP_REAL_COMPUTE_QUEUE)"
        );
        on
    })
}

pub(crate) fn compute_queue_type() -> D3D12_COMMAND_LIST_TYPE {
    if real_compute_queue() { D3D12_COMMAND_LIST_TYPE_COMPUTE } else { D3D12_COMMAND_LIST_TYPE_DIRECT }
}

pub(crate) fn compute_allocator_kind() -> usize {
    if real_compute_queue() { crate::allocators::COMPUTE } else { crate::allocators::DIRECT }
}

pub(crate) fn allocator_kind_for_title(kind: u32) -> usize {
    if kind == 2 && !one() { compute_allocator_kind() } else { crate::allocators::DIRECT }
}

/// Per-reason counts of graphics-only commands or mixed lists detected on a
/// real compute list/submission and diverted or safely skipped.
pub(crate) const FALLBACK_DRAW: usize = 0;
pub(crate) const FALLBACK_CLEAR_RTV: usize = 1;
pub(crate) const FALLBACK_CLEAR_DSV: usize = 2;
pub(crate) const FALLBACK_RESOLVE: usize = 3;
pub(crate) const FALLBACK_SET_TARGETS: usize = 4;
pub(crate) const FALLBACK_TWIN_PLANE: usize = 5;
pub(crate) const FALLBACK_MIXED_LIST: usize = 6;
pub(crate) const FALLBACK_PRELUDE_LAYOUT: usize = 7;
pub(crate) const FALLBACK_BRACKET_DIRECT: usize = 8;
pub(crate) const FALLBACK_BARRIER_LAYOUT: usize = 9;
pub(crate) const FALLBACK_GFX_ROOT: usize = 10;
pub(crate) const FALLBACK_ZERO_DISCARD_SKIPPED_COMPUTE: usize = 11;
pub(crate) const FALLBACK_FOREIGN_COMPUTE: usize = 12;
pub(crate) const FALLBACK_TWIN_PLANE_SKIPPED: usize = 13;
pub(crate) const FALLBACK_PT_PASS: usize = 14;
pub(crate) const FALLBACK_RR_PASS: usize = 15;
const FALLBACK_COUNT: usize = 16;

const FALLBACK_NAMES: [&str; FALLBACK_COUNT] = [
    "draw",
    "clear_rtv",
    "clear_dsv",
    "resolve",
    "set_targets",
    "twin_plane_pass",
    "mixed_direct_list",
    "prelude_gfx_layout",
    "bracket_direct_queue",
    "barrier_gfx_layout",
    "gfx_root_or_state",
    "zero_discard_skipped_compute",
    "foreign_compute",
    "twin_plane_skipped",
    "pt_pass",
    "rr_pass",
];

static COMPUTE_FALLBACK_DIRECT: [std::sync::atomic::AtomicU64; FALLBACK_COUNT] =
    [const { std::sync::atomic::AtomicU64::new(0) }; FALLBACK_COUNT];

pub(crate) fn record_compute_fallback_direct(reason: usize) {
    if reason >= FALLBACK_COUNT {
        return;
    }
    let prev = COMPUTE_FALLBACK_DIRECT[reason].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if prev == 0 {
        tracing::info!(
            reason = FALLBACK_NAMES[reason],
            "real compute queue: compute_fallback_direct first hit"
        );
    }
}

pub(crate) fn compute_fallback_direct_counts() -> [u64; FALLBACK_COUNT] {
    COMPUTE_FALLBACK_DIRECT.each_ref().map(|c| c.load(std::sync::atomic::Ordering::Relaxed))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum OpenTextureReason {
    ForeignPass,
    LegacyNoPcMeta,
    BindStagesLegacy,
    SideShiftOrLegacyMirror,
    ReplacedShader,
    PackFromFallback,
}

impl OpenTextureReason {
    const ALL: [Self; 6] = [
        Self::ForeignPass, Self::LegacyNoPcMeta, Self::BindStagesLegacy,
        Self::SideShiftOrLegacyMirror, Self::ReplacedShader, Self::PackFromFallback,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::ForeignPass => "foreign_pass",
            Self::LegacyNoPcMeta => "legacy_no_pc_meta",
            Self::BindStagesLegacy => "bind_stages_legacy",
            Self::SideShiftOrLegacyMirror => "side_shift_or_legacy_mirror",
            Self::ReplacedShader => "replaced_shader",
            Self::PackFromFallback => "pack_from_fallback",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct OpenTexture {
    pub(crate) shader: Option<u64>,
    pub(crate) reason: OpenTextureReason,
}

impl OpenTexture {
    // The low bits store reason + 1 so zero is unrecorded. The high bit
    // distinguishes an unavailable hash from a valid shader hash of zero.
    const HAS_SHADER: u8 = 0x80;

    pub(crate) fn marker(self) -> u8 {
        (self.reason as u8 + 1) | if self.shader.is_some() { Self::HAS_SHADER } else { 0 }
    }

    pub(crate) fn from_marker(marker: u8, hash: u64) -> Option<Self> {
        let at = (marker & !Self::HAS_SHADER).checked_sub(1)?;
        Some(Self {
            shader: (marker & Self::HAS_SHADER != 0).then_some(hash),
            reason: *OpenTextureReason::ALL.get(at as usize)?,
        })
    }
}

// Deduplicate the successful object-texture waits without a lock or a heap
// allocation. Each reason has its own table, and zero is handled separately.
const OPEN_TEXTURE_HASHES: usize = 256;
type OpenTextureHashes = [std::sync::atomic::AtomicU64; OPEN_TEXTURE_HASHES];
static OPEN_TEXTURE_SEEN: [OpenTextureHashes; OpenTextureReason::ALL.len()] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; OPEN_TEXTURE_HASHES] }; OpenTextureReason::ALL.len()];
static OPEN_TEXTURE_OTHER: [std::sync::atomic::AtomicU8; OpenTextureReason::ALL.len()] =
    [const { std::sync::atomic::AtomicU8::new(0) }; OpenTextureReason::ALL.len()];

fn first_open_texture_wait(open: OpenTexture) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let reason = open.reason as usize;
    let Some(shader) = open.shader.filter(|&hash| hash != 0) else {
        let bit = if open.shader.is_some() { 1 } else { 2 };
        return OPEN_TEXTURE_OTHER[reason].load(Relaxed) & bit == 0
            && OPEN_TEXTURE_OTHER[reason].fetch_or(bit, Relaxed) & bit == 0;
    };
    let hashes = &OPEN_TEXTURE_SEEN[reason];
    let start = (shader ^ (shader >> 32)) as usize % hashes.len();
    for seen in hashes[start..].iter().chain(&hashes[..start]) {
        match seen.load(Relaxed) {
            current if current == shader => return false,
            0 => match seen.compare_exchange(0, shader, Relaxed, Relaxed) {
                Ok(_) => return true,
                Err(current) if current == shader => return false,
                Err(_) => {}
            },
            _ => {}
        }
    }
    if OPEN_TEXTURE_OTHER[reason].fetch_or(4, Relaxed) & 4 == 0 {
        tracing::info!(reason = open.reason.name(), "send_obj_tex opening shader log is full");
    }
    false
}

#[cold]
#[inline(never)]
pub(crate) fn log_open_texture_wait(fence: u64, open: OpenTexture) {
    if first_open_texture_wait(open) {
        let reason = open.reason.name();
        if let Some(hash) = open.shader {
            tracing::info!(
                compute_fence = fence, reason, shader = %format_args!("{hash:016x}"),
                "send_obj_tex wait kept for open_textures on compute flight"
            );
        } else {
            tracing::info!(
                compute_fence = fence, reason, shader = "unavailable",
                "send_obj_tex wait kept for open_textures on compute flight"
            );
        }
    }
}

/// The builds-only queue is independent of the two title queues.
pub(crate) const T4_COMPUTE_TYPE: D3D12_COMMAND_LIST_TYPE =
    windows::Win32::Graphics::Direct3D12::D3D12_COMMAND_LIST_TYPE_COMPUTE;

/// The title's queue kind (`D3D12_COMMAND_LIST_TYPE`: 2 compute) as the
/// host queue its submissions run on.
pub(crate) fn for_kind(kind: u32) -> usize {
    if kind == 2 && !one() { COMPUTE } else { GRAPHICS }
}

/// `LARP_ONE_QUEUE=1`: the title's compute queues' submissions run on
/// the graphics host queue too, in the order they are submitted, to tell
/// whether a fault needs the two queues.
fn one() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::perf_flags::flag_on_default_off(std::env::var_os("LARP_ONE_QUEUE").as_deref());
        if on {
            tracing::info!("host queues: one (LARP_ONE_QUEUE); the title's compute queues' submissions run on the graphics host queue");
        }
        on
    })
}

/// The other host queue.
pub(crate) const fn other(queue: usize) -> usize {
    1 - queue
}

/// A host queue's name for the log.
pub(crate) fn name(queue: usize) -> &'static str {
    if queue == COMPUTE { "compute" } else { "graphics" }
}

/// Why a host queue was told to wait for the other ([`waited`]): a value
/// wait of the title's met by a flight's bottom-of-pipe write.
pub(crate) const WHY_TITLE: usize = 0;
/// Its lists, or the layer's work in them (copies on the card, the
/// compare of copies in the card's memory, fills on the card), touch a
/// texture or a range of a host copy that a flight of the other queue
/// touches, one of the two writing it (a texture: or taking it to a copy
/// layout and back for a copy back).
pub(crate) const WHY_SHARED: usize = 1;
/// The layer's sends to the graphics queue: there, a send ahead of its
/// lists (readback objects' bytes and textures up, card copies, the
/// relay's fetch, tile mappings) touching what a compute
/// flight names; on
/// the compute queue, the lists behind the sends before them. (The copy
/// queue's are not waits for the other queue.)
pub(crate) const WHY_SEND: usize = 2;
/// A send on the graphics queue, or a texture a submission does not write
/// that the layer takes to a copy layout and back, where the layer cannot
/// tell whether a flight of the other queue
/// reads it (views picked from a heap by a computed index are not
/// tracked): behind every flight of the other queue. Or a texture a flight
/// of the other queue takes to a copy layout and back that the
/// submission may reach so: behind that flight.
pub(crate) const WHY_UNTOLD: usize = 3;
/// A title list with a wait for earlier work (its setup lists, run before
/// a list that reuses a transient page another queue released): behind
/// everything submitted before it on the other host queue.
pub(crate) const WHY_SETUP: usize = 4;
/// On the compute queue: behind the relay's fetch of card copies' pieces
/// on the graphics queue (a wait on the relay's own fence).
pub(crate) const WHY_FETCH: usize = 5;
/// The reasons counted.
#[cfg(feature = "diagnostics")]
const WHYS: usize = 6;

/// Diagnostics, since the last report, per host queue: the title's
/// submissions prepared for it, the `ExecuteCommandLists` of their lists,
/// of them those sent with work of the other queue the card may still run
/// that the queue was not told to wait for, the waits for the other queue
/// it was told by reason.
#[cfg(feature = "diagnostics")]
static COUNTS: [[std::sync::atomic::AtomicU64; 3 + WHYS]; 2] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 3 + WHYS] }; 2];
/// Diagnostics, since the last report, per host queue: of the submissions
/// that were told to wait for [`WHY_UNTOLD`] by them, the textures
/// `crate::host`'s `untold` found in the submissions, and those its
/// `bracketed` found in the other queue's flights.
#[cfg(feature = "diagnostics")]
static UNTOLD: [[std::sync::atomic::AtomicU64; 2]; 2] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; 2];
/// Diagnostics, since the last report: the graphics queue's waits for
/// [`WHY_UNTOLD`] asked by a send of the layer's, by the send's kind (the
/// `SEND_` places).
#[cfg(feature = "diagnostics")]
static UNTOLD_SENDS: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// The kinds of the layer's sends to the graphics queue that go behind the
/// compute flights (`crate::host::Host::graphics_send`): the readback
/// objects' bytes, the texture events' uploads, the mip handles' copies,
/// the uploads into title texture objects, the sends to copies in the
/// card's memory with the card copies between host copies, and the tile
/// mappings of reserved buffers taken out (`crate::sparse`).
pub(crate) const SEND_READBACK: usize = 0;
pub(crate) const SEND_EVENT_TEXTURES: usize = 1;
pub(crate) const SEND_MIP_HANDLES: usize = 2;
pub(crate) const SEND_OBJECT_TEXTURES: usize = 3;
pub(crate) const SEND_COPIES: usize = 4;
pub(crate) const SEND_TILES: usize = 5;
/// The layer's own passes over the picture before it is presented.
pub(crate) const SEND_LAYER_PASSES: usize = 6;

pub(crate) const NARROW_SITE_UNTOLD: usize = 0;
pub(crate) const NARROW_SITE_BRACKETED: usize = 1;
pub(crate) const NARROW_SITE_SEND: usize = 2;
pub(crate) const NARROW_SITE_CARD: usize = 3;

pub(crate) const NARROW_KEPT_OPEN_TEX: usize = 0;
pub(crate) const NARROW_KEPT_OPEN_PICKS: usize = 1;
pub(crate) const NARROW_KEPT_UNKEYED_SEND: usize = 2;
pub(crate) const NARROW_KEPT_NAMED: usize = 3;
pub(crate) const NARROW_KEPT_NO_TOUCH: usize = 4;

static NARROW_AVOIDED: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];
static NARROW_KEPT: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

#[inline]
pub(crate) fn send_edge(kind: usize) -> &'static str {
    match kind {
        SEND_READBACK => "send_readback",
        SEND_EVENT_TEXTURES => "send_event_tex",
        SEND_MIP_HANDLES => "send_mip_handle",
        SEND_OBJECT_TEXTURES => "send_obj_tex",
        SEND_COPIES => "card_copies",
        SEND_TILES => "send_tile_unmap",
        SEND_LAYER_PASSES => "send_layer_passes",
        _ => "send_other",
    }
}

#[inline]
pub(crate) fn narrow_avoided(site: usize) {
    if site < NARROW_AVOIDED.len() {
        NARROW_AVOIDED[site].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn narrow_kept(reason: usize) {
    if reason < NARROW_KEPT.len() {
        NARROW_KEPT[reason].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

pub(crate) fn narrow_counts() -> ([u64; 4], [u64; 5]) {
    use std::sync::atomic::Ordering::Relaxed;
    (
        NARROW_AVOIDED.each_ref().map(|c| c.load(Relaxed)),
        NARROW_KEPT.each_ref().map(|c| c.load(Relaxed)),
    )
}

/// Diagnostics, since the last report, per host queue: of its
/// submissions against the flights of the other queue the card may still
/// run that the title's waits leave unordered, the pairs where one writes
/// a texture the other touches, a range of a host copy the other touches,
/// and the pairs that both name a copy of memory the GPU owns or a buffer
/// object.
#[cfg(feature = "diagnostics")]
static UNORDERED: [[std::sync::atomic::AtomicU64; 3]; 2] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 3] }; 2];
/// Diagnostics, since the last report: settles that waited for compute
/// flights.
#[cfg(feature = "diagnostics")]
static SETTLED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Diagnostics, since the last report, per host queue: title lists
/// submitted again with no reset since their last submission; of them,
/// those with a wait for earlier work; and those whose first submission
/// did work besides (not run again).
#[cfg(feature = "diagnostics")]
static REPEATS: [[std::sync::atomic::AtomicU64; 3]; 2] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 3] }; 2];

/// A title list is submitted to host queue `queue` again with no reset
/// since; whether it holds a wait for earlier work, and whether its first
/// submission did other work (diagnostics).
pub(crate) fn repeated(queue: usize, syncs: bool, worked: bool) {
    #[cfg(feature = "diagnostics")]
    for (i, on) in [true, syncs, worked].into_iter().enumerate() {
        if on {
            REPEATS[queue][i].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = (queue, syncs, worked);
}

#[cfg(feature = "diagnostics")]
fn count(queue: usize, at: usize) {
    COUNTS[queue][at].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

static LAST_COMPUTE_FRAME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

const RECENT_COMPUTE_FRAMES: u64 = 4;

fn recent_compute(frame: u64, last: u64) -> bool {
    frame.checked_sub(last).is_some_and(|age| age <= RECENT_COMPUTE_FRAMES)
}

fn parse_prelude_split(value: Option<&str>) -> bool {
    !value.is_some_and(|value| {
        let value = value.trim();
        ["0", "off", "false", "no"].iter().any(|off| value.eq_ignore_ascii_case(off))
    })
}

fn prelude_split_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = !one() && parse_prelude_split(std::env::var("LARP_ASYNC_PRELUDE_SPLIT").ok().as_deref());
        tracing::info!(on, "host queues: graphics prelude signalled apart from the title lists while compute runs (LARP_ASYNC_PRELUDE_SPLIT)");
        on
    })
}

pub(crate) fn split_async_prelude() -> bool {
    prelude_split_enabled()
        && recent_compute(crate::frame::current(), LAST_COMPUTE_FRAME.load(std::sync::atomic::Ordering::Relaxed))
}

/// A submission is prepared for host queue `queue` (diagnostics).
pub(crate) fn submitted(queue: usize) {
    if queue == COMPUTE {
        LAST_COMPUTE_FRAME.store(crate::frame::current(), std::sync::atomic::Ordering::Relaxed);
    }
    #[cfg(feature = "diagnostics")]
    count(queue, 0);
}

/// A submission's lists went to host queue `queue`; `beside`: the other
/// queue had work the card may still run that this one was not told to
/// wait for (diagnostics).
pub(crate) fn sent(queue: usize, beside: bool) {
    #[cfg(feature = "diagnostics")]
    {
        count(queue, 1);
        if beside {
            count(queue, 2);
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = (queue, beside);
}

/// Host queue `queue` was told to wait for the other, for `why`
/// (diagnostics).
pub(crate) fn waited(queue: usize, why: usize) {
    #[cfg(feature = "diagnostics")]
    count(queue, 3 + why);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (queue, why);
}

/// The textures `crate::host`'s `untold` and `bracketed` found for a
/// submission to host queue `queue`; `waited`: the queue was told to wait
/// for [`WHY_UNTOLD`] by them (diagnostics).
pub(crate) fn untold_textures(queue: usize, found: [u32; 2], waited: bool) {
    #[cfg(feature = "diagnostics")]
    if waited {
        for (c, n) in UNTOLD[queue].iter().zip(found) {
            c.fetch_add(u64::from(n), std::sync::atomic::Ordering::Relaxed);
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = (queue, found, waited);
}

/// The graphics queue was told to wait for [`WHY_UNTOLD`] by a send of the
/// layer's of `kind` (a `SEND_` place; diagnostics).
pub(crate) fn untold_send(kind: usize) {
    #[cfg(feature = "diagnostics")]
    UNTOLD_SENDS[kind].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = kind;
}

/// A settle waited while compute flights were in the air (diagnostics).
pub(crate) fn settled() {
    #[cfg(feature = "diagnostics")]
    SETTLED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Pairs of a submission to host queue `queue` and flights of the other
/// queue that the title's waits leave unordered: one writing a texture the
/// other touches, one writing a range of a host copy the other touches,
/// both naming a copy of memory the GPU owns or a buffer object
/// (diagnostics).
pub(crate) fn unordered(queue: usize, pairs: [u64; 3]) {
    #[cfg(feature = "diagnostics")]
    for (c, n) in UNORDERED[queue].iter().zip(pairs) {
        c.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = (queue, pairs);
}

/// Kinds of the title's bottom-of-pipe writes ([`write`]): a value of 32
/// or 64 bits, the GPU clock, the system clock.
pub(crate) const WRITE_VALUE32: usize = 0;
pub(crate) const WRITE_VALUE64: usize = 1;
pub(crate) const WRITE_GPU_CLOCK: usize = 2;
pub(crate) const WRITE_SYSTEM_CLOCK: usize = 3;
/// What became of a value write ([`write`]): at memory a value wait has
/// named; of those, the host list ended at it, the write joined to the
/// host list before (nothing recorded between), left to its flight's end
/// for want of a host list.
pub(crate) const WRITE_WAITED: usize = 4;
pub(crate) const WRITE_ENDED: usize = 5;
pub(crate) const WRITE_JOINED: usize = 6;
pub(crate) const WRITE_NO_LIST: usize = 7;

/// Diagnostics, since the last report: the title's bottom-of-pipe writes by
/// kind and what became of them (the `WRITE_` places); per host queue, the
/// groups its submissions were sent in beyond one each (each a fence signal
/// of its own, behind an `ExecuteCommandLists` where the group has lists: a
/// list ending at a value write); waits for memory values met by a flight's write at a mark
/// before the flight's end, and at its end.
#[cfg(feature = "diagnostics")]
static WRITES: [std::sync::atomic::AtomicU64; 12] = [const { std::sync::atomic::AtomicU64::new(0) }; 12];

/// A bottom-of-pipe write of the title's, or what became of one (a
/// `WRITE_` place; diagnostics).
pub(crate) fn write(what: usize) {
    #[cfg(feature = "diagnostics")]
    WRITES[what].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = what;
}

/// A submission to host queue `queue` was sent in one more group with a
/// signal of its own, not one that took the standing signal (diagnostics).
pub(crate) fn marked(queue: usize) {
    #[cfg(feature = "diagnostics")]
    WRITES[8 + queue].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = queue;
}

/// A wait for a memory value was met by the write of a flight in the air;
/// `early`: from a mark before the flight's end (diagnostics).
pub(crate) fn met_at(early: bool) {
    #[cfg(feature = "diagnostics")]
    WRITES[if early { 10 } else { 11 }].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = early;
}

/// The diagnostics report's line of the bottom-of-pipe writes, per frame.
#[cfg(feature = "diagnostics")]
fn writes_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let w = WRITES.each_ref().map(|c| c.swap(0, Relaxed) as f64 / frames);
    tracing::debug!(
        "  bottom-of-pipe writes of the title per frame: values of 32 bits {:.1}, of 64 bits {:.1}, the GPU clock \
         {:.1}, the system clock {:.1}; of the values, {:.1} at memory a value wait has named: their host list \
         ended there {:.1}, joined to the host list before with nothing between {:.1}, left to their flight's end \
         for want of a host list {:.1}; groups the submissions were sent in beyond one each (a \
         fence signal each, behind an ExecuteCommandLists if it has lists): graphics {:.1}, compute {:.1}; waits for memory values met \
         by a flight's write: from a mark before the flight's end {:.1}, from its end {:.1}",
        w[WRITE_VALUE32],
        w[WRITE_VALUE64],
        w[WRITE_GPU_CLOCK],
        w[WRITE_SYSTEM_CLOCK],
        w[WRITE_WAITED],
        w[WRITE_ENDED],
        w[WRITE_JOINED],
        w[WRITE_NO_LIST],
        w[8 + GRAPHICS],
        w[8 + COMPUTE],
        w[10],
        w[11],
    );
}

/// The diagnostics report's line, per frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn line(frames: f64) {
    writes_line(frames);
    use std::sync::atomic::Ordering::Relaxed;
    let c = COUNTS.each_ref().map(|q| q.each_ref().map(|c| c.swap(0, Relaxed) as f64 / frames));
    let u = UNORDERED.each_ref().map(|q| q.each_ref().map(|c| c.swap(0, Relaxed) as f64 / frames));
    let settled = SETTLED.swap(0, Relaxed) as f64 / frames;
    let r = REPEATS.each_ref().map(|q| q.each_ref().map(|c| c.swap(0, Relaxed) as f64 / frames));
    let (g, k) = (&c[GRAPHICS], &c[COMPUTE]);
    let why = |q: &[f64; 3 + WHYS], why: usize| q[3 + why];
    let t = UNTOLD.each_ref().map(|q| q.each_ref().map(|c| c.swap(0, Relaxed) as f64 / frames));
    let sends = UNTOLD_SENDS.each_ref().map(|c| c.swap(0, Relaxed) as f64 / frames);
    let untold = |q: usize| {
        format!(
            "{:.1} textures of the submissions told to wait by theirs, taken to a copy layout for a copy back and not \
             written, {:.1} of the flights they were told to wait for, taken to a copy layout for a copy back behind \
             the flight and not named by the submission",
            t[q][0], t[q][1]
        )
    };
    let (untold_g, untold_k) = (untold(GRAPHICS), untold(COMPUTE));
    tracing::debug!(
        "  host queues per frame: graphics {:.1} submissions prepared, {:.1} sent with their lists, {:.1} of them \
         with compute work on the card they were not told to wait for; {:.1} waits for compute flights (the title's \
         value waits {:.1}, a texture or range both touch {:.1}, a send touching what a flight names {:.1}, could \
         not tell {:.1} ({untold_g}; of the waits, asked by the layer's sends: {:.1} readback objects' bytes, {:.1} \
         the texture events' uploads, {:.1} the mip handles' copies, {:.1} uploads into texture objects, {:.1} sends \
         to copies in the card's memory and card copies, {:.1} tile mappings taken out), a title list's wait for \
         earlier work {:.1}); {settled:.1} settles with compute flights in the air; compute {:.1} prepared, {:.1} \
         sent, {:.1} of them with graphics work on the card they were not told to wait for; {:.1} waits for the \
         graphics queue, each by what asked the furthest (the title's value waits {:.1}, the sends ahead of them \
         {:.1}, a texture or range both touch {:.1}, could not tell {:.1} ({untold_k}), a title list's wait for earlier work {:.1}, the relay's fetch of card \
         copies' pieces {:.1}); title lists submitted again with no reset since: graphics {:.1} ({:.1} with a wait \
         for earlier work, {:.1} whose first submission did other work, not run again), compute {:.1} ({:.1}, \
         {:.1}); pairs the title's waits leave unordered, one writing what the other touches (0 if the title's \
         fences order all it shares between its queues; the layer orders those it sees): a graphics submission \
         against compute flights {:.1} by textures, {:.1} by ranges of host copies, a compute submission against \
         graphics flights {:.1}, {:.1}; such pairs that both name a copy of memory the GPU owns or a buffer object \
         (reads and writes not told apart; the layer does nothing to those in a list and leaves them to the \
         title's fences): {:.1}, {:.1}",
        g[0],
        g[1],
        g[2],
        g[3..].iter().sum::<f64>(),
        why(g, WHY_TITLE),
        why(g, WHY_SHARED),
        why(g, WHY_SEND),
        why(g, WHY_UNTOLD),
        sends[SEND_READBACK],
        sends[SEND_EVENT_TEXTURES],
        sends[SEND_MIP_HANDLES],
        sends[SEND_OBJECT_TEXTURES],
        sends[SEND_COPIES],
        sends[SEND_TILES],
        why(g, WHY_SETUP),
        k[0],
        k[1],
        k[2],
        k[3..].iter().sum::<f64>(),
        why(k, WHY_TITLE),
        why(k, WHY_SEND),
        why(k, WHY_SHARED),
        why(k, WHY_UNTOLD),
        why(k, WHY_SETUP),
        why(k, WHY_FETCH),
        r[GRAPHICS][0],
        r[GRAPHICS][1],
        r[GRAPHICS][2],
        r[COMPUTE][0],
        r[COMPUTE][1],
        r[COMPUTE][2],
        u[GRAPHICS][0],
        u[GRAPHICS][1],
        u[COMPUTE][0],
        u[COMPUTE][1],
        u[GRAPHICS][2],
        u[COMPUTE][2],
    );
    report_narrowing();
}

/// Logs untold-narrowing and real-compute-queue fallback counters unconditionally
/// at `info!` level (on exit and during diagnostics reports).
pub(crate) fn report_narrowing() {
    let (na, nk) = narrow_counts();
    if na.iter().any(|&v| v > 0) || nk.iter().any(|&v| v > 0) {
        tracing::info!(
            "  bindless untold narrowing: avoided untold={} bracketed={} send={} card={}; kept open_tex={} open_picks={} unkeyed_send={} named={} no_touch={}",
            na[NARROW_SITE_UNTOLD], na[NARROW_SITE_BRACKETED], na[NARROW_SITE_SEND], na[NARROW_SITE_CARD],
            nk[NARROW_KEPT_OPEN_TEX], nk[NARROW_KEPT_OPEN_PICKS], nk[NARROW_KEPT_UNKEYED_SEND], nk[NARROW_KEPT_NAMED], nk[NARROW_KEPT_NO_TOUCH],
        );
    }
    let fb = compute_fallback_direct_counts();
    let total: u64 = fb.iter().sum();
    if total > 0 || real_compute_queue() {
        let mut detail = String::new();
        for (i, &n) in fb.iter().enumerate() {
            if n > 0 {
                if !detail.is_empty() {
                    detail.push(' ');
                }
                detail.push_str(&format!("{}={n}", FALLBACK_NAMES[i]));
            }
        }
        tracing::info!(
            real_compute_queue = real_compute_queue(),
            compute_fallback_direct = total,
            detail = %detail,
            "host queues: real compute queue summary"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::{parse_prelude_split, recent_compute};
    use crate::perf_flags::assert_in_flag_child;

    #[test]
    fn async_prelude_split_requires_compute_within_four_frames() {
        assert!(!recent_compute(0, u64::MAX));
        assert!(!recent_compute(100, u64::MAX));
        assert!(recent_compute(0, 0));
        assert!(recent_compute(12, 8));
        assert!(!recent_compute(13, 8));
        assert!(!recent_compute(7, 8));
    }

    #[test]
    fn async_prelude_split_defaults_on_and_parses_off_spellings() {
        assert!(parse_prelude_split(None));
        assert!(parse_prelude_split(Some("1")));
        assert!(parse_prelude_split(Some("on")));
        for off in ["0", "off", "OFF", "false", "No", " 0 \r\n"] {
            assert!(!parse_prelude_split(Some(off)), "{off:?}");
        }
    }

    #[test]
    fn one_queue_stays_opt_in_and_forces_the_real_compute_queue_off() {
        const TEST: &str = concat!(module_path!(), "::one_queue_stays_opt_in_and_forces_the_real_compute_queue_off");
        for on in ["1", " 1 ", "true", "on"] {
            assert_in_flag_child(TEST, &[("LARP_ONE_QUEUE", on)], || {
                assert!(super::one());
                assert!(!super::real_compute_queue());
                assert_eq!(super::for_kind(2), super::GRAPHICS);
            });
        }
        assert_in_flag_child(TEST, &[("LARP_ONE_QUEUE", "1"), ("LARP_REAL_COMPUTE_QUEUE", "1")], || {
            assert!(!super::real_compute_queue());
        });
        assert_in_flag_child(TEST, &[("LARP_ONE_QUEUE", "0 ")], || {
            assert!(!super::one());
            assert!(super::real_compute_queue());
        });
    }

    #[test]
    fn real_compute_queue_defaults_on_and_allows_explicit_disable() {
        const TEST: &str = concat!(module_path!(), "::real_compute_queue_defaults_on_and_allows_explicit_disable");
        assert_in_flag_child(TEST, &[], || assert!(super::real_compute_queue()));
        assert_in_flag_child(TEST, &[("LARP_REAL_COMPUTE_QUEUE", "1")], || assert!(super::real_compute_queue()));
        for off in ["0", "false", "off"] {
            assert_in_flag_child(TEST, &[("LARP_REAL_COMPUTE_QUEUE", off)], || assert!(!super::real_compute_queue()));
        }
        assert_in_flag_child(TEST, &[("LARP_GPU_TIMING", "1")], || assert!(!super::real_compute_queue()));
    }

    #[test]
    fn compute_fallback_direct_counts_exact_reason() {
        let before = super::compute_fallback_direct_counts();
        super::record_compute_fallback_direct(super::FALLBACK_CLEAR_RTV);
        super::record_compute_fallback_direct(super::FALLBACK_DRAW);
        super::record_compute_fallback_direct(super::FALLBACK_DRAW);
        let after = super::compute_fallback_direct_counts();
        assert_eq!(after[super::FALLBACK_CLEAR_RTV], before[super::FALLBACK_CLEAR_RTV] + 1);
        assert_eq!(after[super::FALLBACK_DRAW], before[super::FALLBACK_DRAW] + 2);
        assert_eq!(after[super::FALLBACK_RESOLVE], before[super::FALLBACK_RESOLVE]);
    }

    #[test]
    fn real_compute_queue_disabled_when_not_late_or_one_queue() {
        assert!(super::real_compute_queue_enabled(true, false, true));
        assert!(!super::real_compute_queue_enabled(true, false, false));
        assert!(!super::real_compute_queue_enabled(true, true, true));
        assert!(!super::real_compute_queue_enabled(false, false, true));
    }

    #[test]
    fn choose_submission_queue_refuses_mixed_compute_and_direct_runs() {
        use super::{COMPUTE, GRAPHICS, choose_submission_queue};
        // Normal all-COMPUTE submission stays on COMPUTE.
        assert_eq!(choose_submission_queue(true, COMPUTE, true, true, true, false), Ok(COMPUTE));
        // All-DIRECT helper submission targeting COMPUTE reroutes cleanly to GRAPHICS.
        assert_eq!(choose_submission_queue(true, COMPUTE, true, true, false, true), Ok(GRAPHICS));
        // True mix of COMPUTE + DIRECT must fail loudly, never silently route to GRAPHICS.
        assert!(choose_submission_queue(true, COMPUTE, true, true, false, false).is_err());
        // COMPUTE list targeting GRAPHICS must fail loudly.
        assert!(choose_submission_queue(true, GRAPHICS, true, true, true, false).is_err());
        // Non-late (!late) refuses COMPUTE lists when real compute queue is active.
        assert!(choose_submission_queue(false, COMPUTE, true, true, true, false).is_err());
        assert_eq!(choose_submission_queue(false, GRAPHICS, true, true, false, true), Ok(GRAPHICS));
        assert_eq!(choose_submission_queue(false, COMPUTE, false, true, false, true), Ok(GRAPHICS));
    }
}
