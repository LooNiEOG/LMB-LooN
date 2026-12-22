//! NVIDIA DLSS or AMD FSR in place of the title's FidelityFX upscaler
//! (on by default; `LARP_UPSCALER=off` leaves the title as it is).
//!
//! The title calls FidelityFX through four imports of
//! `amd_fidelityfx_loader_xbox.dll`; `apps/larp` puts [`create_context`],
//! [`destroy_context`], [`query`] and [`dispatch`] in their slots, so the
//! console's FidelityFX code never runs. The descriptions are FidelityFX's
//! public API (`ffx_api.h`, `ffx_upscale.h`): a context is an object of
//! ours, made for DLSS or for FSR ([`crate::fsr`]) as the upscaler taken
//! when the title makes it. On a DLSS context the jitter queries are
//! answered as FSR answers them, and a dispatch is a DLSS evaluation
//! recorded into the title's host list where the dispatch stands; on an
//! FSR context both are AMD's runtime's. The title picks the FidelityFX path
//! only on a Series S; `apps/larp` detours its pick, after [`prepare`]
//! or [`crate::fsr::prepare`] said one of the two is ready.
//!
//! DittoSR ([`DITTO`]) is a third answer, on the FSR path with its own
//! FidelityFX runtime ([`crate::ffx::Library::Ditto`]).
//!
//! Which upscaler answers (the title's own, DLSS or FSR), and at what part
//! of the output size the title renders for DLSS or FSR, is asked for at any
//! time ([`ask_upscaler`], [`ask_scale`]: the layer's settings) and taken up
//! where the title takes up its own
//! settings: at its start and at its frame reset, which makes the
//! render-size targets, the upscaler and its context again from sizes it
//! asks for anew: every reset
//! destroys the title's FidelityFX context and makes it again (its callback
//! 18, "FidelityFX upscaler (FSR)"), so a change between DLSS and FSR is
//! a context of the other kind. The reset's
//! callback that sets those sizes is detoured ([`resetting`]) and what is
//! asked is taken there, so every size the reset reads is the new one and
//! none read before it is; outside a reset the title is answered as it was
//! at the last. A change asks the title for the reset by the request its
//! own settings raise, on the title's render thread as it begins a frame
//! ([`render_frame_begins`]). The thread matters: the render thread tests
//! the request twice at a frame's end, before and after it lets the update
//! thread go on. A reset found at the first test runs while the update
//! thread waits; one found only at the second runs while the update thread
//! builds the next frame, which is then recorded with pointers the reset
//! freed (the cascade shadows' shader instance, for one). Raised on the
//! render thread at its frame's begin, the request is there at the first test.
//!
//! NGX is called by function pointer from the driver's core library
//! (`_nvngx.dll`), not linked: nothing of NVIDIA's is part of this program.
//! Its parameter maps are a C++ interface, called through its table of
//! virtual functions, whose layout is checked at start ([`Layout`]).

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering::{self, Relaxed}};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, Once, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::core::Interface;

use crate::object::This;

#[path = "dlss/mask_combine.rs"]
mod mask_combine;

/// The title's upscaler is answered by DLSS or FSR where the host has one
/// (checked when the title loads; with neither, the title keeps its own).
/// `LARP_UPSCALER=off` (or `0`, its number) leaves the title's own, unhooked.
pub fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| wanted_for(std::env::var("LARP_UPSCALER").ok().as_deref()))
}

/// [`wanted`] for the variable's value: every value but `off` or `0`, the
/// settings' off by its text or its number (`larp_hle::settings`).
fn wanted_for(value: Option<&str>) -> bool {
    value.is_none_or(|v| {
        let v = v.trim();
        !(v.eq_ignore_ascii_case("off") || v == "0")
    })
}

#[cfg(test)]
mod wanted_tests {
    use super::wanted_for;

    #[test]
    fn upscaler_off_by_text_or_number_is_unhooked() {
        assert!(wanted_for(None));
        for off in ["off", " OFF ", "0", " 0 "] {
            assert!(!wanted_for(Some(off)), "{off:?}");
        }
        for on in ["dlss", "fsr", "dittosr", "1", "2", "3", ""] {
            assert!(wanted_for(Some(on)), "{on:?}");
        }
    }
}

/// The upscalers: the title's own (TAA2), DLSS, FSR, DittoSR, Intel XeSS, DLSS Ray Reconstruction.
pub const OWN: u32 = 0;
pub const DLSS: u32 = 1;
pub const FSR: u32 = 2;
pub const DITTO: u32 = 3;
pub const XESS: u32 = 4;
pub const DLSS_RR: u32 = 5;
/// Asked for: the default ([`ask_upscaler`]).
const DEFAULT: u32 = u32::MAX;
const RR_PRESET_LAUNCH: u32 = u32::MAX;

/// What is asked for: the upscaler, render scale (`f32` bits), independent RR render scale
/// (`0` = follow `ASKED_SCALE`), and RR preset (`RR_PRESET_LAUNCH` = launch env / default F).
static ASKED_UPSCALER: AtomicU32 = AtomicU32::new(DEFAULT);
static ASKED_SCALE: AtomicU32 = AtomicU32::new(0x3F00_0000);
static ASKED_RR_SCALE: AtomicU32 = AtomicU32::new(0);
static ASKED_RR_PRESET: AtomicU32 = AtomicU32::new(RR_PRESET_LAUNCH);
static TAKEN_RR_PRESET: AtomicU32 = AtomicU32::new(RR_PRESET_LAUNCH);

/// What the title is answered with: the scale's bits, the upscaler above
/// them ([`UPSCALER_SHIFT`]); nothing until the title first asks.
static TAKEN: AtomicU64 = AtomicU64::new(NOT_TAKEN);
const NOT_TAKEN: u64 = u64::MAX;
const UPSCALER_SHIFT: u32 = 32;

/// Effective render scale for sampler bias while the lighting cap is active.
const SCALE_NOT_TAKEN: u32 = u32::MAX;
static EFFECTIVE_SCALE: AtomicU32 = AtomicU32::new(SCALE_NOT_TAKEN);

/// One-shot boot frame-reset sync when the title's initial mode or context dimensions
/// were established before the configured upscaler/scale (e.g. DLAA 1.0x or Off) took effect.
static BOOT_RESET_PENDING: AtomicBool = AtomicBool::new(false);
static BOOT_MISMATCH_SYNCED: AtomicU64 = AtomicU64::new(NOT_TAKEN);

fn note_boot_mismatch(asked: u64) {
    if BOOT_MISMATCH_SYNCED.swap(asked, Relaxed) != asked {
        BOOT_RESET_PENDING.store(true, Relaxed);
    }
}

fn expected_render_for_asked(asked: u64, output: [u32; 2]) -> Option<[u32; 2]> {
    if upscaler_of(asked) == OWN || output[0] == 0 || output[1] == 0 {
        return None;
    }
    let scale = f64::from(f32::from_bits(asked as u32));
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    let (w, h) = scaled_size(
        output[0] as i32,
        output[1] as i32,
        lit_scale(output[0] as i32, output[1] as i32, scale),
    );
    Some([w as u32, h as u32])
}

/// Why DLSS, FSR, DittoSR, XeSS, and DLSS-RR, by their number less one, cannot answer in this run.
static MISSING: [OnceLock<String>; 5] = [const { OnceLock::new() }; 5];

/// The title's request for its frame reset (`g_frame_reset_request`, a
/// byte), as an address; 0 where the reset is not hooked, and what is asked
/// later than the start is then for the next start.
static RESET_REQUEST: AtomicUsize = AtomicUsize::new(0);

/// The title's render thread tells its frames' begins
/// ([`render_frame_begins`]); without them the request is not raised.
static RENDER_THREAD: AtomicBool = AtomicBool::new(false);

/// Monotonic generation counters for forced upscaler temporal-history resets ([`request_reset`]).
/// When `LARP_HOT_SWAP_FILE` is unset, `RESET_REQ_GEN` stays 0 (single relaxed load on dispatch, zero RMW).
static RESET_REQ_GEN: AtomicU64 = AtomicU64::new(0);
static RESET_DONE_GEN: AtomicU64 = AtomicU64::new(0);

/// Why neither DLSS nor FSR answers in this run, where neither can.
static NOT_USED: OnceLock<String> = OnceLock::new();

/// Both sides of the title's render size are multiples of this: it makes
/// targets of a half, a quarter and a sixteenth of the size rounding down
/// and counts the 16-pixel tiles they hold rounding up.
const GRID: i32 = 16;

/// The most tiles of [`GRID`] pixels a side of the render size has. The
/// title's tiled lighting lists a tile as `y << 8 | x`, with nothing of `x`
/// masked (`shaders/replace/b8f3f7979d6bbc50.compute.hlsl`, its stores at
/// 0x1060): tile 256 of a row is listed as tile 0 of another, so past pixel
/// 4096 no tile is lit.
const MAX_TILES: i32 = 256;

/// Whether `upscaler` can answer in this run.
fn ready(upscaler: u32) -> bool {
    match upscaler {
        DLSS => NGX.get().is_some(),
        DLSS_RR => NGX.get().is_some_and(|n| n.rr),
        FSR => crate::fsr::ready(crate::ffx::Library::Amd),
        DITTO => crate::fsr::ready(crate::ffx::Library::Ditto),
        XESS => crate::xess::ready(),
        _ => true,
    }
}

fn name(upscaler: u32) -> &'static str {
    match upscaler {
        DLSS => "DLSS",
        DLSS_RR => "DLSS Ray Reconstruction",
        FSR => "FSR",
        DITTO => "DittoSR",
        XESS => "XeSS",
        _ => "the title's own",
    }
}

/// The upscaler of what is asked or taken.
fn upscaler_of(taken: u64) -> u32 {
    (taken >> UPSCALER_SHIFT) as u32
}

fn resolve_upscaler(asked: u32, ready: impl Fn(u32) -> bool) -> u32 {
    match asked {
        OWN => OWN,
        DEFAULT => [DLSS, FSR, XESS, DITTO].into_iter().find(|&u| ready(u)).unwrap_or(OWN),
        DLSS_RR if !ready(DLSS_RR) => [DLSS, FSR, XESS, DITTO].into_iter().find(|&u| ready(u)).unwrap_or(OWN),
        u if ready(u) => u,
        _ => [DLSS, FSR, XESS, DITTO].into_iter().find(|&u| ready(u)).unwrap_or(OWN),
    }
}

fn asked_upscaler() -> u32 {
    let asked = ASKED_UPSCALER.load(Relaxed);
    let resolved = resolve_upscaler(asked, ready);
    if !matches!(asked, DEFAULT | OWN) && resolved != asked && resolved != OWN {
        static SAID_FALLBACK: AtomicU32 = AtomicU32::new(u32::MAX);
        let key = (asked << 8) | resolved;
        if SAID_FALLBACK.swap(key, Relaxed) != key {
            tracing::warn!(
                requested = name(asked),
                fallback = name(resolved),
                "upscaler: requested backend is not ready; falling back to keep upscaling and frame generation inputs active"
            );
        }
    }
    resolved
}

/// The upscaler this run uses for what is asked now, after falling back from one that cannot answer.
pub fn effective_upscaler() -> u32 {
    asked_upscaler()
}

fn asked_scale_bits(upscaler: u32) -> u32 {
    if upscaler == DLSS_RR {
        let rr = ASKED_RR_SCALE.load(Relaxed);
        if rr != 0 {
            return rr;
        }
    }
    ASKED_SCALE.load(Relaxed)
}

fn asked_for() -> u64 {
    let u = asked_upscaler();
    u64::from(asked_scale_bits(u)) | u64::from(u) << UPSCALER_SHIFT
}

/// Asks for an upscaler: [`OWN`], [`DLSS`] or [`FSR`]; `None` (or any other
/// number) for the default. From any thread, taken at the title's frame
/// reset (module comment).
pub fn ask_upscaler(which: Option<u32>) {
    let which = which.filter(|w| matches!(*w, OWN | DLSS | FSR | DITTO | XESS | DLSS_RR)).unwrap_or(DEFAULT);
    if crate::rrraw::state::boot_mode() && which != DLSS_RR {
        tracing::warn!("changing the upscaler while Beer RR raw is armed requires a restart");
        return;
    }
    ASKED_UPSCALER.store(which, Relaxed);
    crate::sampler::render_scale_changed();
}

/// Independent render scale when DLSS Ray Reconstruction is active (`None` follows `upscaler_mode`).
pub fn ask_rr_scale(scale: Option<f64>) {
    let bits = scale.map_or(0, |s| (s as f32).to_bits());
    if ASKED_RR_SCALE.swap(bits, Relaxed) != bits {
        crate::sampler::render_scale_changed();
    }
}

/// DLSS Ray Reconstruction preset (`None` = launch env / default F, `Some(0)` = auto, `4` = D, `5` = E, `6` = F).
pub fn ask_rr_preset(preset: Option<u32>) {
    let told = TAKEN.load(Relaxed) != NOT_TAKEN;
    stage_preset(&ASKED_RR_PRESET, &TAKEN_RR_PRESET, preset.unwrap_or(RR_PRESET_LAUNCH), told);
}

fn dispatch_rr_preset(told: bool) -> u32 {
    let asked = ASKED_RR_PRESET.load(Relaxed);
    if !told {
        return asked;
    }
    let taken = TAKEN_RR_PRESET.load(Relaxed);
    if asked == taken || title_reset_pending() {
        return taken;
    }
    TAKEN_RR_PRESET.store(asked, Relaxed);
    asked
}

fn title_reset_pending() -> bool {
    let taken = TAKEN.load(Relaxed);
    taken != NOT_TAKEN && (taken != asked_for() || BOOT_RESET_PENDING.load(Relaxed))
}

fn stage_preset(asked: &AtomicU32, taken: &AtomicU32, preset: u32, defer: bool) {
    asked.store(preset, Relaxed);
    if !defer {
        taken.store(preset, Relaxed);
    }
}

fn take_preset(asked: &AtomicU32, taken: &AtomicU32) -> bool {
    let preset = asked.load(Relaxed);
    taken.swap(preset, Ordering::Release) != preset
}

fn live_preset(asked: &AtomicU32, taken: &AtomicU32, told: bool) -> u32 {
    if told { taken.load(Relaxed) } else { asked.load(Relaxed) }
}

/// `upscaler` ([`DLSS`] or [`FSR`]) cannot answer in this run: why, for
/// [`status`].
pub fn missing(upscaler: u32, why: &str) {
    if let Some(slot) = upscaler.checked_sub(1).and_then(|i| MISSING.get(i as usize)) {
        let _ = slot.set(why.to_owned());
    }
}

/// Asks for a render size of `scale` of the output size (to the title's
/// grid: [`render_size`]); from any thread, taken at the title's frame
/// reset.
pub fn ask_scale(scale: f64) {
    let bits = (scale as f32).to_bits();
    if ASKED_SCALE.swap(bits, Relaxed) != bits {
        crate::sampler::render_scale_changed();
    }
}

/// The effective render scale, including the lighting cap (`crate::sampler` auto mip bias).
pub(crate) fn render_scale() -> f32 {
    f32::from_bits(match EFFECTIVE_SCALE.load(Relaxed) {
        SCALE_NOT_TAKEN => asked_scale_bits(asked_upscaler()),
        bits => bits,
    })
}

/// Side-effect-free render dimensions corresponding to `(output_w, output_h)` at the current scale.
pub(crate) fn current_render_dims(output_w: u32, output_h: u32) -> (u32, u32) {
    if output_w == 0 || output_h == 0 {
        return (0, 0);
    }
    if !on() {
        return (output_w, output_h);
    }
    let scale = f64::from(current_render_scale());
    if !scale.is_finite() || scale <= 0.0 || scale >= 1.0 {
        return (output_w, output_h);
    }
    let (rw, rh) = scaled_size(output_w as i32, output_h as i32, scale);
    (rw.max(1) as u32, rh.max(1) as u32)
}

/// Public readback of the effective render scale (for hot-swap ACK & telemetry).
///
/// Returns the lighting-capped effective scale when active, otherwise the scale actually
/// taken at the title's last frame reset (`TAKEN`), falling back to the asked scale
/// before the title's first take.
pub fn current_render_scale() -> f32 {
    let eff = EFFECTIVE_SCALE.load(Relaxed);
    if eff != SCALE_NOT_TAKEN {
        return f32::from_bits(eff);
    }
    let taken = TAKEN.load(Ordering::Acquire);
    if taken != NOT_TAKEN {
        return f32::from_bits(taken as u32);
    }
    f32::from_bits(asked_scale_bits(asked_upscaler()))
}

#[cfg(test)]
pub(crate) fn asked_scale_for_upscaler(upscaler: u32) -> f32 {
    f32::from_bits(asked_scale_bits(upscaler))
}

#[cfg(test)]
pub(crate) fn set_taken_for_test(upscaler: Option<u32>, scale: Option<f32>) {
    match (upscaler, scale) {
        (Some(u), Some(s)) => {
            TAKEN.store(u64::from(s.to_bits()) | (u64::from(u) << UPSCALER_SHIFT), Ordering::Release);
        }
        _ => {
            TAKEN.store(NOT_TAKEN, Ordering::Release);
        }
    }
}

/// Requests a forced temporal-history reset on the next successful upscaler evaluation
/// (DLSS / DLSS-RR / XeSS / FSR). Returns the requested reset generation.
pub fn request_reset() -> u64 {
    RESET_REQ_GEN.fetch_add(1, Ordering::AcqRel) + 1
}

/// Current requested reset generation (`0` when no hot-swap reset has been requested).
pub(crate) fn reset_req_gen() -> u64 {
    RESET_REQ_GEN.load(Ordering::Acquire)
}

/// Highest requested reset generation confirmed executed by a successful upscaler evaluation.
pub(crate) fn reset_done_gen() -> u64 {
    RESET_DONE_GEN.load(Ordering::Acquire)
}

/// Total upscaler evaluations executed with `Reset=1` so far.
pub fn reset_count() -> u64 {
    RESETS.load(Relaxed)
}

pub(crate) fn note_reset_done(req_gen: u64) {
    if req_gen != 0 {
        RESET_DONE_GEN.fetch_max(req_gen, Ordering::Release);
    }
}

pub(crate) fn note_fsr_reset(req_gen: u64) {
    RESETS.fetch_add(1, Relaxed);
    note_reset_done(req_gen);
}

pub(crate) fn evaluated_count() -> u64 {
    EVALUATED.load(Relaxed)
}

pub(crate) fn has_pending_reset() -> bool {
    let taken = TAKEN.load(Ordering::Acquire);
    taken != NOT_TAKEN && taken != asked_for()
}

/// Public readback of the active upscaler mode ([`OWN`], [`DLSS`], [`FSR`], [`DITTO`], [`XESS`], [`DLSS_RR`]).
pub fn upscaler_mode() -> u32 {
    upscaler()
}

/// Canonical snake_case upscaler mode name used by hot-swap ACK & diagnostics.
pub fn upscaler_mode_name(upscaler: u32) -> &'static str {
    match upscaler {
        OWN => "native",
        DLSS => "dlss_sr",
        FSR => "fsr",
        DITTO => "ditto",
        XESS => "xess",
        DLSS_RR => "dlss_rr",
        _ => "unknown",
    }
}

/// Effective DLSS Ray Reconstruction preset name (`"default"`, `"d"`, `"e"`, `"f"`),
/// accounting for live overrides, startup env, and driver version gating.
pub fn effective_rr_preset() -> &'static str {
    let raw = match ASKED_RR_PRESET.load(Relaxed) {
        RR_PRESET_LAUNCH => NGX.get().map(|n| n.rr_preset).unwrap_or_else(|| {
            std::env::var("LARP_DLSS_RR_PRESET")
                .or_else(|_| std::env::var("LARP_RR_PRESET"))
                .ok()
                .and_then(|v| parse_rr_preset(&v))
                .unwrap_or(0)
        }),
        asked => asked,
    };
    let drv = crate::host::host_if_initialized().and_then(|h| h.nvidia_driver_version());
    let (effective, _) = rr_render_preset_for_driver(raw, drv);
    match effective {
        RR_PRESET_D => "d",
        RR_PRESET_E => "e",
        RR_PRESET_F => "f",
        _ => "default",
    }
}

/// Whether DLSS Ray Reconstruction is requested for this run or actively watching the G-buffer.
pub(crate) fn rr_requested() -> bool {
    ASKED_UPSCALER.load(Relaxed) == DLSS_RR || crate::gbuffer::watching()
}

/// Whether this host can run DLSS Ray Reconstruction either now or after a live SR->RR toggle.
/// Used by `poolheap` so full-res RGBA8 RT targets stay unpooled (`pooled == false`) even when
/// booted in SR and switched to RR mid-session without restart.
pub(crate) fn rr_capable() -> bool {
    rr_requested() || NGX.get().is_some_and(|ngx| ngx.rr)
}

/// Whether DLSS Ray Reconstruction is actively denoising this run (G-buffer watched and not broken).
pub fn rr_active() -> bool {
    crate::gbuffer::watching() && !RR_BROKEN.load(Relaxed)
}

/// Whether a Ray Reconstruction call has failed at any point in this boot, which a later frame reset does not forget.
pub(crate) fn rr_broken() -> bool {
    RR_EVER_BROKEN.load(Relaxed)
}

/// Whether Ray Reconstruction is denoising the frames right now: [`rr_active`], and not held in a
/// sustained Super Resolution fallback, so the title's own reflection denoisers can stand in.
pub fn rr_denoising() -> bool {
    rr_active() && RR_DENOISING.load(Relaxed)
}

const RR_STOCK_AFTER_FALLBACKS: u32 = 4;
const RR_RAW_AFTER_RECONSTRUCTIONS: u32 = 16;

static RR_DENOISING: AtomicBool = AtomicBool::new(true);
static RR_FALLBACK_TOTAL: AtomicU32 = AtomicU32::new(0);
static RR_DENOISE_RUNS: Mutex<RrDenoiseRuns> = Mutex::new(RrDenoiseRuns::new());

/// Cumulative count of Ray Reconstruction evaluations that fell back to Super Resolution.
pub(crate) fn rr_fallback_total() -> u32 {
    RR_FALLBACK_TOTAL.load(Relaxed)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RrDenoiseRuns {
    denoising: bool,
    fallbacks: u32,
    reconstructions: u32,
}

impl RrDenoiseRuns {
    const fn new() -> Self {
        Self { denoising: true, fallbacks: 0, reconstructions: 0 }
    }

    fn evaluated(&mut self, reconstructed: bool) -> bool {
        if reconstructed {
            self.fallbacks = 0;
            self.reconstructions = self.reconstructions.saturating_add(1);
            if !self.denoising && self.reconstructions >= RR_RAW_AFTER_RECONSTRUCTIONS {
                self.denoising = true;
            }
        } else {
            self.reconstructions = 0;
            self.fallbacks = self.fallbacks.saturating_add(1);
            if self.denoising && self.fallbacks > RR_STOCK_AFTER_FALLBACKS {
                self.denoising = false;
            }
        }
        self.denoising
    }
}

fn note_rr_evaluated(reconstructed: bool) {
    if !reconstructed {
        RR_FALLBACK_TOTAL.fetch_add(1, Relaxed);
    }
    let mut runs = RR_DENOISE_RUNS.lock().unwrap_or_else(|e| e.into_inner());
    let was = runs.denoising;
    let now = runs.evaluated(reconstructed);
    RR_DENOISING.store(now, Relaxed);
    if was != now {
        if now {
            tracing::info!(frames = runs.reconstructions, "DLSS Ray Reconstruction: denoising again; title reflection denoisers bypassed");
        } else {
            tracing::info!(frames = runs.fallbacks, "DLSS Ray Reconstruction: sustained Super Resolution fallback; title reflection denoisers restored");
        }
    }
}

fn reset_rr_denoising() {
    *RR_DENOISE_RUNS.lock().unwrap_or_else(|e| e.into_inner()) = RrDenoiseRuns::new();
    RR_DENOISING.store(true, Relaxed);
}

/// Whether an external upscaler (DLSS, DLSS-RR, FSR, DittoSR, XeSS) is active instead of the title's own.
pub fn external_active() -> bool {
    wanted() && NOT_USED.get().is_none() && upscaler_of(asked_for()) != OWN
}

/// The title's frame reset is hooked ([`resetting`] is called from it) and
/// its request is the byte at `request`.
pub fn reset_hooked(request: usize) {
    RESET_REQUEST.store(request, Relaxed);
}

/// The begin of the render thread's frames is hooked
/// ([`render_frame_begins`] is called from it).
pub fn render_thread_hooked() {
    RENDER_THREAD.store(true, Relaxed);
}

/// Neither DLSS nor FSR can answer in this run: why, for [`status`].
pub fn not_used(why: &str) {
    let _ = NOT_USED.set(why.to_owned());
}

/// What is asked for is taken while the title runs.
pub fn live() -> bool {
    NOT_USED.get().is_none() && RESET_REQUEST.load(Relaxed) != 0 && RENDER_THREAD.load(Relaxed)
}

/// For the settings menu: how the upscaler stands against what was asked
/// for: which answers (and FSR's version), why one asked is not there, or
/// when what is asked is taken; empty with nothing to say.
pub fn status() -> String {
    if let Some(why) = NOT_USED.get() {
        return larp_core::i18n::format("status.not_there", &[why]);
    }
    let mut said = Vec::new();
    let asked = ASKED_UPSCALER.load(Relaxed);
    if matches!(asked, DLSS | FSR | DITTO | XESS | DLSS_RR) && !ready(asked) {
        let why = MISSING[asked as usize - 1]
            .get()
            .map(String::as_str)
            .unwrap_or_else(|| larp_core::i18n::text("status.not_readied"));
        said.push(larp_core::i18n::format("status.upscaler_missing", &[&name(asked), &why]));
    }
    match TAKEN.load(Relaxed) {
        taken if taken != NOT_TAKEN && taken != asked_for() => {
            let key = if live() { "status.waits_frame_reset" } else { "status.taken_next_start" };
            said.push(larp_core::i18n::text(key).to_owned());
        }
        taken => match upscaler_of(if taken == NOT_TAKEN { asked_for() } else { taken }) {
            DLSS => said.push(larp_core::i18n::text("status.dlss_answers").to_owned()),
            DLSS_RR => {
                if let Some(why) = *RR_FELL_BACK.lock().unwrap_or_else(|e| e.into_inner()) {
                    said.push(format!("DLSS Ray Reconstruction fell back to DLSS ({why})."));
                } else {
                    said.push("DLSS Ray Reconstruction answers.".to_owned());
                }
            }
            DITTO => said.push(match crate::fsr::version(crate::ffx::Library::Ditto) {
                Some(v) => larp_core::i18n::format("status.ditto_version_answers", &[&v]),
                None => larp_core::i18n::text("status.ditto_answers").to_owned(),
            }),
            FSR => said.push(match crate::fsr::version(crate::ffx::Library::Amd) {
                Some(v) => larp_core::i18n::format("status.fsr_version_answers", &[&v]),
                None => larp_core::i18n::text("status.fsr_answers").to_owned(),
            }),
            XESS => said.push(crate::xess::version().map_or("XeSS answers.".to_owned(), |v| format!("XeSS {v} answers."))),
            _ => {}
        },
    }
    said.join(" ")
}

/// What the title is answered with: at its first question what is asked,
/// from then on what its last frame reset took ([`resetting`]).
fn taken() -> u64 {
    let asked = asked_for();
    match TAKEN.compare_exchange(NOT_TAKEN, asked, Relaxed, Relaxed) {
        Ok(_) => asked,
        Err(taken) => taken,
    }
}

/// The title's render thread begins a frame: while what is asked is not
/// what the title was answered with, its request for the frame reset is
/// raised, here and on this thread so that the frame's end finds it at its
/// first test (module comment), and at every frame until the reset has
/// taken it.
pub fn render_frame_begins(token: u64) {
    if token == 0 {
        crate::rrraw::guides::surfaces::render_frame_begins();
    }
    let request = RESET_REQUEST.load(Relaxed);
    let taken = TAKEN.load(Relaxed);
    let boot_pending = BOOT_RESET_PENDING.load(Relaxed);
    if request != 0 && ((taken != NOT_TAKEN && taken != asked_for()) || boot_pending) {
        // SAFETY: the title's global in its mapped image, a byte its own
        // code sets to 1 (`frame_reset_request`) and reads on its update
        // and render threads.
        unsafe { (request as *mut u8).write_volatile(1) };
    }
}

/// The upscaler that answers as the title was last told, or as asked
/// before it was told anything (for the settings menu): [`OWN`], [`DLSS`]
/// or [`FSR`].
pub(crate) fn upscaler() -> u32 {
    upscaler_of(match TAKEN.load(Relaxed) {
        NOT_TAKEN => asked_for(),
        taken => taken,
    })
}

/// DLSS or FSR answers as the title was last told, or as asked before it
/// was told anything (for the settings menu).
pub(crate) fn on() -> bool {
    upscaler() != OWN
}

fn teardown_rr_globals() {
    crate::gbuffer::watch(false);
    crate::gbuffer::clear();
    crate::rrhit::clear();
    crate::rrhit::clear_camera();
    clear_rr_camera();
    crate::rrdecode::clear();
    crate::rrraw::clear();
    *RR_FELL_BACK.lock().unwrap_or_else(|e| e.into_inner()) = None;
    reset_rr_denoising();
}

/// The title's frame reset is about to set its output and render size, the
/// first thing it makes again: what is asked is taken from here on.
pub fn resetting() {
    crate::slotfree::frame_reset();
    crate::gbuffer::clear();
    crate::rrhit::invalidate();
    crate::rrhit::clear_camera();
    clear_rr_camera();
    BOOT_RESET_PENDING.store(false, Relaxed);
    let asked = asked_for();
    let next_upscaler = upscaler_of(asked);
    if crate::rrraw::state::boot_mode() && next_upscaler != DLSS_RR {
        crate::host::fail(format_args!("Beer RR raw lost its DLSS RR backend at frame reset"));
    }
    if next_upscaler == DLSS_RR {
        crate::rrraw::state::reset_boot_generation();
        RR_BROKEN.store(false, Relaxed);
        reset_rr_denoising();
        crate::gbuffer::watch(true);
        crate::rrdecode::prepare();
        set_live_contexts_rr(true);
    } else {
        set_live_contexts_rr(false);
        teardown_rr_globals();
    }
    let sr_changed = take_preset(&ASKED_SR_PRESET, &TAKEN_SR_PRESET);
    let rr_changed = take_preset(&ASKED_RR_PRESET, &TAKEN_RR_PRESET);
    let prev_taken = TAKEN.load(Relaxed);
    if (prev_taken != asked || sr_changed || rr_changed) && crate::hot_swap::enabled() {
        RESET_REQ_GEN.fetch_add(1, Ordering::AcqRel);
    }
    let was = TAKEN.swap(asked, Ordering::Release);
    if was != asked {
        crate::sampler::render_scale_changed();
        tracing::info!(
            upscaler = name(next_upscaler),
            scale = f32::from_bits(asked as u32),
            "upscaler: the settings' choice taken at the title's frame reset"
        );
    }
}

/// DLSS or FSR answers in place of the title's own upscaler (for the
/// detour of its pick): the layer answers the title's FidelityFX path.
/// Does not prematurely latch [`TAKEN`] during early pre-world mode queries.
pub fn answers() -> bool {
    wanted() && NOT_USED.get().is_none() && upscaler() != OWN
}

/// The render size on the path DLSS or FSR answers for an output of `width` x
/// `height`: the scale taken of it ([`scaled_size`]).
pub fn render_size(width: i32, height: i32) -> (i32, i32) {
    let asked = f64::from(f32::from_bits(taken() as u32));
    let scale = lit_scale(width, height, asked);
    let size = scaled_size(width, height, scale);
    let next_effective = if scale < asked { (scale as f32).to_bits() } else { SCALE_NOT_TAKEN };
    if EFFECTIVE_SCALE.swap(next_effective, Relaxed) != next_effective {
        crate::sampler::render_scale_changed();
    }
    if scale < asked {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::info!(
                asked,
                scale,
                output = format_args!("{width}x{height}"),
                render = format_args!("{}x{}", size.0, size.1),
                "upscaler: the render size is held to 4096 pixels a side, the most the title's tiled lighting reaches \
                 (said once)"
            );
        }
    }
    size
}

/// `scale`, or the largest one that keeps both sides of the render size
/// within [`MAX_TILES`]: one scale for the two, so the picture keeps its
/// shape.
fn lit_scale(width: i32, height: i32, scale: f64) -> f64 {
    let longest = f64::from(width.max(height).max(1));
    scale.min(f64::from(MAX_TILES * GRID) / longest)
}

/// Each side `scale` of the output's, to the nearest line of the title's
/// grid ([`GRID`]) that is not past the output's. Native 1.0x DLAA preserves
/// exact output dimensions (e.g. `1920x1080` instead of truncating to `1920x1072`, Vodka `b419376`).
fn scaled_size(width: i32, height: i32, scale: f64) -> (i32, i32) {
    let unit = if scale == 1.0 { 1 } else { GRID };
    let side = |output: i32| {
        let lines = (f64::from(output) * scale / f64::from(unit) + 0.5).floor() as i32;
        lines.min(output / unit).max(1) * unit
    };
    (side(width), side(height))
}

// FidelityFX API constants (`ffx_api.h`, `ffx_upscale.h`).
const FFX_OK: u32 = 0;
const FFX_ERROR: u32 = 1;
const FFX_UNKNOWN_DESCTYPE: u32 = 2;
const FFX_PARAMETER: u32 = 6;
const CREATE_UPSCALE: u64 = 0x0001_0000;
const DISPATCH_UPSCALE: u64 = 0x0001_0001;
const QUERY_PHASE_COUNT: u64 = 0x0001_0004;
const QUERY_JITTER_OFFSET: u64 = 0x0001_0005;
const QUERY_GPU_MEMORY: u64 = 0x0001_0008;
/// `FFX_UPSCALE_ENABLE_*` create flags.
const FFX_HDR: u32 = 1 << 0;
const FFX_DISPLAY_RESOLUTION_MV: u32 = 1 << 1;
const FFX_MV_JITTERED: u32 = 1 << 2;
const FFX_DEPTH_INVERTED: u32 = 1 << 3;
const FFX_AUTO_EXPOSURE: u32 = 1 << 5;

// NGX constants (`nvsdk_ngx_defs.h`).
pub(crate) const NGX_VERSION_API: u32 = 0x15;
const NGX_ENGINE_CUSTOM: i32 = 0;
const NGX_FEATURE_SUPER_SAMPLING: i32 = 1;
const NGX_FEATURE_RAY_RECONSTRUCTION: i32 = 13;
const DLSS_IS_HDR: i32 = 1 << 0;
const DLSS_MV_LOW_RES: i32 = 1 << 1;
const DLSS_MV_JITTERED: i32 = 1 << 2;
const DLSS_DEPTH_INVERTED: i32 = 1 << 3;
const DLSS_AUTO_EXPOSURE: i32 = 1 << 6;
/// `NVSDK_NGX_DLSS_Hint_Render_Preset_Default`: split defaults (K for DLAA..Balanced, M for Performance, L for UltraPerformance).
#[doc(hidden)]
pub const PRESET_DEFAULT: u32 = 0;
/// `NVSDK_NGX_DLSS_Hint_Render_Preset_F`: the only preset that reads `DLSS.Input.Bias.Current.Color.Mask`.
#[doc(hidden)]
pub const PRESET_F: u32 = 6;
/// `NVSDK_NGX_DLSS_Hint_Render_Preset_K`: default for DLAA, UltraQuality, Quality, and Balanced.
#[doc(hidden)]
pub const PRESET_K: u32 = 11;
/// `NVSDK_NGX_DLSS_Hint_Render_Preset_L`: default for UltraPerformance.
#[doc(hidden)]
pub const PRESET_L: u32 = 12;
/// `NVSDK_NGX_DLSS_Hint_Render_Preset_M`: default for Performance.
#[doc(hidden)]
pub const PRESET_M: u32 = 13;

/// `NVSDK_NGX_SUCCEED`.
pub(crate) fn succeeded(result: u32) -> bool {
    result & 0xFFF0_0000 != 0xBAD0_0000
}

/// What NGX's header says of a failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ResultName {
    /// The header's name for it, without the `NVSDK_NGX_Result_` or
    /// `NVSDK_NGX_Result_FAIL_` before it.
    pub name: &'static str,
    /// The header's comment on it, in short.
    pub meaning: &'static str,
}

/// The name and meaning NGX's header gives a failure (`NVSDK_NGX_Result`).
/// None: a success, or a failure the header has no name for.
///
/// From `include/nvsdk_ngx_defs.h` of NVIDIA/DLSS (commit 9981c63), lines
/// 96 to 178; each arm names the line of its value.
pub(crate) fn result_name(result: u32) -> Option<ResultName> {
    let (name, meaning) = match result {
        // Line 102.
        0xBAD0_0000 => ("Fail", "a failure of no named kind"),
        // Line 106.
        0xBAD0_0001 => (
            "FeatureNotSupported",
            "not supported by this system, card or graphics API",
        ),
        // Line 113.
        0xBAD0_0002 => (
            "PlatformError",
            "an error in the graphics API, the operating system or a library NGX uses, such as NvAPI",
        ),
        // Line 118.
        0xBAD0_0003 => (
            "FeatureAlreadyExists",
            "a feature with the same parameters exists already",
        ),
        // Line 121.
        0xBAD0_0004 => ("FeatureNotFound", "no feature of this handle was found"),
        // Line 125.
        0xBAD0_0005 => (
            "InvalidParameter",
            "a parameter had the wrong value or type, or a required one was missing",
        ),
        // Line 130.
        0xBAD0_0006 => (
            "ScratchBufferTooSmall",
            "a scratch buffer was needed, and none or too small a one was given",
        ),
        // Line 134.
        0xBAD0_0007 => ("NotInitialized", "NGX was not initialised"),
        // Line 138.
        0xBAD0_0008 => (
            "UnsupportedInputFormat",
            "an input buffer has a format that is not supported",
        ),
        // Line 143.
        0xBAD0_0009 => (
            "RWFlagMissing",
            "an output buffer does not allow unordered access",
        ),
        // Line 146.
        0xBAD0_000A => ("MissingInput", "a required input was not given"),
        // Line 150.
        0xBAD0_000B => (
            "UnableToInitializeFeature",
            "the feature could not be initialised, likely because its library was not found",
        ),
        // Line 154.
        0xBAD0_000C => ("OutOfDate", "a newer driver or feature library is needed"),
        // Line 158.
        0xBAD0_000D => ("OutOfGPUMemory", "not enough GPU memory"),
        // Line 161.
        0xBAD0_000E => (
            "UnsupportedFormat",
            "a buffer has a format that is not supported",
        ),
        // Line 165.
        0xBAD0_000F => (
            "UnableToWriteToAppDataPath",
            "NGX has no permission to write to its data folder",
        ),
        // Line 169.
        0xBAD0_0010 => (
            "UnsupportedParameter",
            "a parameter or its value is not supported by this version",
        ),
        // Line 173.
        0xBAD0_0011 => (
            "Denied",
            "NVIDIA has restricted the feature for this application",
        ),
        // Line 177.
        0xBAD0_0012 => (
            "NotImplemented",
            "not implemented in this version of NGX, the driver or the feature library",
        ),
        _ => return None,
    };
    Some(ResultName { name, meaning })
}

/// A result code as a message shows it: the number, and where the header
/// names it ([`result_name`]) the name and meaning, as in
/// `0xbad00005 (InvalidParameter: a parameter had the wrong value ...)`.
pub(crate) fn result_text(result: u32) -> String {
    match result_name(result) {
        Some(ResultName { name, meaning }) => format!("{result:#x} ({name}: {meaning})"),
        None => format!("{result:#x}"),
    }
}

/// A feature's `FeatureInitResult` capability parameter as a message shows
/// it: a result code ([`result_text`]) NGX gives as a signed integer, or
/// that NGX gave none.
pub(crate) fn init_result_text(init_result: Option<i32>) -> String {
    init_result.map_or("not given".to_owned(), |result| result_text(result as u32))
}

#[cfg(test)]
mod result_tests {
    use super::{init_result_text, result_name, result_text, succeeded};

    /// Every failure of the header's `NVSDK_NGX_Result`, in its order.
    const NAMES: [(u32, &str); 19] = [
        (0xBAD0_0000, "Fail"),
        (0xBAD0_0001, "FeatureNotSupported"),
        (0xBAD0_0002, "PlatformError"),
        (0xBAD0_0003, "FeatureAlreadyExists"),
        (0xBAD0_0004, "FeatureNotFound"),
        (0xBAD0_0005, "InvalidParameter"),
        (0xBAD0_0006, "ScratchBufferTooSmall"),
        (0xBAD0_0007, "NotInitialized"),
        (0xBAD0_0008, "UnsupportedInputFormat"),
        (0xBAD0_0009, "RWFlagMissing"),
        (0xBAD0_000A, "MissingInput"),
        (0xBAD0_000B, "UnableToInitializeFeature"),
        (0xBAD0_000C, "OutOfDate"),
        (0xBAD0_000D, "OutOfGPUMemory"),
        (0xBAD0_000E, "UnsupportedFormat"),
        (0xBAD0_000F, "UnableToWriteToAppDataPath"),
        (0xBAD0_0010, "UnsupportedParameter"),
        (0xBAD0_0011, "Denied"),
        (0xBAD0_0012, "NotImplemented"),
    ];

    #[test]
    fn every_failure_of_the_header_has_its_name() {
        for (at, (result, name)) in NAMES.into_iter().enumerate() {
            assert_eq!(result, 0xBAD0_0000 + at as u32, "{name}");
            assert!(!succeeded(result), "{name}");
            assert_eq!(
                result_name(result).map(|named| named.name),
                Some(name),
                "{result:#x}"
            );
        }
    }

    #[test]
    fn every_name_has_a_meaning_of_its_own() {
        let meanings: std::collections::BTreeSet<&str> = NAMES
            .iter()
            .filter_map(|&(result, _)| result_name(result))
            .map(|named| named.meaning)
            .collect();
        assert_eq!(meanings.len(), NAMES.len(), "{meanings:?}");
        assert!(meanings.iter().all(|meaning| !meaning.is_empty()));
    }

    #[test]
    fn a_result_the_header_names_is_shown_with_its_name_and_meaning() {
        assert_eq!(
            result_text(0xBAD0_0005),
            "0xbad00005 (InvalidParameter: a parameter had the wrong value or type, or a required one was missing)"
        );
        assert_eq!(
            result_text(0xBAD0_0000),
            "0xbad00000 (Fail: a failure of no named kind)"
        );
        assert!(result_text(0xBAD0_0012).starts_with("0xbad00012 (NotImplemented: "));
    }

    #[test]
    fn a_result_the_header_does_not_name_is_shown_as_its_number() {
        // One past the header's last, a success and a number of another library's.
        for (result, shown) in [
            (0xBAD0_0013, "0xbad00013"),
            (1, "0x1"),
            (0x8007_000E, "0x8007000e"),
        ] {
            assert_eq!(result_name(result), None, "{shown}");
            assert_eq!(result_text(result), shown);
        }
    }

    #[test]
    fn a_feature_init_result_is_shown_as_the_result_code_it_is() {
        // 0xBAD0000B as NGX gives it, in a signed integer.
        let shown = init_result_text(Some(0xBAD0_000B_u32 as i32));
        assert!(
            shown.starts_with("0xbad0000b (UnableToInitializeFeature: "),
            "{shown}"
        );
        assert_eq!(init_result_text(Some(1)), "0x1");
        assert_eq!(init_result_text(None), "not given");
    }
}

// The core's exports (`nvsdk_ngx.h`; `__cdecl`, the Win64 convention).
type InitProjectId = unsafe extern "C" fn(
    project: *const u8,
    engine: i32,
    engine_version: *const u8,
    data_path: *const u16,
    device: *mut c_void,
    version: u32,
    info: *const CommonInfo,
) -> u32;
pub(crate) type GetParams = unsafe extern "C" fn(out: *mut *mut Params) -> u32;
pub(crate) type DestroyParams = unsafe extern "C" fn(params: *mut Params) -> u32;
pub(crate) type CreateFeature =
    unsafe extern "C" fn(list: *mut c_void, feature: i32, params: *mut Params, handle: *mut *mut c_void) -> u32;
pub(crate) type EvaluateFeature =
    unsafe extern "C" fn(list: *mut c_void, handle: *const c_void, params: *const Params, progress: *const c_void) -> u32;
pub(crate) type ReleaseFeature = unsafe extern "C" fn(handle: *mut c_void) -> u32;
type LogCallback = unsafe extern "C" fn(message: *const u8, level: u32, feature: i32);

/// `NVSDK_NGX_FeatureCommonInfo`.
#[repr(C)]
struct CommonInfo {
    paths: *const *const u16,
    path_count: u32,
    internal: *mut c_void,
    log: Option<LogCallback>,
    log_level: u32,
    other_sinks_off: bool,
}

/// `NVSDK_NGX_Parameter`: a C++ object, its virtual function table first.
#[repr(C)]
pub(crate) struct Params {
    vtable: *const usize,
}

/// Where each `Set` and `Get` overload of `NVSDK_NGX_Parameter` is in its
/// table. Declared: `Set` for u64, f32, f64, u32, i32, D3D11, D3D12,
/// pointer, the same eight `Get`, then `Reset`. MSVC places the overloads
/// of one name in reverse order of declaration; which layout the core has
/// is found at start ([`probe`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Layout {
    set_u32: usize,
    set_i32: usize,
    set_f32: usize,
    set_d3d12: usize,
    set_pointer: usize,
    get_u32: usize,
    get_i32: usize,
    get_f32: usize,
    name: &'static str,
}

const LAYOUTS: [Layout; 2] = [
    Layout {
        set_u32: 4,
        set_i32: 3,
        set_f32: 6,
        set_d3d12: 1,
        set_pointer: 0,
        get_u32: 12,
        get_i32: 11,
        get_f32: 14,
        name: "overloads in reverse order",
    },
    Layout {
        set_u32: 3,
        set_i32: 4,
        set_f32: 1,
        set_d3d12: 6,
        set_pointer: 7,
        get_u32: 11,
        get_i32: 12,
        get_f32: 9,
        name: "overloads in declared order",
    },
];

/// A parameter map of NGX's and the layout of its table.
#[derive(Clone, Copy)]
pub(crate) struct Map {
    pub(crate) params: *mut Params,
    pub(crate) layout: Layout,
}

impl Map {
    fn slot(&self, index: usize) -> usize {
        // SAFETY: a live map from the core; its table has 17 entries and
        // every index here is below that.
        unsafe { (*self.params).vtable.add(index).read() }
    }

    pub(crate) fn set_u32(&self, name: &std::ffi::CStr, value: u32) {
        // SAFETY: the table's entry for this overload ([`Layout`]).
        let f: unsafe extern "C" fn(*mut Params, *const u8, u32) =
            unsafe { std::mem::transmute(self.slot(self.layout.set_u32)) };
        // SAFETY: a live map and a terminated name.
        unsafe { f(self.params, name.as_ptr().cast(), value) };
    }

    pub(crate) fn set_i32(&self, name: &std::ffi::CStr, value: i32) {
        // SAFETY: as `set_u32`.
        let f: unsafe extern "C" fn(*mut Params, *const u8, i32) =
            unsafe { std::mem::transmute(self.slot(self.layout.set_i32)) };
        // SAFETY: as `set_u32`.
        unsafe { f(self.params, name.as_ptr().cast(), value) };
    }

    pub(crate) fn set_f32(&self, name: &std::ffi::CStr, value: f32) {
        // SAFETY: as `set_u32`.
        let f: unsafe extern "C" fn(*mut Params, *const u8, f32) =
            unsafe { std::mem::transmute(self.slot(self.layout.set_f32)) };
        // SAFETY: as `set_u32`.
        unsafe { f(self.params, name.as_ptr().cast(), value) };
    }

    pub(crate) fn set_resource(&self, name: &std::ffi::CStr, value: *mut c_void) {
        // SAFETY: as `set_u32`.
        let f: unsafe extern "C" fn(*mut Params, *const u8, *mut c_void) =
            unsafe { std::mem::transmute(self.slot(self.layout.set_d3d12)) };
        // SAFETY: as `set_u32`; NGX holds no reference to the resource.
        unsafe { f(self.params, name.as_ptr().cast(), value) };
    }

    /// A pointer the feature reads at its evaluation (a matrix): it must stay
    /// valid until then.
    pub(crate) fn set_pointer(&self, name: &std::ffi::CStr, value: *const c_void) {
        // SAFETY: as `set_u32`.
        let f: unsafe extern "C" fn(*mut Params, *const u8, *const c_void) =
            unsafe { std::mem::transmute(self.slot(self.layout.set_pointer)) };
        // SAFETY: as `set_u32`.
        unsafe { f(self.params, name.as_ptr().cast(), value) };
    }

    /// A `Get` overload into eight bytes (wider than any of the kinds read).
    fn get(&self, index: usize, name: &std::ffi::CStr) -> Option<u64> {
        let mut out = 0u64;
        // SAFETY: the table's entry; every overload takes a pointer to at
        // most eight bytes.
        let f: unsafe extern "C" fn(*const Params, *const u8, *mut u64) -> u32 =
            unsafe { std::mem::transmute(self.slot(index)) };
        // SAFETY: a live map, a terminated name and eight writable bytes.
        let result = unsafe { f(self.params, name.as_ptr().cast(), &mut out) };
        succeeded(result).then_some(out)
    }

    pub(crate) fn get_i32(&self, name: &std::ffi::CStr) -> Option<i32> {
        self.get(self.layout.get_i32, name).map(|v| v as u32 as i32)
    }

    pub(crate) fn get_u32(&self, name: &std::ffi::CStr) -> Option<u32> {
        self.get(self.layout.get_u32, name).map(|v| v as u32)
    }
}

/// The core's functions and what init gave.
pub(crate) struct Ngx {
    pub(crate) capability: GetParams,
    pub(crate) allocate: GetParams,
    pub(crate) destroy: DestroyParams,
    pub(crate) create: CreateFeature,
    pub(crate) evaluate: EvaluateFeature,
    pub(crate) release: ReleaseFeature,
    pub(crate) layout: Layout,
    preset: u32,
    negate_jitter: bool,
    rr: bool,
    rr_preset: u32,
}

// SAFETY: function pointers into the core, and plain values.
unsafe impl Send for Ngx {}
// SAFETY: as above; calls into NGX go under [`LOCK`].
unsafe impl Sync for Ngx {}

static NGX: OnceLock<Ngx> = OnceLock::new();

/// NGX, once [`prepare`] made it ready.
pub(crate) fn ngx() -> Option<&'static Ngx> {
    NGX.get()
}

/// NGX's calls are not thread-safe: every one goes under this.
static LOCK: Mutex<()> = Mutex::new(());

pub(crate) fn lock() -> std::sync::MutexGuard<'static, ()> {
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// A UTF-16 string, terminated.
fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(Some(0)).collect()
}

/// The folders the registry names for NGX's core, in the order NVIDIA's
/// own loader reads them (`nvsdk_ngx_loader.h`): the driver's keys (a
/// driver installed into the driver store), then the older location, which
/// is the one Wine and Proton set. The loader's first source, a query of
/// the adapter for the same path, is not made.
fn core_folders() -> Vec<String> {
    [
        (r"SYSTEM\CurrentControlSet\Services\nvlddmkm\Parameters\NGXCore", "NGXPath"),
        (r"SYSTEM\CurrentControlSet\Services\nvlddmkm\NGXCore", "NGXPath"),
        (r"SOFTWARE\NVIDIA Corporation\Global\NGXCore", "FullPath"),
    ]
    .into_iter()
    .filter_map(|(key, value)| registry_text(key, value))
    .collect()
}

/// A text value under `HKEY_LOCAL_MACHINE`.
fn registry_text(key: &str, value: &str) -> Option<String> {
    use windows_sys::Win32::System::Registry::{HKEY_LOCAL_MACHINE, RRF_RT_REG_SZ, RegGetValueW};
    let key = wide(key);
    let value = wide(value);
    let mut buffer = vec![0u16; 1024];
    let mut bytes = (buffer.len() * 2) as u32;
    // SAFETY: terminated strings and a buffer of `bytes` bytes.
    let status = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            key.as_ptr(),
            value.as_ptr(),
            RRF_RT_REG_SZ,
            std::ptr::null_mut(),
            buffer.as_mut_ptr().cast(),
            &mut bytes,
        )
    };
    if status != 0 {
        return None;
    }
    let len = buffer.iter().position(|&c| c == 0).unwrap_or(buffer.len());
    Some(String::from_utf16_lossy(&buffer[..len]))
}

/// Loads NGX's core: from the registry's folders, else by name.
fn load_core() -> Result<(usize, String), String> {
    use windows_sys::Win32::System::LibraryLoader::LoadLibraryW;
    let mut tried = Vec::new();
    let named = core_folders().into_iter().map(|folder| format!(r"{}\_nvngx.dll", folder.trim_end_matches('\\')));
    for path in named.chain(["_nvngx.dll".to_owned(), "nvngx.dll".to_owned()]) {
        let w = wide(&path);
        // SAFETY: a terminated path.
        let module = unsafe { LoadLibraryW(w.as_ptr()) };
        if !module.is_null() {
            return Ok((module as usize, path));
        }
        tried.push(path);
    }
    Err(format!("no NGX core ({})", tried.join(", ")))
}

pub(crate) fn export(module: usize, name: &std::ffi::CStr) -> Result<usize, String> {
    use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
    // SAFETY: a loaded module and a terminated name.
    match unsafe { GetProcAddress(module as _, name.as_ptr().cast()) } {
        Some(f) => Ok(f as usize),
        None => Err(format!("the NGX core has no {}", name.to_string_lossy())),
    }
}

/// The primary model folder (`LARP_DLSS_PATH`), or `dlss\` beside `larp.exe` if present,
/// falling back to `streamline\` beside `larp.exe` when DLLs are deduplicated.
pub(crate) fn model_folder() -> Option<String> {
    model_folders().into_iter().next()
}

/// Ordered NGX model search directories: `LARP_DLSS_PATH` / `<exe>\dlss` first (so user
/// overrides win), followed by `<exe>\streamline` (so releases can deduplicate `nvngx_dlss.dll`
/// and `nvngx_dlssg.dll` without duplicating 66 MB across folders).
pub(crate) fn model_folders() -> Vec<String> {
    let exe_dir = std::env::current_exe().ok().and_then(|e| e.parent().map(std::path::Path::to_path_buf));
    model_folders_from(folder_of(std::env::var("LARP_DLSS_PATH").ok()), exe_dir.as_deref())
}

fn model_folders_from(env_dir: Option<String>, exe_dir: Option<&std::path::Path>) -> Vec<String> {
    let mut dirs = Vec::new();
    let mut push_unique = |path: String| {
        if !dirs.iter().any(|existing: &String| existing.eq_ignore_ascii_case(&path)) {
            dirs.push(path);
        }
    };
    if let Some(dir) = env_dir {
        push_unique(dir);
    } else if let Some(base) = exe_dir {
        let dlss = base.join("dlss");
        if dlss.is_dir() {
            push_unique(dlss.display().to_string());
        }
    }
    if let Some(base) = exe_dir {
        let sl = base.join("streamline");
        if sl.is_dir() {
            push_unique(sl.display().to_string());
        }
    }
    dirs
}

/// The folder a variable of the value `value` names: none where it is not
/// set, empty or blank.
fn folder_of(value: Option<String>) -> Option<String> {
    value.filter(|folder| !folder.trim().is_empty())
}

#[cfg(test)]
#[test]
fn a_variable_that_is_unset_empty_or_blank_names_no_folder() {
    for value in [None, Some(""), Some("  "), Some("\t")] {
        assert_eq!(folder_of(value.map(str::to_owned)), None, "{value:?}");
    }
    let named = Some(r"C:\Larp\bin\dlss".to_owned());
    assert_eq!(folder_of(named.clone()), named);
}

/// NGX's own log lines (`LARP_DLSS_LOG=1`).
unsafe extern "C" fn ngx_log(message: *const u8, _level: u32, _feature: i32) {
    if message.is_null() {
        return;
    }
    // SAFETY: NGX passes a terminated string, valid for the call.
    let text = unsafe { std::ffi::CStr::from_ptr(message.cast()) };
    // This callback is registered only when LARP_DLSS_LOG=1. Keep it at INFO
    // so an opt-in NGX capture is available in ordinary release builds too;
    // the release logging cap intentionally filters DEBUG events.
    tracing::info!(
        "NGX: the library says: {}",
        text.to_string_lossy().trim_end()
    );
}

/// Which layout the core's parameter maps have: an integer and a float set
/// and read back on a map of its own. None if neither layout reads them.
fn probe(allocate: GetParams, destroy: DestroyParams) -> Option<Layout> {
    for layout in LAYOUTS {
        let mut params = std::ptr::null_mut();
        // SAFETY: the core's export; it writes the map's pointer.
        if !succeeded(unsafe { allocate(&mut params) }) || params.is_null() {
            return None;
        }
        let map = Map { params, layout };
        map.set_u32(c"larp.probe.u32", 0x1234_5678);
        map.set_f32(c"larp.probe.f32", 2.5);
        let whole = map.get_u32(c"larp.probe.u32") == Some(0x1234_5678)
            && map.get(layout.get_f32, c"larp.probe.f32").map(|v| v as u32) == Some(2.5f32.to_bits());
        // SAFETY: a map from `allocate`.
        unsafe { destroy(params) };
        if whole {
            return Some(layout);
        }
    }
    None
}

/// Parses `LARP_DLSS_PRESET` (`default`|`auto`|`0`|empty -> 0 split K/M/L default, letter `A..=O` or numeric).
#[doc(hidden)]
pub fn parse_sr_preset(raw: Option<&str>) -> u32 {
    let Some(v) = raw.map(str::trim).filter(|v| !v.is_empty()) else {
        return PRESET_DEFAULT;
    };
    if v.eq_ignore_ascii_case("default") || v.eq_ignore_ascii_case("auto") {
        return PRESET_DEFAULT;
    }
    match v.parse::<u32>() {
        Ok(n) => n,
        Err(_) => match v.to_ascii_uppercase().as_bytes() {
            [c @ b'A'..=b'O'] => u32::from(c - b'A') + 1,
            _ => PRESET_DEFAULT,
        },
    }
}

/// The preset asked (`LARP_DLSS_PRESET`: a letter or number), else `0` (K through Balanced, M for Performance, L for UltraPerformance).
fn preset() -> u32 {
    parse_sr_preset(std::env::var("LARP_DLSS_PRESET").ok().as_deref())
}

/// Maps `LARP_DLSS_PRESET` to the 6 NGX Super Resolution render preset hints.
/// When unset/default (`0`), uses Preset K (`11`) for DLAA/UltraQuality/Quality/Balanced
/// (avoiding Preset M over-sharpening/greasy skin at DLAA, #46), Preset M (`13`)
/// for Performance, and Preset L (`12`) for UltraPerformance.
#[doc(hidden)]
pub fn sr_preset_hints(preset: u32) -> [(&'static std::ffi::CStr, u32); 6] {
    let (hi, perf, ultra_perf) = if preset == PRESET_DEFAULT {
        (PRESET_K, PRESET_M, PRESET_L)
    } else {
        (preset, preset, preset)
    };
    [
        (c"DLSS.Hint.Render.Preset.DLAA", hi),
        (c"DLSS.Hint.Render.Preset.UltraQuality", hi),
        (c"DLSS.Hint.Render.Preset.Quality", hi),
        (c"DLSS.Hint.Render.Preset.Balanced", hi),
        (c"DLSS.Hint.Render.Preset.Performance", perf),
        (c"DLSS.Hint.Render.Preset.UltraPerformance", ultra_perf),
    ]
}

/// The SR preset NGX runs for `preset` at a `perf_quality` value, per [`sr_preset_hints`].
#[doc(hidden)]
pub fn effective_sr_preset(preset: u32, quality: i32) -> u32 {
    let hint = match quality {
        5 => 0,
        4 => 1,
        2 => 2,
        1 => 3,
        0 => 4,
        _ => 5,
    };
    sr_preset_hints(preset)[hint].1
}

/// Parses `LARP_DLSS_RR_PRESET` (`default`|`auto`|`0` -> 0, `d`|`4` -> 4, `e`|`5` -> 5, `f`|`6` -> 6).
#[doc(hidden)]
pub fn parse_rr_preset(name: &str) -> Option<u32> {
    Some(match name.trim().to_ascii_lowercase().as_str() {
        "" | "default" | "auto" | "0" => 0,
        "d" | "4" => 4,
        "e" | "5" => 5,
        "f" | "6" => 6,
        _ => return None,
    })
}

static ASKED_SR_PRESET: AtomicU32 = AtomicU32::new(u32::MAX);
static TAKEN_SR_PRESET: AtomicU32 = AtomicU32::new(u32::MAX);

pub fn stage_sr_preset(name: &str) {
    let told = TAKEN.load(Relaxed) != NOT_TAKEN;
    stage_preset(&ASKED_SR_PRESET, &TAKEN_SR_PRESET, parse_sr_preset(Some(name)), told);
}

pub fn set_sr_preset(name: &str) {
    stage_sr_preset(name);
    BOOT_RESET_PENDING.store(true, Relaxed);
}

fn current_preset(ngx: &Ngx, rr: bool) -> u32 {
    match (rr, dispatch_preset(rr)) {
        (true, RR_PRESET_LAUNCH) => ngx.rr_preset,
        (false, u32::MAX) => ngx.preset,
        (_, preset) => preset,
    }
}

pub(crate) fn dispatch_preset(rr: bool) -> u32 {
    let told = TAKEN.load(Relaxed) != NOT_TAKEN;
    if rr {
        dispatch_rr_preset(told)
    } else {
        live_preset(&ASKED_SR_PRESET, &TAKEN_SR_PRESET, told)
    }
}

/// `NVSDK_NGX_RayReconstruction_Hint_Render_Preset_Default` (`0`, NVIDIA RR2 Model F default).
#[doc(hidden)]
pub const RR_PRESET_DEFAULT: u32 = 0;
#[doc(hidden)]
pub const RR_PRESET_D: u32 = 4;
#[doc(hidden)]
pub const RR_PRESET_E: u32 = 5;
#[doc(hidden)]
pub const RR_PRESET_F: u32 = 6;
/// Minimum NVIDIA driver version (`580.00` = `58000`) required for RR2 `Preset_F` (`nvngx_dlssd.dll` 310.9.16).
#[doc(hidden)]
pub const RR_PRESET_F_MIN_DRIVER: u32 = 580_00;

fn rr_render_preset(preset: u32) -> u32 {
    if preset == 0 { RR_PRESET_DEFAULT } else { preset }
}

/// Driver-gates RR2 `Preset_F` (`6`): requires NVIDIA driver `>= 580.00` (`58000`).
/// `"default"` (`RR_PRESET_DEFAULT = 0`) maps explicitly to `RR_PRESET_F` (`6`) on drivers
/// `>= 580.00` so NGX does not silently select Preset E (#188, #267). On known `< 580.00`
/// drivers, both `"default"` and `"f"` gracefully downgrade to `RR_PRESET_E` (`5`). When
/// the driver version cannot be queried (`None` / `0`), `"default"` passes `0` safely.
#[doc(hidden)]
pub fn rr_render_preset_for_driver(preset: u32, driver_version: Option<u32>) -> (u32, bool) {
    let wanted = rr_render_preset(preset);
    match wanted {
        RR_PRESET_DEFAULT => match driver_version {
            Some(v) if v >= RR_PRESET_F_MIN_DRIVER => (RR_PRESET_F, false),
            Some(v) if v > 0 => (RR_PRESET_E, true),
            _ => (RR_PRESET_DEFAULT, false),
        },
        RR_PRESET_F if driver_version.is_some_and(|v| v > 0 && v < RR_PRESET_F_MIN_DRIVER) => {
            (RR_PRESET_E, true)
        }
        _ => (wanted, false),
    }
}

/// Maps `LARP_DLSS_RR_PRESET` (`0` = `NVSDK_NGX_RayReconstruction_Hint_Render_Preset_Default`,
/// or explicit `4`=D / `5`=E / `6`=F) to the 6 NGX Ray Reconstruction render preset hints.
#[doc(hidden)]
pub fn rr_preset_hints(preset: u32) -> [(&'static std::ffi::CStr, u32); 6] {
    let hint = rr_render_preset(preset);
    [
        (c"RayReconstruction.Hint.Render.Preset.DLAA", hint),
        (c"RayReconstruction.Hint.Render.Preset.UltraQuality", hint),
        (c"RayReconstruction.Hint.Render.Preset.Quality", hint),
        (c"RayReconstruction.Hint.Render.Preset.Balanced", hint),
        (c"RayReconstruction.Hint.Render.Preset.Performance", hint),
        (c"RayReconstruction.Hint.Render.Preset.UltraPerformance", hint),
    ]
}

fn preset_name(preset: u32) -> String {
    match preset {
        0 => "default".to_owned(),
        1..=15 => char::from(b'A' + (preset - 1) as u8).to_string(),
        n => n.to_string(),
    }
}

/// Makes NGX ready on the host device, before the title runs: loads the
/// core, initialises it with a project identifier, asks whether DLSS is
/// there and checks the parameter maps' layout. Ok: the line to print;
/// Err: why DLSS is not used.
pub fn prepare() -> Result<String, String> {
    let res = prepare_ngx();
    if res.is_ok() {
        // Now that NGX readiness is latched, refresh sampler mip-LOD bias for the effective
        // boot upscaler/scale (including DLAA 1.0x and independent RR scale).
        crate::sampler::render_scale_changed();
    }
    res
}

fn prepare_ngx() -> Result<String, String> {
    let _zone = larp_tracy::zone!("upscaler: prepare");
    let host = crate::host::host().ok_or("no host D3D12 device")?;
    let (module, core) = load_core()?;
    let init = export(module, c"NVSDK_NGX_D3D12_Init_ProjectID")?;
    let get_capability = export(module, c"NVSDK_NGX_D3D12_GetCapabilityParameters")?;
    let allocate = export(module, c"NVSDK_NGX_D3D12_AllocateParameters")?;
    let destroy = export(module, c"NVSDK_NGX_D3D12_DestroyParameters")?;
    let create = export(module, c"NVSDK_NGX_D3D12_CreateFeature")?;
    let evaluate = export(module, c"NVSDK_NGX_D3D12_EvaluateFeature")?;
    let release = export(module, c"NVSDK_NGX_D3D12_ReleaseFeature")?;
    // SAFETY: the core's exports, of these signatures (`nvsdk_ngx.h`).
    let (init, get_capability, allocate, destroy, create, evaluate, release): (
        InitProjectId,
        GetParams,
        GetParams,
        DestroyParams,
        CreateFeature,
        EvaluateFeature,
        ReleaseFeature,
    ) = unsafe {
        (
            std::mem::transmute::<usize, InitProjectId>(init),
            std::mem::transmute::<usize, GetParams>(get_capability),
            std::mem::transmute::<usize, GetParams>(allocate),
            std::mem::transmute::<usize, DestroyParams>(destroy),
            std::mem::transmute::<usize, CreateFeature>(create),
            std::mem::transmute::<usize, EvaluateFeature>(evaluate),
            std::mem::transmute::<usize, ReleaseFeature>(release),
        )
    };
    // The model's folders (`dlss\` first, then `streamline\` fallback), searched after the program's own.
    let models = model_folders();
    let model = (!models.is_empty()).then(|| models.join(", "));
    let latewarp = crate::framewarp::ngx_dir().map(|path| path.to_string_lossy().into_owned());
    let nr_dir = crate::nr::ngx_dir().map(|path| path.to_string_lossy().into_owned());
    // Kept for the run: NGX may look in these folders after init returns.
    let paths: &'static [*const u16] = Box::leak(
        models
            .iter()
            .chain(&latewarp)
            .chain(&nr_dir)
            .map(|p| Box::leak(wide(p).into_boxed_slice()).as_ptr())
            .collect(),
    );
    let log = std::env::var_os("LARP_DLSS_LOG").is_some_and(|v| v == "1");
    let info: &'static CommonInfo = Box::leak(Box::new(CommonInfo {
        paths: if paths.is_empty() { std::ptr::null() } else { paths.as_ptr() },
        path_count: paths.len() as u32,
        internal: std::ptr::null_mut(),
        log: log.then_some(ngx_log as LogCallback),
        log_level: u32::from(log),
        other_sinks_off: false,
    }));
    // NGX writes its own files (logs) under this folder.
    let data = wide(&std::env::temp_dir().to_string_lossy());
    // A project identifier of ours (GUID form), engine "custom".
    const PROJECT: &std::ffi::CStr = c"6e0c1f52-5b0a-4c1e-9d63-2f1a7c9b4d10";
    // SAFETY: the export, with terminated strings, the live host device and
    // an information block that outlives the call.
    let result = unsafe {
        init(
            PROJECT.as_ptr().cast(),
            NGX_ENGINE_CUSTOM,
            c"1.0".as_ptr().cast(),
            data.as_ptr(),
            host.device.as_raw(),
            NGX_VERSION_API,
            info,
        )
    };
    if !succeeded(result) {
        return Err(format!(
            "NGX init refused ({}; core {core})",
            result_text(result)
        ));
    }
    let layout = probe(allocate, destroy).ok_or("NGX's parameter maps have neither known layout")?;
    let mut caps = std::ptr::null_mut();
    // SAFETY: the export; it writes the map's pointer.
    let result = unsafe { get_capability(&mut caps) };
    if !succeeded(result) || caps.is_null() {
        return Err(format!(
            "NGX gave no capability parameters ({})",
            result_text(result)
        ));
    }
    let map = Map { params: caps, layout };
    let available = map.get_i32(c"SuperSampling.Available");
    let old_driver = map.get_i32(c"SuperSampling.NeedsUpdatedDriver");
    let init_result = map.get_i32(c"SuperSampling.FeatureInitResult");
    let rr_available = map.get_i32(c"SuperSamplingDenoising.Available");
    let rr_old_driver = map.get_i32(c"SuperSamplingDenoising.NeedsUpdatedDriver");
    let rr_init_result = map.get_i32(c"SuperSamplingDenoising.FeatureInitResult");
    // SAFETY: a map from `get_capability`, which the caller destroys.
    unsafe { destroy(caps) };
    if old_driver.is_some_and(|v| v != 0) {
        return Err("DLSS needs a newer driver".to_owned());
    }
    if available != Some(1) {
        return Err(format!(
            "DLSS is not available (SuperSampling.Available {available:?}, FeatureInitResult {}; \
             model folder {})",
            init_result_text(init_result),
            model.as_deref().unwrap_or("none: LARP_DLSS_PATH unset")
        ));
    }
    let rr_why = if rr_old_driver.is_some_and(|v| v != 0) {
        Some("DLSS Ray Reconstruction needs a newer driver".to_owned())
    } else if rr_available != Some(1) {
        Some(format!(
            "DLSS Ray Reconstruction unavailable (SuperSamplingDenoising.Available {rr_available:?},              FeatureInitResult {}; nvngx_dlssd.dll in model folder?)",
            init_result_text(rr_init_result)
        ))
    } else {
        None
    };
    if let Some(why) = &rr_why {
        missing(DLSS_RR, why);
    }
    let rr_preset = match std::env::var("LARP_DLSS_RR_PRESET").or_else(|_| std::env::var("LARP_RR_PRESET")) {
        Ok(name) => parse_rr_preset(&name).unwrap_or_else(|| {
            tracing::warn!("LARP_DLSS_RR_PRESET/LARP_RR_PRESET={name}: expected default, d, e, or f; using the NGX default");
            0
        }),
        Err(_) => 0,
    };
    let preset = preset();
    let negate_jitter = parse_negate_jitter(std::env::var("LARP_DLSS_JITTER").ok().as_deref());
    let _ = NGX.set(Ngx {
        capability: get_capability,
        allocate,
        destroy,
        create,
        evaluate,
        release,
        layout,
        preset,
        negate_jitter,
        rr: rr_why.is_none(),
        rr_preset,
    });
    Ok(format!(
        "NGX core {core}, model folder {}, preset {}, parameter maps with {}{}; {}",
        model.as_deref().unwrap_or("none (the program's own)"),
        preset_name(preset),
        layout.name,
        if negate_jitter { ", jitter negated (LARP_DLSS_JITTER=negate)" } else { "" },
        match &rr_why {
            None => format!("Ray Reconstruction available (dlss-rr; preset {})", preset_name(rr_preset)),
            Some(why) => why.clone(),
        }
    ))
}

fn parse_negate_jitter(value: Option<&str>) -> bool {
    value.is_some_and(|value| value.trim() == "negate")
}

/// The title's mode pick went through the detour: `picked` is what the
/// title's function gave, `answered` what the title is told.
pub fn mode_picked(picked: u32, answered: u32) {
    const TAA2_MODE: u32 = 6;
    const FIDELITYFX_MODE: u32 = 7;
    if answered != FIDELITYFX_MODE && EFFECTIVE_SCALE.swap(SCALE_NOT_TAKEN, Relaxed) != SCALE_NOT_TAKEN {
        crate::sampler::render_scale_changed();
    }
    if RESET_REQUEST.load(Relaxed) != 0 {
        let wants_ext = answers();
        if (wants_ext && picked == TAA2_MODE && answered != FIDELITYFX_MODE)
            || (!wants_ext && answered == FIDELITYFX_MODE)
        {
            note_boot_mismatch(asked_for());
        }
    }
    static SAID: AtomicBool = AtomicBool::new(false);
    if picked != answered && !SAID.swap(true, Relaxed) {
        tracing::debug!(picked, answered, "upscaler: the title's mode pick answered with FidelityFX in place of its own, run by DLSS or FSR");
    }
    FORCED.fetch_add(u64::from(picked != answered), Relaxed);
}

/// A DLSS feature and the parameter map it is evaluated with. Released
/// when the last share goes: the context's, and each host list's that
/// evaluated it ([`crate::host::HostList::hold`]), let go once it has run.
struct Feature {
    handle: usize,
    params: usize,
    history: History,
    /// Render and output size it was made for.
    render: [u32; 2],
    output: [u32; 2],
    /// Made to find the exposure itself (the context's flag, or a dispatch
    /// without an exposure texture).
    auto_exposure: bool,
    preset: u32,
    /// `PerfQualityValue` the NGX feature was created with (`DLAA = 5` is strictly 1:1).
    quality: i32,
    /// Persistent Ray Reconstruction camera matrices.
    camera: Mutex<[[[f32; 4]; 4]; 2]>,
    idle_release: AtomicBool,
}

/// Only the dispatch following a successful evaluation can reproject from
/// this feature's history. The title's motion vectors span one frame.
#[derive(Default)]
struct History {
    /// Context dispatches start at one. Zero means the feature has no history.
    next_dispatch: AtomicU64,
}

impl History {
    /// Called under the NGX lock, together with the evaluation.
    fn needs_reset(&self, dispatch: u64, title_reset: bool) -> bool {
        title_reset || self.next_dispatch.load(Relaxed) != dispatch
    }

    /// Whether the feature has a history that `dispatch` does not follow:
    /// one or more dispatches since its last evaluation never reached NGX.
    fn skipped(&self, dispatch: u64) -> bool {
        let next = self.next_dispatch.load(Relaxed);
        next != 0 && next != dispatch
    }

    fn evaluated(&self, dispatch: u64, result: u32) {
        self.next_dispatch.store(if succeeded(result) { dispatch.wrapping_add(1) } else { 0 }, Relaxed);
    }
}

impl Drop for Feature {
    fn drop(&mut self) {
        let Some(ngx) = NGX.get() else { return };
        let host = crate::host::host();
        let device_healthy = host.is_none_or(|h| unsafe { h.device.GetDeviceRemovedReason() }.is_ok());
        let measured = if self.idle_release.load(Relaxed) && device_healthy { host } else { None };
        let held = lock();
        let before = measured.map_or([None; 2], |host| host.feature_video_memory());
        let handle = std::mem::replace(&mut self.handle, 0);
        let params = std::mem::replace(&mut self.params, 0);
        // SAFETY: a non-null handle and map from the core, used by nothing still to run,
        // skipped cleanly if the D3D12 device was already removed/reset.
        if device_healthy {
            unsafe {
                if handle != 0 {
                    let result = (ngx.release)(handle as *mut c_void);
                    if !succeeded(result) {
                        tracing::warn!(result = %result_text(result), "DLSS: a feature could not be released");
                    }
                }
                if params != 0 {
                    (ngx.destroy)(params as *mut Params);
                }
            }
        }
        let after = measured.filter(|_| before.iter().any(Option::is_some)).map(|host| host.video_memory_segments());
        drop(held);
        RELEASED.fetch_add(1, Relaxed);
        if let Some(after) = after {
            log_idle_release_video_memory(before, after);
        }
    }
}

fn log_idle_release_video_memory(before: [Option<[u64; 4]>; 2], after: [Option<[u64; 4]>; 2]) {
    let changes = [0, 1].map(|i| {
        let (initial, current) = (before[i]?[1], after[i]?[1]);
        Some([
            crate::hostmem::mib(initial),
            crate::hostmem::mib(current),
            crate::hostmem::signed_mib(crate::hostmem::signed_bytes(current, initial)),
        ])
    });
    tracing::info!(
        target: "vram_telemetry",
        feature = "upscaler",
        local_mib_before_after_delta = ?changes[0],
        nonlocal_mib_before_after_delta = ?changes[1],
        "vram_feature_idle_release"
    );
}

/// A mode's live feature and its last rejected creation request.
#[derive(Default)]
struct FeatureSlot {
    feature: Option<Arc<Feature>>,
    refused: Option<([u32; 2], [u32; 2], bool, u32, i32)>,
    idle: SrIdle,
}

#[derive(Default)]
struct SrIdle {
    frames: u32,
    released: bool,
    sr_dispatch: u64,
    draining: Option<(std::sync::Weak<Feature>, u64)>,
}

const SR_DRAIN_MOST_DISPATCHES: u64 = 8;

enum SrHandoff<T> {
    Clear(Option<Arc<T>>),
    Draining(Option<Arc<T>>),
}

fn sr_still_draining<T>(draining: &Option<(std::sync::Weak<T>, u64)>, dispatch: u64) -> bool {
    draining
        .as_ref()
        .is_some_and(|(sr, since)| sr.strong_count() > 0 && dispatch.saturating_sub(*since) < SR_DRAIN_MOST_DISPATCHES)
}

fn hand_off_sr<T>(
    feature: &mut Option<Arc<T>>,
    draining: &mut Option<(std::sync::Weak<T>, u64)>,
    dispatch: u64,
) -> SrHandoff<T> {
    if sr_still_draining(draining, dispatch) {
        return SrHandoff::Draining(None);
    }
    *draining = None;
    let Some(sr) = feature.take() else { return SrHandoff::Clear(None) };
    if Arc::strong_count(&sr) == 1 {
        return SrHandoff::Clear(Some(sr));
    }
    *draining = Some((Arc::downgrade(&sr), dispatch));
    SrHandoff::Draining(Some(sr))
}

fn sr_drain_notice() {
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        tracing::info!(
            "DLSS: Ray Reconstruction is made once the submissions using Super Resolution have finished, so the two \
             never hold scratch memory together; the upscale waits a few frames (said once)"
        );
    }
}

const SR_IDLE_GRACE_FRAMES: [u32; 3] = [180, 600, 1800];
const SR_FLIP_WINDOW: Duration = Duration::from_secs(60);
const SR_FLIPS_TO_PIN: usize = 3;

static SR_BACKOFF: Mutex<SrBackoff> = Mutex::new(SrBackoff::new());

struct SrBackoff {
    step: usize,
    recreated: VecDeque<Instant>,
    pinned: bool,
}

#[derive(Debug, PartialEq, Eq)]
enum SrRecreate {
    Stepped { grace: u32 },
    Pinned,
}

impl SrBackoff {
    const fn new() -> Self {
        Self { step: 0, recreated: VecDeque::new(), pinned: false }
    }

    fn grace(&self) -> u32 {
        SR_IDLE_GRACE_FRAMES[self.step.min(SR_IDLE_GRACE_FRAMES.len() - 1)]
    }

    fn recreated(&mut self, now: Instant) -> Option<SrRecreate> {
        if self.pinned {
            return None;
        }
        self.step = (self.step + 1).min(SR_IDLE_GRACE_FRAMES.len() - 1);
        self.recreated.retain(|&at| now.saturating_duration_since(at) <= SR_FLIP_WINDOW);
        self.recreated.push_back(now);
        if self.recreated.len() >= SR_FLIPS_TO_PIN {
            self.pinned = true;
            return Some(SrRecreate::Pinned);
        }
        Some(SrRecreate::Stepped { grace: self.grace() })
    }
}

fn sr_idle_release_flag(value: Option<&std::ffi::OsStr>) -> bool {
    !matches!(
        larp_core::switch::word_in(
            "LARP_DLSS_SR_IDLE_RELEASE",
            value,
            &["0", "off", "false", "no", "1", "on", "true", "yes"]
        ),
        Some("0" | "off" | "false" | "no")
    )
}

fn sr_idle_release_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = sr_idle_release_flag(std::env::var_os("LARP_DLSS_SR_IDLE_RELEASE").as_deref());
        tracing::info!(on, "DLSS: idle Super Resolution release under Ray Reconstruction (LARP_DLSS_SR_IDLE_RELEASE)");
        on
    })
}

const SR_RESIDENT_LEAST_MIB: u64 = 14 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SrRoom {
    Resident,
    Release,
    Pressed,
}

fn sr_room(low_memory: bool, dedicated_mib: u64, headroom: crate::cardmem::Headroom, vram_tight: bool) -> SrRoom {
    use crate::cardmem::Headroom::{Clear, PastTarget};
    match headroom {
        PastTarget => SrRoom::Pressed,
        Clear if !low_memory && !vram_tight && dedicated_mib > SR_RESIDENT_LEAST_MIB => SrRoom::Resident,
        _ => SrRoom::Release,
    }
}

fn low_memory_flag(value: Option<&std::ffi::OsStr>) -> bool {
    matches!(
        larp_core::switch::word_in("LARP_LOW_MEMORY", value, &["0", "off", "false", "no", "1", "on", "true", "yes"]),
        Some("1" | "on" | "true" | "yes")
    )
}

fn low_memory_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let low_memory = low_memory_flag(std::env::var_os("LARP_LOW_MEMORY").as_deref());
        let dedicated_mib = dedicated_mib();
        tracing::info!(
            low_memory,
            dedicated_mib,
            resident_above_mib = SR_RESIDENT_LEAST_MIB,
            resident = sr_room(low_memory, dedicated_mib, crate::cardmem::Headroom::Clear, false) == SrRoom::Resident,
            "DLSS: an idle Super Resolution feature under Ray Reconstruction stays resident only while the card's \
             headroom is verified (more than the resident floor, no LARP_LOW_MEMORY, budget and use reported and clear \
             of the VRAM target, not Native/DLAA on a tight card); past the target it is freed at once"
        );
        low_memory
    })
}

fn sr_room_now(render: [u32; 2], upscale: [u32; 2]) -> SrRoom {
    let dedicated_mib = dedicated_mib();
    sr_room(
        low_memory_on(),
        dedicated_mib,
        crate::cardmem::headroom(),
        vram_tight_for(render, upscale, dedicated_mib),
    )
}

fn sr_dispatched(slot: &mut FeatureSlot, dispatch: u64) {
    slot.idle.frames = 0;
    slot.idle.sr_dispatch = slot.idle.sr_dispatch.max(dispatch);
}

fn sr_made(slot: &mut FeatureSlot, backoff: &Mutex<SrBackoff>, now: impl FnOnce() -> Instant) -> Option<SrRecreate> {
    if !std::mem::take(&mut slot.idle.released) {
        return None;
    }
    backoff.lock().unwrap_or_else(|e| e.into_inner()).recreated(now())
}

fn install(
    slot: &mut FeatureSlot,
    rr: bool,
    asked: ([u32; 2], [u32; 2], bool, u32, i32),
    made: Option<Arc<Feature>>,
    backoff: &Mutex<SrBackoff>,
    now: impl FnOnce() -> Instant,
) -> (Option<Arc<Feature>>, Option<SrRecreate>) {
    slot.refused = made.is_none().then_some(asked);
    let recreate = if rr || made.is_none() { None } else { sr_made(slot, backoff, now) };
    (std::mem::replace(&mut slot.feature, made), recreate)
}

fn detach_idle_sr(
    slot: &Mutex<FeatureSlot>,
    backoff: &Mutex<SrBackoff>,
    enabled: bool,
    room: SrRoom,
    dispatch: u64,
) -> Option<(Arc<Feature>, u32)> {
    if !enabled {
        return None;
    }
    let mut slot = slot.lock().unwrap_or_else(|e| e.into_inner());
    if slot.feature.is_none() || dispatch <= slot.idle.sr_dispatch {
        return None;
    }
    if room == SrRoom::Resident {
        slot.idle.frames = 0;
        return None;
    }
    slot.idle.frames = slot.idle.frames.saturating_add(1);
    if room == SrRoom::Release {
        let backoff = backoff.lock().unwrap_or_else(|e| e.into_inner());
        if backoff.pinned || slot.idle.frames < backoff.grace() {
            return None;
        }
    }
    let feature = slot.feature.take()?;
    let idle_frames = std::mem::take(&mut slot.idle.frames);
    slot.idle.released = true;
    feature.idle_release.store(true, Relaxed);
    Some((feature, idle_frames))
}

fn retire_idle_sr(feature: Arc<Feature>, idle_frames: u32, card_past_target: bool) {
    tracing::info!(
        idle_frames,
        card_past_target,
        render = format_args!("{}x{}", feature.render[0], feature.render[1]),
        output = format_args!("{}x{}", feature.output[0], feature.output[1]),
        "DLSS: Super Resolution feature idle under Ray Reconstruction; released after the submissions using it finish"
    );
    retire_feature(feature);
}

const RR_IDLE_GRACE_FRAMES: u32 = 300;
const RR_IDLE_GRACE_FRAMES_TIGHT_VRAM: u32 = 8;
const TIGHT_VRAM_MIB: u64 = 17_408;

fn near_native(render: [u32; 2], upscale: [u32; 2]) -> bool {
    u64::from(render[0]) * 10 >= u64::from(upscale[0].max(1)) * 9
}

fn vram_tight_for(render: [u32; 2], upscale: [u32; 2], dedicated_mib: u64) -> bool {
    near_native(render, upscale) && dedicated_mib > 0 && dedicated_mib <= TIGHT_VRAM_MIB
}

fn dedicated_mib() -> u64 {
    static MIB: AtomicU64 = AtomicU64::new(0);
    match MIB.load(Relaxed) {
        0 => {
            let mib = crate::host::host().map_or(0, |h| h.adapter_memory() >> 20);
            MIB.store(mib, Relaxed);
            mib
        }
        mib => mib,
    }
}

fn rr_idle_grace(vram_tight: bool) -> u32 {
    if vram_tight { RR_IDLE_GRACE_FRAMES_TIGHT_VRAM } else { RR_IDLE_GRACE_FRAMES }
}

fn sr_hand_off_on_rr_create(backoff: &Mutex<SrBackoff>, vram_tight: bool, room: SrRoom) -> bool {
    match room {
        SrRoom::Pressed => true,
        SrRoom::Resident => vram_tight,
        SrRoom::Release => vram_tight || !backoff.lock().unwrap_or_else(|e| e.into_inner()).pinned,
    }
}

fn detach_idle_rr(slot: &Mutex<FeatureSlot>, enabled: bool, immediate: bool, grace: u32) -> Option<Arc<Feature>> {
    if !enabled && !immediate {
        return None;
    }
    let mut slot = slot.lock().unwrap_or_else(|e| e.into_inner());
    slot.feature.as_ref()?;
    if !immediate {
        slot.idle.frames = slot.idle.frames.saturating_add(1);
        if slot.idle.frames < grace {
            return None;
        }
    }
    slot.idle.frames = 0;
    slot.refused = None;
    let feature = slot.feature.take()?;
    feature.idle_release.store(true, Relaxed);
    Some(feature)
}

struct FeatureLeaseEntry {
    frame: u64,
    started_after: u64,
    lease: Arc<Mutex<Option<Arc<Feature>>>>,
}

static ACTIVE_LEASES: Mutex<Vec<FeatureLeaseEntry>> = Mutex::new(Vec::new());

fn reap_completed_leases(current_frame: u64, (now_started, now_finished): (u64, u64)) {
    let mut released: Vec<Arc<Feature>> = Vec::new();
    {
        let mut guard = ACTIVE_LEASES.lock().unwrap_or_else(|e| e.into_inner());
        guard.retain_mut(|entry| {
            if entry.started_after == u64::MAX && current_frame >= entry.frame.saturating_add(2) {
                entry.started_after = now_started;
            }
            if now_finished >= entry.started_after {
                if let Some(f) = entry.lease.lock().unwrap_or_else(|e| e.into_inner()).take() {
                    released.push(f);
                }
                false
            } else {
                Arc::strong_count(&entry.lease) > 1
            }
        });
    }
    for feature in released {
        retire_feature(feature);
    }
}

fn hold_feature_on_list(list: &crate::host::HostList, feature: Arc<Feature>) {
    let frame = crate::frame::current();
    reap_completed_leases(frame, crate::host::submissions());
    let lease = Arc::new(Mutex::new(Some(feature)));
    ACTIVE_LEASES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(FeatureLeaseEntry {
            frame,
            started_after: u64::MAX,
            lease: Arc::clone(&lease),
        });
    list.hold(Box::new(lease));
}

fn sr_recreate_notice(recreate: SrRecreate) {
    match recreate {
        SrRecreate::Stepped { grace } => tracing::info!(
            next_grace_frames = grace,
            "DLSS: Super Resolution needed again after an idle release; feature made again"
        ),
        SrRecreate::Pinned => tracing::info!(
            "DLSS: Super Resolution made again {SR_FLIPS_TO_PIN} times within {} s; kept resident for the rest of the session",
            SR_FLIP_WINDOW.as_secs()
        ),
    }
}

/// A context the title made.
struct Context {
    flags: u32,
    max_render: [u32; 2],
    max_upscale: [u32; 2],
    feature: Mutex<FeatureSlot>,
    rr_feature: Mutex<FeatureSlot>,
    /// Includes dispatches for which the title's list or inputs were unavailable.
    dispatches: AtomicU64,
    /// Made for FSR: the runtime's side ([`crate::fsr`]); none, for DLSS.
    fsr: Option<crate::fsr::Context>,
    /// Made for XeSS: the runtime's side ([`crate::xess`]).
    xess: Option<crate::xess::Context>,
    /// True when context was created for DLSS Ray Reconstruction.
    rr: bool,
    last_dispatch_us: AtomicU64,
}

const PAUSE_US: u64 = 1_000_000;

static PAUSES: AtomicU64 = AtomicU64::new(0);

fn pause(last: &AtomicU64, now_us: u64) -> Option<u64> {
    let now_us = now_us.max(1);
    let before = last.swap(now_us, Relaxed);
    let gap = now_us.saturating_sub(before);
    (before != 0 && gap > PAUSE_US).then_some(gap)
}

impl Drop for Context {
    fn drop(&mut self) {
        for slot in [&mut self.feature, &mut self.rr_feature] {
            let inner = slot.get_mut().unwrap_or_else(|e| e.into_inner());
            if let Some(feature) = inner.feature.take() {
                retire_feature(feature);
            }
        }
        reap_completed_leases(crate::frame::current(), crate::host::submissions());
    }
}

fn feature_slot<'a>(rr: bool, sr: &'a Mutex<FeatureSlot>, reconstruction: &'a Mutex<FeatureSlot>) -> &'a Mutex<FeatureSlot> {
    if rr { reconstruction } else { sr }
}

/// Since the start: features made and released, the detour's answers that
/// were not the title's.
static CREATED: AtomicU64 = AtomicU64::new(0);
static RELEASED: AtomicU64 = AtomicU64::new(0);
static FORCED: AtomicU64 = AtomicU64::new(0);
/// Since the last report: evaluations, failed evaluations or creations,
/// resets asked, dispatches with nothing recorded (no host list or
/// resource), dispatches without an exposure texture, queries by type
/// (phase count, jitter, memory, other), and descriptions not known.
static EVALUATED: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);
static RESETS: AtomicU64 = AtomicU64::new(0);
static SKIPPED: AtomicU64 = AtomicU64::new(0);
static NO_EXPOSURE: AtomicU64 = AtomicU64::new(0);
static QUERIES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// The last dispatch's render and output size.
static SIZES: [AtomicU32; 4] = [const { AtomicU32::new(0) }; 4];
/// The jitter passed since the last report: x and y, least and most.
static JITTER: Mutex<Option<[f32; 4]>> = Mutex::new(None);
/// Diagnostics: the pre-exposure passed since the last report, least and
/// most, and how many were not finite.
#[cfg(feature = "diagnostics")]
static PRE_EXPOSURE: Mutex<Option<([f32; 2], u64)>> = Mutex::new(None);

/// Diagnostics: what a dispatch asks, as far as it stays the same from
/// frame to frame: the five resources (colour, depth, motion vectors,
/// exposure, output), the render and output sizes, a reset, and whether
/// the pre-exposure and the frame's time are finite and above 0.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy, PartialEq, Eq)]
struct Asked {
    resources: [usize; 5],
    sizes: [u32; 4],
    reset: bool,
    sound: [bool; 2],
}

/// Diagnostics: a line at each dispatch that asks something other than the
/// one before it ([`Asked`]), the first 200: the log then has the frame at
/// which the title changed a resource, asked a reset or passed a value no
/// evaluation can use (a picture that goes black and stays so after a
/// change of scene is one of these, or is not the upscaler's).
#[cfg(feature = "diagnostics")]
fn asked(now: Asked, pre_exposure: f32, frame_ms: f32) {
    static LAST: Mutex<Option<Asked>> = Mutex::new(None);
    static SAID: AtomicU64 = AtomicU64::new(0);
    {
        let mut p = PRE_EXPOSURE.lock().unwrap_or_else(|e| e.into_inner());
        let p = p.get_or_insert(([f32::MAX, f32::MIN], 0));
        if pre_exposure.is_finite() {
            p.0 = [p.0[0].min(pre_exposure), p.0[1].max(pre_exposure)];
        } else {
            p.1 += 1;
        }
    }
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if *last == Some(now) {
        return;
    }
    let first = last.is_none();
    *last = Some(now);
    drop(last);
    if first || SAID.fetch_add(1, Relaxed) >= 200 {
        return;
    }
    let [colour, depth, vectors, exposure, output] = now.resources;
    tracing::debug!(
        frame = crate::frame::current(),
        colour = format_args!("{colour:#x}"),
        depth = format_args!("{depth:#x}"),
        motion_vectors = format_args!("{vectors:#x}"),
        exposure = format_args!("{exposure:#x}"),
        output = format_args!("{output:#x}"),
        render = format_args!("{}x{}", now.sizes[0], now.sizes[1]),
        upscale = format_args!("{}x{}", now.sizes[2], now.sizes[3]),
        reset = now.reset,
        pre_exposure,
        frame_ms,
        "upscaler: a dispatch asks other than the one before it"
    );
}

fn header_type(desc: *const u8) -> u64 {
    // SAFETY: the title passes a description, its type first.
    unsafe { desc.cast::<u64>().read_unaligned() }
}

fn read<T: Copy>(desc: *const u8, offset: usize) -> T {
    // SAFETY: a field of the description the title passed, by the layout
    // of `ffx_upscale.h`.
    unsafe { desc.add(offset).cast::<T>().read_unaligned() }
}

/// `ffxCreateContext(context, description, allocator)`: a context for the
/// upscaler taken ([`upscaler_of`]), fixed for its life; with the title's
/// own taken (the title took the FidelityFX path itself), for the default.
/// A context is written whatever the runtime answered: the title does not
/// test the result (`gctx_ffx_fsr_create_context_q`).
pub extern "system" fn create_context(context: *mut *mut c_void, desc: *const u8, _alloc: *const c_void) -> u32 {
    let _zone = larp_tracy::zone!("upscaler: create context");
    if context.is_null() || desc.is_null() {
        return FFX_PARAMETER;
    }
    if header_type(desc) != CREATE_UPSCALE {
        once_unknown("create", header_type(desc));
        return FFX_UNKNOWN_DESCTYPE;
    }
    let upscaler = match upscaler_of(taken()) {
        OWN => [DLSS, FSR, DITTO, XESS].into_iter().find(|&u| ready(u)).unwrap_or(DLSS),
        u => u,
    };
    let (fsr, xess, code) = match upscaler {
        FSR | DITTO => {
            let library = if upscaler == DITTO { crate::ffx::Library::Ditto } else { crate::ffx::Library::Amd };
            let (fsr, code) = crate::fsr::create(library, desc);
            (Some(fsr), None, code)
        }
        XESS => {
            let (xess, code) = crate::xess::create(desc);
            (None, Some(xess), code)
        }
        _ => (None, None, FFX_OK),
    };
    let ctx = Context {
        flags: read(desc, 0x10),
        max_render: [read(desc, 0x14), read(desc, 0x18)],
        max_upscale: [read(desc, 0x1C), read(desc, 0x20)],
        feature: Mutex::default(),
        rr_feature: Mutex::default(),
        dispatches: AtomicU64::new(0),
        fsr,
        xess,
        rr: upscaler == DLSS_RR,
        last_dispatch_us: AtomicU64::new(0),
    };
    if ctx.fsr.is_none() && ctx.xess.is_none() {
        crate::sharpen::prewarm_in_background(ctx.flags & FFX_HDR != 0);
    }
    if ctx.rr {
        crate::rrdecode::prepare();
    }
    tracing::info!(
        upscaler = name(upscaler),
        flags = format_args!("{:#x}", ctx.flags),
        hdr = ctx.flags & FFX_HDR != 0,
        depth_inverted = ctx.flags & FFX_DEPTH_INVERTED != 0,
        auto_exposure = ctx.flags & FFX_AUTO_EXPOSURE != 0,
        max_render = format_args!("{}x{}", ctx.max_render[0], ctx.max_render[1]),
        max_upscale = format_args!("{}x{}", ctx.max_upscale[0], ctx.max_upscale[1]),
        "upscaler: the title made its FidelityFX context"
    );
    let max_render = ctx.max_render;
    let max_upscale = ctx.max_upscale;
    let asked_now = asked_for();
    let asked_u = upscaler_of(asked_now);
    if RESET_REQUEST.load(Relaxed) != 0 {
        let wrong_upscaler = asked_u == OWN || (asked_u == DLSS_RR) != ctx.rr;
        let wrong_scale = expected_render_for_asked(asked_now, max_upscale)
            .is_some_and(|expected| expected != max_render);
        if wrong_upscaler || wrong_scale {
            note_boot_mismatch(asked_now);
        }
    }
    let raw = std::sync::Arc::into_raw(std::sync::Arc::new(ctx));
    register_live_context(raw as usize, max_render, max_upscale, upscaler == DLSS_RR);
    // SAFETY: the title's slot for the context.
    unsafe { context.write(raw.cast_mut().cast()) };
    code
}

static LIVE_CONTEXTS: Mutex<Vec<(usize, [u32; 2], [u32; 2], bool)>> = Mutex::new(Vec::new());
static LIVE_MAX_RENDER_DIMS: AtomicU64 = AtomicU64::new(0);
static LIVE_MAX_OUTPUT_DIMS: AtomicU64 = AtomicU64::new(0);
static LAST_DISPATCH_RENDER_DIMS: AtomicU64 = AtomicU64::new(0);
static LAST_DISPATCH_OUTPUT_DIMS: AtomicU64 = AtomicU64::new(0);

fn pack_dims(dims: [u32; 2]) -> u64 {
    (u64::from(dims[0]) << 32) | u64::from(dims[1])
}

fn unpack_dims(packed: u64) -> [u32; 2] {
    [(packed >> 32) as u32, packed as u32]
}

fn sync_live_max_sizes(contexts: &[(usize, [u32; 2], [u32; 2], bool)]) {
    let mut mr = [0u32; 2];
    let mut mo = [0u32; 2];
    for &(_, r, o, _) in contexts {
        mr[0] = mr[0].max(r[0]);
        mr[1] = mr[1].max(r[1]);
        mo[0] = mo[0].max(o[0]);
        mo[1] = mo[1].max(o[1]);
    }
    if crate::rrraw::state::boot_mode() {
        let old = LIVE_MAX_RENDER_DIMS.load(Ordering::Acquire);
        if old != 0 && old != pack_dims(mr) {
            crate::rrraw::state::reset_boot_generation();
        }
    }
    LIVE_MAX_RENDER_DIMS.store(pack_dims(mr), std::sync::atomic::Ordering::Release);
    LIVE_MAX_OUTPUT_DIMS.store(pack_dims(mo), std::sync::atomic::Ordering::Release);
    if contexts.is_empty() {
        LAST_DISPATCH_OUTPUT_DIMS.store(0, std::sync::atomic::Ordering::Release);
        LAST_DISPATCH_RENDER_DIMS.store(0, std::sync::atomic::Ordering::Release);
    }
}

fn record_dispatched_sizes(render: [u32; 2], upscale: [u32; 2]) {
    if render[0] == 0 || render[1] == 0 || upscale[0] == 0 || upscale[1] == 0 {
        return;
    }
    LAST_DISPATCH_OUTPUT_DIMS.store(pack_dims(upscale), std::sync::atomic::Ordering::Release);
    LAST_DISPATCH_RENDER_DIMS.store(pack_dims(render), std::sync::atomic::Ordering::Release);
}

static LIVE_RR_CONTEXTS: Mutex<Vec<usize>> = Mutex::new(Vec::new());

fn rr_context_registered(live_rr: &mut Vec<usize>, ptr: usize, rr: bool) -> bool {
    live_rr.retain(|&p| p != ptr);
    if rr {
        live_rr.push(ptr);
    }
    !live_rr.is_empty()
}

fn last_rr_context_unregistered(live_rr: &mut Vec<usize>, ptr: usize) -> bool {
    let before = live_rr.len();
    live_rr.retain(|&p| p != ptr);
    live_rr.len() != before && live_rr.is_empty()
}

fn live_context_rr(ptr: usize) -> bool {
    LIVE_CONTEXTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .any(|&(p, _, _, rr)| p == ptr && rr)
}

fn set_live_contexts_rr(rr: bool) {
    let mut guard = LIVE_CONTEXTS.lock().unwrap_or_else(|e| e.into_inner());
    let mut live_rr = LIVE_RR_CONTEXTS.lock().unwrap_or_else(|e| e.into_inner());
    live_rr.clear();
    for entry in guard.iter_mut() {
        entry.3 = rr;
        if rr {
            live_rr.push(entry.0);
        }
    }
}

fn register_live_context(ptr: usize, render: [u32; 2], output: [u32; 2], rr: bool) {
    let (had_rr, watching) = {
        let mut guard = LIVE_CONTEXTS.lock().unwrap_or_else(|e| e.into_inner());
        let mut live_rr = LIVE_RR_CONTEXTS.lock().unwrap_or_else(|e| e.into_inner());
        let had_rr = !live_rr.is_empty();
        guard.retain(|&(p, _, _, _)| p != ptr);
        guard.push((ptr, render, output, rr));
        let watching = rr_context_registered(&mut live_rr, ptr, rr);
        sync_live_max_sizes(&guard);
        (had_rr, watching)
    };
    crate::gbuffer::watch(watching);
    if had_rr && !watching {
        teardown_rr_globals();
    }
}

fn unregister_live_context(ptr: usize) {
    let (any_rr, rr_ended, empty) = {
        let mut guard = LIVE_CONTEXTS.lock().unwrap_or_else(|e| e.into_inner());
        let mut live_rr = LIVE_RR_CONTEXTS.lock().unwrap_or_else(|e| e.into_inner());
        guard.retain(|&(p, _, _, _)| p != ptr);
        sync_live_max_sizes(&guard);
        let rr_ended = last_rr_context_unregistered(&mut live_rr, ptr);
        (!live_rr.is_empty(), rr_ended, guard.is_empty())
    };
    if !any_rr || rr_ended || empty {
        teardown_rr_globals();
    }
    if empty {
        crate::nr::clear();
        mask_combine::clear();
    }
}

/// Release NGX scratch memory only after the submissions already running
/// have finished. Lists still being recorded hold their own feature reference.
fn retire_feature(feature: Arc<Feature>) {
    crate::host::retire(feature);
}

/// Returns the actively dispatched `(render, upscale)` dimensions (clamped up
/// to live context maxima) only when a live upscaler context has dispatched.
pub(crate) fn live_sizes() -> Option<([u32; 2], [u32; 2])> {
    let lr = LIVE_MAX_RENDER_DIMS.load(std::sync::atomic::Ordering::Acquire);
    let lo = LIVE_MAX_OUTPUT_DIMS.load(std::sync::atomic::Ordering::Acquire);
    let dr = LAST_DISPATCH_RENDER_DIMS.load(std::sync::atomic::Ordering::Acquire);
    let do_ = LAST_DISPATCH_OUTPUT_DIMS.load(std::sync::atomic::Ordering::Acquire);
    if lr == 0 || lo == 0 || dr == 0 || do_ == 0 {
        return None;
    }
    let l_render = unpack_dims(lr);
    let d_render = unpack_dims(dr);
    let output = unpack_dims(do_);
    let render = [l_render[0].max(d_render[0]), l_render[1].max(d_render[1])];
    (render[0] > 0 && render[1] > 0 && output[0] > 0 && output[1] > 0).then_some((render, output))
}

pub(crate) fn raw_render() -> Option<[u32; 2]> {
    let dispatched = LAST_DISPATCH_RENDER_DIMS.load(Ordering::Acquire);
    let live = LIVE_MAX_RENDER_DIMS.load(Ordering::Acquire);
    if dispatched != 0 {
        Some(unpack_dims(dispatched))
    } else {
        (live != 0).then(|| unpack_dims(live))
    }
}

/// `ffxDestroyContext(context, allocator)`.
pub extern "system" fn destroy_context(context: *mut *mut c_void, _alloc: *const c_void) -> u32 {
    if context.is_null() {
        return FFX_PARAMETER;
    }
    // SAFETY: the title's slot, holding what `create_context` wrote.
    let ctx = unsafe { context.read() };
    if ctx.is_null() {
        return FFX_PARAMETER;
    }
    unregister_live_context(ctx as usize);
    // SAFETY: the title owns one Arc reference, acquired by create_context.
    drop(unsafe { std::sync::Arc::from_raw(ctx.cast::<Context>()) });
    // SAFETY: the title's slot.
    unsafe { context.write(std::ptr::null_mut()) };
    tracing::debug!("upscaler: the title destroyed its FidelityFX context");
    FFX_OK
}

#[doc(hidden)]
pub fn jitter_phase_count(render: u32, display: u32, dlss_active: bool) -> i32 {
    jitter_phase_count_for(render, display, dlss_active, false)
}

/// DLSS takes `ceil(8 * area ratio)` phases with a floor of 16 (32 while Ray
/// Reconstruction runs, DLSS-RR guide 3.6); `LARP_DLSS_JITTER_32=0|1` pins the
/// 32-phase floor off or on. Other upscalers keep the truncated count.
#[doc(hidden)]
pub fn jitter_phase_count_for(render: u32, display: u32, dlss_active: bool, rr: bool) -> i32 {
    jitter_phase_count_with(render, display, dlss_active, jitter_32_override().unwrap_or(rr))
}

const SR_MIN_PHASES: i32 = 16;
const RR_MIN_PHASES: i32 = 32;

fn jitter_phase_count_with(render: u32, display: u32, dlss: bool, floor_32: bool) -> i32 {
    let ratio = display as f32 / render.max(1) as f32;
    let area = 8.0f32 * ratio * ratio;
    if !dlss {
        return (area as i32).max(8);
    }
    (area.ceil() as i32).max(if floor_32 { RR_MIN_PHASES } else { SR_MIN_PHASES })
}

fn jitter_32_override() -> Option<bool> {
    static ASKED: OnceLock<Option<bool>> = OnceLock::new();
    *ASKED.get_or_init(|| parse_jitter_32(std::env::var("LARP_DLSS_JITTER_32").ok().as_deref()))
}

fn parse_jitter_32(value: Option<&str>) -> Option<bool> {
    match value?.trim().to_ascii_lowercase().as_str() {
        "1" | "on" | "true" => Some(true),
        "0" | "off" | "false" => Some(false),
        _ => None,
    }
}

/// FSR's Halton number (`ffx_fsr3upscaler.cpp` `halton`).
fn halton(index: i32, base: i32) -> f32 {
    let (mut f, mut result) = (1.0f32, 0.0f32);
    let mut current = index;
    while current > 0 {
        f /= base as f32;
        result += f * (current % base) as f32;
        current = (current as f32 / base as f32).floor() as i32;
    }
    result
}

/// `ffxQuery(context, description)`: on an FSR context the runtime's
/// answer ([`crate::fsr::query`]), else answered here.
pub extern "system" fn query(context: *mut *mut c_void, desc: *mut u8) -> u32 {
    if desc.is_null() {
        return FFX_PARAMETER;
    }
    if crate::flicker::state_enabled() && header_type(desc) == QUERY_JITTER_OFFSET {
        crate::flicker::jitter_query(read(desc, 0x10), read(desc, 0x14));
    }
    // SAFETY: the title's slot, holding what `create_context` wrote.
    let ctx = if context.is_null() { std::ptr::null_mut() } else { unsafe { context.read() } };
    if !ctx.is_null() {
        // SAFETY: made by `create_context`, alive until the title destroys
        // it.
        let ctx = unsafe { &*ctx.cast::<Context>() };
        if let Some(fsr) = &ctx.fsr
            && let Some(code) = crate::fsr::query(fsr, desc)
        {
            let i = match header_type(desc) {
                QUERY_PHASE_COUNT => 0,
                QUERY_JITTER_OFFSET => 1,
                _ => 2,
            };
            QUERIES[i].fetch_add(1, Relaxed);
            return code;
        }
    }
    let desc = desc.cast_const();
    match header_type(desc) {
        QUERY_PHASE_COUNT => {
            QUERIES[0].fetch_add(1, Relaxed);
            let render: u32 = read(desc, 0x10);
            let display: u32 = read(desc, 0x14);
            let out: *mut i32 = read(desc, 0x18);
            if render == 0 || out.is_null() {
                return FFX_PARAMETER;
            }
            let (dlss_active, rr) = if !ctx.is_null() {
                // SAFETY: made by `create_context`, alive until destroyed.
                let c = unsafe { &*ctx.cast::<Context>() };
                (c.fsr.is_none() && c.xess.is_none(), c.rr || live_context_rr(ctx as usize))
            } else {
                (matches!(upscaler(), DLSS | DLSS_RR), upscaler() == DLSS_RR)
            };
            let count = jitter_phase_count_for(render, display, dlss_active, rr);
            // SAFETY: the title's out pointer.
            unsafe { out.write(count) };
            FFX_OK
        }
        QUERY_JITTER_OFFSET => {
            QUERIES[1].fetch_add(1, Relaxed);
            let index: i32 = read(desc, 0x10);
            let count: i32 = read(desc, 0x14);
            let (x, y): (*mut f32, *mut f32) = (read(desc, 0x18), read(desc, 0x20));
            if count <= 0 || x.is_null() || y.is_null() {
                return FFX_PARAMETER;
            }
            let i = index.rem_euclid(count) + 1;
            // SAFETY: the title's out pointers.
            unsafe {
                x.write(halton(i, 2) - 0.5);
                y.write(halton(i, 3) - 0.5);
            }
            FFX_OK
        }
        QUERY_GPU_MEMORY => {
            QUERIES[2].fetch_add(1, Relaxed);
            let out: *mut u64 = read(desc, 0x10);
            if out.is_null() {
                return FFX_PARAMETER;
            }
            // SAFETY: `FfxApiEffectMemoryUsage`: total, aliasable.
            unsafe {
                out.write_unaligned(0);
                out.add(1).write_unaligned(0);
            }
            FFX_OK
        }
        other => {
            QUERIES[3].fetch_add(1, Relaxed);
            once_unknown("query", other);
            FFX_UNKNOWN_DESCTYPE
        }
    }
}

fn once_unknown(call: &str, kind: u64) {
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        tracing::warn!(call, kind = format_args!("{kind:#x}"), "DLSS: a FidelityFX description of a kind not answered (said once)");
    }
}

fn once_failed(what: &str, result: u32) {
    FAILED.fetch_add(1, Relaxed);
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        tracing::error!(
            what,
            result = %result_text(result),
            "DLSS: a call failed; the title's upscaled picture is not written (said once; counted)"
        );
    }
}

/// `NVSDK_NGX_PerfQuality_Value_MaxQuality`: highest upscaling quality mode (non-1:1).
const DLSS_PERF_QUALITY_MAX_QUALITY: i32 = 2;
/// `NVSDK_NGX_PerfQuality_Value_DLAA`: strictly 1:1 native anti-aliasing (`render == output`).
const DLSS_PERF_QUALITY_DLAA: i32 = 5;

/// The perf-quality value for a render-to-output ratio. A size on the
/// title's grid ([`GRID`]) lies a little to either side of its mode's
/// ratio.
fn perf_quality(ratio: f32) -> i32 {
    match ratio {
        r if r >= 0.98 => DLSS_PERF_QUALITY_DLAA,         // DLAA
        r if r >= 0.65 => DLSS_PERF_QUALITY_MAX_QUALITY,  // MaxQuality (0.667)
        r if r >= 0.57 => 1,                              // Balanced (0.58)
        r if r >= 0.49 => 0,                              // MaxPerf (0.5)
        _ => 3,                                           // UltraPerformance (0.333)
    }
}

/// Resolves the NGX `PerfQualityValue` for `(render, output)`.
///
/// `DLAA` (`5`) is strictly 1:1 in NGX (`InWidth == OutWidth && InHeight == OutHeight`):
/// choosing `DLAA` when either axis is smaller than `output` (e.g. `1920x1072 -> 1920x1080`,
/// `3840x2144 -> 3840x2160`, or a DRS subrect under a Native context) leaves an unwritten
/// black band along the bottom/right edge. Only exact 1:1 dispatches select `DLAA`; any
/// smaller subrect uses both axes (`min(rx, ry)`) and caps at `MaxQuality` (`2`) so NGX
/// scales the full render subrect across `OutWidth x OutHeight`.
fn sr_quality(render: [u32; 2], output: [u32; 2]) -> i32 {
    if output[0] > 0 && output[1] > 0 && render == output {
        return DLSS_PERF_QUALITY_DLAA;
    }
    let rx = render[0] as f32 / output[0].max(1) as f32;
    let ry = render[1] as f32 / output[1].max(1) as f32;
    let q = perf_quality(rx.min(ry));
    if q == DLSS_PERF_QUALITY_DLAA { DLSS_PERF_QUALITY_MAX_QUALITY } else { q }
}

/// Whether a cached NGX feature created with `made_quality` may evaluate a dispatch needing
/// `wanted_quality`. `DLAA` (`5`) features are strictly 1:1 and never reused for smaller
/// dynamic-resolution subrects (and vice versa), while non-DLAA scaling features keep
/// zero-recreate dynamic-resolution reuse.
fn feature_quality_compatible(made_quality: i32, wanted_quality: i32) -> bool {
    if made_quality == DLSS_PERF_QUALITY_DLAA || wanted_quality == DLSS_PERF_QUALITY_DLAA {
        made_quality == wanted_quality
    } else {
        true
    }
}

/// Inputs prepared for the first RR evaluation if feature creation succeeds.
struct RrCreateInputs {
    render: [u32; 2],
    reactive_bound: bool,
    sampler_scale: f32,
}

/// Makes a feature on `list` for a render size up to `render` and an output
/// of `output`.
#[allow(clippy::too_many_arguments)]
fn make_feature(
    ngx: &Ngx,
    ctx: &Context,
    list: *mut c_void,
    render: [u32; 2],
    output: [u32; 2],
    quality: i32,
    auto_exposure: bool,
    rr_create: Option<RrCreateInputs>,
) -> Result<Feature, (&'static str, u32)> {
    let rr = rr_create.is_some();
    let _zone = larp_tracy::zone!("upscaler: make the feature");
    let mut params = std::ptr::null_mut();
    // SAFETY: the export; it writes the map's pointer.
    let result = unsafe { (ngx.allocate)(&mut params) };
    if !succeeded(result) || params.is_null() {
        return Err(("allocating a parameter map", result));
    }
    let map = Map { params, layout: ngx.layout };
    let mut flags = 0;
    if ctx.flags & FFX_HDR != 0 {
        flags |= DLSS_IS_HDR;
    }
    if ctx.flags & FFX_DISPLAY_RESOLUTION_MV == 0 {
        flags |= DLSS_MV_LOW_RES;
    }
    if ctx.flags & FFX_MV_JITTERED != 0 {
        flags |= DLSS_MV_JITTERED;
    }
    if ctx.flags & FFX_DEPTH_INVERTED != 0 {
        flags |= DLSS_DEPTH_INVERTED;
    }
    if auto_exposure {
        flags |= DLSS_AUTO_EXPOSURE;
    }
    map.set_u32(c"CreationNodeMask", 1);
    map.set_u32(c"VisibilityNodeMask", 1);
    map.set_u32(c"Width", render[0]);
    map.set_u32(c"Height", render[1]);
    map.set_u32(c"OutWidth", output[0]);
    map.set_u32(c"OutHeight", output[1]);
    map.set_i32(c"PerfQualityValue", quality);
    map.set_i32(c"DLSS.Feature.Create.Flags", flags);
    map.set_i32(c"DLSS.Enable.Output.Subrects", 0);
    map.set_i32(c"FreeMemOnReleaseFeature", 1);
    let preset = current_preset(ngx, rr);
    let driver_version = crate::host::host().and_then(|h| h.nvidia_driver_version());
    let (effective_rr_preset, rr_downgraded) = if rr {
        rr_render_preset_for_driver(preset, driver_version)
    } else {
        (0, false)
    };
    if rr {
        if rr_downgraded {
            let drv = driver_version.unwrap_or(0);
            tracing::info!(
                driver_version = format_args!("{}.{:02}", drv / 100, drv % 100),
                requested = %preset_name(preset),
                effective = %preset_name(effective_rr_preset),
                "DLSS Ray Reconstruction: Preset F (RR2) requires NVIDIA driver >= 580.00; downgrading to Preset E"
            );
        }
        map.set_i32(c"DLSS.Denoise.Mode", 1);
        map.set_u32(c"DLSS.Roughness.Mode", 1);
        map.set_u32(c"DLSS.Use.HW.Depth", 1);
        for (hint, value) in rr_preset_hints(effective_rr_preset) {
            map.set_u32(hint, value);
        }
    } else {
        for (hint, value) in sr_preset_hints(preset) {
            map.set_u32(hint, value);
        }
    }
    let mut handle = std::ptr::null_mut();
    if let Some(inputs) = rr_create {
        tracing::info!(
            frame = crate::frame::current(),
            wanted_render = ?render,
            ctx_max_render = ?ctx.max_render,
            dispatch_render = ?inputs.render,
            output = ?output,
            perf_quality = quality,
            hinted_preset = %preset_name(effective_rr_preset),
            driver_version = ?driver_version.map(|v| format!("{}.{:02}", v / 100, v % 100)),
            preset_request = %preset_name(preset),
            flags = format_args!("{flags:#x}"),
            alias_share = ?crate::cardmem::alias_share_snapshot(),
            discard_zero = ?crate::barriers::discard_zero_mode(),
            reactive_bound_for_eval = inputs.reactive_bound,
            sampler_scale = inputs.sampler_scale,
            rr_rt_blend = ?crate::pipeline::rr_rt_blend(),
            "DLSS Ray Reconstruction: creating feature"
        );
    }
    let host = crate::host::host();
    let before = host.map_or([None; 2], |host| host.feature_video_memory());
    let feature_kind = if rr { NGX_FEATURE_RAY_RECONSTRUCTION } else { NGX_FEATURE_SUPER_SAMPLING };
    // SAFETY: an open host list, a map of the core's and its out pointer.
    let result = unsafe { (ngx.create)(list, feature_kind, params, &mut handle) };
    if let Some(host) = host {
        host.log_feature_video_memory(if rr { "ray_reconstruction" } else { "upscaler" }, before);
    }
    if !succeeded(result) || handle.is_null() {
        // SAFETY: a map from `allocate`.
        unsafe { (ngx.destroy)(params) };
        return Err(("creating the feature", result));
    }
    CREATED.fetch_add(1, Relaxed);
    tracing::info!(
        render = format_args!("{}x{}", render[0], render[1]),
        output = format_args!("{}x{}", output[0], output[1]),
        perf_quality = quality,
        preset = preset_name(preset),
        flags = format_args!("{flags:#x}"),
        ray_reconstruction = rr,
        "DLSS: feature made"
    );
    Ok(Feature {
        handle: handle as usize,
        params: params as usize,
        history: History::default(),
        render,
        output,
        auto_exposure,
        preset,
        quality,
        camera: Mutex::new([[[0.0; 4]; 4]; 2]),
        idle_release: AtomicBool::new(false),
    })
}

/// A title resource's host copy, made readable as a draw's shader view is
/// (`draw.rs` `readable`): the title hands its upscaler inputs in a layout
/// shaders read them in.
fn input(list: &crate::host::HostList, resource: This) -> Option<*mut c_void> {
    input_resource(list, resource).map(ID3D12Resource::as_raw)
}

/// As [`input`], the host copy itself (for [`crate::fsr`]).
pub(crate) fn input_resource<'a>(list: &crate::host::HostList, resource: This) -> Option<&'a ID3D12Resource> {
    resolved_input(list, resource, crate::resource::alias_of(resource))
}

pub(crate) fn resolved_input<'a>(
    list: &crate::host::HostList,
    resource: This,
    source: Option<This>,
) -> Option<&'a ID3D12Resource> {
    const NON_PIXEL_SHADER_RESOURCE: u32 = 0x40;
    if resource.is_null() {
        return None;
    }
    let aliased = source.is_some_and(|source| crate::texture::alias(list, resource, source));
    #[cfg(feature = "diagnostics")]
    if !aliased
        && let Some(t) = crate::resource::host_resource(resource)
        && crate::texture::title_written(t)
    {
        crate::texture::used(resource);
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = aliased;
    crate::list::uses(list, resource, NON_PIXEL_SHADER_RESOURCE);
    crate::resource::host_resource(resource)
}

/// The output's host copy: the title hands its upscaler an output in the
/// unordered access layout.
fn output(list: &crate::host::HostList, resource: This) -> Option<*mut c_void> {
    output_resource(list, resource).map(ID3D12Resource::as_raw)
}

/// As [`output`], the host copy itself (for [`crate::fsr`]).
pub(crate) fn output_resource<'a>(list: &crate::host::HostList, resource: This) -> Option<&'a ID3D12Resource> {
    const UNORDERED_ACCESS: u32 = 0x8;
    if resource.is_null() {
        return None;
    }
    crate::list::uses(list, resource, UNORDERED_ACCESS);
    crate::resource::host_resource(resource)
}

/// What the card's time in the feature's making and evaluation goes under
/// (`crate::cardzones`).
pub(crate) const CARD_UPSCALING: &str = "layer: DLSS upscaling";

/// When the title's reactive/transparency masks reach `DLSS.Input.Bias.Current.Color.Mask`
/// (DLSS Programming Guide §3.15: Preset F only, not for the latest models).
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReactiveMode {
    Off,
    PresetF,
    Force,
}

impl ReactiveMode {
    /// Whether the bias mask is bound on an SR (`rr == false`) or RR evaluation whose SR preset is `sr_preset`.
    #[doc(hidden)]
    pub fn binds(self, rr: bool, sr_preset: u32) -> bool {
        match self {
            Self::Off => false,
            Self::PresetF => !rr && sr_preset == PRESET_F,
            Self::Force => true,
        }
    }
}

/// `LARP_DLSS_REACTIVE`: unset/empty/`0`/`off`/`false` -> [`ReactiveMode::Off`], `1`/`on`/`true`/`yes`
/// -> [`ReactiveMode::PresetF`], `force`/`all` -> [`ReactiveMode::Force`] on any preset for A/B tests.
#[doc(hidden)]
pub fn parse_reactive_env(value: Option<&str>) -> ReactiveMode {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "on" | "true" | "yes") => ReactiveMode::PresetF,
        Some("force" | "all") => ReactiveMode::Force,
        _ => ReactiveMode::Off,
    }
}

fn reactive_mode() -> ReactiveMode {
    static MODE: std::sync::OnceLock<ReactiveMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let raw = std::env::var("LARP_DLSS_REACTIVE").ok();
        let mode = parse_reactive_env(raw.as_deref());
        tracing::info!(?mode, "DLSS: title reactive + transparency masks as DLSS current-color bias (LARP_DLSS_REACTIVE)");
        mode
    })
}

/// DLSS Ray Reconstruction current-color bias / responsivity mask mode (`LARP_DLSS_RR_MASK`).
/// Decoupled from SR's `LARP_DLSS_REACTIVE` (which remains default `Off` per DLSS SR §3.15).
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RrMaskMode {
    /// Default: continuous `[0, 1]` `R8_UNORM` mask (`max(title_mask, firefly)`) -> `DLSS.Input.Bias.Current.Color.Mask`.
    Bias,
    /// Continuous `[-1, 1]` `R16_FLOAT` mask -> `DLSSD.ResponsivityMask` (NVIDIA `nvsdk_ngx_helpers_dlssd_d3d.h`).
    Responsivity,
    /// Disabled (`NULL` for both RR mask parameters).
    Off,
}

#[doc(hidden)]
pub fn parse_rr_mask_env(value: Option<&str>) -> RrMaskMode {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "none") => RrMaskMode::Off,
        Some("responsivity" | "resp" | "r16f") => RrMaskMode::Responsivity,
        _ => RrMaskMode::Bias,
    }
}

static RR_MASK_MODE: AtomicU8 = AtomicU8::new(0);
static RR_MASK_INIT: Once = Once::new();

fn rr_mask_to_u8(mode: RrMaskMode) -> u8 {
    match mode {
        RrMaskMode::Bias => 0,
        RrMaskMode::Responsivity => 1,
        RrMaskMode::Off => 2,
    }
}

fn rr_mask_from_u8(raw: u8) -> RrMaskMode {
    match raw {
        1 => RrMaskMode::Responsivity,
        2 => RrMaskMode::Off,
        _ => RrMaskMode::Bias,
    }
}

fn ensure_rr_mask_init() {
    RR_MASK_INIT.call_once(|| {
        let raw = std::env::var("LARP_DLSS_RR_MASK").ok();
        let mode = parse_rr_mask_env(raw.as_deref());
        tracing::info!(?mode, "DLSS Ray Reconstruction: bias/responsivity mask mode (LARP_DLSS_RR_MASK)");
        RR_MASK_MODE.store(rr_mask_to_u8(mode), Relaxed);
    });
}

/// Returns the live DLSS Ray Reconstruction mask mode (`LARP_DLSS_RR_MASK`, default `Bias`).
pub fn rr_mask_mode() -> RrMaskMode {
    ensure_rr_mask_init();
    rr_mask_from_u8(RR_MASK_MODE.load(Relaxed))
}

/// Live-updates the DLSS Ray Reconstruction mask mode.
pub fn set_rr_mask_mode(mode: RrMaskMode) {
    ensure_rr_mask_init();
    RR_MASK_MODE.store(rr_mask_to_u8(mode), Relaxed);
}

/// Canonical string representation of [`RrMaskMode`].
pub fn rr_mask_mode_name(mode: RrMaskMode) -> &'static str {
    match mode {
        RrMaskMode::Bias => "bias",
        RrMaskMode::Responsivity => "responsivity",
        RrMaskMode::Off => "off",
    }
}

/// `LARP_RR_SANITIZE_COLOR` (default `1` / ON): sanitizes `InColor` (`!isfinite(c) || c < 0 -> 0`, `min(c, 65000.0)`)
/// before DLSS-RR evaluation so NaN/Inf/negative HDR values cannot poison denoiser history.
#[doc(hidden)]
pub fn parse_rr_sanitize_color_env(value: Option<&str>) -> bool {
    !matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

fn rr_sanitize_color() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_rr_sanitize_color_env(std::env::var("LARP_RR_SANITIZE_COLOR").ok().as_deref());
        if !on {
            tracing::info!("DLSS Ray Reconstruction: InColor NaN/Inf sanitization disabled (LARP_RR_SANITIZE_COLOR=0)");
        }
        on
    })
}

/// Routes the RR mask pointer to `(DLSS.Input.Bias.Current.Color.Mask, DLSSD.ResponsivityMask)`
/// according to `mode` (mutually exclusive: `Bias` uses `R8_UNORM`, `Responsivity` uses `R16_FLOAT`).
#[doc(hidden)]
pub fn rr_mask_binding(mode: RrMaskMode, mask_ptr: *mut c_void) -> (*mut c_void, *mut c_void) {
    match mode {
        RrMaskMode::Bias => (mask_ptr, std::ptr::null_mut()),
        RrMaskMode::Responsivity => (std::ptr::null_mut(), mask_ptr),
        RrMaskMode::Off => (std::ptr::null_mut(), std::ptr::null_mut()),
    }
}

const MASK_READ: u32 = 0x40; // D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
#[doc(hidden)]
pub const REACTIVE_MASK_OFFSET: usize = 0xD8;
const MASK_OFFSET: usize = REACTIVE_MASK_OFFSET;
const MASK_STATE: usize = MASK_OFFSET + std::mem::offset_of!(crate::ffx::Resource, state);
const _: () = assert!(MASK_STATE == 0x100);

#[doc(hidden)]
pub const TRANSPARENCY_AND_COMPOSITION_OFFSET: usize = 0x108;
const TRANSPARENCY_MASK_STATE: usize =
    TRANSPARENCY_AND_COMPOSITION_OFFSET + std::mem::offset_of!(crate::ffx::Resource, state);
const _: () = assert!(TRANSPARENCY_MASK_STATE == 0x130);

/// RR and its SR fallback borrow the same title texture. Restore the
/// producer's layout once on drop, including on early returns.
struct RestoreMask<F: Fn(u32, u32)> {
    transition: F,
    before: u32,
}

impl<F: Fn(u32, u32)> Drop for RestoreMask<F> {
    fn drop(&mut self) {
        (self.transition)(MASK_READ, self.before);
    }
}

fn reactive_input<T, F: Fn(u32, u32)>(
    state: Option<u32>,
    placed_alias: bool,
    transition: F,
    input: impl FnOnce() -> Option<T>,
) -> (Option<T>, Option<RestoreMask<F>>) {
    let Some(state) = state else { return (None, None) };
    let Some(before) = crate::ffx::texture_legacy_state(state) else {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(
                state = format_args!("{state:#x}"),
                "DLSS: skipping title reactive mask with unsupported texture state (said once)"
            );
        }
        return (None, None);
    };
    // For a format alias the input path copies into an untracked placed
    // texture in COMMON. The producer layout does not describe that copy.
    let restore = (!placed_alias && before & MASK_READ == 0).then(|| {
        transition(before, MASK_READ);
        RestoreMask { transition, before }
    });
    match input() {
        Some(resource) => (Some(resource), restore),
        None => (None, None),
    }
}

/// `ffxDispatch(context, description)`: on an FSR context the runtime's
/// dispatch ([`crate::fsr::dispatch`]), else DLSS evaluated where the
/// title's list stands.
pub extern "system" fn dispatch(context: *mut *mut c_void, desc: *const u8) -> u32 {
    if context.is_null() || desc.is_null() {
        return FFX_PARAMETER;
    }
    if header_type(desc) != DISPATCH_UPSCALE {
        once_unknown("dispatch", header_type(desc));
        return FFX_UNKNOWN_DESCTYPE;
    }
    // SAFETY: the title's slot, holding what `create_context` wrote.
    let ctx = unsafe { context.read() };
    if ctx.is_null() {
        return FFX_PARAMETER;
    }
    // SAFETY: made by `create_context`, alive until the title destroys it.
    let ctx_ptr = ctx.cast::<Context>();
    let ctx = unsafe { &*ctx_ptr };
    let title_list = read::<usize>(desc, 0x10) as This;
    if ctx.rr && crate::rrraw::state::boot_surfaces() && crate::list::is_deferred_front(title_list) {
        // The title owns one reference while dispatch is recording. Retain a
        // second reference and the descriptor/resource inputs for replay.
        let owned = unsafe {
            std::sync::Arc::increment_strong_count(ctx_ptr);
            std::sync::Arc::from_raw(ctx_ptr)
        };
        // The recognized upscaler description's last word is at 0x1ac.
        let description = unsafe { desc.cast::<[u8; 0x1b0]>().read_unaligned() };
        let mut resources = [0x18, 0x48, 0x78, 0xA8, 0x138, MASK_OFFSET, TRANSPARENCY_AND_COMPOSITION_OFFSET]
            .map(|offset| read::<usize>(desc, offset) as This);
        if reactive_mode() == ReactiveMode::Off && rr_mask_mode() == RrMaskMode::Off {
            resources[5..].fill(std::ptr::null());
        }
        let inputs = crate::dlssfg::TitleFrameInputs::capture();
        let accepted = crate::list::defer_rr_evaluate(title_list, &resources, move |back| {
            let list = crate::list::host_list(back).expect("the submitted RR evaluate has a host list");
            list.hold(Box::new(owned.clone()));
            let result = inputs.replay(|| dispatch_recorded(&owned, description.as_ptr(), back));
            if result != FFX_OK {
                crate::host::fail(format_args!("deferred Beer RR evaluation failed ({result})"));
            }
        });
        return if accepted { FFX_OK } else { FFX_PARAMETER };
    }
    dispatch_recorded(ctx, desc, title_list)
}

fn dispatch_recorded(ctx: &Context, desc: *const u8, title_list: This) -> u32 {
    let _zone = larp_tracy::zone!("upscaler: evaluate");
    // `FfxApiResource`: the resource first, 0x30 bytes each.
    let resource = |offset: usize| read::<usize>(desc, offset) as This;
    let (color, depth, vectors, exposure, out) =
        (resource(0x18), resource(0x48), resource(0x78), resource(0xA8), resource(0x138));
    // The title's FSR reactive mask (`0xD8`) and transparency/composition mask (`0x108`: rain, particles).
    let reactive_mode = reactive_mode();
    let rr_mask_mode = rr_mask_mode();
    let masks_enabled = reactive_mode != ReactiveMode::Off
        || (rr_mask_mode != RrMaskMode::Off && (ctx.rr || asked_upscaler() == DLSS_RR || upscaler() == DLSS_RR));
    let reactive = if masks_enabled { resource(MASK_OFFSET) } else { std::ptr::null_mut() };
    let reactive_state: u32 = read(desc, MASK_STATE);
    let raw_transparency = if masks_enabled {
        resource(TRANSPARENCY_AND_COMPOSITION_OFFSET)
    } else {
        std::ptr::null_mut()
    };
    let transparency = if raw_transparency == reactive { std::ptr::null_mut() } else { raw_transparency };
    let transparency_state: u32 = read(desc, TRANSPARENCY_MASK_STATE);
    let mut jitter: [f32; 2] = [read(desc, 0x168), read(desc, 0x16C)];
    let camera_jitter = jitter;
    // Sanitize non-finite inputs before DLSS evaluation so a single NaN/Inf
    // cannot poison temporal history (pink/white artifact blobs).
    for j in &mut jitter {
        if !j.is_finite() {
            *j = 0.0;
        }
    }
    let title_jitter = jitter;
    if ctx.fsr.is_none() && ctx.xess.is_none() && NGX.get().is_some_and(|ngx| ngx.negate_jitter) {
        jitter = [-jitter[0], -jitter[1]];
    }
    crate::flicker::jitter_offset(jitter);
    let mut scale: [f32; 2] = [read(desc, 0x170), read(desc, 0x174)];
    for s in &mut scale {
        if !s.is_finite() || *s == 0.0 {
            *s = 1.0;
        }
    }
    let render: [u32; 2] = [read(desc, 0x178), read(desc, 0x17C)];
    let upscale: [u32; 2] = [read(desc, 0x180), read(desc, 0x184)];
    let raw_frame_ms: f32 = read(desc, 0x190);
    let frame_ms: f32 = if raw_frame_ms.is_finite() && raw_frame_ms >= 0.0 {
        raw_frame_ms
    } else {
        16.667
    };
    let raw_pre_exposure: f32 = read(desc, 0x194);
    let pre_exposure: f32 = if raw_pre_exposure.is_finite() && raw_pre_exposure > 0.0 {
        raw_pre_exposure
    } else {
        1.0
    };
    let reset_req = RESET_REQ_GEN.load(Relaxed);
    let force_reset = reset_req != 0 && reset_req > RESET_DONE_GEN.load(Ordering::Acquire);
    let boot_raw = if ctx.rr && ctx.fsr.is_none() && ctx.xess.is_none() {
        crate::rrraw::state::boot_frame()
    } else {
        None
    };
    let raw_eval = if boot_raw.is_some() {
        crate::rrraw::state::Eval::STOCK
    } else {
        crate::rrraw::begin_eval(ctx.fsr.is_none() && ctx.xess.is_none())
    };
    let surface_key = boot_raw.filter(|frame| frame.token.knobs.guides)
        .and_then(|_| crate::rrraw::guides::surfaces::capture_key());
    let raw_route = boot_raw.is_some() || raw_eval.raw;
    let mut raw_exit = RawExit::new(raw_eval != crate::rrraw::state::Eval::STOCK, crate::rrraw::evaluated);
    raw_exit.boot = boot_raw;
    let raw_reset = boot_raw.is_some() && crate::rrraw::state::boot_eval_reset();
    let reset = read::<u8>(desc, 0x198) != 0 || force_reset || raw_eval.reset || raw_reset;
    let dispatch_flags: u32 = read(desc, 0x1AC);
    if dispatch_flags != 0 && ctx.fsr.is_none() && ctx.xess.is_none() {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(flags = format_args!("{dispatch_flags:#x}"), "DLSS: a dispatch has FidelityFX flags DLSS has no input for (said once)");
        }
    }
    for (i, v) in render.iter().chain(&upscale).enumerate() {
        SIZES[i].store(*v, Relaxed);
    }
    {
        let mut j = JITTER.lock().unwrap_or_else(|e| e.into_inner());
        let j = j.get_or_insert([f32::MAX, f32::MIN, f32::MAX, f32::MIN]);
        *j = [j[0].min(jitter[0]), j[1].max(jitter[0]), j[2].min(jitter[1]), j[3].max(jitter[1])];
    }
    {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            let drv = crate::host::host()
                .and_then(|h| h.nvidia_driver_version())
                .map(|v| format!("{}.{:02}", v / 100, v % 100));
            let rr_preset = NGX.get().map(|n| preset_name(current_preset(n, true)));
            tracing::info!(
                render = format_args!("{}x{}", render[0], render[1]),
                upscale = format_args!("{}x{}", upscale[0], upscale[1]),
                jitter = format_args!("{} {}", jitter[0], jitter[1]),
                motion_scale = format_args!("{} {}", scale[0], scale[1]),
                frame_ms,
                pre_exposure,
                reset,
                exposure_given = !exposure.is_null(),
                reactive_given = !reactive.is_null(),
                transparency_given = !transparency.is_null(),
                driver_version = ?drv,
                rr_preset = ?rr_preset,
                upscaler = if ctx.fsr.is_some() {
                    "FSR"
                } else if ctx.xess.is_some() {
                    "XeSS"
                } else if ctx.rr || upscaler() == DLSS_RR {
                    "DLSS-RR"
                } else {
                    "DLSS"
                },
                "upscaler: the title's first upscaler dispatch"
            );
        }
    }
    #[cfg(feature = "diagnostics")]
    asked(
        Asked {
            resources: [color, depth, vectors, exposure, out].map(|r| r as usize),
            sizes: [render[0], render[1], upscale[0], upscale[1]],
            reset,
            sound: [pre_exposure.is_finite() && pre_exposure > 0.0, frame_ms.is_finite() && frame_ms > 0.0],
        },
        pre_exposure,
        frame_ms,
    );
    record_dispatched_sizes(render, upscale);
    crate::list::with_state(title_list, |list, _| crate::barriers::flush(list));
    if let Some(fsr) = &ctx.fsr {
        return crate::fsr::dispatch(fsr, ctx.flags, desc, title_list, if force_reset { reset_req } else { 0 });
    }
    if let Some(xess) = &ctx.xess {
        let mut code = FFX_ERROR;
        let mut ran = false;
        crate::list::with_state(title_list, |list, state| {
            ran = true;
            let asked = crate::xess::Dispatch {
                color,
                depth,
                vectors,
                exposure,
                output: out,
                jitter,
                vectors_scale: scale,
                render,
                upscale,
                pre_exposure,
                reset,
            };
            if crate::xess::dispatch(xess, list, state, &asked).is_err() {
                return;
            }
            code = FFX_OK;
            crate::dlssfg::dispatched(
                list,
                title_list,
                &crate::dlssfg::Dispatched {
                    depth,
                    vectors,
                    render,
                    upscale,
                    vectors_scale: scale,
                    jitter,
                    reset,
                    planes: [read(desc, 0x19C), read(desc, 0x1A0)],
                    fov: read(desc, 0x1A4),
                    depth_inverted: ctx.flags & FFX_DEPTH_INVERTED != 0,
                    vectors_jittered: ctx.flags & FFX_MV_JITTERED != 0,
                    vectors_at_output: ctx.flags & FFX_DISPLAY_RESOLUTION_MV != 0,
                    synced_view: None,
                },
            );
            if let Some(out_raw) = output(list, out) {
                let target = crate::sharpen::prepare(list, out_raw, upscale, ctx.flags & FFX_HDR != 0, false);
                crate::sharpen::record(list, state, target);
            }
            if crate::mv_flicker::enabled() {
                let in_res = crate::resource::host_resource(color);
                let out_res = output_resource(list, out);
                crate::mv_flicker::inspect_hdr(
                    list,
                    state,
                    in_res,
                    out_res,
                    render,
                    upscale,
                    ctx.flags & FFX_HDR != 0,
                );
            }
        });
        if !ran {
            SKIPPED.fetch_add(1, Relaxed);
        }
        if code == FFX_OK {
            EVALUATED.fetch_add(1, Relaxed);
            if reset {
                RESETS.fetch_add(1, Relaxed);
                if force_reset {
                    note_reset_done(reset_req);
                }
            }
        } else {
            FAILED.fetch_add(1, Relaxed);
            crate::dlssfg::missed_upscale(ran.then_some(title_list));
        }
        return code;
    }
    let Some(ngx) = NGX.get() else {
        crate::list::with_state(title_list, |_, _| crate::dlssfg::missed_upscale(Some(title_list)));
        return FFX_ERROR;
    };
    let dispatch = ctx.dispatches.fetch_add(1, Relaxed).wrapping_add(1);
    let paused = pause(&ctx.last_dispatch_us, crate::host::now_us());
    if let Some(gap_us) = paused
        && PAUSES.fetch_add(1, Relaxed) < 8
    {
        tracing::info!(
            dispatch,
            gap_ms = gap_us / 1000,
            "DLSS: history restarted after a pause over a second between dispatches (said 8 times at most)"
        );
    }
    let reset = reset || paused.is_some();
    let mut code = FFX_ERROR;
    let mut ran = false;
    let (title_depth, title_vectors) = (depth, vectors);
    let planes: [f32; 2] = [read(desc, 0x19C), read(desc, 0x1A0)];
    let fov: f32 = read(desc, 0x1A4);
    let depth_inverted = ctx.flags & FFX_DEPTH_INVERTED != 0;
    let mut idle_sr = None;
    let mut idle_rr = None;
    crate::list::with_state(title_list, |list, state| {
        ran = true;
        let wants_synced = crate::dlssfg::wants_synced_camera();
        let view_of = |camera: &crate::rrraw::hit::Camera| {
            crate::dlssfg::View::synced(camera, planes, fov, render, depth_inverted, camera_jitter)
        };
        // Retire this recording's resolve captures on every stock DLSS
        // dispatch, including skipped upscales, so a later dispatch cannot reuse them.
        let stock_view = if wants_synced && boot_raw.is_none() {
            crate::rrhit::take_fg_camera(list, crate::resource::host_resource(title_depth), view_of)
        } else {
            None
        };
        let color_res = input_resource(list, color);
        let found = (color_res.map(ID3D12Resource::as_raw), input(list, depth), input(list, vectors), output(list, out));
        let (Some(color), Some(depth), Some(vectors), Some(out)) = found else {
            SKIPPED.fetch_add(1, Relaxed);
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(
                    colour = found.0.is_some(),
                    depth = found.1.is_some(),
                    motion_vectors = found.2.is_some(),
                    output = found.3.is_some(),
                    "DLSS: a dispatch recorded nothing; a resource the title named has no host copy (false), and the \
                     output keeps what it had (said once; counted)"
                );
            }
            return;
        };
        let exposure = input(list, exposure);
        if exposure.is_none() {
            NO_EXPOSURE.fetch_add(1, Relaxed);
        }
        list.mark_work();
        reap_completed_leases(crate::frame::current(), crate::host::submissions());
        if RESET_REQUEST.load(Relaxed) != 0 {
            let asked_now = asked_for();
            let asked_u = upscaler_of(asked_now);
            let wrong_upscaler = asked_u == OWN || (asked_u == DLSS_RR) != ctx.rr;
            let wrong_scale = expected_render_for_asked(asked_now, upscale)
                .is_some_and(|expected| expected != ctx.max_render && expected != render);
            if wrong_upscaler || wrong_scale {
                note_boot_mismatch(asked_now);
            }
        }
        let raw = list.list.as_raw();
        let wanted_render = [ctx.max_render[0].max(render[0]), ctx.max_render[1].max(render[1])];
        let active_rr = upscaler() == DLSS_RR && asked_upscaler() == DLSS_RR;
        if active_rr {
            if !crate::gbuffer::watching() {
                crate::gbuffer::watch(true);
                crate::rrdecode::prepare();
            }
        } else {
            if let Some(old_rr) = detach_idle_rr(&ctx.rr_feature, true, true, 0) {
                retire_feature(old_rr);
            }
            if crate::gbuffer::watching() {
                teardown_rr_globals();
            }
        }
        if RR_BROKEN.load(Relaxed)
            && let Some(old_rr) = detach_idle_rr(&ctx.rr_feature, true, true, 0)
        {
            retire_feature(old_rr);
        }
        if reset {
            clear_rr_camera();
            // Drop any stale hit-distance snapshot across cold-load / reload / scene cut if not captured this frame.
            if !crate::rrhit::has_fresh() {
                crate::rrhit::invalidate();
            }
        }
        let raw_depth = boot_raw.and_then(|_| input_resource(list, title_depth));
        let trace_camera = boot_raw.zip(raw_depth).and_then(|(frame, depth)| {
            crate::rrraw::boot_trace_camera(frame, depth, render, title_jitter)
        });
        let synced_view = if wants_synced && boot_raw.is_some() {
            trace_camera.as_ref().and_then(view_of)
        } else {
            stock_view
        };
        let raw_matrices = boot_raw.map(|_| {
            let mut hint = None;
            let mut viewport_matrices = || {
                *hint.get_or_insert_with(|| crate::dlssfg::camera_matrices(planes, fov, depth_inverted))
            };
            trace_camera
                .and_then(|camera| {
                    note_raw_camera_origin(&camera, || viewport_matrices().map(|matrices| matrices[0]));
                    raw_trace_camera_matrices(camera, render, planes, fov, depth_inverted)
                })
                .or_else(viewport_matrices)
                .ok_or(RR_NO_CAMERA)
        });
        let rr_inputs = active_rr.then(|| rr_inputs([render, upscale], planes, fov, depth_inverted, raw_matrices, (title_vectors as usize, title_depth as usize)));
        let rr_reason = rr_inputs.as_ref().and_then(|inputs| inputs.as_ref().err().copied());
        let rr_inputs = rr_inputs.and_then(Result::ok);
        let guide_sizes = rr_inputs
            .as_ref()
            .map(|(guides, _)| {
                guides.targets.map(|t| {
                    (!t.is_null())
                        .then(|| crate::resource::host_resource(t))
                        .flatten()
                        .map(|target| {
                            // SAFETY: read-only desc query on a live host resource; `input_resource`
                            // (`list::uses` + alias resolution) runs strictly after `plan_rr_guides` succeeds.
                            let desc = unsafe { target.GetDesc() };
                            [desc.Width, u64::from(desc.Height)]
                        })
                })
            })
            .unwrap_or([None; 3]);
        let fail_rr = |why: &'static str, result: Option<u32>| {
            if raw_route {
                raw_rr_failed(why, result);
            }
            if latch_rr_broken(raw_route, &RR_BROKEN, &RR_EVER_BROKEN) {
                tracing::warn!(
                    active = ?render,
                    create = ?wanted_render,
                    output = ?upscale,
                    guides = ?guide_sizes,
                    ngx = ?result.map(result_text),
                    "{}", rr_broke_message(why)
                );
            }
        };
        let guides_fit = rr_inputs.is_some() && crate::gbuffer::guides_cover(guide_sizes, render);
        if rr_inputs.is_some() && !guides_fit {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(active = ?render, create = ?wanted_render, output = ?upscale, guides = ?guide_sizes,
                "DLSS Ray Reconstruction: a guide is missing or smaller than the scene; using Super Resolution");
            }
        }
        crate::cardzones::own(list, "layer: upscaler (DLSS)");
        let wanted_quality = sr_quality(render, upscale);
        let sr_preset = effective_sr_preset(current_preset(ngx, false), wanted_quality);
        let sr_mask = reactive_mode.binds(false, sr_preset);
        let rr_mask = active_rr && guides_fit && rr_mask_mode != RrMaskMode::Off;
        let rr_sanitize = active_rr && guides_fit && rr_sanitize_color();
        let sr_auto_exposure = sr_preset == PRESET_L;
        let wants_mask = sr_mask || rr_mask;
        // Keep `reactive` (0xD8) and `transparency_and_composition` (0x108) readable in
        // `NON_PIXEL_SHADER_RESOURCE`, and restore via RAII.
        let reactive_valid = (wants_mask && !reactive.is_null() && crate::resource::host_side(reactive).is_some())
            .then_some(reactive_state);
        let reactive_alias = reactive_valid.and_then(|_| crate::resource::alias_of(reactive));
        let (reactive_tex, restore_reactive) = reactive_input(
            reactive_valid,
            reactive_alias.is_some(),
            |from, to| crate::barriers::title_transition(list, reactive as usize, u32::MAX, from, to),
            || resolved_input(list, reactive, reactive_alias),
        );
        let transparency_valid =
            (wants_mask && !transparency.is_null() && crate::resource::host_side(transparency).is_some())
                .then_some(transparency_state);
        let transparency_alias = transparency_valid.and_then(|_| crate::resource::alias_of(transparency));
        let (transparency_tex, restore_transparency) = reactive_input(
            transparency_valid,
            transparency_alias.is_some(),
            |from, to| crate::barriers::title_transition(list, transparency as usize, u32::MAX, from, to),
            || resolved_input(list, transparency, transparency_alias),
        );
        crate::barriers::flush(list);
        let sr_mask_ptr = if sr_mask {
            mask_combine::record(list, state, reactive_tex, transparency_tex, render, wanted_render)
        } else {
            None
        };
        let rr_mask_fmt = match rr_mask_mode {
            RrMaskMode::Bias => Some(mask_combine::RrMaskFormat::BiasR8Unorm),
            RrMaskMode::Responsivity => Some(mask_combine::RrMaskFormat::ResponsivityR16Float),
            RrMaskMode::Off => None,
        };
        let rr_prep = if active_rr && guides_fit && (rr_mask_fmt.is_some() || rr_sanitize) {
            mask_combine::record_rr(
                list,
                state,
                reactive_tex,
                transparency_tex,
                color_res.expect("color_res verified above"),
                rr_mask_fmt,
                rr_sanitize,
                render,
                wanted_render,
            )
        } else {
            mask_combine::RrPrep { mask: None, color: None }
        };
        let rr_mask_ptr = rr_prep.mask.unwrap_or(std::ptr::null_mut());
        let rr_color = rr_prep.color.unwrap_or(color);
        let mask_for = |rr: bool| {
            if rr {
                rr_mask_ptr
            } else {
                sr_mask_ptr.unwrap_or(std::ptr::null_mut())
            }
        };
        let exposure_for = |rr: bool| {
            let (_, bind_tex) = resolve_exposure_contract(
                rr,
                ctx.flags & FFX_AUTO_EXPOSURE != 0,
                exposure.is_some(),
                sr_auto_exposure,
            );
            if bind_tex { exposure.unwrap_or(std::ptr::null_mut()) } else { std::ptr::null_mut() }
        };
        let restore_mask = (restore_reactive, restore_transparency);
        {
            static GIVEN_SR: AtomicBool = AtomicBool::new(false);
            if sr_mask_ptr.is_some() && !GIVEN_SR.swap(true, Relaxed) {
                tracing::info!(
                    reactive = reactive_tex.is_some(),
                    transparency = transparency_tex.is_some(),
                    ?reactive_mode,
                    "DLSS: binary reactive/transparency mask bound to DLSS.Input.Bias.Current.Color.Mask (LARP_DLSS_REACTIVE)"
                );
            }
            static GIVEN_RR: AtomicBool = AtomicBool::new(false);
            if active_rr && (rr_prep.mask.is_some() || rr_prep.color.is_some()) && !GIVEN_RR.swap(true, Relaxed) {
                tracing::info!(
                    reactive = reactive_tex.is_some(),
                    transparency = transparency_tex.is_some(),
                    ?rr_mask_mode,
                    rr_mask_bound = rr_prep.mask.is_some(),
                    rr_color_sanitized = rr_prep.color.is_some(),
                    "DLSS Ray Reconstruction: continuous RR mask + HDR firefly guard active (LARP_DLSS_RR_MASK / LARP_RR_SANITIZE_COLOR)"
                );
            }
        }
        let guide_plan = match rr_inputs.as_ref().filter(|_| guides_fit) {
            Some((guides, _)) => plan_rr_guides(list, guides.targets),
            None => Ok(GuidePlan::default()),
        };
        let try_rr = active_rr && guides_fit && guide_plan.is_ok();
        let rr_host_textures = (try_rr)
            .then(|| rr_inputs.as_ref().map(|(guides, _)| guides.targets.map(|t| input_resource(list, t))))
            .flatten();
        let rr_why = active_rr
            .then(|| {
                rr_reason.or_else(|| {
                    if guides_fit {
                        guide_plan.is_err().then_some(RR_GUIDE_UNDEFINED)
                    } else {
                        Some("a guide is missing or smaller than the scene")
                    }
                })
            })
            .flatten();
        let mut rr_decode_why: Option<&'static str> = None;
        let mut raw_hit_recorded = false;
        let sharpened = crate::sharpen::prepare(list, out, upscale, ctx.flags & FFX_HDR != 0, true);
        let evaluated = sharpened.evaluate(list, |ngx_out| evaluate_with_sr_fallback(try_rr, |rr| {
            let wanted_preset = current_preset(ngx, rr);
            let (feature, old, recreate) = {
                let mut slot = feature_slot(rr, &ctx.feature, &ctx.rr_feature)
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                if rr {
                    slot.idle.frames = 0;
                } else {
                    sr_dispatched(&mut slot, dispatch);
                }
                let (auto_exposure, _) = resolve_exposure_contract(
                    rr,
                    ctx.flags & FFX_AUTO_EXPOSURE != 0,
                    exposure.is_some(),
                    sr_auto_exposure,
                );
                let size_ok = |made: [u32; 2], asked: [u32; 2]| {
                    if rr {
                        made == asked
                    } else {
                        asked[0] <= made[0] && asked[1] <= made[1]
                    }
                };
                let matches_feature = |f: &Feature| {
                    f.output == upscale
                        && size_ok(f.render, if rr { wanted_render } else { render })
                        && (f.auto_exposure || !auto_exposure)
                        && f.preset == wanted_preset
                        && feature_quality_compatible(f.quality, wanted_quality)
                };
                let fits = slot.feature.as_ref().is_some_and(|f| matches_feature(f));
                let asked = (wanted_render, upscale, auto_exposure, wanted_preset, wanted_quality);
                if fits {
                    (slot.feature.clone(), None, None)
                } else if slot.refused == Some(asked) {
                    (None, slot.feature.take(), None)
                } else {
                    if !rr && sr_still_draining(&slot.idle.draining, dispatch) {
                        // Continue evaluating the draining SR feature while its prior submission
                        // fence completes so `hand_off_sr` never emits un-upscaled `None` frames.
                        let draining_sr = slot
                            .idle
                            .draining
                            .as_ref()
                            .and_then(|(weak, _)| weak.upgrade())
                            .filter(|f| matches_feature(f));
                        return draining_sr.and_then(|feature| {
                            drop(slot);
                            hold_feature_on_list(list, feature.clone());
                            let map = Map { params: feature.params as *mut Params, layout: ngx.layout };
                            crate::cardzones::own(list, CARD_UPSCALING);
                            let (result, reset_eval) = {
                                let _held = lock();
                                let reset_eval = feature.history.needs_reset(dispatch, reset);
                                map.set_resource(c"Color", color);
                                map.set_resource(c"Output", ngx_out);
                                map.set_resource(c"Depth", depth);
                                map.set_resource(c"MotionVectors", vectors);
                                map.set_resource(c"ExposureTexture", exposure_for(false));
                                map.set_resource(c"DLSS.Input.Bias.Current.Color.Mask", mask_for(false));
                                map.set_f32(c"Jitter.Offset.X", jitter[0]);
                                map.set_f32(c"Jitter.Offset.Y", jitter[1]);
                                map.set_f32(c"MV.Scale.X", if scale[0] == 0.0 { 1.0 } else { scale[0] });
                                map.set_f32(c"MV.Scale.Y", if scale[1] == 0.0 { 1.0 } else { scale[1] });
                                map.set_i32(c"Reset", i32::from(reset_eval));
                                map.set_f32(c"Sharpness", 0.0);
                                map.set_u32(c"DLSS.Render.Subrect.Dimensions.Width", render[0]);
                                map.set_u32(c"DLSS.Render.Subrect.Dimensions.Height", render[1]);
                                map.set_f32(c"DLSS.Pre.Exposure", if pre_exposure == 0.0 { 1.0 } else { pre_exposure });
                                map.set_f32(c"DLSS.Exposure.Scale", 1.0);
                                map.set_f32(c"FrameTimeDeltaInMsec", frame_ms);
                                let result = list.foreign(|| unsafe {
                                    (ngx.evaluate)(raw, feature.handle as *const c_void, map.params, std::ptr::null())
                                });
                                feature.history.evaluated(dispatch, result);
                                (result, reset_eval)
                            };
                            state.after_foreign(list);
                            if succeeded(result) {
                                Some((false, reset_eval))
                            } else {
                                once_failed("evaluating", result);
                                None
                            }
                        });
                    }
                    if rr
                        && sr_idle_release_on()
                        && sr_hand_off_on_rr_create(&SR_BACKOFF, vram_tight_for(render, upscale, dedicated_mib()), sr_room_now(render, upscale))
                    {
                        let mut sr_slot = ctx.feature.lock().unwrap_or_else(|e| e.into_inner());
                        let sr = &mut *sr_slot;
                        let handoff = hand_off_sr(&mut sr.feature, &mut sr.idle.draining, dispatch);
                        let (taken, waiting) = match handoff {
                            SrHandoff::Clear(taken) => (taken, false),
                            SrHandoff::Draining(taken) => (taken, true),
                        };
                        if let Some(old_sr) = &taken {
                            sr_slot.idle.frames = 0;
                            sr_slot.idle.released = true;
                            old_sr.idle_release.store(true, Relaxed);
                        }
                        drop(sr_slot);
                        if let Some(old_sr) = taken {
                            retire_feature(old_sr);
                        }
                        if waiting {
                            sr_drain_notice();
                            return None;
                        }
                    }
                    if rr && near_native(render, upscale) {
                        static WARNED_NATIVE_RR: AtomicBool = AtomicBool::new(false);
                        if !WARNED_NATIVE_RR.swap(true, Relaxed) {
                            let dedicated_mib = dedicated_mib();
                            if vram_tight_for(render, upscale, dedicated_mib) {
                                tracing::warn!(
                                    render = ?render,
                                    output = ?upscale,
                                    dedicated_mib,
                                    "DLSS Ray Reconstruction: Native (DLAA) mode allocates ~1.5-2 GiB of RR scratch VRAM; if FPS drops on <=16 GiB cards, switch RR mode to Quality or Balanced"
                                );
                            }
                        }
                    }
                    crate::cardzones::own(list, CARD_UPSCALING);
                    let made = {
                        let rr_create = rr.then(|| RrCreateInputs {
                            render,
                            reactive_bound: !mask_for(true).is_null(),
                            sampler_scale: render_scale(),
                        });
                        let _held = lock();
                        list.foreign(|| make_feature(ngx, ctx, raw, wanted_render, upscale, wanted_quality, auto_exposure, rr_create))
                    };
                    state.after_foreign(list);
                    let feature = match made {
                        Ok(feature) => Some(Arc::new(feature)),
                        Err((why, result)) => {
                            if rr {
                                fail_rr(why, Some(result));
                            } else {
                                once_failed(why, result);
                            }
                            None
                        }
                    };
                    let (old, recreate) = install(&mut slot, rr, asked, feature.clone(), &SR_BACKOFF, Instant::now);
                    (feature, old, recreate)
                }
            };
            if let Some(old) = old {
                retire_feature(old);
            }
            if let Some(recreate) = recreate {
                sr_recreate_notice(recreate);
            }
            let feature = feature?;
            hold_feature_on_list(list, feature.clone());
            let guides = if rr {
                let (guides, camera) = rr_inputs.as_ref()?;
                let resolved_guides = rr_host_textures?.map(|t| t.inspect(|tex| list.keep(*tex)));
                let [Some(albedo), Some(normals), Some(specular)] = resolved_guides else {
                    return None;
                };
                // Transition non-aliased G-buffer guide inputs into SHADER_RESOURCE before
                // `rrdecode::record()` reads them as compute SRVs, and restore their exact
                // prior layout via RAII immediately after decode.
                let _restore_guides = transition_rr_guides(list, guide_plan.as_ref().ok()?);
                let decoded = crate::rrdecode::record(
                    list,
                    [albedo, normals, specular],
                    guides.albedo_srgb,
                    render,
                    input_resource(list, title_depth),
                    planes,
                    depth_inverted,
                    camera,
                );
                drop(_restore_guides);
                match decoded {
                    Ok((outputs, _)) if raw_route => {
                        let targets = crate::rrraw::guides::Targets {
                            specular: &outputs.specular,
                            normals: &outputs.normal_roughness,
                            hit: &outputs.hit_distance,
                        };
                        let has_hit = if let Some(frame) = boot_raw {
                            let result = (|| {
                                let depth = raw_depth.ok_or("the raw evaluate has no scene depth")?;
                                let trace = crate::rrraw::boot_hit_trace(
                                    frame, depth, render,
                                    trace_camera.unwrap_or_else(|| crate::rrraw::hit::Camera::from_lh(*camera)),
                                )?;
                                crate::rrraw::record_surface_chain(
                                    list, &trace, depth, &outputs.albedo, targets, title_jitter, frame.token, surface_key,
                                )
                            })();
                            if let Err(why) = result {
                                crate::rrraw::state::boot_refused(frame, why);
                                raw_rr_failed(why, None);
                                state.after_foreign(list);
                                return None;
                            }
                            true
                        } else {
                            crate::rrraw::guide_hit(
                                list, input_resource(list, title_depth), &outputs.albedo, targets, render, title_jitter,
                            )
                        };
                        raw_hit_recorded = has_hit;
                        Some((outputs, has_hit))
                    }
                    Ok(outputs) => Some(outputs),
                    Err(err) => {
                        handle_rrdecode_error(
                            err,
                            |why| fail_rr(why, None),
                            |why| rr_decode_why = Some(why),
                        );
                        state.after_foreign(list);
                        return None;
                    }
                }
            } else {
                None
            };
            let map = Map { params: feature.params as *mut Params, layout: ngx.layout };
            crate::cardzones::own(list, CARD_UPSCALING);
            let (result, reset) = {
                let _held = lock();
                if feature.history.skipped(dispatch) && !reset {
                    // Said for the first few: a release build counts resets nowhere else.
                    static SAID: AtomicU64 = AtomicU64::new(0);
                    if SAID.fetch_add(1, Relaxed) < 3 {
                        tracing::info!(
                            dispatch,
                            "DLSS: history restarted, the upscaler did not get the dispatch before this one (said 3 times at most)"
                        );
                    }
                }
                let reset = feature.history.needs_reset(dispatch, reset);
                if let (Some((outputs, has_hit)), Some((_, camera))) = (&guides, &rr_inputs) {
                    let mut kept = feature.camera.lock().unwrap_or_else(|e| e.into_inner());
                    *kept = if rr_camera_rh() { apply_rr_camera_rh(*camera) } else { *camera };
                    bind_rr_guide_params(
                        &map,
                        [outputs.albedo.as_raw(), outputs.specular.as_raw(), outputs.normal_roughness.as_raw()],
                        outputs.hit_distance.as_raw(),
                        raw_route || crate::rrhit::wanted(),
                        *has_hit,
                        &*kept,
                    );
                }
                map.set_resource(c"Color", if rr { rr_color } else { color });
                map.set_resource(c"Output", ngx_out);
                map.set_resource(c"Depth", depth);
                map.set_resource(c"MotionVectors", vectors);
                map.set_resource(c"ExposureTexture", exposure_for(rr));
                if rr {
                    let (bias_ptr, resp_ptr) = rr_mask_binding(rr_mask_mode, rr_mask_ptr);
                    map.set_resource(c"DLSS.Input.Bias.Current.Color.Mask", bias_ptr);
                    map.set_resource(c"DLSSD.ResponsivityMask", resp_ptr);
                } else {
                    map.set_resource(c"DLSS.Input.Bias.Current.Color.Mask", mask_for(false));
                }
                map.set_f32(c"Jitter.Offset.X", jitter[0]);
                map.set_f32(c"Jitter.Offset.Y", jitter[1]);
                map.set_f32(c"MV.Scale.X", if scale[0] == 0.0 { 1.0 } else { scale[0] });
                map.set_f32(c"MV.Scale.Y", if scale[1] == 0.0 { 1.0 } else { scale[1] });
                map.set_i32(c"Reset", i32::from(reset));
                map.set_f32(c"Sharpness", 0.0);
                map.set_u32(c"DLSS.Render.Subrect.Dimensions.Width", render[0]);
                map.set_u32(c"DLSS.Render.Subrect.Dimensions.Height", render[1]);
                map.set_f32(c"DLSS.Pre.Exposure", if pre_exposure == 0.0 { 1.0 } else { pre_exposure });
                map.set_f32(c"DLSS.Exposure.Scale", 1.0);
                map.set_f32(c"FrameTimeDeltaInMsec", frame_ms);
                // SAFETY: an open host list, a live feature and its map.
                let result = list.foreign(|| unsafe { (ngx.evaluate)(raw, feature.handle as *const c_void, map.params, std::ptr::null()) });
                feature.history.evaluated(dispatch, result);
                (result, reset)
            };
            // Restore title recording state before a possible SR retry.
            state.after_foreign(list);
            if succeeded(result) {
                Some((rr, reset))
            } else {
                if rr {
                    fail_rr("DLSSD evaluation failed", Some(result));
                } else {
                    once_failed("evaluating", result);
                }
                None
            }
        }, || {
            // SAFETY: a device status query. Order any partial RR UAV writes before SR.
            let healthy = crate::host::host().is_some_and(|host| unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
            if healthy {
                crate::barriers::compute_uav(list);
            }
            healthy
        }));
        let rr_why = rr_why.or(rr_decode_why);
        if active_rr && (rr_why.is_some() || evaluated.is_some_and(|(rr, _)| rr)) {
            rr_fell_back(rr_why);
        }
        // Restore the reactive mask to the title's state before sharpening/FG.
        drop(restore_mask);
        crate::flicker::upscaled(active_rr, evaluated.map(|(rr, _)| rr), rr_why);
        crate::rr_sun::upscaled(evaluated.is_some_and(|(rr, _)| rr));
        let reconstructed = evaluated.map(|(rr, _)| rr);
        if let Some(frame) = raw_exit.boot.take() {
            list.after_signal(move |fence| {
                let submitted = fence.queue == crate::queues::GRAPHICS && fence.value != u64::MAX;
                crate::rrraw::state::boot_evaluated(frame, raw_hit_recorded && submitted, reconstructed == Some(true) && submitted, submitted);
            });
        }
        let raw_result = if raw_eval.raw { reconstructed.map(|rr| rr && raw_hit_recorded) } else { reconstructed };
        let counts_as_fallback = raw_exit.report(raw_result);
        if let Some((rr, reset)) = evaluated {
            if active_rr && (rr || counts_as_fallback) {
                note_rr_evaluated(rr);
            }
            if rr {
                let room = sr_room_now(render, upscale);
                idle_sr = detach_idle_sr(&ctx.feature, &SR_BACKOFF, sr_idle_release_on(), room, dispatch)
                    .map(|(feature, idle_frames)| (feature, idle_frames, room == SrRoom::Pressed));
            } else {
                idle_rr = detach_idle_rr(
                    &ctx.rr_feature,
                    sr_idle_release_on(),
                    !active_rr || RR_BROKEN.load(Relaxed),
                    rr_idle_grace(vram_tight_for(render, upscale, dedicated_mib())),
                );
            }
            EVALUATED.fetch_add(1, Relaxed);
            RECONSTRUCTED.fetch_add(u64::from(rr), Relaxed);
            RESETS.fetch_add(u64::from(reset), Relaxed);
            if reset && force_reset {
                note_reset_done(reset_req);
            }
            code = FFX_OK;
            crate::sharpen::record(list, state, sharpened);
            if crate::mv_flicker::enabled() {
                // SAFETY: `out` is the host texture of the title's output, live through this call.
                let out_res = unsafe { ID3D12Resource::from_raw_borrowed(&out) };
                crate::mv_flicker::inspect_hdr(
                    list,
                    state,
                    color_res,
                    out_res.as_deref(),
                    render,
                    upscale,
                    ctx.flags & FFX_HDR != 0,
                );
            }
            if wants_synced {
                crate::dlssfg::note_synced_camera(synced_view.is_some());
            }
            // The frame's depth, motion vectors and camera, for the frame
            // generated at its present.
            crate::dlssfg::dispatched(
                list,
                title_list,
                &crate::dlssfg::Dispatched {
                    depth: title_depth,
                    vectors: title_vectors,
                    render,
                    upscale,
                    vectors_scale: scale,
                    jitter,
                    reset,
                    planes: [read(desc, 0x19C), read(desc, 0x1A0)],
                    fov: read(desc, 0x1A4),
                    depth_inverted: ctx.flags & FFX_DEPTH_INVERTED != 0,
                    vectors_jittered: ctx.flags & FFX_MV_JITTERED != 0,
                    vectors_at_output: ctx.flags & FFX_DISPLAY_RESOLUTION_MV != 0,
                    synced_view,
                },
            );
        }
        crate::cardzones::own(list, crate::cardzones::AFTER_UPSCALER);
    });
    if let Some((feature, idle_frames, card_past_target)) = idle_sr {
        retire_idle_sr(feature, idle_frames, card_past_target);
    }
    if let Some(rr_feat) = idle_rr {
        tracing::info!(
            render = format_args!("{}x{}", rr_feat.render[0], rr_feat.render[1]),
            output = format_args!("{}x{}", rr_feat.output[0], rr_feat.output[1]),
            "DLSS: Ray Reconstruction feature idle under Super Resolution; released after in-flight submissions finish"
        );
        retire_feature(rr_feat);
    }
    if !ran {
        SKIPPED.fetch_add(1, Relaxed);
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(
                list = format_args!("{:#x}", title_list as usize),
                "DLSS: a dispatch recorded nothing; the list the title named has no host list, and the output keeps \
                 what it had (said once; counted)"
            );
        }
    }
    drop(raw_exit);
    if code != FFX_OK {
        crate::dlssfg::missed_upscale(ran.then_some(title_list));
    }
    code
}

struct RestoreGuideBarriers<'a> {
    list: &'a crate::host::HostList,
    back: Vec<crate::barriers::Texture>,
}

impl Drop for RestoreGuideBarriers<'_> {
    fn drop(&mut self) {
        if !self.back.is_empty() {
            crate::barriers::record_textures7(&self.list.list7, &self.back);
        }
    }
}

const GUIDE_SAMPLED_SUB: [u32; 6] = [0, 0, 0, 0, 0, 0];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GuideUndefined {
    slot: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GuideStep {
    at: usize,
    before: u32,
}

fn plan_guide_steps(guides: &[Option<(usize, bool, Option<u32>)>]) -> Result<Vec<GuideStep>, GuideUndefined> {
    let mut steps: Vec<GuideStep> = Vec::with_capacity(guides.len());
    let mut seen: Vec<usize> = Vec::with_capacity(guides.len());
    for (at, guide) in guides.iter().enumerate() {
        let Some((resource, placed_alias, layout)) = *guide else { continue };
        if placed_alias {
            continue;
        }
        let Some(before) = layout else { continue };
        if before == crate::barriers::LAYOUT_UNDEFINED {
            return Err(GuideUndefined { slot: at });
        }
        if seen.contains(&resource) {
            continue;
        }
        seen.push(resource);
        steps.push(GuideStep { at, before });
    }
    Ok(steps)
}

#[derive(Default)]
struct GuidePlan {
    textures: Vec<(ID3D12Resource, u32)>,
}

fn plan_rr_guides(list: &crate::host::HostList, targets: [This; 3]) -> Result<GuidePlan, GuideUndefined> {
    crate::gbuffer::guides_planned();
    let copies = targets.map(|target| {
        if target.is_null() {
            return None;
        }
        let placed_alias = crate::resource::alias_of(target).is_some();
        let copy = crate::resource::host_copy(target)?;
        let layout = list.guide_layout_of_now(&copy, 0);
        Some((copy, placed_alias, layout))
    });
    let keys = copies
        .each_ref()
        .map(|c| c.as_ref().map(|(copy, alias, layout)| (copy.texture.as_raw() as usize, *alias, *layout)));
    let steps = plan_guide_steps(&keys).inspect_err(|undefined| {
        static SEEN: AtomicU64 = AtomicU64::new(0);
        let seen = SEEN.fetch_add(1, Relaxed);
        if seen < 8 || seen.is_power_of_two() {
            let (placed_alias, pooled, layout) = copies[undefined.slot]
                .as_ref()
                .map_or((false, false, None), |(copy, alias, layout)| (*alias, copy.pooled(), *layout));
            tracing::warn!(
                slot = undefined.slot,
                placed_alias,
                pooled,
                ?layout,
                seen = seen + 1,
                "DLSS Ray Reconstruction: guide (0 albedo, 1 normals, 2 specular) has no defined layout"
            );
        }
    })?;
    let textures = steps
        .into_iter()
        .filter_map(|step| copies[step.at].as_ref().map(|(copy, _, _)| (copy.texture.clone(), step.before)))
        .collect();
    Ok(GuidePlan { textures })
}

fn guide_barriers(plan: &GuidePlan) -> (Vec<crate::barriers::Texture>, Vec<crate::barriers::Texture>) {
    plan.textures
        .iter()
        .map(|(texture, before)| {
            let [enter, leave] =
                crate::barriers::around(texture, GUIDE_SAMPLED_SUB, *before, crate::barriers::ACCESS_SHADER_RESOURCE);
            (enter, leave)
        })
        .unzip()
}

fn transition_rr_guides<'a>(list: &'a crate::host::HostList, plan: &GuidePlan) -> RestoreGuideBarriers<'a> {
    crate::barriers::flush(list);
    let (to, back) = guide_barriers(plan);
    if !to.is_empty() {
        list.mark_work();
        crate::barriers::record_textures7(&list.list7, &to);
    }
    RestoreGuideBarriers { list, back }
}

const RR_NO_CAMERA: &str = "no matching camera record (camera hook)";
const RR_GUIDE_UNDEFINED: &str = "a guide has no defined layout this frame";

static RR_FELL_BACK: Mutex<Option<&'static str>> = Mutex::new(None);
static RR_BROKEN: AtomicBool = AtomicBool::new(false);
static RR_EVER_BROKEN: AtomicBool = AtomicBool::new(false);
static RECONSTRUCTED: AtomicU64 = AtomicU64::new(0);

fn rr_fell_back(why: Option<&'static str>) {
    let was = std::mem::replace(&mut *RR_FELL_BACK.lock().unwrap_or_else(|e| e.into_inner()), why);
    if was != why {
        match why {
            Some(why) => tracing::info!("DLSS Ray Reconstruction: Super Resolution fallback ({why})"),
            None => tracing::info!("DLSS Ray Reconstruction: active"),
        }
    }
}

fn rr_broke_message(why: &'static str) -> String {
    format!("DLSS Ray Reconstruction failed ({why}); falling back to DLSS Super Resolution")
}

fn rr_broke(why: &'static str) {
    if latch_rr_broken(false, &RR_BROKEN, &RR_EVER_BROKEN) {
        tracing::warn!("{}", rr_broke_message(why));
    }
}

fn latch_rr_broken(raw: bool, broken: &AtomicBool, ever: &AtomicBool) -> bool {
    if raw {
        return false;
    }
    ever.store(true, Relaxed);
    !broken.swap(true, Relaxed)
}

fn raw_rr_failed(why: &'static str, result: Option<u32>) {
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        tracing::warn!(ngx = ?result.map(result_text), "LARP_RR_RAW_RR_FAILED why=\"{why}\" (said once; the raw chain stands down, stock Ray Reconstruction is left as it was)");
    }
}

struct RawExit {
    owed: bool,
    boot: Option<crate::rrraw::state::BootFrame>,
    report: fn(Option<bool>) -> bool,
}

impl RawExit {
    fn new(owed: bool, report: fn(Option<bool>) -> bool) -> Self {
        Self { owed, report, boot: None }
    }

    fn report(&mut self, reconstructed: Option<bool>) -> bool {
        self.owed = false;
        (self.report)(reconstructed)
    }
}

impl Drop for RawExit {
    fn drop(&mut self) {
        if let Some(frame) = self.boot.take() {
            crate::rrraw::state::boot_evaluated(frame, false, false, false);
        }
        if self.owed {
            (self.report)(None);
        }
    }
}

type RrCameraMatrices = [[[f32; 4]; 4]; 2];

#[derive(Default)]
struct RrCameraCarry(Option<([[u32; 2]; 2], RrCameraMatrices)>);

impl RrCameraCarry {
    fn resolve(&mut self, sizes: [[u32; 2]; 2], fresh: Option<RrCameraMatrices>) -> Option<RrCameraMatrices> {
        if let Some(matrices) = fresh {
            self.0 = Some((sizes, matrices));
            return Some(matrices);
        }
        // Taking the slot limits carry to one miss, even if the size changed.
        self.0.take().filter(|&(previous, _)| previous == sizes).map(|(_, matrices)| matrices)
    }
}

static LAST_VALID_RR_CAMERA: Mutex<RrCameraCarry> = Mutex::new(RrCameraCarry(None));

/// Clears the cached last-valid RR camera (called on camera-cut `reset`, teardown, and frame reset).
#[doc(hidden)]
pub fn clear_rr_camera() {
    LAST_VALID_RR_CAMERA.lock().unwrap_or_else(|e| e.into_inner()).0 = None;
}

/// Official Streamline `dlss_dEntry.cpp:385-410,942` & `ProgrammingGuideDLSS_RR.md` §5.0 exposure contract:
/// returns `(set_dlss_auto_exposure_flag, bind_exposure_texture)`.
/// For DLSS-RR (`rr == true`), never sets `DLSS_AUTO_EXPOSURE`; binds `ExposureTexture` when provided
/// and passes `NULL` when absent so RR2 internal auto-exposure operates without conflicting flags.
#[doc(hidden)]
pub fn resolve_exposure_contract(
    rr: bool,
    ctx_auto_exposure: bool,
    exposure_given: bool,
    sr_auto_exposure: bool,
) -> (bool, bool) {
    if rr {
        (false, exposure_given)
    } else {
        let auto_exp = ctx_auto_exposure || !exposure_given || sr_auto_exposure;
        let bind_tex = exposure_given && !sr_auto_exposure;
        (auto_exp, bind_tex)
    }
}

/// `LARP_RR_CAMERA_RH=1`: opt-in right-handed (`-Z` forward) view/clip matrix sanity check for 5090 A/B.
#[doc(hidden)]
pub fn parse_rr_camera_rh(value: Option<&str>) -> bool {
    matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "on" | "true" | "yes" | "rh")
    )
}

fn rr_camera_rh() -> bool {
    static RH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *RH.get_or_init(|| {
        let on = parse_rr_camera_rh(std::env::var("LARP_RR_CAMERA_RH").ok().as_deref());
        if on {
            tracing::info!("DLSS Ray Reconstruction: using right-handed camera convention (LARP_RR_CAMERA_RH=1)");
        }
        on
    })
}

/// Converts a left-handed row-vector `[WorldToView, ViewToClip]` pair into an algebraically
/// equivalent right-handed pair (`WTV_rh * VTC_rh == WTV_lh * VTC_lh`) by multiplying by `diag(1, 1, -1, 1)`.
#[doc(hidden)]
pub fn apply_rr_camera_rh([mut to_view, mut to_clip]: [[[f32; 4]; 4]; 2]) -> [[[f32; 4]; 4]; 2] {
    for row in &mut to_view {
        row[2] = -row[2];
    }
    for col in &mut to_clip[2] {
        *col = -*col;
    }
    [to_view, to_clip]
}

fn gpu_camera_matrices(
    cam: crate::rrhit::GpuCamera,
    render: [u32; 2],
    planes: [f32; 2],
    fov: f32,
    depth_inverted: bool,
) -> Option<[[[f32; 4]; 4]; 2]> {
    if planes.iter().any(|p| p.is_nan()) || render[0] == 0 || render[1] == 0 {
        return None;
    }
    let near = f64::from(planes[0].min(planes[1]));
    let far = f64::from(planes[0].max(planes[1]));
    let aspect = if cam.scale[0] > 0.0 && cam.scale[1] > 0.0 {
        f64::from(cam.scale[1] / cam.scale[0])
    } else {
        f64::from(render[0]) / f64::from(render[1])
    };
    let (to_clip_f64, _, _) = crate::dlssfg::perspective_lh(near, far, f64::from(fov), aspect, depth_inverted)?;
    let to_clip = to_clip_f64.map(|row| row.map(|v| v as f32));
    Some([cam.world_to_view_lh, to_clip])
}

#[doc(hidden)]
pub fn rr_camera_matrices(
    render: [u32; 2],
    planes: [f32; 2],
    fov: f32,
    depth_inverted: bool,
) -> Result<[[[f32; 4]; 4]; 2], &'static str> {
    stock_rr_camera_matrices([render, render], planes, fov, depth_inverted)
}

fn stock_rr_camera_matrices(
    sizes: [[u32; 2]; 2], planes: [f32; 2], fov: f32, depth_inverted: bool,
) -> Result<RrCameraMatrices, &'static str> {
    let [render, _] = sizes;
    if planes.iter().any(|p| p.is_nan()) || sizes.iter().flatten().any(|&extent| extent == 0) {
        clear_rr_camera();
        return Err(RR_NO_CAMERA);
    }
    // 1. Primary: GPU-synchronous camera from 71883e40 CBV (1, 152) (zero CPU-vs-GPU drift).
    // On pipelined inversions where multiple distinct unconsumed CBV cameras exist, disambiguate
    // outside GPU_CAMERA.lock() with the calling thread's viewport camera (`dlssfg::camera_matrices`)
    // rather than binding Frame N+1's camera to Frame N.
    let mut cpu_cached: Option<Option<[[[f32; 4]; 4]; 2]>> = None;
    let mut cpu_matrices = || -> Option<[[[f32; 4]; 4]; 2]> {
        *cpu_cached.get_or_insert_with(|| crate::dlssfg::camera_matrices(planes, fov, depth_inverted))
    };
    let fresh = crate::rrhit::take_camera_for_frame(crate::frame::current(), || cpu_matrices().map(|m| m[0]))
        .and_then(|cam| gpu_camera_matrices(cam, render, planes, fov, depth_inverted))
        .or_else(cpu_matrices);
    LAST_VALID_RR_CAMERA.lock().unwrap_or_else(|e| e.into_inner())
        .resolve(sizes, fresh)
        .ok_or(RR_NO_CAMERA)
}

fn note_raw_camera_origin(
    camera: &crate::rrraw::hit::Camera,
    hint: impl FnOnce() -> Option<[[f32; 4]; 4]>,
) {
    static REPORTED: AtomicBool = AtomicBool::new(false);
    static PREVIOUS_POSITION: Mutex<Option<[f32; 3]>> = Mutex::new(None);
    if REPORTED.load(Relaxed) {
        return;
    }
    let previous = PREVIOUS_POSITION.lock().unwrap_or_else(|e| e.into_inner()).replace(camera.position);
    if previous.is_some_and(|prior| camera.position.iter().zip(prior).any(|(at, prior)| (at - prior).abs() > 0.01))
        && let Some(hint) = hint()
        && let Some(origin) = crate::rrraw::guides::surfaces::eye_origin_from_hint(camera, &hint)
        && !REPORTED.swap(true, Relaxed)
    {
        tracing::info!("LARP_RR_RAW_CAMERA_ORIGIN origin={origin:?}");
    }
}

/// Converts the trace pose through the same handedness and translation path as the
/// stock resolve camera. The trace decoder has already converted the title's origin offset.
pub(crate) fn raw_trace_camera_matrices(
    camera: crate::rrraw::hit::Camera,
    render: [u32; 2],
    planes: [f32; 2],
    fov: f32,
    depth_inverted: bool,
) -> Option<[[[f32; 4]; 4]; 2]> {
    if (camera.projection[3][2] > 0.0) != depth_inverted {
        return None;
    }
    let scale = [camera.projection[0][0], camera.projection[1][1]];
    let camera = crate::rrhit::GpuCamera::from_rh_pose(camera.world_to_view, camera.position, scale)?;
    gpu_camera_matrices(camera, render, planes, fov, depth_inverted)
}

fn rr_inputs(
    sizes: [[u32; 2]; 2],
    planes: [f32; 2],
    fov: f32,
    depth_inverted: bool,
    raw_matrices: Option<Result<[[[f32; 4]; 4]; 2], &'static str>>,
    (vectors, depth): (usize, usize),
) -> Result<(crate::gbuffer::Guides, [[[f32; 4]; 4]; 2]), &'static str> {
    if RR_BROKEN.load(Relaxed) {
        crate::rrhit::clear_camera();
        clear_rr_camera();
        return Err("a ray reconstruction call failed earlier in the run");
    }
    if crate::rrdecode::failed() {
        crate::rrhit::clear_camera();
        clear_rr_camera();
        rr_broke("the guide decode pass failed to compile");
        return Err("a ray reconstruction call failed earlier in the run");
    }
    if !crate::rrdecode::ready() {
        crate::rrhit::clear_camera();
        clear_rr_camera();
        return Err("the guide decode pass is not compiled yet");
    }
    let guides = match crate::gbuffer::guides(sizes[0], vectors, depth) {
        Ok(guides) => guides,
        Err(why) => {
            crate::rrhit::clear_camera();
            clear_rr_camera();
            return Err(why);
        }
    };
    let camera = match raw_matrices {
        Some(matrices) => {
            clear_rr_camera();
            matrices
        }
        None => stock_rr_camera_matrices(sizes, planes, fov, depth_inverted),
    }?;
    Ok((guides, camera))
}

fn handle_rrdecode_error(
    err: crate::rrdecode::RecordError,
    on_permanent: impl FnOnce(&'static str),
    on_transient: impl FnOnce(&'static str),
) {
    match err {
        crate::rrdecode::RecordError::Transient(why) => on_transient(why),
        crate::rrdecode::RecordError::Permanent(why) => on_permanent(why),
    }
}

fn evaluate_with_sr_fallback<T>(
    rr: bool,
    mut attempt: impl FnMut(bool) -> Option<T>,
    device_healthy: impl FnOnce() -> bool,
) -> Option<T> {
    let first = attempt(rr);
    if first.is_none() && rr && device_healthy() {
        return attempt(false);
    }
    first
}

/// Explicitly sets `DLSSD.SpecularHitDistance` on the persistent NGX parameter map every
/// evaluation, clearing it to `null_mut()` whenever the hit-distance guide is disabled or
/// unavailable for the current frame so stale bindings never persist across frames or resizes (P1-RR1).
/// Populates all Ray Reconstruction guide resources and camera pointers on the persistent NGX
/// parameter map, unconditionally writing `DLSSD.SpecularHitDistance` (to `null_mut()` whenever
/// the hit-distance guide is disabled or unavailable) so stale bindings never persist (P1-RR1).
fn bind_rr_guide_params(
    map: &Map,
    guides: [*mut c_void; 3],
    hit_distance_raw: *mut c_void,
    wanted: bool,
    has_hit: bool,
    camera: &[[[f32; 4]; 4]; 2],
) {
    map.set_resource(c"DLSS.Input.DiffuseAlbedo", guides[0]);
    map.set_resource(c"DLSS.Input.SpecularAlbedo", guides[1]);
    map.set_resource(c"GBuffer.Normals", guides[2]);
    let hit = if wanted && has_hit {
        hit_distance_raw
    } else {
        std::ptr::null_mut()
    };
    map.set_resource(c"DLSSD.SpecularHitDistance", hit);
    crate::flicker::specular_hit_guide(!hit.is_null());
    let [to_view, to_clip] = camera;
    map.set_pointer(c"WorldToViewMatrix", to_view.as_ptr().cast());
    map.set_pointer(c"ViewToClipMatrix", to_clip.as_ptr().cast());
}

#[cfg(test)]
mod tests {
    use super::{
        GRID, History, MAX_TILES, jitter_phase_count_with, lit_scale, parse_jitter_32,
        parse_negate_jitter, scaled_size,
    };

    #[test]
    fn a_dispatch_over_a_second_after_the_last_restarts_history_once() {
        let last = std::sync::atomic::AtomicU64::new(0);
        assert_eq!(super::pause(&last, 0), None);
        assert_eq!(super::pause(&last, 16_000), None);
        assert_eq!(super::pause(&last, 1_016_000), None);
        assert_eq!(super::pause(&last, 2_016_001), Some(1_000_001));
        assert_eq!(super::pause(&last, 2_032_001), None);
        let other = std::sync::atomic::AtomicU64::new(0);
        assert_eq!(super::pause(&other, 9_000_000), None);
        assert_eq!(super::pause(&other, 9_016_000), None);
        assert_eq!(super::pause(&last, 2_000_000), None);
    }

    #[test]
    fn dlss_jitter_phases_round_up_with_a_16_floor_and_32_under_rr() {
        let modes = [
            ("dlaa", 3840, 16, 32),
            ("ultra_quality", 2960, 16, 32),
            ("quality", 2560, 18, 32),
            ("balanced", 2224, 24, 32),
            ("performance", 1920, 32, 32),
            ("ultra_performance", 1280, 72, 72),
            ("supersampled", 7680, 16, 32),
        ];
        for (mode, render, sr, rr) in modes {
            assert_eq!(jitter_phase_count_with(render, 3840, true, false), sr, "{mode} SR");
            assert_eq!(jitter_phase_count_with(render, 3840, true, true), rr, "{mode} RR");
        }
        assert_eq!(jitter_phase_count_with(2227, 3840, true, false), 24);
        assert_eq!(jitter_phase_count_with(1281, 3840, true, false), 72);
    }

    #[test]
    fn other_upscalers_keep_the_truncated_area_ratio_with_an_8_floor() {
        for (render, phases) in [(7680, 8), (3840, 8), (2960, 13), (2560, 18), (2224, 23), (1920, 32), (1280, 72)] {
            assert_eq!(jitter_phase_count_with(render, 3840, false, false), phases, "render={render}");
            assert_eq!(jitter_phase_count_with(render, 3840, false, true), phases, "render={render}");
        }
    }

    #[test]
    fn jitter_32_env_pins_the_floor_on_or_off_and_is_otherwise_automatic() {
        for auto in [None, Some(""), Some("32"), Some("auto")] {
            assert_eq!(parse_jitter_32(auto), None, "{auto:?}");
        }
        for off in [Some("0"), Some(" off "), Some("FALSE")] {
            assert_eq!(parse_jitter_32(off), Some(false), "{off:?}");
        }
        for on in [Some("1"), Some(" ON "), Some("true")] {
            assert_eq!(parse_jitter_32(on), Some(true), "{on:?}");
        }
    }

    const NGX_SUCCESS: u32 = 1;
    const NGX_FAIL: u32 = 0xBAD0_0000;

    #[test]
    fn failed_rr_retries_sr_on_the_same_dispatch() {
        let mut calls = Vec::new();
        let output = super::evaluate_with_sr_fallback(true, |rr| {
            calls.push(rr);
            (!rr).then_some("SR output")
        }, || true);
        assert_eq!(calls, [true, false]);
        assert_eq!(output, Some("SR output"));
    }

    #[test]
    fn sr_fallback_uses_a_separate_feature_slot() {
        use super::{FeatureSlot, feature_slot};
        use std::sync::Mutex;

        let sr = Mutex::new(FeatureSlot::default());
        let rr = Mutex::new(FeatureSlot::default());
        let denied_rr = ([1280, 720], [1920, 1080], true, 5, 2);
        let result = super::evaluate_with_sr_fallback(true, |reconstruction| {
            let mut slot = feature_slot(reconstruction, &sr, &rr).lock().unwrap();
            assert!(slot.refused.is_none());
            if reconstruction {
                slot.refused = Some(denied_rr);
                None
            } else {
                Some(())
            }
        }, || true);
        assert_eq!(result, Some(()));
        assert_eq!(feature_slot(true, &sr, &rr).lock().unwrap().refused, Some(denied_rr));
        assert!(sr.lock().unwrap().refused.is_none());
    }

    #[test]
    fn rr_success_or_device_removal_never_retries() {
        for (output, healthy) in [(Some("RR output"), true), (None, false)] {
            let mut calls = Vec::new();
            assert_eq!(super::evaluate_with_sr_fallback(true, |rr| {
                calls.push(rr);
                output
            }, || healthy), output);
            assert_eq!(calls, [true]);
        }
    }

    #[test]
    fn negate_jitter_flag_trims_environment_whitespace() {
        assert!(parse_negate_jitter(Some("negate")));
        assert!(parse_negate_jitter(Some(" negate \r\n")));
        assert!(!parse_negate_jitter(None));
        assert!(!parse_negate_jitter(Some("")));
        assert!(!parse_negate_jitter(Some("on")));
        assert!(!parse_negate_jitter(Some("NEGATE")));
    }

    fn rendered(width: i32, height: i32, scale: f64) -> (i32, i32) {
        scaled_size(width, height, lit_scale(width, height, scale))
    }

    #[test]
    fn native_render_sizes_cap_the_long_side_at_4096() {
        // Issue #6093 (PR #6127): tile columns beyond 255 overlapped the row bits.
        for (width, height, expected) in [
            (5120, 1440, (4096, 1152)),
            (5120, 2160, (4096, 1728)),
            (5120, 2880, (4096, 2304)),
            (1440, 5120, (1152, 4096)),
            (2160, 5120, (1728, 4096)),
            (5120, 5120, (4096, 4096)),
            (4096, 1440, (4096, 1440)),
            (4097, 1440, (4096, 1440)),
        ] {
            assert_eq!(rendered(width, height, 1.0), expected, "{width}x{height}");
        }
        assert_eq!(rendered(7680, 2160, 2.0 / 3.0), (4096, 1152));
    }

    #[test]
    fn render_scale_reports_the_lighting_cap_to_samplers() {
        use super::{
            ASKED_SCALE, EFFECTIVE_SCALE, NOT_TAKEN, Relaxed, SCALE_NOT_TAKEN, TAKEN, ask_scale, mode_picked,
            render_scale, render_size,
        };

        const CHILD: &str = "LARP_TEST_RENDER_SCALE_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", std::thread::current().name().unwrap()])
                .env(CHILD, "1")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(output.status.success() && stdout.contains("1 passed"), "{stdout}");
            return;
        }

        ASKED_SCALE.store(1.0_f32.to_bits(), Relaxed);
        assert_eq!(render_scale(), 1.0);
        for (width, height) in [(1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)] {
            assert_eq!(render_size(width, height), rendered(width, height, 1.0));
            assert_eq!(EFFECTIVE_SCALE.load(Relaxed), SCALE_NOT_TAKEN);
        }
        assert_eq!((render_size(5120, 1440), render_scale()), ((4096, 1152), 0.8));
        assert_eq!(EFFECTIVE_SCALE.load(Relaxed), 0.8_f32.to_bits());
        assert_eq!((render_size(4096, 1440), render_scale()), ((4096, 1440), 1.0));
        assert_eq!(EFFECTIVE_SCALE.load(Relaxed), SCALE_NOT_TAKEN);

        let quality = 0.77_f32;
        ask_scale(f64::from(quality));
        TAKEN.store(u64::from(quality.to_bits()), Relaxed);
        assert_eq!(render_size(3840, 2160), rendered(3840, 2160, f64::from(quality)));
        assert_eq!(render_scale(), quality);
        assert_eq!(EFFECTIVE_SCALE.load(Relaxed), SCALE_NOT_TAKEN);
        ask_scale(1.0);
        assert_eq!(render_scale(), 1.0);
        TAKEN.store(NOT_TAKEN, Relaxed);

        assert_eq!((render_size(5120, 1440), render_scale()), ((4096, 1152), 0.8));
        mode_picked(7, 7);
        assert_eq!(render_scale(), 0.8);
        mode_picked(7, 6);
        assert_eq!(EFFECTIVE_SCALE.load(Relaxed), SCALE_NOT_TAKEN);
        assert_eq!(render_scale(), 1.0);
    }

    #[test]
    fn the_last_lighting_tile_round_trips_through_the_packed_index() {
        for (width, height) in [(5120, 1440), (5120, 2160), (7680, 2160), (7680, 4320), (2160, 5120), (2160, 7680)] {
            for scale in [1.0, 0.95, 0.81, 0.8, 0.77, 0.58, 1.0 / 3.0] {
                let (w, h) = rendered(width, height, scale);
                assert_eq!((w % GRID, h % GRID), (0, 0));
                let tile = [(w - 1) / GRID, (h - 1) / GRID];
                assert!(tile.iter().all(|&t| t < MAX_TILES), "{width}x{height} at {scale}: {w}x{h}");
                let listed = tile[1] << 8 | tile[0];
                assert_eq!([listed & 0xff, listed >> 8], tile);
            }
        }
    }

    #[test]
    fn render_sizes_within_the_lighting_limit_keep_the_original_grid_rounding() {
        for (width, height, native) in [
            (1920, 1080, (1920, 1080)),
            (2560, 1440, (2560, 1440)),
            (3440, 1440, (3440, 1440)),
            (3840, 2160, (3840, 2160)),
        ] {
            assert_eq!(rendered(width, height, 1.0), native);
            for scale in [1.0, 0.77, 2.0 / 3.0, 0.58, 0.5, 1.0 / 3.0] {
                assert_eq!(rendered(width, height, scale), scaled_size(width, height, scale));
            }
        }
        assert_eq!(rendered(5120, 1440, f64::from(0.77f32)), (3936, 1104));
        assert_eq!(rendered(5120, 1440, f64::from(2.0f32 / 3.0)), (3408, 960));
        assert_eq!(rendered(5120, 1440, f64::from(0.58f32)), (2976, 832));
        assert_eq!(rendered(5120, 1440, 0.5), (2560, 720));
    }

    #[test]
    fn a_missed_dispatch_resets_history_once() {
        let history = History::default();
        assert!(history.needs_reset(1, false));
        history.evaluated(1, NGX_SUCCESS);
        assert!(!history.needs_reset(2, false));
        // Dispatch 2 has no host list or input, so NGX never sees it.
        assert!(history.needs_reset(3, false));
        history.evaluated(3, NGX_SUCCESS);
        assert!(!history.needs_reset(4, false));
    }

    #[test]
    fn a_failed_camera_cut_is_retried_on_the_next_evaluation() {
        let history = History::default();
        history.evaluated(1, NGX_SUCCESS);
        assert!(history.needs_reset(2, true));
        history.evaluated(2, NGX_FAIL);
        assert!(history.needs_reset(3, false));
        history.evaluated(3, NGX_FAIL);
        assert!(history.needs_reset(4, false));
        history.evaluated(4, NGX_SUCCESS);
        assert!(!history.needs_reset(5, false));
        assert!(History::default().needs_reset(5, false));
    }

    #[test]
    fn only_a_history_a_dispatch_does_not_follow_counts_as_skipped() {
        let history = History::default();
        // A new feature and one whose evaluation failed have no history to skip from.
        assert!(!history.skipped(1));
        history.evaluated(1, NGX_SUCCESS);
        assert!(!history.skipped(2));
        assert!(history.skipped(3));
        history.evaluated(3, NGX_FAIL);
        assert!(!history.skipped(4));
    }

    #[test]
    fn reactive_mask_defaults_off_binds_preset_f_only_and_force_binds_every_preset() {
        use super::{
            PRESET_DEFAULT, PRESET_F, PRESET_K, PRESET_L, PRESET_M, ReactiveMode, effective_sr_preset, parse_reactive_env,
        };
        for off in [None, Some(""), Some("0"), Some("off"), Some("OFF"), Some("false"), Some("no"), Some("bogus")] {
            assert_eq!(parse_reactive_env(off), ReactiveMode::Off, "{off:?}");
        }
        for on in ["1", "on", "true", "yes", " 1 ", "ON"] {
            assert_eq!(parse_reactive_env(Some(on)), ReactiveMode::PresetF, "{on:?}");
        }
        for force in ["force", "all", " FORCE "] {
            assert_eq!(parse_reactive_env(Some(force)), ReactiveMode::Force, "{force:?}");
        }
        for preset in [PRESET_K, PRESET_L, PRESET_M, PRESET_F] {
            assert!(!ReactiveMode::Off.binds(false, preset));
            assert!(!ReactiveMode::Off.binds(true, preset));
            assert!(ReactiveMode::Force.binds(false, preset));
            assert!(ReactiveMode::Force.binds(true, preset));
            assert!(!ReactiveMode::PresetF.binds(true, preset), "RR never takes the mask without force");
            assert_eq!(ReactiveMode::PresetF.binds(false, preset), preset == PRESET_F);
        }
        for quality in [5, 4, 2, 1, 0, 3] {
            assert_eq!(effective_sr_preset(PRESET_F, quality), PRESET_F);
            assert_ne!(effective_sr_preset(PRESET_DEFAULT, quality), PRESET_F);
        }
    }

    #[test]
    fn a_live_sr_preset_selects_the_new_hint_and_requests_a_renderer_reset() {
        use super::{ASKED_SR_PRESET, BOOT_RESET_PENDING, PRESET_DEFAULT, PRESET_K, PRESET_M, Relaxed, TAKEN_SR_PRESET, set_sr_preset};
        let before = ASKED_SR_PRESET.load(Relaxed);
        let taken_before = TAKEN_SR_PRESET.load(Relaxed);
        let pending = BOOT_RESET_PENDING.load(Relaxed);
        for (choice, preset) in [("k", PRESET_K), ("m", PRESET_M), ("", PRESET_DEFAULT)] {
            BOOT_RESET_PENDING.store(false, Relaxed);
            super::stage_sr_preset(choice);
            assert_eq!(ASKED_SR_PRESET.load(Relaxed), preset);
            assert!(!BOOT_RESET_PENDING.load(Relaxed));
            set_sr_preset(choice);
            assert_eq!(ASKED_SR_PRESET.load(Relaxed), preset);
            assert!(BOOT_RESET_PENDING.load(Relaxed));
        }
        ASKED_SR_PRESET.store(before, Relaxed);
        TAKEN_SR_PRESET.store(taken_before, Relaxed);
        BOOT_RESET_PENDING.store(pending, Relaxed);
    }

    #[test]
    fn a_preset_asked_once_the_title_is_told_waits_for_its_frame_reset_and_restarts_history() {
        use super::{
            DLSS, PRESET_K, PRESET_M, RR_PRESET_D, RR_PRESET_E, RR_PRESET_F, ask_rr_preset, ask_scale, ask_upscaler,
            dispatch_preset, reset_req_gen, resetting, set_sr_preset,
        };

        const CHILD: &str = "LARP_TEST_PRESET_LATCH_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", std::thread::current().name().unwrap()])
                .env(CHILD, "1")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(output.status.success() && stdout.contains("1 passed"), "{stdout}");
            return;
        }

        crate::hot_swap::set_inbox_enabled(true);
        ask_upscaler(Some(DLSS));
        ask_scale(0.5);
        set_sr_preset("k");
        ask_rr_preset(Some(RR_PRESET_D));
        assert_eq!((dispatch_preset(false), dispatch_preset(true)), (PRESET_K, RR_PRESET_D));
        resetting();
        let told = reset_req_gen();

        ask_rr_preset(Some(RR_PRESET_E));
        assert_eq!(dispatch_preset(true), RR_PRESET_E);
        set_sr_preset("m");
        ask_rr_preset(Some(RR_PRESET_F));
        assert_eq!((dispatch_preset(false), dispatch_preset(true)), (PRESET_K, RR_PRESET_E));
        assert_eq!(reset_req_gen(), told);
        resetting();
        assert_eq!((dispatch_preset(false), dispatch_preset(true)), (PRESET_M, RR_PRESET_F));
        assert_eq!(reset_req_gen(), told + 1);
        resetting();
        assert_eq!(reset_req_gen(), told + 1);
    }

    #[test]
    fn an_rr_preset_asked_before_a_scale_change_waits_for_the_frame_reset() {
        use super::{DLSS, RR_PRESET_D, RR_PRESET_E, RR_PRESET_F, ask_rr_preset, ask_scale, ask_upscaler, dispatch_preset, reset_req_gen, resetting};

        const CHILD: &str = "LARP_TEST_RR_PRESET_ORDER_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", std::thread::current().name().unwrap()])
                .env(CHILD, "1")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(output.status.success() && stdout.contains("1 passed"), "{stdout}");
            return;
        }

        crate::hot_swap::set_inbox_enabled(true);
        ask_upscaler(Some(DLSS));
        ask_scale(0.5);
        ask_rr_preset(Some(RR_PRESET_D));
        resetting();
        let told = reset_req_gen();

        ask_rr_preset(Some(RR_PRESET_E));
        ask_scale(0.75);
        assert_eq!(dispatch_preset(true), RR_PRESET_D, "the pre-reset frame keeps the active RR preset");
        resetting();
        assert_eq!(dispatch_preset(true), RR_PRESET_E);
        assert_eq!(reset_req_gen(), told + 1);

        ask_scale(0.5);
        ask_rr_preset(Some(RR_PRESET_F));
        assert_eq!(dispatch_preset(true), RR_PRESET_E);
        resetting();
        assert_eq!(dispatch_preset(true), RR_PRESET_F);
        assert_eq!(reset_req_gen(), told + 2);

        ask_rr_preset(Some(RR_PRESET_D));
        assert_eq!(dispatch_preset(true), RR_PRESET_D, "with no frame reset pending the RR preset applies live");
        resetting();
        assert_eq!(reset_req_gen(), told + 2, "a preset applied live asks no second reset");
    }

    #[test]
    fn a_live_preset_reaches_dispatch_only_at_the_frame_reset_once_the_title_is_told() {
        use super::{PRESET_K, PRESET_M, RR_PRESET_D, RR_PRESET_F, Relaxed, live_preset, parse_sr_preset, stage_preset, take_preset};
        use std::sync::atomic::AtomicU32;

        let (asked, taken) = (AtomicU32::new(PRESET_M), AtomicU32::new(PRESET_M));
        stage_preset(&asked, &taken, parse_sr_preset(Some("k")), true);
        assert_eq!(asked.load(Relaxed), PRESET_K);
        assert_eq!(live_preset(&asked, &taken, true), PRESET_M, "the in-flight pre-reset frame keeps the active preset");
        assert!(take_preset(&asked, &taken), "the frame reset takes the changed preset");
        assert_eq!(live_preset(&asked, &taken, true), PRESET_K);
        assert!(!take_preset(&asked, &taken), "a second reset with nothing asked changes nothing");

        let (asked, taken) = (AtomicU32::new(u32::MAX), AtomicU32::new(u32::MAX));
        stage_preset(&asked, &taken, PRESET_K, false);
        assert_eq!(live_preset(&asked, &taken, false), PRESET_K);
        assert_eq!(taken.load(Relaxed), PRESET_K, "before the title is told the preset is taken at once");

        let (asked, taken) = (AtomicU32::new(RR_PRESET_F), AtomicU32::new(RR_PRESET_F));
        stage_preset(&asked, &taken, RR_PRESET_D, false);
        assert_eq!(live_preset(&asked, &taken, true), RR_PRESET_D, "an RR preset with no frame reset pending applies live");
        stage_preset(&asked, &taken, RR_PRESET_F, true);
        assert_eq!(live_preset(&asked, &taken, true), RR_PRESET_D, "an RR preset asked while a reset is pending waits for it");
        assert!(take_preset(&asked, &taken));
        assert_eq!(live_preset(&asked, &taken, true), RR_PRESET_F);
    }

    #[test]
    fn effective_sr_preset_resolves_the_split_default_per_quality_mode() {
        use super::{PRESET_DEFAULT, PRESET_K, PRESET_L, PRESET_M, effective_sr_preset, perf_quality};
        for (ratio, want) in [
            (1.0_f32, PRESET_K),
            (0.667, PRESET_K),
            (0.58, PRESET_K),
            (0.5, PRESET_M),
            (0.333, PRESET_L),
        ] {
            assert_eq!(effective_sr_preset(PRESET_DEFAULT, perf_quality(ratio)), want, "ratio={ratio}");
        }
        assert_eq!(effective_sr_preset(PRESET_L, perf_quality(1.0)), PRESET_L);
        assert_eq!(effective_sr_preset(PRESET_K, perf_quality(0.333)), PRESET_K);
    }
}

/// The report's line (diagnostics builds): what was counted since the last.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    if NGX.get().is_none() && !crate::fsr::ready(crate::ffx::Library::Amd) && !crate::fsr::ready(crate::ffx::Library::Ditto) {
        return;
    }
    let per = |v: &AtomicU64| v.swap(0, Relaxed) as f64 / frames;
    let jitter = JITTER.lock().unwrap_or_else(|e| e.into_inner()).take();
    let jitter = jitter.map_or("none".to_owned(), |j| format!("x {:.3}..{:.3}, y {:.3}..{:.3}", j[0], j[1], j[2], j[3]));
    let s: Vec<u32> = SIZES.iter().map(|v| v.load(Relaxed)).collect();
    let pre = PRE_EXPOSURE.lock().unwrap_or_else(|e| e.into_inner()).take();
    let pre = pre.map_or("none".to_owned(), |(p, bad)| format!("{}..{}, {bad} not finite", p[0], p[1]));
    let fsr = crate::fsr::report(frames);
    tracing::debug!(
        "  upscaler (LARP_UPSCALER) per frame: DLSS {:.2} evaluated, {:.2} failed, {:.2} resets, {:.2} dispatches \
         with nothing recorded (no host list or resource), {:.2} without an exposure texture; {fsr}; queries {:.2} \
         phase counts, {:.2} jitters, {:.2} memory, {:.2} other; jitter passed {jitter}; pre-exposure passed {pre}; \
         last render {}x{}, output {}x{}; since the start {} DLSS features made, {} released, {} mode picks answered \
         with FidelityFX",
        per(&EVALUATED),
        per(&FAILED),
        per(&RESETS),
        per(&SKIPPED),
        per(&NO_EXPOSURE),
        per(&QUERIES[0]),
        per(&QUERIES[1]),
        per(&QUERIES[2]),
        per(&QUERIES[3]),
        s[0],
        s[1],
        s[2],
        s[3],
        CREATED.load(Relaxed),
        RELEASED.load(Relaxed),
        FORCED.load(Relaxed),
    );
}

#[cfg(test)]
mod rr_tests {
    use super::*;

    thread_local! {
        static RAW_REPORTS: std::cell::RefCell<Vec<Option<bool>>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    fn record_raw_report(reconstructed: Option<bool>) -> bool {
        RAW_REPORTS.with(|reports| reports.borrow_mut().push(reconstructed));
        reconstructed == Some(true)
    }

    fn raw_reports() -> Vec<Option<bool>> {
        RAW_REPORTS.with(|reports| std::mem::take(&mut *reports.borrow_mut()))
    }

    #[test]
    fn rr_raw_evaluate_that_leaves_by_any_exit_reports_exactly_once() {
        let early_return = || {
            let _exit = RawExit::new(true, record_raw_report);
        };
        early_return();
        assert_eq!(raw_reports(), [None], "an exit that never reached the evaluate reports that nothing ran");

        let mut exit = RawExit::new(true, record_raw_report);
        assert!(exit.report(Some(true)));
        drop(exit);
        assert_eq!(raw_reports(), [Some(true)], "a reported evaluate is not reported again on the way out");

        let mut refused = RawExit::new(true, record_raw_report);
        assert!(!refused.report(Some(false)));
        drop(refused);
        assert_eq!(raw_reports(), [Some(false)]);

        drop(RawExit::new(false, record_raw_report));
        assert_eq!(raw_reports(), [], "the control: an evaluate that owes no report sends none");
        let mut stock = RawExit::new(false, record_raw_report);
        stock.report(Some(true));
        drop(stock);
        assert_eq!(raw_reports(), [Some(true)], "its own result still goes through the one report call");
    }

    #[test]
    fn rr_raw_failed_evaluate_leaves_the_stock_broken_latch_alone() {
        let (broken, ever) = (AtomicBool::new(false), AtomicBool::new(false));
        assert!(!latch_rr_broken(true, &broken, &ever));
        assert_eq!((broken.load(Relaxed), ever.load(Relaxed)), (false, false), "a failure under a raw token breaks nothing for stock");
        assert!(latch_rr_broken(false, &broken, &ever), "the control: the first stock failure latches and is said");
        assert_eq!((broken.load(Relaxed), ever.load(Relaxed)), (true, true));
        assert!(!latch_rr_broken(false, &broken, &ever), "and is said once");
    }

    #[test]
    fn a_super_resolution_context_that_replaces_ray_reconstruction_stops_the_guide_watch() {
        let mut live_rr = Vec::new();
        assert!(rr_context_registered(&mut live_rr, 0x1000, true));
        assert!(rr_context_registered(&mut live_rr, 0x2000, false), "the RR context is still alive");
        assert!(last_rr_context_unregistered(&mut live_rr, 0x1000));
        assert!(live_rr.is_empty());
        assert!(!last_rr_context_unregistered(&mut live_rr, 0x2000), "a plain context ends no RR watch");
    }

    #[test]
    fn the_guide_watch_lasts_until_the_last_ray_reconstruction_context_goes() {
        let mut live_rr = Vec::new();
        assert!(rr_context_registered(&mut live_rr, 0x1000, true));
        assert!(rr_context_registered(&mut live_rr, 0x2000, true));
        assert!(!last_rr_context_unregistered(&mut live_rr, 0x1000));
        assert_eq!(live_rr, [0x2000]);
        assert!(last_rr_context_unregistered(&mut live_rr, 0x2000));
    }

    #[test]
    fn a_plain_context_alone_never_starts_the_guide_watch() {
        let mut live_rr = Vec::new();
        assert!(!rr_context_registered(&mut live_rr, 0x1000, false));
        assert!(!last_rr_context_unregistered(&mut live_rr, 0x1000));
    }

    #[test]
    fn a_context_address_reused_without_ray_reconstruction_drops_the_stale_entry() {
        let mut live_rr = Vec::new();
        assert!(rr_context_registered(&mut live_rr, 0x1000, true));
        assert!(!rr_context_registered(&mut live_rr, 0x1000, false));
        assert!(live_rr.is_empty());
        assert!(rr_context_registered(&mut live_rr, 0x1000, true));
        assert!(rr_context_registered(&mut live_rr, 0x1000, true));
        assert_eq!(live_rr, [0x1000]);
    }

    #[test]
    fn rr_preset_parsing_and_fallback_when_ngx_unavailable() {
        assert_eq!(parse_rr_preset("default"), Some(0));
        assert_eq!(parse_rr_preset("auto"), Some(0));
        assert_eq!(parse_rr_preset("D"), Some(4));
        assert_eq!(parse_rr_preset("e"), Some(5));
        assert_eq!(parse_rr_preset("F"), Some(6));
        assert_eq!(parse_rr_preset("invalid"), None);

        assert!(!ready(DLSS_RR));

        let broke = rr_broke_message("DLSSD evaluation failed");
        assert!(!broke.contains("bypass"));
        assert!(!broke.contains("  "));

        ask_upscaler(Some(DLSS_RR));
        assert_ne!(asked_upscaler(), DLSS_RR);
        assert!(!rr_denoising());
        ask_upscaler(None);

        for _ in 0..120 {
            rr_fell_back(Some(RR_NO_CAMERA));
        }
        assert!(!RR_BROKEN.load(Relaxed));
        rr_fell_back(None);
        assert_eq!(*RR_FELL_BACK.lock().unwrap_or_else(|e| e.into_inner()), None);
        assert!(!RR_BROKEN.load(Relaxed));
    }

    #[test]
    fn default_sr_preset_uses_k_through_balanced_m_for_performance_and_l_for_ultra_performance() {
        assert_eq!(parse_sr_preset(Some("m")), PRESET_M, "an explicit lowercase m keeps every mode on M");
        assert_eq!(parse_sr_preset(None), PRESET_DEFAULT);
        assert_eq!(parse_sr_preset(Some("")), PRESET_DEFAULT);
        assert_eq!(parse_sr_preset(Some("default")), PRESET_DEFAULT);
        assert_eq!(parse_sr_preset(Some("auto")), PRESET_DEFAULT);
        assert_eq!(parse_sr_preset(Some("0")), PRESET_DEFAULT);
        assert_eq!(parse_sr_preset(Some("k")), PRESET_K);
        assert_eq!(parse_sr_preset(Some("M")), PRESET_M);
        assert_eq!(parse_sr_preset(Some("13")), PRESET_M);

        let default_hints = sr_preset_hints(PRESET_DEFAULT);
        assert_eq!(default_hints[0].1, PRESET_K, "DLAA");
        assert_eq!(default_hints[1].1, PRESET_K, "UltraQuality");
        assert_eq!(default_hints[2].1, PRESET_K, "Quality");
        assert_eq!(default_hints[3].1, PRESET_K, "Balanced");
        assert_eq!(default_hints[4].1, PRESET_M, "Performance");
        assert_eq!(default_hints[5].1, 12, "UltraPerformance");

        let forced_m = sr_preset_hints(PRESET_M);
        assert!(forced_m.iter().all(|&(_, p)| p == PRESET_M));
    }

    #[test]
    fn an_idle_sr_is_released_before_rr_is_made_and_an_in_flight_sr_defers_rr() {
        let mut feature = Some(Arc::new(7u32));
        let mut draining = None;
        let SrHandoff::Clear(Some(idle)) = hand_off_sr(&mut feature, &mut draining, 1) else {
            panic!("an idle SR is handed back to release before RR is made");
        };
        assert_eq!(Arc::strong_count(&idle), 1);
        assert!(feature.is_none() && draining.is_none());

        let sr = Arc::new(8u32);
        let held_by_submitted_list = Arc::clone(&sr);
        let mut feature = Some(sr);
        let SrHandoff::Draining(Some(retiring)) = hand_off_sr(&mut feature, &mut draining, 10) else {
            panic!("an SR a submitted list holds defers RR");
        };
        assert!(feature.is_none());
        drop(retiring);
        assert!(matches!(hand_off_sr(&mut feature, &mut draining, 11), SrHandoff::Draining(None)));
        assert!(sr_still_draining(&draining, 11), "no SR is made again while the old one drains");
        assert_eq!(Arc::strong_count(&held_by_submitted_list), 1);
        drop(held_by_submitted_list);
        assert!(!sr_still_draining(&draining, 12));
        assert!(matches!(hand_off_sr(&mut feature, &mut draining, 12), SrHandoff::Clear(None)));
        assert!(draining.is_none());
    }

    #[test]
    fn a_draining_sr_stops_deferring_rr_after_the_most_dispatches() {
        let sr = Arc::new(9u32);
        let _held_forever = Arc::clone(&sr);
        let mut feature = Some(sr);
        let mut draining = None;
        assert!(matches!(hand_off_sr(&mut feature, &mut draining, 100), SrHandoff::Draining(Some(_))));
        assert!(sr_still_draining(&draining, 100 + SR_DRAIN_MOST_DISPATCHES - 1));
        assert!(!sr_still_draining(&draining, 100 + SR_DRAIN_MOST_DISPATCHES));
        assert!(matches!(
            hand_off_sr(&mut feature, &mut draining, 100 + SR_DRAIN_MOST_DISPATCHES),
            SrHandoff::Clear(None)
        ));
    }

    #[test]
    fn rr_guides_sharing_a_host_resource_get_one_transition_and_aliases_none() {
        let steps = plan_guide_steps(&[Some((0xA0, false, Some(2))), Some((0xA0, false, Some(2))), Some((0xB0, false, Some(4)))]);
        assert_eq!(steps, Ok(vec![GuideStep { at: 0, before: 2 }, GuideStep { at: 2, before: 4 }]));
        let steps = plan_guide_steps(&[Some((0xA0, true, Some(2))), None, Some((0xB0, false, None))]);
        assert_eq!(steps, Ok(vec![]));
    }

    #[test]
    fn an_undefined_rr_guide_rejects_the_dispatch_before_any_barrier() {
        let undefined = crate::barriers::LAYOUT_UNDEFINED;
        assert_eq!(plan_guide_steps(&[Some((0xA0, false, Some(2))), Some((0xB0, false, Some(undefined))), None]), Err(GuideUndefined { slot: 1 }));
        assert_eq!(plan_guide_steps(&[Some((0xA0, false, Some(undefined)))]), Err(GuideUndefined { slot: 0 }));
        assert_eq!(plan_guide_steps(&[Some((0xA0, true, Some(undefined)))]), Ok(vec![]));
    }

    #[test]
    fn a_title_entry_to_undefined_on_a_specular_guide_keeps_its_layout_for_ray_reconstruction() {
        use std::ptr::{from_ref, null};
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
        use windows::core::{IUnknown, Interface};

        #[repr(C)]
        struct BarrierGroup {
            kind: u32,
            count: u32,
            records: *const u8,
        }

        #[repr(C)]
        struct TextureRecord {
            sync: [u32; 2],
            access: [u32; 2],
            layout: [u32; 2],
            resource: usize,
            sub: [u32; 6],
            flags: u32,
            _pad: u32,
        }

        const GROUP_TEXTURE: u32 = 1;
        const TITLE_SHADER_RESOURCE: u32 = 6;
        const SYNC_PIXEL_SHADING: u32 = 0x10;
        const UNDEFINED: u32 = crate::barriers::LAYOUT_UNDEFINED;

        let Some(host) = crate::host::host() else {
            eprintln!("skip: no D3D12 device");
            return;
        };
        let _watch = crate::gbuffer::WATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let make = || {
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, CreationNodeMask: 1, VisibleNodeMask: 1, ..Default::default() };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 64,
                Height: 64,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            };
            let mut raw = null();
            assert_eq!(
                crate::resource::create_committed(
                    null(),
                    from_ref(&heap).cast(),
                    0,
                    from_ref(&desc).cast(),
                    D3D12_RESOURCE_STATE_COMMON.0 as u32,
                    null(),
                    &crate::resource::PAGEABLE_IIDS[0],
                    &mut raw,
                ),
                crate::object::S_OK
            );
            assert!(!raw.is_null());
            let owner = unsafe { IUnknown::from_raw(raw.cast_mut().cast()) };
            let copy = crate::resource::host_copy(raw).expect("host texture");
            (owner, copy)
        };
        let guides = [make(), make(), make()];
        let other = make();
        let title = |t: &(IUnknown, Arc<crate::resource::HostTexture>)| t.0.as_raw() as usize;
        assert!(guides.iter().chain([&other]).all(|t| !t.1.pooled()));
        let entries = |list: &crate::host::HostList, records: &[TextureRecord]| {
            let group = BarrierGroup { kind: GROUP_TEXTURE, count: records.len() as u32, records: records.as_ptr().cast() };
            crate::barriers::title_groups(list, 1, from_ref(&group).cast());
            crate::barriers::flush(list);
        };
        let entry = |resource: usize, sync: [u32; 2], access: [u32; 2], layout: [u32; 2], flags: u32| TextureRecord {
            sync,
            access,
            layout,
            resource,
            sub: crate::barriers::WHOLE,
            flags,
            _pad: 0,
        };
        let barrier = |list: &crate::host::HostList, resource: usize, sync: [u32; 2], access: [u32; 2], layout: [u32; 2]| {
            entries(list, &[entry(resource, sync, access, layout, 0)]);
        };
        let read = [crate::barriers::SYNC_ALL, SYNC_PIXEL_SHADING];
        let read_access = [crate::barriers::ACCESS_COMMON, crate::barriers::ACCESS_SHADER_RESOURCE];
        let gone = [SYNC_PIXEL_SHADING, crate::barriers::SYNC_NONE];
        let gone_access = [crate::barriers::ACCESS_SHADER_RESOURCE, crate::barriers::ACCESS_NO_ACCESS];

        crate::gbuffer::watch(true);
        let mut slots = [0usize; 8];
        slots[..3].copy_from_slice(&guides.each_ref().map(title));
        crate::gbuffer::targets_bound(&[29, 28, 28, 28, 34, 28, 0, 0, 45], &slots, 0x45);
        assert_eq!(crate::gbuffer::guide_slot(title(&guides[2])), Some(2));

        let list = host.new_list().expect("direct command list");
        list.mark_work();
        for t in guides.iter().chain([&other]) {
            barrier(&list, title(t), read, read_access, [crate::barriers::LAYOUT_COMMON, TITLE_SHADER_RESOURCE]);
        }
        let sampled = list.layout_of_now(&guides[2].1, 0);
        assert!(sampled.is_some_and(|layout| layout != UNDEFINED));
        barrier(&list, title(&guides[2]), gone, gone_access, [TITLE_SHADER_RESOURCE, UNDEFINED]);
        barrier(&list, title(&other), gone, gone_access, [TITLE_SHADER_RESOURCE, UNDEFINED]);
        assert_eq!(list.layout_of_now(&guides[2].1, 0), sampled, "the specular guide keeps its layout");
        assert_eq!(list.layout_of_now(&other.1, 0), Some(UNDEFINED), "a texture no guide comes from is left undefined");

        let plan = plan_rr_guides(&list, guides.each_ref().map(|t| title(t) as This)).expect("no guide undefined");
        assert_eq!(plan.textures.len(), 3);
        drop(transition_rr_guides(&list, &plan));
        list.close();
        host.execute(&[&list]);
        unsafe { host.device.GetDeviceRemovedReason() }.expect("device removed");
        assert_eq!(guides[2].1.layout_of(0), sampled, "the submitted layout of the specular guide is defined");

        const TITLE_RENDER_TARGET: u32 = 2;
        const SYNC_RENDER_TARGET: u32 = 0x40;
        const ACCESS_RENDER_TARGET: u32 = 0x8;
        const DISCARD: u32 = 1;
        let host_render_target = Some(TITLE_RENDER_TARGET);
        let undefined_sync = [crate::barriers::SYNC_NONE, SYNC_RENDER_TARGET];
        let undefined_access = [crate::barriers::ACCESS_NO_ACCESS, ACCESS_RENDER_TARGET];
        let to_target = [UNDEFINED, TITLE_RENDER_TARGET];
        let target_to_read = |list: &crate::host::HostList, t: &(IUnknown, Arc<crate::resource::HostTexture>)| {
            barrier(
                list,
                title(t),
                [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
                [ACCESS_RENDER_TARGET, crate::barriers::ACCESS_SHADER_RESOURCE],
                [TITLE_RENDER_TARGET, TITLE_SHADER_RESOURCE],
            );
        };
        let next_frame = |list: &crate::host::HostList| {
            for t in &guides {
                target_to_read(list, t);
            }
            let plan = plan_rr_guides(list, guides.each_ref().map(|t| title(t) as This)).expect("no guide undefined");
            assert_eq!(plan.textures.len(), 3);
            drop(transition_rr_guides(list, &plan));
        };

        for flags in [0, DISCARD] {
            let list = host.new_list().expect("direct command list");
            list.mark_work();
            for t in &guides {
                barrier(&list, title(t), gone, gone_access, [TITLE_SHADER_RESOURCE, UNDEFINED]);
            }
            for t in &guides {
                entries(&list, &[entry(title(t), undefined_sync, undefined_access, to_target, flags)]);
                assert_eq!(list.layout_of_now(&t.1, 0), host_render_target, "re-acquired in the list of the discard");
            }
            next_frame(&list);
            list.close();
            host.execute(&[&list]);
            unsafe { host.device.GetDeviceRemovedReason() }.expect("device removed");
        }

        let list = host.new_list().expect("direct command list");
        list.mark_work();
        barrier(&list, title(&guides[2]), gone, gone_access, [TITLE_SHADER_RESOURCE, UNDEFINED]);
        list.close();
        host.execute(&[&list]);
        assert_eq!(guides[2].1.layout_of(0), sampled, "a discard submitted alone leaves the guide defined");
        let list = host.new_list().expect("direct command list");
        list.mark_work();
        entries(&list, &[entry(title(&guides[2]), undefined_sync, undefined_access, to_target, DISCARD)]);
        assert_eq!(list.layout_of_now(&guides[2].1, 0), host_render_target, "re-acquired in a later list");
        entries(
            &list,
            &[
                entry(title(&guides[0]), gone, gone_access, [TITLE_SHADER_RESOURCE, UNDEFINED], 0),
                entry(title(&guides[0]), undefined_sync, undefined_access, to_target, 0),
                entry(title(&guides[1]), gone, gone_access, [TITLE_SHADER_RESOURCE, UNDEFINED], 0),
                entry(title(&guides[1]), undefined_sync, undefined_access, to_target, DISCARD),
            ],
        );
        for t in &guides[..2] {
            assert_eq!(list.layout_of_now(&t.1, 0), host_render_target, "discarded and re-acquired in one call");
        }
        next_frame(&list);
        list.close();
        host.execute(&[&list]);
        unsafe { host.device.GetDeviceRemovedReason() }.expect("device removed");
        assert!(guides.iter().all(|t| t.1.layout_of(0) == sampled));

        crate::gbuffer::watch(false);
        crate::gbuffer::clear();
        assert_eq!(crate::gbuffer::guide_slot(title(&guides[2])), None);
    }

    #[test]
    fn rr_guides_transition_and_restore_only_the_sampled_subresource() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

        let mut device: Option<ID3D12Device> = None;
        let mut texture: Option<ID3D12Resource> = None;
        unsafe {
            D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut device).unwrap();
            device
                .as_ref()
                .unwrap()
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                        Width: 16,
                        Height: 16,
                        DepthOrArraySize: 1,
                        MipLevels: 2,
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut texture,
                )
                .unwrap();
        }
        let common = crate::barriers::LAYOUT_COMMON;
        let plan = GuidePlan { textures: vec![(texture.unwrap(), common)] };
        let (to, back) = guide_barriers(&plan);
        assert_eq!((to.len(), back.len()), (1, 1));
        assert_eq!(to[0].sub, GUIDE_SAMPLED_SUB);
        assert_eq!(back[0].sub, GUIDE_SAMPLED_SUB);
        assert_ne!(to[0].sub, crate::barriers::WHOLE);
        assert_eq!(to[0].layout[0], common);
        assert_eq!(back[0].layout[1], common);
    }

    #[test]
    fn rr_hit_distance_param_explicitly_clears_persistent_ngx_map_when_missing_or_unwanted() {
        use std::collections::HashMap;
        use std::ffi::{CStr, c_void};

        #[repr(C)]
        struct FakeParams {
            head: Params,
            entries: HashMap<String, usize>,
        }

        unsafe extern "C" fn fake_set_d3d12(params: *mut Params, name: *const u8, value: *mut c_void) {
            let fake = unsafe { &mut *(params as *mut FakeParams) };
            let key = unsafe { CStr::from_ptr(name.cast()) }.to_string_lossy().into_owned();
            fake.entries.insert(key, value as usize);
        }

        unsafe extern "C" fn fake_set_ptr(params: *mut Params, name: *const u8, value: *const c_void) {
            let fake = unsafe { &mut *(params as *mut FakeParams) };
            let key = unsafe { CStr::from_ptr(name.cast()) }.to_string_lossy().into_owned();
            fake.entries.insert(key, value as usize);
        }

        let mut vtable = [0usize; 17];
        let layout = LAYOUTS[0];
        vtable[layout.set_d3d12] = fake_set_d3d12 as *const () as usize;
        vtable[layout.set_pointer] = fake_set_ptr as *const () as usize;
        let mut fake = FakeParams {
            head: Params { vtable: vtable.as_ptr() },
            entries: HashMap::new(),
        };
        let map = Map { params: (&raw mut fake.head), layout };

        let guides = [0xA100usize as *mut c_void, 0xA200usize as *mut c_void, 0xA300usize as *mut c_void];
        let camera = [[[0.0f32; 4]; 4]; 2];
        let tex_a = 0x1000_1000usize as *mut c_void;
        let tex_b = 0x2000_2000usize as *mut c_void;
        let tex_c = 0x3000_3000usize as *mut c_void;

        // Frame 1: valid guide -> binds guides, camera matrices, and tex_a.
        bind_rr_guide_params(&map, guides, tex_a, true, true, &camera);
        assert_eq!(fake.entries.get("DLSS.Input.DiffuseAlbedo").copied(), Some(guides[0] as usize));
        assert_eq!(fake.entries.get("DLSSD.SpecularHitDistance").copied(), Some(tex_a as usize));
        assert_eq!(fake.entries.get("WorldToViewMatrix").copied(), Some(camera[0].as_ptr() as usize));

        // Frame 2: failed snapshot -> MUST explicitly clear persistent map entry to null (not retain tex_a).
        bind_rr_guide_params(&map, guides, tex_a, true, false, &camera);
        assert_eq!(fake.entries.get("DLSSD.SpecularHitDistance").copied(), Some(0));

        // Frame 3: valid guide after recovery -> binds tex_b.
        bind_rr_guide_params(&map, guides, tex_b, true, true, &camera);
        assert_eq!(fake.entries.get("DLSSD.SpecularHitDistance").copied(), Some(tex_b as usize));

        // Frame 4: resize allocates new output tex_c, followed by failed snapshot -> clears to null.
        bind_rr_guide_params(&map, guides, tex_c, true, true, &camera);
        assert_eq!(fake.entries.get("DLSSD.SpecularHitDistance").copied(), Some(tex_c as usize));
        bind_rr_guide_params(&map, guides, tex_c, true, false, &camera);
        assert_eq!(fake.entries.get("DLSSD.SpecularHitDistance").copied(), Some(0));

        // Frame 5: wanted=false even with has_hit=true -> explicitly null.
        bind_rr_guide_params(&map, guides, tex_c, true, true, &camera);
        bind_rr_guide_params(&map, guides, tex_c, false, true, &camera);
        assert_eq!(fake.entries.get("DLSSD.SpecularHitDistance").copied(), Some(0));
    }

    #[test]
    fn rr_preset_hints_default_to_zero_and_honor_explicit_override() {
        let default_hints = rr_preset_hints(0);
        assert_eq!(
            default_hints,
            [
                (c"RayReconstruction.Hint.Render.Preset.DLAA", 0),
                (c"RayReconstruction.Hint.Render.Preset.UltraQuality", 0),
                (c"RayReconstruction.Hint.Render.Preset.Quality", 0),
                (c"RayReconstruction.Hint.Render.Preset.Balanced", 0),
                (c"RayReconstruction.Hint.Render.Preset.Performance", 0),
                (c"RayReconstruction.Hint.Render.Preset.UltraPerformance", 0),
            ]
        );

        // Explicit LARP_DLSS_RR_PRESET overrides (d=4, e=5, f=6) apply uniformly to all 6 modes.
        for explicit in [4u32, 5, 6] {
            let hints = rr_preset_hints(explicit);
            assert!(hints.iter().all(|&(_, v)| v == explicit));
            assert_eq!(hints.len(), 6);
        }
    }

    #[test]
    fn rr_on_to_rr_off_teardown_clears_gbuffer_watching_even_with_coexisting_sr_context() {
        let _watch = crate::gbuffer::WATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rr_ptr = 0x7001_0000usize;
        let sr_ptr = 0x7002_0000usize;
        register_live_context(rr_ptr, [2560, 1440], [3840, 2160], true);
        assert!(crate::gbuffer::watching());
        // Title creates new SR context before destroying old RR context:
        register_live_context(sr_ptr, [2560, 1440], [3840, 2160], false);
        unregister_live_context(rr_ptr);
        assert!(
            !crate::gbuffer::watching(),
            "destroying the last RR context must disarm G-buffer watching even when an SR context remains live"
        );
        unregister_live_context(sr_ptr);
        assert!(!crate::gbuffer::watching());
    }

    #[test]
    fn rr_camera_carries_once_and_expires_on_resize() {
        let mut carry = RrCameraCarry::default();
        let sizes = [[1280, 720], [2560, 1440]];
        let matrices = [[[1.0; 4]; 4]; 2];
        assert_eq!(carry.resolve(sizes, Some(matrices)), Some(matrices));
        assert_eq!(carry.resolve(sizes, None), Some(matrices));
        assert_eq!(carry.resolve(sizes, None), None);
        for resized in [[[1920, 1080], sizes[1]], [sizes[0], [3840, 2160]]] {
            assert_eq!(carry.resolve(sizes, Some(matrices)), Some(matrices));
            assert_eq!(carry.resolve(resized, None), None);
            assert_eq!(carry.resolve(sizes, None), None);
        }
    }

    #[test]
    fn rr_camera_rejects_identity_fallback_uses_gpu_cbv_and_validates_degenerate_planes() {
        crate::rrhit::clear_camera();
        clear_rr_camera();
        // Without a GPU CBV or CPU camera hook, RR MUST skip instead of feeding identity WorldToViewMatrix.
        assert_eq!(rr_camera_matrices([2560, 1440], [0.1, 1000.0], 1.0472, true), Err(RR_NO_CAMERA));

        let cam = crate::rrhit::GpuCamera {
            world_to_view_lh: [
                [0.0, 0.0, -1.0, 0.0],
                [-1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [10.0, -20.0, 30.0, 1.0],
            ],
            scale: [1.0, 16.0 / 9.0],
        };
        crate::rrhit::note_camera(cam, crate::frame::current());

        // Degenerate NaN planes or zero render dims still return Err(RR_NO_CAMERA).
        assert_eq!(rr_camera_matrices([0, 1440], [0.1, 100.0], 1.0, true), Err(RR_NO_CAMERA));
        assert_eq!(rr_camera_matrices([1920, 1080], [f32::NAN, 100.0], 1.0, true), Err(RR_NO_CAMERA));

        // Valid GPU CBV produces finite non-identity matrices and caches last-valid camera.
        let lh = rr_camera_matrices([2560, 1440], [0.1, 1000.0], 1.0472, true).expect("GPU CBV camera");
        assert_eq!(lh[0], cam.world_to_view_lh);
        assert!(lh[1].iter().flatten().all(|v| v.is_finite()));
        assert!(lh[1][0][0] > 0.0 && lh[1][1][1] > 0.0);

        // Clearing GPU_CAMERA without reset holds the last valid non-identity camera.
        crate::rrhit::clear_camera();
        assert_eq!(rr_camera_matrices([2560, 1440], [0.1, 1000.0], 1.0472, true), Ok(lh));

        // Reset clears last-valid cache -> returns Err again instead of identity.
        clear_rr_camera();
        assert_eq!(rr_camera_matrices([2560, 1440], [0.1, 1000.0], 1.0472, true), Err(RR_NO_CAMERA));

        // LARP_RR_CAMERA_RH preserves `WorldToView * ViewToClip` algebraically.
        assert!(!parse_rr_camera_rh(None));
        assert!(parse_rr_camera_rh(Some("1")));
        let rh = apply_rr_camera_rh(lh);
        for i in 0..4 {
            for j in 0..4 {
                let prod_lh: f32 = (0..4).map(|k| lh[0][i][k] * lh[1][k][j]).sum();
                let prod_rh: f32 = (0..4).map(|k| rh[0][i][k] * rh[1][k][j]).sum();
                assert!((prod_lh - prod_rh).abs() < 1e-4, "WTV*VTC mismatch at ({i},{j}): {prod_lh} vs {prod_rh}");
            }
        }
    }

    #[test]
    fn rr_denoising_hands_back_to_stock_only_after_a_sustained_sr_fallback() {
        let mut runs = RrDenoiseRuns::new();
        for _ in 0..RR_STOCK_AFTER_FALLBACKS {
            assert!(runs.evaluated(false));
        }
        assert!(!runs.evaluated(false), "the fifth consecutive fallback restores the stock denoisers");
        for _ in 1..RR_RAW_AFTER_RECONSTRUCTIONS {
            assert!(!runs.evaluated(true));
        }
        assert!(runs.evaluated(true), "sixteen reconstructed frames bypass the stock denoisers again");

        let mut flicker = RrDenoiseRuns::new();
        for _ in 0..40 {
            for _ in 0..RR_STOCK_AFTER_FALLBACKS {
                assert!(flicker.evaluated(false));
            }
            assert!(flicker.evaluated(true), "a single RR frame resets the fallback run");
        }
    }

    #[test]
    fn rr_idle_grace_keeps_rr_resident_except_on_tight_vram_at_native() {
        assert_eq!(rr_idle_grace(false), 300);
        assert_eq!(rr_idle_grace(true), 8);
        assert!(vram_tight_for([3840, 2160], [3840, 2160], 16_303));
        assert!(vram_tight_for([3456, 1944], [3840, 2160], 12_282));
        assert!(!vram_tight_for([3840, 2160], [3840, 2160], 32_607), "a 32 GiB card is never tight");
        assert!(!vram_tight_for([2560, 1440], [3840, 2160], 16_303), "Quality mode is not near native");
        assert!(!vram_tight_for([3840, 2160], [3840, 2160], 0), "unknown VRAM keeps the long grace");
    }

    #[test]
    fn rr_creation_keeps_a_pinned_sr_resident_unless_vram_is_tight() {
        let backoff = Mutex::new(SrBackoff::new());
        assert!(sr_hand_off_on_rr_create(&backoff, false, SrRoom::Release));
        backoff.lock().unwrap().pinned = true;
        assert!(!sr_hand_off_on_rr_create(&backoff, false, SrRoom::Release), "a pinned SR stays resident across RR creates");
        assert!(sr_hand_off_on_rr_create(&backoff, true, SrRoom::Release), "Native/DLAA under 16 GiB still hands SR off");
    }

    #[test]
    fn rr_creation_keeps_sr_resident_on_a_card_with_room_unless_vram_is_tight() {
        let backoff = Mutex::new(SrBackoff::new());
        assert!(!sr_hand_off_on_rr_create(&backoff, false, SrRoom::Resident), "a card with room keeps SR across RR creates");
        assert!(sr_hand_off_on_rr_create(&backoff, false, SrRoom::Release), "low memory or pressure hands SR off");
        assert!(sr_hand_off_on_rr_create(&backoff, true, SrRoom::Resident), "Native/DLAA under 16 GiB still hands SR off");
        backoff.lock().unwrap().pinned = true;
        assert!(!sr_hand_off_on_rr_create(&backoff, false, SrRoom::Release));
        assert!(sr_hand_off_on_rr_create(&backoff, false, SrRoom::Pressed), "past the VRAM target hands even a pinned SR off");
    }

    #[test]
    fn idle_rr_detaches_promptly_on_mode_switch_or_after_sr_fallback_grace() {
        let slot = Mutex::new(FeatureSlot {
            feature: Some(Arc::new(Feature {
                handle: 0,
                params: 0,
                history: History::default(),
                render: [2560, 1440],
                output: [3840, 2160],
                auto_exposure: false,
                preset: 0,
                quality: 2,
                camera: Mutex::new([[[0.0; 4]; 4]; 2]),
                idle_release: AtomicBool::new(false),
            })),
            refused: None,
            idle: SrIdle::default(),
        });
        let grace = rr_idle_grace(false);
        for _ in 1..grace {
            assert!(detach_idle_rr(&slot, true, false, grace).is_none());
        }
        let detached = detach_idle_rr(&slot, true, false, grace).expect("RR detached at grace");
        assert!(detached.idle_release.load(Relaxed));
        assert!(slot.lock().unwrap().feature.is_none());

        // Immediate mode switch detaches on the very first frame.
        slot.lock().unwrap().feature = Some(detached);
        assert!(detach_idle_rr(&slot, false, true, grace).is_some());
        assert!(slot.lock().unwrap().feature.is_none());
    }

    #[test]
    fn reactive_mask_rejects_unsupported_states() {
        for state in [None, Some(0), Some(1 << 7), Some(1 << 6), Some(0x8000_0004), Some(2 | 4)] {
            let (input, restore) = super::reactive_input::<u32, _>(
                state,
                false,
                |_, _| panic!("unexpected barrier"),
                || panic!("unexpected input"),
            );
            assert_eq!(input, None);
            assert!(restore.is_none());
        }
    }

    #[test]
    fn reactive_mask_alias_and_compute_read_skip_transitions() {
        let (input, restore) = super::reactive_input(
            Some(crate::ffx::STATE_UNORDERED_ACCESS),
            true,
            |_, _| panic!("producer state does not apply to placed alias"),
            || Some(7),
        );
        assert_eq!(input, Some(7));
        assert!(restore.is_none());

        for state in [4, 4 | 8, 4 | 16] {
            let (input, restore) = super::reactive_input(
                Some(state),
                false,
                |_, _| panic!("unexpected barrier"),
                || Some(7),
            );
            assert_eq!(input, Some(7));
            assert!(restore.is_none());
        }
    }

    #[test]
    fn reactive_mask_transitions_and_raii_restores_on_drop_or_missing_input() {
        use std::cell::RefCell;
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum Step {
            Barrier(u32, u32),
            Lookup,
            Eval,
        }
        use Step::*;
        for (state, before) in [(1, 0), (2, 8), (8, 0x80), (16, 0x800), (32, 0x400), (256, 4), (512, 0x10)] {
            for found in [false, true] {
                let trace = RefCell::new(Vec::new());
                {
                    let (input, restore) = super::reactive_input(
                        Some(state),
                        false,
                        |from, to| trace.borrow_mut().push(Barrier(from, to)),
                        || {
                            trace.borrow_mut().push(Lookup);
                            found.then_some(7)
                        },
                    );
                    if !found {
                        assert_eq!(input, None);
                        assert!(restore.is_none());
                    } else {
                        assert_eq!(input, Some(7));
                        assert!(restore.is_some());
                        trace.borrow_mut().push(Eval);
                    }
                }
                let expected = if found {
                    vec![
                        Barrier(before, super::MASK_READ),
                        Lookup,
                        Eval,
                        Barrier(super::MASK_READ, before),
                    ]
                } else {
                    vec![
                        Barrier(before, super::MASK_READ),
                        Lookup,
                        Barrier(super::MASK_READ, before),
                    ]
                };
                assert_eq!(*trace.borrow(), expected, "state={state:#x} found={found}");
            }
        }
    }
}

#[cfg(test)]
mod sr_idle_tests {
    use super::*;
    use std::cell::Cell;

    const ASKED: ([u32; 2], [u32; 2], bool, u32, i32) = ([1280, 720], [2560, 1440], false, 0, 0);
    const RESIZED: ([u32; 2], [u32; 2], bool, u32, i32) = ([1920, 1080], [3840, 2160], false, 0, 0);

    fn feature() -> Arc<Feature> {
        Arc::new(Feature {
            handle: 0,
            params: 0,
            history: History::default(),
            render: [1280, 720],
            output: [2560, 1440],
            auto_exposure: false,
            preset: 0,
            quality: 0,
            camera: Mutex::new([[[0.0; 4]; 4]; 2]),
            idle_release: AtomicBool::new(false),
        })
    }

    struct Ctx<'a> {
        slot: Mutex<FeatureSlot>,
        backoff: &'a Mutex<SrBackoff>,
        dispatches: Cell<u64>,
    }

    impl<'a> Ctx<'a> {
        fn empty(backoff: &'a Mutex<SrBackoff>) -> Self {
            Self { slot: Mutex::default(), backoff, dispatches: Cell::new(0) }
        }

        fn resident(backoff: &'a Mutex<SrBackoff>) -> Self {
            let ctx = Self::empty(backoff);
            assert_eq!(ctx.sr(Instant::now(), ASKED, true), None);
            ctx
        }

        fn next(&self) -> u64 {
            self.dispatches.set(self.dispatches.get() + 1);
            self.dispatches.get()
        }

        fn rr(&self, enabled: bool) -> Option<(Arc<Feature>, u32)> {
            self.rr_in(enabled, SrRoom::Release)
        }

        fn rr_in(&self, enabled: bool, room: SrRoom) -> Option<(Arc<Feature>, u32)> {
            detach_idle_sr(&self.slot, self.backoff, enabled, room, self.next())
        }

        fn rr_frames(&self, enabled: bool, frames: u32) -> u32 {
            self.rr_frames_in(SrRoom::Release, enabled, frames)
        }

        fn rr_frames_in(&self, room: SrRoom, enabled: bool, frames: u32) -> u32 {
            (0..frames).map(|_| u32::from(self.rr_in(enabled, room).is_some())).sum()
        }

        fn until_release(&self, limit: u32) -> Option<u32> {
            (1..=limit).find(|_| self.rr(true).is_some())
        }

        fn sr_at(&self, dispatch: u64, now: Instant, asked: ([u32; 2], [u32; 2], bool, u32, i32), made: bool) -> Option<SrRecreate> {
            let mut slot = self.slot.lock().unwrap();
            sr_dispatched(&mut slot, dispatch);
            if slot.feature.is_some() || slot.refused == Some(asked) {
                return None;
            }
            install(&mut slot, false, asked, made.then(feature), self.backoff, || now).1
        }

        fn sr(&self, now: Instant, asked: ([u32; 2], [u32; 2], bool, u32, i32), made: bool) -> Option<SrRecreate> {
            let dispatch = self.next();
            self.sr_at(dispatch, now, asked, made)
        }

        fn resident_now(&self) -> bool {
            self.slot.lock().unwrap().feature.is_some()
        }
    }

    #[test]
    fn rr_frames_release_the_idle_sr_feature_at_the_grace() {
        let backoff = Mutex::new(SrBackoff::new());
        let ctx = Ctx::resident(&backoff);
        let kept = Arc::downgrade(ctx.slot.lock().unwrap().feature.as_ref().unwrap());
        assert_eq!(ctx.rr_frames(true, 179), 0);
        assert!(ctx.resident_now());
        let (feature, grace) = ctx.rr(true).unwrap();
        assert_eq!(grace, 180);
        assert!(Arc::ptr_eq(&feature, &kept.upgrade().unwrap()));
        assert!(!ctx.resident_now());
        assert!(ctx.slot.lock().unwrap().idle.released);
        drop(feature);
        assert!(kept.upgrade().is_none());
    }

    #[test]
    fn only_the_detached_feature_is_marked_for_release_telemetry() {
        let backoff = Mutex::new(SrBackoff::new());
        let ctx = Ctx::resident(&backoff);
        let resident_feature = ctx.slot.lock().unwrap().feature.clone().unwrap();
        assert_eq!(ctx.rr_frames(true, 179), 0);
        assert!(!resident_feature.idle_release.load(Relaxed));
        let (detached, _) = ctx.rr(true).unwrap();
        assert!(Arc::ptr_eq(&detached, &resident_feature));
        assert!(detached.idle_release.load(Relaxed));
        assert!(!feature().idle_release.load(Relaxed));
    }

    #[test]
    fn an_sr_evaluation_restarts_the_idle_count() {
        let backoff = Mutex::new(SrBackoff::new());
        let ctx = Ctx::resident(&backoff);
        assert_eq!(ctx.rr_frames(true, 179), 0);
        assert_eq!(ctx.slot.lock().unwrap().idle.frames, 179);
        assert_eq!(ctx.sr(Instant::now(), ASKED, true), None);
        assert_eq!(ctx.slot.lock().unwrap().idle.frames, 0);
        assert_eq!(ctx.until_release(10_000), Some(180));
    }

    #[test]
    fn an_rr_success_from_a_dispatch_before_the_last_sr_one_is_not_counted() {
        let backoff = Mutex::new(SrBackoff::new());
        let ctx = Ctx::empty(&backoff);
        let earlier = ctx.next();
        let later = ctx.next();
        assert_eq!(ctx.sr_at(later, Instant::now(), ASKED, true), None);
        assert!(ctx.resident_now());
        assert!(detach_idle_sr(&ctx.slot, &backoff, true, SrRoom::Release, earlier).is_none());
        assert!(detach_idle_sr(&ctx.slot, &backoff, true, SrRoom::Release, later).is_none());
        assert_eq!(ctx.slot.lock().unwrap().idle.frames, 0);
        assert_eq!(ctx.until_release(10_000), Some(180));
    }

    #[test]
    fn nothing_is_counted_or_released_while_no_sr_feature_is_resident() {
        let backoff = Mutex::new(SrBackoff::new());
        let ctx = Ctx::empty(&backoff);
        assert_eq!(ctx.rr_frames(true, 10_000), 0);
        assert_eq!(ctx.slot.lock().unwrap().idle.frames, 0);
        assert!(!ctx.slot.lock().unwrap().idle.released);
    }

    #[test]
    fn recreates_step_the_grace_180_600_1800_and_stay_at_1800() {
        let backoff = Mutex::new(SrBackoff::new());
        let ctx = Ctx::resident(&backoff);
        let start = Instant::now();
        assert_eq!(ctx.until_release(10_000), Some(180));
        assert_eq!(ctx.sr(start, ASKED, true), Some(SrRecreate::Stepped { grace: 600 }));
        assert_eq!(ctx.until_release(10_000), Some(600));
        assert_eq!(ctx.sr(start + Duration::from_secs(100), ASKED, true), Some(SrRecreate::Stepped { grace: 1800 }));
        assert_eq!(ctx.until_release(10_000), Some(1800));
        assert_eq!(ctx.sr(start + Duration::from_secs(200), ASKED, true), Some(SrRecreate::Stepped { grace: 1800 }));
        assert_eq!(ctx.until_release(10_000), Some(1800));
        assert!(!backoff.lock().unwrap().pinned);
    }

    #[test]
    fn an_sr_dispatch_with_its_feature_still_resident_is_no_recreate() {
        let backoff = Mutex::new(SrBackoff::new());
        let ctx = Ctx::resident(&backoff);
        assert_eq!(ctx.rr_frames(true, 100), 0);
        assert_eq!(ctx.sr(Instant::now(), ASKED, true), None);
        assert_eq!(backoff.lock().unwrap().grace(), 180);
        assert!(backoff.lock().unwrap().recreated.is_empty());
    }

    #[test]
    fn a_failed_or_refused_creation_is_no_recreate_until_one_succeeds() {
        let backoff = Mutex::new(SrBackoff::new());
        let ctx = Ctx::resident(&backoff);
        let start = Instant::now();
        assert_eq!(ctx.until_release(10_000), Some(180));
        assert_eq!(ctx.sr(start, ASKED, false), None);
        assert_eq!(ctx.slot.lock().unwrap().refused, Some(ASKED));
        assert_eq!(ctx.sr(start + Duration::from_secs(1), ASKED, true), None);
        {
            let slot = ctx.slot.lock().unwrap();
            assert!(slot.idle.released);
            assert!(slot.feature.is_none());
        }
        assert!(backoff.lock().unwrap().recreated.is_empty());
        assert_eq!(backoff.lock().unwrap().grace(), 180);
        assert_eq!(ctx.sr(start + Duration::from_secs(2), RESIZED, true), Some(SrRecreate::Stepped { grace: 600 }));
        let slot = ctx.slot.lock().unwrap();
        assert!(!slot.idle.released);
        assert!(slot.feature.is_some());
        assert_eq!(slot.refused, None);
        assert_eq!(backoff.lock().unwrap().recreated.len(), 1);
    }

    #[test]
    fn a_third_recreate_within_60_s_pins_sr_for_the_session() {
        let backoff = Mutex::new(SrBackoff::new());
        let ctx = Ctx::resident(&backoff);
        let start = Instant::now();
        for (at, expected) in [
            (0, SrRecreate::Stepped { grace: 600 }),
            (20, SrRecreate::Stepped { grace: 1800 }),
            (40, SrRecreate::Pinned),
        ] {
            assert!(ctx.until_release(10_000).is_some());
            assert_eq!(ctx.sr(start + Duration::from_secs(at), ASKED, true), Some(expected));
        }
        assert!(backoff.lock().unwrap().pinned);
        assert_eq!(ctx.rr_frames(true, 100_000), 0);
        assert!(ctx.resident_now());
    }

    #[test]
    fn the_pin_is_shared_by_every_context_and_outlives_them() {
        let backoff = Mutex::new(SrBackoff::new());
        let start = Instant::now();
        let contexts = [Ctx::resident(&backoff), Ctx::resident(&backoff), Ctx::resident(&backoff), Ctx::resident(&backoff)];
        for ctx in &contexts {
            assert_eq!(ctx.until_release(10_000), Some(180));
        }
        let made: Vec<_> = contexts
            .iter()
            .zip([0, 20, 40, 50])
            .map(|(ctx, at)| ctx.sr(start + Duration::from_secs(at), ASKED, true))
            .collect();
        assert_eq!(
            made,
            [Some(SrRecreate::Stepped { grace: 600 }), Some(SrRecreate::Stepped { grace: 1800 }), Some(SrRecreate::Pinned), None]
        );
        assert!(contexts.iter().all(Ctx::resident_now));
        assert!(contexts.iter().all(|ctx| !ctx.slot.lock().unwrap().idle.released));
        drop(contexts);
        let fresh = Ctx::resident(&backoff);
        assert_eq!(fresh.rr_frames(true, 100_000), 0);
        assert!(fresh.resident_now());
    }

    #[test]
    fn recreates_more_than_60_s_apart_never_pin() {
        let backoff = Mutex::new(SrBackoff::new());
        let ctx = Ctx::resident(&backoff);
        let start = Instant::now();
        for at in [0, 61, 122, 183, 244] {
            assert!(ctx.until_release(10_000).is_some());
            assert!(matches!(ctx.sr(start + Duration::from_secs(at), ASKED, true), Some(SrRecreate::Stepped { .. })));
        }
        assert!(!backoff.lock().unwrap().pinned);
        assert_eq!(ctx.until_release(10_000), Some(1800));
    }

    #[test]
    fn the_flip_window_slides_and_includes_exactly_60_s() {
        let start = Instant::now();
        let at = |secs: u64| start + Duration::from_secs(secs);
        let mut backoff = SrBackoff::new();
        for secs in [0, 30, 61] {
            assert!(matches!(backoff.recreated(at(secs)), Some(SrRecreate::Stepped { .. })));
        }
        assert!(!backoff.pinned);
        assert_eq!(backoff.recreated(at(90)), Some(SrRecreate::Pinned));
        assert_eq!(backoff.recreated(at(91)), None);
        let mut edge = SrBackoff::new();
        edge.recreated(at(0));
        edge.recreated(at(30));
        assert_eq!(edge.recreated(at(60)), Some(SrRecreate::Pinned));
        let mut past = SrBackoff::new();
        past.recreated(at(0));
        past.recreated(at(30));
        assert!(matches!(past.recreated(at(61)), Some(SrRecreate::Stepped { .. })));
        assert!(!past.pinned);
    }

    #[test]
    fn the_switch_is_on_unless_it_says_off() {
        for value in [None, Some(""), Some("1"), Some("on"), Some("true"), Some("yes"), Some(" YES "), Some("maybe")] {
            assert!(sr_idle_release_flag(value.map(std::ffi::OsStr::new)), "{value:?}");
        }
        for value in ["0", "off", "false", "no", " OFF ", "No"] {
            assert!(!sr_idle_release_flag(Some(std::ffi::OsStr::new(value))), "{value:?}");
        }
    }

    #[test]
    fn a_disabled_switch_keeps_sr_resident() {
        let backoff = Mutex::new(SrBackoff::new());
        let ctx = Ctx::resident(&backoff);
        assert_eq!(ctx.rr_frames(false, 100_000), 0);
        assert!(ctx.resident_now());
        assert_eq!(ctx.rr_frames(true, 180), 1);
        assert!(!ctx.resident_now());
    }

    const SOAK_RR_FRAMES_BETWEEN_FALLBACKS: u32 = 9_750;

    fn soak_cadence(room: SrRoom) -> (u32, usize) {
        let backoff = Mutex::new(SrBackoff::new());
        let ctx = Ctx::resident(&backoff);
        let start = Instant::now();
        let (mut released, mut recreated) = (0, 0);
        for fallback in 0..25 {
            released += ctx.rr_frames_in(room, true, SOAK_RR_FRAMES_BETWEEN_FALLBACKS);
            recreated += usize::from(ctx.sr(start + Duration::from_secs(150 * fallback), ASKED, true).is_some());
        }
        (released, recreated)
    }

    #[test]
    fn a_card_with_room_never_recreates_sr_at_the_soak_fallback_cadence() {
        assert_eq!(soak_cadence(SrRoom::Resident), (0, 0));
        assert_eq!(soak_cadence(SrRoom::Release), (25, 25));
    }

    #[test]
    fn a_kept_sr_feature_frees_on_the_first_frame_past_the_vram_target() {
        let backoff = Mutex::new(SrBackoff::new());
        let ctx = Ctx::resident(&backoff);
        assert_eq!(ctx.rr_frames_in(SrRoom::Resident, true, 100_000), 0);
        assert!(ctx.resident_now());
        assert!(!ctx.slot.lock().unwrap().idle.released);
        let (feature, idle_frames) = ctx.rr_in(true, SrRoom::Pressed).expect("freed on the first pressed RR frame");
        assert_eq!(idle_frames, 1);
        assert!(feature.idle_release.load(Relaxed));
        assert!(!ctx.resident_now());
        assert!(ctx.slot.lock().unwrap().idle.released);
        assert_eq!(ctx.sr(Instant::now(), ASKED, true), Some(SrRecreate::Stepped { grace: 600 }));
    }

    #[test]
    fn confirmed_pressure_frees_sr_within_the_grace_and_through_the_session_pin() {
        let backoff = Mutex::new(SrBackoff::new());
        let fresh = Ctx::resident(&backoff);
        assert_eq!(fresh.rr_frames_in(SrRoom::Release, true, 10), 0, "unpressed frames wait for the 180-frame grace");
        assert!(fresh.rr_in(true, SrRoom::Pressed).is_some(), "pressure skips the rest of the grace");
        let pinned = Mutex::new(SrBackoff::new());
        pinned.lock().unwrap().pinned = true;
        let ctx = Ctx::resident(&pinned);
        assert_eq!(ctx.rr_frames_in(SrRoom::Release, true, 100_000), 0, "the pin holds without pressure");
        assert!(ctx.resident_now());
        assert!(ctx.rr_in(true, SrRoom::Pressed).is_some(), "pressure overrides the session pin");
        assert!(!ctx.resident_now());
        let off = Ctx::resident(&pinned);
        assert_eq!(off.rr_frames_in(SrRoom::Pressed, false, 10), 0, "LARP_DLSS_SR_IDLE_RELEASE=0 still keeps SR");
        assert!(off.resident_now());
    }

    #[test]
    fn unverified_headroom_after_a_resident_streak_waits_a_full_grace() {
        let backoff = Mutex::new(SrBackoff::new());
        let ctx = Ctx::resident(&backoff);
        assert_eq!(ctx.rr_frames_in(SrRoom::Resident, true, 100_000), 0);
        assert_eq!(ctx.rr_frames_in(SrRoom::Release, true, 179), 0, "a telemetry gap alone frees nothing at once");
        assert_eq!(ctx.rr_frames_in(SrRoom::Resident, true, 1), 0);
        assert_eq!(ctx.rr_frames_in(SrRoom::Release, true, 179), 0, "headroom seen again restarts the count");
        let (_, idle_frames) = ctx.rr_in(true, SrRoom::Release).expect("freed after 180 unverified frames in a row");
        assert_eq!(idle_frames, 180);
    }

    #[test]
    fn a_kept_sr_feature_is_still_replaced_on_a_resize() {
        let backoff = Mutex::new(SrBackoff::new());
        let ctx = Ctx::resident(&backoff);
        assert_eq!(ctx.rr_frames_in(SrRoom::Resident, true, 10_000), 0);
        let kept = Arc::downgrade(ctx.slot.lock().unwrap().feature.as_ref().unwrap());
        let (old, recreate) = install(&mut ctx.slot.lock().unwrap(), false, RESIZED, Some(feature()), &backoff, Instant::now);
        let old = old.expect("the old size is handed back to retire");
        assert!(Arc::ptr_eq(&old, &kept.upgrade().unwrap()));
        assert_eq!(recreate, None);
        drop(old);
        assert!(kept.upgrade().is_none());
        assert!(ctx.resident_now());
    }

    #[test]
    fn only_a_card_over_14_gib_with_verified_headroom_and_no_low_memory_or_tight_dlaa_keeps_sr_resident() {
        use crate::cardmem::Headroom::{Clear as Verified, NearTarget, PastTarget as Pressed, Unpublished, Unreported};
        for (low_memory, dedicated_mib, headroom, tight, room) in [
            (false, 32_187, Verified, false, SrRoom::Resident),
            (false, 24_564, Verified, false, SrRoom::Resident),
            (false, 16_303, Verified, false, SrRoom::Resident),
            (false, 14_337, Verified, false, SrRoom::Resident),
            (false, 14_336, Verified, false, SrRoom::Release),
            (false, 12_282, Verified, false, SrRoom::Release),
            (false, 8_188, Verified, false, SrRoom::Release),
            (false, 0, Verified, false, SrRoom::Release),
            (true, 32_187, Verified, false, SrRoom::Release),
            (true, 12_282, Verified, false, SrRoom::Release),
            (false, 32_187, NearTarget, false, SrRoom::Release),
            (false, 32_187, Unreported, false, SrRoom::Release),
            (false, 32_187, Unpublished, false, SrRoom::Release),
            (false, 16_303, Unreported, false, SrRoom::Release),
            (false, 16_303, Verified, true, SrRoom::Release),
            (false, 32_187, Pressed, false, SrRoom::Pressed),
            (true, 32_187, Pressed, false, SrRoom::Pressed),
            (false, 12_282, Pressed, false, SrRoom::Pressed),
            (false, 16_303, Pressed, true, SrRoom::Pressed),
            (false, 0, Pressed, false, SrRoom::Pressed),
        ] {
            assert_eq!(
                sr_room(low_memory, dedicated_mib, headroom, tight),
                room,
                "{low_memory} {dedicated_mib} {headroom:?} {tight}"
            );
        }
        assert_eq!(
            sr_room(false, 16_303, Verified, vram_tight_for([3840, 2160], [3840, 2160], 16_303)),
            SrRoom::Release,
            "Native/DLAA on a 16 GiB card keeps the idle release"
        );
        assert_eq!(sr_room(false, 16_303, Verified, vram_tight_for([2560, 1440], [3840, 2160], 16_303)), SrRoom::Resident);
    }

    #[test]
    fn a_contended_look_keeps_a_warm_sr_and_still_shows_published_pressure() {
        use crate::cardmem::{Figures, hold_look_for_test, publish_headroom, read_headroom};
        const GIB: u64 = 1 << 30;
        let card = |used: u64| Figures { budget: 32 * GIB, system: 32 * GIB, used, non_local: [0, 0] };
        let word = std::sync::atomic::AtomicU8::new(0);
        let backoff = Mutex::new(SrBackoff::new());
        let ctx = Ctx::resident(&backoff);
        publish_headroom(&word, Some(card(16 * GIB)));
        hold_look_for_test(|| {
            assert!(crate::cardmem::figures_readonly(false).is_none(), "try_lock on the held look reads nothing");
            let room = sr_room(false, 32_187, read_headroom(&word), false);
            assert_eq!(room, SrRoom::Resident);
            assert!(!sr_hand_off_on_rr_create(&backoff, false, room), "RR creation keeps the warm SR");
            assert_eq!(ctx.rr_frames_in(room, true, 100_000), 0);
            assert!(ctx.resident_now());
        });
        backoff.lock().unwrap().pinned = true;
        publish_headroom(&word, Some(card(31 * GIB)));
        hold_look_for_test(|| {
            let room = sr_room(false, 32_187, read_headroom(&word), false);
            assert_eq!(room, SrRoom::Pressed, "published pressure shows through the held look");
            assert!(sr_hand_off_on_rr_create(&backoff, false, room));
            assert!(ctx.rr_in(true, room).is_some(), "pressure frees the pinned SR");
            assert!(!ctx.resident_now());
        });
    }

    #[test]
    fn low_memory_is_on_only_when_it_says_on() {
        for value in ["1", "on", "true", "yes", " ON ", "Yes"] {
            assert!(low_memory_flag(Some(std::ffi::OsStr::new(value))), "{value:?}");
        }
        for value in [None, Some(""), Some("0"), Some("off"), Some("auto"), Some("maybe")] {
            assert!(!low_memory_flag(value.map(std::ffi::OsStr::new)), "{value:?}");
        }
    }

    #[test]
    fn detaching_hands_back_the_only_share_with_both_locks_free() {
        let backoff = Mutex::new(SrBackoff::new());
        let ctx = Ctx::resident(&backoff);
        assert_eq!(ctx.rr_frames(true, 179), 0);
        let detached = ctx.rr(true);
        assert!(ctx.slot.try_lock().is_ok());
        assert!(backoff.try_lock().is_ok());
        let (feature, _) = detached.unwrap();
        assert_eq!(Arc::strong_count(&feature), 1);
    }

    #[test]
    fn model_folders_checks_dlss_before_streamline_fallback() {
        let root = std::env::temp_dir().join(format!("larp-dlss-dedupe-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let dlss_dir = root.join("dlss");
        let sl_dir = root.join("streamline");
        std::fs::create_dir_all(&dlss_dir).unwrap();
        std::fs::create_dir_all(&sl_dir).unwrap();

        let folders = super::model_folders_from(None, Some(&root));
        assert_eq!(folders.len(), 2);
        assert_eq!(folders[0], dlss_dir.to_string_lossy());
        assert_eq!(folders[1], sl_dir.to_string_lossy());

        // When only streamline exists (deduplicated release), it is used cleanly.
        let _ = std::fs::remove_dir_all(&dlss_dir);
        let fallback_only = super::model_folders_from(None, Some(&root));
        assert_eq!(fallback_only, vec![sl_dir.to_string_lossy().into_owned()]);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rr_mask_mode_defaults_to_bias_supports_responsivity_and_keeps_sr_default_off() {
        use super::{
            ReactiveMode, RrMaskMode, parse_reactive_env, parse_rr_mask_env, parse_rr_sanitize_color_env,
            rr_mask_binding,
        };
        // SR default stays Off (DLSS §3.15).
        assert_eq!(parse_reactive_env(None), ReactiveMode::Off);
        // RR mask defaults to Bias, supports Responsivity (R16_FLOAT) and Off.
        assert_eq!(parse_rr_mask_env(None), RrMaskMode::Bias);
        assert_eq!(parse_rr_mask_env(Some("")), RrMaskMode::Bias);
        assert_eq!(parse_rr_mask_env(Some("bias")), RrMaskMode::Bias);
        assert_eq!(parse_rr_mask_env(Some("responsivity")), RrMaskMode::Responsivity);
        assert_eq!(parse_rr_mask_env(Some("R16F")), RrMaskMode::Responsivity);
        assert_eq!(parse_rr_mask_env(Some("off")), RrMaskMode::Off);
        assert_eq!(parse_rr_mask_env(Some("0")), RrMaskMode::Off);

        // RR InColor sanitization defaults ON, disables cleanly with 0/off/false.
        assert!(parse_rr_sanitize_color_env(None));
        assert!(parse_rr_sanitize_color_env(Some("1")));
        assert!(!parse_rr_sanitize_color_env(Some("0")));
        assert!(!parse_rr_sanitize_color_env(Some("off")));

        // Binding contract: Bias -> DLSS.Input.Bias.Current.Color.Mask only; Responsivity -> DLSSD.ResponsivityMask only.
        let dummy = 0x1234usize as *mut std::ffi::c_void;
        assert_eq!(rr_mask_binding(RrMaskMode::Bias, dummy), (dummy, std::ptr::null_mut()));
        assert_eq!(rr_mask_binding(RrMaskMode::Responsivity, dummy), (std::ptr::null_mut(), dummy));
        assert_eq!(rr_mask_binding(RrMaskMode::Off, dummy), (std::ptr::null_mut(), std::ptr::null_mut()));
        assert_eq!(
            super::mask_combine::RrMaskFormat::BiasR8Unorm.dxgi(),
            windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8_UNORM
        );
        assert_eq!(
            super::mask_combine::RrMaskFormat::ResponsivityR16Float.dxgi(),
            windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R16_FLOAT
        );
    }

    #[test]
    fn cross_list_guide_layout_sees_unsubmitted_list_a_non_undefined_layout_and_rejects_discarded() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let list_a = host.new_list().expect("list A");
        let list_b = host.new_list().expect("list B");
        let mut tex: Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource> = None;
        let desc = windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC {
            Dimension: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        let heap = windows::Win32::Graphics::Direct3D12::D3D12_HEAP_PROPERTIES {
            Type: windows::Win32::Graphics::Direct3D12::D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        unsafe {
            host.device
                .CreateCommittedResource(
                    &heap,
                    windows::Win32::Graphics::Direct3D12::D3D12_HEAP_FLAG_NONE,
                    &desc,
                    windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut tex,
                )
                .unwrap();
        }
        let copy = std::sync::Arc::new(crate::resource::HostTexture::new_for_test(
            tex.unwrap(),
            crate::barriers::LAYOUT_UNDEFINED,
        ));
        // Before List A records anything: both layout_of_now and guide_layout_of_now see LAYOUT_UNDEFINED.
        assert_eq!(list_b.layout_of_now(&copy, 0), Some(crate::barriers::LAYOUT_UNDEFINED));
        assert_eq!(list_b.guide_layout_of_now(&copy, 0), Some(crate::barriers::LAYOUT_UNDEFINED));

        // List A records UNDEFINED -> SHADER_RESOURCE without submitting yet.
        let [enter, leave] = crate::barriers::around(
            &copy.texture,
            crate::barriers::WHOLE,
            crate::barriers::LAYOUT_UNDEFINED,
            crate::barriers::ACCESS_SHADER_RESOURCE,
        );
        let sr_layout = enter.layout[1];
        assert_ne!(sr_layout, crate::barriers::LAYOUT_UNDEFINED);
        list_a.stated_all(&[copy.clone()], &[enter], &[(0, true)], false);

        // List B (unsubmitted List A): layout_of_now stays LAYOUT_UNDEFINED, while guide_layout_of_now sees SHADER_RESOURCE!
        assert_eq!(list_b.layout_of_now(&copy, 0), Some(crate::barriers::LAYOUT_UNDEFINED));
        assert_eq!(list_b.guide_layout_of_now(&copy, 0), Some(sr_layout));

        // If List A explicitly discards back to LAYOUT_UNDEFINED, guide_layout_of_now sees LAYOUT_UNDEFINED again.
        assert_eq!(leave.layout[1], crate::barriers::LAYOUT_UNDEFINED);
        list_a.stated_all(&[copy.clone()], &[leave], &[(0, false)], false);
        assert_eq!(list_b.guide_layout_of_now(&copy, 0), Some(crate::barriers::LAYOUT_UNDEFINED));
    }

    #[test]
    fn rr_preset_f_driver_gate_downgrades_below_580_and_keeps_at_or_above_580() {
        use super::{RR_PRESET_D, RR_PRESET_DEFAULT, RR_PRESET_E, RR_PRESET_F, rr_render_preset_for_driver};
        // Driver >= 580.00: both "default" (0) and explicit "f" (6) resolve explicitly to Preset F (#188, #267).
        assert_eq!(rr_render_preset_for_driver(RR_PRESET_DEFAULT, Some(580_00)), (RR_PRESET_F, false));
        assert_eq!(rr_render_preset_for_driver(RR_PRESET_DEFAULT, Some(621_47)), (RR_PRESET_F, false));
        assert_eq!(rr_render_preset_for_driver(RR_PRESET_F, Some(580_00)), (RR_PRESET_F, false));
        assert_eq!(rr_render_preset_for_driver(RR_PRESET_F, Some(621_47)), (RR_PRESET_F, false));
        // Driver < 580.00 (e.g. 579.99, 566.36): "default" and "f" both safely downgrade to Preset E.
        assert_eq!(rr_render_preset_for_driver(RR_PRESET_DEFAULT, Some(579_99)), (RR_PRESET_E, true));
        assert_eq!(rr_render_preset_for_driver(RR_PRESET_DEFAULT, Some(566_36)), (RR_PRESET_E, true));
        assert_eq!(rr_render_preset_for_driver(RR_PRESET_F, Some(579_99)), (RR_PRESET_E, true));
        assert_eq!(rr_render_preset_for_driver(RR_PRESET_F, Some(566_36)), (RR_PRESET_E, true));
        // Explicit D / E are untouched on older drivers; unknown driver (None / 0) stays safe.
        assert_eq!(rr_render_preset_for_driver(RR_PRESET_D, Some(566_36)), (RR_PRESET_D, false));
        assert_eq!(rr_render_preset_for_driver(RR_PRESET_E, Some(566_36)), (RR_PRESET_E, false));
        assert_eq!(rr_render_preset_for_driver(RR_PRESET_DEFAULT, None), (RR_PRESET_DEFAULT, false));
        assert_eq!(rr_render_preset_for_driver(RR_PRESET_DEFAULT, Some(0)), (RR_PRESET_DEFAULT, false));
        assert_eq!(rr_render_preset_for_driver(RR_PRESET_F, None), (RR_PRESET_F, false));
        assert_eq!(rr_render_preset_for_driver(RR_PRESET_F, Some(0)), (RR_PRESET_F, false));
    }

    #[test]
    fn rr_exposure_contract_aligns_with_streamline_dlss_d_entry() {
        use super::resolve_exposure_contract;
        // RR never sets DLSS_AUTO_EXPOSURE; binds ExposureTexture when present and NULL when absent.
        assert_eq!(resolve_exposure_contract(true, true, true, false), (false, true));
        assert_eq!(resolve_exposure_contract(true, true, false, false), (false, false));
        assert_eq!(resolve_exposure_contract(true, false, true, false), (false, true));
        assert_eq!(resolve_exposure_contract(true, false, false, false), (false, false));
        // SR preserves FFX_AUTO_EXPOSURE and Preset L auto-exposure behavior.
        assert_eq!(resolve_exposure_contract(false, true, true, false), (true, true));
        assert_eq!(resolve_exposure_contract(false, false, false, false), (true, false));
        assert_eq!(resolve_exposure_contract(false, false, true, true), (true, false));
        assert_eq!(resolve_exposure_contract(false, false, true, false), (false, true));
    }

    #[test]
    fn dlaa_1080p_preserves_exact_1920x1080_without_1072_truncation() {
        use super::{GRID, lit_scale, scaled_size};
        assert_eq!(scaled_size(1920, 1080, lit_scale(1920, 1080, 1.0)), (1920, 1080));
        // Scaled modes remain aligned to the 16-pixel reflection/lighting grid.
        for scale in [0.77, 2.0 / 3.0, 0.58, 0.5, 1.0 / 3.0] {
            let (w, h) = scaled_size(1920, 1080, lit_scale(1920, 1080, scale));
            assert_eq!((w % GRID, h % GRID), (0, 0), "scale={scale} -> ({w},{h})");
        }
        // Oversized >4096 displays still cap via lit_scale (< 1.0) on GRID.
        assert_eq!(scaled_size(5120, 2880, lit_scale(5120, 2880, 1.0)), (4096, 2304));
        // Non-16-aligned and ultrawide Native 1.0x modes preserve full height without bottom cropping.
        for (w, h) in [(2560, 1080), (1664, 936), (2560, 1440), (3440, 1440), (3840, 1600), (3840, 2160)] {
            assert_eq!(scaled_size(w, h, lit_scale(w, h, 1.0)), (w, h), "native {w}x{h}");
        }
        assert_eq!(scaled_size(5120, 1440, lit_scale(5120, 1440, 1.0)), (4096, 1152));
        assert_eq!(scaled_size(5120, 2160, lit_scale(5120, 2160, 1.0)), (4096, 1728));
    }

    #[test]
    fn native_dlaa_requires_exact_1_to_1_and_never_reuses_for_smaller_subrects() {
        use super::{
            DLSS_PERF_QUALITY_DLAA, DLSS_PERF_QUALITY_MAX_QUALITY, feature_quality_compatible, sr_quality,
        };
        // Exact 1:1 native dispatches select DLAA (5).
        for dims in [[1920, 1080], [2560, 1080], [2560, 1440], [3440, 1440], [3840, 2160]] {
            assert_eq!(sr_quality(dims, dims), DLSS_PERF_QUALITY_DLAA, "{dims:?}");
        }
        // Any vertical or horizontal subrect smaller than output (even >= 0.98 ratio like
        // 1920x1072->1920x1080 or 3840x2144->3840x2160) must NOT pick DLAA (5), preventing
        // NGX from leaving an unwritten black band along the bottom/right edge.
        for (render, output) in [
            ([1920, 1072], [1920, 1080]),
            ([2560, 1072], [2560, 1080]),
            ([3840, 2144], [3840, 2160]),
            ([3776, 2128], [3840, 2160]),
            ([3840, 1944], [3840, 2160]),
            ([4096, 1728], [5120, 2160]),
        ] {
            assert_eq!(
                sr_quality(render, output),
                DLSS_PERF_QUALITY_MAX_QUALITY,
                "render={render:?} output={output:?}"
            );
        }
        // Standard upscaling tiers still map via the smaller axis ratio.
        assert_eq!(sr_quality([2560, 1440], [3840, 2160]), 2); // MaxQuality
        assert_eq!(sr_quality([2224, 1248], [3840, 2160]), 1); // Balanced
        assert_eq!(sr_quality([1920, 1080], [3840, 2160]), 0); // MaxPerf
        assert_eq!(sr_quality([1280, 720], [3840, 2160]), 3);  // UltraPerformance

        // A DLAA feature is strictly incompatible with any scaled DRS subrect (and vice versa),
        // while non-DLAA scaling modes remain freely reusable across DRS frames.
        assert!(feature_quality_compatible(DLSS_PERF_QUALITY_DLAA, DLSS_PERF_QUALITY_DLAA));
        for scaled in [0, 1, 2, 3] {
            assert!(!feature_quality_compatible(DLSS_PERF_QUALITY_DLAA, scaled));
            assert!(!feature_quality_compatible(scaled, DLSS_PERF_QUALITY_DLAA));
            for other in [0, 1, 2, 3] {
                assert!(feature_quality_compatible(scaled, other));
            }
        }
    }

    #[test]
    fn transient_rrdecode_alloc_failure_falls_back_to_sr_without_setting_rr_broken() {
        use super::{evaluate_with_sr_fallback, handle_rrdecode_error};
        use crate::rrdecode::RecordError;

        let mut rr_broken = false;
        let mut transient_why: Option<&'static str> = None;
        let mut calls = Vec::new();

        // Frame 1: transient slot allocation failure triggers per-frame SR fallback without poisoning RR.
        let frame1 = evaluate_with_sr_fallback(
            true,
            |rr| {
                calls.push(rr);
                if rr {
                    handle_rrdecode_error(
                        RecordError::Transient("no texture for the decoded guides"),
                        |_| rr_broken = true,
                        |why| transient_why = Some(why),
                    );
                    None
                } else {
                    Some((false, false))
                }
            },
            || true,
        );
        assert_eq!(frame1, Some((false, false)));
        assert_eq!(calls, vec![true, false]);
        assert!(!rr_broken, "transient slot OOM must NOT permanently set RR_BROKEN");
        assert_eq!(transient_why, Some("no texture for the decoded guides"));

        // Frame 2: RR is still eligible and succeeds once VRAM recovers.
        let frame2 = evaluate_with_sr_fallback(!rr_broken, |rr| Some((rr, false)), || true);
        assert_eq!(frame2, Some((true, false)));

        // Permanent compile failure still marks RR broken cleanly.
        let mut perm_why = None;
        handle_rrdecode_error(
            RecordError::Permanent("the guide decode pass failed to compile"),
            |why| {
                rr_broken = true;
                perm_why = Some(why);
            },
            |_| panic!("permanent error must not route to transient fallback"),
        );
        assert!(rr_broken);
        assert_eq!(perm_why, Some("the guide decode pass failed to compile"));
    }

    #[test]
    fn resolve_upscaler_falls_back_from_unready_dlss_to_ready_fsr_keeping_fg_inputs_alive() {
        use super::{DEFAULT, DITTO, DLSS, DLSS_RR, FSR, OWN, XESS, resolve_upscaler};
        // Explicit Off always stays OWN even when FSR is ready.
        assert_eq!(resolve_upscaler(OWN, |u| u == FSR), OWN);
        // When DLSS fails NGX init (e.g. RTX 30-series external MFG Unlocker 0xBAD00004),
        // falling back to ready FSR/XeSS keeps ffxDispatch + MV/depth inputs alive for FG.
        assert_eq!(resolve_upscaler(DLSS, |u| u == FSR), FSR);
        assert_eq!(resolve_upscaler(DLSS_RR, |u| u == FSR), FSR);
        assert_eq!(resolve_upscaler(DLSS, |u| u == XESS), XESS);
        assert_eq!(resolve_upscaler(DLSS, |u| u == DITTO), DITTO);
        assert_eq!(resolve_upscaler(DEFAULT, |u| u == XESS), XESS);
        // Ready requested upscaler is always honored.
        assert_eq!(resolve_upscaler(DLSS, |u| matches!(u, DLSS | FSR)), DLSS);
        assert_eq!(resolve_upscaler(XESS, |u| matches!(u, DLSS | FSR | XESS)), XESS);
        // If no external upscaler is ready, fall back cleanly to OWN.
        assert_eq!(resolve_upscaler(DLSS, |_| false), OWN);
    }
}
