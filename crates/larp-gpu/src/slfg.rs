//! DLSS Frame Generation and Reflex through NVIDIA Streamline: the second
//! frame generation backend (GPL-3.0-or-later,
//! its Linux/NVIDIA fork "ultimate"), where it is the path that shows
//! generated frames under Proton.
//!
//! `LARP_FG_BACKEND` picks the backend of DLSS frame generation:
//!
//! - `streamline`: Streamline's `sl.interposer.dll`
//!   and its plugins (`sl.dlss_g.dll`, `sl.reflex.dll`, `sl.pcl.dll`,
//!   `sl.common.dll`, `nvngx_dlssg.dll`) are loaded from a folder
//!   ([`dir`]) when the host device is made; the device and direct queue stay native
//!   and only the DXGI factory (and through it the swap chain) is Streamline's
//!   proxy, so the swap chain is Streamline's and DLSS-G generates and paces
//!   the frames itself at each of our presents. Every present is tagged with
//!   the copies of the frame's depth and motion vectors that
//!   [`crate::dlssfg`] takes at the title's upscaler dispatch, and with
//!   constants made from the same camera. Reflex's sleep and PCL markers
//!   ([`crate::reflex`]) go through Streamline (DLSS-G needs them).
//!
//! `LARP_STREAMLINE_DIR` names the folder; without it the first of
//! `<exe>\streamline` and `<exe>\dlss` that
//! holds `sl.interposer.dll`. `LARP_STREAMLINE_VERIFY=0` skips the
//! signature check of the interposer and the Ada DLSS-G preload. `LARP_STREAMLINE_LOG=<folder>`:
//! Streamline's own verbose log there. `LARP_SL_BUFFERS` (2..8, default 2):
//! back buffers of the swap chain while Streamline owns it.
//!
//! How many frames are generated follows the layer's frame generation
//! setting (its menu: 2x to 6x), within what DLSS-G says this card gives.
//! Anything missing leaves our plain present as it was, with a warning.
//!
//! With MFG Unlocker asked for (`LARP_MFG_UNLOCKER`), `LARP_FG_BACKEND` not
//! set and Streamline's files found ([`find_runtime`]), `larp run` picks
//! this backend itself ([`prefer`]): the unlocker lets DLSS frame generation
//! through only once Streamline has started (`slInit`, `slSetD3DDevice`),
//! and refuses every creation on the `ngx` path (`0xBAD00001`).
//!

#![allow(clippy::not_unsafe_ptr_arg_deref)]

pub(crate) mod abi;

use std::collections::VecDeque;
use std::ffi::{CStr, c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Foundation::LUID;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::core::Interface;

const INTERPOSER: &str = "sl.interposer.dll";
/// The project id NGX is given (engine "custom", no NVIDIA application id).
pub(crate) const PROJECT_ID: &CStr = c"4e1b7a3c-52d9-4f60-8c2e-91a7d3b5f04c";
const ENGINE_VERSION: &CStr = c"larp 0.1";
/// Frame generation wants viewport 0.
const VIEWPORT_FG: u32 = 0;
pub(crate) const VIEWPORT_SUPER_RESOLUTION: u32 = 1;
pub(crate) const VIEWPORT_RAY_RECONSTRUCTION: u32 = 2;
/// `D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE`: the state of rest of
/// the input copies of `crate::dlssfg`.
const INPUT_STATE: u32 = 0x40;
const HUDLESS_STATE: u32 = crate::hudless::COPY_REST.0 as u32;
const COVERAGE_STATE: u32 = crate::ui_coverage::TAG_STATE.0 as u32;

macro_rules! once {
    ($level:ident, $($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::$level!($($arg)*));
    }};
}

#[derive(Clone, Copy, Debug, Default)]
struct BackendInputs {
    frame_warp: bool,
    warp_with_fg: bool,
    xefg: bool,
    upscaler_off: bool,
    external_mfg: bool,
    /// Frame generation is asked for at startup (a multiplier above 1x).
    fg_asked: bool,
    dlss_generator: bool,
    nvidia: bool,
    wine: bool,
    runtime_found: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BackendAsk {
    Auto,
    Streamline,
    Native,
}

fn backend_ask(env: Option<&str>) -> BackendAsk {
    backend_named(env).unwrap_or_else(|| {
        once!(
            warn,
            value = env.unwrap_or_default(),
            "frame generation: LARP_FG_BACKEND is not one of auto, dlss_streamline, dlss_ngx, xess or fsr; the default backend is used"
        );
        BackendAsk::Auto
    })
}

fn backend_named(env: Option<&str>) -> Option<BackendAsk> {
    match env.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        None | Some("" | "auto" | "default") => Some(BackendAsk::Auto),
        Some("streamline" | "sl" | "dlss_streamline") => Some(BackendAsk::Streamline),
        Some("skodar") => {
            once!(info, "frame generation: LARP_FG_BACKEND=skodar is retired and now aliases the unified Streamline DLSS-G backend");
            Some(BackendAsk::Streamline)
        }
        Some("ngx" | "native" | "dlss_ngx" | "0" | "off" | "false" | "no" | "xess" | "fsr" | "mvfg") => {
            Some(BackendAsk::Native)
        }
        Some(_) => None,
    }
}

fn edit_needs_proxy_restart(backend: BackendAsk, armed: bool) -> bool {
    !armed && backend != BackendAsk::Native
}

pub(crate) fn dlss_edit_needs_restart(proxied: bool) -> bool {
    static BACKEND: OnceLock<BackendAsk> = OnceLock::new();
    let backend = *BACKEND.get_or_init(|| backend_ask(std::env::var("LARP_FG_BACKEND").ok().as_deref()));
    edit_needs_proxy_restart(backend, proxied)
}

fn backend_streamline_from(env: Option<&str>, preferred: bool, inputs: BackendInputs) -> bool {
    if (inputs.frame_warp && !inputs.warp_with_fg) || inputs.xefg {
        return false;
    }
    match backend_ask(env) {
        BackendAsk::Streamline => inputs.fg_asked || preferred || inputs.external_mfg,
        BackendAsk::Native => false,
        BackendAsk::Auto => {
            preferred
                || (inputs.external_mfg && !inputs.wine && inputs.runtime_found)
                || (inputs.fg_asked && inputs.dlss_generator && inputs.nvidia && !inputs.wine && inputs.runtime_found)
        }
    }
}

pub fn backend_streamline() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if crate::dlssfg::chosen() == crate::dlssfg::Generator::Mvfg {
            return false;
        }
        let env = std::env::var("LARP_FG_BACKEND").ok();
        let preferred = PREFERRED.load(Acquire);
        let ask = backend_ask(env.as_deref());
        let wine = crate::host::on_wine();
        let fg_asked = crate::dlssfg::asked_at_start();
        let external_mfg = crate::mfg::external_loaded();
        let upscaler_off = !crate::dlss::wanted();
        let dlss_generator = crate::dlssfg::dlss_generator_selected();
        let auto_eligible = ask == BackendAsk::Auto && fg_asked && dlss_generator && !wine;
        let inputs = BackendInputs {
            frame_warp: crate::framewarp::wanted(),
            warp_with_fg: crate::framewarp::with_fg(),
            xefg: crate::xefg::on(),
            upscaler_off,
            external_mfg,
            fg_asked,
            dlss_generator,
            nvidia: auto_eligible && crate::nvapi::ensure_initialized().is_ok(),
            wine,
            runtime_found: ask == BackendAsk::Auto && (fg_asked || external_mfg) && find_runtime().is_ok(),
        };
        let active = backend_streamline_from(env.as_deref(), preferred, inputs);
        PICKED_BY_DEFAULT.store(active && ask == BackendAsk::Auto && !preferred && !external_mfg, Relaxed);
        let unwarped = BackendInputs { frame_warp: false, ..inputs };
        if inputs.frame_warp && !active && backend_streamline_from(env.as_deref(), preferred, unwarped) {
            tracing::warn!(
                "frame generation: Streamline swap-chain proxy disabled while Reflex 2 Frame Warp is active; using native host-paced presenter"
            );
        } else if active && ask == BackendAsk::Streamline {
            tracing::info!(external_mfg, fg_asked, "frame generation: Streamline backend asked for (LARP_FG_BACKEND=streamline)");
        } else if active && (preferred || external_mfg) {
            tracing::info!(external_mfg, fg_asked, "frame generation: Streamline backend armed for {}", crate::mfg::external_name());
        } else if active {
            tracing::info!("frame generation: Streamline backend picked by default (LARP_FG_BACKEND=ngx keeps the native NGX path)");
        } else if skipped_while_fg_is_off(ask, inputs) {
            tracing::info!(?ask, "frame generation: off at startup, so Streamline is asked for DLSS upscaling alone (restart after enabling FG to use its frame generation)");
        } else {
            tracing::info!(?ask, fg_asked = inputs.fg_asked, external_mfg = inputs.external_mfg, dlss_generator = inputs.dlss_generator, nvidia = inputs.nvidia, wine = inputs.wine, runtime_found = inputs.runtime_found, "frame generation: native NGX backend");
        }
        active
    })
}

fn skipped_while_fg_is_off(ask: BackendAsk, inputs: BackendInputs) -> bool {
    !inputs.fg_asked
        && !inputs.external_mfg
        && !inputs.upscaler_off
        && ask != BackendAsk::Native
        && inputs.dlss_generator
        && !(inputs.frame_warp || inputs.xefg)
        && (ask == BackendAsk::Streamline || !inputs.wine)
}

static PICKED_BY_DEFAULT: AtomicBool = AtomicBool::new(false);

/// [`prefer`] was called.
static PREFERRED: AtomicBool = AtomicBool::new(false);

/// Picks the Streamline backend without `LARP_FG_BACKEND`: `larp run` does
/// when MFG Unlocker is asked for, the variable is not set and
/// [`find_runtime`] found Streamline (the unlocker lets DLSS frame
/// generation through only after Streamline's start). Call before the host
/// device is made; later it changes nothing.
pub fn prefer() {
    PREFERRED.store(true, Release);
}

struct Library(windows_sys::Win32::Foundation::HMODULE);

impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: this owns the reference LoadLibraryExW took.
        unsafe { windows_sys::Win32::Foundation::FreeLibrary(self.0) };
    }
}

// SAFETY: a module handle.
unsafe impl Send for Library {}
// SAFETY: as above.
unsafe impl Sync for Library {}

struct Sl {
    _library: Library,
    init: abi::SlInit,
    is_feature_supported: abi::SlIsFeatureSupported,
    set_tag_for_frame: abi::SlSetTagForFrame,
    evaluate_feature: abi::SlEvaluateFeature,
    get_feature_requirements: abi::SlGetFeatureRequirements,
    get_feature_version: abi::SlGetFeatureVersion,
    upgrade_interface: abi::SlUpgradeInterface,
    set_constants: abi::SlSetConstants,
    get_feature_function: abi::SlGetFeatureFunction,
    get_new_frame_token: abi::SlGetNewFrameToken,
    set_d3d_device: abi::SlSetD3DDevice,
    free_resources: abi::SlFreeResources,
    shutdown: abi::SlShutdown,
}

static SL: OnceLock<Sl> = OnceLock::new();

#[derive(Default)]
struct Functions {
    dlss_set_options: Option<abi::SlDlssSetOptions>,
    dlss_get_optimal_settings: Option<abi::SlDlssGetOptimalSettings>,
    dlss_get_state: Option<abi::SlDlssGetState>,
    dlssd_set_options: Option<abi::SlDlssdSetOptions>,
    dlssd_get_optimal_settings: Option<abi::SlDlssdGetOptimalSettings>,
    dlssd_get_state: Option<abi::SlDlssdGetState>,
    dlssg_set_options: Option<abi::SlDlssgSetOptions>,
    dlssg_get_state: Option<abi::SlDlssgGetState>,
    reflex_set_options: Option<abi::SlReflexSetOptions>,
    reflex_sleep: Option<abi::SlReflexSleep>,
    pcl_set_marker: Option<abi::SlPclSetMarker>,
    present_begins: Option<abi::SlHookPresent>,
    present_ended: Option<abi::SlHookAfterPresent>,
}

static FUNCTIONS: OnceLock<Functions> = OnceLock::new();
const HAS_FRAME_GENERATION: u32 = 1;
const HAS_REFLEX: u32 = 1 << 1;
const HAS_SUPER_RESOLUTION: u32 = 1 << 2;
const HAS_RAY_RECONSTRUCTION: u32 = 1 << 3;

static SUPPORTED: AtomicU32 = AtomicU32::new(0);
static SUPER_RESOLUTION_READY: AtomicBool = AtomicBool::new(false);
static RAY_RECONSTRUCTION_READY: AtomicBool = AtomicBool::new(false);
static BUILT_FRAME: AtomicU64 = AtomicU64::new(0);
static RECORDING_FRAME: AtomicU64 = AtomicU64::new(0);
static LAST_UPSCALE_FRAME: AtomicU64 = AtomicU64::new(0);
static UNPACED_UPSCALES: AtomicU32 = AtomicU32::new(0);
static UPSCALED: AtomicBool = AtomicBool::new(false);
static API: Mutex<()> = Mutex::new(());

fn serialized<R>(call: impl FnOnce() -> R) -> R {
    let _api = API.lock().unwrap_or_else(|e| e.into_inner());
    call()
}

const fn keeps_streamline(supported: u32) -> bool {
    let frame_generation = HAS_FRAME_GENERATION | HAS_REFLEX;
    supported & HAS_SUPER_RESOLUTION != 0 || supported & frame_generation == frame_generation
}

pub(crate) fn super_resolution_ready() -> bool {
    SUPER_RESOLUTION_READY.load(Acquire)
}

/// Simulate both upscalers in isolated tests without a driver.
#[cfg(any(test, feature = "test-hooks"))]
pub fn ready_for_test() {
    SUPER_RESOLUTION_READY.store(true, Release);
    RAY_RECONSTRUCTION_READY.store(true, Release);
}

pub(crate) fn ray_reconstruction_ready() -> bool {
    RAY_RECONSTRUCTION_READY.load(Acquire)
}

pub(crate) fn upscaling_refused() -> String {
    WHY_NOT.get().cloned().unwrap_or_else(|| {
        "Streamline did not ready DLSS Super Resolution (sl.dlss.dll and nvngx_dlss.dll belong beside sl.interposer.dll)".to_owned()
    })
}

pub(crate) fn ray_reconstruction_refused() -> String {
    WHY_NO_RAY_RECONSTRUCTION.get().or_else(|| WHY_NOT.get()).cloned().unwrap_or_else(|| {
        format!("Streamline did not ready DLSS Ray Reconstruction ({RAY_RECONSTRUCTION_PLUGIN} belongs beside {INTERPOSER})")
    })
}

fn names_ray_reconstruction(absent: &str) -> bool {
    absent.contains(RAY_RECONSTRUCTION_PLUGIN)
}

fn finish_frame(begins: abi::SlHookPresent, ended: abi::SlHookAfterPresent) -> i32 {
    let mut skip = false;
    serialized(|| unsafe {
        let code = begins(std::ptr::null_mut(), 0, 0, &mut skip);
        if code < 0 { code } else { ended(0) }
    })
}

fn finish_unproxied_frame() {
    if !UPSCALED.load(Relaxed) || live() {
        return;
    }
    let Some((begins, ended)) = FUNCTIONS.get().and_then(|f| f.present_begins.zip(f.present_ended)) else { return };
    let code = finish_frame(begins, ended);
    if code < 0 {
        once!(warn, code, "Streamline: its end of frame failed; memory of released upscalers may stay in use");
    }
}

pub(crate) fn render_frame_begins(token: u64) {
    finish_unproxied_frame();
    let built = BUILT_FRAME.swap(0, AcqRel);
    if token == 0 {
        RECORDING_FRAME.store(built, Release);
    }
}

pub(crate) fn recording_frame() -> u64 {
    RECORDING_FRAME.load(Acquire)
}

fn upscale_index(recording: u64, last: &AtomicU64, unpaced: &AtomicU32) -> u32 {
    if recording != 0 && last.swap(recording, AcqRel) != recording {
        return index(recording);
    }
    0x8000_0000 | (unpaced.fetch_add(1, Relaxed).wrapping_add(1) & 0x7fff_ffff)
}

pub(crate) struct Upscaling {
    sl: &'static Sl,
    functions: &'static Functions,
    _api: std::sync::MutexGuard<'static, ()>,
}

pub(crate) fn upscaling() -> Option<Upscaling> {
    let (sl, functions) = (SL.get()?, FUNCTIONS.get()?);
    let _api = API.lock().unwrap_or_else(|e| e.into_inner());
    Some(Upscaling { sl, functions, _api })
}

impl Upscaling {
    pub(crate) fn token(&self, simulation: u64) -> Option<*mut abi::FrameToken> {
        frame_token(self.sl, upscale_index(simulation, &LAST_UPSCALE_FRAME, &UNPACED_UPSCALES))
    }

    pub(crate) fn set_constants(&self, token: *mut abi::FrameToken, viewport: u32, constants: &abi::Constants) -> i32 {
        unsafe { (self.sl.set_constants)(constants, token, &abi::ViewportHandle::new(viewport)) }
    }

    pub(crate) fn tag(
        &self,
        token: *mut abi::FrameToken,
        viewport: u32,
        tags: &[abi::ResourceTag],
        list: &ID3D12GraphicsCommandList,
    ) -> i32 {
        let viewport = abi::ViewportHandle::new(viewport);
        unsafe { (self.sl.set_tag_for_frame)(token, &viewport, tags.as_ptr(), tags.len() as u32, list.as_raw()) }
    }

    pub(crate) fn set_super_resolution(&self, viewport: u32, options: &abi::DlssOptions) -> i32 {
        let Some(set) = self.functions.dlss_set_options else { return abi::RESULT_FEATURE_NOT_SUPPORTED };
        unsafe { set(&abi::ViewportHandle::new(viewport), options) }
    }

    pub(crate) fn set_ray_reconstruction(&self, viewport: u32, options: &abi::DlssdOptions) -> i32 {
        let Some(set) = self.functions.dlssd_set_options else { return abi::RESULT_FEATURE_NOT_SUPPORTED };
        unsafe { set(&abi::ViewportHandle::new(viewport), options) }
    }

    pub(crate) fn super_resolution_range(&self, options: &abi::DlssOptions) -> Option<abi::DlssOptimalSettings> {
        let mut settings = abi::DlssOptimalSettings::default();
        let get = self.functions.dlss_get_optimal_settings?;
        (unsafe { get(options, &mut settings) } == abi::RESULT_OK).then_some(settings)
    }

    pub(crate) fn ray_reconstruction_range(&self, options: &abi::DlssdOptions) -> Option<abi::DlssdOptimalSettings> {
        let mut settings = abi::DlssdOptimalSettings::default();
        let get = self.functions.dlssd_get_optimal_settings?;
        (unsafe { get(options, &mut settings) } == abi::RESULT_OK).then_some(settings)
    }

    pub(crate) fn evaluate(
        &self,
        feature: u32,
        token: *mut abi::FrameToken,
        viewport: u32,
        list: &ID3D12GraphicsCommandList,
    ) -> i32 {
        let viewport = abi::ViewportHandle::new(viewport);
        let inputs = [std::ptr::from_ref(&viewport.base)];
        UPSCALED.store(true, Relaxed);
        unsafe { (self.sl.evaluate_feature)(feature, token, inputs.as_ptr(), inputs.len() as u32, list.as_raw()) }
    }

    pub(crate) fn free(&self, feature: u32, viewport: u32) -> i32 {
        unsafe { (self.sl.free_resources)(feature, &abi::ViewportHandle::new(viewport)) }
    }

    pub(crate) fn vram_bytes(&self, feature: u32, viewport: u32) -> u64 {
        let viewport = abi::ViewportHandle::new(viewport);
        if feature == abi::FEATURE_DLSS_RR {
            let mut state = abi::DlssdState::default();
            let code = self.functions.dlssd_get_state.map_or(-1, |get| unsafe { get(&viewport, &mut state) });
            if code == abi::RESULT_OK { state.estimated_vram_usage_in_bytes } else { 0 }
        } else {
            let mut state = abi::DlssState::default();
            let code = self.functions.dlss_get_state.map_or(-1, |get| unsafe { get(&viewport, &mut state) });
            if code == abi::RESULT_OK { state.estimated_vram_usage_in_bytes } else { 0 }
        }
    }
}

pub(crate) fn upscale_skipped() {
    FORCE_RESET.store(true, Release);
    if !live() {
        return;
    }
    let recording = RECORDING_FRAME.load(Acquire);
    let Some(sl) = SL.get().filter(|_| recording != 0) else { return };
    let Some(token) = frame_token(sl, index(recording)) else { return };
    let (tags, count) = clear_null_tags(true, crate::hudless::ui_alpha_enabled());
    let viewport = abi::ViewportHandle::new(VIEWPORT_FG);
    let code = unsafe { (sl.set_tag_for_frame)(token, &viewport, tags.as_ptr(), count, std::ptr::null_mut()) };
    if code != abi::RESULT_OK {
        once!(warn, "Streamline: clearing a skipped frame's tags: {} ({code})", abi::result_name(code));
    }
}

/// The device was handed over and the functions found.
static FG_READY: AtomicBool = AtomicBool::new(false);
static REFLEX_READY: AtomicBool = AtomicBool::new(false);
/// Our swap chain is Streamline's proxy.
static SWAP_CHAIN_PROXIED: AtomicBool = AtomicBool::new(false);
/// Why Streamline is not in, for the menu's status.
static WHY_NOT: OnceLock<String> = OnceLock::new();
static WHY_NO_RAY_RECONSTRUCTION: OnceLock<String> = OnceLock::new();

/// Frame generation through Streamline can run: device registered and swap chain
/// is Streamline's factory-proxied swap chain.
pub fn live() -> bool {
    #[cfg(test)]
    if testing::LIVE.get() {
        return true;
    }
    FG_READY.load(Acquire) && SWAP_CHAIN_PROXIED.load(Acquire)
}

/// The device was handed to Streamline for frame generation (its swap chain
/// is made through it when the presenter is made).
pub(crate) fn ready() -> bool {
    FG_READY.load(Acquire)
}

/// Reflex goes through Streamline ([`crate::reflex`]).
pub(crate) fn reflex_ready() -> bool {
    REFLEX_READY.load(Acquire)
}

/// Whether DLSS-G reports VSync support on this adapter (`DlssgState::is_vsync_support_available`).
static VSYNC_SUPPORTED: AtomicBool = AtomicBool::new(false);

/// Whether Streamline DLSS-G reports VSync support on this adapter.
pub(crate) fn vsync_supported() -> bool {
    VSYNC_SUPPORTED.load(Relaxed)
}

const DEFAULT_SL_BUFFERS: u32 = 2;

fn parse_sl_buffers(raw: Option<&str>) -> u32 {
    raw.and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|n| (2..=8).contains(n))
        .unwrap_or(DEFAULT_SL_BUFFERS)
}

/// The back buffers of a swap chain Streamline owns (`LARP_SL_BUFFERS`, 2..=8, default 2).
pub(crate) fn buffers() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| parse_sl_buffers(std::env::var("LARP_SL_BUFFERS").ok().as_deref()))
}

/// Consecutive transient untagged frames to hold `DLSSG_ON` (while still clearing
/// invalid depth/mvec tags via null `slSetTagForFrame` and forcing `constants.reset`
/// on the next valid frame) before switching `DLSSG_OFF`.
/// Zero effect when Streamline FG is OFF.
fn parse_tag_drop_grace(raw: Option<&str>) -> u32 {
    raw.and_then(|v| v.trim().parse::<u32>().ok()).map_or(0, |n| n.min(8))
}

fn tag_drop_grace() -> u32 {
    static GRACE: OnceLock<u32> = OnceLock::new();
    *GRACE.get_or_init(|| {
        let g = parse_tag_drop_grace(std::env::var("LARP_SL_TAG_DROP_GRACE").ok().as_deref());
        if g > 0 {
            tracing::info!(
                grace_frames = g,
                "Streamline: transient tag-drop grace active (LARP_SL_TAG_DROP_GRACE; null tags cleared each untagged frame, history reset on return)"
            );
        }
        g
    })
}

/// The folder Streamline is loaded from: `LARP_STREAMLINE_DIR`, else the
/// first of the usual places that holds the interposer.
pub fn dir() -> Option<PathBuf> {
    dir_in(exe_dir().as_deref())
}

fn dir_in(exe_dir: Option<&Path>) -> Option<PathBuf> {
    if let Some(v) = std::env::var_os("LARP_STREAMLINE_DIR").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(v));
    }
    usual_dirs(exe_dir).into_iter().find(|d| d.join(INTERPOSER).is_file())
}

fn exe_dir() -> Option<PathBuf> {
    std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf))
}

/// The usual places of Streamline's folder, in the order they are tried.
fn usual_dirs(exe_dir: Option<&Path>) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(exe_dir) = exe_dir {
        candidates.push(exe_dir.join("streamline"));
        candidates.push(exe_dir.join("dlss"));
    }
    if let Some(dlss) = std::env::var_os("LARP_DLSS_PATH").filter(|v| !v.is_empty()) {
        candidates.push(PathBuf::from(dlss));
    }
    candidates
}

/// What Streamline loads from its folder for frame generation, besides the
/// interposer: the plugins of the features [`init`] asks for.
const PLUGINS: [&str; 4] = ["sl.common.dll", "sl.dlss_g.dll", "sl.reflex.dll", "sl.pcl.dll"];

/// A file of Streamline's that is not there, and the folders it was looked
/// for in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MissingFile {
    pub file: &'static str,
    pub searched: Vec<PathBuf>,
}

/// The folder [`dir`] gives if the interposer and every plugin of frame
/// generation are in it, else the first file missing. Nothing is loaded or
/// verified here: [`init`] does both.
pub fn find_runtime() -> Result<PathBuf, MissingFile> {
    find_runtime_in(exe_dir().as_deref())
}

/// [`find_runtime`] for the files beside `exe_dir` instead of beside this process.
pub fn find_runtime_in(exe_dir: Option<&Path>) -> Result<PathBuf, MissingFile> {
    let Some(dir) = dir_in(exe_dir).filter(|d| d.join(INTERPOSER).is_file()) else {
        let searched = match std::env::var_os("LARP_STREAMLINE_DIR").filter(|v| !v.is_empty()) {
            Some(v) => vec![PathBuf::from(v)],
            None => usual_dirs(exe_dir),
        };
        return Err(MissingFile { file: INTERPOSER, searched });
    };
    check_plugins(dir)
}

pub(crate) fn check_plugins(dir: PathBuf) -> Result<PathBuf, MissingFile> {
    match PLUGINS.iter().find(|file| !dir.join(file).is_file()) {
        Some(&file) => Err(MissingFile { file, searched: vec![dir] }),
        None => Ok(dir),
    }
}

pub(crate) fn init() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        match load_and_init() {
            Ok(()) => {}
            Err(why) => {
                if backend_streamline() {
                    tracing::warn!("Streamline: {why}; DLSS upscaling and its frame generation stay off, and larp's own present stays");
                } else {
                    tracing::info!("Streamline: {why}; DLSS upscaling stays off");
                }
                let _ = WHY_NOT.set(why);
            }
        }
    });
}

const NVIDIA_VENDOR_ID: u32 = 0x10de;

const UPSCALING_FEATURES: [u32; 2] = [abi::FEATURE_DLSS, abi::FEATURE_DLSS_RR];
const FEATURES: [u32; 5] =
    [abi::FEATURE_DLSS, abi::FEATURE_REFLEX, abi::FEATURE_PCL, abi::FEATURE_DLSS_G, abi::FEATURE_DLSS_RR];

const fn features_to_load(frame_generation: bool) -> &'static [u32] {
    if frame_generation { &FEATURES } else { &UPSCALING_FEATURES }
}

const COMMON_PLUGIN: &str = "sl.common.dll";
const SUPER_RESOLUTION_PLUGIN: &str = "sl.dlss.dll";
const RAY_RECONSTRUCTION_PLUGIN: &str = "sl.dlss_d.dll";
const FRAME_GENERATION_PLUGINS: [&str; 3] = ["sl.dlss_g.dll", "sl.reflex.dll", "sl.pcl.dll"];

const SUPER_RESOLUTION_MODEL: &str = "nvngx_dlss.dll";
const RAY_RECONSTRUCTION_MODEL: &str = "nvngx_dlssd.dll";

fn model_file(dirs: &[PathBuf], file: &str) -> Option<PathBuf> {
    dirs.iter().map(|dir| dir.join(file)).find(|path| path.is_file())
}

fn log_model_files(dirs: &[PathBuf]) {
    for (plugin, file) in [(SUPER_RESOLUTION_PLUGIN, SUPER_RESOLUTION_MODEL), (RAY_RECONSTRUCTION_PLUGIN, RAY_RECONSTRUCTION_MODEL)] {
        match model_file(dirs, file) {
            Some(path) => tracing::info!(plugin, path = %path.display(), "Streamline: NGX model file"),
            None => tracing::warn!(plugin, file, ?dirs, "Streamline: NGX model file is in none of the folders"),
        }
    }
}

fn check_startup_plugins(dirs: &[PathBuf], frame_generation: bool) -> Result<Vec<String>, String> {
    let missing = |file: &str| !dirs.iter().any(|dir| dir.join(file).is_file());
    let searched = || dirs.iter().map(|dir| dir.display().to_string()).collect::<Vec<_>>().join(", ");
    if missing(COMMON_PLUGIN) {
        return Err(format!("no {COMMON_PLUGIN} (looked in: {})", searched()));
    }
    let mut absent = Vec::new();
    let upscales = !missing(SUPER_RESOLUTION_PLUGIN);
    if !upscales {
        absent.push(format!("no {SUPER_RESOLUTION_PLUGIN}, so no DLSS Super Resolution or Ray Reconstruction (looked in: {})", searched()));
    }
    let mut generates = frame_generation;
    for file in FRAME_GENERATION_PLUGINS.into_iter().filter(|file| frame_generation && missing(file)) {
        generates = false;
        absent.push(format!("no {file}, so no DLSS Frame Generation (looked in: {})", searched()));
    }
    if !upscales && !generates {
        return Err(absent.join("; "));
    }
    if upscales && missing(RAY_RECONSTRUCTION_PLUGIN) {
        absent.push(format!("no {RAY_RECONSTRUCTION_PLUGIN}, so no DLSS Ray Reconstruction (looked in: {})", searched()));
    }
    Ok(absent)
}

/// Returns whether any enumerated hardware adapter belongs to NVIDIA (`0x10de`).
/// Keeps Streamline (`sl.interposer.dll`) from loading or calling `slInit` on
/// pure AMD/Intel systems while still allowing hybrid AMD-iGPU + NVIDIA-dGPU laptops.
fn has_nvidia_vendor(vendors: &[u32]) -> bool {
    vendors.contains(&NVIDIA_VENDOR_ID)
}

/// Enumerates PCI vendor IDs of all non-software DXGI adapters on the host.
fn hardware_adapter_vendors() -> Vec<u32> {
    let mut vendors = Vec::new();
    // SAFETY: standard DXGI factory/adapter enumeration with no aliasing pointers.
    unsafe {
        let Ok(factory): Result<IDXGIFactory1, _> = CreateDXGIFactory1() else {
            return vendors;
        };
        let mut idx = 0u32;
        while let Ok(adapter) = factory.EnumAdapters1(idx) {
            idx += 1;
            if let Ok(desc) = adapter.GetDesc1() {
                if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) == 0 {
                    vendors.push(desc.VendorId);
                }
            }
        }
    }
    vendors
}

/// Rejects Streamline interposer loading on pure non-NVIDIA systems (e.g. AMD-only
/// desktops) while allowing NVIDIA and hybrid AMD-iGPU + NVIDIA-dGPU hosts.
pub(crate) fn check_nvidia_adapter(interposer: &str) -> Result<(), String> {
    let vendors = hardware_adapter_vendors();
    if !vendors.is_empty() && !has_nvidia_vendor(&vendors) {
        let list = vendors
            .iter()
            .map(|v| format!("0x{v:04x}"))
            .collect::<Vec<_>>()
            .join(", ");
        return Err(format!(
            "no NVIDIA GPU found (adapters: [{list}]); skipping {interposer} load"
        ));
    }
    Ok(())
}

fn load_and_init() -> Result<(), String> {
    check_nvidia_adapter(INTERPOSER)?;
    let dir = dir().ok_or_else(|| {
        format!("no {INTERPOSER} found (LARP_STREAMLINE_DIR, <exe>\\streamline, <exe>\\dlss)")
    })?;
    let path = std::path::absolute(dir.join(INTERPOSER)).map_err(|e| e.to_string())?;
    if !path.is_file() {
        return Err(format!("no {INTERPOSER} in {}", dir.display()));
    }
    let frame_generation = backend_streamline();
    let dlss_dir = crate::upscaler::control::model_folder().map(PathBuf::from).filter(|d| d.is_dir());
    let latewarp_dir = crate::framewarp::ngx_dir().filter(|d| d.is_dir());
    let nr_dir = crate::nr::ngx_dir().filter(|d| d.is_dir());
    let mut extras: Vec<&Path> = Vec::new();
    if let Some(d) = dlss_dir.as_deref() {
        extras.push(d);
    }
    if let Some(d) = latewarp_dir.as_deref() {
        extras.push(d);
    }
    if let Some(d) = nr_dir.map(PathBuf::as_path) {
        extras.push(d);
    }
    let search_dirs = plugin_search_paths_with_extras(&dir, &extras);
    let absent = check_startup_plugins(&search_dirs, frame_generation)
        .inspect_err(|why| tracing::warn!("Streamline: not loaded: {why}"))?;
    for why in absent {
        tracing::warn!("Streamline: {why}");
        if names_ray_reconstruction(&why) {
            let _ = WHY_NO_RAY_RECONSTRUCTION.set(why);
        }
    }
    log_model_files(&search_dirs);
    let verify = !std::env::var("LARP_STREAMLINE_VERIFY").is_ok_and(|v| v.trim() == "0");
    if verify {
        verify_signature(&path)?;
    } else {
        tracing::warn!("Streamline: DLL signatures are not checked (LARP_STREAMLINE_VERIFY=0)");
    }
    let loaded = load(&path)?;
    let _ = SL.set(loaded);
    let sl = SL.get().ok_or("Streamline was loaded twice")?;
    let wide_dirs: Vec<Vec<u16>> = search_dirs.iter().map(|p| wide(p)).collect();
    let paths: Vec<*const u16> = wide_dirs.iter().map(|w| w.as_ptr()).collect();
    let log_dir = std::env::var_os("LARP_STREAMLINE_LOG").filter(|v| !v.is_empty() && v != "0").map(PathBuf::from);
    let log_wide = log_dir.as_deref().map(wide);
    let features = features_to_load(frame_generation);
    let preferences = abi::Preferences {
        base: abi::BaseStructure::new(abi::PREFERENCES, 1),
        show_console: false,
        log_level: if log_dir.is_some() { abi::LOG_VERBOSE } else { abi::LOG_DEFAULT },
        paths_to_plugins: paths.as_ptr(),
        num_paths_to_plugins: paths.len() as u32,
        path_to_logs_and_data: log_wide.as_ref().map_or(std::ptr::null(), |w| w.as_ptr()),
        allocate_callback: std::ptr::null(),
        release_callback: std::ptr::null(),
        log_message_callback: Some(log_message),
        // No downloads (OTA): only what is in the folder runs.
        flags: abi::DISABLE_CL_STATE_TRACKING
            | abi::USE_MANUAL_HOOKING
            | abi::USE_FRAME_BASED_RESOURCE_TAGGING
            | abi::DISABLE_DEBUG_TEXT,
        features_to_load: features.as_ptr(),
        num_features_to_load: features.len() as u32,
        application_id: 0,
        engine: abi::ENGINE_CUSTOM,
        engine_version: ENGINE_VERSION.as_ptr(),
        project_id: PROJECT_ID.as_ptr(),
        render_api: abi::RENDER_API_D3D12,
    };
    let code = init_with_prepared_provider(
        || {
            if frame_generation {
                prepare_ada_provider(&search_dirs, verify);
            }
        },
        // SAFETY: a filled preferences structure; the library copies what it keeps.
        || unsafe { (sl.init)(&preferences, abi::SDK_VERSION) },
    );
    if code != 0 {
        return Err(format!("slInit failed: {} ({code})", abi::result_name(code)));
    }
    let adapter = streamline_adapter();
    let luid = adapter.as_ref().map(|a| a.luid);
    let supported = |feature: u32, name: &str| -> bool {
        if !features.contains(&feature) {
            return false;
        }
        let Some(luid) = luid else { return false };
        let info = abi::AdapterInfo {
            base: abi::BaseStructure::new(abi::ADAPTER_INFO, 1),
            device_luid: std::ptr::from_ref(&luid).cast(),
            device_luid_size: size_of_val(&luid) as u32,
            vk_physical_device: std::ptr::null_mut(),
        };
        // SAFETY: an adapter description that lives through the call.
        let code = unsafe { (sl.is_feature_supported)(feature, &info) };
        let needs = requirements(sl, feature);
        if code == abi::RESULT_OK {
            tracing::info!(requirements = needs, "Streamline: {name} is supported on this GPU");
            true
        } else {
            let hint = unsupported_hint(code, Some(luid));
            let legacy_hint = if feature == abi::FEATURE_DLSS_G
                && code == abi::RESULT_ADAPTER_NOT_SUPPORTED
                && matches!(crate::mfg::arch(), crate::mfg::Arch::AmpereTuring)
                && !crate::mfg::external_loaded()
            {
                " (RTX 20/30 lacks hardware DLSS Frame Generation; switch to FSR FG, XeSS FG, MVFG, or enable external MFG Unlocker with Streamline)"
            } else {
                ""
            };
            tracing::warn!(requirements = needs, "Streamline: {name} is not supported here: {} ({code}){hint}{legacy_hint}", abi::result_name(code));
            if feature == abi::FEATURE_DLSS_RR {
                let _ = WHY_NO_RAY_RECONSTRUCTION.set(format!("{name} is not supported here: {} ({code}){hint}", abi::result_name(code)));
            }
            false
        }
    };
    let super_resolution = supported(abi::FEATURE_DLSS, "DLSS Super Resolution");
    let ray_reconstruction = supported(abi::FEATURE_DLSS_RR, "DLSS Ray Reconstruction");
    let framegen = supported(abi::FEATURE_DLSS_G, "DLSS Frame Generation");
    let reflex = supported(abi::FEATURE_REFLEX, "Reflex");
    let has = |on: bool, bit: u32| if on { bit } else { 0 };
    let all = has(super_resolution, HAS_SUPER_RESOLUTION)
        | has(ray_reconstruction, HAS_RAY_RECONSTRUCTION)
        | has(framegen, HAS_FRAME_GENERATION)
        | has(reflex, HAS_REFLEX);
    tracing::info!(
        library = %path.display(),
        adapter = adapter.as_ref().map_or("?", |a| a.name.as_str()),
        super_resolution,
        ray_reconstruction,
        framegen,
        reflex,
        "Streamline loaded (manual hooking, no downloads)"
    );
    if !keeps_streamline(all) {
        shut_down(sl);
        return Err("neither DLSS Super Resolution nor DLSS Frame Generation is supported on this adapter (see above)".into());
    }
    SUPPORTED.store(all, Release);
    Ok(())
}

#[cfg(test)]
#[test]
fn provider_is_prepared_before_streamline_can_cache_the_limit() {
    let patched = std::cell::Cell::new(false);
    let cached_limit = init_with_prepared_provider(|| patched.set(true), || if patched.get() { 4 } else { 2 });
    assert_eq!(cached_limit, 4);
}

fn init_with_prepared_provider(prepare: impl FnOnce(), init: impl FnOnce() -> i32) -> i32 {
    prepare();
    init()
}

fn shut_down(sl: &Sl) {
    let code = unsafe { (sl.shutdown)() };
    if code != abi::RESULT_OK {
        tracing::warn!("Streamline: slShutdown: {} ({code})", abi::result_name(code));
    }
}

const MAX_OTA_DLSSG_PRELOADS: usize = 32;

fn cmp_str_natural(a: &str, b: &str) -> std::cmp::Ordering {
    let mut ai = a.as_bytes();
    let mut bi = b.as_bytes();
    while !ai.is_empty() && !bi.is_empty() {
        let ad = ai[0].is_ascii_digit();
        let bd = bi[0].is_ascii_digit();
        if ad && bd {
            let an = ai.iter().take_while(|c| c.is_ascii_digit()).count();
            let bn = bi.iter().take_while(|c| c.is_ascii_digit()).count();
            let a_trim = &ai[..an];
            let b_trim = &bi[..bn];
            let a_nz = a_trim.iter().position(|&c| c != b'0').unwrap_or(a_trim.len());
            let b_nz = b_trim.iter().position(|&c| c != b'0').unwrap_or(b_trim.len());
            let ord = (a_trim.len() - a_nz)
                .cmp(&(b_trim.len() - b_nz))
                .then_with(|| a_trim[a_nz..].cmp(&b_trim[b_nz..]))
                .then_with(|| an.cmp(&bn));
            if ord != std::cmp::Ordering::Equal {
                return ord;
            }
            ai = &ai[an..];
            bi = &bi[bn..];
        } else {
            let ord = ai[0].to_ascii_lowercase().cmp(&bi[0].to_ascii_lowercase());
            if ord != std::cmp::Ordering::Equal {
                return ord;
            }
            ai = &ai[1..];
            bi = &bi[1..];
        }
    }
    ai.len().cmp(&bi.len())
}

fn cmp_path_natural_desc(a: &Path, b: &Path) -> std::cmp::Ordering {
    let a_name = a.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    let b_name = b.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    cmp_str_natural(b_name, a_name).then_with(|| b.cmp(a))
}

fn collect_ota_dlssg_bins(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth == 0 || out.len() >= MAX_OTA_DLSSG_PRELOADS {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    // Sort natural-descending so newest versioned OTA directories / `.bin` modules
    // (e.g. `20316672` ahead of `9999999`, `310_10` ahead of `310_9`) are preloaded
    // before older cached versions (#101).
    paths.sort_by(|a, b| cmp_path_natural_desc(a, b));
    for path in paths {
        if out.len() >= MAX_OTA_DLSSG_PRELOADS {
            break;
        }
        if path.is_dir() {
            collect_ota_dlssg_bins(&path, depth - 1, out);
        } else if path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("bin"))
        {
            out.push(path);
        }
    }
}

/// Discovers local `nvngx_dlssg.dll` (across all search directories) and cached
/// NVIDIA NGX OTA `.bin` modules under `%ProgramData%\NVIDIA\NGX\models\{dlssg,dlss_g}`
/// so Ada MFG unlock can preload and patch them before Streamline or Skodar
/// caches `numFramesToGenerateMax` (#101).
fn discover_ada_provider_paths(search_dirs: &[PathBuf], program_data: Option<&Path>) -> Vec<PathBuf> {
    let mut found: Vec<PathBuf> = Vec::new();
    for local in search_dirs.iter().map(|dir| dir.join("nvngx_dlssg.dll")).filter(|file| file.is_file()) {
        if !found.iter().any(|existing| same_path(existing, &local)) {
            found.push(local);
        }
    }
    if let Some(root) = program_data {
        let models = root.join("NVIDIA").join("NGX").join("models");
        let mut ota_bins = Vec::new();
        for sub in ["dlssg", "dlss_g"] {
            collect_ota_dlssg_bins(&models.join(sub), 4, &mut ota_bins);
        }
        for bin in ota_bins {
            if !found.iter().any(|existing| same_path(existing, &bin)) {
                found.push(bin);
            }
        }
    }
    found
}

fn set_device_with_ada_unlock(mut unlock: impl FnMut(), set_device: impl FnOnce() -> i32) -> i32 {
    unlock();
    let code = set_device();
    unlock();
    code
}

/// Streamline can cache the DLSS-G limit while initializing. Load and patch
/// local `nvngx_dlssg.dll` and cached NVIDIA NGX OTA `.bin` modules before
/// that first query.
pub(crate) fn prepare_ada_provider(search_dirs: &[PathBuf], verify: bool) {
    use crate::mfg;
    if !mfg::enabled() || mfg::external_loaded() || mfg::arch() != mfg::Arch::Ada {
        return;
    }
    // Hold preloads across initialization and device registration so NGX
    // can reuse patched modules rather than reload unpatched images.
    static PROVIDERS: OnceLock<Vec<Library>> = OnceLock::new();
    let program_data = std::env::var_os("ProgramData")
        .or_else(|| std::env::var_os("PROGRAMDATA"))
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"C:\ProgramData"));
    let mut verified_local = None;
    let _ = PROVIDERS.get_or_init(|| {
        let mut loaded_libs = Vec::new();
        for path in discover_ada_provider_paths(search_dirs, Some(&program_data)) {
            let is_ota = path
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("bin"));
            let loaded = (|| {
                if verify {
                    verify_signature(&path)?;
                }
                load_library(&path).map_err(|err| err.to_string())
            })();
            match loaded {
                Ok(library) => {
                    let version = mfg::loaded_module_version(library.0);
                    if verify && !is_ota && mfg::ada_temporal_requested()
                        && std::env::current_exe().ok()
                            .is_some_and(|exe| exe.parent().is_some_and(|root| bundled_provider(root, &path)))
                    {
                        verified_local = Some(library.0 as usize);
                    }
                    loaded_libs.push((library, is_ota, version));
                }
                Err(why) => tracing::warn!(provider = %path.display(), %why, "Streamline: could not preload DLSS-G for Ada unlock"),
            }
        }
        mfg::retain_newest_ota_providers(loaded_libs)
    });
    mfg::unlock_preloaded(verified_local);
    if mfg::ada_temporal_requested() && !mfg::ada_temporal_applied() {
        tracing::warn!(verified_local = verified_local.is_some(),
            "MFG: temporal adjustment unavailable, keeping stock 0.9.0 MFG");
    }
}

fn requirements(sl: &Sl, feature: u32) -> String {
    // SAFETY: plain data; pointers null, counts zero.
    let mut r: abi::FeatureRequirements = unsafe { std::mem::zeroed() };
    r.base = abi::BaseStructure::new(abi::FEATURE_REQUIREMENTS, 2);
    // SAFETY: a structure to fill.
    if unsafe { (sl.get_feature_requirements)(feature, &mut r) } != 0 {
        return "?".into();
    }
    format!(
        "OS {} (needs {}), driver {} (needs {}){}{}",
        r.os_version_detected,
        r.os_version_required,
        r.driver_version_detected,
        r.driver_version_required,
        if r.flags & abi::REQUIRES_HARDWARE_SCHEDULING != 0 { ", hardware GPU scheduling" } else { "" },
        if r.flags & abi::REQUIRES_VSYNC_OFF != 0 { ", v-sync off" } else { "" },
    )
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Adapter {
    pub(crate) name: String,
    pub(crate) luid: LUID,
    flags: u32,
}

impl From<DXGI_ADAPTER_DESC1> for Adapter {
    fn from(desc: DXGI_ADAPTER_DESC1) -> Self {
        let len = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
        Adapter { name: String::from_utf16_lossy(&desc.Description[..len]), luid: desc.AdapterLuid, flags: desc.Flags }
    }
}

static ASKED_ADAPTER: OnceLock<LUID> = OnceLock::new();

pub(crate) fn streamline_adapter() -> Option<Adapter> {
    let adapter = host_adapter(adapters_by_performance(), adapters_by_output)?;
    let _ = ASKED_ADAPTER.set(adapter.luid);
    Some(adapter)
}

pub(crate) fn warn_if_device_adapter_differs(device: LUID) {
    if let Some(asked) = ASKED_ADAPTER.get().filter(|asked| **asked != device) {
        tracing::warn!(?asked, ?device, "Streamline was asked about another adapter than the host device's");
    }
}

fn host_adapter(by_performance: Vec<Adapter>, by_output: impl FnOnce() -> Vec<Adapter>) -> Option<Adapter> {
    by_performance
        .into_iter()
        .find(|a| a.flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0)
        .or_else(|| by_output().into_iter().next())
}

fn adapters_by_performance() -> Vec<Adapter> {
    let Ok(factory) = (unsafe { CreateDXGIFactory2::<IDXGIFactory6>(DXGI_CREATE_FACTORY_FLAGS(0)) }) else {
        return Vec::new();
    };
    (0..)
        .map_while(|i| unsafe { factory.EnumAdapterByGpuPreference::<IDXGIAdapter1>(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE) }.ok())
        .filter_map(|a| unsafe { a.GetDesc1() }.ok())
        .map(Adapter::from)
        .collect()
}

fn adapters_by_output() -> Vec<Adapter> {
    let Ok(factory) = (unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }) else {
        return Vec::new();
    };
    (0..)
        .map_while(|i| unsafe { factory.EnumAdapters1(i) }.ok())
        .filter_map(|a| unsafe { a.GetDesc1() }.ok())
        .map(Adapter::from)
        .collect()
}

pub(crate) fn unsupported_hint(code: i32, adapter: Option<LUID>) -> &'static str {
    match (code, adapter) {
        (abi::RESULT_OS_DISABLED_HWS, Some(luid)) => crate::hags::Hags::of(luid).disabled_hint(),
        (abi::RESULT_OS_DISABLED_HWS, None) => crate::hags::Hags::Off.disabled_hint(),
        (abi::RESULT_DRIVER_OUT_OF_DATE, _) => " (update the NVIDIA driver)",
        _ => "",
    }
}

#[cfg(test)]
mod adapter_tests {
    use super::*;

    fn adapter(name: &str, luid: u32, flags: u32) -> Adapter {
        Adapter { name: name.into(), luid: LUID { LowPart: luid, HighPart: 0 }, flags }
    }

    fn software() -> u32 {
        DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32
    }

    #[test]
    fn streamline_is_asked_about_the_high_performance_gpu_not_the_igpu_on_output_zero() {
        let igpu = adapter("AMD Radeon(TM) Graphics", 0x1_1001, 0);
        let dgpu = adapter("NVIDIA GeForce RTX 5080", 0x2_2002, 0);
        let basic = adapter("Microsoft Basic Render Driver", 0x3_3003, software());
        let by_output = vec![igpu.clone(), dgpu.clone(), basic.clone()];
        let picked = host_adapter(vec![dgpu.clone(), igpu, basic], || by_output);
        assert_eq!(picked.map(|a| a.luid), Some(dgpu.luid));
    }

    #[test]
    fn software_adapters_are_skipped_like_the_host_device_skips_them() {
        let basic = adapter("Microsoft Basic Render Driver", 7, software());
        let dgpu = adapter("NVIDIA GeForce RTX 5080", 9, 0);
        let picked = host_adapter(vec![basic, dgpu.clone()], || panic!("the high-performance list had a GPU"));
        assert_eq!(picked, Some(dgpu));
    }

    #[test]
    fn without_a_hardware_high_performance_adapter_the_default_adapter_is_asked() {
        let basic = adapter("Microsoft Basic Render Driver", 7, software());
        let first_output = adapter("NVIDIA GeForce RTX 4090", 3, 0);
        let second_output = adapter("AMD Radeon(TM) Graphics", 4, 0);
        let outputs = || vec![first_output.clone(), second_output.clone()];
        assert_eq!(host_adapter(vec![basic], outputs), Some(first_output.clone()));
        assert_eq!(host_adapter(Vec::new(), outputs), Some(first_output.clone()));
        assert_eq!(host_adapter(Vec::new(), Vec::new), None);
    }

    #[test]
    fn the_hint_for_disabled_scheduling_comes_from_windows_not_a_fixed_string() {
        assert_eq!(unsupported_hint(abi::RESULT_DRIVER_OUT_OF_DATE, None), " (update the NVIDIA driver)");
        assert_eq!(unsupported_hint(abi::RESULT_ADAPTER_NOT_SUPPORTED, None), "");
        assert_eq!(unsupported_hint(abi::RESULT_OS_DISABLED_HWS, None), crate::hags::Hags::Off.disabled_hint());
        let missing = LUID { LowPart: u32::MAX, HighPart: i32::MAX };
        assert!(!unsupported_hint(abi::RESULT_OS_DISABLED_HWS, Some(missing)).is_empty());
    }
}

unsafe extern "C" fn log_message(kind: u32, message: *const c_char) {
    if message.is_null() {
        return;
    }
    // SAFETY: a NUL-terminated message for the call.
    let text = unsafe { CStr::from_ptr(message) }.to_string_lossy();
    let text = text.trim_end();
    // (Every plugin in the folder that was not asked for says so.)
    if text.contains("since it is was not requested by the host") {
        return;
    }
    static SAID: AtomicU64 = AtomicU64::new(0);
    match kind {
        abi::LOG_ERROR | abi::LOG_WARN => {
            // A bound: Streamline repeats itself every frame when unhappy.
            let n = SAID.fetch_add(1, Relaxed);
            if n < 200 || (n.is_multiple_of(1000) && !crate::pacing::active()) {
                if kind == abi::LOG_ERROR {
                    tracing::error!(target: "streamline", "{text}");
                } else {
                    tracing::warn!(target: "streamline", "{text}");
                }
            }
        }
        _ => crate::pacing::unpaced!(debug, target: "streamline", "{text}"),
    }
}

fn wide(path: &Path) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    path.as_os_str().encode_wide().chain([0]).collect()
}

/// Plugin and NGX feature search folders passed to `slInit`: Streamline's own
/// folder always comes first (so Streamline loads its plugins from there),
/// followed by the DLSS model folder (`LARP_DLSS_PATH` / `<exe>\dlss`) when
/// distinct. Streamline's `sl.common` forwards all `paths_to_plugins` entries
/// to `NVSDK_NGX_FeatureCommonInfo::PathListInfo` on `slSetD3DDevice`, so
/// omitting the DLSS folder causes larp's subsequent NGX DLSS Super Resolution
/// init to fail with `0xBAD00004` (`FeatureNotFound`) unless `nvngx_dlss.dll`
/// is duplicated into `<exe>\streamline` (issue #1080).
#[cfg(test)]
fn plugin_search_paths(streamline_dir: &Path, dlss_dir: Option<&Path>) -> Vec<PathBuf> {
    let extras: Vec<&Path> = dlss_dir.into_iter().collect();
    plugin_search_paths_with_extras(streamline_dir, &extras)
}

/// Plugin and NGX feature search folders passed to `slInit` (`paths_to_plugins` ->
/// `sl.common` -> `NVSDK_NGX_FeatureCommonInfo::PathListInfo`). Includes Streamline's own
/// folder first, followed by deduplicated DLSS, Reflex 2 (`framewarp`), and DLSS 5 (`dlssnr`)
/// model folders so NGX initialized by `slSetD3DDevice` finds `nvngx_dlssnr.dll` instead of
/// failing with `0xBAD00004` (`FeatureNotFound`, #291).
fn plugin_search_paths_with_extras(streamline_dir: &Path, extras: &[&Path]) -> Vec<PathBuf> {
    let primary = std::path::absolute(streamline_dir).unwrap_or_else(|_| streamline_dir.to_path_buf());
    let mut dirs = vec![primary];
    for extra in extras {
        let candidate = std::path::absolute(extra).unwrap_or_else(|_| extra.to_path_buf());
        if !dirs.iter().any(|existing| same_path(existing, &candidate)) {
            dirs.push(candidate);
        }
    }
    dirs
}

fn bundled_provider(root: &Path, candidate: &Path) -> bool {
    [root.join("streamline"), root.join("bin").join("streamline")]
        .iter().any(|d| same_path(&d.join("nvngx_dlssg.dll"), candidate))
}

#[test]
fn bundled_provider_layouts() {
    let root = Path::new("local");
    assert!(bundled_provider(root, &root.join("bin/streamline/nvngx_dlssg.dll")));
    assert!(bundled_provider(root, &root.join("streamline/nvngx_dlssg.dll")));
    assert!(!bundled_provider(root, &root.join("mods/nvngx_dlssg.dll")));
    assert!(!bundled_provider(root, &root.join("bin/streamline/other.dll")));
}

fn same_path(a: &Path, b: &Path) -> bool {
    if let (Ok(ca), Ok(cb)) = (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        return ca == cb;
    }
    let norm = |p: &Path| {
        p.to_string_lossy()
            .trim_end_matches(['\\', '/'])
            .replace('/', "\\")
            .to_ascii_lowercase()
    };
    norm(a) == norm(b)
}

/// Verify the Authenticode signature of a Streamline runtime DLL.
pub(crate) fn verify_signature(path: &Path) -> Result<(), String> {
    use windows_sys::Win32::Security::WinTrust::*;
    let file = wide(path);
    let mut info = WINTRUST_FILE_INFO {
        cbStruct: size_of::<WINTRUST_FILE_INFO>() as u32,
        pcwszFilePath: file.as_ptr(),
        hFile: std::ptr::null_mut(),
        pgKnownSubject: std::ptr::null_mut(),
    };
    let mut data = WINTRUST_DATA {
        cbStruct: size_of::<WINTRUST_DATA>() as u32,
        dwUIChoice: WTD_UI_NONE,
        fdwRevocationChecks: WTD_REVOKE_NONE,
        dwUnionChoice: WTD_CHOICE_FILE,
        Anonymous: WINTRUST_DATA_0 { pFile: &mut info },
        dwStateAction: WTD_STATEACTION_VERIFY,
        dwProvFlags: WTD_CACHE_ONLY_URL_RETRIEVAL | WTD_REVOCATION_CHECK_NONE,
        ..Default::default()
    };
    let mut action = WINTRUST_ACTION_GENERIC_VERIFY_V2;
    // SAFETY: filled structures that live through both calls.
    let code = unsafe { WinVerifyTrust(std::ptr::null_mut(), &mut action, (&raw mut data).cast()) };
    data.dwStateAction = WTD_STATEACTION_CLOSE;
    // SAFETY: as above; closes the state the first call opened.
    unsafe { WinVerifyTrust(std::ptr::null_mut(), &mut action, (&raw mut data).cast()) };
    if code == 0 {
        Ok(())
    } else {
        Err(format!(
            "{} is not validly signed ({:#x}; LARP_STREAMLINE_VERIFY=0 skips the check)",
            path.display(),
            code as u32
        ))
    }
}

fn load_library(path: &Path) -> std::io::Result<Library> {
    use windows_sys::Win32::System::LibraryLoader::{
        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
    };
    let file = wide(path);
    // Its own folder and System32 only, never the current folder.
    // SAFETY: a NUL-terminated full path.
    let module =
        unsafe { LoadLibraryExW(file.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32) };
    if module.is_null() {
        return Err(std::io::Error::last_os_error());
    }
    Ok(Library(module))
}

fn load(path: &Path) -> Result<Sl, String> {
    use windows_sys::Win32::System::LibraryLoader::GetProcAddress;

    let library = load_library(path).map_err(|err| format!("{INTERPOSER} did not load ({err})"))?;
    let module = library.0;
    let find = |name: &CStr| {
        // SAFETY: a loaded module and a NUL-terminated name.
        unsafe { GetProcAddress(module, name.as_ptr().cast()) }
            .map(|f| f as *const c_void)
            .ok_or_else(|| format!("{INTERPOSER} has no {}", name.to_string_lossy()))
    };
    macro_rules! get {
        ($name:literal, $t:ty) => {
            // SAFETY: the export of that name has the header's signature.
            unsafe { std::mem::transmute::<*const c_void, $t>(find($name)?) }
        };
    }
    Ok(Sl {
        init: get!(c"slInit", abi::SlInit),
        is_feature_supported: get!(c"slIsFeatureSupported", abi::SlIsFeatureSupported),
        evaluate_feature: get!(c"slEvaluateFeature", abi::SlEvaluateFeature),
        set_tag_for_frame: get!(c"slSetTagForFrame", abi::SlSetTagForFrame),
        get_feature_requirements: get!(c"slGetFeatureRequirements", abi::SlGetFeatureRequirements),
        get_feature_version: get!(c"slGetFeatureVersion", abi::SlGetFeatureVersion),
        upgrade_interface: get!(c"slUpgradeInterface", abi::SlUpgradeInterface),
        set_constants: get!(c"slSetConstants", abi::SlSetConstants),
        get_feature_function: get!(c"slGetFeatureFunction", abi::SlGetFeatureFunction),
        get_new_frame_token: get!(c"slGetNewFrameToken", abi::SlGetNewFrameToken),
        set_d3d_device: get!(c"slSetD3DDevice", abi::SlSetD3DDevice),
        free_resources: get!(c"slFreeResources", abi::SlFreeResources),
        shutdown: get!(c"slShutdown", abi::SlShutdown),
        _library: library,
    })
}

fn log_version(sl: &Sl, feature: u32, name: &str) {
    let mut version = abi::FeatureVersion {
        base: abi::BaseStructure::new(abi::FEATURE_VERSION, 1),
        version_sl: abi::Version::default(),
        version_ngx: abi::Version::default(),
    };
    // SAFETY: a structure to fill.
    let code = unsafe { (sl.get_feature_version)(feature, &mut version) };
    if code == 0 {
        tracing::info!(streamline = %version.version_sl, ngx = %version.version_ngx, "Streamline: {name} loaded");
    }
}

/// Registers the native host `ID3D12Device` with Streamline (factory-only proxy:
/// the device and direct command queue stay native, matching Streamline manual
/// hooking). Ada MFG unlock runs before and after `slSetD3DDevice`.
pub(crate) fn device_made(device: &ID3D12Device) {
    let supported = SUPPORTED.load(Acquire);
    if supported == 0 {
        return;
    }
    let Some(sl) = SL.get() else { return };
    // Streamline's maximum is cached during device registration: lift the Ada
    // gate before and right after `slSetD3DDevice` in case NGX loaded a cached
    // OTA `.bin` provider during registration (`crate::mfg`).
    let code = set_device_with_ada_unlock(
        crate::mfg::try_unlock_loaded_providers,
        // SAFETY: the native device.
        || unsafe { (sl.set_d3d_device)(device.as_raw()) },
    );
    if code != 0 {
        tracing::warn!("Streamline: slSetD3DDevice failed: {} ({code}); everything through it stays off", abi::result_name(code));
        let _ = WHY_NOT.set(format!("slSetD3DDevice failed: {} ({code})", abi::result_name(code)));
        shut_down(sl);
        return;
    }
    let function = |bit: u32, feature: u32, name: &CStr| -> Option<*mut c_void> {
        if supported & bit == 0 {
            return None;
        }
        let mut f = std::ptr::null_mut();
        // SAFETY: a NUL-terminated name and an out pointer.
        let code = unsafe { (sl.get_feature_function)(feature, name.as_ptr(), &mut f) };
        if code != 0 || f.is_null() {
            tracing::warn!("Streamline: no {} ({}, {code})", name.to_string_lossy(), abi::result_name(code));
            return None;
        }
        Some(f)
    };
    macro_rules! f {
        ($bit:expr, $feature:expr, $name:literal, $t:ty) => {
            // SAFETY: the function of that name has the header's signature.
            function($bit, $feature, $name).map(|f| unsafe { std::mem::transmute::<*mut c_void, $t>(f) })
        };
    }
    let functions = Functions {
        dlss_set_options: f!(HAS_SUPER_RESOLUTION, abi::FEATURE_DLSS, c"slDLSSSetOptions", abi::SlDlssSetOptions),
        dlss_get_optimal_settings: f!(
            HAS_SUPER_RESOLUTION,
            abi::FEATURE_DLSS,
            c"slDLSSGetOptimalSettings",
            abi::SlDlssGetOptimalSettings
        ),
        dlss_get_state: f!(HAS_SUPER_RESOLUTION, abi::FEATURE_DLSS, c"slDLSSGetState", abi::SlDlssGetState),
        dlssd_set_options: f!(HAS_RAY_RECONSTRUCTION, abi::FEATURE_DLSS_RR, c"slDLSSDSetOptions", abi::SlDlssdSetOptions),
        dlssd_get_optimal_settings: f!(
            HAS_RAY_RECONSTRUCTION,
            abi::FEATURE_DLSS_RR,
            c"slDLSSDGetOptimalSettings",
            abi::SlDlssdGetOptimalSettings
        ),
        dlssd_get_state: f!(HAS_RAY_RECONSTRUCTION, abi::FEATURE_DLSS_RR, c"slDLSSDGetState", abi::SlDlssdGetState),
        dlssg_set_options: f!(HAS_FRAME_GENERATION, abi::FEATURE_DLSS_G, c"slDLSSGSetOptions", abi::SlDlssgSetOptions),
        dlssg_get_state: f!(HAS_FRAME_GENERATION, abi::FEATURE_DLSS_G, c"slDLSSGGetState", abi::SlDlssgGetState),
        reflex_set_options: f!(HAS_REFLEX, abi::FEATURE_REFLEX, c"slReflexSetOptions", abi::SlReflexSetOptions),
        reflex_sleep: f!(HAS_REFLEX, abi::FEATURE_REFLEX, c"slReflexSleep", abi::SlReflexSleep),
        pcl_set_marker: f!(HAS_REFLEX, abi::FEATURE_PCL, c"slPCLSetMarker", abi::SlPclSetMarker),
        present_begins: f!(u32::MAX, abi::FEATURE_COMMON, c"slHookPresent", abi::SlHookPresent),
        present_ended: f!(u32::MAX, abi::FEATURE_COMMON, c"slHookAfterPresent", abi::SlHookAfterPresent),
    };
    for (bit, feature, name) in [
        (HAS_SUPER_RESOLUTION, abi::FEATURE_DLSS, "DLSS Super Resolution"),
        (HAS_RAY_RECONSTRUCTION, abi::FEATURE_DLSS_RR, "DLSS Ray Reconstruction"),
        (HAS_FRAME_GENERATION, abi::FEATURE_DLSS_G, "DLSS Frame Generation"),
        (HAS_REFLEX, abi::FEATURE_REFLEX, "Reflex"),
    ] {
        if supported & bit != 0 {
            log_version(sl, feature, name);
        }
    }
    let reflex = functions.reflex_set_options.is_some() && functions.reflex_sleep.is_some() && functions.pcl_set_marker.is_some();
    let have = reflex && functions.dlssg_set_options.is_some() && functions.dlssg_get_state.is_some();
    let super_resolution = functions.dlss_set_options.is_some();
    let ray_reconstruction = super_resolution && functions.dlssd_set_options.is_some();
    let _ = FUNCTIONS.set(functions);
    let proxied = backend_streamline();
    REFLEX_READY.store(reflex && proxied && !crate::xefg::on(), Release);
    FG_READY.store(have && proxied, Release);
    SUPER_RESOLUTION_READY.store(super_resolution, Release);
    RAY_RECONSTRUCTION_READY.store(ray_reconstruction, Release);
    tracing::info!(super_resolution, ray_reconstruction, "Streamline: native device registered for DLSS upscaling");
    if !proxied {
        return;
    }
    if have {
        tracing::info!("Streamline: native device registered (factory-only proxy; native direct queue)");
    } else {
        tracing::warn!("Streamline: DLSS Frame Generation stays off: required feature functions missing");
    }
}

/// Streamline's proxy of `factory` for creating the swap chain with the host's
/// native direct command queue; `None` where Streamline FG is not ready.
pub(crate) fn swap_chain_factory(factory: &IDXGIFactory2) -> Option<IDXGIFactory2> {
    if !FG_READY.load(Acquire) {
        return None;
    }
    let sl = SL.get()?;
    // SAFETY: `factory` is a valid live `IDXGIFactory2` and `sl.upgrade_interface` is Streamline's entrypoint.
    match unsafe { upgrade_factory_interface(factory, sl.upgrade_interface) } {
        Ok(upgraded) => Some(upgraded),
        Err(code) => {
            tracing::warn!("Streamline: the DXGI factory was not upgraded: {} ({code})", abi::result_name(code));
            FG_READY.store(false, Release);
            crate::hudless::update_wanted();
            None
        }
    }
}

/// Calls Streamline's `slUpgradeInterface((void**)&raw)` with an owned COM reference on
/// `factory`, matching Streamline's documented `slUpgradeInterface((void**)&factory)` contract
/// (the proxy takes ownership of the caller's reference so swapchain teardown can never
/// double-release `factory`). On failure, `from_raw(raw)` re-adopts the original reference if
/// still non-null so it is released cleanly.
unsafe fn upgrade_factory_interface(
    factory: &IDXGIFactory2,
    upgrade: abi::SlUpgradeInterface,
) -> Result<IDXGIFactory2, i32> {
    // The proxy takes over this owned COM reference.
    let mut raw = factory.clone().into_raw();
    // SAFETY: a DXGI factory pointer with its own owned reference.
    let code = unsafe { upgrade(&mut raw) };
    // SAFETY: on success the proxy, else the original factory, each owning that ref.
    let upgraded = (!raw.is_null()).then(|| unsafe { IDXGIFactory2::from_raw(raw) });
    if code != 0 {
        return Err(code);
    }
    upgraded.ok_or(0)
}

pub(crate) fn swap_chain_made(proxied: bool, error: Option<&windows::core::Error>) {
    SWAP_CHAIN_PROXIED.store(proxied, Release);
    if proxied {
        let sl_bufs = buffers();
        let sl_explicit = std::env::var("LARP_SL_BUFFERS").ok().is_some_and(|v| !v.trim().is_empty());
        let swap_env = std::env::var("LARP_SWAPCHAIN_BUFFERS").ok().filter(|v| !v.trim().is_empty());
        tracing::info!(
            buffers = sl_bufs,
            "Streamline: our swap chain is Streamline's proxy; DLSS Frame Generation runs on its presents (controlled by LARP_SL_BUFFERS)"
        );
        if !sl_explicit && let Some(asked) = swap_env {
            tracing::info!(
                sl_buffers = sl_bufs,
                larp_swapchain_buffers = asked,
                "Streamline: proxy swap chain uses LARP_SL_BUFFERS (not LARP_SWAPCHAIN_BUFFERS); set LARP_SL_BUFFERS to change proxy buffer count"
            );
        }
    } else {
        FG_READY.store(false, Release);
        tracing::warn!(
            error = error.map(|e| e.to_string()).unwrap_or_default(),
            "Streamline: the swap chain could not be made through the proxy; made as before, frame generation off"
        );
    }
    crate::hudless::update_wanted();
}

fn frame_token(sl: &Sl, index: u32) -> Option<*mut abi::FrameToken> {
    let mut token = std::ptr::null_mut();
    // SAFETY: an out pointer and an index.
    let code = unsafe { (sl.get_new_frame_token)(&mut token, &index) };
    (code == 0 && !token.is_null()).then_some(token)
}

/// Frame numbers given to Streamline are 32-bit and never 0.
fn index(frame: u64) -> u32 {
    (frame as u32).max(1)
}

// Reflex through Streamline, for `crate::reflex` (same frame numbers, same
// marker kinds: SL's PCL markers are NVAPI's).

/// `slReflexSetOptions`: 0 off, 1 low latency, 2 with boost. The SL result.
pub(crate) fn reflex_set(mode: u32, interval_us: u32) -> i32 {
    #[cfg(test)]
    if let Some(set) = testing::REFLEX_SET.get() {
        return reflex_options(set, mode, interval_us);
    }
    let Some(set) = FUNCTIONS.get().and_then(|f| f.reflex_set_options) else { return -1 };
    reflex_options(set, mode, interval_us)
}

#[cfg(test)]
pub(crate) mod testing {
    pub(crate) type SleepParts = (super::abi::SlReflexSleep, fn(u64) -> Option<*mut super::abi::FrameToken>);

    thread_local! {
        pub(crate) static REFLEX_SET: std::cell::Cell<Option<super::abi::SlReflexSetOptions>> = const { std::cell::Cell::new(None) };
        pub(crate) static REFLEX_SLEEP: std::cell::Cell<Option<SleepParts>> = const { std::cell::Cell::new(None) };
        pub(crate) static LIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    pub(crate) fn reset_rearm_for_test() {
        super::NEEDS_REARM.store(false, std::sync::atomic::Ordering::Release);
        super::LAST_FOCUSED.store(true, std::sync::atomic::Ordering::Release);
    }

    pub(crate) fn take_rearm_for_test() -> bool {
        super::NEEDS_REARM.swap(false, std::sync::atomic::Ordering::AcqRel)
    }

    pub(crate) fn set_fg_state_for_test(on: bool, shown_per_frame: u32) {
        super::FG_ON.store(on, std::sync::atomic::Ordering::Relaxed);
        super::FG_PER.store(shown_per_frame.max(1), std::sync::atomic::Ordering::Relaxed);
    }
}

pub(crate) fn reflex_options(set: abi::SlReflexSetOptions, mode: u32, interval_us: u32) -> i32 {
    let options = abi::ReflexOptions {
        base: abi::BaseStructure::new(abi::REFLEX_OPTIONS, 1),
        mode,
        frame_limit_us: interval_us,
        use_markers_to_optimize: false,
        virtual_key: 0,
        id_thread: 0,
    };
    // SAFETY: filled options.
    serialized(|| unsafe { set(&options) })
}

/// `slReflexSleep` for frame `frame`.
pub(crate) fn reflex_sleep(frame: u64) -> Option<i32> {
    let (Some(sleep), Some(token)) = sleep_and_token(frame) else { return Some(-1) };
    if crate::reflex::sleep_yields_to_floor() {
        return None;
    }
    // SAFETY: a live frame token.
    Some(unsafe { sleep(token) })
}

fn sleep_and_token(frame: u64) -> (Option<abi::SlReflexSleep>, Option<*mut abi::FrameToken>) {
    #[cfg(test)]
    if let Some((sleep, token)) = testing::REFLEX_SLEEP.get() {
        return (Some(sleep), token(frame));
    }
    let (Some(sl), Some(sleep)) = (SL.get(), FUNCTIONS.get().and_then(|f| f.reflex_sleep)) else { return (None, None) };
    (Some(sleep), frame_token(sl, index(frame)))
}

/// `slPCLSetMarker` of `kind` (NVAPI's numbering) for frame `frame`.
pub(crate) fn pcl_marker(frame: u64, kind: u32) -> i32 {
    if kind == abi::SIMULATION_END {
        BUILT_FRAME.store(frame, Release);
    }
    let (Some(sl), Some(marker)) = (SL.get(), FUNCTIONS.get().and_then(|f| f.pcl_set_marker)) else { return -1 };
    let Some(token) = frame_token(sl, index(frame)) else { return -1 };
    // SAFETY: a live frame token.
    unsafe { marker(kind, token) }
}

// Explicit DXGI format normalization + Alt-Tab focus & 1x stall watchdog.

pub(crate) fn normalize_color_format(raw: i32) -> u32 {
    use windows::Win32::Graphics::Dxgi::Common::*;
    match DXGI_FORMAT(raw) {
        DXGI_FORMAT_R16G16B16A16_FLOAT | DXGI_FORMAT_R16G16B16A16_TYPELESS => {
            DXGI_FORMAT_R16G16B16A16_FLOAT.0 as u32
        }
        DXGI_FORMAT_R10G10B10A2_UNORM | DXGI_FORMAT_R10G10B10A2_TYPELESS => {
            DXGI_FORMAT_R10G10B10A2_UNORM.0 as u32
        }
        DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_B8G8R8A8_TYPELESS => {
            DXGI_FORMAT_B8G8R8A8_UNORM.0 as u32
        }
        DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => DXGI_FORMAT_B8G8R8A8_UNORM_SRGB.0 as u32,
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => DXGI_FORMAT_R8G8B8A8_UNORM_SRGB.0 as u32,
        DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R8G8B8A8_TYPELESS => {
            DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32
        }
        other if other.0 > 0 => other.0 as u32,
        _ => DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32,
    }
}

pub(crate) fn normalize_mvec_format(raw: Option<i32>) -> u32 {
    use windows::Win32::Graphics::Dxgi::Common::*;
    match raw.map(DXGI_FORMAT) {
        Some(DXGI_FORMAT_R32G32_FLOAT | DXGI_FORMAT_R32G32_TYPELESS) => {
            DXGI_FORMAT_R32G32_FLOAT.0 as u32
        }
        Some(DXGI_FORMAT_R16G16B16A16_FLOAT | DXGI_FORMAT_R16G16B16A16_TYPELESS) => {
            DXGI_FORMAT_R16G16B16A16_FLOAT.0 as u32
        }
        Some(DXGI_FORMAT_R32G32B32A32_FLOAT | DXGI_FORMAT_R32G32B32A32_TYPELESS) => {
            DXGI_FORMAT_R32G32B32A32_FLOAT.0 as u32
        }
        Some(DXGI_FORMAT_R16G16_FLOAT | DXGI_FORMAT_R16G16_TYPELESS) => {
            DXGI_FORMAT_R16G16_FLOAT.0 as u32
        }
        Some(other) if other.0 > 0 => other.0 as u32,
        _ => DXGI_FORMAT_R16G16_FLOAT.0 as u32,
    }
}

pub(crate) fn normalize_depth_format(raw: Option<i32>) -> u32 {
    use windows::Win32::Graphics::Dxgi::Common::*;
    match raw.map(DXGI_FORMAT) {
        Some(DXGI_FORMAT_D32_FLOAT) => DXGI_FORMAT_D32_FLOAT.0 as u32,
        Some(DXGI_FORMAT_R32_FLOAT | DXGI_FORMAT_R32_TYPELESS) => DXGI_FORMAT_R32_FLOAT.0 as u32,
        Some(
            DXGI_FORMAT_D32_FLOAT_S8X24_UINT
            | DXGI_FORMAT_R32G8X24_TYPELESS
            | DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
        ) => DXGI_FORMAT_D32_FLOAT_S8X24_UINT.0 as u32,
        Some(
            DXGI_FORMAT_D24_UNORM_S8_UINT
            | DXGI_FORMAT_R24G8_TYPELESS
            | DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
        ) => DXGI_FORMAT_D24_UNORM_S8_UINT.0 as u32,
        Some(DXGI_FORMAT_D16_UNORM | DXGI_FORMAT_R16_TYPELESS) => DXGI_FORMAT_D16_UNORM.0 as u32,
        Some(DXGI_FORMAT_R16_UNORM) => DXGI_FORMAT_R16_UNORM.0 as u32,
        Some(DXGI_FORMAT_R16_FLOAT) => DXGI_FORMAT_R16_FLOAT.0 as u32,
        Some(other) if other.0 > 0 => other.0 as u32,
        _ => DXGI_FORMAT_D32_FLOAT.0 as u32,
    }
}

/// Explicitly populates all five `DlssgOptions` DXGI buffer formats with concrete,
/// non-typeless `DXGI_FORMAT` values so `eFailHDRFormatNotSupported` (`0x4`) cannot
/// fire across SDR <-> HDR10 PQ / scRGB swap-chain transitions.
pub(crate) fn normalize_dlssg_formats(
    color_raw: i32,
    mvec_raw: Option<i32>,
    depth_raw: Option<i32>,
    hudless_raw: Option<i32>,
    ui_raw: Option<i32>,
) -> abi::DlssgFormats {
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;
    let color = normalize_color_format(color_raw);
    let hudless = hudless_raw.map_or(color, normalize_color_format);
    let ui = ui_raw.map_or(DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32, normalize_color_format);
    abi::DlssgFormats {
        color,
        mvec: normalize_mvec_format(mvec_raw),
        depth: normalize_depth_format(depth_raw),
        hudless,
        ui,
    }
}

const STALL_WATCHDOG_FRAMES: u32 = 60;
const REARM_COOLDOWN: std::time::Duration = std::time::Duration::from_secs(2);
const MOST_FUTILE_REARMS: u32 = 3;

static NEEDS_REARM: AtomicBool = AtomicBool::new(false);
static FORCE_RESET: AtomicBool = AtomicBool::new(false);
static LAST_FOCUSED: AtomicBool = AtomicBool::new(true);
static MENU_FG_PAUSE: AtomicBool = AtomicBool::new(false);
static MENU_FG_PAUSE_ENV: OnceLock<bool> = OnceLock::new();
/// 0 = inherit `LARP_MENU_FG_PAUSE`, 1 = forced off, 2 = forced on (dev hot-reload).
static MENU_FG_PAUSE_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static WATCHDOG_REARMS: AtomicU64 = AtomicU64::new(0);
static LAST_VRAM_BYTES: AtomicU64 = AtomicU64::new(0);

fn parse_menu_fg_pause_env(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        Some(v) if v.eq_ignore_ascii_case("0")
            || v.eq_ignore_ascii_case("false")
            || v.eq_ignore_ascii_case("off")
            || v.eq_ignore_ascii_case("no") => false,
        _ => true,
    }
}

fn menu_fg_pause_enabled() -> bool {
    match MENU_FG_PAUSE_OVERRIDE.load(Relaxed) {
        1 => false,
        2 => true,
        _ => *MENU_FG_PAUSE_ENV.get_or_init(|| {
            parse_menu_fg_pause_env(std::env::var("LARP_MENU_FG_PAUSE").ok().as_deref())
        }),
    }
}

/// Pauses Streamline DLSS-G interpolation while a native Pause/Map/Settings menu is
/// open without Live Preview so menus run at `eff_mult = 1` with no FG buffer lag.
pub fn set_menu_fg_pause(paused: bool) {
    MENU_FG_PAUSE.store(paused, Release);
}

/// Runtime dev override for `LARP_MENU_FG_PAUSE` (`None` restores env/default).
pub fn set_menu_fg_pause_enabled_override(enabled: Option<bool>) {
    let raw = match enabled {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    MENU_FG_PAUSE_OVERRIDE.store(raw, Release);
}

#[inline]
pub fn menu_fg_pause_active() -> bool {
    MENU_FG_PAUSE.load(Acquire) && menu_fg_pause_enabled()
}

#[inline]
pub(crate) fn should_rearm_on_focus(was_focused: bool, now_focused: bool) -> bool {
    !was_focused && now_focused
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn step_stall_watchdog(
    given_on: bool,
    focused: bool,
    shown_each: u32,
    status: u32,
    stall_frames: &mut u32,
    futile_rearms: &mut u32,
    last_rearm_at: Option<std::time::Instant>,
    now: std::time::Instant,
) -> bool {
    if !given_on || !focused {
        *stall_frames = 0;
        return false;
    }
    if shown_each > 1 {
        *stall_frames = 0;
        *futile_rearms = 0;
        return false;
    }
    if status != 0 || *futile_rearms >= MOST_FUTILE_REARMS {
        *stall_frames = 0;
        return false;
    }
    *stall_frames = stall_frames.saturating_add(1);
    if *stall_frames >= STALL_WATCHDOG_FRAMES
        && last_rearm_at.is_none_or(|at| now.saturating_duration_since(at) >= REARM_COOLDOWN)
    {
        *stall_frames = 0;
        *futile_rearms += 1;
        return true;
    }
    false
}

/// Called on `WM_ACTIVATE` from `host.rs`. Returning from Alt-Tab (`false -> true`) arms a clean
/// `DLSSG_OFF -> DLSSG_ON` re-arm and history reset on the next tagged present.
pub fn on_focus_changed(active: bool) {
    let was = LAST_FOCUSED.swap(active, AcqRel);
    if should_rearm_on_focus(was, active) && live() {
        arm_focus_rearm();
    }
}

fn arm_focus_rearm() {
    FORCE_RESET.store(true, Release);
    NEEDS_REARM.store(true, Release);
}

fn absorb_focus_reset(state: &mut State) {
    if FORCE_RESET.swap(false, AcqRel) {
        state.force_reset = true;
        state.stall_frames = 0;
        state.futile_rearms = 0;
    }
}

type SlOptionsRequest = ([u32; 2], u32, Option<u32>, abi::DlssgFormats, bool);

// Frame generation at the present.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FrameSizes {
    render: [u32; 2],
    vectors: [u32; 2],
    output: [u32; 2],
    picture: abi::Extent,
    formats: abi::DlssgFormats,
}

#[derive(Default)]
struct State {
    /// Frame generation on, and the frames generated to each it was asked.
    on: bool,
    generated: u32,
    /// The most the card generates natively, as DLSS-G reported (0 not asked yet).
    native_most: u32,
    dynamic_supported: bool,
    dynamic_target: Option<u32>,
    cap: crate::dlssfg::DisplayCap,
    /// The most the card generates, within DLSS-G and MFG unlocker limits (0 not asked yet).
    most: u32,
    /// True after `slDLSSGSetOptions` stepped down from a rejected higher count.
    stepped_down: bool,
    /// True once an external MFG unlocker or older Streamline plugin rejected
    /// explicit buffer formats / mvec-depth dimensions and accepted minimal options.
    minimal_options: bool,
    /// Dimensions and picture extent of the last usable present.
    previous_sizes: Option<FrameSizes>,
    /// Consecutive untagged frames while FG was desired (`wanted != 0`).
    untagged_streak: u32,
    /// Forces `sl::Constants::reset = TRUE` on the next valid tagged frame (set after any
    /// untagged / grace-held frame so Streamline never interpolates across a cut or menu).
    force_reset: bool,
    recent: crate::pacing::transitions::Recent,
    /// Pending explicit DXGI formats, depth/mvec size, and UI recomposition flag for `set_switch`.
    pending_formats: Option<abi::DlssgFormats>,
    applied_formats: abi::DlssgFormats,
    pending_mvec_depth: [u32; 2],
    pending_ui_recomp: bool,
    applied_ui_recomp: bool,
    /// Stall/dropout watchdog state (60 focused 1x frames -> OFF/ON re-arm with cooldown).
    stall_frames: u32,
    last_rearm_at: Option<std::time::Instant>,
    futile_rearms: u32,
    /// 1 s retry backoff for refused option requests (armed on ON/re-arm refusals or >= 3 OFF refusals).
    failed_options: Option<(SlOptionsRequest, std::time::Instant)>,
    off_refusals: u32,
    tags_live: bool,
    resources_kept: bool,
}

impl State {
    fn resolved_formats(&self) -> abi::DlssgFormats {
        self.pending_formats
            .unwrap_or_else(|| normalize_dlssg_formats(0, None, None, None, None))
    }

    fn retry_options(&self, request: SlOptionsRequest) -> bool {
        self.failed_options.is_none_or(|(failed, retry_at)| {
            failed != request || std::time::Instant::now() >= retry_at
        })
    }

    fn recomposes(&self) -> bool {
        self.on && self.applied_ui_recomp && !self.minimal_options
    }

    fn reject_options(&mut self, request: SlOptionsRequest) {
        self.failed_options = Some((request, std::time::Instant::now() + std::time::Duration::from_secs(1)));
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TagDropDecision {
    /// Clear stale depth/mvec tags on this frame with null `slSetTagForFrame`.
    clear_null_tags: bool,
    /// Target `on` state passed to `switch()`.
    target_on: bool,
    /// True when transient tag-drop grace kept `DLSSG_ON` without toggling off.
    held_by_grace: bool,
    /// Next consecutive untagged streak value.
    next_streak: u32,
    /// Whether the next valid tagged frame must send `constants.reset = TRUE`.
    arm_reset: bool,
}

/// Pure state transition for `before_present`:
/// - `wanted == 0` or missing Reflex frame/token ALWAYS switches FG off immediately.
/// - `!tagged && currently_on` ALWAYS clears invalid tags (`clear_null_tags = true`, 0 stale tag leak).
/// - When `untagged_streak + 1 <= grace_frames`, holds `DLSSG_ON` across the transient
///   1..=grace frame drop (caller also cleared `previous_sizes` so the next valid frame sends
///   `constants.reset = TRUE`). Once `next_streak > grace_frames`, switches `DLSSG_OFF`.
#[inline]
fn optional_tag_extent(present: bool, extent: abi::Extent) -> abi::Extent {
    if present { extent } else { abi::Extent::sized([0, 0]) }
}

const UNFENCED_LEASES: usize = 4;

struct Lease<F> {
    read_at: Option<(F, u64)>,
    inputs: Box<dyn std::any::Any + Send>,
}

struct Leases<F>(VecDeque<Lease<F>>);

impl<F> Leases<F> {
    fn hold(&mut self, inputs: Box<dyn std::any::Any + Send>) {
        self.0.push_back(Lease { read_at: None, inputs });
    }

    fn presented(&mut self, read_at: Option<(F, u64)>) {
        if let Some(last) = self.0.back_mut().filter(|lease| lease.read_at.is_none()) {
            last.read_at = read_at;
        }
    }

    fn unread(&mut self) -> Vec<Box<dyn std::any::Any + Send>> {
        let (unread, read): (VecDeque<_>, VecDeque<_>) =
            std::mem::take(&mut self.0).into_iter().partition(|lease| lease.read_at.is_none());
        self.0 = read;
        unread.into_iter().map(|lease| lease.inputs).collect()
    }

    fn finished(&mut self, completed: impl Fn(&F) -> u64) -> Vec<Box<dyn std::any::Any + Send>> {
        let mut finished = Vec::new();
        while let Some(first) = self.0.front() {
            let done = match &first.read_at {
                Some((fence, value)) => completed(fence) >= *value,
                None => self.0.len() > UNFENCED_LEASES,
            };
            if !done {
                break;
            }
            finished.extend(self.0.pop_front().map(|lease| lease.inputs));
        }
        finished
    }
}

static LEASES: Mutex<Leases<ID3D12Fence>> = Mutex::new(Leases(VecDeque::new()));

fn with_leases<R>(run: impl FnOnce(&mut Leases<ID3D12Fence>) -> R) -> R {
    run(&mut LEASES.lock().unwrap_or_else(|e| e.into_inner()))
}

fn release_finished_inputs() {
    drop(with_leases(|leases| leases.finished(|fence| unsafe { fence.GetCompletedValue() })));
}

fn inputs_read_at(state: &abi::DlssgState) -> Option<(ID3D12Fence, u64)> {
    let fence = unsafe { ID3D12Fence::from_raw_borrowed(&state.inputs_processing_completion_fence) }?;
    Some((fence.clone(), state.last_present_inputs_processing_completion_fence_value))
}

fn free_when_unasked(state: &mut State, asked: u32, free: impl FnOnce() -> i32) {
    state.resources_kept |= state.on;
    if asked != 0 || state.on || !std::mem::take(&mut state.resources_kept) {
        return;
    }
    let code = free();
    if code == abi::RESULT_OK {
        tracing::info!("Streamline: DLSS Frame Generation is off; its memory is given back");
    } else {
        tracing::warn!("Streamline: slFreeResources: {} ({code})", abi::result_name(code));
    }
}

fn free_frame_generation() -> i32 {
    let Some(sl) = SL.get() else { return abi::RESULT_OK };
    let viewport = abi::ViewportHandle::new(VIEWPORT_FG);
    serialized(|| unsafe { (sl.free_resources)(abi::FEATURE_DLSS_G, &viewport) })
}

#[inline]
fn clear_null_tags(letterboxed: bool, interface_alpha: bool) -> ([abi::ResourceTag; 6], u32) {
    let zero = abi::Extent::sized([0, 0]);
    let tags = [
        abi::BUFFER_DEPTH,
        abi::BUFFER_MOTION_VECTORS,
        abi::BUFFER_HUDLESS_COLOR,
        abi::BUFFER_UI_COLOR_AND_ALPHA,
        abi::BUFFER_UI_ALPHA,
        abi::BUFFER_BACKBUFFER,
    ]
    .map(|kind| abi::ResourceTag::new(std::ptr::null_mut(), kind, abi::VALID_UNTIL_PRESENT, zero));
    asked_tags(tags, letterboxed, interface_alpha)
}

fn asked_tags(mut tags: [abi::ResourceTag; 6], letterboxed: bool, interface_alpha: bool) -> ([abi::ResourceTag; 6], u32) {
    if !interface_alpha {
        tags.swap(4, 5);
    }
    (tags, 4 + u32::from(interface_alpha) + u32::from(letterboxed))
}

fn interface_inputs<U>(
    has_hudless: bool,
    ui: Option<U>,
    coverage: Option<Arc<ID3D12Resource>>,
) -> (Option<U>, Option<Arc<ID3D12Resource>>, bool) {
    let ui = ui.filter(|_| has_hudless);
    let coverage = coverage.filter(|_| has_hudless);
    let recomposed = ui.is_some() || coverage.is_some();
    (ui, coverage, recomposed)
}

const fn takes_inputs(generated_asked: u32, frame: u64) -> bool {
    generated_asked != 0 && frame != 0
}

const fn decide_before_present(
    currently_on: bool,
    wanted: u32,
    has_frame_and_token: bool,
    tagged: bool,
    untagged_streak: u32,
    grace_frames: u32,
) -> TagDropDecision {
    if wanted == 0 || !has_frame_and_token {
        return TagDropDecision {
            clear_null_tags: false,
            target_on: false,
            held_by_grace: false,
            next_streak: 0,
            arm_reset: true,
        };
    }
    if tagged {
        return TagDropDecision {
            clear_null_tags: false,
            target_on: true,
            held_by_grace: false,
            next_streak: 0,
            arm_reset: false,
        };
    }
    let next_streak = untagged_streak.saturating_add(1);
    let clear_null_tags = currently_on;
    let held_by_grace = currently_on && next_streak <= grace_frames;
    TagDropDecision {
        clear_null_tags,
        target_on: held_by_grace,
        held_by_grace,
        next_streak,
        arm_reset: true,
    }
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
static FG_PER: AtomicU32 = AtomicU32::new(1);
static FG_STATUS: AtomicU32 = AtomicU32::new(0);
static LAST_FLIGHT_FG_STATE: AtomicU32 = AtomicU32::new(0);
static TAGGED: AtomicU64 = AtomicU64::new(0);
static UNTAGGED: AtomicU64 = AtomicU64::new(0);
static SHOWN: AtomicU64 = AtomicU64::new(0);
static PRESENTS: AtomicU64 = AtomicU64::new(0);
static SWITCHES_ON: AtomicU64 = AtomicU64::new(0);
static SWITCHES_OFF: AtomicU64 = AtomicU64::new(0);
static TAG_DROPS: AtomicU64 = AtomicU64::new(0);
static GRACE_HELD: AtomicU64 = AtomicU64::new(0);
static SET_OPTIONS_MAX_US: AtomicU64 = AtomicU64::new(0);
static UI_RECOMPOSED: AtomicBool = AtomicBool::new(false);
static UI_TAGGED: AtomicU64 = AtomicU64::new(0);
static UI_MISSING: AtomicU64 = AtomicU64::new(0);

/// Packed FG state for the flight recorder (`0` when Streamline is not active).
pub(crate) fn flight_fg_state() -> u32 {
    if !live() {
        return 0;
    }
    LAST_FLIGHT_FG_STATE.load(Relaxed)
}

/// Streamline transition & timing telemetry for `driving_line`:
/// `[switches_on, switches_off, tag_drops, grace_held, set_options_max_us]`.
pub(crate) fn driving_counts() -> [u64; 5] {
    [
        SWITCHES_ON.load(Relaxed),
        SWITCHES_OFF.load(Relaxed),
        TAG_DROPS.load(Relaxed),
        GRACE_HELD.load(Relaxed),
        SET_OPTIONS_MAX_US.load(Relaxed),
    ]
}

/// Before the present of frame `frame` (its Reflex number) of a picture of
/// `size` (the back buffer's): the frame's constants and tags, and frame
/// generation switched as the layer's setting asks. Call only on a swap
/// chain that is Streamline's ([`live`]).
fn picture_in(bars: Option<D3D12_VIEWPORT>, size: [u32; 2]) -> abi::Extent {
    bars.map_or(abi::Extent::sized(size), |v| picture_extent(&v))
}

fn picture_extent(v: &D3D12_VIEWPORT) -> abi::Extent {
    let edge = |x: f32| (x - 0.5).ceil().max(0.0) as u32;
    let (left, top) = (edge(v.TopLeftX), edge(v.TopLeftY));
    abi::Extent {
        top,
        left,
        width: edge(v.TopLeftX + v.Width).saturating_sub(left),
        height: edge(v.TopLeftY + v.Height).saturating_sub(top),
    }
}

const NOT_GENERATING_GRACE: u32 = 60;
static FG_SINGLE_PRESENTS: AtomicU32 = AtomicU32::new(0);

fn fg_on_status(requested: u32, effective: u32, single_presents: u32) -> &'static str {
    if requested > 1 && effective == 1 && single_presents > NOT_GENERATING_GRACE {
        "not_generating"
    } else {
        "ok"
    }
}

static FG_WIN_REAL: AtomicU64 = AtomicU64::new(0);
static FG_WIN_PRESENTED: AtomicU64 = AtomicU64::new(0);
static FG_STATE_TICK: Mutex<Option<std::time::Instant>> = Mutex::new(None);

fn maybe_emit_fg_state(asked: u32, is_on: bool, untagged_streak: u32, no_reflex_frame: bool) {
    if !is_on || asked == 0 {
        FG_SINGLE_PRESENTS.store(0, Relaxed);
    }
    if asked == 0 && !is_on {
        return;
    }
    let now = std::time::Instant::now();
    let due = {
        let mut guard = FG_STATE_TICK.lock().unwrap_or_else(|e| e.into_inner());
        match *guard {
            None => {
                *guard = Some(now);
                false
            }
            Some(last) if now.saturating_duration_since(last) >= std::time::Duration::from_secs(1) => {
                *guard = Some(now);
                true
            }
            Some(_) => false,
        }
    };
    if !due {
        return;
    }
    let real = FG_WIN_REAL.swap(0, Relaxed);
    let presented = FG_WIN_PRESENTED.swap(0, Relaxed);
    if real == 0 {
        return;
    }
    let req_mult = asked + 1;
    let eff_mult = if is_on { FG_PER.load(Relaxed).max(1) } else { 1 };
    if is_on && req_mult > 1 && eff_mult != req_mult
        && (eff_mult > 1 || FG_SINGLE_PRESENTS.load(Relaxed) > NOT_GENERATING_GRACE)
        && crate::mfg::external_loaded()
        && crate::mfg::arch() == crate::mfg::Arch::Blackwell
    {
        once!(warn, req_mult, eff_mult, provider = crate::mfg::external_name(), "DLSS Frame Generation: an external provider is overriding LMB's requested multiplier");
    }
    let raw_status = FG_STATUS.load(Relaxed);
    let status_owned;
    let status_str = if raw_status != 0 {
        status_owned = abi::dlssg_status_text(raw_status);
        status_owned.as_str()
    } else if is_on {
        fg_on_status(req_mult, eff_mult, FG_SINGLE_PRESENTS.load(Relaxed))
    } else if no_reflex_frame {
        "no_reflex_frame"
    } else if menu_fg_pause_active() && asked > 0 {
        "paused_menu"
    } else if untagged_streak > 0 {
        "paused_no_inputs"
    } else {
        "off"
    };
    let vram_bytes = LAST_VRAM_BYTES
        .load(Relaxed)
        .saturating_add(crate::dlssfg::input_copies_vram_bytes())
        .saturating_add(crate::hudless::estimated_vram_bytes());
    let snap = abi::FgStateSnapshot {
        backend: "streamline",
        req_mult,
        eff_mult,
        presented_per_real: (presented.max(real) as f64) / (real as f64),
        status: status_str,
        vram_est_mib: vram_bytes / (1024 * 1024),
        tag_drops: TAG_DROPS.load(Relaxed),
        watchdog_rearms: WATCHDOG_REARMS.load(Relaxed),
        ui_recomp: is_on && UI_RECOMPOSED.load(Relaxed),
        ui_tagged: UI_TAGGED.load(Relaxed),
        ui_missing: UI_MISSING.load(Relaxed),
    };
    tracing::info!("{}", abi::format_fg_state_line(&snap));
}

/// State carried from [`tag_on_list`] (while the pre-present command list is
/// open and recording) to [`before_present`] (right after that command list is
/// submitted on the native `DIRECT` queue and right before `Present`).
pub(crate) struct PreparedPresent {
    asked: u32,
    asked_now: u32,
    wanted: u32,
    has_frame_and_token: bool,
    no_reflex_frame: bool,
    tagged: bool,
    sizes: Option<FrameSizes>,
    history: Option<crate::dlssfg::StreamlineHistory>,
    decision: TagDropDecision,
}

/// Phase 1 of Streamline pre-present: sets per-frame constants and tags depth,
/// motion vectors, optional HUD-less color, and optional UI color+alpha on the
/// open, recording pre-present command list `copy`.
#[inline(never)]
pub(crate) fn tag_on_list(
    frame: u64,
    size: [u32; 2],
    shown: &ID3D12Resource,
    swap_chain: &IDXGISwapChain3,
    copy: &crate::host::HostList,
    coverage: Option<Arc<ID3D12Resource>>,
) -> Option<PreparedPresent> {
    if !live() {
        return None;
    }
    let sl = SL.get()?;
    let _functions = FUNCTIONS.get()?;
    PRESENTS.fetch_add(1, Relaxed);
    release_finished_inputs();
    let asked = crate::dlssfg::asked_of_dlss();
    let mut state_guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if asked == 0 && state_guard.is_none() {
        drop(state_guard);
        crate::dlssfg::clean_idle_inputs();
        return None;
    }
    FG_WIN_REAL.fetch_add(1, Relaxed);
    let state = state_guard.get_or_insert_with(State::default);
    absorb_focus_reset(state);
    let menu_paused = menu_fg_pause_active();
    let asked_now = if menu_paused { 0 } else { state.cap.limit(swap_chain, asked) };
    let wanted = if menu_paused { 0 } else { gate(state, asked_now) };
    // SAFETY: `shown` is the live backbuffer/shown texture for this present.
    let shown_format = unsafe { shown.GetDesc().Format.0 };
    let hudless_with_fmt = crate::hudless::presented(shown).and_then(|color| {
        // SAFETY: the captured texture remains live through this tag.
        let desc = unsafe { color.GetDesc() };
        ([desc.Width as u32, desc.Height] == size).then_some((color, desc.Format.0))
    });
    let hudless_fmt = hudless_with_fmt.as_ref().map(|(_, fmt)| *fmt);
    let hudless = hudless_with_fmt.map(|(color, _)| color);
    let (ui_capture, coverage, recomposed) =
        interface_inputs(hudless.is_some(), crate::hudless::presented_ui(shown, size), coverage);
    let ui_fmt = ui_capture.as_ref().map(|(_, _, fmt)| *fmt);
    let mut inputs = crate::dlssfg::for_streamline(takes_inputs(asked_now, frame));
    let formats = normalize_dlssg_formats(
        shown_format,
        inputs.as_ref().map(|f| f.vectors_format),
        inputs.as_ref().map(|f| f.depth_format),
        hudless_fmt,
        ui_fmt,
    );
    state.pending_formats = Some(formats);
    state.pending_mvec_depth = inputs.as_ref().map_or(size, |f| f.render);
    state.pending_ui_recomp = recomposed;
    let previous_sizes = state.previous_sizes.take();
    if frame == 0 {
        if asked_now != 0 {
            once!(warn, "Streamline: a present without a Reflex frame number (Reflex refused?): frame generation needs Reflex");
        }
        state.untagged_streak = 0;
        state.force_reset = true;
        return Some(PreparedPresent {
            asked,
            asked_now,
            wanted,
            has_frame_and_token: false,
            no_reflex_frame: true,
            tagged: false,
            sizes: None,
            history: None,
            decision: decide_before_present(state.on, wanted, false, false, 0, tag_drop_grace()),
        });
    }
    let Some(token) = frame_token(sl, index(frame)) else {
        once!(warn, frame, "Streamline: no frame token");
        state.untagged_streak = 0;
        state.force_reset = true;
        return Some(PreparedPresent {
            asked,
            asked_now,
            wanted,
            has_frame_and_token: false,
            no_reflex_frame: false,
            tagged: false,
            sizes: None,
            history: None,
            decision: decide_before_present(state.on, wanted, false, false, 0, tag_drop_grace()),
        });
    };
    let viewport = abi::ViewportHandle::new(VIEWPORT_FG);
    let picture_extent = picture_in(crate::planes::aspect_viewport(size), size);
    let full_extent = abi::Extent::sized(size);
    let letterboxed = picture_extent != full_extent;
    let sizes = inputs.as_ref().map(|f| FrameSizes {
        render: f.render,
        vectors: f.vectors_size,
        output: size,
        picture: picture_extent,
        formats,
    });
    let reset_needed = state.force_reset || NEEDS_REARM.load(Acquire) || previous_sizes != sizes;
    let list = copy.list();
    let tagged = inputs.as_mut().zip(sizes).is_some_and(|(f, sizes)| {
        let constants = f.constants(reset_needed);
        // SAFETY: constants for this frame and viewport.
        let code = unsafe { (sl.set_constants)(&constants, token, &viewport) };
        if code != 0 {
            once!(warn, "Streamline: slSetConstants: {} ({code})", abi::result_name(code));
            return false;
        }
        let picture = sizes.picture;
        let mut depth = abi::Resource::from_d3d12_texture(&f.depth, INPUT_STATE);
        let mut vectors = abi::Resource::from_d3d12_texture(&f.vectors, INPUT_STATE);
        let mut hudless_resource = hudless.as_ref().map(|color| abi::Resource::from_d3d12_texture(color, HUDLESS_STATE));
        let mut ui_resource = ui_capture
            .as_ref()
            .map(|(ui_tex, ui_state, _)| abi::Resource::from_d3d12_texture(ui_tex, *ui_state));
        let hudless_extent = optional_tag_extent(hudless_resource.is_some(), picture);
        let ui_extent = optional_tag_extent(ui_resource.is_some(), picture);
        let mut coverage_resource =
            coverage.as_ref().map(|alpha| abi::Resource::from_d3d12_texture(alpha, COVERAGE_STATE));
        let coverage_extent = optional_tag_extent(coverage_resource.is_some(), picture);
        let tags = [
            abi::ResourceTag::new(&mut depth, abi::BUFFER_DEPTH, abi::VALID_UNTIL_PRESENT, abi::Extent::sized(f.render)),
            abi::ResourceTag::new(&mut vectors, abi::BUFFER_MOTION_VECTORS, abi::VALID_UNTIL_PRESENT, abi::Extent::sized(f.vectors_size)),
            abi::ResourceTag::new(
                hudless_resource.as_mut().map_or(std::ptr::null_mut(), std::ptr::from_mut),
                abi::BUFFER_HUDLESS_COLOR,
                abi::VALID_UNTIL_PRESENT,
                hudless_extent,
            ),
            abi::ResourceTag::new(
                ui_resource.as_mut().map_or(std::ptr::null_mut(), std::ptr::from_mut),
                abi::BUFFER_UI_COLOR_AND_ALPHA,
                abi::ONLY_VALID_NOW,
                ui_extent,
            ),
            abi::ResourceTag::new(
                coverage_resource.as_mut().map_or(std::ptr::null_mut(), std::ptr::from_mut),
                abi::BUFFER_UI_ALPHA,
                abi::VALID_UNTIL_PRESENT,
                coverage_extent,
            ),
            abi::ResourceTag::new(std::ptr::null_mut(), abi::BUFFER_BACKBUFFER, abi::VALID_UNTIL_PRESENT, picture),
        ];
        let (tags, tag_count) = asked_tags(tags, letterboxed, crate::hudless::ui_alpha_enabled());
        // SAFETY: `tags` reference stack resources alive for the call; `list` is
        // an open, recording `DIRECT` command list executed before `Present`.
        let code = unsafe { (sl.set_tag_for_frame)(token, &viewport, tags.as_ptr(), tag_count, list.as_raw()) };
        if code != 0 {
            once!(warn, "Streamline: slSetTagForFrame: {} ({code})", abi::result_name(code));
            return false;
        }
        once!(
            info,
            render = ?f.render,
            motion_vectors = ?f.vectors_size,
            back_buffer = ?size,
            camera = ?f.camera,
            near = constants.camera_near,
            far = constants.camera_far,
            fov = constants.camera_fov,
            depth_inverted = constants.depth_inverted,
            jitter = ?constants.jitter_offset,
            mvec_scale = ?constants.mvec_scale,
            picture = ?picture,
            "Streamline: the first frame with depth and motion vectors tagged (valid until present)"
        );
        true
    });
    let decision = decide_before_present(state.on, wanted, true, tagged, state.untagged_streak, tag_drop_grace());
    if decision.clear_null_tags {
        TAG_DROPS.fetch_add(1, Relaxed);
    }
    if !tagged && (state.on || state.tags_live) {
        // A menu, load or rejected input invalidates the previous tags (`0` stale tag leak).
        let (tags, tag_count) = clear_null_tags(letterboxed, crate::hudless::ui_alpha_enabled());
        // SAFETY: null tags on open pre-present command list.
        unsafe { (sl.set_tag_for_frame)(token, &viewport, tags.as_ptr(), tag_count, list.as_raw()) };
    }
    state.tags_live = tagged;
    if decision.held_by_grace {
        GRACE_HELD.fetch_add(1, Relaxed);
    }
    let history = inputs.as_ref().filter(|_| tagged).map(|frame| frame.history);
    // Even successful tags need enabled options and a submitted list before
    // their geometry can be the next frame's history.
    state.force_reset = true;
    state.untagged_streak = decision.next_streak;
    if tagged { &TAGGED } else { &UNTAGGED }.fetch_add(1, Relaxed);
    let ui_tex = ui_capture.map(|(tex, _, _)| tex);
    if tagged {
        if crate::hudless::ui_alpha_enabled() {
            if recomposed { &UI_TAGGED } else { &UI_MISSING }.fetch_add(1, Relaxed);
        }
        copy.hold(Box::new(ui_tex));
        with_leases(|leases| leases.hold(Box::new((inputs.map(|f| f.keep), hudless, coverage))));
    }
    Some(PreparedPresent {
        asked,
        asked_now,
        wanted,
        has_frame_and_token: true,
        no_reflex_frame: false,
        tagged,
        sizes,
        history,
        decision,
    })
}

/// Phase 2 of Streamline pre-present: runs after the pre-present command list
/// carrying tags has been executed on the native `DIRECT` queue,
/// immediately before `IDXGISwapChain::Present`.
#[inline(never)]
pub(crate) fn before_present(prep: PreparedPresent, size: [u32; 2]) -> Option<crate::dlssfg::StreamlineHistory> {
    if !live() {
        return None;
    }
    let functions = FUNCTIONS.get()?;
    let mut state_guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let state = state_guard.get_or_insert_with(State::default);
    let was_on = state.on;
    if !prep.has_frame_and_token {
        pend(state, prep.asked_now, false);
        switch(functions, state, false, prep.wanted, size);
        free_when_unasked(state, prep.asked, free_frame_generation);
        UI_RECOMPOSED.store(state.recomposes(), Relaxed);
        let is_on = state.on;
        if !is_on {
            FG_WIN_PRESENTED.fetch_add(1, Relaxed);
        }
        LAST_FLIGHT_FG_STATE.store(larp_core::flight::encode_fg_state(1, is_on, state.generated as u8, false, 0), Relaxed);
        drop(state_guard);
        if !is_on {
            if was_on && prep.asked == 0 {
                crate::dlssfg::invalidate_inputs(true);
            }
            if prep.asked == 0 {
                crate::dlssfg::clean_idle_inputs();
            }
            maybe_emit_fg_state(prep.asked, false, 0, prep.no_reflex_frame);
        }
        return None;
    }
    pend(state, prep.asked_now, prep.tagged || prep.decision.held_by_grace);
    switch(functions, state, prep.decision.target_on, prep.wanted, size);
    free_when_unasked(state, prep.asked, free_frame_generation);
    UI_RECOMPOSED.store(state.recomposes(), Relaxed);
    let history = prep.history.filter(|_| state.on && prep.decision.target_on && state.failed_options.is_none());
    if history.is_some() {
        state.previous_sizes = prep.sizes;
        state.force_reset = false;
    }
    let is_on = state.on;
    let streak = state.untagged_streak;
    if !is_on {
        FG_WIN_PRESENTED.fetch_add(1, Relaxed);
    }
    LAST_FLIGHT_FG_STATE.store(
        larp_core::flight::encode_fg_state(
            1,
            is_on,
            state.generated as u8,
            prep.tagged,
            streak.min(255) as u8,
        ),
        Relaxed,
    );
    drop(state_guard);
    if !is_on {
        if was_on && prep.asked == 0 {
            crate::dlssfg::invalidate_inputs(true);
        }
        if prep.asked == 0 {
            crate::dlssfg::clean_idle_inputs();
        }
        maybe_emit_fg_state(prep.asked, false, streak, false);
    }
    history
}

/// Both `slDLSSGSetOptions` and `slDLSSGGetState` still succeed and populate
/// state when returning `eWarnOutOfVRAM` (39) on tight-VRAM cards (e.g. 8 GB
/// GPUs past ~7 GB used).
#[inline]
const fn dlssg_result_ok(code: i32) -> bool {
    code == abi::RESULT_OK || code == abi::RESULT_WARN_OUT_OF_VRAM
}

fn realizable(state: &State, asked: u32) -> u32 {
    if state.most == 0 { asked } else { asked.min(state.most) }
}

fn gate(state: &State, asked: u32) -> u32 {
    crate::pacing::gate_upshift(if state.on { state.generated } else { 0 }, realizable(state, asked))
}

fn pend(state: &State, asked: u32, valid: bool) {
    crate::pacing::note_requested(if valid { realizable(state, asked) } else { 0 });
}

fn switch(functions: &Functions, state: &mut State, on: bool, wanted: u32, size: [u32; 2]) {
    let target = state.cap.dynamic_target();
    switch_to(functions, state, on, wanted, size, target);
}

fn switch_to(functions: &Functions, state: &mut State, on: bool, wanted: u32, size: [u32; 2], target: Option<u32>) {
    switch_options(functions, state, on, wanted, size, target);
    crate::pacing::note_accepted(if state.on { state.generated } else { 0 }, state.on && state.dynamic_target.is_some());
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Attempt {
    on: bool,
    generated: u32,
    code: i32,
    set_options_us: u64,
    dynamic_rejected: Option<(u32, i32)>,
    steps: [Option<(u32, i32)>; 2],
    rearmed: bool,
}

impl Attempt {
    fn landed(&self) -> bool {
        dlssg_result_ok(self.code) || self.steps.iter().flatten().any(|&(_, code)| dlssg_result_ok(code))
    }

    fn last_code(&self) -> i32 {
        self.steps.iter().flatten().last().map_or(self.code, |&(_, code)| code)
    }
}

fn switch_options(functions: &Functions, state: &mut State, on: bool, wanted: u32, size: [u32; 2], asked_target: Option<u32>) {
    let (was_on, prior) = (state.on, if state.on { state.generated } else { 0 });
    let Some(attempt) = set_switch(functions, state, on, wanted, size, asked_target) else { return };
    report_switch(state, was_on, prior, &attempt);
}

fn report_switch(state: &mut State, was_on: bool, prior: u32, a: &Attempt) {
    if !crate::pacing::active() {
        say_switch(a);
        return;
    }
    use crate::pacing::transitions::{Cause, RING, Record};
    let narrow = |n: u32| u8::try_from(n).unwrap_or(u8::MAX);
    let frame = crate::reflex::presenting();
    let presents = PRESENTS.load(Relaxed);
    let streak = narrow(state.untagged_streak);
    let record = |cause: Cause, ok: bool, code: i32| Record {
        cause,
        ok,
        prior: narrow(prior),
        attempted: narrow(a.generated),
        accepted: narrow(if state.on { state.generated } else { 0 }),
        prior_streak: streak,
        new_streak: streak,
        grace: narrow(tag_drop_grace()),
        frame,
        code,
        status: 0,
    };
    let cause = if a.rearmed {
        Cause::Reset
    } else {
        match (a.on, was_on) {
            (true, true) => Cause::Multiplier,
            (true, false) => Cause::Enabled,
            (false, _) if state.untagged_streak != 0 => Cause::TagGap,
            (false, _) => Cause::Toggle,
        }
    };
    let mut records = [None, None];
    if let Some((_, code)) = a.dynamic_rejected {
        records[0] = Some(record(Cause::ApiRejected, false, code));
    }
    records[1] = Some(record(cause, a.landed(), a.last_code()));
    let mut recent = state.recent;
    for r in records.iter().flatten() {
        RING.push(r, &mut recent, presents);
    }
    state.recent = recent;
}

fn say_switch(a: &Attempt) {
    if a.rearmed {
        tracing::info!("Streamline: re-armed DLSS Frame Generation after focus return or dropout");
    }
    if let Some((fps, code)) = a.dynamic_rejected {
        tracing::warn!(fps, code, "Streamline: dynamic frame generation rejected; using a fixed multiplier");
    }
    tracing::info!(
        on = a.on,
        times = if a.on { a.generated + 1 } else { 1 },
        set_options_us = a.set_options_us,
        code = a.code,
        result = abi::result_name(a.code),
        "Streamline: DLSS Frame Generation switched"
    );
    for &(fallback, code) in a.steps.iter().flatten() {
        tracing::warn!(
            requested_times = a.generated + 1,
            fallback_times = fallback + 1,
            code,
            result = abi::result_name(code),
            "Streamline: slDLSSGSetOptions stepped down generated frames"
        );
    }
}

fn set_switch(functions: &Functions, state: &mut State, on: bool, wanted: u32, size: [u32; 2], asked_target: Option<u32>) -> Option<Attempt> {
    let set_options = functions.dlssg_set_options?;
    let viewport = abi::ViewportHandle::new(VIEWPORT_FG);
    let on = on && wanted != 0;
    let formats = state.resolved_formats();
    let mvec_depth = if state.pending_mvec_depth == [0, 0] { size } else { state.pending_mvec_depth };
    let ui_recomp = state.pending_ui_recomp;
    if on && state.native_most == 0 {
        crate::mfg::try_unlock_loaded_providers();
        let mut options = abi::DlssgOptions::new(abi::DLSSG_ON);
        options.num_back_buffers = buffers();
        options.color_width = size[0];
        options.color_height = size[1];
        if !state.minimal_options {
            options.mvec_depth_width = mvec_depth[0];
            options.mvec_depth_height = mvec_depth[1];
            formats.apply(&mut options);
            options.enable_user_interface_recomposition = abi::boolean(ui_recomp);
        }
        let mut s = abi::DlssgState::default();
        // SAFETY: a structure to fill, options informing the estimate.
        let mut code = functions.dlssg_get_state.map_or(-1, |get| serialized(|| unsafe { get(&viewport, &mut s, &options) }));
        if !dlssg_result_ok(code) && !state.minimal_options {
            let mut minimal = abi::DlssgOptions::new(abi::DLSSG_ON);
            minimal.num_back_buffers = buffers();
            minimal.color_width = size[0];
            minimal.color_height = size[1];
            let mut s_min = abi::DlssgState::default();
            // SAFETY: minimal DlssgOptions retry for external unlockers / older Streamline plugins.
            let retry = functions.dlssg_get_state.map_or(-1, |get| serialized(|| unsafe { get(&viewport, &mut s_min, &minimal) }));
            if dlssg_result_ok(retry) {
                code = retry;
                s = s_min;
                state.minimal_options = true;
                tracing::info!("Streamline: slDLSSGGetState accepted minimal DlssgOptions (external unlocker / legacy plugin compatibility)");
            }
        }
        crate::mfg::try_unlock_loaded_providers();
        let ok = dlssg_result_ok(code);
        let native_most = if ok { s.num_frames_to_generate_max.clamp(1, 5) } else { 1 };
        if ok {
            VSYNC_SUPPORTED.store(s.is_vsync_support_available == abi::TRUE, Relaxed);
            state.dynamic_supported = s.is_dynamic_mfg_supported == abi::TRUE;
            LAST_VRAM_BYTES.store(s.estimated_vram_usage_in_bytes, Relaxed);
        }
        state.native_most = native_most;
        state.most = crate::mfg::effective_max_generated(native_most).clamp(1, 5);
        tracing::info!(most = state.most, native_most, vsync_supported = s.is_vsync_support_available == abi::TRUE, code, "Streamline: DLSS Frame Generation: most frames generated to each on this card");
    } else if on && state.native_most != 0 && !state.stepped_down {
        let refreshed = crate::mfg::effective_max_generated(state.native_most).clamp(1, 5);
        if refreshed != state.most {
            state.most = refreshed;
        }
    }
    let generated = if on { wanted.min(state.most.max(1)) } else { 0 };
    let target = if on && state.dynamic_supported { asked_target } else { None };
    let rearm = on && NEEDS_REARM.load(Acquire);
    let format_changed = on && (formats != state.applied_formats || ui_recomp != state.applied_ui_recomp);
    if !rearm
        && !format_changed
        && on == state.on
        && generated == state.generated
        && target == state.dynamic_target
    {
        return None;
    }
    let request: SlOptionsRequest = (size, generated, target, formats, ui_recomp);
    if !state.retry_options(request) {
        return None;
    }
    if on {
        let was_unlocked = crate::mfg::gate_patched();
        crate::mfg::try_unlock_loaded_providers();
        if !was_unlocked && crate::mfg::gate_patched() && state.native_most != 0 {
            let refreshed = crate::mfg::effective_max_generated(state.native_most).clamp(1, 5);
            raise_most(state, refreshed);
        }
    }
    let generated = if on { wanted.min(state.most.max(1)) } else { 0 };
    let try_set_mode = |enable: bool, gen_count: u32, target: Option<u32>, minimal: bool| -> i32 {
        let mode = match (enable, target) {
            (false, _) => abi::DLSSG_OFF,
            (true, None) => abi::DLSSG_ON,
            (true, Some(_)) => abi::DLSSG_DYNAMIC,
        };
        let mut options = abi::DlssgOptions::new(mode);
        options.dynamic_target_frame_rate = target.unwrap_or_default() as f32;
        options.num_frames_to_generate = gen_count.max(1);
        options.flags = abi::DLSSG_RETAIN_RESOURCES_WHEN_OFF;
        options.num_back_buffers = buffers();
        options.color_width = size[0];
        options.color_height = size[1];
        if !minimal {
            options.mvec_depth_width = mvec_depth[0];
            options.mvec_depth_height = mvec_depth[1];
            formats.apply(&mut options);
            options.enable_user_interface_recomposition = abi::boolean(enable && ui_recomp);
        }
        options.on_error_callback = Some(present_error);
        // SAFETY: filled options for viewport 0, on the presenting thread.
        serialized(|| unsafe { set_options(&viewport, &options) })
    };
    let mut minimal = state.minimal_options;
    let try_set = |enable: bool, gen_count: u32, target: Option<u32>, minimal: &mut bool| -> i32 {
        let code = try_set_mode(enable, gen_count, target, *minimal);
        // Only retry with minimal (v0.6.3/Vodka zeroed-format) options on gen_count == 1 so a
        // normal higher-multiplier step-down (e.g. 4x -> 2x) never double-calls slDLSSGSetOptions.
        if !dlssg_result_ok(code) && enable && gen_count == 1 && !*minimal {
            let retry = try_set_mode(enable, gen_count, target, true);
            if dlssg_result_ok(retry) {
                *minimal = true;
                tracing::info!("Streamline: slDLSSGSetOptions accepted minimal DlssgOptions (external unlocker / legacy plugin compatibility)");
                return retry;
            }
        }
        code
    };
    let was_on = state.on;
    let began = std::time::Instant::now();
    if rearm && state.on {
        return Some(rearm_off_step(state, try_set_mode(false, 0, None, minimal), began));
    }
    let mut attempt = Attempt { on, generated, ..Attempt::default() };
    let unlocked_before = crate::mfg::gate_patched();
    let mut code = try_set(on, generated, target, &mut minimal);
    if on && generated > 1 && !dlssg_result_ok(code) && crate::mfg::enabled() && !crate::mfg::external_loaded() {
        // First `slDLSSGSetOptions` can lazily load `nvngx_dlssg` / OTA `.bin` on Ada;
        // patch newly loaded providers immediately and retry before stepping down to 2x.
        crate::mfg::try_unlock_loaded_providers();
        if !unlocked_before && crate::mfg::gate_patched() {
            let refreshed = crate::mfg::effective_max_generated(state.native_most.max(1)).clamp(1, 5);
            raise_most(state, refreshed);
            code = try_set(on, generated.min(state.most.max(1)), target, &mut minimal);
        }
    }
    if let Some(fps) = target && !dlssg_result_ok(code) {
        attempt.dynamic_rejected = Some((fps, code));
        state.dynamic_supported = false;
        code = try_set(on, generated, None, &mut minimal);
    }
    state.minimal_options = minimal;
    let target = if state.dynamic_supported { target } else { None };
    attempt.set_options_us = began.elapsed().as_micros() as u64;
    attempt.code = code;
    SET_OPTIONS_MAX_US.fetch_max(attempt.set_options_us, Relaxed);
    if dlssg_result_ok(code) {
        state.failed_options = None;
        state.off_refusals = 0;
        if on {
            state.applied_formats = formats;
            state.applied_ui_recomp = ui_recomp;
        }
        if rearm {
            NEEDS_REARM.store(false, Release);
            state.stall_frames = 0;
            state.last_rearm_at = Some(std::time::Instant::now());
            WATCHDOG_REARMS.fetch_add(1, Relaxed);
            attempt.rearmed = true;
        }
        if on && !state.on {
            SWITCHES_ON.fetch_add(1, Relaxed);
        } else if !on && was_on {
            SWITCHES_OFF.fetch_add(1, Relaxed);
        }
        if on && !was_on {
            crate::mfg::try_unlock_loaded_providers();
        }
        state.on = on;
        FG_ON.store(on, Relaxed);
        state.generated = generated;
        state.dynamic_target = target;
        if on && !crate::mfg::gate_patched() {
            crate::mfg::try_unlock_loaded_providers();
            let unlocked = crate::mfg::effective_max_generated(state.native_most.max(1)).clamp(1, 5);
            raise_most(state, unlocked);
        }
        if !on {
            FG_PER.store(1, Relaxed);
            FG_SINGLE_PRESENTS.store(0, Relaxed);
            state.stall_frames = 0;
        }
        return Some(attempt);
    }
    if on && generated > 1 {
        let native = state.native_most.clamp(1, 5);
        let first = (generated > native).then_some(native);
        let fallbacks = [first, (first.unwrap_or(generated) > 1).then_some(1)];
        for (slot, fallback) in fallbacks.into_iter().enumerate() {
            let Some(fallback) = fallback else { continue };
            let was_minimal = minimal;
            let code = try_set(true, fallback, target, &mut minimal);
            let switched_to_minimal = minimal && !was_minimal;
            state.minimal_options = minimal;
            attempt.steps[slot] = Some((fallback, code));
            if dlssg_result_ok(code) {
                state.failed_options = None;
                state.off_refusals = 0;
                state.applied_formats = formats;
                state.applied_ui_recomp = ui_recomp;
                if rearm {
                    NEEDS_REARM.store(false, Release);
                    state.stall_frames = 0;
                    state.last_rearm_at = Some(std::time::Instant::now());
                    WATCHDOG_REARMS.fetch_add(1, Relaxed);
                    attempt.rearmed = true;
                }
                if !state.on {
                    SWITCHES_ON.fetch_add(1, Relaxed);
                }
                state.on = true;
                FG_ON.store(true, Relaxed);
                state.generated = fallback;
                state.dynamic_target = target;
                let was_unlocked = crate::mfg::gate_patched();
                if crate::mfg::enabled() && !crate::mfg::external_loaded() {
                    crate::mfg::try_unlock_loaded_providers();
                }
                if should_lock_step_down(was_unlocked, crate::mfg::gate_patched(), switched_to_minimal) {
                    state.most = state.most.min(fallback);
                    state.stepped_down = true;
                } else {
                    let refreshed = crate::mfg::effective_max_generated(state.native_most.max(1)).clamp(1, 5);
                    state.most = refreshed;
                    state.stepped_down = false;
                    tracing::info!(most = state.most, "Streamline: Ada MFG provider loaded and unlocked on fallback; next frame will upgrade");
                }
                return Some(attempt);
            }
        }
    }
    if rearm {
        NEEDS_REARM.store(false, Release);
    }
    if on || rearm {
        state.reject_options(request);
    } else {
        state.off_refusals = state.off_refusals.saturating_add(1);
        if state.off_refusals >= 3 {
            state.reject_options(request);
        }
    }
    Some(attempt)
}

fn should_lock_step_down(was_unlocked: bool, now_unlocked: bool, switched_to_minimal: bool) -> bool {
    !(now_unlocked && !was_unlocked) && !switched_to_minimal
}

fn rearm_off_step(state: &mut State, off_code: i32, began: std::time::Instant) -> Attempt {
    let attempt = Attempt {
        code: off_code,
        set_options_us: began.elapsed().as_micros() as u64,
        ..Attempt::default()
    };
    SET_OPTIONS_MAX_US.fetch_max(attempt.set_options_us, Relaxed);
    if !dlssg_result_ok(off_code) {
        NEEDS_REARM.store(false, Release);
        return attempt;
    }
    state.failed_options = None;
    state.off_refusals = 0;
    state.on = false;
    FG_ON.store(false, Relaxed);
    state.generated = 0;
    state.stall_frames = 0;
    FG_PER.store(1, Relaxed);
    FG_SINGLE_PRESENTS.store(0, Relaxed);
    SWITCHES_OFF.fetch_add(1, Relaxed);
    attempt
}

unsafe extern "C" fn present_error(error: *const i32) {
    // SAFETY: the error for the call.
    let code = unsafe { error.as_ref() }.copied().unwrap_or(0);
    once!(warn, hresult = format_args!("{:#x}", code as u32), "Streamline: DLSS Frame Generation: a present failed");
}

/// After the present: what DLSS-G says it showed.
pub(crate) fn after_present() {
    if !live() {
        return;
    }
    release_finished_inputs();
    let Some(get_state) = FUNCTIONS.get().and_then(|f| f.dlssg_get_state) else { return };
    let on = STATE.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|s| s.on);
    if !on {
        drop(with_leases(Leases::unread));
        return;
    }
    let mut state = abi::DlssgState::default();
    let viewport = abi::ViewportHandle::new(VIEWPORT_FG);
    // SAFETY: a structure to fill, no options.
    let code = serialized(|| unsafe { get_state(&viewport, &mut state, std::ptr::null()) });
    if !dlssg_result_ok(code) {
        return;
    }
    let read_at = inputs_read_at(&state);
    with_leases(|leases| leases.presented(read_at));
    if code == abi::RESULT_WARN_OUT_OF_VRAM {
        once!(
            info,
            status = format_args!("{:#x}", state.status),
            presented = state.num_frames_actually_presented,
            "Streamline: slDLSSGGetState returned eWarnOutOfVRAM (39); keeping DLSS-G active with reported state"
        );
    }
    if state.num_frames_actually_presented > 1 {
        once!(
            info,
            buffers = buffers(),
            sync_interval = crate::host::present_sync_and_flags(true).0,
            present_flags = crate::host::present_sync_and_flags(true).1.0,
            presented = state.num_frames_actually_presented,
            status = state.status,
            "Streamline: DLSS-G reported multiple presents since the last query"
        );
    }
    let presented_now = state.num_frames_actually_presented.max(1);
    FG_PER.store(presented_now, Relaxed);
    if presented_now == 1 {
        let _ = FG_SINGLE_PRESENTS.fetch_update(Relaxed, Relaxed, |count| {
            (count <= NOT_GENERATING_GRACE).then_some(count + 1)
        });
    } else {
        FG_SINGLE_PRESENTS.store(0, Relaxed);
    }
    SHOWN.fetch_add(u64::from(state.num_frames_actually_presented), Relaxed);
    FG_WIN_PRESENTED.fetch_add(u64::from(presented_now), Relaxed);
    LAST_VRAM_BYTES.store(state.estimated_vram_usage_in_bytes, Relaxed);
    note_status(state.status);
    let focused = crate::frame::window_focused();
    let now = std::time::Instant::now();
    let triggered = {
        let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(s) = guard.as_mut() {
            absorb_focus_reset(s);
            if step_stall_watchdog(
                s.on,
                focused,
                state.num_frames_actually_presented,
                state.status,
                &mut s.stall_frames,
                &mut s.futile_rearms,
                s.last_rearm_at,
                now,
            ) {
                s.force_reset = true;
                s.last_rearm_at = Some(now);
                NEEDS_REARM.store(true, Release);
                true
            } else {
                false
            }
        } else {
            false
        }
    };
    if triggered {
        crate::pacing::unpaced!(
            warn,
            shown_each = state.num_frames_actually_presented,
            status = format_args!("{:#x}", state.status),
            "Streamline: DLSS-G stalled at <=1 presented frame while focused; arming re-enable"
        );
    }
    maybe_emit_fg_state(crate::dlssfg::asked_count(), true, 0, false);
}

fn note_status(status: u32) {
    let before = FG_STATUS.swap(status, Relaxed);
    if status != before {
        crate::pacing::unpaced!(
            warn,
            status = format_args!("{:#x}", status),
            "Streamline: DLSS Frame Generation status changed (0 ok, 1 output too small, 2 Reflex not seen, 4 HDR format, 8 constants invalid, 16 back buffer index not asked)"
        );
    }
}

fn raise_most(state: &mut State, unlocked: u32) {
    if unlocked > state.most {
        state.most = unlocked;
        crate::pacing::unpaced!(info, most = state.most, "Streamline: DLSS Frame Generation: Ada MFG gate unlocked after provider load");
    }
}

/// Before the swap chain's buffers are made again: frame generation off
/// (asked on again at the next present).
pub(crate) fn resizing() {
    if !live() {
        return;
    }
    let Some(set_options) = FUNCTIONS.get().and_then(|f| f.dlssg_set_options) else { return };
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(s) = state.as_mut().filter(|s| s.on) {
        resize_off(s, || {
            let options = abi::DlssgOptions::new(abi::DLSSG_OFF);
            let viewport = abi::ViewportHandle::new(VIEWPORT_FG);
            // SAFETY: filled options.
            serialized(|| unsafe { set_options(&viewport, &options) })
        });
    }
    drop(state);
    crate::dlssfg::invalidate_inputs(true);
}

fn resize_off(s: &mut State, set_off: impl FnOnce() -> i32) -> bool {
    s.previous_sizes = None;
    s.force_reset = true;
    let code = set_off();
    if !dlssg_result_ok(code) {
        crate::pacing::unpaced!(
            warn,
            code,
            result = abi::result_name(code),
            generated = s.generated,
            "Streamline: DLSS Frame Generation refused to switch off before the resize; its frames stay counted"
        );
        return false;
    }
    s.on = false;
    FG_ON.store(false, Relaxed);
    s.generated = 0;
    s.untagged_streak = 0;
    s.stall_frames = 0;
    s.failed_options = None;
    s.off_refusals = 0;
    NEEDS_REARM.store(false, Release);
    SWITCHES_OFF.fetch_add(1, Relaxed);
    FG_PER.store(1, Relaxed);
    FG_SINGLE_PRESENTS.store(0, Relaxed);
    LAST_FLIGHT_FG_STATE.store(larp_core::flight::encode_fg_state(1, false, 0, false, 0), Relaxed);
    crate::pacing::note_off();
    crate::reflex::provider_reset();
    true
}

static FG_ON: AtomicBool = AtomicBool::new(false);

pub(crate) fn is_on() -> bool {
    FG_ON.load(Relaxed)
}

/// Frames shown for each of the title's, as DLSS-G last said (1: none
/// generated).
pub fn shown_per_frame() -> u32 {
    if live() { FG_PER.load(Relaxed) } else { 1 }
}

/// For the layer's menu: what Streamline does, or why it does not.
pub(crate) fn status() -> Option<String> {
    if !backend_streamline() {
        return None;
    }
    if let Some(why) = WHY_NOT.get() {
        return (!PICKED_BY_DEFAULT.load(Relaxed)).then(|| format!("Streamline: {why}."));
    }
    if !live() {
        return Some("Streamline: not in (see the log).".to_owned());
    }
    let state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let mut said = match state.as_ref() {
        Some(s) if s.on => format!("DLSS-G through Streamline: {}x (shown {}x).", s.generated + 1, FG_PER.load(Relaxed)),
        _ => "DLSS-G through Streamline: off (on at the next frame with the upscaler's inputs).".to_owned(),
    };
    drop(state);
    if let Some(note) = crate::mfg::status_note() {
        said.push(' ');
        said.push_str(&note);
    }
    Some(said)
}

/// A line for the frame-rate report.
#[allow(dead_code)]
pub(crate) fn line(frames: f64) {
    if !live() {
        return;
    }
    let presents = PRESENTS.swap(0, Relaxed);
    if presents == 0 {
        return;
    }
    tracing::debug!(
        "  Streamline frame generation: {presents} presents ({:.2} per title frame), {} tagged, {} without inputs, {} frames shown by DLSS-G, status {:#x}",
        presents as f64 / frames.max(1.0),
        TAGGED.swap(0, Relaxed),
        UNTAGGED.swap(0, Relaxed),
        SHOWN.swap(0, Relaxed),
        FG_STATUS.load(Relaxed),
    );
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn fg_status_flags_sustained_single_presents_only_while_frames_are_requested() {
        assert_eq!(super::fg_on_status(4, 1, super::NOT_GENERATING_GRACE), "ok");
        assert_eq!(super::fg_on_status(4, 1, super::NOT_GENERATING_GRACE + 1), "not_generating");
        assert_eq!(super::fg_on_status(4, 4, 0), "ok");
        assert_eq!(super::fg_on_status(1, 1, super::NOT_GENERATING_GRACE + 1), "ok");
    }

    #[test]
    fn picture_change_at_the_same_backbuffer_size_requires_a_reset() {
        let output = [2560, 1440];
        let previous = FrameSizes {
            render: [1280, 720],
            vectors: [1280, 720],
            output,
            picture: abi::Extent::sized(output),
            formats: abi::DlssgFormats::default(),
        };
        let letterboxed = FrameSizes {
            picture: abi::Extent { top: 72, left: 0, width: 2560, height: 1296 },
            ..previous
        };
        assert_ne!(Some(previous), Some(letterboxed));
    }

    #[test]
    fn a_barred_picture_is_its_part_of_the_back_buffer() {
        let w = 2560.0 * (2560.0 / 1440.0) / (3440.0 / 1440.0);
        let pillarbox = D3D12_VIEWPORT { TopLeftX: (2560.0 - w) / 2.0, TopLeftY: 0.0, Width: w, Height: 1440.0, MinDepth: 0.0, MaxDepth: 1.0 };
        let e = picture_extent(&pillarbox);
        assert_eq!((e.top, e.height), (0, 1440));
        assert!(e.width == 1905 || e.width == 1906, "{e:?}");
        assert!(e.left.abs_diff(2560 - e.left - e.width) <= 1, "{e:?}");

        let letterbox = D3D12_VIEWPORT { TopLeftX: 0.0, TopLeftY: 72.0, Width: 2560.0, Height: 1296.0, MinDepth: 0.0, MaxDepth: 1.0 };
        assert_eq!(picture_extent(&letterbox), abi::Extent { top: 72, left: 0, width: 2560, height: 1296 });

        assert_eq!(picture_in(None, [2560, 1440]), abi::Extent::sized([2560, 1440]));
        assert_eq!(picture_in(Some(letterbox), [2560, 1440]), picture_extent(&letterbox));

        let whole = D3D12_VIEWPORT { TopLeftX: 0.0, TopLeftY: 0.0, Width: 2560.0, Height: 1440.0, MinDepth: 0.0, MaxDepth: 1.0 };
        assert_eq!(picture_extent(&whole), abi::Extent::sized([2560, 1440]));
    }

    #[test]
    fn plugin_search_paths_includes_distinct_dlss_folder_second() {
        let sl = Path::new(r"C:\Larp\bin\streamline");
        let dlss = Path::new(r"C:\Larp\bin\dlss");
        let paths = plugin_search_paths(sl, Some(dlss));
        assert_eq!(paths.len(), 2);
        assert!(same_path(&paths[0], sl));
        assert!(same_path(&paths[1], dlss));
    }

    #[test]
    fn plugin_search_paths_deduplicates_same_folder_and_omits_none() {
        let sl = Path::new(r"C:\Larp\bin\streamline");
        let sl_variant = Path::new(r"c:/larp/bin/streamline/");
        assert_eq!(plugin_search_paths(sl, Some(sl_variant)).len(), 1);
        assert_eq!(plugin_search_paths(sl, None).len(), 1);

        let dlss = Path::new(r"C:\Larp\bin\dlss");
        let nr = Path::new(r"C:\Larp\bin\dlssnr\standard");
        let nr_dup = Path::new(r"c:/larp/bin/dlssnr/standard/");
        let all = plugin_search_paths_with_extras(sl, &[dlss, nr, nr_dup, sl_variant]);
        assert_eq!(all.len(), 3);
        assert!(same_path(&all[0], sl));
        assert!(same_path(&all[1], dlss));
        assert!(same_path(&all[2], nr));
    }

    #[test]
    fn sl_buffers_and_tag_drop_grace_parse_safely_with_conservative_defaults() {
        assert_eq!(DEFAULT_SL_BUFFERS, 2);
        assert_eq!(parse_sl_buffers(None), 2);
        assert_eq!(parse_sl_buffers(Some("")), 2);
        assert_eq!(parse_sl_buffers(Some("1")), 2);
        assert_eq!(parse_sl_buffers(Some("2")), 2);
        assert_eq!(parse_sl_buffers(Some("3")), 3);
        assert_eq!(parse_sl_buffers(Some("8")), 8);
        assert_eq!(parse_sl_buffers(Some("9")), 2);

        assert_eq!(parse_tag_drop_grace(None), 0);
        assert_eq!(parse_tag_drop_grace(Some("")), 0);
        assert_eq!(parse_tag_drop_grace(Some("off")), 0);
        assert_eq!(parse_tag_drop_grace(Some("0")), 0);
        assert_eq!(parse_tag_drop_grace(Some("2")), 2);
        assert_eq!(parse_tag_drop_grace(Some("99")), 8);
    }

    #[test]
    fn tag_drop_state_machine_clears_null_tags_honors_grace_and_has_zero_impact_when_fg_off() {
        // When FG is OFF (`wanted == 0`), always off immediately regardless of grace.
        let off = decide_before_present(true, 0, true, false, 0, 4);
        assert!(!off.target_on);
        assert!(!off.held_by_grace);
        assert_eq!(off.next_streak, 0);
        // When Streamline is not live, `flight_fg_state()` reports 0 (no impact when FG is off).
        assert_eq!(flight_fg_state(), 0);

        // Missing Reflex frame/token always forces FG off immediately even with grace > 0.
        let no_token = decide_before_present(true, 1, false, false, 0, 4);
        assert!(!no_token.target_on);
        assert!(!no_token.held_by_grace);

        // Legacy grace == 0: 1 untagged frame clears null tags and switches FG off immediately.
        let legacy = decide_before_present(true, 1, true, false, 0, 0);
        assert!(legacy.clear_null_tags, "stale tags must always be cleared");
        assert!(!legacy.target_on);
        assert!(!legacy.held_by_grace);
        assert_eq!(legacy.next_streak, 1);

        // With grace == 2: frames 1 and 2 clear null tags AND hold DLSSG_ON; frame 3 switches OFF.
        let d1 = decide_before_present(true, 1, true, false, 0, 2);
        assert!(d1.clear_null_tags);
        assert!(d1.target_on);
        assert!(d1.held_by_grace);
        assert_eq!(d1.next_streak, 1);

        let d2 = decide_before_present(true, 1, true, false, d1.next_streak, 2);
        assert!(d2.clear_null_tags);
        assert!(d2.target_on);
        assert!(d2.held_by_grace);
        assert_eq!(d2.next_streak, 2);

        let d3 = decide_before_present(true, 1, true, false, d2.next_streak, 2);
        assert!(d3.clear_null_tags);
        assert!(!d3.target_on, "sustained menu/load past grace must switch FG off");
        assert!(!d3.held_by_grace);
        assert_eq!(d3.next_streak, 3);

        assert!(d1.arm_reset && d2.arm_reset, "grace-held frames must arm history reset for the returning valid frame");
        // Returning valid tag resets streak to 0, enables FG, and clears arm_reset after consuming reset.
        let back = decide_before_present(true, 1, true, true, d2.next_streak, 2);
        assert!(!back.clear_null_tags);
        assert!(back.target_on);
        assert_eq!(back.next_streak, 0);
        assert!(!back.arm_reset);

        // Never turns FG on from an off state when untagged.
        let stay_off = decide_before_present(false, 1, true, false, 0, 2);
        assert!(!stay_off.clear_null_tags);
        assert!(!stay_off.target_on);
    }

    #[test]
    fn the_default_tag_drop_grace_switches_fg_off_on_the_first_untagged_frame() {
        let grace = parse_tag_drop_grace(None);
        assert_eq!(grace, 0);
        let (mut on, mut streak) = (true, 0);
        for frame in 1..=3 {
            let d = decide_before_present(on, 1, true, false, streak, grace);
            assert_eq!(d.clear_null_tags, frame == 1, "frame {frame}");
            assert!(!d.target_on, "frame {frame}");
            assert!(!d.held_by_grace, "frame {frame}");
            assert!(d.arm_reset, "frame {frame}");
            assert_eq!(d.next_streak, frame, "frame {frame}");
            (on, streak) = (d.target_on, d.next_streak);
        }
        let back = decide_before_present(on, 1, true, true, streak, grace);
        assert!(back.target_on);
        assert!(!back.clear_null_tags);
        assert!(!back.arm_reset);
        assert_eq!(back.next_streak, 0);
    }

    #[test]
    fn streamline_vendor_gate_blocks_amd_only_and_allows_nvidia_and_hybrid() {
        assert!(!has_nvidia_vendor(&[0x1002]));
        assert!(!has_nvidia_vendor(&[0x1002, 0x1002])); // Ryzen iGPU + RX 7900 XT
        assert!(!has_nvidia_vendor(&[0x8086]));
        assert!(!has_nvidia_vendor(&[]));
        assert!(has_nvidia_vendor(&[0x10de]));
        assert!(has_nvidia_vendor(&[0x1002, 0x10de])); // hybrid AMD iGPU + NVIDIA dGPU
    }

    #[test]
    fn ada_provider_discovery_includes_local_dll_and_ngx_ota_bins() {
        let base = std::env::temp_dir().join(format!("larp_slfg_ada_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let sl_dir = base.join("streamline");
        let ota_dir = base.join("ProgramData").join("NVIDIA").join("NGX").join("models").join("dlssg");
        let nested_dir = ota_dir.join("versions").join("310_9").join("files");
        std::fs::create_dir_all(&sl_dir).unwrap();
        std::fs::create_dir_all(&nested_dir).unwrap();

        let local_dll = sl_dir.join("nvngx_dlssg.dll");
        let top_bin = ota_dir.join("160_E658700.bin");
        let nested_bin = nested_dir.join("160_E700000.BIN");
        let ignored_txt = ota_dir.join("notes.txt");
        std::fs::write(&local_dll, b"mz").unwrap();
        std::fs::write(&top_bin, b"mz").unwrap();
        std::fs::write(&nested_bin, b"mz").unwrap();
        std::fs::write(&ignored_txt, b"ignore").unwrap();

        let found = discover_ada_provider_paths(&[sl_dir.clone()], Some(&base.join("ProgramData")));
        assert_eq!(found.len(), 3);
        assert_eq!(found[0], local_dll);
        assert!(found.contains(&top_bin));
        assert!(found.contains(&nested_bin));
        assert!(!found.contains(&ignored_txt));

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn ada_provider_discovery_prioritizes_newest_ota_bins_and_checks_all_search_dirs() {
        let base = std::env::temp_dir().join(format!("larp_slfg_ada_newest_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let dir_a = base.join("streamline");
        let dir_b = base.join("dlss_path");
        let ota_dir = base.join("ProgramData").join("NVIDIA").join("NGX").join("models").join("dlssg").join("versions");
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();
        std::fs::create_dir_all(&ota_dir).unwrap();

        let dll_a = dir_a.join("nvngx_dlssg.dll");
        let dll_b = dir_b.join("nvngx_dlssg.dll");
        std::fs::write(&dll_a, b"a").unwrap();
        std::fs::write(&dll_b, b"b").unwrap();

        for idx in 0..40u32 {
            let vdir = ota_dir.join(format!("{idx:03}_0000000"));
            std::fs::create_dir_all(&vdir).unwrap();
            std::fs::write(vdir.join(format!("{idx:03}_E658700.bin")), b"ota").unwrap();
        }
        let newest = ota_dir.join("039_0000000").join("039_E658700.bin");
        let oldest = ota_dir.join("000_0000000").join("000_E658700.bin");

        let found = discover_ada_provider_paths(&[dir_a, dir_b], Some(&base.join("ProgramData")));
        assert!(found.contains(&dll_a));
        assert!(found.contains(&dll_b));
        assert!(found.contains(&newest), "newest OTA bin must be preloaded first");
        assert!(!found.contains(&oldest), "oldest OTA bins beyond cap should be dropped, not newest");

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn device_registration_unlocks_ada_providers_before_and_after_set_d3d_device() {
        let events = std::cell::RefCell::new(Vec::new());
        let rc = set_device_with_ada_unlock(
            || events.borrow_mut().push("unlock"),
            || {
                events.borrow_mut().push("set_d3d_device");
                0
            },
        );
        assert_eq!(rc, 0);
        assert_eq!(events.into_inner(), vec!["unlock", "set_d3d_device", "unlock"]);
    }

    #[test]
    fn backend_streamline_yields_to_native_presenter_when_frame_warp_wanted() {
        let ready = BackendInputs { fg_asked: true, dlss_generator: true, nvidia: true, runtime_found: true, ..BackendInputs::default() };
        let warp = BackendInputs { frame_warp: true, ..ready };
        assert!(backend_streamline_from(Some("streamline"), false, ready));
        assert!(backend_streamline_from(Some("SL"), false, ready));
        assert!(backend_streamline_from(None, true, BackendInputs::default()));
        assert!(!backend_streamline_from(Some("streamline"), false, warp));
        assert!(!backend_streamline_from(Some("sl"), true, warp));
        assert!(!backend_streamline_from(None, true, warp));
        assert!(!backend_streamline_from(None, false, warp));
    }

    #[test]
    fn frame_warp_allowed_with_fg_keeps_the_streamline_backend_the_resolver_picked() {
        let ready = BackendInputs { fg_asked: true, dlss_generator: true, nvidia: true, runtime_found: true, ..BackendInputs::default() };
        let warp_with_fg = BackendInputs { frame_warp: true, warp_with_fg: true, ..ready };
        assert!(backend_streamline_from(Some("streamline"), false, warp_with_fg));
        assert!(backend_streamline_from(Some("skodar"), false, warp_with_fg));
        assert!(backend_streamline_from(None, false, warp_with_fg));
        assert!(!backend_streamline_from(Some("ngx"), false, warp_with_fg));
        let upscaler_off = BackendInputs { upscaler_off: true, ..ready };
        assert!(backend_streamline_from(Some("streamline"), false, upscaler_off));
        assert!(backend_streamline_from(None, false, upscaler_off));
    }

    #[test]
    fn dlss_edits_require_a_live_proxy_unless_native_was_selected() {
        for setting in [None, Some("auto"), Some("streamline"), Some("ngx")] {
            let backend = backend_ask(setting);
            assert!(!edit_needs_proxy_restart(backend, true));
            assert_eq!(edit_needs_proxy_restart(backend, false), setting != Some("ngx"));
        }
    }

    #[test]
    fn enabling_fg_live_needs_a_restart_after_a_boot_with_fg_off_and_none_after_a_boot_with_it_on() {
        let fg_off_at_boot = BackendInputs { dlss_generator: true, nvidia: true, runtime_found: true, ..BackendInputs::default() };
        let fg_on_at_boot = BackendInputs { fg_asked: true, ..fg_off_at_boot };
        let needs_restart = |env: Option<&str>, inputs: BackendInputs, handed_over: bool| {
            edit_needs_proxy_restart(backend_ask(env), backend_streamline_from(env, false, inputs) && handed_over)
        };
        for env in [None, Some("auto"), Some("streamline"), Some("sl")] {
            assert!(needs_restart(env, fg_off_at_boot, true), "{env:?}: FG off at boot");
            assert!(!needs_restart(env, fg_on_at_boot, true), "{env:?}: FG on at boot");
            assert!(needs_restart(env, fg_on_at_boot, false), "{env:?}: hand-over failed");
        }
        for not_proxied in [
            BackendInputs { frame_warp: true, ..fg_on_at_boot },
            BackendInputs { runtime_found: false, ..fg_on_at_boot },
            BackendInputs { nvidia: false, ..fg_on_at_boot },
            BackendInputs { wine: true, ..fg_on_at_boot },
            BackendInputs { xefg: true, ..fg_on_at_boot },
        ] {
            assert!(needs_restart(None, not_proxied, true), "{not_proxied:?}");
        }
        for at_boot in [fg_off_at_boot, fg_on_at_boot, BackendInputs { frame_warp: true, ..fg_on_at_boot }] {
            assert!(!needs_restart(Some("ngx"), at_boot, true), "{at_boot:?}");
        }
    }

    #[test]
    fn fg_backend_takes_the_lmb_toml_names_and_another_generator_never_picks_streamline() {
        let ready = BackendInputs { fg_asked: true, dlss_generator: true, nvidia: true, runtime_found: true, ..BackendInputs::default() };
        for (env, ask) in [
            ("dlss_ngx", BackendAsk::Native),
            (" DLSS_NGX ", BackendAsk::Native),
            ("xess", BackendAsk::Native),
            ("XeSS", BackendAsk::Native),
            ("fsr", BackendAsk::Native),
            ("dlss_streamline", BackendAsk::Streamline),
            ("Dlss_Streamline", BackendAsk::Streamline),
        ] {
            assert_eq!(backend_named(Some(env)), Some(ask), "{env}");
            assert_eq!(backend_ask(Some(env)), ask, "{env}");
            assert_eq!(backend_streamline_from(Some(env), false, ready), ask == BackendAsk::Streamline, "{env}");
        }
        assert!(backend_streamline_from(None, false, ready));
    }

    #[test]
    fn an_unknown_fg_backend_is_flagged_and_keeps_the_default_backend() {
        for env in ["dlss", "intel", "frame_warp"] {
            assert_eq!(backend_named(Some(env)), None, "{env}");
            assert_eq!(backend_ask(Some(env)), BackendAsk::Auto, "{env}");
        }
        for env in [None, Some(""), Some("auto"), Some("default")] {
            assert_eq!(backend_named(env), Some(BackendAsk::Auto), "{env:?}");
        }
    }

    #[test]
    fn the_restart_guard_reads_the_armed_streamline_proxy() {
        let native = backend_ask(std::env::var("LARP_FG_BACKEND").ok().as_deref()) == BackendAsk::Native;
        testing::LIVE.set(false);
        assert_eq!(dlss_edit_needs_restart(live()), !native);
        testing::LIVE.set(true);
        assert!(!dlss_edit_needs_restart(live()));
        testing::LIVE.set(false);
    }

    #[test]
    fn backend_streamline_is_the_default_for_dlss_frame_generation() {
        let ready = BackendInputs { fg_asked: true, dlss_generator: true, nvidia: true, runtime_found: true, ..BackendInputs::default() };
        for unset in [None, Some(""), Some("  "), Some("auto"), Some("Default"), Some("streamline"), Some("sl"), Some("skodar")] {
            assert!(backend_streamline_from(unset, false, ready), "{unset:?}");
        }
    }

    #[test]
    fn backend_streamline_ngx_and_off_values_keep_the_native_path() {
        let ready = BackendInputs { fg_asked: true, dlss_generator: true, nvidia: true, runtime_found: true, ..BackendInputs::default() };
        for native in ["ngx", "NGX", " native ", "0", "off", "false"] {
            assert!(!backend_streamline_from(Some(native), false, ready), "{native}");
            assert!(!backend_streamline_from(Some(native), true, ready), "{native} beats the MFG Unlocker pick");
        }
    }

    #[test]
    fn mvfg_blocks_streamline_even_with_an_external_unlocker() {
        let inputs = BackendInputs {
            fg_asked: true,
            external_mfg: true,
            runtime_found: true,
            ..BackendInputs::default()
        };
        assert_eq!(backend_named(Some("mvfg")), Some(BackendAsk::Native));
        assert!(!backend_streamline_from(Some("mvfg"), true, inputs));
    }

    #[test]
    fn backend_streamline_yields_to_frame_warp_and_xefg() {
        let ready = BackendInputs { fg_asked: true, dlss_generator: true, nvidia: true, runtime_found: true, ..BackendInputs::default() };
        for owner in [
            BackendInputs { frame_warp: true, ..ready },
            BackendInputs { xefg: true, ..ready },
        ] {
            assert!(!backend_streamline_from(None, false, owner), "{owner:?}");
            assert!(!backend_streamline_from(Some("streamline"), false, owner), "{owner:?}");
        }
    }

    #[test]
    fn backend_streamline_default_needs_the_runtime_and_dlss_frame_generation() {
        let ready = BackendInputs { fg_asked: true, dlss_generator: true, nvidia: true, runtime_found: true, ..BackendInputs::default() };
        assert!(!backend_streamline_from(None, false, BackendInputs { runtime_found: false, ..ready }));
        assert!(!backend_streamline_from(None, false, BackendInputs { dlss_generator: false, ..ready }));
        assert!(!backend_streamline_from(None, false, BackendInputs { fg_asked: false, ..ready }));
    }

    #[test]
    fn streamline_is_never_picked_at_boot_while_frame_generation_is_off() {
        let fg_off = BackendInputs { dlss_generator: true, nvidia: true, runtime_found: true, ..BackendInputs::default() };
        for env in [None, Some(""), Some("auto"), Some("Default"), Some("streamline"), Some("SL"), Some("ngx"), Some("off")] {
            assert!(!backend_streamline_from(env, false, fg_off), "{env:?}");
            assert!(!backend_streamline_from(env, false, BackendInputs { wine: true, ..fg_off }), "{env:?} under Wine");
            assert_eq!(
                skipped_while_fg_is_off(backend_ask(env), fg_off),
                backend_ask(env) != BackendAsk::Native,
                "{env:?}"
            );
        }
    }

    #[test]
    fn streamline_is_picked_at_boot_when_frame_generation_is_on() {
        let fg_on = BackendInputs { fg_asked: true, dlss_generator: true, nvidia: true, runtime_found: true, ..BackendInputs::default() };
        for env in [None, Some("auto"), Some("streamline"), Some("sl")] {
            assert!(backend_streamline_from(env, false, fg_on), "{env:?}");
            assert!(!skipped_while_fg_is_off(backend_ask(env), fg_on), "{env:?}");
        }
        assert!(backend_streamline_from(Some("streamline"), false, BackendInputs { fg_asked: true, ..BackendInputs::default() }));
        for missing in [
            BackendInputs { nvidia: false, ..fg_on },
            BackendInputs { dlss_generator: false, ..fg_on },
            BackendInputs { wine: true, ..fg_on },
            BackendInputs { runtime_found: false, ..fg_on },
        ] {
            assert!(!backend_streamline_from(None, false, missing), "{missing:?}");
            assert!(!backend_streamline_from(Some("auto"), false, missing), "{missing:?}");
        }
        for native in ["ngx", "native", "0", "off", "false"] {
            assert!(!backend_streamline_from(Some(native), false, fg_on), "{native}");
        }
        for owner in [
            BackendInputs { frame_warp: true, ..fg_on },
            BackendInputs { xefg: true, ..fg_on },
        ] {
            assert!(!backend_streamline_from(None, false, owner), "{owner:?}");
        }
    }

    #[test]
    fn the_backend_is_decided_from_the_frame_generation_asked_for_at_startup() {
        const CHILD: &str = "LARP_TEST_FG_AT_STARTUP";
        let Ok(scenario) = std::env::var(CHILD) else {
            for (asked, backend) in [("0", "streamline"), ("0", "auto"), ("1", "streamline"), ("3", "sl")] {
                let status = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "slfg::tests::the_backend_is_decided_from_the_frame_generation_asked_for_at_startup"])
                    .env(CHILD, asked)
                    .env("LARP_FG_BACKEND", backend)
                    .env_remove("LARP_FRAME_WARP")
                    .env_remove("LARP_REFLEX2")
                    .env_remove("LARP_FRAME_WARP_BACKEND")
                    .env_remove("LARP_XESS_FG")
                    .status()
                    .unwrap();
                assert!(status.success(), "asked {asked} with LARP_FG_BACKEND={backend}");
            }
            return;
        };
        let asked: u32 = scenario.parse().unwrap();
        crate::dlssfg::ask(asked);
        assert_eq!(backend_streamline(), asked > 0);
        assert!(!live());
        assert!(dlss_edit_needs_restart(live()));
    }

    #[test]
    fn backend_streamline_is_not_the_default_under_wine_unless_asked_for() {
        let wine = BackendInputs { fg_asked: true, dlss_generator: true, nvidia: true, runtime_found: true, wine: true, ..BackendInputs::default() };
        assert!(!backend_streamline_from(None, false, wine));
        assert!(!backend_streamline_from(Some("auto"), false, wine));
        assert!(backend_streamline_from(Some("streamline"), false, wine));
        assert!(backend_streamline_from(Some("sl"), false, BackendInputs { runtime_found: false, ..wine }));
    }

    thread_local! {
        static MOST_TAKEN: std::cell::Cell<u32> = const { std::cell::Cell::new(5) };
        static DYNAMIC_TAKEN: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
        static ASKED: std::cell::RefCell<Vec<(u32, u32)>> = const { std::cell::RefCell::new(Vec::new()) };
        static OFF_TAKEN: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    }

    unsafe extern "C" fn scripted_set_options(_: *const abi::ViewportHandle, options: *const abi::DlssgOptions) -> i32 {
        let o = unsafe { &*options };
        ASKED.with_borrow_mut(|asked| asked.push((o.mode, o.num_frames_to_generate)));
        if o.mode == abi::DLSSG_OFF {
            return if OFF_TAKEN.get() { abi::RESULT_OK } else { -1 };
        }
        let fits = o.mode == abi::DLSSG_OFF || o.num_frames_to_generate <= MOST_TAKEN.get();
        if fits && (o.mode != abi::DLSSG_DYNAMIC || DYNAMIC_TAKEN.get()) { abi::RESULT_OK } else { -1 }
    }

    unsafe extern "C" fn three_generated_at_most(_: *const abi::ViewportHandle, state: *mut abi::DlssgState, _: *const abi::DlssgOptions) -> i32 {
        let s = unsafe { &mut *state };
        s.num_frames_to_generate_max = 3;
        s.is_dynamic_mfg_supported = abi::TRUE;
        abi::RESULT_OK
    }

    #[test]
    fn the_cap_follows_what_set_options_accepted_through_fixed_step_down_rejected_dynamic_and_off() {
        use crate::pacing::{CapPolicy, CapRequest, Observed, Owner, Refresh};
        let _one = crate::pacing::testing::TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        crate::pacing::testing::reset();
        crate::pacing::testing::force(Some(CapRequest::Auto));
        crate::pacing::observe_refresh(Some(Refresh::hz(144)), true);
        let functions = Functions {
            dlssg_set_options: Some(scripted_set_options),
            dlssg_get_state: Some(three_generated_at_most),
            reflex_set_options: None,
            reflex_sleep: None,
            pcl_set_marker: None,
            ..Functions::default()
        };
        crate::pacing::arm(crate::pacing::ARMED_ANY);
        let present = |state: &mut State, wanted: u32, target: Option<u32>| {
            let asked = wanted;
            let wanted = gate(state, asked);
            pend(state, asked, true);
            switch_to(&functions, state, wanted != 0, wanted, [1920, 1080], target);
            let fg = crate::pacing::fg();
            let seen = Observed {
                refresh: crate::pacing::refresh(),
                requested_generated: fg.requested,
                confirmed_generated: fg.accepted,
                vendor_pacer: false,
                dynamic_target: fg.dynamic,
                reflex_can_limit: true,
                title_interval_ns: 0,
            };
            let p = crate::pacing::plan(CapRequest::Auto, seen, 1, CapPolicy::default());
            (fg.accepted, p.owner, p.resolved.ok().map(|r| r.base_millihz))
        };

        let mut fixed = State::default();
        assert_eq!(present(&mut fixed, 2, None), (2, Owner::Reflex, Some(46_000)));
        assert_eq!(present(&mut fixed, 0, None), (0, Owner::Reflex, Some(138_000)));

        MOST_TAKEN.set(1);
        let mut stepped = State::default();
        assert_eq!(present(&mut stepped, 2, None), (1, Owner::Reflex, Some(46_000)));
        assert_eq!(present(&mut stepped, 2, None), (1, Owner::Reflex, Some(69_000)));
        MOST_TAKEN.set(5);

        DYNAMIC_TAKEN.set(false);
        ASKED.with_borrow_mut(Vec::clear);
        let mut fell_back = State::default();
        assert_eq!(present(&mut fell_back, 2, Some(0)), (2, Owner::Reflex, Some(46_000)));
        assert_eq!(ASKED.take(), [(abi::DLSSG_DYNAMIC, 2), (abi::DLSSG_ON, 2)]);
        assert!(!crate::pacing::fg().dynamic);
        DYNAMIC_TAKEN.set(true);

        let mut dynamic = State::default();
        assert_eq!(present(&mut dynamic, 2, Some(0)).1, Owner::Off);
        assert!(crate::pacing::fg().dynamic);

        crate::pacing::testing::force(None);
        crate::pacing::testing::reset();
    }

    fn scripted() -> Functions {
        Functions {
            dlssg_set_options: Some(scripted_set_options),
            dlssg_get_state: Some(three_generated_at_most),
            reflex_set_options: None,
            reflex_sleep: None,
            pcl_set_marker: None,
            ..Functions::default()
        }
    }

    fn plan_now() -> crate::pacing::CapPlan {
        use crate::pacing::{CapPolicy, CapRequest, Observed};
        let fg = crate::pacing::fg();
        let seen = Observed {
            refresh: crate::pacing::refresh(),
            requested_generated: fg.requested,
            confirmed_generated: fg.accepted,
            vendor_pacer: false,
            dynamic_target: false,
            reflex_can_limit: true,
            title_interval_ns: 0,
        };
        crate::pacing::plan(CapRequest::Auto, seen, 1, CapPolicy::default())
    }

    fn base_now() -> (u32, Option<u64>) {
        (crate::pacing::fg().accepted, plan_now().resolved.ok().map(|r| r.base_millihz))
    }

    #[test]
    fn a_confirmed_off_retires_the_pending_multiplier_and_valid_inputs_bring_it_back() {
        use crate::pacing::{CapRequest, Refresh};
        let _one = crate::pacing::testing::TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        crate::pacing::testing::reset();
        crate::pacing::testing::force(Some(CapRequest::Auto));
        crate::pacing::observe_refresh(Some(Refresh::hz(144)), true);
        crate::pacing::arm(crate::pacing::ARMED_ANY);
        let functions = scripted();
        let present = |state: &mut State, asked: u32, valid: bool| {
            let wanted = gate(state, asked);
            pend(state, asked, valid);
            switch_to(&functions, state, valid && wanted != 0, wanted, [1920, 1080], None);
            base_now()
        };
        let mut state = State::default();
        assert_eq!(present(&mut state, 2, true), (2, Some(46_000)));
        assert_eq!(present(&mut state, 2, false), (0, Some(138_000)));
        assert_eq!(present(&mut state, 2, false), (0, Some(138_000)));
        assert_eq!(present(&mut state, 2, true), (2, Some(46_000)));
        OFF_TAKEN.set(false);
        assert_eq!(present(&mut state, 2, false), (2, Some(46_000)));
        assert_eq!(present(&mut state, 0, true), (2, Some(46_000)));
        assert!(state.on);
        OFF_TAKEN.set(true);
        assert_eq!(present(&mut state, 0, true), (0, Some(138_000)));

        crate::pacing::arm(0);
        assert_eq!(present(&mut state, 2, true), (0, Some(46_000)));
        assert!(!state.on);
        crate::pacing::arm(2);
        assert_eq!(present(&mut state, 2, true), (2, Some(46_000)));

        assert!(!resize_off(&mut state, || -1));
        assert_eq!((state.on, state.generated, crate::pacing::fg().accepted), (true, 2, 2));
        assert!(resize_off(&mut state, || abi::RESULT_OK));
        assert_eq!((state.on, state.generated, crate::pacing::fg().accepted), (false, 0, 0));
        crate::pacing::testing::drain_records();
        crate::pacing::testing::force(None);
        crate::pacing::testing::reset();
    }

    #[test]
    fn a_stepped_down_multiplier_comes_back_when_valid_tags_return_after_a_confirmed_off() {
        use crate::pacing::{CapRequest, Refresh};
        let _one = crate::pacing::testing::TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let _clock = crate::frame::tests::TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        crate::pacing::testing::reset();
        crate::reflex::testing::SLEEP_ENABLED.set(Some(true));
        crate::pacing::testing::force(Some(CapRequest::Auto));
        crate::pacing::observe_refresh(Some(Refresh::hz(144)), true);
        crate::frame::tests::calm_schedule();
        let functions = scripted();
        let tick = || crate::reflex::testing::tick(&plan_now());
        let present = |state: &mut State, valid: bool| {
            let wanted = gate(state, 2);
            pend(state, 2, valid);
            switch_to(&functions, state, valid && wanted != 0, wanted, [1920, 1080], None);
            base_now()
        };
        MOST_TAKEN.set(1);
        let mut state = State::default();
        let mut seen = Vec::new();
        tick();
        for valid in [true, true, true, false, true, true, true, true, true] {
            seen.push(present(&mut state, valid));
            tick();
        }
        MOST_TAKEN.set(5);
        let landed = (state.on, state.generated, state.most, state.stepped_down);
        crate::frame::tests::calm_schedule();
        crate::reflex::testing::SLEEP_ENABLED.set(None);
        crate::pacing::testing::drain_records();
        crate::pacing::testing::force(None);
        crate::pacing::testing::reset();
        assert_eq!(
            seen[..6],
            [
                (0, Some(46_000)),
                (1, Some(46_000)),
                (1, Some(69_000)),
                (0, Some(138_000)),
                (0, Some(69_000)),
                (1, Some(69_000)),
            ]
        );
        assert!(seen[6..].iter().all(|&(accepted, _)| accepted == 1), "{seen:?}");
        assert_eq!(seen.last(), Some(&(1, Some(69_000))));
        assert_eq!(landed, (true, 1, 1, true));
    }

    #[test]
    fn inputs_are_taken_for_every_requested_multiplier_with_a_frame_number() {
        for generated in 1..=5 {
            assert!(takes_inputs(generated, 1), "{}x", generated + 1);
            assert!(!takes_inputs(generated, 0), "{}x without a frame number", generated + 1);
        }
        assert!(!takes_inputs(0, 1));
        assert!(!takes_inputs(0, 0));
    }

    #[test]
    fn an_automatic_cap_lets_every_multiplier_start_from_off() {
        use crate::pacing::{CapRequest, Refresh};
        let _one = crate::pacing::testing::TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let _clock = crate::frame::tests::TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let functions = scripted();
        let mut runs = Vec::new();
        for generated in [1, 2] {
            crate::pacing::testing::reset();
            crate::reflex::testing::SLEEP_ENABLED.set(Some(true));
            crate::pacing::testing::force(Some(CapRequest::Auto));
            crate::pacing::observe_refresh(Some(Refresh::hz(144)), true);
            crate::frame::tests::calm_schedule();
            let mut state = State::default();
            let mut presents = Vec::new();
            for frame in 1..=6 {
                crate::reflex::testing::tick(&plan_now());
                let wanted = gate(&state, generated);
                let tagged = takes_inputs(generated, frame);
                let decision = decide_before_present(state.on, wanted, true, tagged, state.untagged_streak, 0);
                pend(&state, generated, tagged);
                switch_to(&functions, &mut state, decision.target_on, wanted, [1920, 1080], None);
                presents.push((wanted, tagged, state.on));
            }
            runs.push((generated, presents, state.generated));
        }
        crate::frame::tests::calm_schedule();
        crate::reflex::testing::SLEEP_ENABLED.set(None);
        crate::pacing::testing::drain_records();
        crate::pacing::testing::force(None);
        crate::pacing::testing::reset();
        for (generated, presents, running) in runs {
            assert_eq!(presents[0], (0, true, false), "{}x: {presents:?}", generated + 1);
            assert_eq!(presents[5], (generated, true, true), "{}x: {presents:?}", generated + 1);
            assert_eq!(running, generated);
        }
    }

    #[test]
    fn a_confirmed_resize_off_clears_the_pending_count_before_the_next_present() {
        use crate::pacing::{CapRequest, FgCounts, Refresh};
        let _one = crate::pacing::testing::TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        crate::pacing::testing::reset();
        crate::pacing::testing::force(Some(CapRequest::Auto));
        crate::pacing::observe_refresh(Some(Refresh::hz(144)), true);
        crate::pacing::arm(crate::pacing::ARMED_ANY);
        let functions = scripted();
        let mut state = State::default();
        let wanted = gate(&state, 2);
        pend(&state, 2, true);
        switch_to(&functions, &mut state, true, wanted, [1920, 1080], None);
        let tagged = (crate::pacing::fg(), base_now());
        let refused = (resize_off(&mut state, || -1), crate::pacing::fg(), base_now());
        let confirmed = (resize_off(&mut state, || abi::RESULT_OK), crate::pacing::fg(), base_now());
        crate::pacing::testing::force(None);
        crate::pacing::testing::reset();
        let fg = |requested, accepted| FgCounts { requested, accepted, dynamic: false };
        assert_eq!(tagged, (fg(2, 2), (2, Some(46_000))));
        assert_eq!(refused, (false, fg(2, 2), (2, Some(46_000))));
        assert_eq!(confirmed, (true, fg(0, 0), (0, Some(138_000))));
    }

    #[test]
    fn switching_on_the_present_reaches_the_real_writer_only_while_the_cap_is_off() {
        use crate::pacing::{CapRequest, Refresh};
        larp_core::logging::init();
        let _one = crate::pacing::testing::TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        crate::pacing::testing::reset();
        crate::pacing::observe_refresh(Some(Refresh::hz(144)), true);
        crate::pacing::arm(crate::pacing::ARMED_ANY);
        let functions = scripted();
        let size = [1920, 1080];
        let mut counted = Vec::with_capacity(2);
        for request in [CapRequest::Auto, CapRequest::Off] {
            crate::pacing::testing::force(Some(request));
            let mut state = State::default();
            switch_to(&functions, &mut state, true, 2, size, None);
            switch_to(&functions, &mut state, false, 0, size, None);
            OFF_TAKEN.set(false);
            switch_to(&functions, &mut state, true, 2, size, None);
            switch_to(&functions, &mut state, false, 0, size, None);
            OFF_TAKEN.set(true);
            switch_to(&functions, &mut state, false, 0, size, None);
            let mut cycle = || {
                ASKED.with_borrow_mut(|asked| {
                    asked.clear();
                    asked.reserve(256);
                });
                let (_, n) = crate::pacing::counting::allocations(|| {
                    for _ in 0..8 {
                        switch_to(&functions, &mut state, true, 2, size, None);
                        switch_to(&functions, &mut state, true, 1, size, None);
                        OFF_TAKEN.set(false);
                        switch_to(&functions, &mut state, false, 0, size, None);
                        OFF_TAKEN.set(true);
                        switch_to(&functions, &mut state, false, 0, size, None);
                    }
                });
                (n, ASKED.with_borrow(Vec::len))
            };
            let silent = tracing::subscriber::with_default(tracing::subscriber::NoSubscriber::default(), &mut cycle);
            let written = cycle();
            counted.push((request, silent, written));
        }
        let queued = crate::pacing::testing::drain_records();
        crate::pacing::testing::force(None);
        crate::pacing::testing::reset();
        let [(auto, auto_silent, auto_written), (off, off_silent, off_written)] = counted[..] else { panic!("{counted:?}") };
        assert_eq!((auto, off), (CapRequest::Auto, CapRequest::Off));
        assert_eq!(auto_written, auto_silent, "{counted:?}");
        assert!(off_written.0 >= off_silent.0 + 32, "{counted:?}");
        assert_eq!([auto_silent.1, auto_written.1, off_silent.1], [off_written.1; 3]);
        assert!(off_written.1 >= 32);
        assert!(queued.iter().any(|r| !r.ok && r.cause == crate::pacing::transitions::Cause::Toggle));
    }
    pub(crate) fn allocations_per_site<const N: usize>(sites: [fn(); N]) -> Vec<(crate::pacing::CapRequest, [u64; N], [u64; N])> {
        use crate::pacing::CapRequest;
        larp_core::logging::init();
        let measure = |site: fn()| crate::pacing::counting::allocations(site).1;
        let mut counted = Vec::with_capacity(2);
        for cap in [CapRequest::Auto, CapRequest::Off] {
            crate::pacing::testing::force(Some(cap));
            for site in sites {
                measure(site);
            }
            let silent = tracing::subscriber::with_default(tracing::subscriber::NoSubscriber::default(), || sites.map(measure));
            let written = sites.map(measure);
            counted.push((cap, silent, written));
        }
        crate::pacing::testing::drain_records();
        crate::pacing::testing::force(None);
        crate::pacing::testing::reset();
        counted
    }

    fn status_flips() {
        FG_STATUS.store(0, Relaxed);
        for each in 0..8 {
            note_status(if each % 2 == 0 { 2 } else { 0 });
        }
    }

    fn most_raised() {
        let mut state = State::default();
        for _ in 0..8 {
            state.most = 1;
            raise_most(&mut state, 2);
        }
    }

    fn resize_refused() {
        let mut state = State::default();
        for _ in 0..8 {
            state.on = true;
            resize_off(&mut state, || -1);
        }
    }

    #[test]
    fn status_changes_a_raised_most_and_a_resize_refusal_reach_the_real_writer_only_while_the_cap_is_off() {
        use crate::pacing::CapRequest;
        let _one = crate::pacing::testing::TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        crate::pacing::testing::reset();
        let status = FG_STATUS.load(Relaxed);
        let counted = allocations_per_site([status_flips, most_raised, resize_refused]);
        FG_STATUS.store(status, Relaxed);
        let [(auto, auto_silent, auto_written), (off, off_silent, off_written)] = counted[..] else { panic!("{counted:?}") };
        assert_eq!((auto, off), (CapRequest::Auto, CapRequest::Off));
        assert_eq!(auto_written, auto_silent, "{counted:?}");
        for (written, silent) in off_written.into_iter().zip(off_silent) {
            assert!(written >= silent + 8, "{counted:?}");
        }
    }

    pub(crate) static SL_REARM_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn slfg_focus_rearm_watchdog_and_explicit_hdr_format_transitions() {
        use windows::Win32::Graphics::Dxgi::Common::*;
        let _rearm = SL_REARM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _one = crate::pacing::testing::TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        crate::pacing::testing::reset();
        NEEDS_REARM.store(false, Release);
        FORCE_RESET.store(false, Release);
        LAST_FOCUSED.store(true, Release);

        // 1. Explicit DXGI format normalization eliminates DXGI_FORMAT_UNKNOWN (0) & typeless formats.
        let sdr = normalize_dlssg_formats(
            DXGI_FORMAT_R8G8B8A8_TYPELESS.0,
            Some(DXGI_FORMAT_R16G16_TYPELESS.0),
            Some(DXGI_FORMAT_R32_TYPELESS.0),
            None,
            None,
        );
        assert_eq!(sdr.color, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32);
        assert_eq!(sdr.mvec, DXGI_FORMAT_R16G16_FLOAT.0 as u32);
        assert_eq!(sdr.depth, DXGI_FORMAT_R32_FLOAT.0 as u32);
        assert_eq!(sdr.hudless, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32);
        assert_eq!(sdr.ui, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32);

        let hdr10 = normalize_dlssg_formats(
            DXGI_FORMAT_R10G10B10A2_UNORM.0,
            Some(DXGI_FORMAT_R16G16_FLOAT.0),
            Some(DXGI_FORMAT_D32_FLOAT.0),
            Some(DXGI_FORMAT_R10G10B10A2_TYPELESS.0),
            None,
        );
        assert_eq!(hdr10.color, DXGI_FORMAT_R10G10B10A2_UNORM.0 as u32);
        assert_eq!(hdr10.hudless, DXGI_FORMAT_R10G10B10A2_UNORM.0 as u32);
        assert_ne!(sdr, hdr10);

        // 2. 60-frame 1x stall watchdog triggers OFF -> ON re-arm with 2 s cooldown & 3-rearm bound.
        let t0 = std::time::Instant::now();
        let (mut streak, mut futile) = (0u32, 0u32);
        for _ in 0..59 {
            assert!(!step_stall_watchdog(true, true, 1, 0, &mut streak, &mut futile, None, t0));
        }
        assert!(step_stall_watchdog(true, true, 1, 0, &mut streak, &mut futile, None, t0));
        assert_eq!((streak, futile), (0, 1));
        assert!(!step_stall_watchdog(
            true,
            true,
            1,
            abi::DLSSG_FAIL_HDR_FORMAT_NOT_SUPPORTED,
            &mut streak,
            &mut futile,
            None,
            t0 + REARM_COOLDOWN,
        ));

        // 3. Alt-Tab focus return (`false -> true`) arms `NEEDS_REARM` + `FORCE_RESET`, and `set_switch`
        //    executes a clean `DLSSG_OFF -> DLSSG_ON` toggle + re-applies SDR -> HDR10 PQ formats.
        thread_local! {
            static CAPTURED_OPTS: std::cell::RefCell<Vec<(u32, u32, u32, u8)>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        unsafe extern "C" fn capture_opts(_: *const abi::ViewportHandle, opts: *const abi::DlssgOptions) -> i32 {
            let o = unsafe { &*opts };
            CAPTURED_OPTS.with_borrow_mut(|v| {
                v.push((o.mode, o.color_buffer_format, o.hud_less_buffer_format, o.enable_user_interface_recomposition));
            });
            abi::RESULT_OK
        }
        let fns = Functions {
            dlssg_set_options: Some(capture_opts),
            dlssg_get_state: Some(three_generated_at_most),
            reflex_set_options: None,
            reflex_sleep: None,
            pcl_set_marker: None,
            ..Functions::default()
        };
        CAPTURED_OPTS.with_borrow_mut(Vec::clear);
        let mut st = State {
            pending_formats: Some(sdr),
            pending_mvec_depth: [1920, 1080],
            ..State::default()
        };
        switch_to(&fns, &mut st, true, 1, [3840, 2160], None);
        assert_eq!(
            CAPTURED_OPTS.take(),
            vec![(abi::DLSSG_ON, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32, abi::FALSE)]
        );

        // SDR -> HDR10 PQ format transition forces option re-apply even when `on` and `generated` match.
        st.pending_formats = Some(hdr10);
        switch_to(&fns, &mut st, true, 1, [3840, 2160], None);
        assert_eq!(
            CAPTURED_OPTS.take(),
            vec![(abi::DLSSG_ON, DXGI_FORMAT_R10G10B10A2_UNORM.0 as u32, DXGI_FORMAT_R10G10B10A2_UNORM.0 as u32, abi::FALSE)]
        );

        // Alt-Tab focus return triggers `DLSSG_OFF -> DLSSG_ON` re-arm and bumps `WATCHDOG_REARMS`.
        let rearms_before = WATCHDOG_REARMS.load(Relaxed);
        testing::LIVE.set(true);
        on_focus_changed(false);
        on_focus_changed(true);
        testing::LIVE.set(false);
        assert!(NEEDS_REARM.load(Acquire));
        absorb_focus_reset(&mut st);
        assert!(st.force_reset);
        switch_to(&fns, &mut st, true, 1, [3840, 2160], None);
        let first_frame = CAPTURED_OPTS.take();
        assert_eq!(first_frame.iter().map(|c| c.0).collect::<Vec<_>>(), vec![abi::DLSSG_OFF]);
        assert!(NEEDS_REARM.load(Acquire));
        assert!(!st.on);
        assert_eq!(WATCHDOG_REARMS.load(Relaxed), rearms_before);
        switch_to(&fns, &mut st, true, 1, [3840, 2160], None);
        let second_frame = CAPTURED_OPTS.take();
        assert_eq!(second_frame.iter().map(|c| c.0).collect::<Vec<_>>(), vec![abi::DLSSG_ON]);
        assert!(!NEEDS_REARM.load(Acquire));
        assert!(st.on);
        assert_eq!(WATCHDOG_REARMS.load(Relaxed), rearms_before + 1);
        switch_to(&fns, &mut st, true, 1, [3840, 2160], None);
        assert!(CAPTURED_OPTS.take().is_empty());
    }

    #[test]
    fn watchdog_rearm_sends_at_most_one_set_options_per_frame() {
        thread_local! {
            static MODES: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        unsafe extern "C" fn record_mode(_: *const abi::ViewportHandle, opts: *const abi::DlssgOptions) -> i32 {
            let mode = unsafe { (*opts).mode };
            MODES.with_borrow_mut(|v| v.push(mode));
            abi::RESULT_OK
        }
        let fns = Functions {
            dlssg_set_options: Some(record_mode),
            dlssg_get_state: Some(three_generated_at_most),
            reflex_set_options: None,
            reflex_sleep: None,
            pcl_set_marker: None,
            ..Functions::default()
        };
        let _rearm = SL_REARM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _one = crate::pacing::testing::TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        crate::pacing::testing::reset();
        NEEDS_REARM.store(false, Release);
        FORCE_RESET.store(false, Release);
        MODES.with_borrow_mut(Vec::clear);
        let mut st = State { pending_mvec_depth: [1920, 1080], ..State::default() };
        switch_to(&fns, &mut st, true, 2, [3840, 2160], None);
        assert_eq!(MODES.take(), vec![abi::DLSSG_ON]);
        let rearms_before = WATCHDOG_REARMS.load(Relaxed);
        let mut per_frame = Vec::new();
        for frame in 0..6 {
            if frame == 1 || frame == 4 {
                NEEDS_REARM.store(true, Release);
            }
            switch_to(&fns, &mut st, true, 2, [3840, 2160], None);
            per_frame.push(MODES.take());
        }
        NEEDS_REARM.store(false, Release);
        assert!(per_frame.iter().all(|calls| calls.len() <= 1), "{per_frame:?}");
        assert_eq!(
            per_frame,
            vec![
                vec![],
                vec![abi::DLSSG_OFF],
                vec![abi::DLSSG_ON],
                vec![],
                vec![abi::DLSSG_OFF],
                vec![abi::DLSSG_ON],
            ]
        );
        assert_eq!(WATCHDOG_REARMS.load(Relaxed), rearms_before + 2);
        assert!(st.on);
        assert_eq!(st.generated, 2);
    }
}

#[cfg(test)]
mod menu_pause_tests {
    use super::*;

    #[test]
    fn menu_fg_pause_gate_disables_interpolation_and_respects_opt_out() {
        let _guard = crate::slfg::tests::SL_REARM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert!(parse_menu_fg_pause_env(None));
        assert!(parse_menu_fg_pause_env(Some("1")));
        assert!(parse_menu_fg_pause_env(Some("true")));
        assert!(!parse_menu_fg_pause_env(Some("0")));
        assert!(!parse_menu_fg_pause_env(Some(" false ")));
        assert!(!parse_menu_fg_pause_env(Some("off")));

        set_menu_fg_pause_enabled_override(Some(true));
        set_menu_fg_pause(false);
        assert!(!menu_fg_pause_active());
        set_menu_fg_pause(true);
        assert!(menu_fg_pause_active());
        let paused_dec = decide_before_present(true, 0, true, false, 0, 2);
        assert!(!paused_dec.target_on);
        assert!(paused_dec.arm_reset);
        assert!(!paused_dec.held_by_grace);

        // Opt-out disables menu FG pause even while MENU_FG_PAUSE is true.
        set_menu_fg_pause_enabled_override(Some(false));
        assert!(!menu_fg_pause_active());

        // Closing the menu resumes FG cleanly on the next tagged frame.
        set_menu_fg_pause_enabled_override(None);
        set_menu_fg_pause(false);
        assert!(!menu_fg_pause_active());
        let resumed_dec = decide_before_present(false, 1, true, true, 0, 2);
        assert!(resumed_dec.target_on);
        assert!(!resumed_dec.arm_reset);
    }

    #[test]
    fn tagged_inputs_stay_held_until_the_present_that_read_them_is_done() {
        use std::sync::Arc;
        let slots: [Arc<u32>; 4] = std::array::from_fn(|i| Arc::new(i as u32));
        let held = || slots.each_ref().map(|slot| Arc::strong_count(slot) > 1);
        let mut leases = Leases::<()>(VecDeque::new());
        leases.hold(Box::new(slots[0].clone()));
        assert!(leases.finished(|()| u64::MAX).is_empty(), "the present has not been made");
        leases.presented(Some(((), 10)));
        leases.hold(Box::new(slots[1].clone()));
        leases.presented(Some(((), 11)));
        drop(leases.finished(|()| 9));
        assert_eq!(held(), [true, true, false, false]);
        drop(leases.finished(|()| 10));
        assert_eq!(held(), [false, true, false, false]);
        leases.hold(Box::new(slots[2].clone()));
        drop(leases.unread());
        assert_eq!(held(), [false, true, false, false], "a frame whose present generated nothing is not read");
        leases.presented(Some(((), 99)));
        drop(leases.finished(|()| 11));
        assert_eq!(held(), [false; 4], "a later present must not move an earlier frame's value");
    }

    #[test]
    fn inputs_of_presents_without_a_fence_value_are_given_back_after_later_presents() {
        use std::sync::Arc;
        let first = Arc::new(0u32);
        let mut leases = Leases::<()>(VecDeque::new());
        leases.hold(Box::new(first.clone()));
        for _ in 1..UNFENCED_LEASES {
            leases.presented(None);
            leases.hold(Box::new(()));
            drop(leases.finished(|()| 0));
        }
        assert_eq!(Arc::strong_count(&first), 2);
        leases.hold(Box::new(()));
        drop(leases.finished(|()| 0));
        assert_eq!(Arc::strong_count(&first), 1);
    }

    #[test]
    fn frame_generation_memory_is_freed_once_when_the_player_turns_it_off_and_kept_through_a_pause() {
        let freed = std::cell::Cell::new(0);
        let free = || {
            freed.set(freed.get() + 1);
            abi::RESULT_OK
        };
        let mut state = State::default();
        free_when_unasked(&mut state, 0, free);
        assert_eq!(freed.get(), 0, "nothing was made");
        state.on = true;
        free_when_unasked(&mut state, 1, free);
        free_when_unasked(&mut state, 0, free);
        assert_eq!(freed.get(), 0, "a refused switch off keeps the memory in use");
        state.on = false;
        free_when_unasked(&mut state, 1, free);
        assert_eq!(freed.get(), 0, "a menu pause keeps it");
        free_when_unasked(&mut state, 0, free);
        free_when_unasked(&mut state, 0, free);
        assert_eq!(freed.get(), 1);
    }

    #[test]
    fn null_tags_use_zero_extent_and_omit_backbuffer_unless_letterboxed() {
        let pic = abi::Extent::sized([2560, 1440]);
        assert_eq!(optional_tag_extent(true, pic), pic);
        assert_eq!(optional_tag_extent(false, pic), abi::Extent::sized([0, 0]));

        let always = [abi::BUFFER_DEPTH, abi::BUFFER_MOTION_VECTORS, abi::BUFFER_HUDLESS_COLOR, abi::BUFFER_UI_COLOR_AND_ALPHA];
        for (letterboxed, interface_alpha, last) in [
            (false, false, vec![]),
            (true, false, vec![abi::BUFFER_BACKBUFFER]),
            (false, true, vec![abi::BUFFER_UI_ALPHA]),
            (true, true, vec![abi::BUFFER_UI_ALPHA, abi::BUFFER_BACKBUFFER]),
        ] {
            let (tags, count) = clear_null_tags(letterboxed, interface_alpha);
            let tags = &tags[..count as usize];
            let expected: Vec<u32> = always.into_iter().chain(last).collect();
            assert_eq!(tags.iter().map(|tag| tag.kind).collect::<Vec<_>>(), expected, "{letterboxed} {interface_alpha}");
            assert!(tags.iter().all(|tag| tag.resource.is_null() && tag.extent == abi::Extent::sized([0, 0])));
        }
    }

    #[test]
    fn no_interface_is_recomposed_without_the_colour_behind_it() {
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8_UNORM;
        let alpha = || {
            let state = crate::ui_coverage::TAG_STATE;
            Arc::new(crate::test_images::texture(DXGI_FORMAT_R8_UNORM, [4, 4], D3D12_RESOURCE_FLAG_NONE, state))
        };
        let given = |hudless, ui: Option<u8>, coverage| {
            let (ui, coverage, recomposed) = interface_inputs(hudless, ui, coverage);
            (ui.is_some(), coverage.is_some(), recomposed)
        };
        assert_eq!(given(true, None, Some(alpha())), (false, true, true));
        assert_eq!(given(true, Some(1), None), (true, false, true));
        assert_eq!(given(true, None, None), (false, false, false));
        assert_eq!(given(false, Some(1), Some(alpha())), (false, false, false));
    }

    #[test]
    fn recomposition_is_reported_only_while_full_options_with_it_are_in_force() {
        let state = |on, applied_ui_recomp, minimal_options| State { on, applied_ui_recomp, minimal_options, ..State::default() };
        assert!(state(true, true, false).recomposes());
        assert!(!state(false, true, false).recomposes());
        assert!(!state(true, false, false).recomposes());
        assert!(!state(true, true, true).recomposes());
    }

    #[test]
    fn upgrade_factory_interface_passes_owned_com_ref_and_releases_on_failure() {
        use windows::Win32::Graphics::Dxgi::CreateDXGIFactory1;

        unsafe fn refcount(factory: &IDXGIFactory2) -> u32 {
            let raw = factory.as_raw();
            unsafe {
                let table = *(raw as *const *const [usize; 3]);
                let add_ref: unsafe extern "system" fn(*mut c_void) -> u32 =
                    std::mem::transmute((*table)[1]);
                let release: unsafe extern "system" fn(*mut c_void) -> u32 =
                    std::mem::transmute((*table)[2]);
                let _ = add_ref(raw);
                release(raw)
            }
        }

        unsafe extern "C" fn fail_keep_raw(_raw: *mut *mut c_void) -> i32 {
            -1
        }

        unsafe extern "C" fn succeed_noop(_raw: *mut *mut c_void) -> i32 {
            0
        }

        unsafe extern "C" fn succeed_consume_null(raw: *mut *mut c_void) -> i32 {
            unsafe {
                let prev = *raw;
                if !prev.is_null() {
                    let table = *(prev as *const *const [usize; 3]);
                    let release: unsafe extern "system" fn(*mut c_void) -> u32 =
                        std::mem::transmute((*table)[2]);
                    release(prev);
                }
                *raw = std::ptr::null_mut();
            }
            0
        }

        let factory: IDXGIFactory2 =
            unsafe { CreateDXGIFactory1() }.expect("CreateDXGIFactory1");
        let base = unsafe { refcount(&factory) };

        // Failure with untouched pointer: cloned owned ref is re-adopted and released cleanly.
        assert_eq!(unsafe { upgrade_factory_interface(&factory, fail_keep_raw) }, Err(-1));
        assert_eq!(unsafe { refcount(&factory) }, base);

        // Success with untouched pointer: returned handle owns the +1 ref until dropped.
        let kept = unsafe { upgrade_factory_interface(&factory, succeed_noop) }
            .expect("noop upgrade");
        assert_eq!(unsafe { refcount(&factory) }, base + 1);
        drop(kept);
        assert_eq!(unsafe { refcount(&factory) }, base);

        // Callee took ownership of the passed ref and returned null: fails without double-release.
        assert_eq!(
            unsafe { upgrade_factory_interface(&factory, succeed_consume_null) },
            Err(0)
        );
        assert_eq!(unsafe { refcount(&factory) }, base);
    }

    #[test]
    fn external_mfg_arms_streamline_with_fg_off_and_upscaler_off_keeps_the_resolved_backend() {
        let fg_off = BackendInputs {
            dlss_generator: true,
            nvidia: true,
            runtime_found: true,
            ..BackendInputs::default()
        };
        // External MFG Unlocker (e.g. RTX 30-series) arms Streamline even if FG starts off,
        // so the unlocker's UI does not stay stuck on "waiting for DLSS FG to be init".
        let with_ext = BackendInputs { external_mfg: true, ..fg_off };
        assert!(backend_streamline_from(Some("streamline"), false, with_ext));
        assert!(backend_streamline_from(None, false, with_ext));
        assert!(backend_streamline_from(Some("streamline"), true, fg_off));
        assert!(!skipped_while_fg_is_off(BackendAsk::Streamline, with_ext));

        let upscaler_off = BackendInputs { fg_asked: true, upscaler_off: true, ..with_ext };
        assert!(backend_streamline_from(Some("streamline"), true, upscaler_off));
        assert!(backend_streamline_from(None, true, upscaler_off));
    }

    #[test]
    fn ota_dlssg_natural_desc_sorts_newer_numeric_versions_first() {
        assert!(MAX_OTA_DLSSG_PRELOADS >= 32);
        let mut paths = vec![
            PathBuf::from(r"C:\ProgramData\NVIDIA\NGX\models\dlss_g\versions\9999999"),
            PathBuf::from(r"C:\ProgramData\NVIDIA\NGX\models\dlss_g\versions\20316672"),
            PathBuf::from(r"C:\ProgramData\NVIDIA\NGX\models\dlss_g\versions\310_9"),
            PathBuf::from(r"C:\ProgramData\NVIDIA\NGX\models\dlss_g\versions\310_10"),
        ];
        paths.sort_by(|a, b| cmp_path_natural_desc(a, b));
        let names: Vec<&str> = paths.iter().filter_map(|p| p.file_name()?.to_str()).collect();
        assert_eq!(names, vec!["20316672", "9999999", "310_10", "310_9"]);
    }

    #[test]
    fn streamline_stays_for_upscaling_alone_but_frame_generation_needs_reflex() {
        assert!(keeps_streamline(HAS_SUPER_RESOLUTION));
        assert!(keeps_streamline(HAS_FRAME_GENERATION | HAS_REFLEX));
        assert!(!keeps_streamline(HAS_FRAME_GENERATION));
        assert!(!keeps_streamline(HAS_REFLEX));
        assert!(!keeps_streamline(0));
    }

    thread_local! {
        static FRAME_ENDS: std::cell::RefCell<Vec<&'static str>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    unsafe extern "C" fn present_begins(chain: *mut c_void, sync: u32, flags: u32, skip: *mut bool) -> i32 {
        assert!(chain.is_null() && !skip.is_null() && API.try_lock().is_err());
        assert_eq!((sync, flags), (0, 0));
        FRAME_ENDS.with_borrow_mut(|calls| calls.push("begins"));
        0
    }

    unsafe extern "C" fn present_fails(_: *mut c_void, _: u32, _: u32, _: *mut bool) -> i32 {
        -5
    }

    unsafe extern "C" fn present_ended(flags: u32) -> i32 {
        assert_eq!(flags, 0);
        FRAME_ENDS.with_borrow_mut(|calls| calls.push("ended"));
        0
    }

    #[test]
    fn a_frame_without_the_proxy_runs_streamline_s_present_bookkeeping_in_order() {
        assert_eq!(finish_frame(present_begins, present_ended), 0);
        assert_eq!(FRAME_ENDS.take(), ["begins", "ended"]);
        assert_eq!(finish_frame(present_fails, present_ended), -5);
        assert!(FRAME_ENDS.take().is_empty());
    }

    #[test]
    fn frame_generation_s_features_load_only_when_it_is_armed_at_startup() {
        assert_eq!(features_to_load(false), [abi::FEATURE_DLSS, abi::FEATURE_DLSS_RR]);
        assert_eq!(
            features_to_load(true),
            [abi::FEATURE_DLSS, abi::FEATURE_REFLEX, abi::FEATURE_PCL, abi::FEATURE_DLSS_G, abi::FEATURE_DLSS_RR]
        );
    }

    #[test]
    fn a_missing_plugin_is_named_for_the_features_asked_for() {
        let root = std::env::temp_dir().join(format!("larp_sl_plugins_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (streamline, models) = (root.join("streamline"), root.join("dlss"));
        let check = |here: &[&str], there: &[&str], frame_generation| {
            for (dir, files) in [(&streamline, here), (&models, there)] {
                let _ = std::fs::remove_dir_all(dir);
                std::fs::create_dir_all(dir).unwrap();
                for file in files {
                    std::fs::write(dir.join(file), b"").unwrap();
                }
            }
            check_startup_plugins(&[streamline.clone(), models.clone()], frame_generation)
        };
        let upscaling = ["sl.common.dll", "sl.dlss.dll", "sl.dlss_d.dll"];
        let generation = ["sl.common.dll", "sl.dlss_g.dll", "sl.reflex.dll", "sl.pcl.dll"];
        let all = [upscaling.as_slice(), generation.as_slice()].concat();

        assert_eq!(check(&all, &[], true), Ok(vec![]));
        assert_eq!(check(&upscaling, &[], false), Ok(vec![]));
        assert_eq!(check(&["sl.common.dll"], &["sl.dlss.dll", "sl.dlss_d.dll"], false), Ok(vec![]));

        assert!(check(&["sl.dlss.dll"], &[], false).unwrap_err().contains("no sl.common.dll"));
        assert!(check(&["sl.common.dll", "sl.dlss_d.dll"], &[], false).unwrap_err().contains("no sl.dlss.dll"));
        assert!(check(&["sl.common.dll", "sl.dlss_g.dll"], &[], true).unwrap_err().contains("no sl.reflex.dll"));

        let named = |found: Result<Vec<String>, String>, file: &str| {
            let absent = found.unwrap();
            assert_eq!(absent.len(), 1, "{absent:?}");
            assert!(absent[0].contains(file), "{absent:?}");
        };
        named(check(&["sl.common.dll", "sl.dlss.dll"], &[], false), "no sl.dlss_d.dll");
        let refused = |here: &[&str]| -> Vec<String> {
            check(here, &["nvngx_dlssd.dll"], false).unwrap().into_iter().filter(|why| names_ray_reconstruction(why)).collect()
        };
        assert_eq!(refused(&["sl.common.dll", "sl.dlss.dll"]).len(), 1, "the model without its plugin gives no Ray Reconstruction");
        assert!(refused(&upscaling).is_empty());
        for frame_generation in [false, true] {
            assert!(features_to_load(frame_generation).contains(&abi::FEATURE_DLSS_RR));
        }
        named(check(&generation, &[], true), "no sl.dlss.dll");
        named(check(&all.iter().copied().filter(|f| *f != "sl.pcl.dll").collect::<Vec<_>>(), &[], true), "no sl.pcl.dll");

        let _ = check(&["sl.common.dll", "nvngx_dlss.dll"], &["nvngx_dlssd.dll"], false);
        let dirs = [streamline.clone(), models.clone()];
        assert_eq!(model_file(&dirs, SUPER_RESOLUTION_MODEL), Some(streamline.join("nvngx_dlss.dll")));
        assert_eq!(model_file(&dirs, RAY_RECONSTRUCTION_MODEL), Some(models.join("nvngx_dlssd.dll")));
        assert_eq!(model_file(&dirs[..1], RAY_RECONSTRUCTION_MODEL), None);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn an_upscale_takes_its_simulation_s_frame_once_and_a_number_of_its_own_after() {
        let (last, unpaced) = (AtomicU64::new(0), AtomicU32::new(0));
        assert_eq!(upscale_index(41, &last, &unpaced), index(41));
        assert_eq!(upscale_index(41, &last, &unpaced), 0x8000_0001);
        assert_eq!(upscale_index(42, &last, &unpaced), index(42));
        assert_eq!(upscale_index(0, &last, &unpaced), 0x8000_0002);
        unpaced.store(0x7fff_ffff, Release);
        assert_eq!(upscale_index(0, &last, &unpaced), 0x8000_0000);
    }

    #[test]
    fn should_lock_step_down_stays_open_when_fallback_newly_unlocks_ada_mfg() {
        assert!(!should_lock_step_down(false, true, false));
        assert!(!should_lock_step_down(false, false, true));
        assert!(should_lock_step_down(true, true, false));
        assert!(should_lock_step_down(false, false, false));
    }
}
