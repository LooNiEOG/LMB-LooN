//! Experimental DLSS 5 neural rendering over DLSS's upscaled picture, off unless `LARP_DLSS_NR` opts in.
//! A missing `nvngx_dlssnr.dll`, an unsupported GPU or an old driver turns it off for the run with a warning.

mod open_nr;

mod present;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PresentRoute {
    Upscale,
    Direct,
    Signed,
}

static PRESENT_ROUTE: OnceLock<PresentRoute> = OnceLock::new();

fn native_blackwell_present(arch: crate::mfg::Arch, wine: bool, feature: Option<u32>) -> bool {
    !wine && arch == crate::mfg::Arch::Blackwell && matches!(feature, None | Some(18))
}

// Choose once on the first DLSS dispatch, before collecting FG inputs.
// Blackwell uses the signed NGX presentation route; Ada's existing direct
// route and all other routes retain their previous selection rules.
pub(crate) fn choose_route(ngx: &Ngx) {
    let Some(s) = settings() else { return };
    PRESENT_ROUTE.get_or_init(|| {
        if native_blackwell_present(crate::mfg::arch(), crate::host::on_wine(), s.feature) {
            tracing::info!("LMB_NATIVE_NR selected signed Blackwell presentation route");
            return PresentRoute::Signed;
        }
        if s.build != "fp16" || s.feature.is_some() || crate::host::on_wine()
            || crate::mfg::arch() != crate::mfg::Arch::Ada
        {
            return PresentRoute::Upscale;
        }
        let caps = {
            let _held = crate::dlss::lock();
            query_capabilities(ngx)
        };
        let direct = open_nr::eligible(s, caps);
        tracing::info!(direct, "LMB_NATIVE_NR selected presentation route");
        if direct { PresentRoute::Direct } else { PresentRoute::Upscale }
    });
}

fn present_selected() -> bool {
    matches!(PRESENT_ROUTE.get(), Some(PresentRoute::Direct | PresentRoute::Signed))
}

fn signed_present_selected() -> bool {
    PRESENT_ROUTE.get() == Some(&PresentRoute::Signed)
}

pub(crate) fn present_wanted() -> bool {
    on() && present_selected()
}

pub(crate) fn upscale_wanted() -> bool {
    on() && !present_selected()
}

pub(crate) use present::picture_for_present;

use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use crate::barriers::{
    ACCESS_COPY_DEST, ACCESS_COPY_SOURCE, ACCESS_SHADER_RESOURCE, LAYOUT_COMMON,
    LAYOUT_UNORDERED_ACCESS,
};
use crate::dlss::{Map, Ngx, Params, result_text, succeeded};
use crate::host::HostList;

const FIRST: [u32; 6] = [0; 6];
const DLL_NAME: &str = "nvngx_dlssnr.dll";
const LATEWARP_FEATURE_ID: u32 = 15;

#[derive(Clone, Debug, PartialEq)]
struct Settings {
    intensity: f32,
    structure: f32,
    tone: f32,
    skin: f32,
    model: i32,
    preset: u32,
    auto_mask: bool,
    build: String,
    build_named: bool,
    feature: Option<u32>,
}

fn parse_enabled(value: Option<&str>) -> bool {
    value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

fn parse_preset(value: Option<&str>) -> u32 {
    match value.unwrap_or_default().trim().to_ascii_lowercase().as_str() {
        "a" | "1" => 1,
        "" | "b" | "2" | "default" => 2,
        _ => 2,
    }
}

fn parse_model(value: Option<&str>) -> i32 {
    match value.unwrap_or_default().trim().to_ascii_lowercase().as_str() {
        "0" | "a" => 0,
        "1" | "b" => 1,
        "2" | "c" => 2,
        other => other.parse::<i32>().unwrap_or(2).clamp(0, 2),
    }
}

fn parse_auto_mask(value: Option<&str>) -> bool {
    match value.unwrap_or_default().trim().to_ascii_lowercase().as_str() {
        "0" | "off" | "false" | "no" => false,
        "1" | "on" | "true" | "yes" | "" => true,
        other => !matches!(other.parse::<i32>(), Ok(0)),
    }
}

#[doc(hidden)]
pub fn resolve_build(value: Option<&str>, arch: crate::mfg::Arch) -> String {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("fp16") => "fp16".to_owned(),
        Some("fp8") => "fp8".to_owned(),
        Some("standard" | "std") => "standard".to_owned(),
        None | Some("" | "auto" | "default") => match arch {
            crate::mfg::Arch::Ada | crate::mfg::Arch::AmpereTuring => "fp16".to_owned(),
            crate::mfg::Arch::Blackwell | crate::mfg::Arch::Other => "standard".to_owned(),
        },
        Some(_) => "standard".to_owned(),
    }
}

fn parse_build(value: Option<&str>) -> String {
    resolve_build(value, crate::mfg::arch())
}

fn build_named(value: Option<&str>) -> bool {
    value
        .map(str::trim)
        .is_some_and(|v| !v.is_empty() && !v.eq_ignore_ascii_case("auto") && !v.eq_ignore_ascii_case("default"))
}

fn build_folders(build: &str, named: bool, blackwell: bool) -> Vec<&str> {
    if build == "fp8" {
        vec!["fp8", "standard"]
    } else if named || blackwell {
        vec![build]
    } else if build == "fp16" {
        vec!["fp16", "standard"]
    } else {
        vec![build, "fp16"]
    }
}

fn number<T: std::str::FromStr>(name: &str, default: T) -> T {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

fn settings() -> Option<&'static Settings> {
    static S: OnceLock<Option<Settings>> = OnceLock::new();
    S.get_or_init(|| {
        if !parse_enabled(std::env::var("LARP_DLSS_NR").ok().as_deref()) {
            return None;
        }
        let preset_raw = std::env::var("LARP_DLSS_NR_PRESET")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .or_else(|| std::env::var("LARP_DLSS_NR_NETWORK").ok());
        let s = Settings {
            intensity: number("LARP_DLSS_NR_INTENSITY", 0.09f32).clamp(0.0, 1.0),
            structure: number("LARP_DLSS_NR_STRUCTURE", 0.26f32).clamp(0.0, 1.0),
            tone: number("LARP_DLSS_NR_TONE", 0.16f32).clamp(0.0, 1.0),
            skin: number("LARP_DLSS_NR_SKIN", 0.18f32).clamp(0.0, 1.0),
            model: parse_model(std::env::var("LARP_DLSS_NR_MODEL").ok().as_deref()),
            preset: parse_preset(preset_raw.as_deref()),
            auto_mask: parse_auto_mask(std::env::var("LARP_DLSS_NR_AUTOMASK").ok().as_deref()),
            build: parse_build(std::env::var("LARP_DLSS_NR_BUILD").ok().as_deref()),
            build_named: build_named(std::env::var("LARP_DLSS_NR_BUILD").ok().as_deref()),
            feature: std::env::var("LARP_DLSS_NR_FEATURE").ok().and_then(|v| v.trim().parse().ok()),
        };
        tracing::info!(
            intensity = s.intensity,
            structure = s.structure,
            tone = s.tone,
            skin = s.skin,
            model = s.model,
            preset = if s.preset == 1 { "A" } else { "B" },
            auto_mask = s.auto_mask,
            build = %s.build,
            "DLSS 5 neural rendering (experimental): enabled (LARP_DLSS_NR); initialized on first DLSS frame"
        );
        Some(s)
    })
    .as_ref()
}

/// Whether DLSS 5 neural rendering was requested at startup.
#[inline]
pub fn wanted() -> bool {
    settings().is_some()
}

fn find_dll_dir(
    explicit: Option<&Path>,
    dlss_path: Option<&Path>,
    exe_dir: Option<&Path>,
    builds: &[&str],
) -> Option<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Some(p) = explicit.filter(|p| !p.as_os_str().is_empty()) {
        if p.file_name().is_some_and(|n| n.eq_ignore_ascii_case(DLL_NAME)) {
            if let Some(parent) = p.parent() {
                dirs.push(parent.to_path_buf());
            }
        } else {
            dirs.push(p.to_path_buf());
        }
    }
    if let Some(dir) = exe_dir {
        // A native install runs from its root, with the runtimes under `bin`.
        for dir in [dir.to_path_buf(), dir.join("bin")] {
            for build in builds {
                dirs.push(dir.join("dlssnr").join(build));
            }
            dirs.push(dir.join("dlssnr"));
        }
        if let Some(root) = dir.parent() {
            for build in builds {
                dirs.push(root.join("dlssnr").join(build));
            }
            dirs.push(root.join("dlssnr"));
        }
    }
    if let Some(p) = dlss_path.filter(|p| !p.as_os_str().is_empty()) {
        dirs.push(p.to_path_buf());
    }
    if let Some(dir) = exe_dir {
        dirs.push(dir.join("dlss"));
        dirs.push(dir.to_path_buf());
    }
    dirs.into_iter().find(|dir| dir.join(DLL_NAME).is_file())
}

fn probed_builds(s: &Settings) -> Vec<&str> {
    let blackwell = crate::host::host_if_initialized().is_some_and(crate::host::Host::is_nvidia_blackwell)
        || matches!(crate::mfg::arch(), crate::mfg::Arch::Blackwell);
    build_folders(&s.build, s.build_named, blackwell)
}

fn explicit_dir(path: Option<std::ffi::OsString>, dir: Option<std::ffi::OsString>) -> Option<PathBuf> {
    [path, dir].into_iter().flatten().find(|v| !v.is_empty()).map(PathBuf::from)
}

pub(crate) fn ngx_dir() -> Option<&'static PathBuf> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    let s = settings()?;
    DIR.get_or_init(|| {
        let explicit = explicit_dir(std::env::var_os("LARP_DLSS_NR_PATH"), std::env::var_os("LARP_DLSS_NR_DIR"));
        let dlss_path = std::env::var("LARP_DLSS_PATH").ok().map(PathBuf::from);
        let exe_dir = std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf));
        let found = find_dll_dir(explicit.as_deref(), dlss_path.as_deref(), exe_dir.as_deref(), &probed_builds(s));
        if let Some(dir) = &found {
            tracing::info!(dir = %dir.display(), "DLSS 5 neural rendering: model folder");
        }
        found
    })
    .as_ref()
}

fn feature_candidates(found: u32, explicit: Option<u32>, latewarp_available: bool) -> Vec<u32> {
    if found != 0 {
        return vec![found];
    }
    if let Some(f) = explicit {
        return vec![f];
    }
    // NVSDK_NGX_Feature_Reserved18 (18) is DLSS 5 Neural Rendering; probe it first.
    if latewarp_available {
        vec![18, 14, 16, 17]
    } else {
        vec![18, 14, 16, 17, LATEWARP_FEATURE_ID]
    }
}

static LIVE: [AtomicU32; 6] = [const { AtomicU32::new(UNSET) }; 6];
const UNSET: u32 = u32::MAX;

/// Updates a live DLSS 5 parameter (`field`: 0 intensity, 1 structure, 2 tone, 3 characters, 4 look, 5 auto mask).
pub fn ask(field: u8, value: Option<f64>) {
    let Some(slot) = LIVE.get(usize::from(field)) else { return };
    let v = value.map(|v| v as f32).filter(|v| v.is_finite());
    slot.store(v.map_or(UNSET, f32::to_bits), Relaxed);
}

fn live(field: usize, start: f32) -> f32 {
    match LIVE[field].load(Relaxed) {
        UNSET => start,
        bits => f32::from_bits(bits),
    }
}

pub(crate) fn on() -> bool {
    settings().is_some() && GIVEN_UP.get().is_none()
}

static GIVEN_UP: OnceLock<String> = OnceLock::new();

fn give_up(why: String) {
    if GIVEN_UP.set(why.clone()).is_ok() {
        tracing::warn!("DLSS 5 neural rendering: off for this run: {why}");
    }
}

static FEATURE: AtomicU32 = AtomicU32::new(0);
static RUNS: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy)]
enum Backend {
    Signed,
    Direct(&'static open_nr::Session),
}

impl Backend {
    fn direct(self) -> bool {
        matches!(self, Self::Direct(_))
    }
}

struct Feature {
    handle: usize,
    params: usize,
    output: [u32; 2],
    backend: Backend,
    // Direct feature creation is recorded on a graphics list. Do not
    // evaluate until that list has been submitted to the graphics queue.
    submitted: AtomicBool,
    fresh: AtomicBool,
}

impl Drop for Feature {
    fn drop(&mut self) {
        let Some(ngx) = crate::dlss::ngx() else { return };
        let _held = crate::dlss::lock();
        // SAFETY: handle and params came from NGX and no in-flight list references them.
        unsafe {
            if self.handle != 0 {
                match self.backend {
                    Backend::Signed => (ngx.release)(self.handle as *mut c_void),
                    Backend::Direct(session) => session.release(self.handle as *mut c_void),
                };
            }
            if self.params != 0 {
                (ngx.destroy)(self.params as *mut Params);
            }
        }
    }
}

static MADE: Mutex<Option<Arc<Feature>>> = Mutex::new(None);
static COPY: Mutex<Option<ID3D12Resource>> = Mutex::new(None);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Capabilities {
    available: Option<i32>,
    needs_newer_driver: Option<i32>,
    init_result: Option<i32>,
    latewarp_available: bool,
}

fn query_capabilities(ngx: &Ngx) -> Capabilities {
    let mut caps = std::ptr::null_mut();
    // SAFETY: NGX capability export writes the allocated parameter map pointer.
    if !succeeded(unsafe { (ngx.capability)(&mut caps) }) || caps.is_null() {
        return Capabilities::default();
    }
    let map = Map { params: caps, layout: ngx.layout };
    let info = Capabilities {
        available: map.get_i32(c"DLSSNR.Available"),
        needs_newer_driver: map.get_i32(c"DLSSNR.NeedsUpdatedDriver"),
        init_result: map.get_i32(c"DLSSNR.FeatureInitResult"),
        latewarp_available: map.get_i32(c"Latewarp.Available").is_some_and(|v| v != 0),
    };
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        let init_hex = info.init_result.map(|v| result_text(v as u32));
        tracing::info!(
            available = ?info.available,
            needs_newer_driver = ?info.needs_newer_driver,
            init_result = ?info.init_result,
            init_result_text = ?init_hex,
            model_dir = ?ngx_dir().map(|p| p.display().to_string()),
            latewarp_available = info.latewarp_available,
            "DLSS 5 neural rendering: NGX capability report"
        );
    }
    // SAFETY: capability map owned by caller.
    unsafe { (ngx.destroy)(caps) };
    info
}

fn capability_block_reason(caps: Capabilities, explicit_feature: bool) -> Option<String> {
    if caps.needs_newer_driver.is_some_and(|v| v != 0) {
        return Some("NVIDIA driver update required for DLSS 5 neural rendering".to_owned());
    }
    if caps.available == Some(0) {
        const NGX_FEATURE_NOT_FOUND: i32 = 0xBAD0_0004u32 as i32;
        let detail = caps.init_result.map_or_else(
            || "none".to_owned(),
            |code| format!("{code} / {}", result_text(code as u32)),
        );
        let hint = if caps.init_result == Some(NGX_FEATURE_NOT_FOUND) {
            r" — NGX did not load nvngx_dlssnr.dll (verify a signed NVIDIA Blackwell nvngx_dlssnr.dll is in bin\dlssnr\ or bin\dlssnr\standard\; unsigned community openNR builds are rejected by signed NGX)"
        } else {
            ""
        };
        return Some(format!(
            "NGX reports DLSS 5 neural rendering unavailable on this GPU/driver (init_result={detail}{hint})"
        ));
    }
    if caps.available.is_none() && !explicit_feature {
        return Some(
            "NGX does not report DLSS 5 neural rendering support on this GPU/driver (LARP_DLSS_NR_FEATURE names a feature to try)"
                .to_owned(),
        );
    }
    None
}

fn make(ngx: &Ngx, s: &Settings, host: &crate::host::Host, list: &HostList, output: [u32; 2]) -> Option<Feature> {
    let caps = {
        let _held = crate::dlss::lock();
        query_capabilities(ngx)
    };
    let backend = if let Some(reason) = capability_block_reason(caps, s.feature.is_some()) {
        if !present_selected() || !open_nr::eligible(s, caps) {
            give_up(reason);
            return None;
        }
        // Session initialization acquires its own NGX lock. No outer lock.
        match open_nr::session(ngx, host) {
            Ok(session) => Backend::Direct(session),
            Err(why) => {
                give_up(format!("openNR: {why}"));
                return None;
            }
        }
    } else {
        Backend::Signed
    };
    let tries = if backend.direct() {
        vec![18]
    } else {
        feature_candidates(FEATURE.load(Relaxed), s.feature, caps.latewarp_available)
    };
    let mut last = 0;
    let raw = list.list().as_raw();
    for feature in tries {
        let held = crate::dlss::lock();
        let mut params = std::ptr::null_mut();
        // SAFETY: the core owns every parameter map, including direct NR's.
        let result = unsafe {
            if backend.direct() { (ngx.capability)(&mut params) } else { (ngx.allocate)(&mut params) }
        };
        if !succeeded(result) || params.is_null() {
            give_up(format!("NGX parameter map allocation failed ({})", result_text(result)));
            return None;
        }
        let map = Map { params, layout: ngx.layout };
        if backend.direct() && (
            map.get_i32(c"DLSSNR.NeedsUpdatedDriver") != Some(0)
            || map.get_i32(c"DLSSNR.FeatureInitResult") == Some(0xBAD0_000Cu32 as i32)
        ) {
            // SAFETY: no feature was created from this map yet.
            unsafe { (ngx.destroy)(params) };
            give_up("openNR feature map no longer confirms a current driver".into());
            return None;
        }
        map.set_u32(c"CreationNodeMask", 1);
        map.set_u32(c"VisibilityNodeMask", 1);
        map.set_u32(c"Width", output[0]);
        map.set_u32(c"Height", output[1]);
        map.set_u32(c"DLSSNR.Width", output[0]);
        map.set_u32(c"DLSSNR.Height", output[1]);
        if backend.direct() {
            // Same Feature 18 creation keys and unsigned overloads as the
            // upstream direct runtime. All optional UI inputs are absent.
            map.set_u32(c"DLSSNR.Enabled", 1);
            map.set_u32(c"DLSSNR.Hint.Render.Preset", s.preset);
            map.set_u32(c"DLSSNR.UICorrection", 1);
            for name in [c"DLSSNR.ControlMask", c"DLSSNR.UI", c"DLSSNR.UIAlpha", c"DLSSNR.Backbuffer"] {
                map.set_resource(name, std::ptr::null_mut());
            }
            for name in [
                c"DLSSNR.UISubrectBaseX", c"DLSSNR.UISubrectBaseY", c"DLSSNR.UISubrectWidth", c"DLSSNR.UISubrectHeight",
                c"DLSSNR.UIAlphaSubrectBaseX", c"DLSSNR.UIAlphaSubrectBaseY", c"DLSSNR.UIAlphaSubrectWidth", c"DLSSNR.UIAlphaSubrectHeight",
                c"DLSSNR.BackbufferSubrectBaseX", c"DLSSNR.BackbufferSubrectBaseY", c"DLSSNR.BackbufferSubrectWidth", c"DLSSNR.BackbufferSubrectHeight",
            ] {
                map.set_u32(name, 0);
            }
            tune(&map, s, true);
        } else {
            map.set_i32(c"DLSSNR.Hint.Render.Preset", s.preset as i32);
        }
        map.set_i32(c"FreeMemOnReleaseFeature", 1);
        let mut handle = std::ptr::null_mut();
        // SAFETY: open host list, valid parameter map, and out pointer under NGX lock.
        let result = list.foreign(|| unsafe {
            match backend {
                Backend::Signed => (ngx.create)(raw, feature as i32, params, &mut handle),
                Backend::Direct(session) => session.create(raw, params, &mut handle),
            }
        });
        if succeeded(result) && !handle.is_null() {
            if FEATURE.swap(feature, Relaxed) != feature {
                tracing::info!(
                    feature,
                    output = format_args!("{}x{}", output[0], output[1]),
                    "DLSS 5 neural rendering: feature created"
                );
            }
            return Some(Feature {
                handle: handle as usize,
                params: params as usize,
                output,
                backend,
                submitted: AtomicBool::new(!backend.direct()),
                fresh: AtomicBool::new(backend.direct()),
            });
        }
        last = result;
        if backend.direct() {
            // A failed direct creation may still have recorded work or
            // returned a handle. Retire its resources with the list.
            drop(held);
            list.hold(Box::new(Feature {
                handle: handle as usize, params: params as usize, output, backend,
                submitted: AtomicBool::new(false), fresh: AtomicBool::new(false),
            }));
            break;
        }
        // SAFETY: parameter map from `allocate`.
        unsafe { (ngx.destroy)(params) };
    }
    give_up(format!(
        "NGX refused DLSS-NR feature creation (last {}); check GPU/driver support and {DLL_NAME} build ({})",
        result_text(last),
        s.build
    ));
    None
}

fn tune(map: &Map, s: &Settings, direct: bool) {
    let auto_mask = live(5, if s.auto_mask { 1.0 } else { 0.0 }) >= 0.5;
    map.set_f32(c"DLSSNR.Intensity", live(0, s.intensity).clamp(0.0, 1.0));
    map.set_f32(c"DLSSNR.LocalStructureStrength", live(1, s.structure).clamp(0.0, 1.0));
    map.set_f32(c"DLSSNR.LocalToneStrength", live(2, s.tone).clamp(0.0, 1.0));
    map.set_f32(
        c"DLSSNR.SkinStructureStrength",
        if auto_mask { live(3, s.skin).clamp(0.0, 1.0) } else { 0.0 },
    );
    let style = (live(4, s.model as f32).round() as i32).clamp(0, 2);
    if direct {
        map.set_u32(c"DLSSNR.Style", style as u32);
        map.set_u32(c"DLSSNR.UseAutoMask", u32::from(auto_mask));
    } else {
        map.set_i32(c"DLSSNR.Style", style);
        map.set_i32(c"DLSSNR.UseAutoMask", i32::from(auto_mask));
    }
}

fn copy_for(device: &ID3D12Device, desc: &D3D12_RESOURCE_DESC) -> Option<ID3D12Resource> {
    let mut slot = COPY.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(c) = slot.as_ref() {
        // SAFETY: live D3D12 resource.
        let d = unsafe { c.GetDesc() };
        if (d.Width, d.Height, d.Format) == (desc.Width, desc.Height, desc.Format) {
            return Some(c.clone());
        }
    }
    let made_desc = D3D12_RESOURCE_DESC {
        MipLevels: 1,
        Alignment: 0,
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_NONE,
        ..*desc
    };
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain committed texture creation in COMMON state.
    let result = unsafe {
        device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &made_desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut made,
        )
    };
    let made = match (result, made) {
        (Ok(()), Some(t)) => t,
        (result, _) => {
            give_up(format!("color copy allocation failed ({}x{}: {result:?})", desc.Width, desc.Height));
            return None;
        }
    };
    crate::hostmem::committed(crate::hostmem::Pool::Sharpen, &heap, &made);
    crate::residency::set_resource(device, &made, crate::residency::Priority::Critical);
    *slot = Some(made.clone());
    Some(made)
}

pub(crate) struct Frame {
    pub output: *mut c_void,
    pub depth: *mut c_void,
    pub vectors: *mut c_void,
    pub render: [u32; 2],
    pub upscale: [u32; 2],
    pub vectors_scale: [f32; 2],
    pub jitter: [f32; 2],
    pub reset: bool,
    pub depth_inverted: bool,
}

pub(crate) fn record(list: &HostList, state: &mut crate::draw::State, ngx: &Ngx, frame: &Frame) {
    let Some(s) = settings() else { return };
    if GIVEN_UP.get().is_some() {
        return;
    }
    if ngx_dir().is_none() {
        give_up(format!(
            "{DLL_NAME} not found (expected in LARP_DLSS_NR_PATH, LARP_DLSS_NR_DIR, bin\\dlssnr\\{}, bin\\dlssnr, LARP_DLSS_PATH or bin\\dlss)",
            probed_builds(s).join(", bin\\dlssnr\\")
        ));
        return;
    }
    if frame.output.is_null()
        || frame.depth.is_null()
        || frame.vectors.is_null()
        || frame.render[0] == 0
        || frame.render[1] == 0
    {
        return;
    }
    let Some(host) = crate::host::host() else { return };
    // SAFETY: device health query.
    if unsafe { host.device.GetDeviceRemovedReason() }.is_err() {
        return;
    }
    // SAFETY: host texture of the title's output, alive through this call.
    let Some(output) = (unsafe { ID3D12Resource::from_raw_borrowed(&frame.output) }) else { return };
    // SAFETY: live D3D12 resource.
    let desc = unsafe { output.GetDesc() };
    let size = [desc.Width as u32, desc.Height];
    if size[0] == 0 || size[1] == 0 {
        return;
    }
    let raw = list.list().as_raw();
    let cached = MADE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .filter(|f| f.output == size)
        .cloned();
    let feature = if let Some(f) = cached {
        f
    } else {
        let made = make(ngx, s, host, list, size);
        state.after_foreign(list);
        let Some(made) = made else { return };
        let made = Arc::new(made);
        let old = MADE.lock().unwrap_or_else(|e| e.into_inner()).replace(made.clone());
        if let Some(old) = old {
            list.hold(Box::new(old));
        }
        if made.backend.direct() {
            // Keep the new feature live on the creating list. Later
            // evaluations may be recorded once that list is submitted and
            // will execute in graphics queue order.
            list.hold(Box::new(made.clone()));
            list.after_signal(move |fence| {
                if fence.queue == crate::queues::GRAPHICS && fence.value != u64::MAX {
                    made.submitted.store(true, std::sync::atomic::Ordering::Release);
                } else {
                    give_up("openNR creation was not submitted to the graphics queue".into());
                }
            });
            return;
        }
        made
    };
    if feature.backend.direct() {
        if let Err(why) = open_nr::guard(host) {
            give_up(format!("openNR: {why}"));
            return;
        }
        if !feature.submitted.load(std::sync::atomic::Ordering::Acquire) {
            return;
        }
    }
    let Some(copy) = copy_for(&host.device, &desc) else { return };
    let location = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: borrowed pointer not released by D3D12_TEXTURE_COPY_LOCATION.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
    };
    let [output_there, output_back] =
        crate::barriers::around(output, FIRST, LAYOUT_UNORDERED_ACCESS, ACCESS_COPY_SOURCE);
    let [copy_there, copy_back] =
        crate::barriers::around(&copy, FIRST, LAYOUT_COMMON, ACCESS_COPY_DEST);
    let [read_there, read_back] =
        crate::barriers::around(&copy, FIRST, LAYOUT_COMMON, ACCESS_SHADER_RESOURCE);
    crate::cardzones::own(list, "layer: DLSS 5 neural rendering");
    let l = list.list();
    // SAFETY: open command list; output and copy remain live until list execution finishes.
    unsafe {
        crate::barriers::record_textures_q(l, &[output_there, copy_there], list.is_compute());
        l.CopyTextureRegion(&location(&copy), 0, 0, 0, &location(output), None);
        crate::barriers::record_textures_q(l, &[output_back, copy_back], list.is_compute());
        crate::barriers::record_textures_q(l, &[read_there], list.is_compute());
    }
    let map = Map { params: feature.params as *mut Params, layout: ngx.layout };
    let result = {
        let _held = crate::dlss::lock();
        map.set_resource(c"DLSSNR.Color", copy.as_raw());
        map.set_resource(c"DLSSNR.Output", frame.output);
        map.set_resource(c"DLSSNR.MVec", frame.vectors);
        map.set_resource(c"DLSSNR.Depth", frame.depth);
        for (name, [x, y, w, h]) in [
            ("Color", [0, 0, size[0], size[1]]),
            ("Output", [0, 0, size[0], size[1]]),
            ("MVec", [0, 0, frame.render[0], frame.render[1]]),
            ("Depth", [0, 0, frame.render[0], frame.render[1]]),
        ] {
            let key = |part: &str| {
                std::ffi::CString::new(format!("DLSSNR.{name}Subrect{part}")).unwrap_or_default()
            };
            map.set_u32(&key("BaseX"), x);
            map.set_u32(&key("BaseY"), y);
            map.set_u32(&key("Width"), w);
            map.set_u32(&key("Height"), h);
        }
        let scale = |v: f32| if v == 0.0 { 1.0 } else { v };
        map.set_f32(c"DLSSNR.MVecScaleX", scale(frame.vectors_scale[0]));
        map.set_f32(c"DLSSNR.MVecScaleY", scale(frame.vectors_scale[1]));
        map.set_f32(c"Jitter.Offset.X", frame.jitter[0]);
        map.set_f32(c"Jitter.Offset.Y", frame.jitter[1]);
        if feature.backend.direct() {
            let reset = feature.fresh.swap(false, Relaxed) || frame.reset;
            map.set_u32(c"DLSSNR.Reset", u32::from(reset));
            map.set_u32(c"DLSSNR.DepthInverted", u32::from(frame.depth_inverted));
            map.set_u32(c"DLSSNR.Enabled", 1);
            map.set_u32(c"DLSSNR.Width", size[0]);
            map.set_u32(c"DLSSNR.Height", size[1]);
        } else {
            map.set_i32(c"DLSSNR.Reset", i32::from(frame.reset));
            map.set_i32(c"DLSSNR.DepthInverted", i32::from(frame.depth_inverted));
            map.set_i32(c"DLSSNR.Enabled", 1);
        }
        tune(&map, s, feature.backend.direct());
        // SAFETY: open host list, live feature, and parameter map under NGX lock.
        list.foreign(|| unsafe {
            match feature.backend {
                Backend::Signed => (ngx.evaluate)(raw, feature.handle as *const c_void, map.params, std::ptr::null()),
                Backend::Direct(session) => session.evaluate(raw, feature.handle as *const c_void, map.params),
            }
        })
    };
    crate::barriers::record_textures_q(l, &[read_back], list.is_compute());
    list.keep(&copy);
    let feature_direct = feature.backend.direct();
    list.hold(Box::new(feature));
    state.after_foreign(list);
    if succeeded(result) {
        let n = RUNS.fetch_add(1, Relaxed);
        if n == 0 {
            tracing::info!(
                output = format_args!("{}x{}", size[0], size[1]),
                upscale = format_args!("{}x{}", frame.upscale[0], frame.upscale[1]),
                render = format_args!("{}x{}", frame.render[0], frame.render[1]),
                direct = feature_direct,
                "DLSS 5 neural rendering: first frame evaluated"
            );
        }
    } else {
        give_up(format!("evaluation failed ({})", result_text(result)));
    }
}

/// Retires any cached DLSS 5 feature and scratch copy once in-flight
/// submissions finish (called when the last upscaler context is destroyed).
pub(crate) fn clear() {
    if present_selected() {
        present::invalidate();
    }
    let old = MADE.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some(old) = old {
        crate::host::retire(old);
    }
    let copy = COPY.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some(copy) = copy {
        crate::host::retire(copy);
    }
}

/// Status string for diagnostics and settings UI.
pub fn status() -> String {
    if settings().is_none() {
        return "Off (experimental): enable DLSS 5 Neural Rendering and restart to use.".to_owned();
    }
    match GIVEN_UP.get() {
        Some(why) => format!("DLSS 5 neural rendering is off: {why}."),
        None if RUNS.load(Relaxed) > 0 => "DLSS 5 neural rendering active.".to_owned(),
        None => "DLSS 5 neural rendering armed; waiting for first DLSS frame.".to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_native_install_finds_the_model_under_its_bin_folder() {
        let root = std::env::temp_dir().join(format!("larp-nr-native-{}", std::process::id()));
        let model = root.join("bin").join("dlssnr").join("fp16");
        std::fs::create_dir_all(&model).unwrap();
        std::fs::write(model.join(DLL_NAME), []).unwrap();
        let found = find_dll_dir(None, None, Some(&root), &["fp16", "standard"]);
        std::fs::remove_dir_all(&root).unwrap();
        assert_eq!(found, Some(model));
    }

    const PROBE_CHILD: &str = "LARP_NR_TEST_PROBE_CHILD";

    #[test]
    fn finding_the_model_folder_leaves_the_host_unmade() {
        let name = "nr::tests::finding_the_model_folder_leaves_the_host_unmade";
        if std::env::var_os(PROBE_CHILD).is_some() {
            assert!(wanted());
            let _ = ngx_dir();
            assert!(!crate::host::host_started(), "the model folder probe made the D3D12 host");
            return;
        }
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name, "--nocapture", "--test-threads", "1"])
            .env(PROBE_CHILD, "1")
            .env("LARP_DLSS_NR", "1")
            .env_remove("LARP_DLSS_NR_BUILD")
            .env_remove("LARP_DLSS_NR_PATH")
            .env_remove("LARP_DLSS_NR_DIR")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed"),
            "{}\n{stdout}\n{}",
            output.status,
            String::from_utf8_lossy(&output.stderr),
        );
    }

    #[test]
    fn signed_presentation_is_native_blackwell_feature_18_only() {
        use crate::mfg::Arch;
        assert!(native_blackwell_present(Arch::Blackwell, false, None));
        assert!(native_blackwell_present(Arch::Blackwell, false, Some(18)));
        assert!(!native_blackwell_present(Arch::Blackwell, true, None));
        assert!(!native_blackwell_present(Arch::Blackwell, false, Some(15)));
        for arch in [Arch::Ada, Arch::AmpereTuring, Arch::Other] {
            assert!(!native_blackwell_present(arch, false, None));
        }
    }

    #[test]
    fn strict_opt_in_and_option_parsing() {
        assert!(!parse_enabled(None));
        assert!(!parse_enabled(Some("")));
        assert!(!parse_enabled(Some("0")));
        assert!(!parse_enabled(Some("off")));
        assert!(!parse_enabled(Some("false")));
        for v in ["1", "on", "ON", "true", "True", "yes"] {
            assert!(parse_enabled(Some(v)), "{v}");
        }
        assert_eq!(parse_preset(None), 2);
        assert_eq!(parse_preset(Some("b")), 2);
        assert_eq!(parse_preset(Some("A")), 1);
        assert_eq!(parse_preset(Some("1")), 1);
        assert_eq!(parse_model(None), 2);
        assert_eq!(parse_model(Some("a")), 0);
        assert_eq!(parse_model(Some("B")), 1);
        assert_eq!(parse_model(Some("c")), 2);
        assert_eq!(parse_model(Some("0")), 0);
        assert_eq!(parse_model(Some("9")), 2);
        assert!(parse_auto_mask(None));
        assert!(parse_auto_mask(Some("on")));
        assert!(parse_auto_mask(Some("1")));
        assert!(!parse_auto_mask(Some("off")));
        assert!(!parse_auto_mask(Some("0")));
        assert_eq!(resolve_build(None, crate::mfg::Arch::Ada), "fp16");
        assert_eq!(resolve_build(None, crate::mfg::Arch::AmpereTuring), "fp16");
        assert_eq!(resolve_build(Some(""), crate::mfg::Arch::Ada), "fp16");
        assert_eq!(resolve_build(None, crate::mfg::Arch::Blackwell), "standard");
        assert_eq!(resolve_build(None, crate::mfg::Arch::Other), "standard");
        assert_eq!(resolve_build(Some("standard"), crate::mfg::Arch::Ada), "standard");
        assert_eq!(resolve_build(Some("FP16"), crate::mfg::Arch::Blackwell), "fp16");
        assert_eq!(resolve_build(Some(" fp8 "), crate::mfg::Arch::Ada), "fp8");
        assert_eq!(resolve_build(Some("int4"), crate::mfg::Arch::Ada), "standard");
    }

    #[test]
    fn an_unset_build_also_looks_in_the_fp16_folder_on_cards_before_blackwell() {
        assert!(!build_named(None));
        assert!(!build_named(Some("")));
        assert!(!build_named(Some("  ")));
        assert!(!build_named(Some("auto")));
        assert!(!build_named(Some("default")));
        assert_eq!(build_folders("standard", false, false), ["standard", "fp16"]);
        assert_eq!(build_folders("fp16", false, false), ["fp16", "standard"]);
    }

    #[test]
    fn a_blackwell_card_or_a_named_build_looks_in_its_own_folder_only() {
        assert_eq!(build_folders("standard", false, true), ["standard"]);
        assert!(build_named(Some("standard")));
        assert!(build_named(Some("FP16")));
        assert_eq!(build_folders("standard", true, false), ["standard"]);
        assert_eq!(build_folders("standard", true, true), ["standard"]);
        assert_eq!(build_folders("fp16", true, false), ["fp16"]);
        assert_eq!(build_folders("fp16", true, true), ["fp16"]);
    }

    #[test]
    fn the_fp16_only_install_is_found_when_no_build_is_named_and_not_when_standard_is() {
        let root = std::env::temp_dir().join(format!("larp-nr-fp16-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let fp16 = root.join("dlssnr").join("fp16");
        std::fs::create_dir_all(&fp16).unwrap();
        std::fs::write(fp16.join(DLL_NAME), b"stub").unwrap();
        let unset_before_blackwell = build_folders("standard", false, false);
        assert_eq!(find_dll_dir(None, None, Some(&root), &unset_before_blackwell), Some(fp16.clone()));
        assert_eq!(find_dll_dir(None, None, Some(&root), &build_folders("standard", true, false)), None);
        assert_eq!(find_dll_dir(None, None, Some(&root), &build_folders("standard", false, true)), None);

        let standard = root.join("dlssnr").join("standard");
        std::fs::create_dir_all(&standard).unwrap();
        std::fs::write(standard.join(DLL_NAME), b"stub").unwrap();
        assert_eq!(find_dll_dir(None, None, Some(&root), &unset_before_blackwell), Some(standard));
        let _ = std::fs::remove_dir_all(&root);
    }


    #[test]
    fn the_launcher_nr_folder_and_fp8_build_are_found() {
        let os = |v: &str| Some(std::ffi::OsString::from(v));
        assert_eq!(explicit_dir(os("a"), os("b")), Some(PathBuf::from("a")));
        assert_eq!(explicit_dir(os(""), os("b")), Some(PathBuf::from("b")));
        assert_eq!(explicit_dir(None, os("b")), Some(PathBuf::from("b")));
        assert_eq!(explicit_dir(None, os("")), None);

        let root = std::env::temp_dir().join(format!("larp-nr-fp8-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let fp8 = root.join("dlssnr").join("fp8");
        std::fs::create_dir_all(&fp8).unwrap();
        std::fs::write(fp8.join(DLL_NAME), b"stub").unwrap();
        let build = resolve_build(Some("fp8"), crate::mfg::Arch::Blackwell);
        let folders = build_folders(&build, build_named(Some("fp8")), true);
        assert_eq!(folders, ["fp8", "standard"]);
        assert_eq!(find_dll_dir(None, None, Some(&root), &folders), Some(fp8.clone()));
        let launcher = explicit_dir(None, Some(fp8.clone().into_os_string()));
        assert_eq!(find_dll_dir(launcher.as_deref(), None, None, &folders), Some(fp8));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn feature_probing_avoids_latewarp_collision() {
        assert_eq!(feature_candidates(0, None, true), vec![18, 14, 16, 17]);
        assert_eq!(feature_candidates(0, None, false), vec![18, 14, 16, 17, 15]);
        assert_eq!(feature_candidates(0, Some(16), true), vec![16]);
        assert_eq!(feature_candidates(17, None, true), vec![17]);
    }

    #[test]
    fn capabilities_block_missing_driver_or_unavailable_feature() {
        let ok = Capabilities {
            available: Some(1),
            needs_newer_driver: Some(0),
            init_result: Some(1),
            latewarp_available: false,
        };
        assert_eq!(capability_block_reason(ok, false), None);

        let old_drv = Capabilities {
            available: Some(1),
            needs_newer_driver: Some(1),
            init_result: None,
            latewarp_available: false,
        };
        assert!(capability_block_reason(old_drv, false).unwrap().contains("driver"));

        let unavail = Capabilities {
            available: Some(0),
            needs_newer_driver: Some(0),
            init_result: Some(-1160773621),
            latewarp_available: false,
        };
        assert!(capability_block_reason(unavail, false).unwrap().contains("unavailable"));

        let not_found = Capabilities {
            available: Some(0),
            needs_newer_driver: Some(0),
            init_result: Some(-1160773628), // 0xBAD00004 NVSDK_NGX_Result_FAIL_FeatureNotFound
            latewarp_available: false,
        };
        let reason = capability_block_reason(not_found, false).unwrap();
        assert!(reason.contains("0xbad00004") || reason.contains("0xBAD00004"), "{reason}");
        assert!(reason.contains("nvngx_dlssnr.dll"), "{reason}");

        let unreported = Capabilities::default();
        assert!(capability_block_reason(unreported, false).unwrap().contains("does not report"));
        assert_eq!(capability_block_reason(unreported, true), None);
    }

    #[test]
    fn dll_discovery_prefers_build_folder_and_handles_missing_cleanly() {
        let root = std::env::temp_dir().join(format!(
            "larp-nr-test-{}-{}",
            std::process::id(),
            RUNS.load(Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        assert_eq!(find_dll_dir(None, None, Some(&root), &["standard"]), None);

        let dlss = root.join("dlss");
        std::fs::create_dir_all(&dlss).unwrap();
        std::fs::write(dlss.join(DLL_NAME), b"stub").unwrap();
        assert_eq!(find_dll_dir(None, None, Some(&root), &["standard"]), Some(dlss.clone()));

        let fp16 = root.join("dlssnr").join("fp16");
        std::fs::create_dir_all(&fp16).unwrap();
        std::fs::write(fp16.join(DLL_NAME), b"stub").unwrap();
        assert_eq!(find_dll_dir(None, None, Some(&root), &["fp16"]), Some(fp16.clone()));
        assert_eq!(find_dll_dir(None, None, Some(&root), &["standard"]), Some(dlss));

        // Root `dlssnr` beside `bin/` is discovered, but the separate compatibility
        // directory must never become a signed NGX search fallback.
        let nested_bin = root.join("nested").join("bin");
        let root_nr = root.join("nested").join("dlssnr");
        std::fs::create_dir_all(&nested_bin).unwrap();
        std::fs::create_dir_all(&root_nr).unwrap();
        std::fs::write(root_nr.join(DLL_NAME), b"stub").unwrap();
        assert_eq!(find_dll_dir(None, None, Some(&nested_bin), &["standard"]), Some(root_nr.clone()));
        let compat = nested_bin.join("dlss-nr-compat");
        std::fs::create_dir_all(&compat).unwrap();
        std::fs::write(compat.join(DLL_NAME), b"stub").unwrap();
        assert_eq!(find_dll_dir(None, None, Some(&nested_bin), &["standard"]), Some(root_nr.clone()));
        std::fs::remove_dir_all(root_nr).unwrap();
        assert_eq!(find_dll_dir(None, None, Some(&nested_bin), &["standard"]), None);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn live_override_roundtrip_and_reset() {
        ask(0, Some(0.42));
        assert!((live(0, 0.09) - 0.42).abs() < 1e-6);
        ask(0, Some(f64::NAN));
        assert!((live(0, 0.09) - 0.09).abs() < 1e-6);
        ask(0, None);
        assert!((live(0, 0.09) - 0.09).abs() < 1e-6);
    }

    #[test]
    fn clear_releases_cached_feature_cleanly() {
        let dummy = Arc::new(Feature {
            handle: 0, params: 0, output: [1920, 1080], backend: Backend::Signed,
            submitted: AtomicBool::new(true), fresh: AtomicBool::new(false),
        });
        *MADE.lock().unwrap_or_else(|e| e.into_inner()) = Some(dummy);
        assert!(MADE.lock().unwrap_or_else(|e| e.into_inner()).is_some());
        clear();
        assert!(MADE.lock().unwrap_or_else(|e| e.into_inner()).is_none());
        // Idempotent when already empty.
        clear();
        assert!(MADE.lock().unwrap_or_else(|e| e.into_inner()).is_none());
    }
}
