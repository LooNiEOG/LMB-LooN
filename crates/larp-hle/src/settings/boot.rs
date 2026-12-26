use std::collections::BTreeSet;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use larp_settings_core::pipeline::{
    EffectivePipeline, FeatureStatus, FeatureTruth, PipelineIntent, RawHardwareProbe, normalize_caps,
    probe_install_dlls_with_overrides, resolve_pipeline, resolve_pipeline_intent,
};
pub use larp_settings_core::lock::lock_path;
pub use larp_settings_core::pipeline::{FgBackend, GpuVendor, NvidiaArch, SystemCaps};
use larp_settings_core::lock::{LockMarker, LockProbe, classify_marker, format_marker, parse_marker};
use larp_settings_core::registry::{BlockKind, RAW_BLOCK_REGISTRY, RawBlockDef};
use larp_settings_core::toml::{
    LmbDoc, MigrationReport, migrate_in_place, parse_tolerant_bool,
};

use super::lmb_config;

#[cfg(test)]
mod contract;

static LOCK: Mutex<Option<SettingsLock>> = Mutex::new(None);
static PIPELINE_VARS: Mutex<BTreeSet<&'static str>> = Mutex::new(BTreeSet::new());
static BOOT: OnceLock<Boot> = OnceLock::new();

#[derive(Clone, Debug, Default)]
struct Boot {
    intent: PipelineIntent,
    effective: Option<EffectivePipeline>,
    caps: SystemCaps,
    overridden: BTreeSet<String>,
    raw: Vec<RawStamp>,
}

/// A saved `[raw_block]` value bound for the game's settings block at every apply.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RawStamp {
    pub key: &'static str,
    pub at: usize,
    pub kind: BlockKind,
    pub value: f64,
}

/// The `[raw_block]` entries of `doc` that name a known field with an accepted value.
pub fn raw_stamps(doc: &LmbDoc) -> Vec<RawStamp> {
    RAW_BLOCK_REGISTRY.iter().filter_map(|raw| raw_stamp(raw, &doc.get("raw_block", raw.key)?.scalar_text()?)).collect()
}

fn raw_stamp(raw: &'static RawBlockDef, text: &str) -> Option<RawStamp> {
    let value = if raw.kind == BlockKind::Bool {
        f64::from(u8::from(parse_tolerant_bool(text)?))
    } else {
        let number = text.trim().parse::<f64>().ok();
        let choice = raw.choices.iter().find(|choice| {
            choice.text.eq_ignore_ascii_case(text.trim()) || number.is_some_and(|n| choice.text.parse::<f64>().ok() == Some(n))
        })?;
        choice.value
    };
    Some(RawStamp { key: raw.key, at: raw.offset, kind: raw.kind, value })
}

/// Who writes the settings file this session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Claim {
    Owned,
    HeldBy(u32),
}

#[derive(Debug)]
struct SettingsLock {
    path: PathBuf,
    _file: std::fs::File,
}

impl Drop for SettingsLock {
    fn drop(&mut self) {
        if cfg!(not(windows)) {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// Releases this session's settings claim when dropped, so startup errors and panics never
/// leave the launcher looking at a held lock.
#[derive(Debug, Default)]
pub struct ReleaseOnDrop;

impl Drop for ReleaseOnDrop {
    fn drop(&mut self) {
        release_lock();
    }
}

const START_TOLERANCE_SECS: u64 = 120;

/// Claims `lmb_path` for this session, or reports the live larp process that already owns it
/// and makes the file read-only here.
pub fn acquire_lock(lmb_path: &Path) -> io::Result<Claim> {
    acquire_with(lmb_path, &own_marker(), is_live_larp_pid)
}

fn acquire_with(lmb_path: &Path, me: &LockMarker, live: impl Fn(u32, u64) -> bool) -> io::Result<Claim> {
    match claim_with(&lock_path(lmb_path), me, live)? {
        Ok(lock) => {
            *LOCK.lock().unwrap_or_else(|e| e.into_inner()) = Some(lock);
            Ok(Claim::Owned)
        }
        Err(pid) => {
            lmb_config::refuse_writes(lmb_path);
            Ok(Claim::HeldBy(pid))
        }
    }
}

fn claim_with(path: &Path, me: &LockMarker, live: impl Fn(u32, u64) -> bool) -> io::Result<Result<SettingsLock, u32>> {
    if let Ok(text) = std::fs::read_to_string(path)
        && let LockProbe::Held(holder) = classify_marker(&text, |pid, started| pid != me.pid && live(pid, started))
    {
        return Ok(Err(holder.pid));
    }
    if let Some(parent) = path.parent().filter(|parent| !parent.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let mut file = match open_exclusive(path) {
        Ok(file) => file,
        Err(e) if is_sharing_violation(&e) => {
            let holder = std::fs::read_to_string(path).ok().and_then(|text| parse_marker(&text)).map_or(0, |m| m.pid);
            return Ok(Err(holder));
        }
        Err(e) => return Err(e),
    };
    file.set_len(0)?;
    file.write_all(format_marker(me).as_bytes())?;
    file.sync_all()?;
    Ok(Ok(SettingsLock { path: path.to_path_buf(), _file: file }))
}

/// Drops this session's claim; the marker is removed with it.
pub fn release_lock() {
    drop(LOCK.lock().unwrap_or_else(|e| e.into_inner()).take());
}

fn own_marker() -> LockMarker {
    LockMarker {
        pid: std::process::id(),
        started_unix: own_start_unix(),
        image_hint: std::env::current_exe().map(|exe| exe.display().to_string()).unwrap_or_default(),
    }
}

fn is_live_larp_pid(pid: u32, started_unix: u64) -> bool {
    is_live_pid_of(pid, started_unix, is_larp_image)
}

fn is_live_pid_of(pid: u32, started_unix: u64, image_fits: impl Fn(&str) -> bool) -> bool {
    process_facts(pid).is_some_and(|(image, started)| image_fits(&image) && started.abs_diff(started_unix) <= START_TOLERANCE_SECS)
}

fn is_larp_image(image: &str) -> bool {
    let name = image.rsplit(['\\', '/']).next().unwrap_or("").to_ascii_lowercase();
    name.starts_with("larp") && name.ends_with(".exe") && name != "larp-launcher.exe"
}

#[cfg(windows)]
fn open_exclusive(path: &Path) -> io::Result<std::fs::File> {
    use std::os::windows::fs::OpenOptionsExt;
    use windows_sys::Win32::Foundation::{GENERIC_READ, GENERIC_WRITE};
    use windows_sys::Win32::Storage::FileSystem::{DELETE, FILE_FLAG_DELETE_ON_CLOSE, FILE_SHARE_READ};
    std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .access_mode(GENERIC_READ | GENERIC_WRITE | DELETE)
        .share_mode(FILE_SHARE_READ)
        .custom_flags(FILE_FLAG_DELETE_ON_CLOSE)
        .open(path)
}

#[cfg(not(windows))]
fn open_exclusive(path: &Path) -> io::Result<std::fs::File> {
    std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(false).open(path)
}

fn is_sharing_violation(e: &io::Error) -> bool {
    const ERROR_SHARING_VIOLATION: i32 = 32;
    cfg!(windows) && e.raw_os_error() == Some(ERROR_SHARING_VIOLATION)
}

#[cfg(windows)]
fn own_start_unix() -> u64 {
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    unsafe { handle_facts(GetCurrentProcess()) }.map_or(0, |(_, started)| started)
}

#[cfg(not(windows))]
fn own_start_unix() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |since| since.as_secs())
}

#[cfg(windows)]
fn process_facts(pid: u32) -> Option<(String, u64)> {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION};
    unsafe {
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if handle.is_null() {
            return None;
        }
        let facts = handle_facts(handle);
        CloseHandle(handle);
        facts
    }
}

#[cfg(not(windows))]
fn process_facts(_pid: u32) -> Option<(String, u64)> {
    None
}

#[cfg(windows)]
unsafe fn handle_facts(handle: windows_sys::Win32::Foundation::HANDLE) -> Option<(String, u64)> {
    use windows_sys::Win32::Foundation::{FILETIME, STILL_ACTIVE};
    use windows_sys::Win32::System::Threading::{GetExitCodeProcess, GetProcessTimes, PROCESS_NAME_WIN32, QueryFullProcessImageNameW};
    unsafe {
        let mut code = 0u32;
        if GetExitCodeProcess(handle, &mut code) == 0 || code != STILL_ACTIVE as u32 {
            return None;
        }
        let mut name = [0u16; 1024];
        let mut len = name.len() as u32;
        if QueryFullProcessImageNameW(handle, PROCESS_NAME_WIN32, name.as_mut_ptr(), &mut len) == 0 {
            return None;
        }
        let zero = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
        let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
        if GetProcessTimes(handle, &mut created, &mut exited, &mut kernel, &mut user) == 0 {
            return None;
        }
        let ticks = (u64::from(created.dwHighDateTime) << 32) | u64::from(created.dwLowDateTime);
        Some((String::from_utf16_lossy(&name[..len as usize]), (ticks / 10_000_000).saturating_sub(11_644_473_600)))
    }
}

/// The backup written before the first migration of `lmb_path`: `<file name>.bak`.
pub fn backup_path(lmb_path: &Path) -> PathBuf {
    let mut name = lmb_path.file_name().map(|n| n.to_os_string()).unwrap_or_default();
    name.push(".bak");
    lmb_path.with_file_name(name)
}

/// Rewrites `lmb_path` in the canonical layout when migration changes anything, after copying
/// the original text to the backup path unless an earlier migration already left one.
pub fn migrate_file(lmb_path: &Path) -> io::Result<Option<MigrationReport>> {
    let text = match std::fs::read_to_string(lmb_path) {
        Ok(text) => text,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    let before = LmbDoc::parse(&text);
    let mut after = before.clone();
    let report = migrate_in_place(&mut after);
    if after == before {
        return Ok(None);
    }
    let backup = backup_path(lmb_path);
    if !backup.try_exists()? {
        lmb_config::write_atomic_bytes(&backup, text.as_bytes())?;
    }
    lmb_config::update_atomic(lmb_path, |_| {})?;
    Ok(Some(report))
}

/// What the GPU, Windows and the files beside `larp.exe` allow, read through a standalone DXGI
/// factory so no D3D12 device exists yet. Anything that cannot be read counts as available, so a
/// failed probe never blocks a setting.
pub fn probe_caps(exe_dir: &Path) -> SystemCaps {
    let display = larp_gpu::sysprobe::display_facts();
    let streamline_override = std::env::var_os("LARP_STREAMLINE_DIR").filter(|v| !v.is_empty()).map(PathBuf::from);
    let dlss_override = std::env::var_os("LARP_DLSS_PATH").filter(|v| !v.is_empty()).map(PathBuf::from);
    let nr_override = nr_override_dir();
    let xess_override = std::env::var_os("LARP_XESS_PATH").filter(|v| !v.is_empty()).map(PathBuf::from);
    let mut caps = hardware_probe_caps(
        exe_dir,
        display,
        nvidia_arch,
        larp_gpu::hags_scheduling_requested(),
        streamline_override.as_deref(),
        dlss_override.as_deref(),
        nr_override.as_deref(),
        xess_override.as_deref(),
        larp_gpu::monitor::chosen_refresh_hz(),
    );
    if let Some(dll) = std::env::var_os("LARP_SM86_FG_DLL").filter(|v| !v.is_empty()) {
        caps.has_sm86_fg_dll = Path::new(&dll).is_file();
    }
    caps
}

fn gen_to_arch(generation: larp_gpu::sysprobe::NvidiaGen) -> NvidiaArch {
    use larp_gpu::sysprobe::NvidiaGen;
    match generation {
        NvidiaGen::Blackwell => NvidiaArch::Blackwell50,
        NvidiaGen::Ada => NvidiaArch::Ada40,
        NvidiaGen::Ampere => NvidiaArch::Ampere30,
        NvidiaGen::Turing => NvidiaArch::Turing20,
        NvidiaGen::Older => NvidiaArch::Older,
    }
}

#[allow(clippy::too_many_arguments)]
fn hardware_probe_caps(
    exe_dir: &Path,
    display: Option<larp_gpu::sysprobe::DisplayFacts>,
    fallback_arch: impl FnOnce() -> NvidiaArch,
    hags: bool,
    streamline_override: Option<&Path>,
    dlss_override: Option<&Path>,
    nr_override: Option<&Path>,
    xess_override: Option<&Path>,
    refresh_hz: Option<u32>,
) -> SystemCaps {
    let (vendor_id, nvidia_arch, vram_mib) = match display {
        Some(d) => {
            let arch = (d.vendor_id == 0x10DE).then(|| d.nvidia_gen.map(gen_to_arch).unwrap_or_else(fallback_arch));
            (Some(d.vendor_id), arch, mib(d.dedicated_vram))
        }
        None => (None, None, 0),
    };
    normalize_caps(&RawHardwareProbe {
        vendor_id,
        nvidia_arch,
        vram_mib,
        hags_registry_value: Some(hags),
        is_windows_11_or_newer: false,
        dlls: probe_install_dlls_with_overrides(exe_dir, streamline_override, dlss_override, nr_override, xess_override),
        hdr_capable: display.and_then(|d| d.hdr_capable),
        vrr_capable: display.and_then(|d| d.vrr_capable),
        refresh_hz,
    })
}

const NR_DLL: &str = "nvngx_dlssnr.dll";

/// The DLSS 5 NR folder named by `LARP_DLSS_NR_PATH` or `LARP_DLSS_NR_DIR`, which the runtime
/// searches before the bundled builds.
pub fn nr_override_dir() -> Option<PathBuf> {
    ["LARP_DLSS_NR_PATH", "LARP_DLSS_NR_DIR"]
        .into_iter()
        .filter_map(std::env::var_os)
        .find(|value| !value.is_empty())
        .map(PathBuf::from)
}

fn mib(bytes: u64) -> u32 {
    u32::try_from(bytes / (1024 * 1024)).unwrap_or(u32::MAX)
}

fn nvidia_arch() -> NvidiaArch {
    match larp_gpu::mfg::arch() {
        larp_gpu::mfg::Arch::Blackwell => NvidiaArch::Blackwell50,
        larp_gpu::mfg::Arch::Ada => NvidiaArch::Ada40,
        larp_gpu::mfg::Arch::AmpereTuring => NvidiaArch::Ampere30,
        larp_gpu::mfg::Arch::Other => NvidiaArch::Older,
    }
}

/// The `bin/dlssnr` folder holding the model of `build` (`fp8` or `fp16`).
pub fn nr_model_dir(exe_dir: &Path, build: &str) -> Option<PathBuf> {
    // A native install runs from its root, with the runtimes under `bin`.
    let roots = [exe_dir.join("dlssnr"), exe_dir.join("bin").join("dlssnr")];
    let folders: &[&str] = if build == "fp16" { &["fp16", "standard"] } else { &[build] };
    roots
        .iter()
        .flat_map(|root| folders.iter().map(|folder| root.join(folder)))
        .find(|dir| dir.join(NR_DLL).is_file())
}

/// Environment the startup applies so the runtime starts with what the pipeline resolved: the
/// frame generation backend and multiplier, the XeSS multiplier, the latency mode Reflex runs in
/// and the DLSS 5 NR build and folder. An `nr_override` folder keeps the runtime's own search.
pub fn pipeline_env(
    effective: &EffectivePipeline,
    exe_dir: &Path,
    nr_override: Option<&Path>,
) -> Vec<(&'static str, String)> {
    let mut env = Vec::new();
    let changed = |truth: &FeatureTruth| matches!(truth.status, FeatureStatus::Blocked { .. } | FeatureStatus::Adjusted { .. });
    if changed(&effective.upscaler) {
        env.push(("LARP_UPSCALER", effective.upscaler.effective.clone()));
    }
    let generating = effective.fg_multiplier.factor() > 1;
    let generator = match effective.fg_backend {
        FgBackend::DlssStreamline => Some(("dlss", Some("streamline"))),
        FgBackend::DlssNgx => Some(("dlss", Some("ngx"))),
        FgBackend::Fsr => Some(("fsr", None)),
        FgBackend::Xess => Some(("xess", None)),
        FgBackend::Mvfg => Some(("mvfg", Some("mvfg"))),
        FgBackend::Auto | FgBackend::Off => None,
    };
    if let Some((generator, backend)) = generator.filter(|_| generating) {
        env.push(("LARP_FRAME_GENERATOR", generator.to_owned()));
        if let Some(backend) = backend {
            env.push(("LARP_FG_BACKEND", backend.to_owned()));
        }
    }
    env.push(("LARP_FRAME_GENERATION", effective.fg_multiplier.as_str().to_owned()));
    let xess = if generating && effective.fg_backend == FgBackend::Xess { effective.fg_multiplier.factor().min(4) } else { 0 };
    env.push(("LARP_XESS_FG", xess.to_string()));
    // An unset variable means Auto to the engine, which can re-enable Ada patching.
    env.push(("LARP_MFG_UNLOCKER", if effective.mfg_unlocker.effective == "on" { "1" } else { "0" }.to_owned()));
    if effective.sm86_fg.effective == "on" {
        env.push(("LARP_SM86_FG", "1".to_owned()));
    }
    let reflex = match effective.latency.effective.as_str() {
        "reflex" | "frame_warp" => "on",
        "reflex_boost" => "boost",
        _ => "off",
    };
    env.push(("LARP_REFLEX", reflex.to_owned()));
    if changed(&effective.frame_warp) && effective.frame_warp.effective == "off" {
        env.push(("LARP_FRAME_WARP", "off".to_owned()));
    }
    let nr = &effective.dlss5_nr;
    if matches!(nr.status, FeatureStatus::Blocked { .. }) {
        env.push(("LARP_DLSS_NR", "0".to_owned()));
    } else if nr.effective != "off" && !matches!(nr.status, FeatureStatus::OverriddenByEnv { .. }) {
        env.push(("LARP_DLSS_NR_BUILD", nr.effective.clone()));
        if nr_override.is_none()
            && let Some(dir) = nr_model_dir(exe_dir, &nr.effective)
        {
            env.push(("LARP_DLSS_NR_DIR", dir.display().to_string()));
        }
    }
    env
}

/// Returns the Path Tracing startup variables only when DLSS Ray Reconstruction resolved on.
pub fn path_tracing_env(
    doc: &LmbDoc,
    effective: &EffectivePipeline,
) -> impl Iterator<Item = (&'static str, String)> {
    let mode = (effective.upscaler.effective == "dlss"
        && effective.ray_reconstruction.effective == "on")
        .then(|| {
            doc.get("graphics", "path_tracing")
                .and_then(larp_settings_core::toml::LmbValue::as_str)
                .map(|value| value.trim().to_ascii_lowercase())
        })
        .flatten();
    let profile = larp_gpu::pt::ProfileMode::parse(mode.as_deref());
    let vars = larp_gpu::pt::profile_vars(profile);
    vars.into_iter()
        .flatten()
        .map(|(key, value)| (key, value.to_owned()))
}

/// Resolves the startup pipeline for `doc`. The values of the `overridden` environment variable
/// and `[overrides]` names are read from the environment and replace the saved choices, so the
/// runtime starts with what they ask for.
pub fn resolve(doc: &LmbDoc, caps: SystemCaps, overridden: BTreeSet<String>) -> (PipelineIntent, EffectivePipeline) {
    let env: Vec<(String, String)> =
        overridden.iter().filter_map(|name| std::env::var(name).ok().map(|value| (name.clone(), value))).collect();
    let mut intent = pipeline_intent(doc, &env);
    intent.overridden_keys.extend(overridden.iter().cloned());
    let effective = resolve_pipeline(&intent, &caps);
    let _ = BOOT.set(Boot {
        intent: intent.clone(),
        effective: Some(effective.clone()),
        caps,
        overridden,
        raw: raw_stamps(doc),
    });
    (intent, effective)
}

fn env_value(env: &[(String, String)], name: &str) -> Option<String> {
    env.iter()
        .find(|(key, _)| key.trim().eq_ignore_ascii_case(name))
        .map(|(_, value)| value.trim().to_ascii_lowercase())
        .filter(|value| !value.is_empty())
}

fn pipeline_intent(doc: &LmbDoc, env: &[(String, String)]) -> PipelineIntent {
    resolve_pipeline_intent(doc, |name| env_value(env, name))
}

/// Records that the startup set `var` to what the pipeline resolved.
pub fn note_pipeline_var(var: &'static str) {
    PIPELINE_VARS.lock().unwrap_or_else(|e| e.into_inner()).insert(var);
}

/// The value the startup set for `var` from the resolved pipeline, which outranks the saved choice
/// for this run.
pub fn pipeline_value(var: &str) -> Option<String> {
    let noted = PIPELINE_VARS.lock().unwrap_or_else(|e| e.into_inner()).contains(var);
    noted.then(|| std::env::var(var).ok()).flatten()
}

/// What the startup pipeline resolved this session, once the boot pipeline ran.
pub fn boot_effective() -> Option<EffectivePipeline> {
    BOOT.get().and_then(|boot| boot.effective.clone())
}

/// Capabilities probed at startup; a session without a startup probe allows everything.
pub fn boot_caps() -> SystemCaps {
    BOOT.get().map_or_else(fail_open_caps, |boot| boot.caps)
}

/// The startup intent and machine probe this session resolved, once the boot pipeline ran.
pub fn boot_pipeline() -> Option<(PipelineIntent, SystemCaps)> {
    BOOT.get().map(|boot| (boot.intent.clone(), boot.caps))
}

/// The saved raw engine values this session stamps into the settings block.
pub fn boot_raw_stamps() -> &'static [RawStamp] {
    BOOT.get().map_or(&[], |boot| boot.raw.as_slice())
}

/// Environment variable and `[overrides]` names that own pipeline settings this session.
pub fn boot_overrides() -> BTreeSet<String> {
    BOOT.get().map(|boot| boot.overridden.clone()).unwrap_or_default()
}

pub(super) fn fail_open_caps() -> SystemCaps {
    SystemCaps {
        gpu_vendor: GpuVendor::Nvidia,
        nvidia_arch: NvidiaArch::Blackwell50,
        vram_mib: 0,
        hags_enabled: true,
        has_streamline_dll: true,
        has_dlssg_dll: true,
        has_mfg_unlocker_dll: true,
        has_sm86_fg_dll: true,
        has_xess_fg_dll: true,
        has_dlss5_fp8: true,
        has_dlss5_fp16: true,
        hdr_capable: true,
        vrr_capable: true,
        refresh_hz: None,
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn path_tracing_env_requires_dlss_rr_and_maps_lite_and_full_modes() {
        let rtx = SystemCaps {
            nvidia_arch: NvidiaArch::Blackwell50,
            ..fail_open_caps()
        };
        let lite = LmbDoc::parse("[graphics]\nupscaler = 'dlss'\nray_reconstruction = true\npath_tracing = 'lite'\n");
        let effective = resolve_pipeline(&PipelineIntent::from_lmb(&lite), &rtx);
        assert_eq!(
            path_tracing_env(&lite, &effective).collect::<Vec<_>>(),
            [
                ("LARP_PT_LITE", "1".to_owned()),
                ("LARP_PT_ENABLE_GI", "1".to_owned()),
                ("LARP_PT_ENABLE_GUIDE_FILL", "1".to_owned()),
                ("LARP_PT_ENABLE_SUN", "0".to_owned()),
                ("LARP_PT_GI_BOUNCE_STRENGTH", "0".to_owned()),
            ]
        );

        let full = LmbDoc::parse("[graphics]\nupscaler = 'dlss'\nray_reconstruction = true\npath_tracing = 'full'\n");
        let effective = resolve_pipeline(&PipelineIntent::from_lmb(&full), &rtx);
        assert_eq!(
            path_tracing_env(&full, &effective).collect::<Vec<_>>(),
            [
                ("LARP_PT_LITE", "1".to_owned()),
                ("LARP_PT_ENABLE_GI", "1".to_owned()),
                ("LARP_PT_ENABLE_GUIDE_FILL", "1".to_owned()),
                ("LARP_PT_ENABLE_SUN", "1".to_owned()),
                ("LARP_PT_GI_BOUNCE_STRENGTH", "0.75".to_owned()),
            ]
        );

        for (vendor, arch) in [
            (GpuVendor::Amd, NvidiaArch::None),
            (GpuVendor::Intel, NvidiaArch::None),
            (GpuVendor::Nvidia, NvidiaArch::Older),
        ] {
            let caps = SystemCaps {
                gpu_vendor: vendor,
                nvidia_arch: arch,
                ..rtx
            };
            let effective = resolve_pipeline(&PipelineIntent::from_lmb(&full), &caps);
            assert_eq!(path_tracing_env(&full, &effective).count(), 0, "{vendor:?} {arch:?}");
        }

        for text in [
            "[graphics]\nupscaler = 'dlss'\nray_reconstruction = true\npath_tracing = 'off'\n",
            "[graphics]\nupscaler = 'fsr'\nray_reconstruction = true\npath_tracing = 'full'\n",
            "[graphics]\nupscaler = 'dlss'\nray_reconstruction = false\npath_tracing = 'full'\n",
        ] {
            let doc = LmbDoc::parse(text);
            let effective = resolve_pipeline(&PipelineIntent::from_lmb(&doc), &rtx);
            assert_eq!(path_tracing_env(&doc, &effective).count(), 0, "{text}");
        }
    }


    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("larp-boot-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        dir
    }

    fn marker_of(path: &Path) -> Option<LockMarker> {
        parse_marker(&std::fs::read_to_string(path).ok()?)
    }

    fn other(pid: u32) -> LockMarker {
        LockMarker { pid, started_unix: 1, image_hint: "other".to_owned() }
    }

    #[test]
    fn a_live_process_counts_only_with_a_larp_image_and_its_own_start_time() {
        let me = own_marker();
        let any_image = |_: &str| true;
        assert!(is_live_pid_of(me.pid, me.started_unix, any_image), "{me:?}");
        assert!(!is_live_pid_of(me.pid, me.started_unix + 10 * START_TOLERANCE_SECS, any_image), "{me:?}");
        assert!(!is_live_pid_of(me.pid, me.started_unix, |_| false), "{me:?}");
        assert!(is_larp_image("larp.exe"));
        assert!(is_larp_image("larp-znver5.exe"));
        assert!(is_larp_image(r"C:\Larp\bin\larp-znver5.exe"));
        assert!(!is_larp_image("larp-launcher.exe"));
        assert!(!is_larp_image(r"C:\Larp\larp-launcher.exe"));
        assert!(!is_larp_image(r"C:\Windows\notepad.exe"));
    }

    #[test]
    fn a_live_larp_owner_keeps_the_file_and_this_session_cannot_write_it() {
        let dir = temp_dir("live");
        let lmb = dir.join("lmb.toml");
        std::fs::write(&lmb, "[graphics]\nvignette = true\n").expect("seed lmb");
        let owner = own_marker();
        std::fs::write(lock_path(&lmb), format_marker(&owner)).expect("seed lock");
        let live = |pid, started| is_live_pid_of(pid, started, |_| true);
        assert_eq!(acquire_with(&lmb, &other(owner.pid + 1), live).expect("claim"), Claim::HeldBy(owner.pid));
        assert_eq!(marker_of(&lock_path(&lmb)), Some(owner));
        let refused = lmb_config::update_atomic(&lmb, |doc| doc.set("graphics", "vignette", lmb_config::LmbValue::Bool(false)));
        assert_eq!(refused.map_err(|e| e.kind()), Err(io::ErrorKind::PermissionDenied));
        assert_eq!(std::fs::read_to_string(&lmb).expect("lmb"), "[graphics]\nvignette = true\n");
    }

    #[test]
    fn a_marker_whose_pid_was_reused_or_died_is_taken_over() {
        let dir = temp_dir("stale");
        let path = lock_path(&dir.join("lmb.toml"));
        let reused = LockMarker { started_unix: own_marker().started_unix + 10 * START_TOLERANCE_SECS, ..own_marker() };
        std::fs::write(&path, format_marker(&reused)).expect("seed lock");
        let me = other(7);
        let lock = claim_with(&path, &me, |pid, started| is_live_pid_of(pid, started, |_| true)).expect("claim").expect("stale marker is replaced");
        assert_eq!(marker_of(&path), Some(me));
        drop(lock);
        assert!(!path.exists());
    }

    #[cfg(windows)]
    #[test]
    fn a_second_claimer_meets_the_open_claim_even_when_the_marker_looks_dead() {
        let dir = temp_dir("exclusive");
        let path = lock_path(&dir.join("lmb.toml"));
        let first = other(11);
        let lock = claim_with(&path, &first, |_, _| false).expect("first").expect("free");
        assert_eq!(claim_with(&path, &other(12), |_, _| false).expect("second").map(|_| ()), Err(11));
        assert_eq!(marker_of(&path), Some(first));
        drop(lock);
        assert!(!path.exists());
        assert!(claim_with(&path, &other(12), |_, _| false).expect("third").is_ok());
    }

    #[test]
    fn migration_backs_up_the_original_once_and_rewrites_canonical_keys() {
        let dir = temp_dir("migrate");
        let lmb = dir.join("lmb.toml");
        let legacy = "[graphics]\nupscaler = \"dlss-rr\"\nframe_generator = \"dlss\"\nstreamline = \"on\"\nframe_generation = \"3x\"\nreflex = \"boost\"\n";
        std::fs::write(&lmb, legacy).expect("seed");
        let report = migrate_file(&lmb).expect("migrate").expect("changed");
        assert!(!report.moved_keys.is_empty());
        assert_eq!(std::fs::read_to_string(backup_path(&lmb)).expect("bak"), legacy);
        let doc = LmbDoc::parse(&std::fs::read_to_string(&lmb).expect("migrated"));
        let get = |key: &str| doc.get("graphics", key).and_then(|v| v.scalar_text());
        assert_eq!(get("upscaler").as_deref(), Some("dlss"));
        assert_eq!(get("ray_reconstruction").as_deref(), Some("true"));
        assert_eq!(get("fg_backend").as_deref(), Some("dlss_streamline"));
        assert_eq!(get("fg_multiplier").as_deref(), Some("3x"));
        assert_eq!(get("latency_mode").as_deref(), Some("reflex_boost"));
        for legacy_key in ["frame_generator", "streamline", "frame_generation", "reflex"] {
            assert_eq!(get(legacy_key), None, "{legacy_key}");
        }
        std::fs::write(&lmb, "[graphics]\nreflex = \"on\"\n").expect("second legacy");
        assert!(migrate_file(&lmb).expect("second").is_some());
        assert_eq!(std::fs::read_to_string(backup_path(&lmb)).expect("bak"), legacy);
    }

    #[test]
    fn blocked_and_adjusted_features_reach_the_runtime_and_the_model_folder_is_found() {
        let dir = temp_dir("feed");
        std::fs::create_dir_all(dir.join("dlssnr").join("fp16")).expect("nr dir");
        std::fs::write(dir.join("dlssnr").join("fp16").join("nvngx_dlssnr.dll"), b"").expect("nr dll");
        let doc = LmbDoc::parse(
            "[graphics]\nupscaler = \"dlss\"\nfg_backend = \"dlss_ngx\"\nfg_multiplier = \"4x\"\nlatency_mode = \"off\"\ndlss_nr = true\n",
        );
        let caps = SystemCaps { nvidia_arch: NvidiaArch::Ada40, has_dlss5_fp16: true, ..fail_open_caps() };
        let intent = PipelineIntent::from_lmb(&doc);
        let effective = resolve_pipeline(&intent, &caps);
        let env = pipeline_env(&effective, &dir, None);
        let value = |var: &str| env.iter().find(|(name, _)| *name == var).map(|(_, v)| v.as_str());
        assert_eq!(value("LARP_FRAME_GENERATOR"), Some("dlss"));
        assert_eq!(value("LARP_FG_BACKEND"), Some("ngx"));
        assert_eq!(value("LARP_FRAME_GENERATION"), Some("2x"));
        assert_eq!(value("LARP_XESS_FG"), Some("0"));
        assert_eq!(value("LARP_REFLEX"), Some("on"));
        assert_eq!(value("LARP_DLSS_NR_BUILD"), Some("fp16"));
        let model = dir.join("dlssnr").join("fp16").display().to_string();
        assert_eq!(value("LARP_DLSS_NR_DIR"), Some(model.as_str()));
        assert_eq!(value("LARP_UPSCALER"), None);
        let named = pipeline_env(&effective, &dir, Some(Path::new("elsewhere")));
        assert!(named.iter().all(|(name, _)| *name != "LARP_DLSS_NR_DIR"), "{named:?}");
        assert!(named.contains(&("LARP_DLSS_NR_BUILD", "fp16".to_owned())), "{named:?}");
    }

    fn env_of(effective: &EffectivePipeline) -> Vec<(&'static str, String)> {
        pipeline_env(effective, Path::new("."), None)
    }

    fn pairs(items: &[(&str, &str)]) -> Vec<(String, String)> {
        items.iter().map(|(k, v)| ((*k).to_owned(), (*v).to_owned())).collect()
    }

    #[test]
    fn explicit_mfg_off_stays_off_on_ada() {
        let doc = LmbDoc::parse("[graphics]\nmfg_unlocker = 'off'\n");
        let caps = SystemCaps { nvidia_arch: NvidiaArch::Ada40, ..fail_open_caps() };
        let effective = resolve_pipeline(&PipelineIntent::from_lmb(&doc), &caps);
        assert_eq!(effective.mfg_unlocker.status, FeatureStatus::Off);
        assert!(env_of(&effective).contains(&("LARP_MFG_UNLOCKER", "0".to_owned())));
    }

    #[test]
    fn sm86_reaches_the_loader_only_when_it_resolved_on_and_never_with_the_unlocker() {
        let doc = LmbDoc::parse("[graphics]\nfg_multiplier = '4x'\nmfg_unlocker = 'auto'\nsm86_fg = 'on'\n");
        for nvidia_arch in [NvidiaArch::Turing20, NvidiaArch::Ampere30, NvidiaArch::Ada40, NvidiaArch::Blackwell50] {
            let caps = SystemCaps { nvidia_arch, ..fail_open_caps() };
            let env = env_of(&resolve_pipeline(&PipelineIntent::from_lmb(&doc), &caps));
            for expected in [
                ("LARP_SM86_FG", "1"),
                ("LARP_MFG_UNLOCKER", "0"),
                ("LARP_FG_BACKEND", "streamline"),
                ("LARP_FRAME_GENERATION", "4x"),
            ] {
                assert!(env.contains(&(expected.0, expected.1.to_owned())), "{nvidia_arch:?} {expected:?} {env:?}");
            }
            for caps in [
                SystemCaps { has_sm86_fg_dll: false, ..caps },
                SystemCaps { has_streamline_dll: false, ..caps },
            ] {
                let env = env_of(&resolve_pipeline(&PipelineIntent::from_lmb(&doc), &caps));
                assert!(env.iter().all(|(name, _)| *name != "LARP_SM86_FG"), "{nvidia_arch:?} {env:?}");
            }
        }
        let off = resolve_pipeline(&PipelineIntent::default(), &fail_open_caps());
        assert!(env_of(&off).iter().all(|(name, _)| *name != "LARP_SM86_FG"));
    }

    #[test]
    fn ampere_auto_2x_uses_fsr_without_arming_the_external_unlocker() {
        let doc = LmbDoc::parse("[graphics]\nfg_backend = 'auto'\nfg_multiplier = '2x'\n");
        let caps = SystemCaps {
            nvidia_arch: NvidiaArch::Ampere30,
            has_mfg_unlocker_dll: true,
            ..fail_open_caps()
        };
        let effective = resolve_pipeline(&PipelineIntent::from_lmb(&doc), &caps);
        let env = env_of(&effective);
        assert_eq!(effective.fg_backend, FgBackend::Fsr);
        assert!(env.contains(&("LARP_FRAME_GENERATION", "2x".to_owned())));
        assert!(env.contains(&("LARP_MFG_UNLOCKER", "0".to_owned())));
    }

    #[test]
    fn every_resolved_backend_and_multiplier_reaches_the_runtime_variables() {
        let caps = SystemCaps { nvidia_arch: NvidiaArch::Blackwell50, ..fail_open_caps() };
        let intel = SystemCaps { gpu_vendor: GpuVendor::Intel, nvidia_arch: NvidiaArch::None, ..fail_open_caps() };
        for (text, caps, want) in [
            ("fg_backend = \"dlss_streamline\"\nfg_multiplier = \"4x\"", caps, [Some("dlss"), Some("streamline"), Some("4x"), Some("0"), Some("on")]),
            ("fg_backend = \"dlss_ngx\"\nfg_multiplier = \"2x\"", caps, [Some("dlss"), Some("ngx"), Some("2x"), Some("0"), Some("on")]),
            ("fg_backend = \"skodar\"\nfg_multiplier = \"3x\"", caps, [Some("dlss"), Some("streamline"), Some("3x"), Some("0"), Some("on")]),
            ("fg_backend = \"mvfg\"\nfg_multiplier = \"2x\"", caps, [Some("mvfg"), Some("mvfg"), Some("2x"), Some("0"), Some("on")]),
            ("frame_generator = \"mvfg\"\nframe_generation = \"6x\"", caps, [Some("mvfg"), Some("mvfg"), Some("6x"), Some("0"), Some("on")]),
            ("fg_backend = \"fsr\"\nfg_multiplier = \"2x\"\nlatency_mode = \"reflex_boost\"", caps, [Some("fsr"), None, Some("2x"), Some("0"), Some("boost")]),
            ("upscaler = \"xess\"\nfg_backend = \"xess\"\nfg_multiplier = \"6x\"", intel, [Some("xess"), None, Some("4x"), Some("4"), Some("off")]),
            ("fg_backend = \"dlss_ngx\"\nfg_multiplier = \"off\"\nlatency_mode = \"off\"", caps, [None, None, Some("off"), Some("0"), Some("off")]),
        ] {
            let doc = LmbDoc::parse(&format!("[graphics]\n{text}\n"));
            let env = env_of(&resolve_pipeline(&PipelineIntent::from_lmb(&doc), &caps));
            let value = |var: &str| env.iter().find(|(name, _)| *name == var).map(|(_, v)| v.as_str());
            let got = ["LARP_FRAME_GENERATOR", "LARP_FG_BACKEND", "LARP_FRAME_GENERATION", "LARP_XESS_FG", "LARP_REFLEX"].map(value);
            assert_eq!(got, want, "{text}");
            assert_eq!(value("LARP_MFG_UNLOCKER"), Some("0"), "{text}");
        }
    }

    #[test]
    fn an_environment_override_replaces_the_saved_choice_before_resolving() {
        let doc = LmbDoc::parse("[graphics]\nupscaler = \"dlss\"\nfg_backend = \"dlss_ngx\"\nfg_multiplier = \"2x\"\nlatency_mode = \"reflex\"\nmfg_unlocker = \"off\"\n");
        let intent = pipeline_intent(
            &doc,
            &pairs(&[
                ("LARP_FG_BACKEND", "streamline"),
                ("LARP_FRAME_GENERATION", "4x"),
                ("LARP_FRAME_WARP", "on"),
                ("LARP_UPSCALER", "dlss-rr"),
                ("LARP_MFG_UNLOCKER", "1"),
            ]),
        );
        assert_eq!(intent.fg_backend, larp_settings_core::pipeline::FgBackend::DlssStreamline);
        assert_eq!(intent.fg_multiplier.as_str(), "4x");
        assert_eq!(intent.latency_mode.as_str(), "frame_warp");
        assert!(intent.ray_reconstruction);
        assert_eq!(intent.mfg_unlocker.as_str(), "on");
        for name in ["LARP_FG_BACKEND", "LARP_FRAME_GENERATION", "LARP_FRAME_WARP", "LARP_UPSCALER", "LARP_MFG_UNLOCKER"] {
            assert!(intent.overridden_keys.contains(name), "{name}");
        }

        let xess = pipeline_intent(&doc, &pairs(&[("LARP_XESS_FG", "3")]));
        assert_eq!((xess.fg_backend.as_str(), xess.fg_multiplier.as_str()), ("xess", "3x"));
        let digits = pipeline_intent(&doc, &pairs(&[("LARP_FRAME_GENERATION", "3"), ("LARP_UPSCALER", "0")]));
        assert_eq!((digits.fg_multiplier.as_str(), digits.upscaler.as_str()), ("3x", "off"));
        let reflex = pipeline_intent(&doc, &pairs(&[("LARP_REFLEX", "boost")]));
        assert_eq!(reflex.latency_mode.as_str(), "reflex_boost");
        let warp_off = pipeline_intent(
            &LmbDoc::parse("[graphics]\nlatency_mode = \"frame_warp\"\n"),
            &pairs(&[("LARP_FRAME_WARP", "off")]),
        );
        assert_ne!(warp_off.latency_mode.as_str(), "frame_warp");
        let untouched = pipeline_intent(&doc, &[]);
        assert_eq!(untouched.fg_backend.as_str(), "dlss_ngx");
        assert!(untouched.overridden_keys.is_empty());
    }

    #[test]
    fn the_machine_probe_reads_files_and_display_facts_and_fails_open() {
        let dir = temp_dir("facts");
        for rel in [
            "streamline/sl.interposer.dll",
            "streamline/sl.common.dll",
            "streamline/sl.dlss_g.dll",
            "streamline/sl.reflex.dll",
            "streamline/sl.pcl.dll",
            "streamline/nvngx_dlssg.dll",
            "xess/libxess_fg.dll",
            "xess/libxell.dll",
        ] {
            let path = dir.join(rel);
            std::fs::create_dir_all(path.parent().unwrap()).expect("dir");
            std::fs::write(&path, b"").expect("dll");
        }
        let override_dir = dir.join("nr-elsewhere");
        std::fs::create_dir_all(&override_dir).expect("nr dir");
        std::fs::write(override_dir.join(NR_DLL), b"").expect("nr dll");
        let display = larp_gpu::sysprobe::DisplayFacts {
            vendor_id: 0x10DE,
            dedicated_vram: 16 << 30,
            nvidia_gen: Some(larp_gpu::sysprobe::NvidiaGen::Ada),
            hdr_capable: Some(true),
            vrr_capable: Some(false),
        };
        let caps = hardware_probe_caps(&dir, Some(display), || NvidiaArch::Ada40, false, None, None, Some(&override_dir), None, Some(144));
        assert_eq!((caps.gpu_vendor, caps.nvidia_arch, caps.vram_mib), (GpuVendor::Nvidia, NvidiaArch::Ada40, 16 << 10));
        assert!(caps.has_streamline_dll && caps.has_dlssg_dll && caps.has_xess_fg_dll);
        assert!(caps.has_dlss5_fp8 && caps.has_dlss5_fp16, "an override folder counts for both builds");
        assert!(caps.hdr_capable && !caps.vrr_capable && !caps.hags_enabled);
        let unknown = hardware_probe_caps(&temp_dir("facts-none"), None, || unreachable!(), true, None, None, None, None, None);
        assert_eq!((unknown.gpu_vendor, unknown.nvidia_arch), (GpuVendor::Nvidia, NvidiaArch::Blackwell50));
        assert!(unknown.hdr_capable && unknown.vrr_capable && unknown.hags_enabled);
        assert!(!unknown.has_streamline_dll && !unknown.has_dlss5_fp8);
        assert_eq!((caps.refresh_hz, unknown.refresh_hz), (Some(144), None));
    }

    #[test]
    fn streamline_layouts_and_the_selected_refresh_resolve_frame_generation_as_the_launcher_does() {
        const STREAMLINE: [&str; 5] = ["sl.interposer.dll", "sl.common.dll", "sl.dlss_g.dll", "sl.reflex.dll", "sl.pcl.dll"];
        let rtx_5090 = larp_gpu::sysprobe::DisplayFacts {
            vendor_id: 0x10DE,
            dedicated_vram: 32 << 30,
            nvidia_gen: Some(larp_gpu::sysprobe::NvidiaGen::Blackwell),
            hdr_capable: Some(true),
            vrr_capable: Some(true),
        };
        let caps_of = |name: &str, files: &[String], refresh_hz: Option<u32>| {
            let dir = temp_dir(name);
            for rel in files {
                let path = dir.join(rel);
                std::fs::create_dir_all(path.parent().unwrap()).expect("dir");
                std::fs::write(&path, b"").expect("dll");
            }
            hardware_probe_caps(&dir, Some(rtx_5090), || NvidiaArch::Blackwell50, true, None, None, None, None, refresh_hz)
        };
        let layout = |plugins: &str, provider: Option<&str>, skip: &str| {
            STREAMLINE
                .iter()
                .filter(|leaf| **leaf != skip)
                .map(|leaf| format!("{plugins}/{leaf}"))
                .chain(provider.map(|dir| format!("{dir}/nvngx_dlssg.dll")))
                .collect::<Vec<_>>()
        };
        let request = |fg_backend, vsync, frame_rate| PipelineIntent {
            upscaler: larp_settings_core::pipeline::Upscaler::Dlss,
            fg_backend,
            fg_multiplier: larp_settings_core::pipeline::FgMultiplier::X4,
            vsync,
            frame_rate,
            ..PipelineIntent::default()
        };
        for (name, files) in [
            ("sl-split", layout("streamline", Some("dlss"), "")),
            ("sl-together", layout("streamline", Some("streamline"), "")),
        ] {
            let caps = caps_of(name, &files, Some(144));
            for fg_backend in [FgBackend::DlssStreamline, FgBackend::Auto] {
                let effective = resolve_pipeline(&request(fg_backend, false, 0), &caps);
                assert_eq!(
                    (effective.fg_backend, effective.fg_multiplier.as_str()),
                    (FgBackend::DlssStreamline, "4x"),
                    "{name} {fg_backend:?}: {:?}",
                    effective.frame_gen
                );
                assert!(!matches!(effective.frame_gen.status, FeatureStatus::Blocked { .. }), "{name}");
            }
        }
        for (name, files) in [
            ("sl-no-dlss-g", layout("streamline", Some("dlss"), "sl.dlss_g.dll")),
            ("sl-no-provider", layout("streamline", None, "")),
        ] {
            let effective = resolve_pipeline(&request(FgBackend::DlssStreamline, false, 0), &caps_of(name, &files, Some(144)));
            assert_eq!(effective.fg_backend, FgBackend::Off, "{name}");
            assert!(matches!(effective.frame_gen.status, FeatureStatus::Blocked { .. }), "{name}: {:?}", effective.frame_gen);
        }
        let files = layout("streamline", Some("dlss"), "");
        for (refresh_hz, want) in [(Some(144), "4x"), (Some(60), "2x")] {
            let caps = caps_of("sl-refresh", &files, refresh_hz);
            let frame_rate = if refresh_hz == Some(144) { 60 } else { 0 };
            let effective = resolve_pipeline(&request(FgBackend::DlssStreamline, true, frame_rate), &caps);
            assert_eq!(effective.fg_multiplier.as_str(), want, "{refresh_hz:?} Hz, VSync, cap {frame_rate}");
        }
    }

    #[test]
    fn probing_the_machine_never_starts_the_d3d12_host() {
        const CHILD: &str = "LARP_TEST_PROBE_WITHOUT_HOST";
        const NAME: &str = "settings::boot::tests::probing_the_machine_never_starts_the_d3d12_host";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", NAME])
                .env(CHILD, "1")
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        assert!(!larp_gpu::host_started(), "nothing in this child starts the host first");
        let _ = probe_caps(Path::new("."));
        assert!(!larp_gpu::host_started(), "the startup probe must not create the D3D12 host");
    }

    #[test]
    fn an_amd_card_blocks_dlss_and_the_runtime_starts_without_it() {
        let doc = LmbDoc::parse("[graphics]\nupscaler = \"dlss\"\ndlss_nr = true\n");
        let caps = SystemCaps { gpu_vendor: GpuVendor::Amd, nvidia_arch: NvidiaArch::None, ..fail_open_caps() };
        let effective = resolve_pipeline(&PipelineIntent::from_lmb(&doc), &caps);
        let env = pipeline_env(&effective, Path::new("."), None);
        assert!(env.contains(&("LARP_UPSCALER", "off".to_owned())), "{env:?}");
        assert!(env.contains(&("LARP_DLSS_NR", "0".to_owned())), "{env:?}");
    }

    #[test]
    fn every_raw_choice_becomes_its_engine_number_and_unknown_entries_are_skipped() {
        for raw in RAW_BLOCK_REGISTRY {
            let texts: Vec<(String, f64)> = if raw.kind == BlockKind::Bool {
                vec![("off".to_owned(), 0.0), ("on".to_owned(), 1.0)]
            } else {
                raw.choices.iter().map(|choice| (choice.text.to_owned(), choice.value)).collect()
            };
            for (text, value) in texts {
                let doc = LmbDoc::parse(&format!("[raw_block]\n{} = \"{text}\"\n", raw.key));
                let want = RawStamp { key: raw.key, at: raw.offset, kind: raw.kind, value };
                assert_eq!(raw_stamps(&doc), vec![want], "{} {text}", raw.key);
            }
        }
        let doc = LmbDoc::parse("[raw_block]\nmirror_quality = \"insane\"\nnot_a_field = \"high\"\nasync_compute_enabled = true\n");
        let stamps = raw_stamps(&doc);
        assert_eq!(stamps.len(), 1, "{stamps:?}");
        assert_eq!((stamps[0].key, stamps[0].value), ("async_compute_enabled", 1.0));
    }
}
