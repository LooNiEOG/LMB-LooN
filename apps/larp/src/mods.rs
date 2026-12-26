//! Native mod DLL/ASI loader and MFG Unlocker loader for `larp`.
//!
//! - `LARP_MFG_UNLOCKER=1` (or `true`/`on`) or `LARP_MFG_UNLOCKER_DLL=<path>`: enables the
//!   built-in native MFG unlocker (`2x`–`6x` on RTX 40 Ada / RTX 50 Blackwell) and also loads
//!   an external MFG Unlocker DLL (`winmm.dll` or `MFGUnlocker.dll`) before the D3D12 device or
//!   Streamline initializes when present (picking Streamline automatically if external proxy +
//!   Streamline files exist on RTX 30/20-series GPUs via `fg_choice`).
//! - Built-in `mods\` loader: loads every `.dll` / `.asi` in `<larp-root>\mods`, `<exe-dir>\mods`,
//!   and `%LOCALAPPDATA%\larp\mods` (deduplicated by filename). Set `LARP_NO_MODS=1` to disable.
//!   Non-proxy `.dll` and `.asi` plugins load after the title image is ready. When an optional
//!   delegated plugin host (`LARP_PLUGIN_HOST=<dll>`) loads successfully, it owns neighboring
//!   `.asi` plugins; if the host fails to load, larp still tries those plugins itself.
//! - A `winmm.dll` proxy beside `larp.exe`: `winmm.dll` is delay-loaded (`build.rs`), so it is
//!   loaded here, first, by its full path, instead of while Windows starts the process (the
//!   log and the run summary say which `winmm.dll` was loaded and from where).
//! - `LARP_HOST_NAME=<file name>` (`host_name`): the main module goes by that name while all of
//!   the above load, for mods that only start in a host program they know.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Non-system `winmm.dll` proxy loaded beside `larp.exe` by [`load_winmm`].
static WINMM_PROXY: OnceLock<PathBuf> = OnceLock::new();

#[cfg(windows)]
fn without_load_dialogs<T>(load: impl FnOnce() -> Result<T, u32>) -> Result<T, u32> {
    use windows_sys::Win32::Foundation::GetLastError;
    use windows_sys::Win32::System::Diagnostics::Debug::{
        GetThreadErrorMode, SEM_FAILCRITICALERRORS, SEM_NOOPENFILEERRORBOX, SetThreadErrorMode,
    };

    struct RestoreErrorMode(u32);
    impl Drop for RestoreErrorMode {
        fn drop(&mut self) {
            // SAFETY: restore the mode saved on this thread by SetThreadErrorMode.
            unsafe { SetThreadErrorMode(self.0, std::ptr::null_mut()) };
        }
    }

    let mut previous = 0;
    // SAFETY: the flags are valid and the out pointer lives through the call.
    unsafe {
        let mode = GetThreadErrorMode() | SEM_FAILCRITICALERRORS | SEM_NOOPENFILEERRORBOX;
        if SetThreadErrorMode(mode, &mut previous) == 0 {
            return Err(GetLastError());
        }
    }
    let _restore = RestoreErrorMode(previous);
    load()
}

#[cfg(windows)]
fn load_library_wide(path: &[u16]) -> Result<windows_sys::Win32::Foundation::HMODULE, u32> {
    use windows_sys::Win32::Foundation::GetLastError;
    use windows_sys::Win32::System::LibraryLoader::LoadLibraryW;

    assert_eq!(path.last(), Some(&0));
    without_load_dialogs(|| {
        // SAFETY: the UTF-16 name or path is NUL-terminated.
        let handle = unsafe { LoadLibraryW(path.as_ptr()) };
        if handle.is_null() {
            Err(unsafe { GetLastError() })
        } else {
            Ok(handle)
        }
    })
}

#[cfg(windows)]
fn load_library(path: &Path) -> Result<(), u32> {
    use std::os::windows::ffi::OsStrExt;

    let wide: Vec<u16> = path.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    load_library_wide(&wide).map(|_| ())
}

#[cfg(not(windows))]
fn load_library(_path: &Path) -> Result<(), u32> {
    Err(0)
}

/// Optional delegated plugin-host DLL filename (`LARP_PLUGIN_HOST=<name.dll>`).
fn configured_plugin_host() -> Option<String> {
    let raw = std::env::var("LARP_PLUGIN_HOST").ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.contains(['/', '\\']) {
        return None;
    }
    Some(trimmed.to_ascii_lowercase())
}

/// Matches an XInput forwarding proxy that tries to bootstrap a delegated
/// plugin host early, using both UTF-16 marker literals so unrelated XInput
/// proxies keep their startup behavior.
fn is_plugin_host_xinput_proxy(bytes: &[u8], host_dll: &str, loader_log: &str) -> bool {
    [loader_log, host_dll].into_iter().all(|text| {
        let marker: Vec<u8> = text.encode_utf16().flat_map(u16::to_le_bytes).collect();
        bytes.windows(marker.len()).any(|window| window == marker)
    })
}

/// Select XInput while it is still delay-loaded. If a forwarding proxy would
/// bootstrap a configured plugin host early, load system XInput instead and
/// let the native plugin loader run after the title image is ready.
#[cfg(windows)]
pub(crate) fn load_xinput() -> anyhow::Result<()> {
    use anyhow::Context;
    use windows_sys::Win32::Foundation::GetLastError;
    use windows_sys::Win32::System::LibraryLoader::{LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW};

    let exe = std::env::current_exe()?;
    let Some(bin) = exe.parent() else { return Ok(()) };
    let proxy = bin.join("xinput1_4.dll");
    if !proxy.is_file() {
        return Ok(());
    }
    let bytes = std::fs::read(&proxy)?;
    let skip_proxy = configured_plugin_host().is_some_and(|host| {
        let stem = Path::new(&host).file_stem().and_then(|s| s.to_str()).unwrap_or(&host);
        let log = format!("{stem}Loader.log");
        is_plugin_host_xinput_proxy(&bytes, &host, &log)
    });
    if skip_proxy {
        let name: Vec<u16> = "xinput1_4.dll\0".encode_utf16().collect();
        without_load_dialogs(|| {
            // SAFETY: NUL-terminated name; System32 is the only directory searched.
            let handle = unsafe { LoadLibraryExW(name.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32) };
            if handle.is_null() {
                Err(unsafe { GetLastError() })
            } else {
                Ok(())
            }
        })
        .map_err(|code| std::io::Error::from_raw_os_error(code as i32))
        .context("loading system XInput for the native plugin loader")?;
        tracing::info!(path = %proxy.display(), "using system XInput and deferring plugin host to the native mod loader");
    } else if let Err(code) = load_library(&proxy) {
        tracing::warn!(path = %proxy.display(), error = code, "XInput proxy failed to load");
    }
    Ok(())
}

#[cfg(not(windows))]
pub(crate) fn load_xinput() -> anyhow::Result<()> {
    Ok(())
}

/// The VISE entry proxy a native install has in its `bin`, where the launcher
/// installs it. `larp.exe` is one folder up there, so neither Windows nor
/// [`load_xinput`] finds it. One beside `larp.exe` is loaded already.
fn vise_in_bin(exe_dir: &Path) -> Option<PathBuf> {
    let bin = exe_dir.join("bin");
    let proxy = bin.join("xinput1_4.dll");
    if exe_dir.join("xinput1_4.dll").is_file() || !bin.join("vise_core.dll").is_file() {
        return None;
    }
    const STARTS_VISE: &[u8] = b"vise_core_bootstrap";
    let ours = std::fs::read(&proxy).is_ok_and(|bytes| bytes.windows(STARTS_VISE.len()).any(|w| w == STARTS_VISE));
    ours.then_some(proxy)
}

/// Whether an external MFG Unlocker DLL was loaded.
pub fn winmm_proxy_loaded() -> bool {
    WINMM_PROXY.get().is_some()
}

pub fn mfg_loaded() -> bool {
    larp_hle::mfg::external_loaded() && !larp_hle::mfg::sm86_loaded()
}

/// Auto can use an available external proxy. On can also use the built-in path.
fn mfg_asked_with(has_external: bool, mode: larp_hle::mfg::Mode) -> bool {
    use larp_hle::mfg::Mode;
    mode == Mode::On || (mode == Mode::Auto && has_external)
}

fn auto_external_mfg_allowed(backend: Option<&str>, generator: Option<&str>, multiplier: Option<&str>, runtime_found: bool) -> bool {
    fn names(value: Option<&str>, tokens: &[&str]) -> bool {
        value.is_some_and(|value| tokens.iter().any(|token| value.trim().eq_ignore_ascii_case(token)))
    }

    runtime_found
        && !names(backend, &["ngx", "dlss_ngx", "native", "mvfg", "fsr", "xess", "off", "0", "false", "no"])
        && !names(generator, &["fsr", "xess", "mvfg"])
        && !names(multiplier, &["off", "0", "1x"])
}

fn unlocker_yields_to_framewarp(framewarp: bool, explicit_dll: bool) -> bool {
    framewarp && !explicit_dll
}

fn proxy_stands_down_builtin(is_system: bool, external_loaded: bool) -> bool {
    !is_system && !external_loaded
}

fn winmm_beside_exe() -> Option<PathBuf> {
    std::env::current_exe().ok().and_then(|exe| exe.parent().map(|dir| dir.join("winmm.dll")))
}

fn sm86_requested(flag: Option<&str>, explicit_dll: bool) -> bool {
    match flag.map(|value| value.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "true" | "on" | "yes") => true,
        Some("0" | "false" | "off" | "no") => false,
        _ => explicit_dll,
    }
}

fn sm86_candidates(explicit: Option<PathBuf>, exe: Option<&Path>, local: Option<&Path>) -> Vec<PathBuf> {
    if let Some(explicit) = explicit {
        return vec![explicit];
    }
    let exe_dir = exe.and_then(Path::parent);
    [
        exe_dir.map(|dir| dir.join("sm86")),
        exe_dir.map(|dir| dir.join("bin").join("sm86")),
        exe_dir.and_then(Path::parent).map(|root| root.join("bin").join("sm86")),
        local.map(|dir| dir.join("larp").join("sm86")),
    ]
    .into_iter()
    .flatten()
    .map(|dir| dir.join("version.dll"))
    .collect()
}

fn sm86_yields_to_framewarp(framewarp: bool, warp_with_fg: bool, explicit_dll: bool) -> bool {
    unlocker_yields_to_framewarp(framewarp, explicit_dll) && !warp_with_fg
}

fn load_sm86() -> bool {
    let explicit = std::env::var_os("LARP_SM86_FG_DLL").filter(|value| !value.is_empty()).map(PathBuf::from);
    let explicit_dll = explicit.is_some();
    if !sm86_requested(std::env::var("LARP_SM86_FG").ok().as_deref(), explicit_dll) {
        return false;
    }
    let warp_with_fg = std::env::var("LARP_FRAME_WARP_WITH_FG").is_ok_and(|value| sm86_requested(Some(&value), false));
    if sm86_yields_to_framewarp(larp_hle::framewarp::wanted(), warp_with_fg, explicit_dll) {
        tracing::warn!("dlssg_for_sm86 not loaded because Reflex 2 Frame Warp requires the native host-paced presenter");
        return false;
    }
    let exe = std::env::current_exe().ok();
    let local = std::env::var_os("LOCALAPPDATA").map(PathBuf::from);
    if !load_sm86_from(&sm86_candidates(explicit, exe.as_deref(), local.as_deref())) {
        return false;
    }
    let backend_named = std::env::var("LARP_FG_BACKEND").is_ok_and(|value| !value.trim().is_empty());
    match larp_hle::slfg::find_runtime() {
        Ok(dir) if !backend_named => {
            larp_hle::slfg::prefer();
            tracing::info!(streamline = %dir.display(), "frame generation: Streamline backend picked for dlssg_for_sm86 (LARP_FG_BACKEND is not set)");
        }
        Ok(_) => {}
        Err(missing) => tracing::warn!(
            file = missing.file,
            searched = %folders(&missing.searched),
            "dlssg_for_sm86 needs the Streamline DLLs, so frame generation will not start"
        ),
    }
    true
}

fn load_sm86_from(candidates: &[PathBuf]) -> bool {
    let Some(dll) = candidates.iter().find(|path| path.is_file()) else {
        tracing::warn!(searched = %folders(candidates), "dlssg_for_sm86 was asked for but version.dll was not found: running without it");
        eprintln!("dlssg_for_sm86 was not found: running without it.");
        return false;
    };
    match load_library(dll) {
        Ok(()) => {
            larp_hle::mfg::set_sm86_loaded(true);
            larp_hle::mfg::set_external_loaded(true);
            tracing::info!(path = %dll.display(), "dlssg_for_sm86 loaded");
            eprintln!("dlssg_for_sm86 loaded ({}).", dll.display());
            true
        }
        Err(code) => {
            tracing::warn!(path = %dll.display(), error = code, "dlssg_for_sm86 failed to load");
            eprintln!("dlssg_for_sm86 did not load (Windows error {code}): running without it.");
            false
        }
    }
}

fn load_frame_generation_proxy(
    load_sm86: impl FnOnce() -> bool,
    load_mfg: impl FnOnce() -> bool,
    adjacent_is_unlocker: impl FnOnce() -> bool,
) -> bool {
    if load_sm86() { adjacent_is_unlocker() } else { load_mfg() }
}

fn is_unlocker_beside_sm86(path: &Path, sm86_loaded: bool) -> bool {
    sm86_loaded && is_mfg_unlocker_dll(path, |path| std::fs::read(path).ok())
}

/// Where an external MFG Unlocker DLL (`winmm.dll` or `MFGUnlocker.dll`) is
/// looked for, in order: `LARP_MFG_UNLOCKER_DLL` alone when set, else the
/// `mfg` folders, falling back to a `winmm.dll` proxy beside `larp.exe`.
fn mfg_candidates() -> Vec<PathBuf> {
    if let Some(explicit) = std::env::var_os("LARP_MFG_UNLOCKER_DLL")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
    {
        return vec![explicit];
    }
    let mut dirs = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(bin_dir) = exe.parent() {
            dirs.push(bin_dir.join("mfg"));
            dirs.push(bin_dir.join("bin").join("mfg"));
            if let Some(root) = bin_dir.parent() {
                dirs.push(root.join("mfg"));
            }
        }
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA").map(PathBuf::from) {
        dirs.push(local.join("larp").join("mfg"));
        dirs.push(local.join("larp").join("mfg-unlocker"));
    }
    let mut candidates: Vec<PathBuf> = dirs
        .into_iter()
        .flat_map(|dir| [dir.join("winmm.dll"), dir.join("MFGUnlocker.dll")])
        .collect();
    if let Some(beside) = winmm_beside_exe() {
        candidates.push(beside);
    }
    candidates
}

/// What MFG Unlocker needs that is not there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Missing {
    /// Streamline's files (`larp_hle::slfg::find_runtime`).
    Streamline,
    /// The unlocker's own `winmm.dll`.
    Proxy,
    Both,
}

/// What is done about the frame generation backend at the start.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FgChoice {
    /// The Streamline backend is picked for the unlocker
    /// (`larp_hle::slfg::prefer`); else the backend is as without it.
    streamline: bool,
    /// What the one warning is of, if there is one.
    warn: Option<Missing>,
}

/// The frame generation backend with MFG Unlocker. The unlocker lets DLSS
/// frame generation through only once Streamline has started; on larp's own
/// NGX path it refuses every creation (`0xBAD00001`). So with the unlocker
/// asked for (`unlocker`), no backend named by the user (`backend_named`:
/// `LARP_FG_BACKEND` is set), Streamline's files found (`streamline`) and
/// the unlocker's `winmm.dll` found (`proxy`), Streamline is picked. A
/// backend the user named stands; without the unlocker nothing is done.
/// Whatever is missing is warned of once and the backend left as it was.
fn fg_choice(unlocker: bool, backend_named: bool, streamline: bool, proxy: bool) -> FgChoice {
    let leave = |warn| FgChoice { streamline: false, warn };
    if !unlocker {
        return leave(None);
    }
    if backend_named {
        // Streamline's own start says what it misses.
        return leave((!proxy).then_some(Missing::Proxy));
    }
    match (streamline, proxy) {
        (true, true) => FgChoice { streamline: true, warn: None },
        (false, true) => leave(Some(Missing::Streamline)),
        (true, false) => leave(Some(Missing::Proxy)),
        (false, false) => leave(Some(Missing::Both)),
    }
}

fn folders(paths: &[PathBuf]) -> String {
    let shown: Vec<String> = paths.iter().map(|p| p.display().to_string()).collect();
    if shown.is_empty() { "no folder".to_owned() } else { shown.join(", ") }
}

/// The one warning of [`fg_choice`]: each file missing, where it was looked
/// for and what follows, then what to do on a line of its own. `streamline` is what
/// `larp_hle::slfg::find_runtime` missed, `proxy` every path tried for the
/// unlocker's `winmm.dll`.
fn fg_warning(missing: Missing, streamline: Option<&larp_hle::slfg::MissingFile>, proxy: &[PathBuf]) -> String {
    let mut lines = Vec::new();
    if matches!(missing, Missing::Proxy | Missing::Both) {
        lines.push(format!(
            "MFG Unlocker: its winmm.dll was not found (looked for: {}), so it is not loaded",
            folders(proxy)
        ));
        lines.push("put it in the mfg folder beside larp.exe, or set LARP_MFG_UNLOCKER_DLL to the file".to_owned());
    }
    if matches!(missing, Missing::Streamline | Missing::Both) {
        let nowhere: &[PathBuf] = &[];
        let (file, searched) = streamline.map_or(("sl.interposer.dll", nowhere), |m| (m.file, m.searched.as_slice()));
        lines.push(format!(
            "MFG Unlocker: Streamline's {file} was not found (looked in: {}), so frame generation stays on the ngx \
             backend, where the unlocker refuses DLSS frame generation",
            folders(searched)
        ));
        lines.push(
            "put sl.interposer.dll, sl.common.dll, sl.dlss_g.dll, sl.reflex.dll and sl.pcl.dll in the streamline \
             folder beside larp.exe, or set LARP_STREAMLINE_DIR to their folder"
                .to_owned(),
        );
    }
    lines.join("\n  ")
}

fn should_use_builtin_unlocker(has_dll: bool, explicit_dll: bool, arch: larp_hle::mfg::Arch) -> bool {
    !has_dll && !explicit_dll && arch != larp_hle::mfg::Arch::AmpereTuring
}

fn builtin_mfg_arch(
    has_proxy: bool,
    explicit_dll: bool,
    probe: impl FnOnce() -> larp_hle::mfg::Arch,
) -> Option<larp_hle::mfg::Arch> {
    // An external proxy must load before a DXGI architecture probe.
    if has_proxy || explicit_dll {
        return None;
    }
    let arch = probe();
    should_use_builtin_unlocker(false, false, arch).then_some(arch)
}

/// Loads MFG Unlocker before D3D12 / Streamline initialization when
/// requested, and picks the frame generation backend it works with
/// ([`fg_choice`]). Returns true when the adjacent winmm candidate must
/// also be skipped by the ordinary WinMM loader.
fn load_mfg() -> bool {
    let explicit_dll = std::env::var_os("LARP_MFG_UNLOCKER_DLL").is_some_and(|v| !v.is_empty());
    let mode = larp_hle::mfg::mode();
    let searched = mfg_candidates();
    let dll = searched.iter().find(|p| p.is_file()).cloned();
    let beside_proxy = (!explicit_dll).then(|| WINMM_PROXY.get().cloned()).flatten();
    let has_proxy = dll.is_some() || beside_proxy.is_some();
    let adjacent = winmm_beside_exe().filter(|path| path.is_file());
    let same_path = |candidate: &Path, beside: &Path| {
        candidate.to_string_lossy().eq_ignore_ascii_case(&beside.to_string_lossy())
            || (explicit_dll && std::fs::canonicalize(candidate).ok().zip(std::fs::canonicalize(beside).ok())
                .is_some_and(|(a, b)| a == b))
    };
    let selected_adjacent = dll.as_deref().zip(adjacent.as_deref()).is_some_and(|(candidate, beside)| same_path(candidate, beside));
    if !mfg_asked_with(has_proxy || explicit_dll, mode) {
        return explicit_dll && selected_adjacent;
    }
    if unlocker_yields_to_framewarp(larp_hle::framewarp::wanted(), explicit_dll) {
        tracing::warn!(
            "MFG Unlocker DLL not loaded because Reflex 2 Frame Warp requires the native host-paced presenter"
        );
        return selected_adjacent || (mode == larp_hle::mfg::Mode::Auto && adjacent.is_some());
    }
    // Prefer the integrated Ada backend over the optional bundled proxy.
    // Respect an explicit provider, adjacent WinMM and the user's opt-out.
    if !explicit_dll && beside_proxy.is_none() && adjacent.is_none()
        && std::env::var("LMB_NATIVE_MFG").as_deref() != Ok("0")
        && std::env::current_exe().ok().is_some_and(|exe| exe.parent().is_some_and(|root| {
            dll.as_ref().is_some_and(|path| path == &root.join("bin/mfg/MFGUnlocker.dll"))
        }))
        && larp_hle::mfg::arch() == larp_hle::mfg::Arch::Ada
    {
        tracing::info!("Native MFG: integrated Ada backend selected");
        return false;
    }
    if let Some(arch) = builtin_mfg_arch(has_proxy, explicit_dll, larp_hle::mfg::arch) {
        tracing::info!(
            ?arch,
            "LARP_MFG_UNLOCKER=1: built-in native MFG unlocker active (no external mfg\\winmm.dll needed on RTX 40/50)"
        );
        return false;
    }
    let backend = std::env::var("LARP_FG_BACKEND").ok();
    let backend_named = backend.as_deref().is_some_and(|v| !v.trim().is_empty());
    let streamline = larp_hle::slfg::find_runtime();
    if mode == larp_hle::mfg::Mode::Auto && !explicit_dll
        && !auto_external_mfg_allowed(
            backend.as_deref(),
            std::env::var("LARP_FRAME_GENERATOR").ok().as_deref(),
            std::env::var("LARP_FRAME_GENERATION").ok().as_deref(),
            streamline.is_ok(),
        )
    {
        return adjacent.is_some();
    }
    let choice = fg_choice(true, backend_named, streamline.is_ok(), has_proxy);
    if let Some(missing) = choice.warn {
        tracing::warn!("{}", fg_warning(missing, streamline.as_ref().err(), &searched));
    }
    let already_loaded_beside = beside_proxy.as_ref().is_some_and(|proxy| {
        dll.as_ref().is_none_or(|d| {
            d.to_string_lossy()
                .eq_ignore_ascii_case(&proxy.to_string_lossy())
        })
    });
    if already_loaded_beside
        && let Some(proxy) = beside_proxy
    {
        larp_hle::mfg::set_external_loaded(true);
        if choice.streamline
            && let Ok(dir) = &streamline
        {
            larp_hle::slfg::prefer();
            tracing::info!(
                streamline = %dir.display(),
                "frame generation: Streamline backend picked for MFG Unlocker (LARP_FG_BACKEND is not set)"
            );
        }
        tracing::info!(
            path = %proxy.display(),
            "MFG Unlocker active via winmm.dll proxy already loaded beside larp.exe (Backspace opens its menu)"
        );
        eprintln!("MFG Unlocker active ({}). Backspace opens its menu.", proxy.display());
        warn_ampere_external_unlocker_dlss();
        return false;
    }
    let Some(dll) = dll else { return false };
    match load_library(&dll) {
        Ok(()) => {
            larp_hle::mfg::set_external_loaded(true);
            if choice.streamline
                && let Ok(dir) = &streamline
            {
                larp_hle::slfg::prefer();
                tracing::info!(
                    streamline = %dir.display(),
                    "frame generation: Streamline backend picked for MFG Unlocker (LARP_FG_BACKEND is not set)"
                );
            }
            tracing::info!(path = %dll.display(), "MFG Unlocker loaded (Backspace opens its menu)");
            eprintln!("MFG Unlocker loaded ({}). Backspace opens its menu.", dll.display());
            warn_ampere_external_unlocker_dlss();
        }
        Err(code) => {
            tracing::warn!(path = %dll.display(), error = code, "MFG Unlocker failed to load");
            eprintln!("MFG Unlocker did not load (Windows error {code}): running without it.");
        }
    }
    false
}

/// External MFG Unlocker detours NGX; on Ampere/Turing that often breaks larp's
/// direct DLSS SuperSampling init (`0xBAD00004`) while Streamline FG still works
/// (#818, #1080). Ada/Blackwell use the built-in unlocker path above and skip this.
fn warn_ampere_external_unlocker_dlss() {
    if !matches!(larp_hle::mfg::arch(), larp_hle::mfg::Arch::AmpereTuring) {
        return;
    }
    tracing::warn!(
        "MFG Unlocker (external): on RTX 20/30 the unlocker's NGX detours often make larp's DLSS \
         upscaler fail with 0xBAD00004; Streamline frame generation still works. For DLSS \
         SuperSampling, set mfg_unlocker = \"off\" and remove the unlocker's bin\\winmm.dll \
         if installed there (see #818 / #1080)."
    );
}

/// Installed mods in load order after global filename deduplication.
#[derive(Default)]
struct ModPlan {
    early: Vec<PathBuf>,
    late: DeferredMods,
    skipped: Vec<PathBuf>,
}

#[derive(Default)]
pub(crate) struct DeferredMods(Vec<DeferredMod>);

enum DeferredMod {
    Library(PathBuf),
    PluginHost { dll: PathBuf, plugins: Vec<PathBuf> },
}

fn has_ext(path: &Path, ext: &str) -> bool {
    path.extension().is_some_and(|value| value.eq_ignore_ascii_case(ext))
}

const XINPUT_PROXIES: [&str; 6] = [
    "xinput1_1.dll",
    "xinput1_2.dll",
    "xinput1_3.dll",
    "xinput1_4.dll",
    "xinput9_1_0.dll",
    "xinputuap.dll",
];

const OTHER_PROXIES: [&str; 14] = [
    "dxgi.dll",
    "d3d9.dll",
    "d3d11.dll",
    "d3d12.dll",
    "dinput8.dll",
    "winmm.dll",
    "version.dll",
    "winhttp.dll",
    "dsound.dll",
    "mfgunlocker.dll",
    "nvngx.dll",
    "nvngx_dlss.dll",
    "nvngx_dlssd.dll",
    "nvngx_dlssg.dll",
];

fn is_xinput_proxy(name: &str) -> bool {
    XINPUT_PROXIES.contains(&name)
}

fn is_proxy_dll(name: &str) -> bool {
    is_xinput_proxy(name) || OTHER_PROXIES.contains(&name)
}

fn is_plugin_host_forwarder(path: &Path, host_dll: Option<&str>) -> bool {
    let Some(host) = host_dll else { return false };
    let stem = Path::new(host).file_stem().and_then(|s| s.to_str()).unwrap_or(host);
    let log = format!("{stem}Loader.log");
    std::fs::read(path).is_ok_and(|bytes| is_plugin_host_xinput_proxy(&bytes, host, &log))
}

fn plan_mods(folders: impl IntoIterator<Item = Vec<PathBuf>>) -> ModPlan {
    let host = configured_plugin_host();
    plan_mods_with(folders, host.as_deref(), |p| is_plugin_host_forwarder(p, host.as_deref()))
}

fn plan_mods_with(
    folders: impl IntoIterator<Item = Vec<PathBuf>>,
    plugin_host: Option<&str>,
    forwards_host: impl Fn(&Path) -> bool,
) -> ModPlan {
    let mut plan = ModPlan::default();
    let mut seen = HashSet::new();
    for mut files in folders {
        files.sort();
        let unique: Vec<_> = files
            .into_iter()
            .filter_map(|path| {
                let name = path.file_name()?.to_string_lossy().to_ascii_lowercase();
                if is_xinput_proxy(&name) && forwards_host(&path) {
                    plan.skipped.push(path);
                    return None;
                }
                seen.insert(name.clone()).then_some((path, name))
            })
            .collect();
        let has_host = plugin_host.is_some_and(|h| unique.iter().any(|(_, name)| name == h));
        let mut plugins: Vec<_> = if has_host {
            unique
                .iter()
                .filter(|(path, _)| has_ext(path, "asi"))
                .map(|(path, _)| path.clone())
                .collect()
        } else {
            Vec::new()
        };
        for (path, name) in unique {
            if plugin_host.is_some_and(|h| name == h) {
                plan.late.0.push(DeferredMod::PluginHost {
                    dll: path,
                    plugins: std::mem::take(&mut plugins),
                });
            } else if has_host && has_ext(&path, "asi") {
                // Delegated to the sibling plugin host DLL.
            } else if is_proxy_dll(&name) {
                plan.early.push(path);
            } else {
                plan.late.0.push(DeferredMod::Library(path));
            }
        }
    }
    plan
}

/// Skip macOS AppleDouble sidecars before looking at the extension.
fn is_mod_file(path: &Path) -> bool {
    path.file_name().is_some_and(|name| !name.as_encoded_bytes().starts_with(b"._")) && path.is_file()
}

/// Only include the native plugins that the mod loader can load.
fn read_dir_mods(dir: PathBuf) -> Option<Vec<PathBuf>> {
    let entries = std::fs::read_dir(dir).ok()?;
    Some(
        entries
            .flatten()
            .map(|entry| entry.path())
            .filter(|p| is_mod_file(p) && (has_ext(p, "dll") || has_ext(p, "asi")))
            .collect(),
    )
}

/// If the exe folder itself holds a configured plugin host, only scan it and adjacent ASIs.
fn bin_plugin_host_files(bin_dir: &Path, host_dll: &str) -> Option<Vec<PathBuf>> {
    let entries: Vec<PathBuf> = std::fs::read_dir(bin_dir)
        .ok()?
        .flatten()
        .map(|entry| entry.path())
        .filter(|p| is_mod_file(p))
        .collect();
    let has_host = entries
        .iter()
        .any(|p| p.file_name().is_some_and(|n| n.eq_ignore_ascii_case(host_dll)));
    if !has_host {
        return None;
    }
    Some(
        entries
            .into_iter()
            .filter(|p| {
                p.file_name().is_some_and(|n| n.eq_ignore_ascii_case(host_dll))
                    || has_ext(p, "asi")
            })
            .collect(),
    )
}

fn is_mfg_unlocker_dll(path: &Path, read_proxy: impl FnOnce(&Path) -> Option<Vec<u8>>) -> bool {
    let Some(name) = path.file_name() else { return false };
    if name.eq_ignore_ascii_case("MFGUnlocker.dll") {
        return true;
    }
    if !name.eq_ignore_ascii_case("winmm.dll") {
        return false;
    }
    read_proxy(path).is_some_and(|bytes| {
        ["MFGUnlocker", "MFG Unlocker"].into_iter().any(|marker| {
            let wide: Vec<u8> = marker.encode_utf16().flat_map(u16::to_le_bytes).collect();
            bytes.windows(marker.len()).any(|part| part.eq_ignore_ascii_case(marker.as_bytes()))
                || bytes.windows(wide.len()).any(|part| part.eq_ignore_ascii_case(&wide))
        })
    })
}

fn mark_external_mfg(path: &Path) {
    if is_mfg_unlocker_dll(path, |path| std::fs::read(path).ok()) {
        larp_hle::mfg::set_external_loaded(true);
        tracing::info!(path = %path.display(), "external MFG Unlocker detected");
    }
}

fn load_mod(path: &Path) -> bool {
    let name = path.file_stem().unwrap_or_default().to_string_lossy();
    if is_unlocker_beside_sm86(path, larp_hle::mfg::sm86_loaded()) {
        tracing::warn!(path = %path.display(), "MFG Unlocker not loaded because dlssg_for_sm86 is active");
        return false;
    }
    match load_library(path) {
        Ok(()) => {
            mark_external_mfg(path);
            tracing::info!(mod_name = %name, path = %path.display(), "mod loaded");
            eprintln!("Mod {name} loaded ({}).", path.display());
            true
        }
        Err(code) => {
            tracing::warn!(mod_name = %name, path = %path.display(), error = code, "mod failed to load");
            eprintln!("Mod {name} did not load (Windows error {code}): running without it.");
            false
        }
    }
}

const EXTERNAL_ACHIEVEMENT_DLLS: &[&str] = &[
    "achievements.dll",
    "achievements-with-graphics.dll",
    "local_achievements.dll",
    "vicetrack.dll",
    "rage9_ach_notifier.dll",
    "meritline.dll",
];

fn is_external_achievement_dll(path: &Path) -> bool {
    path.file_name().is_some_and(|name| {
        EXTERNAL_ACHIEVEMENT_DLLS
            .iter()
            .any(|known| name.eq_ignore_ascii_case(known))
    })
}

fn detect_external_achievement_mod(plan: &ModPlan) -> Option<String> {
    for path in &plan.early {
        if is_external_achievement_dll(path) {
            return path.file_name().map(|n| n.to_string_lossy().into_owned());
        }
    }
    for module in &plan.late.0 {
        match module {
            DeferredMod::Library(path) => {
                if is_external_achievement_dll(path) {
                    return path.file_name().map(|n| n.to_string_lossy().into_owned());
                }
            }
            DeferredMod::PluginHost { dll, plugins } => {
                for path in std::iter::once(dll).chain(plugins.iter()) {
                    if is_external_achievement_dll(path) {
                        return path.file_name().map(|n| n.to_string_lossy().into_owned());
                    }
                }
            }
        }
    }
    None
}

impl DeferredMods {
    pub(crate) fn libraries(&self) -> impl Iterator<Item = &Path> {
        self.0.iter().flat_map(|module| {
            let (dll, plugins) = match module {
                DeferredMod::Library(path) => (path, [].as_slice()),
                DeferredMod::PluginHost { dll, plugins } => (dll, plugins.as_slice()),
            };
            std::iter::once(dll).chain(plugins).map(PathBuf::as_path)
        })
    }

    pub(crate) fn contains_library(&self, name: &str) -> bool {
        self.0.iter().any(|module| {
            let path = match module {
                DeferredMod::Library(path) | DeferredMod::PluginHost { dll: path, .. } => path,
            };
            path.file_name().is_some_and(|filename| filename.eq_ignore_ascii_case(name))
        })
    }

    fn load_with(self, mut load: impl FnMut(&Path) -> bool) {
        for module in self.0 {
            match module {
                DeferredMod::Library(path) => {
                    load(&path);
                }
                DeferredMod::PluginHost { dll, plugins } => {
                    let loaded = load(&dll);
                    for plugin in plugins {
                        if loaded {
                            tracing::info!(path = %plugin.display(), host = %dll.display(), "plugin left to delegated host");
                        } else {
                            load(&plugin);
                        }
                    }
                }
            }
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// With a native install's VISE ([`vise_in_bin`]) ahead of the others,
    /// which may ask for its ViceHook. It finds the title's image as soon as
    /// it starts, so it is not loaded before the image is checked and ready.
    pub(crate) fn with_native_vise(mut self) -> Self {
        if !mods_disabled()
            && let Ok(exe) = std::env::current_exe()
            && let Some(proxy) = exe.parent().and_then(vise_in_bin)
        {
            // Windows looks for a mod's ViceHook beside larp.exe, not in bin,
            // but takes one of that name which is already loaded.
            let hook = proxy.with_file_name("ViceHook.dll");
            if hook.is_file() && !exe.with_file_name("ViceHook.dll").is_file() {
                self.0.insert(0, DeferredMod::Library(hook));
            }
            self.0.insert(0, DeferredMod::Library(proxy));
        }
        self
    }

    /// Load title patching mods after image writes, while preserving the optional host alias.
    pub(crate) fn load(self) {
        if !self.0.is_empty() {
            let _host = crate::host_name::apply();
            self.load_with(load_mod);
        }
    }
}

const CLEAN_LAUNCH_ENV: [(&str, Option<&str>); 5] = [
    ("LARP_NO_MODS", Some("1")),
    ("LARP_SM86_FG", Some("0")),
    ("LARP_SM86_FG_DLL", None),
    ("LARP_MFG_UNLOCKER", Some("0")),
    ("LARP_MFG_UNLOCKER_DLL", None),
];

static CLEAN_LAUNCH: OnceLock<bool> = OnceLock::new();

fn no_mods_asked() -> bool {
    std::env::var("LARP_NO_MODS").is_ok_and(|v| v.trim() == "1")
}

pub(crate) fn latch_clean_launch() -> bool {
    *CLEAN_LAUNCH.get_or_init(|| {
        let clean = no_mods_asked();
        if clean {
            for (var, value) in CLEAN_LAUNCH_ENV {
                match value {
                    Some(value) => unsafe { std::env::set_var(var, value) },
                    None => unsafe { std::env::remove_var(var) },
                }
            }
        }
        clean
    })
}

pub(crate) fn clean_launch_owns(var: &str) -> bool {
    CLEAN_LAUNCH_ENV.iter().any(|(owned, _)| owned.eq_ignore_ascii_case(var))
}

fn mods_disabled() -> bool {
    CLEAN_LAUNCH.get().is_some_and(|&clean| clean) || no_mods_asked()
}

fn plan_installed_mods() -> ModPlan {
    if mods_disabled() {
        return ModPlan::default();
    }
    let mut folders: Vec<Vec<PathBuf>> = Vec::new();
    if let Ok(exe) = std::env::current_exe()
        && let Some(bin_dir) = exe.parent()
    {
        if let Some(root) = bin_dir.parent()
            && let Some(files) = read_dir_mods(root.join("mods"))
        {
            folders.push(files);
        }
        if let Some(files) = read_dir_mods(bin_dir.join("mods")) {
            folders.push(files);
        }
        if let Some(host_dll) = configured_plugin_host() {
            let already_has_host = folders.iter().flatten().any(|p| {
                p.file_name().is_some_and(|n| n.eq_ignore_ascii_case(&host_dll))
            });
            if !already_has_host
                && let Some(beside) = bin_plugin_host_files(bin_dir, &host_dll)
            {
                folders.push(beside);
            }
        }
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA")
        && let Some(files) = read_dir_mods(PathBuf::from(local).join("larp").join("mods"))
    {
        folders.push(files);
    }
    plan_mods(folders)
}

/// Load early proxies and mods under the host alias. Return title patching mods
/// for the post-map phase, then restore the real host name.
pub(crate) fn load_early(host: crate::host_name::Guard) -> DeferredMods {
    let skip_adjacent_winmm = mods_disabled() || load_frame_generation_proxy(load_sm86, load_mfg, || {
        winmm_beside_exe().is_some_and(|path| is_unlocker_beside_sm86(&path, true))
    });
    load_winmm(host.shown_as(), skip_adjacent_winmm);
    let plan = plan_installed_mods();
    if let Some(mod_dll) = detect_external_achievement_mod(&plan) {
        tracing::info!(
            mod_dll = %mod_dll,
            "external achievement mod detected; built-in toasts and chime yield under toasts=auto while local tracking stays active"
        );
        larp_hle::achievements::set_external_mod_detected(Some(mod_dll));
    } else {
        larp_hle::achievements::set_external_mod_detected(None);
    }
    for path in &plan.skipped {
        tracing::info!(path = %path.display(), "skipping the plugin-host XInput forwarder; the native plugin loader starts it");
    }
    for path in &plan.early {
        load_mod(path);
    }
    drop(host);
    plan.late
}

/// Loads (or finds) `winmm.dll` and says which one it is: the proxy beside
/// `larp.exe`, loaded by its full path, or Windows' own. Skips loading if
/// an external MFG Unlocker already loaded.
#[cfg(windows)]
fn load_winmm(host_name: Option<&str>, skip_adjacent: bool) {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::System::LibraryLoader::{
        GetModuleFileNameW, GetModuleHandleW, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
    };
    use windows_sys::Win32::System::SystemInformation::GetSystemDirectoryW;

    if mfg_loaded() {
        let name: Vec<u16> = "winmm.dll\0".encode_utf16().collect();
        // SAFETY: NUL-terminated name.
        let module = unsafe { GetModuleHandleW(name.as_ptr()) };
        if !module.is_null() {
            let mut path = [0u16; 520];
            // SAFETY: our own buffer and its length.
            let n = unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) };
            let path = String::from_utf16_lossy(&path[..n as usize]);
            let host = host_name.map_or("real name".to_owned(), |n| format!("shown as {n}"));
            tracing::info!(path = %path, host = %host, "winmm.dll already loaded by MFG Unlocker");
            println!("mods           winmm.dll: {path} (MFG Unlocker, already loaded); program {host} while it loaded");
        } else {
            tracing::debug!("mods: skipping load_winmm (external MFG Unlocker already active)");
        }
        return;
    }

    fn wide(s: &std::ffi::OsStr) -> Vec<u16> {
        s.encode_wide().chain(Some(0)).collect()
    }
    let beside = winmm_beside_exe().filter(|p| p.is_file());
    let name = wide("winmm.dll".as_ref());
    // SAFETY: NUL-terminated name.
    let mut module = unsafe { GetModuleHandleW(name.as_ptr()) };
    let already = !module.is_null();
    if module.is_null() {
        if skip_adjacent {
            // SAFETY: NUL-terminated name; System32 is the only directory searched.
            module = unsafe { LoadLibraryExW(name.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32) };
        } else {
            let target = beside.as_ref().map_or(name.clone(), |p| wide(p.as_os_str()));
            module = load_library_wide(&target).unwrap_or(std::ptr::null_mut());
        }
    }
    if module.is_null() {
        tracing::warn!("winmm.dll did not load");
        eprintln!("mods: winmm.dll did not load.");
        return;
    }
    let mut path = [0u16; 520];
    // SAFETY: our own buffer and its length.
    let n = unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) };
    let path = String::from_utf16_lossy(&path[..n as usize]);
    let mut system = [0u16; 260];
    // SAFETY: our own buffer and its length.
    let n = unsafe { GetSystemDirectoryW(system.as_mut_ptr(), system.len() as u32) };
    let system = String::from_utf16_lossy(&system[..n as usize]).to_ascii_lowercase();
    let is_system = path.to_ascii_lowercase().starts_with(&system);
    if !is_system {
        let _ = WINMM_PROXY.set(PathBuf::from(&path));
    }
    if proxy_stands_down_builtin(is_system, larp_hle::mfg::external_loaded()) {
        larp_hle::mfg::set_winmm_proxy_loaded(true);
    }
    if !is_system {
        mark_external_mfg(Path::new(&path));
    }
    let kind = if is_system { "Windows' own" } else { "proxy beside larp" };
    let when = if already { "already loaded at startup" } else { "loaded now" };
    let host = host_name.map_or("real name".to_owned(), |n| format!("shown as {n}"));
    tracing::info!(path = %path, kind, when, host = %host, "winmm.dll");
    println!("mods           winmm.dll: {path} ({kind}, {when}); program {host} while it loaded");
    if !is_system && !larp_hle::mfg::sm86_loaded() && !mfg_asked_with(true, larp_hle::mfg::mode()) {
        tracing::info!(
            "if this winmm.dll is MFG Unlocker, enable F10 -> Start -> MFG Unlocker (or LARP_MFG_UNLOCKER=1) and place Streamline DLLs in bin\\streamline\\; the built-in RTX 40 unlocker stays off beside it"
        );
    }
    if skip_adjacent && is_system {
        tracing::info!("using system winmm.dll after declining the adjacent MFG Unlocker candidate");
    } else if skip_adjacent {
        tracing::warn!("a non-system winmm.dll was already loaded when the adjacent MFG Unlocker candidate was declined");
    } else if is_system && beside.is_some() {
        tracing::warn!("a winmm.dll beside larp.exe exists, but Windows' own is the one loaded");
        println!("mods           winmm.dll beside larp.exe NOT in use: Windows' own was loaded first");
    }
}

#[cfg(not(windows))]
fn load_winmm(_host_name: Option<&str>, _skip_adjacent: bool) {}

#[cfg(test)]
mod sm86_tests {
    use super::*;
    use std::cell::RefCell;

    #[test]
    fn the_native_and_hosted_installs_find_the_same_proxy_in_a_fixed_order() {
        let root = Path::new("install");
        let local = Path::new("local");
        let found = |exe: &Path| sm86_candidates(None, Some(exe), Some(local));
        let installed = root.join("bin").join("sm86").join("version.dll");
        let fallback = local.join("larp").join("sm86").join("version.dll");
        let native = found(&root.join("game.exe"));
        assert_eq!(native[..2], [root.join("sm86").join("version.dll"), installed.clone()]);
        assert_eq!(native.last(), Some(&fallback));
        let hosted = found(&root.join("bin").join("larp.exe"));
        assert_eq!(
            hosted,
            [
                installed.clone(),
                root.join("bin").join("bin").join("sm86").join("version.dll"),
                installed,
                fallback,
            ]
        );
        let explicit = PathBuf::from("custom.dll");
        assert_eq!(sm86_candidates(Some(explicit.clone()), Some(&root.join("game.exe")), Some(local)), [explicit]);
        assert!(sm86_candidates(None, None, None).is_empty());
    }

    #[test]
    fn only_a_switch_or_a_named_dll_asks_for_it_and_an_off_switch_wins() {
        for on in ["1", "true", "ON", " yes "] {
            assert!(sm86_requested(Some(on), false) && sm86_requested(Some(on), true), "{on}");
        }
        for off in ["0", "false", "off", "No"] {
            assert!(!sm86_requested(Some(off), false) && !sm86_requested(Some(off), true), "{off}");
        }
        for unset in [None, Some(""), Some("junk")] {
            assert!(!sm86_requested(unset, false) && sm86_requested(unset, true), "{unset:?}");
        }
    }

    #[test]
    fn it_yields_to_framewarp_unless_fg_is_allowed_or_its_dll_is_named() {
        for with_fg in [false, true] {
            for explicit in [false, true] {
                assert!(!sm86_yields_to_framewarp(false, with_fg, explicit));
                assert_eq!(sm86_yields_to_framewarp(true, with_fg, explicit), !with_fg && !explicit);
            }
        }
    }

    #[test]
    fn the_unlocker_is_tried_only_after_sm86_did_not_load() {
        for (loaded, adjacent, legacy) in [
            (true, true, false),
            (true, false, true),
            (false, true, false),
            (false, false, true),
        ] {
            let calls = RefCell::new(Vec::new());
            let skip = load_frame_generation_proxy(
                || {
                    calls.borrow_mut().push("sm86");
                    loaded
                },
                || {
                    calls.borrow_mut().push("mfg");
                    legacy
                },
                || adjacent,
            );
            assert_eq!(*calls.borrow(), if loaded { vec!["sm86"] } else { vec!["sm86", "mfg"] });
            assert_eq!(skip, if loaded { adjacent } else { legacy });
        }
    }

    #[test]
    fn an_installed_unlocker_is_left_out_only_while_sm86_is_loaded() {
        for (name, unlocker) in [("MFGUnlocker.dll", true), ("ModMee.dll", false), ("dinput8.dll", false)] {
            assert_eq!(is_unlocker_beside_sm86(Path::new(name), true), unlocker, "{name}");
            assert!(!is_unlocker_beside_sm86(Path::new(name), false), "{name}");
        }
    }

    #[cfg(windows)]
    #[test]
    fn loading_marks_the_proxy_active_and_a_missing_or_broken_file_changes_nothing() {
        let state = || (larp_hle::mfg::sm86_loaded(), larp_hle::mfg::external_loaded(), mfg_loaded());
        let dir = std::env::temp_dir().join(format!("larp-sm86-load-{}", std::process::id()));
        let broken = dir.join("broken").join("version.dll");
        let good = dir.join("good").join("version.dll");
        for path in [&broken, &good] {
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        }
        std::fs::write(&broken, b"not a library").unwrap();
        let system = PathBuf::from(std::env::var_os("SystemRoot").unwrap()).join("System32").join("version.dll");
        std::fs::copy(system, &good).unwrap();

        let before = state();
        assert!(!before.0);
        assert!(!load_sm86_from(&[dir.join("absent").join("version.dll")]));
        assert!(!load_sm86_from(std::slice::from_ref(&broken)));
        assert_eq!(state(), before);
        assert!(load_sm86_from(&[dir.join("absent").join("version.dll"), good.clone()]));
        assert_eq!(state(), (true, true, false));
        assert!(larp_hle::mfg::status_note().unwrap().contains("dlssg_for_sm86"));
        larp_hle::mfg::set_sm86_loaded(false);
        larp_hle::mfg::set_external_loaded(before.1);
    }
}

#[cfg(all(test, windows))]
mod clean_launch_tests {
    use super::*;

    const CHILD: &str = "LARP_TEST_CLEAN_LAUNCH";
    const NAME: &str = "mods::clean_launch_tests::a_clean_launch_loads_no_proxy_or_mod_whatever_the_saved_overrides_say";

    #[test]
    fn a_clean_launch_loads_no_proxy_or_mod_whatever_the_saved_overrides_say() {
        if let Ok(case) = std::env::var(CHILD) {
            return start(&case);
        }
        for case in ["clean_blank", "clean_restored", "clean_lower_case", "modded"] {
            let mut child = std::process::Command::new(std::env::current_exe().unwrap());
            child.args(["--exact", NAME]).env(CHILD, case);
            for (var, _) in CLEAN_LAUNCH_ENV {
                child.env_remove(var);
            }
            child.env_remove("LARP_AUDIO_RING_8");
            if case != "modded" {
                child.env("LARP_NO_MODS", "1").env("LARP_SM86_FG", "0");
            }
            let output = child.output().unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(output.status.success() && stdout.contains("1 passed"), "{case}: {stdout}{}", String::from_utf8_lossy(&output.stderr));
        }
    }

    fn start(case: &str) {
        use larp_hle::settings::lmb_config;
        let dir = std::env::temp_dir().join(format!("larp-clean-launch-{}", std::process::id()));
        let mods = dir.join("larp").join("mods");
        std::fs::create_dir_all(&mods).unwrap();
        let system = PathBuf::from(std::env::var_os("SystemRoot").unwrap()).join("System32").join("version.dll");
        let proxy = dir.join("version.dll");
        std::fs::copy(&system, &proxy).unwrap();
        std::fs::copy(&system, mods.join("example.dll")).unwrap();
        unsafe { std::env::set_var("LOCALAPPDATA", &dir) };
        let dll = proxy.display();
        let overrides = match case {
            "clean_restored" => format!("LARP_NO_MODS = '0'\nLARP_SM86_FG = '1'\nLARP_MFG_UNLOCKER = '1'\nLARP_SM86_FG_DLL = '{dll}'\nLARP_MFG_UNLOCKER_DLL = '{dll}'\n"),
            "clean_lower_case" => format!("larp_no_mods = ''\nlarp_sm86_fg = ''\nlarp_mfg_unlocker = ''\nlarp_sm86_fg_dll = '{dll}'\n"),
            _ => format!("LARP_NO_MODS = ''\nLARP_SM86_FG = ''\nLARP_MFG_UNLOCKER = ''\nLARP_SM86_FG_DLL = '{dll}'\n"),
        };
        let config = dir.join("lmb.toml");
        let is_clamped = case == "clean_restored";
        std::fs::write(&config, format!("[graphics]\nsm86_fg = 'on'\n[audio]\nlegacy_audio_clamp = {is_clamped}\n[overrides]\nLARP_REFLEX = 'boost'\n{overrides}")).unwrap();
        lmb_config::set_active_path(lmb_config::resolve_active_path(Some(&config)));

        let host = crate::host_name::apply();
        crate::run::menu_choices(&dir.join("title.exe"), None, None);
        let late = load_early(host);
        let plan = plan_installed_mods();
        let planned = !late.0.is_empty() || !plan.early.is_empty() || !plan.late.0.is_empty();

        assert_eq!(std::env::var("LARP_REFLEX").as_deref(), Ok("boost"), "other overrides still apply");
        assert_eq!(std::env::var("LARP_AUDIO_RING_8").as_deref() == Ok("0"), is_clamped, "only the saved clamp turns the audio ring off");
        if case == "modded" {
            assert!(larp_hle::mfg::sm86_loaded(), "the named proxy loads without a clean launch");
            assert!(planned, "the installed mod is found without a clean launch");
        } else {
            for (var, value) in CLEAN_LAUNCH_ENV {
                assert_eq!(std::env::var(var).ok().as_deref(), value, "{var}");
            }
            assert!(!larp_hle::mfg::sm86_loaded() && !larp_hle::mfg::external_loaded());
            assert!(!planned, "no installed mod is planned");
        }
        let _ = std::fs::remove_dir_all(dir);
    }
}

#[cfg(test)]
mod mod_phase_tests {
    use super::*;

    fn folder(dir: &str, files: &[&str]) -> Vec<PathBuf> {
        files.iter().map(|name| Path::new(dir).join(name)).collect()
    }

    #[test]
    fn detects_mfg_unlocker_dll_and_marked_winmm_proxies() {
        assert!(is_mfg_unlocker_dll(Path::new("mFgUnLoCkEr.DlL"), |_| None));
        assert!(is_mfg_unlocker_dll(Path::new("WinMM.DLL"), |_| Some(b"binary MFG Unlocker".to_vec())));
        let marker = "mfgunlocker".encode_utf16().flat_map(u16::to_le_bytes).collect::<Vec<_>>();
        assert!(is_mfg_unlocker_dll(Path::new("winmm.dll"), |_| Some(marker)));
        assert!(!is_mfg_unlocker_dll(Path::new("winmm.dll"), |_| Some(b"ordinary proxy".to_vec())));
        assert!(!is_mfg_unlocker_dll(Path::new("MFGUnlocker.asi"), |_| None));
    }

    #[test]
    fn the_load_plan_lists_every_library_with_the_plugins_of_its_host() {
        let files = ["host.dll", "native_input.dll", "truekeys.asi"].map(PathBuf::from).to_vec();
        let plan = plan_mods_with([files], Some("host.dll"), |_| false);
        let mut listed: Vec<_> = plan.late.libraries().map(Path::to_path_buf).collect();
        listed.sort();
        assert_eq!(listed, ["host.dll", "native_input.dll", "truekeys.asi"].map(PathBuf::from));
    }

    #[test]
    fn detects_only_the_native_input_dll_in_the_mod_load_plan() {
        let plan = plan_mods_with([vec![PathBuf::from("NATIVE_Input.DLL")]], None, |_| false);
        assert!(plan.late.contains_library("native_input.dll"));
        let plan = plan_mods_with([vec![PathBuf::from("native_input.asi")]], None, |_| false);
        assert!(!plan.late.contains_library("native_input.dll"));
    }

    #[test]
    fn only_the_plugin_host_xinput_proxy_is_recognised() {
        let wide = |text: &str| text.encode_utf16().flat_map(u16::to_le_bytes).collect::<Vec<_>>();
        assert!(!is_plugin_host_xinput_proxy(&wide("other-proxy"), "PluginHost.dll", "PluginHostLoader.log"));
        assert!(!is_plugin_host_xinput_proxy(&wide("PluginHost.dll"), "PluginHost.dll", "PluginHostLoader.log"));
        assert!(!is_plugin_host_xinput_proxy(&wide("PluginHostLoader.log"), "PluginHost.dll", "PluginHostLoader.log"));
        assert!(is_plugin_host_xinput_proxy(
            &wide("PluginHost.dll\0path\\PluginHostLoader.log\0"),
            "PluginHost.dll",
            "PluginHostLoader.log",
        ));
    }

    #[test]
    fn plugin_host_owns_neighboring_asi_after_the_title_is_ready() {
        let plan = plan_mods_with(
            [folder("mods", &["SampleMenu.asi", "pluginhost.DLL", "SampleMod.asi", "helper.dll"])],
            Some("pluginhost.dll"),
            |_| false,
        );
        assert!(plan.early.is_empty());
        let mut called = Vec::new();
        plan.late.load_with(|path| {
            called.push(path.to_owned());
            true
        });
        assert_eq!(called, folder("mods", &["helper.dll", "pluginhost.DLL"]));
    }

    #[test]
    fn standalone_mods_wait_for_the_title_and_only_proxies_load_early() {
        let plan = plan_mods([folder(
            "mods",
            &["Trainer.asi", "dinput8.dll", "ModMee.dll", "XInput1_3.dll", "nvngx_dlss.dll", "winmm.dll.bak.asi"],
        )]);
        assert_eq!(plan.early, folder("mods", &["XInput1_3.dll", "dinput8.dll", "nvngx_dlss.dll"]));
        let mut called = Vec::new();
        plan.late.load_with(|path| {
            called.push(path.to_owned());
            true
        });
        assert_eq!(called, folder("mods", &["ModMee.dll", "Trainer.asi", "winmm.dll.bak.asi"]));
    }

    #[test]
    fn standalone_spawn_spot_is_present_in_deferred_mods() {
        let plan = plan_mods([folder("mods", &["Spawn_Spot.DLL", "winmm.dll"])]);
        assert!(plan.late.contains_library("spawn_spot.dll"));
        assert!(!plan.late.contains_library("winmm.dll"));
    }

    fn late_paths(plan: ModPlan) -> Vec<PathBuf> {
        let mut called = Vec::new();
        plan.late.load_with(|path| {
            called.push(path.to_owned());
            true
        });
        called
    }

    #[test]
    fn only_exact_proxy_names_load_early_and_lookalike_plugins_wait_for_the_title() {
        let plan = plan_mods([folder(
            "mods",
            &[
                "XInputMapper.dll",
                "xinput1_4.dll",
                "XInput9_1_0.dll",
                "xinputplus.dll",
                "nvngx_dlss.dll",
                "nvngx_helper.dll",
                "dxgi.dll",
                "dxgi_wrapper.dll",
            ],
        )]);
        assert_eq!(
            plan.early,
            folder("mods", &["XInput9_1_0.dll", "dxgi.dll", "nvngx_dlss.dll", "xinput1_4.dll"])
        );
        assert!(plan.skipped.is_empty());
        assert_eq!(
            late_paths(plan),
            folder("mods", &["XInputMapper.dll", "dxgi_wrapper.dll", "nvngx_helper.dll", "xinputplus.dll"])
        );
        for name in XINPUT_PROXIES.iter().chain(&OTHER_PROXIES) {
            assert!(is_proxy_dll(name), "{name}");
            assert!(!is_proxy_dll(&name.replace(".dll", "x.dll")), "{name}");
        }
    }

    #[test]
    fn a_plugin_host_xinput_forwarder_in_mods_is_skipped_and_other_proxies_still_load_early() {
        let forwarder = Path::new("mods").join("xinput1_4.dll");
        let plan = plan_mods_with(
            [folder("mods", &["xinput1_4.dll", "dinput8.dll", "PluginHost.dll", "SampleMod.asi"])],
            Some("pluginhost.dll"),
            |path| path == forwarder,
        );
        assert_eq!(plan.skipped, vec![forwarder.clone()]);
        assert_eq!(plan.early, folder("mods", &["dinput8.dll"]));
        assert_eq!(late_paths(plan), folder("mods", &["PluginHost.dll"]));

        let dinput_lookalike = plan_mods_with([folder("mods", &["dinput8.dll"])], Some("pluginhost.dll"), |_| true);
        assert!(dinput_lookalike.skipped.is_empty(), "only an XInput name can be the forwarder");
        assert_eq!(dinput_lookalike.early, folder("mods", &["dinput8.dll"]));
    }

    #[test]
    fn a_skipped_forwarder_leaves_its_name_free_for_a_real_proxy_in_a_later_folder() {
        let forwarder = Path::new("mods").join("xinput1_4.dll");
        let real = Path::new("bin").join("mods").join("XInput1_4.dll");
        let plan = plan_mods_with(
            [folder("mods", &["xinput1_4.dll", "PluginHost.dll"]), vec![real.clone()]],
            Some("pluginhost.dll"),
            |path| path == forwarder,
        );
        assert_eq!(plan.skipped, vec![forwarder]);
        assert_eq!(plan.early, vec![real]);
        assert_eq!(late_paths(plan), folder("mods", &["PluginHost.dll"]));
    }

    #[test]
    fn the_forwarder_check_reads_the_dll_on_disk() {
        let dir = std::env::temp_dir().join(format!("larp-mods-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let wide = |text: &str| text.encode_utf16().flat_map(u16::to_le_bytes).collect::<Vec<_>>();
        let forwarder = dir.join("xinput1_3.dll");
        let plain = dir.join("xinput1_4.dll");
        std::fs::write(&forwarder, [wide("PluginHost.dll"), wide("PluginHostLoader.log")].concat()).unwrap();
        std::fs::write(&plain, wide("XInputGetState")).unwrap();
        let plan = plan_mods_with(
            [vec![forwarder.clone(), plain.clone()]],
            Some("PluginHost.dll"),
            |p| is_plugin_host_forwarder(p, Some("PluginHost.dll")),
        );
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(plan.skipped, vec![forwarder]);
        assert_eq!(plan.early, vec![plain]);
    }

    #[test]
    fn vise_is_found_in_bin_only_whole_and_not_beside_larp() {
        let root = std::env::temp_dir().join(format!("larp-native-vise-{}", std::process::id()));
        let bin = root.join("bin");
        std::fs::create_dir_all(&bin).unwrap();
        let proxy = bin.join("xinput1_4.dll");
        std::fs::write(&proxy, b"another proxy").unwrap();
        std::fs::write(bin.join("vise_core.dll"), []).unwrap();
        let other = vise_in_bin(&root);
        std::fs::write(&proxy, b"..vise_core_bootstrap..").unwrap();
        let found = vise_in_bin(&root);
        std::fs::write(root.join("xinput1_4.dll"), []).unwrap();
        let beside = vise_in_bin(&root);
        std::fs::remove_dir_all(&root).unwrap();
        assert_eq!((other, found, beside), (None, Some(proxy), None));
    }

    #[test]
    fn failed_plugin_host_falls_back_to_larp_for_its_plugins() {
        let plan = plan_mods_with(
            [folder("mods", &["SampleMenu.asi", "PluginHost.dll", "SampleMod.ASI"])],
            Some("pluginhost.dll"),
            |_| false,
        );
        assert!(plan.early.is_empty());
        let mut called = Vec::new();
        plan.late.load_with(|path| {
            called.push(path.to_owned());
            !path.ends_with("PluginHost.dll")
        });
        assert_eq!(called, folder("mods", &["PluginHost.dll", "SampleMenu.asi", "SampleMod.ASI"]));
    }

    #[test]
    fn earliest_folder_wins_and_its_plugin_host_only_owns_that_folders_plugins() {
        let plan = plan_mods_with(
            [
                folder("root", &["PluginHost.dll", "SampleMod.asi", "script_loader.dll"]),
                folder("bin", &["pluginhost.DLL", "SAMPLEMOD.ASI", "script_loader.dll", "Standalone.asi"]),
            ],
            Some("pluginhost.dll"),
            |_| false,
        );
        assert!(plan.early.is_empty());
        let mut called = Vec::new();
        plan.late.load_with(|path| {
            called.push(path.to_owned());
            true
        });
        let mut expected = folder("root", &["PluginHost.dll", "script_loader.dll"]);
        expected.extend(folder("bin", &["Standalone.asi"]));
        assert_eq!(called, expected);
    }
}

#[cfg(test)]
mod fg_choice_tests {
    use super::*;

    const LEFT: FgChoice = FgChoice { streamline: false, warn: None };

    #[test]
    fn without_the_unlocker_nothing_is_picked_or_warned_of() {
        for backend_named in [false, true] {
            for streamline in [false, true] {
                for proxy in [false, true] {
                    assert_eq!(
                        fg_choice(false, backend_named, streamline, proxy),
                        LEFT,
                        "backend named {backend_named}, Streamline {streamline}, proxy {proxy}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_backend_the_user_named_is_never_replaced() {
        for streamline in [false, true] {
            assert_eq!(fg_choice(true, true, streamline, true), LEFT, "Streamline {streamline}");
            assert_eq!(
                fg_choice(true, true, streamline, false),
                FgChoice { streamline: false, warn: Some(Missing::Proxy) },
                "Streamline {streamline}"
            );
        }
    }

    #[test]
    fn streamline_is_picked_with_the_unlocker_when_both_are_found() {
        assert_eq!(fg_choice(true, false, true, true), FgChoice { streamline: true, warn: None });
    }

    #[test]
    fn what_is_missing_is_warned_of_and_the_backend_left() {
        assert_eq!(fg_choice(true, false, false, true), FgChoice { streamline: false, warn: Some(Missing::Streamline) });
        assert_eq!(fg_choice(true, false, true, false), FgChoice { streamline: false, warn: Some(Missing::Proxy) });
        assert_eq!(fg_choice(true, false, false, false), FgChoice { streamline: false, warn: Some(Missing::Both) });
    }

    #[test]
    fn streamline_is_picked_in_one_combination_of_sixteen() {
        let mut picked = 0;
        for bits in 0..16u32 {
            let on = |bit: u32| bits & (1 << bit) != 0;
            let choice = fg_choice(on(0), on(1), on(2), on(3));
            // Never both a pick and a warning.
            assert!(!(choice.streamline && choice.warn.is_some()), "{bits:04b}");
            picked += u32::from(choice.streamline);
        }
        assert_eq!(picked, 1);
    }

    fn missed(file: &'static str, searched: &[&str]) -> larp_hle::slfg::MissingFile {
        larp_hle::slfg::MissingFile { file, searched: searched.iter().map(PathBuf::from).collect() }
    }

    #[test]
    fn the_warning_names_the_missing_streamline_file_and_its_folders() {
        let streamline = missed("sl.interposer.dll", &[r"C:\larp\bin\streamline", r"C:\larp\bin\dlss"]);
        let text = fg_warning(Missing::Streamline, Some(&streamline), &[]);
        assert!(text.contains("Streamline's sl.interposer.dll was not found"), "{text}");
        assert!(text.contains(r"C:\larp\bin\streamline, C:\larp\bin\dlss"), "{text}");
        assert!(text.contains("LARP_STREAMLINE_DIR"), "{text}");
        assert!(!text.contains("winmm.dll"), "{text}");
        assert_eq!(text.lines().count(), 2, "{text}");
    }

    #[test]
    fn the_warning_names_a_missing_plugin_in_the_folder_found() {
        let streamline = missed("sl.dlss_g.dll", &[r"D:\sl"]);
        let text = fg_warning(Missing::Streamline, Some(&streamline), &[]);
        assert!(text.contains(r"Streamline's sl.dlss_g.dll was not found (looked in: D:\sl)"), "{text}");
    }

    #[test]
    fn the_warning_names_the_missing_proxy_and_where_it_was_looked_for() {
        let proxy = [PathBuf::from(r"C:\larp\bin\mfg\winmm.dll"), PathBuf::from(r"C:\larp\mfg\winmm.dll")];
        let text = fg_warning(Missing::Proxy, None, &proxy);
        assert!(text.contains(r"looked for: C:\larp\bin\mfg\winmm.dll, C:\larp\mfg\winmm.dll"), "{text}");
        assert!(text.contains("LARP_MFG_UNLOCKER_DLL"), "{text}");
        assert!(!text.contains("Streamline"), "{text}");
        assert_eq!(text.lines().count(), 2, "{text}");
    }

    #[test]
    fn the_warning_of_both_says_each_and_what_to_do_on_indented_lines() {
        let streamline = missed("sl.interposer.dll", &[r"C:\larp\bin\streamline"]);
        let proxy = [PathBuf::from(r"C:\larp\bin\mfg\winmm.dll")];
        let text = fg_warning(Missing::Both, Some(&streamline), &proxy);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 4, "{text}");
        assert!(lines[0].contains("winmm.dll") && lines[2].contains("Streamline's sl.interposer.dll"), "{text}");
        assert!(!lines[0].starts_with(' ') && lines[1..].iter().all(|l| l.starts_with("  ")), "{text}");
    }

    #[test]
    fn auto_accepts_an_external_proxy_without_probing_dxgi() {
        use larp_hle::mfg::Mode;
        assert!(mfg_asked_with(true, Mode::Auto));
        assert!(mfg_asked_with(true, Mode::On));
        assert!(!mfg_asked_with(true, Mode::Off));
        assert!(!mfg_asked_with(false, Mode::Auto));
        assert!(mfg_asked_with(false, Mode::On));
        assert!(builtin_mfg_arch(true, false, || panic!("DXGI must wait for the proxy")).is_none());
        assert!(auto_external_mfg_allowed(None, None, None, true));
        assert!(auto_external_mfg_allowed(Some("streamline"), Some("dlss"), Some("2x"), true));
        for backend in ["ngx", "dlss_ngx", " NATIVE ", "mvfg", "fsr", "xess", "off", "0", "false", "no"] {
            assert!(!auto_external_mfg_allowed(Some(backend), None, None, true), "{backend}");
        }
        for generator in ["fsr", "xess", "mvfg"] {
            assert!(!auto_external_mfg_allowed(None, Some(generator), Some("2x"), true), "{generator}");
        }
        for multiplier in ["off", "0", "1x"] {
            assert!(!auto_external_mfg_allowed(None, None, Some(multiplier), true), "{multiplier}");
        }
        assert!(!auto_external_mfg_allowed(None, None, None, false));
        // An explicit path opts in even when discovery finds no file.
        let explicit_dll = true;
        assert!(mfg_asked_with(explicit_dll, Mode::Auto));
        assert!(!mfg_asked_with(explicit_dll, Mode::Off));
    }

    #[test]
    fn a_found_unlocker_yields_to_framewarp_unless_its_dll_is_named() {
        assert!(unlocker_yields_to_framewarp(true, false));
        assert!(!unlocker_yields_to_framewarp(true, true));
        assert!(!unlocker_yields_to_framewarp(false, false));
        assert!(!unlocker_yields_to_framewarp(false, true));
    }

    #[test]
    fn a_proxy_beside_larp_stands_the_builtin_down_unless_an_external_unlocker_loaded() {
        assert!(proxy_stands_down_builtin(false, false));
        assert!(!proxy_stands_down_builtin(false, true));
        assert!(!proxy_stands_down_builtin(true, false));
        assert!(!proxy_stands_down_builtin(true, true));
    }

    #[test]
    fn builtin_short_circuit_respects_explicit_dll_and_ampere_turing() {
        use larp_hle::mfg::Arch;
        assert!(should_use_builtin_unlocker(false, false, Arch::Ada));
        assert!(should_use_builtin_unlocker(false, false, Arch::Blackwell));
        assert!(!should_use_builtin_unlocker(false, false, Arch::AmpereTuring));
        assert!(!should_use_builtin_unlocker(false, true, Arch::Ada));
        assert!(!should_use_builtin_unlocker(false, true, Arch::Blackwell));
        assert!(!should_use_builtin_unlocker(true, false, Arch::Ada));
    }

    #[test]
    fn bin_plugin_host_files_picks_only_host_and_asi_plugins() {
        let dir = std::env::temp_dir().join(format!("larp-bin-ph-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for f in ["SDL3.dll", "PluginHost.dll", "SampleMod.asi", "._foo.dll", "._foo.asi", "larp.exe"] {
            std::fs::write(dir.join(f), b"x").unwrap();
        }
        let mut got = bin_plugin_host_files(&dir, "pluginhost.dll").expect("should detect beside-exe plugin host");
        got.sort();
        let names: Vec<String> = got.iter().map(|p| p.file_name().unwrap().to_string_lossy().into_owned()).collect();
        assert_eq!(names, vec!["PluginHost.dll", "SampleMod.asi"]);
        let mut all = read_dir_mods(dir.clone()).unwrap();
        all.sort();
        let names: Vec<_> = all.iter().map(|p| p.file_name().unwrap().to_str().unwrap()).collect();
        assert_eq!(names, ["PluginHost.dll", "SDL3.dll", "SampleMod.asi"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(windows)]
    #[test]
    fn invalid_dll_load_restores_thread_error_mode() {
        use windows_sys::Win32::System::Diagnostics::Debug::{
            GetThreadErrorMode, SEM_FAILCRITICALERRORS, SEM_NOOPENFILEERRORBOX,
        };

        let dir = std::env::temp_dir().join(format!("larp-invalid-dll-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("invalid.dll");
        std::fs::write(&path, b"not a PE image").unwrap();

        let mode = unsafe { GetThreadErrorMode() };
        let during = without_load_dialogs(|| Ok(unsafe { GetThreadErrorMode() })).unwrap();
        assert_eq!(during, mode | SEM_FAILCRITICALERRORS | SEM_NOOPENFILEERRORBOX);
        assert!(load_library(&path).is_err());
        assert_eq!(unsafe { GetThreadErrorMode() }, mode);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn beside_exe_plugin_host_defers_host_and_delegates_adjacent_asi() {
        let plan = plan_mods_with(
            [
                vec![PathBuf::from(r"bin\mods\script_loader.dll")],
                vec![PathBuf::from(r"bin\PluginHost.dll"), PathBuf::from(r"bin\SampleMod.asi")],
            ],
            Some("pluginhost.dll"),
            |_| false,
        );
        assert!(plan.early.is_empty(), "beside-exe SampleMod.asi must not load early: {:?}", plan.early);
        let mut loaded = Vec::new();
        plan.late.load_with(|p| {
            loaded.push(p.to_path_buf());
            true
        });
        assert_eq!(
            loaded,
            vec![PathBuf::from(r"bin\mods\script_loader.dll"), PathBuf::from(r"bin\PluginHost.dll")]
        );
    }

    #[test]
    fn mfg_candidates_falls_back_to_winmm_beside_exe() {
        if std::env::var_os("LARP_MFG_UNLOCKER_DLL").is_some_and(|v| !v.is_empty()) {
            return;
        }
        let cands = mfg_candidates();
        if let Ok(exe) = std::env::current_exe()
            && let Some(bin_dir) = exe.parent()
        {
            assert_eq!(cands.last(), Some(&bin_dir.join("winmm.dll")));
        }
    }

    #[test]
    fn detects_known_external_achievement_dlls_case_insensitively() {
        for dll in [
            "Achievements.dll",
            "achievements-with-graphics.DLL",
            "LOCAL_ACHIEVEMENTS.dll",
            "ViceTrack.dll",
            "rage9_ach_notifier.dll",
            "Meritline.dll",
        ] {
            let plan = plan_mods_with(
                vec![vec![PathBuf::from(format!(r"mods\{dll}"))]],
                None,
                |_| false,
            );
            assert_eq!(
                detect_external_achievement_mod(&plan).as_deref(),
                Some(dll),
                "expected detection for {dll}"
            );
        }

        let unrelated = plan_mods_with(
            vec![vec![PathBuf::from(r"mods\spawn_spot.dll"), PathBuf::from(r"mods\trainer.asi")]],
            None,
            |_| false,
        );
        assert_eq!(detect_external_achievement_mod(&unrelated), None);
    }
}
