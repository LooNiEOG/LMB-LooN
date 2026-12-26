//! Experimental Ada-only direct Feature 18 route.
//! Local model ownership and D3D12 ABI adapted from larpcity/larp#3157
//! (31cad6e), by @Git-Uzair and @morphberry, for @clshortfuse's openNR.
//! The signed NGX route is not replaced; only an exact compatibility image
//! may be loaded by this separate session.
mod caller;
mod digest;
mod direct;

use super::{Capabilities as CoreCapabilities, Settings};
use crate::dlss::{CreateFeature, DestroyParams, EvaluateFeature, Map, Ngx, ReleaseFeature, succeeded};
use std::ffi::c_void;
use std::fs::{File, OpenOptions};
use std::os::windows::ffi::OsStringExt;
use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
use std::os::windows::io::{AsRawHandle, RawHandle};
use std::path::{Component, Path, PathBuf, Prefix};
use std::sync::OnceLock;
use windows::Win32::Graphics::Direct3D12::ID3D12Device;
use windows::core::Interface;

const RUNTIME: &str = "nvngx_dlssnr.dll";
const MISSING: &str = "Missing pinned openNR 310.9.16 (bin/dlss-nr-compat/nvngx_dlssnr.dll or bin/dlssnr/fp16/nvngx_dlssnropen.dll)";
/// Where the openNR runtime may be, under the folder of the runtimes. The
/// second is beside the signed model, under a name NGX never searches for.
const OPEN_RUNTIMES: [(&[&str], &str); 2] =
    [(&["dlss-nr-compat"], RUNTIME), (&["dlssnr", "fp16"], "nvngx_dlssnropen.dll")];
const NOT_LOCAL: &str = "Use absolute local NR model folders without redirects";
const UNVERIFIED: &str = "Cannot verify the local NR model";
const BAD_HASH: &str = "Unknown openNR DLL; refusing direct load";
const UPDATE: &str = "Update the NVIDIA driver to 610.88 or newer";
const OUT_OF_DATE: u32 = 0xBAD0_000C;
const SIGNED_HASH: &str = "2BC19BC09A7B89DD44F73E2AC0108FCC586E2154BDD0830F242F4F040E28789F";

fn eligible_capabilities(c: Capabilities) -> bool {
    c.available == Some(0) && c.needs_driver == Some(0) && c.init_result == Some(0xBAD0_0001)
}

pub(super) fn eligible(s: &Settings, caps: CoreCapabilities) -> bool {
    s.build == "fp16" && s.feature.is_none()
        && eligible_capabilities(Capabilities {
            available: caps.available,
            needs_driver: caps.needs_newer_driver,
            init_result: caps.init_result.map(|v| v as u32),
        })
}

// Only the presentation path can combine internal Ada MFG with NR.
// Queue ordering does not rule out a GPU hang.
#[derive(Clone, Copy)]
struct FgGuard {
    combined: bool,
    external: bool,
    proxy: bool,
    mfg_enabled: bool,
    gate_patched: bool,
    temporal_asked: bool,
    temporal_applied: bool,
    streamline: bool,
    requested_generated: u32,
    shown: u32,
}

fn fg_guard(e: FgGuard) -> Result<(), &'static str> {
    // No third-party DLL or alternate runtime is admitted by this test.
    if e.external || e.proxy {
        return Err("direct NR test does not permit external MFG DLLs or winmm proxies");
    }

    let mfg_present = e.mfg_enabled || e.gate_patched || e.temporal_asked || e.temporal_applied;
    if !mfg_present {
        if e.requested_generated > 1 || e.shown > 2 {
            return Err("direct NR test permits only DLSS FG off or native 2x");
        }
        return Ok(());
    }

    if !e.combined {
        return Err("direct NR requires native FG or the verified combined presentation route");
    }
    // Temporal preparation requires both native 0.9.0 gates on the same
    // verified local provider. The global gate alone may come from an OTA.
    if !e.mfg_enabled || !e.gate_patched || !e.temporal_asked || !e.temporal_applied {
        return Err("combined NR requires both 0.9.0 Ada gates and verified temporal preparation");
    }
    if !e.streamline {
        return Err("combined NR test requires the active DLSS Streamline swap chain");
    }
    // Count the requested frames as well as the observed presentations:
    // a paused generator must not admit an multiplier beyond 6x.
    if e.requested_generated > 5 || e.shown > 6 {
        return Err("combined NR test permits at most 6x DLSS Streamline FG");
    }
    Ok(())
}

pub(super) fn guard(host: &crate::host::Host) -> Result<(), &'static str> {
    if crate::host::on_wine() || crate::mfg::arch() != crate::mfg::Arch::Ada {
        return Err("direct NR test is only for Ada on native Windows");
    }
    if !host.nvidia_driver_version().is_some_and(|v| v >= 61088) {
        return Err(UPDATE);
    }

    let gate_patched = crate::mfg::gate_patched();
    let temporal_applied = crate::mfg::ada_temporal_applied();
    let idle = crate::dlssfg::asked_count() == 0 && !crate::slfg::live()
        && !gate_patched && !temporal_applied;
    let evidence = FgGuard {
        // Never permit the old pre-tonemap in-place evaluation with MFG.
        combined: super::present_selected(),
        external: crate::mfg::external_loaded(),
        proxy: crate::mfg::winmm_proxy_loaded(),
        mfg_enabled: !idle && crate::mfg::enabled(),
        gate_patched,
        temporal_asked: !idle && crate::mfg::ada_temporal_requested(),
        temporal_applied,
        streamline: crate::slfg::live() && crate::dlssfg::dlss_generator_selected(),
        requested_generated: crate::dlssfg::asked_of_dlss(),
        shown: crate::slfg::shown_per_frame(),
    };
    fg_guard(evidence)?;
    if evidence.combined && evidence.mfg_enabled {
        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
            tracing::warn!(
                requested_multiplier = evidence.requested_generated + 1,
                "NR presentation: experimental combined Ada NR + Streamline MFG admitted (max 6x); GPU hang risk remains"
            );
        }
    }
    Ok(())
}

fn drive_letter(path: &Path) -> Option<u8> {
    let Some(Component::Prefix(prefix)) = path.components().next() else {
        return None;
    };
    match prefix.kind() {
        Prefix::Disk(drive) | Prefix::VerbatimDisk(drive) => Some(drive),
        _ => None,
    }
}

// Reject UNC, network drives, SUBST aliases and ambiguous relative locations
// before walking any directories. NGX's global search policy is unchanged.
fn local(path: &Path) -> bool {
    let Some(drive) = drive_letter(path) else {
        return false;
    };
    if !path.has_root()
        || !path.components().skip(2).all(
            |c| matches!(c, Component::Normal(name) if !name.as_encoded_bytes().contains(&b':')),
        )
    {
        return false;
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn QueryDosDeviceW(name: *const u16, target: *mut u16, len: u32) -> u32;
        fn GetDriveTypeW(root: *const u16) -> u32;
    }
    let name = [u16::from(drive), b':' as u16, 0];
    let mut target = [0u16; 1024];
    // SAFETY: terminated drive name and writable buffer. The first string
    // is the current mapping. Require a direct device, never a path alias.
    let n = unsafe { QueryDosDeviceW(name.as_ptr(), target.as_mut_ptr(), target.len() as u32) };
    let first = target[..n as usize]
        .split(|&c| c == 0)
        .next()
        .unwrap_or_default();
    let device = String::from_utf16_lossy(first);
    if !device
        .strip_prefix(r"\Device\")
        .is_some_and(|s| !s.is_empty() && !s.contains('\\'))
    {
        return false;
    }
    let root = [u16::from(drive), b':' as u16, b'\\' as u16, 0];
    // SAFETY: a terminated drive root. Only removable, fixed or RAM disks.
    matches!(unsafe { GetDriveTypeW(root.as_ptr()) }, 2 | 3 | 6)
}

// Pin every checked component against rename and reparse changes until
// NGX has finished using the search path, including delayed feature loads.
struct LocalCopy {
    _parents: Vec<File>,
    model: File,
}

fn check_component(
    attributes: u32,
    is_directory: bool,
    directory: bool,
) -> Result<(), &'static str> {
    const REPARSE_POINT: u32 = 0x400;
    if attributes & REPARSE_POINT != 0 || is_directory != directory {
        return Err(NOT_LOCAL);
    }
    Ok(())
}

fn open_component(path: &Path, directory: bool) -> Result<Option<File>, &'static str> {
    const OPEN_REPARSE_POINT: u32 = 0x0020_0000;
    const BACKUP_SEMANTICS: u32 = 0x0200_0000;
    let mut options = OpenOptions::new();
    options
        .read(true)
        .share_mode(1)
        .custom_flags(OPEN_REPARSE_POINT | BACKUP_SEMANTICS);
    if directory {
        // Include FILE_LIST_DIRECTORY so the read-only share is enforced
        // even for an ancestor whose attributes alone would need no share.
        options.access_mode(0x81); // FILE_READ_ATTRIBUTES | FILE_LIST_DIRECTORY
    }
    let file = match options.open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(_) => return Err(UNVERIFIED),
    };
    let metadata = file.metadata().map_err(|_| UNVERIFIED)?;
    check_component(metadata.file_attributes(), metadata.is_dir(), directory)?;
    Ok(Some(file))
}

fn resolved_path(file: &File) -> Result<PathBuf, &'static str> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetFinalPathNameByHandleW(file: isize, path: *mut u16, len: u32, flags: u32) -> u32;
    }
    let mut path = vec![0u16; 32768];
    // SAFETY: live handle and writable UTF-16 buffer. Zero flags request
    // the normalized DOS path of the open file.
    let n = unsafe {
        GetFinalPathNameByHandleW(
            file.as_raw_handle() as isize,
            path.as_mut_ptr(),
            path.len() as u32,
            0,
        )
    } as usize;
    if n == 0 || n >= path.len() {
        return Err(UNVERIFIED);
    }
    Ok(std::ffi::OsString::from_wide(&path[..n]).into())
}

fn file_id(file: &File) -> Result<[u64; 3], &'static str> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetFileInformationByHandleEx(
            file: RawHandle,
            class: i32,
            data: *mut u8,
            size: u32,
        ) -> i32;
    }
    // FILE_ID_INFO contains a volume serial and a 128-bit file ID.
    let mut id = [0u64; 3];
    // SAFETY: FileIdInfo (18), live handle, aligned output of the exact size.
    let ok = unsafe {
        GetFileInformationByHandleEx(
            file.as_raw_handle(),
            18,
            id.as_mut_ptr().cast(),
            size_of_val(&id) as u32,
        )
    };
    (ok != 0).then_some(id).ok_or(UNVERIFIED)
}

fn same_location(path: &Path, resolved: &Path) -> bool {
    // The handle uses a verbatim drive prefix even for an ordinary DOS
    // path. Compare the drive and each component, preserving non-UTF8 names.
    let name = |c: Component<'_>| c.as_os_str().to_ascii_lowercase();
    local(resolved)
        && drive_letter(resolved) == drive_letter(path)
        && resolved
            .components()
            .skip(2)
            .map(name)
            .eq(path.components().skip(2).map(name))
}

fn local_copy(dir: &Path, name: &str) -> Result<Option<LocalCopy>, &'static str> {
    if !local(dir) {
        return Err(NOT_LOCAL);
    }
    // OPEN_REPARSE_POINT protects only the last component of an open.
    // Walk outwards from the drive root, never opening a child of a link.
    let mut parents = Vec::new();
    for parent in dir.ancestors().collect::<Vec<_>>().into_iter().rev() {
        let Some(handle) = open_component(parent, true)? else {
            return Ok(None);
        };
        parents.push(handle);
    }
    let path = dir.join(name);
    let Some(model) = open_component(&path, false)? else {
        return Ok(None);
    };
    if !same_location(&path, &resolved_path(&model)?) {
        return Err(NOT_LOCAL);
    }
    Ok(Some(LocalCopy {
        _parents: parents,
        model,
    }))
}

impl LocalCopy {
    fn recheck(&self, path: &Path) -> Result<(), &'static str> {
        let verified = open_component(path, false)?.ok_or(UNVERIFIED)?;
        if file_id(&verified)? != file_id(&self.model)? {
            return Err(UNVERIFIED);
        }
        Ok(())
    }
}

struct Compatibility {
    copy: LocalCopy,
    path: PathBuf,
}

fn compatibility(program: &Path) -> Result<Compatibility, &'static str> {
    // NGX search overrides never select an unsigned runtime.
    let mut found = None;
    for (folders, name) in OPEN_RUNTIMES {
        let dir = folders.iter().fold(program.to_path_buf(), |dir, folder| dir.join(folder));
        if let Some(copy) = local_copy(&dir, name)? {
            found = Some((copy, dir.join(name)));
            break;
        }
    }
    let (copy, path) = found.ok_or(MISSING)?;
    // Hash the pinned file itself. Never reopen by name to read the bytes.
    let hash = digest::sha256(&copy.model).ok_or(UNVERIFIED)?;
    if !digest::allowed(&hash) {
        return Err(BAD_HASH);
    }
    copy.recheck(&path)?;
    Ok(Compatibility { copy, path })
}


#[derive(Default, Clone, Copy)]
struct Capabilities {
    available: Option<i32>,
    needs_driver: Option<i32>,
    init_result: Option<u32>,
}

impl Capabilities {
    fn needs_update(self) -> bool {
        self.needs_driver.is_some_and(|v| v != 0) || self.init_result == Some(OUT_OF_DATE)
    }
}
// NGX owns all parameter maps, including those passed to openNR. Never
// destroy one through a feature DLL. Each map has a single owner.
struct Parameters {
    map: Map,
    destroy: DestroyParams,
}

// SAFETY: private maps accessed only under the NGX lock.
unsafe impl Send for Parameters {}
// SAFETY: all map reads, writes and destruction are serialized by that lock.
unsafe impl Sync for Parameters {}

impl Parameters {
    fn new(ngx: &Ngx) -> Result<Self, &'static str> {
        let _held = crate::dlss::lock();
        let mut params = std::ptr::null_mut();
        // SAFETY: the core writes a private capability map.
        let result = unsafe { (ngx.capability)(&mut params) };
        if result == OUT_OF_DATE {
            return Err(UPDATE);
        }
        if !succeeded(result) || params.is_null() {
            return Err("NGX capability query failed");
        }
        Ok(Self {
            map: Map {
                params,
                layout: ngx.layout,
            },
            destroy: ngx.destroy,
        })
    }

    fn probe(&self) -> Capabilities {
        let _held = crate::dlss::lock();
        Capabilities {
            available: self.map.get_i32(c"DLSSNR.Available"),
            needs_driver: self.map.get_i32(c"DLSSNR.NeedsUpdatedDriver"),
            init_result: self
                .map
                .get_i32(c"DLSSNR.FeatureInitResult")
                .map(|v| v as u32),
        }
    }
}

impl Drop for Parameters {
    fn drop(&mut self) {
        let _held = crate::dlss::lock();
        // SAFETY: unique map, destroyed by its allocating core.
        unsafe { (self.destroy)(self.map.params) };
    }
}


struct Calls {
    create: CreateFeature,
    evaluate: EvaluateFeature,
    release: ReleaseFeature,
}

// One initialized device and one verified binary per process. Keep the
// compatible image and original signed model pinned until process exit.
// Every actual feature is independently released through the matching API.
pub(super) struct Session {
    calls: Calls,
    device: usize,
    _owner: direct::Session,
    _compat: Compatibility,
    _signed: LocalCopy,
}

impl Session {
    fn open(ngx: &Ngx, device: &ID3D12Device) -> Result<Self, String> {
        let exe = std::env::current_exe().map_err(|e| e.to_string())?;
        let program = exe.parent().ok_or(NOT_LOCAL)?;
        let selected = super::ngx_dir().ok_or("No signed NR model selected")?;
        // A native install runs from its root, a hosted one from `bin`.
        let program = [program.join("bin"), program.to_path_buf()]
            .into_iter()
            .find(|dir| same_location(&dir.join("dlssnr").join("fp16"), selected))
            .ok_or("Select the original signed bin/dlssnr/fp16 model")?;
        let signed_dir = program.join("dlssnr").join("fp16");
        let signed = local_copy(&signed_dir, RUNTIME)?.ok_or("Missing signed FP16 model")?;
        if signed.model.metadata().map_err(|e| e.to_string())?.len() != 266_424_944
            || digest::sha256(&signed.model).as_deref() != Some(SIGNED_HASH)
        {
            return Err("Signed NR model is not the pinned 310.9.16 FP16 original".into());
        }
        let signed_path = signed_dir.join(RUNTIME);
        crate::slfg::verify_signature(&signed_path)?;
        signed.recheck(&signed_path)?;
        let compat = compatibility(&program)?;
        if compat.copy.model.metadata().map_err(|e| e.to_string())?.len() != 276_162_560 {
            return Err(BAD_HASH.into());
        }
        let (calls, owner) = direct::Session::open(&compat, device, ngx)?;
        tracing::info!("DLSS 5 neural rendering: verified openNR direct session initialized");
        Ok(Self { calls, device: device.as_raw() as usize, _owner: owner, _compat: compat, _signed: signed })
    }

    pub(super) unsafe fn create(&self, list: *mut c_void, params: *mut crate::dlss::Params, handle: *mut *mut c_void) -> u32 {
        caller::scoped(|| unsafe { (self.calls.create)(list, 18, params, handle) })
    }

    pub(super) unsafe fn evaluate(&self, list: *mut c_void, handle: *const c_void, params: *const crate::dlss::Params) -> u32 {
        caller::scoped(|| unsafe { (self.calls.evaluate)(list, handle, params, std::ptr::null()) })
    }

    pub(super) unsafe fn release(&self, handle: *mut c_void) -> u32 {
        caller::scoped(|| unsafe { (self.calls.release)(handle) })
    }
}

pub(super) fn session(ngx: &Ngx, host: &crate::host::Host) -> Result<&'static Session, String> {
    guard(host)?;
    static SESSION: OnceLock<Result<Session, String>> = OnceLock::new();
    let session = SESSION.get_or_init(|| Session::open(ngx, &host.device)).as_ref().map_err(Clone::clone)?;
    if session.device != host.device.as_raw() as usize {
        return Err("D3D12 device changed; restart before enabling direct NR".into());
    }
    Ok(session)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn native_fg() -> FgGuard {
        FgGuard {
            combined: false,
            external: false,
            proxy: false,
            mfg_enabled: false,
            gate_patched: false,
            temporal_asked: false,
            temporal_applied: false,
            streamline: true,
            requested_generated: 1,
            shown: 2,
        }
    }

    fn combined_fg() -> FgGuard {
        FgGuard {
            combined: true,
            mfg_enabled: true,
            gate_patched: true,
            temporal_asked: true,
            temporal_applied: true,
            requested_generated: 2,
            shown: 3,
            ..native_fg()
        }
    }

    #[test]
    fn default_native_nr_policy_is_unchanged() {
        let e = native_fg();
        assert!(fg_guard(e).is_ok());
        assert!(fg_guard(FgGuard { requested_generated: 0, shown: 1, ..e }).is_ok());
        assert!(fg_guard(FgGuard { requested_generated: 2, shown: 1, ..e }).is_err());
        assert!(fg_guard(FgGuard { shown: 3, ..e }).is_err());
        assert!(fg_guard(FgGuard { temporal_asked: true, ..e }).is_err());
        assert!(fg_guard(FgGuard { temporal_applied: true, ..e }).is_err());
        assert!(fg_guard(FgGuard { mfg_enabled: true, ..e }).is_err());
    }

    #[test]
    fn combined_nr_requires_presentation_and_verified_internal_mfg() {
        let e = combined_fg();
        assert!(fg_guard(e).is_ok());
        assert!(fg_guard(FgGuard { combined: false, ..e }).is_err());
        assert!(fg_guard(FgGuard { gate_patched: false, ..e }).is_err());
        assert!(fg_guard(FgGuard { mfg_enabled: false, ..e }).is_err());
        assert!(fg_guard(FgGuard { temporal_asked: false, ..e }).is_err());
        assert!(fg_guard(FgGuard { temporal_applied: false, ..e }).is_err());
        assert!(fg_guard(FgGuard { streamline: false, ..e }).is_err());
        assert!(fg_guard(FgGuard { external: true, ..e }).is_err());
        assert!(fg_guard(FgGuard { proxy: true, ..e }).is_err());
    }

    #[test]
    fn combined_nr_checks_requested_and_effective_counts() {
        let e = combined_fg();
        assert!(fg_guard(FgGuard { shown: 1, ..e }).is_ok());
        for shown in 2..=6 {
            assert!(fg_guard(FgGuard { requested_generated: shown - 1, shown, ..e }).is_ok());
            assert!(fg_guard(FgGuard { requested_generated: shown - 1, shown: 1, ..e }).is_ok());
        }
        assert!(fg_guard(FgGuard { requested_generated: 6, shown: 1, ..e }).is_err());
        assert!(fg_guard(FgGuard { shown: 7, ..e }).is_err());
    }

    #[test]
    fn only_the_expected_unsupported_result_enters_the_direct_path() {
        let unsupported = Capabilities { available: Some(0), needs_driver: Some(0), init_result: Some(0xBAD0_0001) };
        assert!(eligible_capabilities(unsupported));
        assert!(!eligible_capabilities(Capabilities { available: Some(1), ..unsupported }));
        assert!(!eligible_capabilities(Capabilities { needs_driver: Some(1), ..unsupported }));
        assert!(!eligible_capabilities(Capabilities { init_result: Some(OUT_OF_DATE), ..unsupported }));
        assert!(!eligible_capabilities(Capabilities { init_result: Some(0xBAD0_0004), ..unsupported }));
        assert!(!eligible_capabilities(Capabilities::default()));
    }
}
