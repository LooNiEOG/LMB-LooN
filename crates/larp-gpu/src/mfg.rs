//! Built-in Multi-Frame Generation (MFG) unlocker (`2x`–`6x`).
//!
//! - Detects NVIDIA GPU architecture via DXGI adapter enumeration (`VendorId == 0x10DE`),
//!   cached in a `OnceLock`.
//! - On RTX 50 (`Blackwell`), native hardware supports up to `6x` (`5` generated frames)
//!   without patching any NVIDIA binary.
//! - On RTX 40 (`Ada`) when `LARP_MFG_UNLOCKER` is enabled (`1`/`true`/`on`) and no external
//!   `mfg\winmm.dll` / `MFGUnlocker.dll` is loaded, inspects loaded `nvngx_dlssg*.dll`
//!   and NVIDIA OTA DLSS-G `.bin` modules for the 13-byte `ngx_mfg_gate` check, validates exact
//!   uniqueness, forward `disp32` (`0x10..=0x400`), branch target `cmp r8d, 1`, valid SEH unwind
//!   entries in the image, and `PAGE_EXECUTE_READ` protection, and patches the 2-byte conditional
//!   branch `[0x0f, 0x84]` to short jump `[0xeb, 0x04]`. It also lowers the validated
//!   `cap_mfg_gate` comparison to Ada so Streamline can see the higher limit before initialization.
//! - If a loaded `nvngx_dlssg*.dll` / OTA `.bin` on `Ada` lacks the gate check or validation rejects
//!   the patch, holds the safe maximum at `1` (`2x`) so NGX does not freeze, and exposes a status
//!   note for the UI.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};

/// NVIDIA GPU architecture class used for MFG unlocker policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arch {
    Blackwell,
    Ada,
    AmpereTuring,
    Other,
}

impl Arch {
    const fn to_u8(self) -> u8 {
        match self {
            Arch::Blackwell => 0,
            Arch::Ada => 1,
            Arch::AmpereTuring => 2,
            Arch::Other => 3,
        }
    }

    const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Arch::Blackwell),
            1 => Some(Arch::Ada),
            2 => Some(Arch::AmpereTuring),
            3 => Some(Arch::Other),
            _ => None,
        }
    }
}

const ARCH_UNSET: u8 = u8::MAX;
const IMAGE_DOS_SIGNATURE: u16 = 0x5A4D;
const IMAGE_NT_SIGNATURE: u32 = 0x0000_4550;
const IMAGE_FILE_MACHINE_AMD64: u16 = 0x8664;
const IMAGE_NT_OPTIONAL_HDR64_MAGIC: u16 = 0x020B;
const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;

/// 13-byte `ngx_mfg_gate` signature in `nvngx_dlssg.dll` (310.1+):
/// `test dl, dl; jz +disp32; mov esi, <3|5>`.
const GATE_SIG_HEAD: [u8; 2] = [0x84, 0xd2];
const GATE_ORIG_JCC: [u8; 2] = [0x0f, 0x84];
const GATE_PATCHED_JMP: [u8; 2] = [0xeb, 0x04];
const GATE_TARGET_CMP_R8D_1: [u8; 4] = [0x41, 0x83, 0xf8, 0x01];
const GATE_DISP32_MIN: i32 = 0x10;
const GATE_DISP32_MAX: i32 = 0x400;

const CAP_BLACKWELL: [u8; 4] = 0x1b0u32.to_le_bytes();
const CAP_ADA: [u8; 4] = 0x190u32.to_le_bytes();
const CAP_TARGET: [u8; 5] = [0xbf, 1, 0, 0, 0];

const MFG_FAMILY_MAJOR: u16 = 310;

#[path = "mfg_temporal.rs"]
mod temporal;

const ADA_TEST_TIMESTAMP: u32 = 0x6ab6_9977;
const ADA_TEST_IMAGE_SIZE: u32 = 0x0074_4000;
const ADA_TEST_VERSION: [u16; 4] = [310, 9, 16, 0];

pub(crate) fn ada_temporal_requested() -> bool {
    temporal::requested()
}

/// Only published after both built-in checks passed on the same signed local module.
pub(crate) fn ada_temporal_applied() -> bool {
    temporal::applied()
}

fn temporal_candidate(verified: Option<usize>, handle: usize, both: bool, version: Option<[u16; 4]>) -> bool {
    handle != 0 && verified == Some(handle) && both && version == Some(ADA_TEST_VERSION)
}

#[cfg(test)]
#[test]
fn ada_temporal_requires_matching_verified_provider_with_both_gates() {
    let v = Some(ADA_TEST_VERSION);
    assert!(temporal_candidate(Some(7), 7, true, v));
    assert!(!temporal_candidate(None, 7, true, v));
    assert!(!temporal_candidate(Some(7), 8, true, v));
    assert!(!temporal_candidate(Some(7), 7, false, v));
    assert!(!temporal_candidate(Some(7), 7, true, None));
    assert!(!temporal_candidate(Some(7), 7, true, Some([310, 9, 17, 0])));
    assert!(!temporal_candidate(Some(0), 0, true, v));
}

static ARCH: AtomicU8 = AtomicU8::new(ARCH_UNSET);
static EXTERNAL_LOADED: AtomicBool = AtomicBool::new(false);
static SM86_LOADED: AtomicBool = AtomicBool::new(false);
static WINMM_PROXY_LOADED: AtomicBool = AtomicBool::new(false);
static GATE_PATCHED: AtomicBool = AtomicBool::new(false);
static GATE_MISSING: AtomicBool = AtomicBool::new(false);
static GATE_REJECTED: AtomicBool = AtomicBool::new(false);
static GATE_MAX_GENERATED: AtomicU32 = AtomicU32::new(5);

/// `LARP_MFG_UNLOCKER` as asked: unset, empty, `auto` or an unknown value is `Auto`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Auto,
    On,
    Off,
}

pub(crate) fn parse_mode(value: Option<&str>) -> Mode {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "true" | "on") => Mode::On,
        Some("0" | "false" | "off") => Mode::Off,
        _ => Mode::Auto,
    }
}

/// The `LARP_MFG_UNLOCKER` mode of this process.
pub fn mode() -> Mode {
    parse_mode(std::env::var("LARP_MFG_UNLOCKER").ok().as_deref())
}

pub(crate) fn enabled_for(mode: Mode, arch: Arch, winmm_proxy: bool) -> bool {
    match mode {
        Mode::On => true,
        Mode::Off => false,
        Mode::Auto => arch == Arch::Ada && !winmm_proxy,
    }
}

pub fn enabled() -> bool {
    let mode = mode();
    match mode {
        Mode::Auto => enabled_for(mode, arch(), winmm_proxy_loaded()),
        _ => enabled_for(mode, Arch::Other, false),
    }
}

/// Records a non-system `winmm.dll` beside `larp.exe` that was not loaded as the MFG Unlocker.
pub fn set_winmm_proxy_loaded(loaded: bool) {
    WINMM_PROXY_LOADED.store(loaded, Ordering::Release);
}

/// Whether a non-system `winmm.dll` proxy beside `larp.exe` is loaded.
pub fn winmm_proxy_loaded() -> bool {
    WINMM_PROXY_LOADED.load(Ordering::Acquire)
}

/// Records whether an external `mfg\winmm.dll` / `MFGUnlocker.dll` was loaded.
pub fn set_external_loaded(loaded: bool) {
    EXTERNAL_LOADED.store(loaded, Ordering::Release);
}

/// Whether an external `mfg\winmm.dll` / `MFGUnlocker.dll` is loaded.
pub fn external_loaded() -> bool {
    EXTERNAL_LOADED.load(Ordering::Acquire)
}

pub fn set_sm86_loaded(loaded: bool) {
    SM86_LOADED.store(loaded, Ordering::Release);
}

pub fn sm86_loaded() -> bool {
    SM86_LOADED.load(Ordering::Acquire)
}

pub fn external_name() -> &'static str {
    if sm86_loaded() { "dlssg_for_sm86" } else { "external MFG Unlocker" }
}

/// Whether the Ada `ngx_mfg_gate` in a loaded `nvngx_dlssg*.dll` has been patched.
pub fn gate_patched() -> bool {
    GATE_PATCHED.load(Ordering::Acquire)
}

pub(crate) fn classify_adapter_description(description: &str) -> Arch {
    let upper = description.to_ascii_uppercase();
    let has_ada = upper
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|w| w == "ADA");
    if has_ada || upper.contains("L40") || (upper.contains("RTX 40") && !upper.contains("QUADRO")) {
        Arch::Ada
    } else if (upper.contains("RTX 50") && !upper.contains("QUADRO")) || upper.contains("BLACKWELL") {
        Arch::Blackwell
    } else if upper.contains("RTX 30")
        || upper.contains("RTX 20")
        || upper.contains("RTX A")
        || upper.contains("QUADRO RTX")
        || upper.contains("TITAN RTX")
    {
        Arch::AmpereTuring
    } else {
        Arch::Other
    }
}

fn arch_from_desc(
    desc: &windows::Win32::Graphics::Dxgi::DXGI_ADAPTER_DESC1,
    skip_flags: u32,
) -> Option<Arch> {
    if (desc.Flags & skip_flags) != 0 || desc.VendorId != 0x10DE {
        return None;
    }
    let len = desc
        .Description
        .iter()
        .position(|&c| c == 0)
        .unwrap_or(desc.Description.len());
    let name = String::from_utf16_lossy(&desc.Description[..len]);
    Some(classify_adapter_description(&name))
}

fn detect_arch_dxgi() -> Arch {
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, CreateDXGIFactory2, DXGI_ADAPTER_FLAG_REMOTE,
        DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_CREATE_FACTORY_FLAGS,
        DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IDXGIAdapter1, IDXGIFactory1, IDXGIFactory6,
    };

    let skip_flags = (DXGI_ADAPTER_FLAG_SOFTWARE.0 | DXGI_ADAPTER_FLAG_REMOTE.0) as u32;
    let mut fallback: Option<Arch> = None;

    // SAFETY: standard DXGI factory creation and high-performance GPU enumeration.
    if let Ok(factory6) = unsafe { CreateDXGIFactory2::<IDXGIFactory6>(DXGI_CREATE_FACTORY_FLAGS(0)) } {
        for index in 0..32 {
            // SAFETY: enumerating adapter indices sequentially on a live factory.
            let Ok(adapter) = (unsafe {
                factory6.EnumAdapterByGpuPreference::<IDXGIAdapter1>(
                    index,
                    DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
                )
            }) else {
                break;
            };
            // SAFETY: querying the adapter descriptor on a live adapter.
            let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
                continue;
            };
            if let Some(detected) = arch_from_desc(&desc, skip_flags) {
                if detected != Arch::Other {
                    return detected;
                }
                fallback.get_or_insert(detected);
            }
        }
        if let Some(arch) = fallback {
            return arch;
        }
    }

    // SAFETY: standard DXGI factory creation and adapter enumeration.
    let Ok(factory) = (unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }) else {
        return Arch::Other;
    };
    for index in 0..32 {
        // SAFETY: enumerating adapter indices sequentially on a live factory.
        let Ok(adapter) = (unsafe { factory.EnumAdapters1(index) }) else {
            break;
        };
        // SAFETY: querying the adapter descriptor on a live adapter.
        let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
            continue;
        };
        if let Some(detected) = arch_from_desc(&desc, skip_flags) {
            if detected != Arch::Other {
                return detected;
            }
            fallback.get_or_insert(detected);
        }
    }
    fallback.unwrap_or(Arch::Other)
}

/// Records the host D3D12 device adapter's architecture, overriding earlier DXGI enumeration.
pub fn set_device_adapter(luid: windows::Win32::Foundation::LUID) {
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter1,
        IDXGIFactory1, IDXGIFactory4,
    };

    // SAFETY: looking up the DXGI adapter matching `luid`.
    let adapter = unsafe {
        CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            .and_then(|factory| factory.EnumAdapterByLuid::<IDXGIAdapter1>(luid))
            .ok()
    }
    .or_else(|| {
        // SAFETY: fallback enumeration over DXGI adapters comparing LUID.
        let factory = unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }.ok()?;
        for index in 0..32 {
            let Ok(adapter) = (unsafe { factory.EnumAdapters1(index) }) else {
                break;
            };
            if let Ok(desc) = unsafe { adapter.GetDesc1() }
                && desc.AdapterLuid.LowPart == luid.LowPart
                && desc.AdapterLuid.HighPart == luid.HighPart
            {
                return Some(adapter);
            }
        }
        None
    });

    let Some(adapter) = adapter else {
        return;
    };
    // SAFETY: querying the adapter descriptor on a live adapter.
    let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
        return;
    };
    let detected = if desc.VendorId == 0x10DE {
        let len = desc
            .Description
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(desc.Description.len());
        let name = String::from_utf16_lossy(&desc.Description[..len]);
        classify_adapter_description(&name)
    } else {
        Arch::Other
    };
    ARCH.store(detected.to_u8(), Ordering::Release);
}

/// Detected NVIDIA GPU architecture, cached in an overridable atomic via DXGI enumeration.
pub fn arch() -> Arch {
    if let Some(cached) = Arch::from_u8(ARCH.load(Ordering::Acquire)) {
        return cached;
    }
    let detected = detect_arch_dxgi();
    let _ = ARCH.compare_exchange(ARCH_UNSET, detected.to_u8(), Ordering::AcqRel, Ordering::Acquire);
    Arch::from_u8(ARCH.load(Ordering::Acquire)).unwrap_or(detected)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ExecSection {
    rva: u32,
    size: u32,
}

#[derive(Debug, PartialEq, Eq)]
struct PeLayout {
    timestamp: u32,
    size_of_image: u32,
    exec_sections: Vec<ExecSection>,
    resources: Option<ExecSection>,
    text: Option<ExecSection>,
    exceptions: Option<ExecSection>,
}

fn read_u16_le(bytes: &[u8], off: usize) -> Option<u16> {
    let slice = bytes.get(off..off.checked_add(2)?)?;
    Some(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(bytes: &[u8], off: usize) -> Option<u32> {
    let slice = bytes.get(off..off.checked_add(4)?)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_i32_le(bytes: &[u8], off: usize) -> Option<i32> {
    let slice = bytes.get(off..off.checked_add(4)?)?;
    Some(i32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn parse_pe_layout(headers: &[u8]) -> Option<PeLayout> {
    if read_u16_le(headers, 0)? != IMAGE_DOS_SIGNATURE {
        return None;
    }
    let e_lfanew = read_i32_le(headers, 0x3C)?;
    if !(0x40..=0x10_000).contains(&e_lfanew) {
        return None;
    }
    let nt = e_lfanew as usize;
    if read_u32_le(headers, nt)? != IMAGE_NT_SIGNATURE {
        return None;
    }
    let file_header = nt.checked_add(4)?;
    if read_u16_le(headers, file_header)? != IMAGE_FILE_MACHINE_AMD64 {
        return None;
    }
    let num_sections = usize::from(read_u16_le(headers, file_header + 2)?);
    let opt_size = usize::from(read_u16_le(headers, file_header + 16)?);
    if opt_size < 112 {
        return None;
    }
    let opt_header = file_header.checked_add(20)?;
    if read_u16_le(headers, opt_header)? != IMAGE_NT_OPTIONAL_HDR64_MAGIC {
        return None;
    }
    let size_of_image = read_u32_le(headers, opt_header + 56)?;
    let sec_table = opt_header.checked_add(opt_size)?;
    let table_bytes = num_sections.checked_mul(40)?;
    let _ = headers.get(sec_table..sec_table.checked_add(table_bytes)?)?;

    let mut exec_sections = Vec::new();
    let mut text = None;
    for idx in 0..num_sections {
        let sec = sec_table + idx * 40;
        let virtual_size = read_u32_le(headers, sec + 8)?;
        let virtual_address = read_u32_le(headers, sec + 12)?;
        let raw_size = read_u32_le(headers, sec + 16)?;
        let characteristics = read_u32_le(headers, sec + 36)?;
        if (characteristics & IMAGE_SCN_MEM_EXECUTE) == 0 {
            continue;
        }
        let span = if virtual_size != 0 { virtual_size } else { raw_size };
        if virtual_address < size_of_image && span > 0 {
            let section = ExecSection {
                rva: virtual_address,
                size: span.min(size_of_image - virtual_address),
            };
            if headers.get(sec..sec + 8) == Some(b".text\0\0\0") {
                text = Some(section);
            }
            exec_sections.push(section);
        }
    }
    Some(PeLayout {
        timestamp: read_u32_le(headers, file_header + 4)?,
        size_of_image,
        exec_sections,
        resources: image_directory(headers, opt_header, opt_size, size_of_image, 2),
        text,
        exceptions: image_directory(headers, opt_header, opt_size, size_of_image, 3),
    })
}

fn image_directory(
    headers: &[u8], opt_header: usize, opt_size: usize, size_of_image: u32, index: u32,
) -> Option<ExecSection> {
    let entry = 112 + index as usize * 8;
    if opt_size < entry + 8 || read_u32_le(headers, opt_header + 108)? <= index {
        return None;
    }
    let rva = read_u32_le(headers, opt_header + entry)?;
    let size = read_u32_le(headers, opt_header + entry + 4)?;
    (rva != 0 && size != 0 && rva.checked_add(size)? <= size_of_image).then_some(ExecSection { rva, size })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GateKind {
    Unpatched,
    AlreadyPatched,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GateCandidate {
    rva: u32,
    patch_rva: u32,
    disp32: i32,
    target_rva: u32,
    kind: GateKind,
    max_gen: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GateScanResult {
    Found(GateCandidate),
    NotFound,
    Ambiguous(usize),
    Invalid(&'static str),
}

struct ExecSlice<'a> {
    rva: u32,
    bytes: &'a [u8],
}

fn match_gate_window(win: &[u8]) -> Option<(GateKind, i32, u32)> {
    if win.len() < 13 || win[0..2] != GATE_SIG_HEAD {
        return None;
    }
    let kind = if win[2..4] == GATE_ORIG_JCC {
        GateKind::Unpatched
    } else if win[2..4] == GATE_PATCHED_JMP {
        GateKind::AlreadyPatched
    } else {
        return None;
    };
    let disp32 = i32::from_le_bytes([win[4], win[5], win[6], win[7]]);
    if !(GATE_DISP32_MIN..=GATE_DISP32_MAX).contains(&disp32) {
        return None;
    }
    if win[8] != 0xbe || !matches!(win[9], 3 | 5) || win[10..13] != [0x00, 0x00, 0x00] {
        return None;
    }
    Some((kind, disp32, u32::from(win[9])))
}

fn scan_and_validate_gate(
    sections: &[ExecSlice<'_>],
    size_of_image: u32,
    read_target_4: impl Fn(u32) -> Option<[u8; 4]>,
    verify_seh: impl Fn(u32, u32) -> bool,
) -> GateScanResult {
    let mut matches: Vec<(u32, GateKind, i32, u32)> = Vec::new();
    for sec in sections {
        for (offset, win) in sec.bytes.windows(13).enumerate() {
            if let Some((kind, disp32, max_gen)) = match_gate_window(win) {
                let Some(rva) = u32::try_from(offset).ok().and_then(|o| sec.rva.checked_add(o)) else {
                    continue;
                };
                matches.push((rva, kind, disp32, max_gen));
            }
        }
    }
    if matches.is_empty() {
        return GateScanResult::NotFound;
    }
    if matches.len() != 1 {
        return GateScanResult::Ambiguous(matches.len());
    }

    let (rva, kind, disp32, max_gen) = matches[0];
    let Some(patch_rva) = rva.checked_add(2) else {
        return GateScanResult::Invalid("patch RVA overflow");
    };
    let target = i64::from(rva) + 8 + i64::from(disp32);
    if target < 0 || target + 4 > i64::from(size_of_image) {
        return GateScanResult::Invalid("gate branch target is outside module bounds");
    }
    let target_rva = target as u32;
    if read_target_4(target_rva) != Some(GATE_TARGET_CMP_R8D_1) {
        return GateScanResult::Invalid("gate branch target does not start with cmp r8d, 1");
    }
    let Some(seh_end_rva) = target_rva.checked_add(3) else {
        return GateScanResult::Invalid("SEH target RVA overflow");
    };
    if !verify_seh(rva, seh_end_rva) {
        return GateScanResult::Invalid("gate site and branch target do not share valid SEH entries in this image");
    }
    GateScanResult::Found(GateCandidate {
        rva,
        patch_rva,
        disp32,
        target_rva,
        kind,
        max_gen,
    })
}

fn scan_cap_mfg_gate(text: &ExecSlice<'_>, verify_seh: impl Fn(u32, u32) -> bool) -> GateScanResult {
    let mut candidate = None;
    let mut count = 0;
    for (offset, window) in text.bytes.windows(17).enumerate() {
        if window[..2] != [0x81, 0xfd] || window[6..8] != [0x0f, 0x8c]
            || window[12..] != [0xbf, 5, 0, 0, 0]
        {
            continue;
        }
        let kind = if window[2..6] == CAP_BLACKWELL {
            GateKind::Unpatched
        } else if window[2..6] == CAP_ADA {
            GateKind::AlreadyPatched
        } else {
            continue;
        };
        count += 1;
        candidate = Some((offset, kind, read_i32_le(window, 8).unwrap()));
    }
    let Some((offset, kind, disp32)) = candidate else { return GateScanResult::NotFound };
    if count != 1 {
        return GateScanResult::Ambiguous(count);
    }
    if !(GATE_DISP32_MIN..=GATE_DISP32_MAX).contains(&disp32) {
        return GateScanResult::Invalid("capability gate displacement is outside the expected range");
    }
    let target = offset + 12 + disp32 as usize;
    if text.bytes.get(target..target + CAP_TARGET.len()) != Some(&CAP_TARGET) {
        return GateScanResult::Invalid("capability gate branch target does not start with mov edi, 1");
    }
    let rva = text.rva + offset as u32;
    let target_rva = text.rva + target as u32;
    if !verify_seh(rva, target_rva + CAP_TARGET.len() as u32 - 1) {
        return GateScanResult::Invalid("capability gate and branch target do not share a PE unwind range");
    }
    GateScanResult::Found(GateCandidate { rva, patch_rva: rva + 2, disp32, target_rva, kind, max_gen: 5 })
}

fn same_cap_unwind_range(record: &[u8], site: u32, last: u32, image_size: u32) -> bool {
    matches!(
        (read_u32_le(record, 0), read_u32_le(record, 4), read_u32_le(record, 8)),
        (Some(begin), Some(end), Some(unwind))
            if begin <= site && site <= last && last < end && end <= image_size
                && (1..image_size).contains(&unwind)
    )
}

fn is_readable_protect(protect: u32) -> bool {
    use windows_sys::Win32::System::Memory::{
        PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY, PAGE_GUARD,
        PAGE_NOCACHE, PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOMBINE, PAGE_WRITECOPY,
    };

    if (protect & (PAGE_GUARD | PAGE_NOCACHE | PAGE_WRITECOMBINE)) != 0 {
        return false;
    }
    matches!(
        protect & 0xFF,
        PAGE_READONLY
            | PAGE_READWRITE
            | PAGE_WRITECOPY
            | PAGE_EXECUTE_READ
            | PAGE_EXECUTE_READWRITE
            | PAGE_EXECUTE_WRITECOPY
    )
}

fn range_is_readable(start: *const u8, len: usize) -> bool {
    range_has_protection(start, len, is_readable_protect)
}

fn range_has_protection(start: *const u8, len: usize, allows: impl Fn(u32) -> bool) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};

    if len == 0 {
        return true;
    }
    let mut cursor = start as usize;
    let Some(end) = cursor.checked_add(len) else {
        return false;
    };
    while cursor < end {
        let mut mbi = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: `mbi` is valid stack storage for `VirtualQuery`.
        let queried = unsafe { VirtualQuery(cursor as *const _, &mut mbi, size_of_val(&mbi)) };
        if queried == 0 || mbi.State != MEM_COMMIT || !allows(mbi.Protect) {
            return false;
        }
        let region_end = (mbi.BaseAddress as usize).saturating_add(mbi.RegionSize);
        if region_end <= cursor {
            return false;
        }
        cursor = region_end;
    }
    true
}

#[derive(Debug, PartialEq, Eq)]
enum PatchOutcome {
    Patched { rva: u32, max_gen: u32 },
    AlreadyPatched { max_gen: u32 },
    GateMissing,
    Rejected(&'static str),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProviderVerdict {
    Unlocked { max_gen: u32 },
    PreMultiFrame,
    GateMissing,
    Rejected,
}

impl ProviderVerdict {
    fn of(outcome: &PatchOutcome, version: Option<[u16; 4]>) -> Self {
        match (outcome, version) {
            (PatchOutcome::Patched { max_gen, .. } | PatchOutcome::AlreadyPatched { max_gen }, _) => {
                ProviderVerdict::Unlocked { max_gen: *max_gen }
            }
            (PatchOutcome::GateMissing, Some([major, ..])) if major < MFG_FAMILY_MAJOR => ProviderVerdict::PreMultiFrame,
            (PatchOutcome::GateMissing, _) => ProviderVerdict::GateMissing,
            (PatchOutcome::Rejected(_), _) => ProviderVerdict::Rejected,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GateSummary {
    patched: bool,
    missing: bool,
    rejected: bool,
    max_gen: u32,
}

fn summarize_providers(providers: &[(Option<[u16; 4]>, ProviderVerdict)]) -> Option<GateSummary> {
    let newest = providers.iter().filter_map(|(version, _)| *version).max();
    let verdicts: Vec<ProviderVerdict> = providers
        .iter()
        .filter(|(version, _)| version.is_none() || *version == newest)
        .map(|(_, verdict)| *verdict)
        .collect();
    if verdicts.is_empty() {
        return None;
    }
    let unlocked_max = verdicts
        .iter()
        .filter_map(|v| match v {
            ProviderVerdict::Unlocked { max_gen } => Some(*max_gen),
            _ => None,
        })
        .min();
    let rejected = verdicts.contains(&ProviderVerdict::Rejected);
    let modern_missing = verdicts.contains(&ProviderVerdict::GateMissing);
    let missing = modern_missing || (unlocked_max.is_none() && verdicts.contains(&ProviderVerdict::PreMultiFrame));
    let patched = unlocked_max.is_some() && !rejected && !modern_missing;
    Some(GateSummary {
        patched,
        missing,
        rejected,
        max_gen: unlocked_max.unwrap_or(1).clamp(1, 5),
    })
}

fn module_version(base: *const u8, layout: &PeLayout) -> Option<[u16; 4]> {
    let resources = layout.resources?;
    let ptr = unsafe { base.add(resources.rva as usize) };
    if !range_is_readable(ptr, resources.size as usize) {
        return None;
    }
    let bytes = unsafe { std::slice::from_raw_parts(ptr, resources.size as usize) };
    crate::dlssfg::file_version(bytes)
}

fn loaded_layout(base: *const u8) -> Result<PeLayout, &'static str> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};

    if base.is_null() {
        return Err("null module handle");
    }

    let mut hdr_mbi = MEMORY_BASIC_INFORMATION::default();
    // SAFETY: `hdr_mbi` is valid stack storage for `VirtualQuery`.
    if unsafe { VirtualQuery(base.cast(), &mut hdr_mbi, size_of_val(&hdr_mbi)) } == 0
        || hdr_mbi.State != MEM_COMMIT
        || !is_readable_protect(hdr_mbi.Protect)
    {
        return Err("module header is not readable");
    }
    let hdr_avail = (hdr_mbi.BaseAddress as usize)
        .saturating_add(hdr_mbi.RegionSize)
        .saturating_sub(base as usize)
        .min(0x10_000);
    if hdr_avail < 0x100 {
        return Err("module header region too small");
    }
    // SAFETY: `VirtualQuery` confirmed `hdr_avail` committed readable bytes starting at `base`.
    let header_bytes = unsafe { std::slice::from_raw_parts(base, hdr_avail) };
    parse_pe_layout(header_bytes).ok_or("invalid PE64 header")
}

pub(crate) fn loaded_module_version(module: windows_sys::Win32::Foundation::HMODULE) -> Option<[u16; 4]> {
    let base = module as *const u8;
    loaded_layout(base).ok().and_then(|layout| module_version(base, &layout))
}

/// Retains all local/unversioned items plus only those OTA items matching the
/// newest discovered version so old cached 100+ MB NGX OTA `.bin` images are
/// immediately unloaded instead of staying pinned in memory for the run.
pub(crate) fn retain_newest_ota_providers<T>(items: Vec<(T, bool, Option<[u16; 4]>)>) -> Vec<T> {
    let newest_ota = items
        .iter()
        .filter(|(_, is_ota, _)| *is_ota)
        .filter_map(|(_, _, v)| *v)
        .max();
    let mut kept_unversioned_ota = false;
    let mut out = Vec::with_capacity(items.len().min(4));
    for (item, is_ota, version) in items {
        if !is_ota {
            out.push(item);
        } else if let Some(newest) = newest_ota {
            if version == Some(newest) {
                out.push(item);
            }
        } else if !kept_unversioned_ota {
            kept_unversioned_ota = true;
            out.push(item);
        }
    }
    out
}

fn inspect_and_patch_module(module: windows_sys::Win32::Foundation::HMODULE) -> (PatchOutcome, PatchOutcome) {
    use windows_sys::Win32::System::Diagnostics::Debug::RtlLookupFunctionEntry;

    let base = module as *const u8;
    let layout = match loaded_layout(base) {
        Ok(layout) => layout,
        Err(why) => return (PatchOutcome::Rejected(why), PatchOutcome::Rejected(why)),
    };

    let mut sections = Vec::with_capacity(layout.exec_sections.len());
    for sec in &layout.exec_sections {
        // SAFETY: `sec.rva` is bounded by `size_of_image`, and `range_is_readable` checks pages before slicing.
        let sec_ptr = unsafe { base.add(sec.rva as usize) };
        if !range_is_readable(sec_ptr, sec.size as usize) {
            continue;
        }
        // SAFETY: `range_is_readable` confirmed every page in `[sec_ptr .. sec_ptr + sec.size]` is committed & readable.
        let bytes = unsafe { std::slice::from_raw_parts(sec_ptr, sec.size as usize) };
        sections.push(ExecSlice { rva: sec.rva, bytes });
    }

    let scan = scan_and_validate_gate(
        &sections,
        layout.size_of_image,
        |target_rva| {
            let end = target_rva.checked_add(4)?;
            if end > layout.size_of_image {
                return None;
            }
            // SAFETY: `target_rva + 4 <= size_of_image`, guarded by `range_is_readable`.
            let ptr = unsafe { base.add(target_rva as usize) };
            if !range_is_readable(ptr, 4) {
                return None;
            }
            // SAFETY: 4 readable bytes verified by `range_is_readable`.
            Some(unsafe { ptr.cast::<[u8; 4]>().read_unaligned() })
        },
        |rva, seh_end_rva| {
            let base_u64 = base as u64;
            let mut img_a = 0u64;
            let mut img_b = 0u64;
            // SAFETY: querying SEH unwind metadata for addresses within the loaded module.
            let fn_a = unsafe { RtlLookupFunctionEntry(base_u64 + u64::from(rva), &mut img_a, std::ptr::null_mut()) };
            // SAFETY: querying SEH unwind metadata for addresses within the loaded module.
            let fn_b = unsafe { RtlLookupFunctionEntry(base_u64 + u64::from(seh_end_rva), &mut img_b, std::ptr::null_mut()) };
            !fn_a.is_null() && !fn_b.is_null() && img_a == base_u64 && img_b == base_u64
        },
    );

    let cap = layout.text.and_then(|text| {
        let slice = sections.iter().find(|slice| slice.rva == text.rva && slice.bytes.len() == text.size as usize)?;
        Some(scan_cap_mfg_gate(slice, |site, last| {
            use windows_sys::Win32::System::Memory::PAGE_EXECUTE_READ;

            let Some(directory) = layout.exceptions else { return false };
            // SAFETY: the scanner checked both ends against the .text slice.
            let start = unsafe { base.add(site as usize) };
            if !range_has_protection(start, (last - site + 1) as usize, |prot| prot == PAGE_EXECUTE_READ) {
                return false;
            }
            let image = base as u64;
            let mut found_image = 0;
            // SAFETY: the source offset lies in this module's validated .text range.
            let entry = unsafe { RtlLookupFunctionEntry(image + u64::from(site), &mut found_image, std::ptr::null_mut()) };
            if found_image != image || entry.is_null() {
                return false;
            }
            let mut target_image = 0;
            // SAFETY: the complete target instruction is inside the same .text slice.
            let target_entry = unsafe {
                RtlLookupFunctionEntry(image + u64::from(last), &mut target_image, std::ptr::null_mut())
            };
            if target_image != image || target_entry != entry {
                return false;
            }
            let Some(offset) = (entry as u64).checked_sub(image + u64::from(directory.rva)) else { return false };
            let size = size_of::<windows_sys::Win32::System::Diagnostics::Debug::IMAGE_RUNTIME_FUNCTION_ENTRY>();
            if offset % size as u64 != 0 || offset + size as u64 > u64::from(directory.size) {
                return false;
            }
            let ptr = entry.cast::<u8>();
            // SAFETY: the loader returned a static .pdata record, and its full span was checked.
            range_is_readable(ptr, size)
                && same_cap_unwind_range(unsafe { std::slice::from_raw_parts(ptr, size) }, site, last, layout.size_of_image)
        }))
    }).unwrap_or(GateScanResult::NotFound);
    drop(sections);
    (patch_gate(base, scan, false), patch_gate(base, cap, true))
}

fn patch_gate(base: *const u8, scan: GateScanResult, capability: bool) -> PatchOutcome {
    use std::sync::atomic::AtomicU16;
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
        PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, VirtualProtect, VirtualQuery,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let cand = match scan {
        GateScanResult::Found(cand) => cand,
        GateScanResult::NotFound => return PatchOutcome::GateMissing,
        GateScanResult::Ambiguous(_) => return PatchOutcome::Rejected("multiple gate signature matches"),
        GateScanResult::Invalid(why) => return PatchOutcome::Rejected(why),
    };

    // SAFETY: `cand.patch_rva` lies inside a validated executable section of `module`.
    let patch_ptr = unsafe { base.add(cand.patch_rva as usize) };

    let mut mbi = MEMORY_BASIC_INFORMATION::default();
    // SAFETY: `mbi` is valid stack storage for `VirtualQuery`.
    if unsafe { VirtualQuery(patch_ptr.cast(), &mut mbi, size_of_val(&mbi)) } == 0 || mbi.State != MEM_COMMIT {
        return PatchOutcome::Rejected("patch page is not committed");
    }
    let remaining = (mbi.BaseAddress as usize)
        .saturating_add(mbi.RegionSize)
        .saturating_sub(patch_ptr as usize);
    let width = if capability { CAP_ADA.len() } else { GATE_PATCHED_JMP.len() };
    if remaining < width {
        return PatchOutcome::Rejected("patch crosses memory region");
    }

    if cand.kind == GateKind::AlreadyPatched {
        let base_prot = mbi.Protect & 0xFF;
        if (mbi.Protect & PAGE_GUARD) == 0
            && (base_prot == PAGE_EXECUTE_READ
                || !capability && matches!(base_prot, PAGE_EXECUTE_WRITECOPY | PAGE_EXECUTE_READWRITE))
        {
            return PatchOutcome::AlreadyPatched { max_gen: cand.max_gen };
        }
        return PatchOutcome::Rejected("unexpected page protection on already-patched gate");
    }

    if (mbi.Protect & 0xFF) != PAGE_EXECUTE_READ || (mbi.Protect & PAGE_GUARD) != 0 {
        return PatchOutcome::Rejected("gate page is not PAGE_EXECUTE_READ");
    }

    let mut old_protect = 0u32;
    // SAFETY: the entire patch is within a committed executable region.
    if unsafe { VirtualProtect(patch_ptr.cast(), width, PAGE_EXECUTE_WRITECOPY, &mut old_protect) } == 0 {
        return PatchOutcome::Rejected("VirtualProtect(PAGE_EXECUTE_WRITECOPY) failed");
    }

    // SAFETY: the patch range is committed and writable under PAGE_EXECUTE_WRITECOPY.
    unsafe {
        if capability {
            write_cap_threshold(patch_ptr);
        } else if (patch_ptr as usize).is_multiple_of(2) {
            (*(patch_ptr as *const AtomicU16)).store(u16::from_le_bytes(GATE_PATCHED_JMP), Ordering::SeqCst);
        } else {
            std::ptr::write_unaligned(
                patch_ptr.cast::<u16>().cast_mut(),
                u16::from_le_bytes(GATE_PATCHED_JMP),
            );
        }
        FlushInstructionCache(GetCurrentProcess(), patch_ptr.cast(), width);
    }

    let mut restored = 0u32;
    // SAFETY: restores the original protection on the same patch range.
    if unsafe { VirtualProtect(patch_ptr.cast(), width, old_protect, &mut restored) } == 0 {
        return PatchOutcome::Rejected("restoring executable page protection failed");
    }

    PatchOutcome::Patched {
        rva: cand.rva,
        max_gen: cand.max_gen,
    }
}

/// `patch_ptr` must point to the writable immediate of a validated capability gate.
unsafe fn write_cap_threshold(patch_ptr: *const u8) {
    // Only the low byte differs. Publish the new imm32 with one byte store.
    unsafe { (*patch_ptr.cast::<AtomicU8>()).store(CAP_ADA[0], Ordering::SeqCst) };
}

pub(crate) fn is_dlssg_provider_path(full_path: &str, file_name: &str) -> bool {
    let file_name_lower = file_name.to_ascii_lowercase();
    if file_name_lower.contains("nvngx_dlssg") {
        return true;
    }
    let full_path_lower = full_path.to_ascii_lowercase();
    (full_path_lower.contains("\\models\\dlssg\\")
        || full_path_lower.contains("/models/dlssg/")
        || full_path_lower.contains("\\models\\dlss_g\\")
        || full_path_lower.contains("/models/dlss_g/"))
        && file_name_lower.ends_with(".bin")
}

/// Inspects loaded `nvngx_dlssg*.dll` and NVIDIA OTA DLSS-G `.bin` modules and patches the Ada
/// `ngx_mfg_gate` check when `enabled() && arch() == Arch::Ada` (never patches on `Blackwell` or
/// when an external unlocker DLL is loaded).
pub fn try_unlock_loaded_providers() {
    unlock_preloaded(None);
}

/// Only the Streamline preload, before slInit, can supply a verified local handle.
/// Subsequent refreshes use the upstream unlock logic alone.
pub(crate) fn unlock_preloaded(verified: Option<usize>) {
    use windows_sys::Win32::Foundation::HMODULE;
    use windows_sys::Win32::System::LibraryLoader::GetModuleFileNameW;
    use windows_sys::Win32::System::ProcessStatus::EnumProcessModules;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    if !enabled() || external_loaded() || arch() != Arch::Ada {
        return;
    }

    // SAFETY: `GetCurrentProcess()` returns a pseudo-handle requiring no close.
    let process = unsafe { GetCurrentProcess() };
    let mut modules: Vec<HMODULE> = vec![std::ptr::null_mut(); 512];
    let mut needed = 0u32;
    loop {
        let cap_bytes = (modules.len() * size_of::<HMODULE>()) as u32;
        // SAFETY: `modules` is writable for `cap_bytes` bytes.
        if unsafe { EnumProcessModules(process, modules.as_mut_ptr(), cap_bytes, &mut needed) } == 0 {
            return;
        }
        let count = (needed as usize) / size_of::<HMODULE>();
        if count <= modules.len() {
            modules.truncate(count);
            break;
        }
        modules.resize(count, std::ptr::null_mut());
    }

    let mut path_buf = [0u16; 1024];
    let mut verdicts = Vec::new();
    let mut seen_handles = Vec::new();

    let prepare = |module: HMODULE, version, both| {
        if temporal_candidate(verified, module as usize, both, version)
            && let Err(why) = temporal::prepare(module)
        {
            tracing::warn!(%why, "MFG: temporal adjustment refused, keeping stock 0.9.0 MFG");
        }
    };
    static INSPECTED_CACHE: std::sync::Mutex<Vec<(usize, u32, Option<[u16; 4]>, ProviderVerdict, bool)>> =
        std::sync::Mutex::new(Vec::new());
    let mut cache = INSPECTED_CACHE.lock().unwrap_or_else(|e| e.into_inner());

    for module in modules {
        if module.is_null() {
            continue;
        }
        // SAFETY: `module` was returned by `EnumProcessModules`; `path_buf` is valid UTF-16 storage.
        let len = unsafe { GetModuleFileNameW(module, path_buf.as_mut_ptr(), path_buf.len() as u32) };
        if len == 0 {
            continue;
        }
        let full_path = String::from_utf16_lossy(&path_buf[..len as usize]);
        let file_name = full_path
            .rsplit(['\\', '/'])
            .next()
            .unwrap_or(full_path.as_str());
        if !is_dlssg_provider_path(&full_path, file_name) {
            continue;
        }

        let handle_key = module as usize;
        let image_size = loaded_layout(module as *const u8).map_or(0, |l| l.size_of_image);
        seen_handles.push((handle_key, image_size));
        if image_size != 0
            && let Some(&(_, _, version, verdict, both)) = cache
                .iter()
                .find(|&&(h, sz, _, _, _)| h == handle_key && sz == image_size)
        {
            prepare(module, version, both);
            verdicts.push((version, verdict));
            continue;
        }

        let (outcome, cap_outcome) = inspect_and_patch_module(module);
        let ready = |result: &PatchOutcome| matches!(result, PatchOutcome::Patched { .. } | PatchOutcome::AlreadyPatched { .. });
        match (ready(&outcome), ready(&cap_outcome)) {
            (true, true) => tracing::info!(module = %file_name, "MFG Unlocker: both Ada gates ready (ngx_mfg_gate and cap_mfg_gate)"),
            (true, false) => tracing::info!(module = %file_name, cap = ?cap_outcome, "MFG Unlocker: only Ada ngx_mfg_gate ready"),
            (false, true) => tracing::warn!(module = %file_name, ngx = ?outcome, "MFG Unlocker: only Ada cap_mfg_gate ready; holding safe cap"),
            (false, false) => {}
        }
        let version = loaded_module_version(module);
        let both = ready(&outcome) && ready(&cap_outcome);
        prepare(module, version, both);
        let verdict = ProviderVerdict::of(&outcome, version);
        verdicts.push((version, verdict));
        if image_size != 0 && cache.len() < 32 {
            cache.push((handle_key, image_size, version, verdict, both));
        }
        match outcome {
            PatchOutcome::Patched { rva, max_gen } => {
                tracing::info!(
                    module = %file_name,
                    rva = format_args!("{rva:#x}"),
                    max_x = max_gen + 1,
                    "MFG Unlocker: Ada ngx_mfg_gate patched"
                );
            }
            PatchOutcome::AlreadyPatched { max_gen } => {
                crate::pacing::unpaced!(
                    debug,
                    module = %file_name,
                    max_x = max_gen + 1,
                    "MFG Unlocker: Ada ngx_mfg_gate already patched"
                );
            }
            PatchOutcome::GateMissing => {
                crate::pacing::unpaced!(
                    warn,
                    module = %file_name,
                    version = ?version,
                    "MFG Unlocker: nvngx_dlssg lacks the known multi-frame gate"
                );
            }
            PatchOutcome::Rejected(why) => {
                crate::pacing::unpaced!(
                    warn,
                    module = %file_name,
                    reason = why,
                    "MFG Unlocker: Ada ngx_mfg_gate validation rejected patch; holding safe cap"
                );
            }
        }
    }

    cache.retain(|&(h, sz, _, _, _)| seen_handles.contains(&(h, sz)));
    drop(cache);

    if let Some(summary) = summarize_providers(&verdicts) {
        GATE_MAX_GENERATED.store(summary.max_gen, Ordering::Release);
        GATE_MISSING.store(summary.missing, Ordering::Release);
        GATE_REJECTED.store(summary.rejected, Ordering::Release);
        GATE_PATCHED.store(summary.patched, Ordering::Release);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn effective_max_generated_with(
    native_most: u32,
    arch: Arch,
    enabled: bool,
    external: bool,
    gate_patched: bool,
    gate_missing: bool,
    gate_rejected: bool,
    gate_max: u32,
) -> u32 {
    if !enabled && !external {
        return native_most.clamp(1, 5);
    }
    match arch {
        Arch::Ada => {
            if external {
                5
            } else if gate_patched {
                gate_max.clamp(1, 5)
            } else if gate_missing || gate_rejected {
                1
            } else {
                native_most.clamp(1, 5)
            }
        }
        Arch::Blackwell => native_most.clamp(1, 5),
        Arch::AmpereTuring | Arch::Other => {
            if external {
                5
            } else {
                native_most.clamp(1, 5)
            }
        }
    }
}

/// Effective maximum generated frames per title frame (`1` = 2x, `5` = 6x).
pub fn effective_max_generated(native_most: u32) -> u32 {
    effective_max_generated_with(
        native_most,
        arch(),
        enabled(),
        external_loaded(),
        GATE_PATCHED.load(Ordering::Acquire),
        GATE_MISSING.load(Ordering::Acquire),
        GATE_REJECTED.load(Ordering::Acquire),
        GATE_MAX_GENERATED.load(Ordering::Acquire),
    )
}

pub(crate) fn status_note_with(
    arch: Arch,
    enabled: bool,
    external: bool,
    gate_patched: bool,
    gate_missing: bool,
    gate_rejected: bool,
    gate_max: u32,
) -> Option<String> {
    if !enabled && !external {
        return None;
    }
    if external {
        return Some("MFG Unlocker: external DLL active.".to_owned());
    }
    match arch {
        Arch::Ada => {
            if gate_patched {
                let max_x = gate_max.clamp(1, 5) + 1;
                Some(format!("Built-in MFG Unlocker active (Ada gate patched, up to {max_x}x)."))
            } else if gate_rejected {
                Some(
                    "MFG Unlocker: Ada gate validation rejected patch (see log); held at safe cap"
                        .to_owned(),
                )
            } else if gate_missing {
                Some(
                    "MFG Unlocker: nvngx_dlssg.dll lacks multi-frame gate (update DLSS-G to 310.7+); held at 2x"
                        .to_owned(),
                )
            } else {
                Some("Built-in MFG Unlocker active (Ada).".to_owned())
            }
        }
        Arch::Blackwell => Some("Built-in MFG Unlocker active (Blackwell native, up to 6x).".to_owned()),
        Arch::AmpereTuring => {
            Some("Built-in MFG Unlocker active (RTX 30/20 requires external mfg\\winmm.dll for DLSS-G).".to_owned())
        }
        Arch::Other => Some("Built-in MFG Unlocker active.".to_owned()),
    }
}

/// Optional status note for the overlay menu explaining Ada hold, rejection, or active unlocker state.
pub fn status_note() -> Option<String> {
    if sm86_loaded() {
        return Some("dlssg_for_sm86: external DLL active.".to_owned());
    }
    status_note_with(
        arch(),
        enabled(),
        external_loaded(),
        GATE_PATCHED.load(Ordering::Acquire),
        GATE_MISSING.load(Ordering::Acquire),
        GATE_REJECTED.load(Ordering::Acquire),
        GATE_MAX_GENERATED.load(Ordering::Acquire),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_test_pe(sections: &[(u32, u32, &[u8])], size_of_image: u32) -> Vec<u8> {
        let mut img = vec![0u8; size_of_image as usize];
        // DOS header
        img[0..2].copy_from_slice(&IMAGE_DOS_SIGNATURE.to_le_bytes());
        let nt: usize = 0x80;
        img[0x3C..0x40].copy_from_slice(&(nt as u32).to_le_bytes());
        // NT signature + COFF header
        img[nt..nt + 4].copy_from_slice(&IMAGE_NT_SIGNATURE.to_le_bytes());
        img[nt + 4..nt + 6].copy_from_slice(&IMAGE_FILE_MACHINE_AMD64.to_le_bytes());
        img[nt + 6..nt + 8].copy_from_slice(&(sections.len() as u16).to_le_bytes());
        let opt_size: u16 = 0xF0;
        img[nt + 20..nt + 22].copy_from_slice(&opt_size.to_le_bytes());
        // Optional header (PE32+)
        let opt = nt + 24;
        img[opt..opt + 2].copy_from_slice(&IMAGE_NT_OPTIONAL_HDR64_MAGIC.to_le_bytes());
        img[opt + 56..opt + 60].copy_from_slice(&size_of_image.to_le_bytes());
        img[opt + 60..opt + 64].copy_from_slice(&0x400u32.to_le_bytes());
        // Section headers
        let sec_table = opt + usize::from(opt_size);
        for (i, &(rva, chars, bytes)) in sections.iter().enumerate() {
            let s = sec_table + i * 40;
            let vsize = bytes.len() as u32;
            img[s + 8..s + 12].copy_from_slice(&vsize.to_le_bytes());
            img[s + 12..s + 16].copy_from_slice(&rva.to_le_bytes());
            img[s + 16..s + 20].copy_from_slice(&vsize.to_le_bytes());
            img[s + 36..s + 40].copy_from_slice(&chars.to_le_bytes());
            img[rva as usize..rva as usize + bytes.len()].copy_from_slice(bytes);
        }
        img
    }

    fn scan_pe_bytes(image: &[u8], seh_ok: bool) -> GateScanResult {
        let layout = parse_pe_layout(image).expect("valid test PE");
        let slices: Vec<ExecSlice<'_>> = layout
            .exec_sections
            .iter()
            .map(|sec| ExecSlice {
                rva: sec.rva,
                bytes: &image[sec.rva as usize..sec.rva as usize + sec.size as usize],
            })
            .collect();
        scan_and_validate_gate(
            &slices,
            layout.size_of_image,
            |target_rva| {
                let s = image.get(target_rva as usize..target_rva as usize + 4)?;
                Some([s[0], s[1], s[2], s[3]])
            },
            |_, _| seh_ok,
        )
    }

    fn gate_bytes_with(patched: bool, disp32: i32, max_gen: u8) -> [u8; 13] {
        let jcc = if patched { GATE_PATCHED_JMP } else { GATE_ORIG_JCC };
        let d = disp32.to_le_bytes();
        [
            0x84, 0xd2,
            jcc[0], jcc[1],
            d[0], d[1], d[2], d[3],
            0xbe, max_gen, 0x00, 0x00, 0x00,
        ]
    }

    fn gate_bytes(patched: bool) -> [u8; 13] {
        gate_bytes_with(patched, 0x0103, 5)
    }

    #[test]
    fn pe_gate_finder_unique_match_and_already_patched() {
        let mut text = vec![0x90u8; 0x400];
        let gate_off = 0x40usize;
        text[gate_off..gate_off + 13].copy_from_slice(&gate_bytes(false));
        let target_off = gate_off + 8 + 0x0103;
        text[target_off..target_off + 4].copy_from_slice(&GATE_TARGET_CMP_R8D_1);

        let pe = build_test_pe(&[(0x1000, IMAGE_SCN_MEM_EXECUTE, &text)], 0x2000);
        assert_eq!(
            scan_pe_bytes(&pe, true),
            GateScanResult::Found(GateCandidate {
                rva: 0x1040,
                patch_rva: 0x1042,
                disp32: 0x0103,
                target_rva: 0x1040 + 8 + 0x0103,
                kind: GateKind::Unpatched,
                max_gen: 5,
            })
        );

        // Already patched [0xeb, 0x04] is recognized cleanly.
        let mut text_patched = text.clone();
        text_patched[gate_off..gate_off + 13].copy_from_slice(&gate_bytes(true));
        let pe_patched = build_test_pe(&[(0x1000, IMAGE_SCN_MEM_EXECUTE, &text_patched)], 0x2000);
        assert_eq!(
            scan_pe_bytes(&pe_patched, true),
            GateScanResult::Found(GateCandidate {
                rva: 0x1040,
                patch_rva: 0x1042,
                disp32: 0x0103,
                target_rva: 0x1040 + 8 + 0x0103,
                kind: GateKind::AlreadyPatched,
                max_gen: 5,
            })
        );
    }

    #[test]
    fn pe_gate_finder_supports_4x_310_1_variants_custom_disp32_unaligned_and_seh_end_byte() {
        // 1) DLSS-G 310.1-310.6 (max_gen = 3), custom disp32 = 0x240, odd (unaligned) RVA!
        let mut text = vec![0x90u8; 0x500];
        let gate_off = 0x41usize; // patch_rva = 0x1043 (odd)
        let disp32 = 0x0240i32;
        text[gate_off..gate_off + 13].copy_from_slice(&gate_bytes_with(false, disp32, 3));
        let target_off = gate_off + 8 + disp32 as usize;
        text[target_off..target_off + 4].copy_from_slice(&GATE_TARGET_CMP_R8D_1);
        let pe = build_test_pe(&[(0x1000, IMAGE_SCN_MEM_EXECUTE, &text)], 0x2000);

        let layout = parse_pe_layout(&pe).unwrap();
        let slices: Vec<ExecSlice<'_>> = layout
            .exec_sections
            .iter()
            .map(|sec| ExecSlice {
                rva: sec.rva,
                bytes: &pe[sec.rva as usize..sec.rva as usize + sec.size as usize],
            })
            .collect();
        let observed_seh_end = std::cell::Cell::new(0u32);
        let res = scan_and_validate_gate(
            &slices,
            layout.size_of_image,
            |target_rva| {
                let s = pe.get(target_rva as usize..target_rva as usize + 4)?;
                Some([s[0], s[1], s[2], s[3]])
            },
            |rva, seh_end| {
                assert_eq!(rva, 0x1041);
                observed_seh_end.set(seh_end);
                true
            },
        );
        let expected_target = 0x1041 + 8 + disp32 as u32;
        assert_eq!(observed_seh_end.get(), expected_target + 3);
        assert_eq!(
            res,
            GateScanResult::Found(GateCandidate {
                rva: 0x1041,
                patch_rva: 0x1043,
                disp32,
                target_rva: expected_target,
                kind: GateKind::Unpatched,
                max_gen: 3,
            })
        );

        // 2) Reject disp32 outside 0x10..=0x400 or unsupported max_gen (e.g. 7)
        let mut out_of_range = vec![0x90u8; 0x600];
        out_of_range[0x40..0x40 + 13].copy_from_slice(&gate_bytes_with(false, 0x0401, 5));
        out_of_range[0x100..0x100 + 13].copy_from_slice(&gate_bytes_with(false, 0x0008, 5));
        out_of_range[0x200..0x200 + 13].copy_from_slice(&gate_bytes_with(false, 0x0103, 7));
        let pe_bad = build_test_pe(&[(0x1000, IMAGE_SCN_MEM_EXECUTE, &out_of_range)], 0x2000);
        assert_eq!(scan_pe_bytes(&pe_bad, true), GateScanResult::NotFound);
    }

    #[test]
    fn pe_gate_finder_rejects_duplicates_bad_target_and_seh() {
        // 1) Missing gate -> NotFound (also verify non-executable section is ignored)
        let mut rdata = vec![0u8; 0x300];
        rdata[0x20..0x20 + 13].copy_from_slice(&gate_bytes(false));
        let pe_non_exec = build_test_pe(
            &[
                (0x1000, IMAGE_SCN_MEM_EXECUTE, &[0x90u8; 0x100]),
                (0x2000, 0x4000_0000, &rdata), // IMAGE_SCN_MEM_READ only
            ],
            0x3000,
        );
        assert_eq!(scan_pe_bytes(&pe_non_exec, true), GateScanResult::NotFound);

        // 2) Duplicate matches -> Ambiguous(2)
        let mut dup_text = vec![0x90u8; 0x600];
        dup_text[0x20..0x20 + 13].copy_from_slice(&gate_bytes(false));
        dup_text[0x20 + 8 + 0x103..0x20 + 8 + 0x103 + 4].copy_from_slice(&GATE_TARGET_CMP_R8D_1);
        dup_text[0x200..0x200 + 13].copy_from_slice(&gate_bytes(false));
        dup_text[0x200 + 8 + 0x103..0x200 + 8 + 0x103 + 4].copy_from_slice(&GATE_TARGET_CMP_R8D_1);
        let pe_dup = build_test_pe(&[(0x1000, IMAGE_SCN_MEM_EXECUTE, &dup_text)], 0x2000);
        assert_eq!(scan_pe_bytes(&pe_dup, true), GateScanResult::Ambiguous(2));

        // 3) Wrong instruction at branch target -> Invalid
        let mut bad_target = vec![0x90u8; 0x400];
        bad_target[0x40..0x40 + 13].copy_from_slice(&gate_bytes(false));
        let pe_bad_target = build_test_pe(&[(0x1000, IMAGE_SCN_MEM_EXECUTE, &bad_target)], 0x2000);
        assert!(matches!(scan_pe_bytes(&pe_bad_target, true), GateScanResult::Invalid(_)));

        // 4) SEH unwind mismatch -> Invalid
        let mut valid_text = vec![0x90u8; 0x400];
        valid_text[0x40..0x40 + 13].copy_from_slice(&gate_bytes(false));
        valid_text[0x40 + 8 + 0x103..0x40 + 8 + 0x103 + 4].copy_from_slice(&GATE_TARGET_CMP_R8D_1);
        let pe_seh_fail = build_test_pe(&[(0x1000, IMAGE_SCN_MEM_EXECUTE, &valid_text)], 0x2000);
        assert!(matches!(scan_pe_bytes(&pe_seh_fail, false), GateScanResult::Invalid(_)));
    }

    const CAP_SITE: usize = 0x2952;
    const CAP_LANDING: usize = CAP_SITE + 12 + 0x9c;

    fn cap_text() -> Vec<u8> {
        let mut text = vec![0x90; 0x3000];
        text[CAP_SITE..CAP_SITE + 17].copy_from_slice(&[
            0x81, 0xfd, 0xb0, 1, 0, 0, 0x0f, 0x8c, 0x9c, 0, 0, 0, 0xbf, 5, 0, 0, 0,
        ]);
        text[CAP_LANDING..CAP_LANDING + 5].copy_from_slice(&CAP_TARGET);
        text
    }

    fn scan_test_cap(text: &[u8], end: u32) -> GateScanResult {
        let unwind: Vec<u8> = [0x166c0u32, end, 0x20000].into_iter().flat_map(u32::to_le_bytes).collect();
        scan_cap_mfg_gate(&ExecSlice { rva: 0x14000, bytes: text }, |site, last| {
            same_cap_unwind_range(&unwind, site, last, 0x21000)
        })
    }

    #[test]
    fn cap_mfg_gate_patches_only_the_ada_threshold_and_is_idempotent() {
        let mut text = cap_text();
        let GateScanResult::Found(gate) = scan_test_cap(&text, 0x16b01) else { panic!("expected a unique validated gate") };
        assert_eq!(gate.rva, 0x16952);
        assert_eq!(gate.patch_rva, 0x16954);
        assert_eq!(gate.target_rva, 0x169fa);
        assert_eq!(gate.kind, GateKind::Unpatched);
        let immediate = CAP_SITE + 2;
        assert_eq!(&text[immediate..immediate + 4], &CAP_BLACKWELL);
        // SAFETY: the fixture is uniquely owned, writable, and the scanner verified the immediate.
        unsafe { write_cap_threshold(text.as_mut_ptr().add(immediate)) };
        assert_eq!(&text[immediate..immediate + 4], &CAP_ADA);
        assert_eq!(scan_test_cap(&text, 0x16b01), GateScanResult::Found(GateCandidate {
            kind: GateKind::AlreadyPatched,
            ..gate
        }));
    }

    #[test]
    fn cap_mfg_gate_rejects_bad_target_displacement_unwind_and_duplicates() {
        let mut text = cap_text();
        assert!(matches!(scan_test_cap(&text, 0x169fe), GateScanResult::Invalid(_)));
        text[CAP_LANDING] = 0x90;
        assert!(matches!(scan_test_cap(&text, 0x16b01), GateScanResult::Invalid(_)));
        text[CAP_SITE + 8..CAP_SITE + 12].copy_from_slice(&(-0x9ci32).to_le_bytes());
        assert!(matches!(scan_test_cap(&text, 0x16b01), GateScanResult::Invalid(_)));
        let mut text = cap_text();
        text.copy_within(CAP_SITE..CAP_SITE + 17, CAP_SITE + 0x40);
        assert_eq!(scan_test_cap(&text, 0x16b01), GateScanResult::Ambiguous(2));
    }

    #[test]
    fn dlssg_provider_path_matches_dll_and_ota_bin() {
        assert!(is_dlssg_provider_path(
            r"C:\Larp\bin\dlss\nvngx_dlssg.dll",
            "nvngx_dlssg.dll"
        ));
        assert!(is_dlssg_provider_path(
            r"C:\ProgramData\NVIDIA\NGX\models\dlssg\versions\190_E658703.bin",
            "190_E658703.bin"
        ));
        assert!(!is_dlssg_provider_path(
            r"C:\ProgramData\NVIDIA\NGX\models\dlss\versions\190_E658703.bin",
            "190_E658703.bin"
        ));
        assert!(!is_dlssg_provider_path(r"C:\Larp\bin\dlss\nvngx_dlss.dll", "nvngx_dlss.dll"));
    }

    #[test]
    fn gpu_architecture_classification() {
        assert_eq!(classify_adapter_description("NVIDIA GeForce RTX 5090"), Arch::Blackwell);
        assert_eq!(classify_adapter_description("nvidia geforce rtx 5070 ti"), Arch::Blackwell);
        assert_eq!(classify_adapter_description("NVIDIA RTX PRO 6000 Blackwell"), Arch::Blackwell);
        assert_eq!(classify_adapter_description("NVIDIA GeForce RTX 4090"), Arch::Ada);
        assert_eq!(classify_adapter_description("NVIDIA GeForce RTX 4060 Laptop GPU"), Arch::Ada);
        assert_eq!(classify_adapter_description("NVIDIA RTX 5000 Ada Generation"), Arch::Ada);
        assert_eq!(classify_adapter_description("NVIDIA RTX 6000 Ada"), Arch::Ada);
        assert_eq!(classify_adapter_description("NVIDIA RTX 2000 Ada Generation"), Arch::Ada);
        assert_eq!(classify_adapter_description("NVIDIA L40S"), Arch::Ada);
        assert_eq!(classify_adapter_description("NVIDIA L40"), Arch::Ada);
        assert_eq!(classify_adapter_description("NVIDIA GeForce RTX 3080"), Arch::AmpereTuring);
        assert_eq!(classify_adapter_description("NVIDIA GeForce RTX 2080 Ti"), Arch::AmpereTuring);
        assert_eq!(classify_adapter_description("NVIDIA RTX A5000"), Arch::AmpereTuring);
        assert_eq!(classify_adapter_description("Quadro RTX 4000"), Arch::AmpereTuring);
        assert_eq!(classify_adapter_description("Quadro RTX 6000"), Arch::AmpereTuring);
        assert_eq!(classify_adapter_description("NVIDIA TITAN RTX"), Arch::AmpereTuring);
        assert_eq!(classify_adapter_description("AMD Radeon RX 7900 XTX"), Arch::Other);
        assert_eq!(classify_adapter_description("Microsoft Basic Display Adapter"), Arch::Other);
    }

    #[test]
    fn effective_max_generated_policy_states() {
        // Off: preserves native limit up to 6x (5 generated), including Blackwell native 6x
        assert_eq!(effective_max_generated_with(0, Arch::Blackwell, false, false, false, false, false, 5), 1);
        assert_eq!(effective_max_generated_with(1, Arch::Ada, false, false, false, false, false, 5), 1);
        assert_eq!(effective_max_generated_with(3, Arch::Blackwell, false, false, false, false, false, 5), 3);
        assert_eq!(effective_max_generated_with(5, Arch::Blackwell, false, false, false, false, false, 5), 5);

        // Blackwell enabled: respects native driver/DLL limit (4x DLL -> 3, 6x DLL -> 5)
        assert_eq!(effective_max_generated_with(1, Arch::Blackwell, true, false, false, false, false, 5), 1);
        assert_eq!(effective_max_generated_with(3, Arch::Blackwell, true, false, false, false, false, 5), 3);
        assert_eq!(effective_max_generated_with(5, Arch::Blackwell, true, false, false, false, false, 5), 5);

        // Ada enabled: gate patched -> discovered gate_max (3 or 5); missing/rejected -> safe hold at 1 (2x)
        assert_eq!(effective_max_generated_with(1, Arch::Ada, true, false, true, false, false, 5), 5);
        assert_eq!(effective_max_generated_with(1, Arch::Ada, true, false, true, false, false, 3), 3);
        assert_eq!(effective_max_generated_with(3, Arch::Ada, true, false, false, true, false, 5), 1);
        assert_eq!(effective_max_generated_with(3, Arch::Ada, true, false, false, false, true, 5), 1);
        assert_eq!(effective_max_generated_with(1, Arch::Ada, true, false, false, false, false, 5), 1);
        assert_eq!(effective_max_generated_with(3, Arch::Ada, true, false, false, false, false, 5), 3);

        // External DLL loaded (Ampere/Turing, Ada even if missing/rejected gate, Other) -> 5 (6x)
        assert_eq!(effective_max_generated_with(1, Arch::AmpereTuring, true, true, false, false, false, 5), 5);
        assert_eq!(effective_max_generated_with(1, Arch::AmpereTuring, false, true, false, false, false, 5), 5);
        assert_eq!(effective_max_generated_with(1, Arch::Ada, true, true, false, true, false, 5), 5);
        assert_eq!(effective_max_generated_with(1, Arch::Ada, true, true, false, false, true, 5), 5);
        assert_eq!(effective_max_generated_with(1, Arch::AmpereTuring, true, false, false, false, false, 5), 1);
        assert_eq!(effective_max_generated_with(5, Arch::AmpereTuring, true, false, false, false, false, 5), 5);
    }

    #[test]
    fn mode_parsing_separates_auto_from_explicit_on_and_off() {
        for on in ["1", " true ", "ON", "on"] {
            assert_eq!(parse_mode(Some(on)), Mode::On, "{on}");
        }
        for off in ["0", "false", " OFF "] {
            assert_eq!(parse_mode(Some(off)), Mode::Off, "{off}");
        }
        for auto in [None, Some(""), Some("  "), Some("auto"), Some("AUTO"), Some("yes"), Some("2")] {
            assert_eq!(parse_mode(auto), Mode::Auto, "{auto:?}");
        }
    }

    #[test]
    fn auto_enables_the_builtin_unlocker_only_on_ada_without_a_winmm_proxy() {
        assert!(enabled_for(Mode::Auto, Arch::Ada, false));
        assert!(!enabled_for(Mode::Auto, Arch::Ada, true));
        for arch in [Arch::Blackwell, Arch::AmpereTuring, Arch::Other] {
            assert!(!enabled_for(Mode::Auto, arch, false), "{arch:?}");
        }
        for arch in [Arch::Ada, Arch::Blackwell, Arch::AmpereTuring, Arch::Other] {
            for proxy in [false, true] {
                assert!(enabled_for(Mode::On, arch, proxy), "{arch:?} {proxy}");
                assert!(!enabled_for(Mode::Off, arch, proxy), "{arch:?} {proxy}");
            }
        }
    }

    #[test]
    fn ada_auto_lifts_a_live_2x_session_to_4x_once_the_gate_is_patched() {
        let on = enabled_for(Mode::Auto, Arch::Ada, false);
        let before_unlock = effective_max_generated_with(1, Arch::Ada, on, false, false, false, false, 5);
        assert_eq!(before_unlock, 1);
        let after_unlock = effective_max_generated_with(1, Arch::Ada, on, false, true, false, false, 5);
        let wanted_4x = 3;
        assert_eq!(wanted_4x.min(after_unlock), 3);
        assert_eq!(5u32.min(after_unlock), 5);

        let off = enabled_for(Mode::Off, Arch::Ada, false);
        assert_eq!(wanted_4x.min(effective_max_generated_with(1, Arch::Ada, off, false, true, false, false, 5)), 1);
        let ampere = enabled_for(Mode::Auto, Arch::AmpereTuring, false);
        assert_eq!(wanted_4x.min(effective_max_generated_with(1, Arch::AmpereTuring, ampere, false, false, false, false, 5)), 1);
        let blackwell = enabled_for(Mode::Auto, Arch::Blackwell, false);
        assert_eq!(5u32.min(effective_max_generated_with(5, Arch::Blackwell, blackwell, false, false, false, false, 5)), 5);
    }

    #[test]
    fn provider_summary_holds_when_any_loaded_gate_stays_unpatched() {
        use ProviderVerdict::{GateMissing, PreMultiFrame, Rejected, Unlocked};
        let summary = |v: &[ProviderVerdict]| summarize_providers(&v.iter().map(|&verdict| (None, verdict)).collect::<Vec<_>>());
        let held = |missing, rejected| GateSummary { patched: false, missing, rejected, max_gen: 5 };

        assert_eq!(summary(&[]), None);
        assert_eq!(
            summary(&[Unlocked { max_gen: 5 }]),
            Some(GateSummary { patched: true, missing: false, rejected: false, max_gen: 5 })
        );
        assert_eq!(
            summary(&[Unlocked { max_gen: 5 }, Unlocked { max_gen: 3 }]),
            Some(GateSummary { patched: true, missing: false, rejected: false, max_gen: 3 })
        );
        assert_eq!(
            summary(&[PreMultiFrame, Unlocked { max_gen: 5 }, PreMultiFrame]),
            Some(GateSummary { patched: true, missing: false, rejected: false, max_gen: 5 })
        );
        assert_eq!(summary(&[Unlocked { max_gen: 5 }, Rejected]), Some(held(false, true)));
        assert_eq!(summary(&[Rejected, Unlocked { max_gen: 5 }]), Some(held(false, true)));
        assert_eq!(summary(&[Unlocked { max_gen: 5 }, GateMissing]), Some(held(true, false)));
        assert_eq!(
            summary(&[PreMultiFrame]),
            Some(GateSummary { patched: false, missing: true, rejected: false, max_gen: 1 })
        );
        assert_eq!(
            summary(&[GateMissing, Rejected]),
            Some(GateSummary { patched: false, missing: true, rejected: true, max_gen: 1 })
        );

        for s in [
            summary(&[Unlocked { max_gen: 5 }, Rejected]),
            summary(&[Unlocked { max_gen: 5 }, GateMissing]),
        ]
        .into_iter()
        .flatten()
        {
            let cap = effective_max_generated_with(1, Arch::Ada, true, false, s.patched, s.missing, s.rejected, s.max_gen);
            assert_eq!(cap, 1, "{s:?}");
        }
    }

    #[test]
    fn only_the_newest_loaded_provider_version_decides_the_cap() {
        use ProviderVerdict::{GateMissing, Rejected, Unlocked};
        let current = Some([310, 9, 16, 0]);
        let cached = Some([310, 2, 1, 0]);
        let unlocked = |max_gen| GateSummary { patched: true, missing: false, rejected: false, max_gen };

        assert_eq!(summarize_providers(&[(current, Unlocked { max_gen: 5 }), (cached, GateMissing)]), Some(unlocked(5)));
        assert_eq!(summarize_providers(&[(cached, Rejected), (current, Unlocked { max_gen: 5 })]), Some(unlocked(5)));
        assert_eq!(
            summarize_providers(&[(current, Unlocked { max_gen: 5 }), (cached, Unlocked { max_gen: 2 })]),
            Some(unlocked(5))
        );
        assert_eq!(
            summarize_providers(&[(current, Unlocked { max_gen: 5 }), (current, Unlocked { max_gen: 3 })]),
            Some(unlocked(3))
        );
        assert_eq!(
            summarize_providers(&[(cached, Unlocked { max_gen: 5 }), (current, GateMissing)]),
            Some(GateSummary { patched: false, missing: true, rejected: false, max_gen: 1 })
        );
        assert_eq!(
            summarize_providers(&[(current, Unlocked { max_gen: 5 }), (None, GateMissing)]),
            Some(GateSummary { patched: false, missing: true, rejected: false, max_gen: 5 })
        );
    }

    #[test]
    fn only_a_gateless_provider_older_than_the_multi_frame_family_is_inert() {
        let missing = |version| ProviderVerdict::of(&PatchOutcome::GateMissing, version);
        assert_eq!(missing(Some([3, 8, 10, 0])), ProviderVerdict::PreMultiFrame);
        assert_eq!(missing(Some([310, 9, 16, 0])), ProviderVerdict::GateMissing);
        assert_eq!(missing(Some([311, 0, 0, 0])), ProviderVerdict::GateMissing);
        assert_eq!(missing(None), ProviderVerdict::GateMissing);
        assert_eq!(ProviderVerdict::of(&PatchOutcome::Rejected("x"), None), ProviderVerdict::Rejected);
        assert_eq!(
            ProviderVerdict::of(&PatchOutcome::AlreadyPatched { max_gen: 3 }, Some([3, 8, 10, 0])),
            ProviderVerdict::Unlocked { max_gen: 3 }
        );
        assert_eq!(
            ProviderVerdict::of(&PatchOutcome::Patched { rva: 0x1040, max_gen: 5 }, None),
            ProviderVerdict::Unlocked { max_gen: 5 }
        );
    }

    #[test]
    fn the_resource_directory_yields_the_provider_version() {
        let mut pe = build_test_pe(&[(0x1000, IMAGE_SCN_MEM_EXECUTE, &[0x90u8; 0x100])], 0x3000);
        let opt = 0x80 + 24;
        pe[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes());
        pe[opt + 128..opt + 132].copy_from_slice(&0x2000u32.to_le_bytes());
        pe[opt + 132..opt + 136].copy_from_slice(&0x200u32.to_le_bytes());
        let fixed: Vec<u8> = [0xFEEF_04BDu32, 0x0001_0000, (310 << 16) | 9, 16 << 16]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        pe[0x2040..0x2040 + fixed.len()].copy_from_slice(&fixed);

        let layout = parse_pe_layout(&pe).expect("valid test PE");
        assert_eq!(layout.resources, Some(ExecSection { rva: 0x2000, size: 0x200 }));
        assert_eq!(module_version(pe.as_ptr(), &layout), Some([310, 9, 16, 0]));

        let bare = build_test_pe(&[(0x1000, IMAGE_SCN_MEM_EXECUTE, &[0x90u8; 0x100])], 0x3000);
        let bare_layout = parse_pe_layout(&bare).expect("valid test PE");
        assert_eq!(bare_layout.resources, None);
        assert_eq!(module_version(bare.as_ptr(), &bare_layout), None);
    }

    #[test]
    fn status_notes() {
        assert_eq!(status_note_with(Arch::Blackwell, false, false, false, false, false, 5), None);
        assert_eq!(
            status_note_with(Arch::Ada, true, false, false, true, false, 5).as_deref(),
            Some("MFG Unlocker: nvngx_dlssg.dll lacks multi-frame gate (update DLSS-G to 310.7+); held at 2x")
        );
        assert!(
            status_note_with(Arch::Ada, true, false, false, false, true, 5)
                .as_deref()
                .is_some_and(|s| s.contains("rejected"))
        );
        assert_eq!(
            status_note_with(Arch::Ada, true, false, true, false, false, 5).as_deref(),
            Some("Built-in MFG Unlocker active (Ada gate patched, up to 6x).")
        );
        assert_eq!(
            status_note_with(Arch::Ada, true, false, true, false, false, 3).as_deref(),
            Some("Built-in MFG Unlocker active (Ada gate patched, up to 4x).")
        );
        assert!(status_note_with(Arch::Blackwell, true, false, false, false, false, 5).is_some());
        assert!(status_note_with(Arch::AmpereTuring, false, true, false, false, false, 5).is_some());
    }

    #[test]
    fn retain_newest_ota_providers_drops_stale_cached_ota_bins() {
        let items = vec![
            ("local_dll", false, Some([310, 2, 1, 0])),
            ("ota_310_9", true, Some([310, 9, 16, 0])),
            ("ota_310_5", true, Some([310, 5, 0, 0])),
            ("ota_310_2", true, Some([310, 2, 1, 0])),
        ];
        assert_eq!(retain_newest_ota_providers(items), vec!["local_dll", "ota_310_9"]);

        let unversioned = vec![
            ("local_dll", false, None),
            ("ota_a", true, None),
            ("ota_b", true, None),
        ];
        assert_eq!(retain_newest_ota_providers(unversioned), vec!["local_dll", "ota_a"]);
    }

    #[test]
    fn is_dlssg_provider_path_matches_both_dlssg_and_dlss_g_ota_folders() {
        assert!(is_dlssg_provider_path(
            r"C:\ProgramData\NVIDIA\NGX\models\dlssg\versions\20316672\files\160_E658700.bin",
            "160_E658700.bin",
        ));
        assert!(is_dlssg_provider_path(
            r"C:\ProgramData\NVIDIA\NGX\models\dlss_g\versions\20316672\files\160_E658700.bin",
            "160_E658700.bin",
        ));
        assert!(is_dlssg_provider_path(
            "/ProgramData/NVIDIA/NGX/models/dlss_g/versions/20316672/files/160_E658700.bin",
            "160_E658700.bin",
        ));
        assert!(!is_dlssg_provider_path(
            r"C:\ProgramData\NVIDIA\NGX\models\dlss\versions\20316672\files\160_E658700.bin",
            "160_E658700.bin",
        ));
    }

    #[test]
    fn summarize_providers_ignores_older_versioned_gate_missing_when_newest_is_unlocked() {
        let summary = summarize_providers(&[
            (Some([310, 9, 16, 0]), ProviderVerdict::Unlocked { max_gen: 3 }),
            (Some([310, 2, 1, 0]), ProviderVerdict::GateMissing),
        ])
        .expect("summary");
        assert!(summary.patched);
        assert!(!summary.missing);
        assert_eq!(summary.max_gen, 3);

        // Unknown-version loaded provider with missing gate conservatively holds patched = false.
        let unknown_ver = summarize_providers(&[
            (Some([310, 9, 16, 0]), ProviderVerdict::Unlocked { max_gen: 3 }),
            (None, ProviderVerdict::GateMissing),
        ])
        .expect("summary");
        assert!(!unknown_ver.patched);
        assert!(unknown_ver.missing);
    }
}
