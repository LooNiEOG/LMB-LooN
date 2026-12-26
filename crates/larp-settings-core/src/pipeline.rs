use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::Path;

use crate::registry::{SettingId, setting};
use crate::toml::{LmbDoc, LmbValue, migrate_in_place, parse_tolerant_bool};

macro_rules! tokens {
    ($name:ident, $default:ident, $($variant:ident => $text:literal),+ $(,)?) => {
        #[derive(Clone, Copy, Debug, Eq, PartialEq)]
        pub enum $name { $($variant),+ }
        impl Default for $name {
            fn default() -> Self { Self::$default }
        }
        impl $name {
            pub const fn as_str(self) -> &'static str {
                match self { $(Self::$variant => $text),+ }
            }
            pub fn from_token(token: &str) -> Option<Self> {
                match token { $($text => Some(Self::$variant)),+, _ => None }
            }
        }
    };
}

tokens!(Upscaler, Dlss, Off => "off", Dlss => "dlss", Fsr => "fsr", DittoSr => "dittosr", Xess => "xess");
tokens!(FgMultiplier, Off, Off => "off", X2 => "2x", X3 => "3x", X4 => "4x", X5 => "5x", X6 => "6x");
tokens!(LatencyMode, Reflex, Off => "off", Reflex => "reflex", ReflexBoost => "reflex_boost", FrameWarp => "frame_warp");
tokens!(MfgUnlocker, Auto, Auto => "auto", Off => "off", On => "on");
tokens!(Sm86FgEngine, Xess, Xess => "xess", Dlss => "dlss");
tokens!(DlssNrBuild, Auto, Auto => "auto", Fp8 => "fp8", Fp16 => "fp16");

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum FgBackend {
    #[default]
    Auto,
    Off,
    DlssStreamline,
    DlssNgx,
    Fsr,
    Xess,
    Mvfg,
}

impl FgBackend {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Off => "off",
            Self::DlssStreamline => "dlss_streamline",
            Self::DlssNgx => "dlss_ngx",
            Self::Fsr => "fsr",
            Self::Xess => "xess",
            Self::Mvfg => "mvfg",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Off => "Off",
            Self::DlssStreamline => "Streamline (Skodar)",
            Self::DlssNgx => "DLSS NGX",
            Self::Fsr => "FSR",
            Self::Xess => "XeSS",
            Self::Mvfg => "MVFG",
        }
    }

    /// Parses a canonical token. Retired `"skodar"` is silently aliased to
    /// `DlssStreamline` so legacy configs never fail and can never bypass Reflex.
    pub fn from_token(token: &str) -> Option<Self> {
        match token {
            "auto" => Some(Self::Auto),
            "off" => Some(Self::Off),
            "dlss_streamline" | "skodar" => Some(Self::DlssStreamline),
            "dlss_ngx" => Some(Self::DlssNgx),
            "fsr" => Some(Self::Fsr),
            "xess" => Some(Self::Xess),
            "mvfg" => Some(Self::Mvfg),
            _ => None,
        }
    }

    /// Case-insensitive parser accepting canonical tokens plus legacy aliases
    /// (`skodar`, `streamline`, `sl`, `on`, `ngx`, `native`).
    pub fn parse(token: &str) -> Option<Self> {
        match token.trim().to_ascii_lowercase().as_str() {
            "streamline" | "sl" | "on" | "skodar" => Some(Self::DlssStreamline),
            "ngx" | "native" => Some(Self::DlssNgx),
            other => Self::from_token(other),
        }
    }
}

impl FgMultiplier {
    pub const fn factor(self) -> u8 {
        match self {
            Self::Off => 1,
            Self::X2 => 2,
            Self::X3 => 3,
            Self::X4 => 4,
            Self::X5 => 5,
            Self::X6 => 6,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum GpuVendor {
    Nvidia,
    Amd,
    Intel,
    #[default]
    Other,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum NvidiaArch {
    Blackwell50,
    Ada40,
    Ampere30,
    Turing20,
    Older,
    #[default]
    None,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PipelineIntent {
    pub upscaler: Upscaler,
    pub ray_reconstruction: bool,
    pub fg_backend: FgBackend,
    pub fg_multiplier: FgMultiplier,
    /// On also represents the forced legacy/environment setting.
    pub mfg_unlocker: MfgUnlocker,
    pub sm86_fg: bool,
    pub sm86_fg_engine: Sm86FgEngine,
    pub sm86_fg_hud: bool,
    pub latency_mode: LatencyMode,
    pub frame_warp_with_fg: bool,
    pub dlss_nr: bool,
    pub dlss_nr_build: DlssNrBuild,
    pub hdr: bool,
    pub vsync: bool,
    /// A zero cap means automatic/unlimited.
    pub frame_rate: u32,
    /// Environment variable names or canonical keys whose values have already
    /// been substituted by the caller. A name alone conveys no override value.
    pub overridden_keys: BTreeSet<String>,
}

impl Default for PipelineIntent {
    fn default() -> Self {
        Self::from_lmb(&LmbDoc::new())
    }
}

impl PipelineIntent {
    /// Read settings and inherited defaults from either current or legacy TOML.
    /// Callers with environment overrides should use [`resolve_pipeline_intent`].
    pub fn from_lmb(doc: &LmbDoc) -> Self {
        use SettingId::*;
        let mut doc = doc.clone();
        migrate_in_place(&mut doc);
        let value = |id| {
            let def = setting(id);
            doc.get(def.section, def.key)
                .and_then(LmbValue::scalar_text)
                .unwrap_or_else(|| def.default.to_owned())
        };
        let flag = |id| parse_tolerant_bool(&value(id)).unwrap_or(false);
        Self {
            upscaler: crate::pipeline::Upscaler::from_token(&value(Upscaler)).unwrap_or_default(),
            ray_reconstruction: flag(RayReconstruction),
            fg_backend: crate::pipeline::FgBackend::from_token(&value(FgBackend)).unwrap_or_default(),
            fg_multiplier: crate::pipeline::FgMultiplier::from_token(&value(FgMultiplier)).unwrap_or_default(),
            mfg_unlocker: crate::pipeline::MfgUnlocker::from_token(&value(MfgUnlocker)).unwrap_or_default(),
            sm86_fg: flag(Sm86Fg),
            sm86_fg_engine: crate::pipeline::Sm86FgEngine::from_token(&value(Sm86FgEngine)).unwrap_or_default(),
            sm86_fg_hud: flag(Sm86FgHud),
            latency_mode: crate::pipeline::LatencyMode::from_token(&value(LatencyMode)).unwrap_or_default(),
            frame_warp_with_fg: flag(FrameWarpWithFg),
            dlss_nr: flag(DlssNr),
            dlss_nr_build: crate::pipeline::DlssNrBuild::from_token(&value(DlssNrBuild)).unwrap_or_default(),
            hdr: flag(Hdr),
            vsync: flag(Vsync),
            frame_rate: value(FrameRate).parse().unwrap_or_default(),
            overridden_keys: BTreeSet::new(),
        }
    }
}

fn env_multiplier_token(value: &str) -> String {
    match value {
        "off" | "false" | "no" | "0" | "1" | "1x" => "off".to_owned(),
        "on" | "true" | "yes" | "2" | "2x" => "2x".to_owned(),
        "3" | "3x" => "3x".to_owned(),
        "4" | "4x" => "4x".to_owned(),
        "5" | "5x" => "5x".to_owned(),
        "6" | "6x" => "6x".to_owned(),
        _ => value.to_owned(),
    }
}

fn env_switched_off(value: &str) -> bool {
    matches!(value, "auto" | "off" | "0" | "false" | "no")
}

fn env_names_another_generator(value: &str) -> bool {
    matches!(
        value,
        "fsr"
            | "mvfg"
            | "dlss"
            | "dlss_ngx"
            | "ngx"
            | "native"
            | "dlss_streamline"
            | "streamline"
            | "sl"
            | "skodar"
            | "on"
            | "off"
            | "0"
            | "false"
            | "no"
    )
}

fn env_warp_enabled(value: &str) -> bool {
    matches!(value, "1" | "2" | "on" | "true" | "yes" | "native" | "ngx")
}

/// Single canonical pipeline intent builder shared by engine and launcher.
///
/// Applies environment / `[overrides]` variables on top of `doc` using one deterministic
/// set of parsing rules (covering `LARP_UPSCALER=0/false`, `LARP_FG_BACKEND=sl/native/skodar`,
/// `LARP_FRAME_GENERATOR`, `LARP_FRAME_GENERATION=1`, `LARP_FRAME_WARP=yes/2`, etc.).
pub fn resolve_pipeline_intent(
    doc: &LmbDoc,
    env_lookup: impl Fn(&str) -> Option<String>,
) -> PipelineIntent {
    use SettingId::*;
    let env = |name: &str| {
        env_lookup(name)
            .map(|value| value.trim().to_ascii_lowercase())
            .filter(|value| !value.is_empty())
    };
    let mut effective = doc.clone();
    migrate_in_place(&mut effective);
    let set = |doc: &mut LmbDoc, id, value: LmbValue| {
        let def = setting(id);
        doc.set(def.section, def.key, value);
    };
    let mut overridden = BTreeSet::new();
    let mut mfg_override: Option<crate::pipeline::MfgUnlocker> = None;

    for (id, name) in [
        (Upscaler, "LARP_UPSCALER"),
        (Hdr, "LARP_HDR"),
        (Vsync, "LARP_VSYNC"),
        (MfgUnlocker, "LARP_MFG_UNLOCKER"),
        (Sm86Fg, "LARP_SM86_FG"),
        (Sm86FgEngine, "LARP_SM86_FG_ENGINE"),
        (Sm86FgHud, "LARP_SM86_FG_HUD"),
        (FrameWarpWithFg, "LARP_FRAME_WARP_WITH_FG"),
        (DlssNr, "LARP_DLSS_NR"),
        (DlssNrBuild, "LARP_DLSS_NR_BUILD"),
        (RayReconstruction, "LARP_DLSS_RR"),
        (FrameRate, "LARP_FRAME_RATE"),
    ] {
        let Some(value) = env(name) else { continue };
        overridden.insert(name.to_owned());
        if id == MfgUnlocker {
            mfg_override = match parse_tolerant_bool(&value) {
                Some(true) => Some(crate::pipeline::MfgUnlocker::On),
                Some(false) => Some(crate::pipeline::MfgUnlocker::Off),
                None => crate::pipeline::MfgUnlocker::from_token(&value),
            };
            continue;
        }
        let token = match (id, parse_tolerant_bool(&value)) {
            (Upscaler, Some(false)) => "off",
            (Upscaler, _) if matches!(value.as_str(), "dlss-rr" | "dlss_rr") => "dlss",
            _ => value.as_str(),
        };
        set(&mut effective, id, token.into());
        if id == Upscaler {
            set(
                &mut effective,
                RayReconstruction,
                LmbValue::Bool(matches!(value.as_str(), "dlss-rr" | "dlss_rr")),
            );
        }
    }

    let generator = env("LARP_FRAME_GENERATOR");
    let backend = env("LARP_FG_BACKEND");
    let another_generator = generator
        .as_deref()
        .or(backend.as_deref())
        .is_some_and(env_names_another_generator);
    let xess = env("LARP_XESS_FG").filter(|value| !another_generator && !env_switched_off(value));
    if let Some(value) = backend {
        let token = match value.as_str() {
            // These values disable Streamline while MVFG still presents its own frames.
            "off" | "0" | "false" | "no" | "native" | "auto"
                if generator.as_deref() == Some("mvfg") =>
            {
                overridden.insert("LARP_FRAME_GENERATOR".to_owned());
                "mvfg"
            }
            "on" | "streamline" | "sl" | "skodar" => "dlss_streamline",
            "ngx" | "native" => "dlss_ngx",
            "0" | "false" | "no" => "off",
            value => value,
        };
        set(&mut effective, FgBackend, token.into());
        overridden.insert("LARP_FG_BACKEND".to_owned());
    } else if xess.is_some() {
        set(&mut effective, FgBackend, "xess".into());
        overridden.insert("LARP_XESS_FG".to_owned());
    } else if let Some(value) = generator {
        let token = match value.as_str() {
            "dlss" => "auto",
            "skodar" => "dlss_streamline",
            value => value,
        };
        set(&mut effective, FgBackend, token.into());
        overridden.insert("LARP_FRAME_GENERATOR".to_owned());
    }
    if let Some(value) = env("LARP_FRAME_GENERATION").or(xess) {
        set(
            &mut effective,
            FgMultiplier,
            env_multiplier_token(&value).as_str().into(),
        );
        overridden.insert("LARP_FRAME_GENERATION".to_owned());
    }

    let warp = env("LARP_FRAME_WARP");
    if warp.as_deref().is_some_and(env_warp_enabled) {
        set(&mut effective, LatencyMode, "frame_warp".into());
        overridden.insert("LARP_FRAME_WARP".to_owned());
    } else if let Some(reflex) = env("LARP_REFLEX") {
        let token = match reflex.as_str() {
            "on" | "1" | "true" | "yes" | "reflex" => "reflex",
            "boost" | "2" | "reflex_boost" => "reflex_boost",
            "0" | "false" | "off" | "no" => "off",
            "frame_warp" if warp.is_some() => "reflex",
            token => token,
        };
        set(&mut effective, LatencyMode, token.into());
        overridden.insert("LARP_REFLEX".to_owned());
        if warp.is_some() {
            overridden.insert("LARP_FRAME_WARP".to_owned());
        }
    } else if warp.is_some() {
        if effective
            .get("graphics", "latency_mode")
            .and_then(LmbValue::as_str)
            == Some("frame_warp")
        {
            set(
                &mut effective,
                LatencyMode,
                setting(LatencyMode).default.into(),
            );
        }
        overridden.insert("LARP_FRAME_WARP".to_owned());
    }

    let mut intent = PipelineIntent::from_lmb(&effective);
    if let Some(mfg) = mfg_override {
        intent.mfg_unlocker = mfg;
    }
    intent.overridden_keys = overridden;
    intent
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SystemCaps {
    pub gpu_vendor: GpuVendor,
    pub nvidia_arch: NvidiaArch,
    pub vram_mib: u32,
    pub hags_enabled: bool,
    pub has_streamline_dll: bool,
    pub has_dlssg_dll: bool,
    pub has_mfg_unlocker_dll: bool,
    pub has_sm86_fg_dll: bool,
    pub has_xess_fg_dll: bool,
    pub has_dlss5_fp8: bool,
    pub has_dlss5_fp16: bool,
    pub hdr_capable: bool,
    pub vrr_capable: bool,
    /// Set when the display refresh is known. A 60 fps cap can also limit MFG.
    pub refresh_hz: Option<u32>,
}

/// Pure filesystem DLL probe result for a runtime `bin/` directory.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct InstallDllProbe {
    pub has_streamline_interposer: bool,
    pub has_streamline_common: bool,
    pub has_streamline_dlssg: bool,
    pub has_streamline_reflex: bool,
    pub has_streamline_pcl: bool,
    pub has_dlssg_dll: bool,
    pub has_external_mfg_dll: bool,
    pub has_sm86_fg_dll: bool,
    pub has_xess_fg_dll: bool,
    pub has_dlss5_fp8: bool,
    pub has_dlss5_fp16_or_standard: bool,
    pub has_external_dlss5_override_dir: bool,
}

const STREAMLINE_REQUIRED_DLLS: [&str; 5] = [
    "sl.interposer.dll",
    "sl.common.dll",
    "sl.dlss_g.dll",
    "sl.reflex.dll",
    "sl.pcl.dll",
];

pub const SM86_FG_DLLS: [&str; 4] = [
    "version.dll",
    "dlssg_sm86/backend/sm86_backend.dll",
    "dlssg_sm86/runtime/nvngx_dlssg.dll",
    "dlssg_sm86/xefg/xefg_kernels.dll",
];

pub fn sm86_fg_complete(dir: &Path) -> bool {
    SM86_FG_DLLS.iter().all(|dll| dir.join(dll).is_file())
}

/// Probes runtime DLL layout under `bin_dir` using the single canonical layout
/// shared by engine and launcher:
/// - Streamline (`bin/streamline`, `bin/dlss`, `LARP_DLSS_PATH`, `bin`) requires all 5 DLLs
///   including `sl.pcl.dll`. Use [`probe_install_dlls_with_overrides`] to also honor
///   `LARP_STREAMLINE_DIR`.
/// - MFG checks `bin/mfg` and `bin` for either DLL, plus `bin/mods` and the
///   install root's `mods` for `MFGUnlocker.dll`.
pub fn probe_install_dlls(
    bin_dir: &Path,
    dlss_override_dir: Option<&Path>,
    nr_override_dir: Option<&Path>,
) -> InstallDllProbe {
    probe_install_dlls_with_overrides(bin_dir, None, dlss_override_dir, nr_override_dir, None)
}

/// Probes runtime DLL layout under `bin_dir` with explicit `LARP_STREAMLINE_DIR`,
/// `LARP_DLSS_PATH`, `LARP_DLSS_NR_{PATH,DIR}`, and `LARP_XESS_PATH` overrides.
pub fn probe_install_dlls_with_overrides(
    bin_dir: &Path,
    streamline_override_dir: Option<&Path>,
    dlss_override_dir: Option<&Path>,
    nr_override_dir: Option<&Path>,
    xess_override_dir: Option<&Path>,
) -> InstallDllProbe {
    let exists = |rel: &[&str]| {
        rel.iter()
            .fold(bin_dir.to_path_buf(), |path, part| path.join(part))
            .is_file()
    };
    let dlss_dir = dlss_override_dir.map(|path| {
        if path.is_file() {
            path.parent().unwrap_or(path)
        } else {
            path
        }
    });
    let sl_dir = if let Some(dir) = streamline_override_dir {
        Some(dir.to_path_buf())
    } else {
        let mut candidates = vec![bin_dir.join("streamline"), bin_dir.join("dlss")];
        if let Some(dir) = dlss_dir {
            candidates.push(dir.to_path_buf());
        }
        candidates.push(bin_dir.to_path_buf());
        candidates
            .into_iter()
            .find(|dir| dir.join("sl.interposer.dll").is_file())
    };
    let has_sl = |dll: &str| sl_dir.as_ref().is_some_and(|dir| dir.join(dll).is_file());
    let nr_override = nr_override_dir.is_some_and(|dir| {
        if dir.is_file() {
            true
        } else {
            dir.join("nvngx_dlssnr.dll").is_file()
        }
    });
    InstallDllProbe {
        has_streamline_interposer: has_sl(STREAMLINE_REQUIRED_DLLS[0]),
        has_streamline_common: has_sl(STREAMLINE_REQUIRED_DLLS[1]),
        has_streamline_dlssg: has_sl(STREAMLINE_REQUIRED_DLLS[2]),
        has_streamline_reflex: has_sl(STREAMLINE_REQUIRED_DLLS[3]),
        has_streamline_pcl: has_sl(STREAMLINE_REQUIRED_DLLS[4]),
        has_dlssg_dll: exists(&["streamline", "nvngx_dlssg.dll"])
            || exists(&["dlss", "nvngx_dlssg.dll"])
            || exists(&["nvngx_dlssg.dll"])
            || has_sl("nvngx_dlssg.dll")
            || dlss_dir.is_some_and(|dir| dir.join("nvngx_dlssg.dll").is_file()),
        has_external_mfg_dll: exists(&["mfg", "winmm.dll"])
            || exists(&["mfg", "MFGUnlocker.dll"])
            || exists(&["bin", "mfg", "winmm.dll"])
            || exists(&["bin", "mfg", "MFGUnlocker.dll"])
            || exists(&["mods", "MFGUnlocker.dll"])
            || bin_dir
                .parent()
                .is_some_and(|root| root.join("mods").join("MFGUnlocker.dll").is_file())
            || exists(&["winmm.dll"])
            || exists(&["MFGUnlocker.dll"]),
        has_sm86_fg_dll: sm86_fg_complete(&bin_dir.join("sm86"))
            || sm86_fg_complete(&bin_dir.join("bin").join("sm86")),
        has_xess_fg_dll: resolve_xess_dir(bin_dir, xess_override_dir, &XESS_FG_DLLS).is_some(),
        has_dlss5_fp8: exists(&["dlssnr", "fp8", "nvngx_dlssnr.dll"])
            || exists(&["bin", "dlssnr", "fp8", "nvngx_dlssnr.dll"]),
        has_dlss5_fp16_or_standard: exists(&["dlssnr", "fp16", "nvngx_dlssnr.dll"])
            || exists(&["dlssnr", "standard", "nvngx_dlssnr.dll"])
            || exists(&["bin", "dlssnr", "fp16", "nvngx_dlssnr.dll"])
            || exists(&["bin", "dlssnr", "standard", "nvngx_dlssnr.dll"]),
        has_external_dlss5_override_dir: nr_override,
    }
}

/// The two libraries required by XeSS frame generation.
pub const XESS_FG_DLLS: [&str; 2] = ["libxess_fg.dll", "libxell.dll"];

/// Finds a XeSS directory containing all the required libraries. An explicit
/// override takes precedence, even if its libraries are missing.
pub fn resolve_xess_dir(exe_dir: &Path, override_dir: Option<&Path>, required: &[&str]) -> Option<std::path::PathBuf> {
    let complete = |dir: &Path| required.iter().all(|dll| dir.join(dll).is_file());
    let override_dir = override_dir.map(|dir| dir.to_str().map_or(dir, |text| Path::new(text.trim())));
    if let Some(dir) = override_dir.filter(|dir| !dir.as_os_str().is_empty()) {
        return complete(dir).then(|| dir.to_path_buf());
    }
    let hosted = exe_dir.file_name().and_then(|name| name.to_str()).is_some_and(|name| name.eq_ignore_ascii_case("bin"));
    let hosted_root = exe_dir.parent().filter(|_| hosted);
    [
        Some(exe_dir.join("xess")),
        Some(exe_dir.join("bin").join("xess")),
        Some(exe_dir.to_path_buf()),
        hosted_root.map(|root| root.join("xess")),
    ]
    .into_iter()
    .flatten()
    .find(|dir| complete(dir))
}

/// Canonical raw hardware + OS + DLL probe shared by engine and launcher.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RawHardwareProbe {
    /// PCI vendor ID (`0x10DE` NVIDIA, `0x1002` AMD, `0x8086` Intel).
    /// `None` means DXGI/GPU probe failed and fails open to NVIDIA Blackwell.
    pub vendor_id: Option<u32>,
    /// Detected NVIDIA architecture when `vendor_id == Some(0x10DE)`.
    /// Preserves `NvidiaArch::Turing20` (never collapses RTX 20 into Ampere30).
    pub nvidia_arch: Option<NvidiaArch>,
    pub vram_mib: u32,
    pub hags_registry_value: Option<bool>,
    pub is_windows_11_or_newer: bool,
    pub dlls: InstallDllProbe,
    pub hdr_capable: Option<bool>,
    pub vrr_capable: Option<bool>,
    pub refresh_hz: Option<u32>,
}

/// Canonical normalization from [`RawHardwareProbe`] into [`SystemCaps`].
///
/// Resolves all 5 engine-vs-launcher capability divergences:
/// 1. Preserves `NvidiaArch::Turing20` on RTX 20 cards.
/// 2. Fails open to `(GpuVendor::Nvidia, NvidiaArch::Blackwell50)` when `vendor_id` is `None`.
/// 3. Zeroes `nvidia_arch` to `NvidiaArch::None` on non-NVIDIA vendors.
/// 4. Requires all 5 Streamline DLLs (including `sl.pcl.dll`) for `has_streamline_dll`.
/// 5. Uses the install probe plus built-in Ada40 MFG support.
pub fn normalize_caps(probe: &RawHardwareProbe) -> SystemCaps {
    let (gpu_vendor, nvidia_arch) = match probe.vendor_id {
        Some(0x10DE) => (
            GpuVendor::Nvidia,
            probe.nvidia_arch.unwrap_or(NvidiaArch::Older),
        ),
        Some(0x1002) => (GpuVendor::Amd, NvidiaArch::None),
        Some(0x8086) => (GpuVendor::Intel, NvidiaArch::None),
        Some(_) => (GpuVendor::Other, NvidiaArch::None),
        None => (GpuVendor::Nvidia, NvidiaArch::Blackwell50),
    };
    let d = probe.dlls;
    let has_streamline_dll = d.has_streamline_interposer
        && d.has_streamline_common
        && d.has_streamline_dlssg
        && d.has_streamline_reflex
        && d.has_streamline_pcl;
    SystemCaps {
        gpu_vendor,
        nvidia_arch,
        vram_mib: probe.vram_mib,
        hags_enabled: probe
            .hags_registry_value
            .unwrap_or(probe.is_windows_11_or_newer),
        has_streamline_dll,
        has_dlssg_dll: d.has_dlssg_dll,
        has_mfg_unlocker_dll: d.has_external_mfg_dll
            || (gpu_vendor == GpuVendor::Nvidia && nvidia_arch == NvidiaArch::Ada40),
        has_sm86_fg_dll: d.has_sm86_fg_dll,
        has_xess_fg_dll: d.has_xess_fg_dll,
        has_dlss5_fp8: d.has_dlss5_fp8 || d.has_external_dlss5_override_dir,
        has_dlss5_fp16: d.has_dlss5_fp16_or_standard || d.has_external_dlss5_override_dir,
        hdr_capable: probe.hdr_capable.unwrap_or(true),
        vrr_capable: probe.vrr_capable.unwrap_or(true),
        refresh_hz: probe.refresh_hz,
    }
}

/// Legacy hardware/runtime facts struct kept for transition callers; prefer [`RawHardwareProbe`]
/// + [`normalize_caps`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RawSystemFacts {
    pub gpu_vendor: GpuVendor,
    pub nvidia_arch: NvidiaArch,
    pub vram_mib: u32,
    pub hags_registry_value: Option<bool>,
    pub is_windows_11_or_newer: bool,
    pub has_streamline_interposer: bool,
    pub has_streamline_dlssg: bool,
    pub has_dlssg_dll: bool,
    pub has_external_mfg_dll: bool,
    pub has_sm86_fg_dll: bool,
    pub has_xess_fg_dll: bool,
    pub has_dlss5_fp8: bool,
    pub has_dlss5_fp16_or_standard: bool,
    /// An explicit override directory containing the NR DLL.
    pub has_external_dlss5_override_dir: bool,
    pub hdr_capable: Option<bool>,
    pub vrr_capable: Option<bool>,
    pub refresh_hz: Option<u32>,
}

pub fn caps_from_facts(facts: &RawSystemFacts) -> SystemCaps {
    SystemCaps {
        gpu_vendor: facts.gpu_vendor,
        nvidia_arch: facts.nvidia_arch,
        vram_mib: facts.vram_mib,
        hags_enabled: facts
            .hags_registry_value
            .unwrap_or(facts.is_windows_11_or_newer),
        has_streamline_dll: facts.has_streamline_interposer && facts.has_streamline_dlssg,
        has_dlssg_dll: facts.has_dlssg_dll,
        has_mfg_unlocker_dll: facts.has_external_mfg_dll || facts.nvidia_arch == NvidiaArch::Ada40,
        has_sm86_fg_dll: facts.has_sm86_fg_dll,
        has_xess_fg_dll: facts.has_xess_fg_dll,
        has_dlss5_fp8: facts.has_dlss5_fp8 || facts.has_external_dlss5_override_dir,
        has_dlss5_fp16: facts.has_dlss5_fp16_or_standard || facts.has_external_dlss5_override_dir,
        hdr_capable: facts.hdr_capable.unwrap_or(true),
        vrr_capable: facts.vrr_capable.unwrap_or(true),
        refresh_hz: facts.refresh_hz,
    }
}

impl SystemCaps {
    fn rtx(&self) -> bool {
        self.gpu_vendor == GpuVendor::Nvidia
            && matches!(
                self.nvidia_arch,
                NvidiaArch::Blackwell50
                    | NvidiaArch::Ada40
                    | NvidiaArch::Ampere30
                    | NvidiaArch::Turing20
            )
    }

    fn native_fg(&self) -> bool {
        self.rtx()
            && matches!(
                self.nvidia_arch,
                NvidiaArch::Blackwell50 | NvidiaArch::Ada40
            )
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FixPatch {
    SetUpscaler(Upscaler),
    SetRayReconstruction(bool),
    SetFgBackend(FgBackend),
    SetFgMultiplier(FgMultiplier),
    SetMfgUnlocker(MfgUnlocker),
    SetSm86Fg(bool),
    SetLatencyMode(LatencyMode),
    SetDlssNr(bool),
    SetHdr(bool),
}

pub fn apply_fix(intent: &mut PipelineIntent, fix: &FixPatch) {
    match *fix {
        FixPatch::SetUpscaler(value) => intent.upscaler = value,
        FixPatch::SetRayReconstruction(value) => intent.ray_reconstruction = value,
        FixPatch::SetFgBackend(value) => intent.fg_backend = value,
        FixPatch::SetFgMultiplier(value) => intent.fg_multiplier = value,
        FixPatch::SetMfgUnlocker(value) => intent.mfg_unlocker = value,
        FixPatch::SetSm86Fg(value) => intent.sm86_fg = value,
        FixPatch::SetLatencyMode(value) => intent.latency_mode = value,
        FixPatch::SetDlssNr(value) => intent.dlss_nr = value,
        FixPatch::SetHdr(value) => intent.hdr = value,
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum FeatureStatus {
    Active,
    Off,
    Adjusted {
        reason: String,
    },
    Blocked {
        reason: String,
        fix: Option<FixPatch>,
    },
    OverriddenByEnv {
        env_var: String,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FeatureTruth {
    pub requested: String,
    pub effective: String,
    pub status: FeatureStatus,
}

impl FeatureTruth {
    fn resolved(requested: &str, effective: &str, reason: Option<&str>) -> Self {
        let status = match reason {
            Some(reason) => FeatureStatus::Adjusted {
                reason: reason.into(),
            },
            None if effective == "off" => FeatureStatus::Off,
            None => FeatureStatus::Active,
        };
        Self {
            requested: requested.into(),
            effective: effective.into(),
            status,
        }
    }

    fn blocked(requested: &str, reason: &str, fix: Option<FixPatch>) -> Self {
        Self {
            requested: requested.into(),
            effective: "off".into(),
            status: FeatureStatus::Blocked {
                reason: reason.into(),
                fix,
            },
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EffectivePipeline {
    pub upscaler: FeatureTruth,
    pub ray_reconstruction: FeatureTruth,
    pub frame_gen: FeatureTruth,
    pub mfg_unlocker: FeatureTruth,
    pub sm86_fg: FeatureTruth,
    pub dlss5_nr: FeatureTruth,
    pub latency: FeatureTruth,
    pub frame_warp: FeatureTruth,
    pub hdr: FeatureTruth,
    pub fg_backend: FgBackend,
    pub fg_multiplier: FgMultiplier,
}

impl EffectivePipeline {
    pub fn format_boot_receipt(&self) -> String {
        let mut receipt = String::from("Settings pipeline\n");
        for (name, truth) in [
            ("Upscaler", &self.upscaler),
            ("Ray Reconstruction", &self.ray_reconstruction),
            ("Frame generation", &self.frame_gen),
            ("MFG Unlocker", &self.mfg_unlocker),
            ("DLSS 5 NR", &self.dlss5_nr),
            ("Latency", &self.latency),
            ("Frame Warp", &self.frame_warp),
            ("HDR", &self.hdr),
        ]
        .into_iter()
        .chain((self.sm86_fg.requested != "off").then_some(("SM86 frame generation", &self.sm86_fg)))
        {
            let _ = write!(
                receipt,
                "{name}: {} -> {}",
                truth.requested, truth.effective
            );
            match &truth.status {
                FeatureStatus::Blocked { reason, .. } => {
                    let _ = write!(receipt, " (blocked: {reason})");
                }
                FeatureStatus::Adjusted { reason } => {
                    let _ = write!(receipt, " ({reason})");
                }
                FeatureStatus::OverriddenByEnv { env_var } => {
                    let _ = write!(receipt, " (environment: {env_var})");
                }
                FeatureStatus::Active | FeatureStatus::Off => {}
            }
            receipt.push('\n');
        }
        receipt
    }
}

const UPSCALER: &[(&str, &str)] = &[("upscaler", "LARP_UPSCALER")];
const RR: &[(&str, &str)] = &[
    ("ray_reconstruction", "LARP_DLSS_RR"),
    ("upscaler", "LARP_UPSCALER"),
];
const FG_BACKEND: &[(&str, &str)] = &[
    ("fg_backend", "LARP_FG_BACKEND"),
    ("frame_generator", "LARP_FRAME_GENERATOR"),
    ("xess_fg", "LARP_XESS_FG"),
];
const FG_MULT: &[(&str, &str)] = &[
    ("fg_multiplier", "LARP_FRAME_GENERATION"),
    ("frame_generation", "LARP_FRAME_GENERATION"),
];
const MFG: &[(&str, &str)] = &[("mfg_unlocker", "LARP_MFG_UNLOCKER")];
const SM86: &[(&str, &str)] = &[("sm86_fg", "LARP_SM86_FG")];
const LATENCY: &[(&str, &str)] = &[
    ("latency_mode", "LARP_REFLEX"),
    ("frame_warp", "LARP_FRAME_WARP"),
];
const WARP_WITH_FG: &[(&str, &str)] = &[("frame_warp_with_fg", "LARP_FRAME_WARP_WITH_FG")];
const NR_SWITCH: &[(&str, &str)] = &[("dlss_nr", "LARP_DLSS_NR")];
const NR_BUILD: &[(&str, &str)] = &[("dlss_nr_build", "LARP_DLSS_NR_BUILD")];
const HDR: &[(&str, &str)] = &[("hdr", "LARP_HDR")];

impl PipelineIntent {
    fn overridden(&self, names: &[(&str, &'static str)]) -> Option<&'static str> {
        names.iter().find_map(|(key, env)| {
            (self.overridden_keys.contains(*key) || self.overridden_keys.contains(*env))
                .then_some(*env)
        })
    }

    fn fix(&self, keys: &[(&str, &'static str)], patch: FixPatch) -> Option<FixPatch> {
        self.overridden(keys).is_none().then_some(patch)
    }

    fn mark_override(&self, truth: &mut FeatureTruth, keys: &[(&str, &'static str)]) {
        if matches!(truth.status, FeatureStatus::Active | FeatureStatus::Off)
            && let Some(var) = self.overridden(keys)
        {
            truth.status = FeatureStatus::OverriddenByEnv {
                env_var: var.to_owned(),
            };
        }
    }
}

fn token(value: bool) -> &'static str {
    if value { "on" } else { "off" }
}

fn fg_requirements(backend: FgBackend, caps: &SystemCaps) -> Option<&'static str> {
    match backend {
        FgBackend::DlssStreamline | FgBackend::DlssNgx if !caps.rtx() => Some(
            "Select a frame generator supported by your GPU. This backend requires an NVIDIA RTX GPU",
        ),
        FgBackend::DlssStreamline | FgBackend::DlssNgx if !caps.hags_enabled => {
            Some("Enable hardware-accelerated GPU scheduling (HAGS) or turn off frame generation")
        }
        FgBackend::DlssStreamline if !caps.has_streamline_dll => {
            Some("Install the Streamline DLLs in bin/streamline or turn off frame generation")
        }
        FgBackend::DlssStreamline | FgBackend::DlssNgx if !caps.has_dlssg_dll => {
            Some("Install the DLSS-G DLL (nvngx_dlssg.dll) or turn off frame generation")
        }
        FgBackend::DlssNgx if !caps.native_fg() => {
            Some("Select a different backend. Native NGX frame generation requires RTX 40 or 50")
        }
        FgBackend::Xess if !caps.has_xess_fg_dll => {
            Some("Install libxess_fg.dll and libxell.dll in bin/xess or turn off frame generation")
        }
        _ => None,
    }
}

fn legacy_mfg_available(intent: &PipelineIntent, caps: &SystemCaps) -> bool {
    caps.has_mfg_unlocker_dll
        && intent.mfg_unlocker != MfgUnlocker::Off
        && intent.latency_mode != LatencyMode::FrameWarp
}

fn sm86_blocker(intent: &PipelineIntent, caps: &SystemCaps) -> Option<&'static str> {
    if !caps.rtx() {
        return Some("SM86 frame generation requires an NVIDIA RTX GPU");
    }
    if !caps.has_sm86_fg_dll {
        return Some("Install SM86 frame generation in bin/sm86 or turn it off");
    }
    if !caps.has_streamline_dll {
        return Some("Both SM86 engines need the Streamline DLLs in bin/streamline");
    }
    if intent.latency_mode == LatencyMode::FrameWarp && !intent.frame_warp_with_fg {
        return Some("Turn off Frame Warp or allow Frame Warp with FG to use SM86 frame generation");
    }
    fg_requirements(FgBackend::DlssStreamline, caps)
}

fn sm86_ready(intent: &PipelineIntent, caps: &SystemCaps) -> bool {
    intent.sm86_fg && sm86_blocker(intent, caps).is_none()
}

fn auto_backend(intent: &PipelineIntent, caps: &SystemCaps) -> FgBackend {
    if intent.upscaler == Upscaler::Xess && caps.has_xess_fg_dll {
        return FgBackend::Xess;
    }
    if intent.upscaler == Upscaler::Dlss {
        if fg_requirements(FgBackend::DlssStreamline, caps).is_none()
            && (caps.native_fg()
                || sm86_ready(intent, caps)
                || (intent.mfg_unlocker == MfgUnlocker::On && legacy_mfg_available(intent, caps)))
        {
            return FgBackend::DlssStreamline;
        }
        if fg_requirements(FgBackend::DlssNgx, caps).is_none() {
            return FgBackend::DlssNgx;
        }
    }
    FgBackend::Fsr
}

struct FrameGeneration {
    backend: FgBackend,
    multiplier: FgMultiplier,
    truth: FeatureTruth,
    unlocker: bool,
    sm86: bool,
}

fn frame_generation(intent: &PipelineIntent, caps: &SystemCaps) -> FrameGeneration {
    let requested = intent.fg_multiplier;
    let backend = if intent.fg_backend == FgBackend::Auto {
        auto_backend(intent, caps)
    } else {
        intent.fg_backend
    };
    let make_off = |truth| FrameGeneration {
        backend: FgBackend::Off,
        multiplier: FgMultiplier::Off,
        truth,
        unlocker: false,
        sm86: false,
    };
    if requested == FgMultiplier::Off {
        return make_off(FeatureTruth::resolved("off", "off", None));
    }
    let requested_text = format!("{} {}", intent.fg_backend.as_str(), requested.as_str());
    let disable = || intent.fix(FG_MULT, FixPatch::SetFgMultiplier(FgMultiplier::Off));
    let upscaling = match intent.upscaler {
        Upscaler::Off => false,
        Upscaler::Dlss => caps.rtx(),
        _ => true,
    };
    if !upscaling {
        return make_off(FeatureTruth::blocked(
            &requested_text,
            "Frame generation requires an active upscaler (use DLSS + DLAA, FSR, or XeSS for native resolution)",
            disable(),
        ));
    }
    if backend == FgBackend::Off {
        return make_off(FeatureTruth::blocked(
            &requested_text,
            "Frame generation backend is off. Select a backend or turn off the multiplier",
            intent.fix(FG_MULT, FixPatch::SetFgMultiplier(FgMultiplier::Off)),
        ));
    }
    if let Some(reason) = fg_requirements(backend, caps) {
        return make_off(FeatureTruth::blocked(&requested_text, reason, disable()));
    }

    let sm86 = backend == FgBackend::DlssStreamline && sm86_ready(intent, caps);
    let unlocker_floor = match (backend, caps.nvidia_arch) {
        _ if sm86 => u8::MAX,
        (FgBackend::DlssStreamline, NvidiaArch::Ampere30 | NvidiaArch::Turing20) => 2,
        (FgBackend::DlssStreamline, NvidiaArch::Ada40) => 3,
        _ => u8::MAX,
    };
    let has_legacy_mfg = legacy_mfg_available(intent, caps);
    if unlocker_floor == 2 && !has_legacy_mfg {
        return make_off(FeatureTruth::blocked(
            &requested_text,
            "Streamline on RTX 20/30 requires the external MFG Unlocker in bin/mfg, enabled with Frame Warp off",
            disable(),
        ));
    }
    let limit_for_pacing = intent.vsync
        && caps
            .refresh_hz
            .or_else(|| (intent.frame_rate != 0).then_some(intent.frame_rate))
            .is_some_and(|hz| hz <= 60);
    let mfg_needs_unlocker = requested.factor() >= unlocker_floor;
    if mfg_needs_unlocker
        && !has_legacy_mfg
        && intent.mfg_unlocker == MfgUnlocker::On
        && !limit_for_pacing
    {
        let fix = intent
            .fix(FG_MULT, FixPatch::SetFgMultiplier(FgMultiplier::X2))
            .or_else(disable);
        return make_off(FeatureTruth::blocked(
            &requested_text,
            "Forced MFG needs a compatible unlocker DLL in bin/mfg and Frame Warp off. Use 2x",
            fix,
        ));
    }

    let (multiplier, reason) = if requested.factor() < 3 {
        (requested, None)
    } else if limit_for_pacing {
        (
            FgMultiplier::X2,
            Some("VSync at 60 Hz or below limits frame generation to 2x"),
        )
    } else {
        match backend {
            FgBackend::DlssStreamline if mfg_needs_unlocker && !has_legacy_mfg => (
                FgMultiplier::X2,
                Some(
                    "3x and higher need the MFG Unlocker enabled and Frame Warp off on RTX 40",
                ),
            ),
            FgBackend::DlssStreamline
                if sm86 && intent.sm86_fg_engine == Sm86FgEngine::Xess && requested.factor() > 4 =>
            {
                (FgMultiplier::X4, Some("The SM86 XeSS engine supports up to 4x"))
            }
            FgBackend::DlssNgx | FgBackend::Fsr => {
                (FgMultiplier::X2, Some("This backend supports up to 2x"))
            }
            // libxess reports the supported multiplier at runtime, including on non-Intel GPUs.
            FgBackend::Xess if requested.factor() > 4 => (
                FgMultiplier::X4,
                Some("XeSS supports up to 4x"),
            ),
            FgBackend::Xess if caps.gpu_vendor != GpuVendor::Intel => (
                requested,
                Some("XeSS will check 3x and 4x support at runtime on this GPU"),
            ),
            _ => (requested, None),
        }
    };
    let unlocker = has_legacy_mfg && multiplier.factor() >= unlocker_floor;
    let effective = format!("{} {}", backend.as_str(), multiplier.as_str());
    FrameGeneration {
        backend,
        multiplier,
        truth: FeatureTruth::resolved(&requested_text, &effective, reason),
        unlocker,
        sm86,
    }
}

fn resolve_nr(intent: &PipelineIntent, caps: &SystemCaps, dlss: bool) -> FeatureTruth {
    if !intent.dlss_nr {
        return FeatureTruth::resolved("off", "off", None);
    }
    let requested = intent.dlss_nr_build.as_str();
    let off = || intent.fix(NR_SWITCH, FixPatch::SetDlssNr(false));
    if !caps.rtx() {
        return FeatureTruth::blocked(
            requested,
            "Use an NVIDIA RTX GPU or disable DLSS 5 NR",
            off(),
        );
    }
    let blackwell = caps.nvidia_arch == NvidiaArch::Blackwell50;
    let (build, reason) = match intent.dlss_nr_build {
        DlssNrBuild::Auto if blackwell && caps.has_dlss5_fp8 => ("fp8", None),
        DlssNrBuild::Auto if caps.has_dlss5_fp16 && blackwell => {
            ("fp16", Some("Using FP16 because bin/dlssnr/fp8 is missing"))
        }
        DlssNrBuild::Auto if caps.has_dlss5_fp16 => ("fp16", None),
        DlssNrBuild::Fp8 if blackwell && caps.has_dlss5_fp8 => ("fp8", None),
        DlssNrBuild::Fp8 if !blackwell && caps.has_dlss5_fp16 => {
            ("fp16", Some("RTX 20/30/40 requires FP16"))
        }
        DlssNrBuild::Fp16 if caps.has_dlss5_fp16 => ("fp16", None),
        DlssNrBuild::Auto if blackwell => {
            return FeatureTruth::blocked(
                requested,
                "Install the model in bin/dlssnr/fp8 or bin/dlssnr/fp16",
                off(),
            );
        }
        DlssNrBuild::Fp8 if blackwell => {
            return FeatureTruth::blocked(
                requested,
                "Install the FP8 model in bin/dlssnr/fp8 or select an installed build",
                off(),
            );
        }
        _ => {
            return FeatureTruth::blocked(
                requested,
                "Install the FP16 model in bin/dlssnr/fp16",
                off(),
            );
        }
    };
    if !dlss {
        let fix = intent
            .fix(UPSCALER, FixPatch::SetUpscaler(Upscaler::Dlss))
            .or_else(off);
        return FeatureTruth::blocked(requested, "Select DLSS upscaling to enable DLSS 5 NR", fix);
    }
    FeatureTruth::resolved(requested, build, reason)
}

/// Resolve settings against an already collected capability snapshot.
pub fn resolve_pipeline(intent: &PipelineIntent, caps: &SystemCaps) -> EffectivePipeline {
    let upscale_token = intent.upscaler.as_str();
    let mut upscaler = if intent.upscaler == Upscaler::Dlss && !caps.rtx() {
        FeatureTruth::blocked(
            upscale_token,
            "Select FSR or XeSS. DLSS requires an NVIDIA RTX GPU",
            intent.fix(UPSCALER, FixPatch::SetUpscaler(Upscaler::Fsr)),
        )
    } else {
        FeatureTruth::resolved(upscale_token, upscale_token, None)
    };
    let dlss = upscaler.effective == "dlss";
    let mut ray_reconstruction = if intent.ray_reconstruction && !dlss {
        let fix = if caps.rtx() {
            intent.fix(UPSCALER, FixPatch::SetUpscaler(Upscaler::Dlss))
        } else {
            None
        }
        .or_else(|| intent.fix(&RR[..1], FixPatch::SetRayReconstruction(false)));
        FeatureTruth::blocked(
            "on",
            "Select DLSS upscaling or turn off Ray Reconstruction",
            fix,
        )
    } else {
        FeatureTruth::resolved(
            token(intent.ray_reconstruction),
            token(intent.ray_reconstruction),
            None,
        )
    };

    let FrameGeneration {
        backend,
        multiplier,
        truth: mut frame_gen,
        unlocker,
        sm86,
    } = frame_generation(intent, caps);
    let wants_warp = intent.latency_mode == LatencyMode::FrameWarp;
    let mut mfg_unlocker = if unlocker {
        FeatureTruth::resolved(intent.mfg_unlocker.as_str(), "on", None)
    } else if sm86 && intent.mfg_unlocker == MfgUnlocker::On {
        FeatureTruth::blocked(
            "on",
            "SM86 frame generation and the MFG Unlocker cannot run together. Turn one of them off",
            intent.fix(MFG, FixPatch::SetMfgUnlocker(MfgUnlocker::Off)),
        )
    } else if intent.mfg_unlocker == MfgUnlocker::On {
        FeatureTruth::blocked(
            "on",
            "Use Streamline at 2x or higher on RTX 20/30 or 3x or higher on RTX 40, with the unlocker available and Frame Warp off",
            intent.fix(MFG, FixPatch::SetMfgUnlocker(MfgUnlocker::Off)),
        )
    } else {
        FeatureTruth::resolved("off", "off", None)
    };
    let mut sm86_fg = if sm86 || !intent.sm86_fg {
        FeatureTruth::resolved(token(intent.sm86_fg), token(sm86), None)
    } else {
        FeatureTruth::blocked(
            "on",
            sm86_blocker(intent, caps)
                .unwrap_or("Use the Streamline frame generation backend at 2x or higher with SM86"),
            intent.fix(SM86, FixPatch::SetSm86Fg(false)),
        )
    };
    let mut frame_warp = if wants_warp && !caps.rtx() {
        FeatureTruth::blocked(
            "on",
            "Frame Warp requires an NVIDIA RTX GPU. Set latency mode to Off on this GPU",
            intent.fix(LATENCY, FixPatch::SetLatencyMode(LatencyMode::Off)),
        )
    } else if wants_warp && backend != FgBackend::Off && !intent.frame_warp_with_fg {
        FeatureTruth::blocked(
            "on",
            "Set the frame generation multiplier to Off or allow Frame Warp with FG",
            intent.fix(FG_MULT, FixPatch::SetFgMultiplier(FgMultiplier::Off)),
        )
    } else {
        FeatureTruth::resolved(token(wants_warp), token(wants_warp), None)
    };

    let latency_token = intent.latency_mode.as_str();
    let reflex_required = matches!(backend, FgBackend::DlssStreamline | FgBackend::DlssNgx);
    let mut latency = if reflex_required
        && !matches!(
            intent.latency_mode,
            LatencyMode::Reflex | LatencyMode::ReflexBoost
        ) {
        FeatureTruth::resolved(
            latency_token,
            "reflex",
            Some("DLSS frame generation requires Reflex"),
        )
    } else if wants_warp && frame_warp.effective == "off" {
        FeatureTruth {
            requested: latency_token.into(),
            ..frame_warp.clone()
        }
    } else if caps.gpu_vendor != GpuVendor::Nvidia && intent.latency_mode != LatencyMode::Off {
        FeatureTruth::blocked(
            latency_token,
            "Reflex requires an NVIDIA GPU. Set latency mode to Off",
            intent.fix(LATENCY, FixPatch::SetLatencyMode(LatencyMode::Off)),
        )
    } else {
        FeatureTruth::resolved(latency_token, latency_token, None)
    };

    let mut dlss5_nr = resolve_nr(intent, caps, dlss);
    let mut hdr = if intent.hdr && !caps.hdr_capable {
        FeatureTruth::blocked(
            "on",
            "Select an HDR-capable display or turn off HDR",
            intent.fix(HDR, FixPatch::SetHdr(false)),
        )
    } else {
        FeatureTruth::resolved(token(intent.hdr), token(intent.hdr), None)
    };

    for (truth, keys) in [
        (&mut upscaler, UPSCALER),
        (&mut ray_reconstruction, &RR[..1]),
    ] {
        intent.mark_override(truth, keys);
    }
    intent.mark_override(&mut frame_gen, FG_BACKEND);
    intent.mark_override(&mut frame_gen, FG_MULT);
    intent.mark_override(&mut mfg_unlocker, MFG);
    intent.mark_override(&mut sm86_fg, SM86);
    intent.mark_override(&mut latency, LATENCY);
    intent.mark_override(&mut frame_warp, LATENCY);
    intent.mark_override(&mut frame_warp, WARP_WITH_FG);
    intent.mark_override(&mut dlss5_nr, NR_SWITCH);
    intent.mark_override(&mut dlss5_nr, NR_BUILD);
    intent.mark_override(&mut hdr, HDR);

    EffectivePipeline {
        upscaler,
        ray_reconstruction,
        frame_gen,
        mfg_unlocker,
        sm86_fg,
        dlss5_nr,
        latency,
        frame_warp,
        hdr,
        fg_backend: backend,
        fg_multiplier: multiplier,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn absent_hags_uses_the_windows_default() {
        let mut facts = RawSystemFacts::default();
        assert!(!caps_from_facts(&facts).hags_enabled);
        facts.is_windows_11_or_newer = true;
        assert!(caps_from_facts(&facts).hags_enabled);
        facts.hags_registry_value = Some(false);
        assert!(!caps_from_facts(&facts).hags_enabled);
        facts.is_windows_11_or_newer = false;
        facts.hags_registry_value = Some(true);
        assert!(caps_from_facts(&facts).hags_enabled);
    }

    #[test]
    fn mfg_probe_sees_mod_and_exe_proxy_independently() {
        let root = std::env::temp_dir().join(format!("larp-mfg-probe-{}", std::process::id()));
        let bin = root.join("bin");
        std::fs::create_dir_all(bin.join("mods")).unwrap();
        std::fs::create_dir(root.join("mods")).unwrap();
        std::fs::create_dir(root.join("mfg")).unwrap();
        std::fs::write(root.join("mfg/winmm.dll"), []).unwrap();
        for path in ["mods/MFGUnlocker.dll", "bin/mods/MFGUnlocker.dll", "bin/winmm.dll"] {
            assert!(!probe_install_dlls(&bin, None, None).has_external_mfg_dll);
            std::fs::write(root.join(path), []).unwrap();
            assert!(probe_install_dlls(&bin, None, None).has_external_mfg_dll);
            std::fs::remove_file(root.join(path)).unwrap();
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn dlss5_models_are_found_from_the_install_root_and_from_bin() {
        for (folder, fp8) in [("fp16", false), ("standard", false), ("fp8", true)] {
            let root = std::env::temp_dir().join(format!("larp-nr-probe-{}-{folder}", std::process::id()));
            let bin = root.join("bin");
            let model = bin.join("dlssnr").join(folder);
            std::fs::create_dir_all(&model).unwrap();
            let probe = |dir: &std::path::Path| {
                let found = probe_install_dlls(dir, None, None);
                (found.has_dlss5_fp8, found.has_dlss5_fp16_or_standard)
            };
            let before = [probe(&root), probe(&bin)];
            std::fs::write(model.join("nvngx_dlssnr.dll"), []).unwrap();
            let after = [probe(&root), probe(&bin)];
            std::fs::remove_dir_all(&root).unwrap();
            assert_eq!(before, [(false, false); 2]);
            assert_eq!(after, [(fp8, !fp8); 2]);
        }
    }

    #[test]
    fn xess_probe_and_loader_agree_for_rooted_hosted_and_override_layouts() {
        let root = std::env::temp_dir().join(format!("larp-xess-probe-{}", std::process::id()));
        let bin = root.join("bin");
        let packaged = bin.join("xess");
        let custom = root.join("Custom XeSS");
        for dir in [&packaged, &custom] {
            std::fs::create_dir_all(dir).unwrap();
            std::fs::write(dir.join("libxess.dll"), []).unwrap();
            std::fs::write(dir.join(XESS_FG_DLLS[0]), []).unwrap();
        }
        for (exe_dir, override_dir, dir) in [
            (root.as_path(), None, packaged.as_path()),
            (bin.as_path(), None, packaged.as_path()),
            (root.as_path(), Some(custom.as_path()), custom.as_path()),
        ] {
            let probe = || probe_install_dlls_with_overrides(exe_dir, None, None, None, override_dir);
            assert!(!probe().has_xess_fg_dll);
            assert_eq!(resolve_xess_dir(exe_dir, override_dir, &["libxess.dll"]).as_deref(), Some(dir));
            std::fs::write(dir.join(XESS_FG_DLLS[1]), []).unwrap();
            assert!(probe().has_xess_fg_dll);
            assert_eq!(resolve_xess_dir(exe_dir, override_dir, &XESS_FG_DLLS).as_deref(), Some(dir));
            std::fs::remove_file(dir.join(XESS_FG_DLLS[1])).unwrap();
        }
        std::fs::write(packaged.join(XESS_FG_DLLS[1]), []).unwrap();
        assert!(!probe_install_dlls_with_overrides(&root, None, None, None, Some(&custom)).has_xess_fg_dll);
        assert_eq!(resolve_xess_dir(&root, Some(Path::new(" \t ")), &XESS_FG_DLLS).as_deref(), Some(packaged.as_path()));
        let padded = format!("  {}  ", custom.display());
        assert_eq!(resolve_xess_dir(&root, Some(Path::new(&padded)), &["libxess.dll"]).as_deref(), Some(custom.as_path()));

        let root_xess = root.join("xess");
        std::fs::rename(&packaged, &root_xess).unwrap();
        assert_eq!(resolve_xess_dir(&bin, None, &XESS_FG_DLLS).as_deref(), Some(root_xess.as_path()));
        let nested_install = root.join("standalone");
        std::fs::create_dir(&nested_install).unwrap();
        assert_eq!(resolve_xess_dir(&nested_install, None, &XESS_FG_DLLS), None);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn xess_leaves_3x_and_4x_to_the_runtime_on_all_vendors() {
        for gpu_vendor in [GpuVendor::Nvidia, GpuVendor::Amd, GpuVendor::Intel] {
            let caps = SystemCaps { gpu_vendor, has_xess_fg_dll: true, ..SystemCaps::default() };
            for factor in [FgMultiplier::X3, FgMultiplier::X4] {
                let mut intent = PipelineIntent::from_lmb(&LmbDoc::new());
                intent.upscaler = Upscaler::Xess;
                intent.fg_backend = FgBackend::Xess;
                intent.fg_multiplier = factor;
                let resolved = resolve_pipeline(&intent, &caps);
                assert_eq!(resolved.fg_multiplier, factor);
                assert_eq!(
                    matches!(resolved.frame_gen.status, FeatureStatus::Adjusted { .. }),
                    gpu_vendor != GpuVendor::Intel
                );
            }
        }
    }

    #[test]
    fn ada_has_builtin_mfg() {
        let mut facts = RawSystemFacts {
            gpu_vendor: GpuVendor::Nvidia,
            nvidia_arch: NvidiaArch::Ada40,
            ..RawSystemFacts::default()
        };
        assert!(caps_from_facts(&facts).has_mfg_unlocker_dll);
        facts.nvidia_arch = NvidiaArch::Ampere30;
        assert!(!caps_from_facts(&facts).has_mfg_unlocker_dll);
        facts.has_external_mfg_dll = true;
        assert!(caps_from_facts(&facts).has_mfg_unlocker_dll);
    }

    #[test]
    fn rtx_20_and_30_need_the_external_unlocker_even_at_2x() {
        let config = LmbDoc::parse("[graphics]\nfg_backend = 'auto'\nfg_multiplier = '2x'\n");
        let mut intent = PipelineIntent::from_lmb(&config);
        let mut facts = RawSystemFacts {
            gpu_vendor: GpuVendor::Nvidia,
            has_streamline_interposer: true,
            has_streamline_dlssg: true,
            has_dlssg_dll: true,
            has_external_mfg_dll: true,
            hags_registry_value: Some(true),
            ..RawSystemFacts::default()
        };
        for arch in [NvidiaArch::Ampere30, NvidiaArch::Turing20] {
            facts.nvidia_arch = arch;
            let caps = caps_from_facts(&facts);
            for rr in [false, true] {
                intent.ray_reconstruction = rr;
                intent.fg_backend = FgBackend::Auto;
                intent.mfg_unlocker = MfgUnlocker::Auto;
                let automatic = resolve_pipeline(&intent, &caps);
                assert_eq!(automatic.fg_backend, FgBackend::Fsr);
                assert_eq!(automatic.fg_multiplier, FgMultiplier::X2);
                assert_eq!(automatic.mfg_unlocker.effective, "off");

                intent.mfg_unlocker = MfgUnlocker::On;
                let opted_in = resolve_pipeline(&intent, &caps);
                assert_eq!(opted_in.fg_backend, FgBackend::DlssStreamline);
                assert_eq!(opted_in.mfg_unlocker.effective, "on");

                intent.mfg_unlocker = MfgUnlocker::Auto;
                intent.fg_backend = FgBackend::DlssStreamline;
                let explicit_backend = resolve_pipeline(&intent, &caps);
                assert_eq!(explicit_backend.fg_backend, FgBackend::DlssStreamline);
                assert_eq!(explicit_backend.mfg_unlocker.effective, "on");
            }
        }

        intent.fg_backend = FgBackend::Auto;
        facts.has_external_mfg_dll = false;
        facts.nvidia_arch = NvidiaArch::Ampere30;
        let caps = caps_from_facts(&facts);
        assert_eq!(resolve_pipeline(&intent, &caps).fg_backend, FgBackend::Fsr);
        intent.fg_backend = FgBackend::DlssStreamline;
        let effective = resolve_pipeline(&intent, &caps);
        assert_eq!(effective.fg_backend, FgBackend::Off);
        assert!(matches!(
            effective.frame_gen.status,
            FeatureStatus::Blocked { ref reason, .. } if reason.contains("external MFG Unlocker")
        ));
    }

    #[test]
    fn dlss5_standard_folder_counts_as_fp16() {
        let mut facts = RawSystemFacts {
            has_dlss5_fp16_or_standard: true,
            ..RawSystemFacts::default()
        };
        let caps = caps_from_facts(&facts);
        assert!(caps.has_dlss5_fp16);
        assert!(!caps.has_dlss5_fp8);
        facts.has_dlss5_fp16_or_standard = false;
        facts.has_external_dlss5_override_dir = true;
        let caps = caps_from_facts(&facts);
        assert!(caps.has_dlss5_fp16);
        assert!(caps.has_dlss5_fp8);
    }

    #[test]
    fn streamline_requires_its_interposer_and_dlssg_plugin() {
        let mut facts = RawSystemFacts {
            has_streamline_interposer: true,
            has_dlssg_dll: true,
            ..RawSystemFacts::default()
        };
        assert!(!caps_from_facts(&facts).has_streamline_dll);
        assert!(caps_from_facts(&facts).has_dlssg_dll);
        facts.has_streamline_dlssg = true;
        assert!(caps_from_facts(&facts).has_streamline_dll);
        facts.has_streamline_interposer = false;
        assert!(!caps_from_facts(&facts).has_streamline_dll);
    }

    #[test]
    fn unknown_display_caps_fail_open() {
        let facts = RawSystemFacts::default();
        let caps = caps_from_facts(&facts);
        assert!(caps.hdr_capable);
        assert!(caps.vrr_capable);
        let caps = caps_from_facts(&RawSystemFacts {
            hdr_capable: Some(false),
            vrr_capable: Some(false),
            ..facts
        });
        assert!(!caps.hdr_capable);
        assert!(!caps.vrr_capable);
    }
}
