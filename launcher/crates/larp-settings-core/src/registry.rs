//! Canonical setting locations and the exact layout of the title's settings block.

pub const BLOCK_SIZE: usize = 0x6F8;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Tab {
    Graphics,
    DisplayHdr,
    Controls,
    OverlayHud,
    Experimental,
    PreLaunch,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Tier {
    Standard,
    Experimental,
    RawBlock,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum When {
    Live,
    FrameReset,
    Restart,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Surface {
    Both,
    LauncherOnly,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SurfaceFilter {
    All,
    Launcher,
    F10,
}

/// Whether built-in graphics presets own and reset this setting (`Quality`) or
/// leave the user's personal hardware/UI/control choice intact (`UserPersonal`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PresetScope {
    Quality,
    UserPersonal,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Choice {
    pub text: &'static str,
    pub value: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    Bool,
    Enum(&'static [Choice]),
    IntRange {
        min: i64,
        max: i64,
        step: i64,
        unit: &'static str,
    },
    FloatStep {
        values: &'static [f64],
    },
    Text,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BlockKind {
    Bool,
    U32,
    I32,
    F32,
    /// Consecutive width and height, each a u32.
    Resolution,
}

impl BlockKind {
    pub const fn size(self) -> usize {
        match self {
            Self::Bool => 1,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::Resolution => 8,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Backend {
    GameBlock { offset: usize, kind: BlockKind },
    Engine(&'static str),
    LauncherOnly,
}

#[derive(Clone, Copy, Debug)]
pub struct SettingDef {
    pub id: SettingId,
    pub section: &'static str,
    pub key: &'static str,
    pub label: &'static str,
    pub tab: Tab,
    pub tier: Tier,
    pub when: When,
    pub surface: Surface,
    pub preset_scope: PresetScope,
    pub kind: Kind,
    /// "default" in a block choice means inherit the title's current preset.
    pub default: &'static str,
    pub backend: Backend,
}

#[derive(Clone, Copy, Debug)]
pub struct RawBlockDef {
    pub key: &'static str,
    pub label: &'static str,
    pub offset: usize,
    pub kind: BlockKind,
    pub choices: &'static [Choice],
    pub when: When,
}

const fn c(text: &'static str, value: f64) -> Choice {
    Choice { text, value }
}
const SWITCH: &[Choice] = &[c("off", 0.0), c("on", 1.0)];
const QUALITY: &[Choice] = &[
    c("low", 0.0),
    c("medium", 1.0),
    c("high", 2.0),
    c("ultra", 3.0),
];
const QUALITY_BVH: &[Choice] = &[
    c("low", 0.0),
    c("medium", 1.0),
    c("high", 2.0),
    c("ultra", 3.0),
    c("ultra+", 4.0),
];
const INHERITED_QUALITY: Kind = Kind::Enum(&[
    c("default", -1.0),
    c("low", 0.0),
    c("medium", 1.0),
    c("high", 2.0),
    c("ultra", 3.0),
]);
const LOD_SCALE: Kind = Kind::Enum(&[
    c("default", -1.0),
    c("0.25", 0.25),
    c("0.5", 0.5),
    c("0.75", 0.75),
    c("1", 1.0),
    c("1.5", 1.5),
    c("2", 2.0),
    c("4", 4.0),
]);

// Text choices use their token. Numeric codes are populated where writing a
// title field depends on the code rather than the token itself.
macro_rules! choices {
    ($($token:literal),+ $(,)?) => { Kind::Enum(&[$(c($token, 0.0)),+]) };
}
const fn int(min: i64, max: i64, step: i64, unit: &'static str) -> Kind {
    Kind::IntRange {
        min,
        max,
        step,
        unit,
    }
}
const fn floats(values: &'static [f64]) -> Kind {
    Kind::FloatStep { values }
}
const fn output_size(text: &'static str, width: u32, height: u32) -> Choice {
    c(text, (width as u64 * 65536 + height as u64) as f64)
}

const fn block(offset: usize, kind: BlockKind) -> Backend {
    Backend::GameBlock { offset, kind }
}

use Backend::Engine;
use BlockKind::{F32, I32, U32};

macro_rules! registry {
    ($($tab:ident / $tier:ident / $surface:ident {
        $($id:ident, $section:literal, $key:literal, $label:literal, $when:ident, $scope:ident, $kind:expr, $default:literal, $backend:expr;)*
    })*) => {
        #[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
        pub enum SettingId { $($($id,)*)* }

        pub static REGISTRY: &[SettingDef] = &[$($(SettingDef {
            id: SettingId::$id,
            section: $section,
            key: $key,
            label: $label,
            tab: Tab::$tab,
            tier: Tier::$tier,
            when: When::$when,
            surface: Surface::$surface,
            preset_scope: PresetScope::$scope,
            kind: $kind,
            default: $default,
            backend: $backend,
        },)*)*];
    };
}

registry! {
    Graphics / Standard / Both {
        GraphicsPreset, "meta", "profile", "Graphics preset", FrameReset, UserPersonal, choices!("custom", "ps5_pro", "series_x", "series_s", "low_spec_8gb", "high_end_pc", "low-end", "performance", "restore"), "custom", Engine("graphics_preset");
        Upscaler, "graphics", "upscaler", "Upscaler", FrameReset, Quality, choices!("off", "dlss", "fsr", "dittosr", "xess"), "dlss", Engine("LARP_UPSCALER");
        UpscalerMode, "graphics", "upscaler_mode", "Upscaling quality", FrameReset, Quality, choices!("native", "ultra-quality", "quality", "balanced", "perf", "ultra-perf"), "quality", Engine("LARP_UPSCALER_SCALE");
        DlssPreset, "graphics", "dlss_preset", "DLSS model preset", FrameReset, Quality, choices!("default", "j", "k", "l", "m"), "default", Engine("LARP_DLSS_PRESET");
        RayReconstruction, "graphics", "ray_reconstruction", "Ray Reconstruction", FrameReset, Quality, Kind::Bool, "off", Engine("LARP_UPSCALER");
        RrMode, "graphics", "rr_mode", "Ray Reconstruction quality", FrameReset, Quality, choices!("default", "native", "quality", "balanced", "perf", "ultra-perf"), "default", Engine("LARP_DLSS_RR_SCALE");
        FgCamera, "graphics", "fg_camera", "FG camera mode", Live, Quality, choices!("projection", "real"), "real", Engine("LARP_FG_CAMERA");
        FgBackend, "graphics", "fg_backend", "Frame generation backend", Restart, Quality, choices!("auto", "off", "dlss_streamline", "dlss_ngx", "fsr", "xess", "mvfg"), "auto", Engine("LARP_FG_BACKEND");
        FgMultiplier, "graphics", "fg_multiplier", "Frame generation multiplier", FrameReset, Quality, choices!("off", "2x", "3x", "4x", "5x", "6x"), "off", Engine("LARP_FRAME_GENERATION");
        LatencyMode, "graphics", "latency_mode", "Latency mode", Live, Quality, choices!("off", "reflex", "reflex_boost", "frame_warp"), "reflex", Engine("LARP_REFLEX");
        Sharpening, "graphics", "sharpening", "Sharpening", Live, Quality, floats(&[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]), "0", Engine("LARP_SHARPENING");
        SharpenMode, "graphics", "sharpen_mode", "Sharpening mode", Live, Quality, choices!("nis", "cas"), "cas", Engine("LARP_SHARPEN_MODE");
        TextureDetail, "graphics", "texture_detail", "Texture detail", Live, Quality, choices!("full", "1 level down", "2 levels down"), "full", Engine("LARP_TEXTURE_DETAIL");
        TextureBias, "graphics", "texture_bias", "Texture LOD bias", Live, Quality, choices!("auto", "0", "0.25", "0.5", "0.75", "1", "1.25", "1.5", "2"), "auto", Engine("LARP_TEXTURE_BIAS");
        RtUltra, "graphics", "rt_ultra", "Ray tracing quality", FrameReset, Quality, choices!("off", "auto", "crisp", "max", "raw", "rr"), "off", Engine("LARP_RT_ULTRA");
        MotionBlur, "graphics", "motion_blur", "Motion blur", FrameReset, UserPersonal, Kind::Bool, "on", block(0x56C, BlockKind::Bool);
        DepthOfField, "graphics", "depth_of_field", "Depth of field", Live, UserPersonal, Kind::Bool, "on", Engine("LARP_DOF");
        Vignette, "graphics", "vignette", "Screen vignette", Live, UserPersonal, Kind::Bool, "on", Engine("LARP_VIGNETTE");
        AimVignette, "graphics", "aim_vignette", "Aim vignette", Restart, UserPersonal, Kind::Bool, "on", Engine("LARP_AIM_VIGNETTE");
        Heatwave, "graphics", "heatwave", "Heatwave", Live, Quality, Kind::Bool, "on", Engine("LARP_SKIP_PIPELINES");
        ViewDistance, "graphics", "view_distance", "View distance", Live, Quality, floats(&[0.75, 1.0, 1.25, 1.5]), "1", Engine("LARP_LOD_SCALE_DEFAULT");
        SoftShadows, "graphics", "soft_shadows", "Soft shadows", FrameReset, Quality, INHERITED_QUALITY, "default", block(0x5AC, I32);
        LodScale, "graphics", "lod_scale", "Object detail distance", Live, Quality, LOD_SCALE, "default", block(0x524, F32);
        Aniso16, "graphics", "aniso_16", "16x anisotropic filtering", Restart, Quality, Kind::Bool, "on", Engine("LARP_ANISO_16");
        HairTileShadows, "graphics", "hair_tile_shadows", "Hair tile shadows", Restart, Quality, Kind::Bool, "on", Engine("LARP_HAIR_TILE_SHADOWS");
        TreeTessellation, "graphics", "tree_tessellation", "Tree tessellation", Restart, Quality, Kind::Bool, "off", block(0x5CC, BlockKind::Bool);
        DirectionalShadowQuality, "graphics", "directional_shadow_quality", "Sun shadow quality", FrameReset, Quality, INHERITED_QUALITY, "default", block(0x4A0, I32);
        SunShadowSharpness, "graphics", "sun_shadow_sharpness", "Sun shadow sharpness", Live, Quality, Kind::Enum(&[c("100", 1.0), c("150", 1.5), c("200", 2.0), c("300", 3.0), c("400", 4.0), c("500", 5.0), c("700", 7.0), c("1000", 10.0), c("2000", 20.0)]), "100", Engine("LARP_SUN_SHADOW_SHARPNESS");
        LocalShadowQuality, "graphics", "local_shadow_quality", "Local shadow quality", FrameReset, Quality, INHERITED_QUALITY, "default", block(0x4B8, I32);
        VolumetricsQuality, "graphics", "volumetrics_quality", "Volumetrics quality", Live, Quality, INHERITED_QUALITY, "default", block(0x4D8, I32);
        ReflectionQuality, "graphics", "reflection_quality", "Reflection quality", FrameReset, Quality, INHERITED_QUALITY, "default", block(0x4C4, I32);
        WaterQuality, "graphics", "water_quality", "Water quality", Live, Quality, INHERITED_QUALITY, "default", block(0x4DC, I32);
        CardBudget, "graphics", "card_budget", "Video memory budget", Live, UserPersonal, int(0, 65536, 1, "MB"), "0", Engine("--card-budget");
        ScalingMode, "graphics", "scaling_mode", "Title render scale", FrameReset, Quality, Kind::Enum(&[c("default", -1.0), c("1/1", 0.0), c("1/2", 1.0), c("2/3", 2.0), c("3/4", 3.0), c("4/5", 4.0), c("5/6", 5.0), c("7/8", 6.0), c("9/10", 7.0), c("11/12", 8.0), c("14/15", 9.0), c("29/30", 10.0)]), "default", block(0x594, I32);
        Taa, "graphics", "taa", "Temporal anti-aliasing", FrameReset, Quality, Kind::Enum(&[c("default", -1.0), c("0", 0.0), c("1", 1.0), c("2", 2.0)]), "default", block(0x4CC, I32);
        Gamma, "display", "gamma", "Gamma", Live, UserPersonal, int(0, 30, 1, ""), "15", block(0x490, U32);
        StreamBudget, "graphics", "stream_budget", "Texture streaming budget", Restart, Quality, int(0, 65536, 1, "MB"), "0", Engine("--stream-budget");
        MotionBlurScale, "graphics", "motion_blur_scale", "Motion blur strength", Live, UserPersonal, floats(&[0.25, 0.5, 0.75, 1.0, 1.5, 2.0]), "1", block(0x574, F32);
        MotionBlurLimit, "graphics", "motion_blur_limit", "Motion blur limit", Live, Quality, floats(&[4.0, 8.0, 12.0, 16.0, 24.0, 32.0]), "16", block(0x570, F32);
    }
    DisplayHdr / Standard / Both {
        Resolution, "display", "resolution", "Resolution", Restart, UserPersonal, Kind::Enum(&[c("match_monitor", -1.0), output_size("5120x2160", 5120, 2160), output_size("3840x2160", 3840, 2160), output_size("5120x1440", 5120, 1440), output_size("3840x1600", 3840, 1600), output_size("3440x1440", 3440, 1440), output_size("2560x1600", 2560, 1600), output_size("2560x1440", 2560, 1440), output_size("2560x1080", 2560, 1080), output_size("1920x1200", 1920, 1200), output_size("1920x1080", 1920, 1080), output_size("1664x936", 1664, 936), output_size("1280x720", 1280, 720)]), "match_monitor", block(0x654, BlockKind::Resolution);
        WindowMode, "display", "window_mode", "Window mode", Live, UserPersonal, choices!("borderless", "fullscreen", "windowed"), "borderless", Engine("LARP_DISPLAY_MODE");
        FramePacing, "display", "frame_pacing", "Frame pacing", Live, UserPersonal, choices!("manual", "auto_vrr"), "manual", Engine("LARP_FRAME_PACING");
        FrameRate, "display", "frame_rate", "Frame rate cap", Live, UserPersonal, int(0, 1000, 1, "fps"), "0", block(0x660, U32);
        Vsync, "display", "vsync", "VSync", Live, UserPersonal, Kind::Bool, "off", Engine("LARP_VSYNC");
        NoTearing, "display", "no_tearing", "Disable tearing", Live, UserPersonal, Kind::Bool, "off", Engine("LARP_NO_TEARING");
        SyncInterval, "display", "sync_interval", "Sync interval", FrameReset, UserPersonal, int(0, 4, 1, "refreshes"), "0", block(0x664, U32);
        BackgroundFps, "display", "background_fps", "Background FPS", Live, UserPersonal, int(0, 240, 1, "fps"), "30", Engine("LARP_UNFOCUSED_FPS");
        Hdr, "display", "hdr", "HDR output", Restart, UserPersonal, Kind::Bool, "off", Engine("LARP_HDR");
        HdrAuto, "display", "hdr_auto", "Automatic HDR detection", Restart, UserPersonal, Kind::Bool, "on", Engine("LARP_HDR_AUTO");
        HdrTonemap, "display", "hdr_tonemap", "HDR tone mapping", Live, UserPersonal, choices!("vanilla", "off", "renodrt", "renodx", "psychov", "aces", "dice", "reinhard"), "vanilla", Engine("LARP_HDR_TONEMAP");
        HdrPeakNits, "display", "hdr_peak_nits", "HDR peak brightness", Live, UserPersonal, int(0, 10000, 1, "nits"), "0", Engine("LARP_HDR_PEAK_NITS");
        HdrPaperWhite, "display", "hdr_paper_white", "HDR paper white", Live, UserPersonal, int(80, 500, 1, "nits"), "203", Engine("LARP_HDR_PAPER_WHITE");
        HdrBrightness, "display", "hdr_brightness", "HDR brightness", Live, UserPersonal, floats(&[0.25, 0.5, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.0, 1.05, 1.10, 1.15, 1.20, 1.25, 1.30, 1.35, 1.40, 1.45, 1.50, 1.55, 1.60, 1.65, 1.70, 1.75, 1.80, 1.85, 1.90, 1.95, 2.0, 2.5, 3.0, 4.0]), "1", Engine("LARP_HDR_BRIGHTNESS");
    }
    Controls / Standard / Both {
        KbmEnabled, "controls", "kbm_enabled", "Keyboard and mouse", Live, UserPersonal, Kind::Bool, "on", Engine("LARP_CONTROLS");
        KeyboardDriving, "controls", "keyboard_driving", "Keyboard driving", Live, UserPersonal, Kind::Bool, "off", Engine("keyboard_driving");
        MixedInput, "controls", "mixed_input", "Mixed input", Live, UserPersonal, Kind::Bool, "on", Engine("LARP_MIXED_INPUT");
        Prompts, "controls", "prompts", "Button prompts", Live, UserPersonal, choices!("auto", "xbox", "playstation", "steam", "keys"), "auto", Engine("LARP_PROMPTS");
        ControlPreset, "controls", "preset", "Keyboard and mouse preset", Live, UserPersonal, choices!("default", "classic", "vodka", "custom"), "default", Engine("control_preset");
        FirstPerson, "controls", "first_person", "First person", Live, UserPersonal, Kind::Bool, "off", Engine("first_person");
        PadFirstPerson, "controls", "pad_first_person", "First-person shortcut", Live, UserPersonal, choices!("square_dpad_down", "off", "stick_clicks", "steam_grip"), "off", Engine("LARP_PAD_FIRST_PERSON");
        DsHaptics, "controls", "ds_haptics", "DualSense haptics", Live, UserPersonal, Kind::Bool, "on", Engine("LARP_DS_HAPTICS");
        DsPs5Feel, "controls", "ds_ps5_feel", "DualSense PS5 feel", Restart, UserPersonal, choices!("auto", "on", "off"), "auto", Engine("LARP_DS_PS5_FEEL");
        DsHapticsGain, "controls", "ds_haptics_gain", "DualSense haptics gain", Live, UserPersonal, int(-12, 12, 1, "dB"), "0", Engine("LARP_HAPTICS_GAIN_DB");
        DsTriggers, "controls", "ds_triggers", "DualSense adaptive triggers", Live, UserPersonal, Kind::Bool, "on", Engine("LARP_DS_TRIGGERS");
        DsTriggerStrength, "controls", "ds_trigger_strength", "DualSense trigger strength", Live, UserPersonal, int(0, 100, 1, "%"), "100", Engine("LARP_DS_TRIGGER_STRENGTH");
        DsTriggerRumble, "controls", "ds_trigger_rumble", "DualSense trigger rumble", Live, UserPersonal, Kind::Bool, "on", Engine("LARP_DS_TRIGGER_RUMBLE");
        DsSpeaker, "controls", "ds_speaker", "DualSense speaker", Live, UserPersonal, Kind::Bool, "on", Engine("LARP_DS_SPEAKER");
        DsSpeakerGain, "controls", "ds_speaker_gain", "DualSense speaker gain", Live, UserPersonal, int(-12, 12, 1, "dB"), "0", Engine("LARP_DS_SPEAKER_GAIN_DB");
        DsPoliceRadio, "controls", "ds_police_radio", "DualSense police radio", Live, UserPersonal, Kind::Bool, "on", Engine("LARP_DS_POLICE_RADIO");
        DsLightbar, "controls", "ds_lightbar", "DualSense lightbar", Live, UserPersonal, Kind::Bool, "on", Engine("LARP_DS_LIGHTBAR");
        DsTouchpadMap, "controls", "ds_touchpad_map", "DualSense touchpad map", Live, UserPersonal, Kind::Bool, "on", Engine("LARP_DS_TOUCHPAD_MAP");
    }
    OverlayHud / Standard / Both {
        PerfOverlay, "ui", "perf_overlay", "Performance HUD", Live, UserPersonal, choices!("off", "mini", "medium"), "mini", Engine("LARP_PERF_OVERLAY");
        PerfOverlayStyle, "ui", "perf_overlay_style", "FPS monitor style", Live, UserPersonal, choices!("modern", "classic"), "modern", Engine("LARP_PERF_OVERLAY_STYLE");
        OverlayStyle, "ui", "overlay_style", "F10 menu style", Live, UserPersonal, choices!("modern", "classic"), "modern", Engine("LARP_OVERLAY_STYLE");
        PanelCorner, "ui", "panel_corner", "HUD corner", Live, UserPersonal, choices!("top-left", "top-center", "top-right", "bottom-left", "bottom-right"), "top-right", Engine("LARP_PANEL_CORNER");
        HudSpecs, "ui", "hud_specs", "HUD hardware specs", Live, UserPersonal, Kind::Bool, "off", Engine("LARP_HUD_SPECS");
        ShaderToast, "ui", "shader_toast", "Shader notification", Live, UserPersonal, Kind::Bool, "on", Engine("LARP_SHADER_TOAST");
        ReduceMotion, "ui", "reduce_motion", "Reduce motion", Live, UserPersonal, Kind::Bool, "off", Engine("reduce_motion");
        BootHint, "ui", "boot_hint", "Startup shortcut hint", Live, UserPersonal, Kind::Bool, "on", Engine("boot_hint");
        PadChord, "ui", "pad_chord", "Controller overlay shortcut", Live, UserPersonal, Kind::Bool, "on", Engine("LARP_OVERLAY_PAD_CHORD");
        AchievementsEnabled, "achievements", "enabled", "Achievements", Live, UserPersonal, Kind::Bool, "on", Engine("achievements_enabled");
    }
    Experimental / Experimental / Both {
        DlssNr, "graphics", "dlss_nr", "DLSS 5 Neural Rendering", Restart, Quality, Kind::Bool, "off", Engine("LARP_DLSS_NR");
        DlssNrIntensity, "graphics", "dlss_nr_intensity", "DLSS 5 NR intensity", Live, Quality, int(0, 100, 1, "%"), "100", Engine("LARP_DLSS_NR_INTENSITY");
        DlssNrStructure, "graphics", "dlss_nr_structure", "DLSS 5 NR structure", Live, Quality, int(0, 100, 1, "%"), "50", Engine("LARP_DLSS_NR_STRUCTURE");
        DlssNrTone, "graphics", "dlss_nr_tone", "DLSS 5 NR tone", Live, Quality, int(0, 100, 1, "%"), "50", Engine("LARP_DLSS_NR_TONE");
        DlssNrSkin, "graphics", "dlss_nr_skin", "DLSS 5 NR skin", Live, Quality, int(0, 100, 1, "%"), "50", Engine("LARP_DLSS_NR_SKIN");
        DlssNrBuild, "graphics", "dlss_nr_build", "DLSS 5 model build", Restart, Quality, choices!("auto", "fp8", "fp16"), "auto", Engine("LARP_DLSS_NR_BUILD");
        RtGiUltra, "graphics", "rt_gi_ultra", "Ultra ray-traced GI", FrameReset, Quality, Kind::Bool, "off", Engine("LARP_RT_GI_ULTRA");
        PathTracing, "graphics", "path_tracing", "Path Tracing", FrameReset, Quality, choices!("off", "lite", "full"), "off", Engine("LARP_PT_LITE");
        FrameWarpWithFg, "graphics", "frame_warp_with_fg", "Allow Frame Warp with frame generation", FrameReset, Quality, Kind::Bool, "off", Engine("LARP_FRAME_WARP_WITH_FG");
        MfgUnlocker, "graphics", "mfg_unlocker", "MFG Unlocker", Restart, Quality, choices!("auto", "off"), "auto", Engine("LARP_MFG_UNLOCKER");
        FirstPersonFov, "controls", "first_person_fov", "First-person FOV (Experimental)", Live, UserPersonal, int(60, 120, 1, "°"), "0", Engine("first_person_fov");
        WeatherFix, "graphics", "weather_fix", "Weather fix", Restart, Quality, Kind::Bool, "on", Engine("LARP_WEATHER_FIX");
        RainFix, "graphics", "rain_fix", "Rain fix", Live, Quality, Kind::Bool, "on", Engine("LARP_RAIN_FIX");
        WaterDisturberOrder, "graphics", "water_disturber_order", "Water disturber order", Restart, Quality, Kind::Bool, "on", Engine("LARP_WATER_DISTURBER_ORDER");
        LegacyAudioClamp, "audio", "legacy_audio_clamp", "Legacy Audio Clamp", Restart, UserPersonal, Kind::Bool, "off", Engine("LARP_AUDIO_RING_8");
    }
    PreLaunch / Standard / LauncherOnly {
        UltimateEdition, "loon_packs", "ultimate_edition", "Ultimate Edition", Restart, UserPersonal, Kind::Bool, "off", Backend::LauncherOnly;
        ViceCityPack, "loon_packs", "vice_city_pack", "Vice City Pack", Restart, UserPersonal, Kind::Bool, "off", Backend::LauncherOnly;
        Console, "meta", "console", "Console base profile", Restart, Quality, choices!("series-x", "series-s"), "series-x", Backend::LauncherOnly;
        Monitor, "display", "monitor", "Monitor", Restart, UserPersonal, Kind::Text, "primary", Backend::LauncherOnly;
        Movies, "graphics", "movies", "Startup movies", Restart, UserPersonal, choices!("off", "all"), "off", Backend::LauncherOnly;
        LowMemory, "graphics", "low_memory", "Memory mode", Restart, Quality, choices!("auto", "on", "off"), "auto", Backend::LauncherOnly;
        PrewarmTier, "graphics", "prewarm_tier", "Shader prewarm", Live, UserPersonal, choices!("full", "smart", "essential", "fast", "off"), "smart", Backend::LauncherOnly;
        CompileSpeed, "graphics", "compile_speed", "Compile threads", Live, UserPersonal, choices!("auto", "max", "high", "low"), "auto", Backend::LauncherOnly;
        VramLimit, "graphics", "vram_limit", "VRAM cap", Live, Quality, choices!("off", "50", "55", "60", "65", "70", "75", "80", "85", "90", "95"), "off", Engine("LARP_CARD_BUDGET_PERCENT");
        ShaderReplace, "graphics", "shader_replace", "Shader replacements", Restart, UserPersonal, choices!("auto", "on", "off"), "auto", Backend::LauncherOnly;
        Sm86Fg, "graphics", "sm86_fg", "SM86 frame generation", Restart, UserPersonal, choices!("off", "on"), "off", Engine("LARP_SM86_FG");
        Sm86FgEngine, "graphics", "sm86_fg_engine", "SM86 engine", Restart, UserPersonal, choices!("xess", "dlss"), "xess", Engine("LARP_SM86_FG_ENGINE");
        Sm86FgHud, "graphics", "sm86_fg_hud", "SM86 debug HUD", Restart, UserPersonal, Kind::Bool, "off", Engine("LARP_SM86_FG_HUD");
        UiHalf, "graphics", "ui_half", "HUD and UI resolution", Restart, Quality, choices!("default", "off"), "default", Backend::LauncherOnly;
        CheckUpdates, "updates", "check_on_startup", "Check for updates", Live, UserPersonal, Kind::Bool, "on", Backend::LauncherOnly;
        UpdateChannel, "updates", "channel", "Update channel", Live, UserPersonal, choices!("auto", "stable", "experimental"), "auto", Backend::LauncherOnly;
    }
}

const fn raw(
    key: &'static str,
    label: &'static str,
    offset: usize,
    kind: BlockKind,
    choices: &'static [Choice],
    when: When,
) -> RawBlockDef {
    RawBlockDef {
        key,
        label,
        offset,
        kind,
        choices,
        when,
    }
}

/// The remaining untested title fields, in title block order.
#[rustfmt::skip]
pub static RAW_BLOCK_REGISTRY: &[RawBlockDef] = &[
    raw("ambient_lighting_quality", "Ambient lighting quality", 0x494, I32, QUALITY, When::FrameReset),
    raw("desired_fps", "Desired frame rate", 0x49c, U32, &[c("30", 30.0), c("40", 40.0), c("60", 60.0)], When::Restart),
    raw("global_illumination_quality", "Global illumination quality", 0x4a8, I32, QUALITY, When::FrameReset),
    raw("graphics_quality_preset", "Graphics quality preset", 0x4ac, F32, &[c("0", 0.0), c("1", 1.0), c("2", 2.0), c("3", 3.0)], When::FrameReset),
    raw("lighting_quality", "Lighting quality", 0x4b4, I32, QUALITY, When::Live),
    raw("mirror_quality", "Mirror quality", 0x4bc, I32, QUALITY, When::FrameReset),
    raw("particle_quality", "Particle quality", 0x4c0, I32, QUALITY, When::Live),
    raw("subsurface_scatter_quality", "Subsurface scattering", 0x4c8, I32, QUALITY, When::FrameReset),
    raw("tessellation", "Tessellation", 0x4d0, I32, QUALITY, When::Restart),
    raw("texture_quality", "Texture quality", 0x4d4, I32, QUALITY, When::Restart),
    raw("async_compute_enabled", "Asynchronous compute", 0x4f0, BlockKind::Bool, SWITCH, When::Restart),
    raw("alpha_transmission", "Light through thin surfaces", 0x4f4, I32, QUALITY, When::Live),
    raw("bvh_quality", "Ray-tracing structure quality", 0x4f8, I32, QUALITY_BVH, When::Restart),
    raw("damage_models_enabled", "Damage models", 0x4fc, BlockKind::Bool, SWITCH, When::Live),
    raw("decal_quality", "Decal quality", 0x500, I32, QUALITY, When::Live),
    raw("decoration_resolution_shift", "Decoration texture shift", 0x504, I32, &[c("0", 0.0), c("1", 1.0), c("2", 2.0), c("3", 3.0)], When::FrameReset),
    raw("deepsurface_quality", "Deep surface quality", 0x508, I32, QUALITY, When::FrameReset),
    raw("directional_screen_space_shadow_quality", "Sun screen-space shadows", 0x50c, F32, &[c("0", 0.0), c("1", 1.0), c("2", 2.0), c("3", 3.0)], When::Live),
    raw("fur_display_quality", "Fur display quality", 0x514, I32, QUALITY, When::Live),
    raw("grass_lod", "Grass detail distance", 0x518, F32, &[c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("4", 4.0)], When::Live),
    raw("hair_gpu_memory_budget", "Hair memory budget", 0x51c, I32, QUALITY, When::Restart),
    raw("hair_simulation_quality", "Hair simulation quality", 0x520, I32, QUALITY, When::Live),
    raw("tex_lod_scale_global", "Texture distance, all", 0x528, F32, &[c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("4", 4.0)], When::Live),
    raw("tex_lod_scale_mat_high", "Texture distance, high mat.", 0x52c, F32, &[c("0.0625", 0.0625), c("0.125", 0.125), c("0.1875", 0.1875), c("0.25", 0.25), c("0.375", 0.375), c("0.5", 0.5), c("1", 1.0)], When::Live),
    raw("tex_lod_scale_mat_med", "Texture distance, medium mat.", 0x530, F32, &[c("0.125", 0.125), c("0.25", 0.25), c("0.375", 0.375), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("2", 2.0)], When::Live),
    raw("tex_lod_scale_mat_low", "Texture distance, low mat.", 0x534, F32, &[c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("4", 4.0)], When::Live),
    raw("tex_lod_scale_buildings", "Texture distance, buildings", 0x538, F32, &[c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("4", 4.0)], When::Live),
    raw("tex_lod_scale_objects", "Texture distance, objects", 0x53c, F32, &[c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("4", 4.0)], When::Live),
    raw("tex_lod_scale_hd", "Texture distance, HD models", 0x540, F32, &[c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("4", 4.0)], When::Live),
    raw("tex_lod_scale_orphan_hd", "Texture distance, lone HD", 0x544, F32, &[c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("4", 4.0)], When::Live),
    raw("tex_lod_scale_lod", "Texture distance, distant", 0x548, F32, &[c("0.5", 0.5), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("3", 3.0), c("4", 4.0), c("8", 8.0)], When::Live),
    raw("tex_lod_scale_slod1", "Texture distance, far 1", 0x54c, F32, &[c("1", 1.0), c("2", 2.0), c("3", 3.0), c("4", 4.0), c("6", 6.0), c("8", 8.0), c("16", 16.0)], When::Live),
    raw("tex_lod_scale_slod2", "Texture distance, far 2", 0x550, F32, &[c("2", 2.0), c("4", 4.0), c("6", 6.0), c("8", 8.0), c("12", 12.0), c("16", 16.0), c("32", 32.0)], When::Live),
    raw("tex_lod_scale_slod3", "Texture distance, far 3", 0x554, F32, &[c("4", 4.0), c("8", 8.0), c("12", 12.0), c("16", 16.0), c("24", 24.0), c("32", 32.0), c("64", 64.0)], When::Live),
    raw("tex_lod_scale_slod4", "Texture distance, far 4", 0x558, F32, &[c("8", 8.0), c("16", 16.0), c("24", 24.0), c("32", 32.0), c("48", 48.0), c("64", 64.0), c("128", 128.0)], When::Live),
    raw("small_cull_threshold", "Small object cull size", 0x55c, F32, &[c("0", 0.0), c("0.5", 0.5), c("1", 1.0), c("2", 2.0), c("4", 4.0)], When::Live),
    raw("max_tex_upgrades_per_frame", "Texture upgrades a frame", 0x560, I32, &[c("1", 1.0), c("2", 2.0), c("5", 5.0), c("10", 10.0), c("20", 20.0), c("40", 40.0)], When::Live),
    raw("texture_streaming_quality", "Texture streaming quality", 0x564, I32, QUALITY, When::FrameReset),
    raw("lens_flares_screen_res_div_exponent", "Lens flare resolution shift", 0x568, I32, &[c("0", 0.0), c("1", 1.0), c("2", 2.0), c("3", 3.0), c("4", 4.0)], When::FrameReset),
    raw("particle_lighting_quality", "Particle lighting quality", 0x578, I32, QUALITY, When::FrameReset),
    raw("ped_max_texture_quality", "People texture limit", 0x57c, I32, QUALITY, When::Live),
    raw("ped_prop_max_texture_quality", "People props texture limit", 0x580, I32, QUALITY, When::Live),
    raw("pom_quality", "Parallax occlusion quality", 0x584, I32, QUALITY, When::Live),
    raw("rt_directional_shadows", "Ray-traced sun shadows", 0x588, I32, QUALITY, When::Restart),
    raw("rt_local_shadows", "Ray-traced local shadows", 0x58c, I32, QUALITY, When::Restart),
    raw("rt_lod_light_shadows", "Ray-traced distant lights", 0x590, BlockKind::Bool, SWITCH, When::Restart),
    raw("rt_dynamic_shadows", "Ray-traced moving shadows", 0x591, BlockKind::Bool, SWITCH, When::Restart),
    raw("shadow_alpha_shadow_quality", "See-through shadow quality", 0x59c, I32, QUALITY, When::Live),
    raw("shadow_alpha_tinted_shadows", "Tinted see-through shadows", 0x5a0, BlockKind::Bool, SWITCH, When::Live),
    raw("shadow_grass_shadows", "Grass shadows", 0x5a4, I32, QUALITY, When::Live),
    raw("shadow_long_shadows", "Long shadows", 0x5a8, BlockKind::Bool, SWITCH, When::Live),
    raw("shadow_particle_shadows", "Particle shadows", 0x5a9, BlockKind::Bool, SWITCH, When::Live),
    raw("sharpen_intensity", "Sharpening strength (adv.)", 0x5b4, F32, &[c("0", 0.0), c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.25", 1.25), c("1.5", 1.5), c("2", 2.0)], When::Live),
    raw("ssro_sample_count", "Screen-space samples", 0x5b8, I32, &[c("1", 1.0), c("2", 2.0), c("4", 4.0), c("8", 8.0)], When::Live),
    raw("transfer_queues_enabled", "Transfer queues", 0x5c4, BlockKind::Bool, SWITCH, When::Restart),
    raw("tree_quality", "Tree quality", 0x5c8, I32, QUALITY, When::Live),
    raw("imposter_quality", "Imposter quality", 0x5d0, I32, QUALITY, When::Live),
    raw("vehicle_lod_bias", "Vehicle detail bias", 0x5d4, F32, &[c("-1", -1.0), c("-0.5", -0.5), c("0", 0.0), c("0.5", 0.5), c("1", 1.0)], When::Live),
    raw("vehicle_max_texture_quality", "Vehicle texture limit", 0x5d8, I32, QUALITY, When::Live),
    raw("vehicle_hd_count", "High-detail vehicles", 0x5dc, I32, &[c("0", 0.0), c("1", 1.0), c("2", 2.0), c("3", 3.0), c("4", 4.0), c("6", 6.0), c("8", 8.0)], When::Live),
    raw("volumetrics_lighting_quality", "Volumetric lighting quality", 0x5e0, I32, QUALITY, When::FrameReset),
    raw("volumetrics_raymarch_quality", "Volumetric ray-march quality", 0x5e4, I32, QUALITY, When::FrameReset),
    raw("volumetrics_raymarch_resolution_unclamped", "Volumetric full resolution", 0x5e8, BlockKind::Bool, SWITCH, When::FrameReset),
    raw("water_lighting_quality", "Water lighting quality", 0x5ec, I32, QUALITY, When::FrameReset),
    raw("water_reflection_res_x", "Water reflection width", 0x5f0, I32, &[c("256", 256.0), c("512", 512.0), c("1024", 1024.0), c("2048", 2048.0)], When::FrameReset),
    raw("water_reflection_res_y", "Water reflection height", 0x5f4, I32, &[c("128", 128.0), c("256", 256.0), c("512", 512.0), c("1024", 1024.0)], When::FrameReset),
    raw("water_reflection_ssr", "Water screen-space reflection", 0x5f8, BlockKind::Bool, SWITCH, When::Live),
    raw("water_simulation_quality", "Water simulation quality", 0x604, I32, QUALITY, When::FrameReset),
    raw("water_surface_wave_sim_quality", "Water wave simulation", 0x608, I32, QUALITY, When::FrameReset),
    raw("water_tessellation_quality", "Water tessellation", 0x60c, I32, QUALITY, When::Restart),
    raw("weapon_max_texture_quality", "Weapon texture limit", 0x610, I32, QUALITY, When::Live),
    raw("world_height_shadow_quality", "Height-map shadow quality", 0x614, F32, &[c("0", 0.0), c("1", 1.0), c("2", 2.0), c("3", 3.0)], When::Live),
    raw("map_msaa", "Map multisampling", 0x618, BlockKind::Bool, SWITCH, When::Restart),
    raw("vrs_enabled", "Variable-rate shading", 0x619, BlockKind::Bool, SWITCH, When::Restart),
    raw("timecycle_quality", "Time-of-day quality", 0x61c, I32, QUALITY, When::Live),
    raw("manual_mip_bias", "Texture level bias", 0x620, F32, &[c("-2", -2.0), c("-1", -1.0), c("-0.5", -0.5), c("0", 0.0), c("0.5", 0.5), c("1", 1.0)], When::Live),
];

impl SettingDef {
    /// Accepts the textual form of a TOML scalar. A zero FOV inherits the title's camera.
    pub fn accepts(&self, value: &str) -> bool {
        if self.id == SettingId::FirstPersonFov && value == "0" {
            return true;
        }
        self.kind.accepts(value)
    }
}

impl Kind {
    pub fn accepts(self, value: &str) -> bool {
        match self {
            Self::Bool => crate::toml::parse_tolerant_bool(value).is_some(),
            Self::Enum(choices) => matches_choice(choices, value),
            Self::IntRange { min, max, step, .. } => value
                .parse::<i64>()
                .is_ok_and(|number| (min..=max).contains(&number) && (number - min) % step == 0),
            Self::FloatStep { values } => value
                .parse::<f64>()
                .is_ok_and(|number| values.iter().any(|allowed| (number - allowed).abs() < 1e-6)),
            Self::Text => true,
        }
    }
}

impl RawBlockDef {
    pub fn accepts(&self, value: &str) -> bool {
        if self.kind == BlockKind::Bool {
            return Kind::Bool.accepts(value);
        }
        matches_choice(self.choices, value)
    }
}

fn matches_choice(choices: &[Choice], value: &str) -> bool {
    choices.iter().any(|choice| {
        choice.text.eq_ignore_ascii_case(value)
            || choice
                .text
                .parse::<f64>()
                .ok()
                .is_some_and(|choice| value.parse::<f64>().is_ok_and(|value| value == choice))
    })
}

pub fn setting(id: SettingId) -> &'static SettingDef {
    &REGISTRY[id as usize]
}

#[derive(Clone, Copy, Debug)]
pub enum SearchHit {
    Setting(&'static SettingDef),
    RawBlock(&'static RawBlockDef),
}

impl SearchHit {
    pub fn key(self) -> &'static str {
        match self {
            Self::Setting(def) => def.key,
            Self::RawBlock(def) => def.key,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Setting(def) => def.label,
            Self::RawBlock(def) => def.label,
        }
    }

    pub fn tier(self) -> Tier {
        match self {
            Self::Setting(def) => def.tier,
            Self::RawBlock(_) => Tier::RawBlock,
        }
    }
}

/// Match all query words against the setting's name, canonical key and label.
pub fn search_settings(query: &str, include_raw: bool, surface: SurfaceFilter) -> Vec<SearchHit> {
    let query = query
        .trim()
        .trim_start_matches('/')
        .replace(['_', '-'], " ")
        .to_lowercase();
    let standard = REGISTRY
        .iter()
        .filter(|def| surface != SurfaceFilter::F10 || def.surface == Surface::Both)
        .map(SearchHit::Setting);
    let raw = RAW_BLOCK_REGISTRY
        .iter()
        .filter(|_| include_raw)
        .map(SearchHit::RawBlock);
    standard
        .chain(raw)
        .filter(|hit| {
            let searchable = match hit {
                SearchHit::Setting(def) => {
                    format!("{:?} {} {} {}", def.id, def.key, def.label, def.section)
                }
                SearchHit::RawBlock(def) => format!("{} {} raw_block", def.key, def.label),
            }
            .replace(['_', '-'], " ")
            .to_lowercase();
            query
                .split_whitespace()
                .all(|term| searchable.contains(term))
        })
        .collect()
}
