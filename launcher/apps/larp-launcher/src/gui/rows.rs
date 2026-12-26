use larp_settings::lmb_config::LmbConfig;
use larp_settings_core::{
    pipeline::FgBackend,
    registry::{self, BlockKind, RAW_BLOCK_REGISTRY, REGISTRY, SearchHit, SettingId, Tab, When},
    toml::{LmbDoc, LmbValue, parse_tolerant_bool},
};
use std::sync::LazyLock;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Section {
    Core,
    Display,
    Controls,
    Overlay,
    Advanced,
    PreLaunch,
    Raw,
}

impl Section {
    pub(crate) const ALL: [Self; 7] = [
        Self::Core,
        Self::Display,
        Self::Controls,
        Self::Overlay,
        Self::Advanced,
        Self::PreLaunch,
        Self::Raw,
    ];

    pub(crate) fn title(self) -> &'static str {
        match self {
            Self::Core => "Graphics",
            Self::Display => "Display",
            Self::Controls => "Controls",
            Self::Overlay => "Overlay",
            Self::Advanced => "Experimental",
            Self::PreLaunch => "Launch",
            Self::Raw => "Raw Engine Tweaks",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Kind {
    Choice,
    Toggle,
    Slider {
        min: i64,
        max: i64,
        step: i64,
        unit: &'static str,
    },
    Monitor,
    Preset,
    Text,
}

#[derive(Clone, Copy)]
pub(crate) struct Row {
    pub source: SearchHit,
    pub key: &'static str,
    pub title: &'static str,
    pub about: &'static str,
    pub help: &'static str,
    pub section: Section,
    pub kind: Kind,
}

pub(crate) static ROWS: LazyLock<Vec<Row>> = LazyLock::new(|| {
    let mut rows: Vec<Row> = REGISTRY
        .iter()
        .map(SearchHit::Setting)
        .chain(RAW_BLOCK_REGISTRY.iter().map(SearchHit::RawBlock))
        .map(Row::new)
        .collect();
    place_after(&mut rows, "fg_camera", "fg_multiplier");
    rows
});

fn place_after(rows: &mut Vec<Row>, key: &str, neighbour: &str) {
    let Some(from) = rows.iter().position(|row| row.key == key) else {
        return;
    };
    let row = rows.remove(from);
    let at = rows
        .iter()
        .position(|row| row.key == neighbour)
        .map_or(from, |i| i + 1);
    rows.insert(at, row);
}

// A description here opts a setting into the everyday view.
fn common_help(source: SearchHit) -> Option<&'static str> {
    let SearchHit::Setting(def) = source else {
        return None;
    };
    use SettingId::*;
    Some(match def.id {
        UltimateEdition => "Enable your Ultimate Edition content in the offline runtime on next launch.",
        ViceCityPack => "Enable your Vice City Pack content in the offline runtime on next launch.",
        GraphicsPreset => {
            "Choose a balance between picture quality and speed, then adjust individual settings below."
        }
        Upscaler => {
            "Render at a lower resolution and rebuild the full picture to improve frame rate."
        }
        UpscalerMode => {
            "Choose Quality for a sharper image or Performance for more frames per second."
        }
        FgBackend => {
            "Add extra frames for smoother movement, or let Auto pick a compatible method."
        }
        FgMultiplier => {
            "Choose how many frames you see per rendered frame, including the original (2× adds one)."
        }
        RayReconstruction => {
            "Use DLSS on an RTX card to reduce grain in ray-traced lighting and reflections."
        }
        RtUltra => "Increase the quality of ray-traced effects at the cost of extra graphics work.",
        TextureDetail => {
            "Lower texture detail if higher resolution surfaces use too much video memory."
        }
        MotionBlur => "Soften fast movement or turn blur off for a clearer view while turning.",
        WindowMode => "Choose how the game window fills your screen.",
        Resolution => {
            "Set the image width and height in pixels, or match your monitor for the sharpest picture."
        }
        Vsync => "Match frames to the display refresh to reduce screen tearing.",
        FrameRate => "Limit frames per second to reduce heat and power use (0 = uncapped).",
        Hdr => {
            "Use a wider range of colors and brightness on a display with HDR enabled in Windows."
        }
        KbmEnabled => "Allow the keyboard and mouse to control the game.",
        ControlPreset => "Pick a starting layout for keyboard and mouse controls.",
        MixedInput => "Use a controller and keyboard or mouse together without switching modes.",
        DsHaptics => "Feel movement and impacts through vibration on a DualSense controller.",
        PerfOverlay => {
            "Show the frame rate and performance details during play, or hide them for a clear view."
        }
        Monitor => "Choose the screen where the game opens.",
        Movies => "Off skips the intro on the next launch. In-game videos still play.",
        PrewarmTier => {
            "Prepare shaders before play to reduce stutter, or use Smart to focus on shaders you use most."
        }
        Console => {
            "Choose the base graphics profile the game uses for settings you leave unchanged."
        }
        StreamBudget => "Set the memory budget for loading textures in MB (0 = Automatic).",
        _ => return None,
    })
}

fn about(key: &str) -> &'static str {
    match key {
        "compile_speed" => {
            "Max uses all CPU cores. Max and High override low-RAM and Intel thread limits. Auto lets the engine choose."
        }
        "sm86_fg" => {
            "Runs DLSS or XeSS frame generation on RTX 20, 30, 40 and 50 cards through Streamline. Requires NVIDIA R580 or newer. Replaces the MFG Unlocker."
        }
        "sm86_fg_engine" => "XeSS supports 2× to 4×. DLSS supports 2× to 6×.",
        "sm86_fg_hud" => "Shows the SM86 latency and frame cadence overlay in the game.",
        "fg_camera" => {
            "Camera data sent to DLSS Frame Generation. Real is the default. Projection uses projection-only camera data."
        }
        "ds_ps5_feel" => {
            "Uses PS5 engine and shake tuning on PlayStation DualSense controllers only. Auto leaves Xbox controllers on stock Xbox rumble."
        }
        "overlay_style" => {
            "Classic restores the original OG F10 settings menu with all parameters and multi-language support. Press M in it to open the compact OG panel. Modern is the v0.8 F10 menu."
        }
        "sun_shadow_sharpness" => {
            "Sharpness of sun shadow edges in percent (100 = stock; higher keeps palm/far shadows crisp; best with Sun shadow quality on Ultra)."
        }
        "rt_gi_ultra" => {
            "Higher-quality ray-traced indirect light, the bounce lighting in shade and interiors. Costs GPU time and video memory, so it suits high-end cards."
        }
        "legacy_audio_clamp" => {
            "Leave this off. If sound cuts out or crackles, turn it on to go back to the stock clamped 2-slot audio buffer on the next launch."
        }
        "path_tracing" => {
            "Experimental path-traced lighting. Lite: Traced indirect lighting and stock sun shadows; Full adds bounced indirect light and path-traced sun shadows. Requires DLSS Ray Reconstruction and a game restart; works best with Raw Reflections."
        }
        _ => "",
    }
}

impl Row {
    fn new(source: SearchHit) -> Self {
        let (section, kind, when) = match source {
            SearchHit::Setting(def) => {
                let section = match def.tab {
                    Tab::Graphics if def.id == SettingId::StreamBudget => Section::PreLaunch,
                    Tab::Graphics => Section::Core,
                    Tab::DisplayHdr => Section::Display,
                    Tab::Controls => Section::Controls,
                    Tab::OverlayHud => Section::Overlay,
                    Tab::Experimental => Section::Advanced,
                    Tab::PreLaunch => Section::PreLaunch,
                };
                let kind = match (def.id, def.kind) {
                    (SettingId::Monitor, _) => Kind::Monitor,
                    (SettingId::GraphicsPreset, _) => Kind::Preset,
                    (_, registry::Kind::Bool) => Kind::Toggle,
                    (_, registry::Kind::IntRange { max, .. }) if max > 10_000 => Kind::Text,
                    (
                        _,
                        registry::Kind::IntRange {
                            min,
                            max,
                            step,
                            unit,
                        },
                    ) => {
                        let min = if def.id == SettingId::FirstPersonFov {
                            min - 1
                        } else {
                            min
                        };
                        Kind::Slider {
                            min,
                            max,
                            step,
                            unit,
                        }
                    }
                    (_, registry::Kind::Text) => Kind::Text,
                    _ => Kind::Choice,
                };
                (section, kind, def.when)
            }
            SearchHit::RawBlock(raw) => (Section::Raw, Kind::Choice, raw.when),
        };
        let launcher_only = matches!(
            source, SearchHit::Setting(def) if def.surface == registry::Surface::LauncherOnly
        );
        let help = match when {
            When::Live if launcher_only => "",
            When::Live => "Can be changed in F10 during play.",
            When::FrameReset => "Takes effect when the game resets the renderer.",
            When::Restart => "Takes effect on game restart.",
        };
        Self {
            source,
            key: source.key(),
            title: source.label(),
            about: common_help(source).unwrap_or_else(|| about(source.key())),
            help,
            section,
            kind,
        }
    }

    pub(crate) fn common(self) -> bool {
        common_help(self.source).is_some()
    }

    pub(crate) fn location(self) -> (&'static str, &'static str) {
        match self.source {
            SearchHit::Setting(def) => (def.section, def.key),
            SearchHit::RawBlock(raw) => ("raw_block", raw.key),
        }
    }

    pub(crate) fn default(self) -> &'static str {
        match self.source {
            SearchHit::Setting(def) => def.default,
            SearchHit::RawBlock(_) => "default",
        }
    }

    pub(crate) fn value(self, doc: &LmbDoc) -> String {
        let (section, key) = self.location();
        let Some(value) = doc.get(section, key) else {
            return self.default().into();
        };
        if matches!(self.kind, Kind::Toggle) {
            return if value.as_bool().unwrap_or(self.default() == "on") {
                "on"
            } else {
                "off"
            }
            .into();
        }
        if let LmbValue::Array(items) = value {
            return items
                .iter()
                .filter_map(LmbValue::as_str)
                .collect::<Vec<_>>()
                .join(", ");
        }
        value.scalar_text().unwrap_or_else(|| self.default().into())
    }

    #[cfg(test)]
    pub(crate) fn get(self, cfg: &LmbConfig) -> String {
        self.value(&cfg.document())
    }

    pub(crate) fn accepts(self, raw: &str) -> bool {
        match self.source {
            SearchHit::Setting(def) => def.accepts(raw),
            SearchHit::RawBlock(raw_def) => raw == "default" || raw_def.accepts(raw),
        }
    }

    pub(crate) fn set(self, cfg: &mut LmbConfig, raw: &str) {
        if !self.accepts(raw) {
            return;
        }
        if matches!(self.source, SearchHit::Setting(def) if def.id == SettingId::ControlPreset)
            && raw != "custom"
        {
            cfg.apply_controls_preset(raw);
        }
        let (section, key) = self.location();
        cfg.edit_document(|doc| {
            let value = match self.source {
                SearchHit::Setting(def) if matches!(def.id, SettingId::UltimateEdition | SettingId::ViceCityPack) => {
                    LmbValue::Bool(parse_tolerant_bool(raw).unwrap_or_default())
                }
                SearchHit::RawBlock(_) if raw == "default" => {
                    doc.remove(section, key);
                    return;
                }
                SearchHit::RawBlock(def) if def.kind == BlockKind::Bool => {
                    LmbValue::Bool(parse_tolerant_bool(raw).unwrap_or_default())
                }
                _ => raw.into(), // The shared migration normalizes the on-disk type.
            };
            doc.set(section, key, value);
        });
    }

    pub(crate) fn choices(self) -> Vec<(String, String)> {
        let tokens: Vec<String> = match self.source {
            SearchHit::Setting(def) => match def.kind {
                registry::Kind::Enum(values) => {
                    values.iter().map(|choice| choice.text.into()).collect()
                }
                registry::Kind::FloatStep { values } => values.iter().map(f64::to_string).collect(),
                registry::Kind::Bool => ["off".into(), "on".into()].into(),
                _ => vec![],
            },
            SearchHit::RawBlock(raw) => std::iter::once("default".into())
                .chain(raw.choices.iter().map(|choice| choice.text.into()))
                .collect(),
        };
        tokens
            .into_iter()
            .map(|token| {
                let label = self.label(&token);
                (token, label)
            })
            .collect()
    }

    pub(crate) fn label(self, raw: &str) -> String {
        if let Kind::Slider { unit, .. } = self.kind {
            return match (self.key, raw, unit) {
                ("first_person_fov", "0", _) => "Default".into(),
                ("frame_rate", "0", _) => "Uncapped".into(),
                ("hdr_peak_nits", "0", _) => "Auto (EDID)".into(),
                (_, _, "") => raw.into(),
                (_, _, "%") => format!("{raw}%"),
                _ => format!("{raw} {unit}"),
            };
        }
        if self.key == "hdr_brightness"
            && let Ok(value) = raw.parse::<f64>()
        {
            return format!("{value:.2}×");
        }
        if self.key == "fg_backend"
            && let Some(backend) = FgBackend::from_token(raw)
        {
            return backend.label().into();
        }
        match raw {
            "vanilla" | "game" if self.key == "hdr_tonemap" => "Vanilla (Game)".into(),
            "all" if self.key == "movies" => "On".into(),
            "smart" if self.key == "prewarm_tier" => "Smart (Recommended)".into(),
            "real" if self.key == "fg_camera" => "Real (Default)".into(),
            "modern" if self.key == "overlay_style" => "Modern (v0.8)".into(),
            "classic" if self.key == "overlay_style" => "Classic (Legacy OG)".into(),
            "renodrt" => "RenoDRT".into(),
            "renodx" => "RenoDX".into(),
            "psychov" => "PsychoV".into(),
            "frame_warp" => "Frame Warp (Exp.)".into(),
            "dlss" => "DLSS".into(),
            "fsr" => "FSR".into(),
            "xess" => "XeSS".into(),
            "dittosr" => "DittoSR".into(),
            "match_monitor" => "Match monitor".into(),
            "auto_vrr" => "Auto VRR".into(),
            "nis" => "NIS".into(),
            "cas" => "CAS".into(),
            "fp8" | "fp16" => raw.to_ascii_uppercase(),
            raw if self.key == "sun_shadow_sharpness" => format!("{raw}%"),
            raw if self.key == "fg_multiplier" && raw.ends_with('x') => raw.replace('x', "×"),
            raw if self.key == "resolution" => raw.replace('x', "×"),
            raw => raw
                .replace(['_', '-'], " ")
                .split_whitespace()
                .map(|word| {
                    let mut chars = word.chars();
                    chars.next().map_or_else(String::new, |c| {
                        c.to_uppercase().chain(chars).collect::<String>()
                    })
                })
                .collect::<Vec<_>>()
                .join(" "),
        }
    }
}

#[test]
fn loon_pack_switches_round_trip_independently() {
    let get = |name| ROWS.iter().find(|row| row.key == name).unwrap();
    let a = get("ultimate_edition");
    let b = get("vice_city_pack");
    let mut cfg = LmbConfig::default();
    assert_eq!(a.value(&cfg.document()), "off");
    assert_eq!(b.value(&cfg.document()), "off");
    for (first, second) in [("on","off"), ("on","on"), ("off","on"), ("off","off")] {
        a.set(&mut cfg, first);
        b.set(&mut cfg, second);
        let temp = tempfile::tempdir().unwrap();
        crate::store::save_lmb(temp.path(), &cfg, "LooN pack preferences").unwrap();
        cfg = crate::store::load_lmb(temp.path()).unwrap();
        assert_eq!(a.value(&cfg.document()), first);
        assert_eq!(b.value(&cfg.document()), second);
        assert_eq!(a.section, Section::PreLaunch);
        assert_eq!(b.section, Section::PreLaunch);
    }
}

pub(crate) fn index(key: &str) -> usize {
    ROWS.iter()
        .position(|row| row.key == key)
        .unwrap_or_else(|| panic!("missing row {key}"))
}
