//! The layer's settings for the title (`larp_game::settings`): the
//! settings file beside the saves, the values it gives put into the
//! title's settings blocks at the title's own points, and the menu over
//! the game that changes them (F10, [`input`]).
//!
//! How a value reaches the title: at the entry of every
//! `frame_settings_mgr_apply` ([`applying`]), the block the title is about
//! to make current gets every value of ours, so the boot apply has them
//! before anything reads them. What this run puts in is fixed at the start
//! for an option that takes effect at the next start. An option that takes
//! effect while the title runs is changed the way the title's menu pages
//! change a setting: at the entry of the condition of the settings
//! manager's update ([`asking`]), which the title asks every frame, a copy
//! of the current block with the new value goes to the manager's set. The set keeps it as
//! pending, which the update then commits through the apply, or, for a
//! field of the title's restart list, as restart-pending with a frame
//! reset asked for, which the render thread commits at its next frame
//! boundary before it makes the renderer's resources again
//! (`larp_game::settings::When::Reset`).

pub mod audit;
pub mod boot;
mod canonical;
#[cfg(test)]
mod contract;
mod extra;
mod file;
pub mod inbox;
pub mod lmb_config;
mod layout;
mod overlay;
mod store;

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicUsize, Ordering};

use larp_game::hooks::SettingsManager;
use larp_game::settings::{BLOCK_SIZE, Kind, SETTINGS, Setting, Target, When, size, size_of};

pub use store::{first_person_key, is_open};
pub use overlay::{OverlaySettings, overlay_boot};

pub(crate) fn overlay_ready() -> bool {
    state().is_some()
}

/// An option's value: one of its choices, or `None`, the title's own (the
/// layer's, for one of the layer's options).
type Pick = Option<usize>;

struct Opt {
    def: &'static Setting,
    /// The file's value.
    wanted: Pick,
    /// What this run puts into the title: the file's value at the start for
    /// an option that takes effect at the next start, the last one given to
    /// the title for one that takes effect at once.
    running: Pick,
    /// Exact running launch value until a queued replacement reaches the title.
    launch_value: Option<f64>,
    /// A change of an option that takes effect at once, waiting for the
    /// manager's next update.
    queued: Option<Pick>,
    /// The title's own value as its blocks carry it where ours is not in
    /// them (read at its first apply for every option).
    title: Option<f64>,
    /// The environment's value, when a variable fixes the option: its text
    /// and the number.
    env: Option<(String, f64)>,
}

impl Opt {
    /// The number this run writes, if any.
    fn written(&self) -> Option<f64> {
        self.written_for_output(external_ultrawide)
    }

    fn written_for_output(&self, external: impl FnOnce() -> bool) -> Option<f64> {
        if matches!(self.def.target, Target::OutputSize { .. }) && external() {
            return None;
        }
        self.env
            .as_ref()
            .map(|e| e.1)
            .or(self.launch_value)
            .or_else(|| self.running.map(|i| self.def.choices[i].value))
    }

    /// When a change takes effect in this run. One of the layer's own
    /// options does not go through the title's settings manager.
    fn when(&self, live: bool) -> When {
        self.when_for(live, self.wanted)
    }

    /// When selecting `pick` takes effect in this run (used both at rest and while previewing choices).
    fn when_for(&self, live: bool, pick: Pick) -> When {
        let base = pick
            .and_then(|i| self.def.choices.get(i))
            .map_or(self.def.when, |c| self.def.when_for_choice(c.text));
        match base {
            _ if matches!(self.def.target, Target::HudPlacement | Target::HudScale)
                && larp_gpu::hud_layout::virtual_hud() =>
            {
                if larp_gpu::hud_layout::live() {
                    When::Reset
                } else {
                    When::Start("the experimental HUD frame reset is unavailable")
                }
            }
            When::Now | When::Reset if !live && self.def.target.in_block() => {
                When::Start("no hook of the condition of the settings manager's update")
            }
            When::Reset if matches!(self.def.target, Target::Upscaler | Target::UpscalerScale | Target::RrScale | Target::RrPreset) && !larp_gpu::dlss::live() => {
                When::Start("neither DLSS nor FSR is there, or no hook of the title's frame reset")
            }
            When::Now if self.def.target == Target::FrameGeneration
                && pick.is_some_and(|i| self.def.choices[i].value > 0.0)
                && frame_generation_needs_streamline_restart() =>
            {
                When::Start("restart the game to start Streamline Frame Generation")
            }
            When::Now if self.def.target == Target::FrameGeneration
                && pick.is_some_and(|i| self.def.choices[i].value > 0.0)
                && frame_generator_awaits_restart() =>
            {
                When::Start("the selected frame generator starts with the game")
            }
            When::Now
                if self.def.target == Target::FrameGenerator
                    && (is_skodar_pick(self.def, pick) || is_skodar_pick(self.def, self.running)) =>
            {
                When::Start("Skodar hooks Streamline before the host device is made")
            }
            When::Now
                if self.def.target == Target::FrameGenerator
                    && (is_xess_pick(self.def, pick) || is_xess_pick(self.def, self.running)) =>
            {
                When::Start("XeSS frame generation owns the swap chain from startup")
            }
            When::Now if crosses_presenter(self.def, pick) => {
                When::Start("Streamline owns this run's swap chain and generates with DLSS only")
            }
            When::Now | When::Reset if TESSELLATION.contains(&self.def.key) => {
                When::Start("tessellation changes require a restart to avoid geometry corruption")
            }
            w => w,
        }
    }

    /// Whether `clamp_ultra_setting()` currently clamps this option strictly below the chosen value.
    pub(super) fn is_clamped(&self) -> bool {
        let Some(chosen) = self.written() else {
            return false;
        };
        floor(self.def.key, Some(chosen), self.title).is_some_and(|clamped| clamped + 1e-4 < chosen)
    }

    fn text(&self, pick: Pick) -> String {
        match pick {
            Some(i) => self.def.choices[i].text.to_owned(),
            None if self.def.key == "tree_tessellation_enabled" => "default (off)".to_owned(),
            None if let Some(ours) = self.def.target.layer_default() => format!("default ({ours})"),
            None if self.def.key == "taa" && larp_gpu::dlss::external_active() && !keep_game_taa() => {
                "default (0)".to_owned()
            }
            None => match self.title {
                Some(v) => format!("title ({})", self.number(v)),
                None => "title".to_owned(),
            },
        }
    }

    /// A number as its choice's text if one has it.
    fn number(&self, v: f64) -> String {
        if let Some(c) = self.def.choices.iter().find(|c| (c.value - v).abs() < 1e-4) {
            return c.text.to_owned();
        }
        if let Target::OutputSize { .. } = self.def.target {
            let (w, h) = size_of(v);
            return format!("{w}x{h}");
        }
        let t = format!("{v:.3}");
        t.trim_end_matches('0').trim_end_matches('.').to_owned()
    }
}

struct State {
    path: PathBuf,
    file: file::File,
    opts: Vec<Opt>,
    store: store::Store,
    /// The title's settings manager as the hooks found it, and whether its
    /// update is hooked (changes at once).
    manager: Option<&'static SettingsManager>,
    live: bool,
    /// The title's first apply was seen.
    applied: bool,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
/// A change waits for the manager's update: the one thing the update's
/// hook reads while none does.
static QUEUED: AtomicBool = AtomicBool::new(false);
#[cfg(test)]
thread_local! {
    static STREAMLINE_ARMED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

fn streamline_proxied() -> bool {
    #[cfg(test)]
    if let Some(armed) = STREAMLINE_ARMED.get() {
        return armed;
    }
    larp_gpu::slfg::live()
}

fn frame_generation_needs_streamline_restart() -> bool {
    larp_gpu::dlssfg::needs_streamline_restart(streamline_proxied())
}

fn frame_generator_awaits_restart() -> bool {
    larp_gpu::dlssfg::generator_awaits_restart(streamline_proxied())
}

fn generator_of(def: &Setting, pick: Pick) -> Option<u32> {
    pick.and_then(|i| def.choices.get(i)).map(|c| c.value as u32)
}

fn crosses_presenter(def: &Setting, pick: Pick) -> bool {
    def.target == Target::FrameGenerator
        && larp_gpu::dlssfg::generator_crosses_presenter(streamline_proxied(), generator_of(def, pick))
}

fn await_start(def: &Setting, pick: Pick) {
    if crosses_presenter(def, pick) {
        larp_gpu::dlssfg::await_generator(generator_of(def, pick));
    }
}

#[cfg(test)]
pub(crate) struct MenuProbe(State);

#[cfg(test)]
impl MenuProbe {
    pub(crate) fn new() -> Self {
        let opts = SETTINGS.iter().map(|def| Opt { def, wanted: None, running: None, launch_value: None, queued: None, title: None, env: None }).collect();
        let path = std::env::temp_dir().join(format!("larp-menu-probe-{}", std::process::id())).join("settings.ini");
        Self(State { path, file: file::File::parse(""), opts, store: store::Store::default(), manager: None, live: true, applied: false })
    }
}

/// Whether the title's settings manager update condition is hooked (live changes + per-frame hooks).
static LIVE: AtomicBool = AtomicBool::new(false);
static APPLIED: AtomicBool = AtomicBool::new(false);
/// Requested world `lod_scale` as f32 bits (`0` = none asked).
static LOD_WANT: AtomicU32 = AtomicU32::new(0);

pub(crate) fn requested_lod_scale() -> Option<f32> {
    let bits = LOD_WANT.load(Ordering::Relaxed);
    (bits != 0).then(|| f32::from_bits(bits))
}
/// Image address of the title's world LOD scale global (`0` until `lod_scale_at` sets it).
static LOD_SCALE_AT: AtomicUsize = AtomicUsize::new(0);
/// Number of LOD-scale restorations logged this run (capped at 16).
static LOD_SAID: AtomicU8 = AtomicU8::new(0);
/// `rt_local_shadows` at the title's first apply + 1 (`0` = not applied yet; `1` = booted off/low).
/// Turning `rt_local_shadows` on mid-run when its pool booted with 1 slot causes an OOB read crash.
static RT_LOCAL_BOOT: AtomicU32 = AtomicU32::new(0);

fn rt_local_booted_off() -> bool {
    RT_LOCAL_BOOT.load(Ordering::Relaxed) == 1
}

/// Whether the title's own TAA pass stays on while DLSS/FSR upscales (default ON to preserve
/// camera jitter). `LARP_BYPASS_GAME_TAA=1` or `LARP_KEEP_GAME_TAA=0` disables it.
fn parse_keep_game_taa(bypass: Option<&str>, keep: Option<&str>) -> bool {
    let yes = |v: &str| ["1", "true", "on", "yes"].iter().any(|w| v.trim().eq_ignore_ascii_case(w));
    let no = |v: &str| ["0", "false", "off", "no"].iter().any(|w| v.trim().eq_ignore_ascii_case(w));
    !(bypass.is_some_and(yes) || keep.is_some_and(no))
}

fn keep_game_taa() -> bool {
    static KEEP: OnceLock<bool> = OnceLock::new();
    *KEEP.get_or_init(|| {
        parse_keep_game_taa(
            std::env::var("LARP_BYPASS_GAME_TAA").ok().as_deref(),
            std::env::var("LARP_KEEP_GAME_TAA").ok().as_deref(),
        )
    })
}

fn gi_ultra_allowed(opt_in: Option<&str>) -> bool {
    opt_in.is_some_and(|v| v.trim() == "1")
}

/// Whether the user enabled Ultra RT GI for this launch.
pub(crate) fn gi_ultra_requested() -> bool {
    static REQUESTED: OnceLock<bool> = OnceLock::new();
    *REQUESTED.get_or_init(|| gi_ultra_allowed(std::env::var("LARP_RT_GI_ULTRA").ok().as_deref()))
}

/// Holds Ultra GI at High until the user opts in and the Q3 guards are ready.
fn clamp_gi_ultra(
    written: Option<f64>,
    title: Option<f64>,
    gi_ultra_requested: bool,
    q3_ready: bool,
) -> Option<f64> {
    if !(gi_ultra_requested && q3_ready) && written.or(title).is_some_and(|v| v >= 3.0) {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            if gi_ultra_requested {
                println!("settings       Ultra GI held at High because the Q3 safety guards are unavailable");
            } else {
                println!("settings       Ultra GI held at High (enable Ultra Ray-Traced GI and restart to use it)");
            }
        });
        return Some(2.0);
    }
    written
}

fn env_flag_on(raw: Option<&str>) -> bool {
    raw.map(str::trim).is_some_and(|v| {
        v == "1"
            || v.eq_ignore_ascii_case("true")
            || v.eq_ignore_ascii_case("on")
            || v.eq_ignore_ascii_case("yes")
    })
}

fn env_flag_off(raw: Option<&str>) -> bool {
    raw.map(str::trim).is_some_and(|v| {
        v == "0"
            || v.eq_ignore_ascii_case("false")
            || v.eq_ignore_ascii_case("off")
            || v.eq_ignore_ascii_case("no")
    })
}

/// Opt-in clamp for `directional_shadow_quality` (#96): default passes through;
/// `LARP_SUN_SHADOWS_MEDIUM=1` (or legacy `LARP_SUN_SHADOWS_ABOVE_MEDIUM=0`) holds at Medium.
fn sun_shadows_clamped(hold_medium: Option<&str>, above_medium: Option<&str>) -> bool {
    env_flag_on(hold_medium) || env_flag_off(above_medium)
}

/// Opt-in clamp for `shadow_soft_shadows` (#96): default passes through;
/// `LARP_SOFT_SHADOWS_LOW=1` (or legacy `LARP_SOFT_SHADOWS_ABOVE_LOW=0`) holds at Low.
fn soft_shadows_clamped(hold_low: Option<&str>, above_low: Option<&str>) -> bool {
    env_flag_on(hold_low) || env_flag_off(above_low)
}

/// Safety clamps preventing broken retail Ultra settings from corrupting visuals (glowing hair,
/// vanishing trees, magenta face noise, blocky lamp tiles, white GI fog), plus opt-in shadow
/// clamps (`LARP_SOFT_SHADOWS_LOW=1`, `LARP_SUN_SHADOWS_MEDIUM=1`).
#[allow(clippy::too_many_arguments)]
fn clamp_ultra_setting(
    key: &str,
    written: Option<f64>,
    title: Option<f64>,
    sun_free: bool,
    sun_shadows_clamp: bool,
    soft_shadows_clamp: bool,
    trees_free: bool,
    thin_free: bool,
    local_free: bool,
    gi_ultra_free: bool,
) -> Option<f64> {
    if !sun_free && key == "rt_directional_shadows" && written.or(title).is_some_and(|v| v > 0.0) {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            println!("settings       rt_directional_shadows held at Low: above it hair glows in sunlight (LARP_RT_SUN_ABOVE_LOW=1 lets it run)");
        });
        return Some(0.0);
    }
    if sun_shadows_clamp && key == "directional_shadow_quality" && written.or(title).is_some_and(|v| v > 1.0) {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            println!("settings       directional_shadow_quality held at Medium (LARP_SUN_SHADOWS_MEDIUM=1 / LARP_SUN_SHADOWS_ABOVE_MEDIUM=0)");
        });
        return Some(1.0);
    }
    if key == "global_illumination_quality" {
        return clamp_gi_ultra(written, title, gi_ultra_free, crate::rtultra::q3_ready());
    }
    if soft_shadows_clamp && key == "shadow_soft_shadows" && written.or(title).is_some_and(|v| v > 0.0) {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            println!("settings       shadow_soft_shadows held at Low (LARP_SOFT_SHADOWS_LOW=1 / LARP_SOFT_SHADOWS_ABOVE_LOW=0)");
        });
        return Some(0.0);
    }
    if !trees_free
        && matches!(key, "tree_quality" | "imposter_quality")
        && let (Some(w), Some(t)) = (written, title)
        && w > t
    {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            println!("settings       {key} held at the title's own ({t}): trees vanish above it (LARP_TREES_ABOVE_RETAIL=1 lets it run)");
        });
        return Some(t);
    }
    if !thin_free
        && key == "alpha_transmission"
        && let (Some(w), Some(t)) = (written, title)
        && w > t
    {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            println!("settings       alpha_transmission held at the title's own ({t}): faces fill with coloured noise above it (LARP_THIN_LIGHT_ABOVE_RETAIL=1 lets it run)");
        });
        return Some(t);
    }
    if !local_free
        && key == "rt_local_shadows"
        && let (Some(w), Some(t)) = (written, title)
        && w > t
    {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            println!("settings       rt_local_shadows held at the title's own ({t}): local lights cast blocky tiles above it (LARP_RT_LOCAL_SHADOWS_ABOVE_RETAIL=1 lets it run)");
        });
        return Some(t);
    }
    written
}

static TREE_QUALITY_HOOK: AtomicBool = AtomicBool::new(false);

pub fn set_tree_quality_hook(active: bool) {
    TREE_QUALITY_HOOK.store(active, Ordering::Relaxed);
}

pub fn tree_quality_hook() -> bool {
    TREE_QUALITY_HOOK.load(Ordering::Relaxed)
}

fn raw_reflections_held(key: &str, armed: bool) -> bool {
    armed && key == "reflection_quality"
}

fn floor(key: &str, written: Option<f64>, title: Option<f64>) -> Option<f64> {
    if raw_reflections_held(key, crate::rrtitle::armed()) {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| println!("settings       reflection_quality held at Ultra: raw reflections run only at that level"));
        return Some(3.0);
    }
    static SUN_FREE: OnceLock<bool> = OnceLock::new();
    static SUN_SHADOWS_CLAMP: OnceLock<bool> = OnceLock::new();
    static SOFT_SHADOWS_CLAMP: OnceLock<bool> = OnceLock::new();
    static TREES_FREE: OnceLock<bool> = OnceLock::new();
    static THIN_FREE: OnceLock<bool> = OnceLock::new();
    static LOCAL_FREE: OnceLock<bool> = OnceLock::new();
    let sun_free = *SUN_FREE.get_or_init(|| std::env::var("LARP_RT_SUN_ABOVE_LOW").is_ok_and(|v| v.trim() == "1"));
    let sun_shadows_clamp = *SUN_SHADOWS_CLAMP.get_or_init(|| {
        sun_shadows_clamped(
            std::env::var("LARP_SUN_SHADOWS_MEDIUM").ok().as_deref(),
            std::env::var("LARP_SUN_SHADOWS_ABOVE_MEDIUM").ok().as_deref(),
        )
    });
    let soft_shadows_clamp = *SOFT_SHADOWS_CLAMP.get_or_init(|| {
        soft_shadows_clamped(
            std::env::var("LARP_SOFT_SHADOWS_LOW").ok().as_deref(),
            std::env::var("LARP_SOFT_SHADOWS_ABOVE_LOW").ok().as_deref(),
        )
    });
    let trees_free = tree_quality_hook()
        || *TREES_FREE.get_or_init(|| std::env::var("LARP_TREES_ABOVE_RETAIL").is_ok_and(|v| v.trim() == "1"));
    let thin_free = *THIN_FREE.get_or_init(|| std::env::var("LARP_THIN_LIGHT_ABOVE_RETAIL").is_ok_and(|v| v.trim() == "1"));
    let local_free = *LOCAL_FREE.get_or_init(|| std::env::var("LARP_RT_LOCAL_SHADOWS_ABOVE_RETAIL").is_ok_and(|v| v.trim() == "1"));
    let gi_ultra_free = gi_ultra_requested() || crate::rtultra::experimental();
    clamp_ultra_setting(
        key,
        written,
        title,
        sun_free,
        sun_shadows_clamp,
        soft_shadows_clamp,
        trees_free,
        thin_free,
        local_free,
        gi_ultra_free,
    )
}

/// Depth of field live toggle state (#39 / #108): default `on`, initialized from
/// `LARP_DOF` (or saved menu/settings value) and wired to `larp_gpu::dof::set_enabled`
/// through [`set_dof_change_hook`].
static DOF_ENABLED: AtomicBool = AtomicBool::new(true);
static DOF_INIT: AtomicBool = AtomicBool::new(false);
static DOF_HOOK: Mutex<Option<fn(bool)>> = Mutex::new(None);

pub(super) fn parse_dof_value(raw: &str) -> Option<bool> {
    let t = raw.trim();
    if t.eq_ignore_ascii_case("on")
        || t == "1"
        || t.eq_ignore_ascii_case("true")
        || t.eq_ignore_ascii_case("yes")
        || t.eq_ignore_ascii_case("default")
    {
        Some(true)
    } else if t.eq_ignore_ascii_case("off")
        || t == "0"
        || t.eq_ignore_ascii_case("false")
        || t.eq_ignore_ascii_case("no")
    {
        Some(false)
    } else {
        None
    }
}

fn ensure_dof_init() {
    if !DOF_INIT.swap(true, Ordering::AcqRel)
        && let Some(on) = std::env::var("LARP_DOF").ok().as_deref().and_then(parse_dof_value)
    {
        DOF_ENABLED.store(on, Ordering::Release);
    }
}

pub(crate) fn toggle_first_person_session() {
    if let Some(s) = state().as_mut() {
        store::toggle_first_person_session(s);
    }
}

/// Whether Depth of Field rendering is enabled (`on` by default, initialized from `LARP_DOF`).
pub fn dof_enabled() -> bool {
    ensure_dof_init();
    DOF_ENABLED.load(Ordering::Acquire)
}

/// Updates Depth of Field live and notifies the registered change hook if set.
pub fn set_dof_enabled(on: bool) {
    DOF_INIT.store(true, Ordering::Release);
    DOF_ENABLED.store(on, Ordering::Release);
    let hook = *DOF_HOOK.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(hook) = hook {
        hook(on);
    }
}

/// Registers a callback invoked immediately with the current Depth of Field state
/// and on every subsequent F10/import toggle (integration hook for `larp_gpu::dof::set_enabled`).
pub fn set_dof_change_hook(hook: fn(bool)) {
    *DOF_HOOK.lock().unwrap_or_else(|e| e.into_inner()) = Some(hook);
    hook(dof_enabled());
}

/// Live free-roam rain fix choice (`0` = unset / follow startup default, `1` = off, `2` = on).
static RAIN_FIX: AtomicU8 = AtomicU8::new(0);
static RAIN_HOOK: AtomicBool = AtomicBool::new(false);

/// Live F10/menu choice for the free-roam rain fix, or `None` before `settings::load`
/// initializes it (so `rain::tick` falls back to its startup `LARP_RAIN_FIX` default).
pub fn rain_fix() -> Option<bool> {
    match RAIN_FIX.load(Ordering::Relaxed) {
        1 => Some(false),
        2 => Some(true),
        _ => None,
    }
}

/// Whether the free-roam rain fix is currently enabled (defaults to `true`).
pub fn rain_fix_enabled() -> bool {
    rain_fix().unwrap_or(true)
}

/// Publishes the live free-roam rain fix toggle atomically for the weather thread.
pub fn set_rain_fix_enabled(on: bool) {
    RAIN_FIX.store(if on { 2 } else { 1 }, Ordering::Relaxed);
}

static FIRST_PERSON_FOV: AtomicU8 = AtomicU8::new(0);

/// Experimental horizontal first-person FOV at 16:9 in degrees, or `None` to leave the title's camera untouched.
pub fn first_person_fov() -> Option<f32> {
    let degrees = FIRST_PERSON_FOV.load(Ordering::Relaxed);
    (degrees != 0).then_some(f32::from(degrees))
}

fn set_first_person_fov(value: Option<f64>) {
    let degrees = value.filter(|v| (60.0..=120.0).contains(v)).map_or(0, |v| v.round() as u8);
    FIRST_PERSON_FOV.store(degrees, Ordering::Relaxed);
}

/// Called once at startup after `rain::install` verifies the build and arms the hook.
pub fn set_rain_hook_available() {
    RAIN_HOOK.store(true, Ordering::Relaxed);
}

/// Whether the verified build rain hook is active in this run.
pub fn rain_hook_available() -> bool {
    RAIN_HOOK.load(Ordering::Relaxed)
}

fn flicker_note(def: &Setting, pick: Pick, tree_tessellation_allowed: bool) -> Option<&'static str> {
    (def.key == "tree_tessellation_enabled"
        && tree_tessellation_allowed
        && pick.is_some_and(|i| def.choices[i].value != 0.0))
    .then_some(
        "tree_tessellation_enabled = on: known to make foliage and ferns flicker; set it to off unless you need it (kept on by LARP_ALLOW_TREE_TESSELLATION=1)",
    )
}

fn parse_allow_tree_tessellation(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

fn tree_tessellation_allowed() -> bool {
    static ALLOWED: OnceLock<bool> = OnceLock::new();
    *ALLOWED.get_or_init(|| {
        parse_allow_tree_tessellation(std::env::var("LARP_ALLOW_TREE_TESSELLATION").ok().as_deref())
    })
}

fn tree_tessellation_overridden(explicit: Option<f64>, allowed: bool) -> bool {
    !allowed && explicit.is_some_and(|v| v != 0.0)
}

fn effective_block_value(
    key: &str,
    explicit: Option<f64>,
    external_upscaler_active: bool,
    keep_taa: bool,
    title: Option<f64>,
    tree_tessellation_allowed: bool,
) -> Option<f64> {
    if key == "tree_tessellation_enabled" && explicit.is_none() {
        static NOTE: std::sync::Once = std::sync::Once::new();
        NOTE.call_once(|| println!(
            "settings       tree_tessellation_enabled defaulted to off (can cause flickering trees; set LARP_ALLOW_TREE_TESSELLATION=1 and tree_tessellation_enabled = on to enable)"
        ));
        return Some(0.0);
    }
    if key == "tree_tessellation_enabled" && tree_tessellation_overridden(explicit, tree_tessellation_allowed) {
        static OVERRIDE: std::sync::Once = std::sync::Once::new();
        OVERRIDE.call_once(|| tracing::info!(
            "settings: tree_tessellation_enabled = on overridden to off (makes foliage and ferns flicker); set LARP_ALLOW_TREE_TESSELLATION=1 to keep it on"
        ));
        return Some(0.0);
    }
    if key == "taa" && external_upscaler_active && keep_taa && explicit == Some(0.0) {
        static OVERRIDE: std::sync::Once = std::sync::Once::new();
        OVERRIDE.call_once(|| {
            tracing::warn!(
                "settings: ignoring taa = 0 while an external temporal upscaler is active (zeroes camera jitter); set LARP_BYPASS_GAME_TAA=1 to force taa = 0"
            );
        });
        return floor(key, None, title);
    }
    if explicit.is_some() {
        return floor(key, explicit, title);
    }
    if key == "taa" && external_upscaler_active && !keep_taa {
        return Some(0.0);
    }
    floor(key, None, title)
}

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn boot_upscaler() -> Option<u32> {
    let state = state();
    let opt = state.as_ref()?.opts.iter().find(|o| o.def.target == Target::Upscaler)?;
    opt.written().map(|v| v as u32)
}

fn output_size_alias(text: &str) -> &str {
    let t = text.trim();
    if t.eq_ignore_ascii_case("4k") || t.eq_ignore_ascii_case("2160p") {
        "3840x2160"
    } else if t.eq_ignore_ascii_case("1440p") {
        "2560x1440"
    } else if t.eq_ignore_ascii_case("1080p") {
        "1920x1080"
    } else if t.eq_ignore_ascii_case("936p") {
        "1664x936"
    } else if t.eq_ignore_ascii_case("720p") {
        "1280x720"
    } else {
        t
    }
}

/// The choice of `s` whose text is `value` (any case) or whose number it
/// is; `Some(None)` for `default`, `None` if it is neither.
fn parse(s: &Setting, value: &str) -> Option<Pick> {
    let value = value.trim();
    if value.is_empty() || value.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return None;
    }
    if value.eq_ignore_ascii_case("default") || (s.key == "resolution" && value.eq_ignore_ascii_case("match_monitor")) {
        return Some(None);
    }
    let lookup = if matches!(s.target, Target::OutputSize { .. }) {
        output_size_alias(value)
    } else if s.key == "bvh_quality" && value.eq_ignore_ascii_case("ultra_plus") {
        "ultra+"
    } else {
        value
    };
    if let Some(i) = s
        .choices
        .iter()
        .position(|c| c.text.eq_ignore_ascii_case(lookup))
    {
        return Some(Some(i));
    }
    let n = value.parse::<f64>().ok().filter(|n| n.is_finite())?;
    s.choices
        .iter()
        .position(|c| !(s.key == "frame_rate" && c.text == "unlimited") && (c.value - n).abs() < 1e-4)
        .map(Some)
}

/// The environment's value for `s`, if a variable fixes it.
fn env(s: &Setting) -> Option<(String, f64)> {
    let var = s.env?;
    let text = if matches!(s.target, Target::OutputSize { .. }) {
        ["LARP_NATIVE_OUTPUT", "LARP_NATIVE_SIZE", var]
            .into_iter()
            .find_map(|name| (!extra::is_set_by_menu(name)).then(|| std::env::var(name).ok()).flatten())?
    } else {
        if extra::is_set_by_menu(var) {
            return None;
        }
        match std::env::var(var) {
            Ok(text) => text,
            Err(_) if s.target == Target::FrameGenerator => {
                generator_of_backend(std::env::var("LARP_FG_BACKEND").ok().as_deref())?.to_owned()
            }
            Err(_) => return None,
        }
    };
    match env_value(s, &text) {
        Some(v) => Some((text.trim().to_owned(), v)),
        None => {
            tracing::warn!("settings: {var}={text} is not a value this option takes, not used");
            None
        }
    }
}

fn generator_of_backend(backend: Option<&str>) -> Option<&'static str> {
    match backend.map(|b| b.trim().to_ascii_lowercase()).as_deref() {
        Some("xess") => Some("xess"),
        Some("fsr") => Some("fsr"),
        Some("mvfg") => Some("mvfg"),
        _ => None,
    }
}

fn reflex_alias(text: &str) -> &str {
    let t = text.trim();
    if t.eq_ignore_ascii_case("reflex") || t.eq_ignore_ascii_case("frame_warp") {
        "on"
    } else if t.eq_ignore_ascii_case("reflex_boost") {
        "boost"
    } else {
        t
    }
}

pub fn env_value(s: &Setting, text: &str) -> Option<f64> {
    match s.target {
        // One of the option's own values, by its text (as `settings.ini`
        // takes it), or a part of the output's size.
        Target::UpscalerScale | Target::RrScale => {
            let t = text.trim();
            s.choices
                .iter()
                .find(|c| c.text.eq_ignore_ascii_case(t))
                .map(|c| c.value)
                .or_else(|| t.parse::<f64>().ok().filter(|v| (0.33..=1.0).contains(v)))
        }
        Target::Field { .. } => {
            let t = text.trim();
            if s.key == "frame_rate" && (t == "0" || t.eq_ignore_ascii_case("unlimited")) {
                Some(1000.0)
            } else {
                t.parse::<u32>()
                    .ok()
                    .filter(|r| (1..=1000).contains(r))
                    .map(f64::from)
            }
        }
        // One of the option's own values, by its text, or its number; off
        // (`off` or `0`) also leaves the title's upscaler unhooked
        // (`larp_gpu::dlss::wanted`).
        Target::Upscaler | Target::FrameGenerator => match text.trim() {
            "0" if s.target == Target::Upscaler => Some(0.0),
            "1" => Some(1.0),
            "2" => Some(2.0),
            "3" => Some(3.0),
            "4" => Some(4.0),
            "5" => Some(5.0),
            t => s.choices.iter().find(|c| c.text.eq_ignore_ascii_case(t)).map(|c| c.value),
        },
        Target::RrPreset => match text.trim().to_ascii_lowercase().as_str() {
            "auto" | "default" | "0" => Some(0.0),
            "d" | "4" => Some(4.0),
            "e" | "5" => Some(5.0),
            "f" | "6" => Some(6.0),
            _ => None,
        },
        // A strength from 0 to 1, or off.
        Target::Sharpening => match text.trim() {
            t if t.eq_ignore_ascii_case("off") => Some(0.0),
            t => t.parse::<f64>().ok().filter(|v| (0.0..=1.0).contains(v)),
        },
        Target::Exposure => match text.trim() {
            t if t.eq_ignore_ascii_case("off") => Some(0.0),
            t => t.parse::<f64>().ok().filter(|v| (-2.0..=2.0).contains(v)),
        },
        Target::TextureBias => match text.trim() {
            t if ["auto", "nvidia", "nyquist", "soft"].iter().any(|curve| t.eq_ignore_ascii_case(curve)) => Some(-1.0),
            t => t.parse::<f64>().ok().filter(|v| v.is_finite() && (0.0..=2.0).contains(v)),
        },
        Target::HdrTonemap { field: 0 } => {
            let t = text.trim().to_ascii_lowercase();
            if t == "off" {
                Some(-1.0)
            } else {
                larp_gpu::tonemap::tone_mapper_of(&t)
                    .map(f64::from)
                    .or_else(|| t.parse::<f64>().ok().filter(|v| (-1.0..=6.0).contains(v)))
            }
        }
        Target::HdrTonemap { field: 1 } => match text.trim() {
            t if t.eq_ignore_ascii_case("display") || t == "0" => Some(0.0),
            t => t.parse::<f64>().ok().filter(|v| v.is_finite() && (0.0..=10000.0).contains(v)),
        },
        Target::HdrTonemap { field: 2 } => text.trim().parse::<f64>().ok().filter(|v| (80.0..=500.0).contains(v)),
        Target::HdrTonemap { field: 4 } => text.trim().parse::<f64>().ok().filter(|v| v.is_finite() && (0.05..=8.0).contains(v)),
        Target::HdrTonemap { field: 10 | 11 | 12 | 20 | 21 | 22 } => {
            text.trim().parse::<f64>().ok().filter(|v| v.is_finite() && (0.0..=1.0).contains(v))
        }
        Target::HdrTonemap { field: 13 | 14 } => {
            text.trim().parse::<f64>().ok().filter(|v| v.is_finite() && (0.0..=2.0).contains(v))
        }
        Target::HdrTonemap { field: 16 } => text.trim().parse::<f64>().ok().filter(|v| (1.0..=500.0).contains(v)),
        Target::HdrTonemap { field: 17 } => match text.trim() {
            "0" => Some(0.0),
            "2.2" | "1" => Some(1.0),
            "2.4" | "2" => Some(2.0),
            _ => None,
        },
        Target::HdrTonemap { field: 18 } => match text.trim() {
            "0" => Some(0.0),
            "1" => Some(1.0),
            "2" => Some(2.0),
            _ => None,
        },
        Target::HdrTonemap { field: 19 | 23 } => match text.trim() {
            "0" => Some(0.0),
            "1" => Some(1.0),
            _ => None,
        },
        Target::HdrTonemap { .. } => text.trim().parse::<f64>().ok().filter(|v| v.is_finite() && (0.0..=4.0).contains(v)),
        Target::VramLimit => match text.trim() {
            t if t.eq_ignore_ascii_case("off") || t == "0" => Some(0.0),
            t => t
                .trim_end_matches('%')
                .trim()
                .parse::<f64>()
                .ok()
                .filter(|v| (50.0..=95.0).contains(v)),
        },
        // One of the option's own values, by its text.
        Target::HudPlacement | Target::HudScale => s.choices.iter().find(|c| c.text.eq_ignore_ascii_case(text.trim())).map(|c| c.value),
        Target::Reflex => s.choices.iter().find(|c| c.text.eq_ignore_ascii_case(reflex_alias(text))).map(|c| c.value),
        // The same, or the variable's numbers: 0 none, 1 or 2 one picture
        // to each frame, 3 two, 4 three, 5 four, 6 five.
        Target::FrameGeneration => match text.trim() {
            "0" => Some(0.0),
            "1" | "2" => Some(1.0),
            "3" => Some(2.0),
            "4" => Some(3.0),
            "5" => Some(4.0),
            "6" => Some(5.0),
            t => s.choices.iter().find(|c| c.text.eq_ignore_ascii_case(t)).map(|c| c.value),
        },
        // One of the title's sizes, by its text (`2560x1440`) or shorthand (`1440p`).
        Target::OutputSize { .. } => {
            let key = output_size_alias(text);
            s.choices.iter().find(|c| c.text.eq_ignore_ascii_case(key)).map(|c| c.value)
        }
        // The levels down, 0 to 2 (0 or 1 for a switch), or one of the
        // option's own values.
        Target::TextureDetail | Target::FirstPerson => match text.trim() {
            "0" => Some(0.0),
            "1" => Some(1.0),
            "2" if s.target == Target::TextureDetail => Some(2.0),
            t => s.choices.iter().find(|c| c.text.eq_ignore_ascii_case(t)).map(|c| c.value),
        },
        Target::FirstPersonFov => {
            let t = text.trim();
            s.choices.iter().find(|c| c.text.eq_ignore_ascii_case(t)).map(|c| c.value)
        }
        Target::NvapiCvv => match text.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" | "no" => Some(0.0),
            "1" | "on" | "true" | "yes" => Some(1.0),
            _ => None,
        },
        Target::Language => {
            let trimmed = text.trim();
            if trimmed.eq_ignore_ascii_case("auto") || trimmed.eq_ignore_ascii_case("system") {
                Some(-1.0)
            } else {
                larp_core::i18n::language_tag(trimmed)
                    .and_then(|tag| s.choices.iter().find(|c| c.text.eq_ignore_ascii_case(tag)))
                    .map(|c| c.value)
            }
        }
    }
}

pub fn env_numbers(s: &Setting) -> Option<std::ops::RangeInclusive<u32>> {
    match s.target {
        Target::Field { .. } if s.key == "frame_rate" => Some(0..=1000),
        Target::Field { .. } => Some(1..=1000),
        _ => None,
    }
}

pub fn env_takes_every_choice(s: &Setting) -> bool {
    s.env.is_some() && s.choices.iter().all(|c| env_value(s, c.text).is_some_and(|v| (v - c.value).abs() < 1e-4))
}

pub fn env_locks(s: &Setting) -> bool {
    !matches!(s.target, Target::HdrTonemap { .. } | Target::TextureBias)
}

const TESSELLATION: [&str; 3] = ["tessellation", "tree_tessellation_enabled", "water_tessellation_quality"];

pub fn section_of(page: larp_game::settings::Page) -> &'static str {
    file::section(page)
}

pub fn restarts_title(s: &Setting) -> bool {
    TESSELLATION.contains(&s.key) || s.choices.iter().any(|c| c.text == "skodar")
}

fn is_skodar_pick(def: &Setting, pick: Pick) -> bool {
    pick.is_some_and(|i| def.choices.get(i).is_some_and(|c| c.text == "skodar"))
}

fn is_xess_pick(def: &Setting, pick: Pick) -> bool {
    pick.is_some_and(|i| def.choices.get(i).is_some_and(|c| c.text == "xess"))
}

/// Startup application phase for layer options: options that decide how the host
/// device / Streamline interposer is created (`FrameGenerator`, `NvapiCvv`) MUST
/// be applied before any option that touches upscaler/sampler state.
fn startup_apply_rank(target: Target) -> u8 {
    match target {
        Target::FrameGenerator | Target::NvapiCvv => 0,
        _ => 1,
    }
}

fn choice_pick(def: &Setting, value: f64) -> Pick {
    def.choices
        .iter()
        .position(|c| (c.value - value).abs() < 1e-4)
}

/// Seeds a live-editable (`!env_locks`) layer option from its startup environment
/// variable while clearing `o.env` so the option stays editable via F10.
///
/// Precedence:
/// - `Target::TextureBias`: `LARP_TEXTURE_BIAS=auto` (`< 0.0`) is the launcher default
///   and never overwrites a saved `settings.ini` override; any explicit manual offset
///   (`>= 0.0`) overrides `settings.ini` for this run while keeping F10 unlocked.
/// - `Target::HdrTonemap`: `LARP_HDR_*` seeds startup only when `settings.ini` has no
///   saved override (`o.wanted.is_none()`), preserving saved F10 tweaks over launcher defaults.
///
/// Returns the exact startup float when seeded (preserving off-grid numeric env values
/// without quantizing them to `choices`), updating `o.wanted` when an exact choice exists.
fn seed_unlocked_env_value(o: &mut Opt) -> Option<f64> {
    if env_locks(o.def) || o.def.env.is_some_and(extra::fixed_by_user) {
        return None;
    }
    let (_, v) = o.env.take()?;
    match o.def.target {
        Target::TextureBias => {
            if v >= 0.0 {
                o.wanted = choice_pick(o.def, v);
                Some(v)
            } else {
                None
            }
        }
        Target::HdrTonemap { .. } => {
            if o.wanted.is_none() {
                o.wanted = choice_pick(o.def, v);
                Some(v)
            } else {
                None
            }
        }
        _ => None,
    }
}

// A restart is the first point at which the player's saved output dimensions can take effect.
fn use_saved_output(o: &mut Opt, match_monitor: bool) {
    if (match_monitor || o.wanted.is_some()) && !["LARP_RESOLUTION", "LARP_NATIVE_OUTPUT", "LARP_NATIVE_SIZE"]
        .iter().any(|var| extra::fixed_by_user(var)) {
        o.env = None;
    }
}

/// Streamline decides whether to wrap the device and swap chain once. Publish the
/// resolved generator before its multiplier, even when startup probes run before
/// the title settings manager is installed.
pub fn prime_frame_generation() {
    for target in [Target::FrameGenerator, Target::FrameGeneration] {
        let Some(def) = SETTINGS.iter().find(|def| def.target == target) else {
            continue;
        };
        let value = def.env.and_then(|var| std::env::var(var).ok()).or_else(|| {
            if target != Target::FrameGenerator {
                return None;
            }
            generator_of_backend(std::env::var("LARP_FG_BACKEND").ok().as_deref()).map(str::to_owned)
        });
        if let Some(value) = value.and_then(|text| env_value(def, &text)) {
            ours(target, Some(value));
        }
    }
}

fn take_saved(o: &mut Opt, value: &str) -> bool {
    if let Some(pick) = parse(o.def, value) {
        o.wanted = pick;
        return true;
    }
    let exact = matches!(o.def.key, "frame_rate" | "hdr_peak_nits")
        .then(|| env_value(o.def, value))
        .flatten();
    if exact.is_some() {
        o.launch_value = exact;
    }
    exact.is_some()
}

fn startup_frame_rate(opts: &[Opt]) -> Option<u32> {
    opts.iter()
        .find(|o| o.def.key == "frame_rate" && o.env.is_none())
        .and_then(Opt::written)
        .map(|fps| fps.round() as u32)
}

fn hold_resolved_pipeline(opts: &mut [Opt], resolved: impl Fn(&str) -> Option<String>) {
    for o in opts.iter_mut().filter(|o| o.env.is_none()) {
        if let Some(value) = o.def.env.and_then(&resolved).and_then(|text| env_value(o.def, &text)) {
            o.launch_value = Some(value);
        }
    }
}

fn apply_startup_with(opts: &mut [Opt], mut apply: impl FnMut(Target, Option<f64>)) {
    let mut seeded: Vec<Option<f64>> = Vec::with_capacity(opts.len());
    for o in opts.iter_mut() {
        let seed = seed_unlocked_env_value(o);
        o.running = o.wanted;
        seeded.push(seed);
    }
    let mut order: Vec<usize> = (0..opts.len()).collect();
    order.sort_by_key(|&i| startup_apply_rank(opts[i].def.target));
    for i in order {
        let o = &opts[i];
        let value = seeded[i].or_else(|| o.written());
        if o.def.target != Target::Language || value.is_some() {
            apply(o.def.target, value);
        }
    }
}

/// Gives the layer the value of one of its own options that takes effect
/// while the title runs (`None`: its default); nothing for the others.
fn ours(target: Target, value: Option<f64>) {
    use larp_gpu::reflex::{self, Mode};
    match target {
        Target::Reflex => reflex::set(match value {
            Some(0.0) => Mode::Off,
            Some(2.0) => Mode::Boost,
            _ => Mode::On,
        }),
        Target::FrameGeneration => {
            larp_gpu::dlssfg::ask(value.unwrap_or(0.0) as u32);
        }
        Target::Upscaler => larp_gpu::dlss::ask_upscaler(value.map(|v| v as u32)),
        Target::UpscalerScale => larp_gpu::dlss::ask_scale(value.unwrap_or(0.5)),
        Target::RrScale => larp_gpu::dlss::ask_rr_scale(value),
        Target::RrPreset => larp_gpu::dlss::ask_rr_preset(value.map(|v| v.round() as u32)),
        Target::Sharpening => larp_gpu::sharpen::ask(value.unwrap_or(0.0)),
        Target::Exposure => larp_gpu::planes::ask_exposure(value.unwrap_or(0.0)),
        Target::HudPlacement => larp_gpu::hud_layout::ask_placement(value.unwrap_or(0.0)),
        Target::HudScale => larp_gpu::hud_layout::ask_scale(value.unwrap_or(1.0)),
        Target::FrameGenerator => larp_gpu::dlssfg::ask_generator(value.map(|v| v as u32)),
        Target::TextureDetail => larp_gpu::cardmem::ask_texture_drop(value.unwrap_or(0.0) as u32),
        Target::VramLimit => larp_gpu::cardmem::ask_percent(value.unwrap_or(0.0).round() as u32),
        Target::TextureBias => larp_gpu::sampler::set_upscaler_bias(value.map_or(-1.0, |v| v as f32)),
        Target::HdrTonemap { field } => larp_gpu::tonemap::ask(field, value),
        Target::NvapiCvv => larp_gpu::nvapi::ask(value.is_some_and(|v| v >= 0.5)),
        Target::FirstPerson => crate::firstperson::set(value == Some(1.0)),
        Target::FirstPersonFov => set_first_person_fov(value),
        Target::Language => {
            const LANG_TAGS: [&str; 10] =
                ["en", "de", "fr", "pl", "tr", "zh-CN", "zh-TW", "es", "pt-BR", "ru"];
            let tag = match value {
                Some(v) if v >= 0.0 => LANG_TAGS.get(v as usize).copied(),
                _ => None,
            };
            larp_core::i18n::set_language(tag);
        }
        Target::Field { .. } | Target::OutputSize { .. } => {}
    }
}

pub use extra::{record_override, remove_menu_env_on, set_by_menu, shader_heap_is};

/// A row the layer takes at its next start, outside the settings file.
pub struct StartRow {
    pub key: &'static str,
    /// Kept in the menu's own file (else in `controls.ini`).
    pub menu_file: bool,
    pub values: Vec<&'static str>,
    /// The variable or command-line option that goes first.
    pub first: Option<&'static str>,
    pub variable: Option<&'static str>,
    pub default: Option<&'static str>,
    pub live: bool,
    pub kept: bool,
}

/// Every start option of the menu, in its order.
pub fn start_rows() -> Vec<StartRow> {
    extra::STARTS
        .iter()
        .map(|s| StartRow {
            key: s.key,
            menu_file: s.store == extra::Store::Menu,
            values: s.values.iter().map(|v| v.0).collect(),
            first: s.first,
            variable: extra::variable(s),
            default: extra::wire_default(s),
            live: extra::live(s),
            kept: extra::kept(s),
        })
        .collect()
}

/// The menu tab (a message key) that places a settings-file option, or a
/// start option named `+key`; `None` where the layout does not name it.
pub fn layout_tab(key: &str) -> Option<&'static str> {
    layout::layout_tab(key)
}

/// The menu tab of an untested settings-file option.
pub fn untested_tab(key: &str) -> &'static str {
    layout::untested_tab_name(key)
}

/// The menu tab whose "Other" section holds tested options the layout does
/// not name.
pub const OTHER_TAB: &str = layout::OTHER_TAB;

fn menu_path(settings: &Path) -> PathBuf {
    settings.with_file_name("menu_style.ini")
}

/// The menu's own file as key and value.
fn menu_values(settings: &Path) -> std::collections::BTreeMap<String, String> {
    if let Some(lmb_path) = lmb_config::active_path() {
        return lmb_config::LmbDocument::load_file(&lmb_path)
            .map(|doc| lmb_config::read_menu_values(&doc)).unwrap_or_default();
    }
    let text = std::fs::read_to_string(menu_path(settings)).unwrap_or_default();
    text.lines()
        .filter_map(|l| {
            let (k, v) = l.split_once('=')?;
            Some((k.trim().to_owned(), v.trim().to_owned()))
        })
        .filter(|(k, v)| !k.is_empty() && !v.is_empty())
        .collect()
}

/// A value of the menu's own file beside `settings`.
pub fn menu_value(settings: &Path, key: &str) -> Option<String> {
    menu_values(settings).remove(key)
}

/// The settings file's keys that are the layer's own and no option of the
/// menu: `larp run` reads them before the title starts ([`layer_value`]).
pub const LAYER_KEYS: &[&str] = &["pipeline_cache_dir", "keep_graphics_pipelines"];

/// The value of one of the layer's own keys ([`LAYER_KEYS`]) in the
/// settings file at `settings`, as written (its last line); none without
/// the file or the key.
pub fn layer_value(settings: &Path, key: &str) -> Option<String> {
    let text = std::fs::read_to_string(settings).ok()?;
    layer_value_in(&text, key)
}

/// Whether the run starts with Skodar frame generation: `LARP_FRAME_GENERATOR` when it names a generator, else the settings file's `frame_generator`, without frame warp.
pub fn skodar_at_start(settings: &Path) -> bool {
    let env = std::env::var("LARP_FRAME_GENERATOR").ok();
    if let Some(lmb_path) = lmb_config::active_path() {
        if let Ok(doc) = lmb_config::LmbDocument::load_file(&lmb_path) {
            let chosen = env.as_deref().map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned).or_else(|| {
                doc.get_str("graphics", "frame_generator")
            });
            return chosen.is_some_and(|v| v.eq_ignore_ascii_case("skodar") || v == "5")
                && !larp_gpu::framewarp::wanted();
        }
    }
    let text = std::fs::read_to_string(settings).unwrap_or_default();
    skodar_chosen_in(env.as_deref(), &text) && !larp_gpu::framewarp::wanted()
}

fn skodar_chosen_in(env: Option<&str>, text: &str) -> bool {
    let Some(def) = SETTINGS.iter().find(|s| s.target == Target::FrameGenerator) else {
        return false;
    };
    let value = env.and_then(|t| env_value(def, t)).or_else(|| {
        file::File::parse(text)
            .entries()
            .filter(|e| e.key == def.key)
            .filter_map(|e| parse(def, e.value))
            .last()
            .flatten()
            .map(|i| def.choices[i].value)
    });
    value.is_some_and(|v| def.choices.iter().any(|c| c.text == "skodar" && c.value == v))
}

fn layer_value_in(text: &str, key: &str) -> Option<String> {
    let file = file::File::parse(text);
    let mut value = None;
    for e in file.entries() {
        if e.key == key {
            value = Some(e.value.to_owned());
        }
    }
    value
}

#[cfg(test)]
mod layer_tests {
    use super::{LAYER_KEYS, SETTINGS, file, layer_value_in, skodar_chosen_in};

    #[test]
    fn skodar_at_start_follows_the_generator_variable_then_the_files_last_valid_line() {
        let skodar = "[picture]\nframe_generator = skodar\n";
        assert!(skodar_chosen_in(None, skodar));
        assert!(skodar_chosen_in(Some("skodar"), ""));
        assert!(skodar_chosen_in(Some("5"), "frame_generator = dlss\n"));
        assert!(!skodar_chosen_in(Some("dlss"), skodar));
        assert!(skodar_chosen_in(Some("nonsense"), skodar));
        assert!(skodar_chosen_in(None, "frame_generator = skodar\nframe_generator = nonsense\n"));
        assert!(!skodar_chosen_in(None, "frame_generator = skodar\nframe_generator = default\n"));
        assert!(!skodar_chosen_in(None, "frame_generator = fsr\n"));
        assert!(!skodar_chosen_in(None, ""));
        assert!(!skodar_chosen_in(None, &file::default_text()));
    }

    #[test]
    fn a_layer_key_is_read_as_written_whatever_its_section() {
        let text = "[picture]\nresolution = default\n\n[layer]\npipeline_cache_dir = D:\\larp cache\\pipelines ; mine\n";
        assert_eq!(layer_value_in(text, "pipeline_cache_dir").as_deref(), Some(r"D:\larp cache\pipelines"));
    }

    #[test]
    fn the_last_line_of_a_layer_key_counts_and_a_missing_key_is_none() {
        let text = "pipeline_cache_dir = D:\\a\npipeline_cache_dir = default\n";
        assert_eq!(layer_value_in(text, "pipeline_cache_dir").as_deref(), Some("default"));
        assert_eq!(layer_value_in("[picture]\n", "pipeline_cache_dir"), None);
    }

    #[test]
    fn layer_keys_are_no_menu_options_and_the_default_file_has_each() {
        let text = file::default_text();
        for key in LAYER_KEYS {
            assert!(SETTINGS.iter().all(|s| s.key != *key), "{key} is also an option");
            assert_eq!(layer_value_in(&text, key).as_deref(), Some("default"), "{key}");
        }
    }
}

/// The console chosen in the settings menu for the next start: true for
/// Series S, false for Series X, none if not chosen.
pub fn chosen_console(settings: &Path) -> Option<bool> {
    match menu_value(settings, "console")?.as_str() {
        "series-s" => Some(true),
        "series-x" => Some(false),
        _ => None,
    }
}

static CONSOLE_FROM_COMMAND_LINE: AtomicBool = AtomicBool::new(false);

/// Whether the command line chose the console (the menu's choice is then
/// not used).
pub fn console_from_command_line(given: bool) {
    CONSOLE_FROM_COMMAND_LINE.store(given, Ordering::Relaxed);
}

/// Writes the file's text, through a new file put in its place.
fn save(path: &Path, text: &str) -> std::io::Result<()> {
    let new = path.with_extension("ini.new");
    std::fs::write(&new, text)?;
    std::fs::rename(&new, path)
}

/// Reads the settings file at `path`, writing it with its defaults first
/// if there is none, and says in the log what it changes. Call before the
/// title runs.
/// Returns the explicitly requested output resolution `(width, height)` from
/// `LARP_RESOLUTION` or `settings.ini`, or `None` when left at default.
static MATCH_MONITOR_RESOLUTION: std::sync::OnceLock<(u32, u32)> = std::sync::OnceLock::new();

/// Records the clamped physical monitor resolution resolved at startup for
/// `display.resolution = "match_monitor"` (or unset), without locking F10 or
/// overwriting `"match_monitor"` in `lmb.toml`.
pub fn set_match_monitor_resolution(res: (u32, u32)) {
    if res.0 > 0 && res.1 > 0 {
        let _ = MATCH_MONITOR_RESOLUTION.set(res);
    }
}

/// Returns the startup-resolved `match_monitor` resolution, if any.
pub fn match_monitor_resolution() -> Option<(u32, u32)> {
    MATCH_MONITOR_RESOLUTION.get().copied()
}

/// Returns the explicitly requested output resolution (`LARP_RESOLUTION` / saved choice),
/// falling back to the startup-resolved `match_monitor` size.
pub fn effective_resolution() -> Option<(u32, u32)> {
    requested_resolution().or_else(match_monitor_resolution)
}

#[cfg(any(windows, test))]
fn use_vi_plugin(setting: Option<&str>, known: bool) -> bool {
    match setting.map(str::trim) {
        None | Some("" | "auto") => known,
        Some("1" | "on" | "true") => true,
        _ => false,
    }
}

/// Resolve after launcher settings, before the game or its optional modules start.
#[cfg(windows)]
pub fn configure_external_ultrawide(exe: Option<&std::path::Path>) {
    let setting = std::env::var("LARP_EXTERNAL_ULTRAWIDE").ok();
    let known = exe.and_then(|p| p.parent())
        .is_some_and(|dir| larp_gpu::dxgi::recognized_vi_plugin(&dir.join("dxgi.dll")));
    let selected = use_vi_plugin(setting.as_deref(), known);
    // SAFETY: Windows supports process environment updates. Nothing is persisted.
    unsafe {
        std::env::set_var("LARP_EXTERNAL_ULTRAWIDE", if selected { "1" } else { "0" });
        if selected && std::env::var_os("LARP_UW_KEEP_UPSCALER_ROUTE").is_none() {
            std::env::set_var("LARP_UW_KEEP_UPSCALER_ROUTE", "1");
        }
    }
    tracing::info!(known, selected, "LMB_NATIVE_UW");
}

/// Give the external ultrawide plugin both the output size and HUD.
pub fn external_ultrawide() -> bool {
    cfg!(windows) && std::env::var("LARP_EXTERNAL_ULTRAWIDE").as_deref() == Ok("1")
}

pub fn requested_resolution() -> Option<(u32, u32)> {
    let guard = state();
    let s = guard.as_ref()?;
    for o in &s.opts {
        if matches!(o.def.target, Target::OutputSize { .. }) {
            let val = o.written();
            if let Some(v) = val {
                return Some(size_of(v));
            }
        }
    }
    None
}

pub fn load(path: PathBuf) {
    let lmb_active = lmb_config::active_path();
    let mut opts: Vec<Opt> = SETTINGS
        .iter()
        .map(|def| Opt {
            def,
            wanted: None,
            running: None,
            launch_value: None,
            queued: None,
            title: None,
            env: env(def),
        })
        .collect();
    let mut dof_from_file: Option<bool> = None;
    let mut rain_fix_from_file: Option<bool> = None;
    let mut match_monitor = false;
    let mut preset_from_file: Option<overlay::Preset> = None;
    let (file, display_path) = if let Some(lmb_path) = lmb_active {
        let doc = match lmb_config::LmbDocument::load_file(&lmb_path) {
            Ok(d) => d,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => lmb_config::LmbDocument::new(),
            Err(e) => {
                tracing::warn!("settings: {} not read ({e}), the defaults are used", lmb_path.display());
                lmb_config::LmbDocument::new()
            }
        };
        match_monitor = doc.get_str("display", "resolution").is_some_and(|v| v.trim().eq_ignore_ascii_case("match_monitor"));
        if let Some(dof) = doc.get_bool("graphics", "depth_of_field") {
            dof_from_file = Some(dof);
        }
        if let Some(rain) = doc.get_bool("graphics", "rain_fix") {
            rain_fix_from_file = Some(rain);
        }
        preset_from_file = Some(overlay::Preset::read(&doc));
        for (key, value) in lmb_config::read_game_settings(&doc) {
            let Some(o) = opts.iter_mut().find(|o| o.def.key == key) else {
                tracing::warn!("settings: {}: unknown key `{key}`, ignored", lmb_path.display());
                continue;
            };
            if !take_saved(o, &value) {
                tracing::warn!(
                    "settings: {}: `{value}` is not a value of {key} ({}), ignored",
                    lmb_path.display(),
                    file::values(o.def)
                );
            }
        }
        // Unified vignette restore: if [graphics] vignette = true, never lose to a stale 0.00 hdr_vignette.
        if doc.get_bool("graphics", "vignette") == Some(true) {
            if let Some(v) = opts.iter_mut().find(|o| o.def.key == "hdr_vignette") {
                if v.wanted.is_some_and(|i| v.def.choices[i].value == 0.0) {
                    v.wanted = None;
                }
            }
        }
        (file::File::parse(""), lmb_path)
    } else {
        let text = match std::fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let text = file::default_text();
                match save(&path, &text) {
                    Ok(()) => println!(
                        "settings       {} written with its defaults",
                        path.display()
                    ),
                    Err(e) => tracing::warn!(
                        "settings: {} not written ({e}), the defaults are used",
                        path.display()
                    ),
                }
                text
            }
            Err(e) => {
                tracing::warn!(
                    "settings: {} not read ({e}), the defaults are used",
                    path.display()
                );
                String::new()
            }
        };
        let file = file::File::parse(&text);
        for line in file.strays() {
            tracing::warn!(
                "settings: {} line {line}: not a `key = value` line, ignored",
                path.display()
            );
        }
        for e in file.entries() {
            // Read by `larp run` before the title starts.
            if LAYER_KEYS.contains(&e.key) {
                continue;
            }
            if e.key.eq_ignore_ascii_case("depth_of_field") {
                match parse_dof_value(e.value) {
                    Some(on) => dof_from_file = Some(on),
                    None => tracing::warn!(
                        "settings: {} line {}: `{}` is not a value of depth_of_field (on, off), ignored",
                        path.display(),
                        e.line,
                        e.value,
                    ),
                }
                continue;
            }
            if e.key.eq_ignore_ascii_case("rain_fix") {
                match parse_dof_value(e.value) {
                    Some(on) => rain_fix_from_file = Some(on),
                    None => tracing::warn!(
                        "settings: {} line {}: `{}` is not a value of rain_fix (on, off), ignored",
                        path.display(),
                        e.line,
                        e.value,
                    ),
                }
                continue;
            }
            let Some(o) = opts.iter_mut().find(|o| o.def.key == e.key) else {
                tracing::warn!(
                    "settings: {} line {}: unknown key `{}`, ignored",
                    path.display(),
                    e.line,
                    e.key
                );
                continue;
            };
            if o.def.key == "resolution" { match_monitor = e.value.trim().eq_ignore_ascii_case("match_monitor"); }
            match parse(o.def, e.value) {
                Some(pick) => o.wanted = pick,
                None => tracing::warn!(
                    "settings: {} line {}: `{}` is not a value of {} ({}), ignored",
                    path.display(),
                    e.line,
                    e.value,
                    e.key,
                    file::values(o.def)
                ),
            }
        }
        (file, path.clone())
    };
    if let Some(note) = opts.iter().find_map(|o| flicker_note(o.def, o.wanted, tree_tessellation_allowed())) {
        tracing::warn!("settings: {} {note}", display_path.display());
        larp_gpu::bug_bundle::note_setting(note.to_owned());
    }
    if larp_gpu::tonemap::vignette_off()
        && let Some(vignette) = opts.iter_mut().find(|o| o.def.key == "hdr_vignette")
    {
        vignette.wanted = None;
        vignette.env = None;
    }
    let dof_initial = std::env::var("LARP_DOF")
        .ok()
        .as_deref()
        .and_then(parse_dof_value)
        .or_else(|| menu_value(&path, "depth_of_field").as_deref().and_then(parse_dof_value))
        .or(dof_from_file)
        .unwrap_or(true);
    set_dof_enabled(dof_initial);
    let rain_fix_initial = std::env::var("LARP_RAIN_FIX")
        .ok()
        .as_deref()
        .and_then(parse_dof_value)
        .or_else(|| menu_value(&path, "rain_fix").as_deref().and_then(parse_dof_value))
        .or(rain_fix_from_file)
        .unwrap_or(true);
    set_rain_fix_enabled(rain_fix_initial);
    if std::env::var_os("LARP_MIXED_INPUT").is_none()
        && let Some(on) = menu_value(&path, "mixed_input").as_deref().and_then(parse_dof_value)
    {
        crate::modules::gameinput::set_mixed_input_enabled(on);
    }
    if let Some(output) = opts.iter_mut().find(|o| o.def.key == "resolution") {
        use_saved_output(output, match_monitor);
    }
    hold_resolved_pipeline(&mut opts, boot::pipeline_value);
    apply_startup_with(&mut opts, ours);
    if let Some(fps) = startup_frame_rate(&opts) {
        // A saved cap applies before the first title interval request. Keep it
        // editable in F10 by leaving the environment unset.
        larp_gpu::frame::apply_startup_fps(Some(fps));
    }
    let set: Vec<String> = opts
        .iter()
        .filter(|o| o.wanted.is_some())
        .map(|o| format!("{}={}", o.def.key, o.text(o.wanted)))
        .collect();
    let seeds: Vec<String> = opts
        .iter()
        .filter_map(|o| {
            o.env
                .as_ref()
                .map(|(t, _)| format!("{}={t} ({})", o.def.key, o.def.env.unwrap_or_default()))
        })
        .collect();
    println!(
        "settings       {}: {}{}",
        display_path.display(),
        if set.is_empty() {
            "every option at default (the title's own values)".to_owned()
        } else {
            format!(
                "{} of {} options set: {}",
                set.len(),
                opts.len(),
                set.join(", ")
            )
        },
        if seeds.is_empty() {
            String::new()
        } else {
            format!("; seeded by the environment: {}", seeds.join(", "))
        }
    );
    for o in opts.iter().filter(|o| matches!(o.def.target, Target::OutputSize { .. })) {
        if let Some(value) = o.written() {
            let (width, height) = size_of(value);
            larp_gpu::set_present_size(width, height);
        }
        let given = match (&o.env, o.running) {
            (Some((_, v)), _) => format!("{} from {}", o.number(*v), o.def.env.unwrap_or_default()),
            (None, Some(i)) => format!("{} from {}", o.def.choices[i].text, display_path.display()),
            (None, None) => "the title's own, its saved setting".to_owned(),
        };
        println!("resolution     the title's output size this run: {given}");
    }
    larp_gpu::bug_bundle::set_settings_file(path.clone());
    larp_gpu::bug_bundle::set_save_guard(crate::modules::xgamesave::with_saves_locked);
    *state() = Some(State {
        path,
        file,
        opts,
        store: store::Store::at_start().with_preset(preset_from_file),
        manager: None,
        live: false,
        applied: false,
    });
    inbox::start_if_configured();
    larp_gpu::on_alt_enter(alt_enter_switched);
}

/// Alt+Enter switched the window, on the window's thread (`larp_gpu::on_alt_enter`).
fn alt_enter_switched(borderless: bool) {
    if let Some(s) = state().as_mut() {
        extra::alt_enter_switched(s, borderless);
    }
}

/// The title's settings manager is hooked: its apply always, its update's
/// condition if `live` (else every change waits for the next start).
pub fn hooked(manager: &'static SettingsManager, live: bool) {
    APPLIED.store(true, Ordering::Relaxed);
    LIVE.store(live, Ordering::Relaxed);
    if let Some(s) = state().as_mut() {
        s.manager = Some(manager);
        s.live = live;
    }
    #[cfg(feature = "diagnostics")]
    if live {
        let _ = count::TABLE.set(manager);
        larp_gpu::on_report(count::report);
    }
}

/// Whether the title's settings manager update condition is hooked (live changes + per-frame hold).
pub fn live() -> bool {
    LIVE.load(Ordering::Relaxed)
}

/// Whether the title's settings apply is hooked, so the layer's settings floors reach the title.
pub fn applied() -> bool {
    APPLIED.load(Ordering::Relaxed)
}

/// Registers the address of the title's world LOD scale global (`larp_game::hooks::LodScale`).
pub fn lod_scale_at(at: usize) {
    LOD_SCALE_AT.store(at, Ordering::Relaxed);
}

fn lod_default() -> Option<f64> {
    let v = std::env::var("LARP_LOD_SCALE_DEFAULT")
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0 && *v <= 8.0)
        .unwrap_or(1.0);
    (v != 1.0).then_some(v)
}

fn lod_want(want: Option<f64>) {
    LOD_WANT.store(want.map_or(0, |v| (v as f32).to_bits()), Ordering::Relaxed);
}

fn lod_hold(want: u32, at: usize) -> Option<u32> {
    if want == 0 || at == 0 {
        return None;
    }
    // SAFETY: mapped title global at `at` (f32 read/written as u32 bits).
    let was = unsafe { (at as *const u32).read_volatile() };
    if was == want {
        return None;
    }
    // SAFETY: same width and alignment as the title's own store.
    unsafe { (at as *mut u32).write_volatile(want) };
    Some(was)
}

fn lod_say(said: &AtomicU8) -> bool {
    let n = said.load(Ordering::Relaxed);
    if n >= 16 {
        return false;
    }
    said.store(n + 1, Ordering::Relaxed);
    true
}

/// Restores the requested `lod_scale` whenever the title overwrites it back to 1.0 (+0x1df504d) or
/// 0.0 (+0x5c7c855). Called every frame from `asking()` (or a fallback thread if not live).
pub fn lod_scale_once() {
    let want = LOD_WANT.load(Ordering::Relaxed);
    let Some(was) = lod_hold(want, LOD_SCALE_AT.load(Ordering::Relaxed)) else {
        return;
    };
    if lod_say(&LOD_SAID) {
        tracing::info!(
            "settings: world lod_scale restored to {} (title overwrote with {})",
            f32::from_bits(want),
            f32::from_bits(was)
        );
    }
}

/// Diagnostics: what the hooks of the manager's update and of its condition
/// saw since the last report, so a run's log says whether a change made in
/// the menu was given, held by a flag of the manager ([`asking`] gives
/// nothing while either is set), and committed by an update.
#[cfg(feature = "diagnostics")]
mod count {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use larp_game::hooks::SettingsManager;

    /// The manager's offsets, read at every entry without the state's lock.
    pub(super) static TABLE: OnceLock<&'static SettingsManager> = OnceLock::new();
    /// Updates entered, and times the update's condition was asked.
    static CALLS: AtomicU64 = AtomicU64::new(0);
    static ASKED: AtomicU64 = AtomicU64::new(0);
    /// Of them, with the pending flag set and with the restart flag set at
    /// entry, whether or not a change of ours waited.
    static PENDING: AtomicU64 = AtomicU64::new(0);
    static RESTART: AtomicU64 = AtomicU64::new(0);
    /// Of them, with a change of ours waiting, and of those held by a flag.
    static WAITING: AtomicU64 = AtomicU64::new(0);
    static HELD: AtomicU64 = AtomicU64::new(0);
    /// Sets of ours given, and of those the title took as no change.
    static GIVEN: AtomicU64 = AtomicU64::new(0);
    static UNCHANGED: AtomicU64 = AtomicU64::new(0);

    /// At the update's entry.
    ///
    /// # Safety
    /// As [`super::updating`].
    pub(super) unsafe fn entered(manager: usize) {
        CALLS.fetch_add(1, Relaxed);
        let Some(m) = TABLE.get() else { return };
        // SAFETY: the manager's flag bytes (the caller; offsets of the table).
        let (pending, restart) = unsafe {
            (
                ((manager + m.pending_flag_at) as *const u8).read() != 0,
                ((manager + m.restart_flag_at) as *const u8).read() != 0,
            )
        };
        PENDING.fetch_add(u64::from(pending), Relaxed);
        RESTART.fetch_add(u64::from(restart), Relaxed);
    }

    pub(super) fn asked() {
        ASKED.fetch_add(1, Relaxed);
    }

    pub(super) fn waiting() {
        WAITING.fetch_add(1, Relaxed);
    }

    pub(super) fn held() {
        HELD.fetch_add(1, Relaxed);
    }

    pub(super) fn given(changed: bool) {
        GIVEN.fetch_add(1, Relaxed);
        UNCHANGED.fetch_add(u64::from(!changed), Relaxed);
    }

    /// The report's line: when the update ran or a change of ours waits.
    pub(super) fn report() {
        let take = |c: &AtomicU64| c.swap(0, Relaxed);
        let (calls, asked) = (take(&CALLS), take(&ASKED));
        let (pending, restart) = (take(&PENDING), take(&RESTART));
        let (waiting, held) = (take(&WAITING), take(&HELD));
        let (given, unchanged) = (take(&GIVEN), take(&UNCHANGED));
        let queued = super::QUEUED.load(Relaxed);
        if calls == 0 && given == 0 && !queued {
            return;
        }
        tracing::debug!(
            "settings manager's update since the last report: {calls} calls, at entry the pending flag set in \
             {pending} and the restart flag in {restart}; its condition asked {asked} times, {waiting} with a \
             change of ours waiting, {held} of them held by a flag; {given} sets given ({unchanged} taken as no \
             change); a change of ours waiting now: {}",
            if queued { "yes" } else { "no" }
        );
    }
}

/// Writes a saved raw engine value into a settings block; false for a field kind it cannot hold.
///
/// # Safety
/// As [`write`].
unsafe fn stamp_raw(block: *mut u8, stamp: &boot::RawStamp) -> bool {
    use larp_settings_core::registry::BlockKind;
    let kind = match stamp.kind {
        BlockKind::Bool => Kind::Bool,
        BlockKind::U32 => Kind::U32,
        BlockKind::I32 => Kind::I32,
        BlockKind::F32 => Kind::F32,
        BlockKind::Resolution => return false,
    };
    unsafe { write(block, stamp.at, kind, stamp.value) };
    true
}

/// Reads a field of a settings block.
///
/// # Safety
/// `block` must be a settings block of [`BLOCK_SIZE`] bytes.
fn kind_width(kind: Kind) -> usize {
    match kind {
        Kind::Bool => 1,
        Kind::U32 | Kind::I32 | Kind::F32 => 4,
    }
}

unsafe fn read(block: *const u8, at: usize, kind: Kind) -> f64 {
    if block.is_null() || at.checked_add(kind_width(kind)).is_none_or(|end| end > BLOCK_SIZE) {
        return 0.0;
    }
    // SAFETY: inside the block, bounds-checked above.
    unsafe {
        let p = block.add(at);
        match kind {
            Kind::Bool => f64::from(p.read()),
            Kind::U32 => f64::from(p.cast::<u32>().read_unaligned()),
            Kind::I32 => f64::from(p.cast::<i32>().read_unaligned()),
            Kind::F32 => f64::from(p.cast::<f32>().read_unaligned()),
        }
    }
}

/// Writes a field of a settings block, rejecting non-finite numbers and out-of-bounds offsets.
///
/// # Safety
/// As [`read`], and the block writable.
unsafe fn write(block: *mut u8, at: usize, kind: Kind, v: f64) {
    if block.is_null()
        || !v.is_finite()
        || at.checked_add(kind_width(kind)).is_none_or(|end| end > BLOCK_SIZE)
    {
        return;
    }
    // SAFETY: inside the block, bounds-checked above.
    unsafe {
        let p = block.add(at);
        match kind {
            Kind::Bool => p.write(u8::from(v != 0.0)),
            Kind::U32 => p.cast::<u32>().write_unaligned(v.clamp(0.0, f64::from(u32::MAX)) as u32),
            Kind::I32 => p.cast::<i32>().write_unaligned(v.clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32),
            Kind::F32 => {
                let f = v as f32;
                if f.is_finite() {
                    p.cast::<f32>().write_unaligned(f);
                }
            }
        }
    }
}

/// The value an option has in a settings block; `None` for one of the
/// layer's own options.
///
/// # Safety
/// As [`read`].
unsafe fn get(block: *const u8, target: Target) -> Option<f64> {
    // SAFETY: the caller's block; the offsets lie inside it (the table).
    unsafe {
        match target {
            Target::Field { at, kind } => Some(read(block, at, kind)),
            Target::OutputSize { width_at, height_at } => Some(size(
                read(block, width_at, Kind::U32) as u32,
                read(block, height_at, Kind::U32) as u32,
            )),
            Target::UpscalerScale
            | Target::RrScale
            | Target::RrPreset
            | Target::Reflex
            | Target::Upscaler
            | Target::Sharpening
            | Target::HudPlacement
            | Target::HudScale
            | Target::Exposure
            | Target::FrameGeneration
            | Target::FrameGenerator
            | Target::TextureDetail
            | Target::VramLimit
            | Target::TextureBias
            | Target::HdrTonemap { .. }
            | Target::NvapiCvv
            | Target::FirstPerson
            | Target::FirstPersonFov
            | Target::Language => None,
        }
    }
}

/// Puts an option's value into a settings block; nothing for one of the
/// layer's own options.
///
/// # Safety
/// As [`write`].
unsafe fn put(block: *mut u8, target: Target, v: f64) {
    // SAFETY: the caller's block; the offsets lie inside it (the table).
    unsafe {
        match target {
            Target::Field { at, kind } => write(block, at, kind, v),
            Target::OutputSize { width_at, height_at } => {
                let (w, h) = size_of(v);
                write(block, width_at, Kind::U32, f64::from(w));
                write(block, height_at, Kind::U32, f64::from(h));
                // When rendering below 4K (e.g. 2560x1440 or 1920x1080 on Series X), enable
                // the title's legacy 4K UI layout flag (+0x638) and size (+0x63C/+0x640) so
                // HUD/menus scale properly and match the patched UI memory pool (Issues #7, #14).
                if (w, h) != (3840, 2160) {
                    write(block, 0x638, Kind::Bool, 1.0);
                    let active = if larp_gpu::hud_layout::virtual_hud() {
                        larp_gpu::hud_layout::active_virtual_size()
                    } else {
                        None
                    };
                    let legacy = legacy_ui_size(active);
                    write(block, 0x63C, Kind::U32, f64::from(legacy.0));
                    write(block, 0x640, Kind::U32, f64::from(legacy.1));
                }
            }
            Target::UpscalerScale
            | Target::RrScale
            | Target::RrPreset
            | Target::Reflex
            | Target::Upscaler
            | Target::Sharpening
            | Target::HudPlacement
            | Target::HudScale
            | Target::Exposure
            | Target::FrameGeneration
            | Target::FrameGenerator
            | Target::TextureDetail
            | Target::VramLimit
            | Target::TextureBias
            | Target::HdrTonemap { .. }
            | Target::NvapiCvv
            | Target::FirstPerson
            | Target::FirstPersonFov
            | Target::Language => {}
        }
    }
}

/// At the entry of `frame_settings_mgr_apply(manager, block, flag)`: our
/// values into `block`, which the title is about to make current; the
/// title's own values read from it first where ours are not in it.
///
/// # Safety
/// `block` must be the title's settings block, [`BLOCK_SIZE`] bytes,
/// writable, and not read by another thread meanwhile.
pub unsafe fn applying(block: *mut u8) {
    // In-game Vibration & Haptics Strength (0..=10 at block+0x230, confirmed at
    // all 11 slider positions in build 1.0.2.1; copied by the title at +0x1d708fe).
    // Observe even when no launcher settings override is active (#17).
    // SAFETY: caller guarantees `block` is BLOCK_SIZE bytes (0x234 <= BLOCK_SIZE).
    let feedback_strength = unsafe { block.add(0x230).cast::<u32>().read_unaligned() };
    crate::modules::gameinput::set_feedback_strength(feedback_strength);
    if let Some((reflection, gi)) = unsafe { apply_ours(block, boot::boot_raw_stamps()) } {
        crate::rrtitle::settings_applied(reflection, gi);
    }
    unsafe { audit::title_applied(block) };
}

unsafe fn apply_ours(block: *mut u8, raw: &[boot::RawStamp]) -> Option<(Option<f64>, Option<f64>)> {
    let mut guard = state();
    let s = guard.as_mut()?;
    let first = !s.applied;
    s.applied = true;
    let mut ours = Vec::new();
    let mut startup_frame_rate: Option<u32> = None;
    let ext_upscaler = larp_gpu::dlss::external_active();
    let keep_taa = keep_game_taa();
    let (mut reflection, mut gi) = (None, None);
    for o in &mut s.opts {
        // SAFETY: the caller's block.
        let Some(was) = (unsafe { get(block, o.def.target) }) else {
            continue;
        };
        let saved_raw = match o.def.target {
            Target::Field { at, .. } => raw.iter().find(|stamp| stamp.at == at).map(|stamp| stamp.value),
            _ => None,
        };
        let explicit = saved_raw.or_else(|| o.written());
        if first || explicit.is_none() {
            o.title = Some(was);
        }
        let mut effective =
            effective_block_value(o.def.key, explicit, ext_upscaler, keep_taa, o.title, tree_tessellation_allowed());
        if o.def.key == "lod_scale" && effective.is_none() {
            effective = lod_default();
        }
        if matches!(o.def.target, Target::OutputSize { .. }) && effective.is_none() && !external_ultrawide() {
            if let Some((w, h)) = match_monitor_resolution() {
                effective = Some(size(w, h));
            }
        }
        // Guard rt_local_shadows boot pool: if it booted off (0), hold off for this run.
        if o.def.key == "rt_local_shadows" && !first && rt_local_booted_off() && effective.is_some_and(|v| v > 0.0) {
            effective = Some(0.0);
        }
        if o.def.key == "lod_scale" {
            lod_want(effective);
        }
        match o.def.key {
            "reflection_quality" => reflection = Some(effective.unwrap_or(was)),
            "global_illumination_quality" => gi = Some(effective.unwrap_or(was)),
            _ => {}
        }
        if let Some(v) = effective {
            // SAFETY: as above, and writable (the caller).
            unsafe { put(block, o.def.target, v) };
            if first {
                ours.push(format!(
                    "{} {} (the title's {})",
                    o.def.key,
                    o.number(v),
                    o.number(was)
                ));
            }
            if o.def.env == Some("LARP_FRAME_RATE") && o.env.is_some() {
                if first {
                    startup_frame_rate = Some(v.round().max(1.0) as u32);
                }
                if was != v {
                    println!(
                        "frame rate     the title's settings held a cap of {was} frames a second: made {v} (LARP_FRAME_RATE)"
                    );
                }
            }
        }
        if first && o.def.key == "rt_local_shadows" {
            let booted = effective.unwrap_or(was).round().max(0.0) as u32;
            RT_LOCAL_BOOT.store(booted.saturating_add(1), Ordering::Relaxed);
        }
    }
    let owned: Vec<usize> = s
        .opts
        .iter()
        .filter_map(|o| match o.def.target {
            Target::Field { at, .. } => Some(at),
            _ => None,
        })
        .collect();
    drop(guard);
    for stamp in raw.iter().filter(|stamp| !owned.contains(&stamp.at)) {
        if unsafe { stamp_raw(block, stamp) } && first {
            ours.push(format!("raw {} {}", stamp.key, stamp.value));
        }
    }
    if let Some(fps) = startup_frame_rate {
        larp_gpu::frame::apply_startup_fps(Some(fps));
    }
    if first {
        println!(
            "settings       the title's first settings apply: {}",
            if ours.is_empty() {
                "nothing of ours in it".to_owned()
            } else {
                format!("ours put in: {}", ours.join(", "))
            }
        );
    }
    Some((reflection, gi))
}

/// At the entry of `frame_settings_mgr_update(manager)`, in a diagnostics
/// build: counted.
///
/// # Safety
/// `manager` must be the title's settings manager.
#[cfg(feature = "diagnostics")]
pub unsafe fn updating(manager: usize) {
    // SAFETY: the caller's.
    unsafe { count::entered(manager) };
}

/// At the entry of `frame_settings_mgr_needs_update(manager)`: a change
/// waiting to take effect in this run goes to the manager's set in a copy
/// of its current block, unless the manager holds a pending or a
/// restart-pending block of its own (then at a later frame).
///
/// The place is the title's: the manager's update is a node of a job
/// graph the title begins every frame, and this function is the node's
/// condition. With the settings file idle and nothing pending it answers
/// no and the update is not entered, which is every frame of the world;
/// the update itself is no place to hand a change over. The condition is
/// asked every frame, after the frame before's run of the graph was waited
/// for and before this one's update can be queued, so the set races with
/// no update, and its answer then has the pending flag the set raised:
/// the update commits the change in the same frame. A change of the
/// restart list needs no update (`larp_game::settings::When::Reset`).
///
/// # Safety
/// `manager` must be the title's settings manager, at the entry of its
/// update's condition.
pub unsafe fn asking(manager: usize) {
    lod_scale_once();
    crate::rtultra::frame();
    crate::rrtitle::probe();
    #[cfg(feature = "diagnostics")]
    count::asked();
    if !QUEUED.load(Ordering::Acquire) {
        return;
    }
    #[cfg(feature = "diagnostics")]
    count::waiting();
    let mut guard = state();
    let Some(s) = guard.as_mut() else { return };
    let Some(m) = s.manager else { return };
    // SAFETY: the manager's flag bytes (the caller; offsets of the table).
    let busy = unsafe {
        ((manager + m.pending_flag_at) as *const u8).read() != 0
            || ((manager + m.restart_flag_at) as *const u8).read() != 0
    };
    if busy {
        #[cfg(feature = "diagnostics")]
        count::held();
        return;
    }
    // Aligned as the title's own blocks; a copy the title only reads.
    let mut copy = vec![0u128; BLOCK_SIZE.div_ceil(16)];
    let block = copy.as_mut_ptr().cast::<u8>();
    // SAFETY: the manager's current block, BLOCK_SIZE bytes; written only
    // on this thread (by the apply).
    unsafe {
        std::ptr::copy_nonoverlapping((manager + m.current_at) as *const u8, block, BLOCK_SIZE)
    };
    let mut given = Vec::new();
    let mut live_frame_rate: Option<Option<u32>> = None;
    for o in &mut s.opts {
        let Some(pick) = o.queued.take() else {
            continue;
        };
        o.running = pick;
        let queued_exact = if pick.is_none() {
            o.launch_value
        } else {
            o.launch_value = None;
            None
        };
        if o.def.target.in_block() {
            let explicit = pick.map(|i| o.def.choices[i].value).or(queued_exact);
            let mut val = effective_block_value(
                o.def.key,
                explicit,
                larp_gpu::dlss::external_active(),
                keep_game_taa(),
                o.title,
                tree_tessellation_allowed(),
            )
            .or(o.title);
            if o.def.key == "rt_local_shadows" && rt_local_booted_off() && val.is_some_and(|v| v > 0.0) {
                val = Some(0.0);
            }
            if o.def.key == "lod_scale" {
                lod_want(explicit.or_else(lod_default));
            }
            if let Some(v) = val {
                // SAFETY: our copy, BLOCK_SIZE bytes.
                unsafe { put(block, o.def.target, v) };
                given.push(format!("{}={}", o.def.key, o.number(v)));
                if o.def.key == "frame_rate" {
                    live_frame_rate = Some(Some(v.round() as u32));
                }
            }
        } else if o.def.key == "frame_rate" {
            live_frame_rate = Some(None);
        }
    }
    QUEUED.store(false, Ordering::Release);
    drop(guard);
    if given.is_empty() {
        return;
    }
    if let Some(fps) = live_frame_rate {
        larp_gpu::frame::apply_live_fps(fps);
    }
    // SAFETY: the manager's vtable and its set slot (the table); the set
    // reads the copy (frame_settings_copy into its pending block) and does
    // not keep it.
    let changed = unsafe {
        let vtable = *(manager as *const usize);
        let set: extern "system" fn(usize, usize) -> u8 =
            std::mem::transmute(*((vtable + m.set_slot) as *const usize));
        set(manager, block as usize)
    };
    #[cfg(feature = "diagnostics")]
    count::given(changed & 1 != 0);
    println!(
        "settings       given at once to the title's settings manager ({}): {}{}",
        thread(),
        given.join(", "),
        if changed & 1 != 0 {
            ""
        } else {
            "; it took no change"
        }
    );
    drop(copy);
}

/// Resolves the legacy UI surface size (`+0x63C/+0x640`) for sub-4K outputs.
/// Only uses a virtual HUD layout when `ultrawide_output` actually installed one;
/// standard sub-4K Series X/S outputs (`2560x1440`, `1920x1080`, `1664x936`, `1280x720`)
/// use `(3840, 2160)` to match the patched UI memory pool.
fn legacy_ui_size(active_virtual: Option<(u32, u32)>) -> (u32, u32) {
    active_virtual.unwrap_or((3840, 2160))
}

/// The calling thread, for the log.
fn thread() -> String {
    // SAFETY: a plain query.
    let id = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    format!("thread {id}")
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use larp_game::settings::{BLOCK_SIZE, SETTINGS, Setting, Target, size_of};

    use super::{
        Opt, Pick, State, apply_startup_with, applying, env, env_value, file, generator_of_backend, get,
        hold_resolved_pipeline, legacy_ui_size, parse, put, state, store,
    };

    #[test]
    fn reflex_takes_the_lmb_toml_latency_mode_names() {
        let def = SETTINGS.iter().find(|s| s.target == Target::Reflex).unwrap();
        for (text, value) in [
            ("off", 0.0),
            ("on", 1.0),
            ("boost", 2.0),
            ("reflex", 1.0),
            ("REFLEX", 1.0),
            ("reflex_boost", 2.0),
            ("frame_warp", 1.0),
            (" Frame_Warp ", 1.0),
        ] {
            assert_eq!(env_value(def, text), Some(value), "{text}");
        }
        assert_eq!(env_value(def, "warp"), None);
    }

    #[test]
    fn fg_backend_names_the_generator_only_for_xess_and_fsr() {
        let def = SETTINGS.iter().find(|s| s.target == Target::FrameGenerator).unwrap();
        let generator = |backend: Option<&str>| generator_of_backend(backend).and_then(|text| env_value(def, text));
        assert_eq!(generator(Some("xess")), Some(6.0));
        assert_eq!(generator(Some(" XESS ")), Some(6.0));
        assert_eq!(generator(Some("fsr")), Some(2.0));
        for backend in [None, Some("auto"), Some("dlss_ngx"), Some("dlss_streamline"), Some("ngx"), Some("streamline")] {
            assert_eq!(generator(backend), None, "{backend:?}");
        }
    }

    #[test]
    fn the_upscaler_mode_saved_or_left_out_of_lmb_toml_reaches_the_startup_scale() {
        let def = SETTINGS.iter().find(|s| s.key == "upscaler_mode").unwrap();
        let boot = |text: &str| {
            let doc = super::lmb_config::LmbDocument::parse(text);
            let mut opts = vec![Opt { def, wanted: None, running: None, launch_value: None, queued: None, title: None, env: None }];
            for (key, value) in super::lmb_config::read_game_settings(&doc) {
                if key == def.key {
                    assert!(super::take_saved(&mut opts[0], &value), "{value}");
                }
            }
            super::hold_resolved_pipeline(&mut opts, |_| None);
            let mut applied = Vec::new();
            super::apply_startup_with(&mut opts, |t, v| applied.push((t, v)));
            applied
        };
        for (text, scale) in [
            ("", 2.0 / 3.0),
            ("[graphics]\nupscaler = \"dlss\"\n", 2.0 / 3.0),
            ("[graphics]\nupscaler_mode = \"quality\"\n", 2.0 / 3.0),
            ("[graphics]\nupscaler_mode = \"perf\"\n", 0.5),
            ("[graphics]\nupscaler_mode = \"ultra-quality\"\n", 0.77),
        ] {
            let applied = boot(text);
            assert_eq!(applied.len(), 1, "{text:?}");
            assert_eq!(applied[0].0, Target::UpscalerScale, "{text:?}");
            assert!(applied[0].1.is_some_and(|v| (v - scale).abs() < 1e-3), "{text:?}: {:?}", applied[0].1);
        }
    }

    #[test]
    fn launcher_fps_caps_in_lmb_toml_apply_exactly_at_startup_and_out_of_range_caps_are_rejected() {
        let def = SETTINGS.iter().find(|s| s.key == "frame_rate").unwrap();
        let boot = |saved: &str| {
            let doc = super::lmb_config::LmbDocument::parse(&format!("[display]\nframe_rate = {saved}\n"));
            let mut opts = vec![Opt { def, wanted: None, running: None, launch_value: None, queued: None, title: None, env: None }];
            for (key, value) in super::lmb_config::read_game_settings(&doc) {
                if key == def.key {
                    let _ = super::take_saved(&mut opts[0], &value);
                }
            }
            super::hold_resolved_pipeline(&mut opts, |_| None);
            super::apply_startup_with(&mut opts, |_, _| {});
            super::startup_frame_rate(&opts)
        };
        for (saved, cap) in [("0", 1000), ("40", 40), ("60", 60), ("90", 90), ("144", 144), ("1000", 1000), ("\"90\"", 90)] {
            assert_eq!(boot(saved), Some(cap), "{saved}");
        }
        for rejected in ["1001", "-5", "\"90.5\"", "\"fast\"", "\"1001\""] {
            assert_eq!(boot(rejected), None, "{rejected}");
        }
    }

    #[test]
    fn first_person_fov_in_lmb_toml_reaches_the_layer_at_boot() {
        let def = SETTINGS.iter().find(|s| s.key == "first_person_fov").unwrap();
        assert_eq!(def.env, None);
        let boot = |text: &str| {
            let doc = super::lmb_config::LmbDocument::parse(text);
            let mut opts = vec![Opt { def, wanted: None, running: None, launch_value: None, queued: None, title: None, env: None }];
            for (key, value) in super::lmb_config::read_game_settings(&doc) {
                if key == def.key {
                    opts[0].wanted = parse(def, &value).expect("a value of first_person_fov");
                }
            }
            let mut applied = Vec::new();
            super::apply_startup_with(&mut opts, |t, v| applied.push((t, v)));
            applied
        };
        assert_eq!(boot("[controls]\nfirst_person_fov = 95\n"), [(Target::FirstPersonFov, Some(95.0))]);
        assert_eq!(boot("[controls]\nfirst_person_fov = 60\n"), [(Target::FirstPersonFov, Some(60.0))]);
        for unset in ["", "[controls]\nfirst_person_fov = 0\n", "[controls]\nfirst_person_fov = 130\n"] {
            assert_eq!(boot(unset), [(Target::FirstPersonFov, None)], "{unset}");
        }
    }

    #[test]
    fn only_an_allowed_explicit_tree_tessellation_on_is_flagged_as_a_flicker_risk() {
        let def = SETTINGS.iter().find(|s| s.key == "tree_tessellation_enabled").unwrap();
        for (raw, flagged) in [("default", false), ("off", false), ("on", true)] {
            let pick = parse(def, raw).unwrap();
            assert_eq!(super::flicker_note(def, pick, true).is_some(), flagged, "{raw}");
            assert!(super::flicker_note(def, pick, false).is_none(), "{raw}");
        }
        assert!(super::flicker_note(def, None, true).is_none());
        let other = SETTINGS.iter().find(|s| s.key == "tessellation").unwrap();
        let last = Some(other.choices.len() - 1);
        assert!(super::flicker_note(other, last, true).is_none());
    }

    #[test]
    fn a_carried_over_tree_tessellation_on_is_clamped_off_unless_allowed() {
        let def = SETTINGS.iter().find(|s| s.key == "tree_tessellation_enabled").unwrap();
        let on = parse(def, "on").unwrap().map(|i| def.choices[i].value);
        assert_eq!(super::effective_block_value(def.key, on, false, true, Some(1.0), false), Some(0.0));
        assert_eq!(super::effective_block_value(def.key, on, false, true, Some(1.0), true), Some(1.0));
        assert!(super::tree_tessellation_overridden(on, false));
        assert!(!super::tree_tessellation_overridden(on, true));
        assert!(!super::tree_tessellation_overridden(Some(0.0), false));
        assert!(!super::tree_tessellation_overridden(None, false));
        for (raw, allowed) in [(None, false), (Some(""), false), (Some("0"), false), (Some("true"), false), (Some("1"), true), (Some(" 1 "), true)] {
            assert_eq!(super::parse_allow_tree_tessellation(raw), allowed, "{raw:?}");
        }
    }

    #[test]
    fn tree_tessellation_requires_an_explicit_opt_in() {
        let def = SETTINGS.iter().find(|s| s.key == "tree_tessellation_enabled").unwrap();
        for (raw, expected) in [(None, 0.0), (Some("default"), 0.0), (Some("off"), 0.0), (Some("on"), 1.0)] {
            let pick = raw.and_then(|text| parse(def, text).unwrap());
            let opt = Opt { def, wanted: pick, running: pick, launch_value: None, queued: None, title: Some(1.0), env: None };
            assert_eq!(super::effective_block_value(def.key, opt.written(), false, true, opt.title, true), Some(expected));
            assert_eq!(super::effective_block_value(def.key, opt.written(), false, true, opt.title, false), Some(0.0));
            assert!(matches!(opt.when(true), super::When::Start(_)));
            if pick.is_none() {
                assert_eq!(opt.text(None), "default (off)");
            }
        }
    }

    #[test]
    fn external_ultrawide_native_policy() {
        assert!(!super::use_vi_plugin(None, false));
        assert!(super::use_vi_plugin(None, true));
        assert!(super::use_vi_plugin(Some("auto"), true));
        assert!(!super::use_vi_plugin(Some("0"), true));
        assert!(super::use_vi_plugin(Some("1"), false));
        assert!(!super::use_vi_plugin(Some("bad"), true));
        assert!(!super::use_vi_plugin(Some("auto"), false));
        assert!(!super::use_vi_plugin(Some("off"), true));
    }

    #[test]
    fn external_ultrawide_only_suppresses_the_size_override() {
        for key in ["resolution", "tree_tessellation_enabled"] {
            let def = SETTINGS.iter().find(|s| s.key == key).unwrap();
            let opt = Opt {
                def, wanted: None, running: None, launch_value: Some(2.0),
                queued: None, title: None, env: Some(("test".into(), 1.0)),
            };
            assert_eq!(opt.written_for_output(|| false), Some(1.0));
            assert_eq!(opt.written_for_output(|| true), (key != "resolution").then_some(1.0));
        }
    }

    #[test]
    fn output_size_parses_exact_and_shorthand_presets() {
        let res = SETTINGS
            .iter()
            .find(|s| matches!(s.target, Target::OutputSize { .. }))
            .expect("resolution setting exists");
        let parsed_dims = |raw: &str| {
            parse(res, raw)
                .flatten()
                .map(|idx| size_of(res.choices[idx].value))
        };
        assert_eq!(parsed_dims("2560x1440"), Some((2560, 1440)));
        assert_eq!(parsed_dims("1440p"), Some((2560, 1440)));
        assert_eq!(parsed_dims("1080P"), Some((1920, 1080)));
        assert_eq!(parsed_dims("936p"), Some((1664, 936)));
        assert_eq!(parsed_dims("720p"), Some((1280, 720)));
        assert_eq!(parsed_dims("4k"), Some((3840, 2160)));
        assert_eq!(parsed_dims("2160p"), Some((3840, 2160)));
        assert_eq!(parse(res, "default"), Some(None));
        assert_eq!(parse(res, "800x600"), None);
    }

    #[test]
    fn ultrawide_output_size_is_accepted_from_ini_and_env() {
        let ini = file::File::parse("[picture]\nresolution = 5120x2160\n");
        let entry = ini.entries().find(|entry| entry.key == "resolution").unwrap();
        let res = SETTINGS.iter().find(|s| s.key == entry.key).unwrap();
        let pick = parse(res, entry.value).flatten().expect("valid INI resolution");
        assert_eq!(size_of(res.choices[pick].value), (5120, 2160));

        assert_eq!(res.env, Some("LARP_RESOLUTION"));
        assert_eq!(super::env_value(res, "5120x2160").map(size_of), Some((5120, 2160)));
    }

    #[test]
    fn native_24_by_10_and_16_by_10_output_sizes_are_accepted() {
        let res = SETTINGS.iter().find(|s| s.key == "resolution").unwrap();
        for (name, expected) in [
            ("3840x1600", (3840, 1600)),
            ("2560x1080", (2560, 1080)),
            ("2560x1600", (2560, 1600)),
            ("1920x1200", (1920, 1200)),
        ] {
            let pick = parse(res, name).flatten().expect("valid INI resolution");
            assert_eq!(size_of(res.choices[pick].value), expected, "{name}");
            assert_eq!(super::env_value(res, name).map(size_of), Some(expected), "{name}");
        }
        for refused in ["2880x1800", "3840x2400"] {
            assert_eq!(parse(res, refused), None, "{refused}");
            assert_eq!(super::env_value(res, refused), None, "{refused}");
        }
    }

    #[test]
    fn legacy_ui_size_only_uses_active_virtual_hud() {
        assert_eq!(legacy_ui_size(None), (3840, 2160));
        assert_eq!(legacy_ui_size(Some((5160, 2160))), (5160, 2160));
    }

    /// The title's first [`applying`] of a block holding its own `taa`:
    /// with `taa` at default the block keeps the title's value (nothing of
    /// ours goes in); an explicit 0, 1 or 2 is written over it. Either way
    /// the title's value is read first. The only test of this module that
    /// sets [`super::STATE`].
    #[test]
    fn taa_at_default_leaves_the_titles_value_untouched() {
        let taa = SETTINGS
            .iter()
            .find(|s| s.key == "taa")
            .expect("setting exists");
        let values: Vec<f64> = taa.choices.iter().map(|c| c.value).collect();
        assert_eq!(values, [0.0, 1.0, 2.0]);
        // Non-zero title value (`1` or `2` depending on profile).
        const TITLE: f64 = 2.0;
        // With `taa` at `pick`: the block's `taa` after the apply, and the
        // title's value as read.
        let apply = |pick: Pick| {
            *state() = Some(State {
                path: PathBuf::new(),
                file: file::File::parse(""),
                opts: vec![Opt {
                    def: taa,
                    wanted: pick,
                    running: pick,
                    launch_value: None,
                    queued: None,
                    title: None,
                    env: None,
                }],
                store: store::Store::default(),
                manager: None,
                live: false,
                applied: false,
            });
            let mut copy = vec![0u128; BLOCK_SIZE.div_ceil(16)];
            let block = copy.as_mut_ptr().cast::<u8>();
            // SAFETY: our copy, BLOCK_SIZE bytes, on this thread only.
            let after = unsafe {
                put(block, taa.target, TITLE);
                applying(block);
                get(block, taa.target)
            };
            let title = state().take().and_then(|s| s.opts[0].title);
            (after, title)
        };
        assert_eq!(apply(None), (Some(TITLE), Some(TITLE)));
        for (i, c) in taa.choices.iter().enumerate() {
            assert_eq!(apply(Some(i)), (Some(c.value), Some(TITLE)), "taa {}", c.text);
        }
    }

    /// `upscaler_mode` read from a variable of its own, so no other test
    /// or the user's environment can race it.
    fn scale_from_env(value: &str) -> Option<(String, f64)> {
        const VAR: &str = "LARP_TEST_663_UPSCALER_SCALE";
        let def = SETTINGS
            .iter()
            .find(|s| s.target == Target::UpscalerScale)
            .unwrap();
        let s = Setting {
            env: Some(VAR),
            ..*def
        };
        // SAFETY: only this test reads or writes this variable.
        unsafe { std::env::set_var(VAR, value) };
        let got = env(&s);
        // SAFETY: as above.
        unsafe { std::env::remove_var(VAR) };
        got
    }

    #[test]
    fn upscaler_scale_env_takes_the_choice_names() {
        assert_eq!(
            scale_from_env("quality"),
            Some(("quality".to_owned(), 2.0 / 3.0))
        );
        assert_eq!(
            scale_from_env(" Ultra Performance "),
            Some(("Ultra Performance".to_owned(), 1.0 / 3.0))
        );
        assert_eq!(scale_from_env("NATIVE"), Some(("NATIVE".to_owned(), 1.0)));
        // A number still works, in range only.
        assert_eq!(scale_from_env("0.75"), Some(("0.75".to_owned(), 0.75)));
        assert_eq!(scale_from_env("0.2"), None);
        assert_eq!(scale_from_env("junk"), None);
    }

    #[test]
    fn keep_game_taa_defaults_on_and_honors_bypass() {
        use super::{effective_block_value, parse_keep_game_taa};
        assert!(parse_keep_game_taa(None, None));
        assert!(parse_keep_game_taa(Some("0"), Some("1")));
        assert!(!parse_keep_game_taa(Some("1"), None));
        assert!(!parse_keep_game_taa(None, Some("0")));
        assert!(!parse_keep_game_taa(None, Some("off")));

        // Under an active external temporal upscaler with keep_taa = true (default),
        // explicit taa = 0 is ignored so the title keeps sub-pixel camera jitter.
        assert_eq!(effective_block_value("taa", Some(0.0), true, true, Some(2.0), false), None);
        // Non-zero explicit TAA values pass through cleanly.
        assert_eq!(effective_block_value("taa", Some(1.0), true, true, Some(2.0), false), Some(1.0));
        assert_eq!(effective_block_value("taa", Some(2.0), true, true, Some(2.0), false), Some(2.0));
        // Explicit bypass (LARP_BYPASS_GAME_TAA=1 -> keep_taa = false) allows taa = 0.
        assert_eq!(effective_block_value("taa", Some(0.0), true, false, Some(2.0), false), Some(0.0));
        // Without an external upscaler, explicit taa = 0 is honored.
        assert_eq!(effective_block_value("taa", Some(0.0), false, true, Some(2.0), false), Some(0.0));
    }

    #[test]
    fn ultra_safety_clamps_hold_broken_tiers_and_honor_opt_outs() {
        use super::clamp_ultra_setting;
        // rt_directional_shadows still held at Low (0.0) by default
        assert_eq!(clamp_ultra_setting("rt_directional_shadows", Some(3.0), Some(0.0), false, false, false, false, false, false, false), Some(0.0));
        assert_eq!(clamp_ultra_setting("rt_directional_shadows", Some(3.0), Some(0.0), true, false, false, false, false, false, false), Some(3.0));
        // #96: shadow_soft_shadows and directional_shadow_quality pass through by default
        assert_eq!(clamp_ultra_setting("shadow_soft_shadows", None, Some(2.0), false, false, false, false, false, false, false), None);
        assert_eq!(clamp_ultra_setting("shadow_soft_shadows", Some(3.0), Some(2.0), false, false, false, false, false, false, false), Some(3.0));
        assert_eq!(clamp_ultra_setting("directional_shadow_quality", None, Some(2.0), false, false, false, false, false, false, false), None);
        assert_eq!(clamp_ultra_setting("directional_shadow_quality", Some(3.0), Some(2.0), false, false, false, false, false, false, false), Some(3.0));
        // #96: opt-in clamps still hold shadow_soft_shadows at Low (0.0) and directional_shadow_quality at Medium (1.0)
        assert_eq!(clamp_ultra_setting("shadow_soft_shadows", None, Some(2.0), false, false, true, false, false, false, false), Some(0.0));
        assert_eq!(clamp_ultra_setting("shadow_soft_shadows", Some(3.0), Some(0.0), false, false, true, false, false, false, false), Some(0.0));
        assert_eq!(clamp_ultra_setting("directional_shadow_quality", None, Some(2.0), false, true, false, false, false, false, false), Some(1.0));
        assert_eq!(clamp_ultra_setting("directional_shadow_quality", Some(3.0), Some(1.0), false, true, false, false, false, false, false), Some(1.0));
        // tree_quality, imposter_quality, alpha_transmission, rt_local_shadows held at retail title value
        assert_eq!(clamp_ultra_setting("tree_quality", Some(3.0), Some(1.0), false, false, false, false, false, false, false), Some(1.0));
        assert_eq!(clamp_ultra_setting("imposter_quality", Some(3.0), Some(1.0), false, false, false, false, false, false, false), Some(1.0));
        assert_eq!(clamp_ultra_setting("alpha_transmission", Some(3.0), Some(2.0), false, false, false, false, false, false, false), Some(2.0));
        assert_eq!(clamp_ultra_setting("rt_local_shadows", Some(3.0), Some(0.0), false, false, false, false, false, false, false), Some(0.0));
        // Opt-outs release each clamp
        assert_eq!(clamp_ultra_setting("tree_quality", Some(3.0), Some(1.0), false, false, false, true, false, false, false), Some(3.0));
        assert_eq!(clamp_ultra_setting("alpha_transmission", Some(3.0), Some(2.0), false, false, false, false, true, false, false), Some(3.0));
        assert_eq!(clamp_ultra_setting("rt_local_shadows", Some(3.0), Some(0.0), false, false, false, false, false, true, false), Some(3.0));
    }

    #[test]
    fn an_active_tree_hook_releases_only_the_tree_and_imposter_clamps() {
        if std::env::var("LARP_TREES_ABOVE_RETAIL").is_ok() {
            return;
        }
        super::set_tree_quality_hook(false);
        assert_eq!(super::floor("tree_quality", Some(3.0), Some(1.0)), Some(1.0));
        assert_eq!(super::floor("imposter_quality", Some(3.0), Some(1.0)), Some(1.0));
        assert_eq!(super::floor("alpha_transmission", Some(3.0), Some(2.0)), Some(2.0));
        super::set_tree_quality_hook(true);
        assert_eq!(super::floor("tree_quality", Some(3.0), Some(1.0)), Some(3.0));
        assert_eq!(super::floor("imposter_quality", Some(3.0), Some(1.0)), Some(3.0));
        assert_eq!(super::floor("tree_quality", Some(0.0), Some(1.0)), Some(0.0));
        assert_eq!(super::floor("alpha_transmission", Some(3.0), Some(2.0)), Some(2.0));
        super::set_tree_quality_hook(false);
        assert_eq!(super::floor("tree_quality", Some(3.0), Some(1.0)), Some(1.0));
    }

    #[test]
    fn shadow_clamp_env_helpers_default_pass_through_and_honor_opt_ins() {
        use super::{soft_shadows_clamped, sun_shadows_clamped};
        assert!(!soft_shadows_clamped(None, None));
        assert!(!soft_shadows_clamped(Some("0"), Some("1")));
        assert!(soft_shadows_clamped(Some("1"), None));
        assert!(soft_shadows_clamped(Some(" true "), None));
        // Backward-compat: explicit LARP_SOFT_SHADOWS_ABOVE_LOW=0 still engages clamp.
        assert!(soft_shadows_clamped(None, Some("0")));
        assert!(soft_shadows_clamped(None, Some(" off ")));

        assert!(!sun_shadows_clamped(None, None));
        assert!(!sun_shadows_clamped(Some("0"), Some("1")));
        assert!(sun_shadows_clamped(Some("1"), None));
        assert!(sun_shadows_clamped(Some("on"), None));
        // Backward-compat: explicit LARP_SUN_SHADOWS_ABOVE_MEDIUM=0 still engages clamp.
        assert!(sun_shadows_clamped(None, Some("0")));
        assert!(sun_shadows_clamped(None, Some("false")));
    }

    #[test]
    fn reflection_quality_is_held_only_on_a_raw_armed_boot() {
        use super::raw_reflections_held;
        assert!(raw_reflections_held("reflection_quality", true));
        assert!(!raw_reflections_held("reflection_quality", false));
        assert!(!raw_reflections_held("mirror_quality", true));
        assert!(!raw_reflections_held("global_illumination_quality", true));
    }

    #[test]
    fn gi_ultra_stays_clamped_at_high_even_when_q3_ready_unless_opted_in() {
        use super::{clamp_gi_ultra, clamp_ultra_setting, gi_ultra_allowed};
        assert!(!gi_ultra_allowed(None));
        assert!(!gi_ultra_allowed(Some("0")));
        assert!(!gi_ultra_allowed(Some("false")));
        assert!(gi_ultra_allowed(Some("1")));
        assert!(gi_ultra_allowed(Some(" 1 ")));
        // Default holds Ultra GI at High (2.0) even when rtultra::q3_ready() is true.
        assert_eq!(clamp_gi_ultra(Some(3.0), Some(2.0), false, true), Some(2.0));
        assert_eq!(clamp_gi_ultra(None, Some(3.0), false, true), Some(2.0));
        assert_eq!(clamp_gi_ultra(Some(2.0), Some(2.0), false, true), Some(2.0));
        assert_eq!(clamp_ultra_setting("global_illumination_quality", Some(3.0), Some(2.0), false, false, false, false, false, false, false), Some(2.0));
        // Opting in permits Ultra GI only after the guards have been installed.
        assert_eq!(clamp_gi_ultra(Some(3.0), Some(2.0), true, true), Some(3.0));
        assert_eq!(clamp_gi_ultra(Some(3.0), Some(2.0), true, false), Some(2.0));
        assert_eq!(clamp_gi_ultra(None, Some(3.0), true, false), Some(2.0));
    }

    #[test]
    fn tessellation_options_require_restart_and_block_writes_reject_non_finite_values() {
        use larp_game::settings::{Kind, When};
        for key in ["tessellation", "tree_tessellation_enabled", "water_tessellation_quality"] {
            let def = SETTINGS.iter().find(|s| s.key == key).expect("tessellation option exists");
            let opt = Opt { def, wanted: Some(0), running: None, launch_value: None, queued: None, title: None, env: None };
            assert!(matches!(opt.when(true), When::Start(_)), "{key} must defer to restart");
            assert_eq!(parse(def, "NaN"), None);
            assert_eq!(parse(def, "inf"), None);
            assert_eq!(parse(def, "-inf"), None);
            assert_eq!(parse(def, "0\0"), None);
        }
        let mut copy = vec![0u128; BLOCK_SIZE.div_ceil(16)];
        let block = copy.as_mut_ptr().cast::<u8>();
        unsafe {
            super::write(block, 0x4d0, Kind::I32, 2.0);
            super::write(block, 0x4d0, Kind::I32, f64::NAN);
            super::write(block, 0x4d0, Kind::I32, f64::INFINITY);
            assert_eq!(super::read(block, 0x4d0, Kind::I32), 2.0);
            super::write(block, BLOCK_SIZE, Kind::F32, 1.0);
            assert_eq!(super::read(block, BLOCK_SIZE, Kind::F32), 0.0);
        }
    }

    #[test]
    fn saved_raw_values_go_through_the_guards_and_the_telemetry_reports_what_was_written() {
        use larp_game::settings::Kind;
        const CHILD: &str = "LARP_TEST_RAW_THROUGH_GUARDS";
        const NAME: &str = "settings::tests::saved_raw_values_go_through_the_guards_and_the_telemetry_reports_what_was_written";
        const OPT_INS: [&str; 3] = ["LARP_RT_GI_ULTRA", "LARP_RT_SUN_ABOVE_LOW", "LARP_RT_LOCAL_SHADOWS_ABOVE_RETAIL"];
        if std::env::var_os(CHILD).is_none() {
            for opted_in in [false, true] {
                let mut child = std::process::Command::new(std::env::current_exe().unwrap());
                child.args(["--exact", NAME]).env(CHILD, if opted_in { "1" } else { "0" });
                for var in OPT_INS {
                    if opted_in {
                        child.env(var, "1");
                    } else {
                        child.env_remove(var);
                    }
                }
                assert!(child.status().unwrap().success(), "opted in: {opted_in}");
            }
            return;
        }
        let opted_in = std::env::var(CHILD).as_deref() == Ok("1");
        let mut doc = larp_settings_core::toml::LmbDoc::parse(
            "[graphics.game]\nglobal_illumination_quality = \"ultra\"\nrt_directional_shadows = \"ultra\"\nrt_local_shadows = \"ultra\"\n",
        );
        larp_settings_core::toml::migrate_in_place(&mut doc);
        super::boot::resolve(&doc, super::boot::boot_caps(), std::collections::BTreeSet::new());
        let stamps = super::boot::boot_raw_stamps();
        assert_eq!(stamps.len(), 3, "{stamps:?}");
        assert!(stamps.iter().all(|stamp| stamp.value == 3.0), "{stamps:?}");
        *state() = Some(State {
            path: PathBuf::new(),
            file: file::File::parse(""),
            opts: SETTINGS
                .iter()
                .map(|def| Opt { def, wanted: None, running: None, launch_value: None, queued: None, title: None, env: None })
                .collect(),
            store: store::Store::default(),
            manager: None,
            live: false,
            applied: false,
        });
        let (gi_at, sun_at, local_at) = (0x4a8, 0x588, 0x58c);
        let mut copy = vec![0u128; BLOCK_SIZE.div_ceil(16)];
        let block = copy.as_mut_ptr().cast::<u8>();
        unsafe {
            super::write(block, gi_at, Kind::I32, 1.0);
            super::write(block, local_at, Kind::I32, 1.0);
        }
        let want = if opted_in { [2.0, 3.0, 3.0] } else { [2.0, 0.0, 1.0] };
        for apply in 1..=2 {
            let (_, gi) = unsafe { super::apply_ours(block, stamps) }.expect("settings state");
            let written = [gi_at, sun_at, local_at].map(|at| unsafe { super::read(block, at, Kind::I32) });
            assert_eq!(written, want, "apply {apply}, opted in: {opted_in}");
            assert_eq!(gi, Some(written[0]), "apply {apply}: GI telemetry must report the GI written");
        }
    }

    #[test]
    fn every_saved_raw_value_within_its_guards_lands_through_the_option_that_owns_its_offset() {
        use larp_game::settings::Kind;
        use larp_settings_core::registry::{BlockKind, RAW_BLOCK_REGISTRY};
        const CHILD: &str = "LARP_TEST_RAW_THROUGH_OWNERS";
        const NAME: &str = "settings::tests::every_saved_raw_value_within_its_guards_lands_through_the_option_that_owns_its_offset";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap()).args(["--exact", NAME]).env(CHILD, "1").status().unwrap();
            assert!(status.success());
            return;
        }
        let kind_of = |kind: BlockKind| match kind {
            BlockKind::Bool => Kind::Bool,
            BlockKind::U32 => Kind::U32,
            BlockKind::I32 => Kind::I32,
            BlockKind::F32 => Kind::F32,
            BlockKind::Resolution => unreachable!("raw sizes are not stamped"),
        };
        let range = |raw: &larp_settings_core::registry::RawBlockDef| {
            if raw.kind == BlockKind::Bool {
                (("false".to_owned(), 0.0), 1.0)
            } else {
                let low = raw.choices.iter().min_by(|a, b| a.value.total_cmp(&b.value)).expect("choices");
                let high = raw.choices.iter().map(|choice| choice.value).fold(f64::MIN, f64::max);
                ((format!("\"{}\"", low.text), low.value), high)
            }
        };
        for raw in RAW_BLOCK_REGISTRY {
            assert!(
                SETTINGS.iter().any(|def| matches!(def.target, Target::Field { at, kind } if at == raw.offset && kind == kind_of(raw.kind))),
                "{} at {:#x} has no option of its kind",
                raw.key,
                raw.offset
            );
        }
        let text: String = RAW_BLOCK_REGISTRY.iter().map(|raw| format!("{} = {}\n", raw.key, range(raw).0.0)).collect();
        let stamps = super::boot::raw_stamps(&larp_settings_core::toml::LmbDoc::parse(&format!("[raw_block]\n{text}")));
        assert_eq!(stamps.len(), RAW_BLOCK_REGISTRY.len());
        *state() = Some(State {
            path: PathBuf::new(),
            file: file::File::parse(""),
            opts: SETTINGS
                .iter()
                .map(|def| Opt { def, wanted: None, running: None, launch_value: None, queued: None, title: None, env: None })
                .collect(),
            store: store::Store::default(),
            manager: None,
            live: false,
            applied: false,
        });
        let mut copy = vec![0u128; BLOCK_SIZE.div_ceil(16)];
        let block = copy.as_mut_ptr().cast::<u8>();
        for raw in RAW_BLOCK_REGISTRY {
            unsafe { super::write(block, raw.offset, kind_of(raw.kind), range(raw).1) };
        }
        unsafe { super::apply_ours(block, &stamps) }.expect("settings state");
        let moved = RAW_BLOCK_REGISTRY.iter().filter(|raw| range(raw).0.1 != range(raw).1).count();
        assert!(moved > 60, "{moved} raw fields differ from the title value");
        for raw in RAW_BLOCK_REGISTRY {
            let want = range(raw).0.1;
            let got = unsafe { super::read(block, raw.offset, kind_of(raw.kind)) };
            assert_eq!(got, want, "{} at {:#x}", raw.key, raw.offset);
        }
    }

    #[test]
    fn a_saved_raw_block_value_is_stamped_when_the_title_applies_after_the_boot_pipeline() {
        use larp_game::settings::Kind;
        use larp_settings_core::registry::{BlockKind, RAW_BLOCK_REGISTRY};
        const CHILD: &str = "LARP_TEST_RAW_STAMP_AT_APPLY";
        const NAME: &str = "settings::tests::a_saved_raw_block_value_is_stamped_when_the_title_applies_after_the_boot_pipeline";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap()).args(["--exact", NAME]).env(CHILD, "1").status().unwrap();
            assert!(status.success());
            return;
        }
        let raw = RAW_BLOCK_REGISTRY
            .iter()
            .find(|raw| matches!(raw.kind, BlockKind::U32 | BlockKind::I32 | BlockKind::F32) && raw.choices.last().is_some_and(|c| c.value != 0.0))
            .expect("a numeric raw field");
        let choice = raw.choices.last().unwrap();
        let kind = match raw.kind {
            BlockKind::U32 => Kind::U32,
            BlockKind::I32 => Kind::I32,
            _ => Kind::F32,
        };
        let doc = super::lmb_config::LmbDocument::parse(&format!("[raw_block]\n{} = \"{}\"\n", raw.key, choice.text));
        super::boot::resolve(&doc.canonical_doc(), super::boot::boot_caps(), std::collections::BTreeSet::new());
        *state() = Some(State {
            path: PathBuf::new(),
            file: file::File::parse(""),
            opts: Vec::new(),
            store: store::Store::default(),
            manager: None,
            live: false,
            applied: false,
        });
        let mut copy = vec![0u128; BLOCK_SIZE.div_ceil(16)];
        let block = copy.as_mut_ptr().cast::<u8>();
        assert_eq!(unsafe { super::read(block, raw.offset, kind) }, 0.0);
        unsafe { applying(block) };
        assert_eq!(unsafe { super::read(block, raw.offset, kind) }, choice.value, "{} at {:#x}", raw.key, raw.offset);
        unsafe { super::write(block, raw.offset, kind, 0.0) };
        unsafe { applying(block) };
        assert_eq!(unsafe { super::read(block, raw.offset, kind) }, choice.value, "every apply restamps {}", raw.key);
    }

    fn saved_options(text: &str) -> (Vec<Opt>, Vec<(String, String)>) {
        let doc = super::lmb_config::LmbDocument::from_file_text(text);
        let mut opts: Vec<Opt> = SETTINGS
            .iter()
            .map(|def| Opt { def, wanted: None, running: None, launch_value: None, queued: None, title: None, env: None })
            .collect();
        let refused = super::lmb_config::read_game_settings(&doc)
            .into_iter()
            .filter(|(key, value)| !opts.iter_mut().find(|o| o.def.key == key).is_some_and(|o| super::take_saved(o, value)))
            .collect();
        (opts, refused)
    }

    #[test]
    fn every_raw_block_switch_saved_as_a_toml_bool_reaches_its_option_in_both_polarities() {
        use larp_settings_core::registry::{BlockKind, RAW_BLOCK_REGISTRY};
        let switches = RAW_BLOCK_REGISTRY.iter().filter(|raw| raw.kind == BlockKind::Bool).count();
        assert_eq!(switches, 12);
        for on in [true, false] {
            let text: String = RAW_BLOCK_REGISTRY
                .iter()
                .map(|raw| match raw.kind {
                    BlockKind::Bool => format!("{} = {on}\n", raw.key),
                    _ => format!("{} = \"{}\"\n", raw.key, raw.choices.last().expect("choices").text),
                })
                .collect();
            let (opts, refused) = saved_options(&format!("[raw_block]\n{text}"));
            assert_eq!(refused, Vec::new(), "with {on}");
            for raw in RAW_BLOCK_REGISTRY {
                let o = opts.iter().find(|o| o.def.key == raw.key).unwrap_or_else(|| panic!("{} has no option", raw.key));
                let got = o.wanted.map(|i| o.def.choices[i].value);
                match raw.kind {
                    BlockKind::Bool => assert_eq!(got, Some(f64::from(u8::from(on))), "{} = {on}", raw.key),
                    _ => assert!(got.is_some(), "{} was not applied", raw.key),
                }
            }
        }
    }

    #[test]
    fn a_launcher_file_with_frame_generation_off_starts_without_a_refused_option() {
        let (opts, refused) = saved_options("[graphics]\nfg_backend = \"off\"\nfg_multiplier = \"2x\"\n");
        assert_eq!(refused, Vec::new());
        let generator = opts.iter().find(|o| o.def.key == "frame_generator").expect("frame_generator option");
        assert_eq!(generator.wanted, None);
    }

    #[test]
    fn every_saved_raw_value_lands_at_its_block_offset_as_its_engine_number() {
        use larp_game::settings::Kind;
        use larp_settings_core::registry::{BlockKind, RAW_BLOCK_REGISTRY};
        let text: String = RAW_BLOCK_REGISTRY
            .iter()
            .map(|raw| match raw.kind {
                BlockKind::Bool => format!("{} = true\n", raw.key),
                _ => format!("{} = \"{}\"\n", raw.key, raw.choices.last().expect("choices").text),
            })
            .collect();
        let stamps = super::boot::raw_stamps(&larp_settings_core::toml::LmbDoc::parse(&format!("[raw_block]\n{text}")));
        assert_eq!(stamps.len(), RAW_BLOCK_REGISTRY.len());
        let mut copy = vec![0u128; BLOCK_SIZE.div_ceil(16)];
        let block = copy.as_mut_ptr().cast::<u8>();
        for stamp in &stamps {
            assert!(unsafe { super::stamp_raw(block, stamp) }, "{}", stamp.key);
        }
        for raw in RAW_BLOCK_REGISTRY {
            let (kind, want) = match raw.kind {
                BlockKind::Bool => (Kind::Bool, 1.0),
                BlockKind::U32 => (Kind::U32, raw.choices.last().expect("choices").value),
                BlockKind::I32 => (Kind::I32, raw.choices.last().expect("choices").value),
                BlockKind::F32 => (Kind::F32, raw.choices.last().expect("choices").value),
                BlockKind::Resolution => unreachable!("{} is a raw size", raw.key),
            };
            assert_eq!(unsafe { super::read(block, raw.offset, kind) }, want, "{} at {:#x}", raw.key, raw.offset);
        }
    }

    #[test]
    fn depth_of_field_parsing_and_change_hook() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use super::{dof_enabled, parse_dof_value, set_dof_change_hook, set_dof_enabled};

        assert_eq!(parse_dof_value("on"), Some(true));
        assert_eq!(parse_dof_value("1"), Some(true));
        assert_eq!(parse_dof_value("default"), Some(true));
        assert_eq!(parse_dof_value("off"), Some(false));
        assert_eq!(parse_dof_value("0"), Some(false));
        assert_eq!(parse_dof_value(" false "), Some(false));
        assert_eq!(parse_dof_value("blurry"), None);

        static SEEN_CALLS: AtomicUsize = AtomicUsize::new(0);
        static LAST_STATE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
        fn hook(on: bool) {
            SEEN_CALLS.fetch_add(1, Ordering::Relaxed);
            LAST_STATE.store(on, Ordering::Relaxed);
        }

        let prev = dof_enabled();
        set_dof_enabled(true);
        set_dof_change_hook(hook);
        let calls_after_reg = SEEN_CALLS.load(Ordering::Relaxed);
        assert!(calls_after_reg >= 1);
        assert!(LAST_STATE.load(Ordering::Relaxed));

        set_dof_enabled(false);
        assert!(!dof_enabled());
        assert!(!LAST_STATE.load(Ordering::Relaxed));
        assert_eq!(SEEN_CALLS.load(Ordering::Relaxed), calls_after_reg + 1);

        set_dof_enabled(prev);
    }

    #[test]
    fn bvh_quality_parses_ultra_plus_and_lod_hold_restores_clobbered_value() {
        use super::{lod_hold, parse};
        let bvh = SETTINGS.iter().find(|s| s.key == "bvh_quality").unwrap();
        assert_eq!(parse(bvh, "ultra+"), Some(Some(4)));
        assert_eq!(parse(bvh, "ultra_plus"), Some(Some(4)));
        assert_eq!(bvh.choices[4].value, 4.0);

        let mut global: u32 = 1.0f32.to_bits();
        let addr = std::ptr::addr_of_mut!(global) as usize;
        let want = 2.5f32.to_bits();
        assert_eq!(lod_hold(want, addr), Some(1.0f32.to_bits()));
        assert_eq!(f32::from_bits(global), 2.5);
        // No rewrite when already equal
        assert_eq!(lod_hold(want, addr), None);
        // Clobbered to 0.0 -> restored immediately
        global = 0.0f32.to_bits();
        assert_eq!(lod_hold(want, addr), Some(0.0f32.to_bits()));
        assert_eq!(f32::from_bits(global), 2.5);
    }

    #[test]
    fn skodar_frame_generator_applies_before_upscaler_and_texture_bias() {
        use super::{Opt, apply_startup_with, file, ours, parse};
        use larp_game::settings::When;

        let parsed = file::File::parse("[picture]\nupscaler = dlss\ntexture_bias = auto\nframe_generator = skodar\n");
        let mut opts: Vec<Opt> = SETTINGS
            .iter()
            .map(|def| Opt { def, wanted: None, running: None, launch_value: None, queued: None, title: None, env: None })
            .collect();
        for e in parsed.entries() {
            let o = opts.iter_mut().find(|o| o.def.key == e.key).expect("known key");
            o.wanted = parse(o.def, e.value).expect("valid value");
        }

        let mut seen = Vec::new();
        let mut dlss_before_upscaler = None;
        let mut dlss_before_texture_bias = None;
        apply_startup_with(&mut opts, |target, value| {
            seen.push((target, value));
            if target == Target::Upscaler {
                dlss_before_upscaler = Some(larp_gpu::dlssfg::dlss_generator_selected());
            }
            if target == Target::TextureBias {
                dlss_before_texture_bias = Some(larp_gpu::dlssfg::dlss_generator_selected());
            }
            if matches!(
                target,
                Target::FrameGenerator | Target::Upscaler | Target::UpscalerScale | Target::TextureBias
            ) {
                ours(target, value);
            }
        });

        let pos = |t: Target| seen.iter().position(|(x, _)| *x == t).expect("target applied");
        assert!(pos(Target::FrameGenerator) < pos(Target::Upscaler));
        assert!(pos(Target::FrameGenerator) < pos(Target::UpscalerScale));
        assert!(pos(Target::FrameGenerator) < pos(Target::TextureBias));
        assert!(pos(Target::NvapiCvv) < pos(Target::Upscaler));
        assert_eq!(dlss_before_upscaler, Some(true));
        assert_eq!(dlss_before_texture_bias, Some(true));
        assert!(larp_gpu::dlssfg::dlss_generator_selected());

        // Restore global generator state so sibling tests are unaffected.
        larp_gpu::dlssfg::ask_generator(None);
        larp_gpu::dlss::ask_upscaler(None);
        larp_gpu::sampler::set_upscaler_bias(-1.0);

        // Verify F10 metadata: switching to or from skodar reports When::Start,
        // while switching between live generators stays When::Now.
        let fg_def = SETTINGS.iter().find(|s| s.key == "frame_generator").unwrap();
        let dlss = parse(fg_def, "dlss").unwrap();
        let fsr = parse(fg_def, "fsr").unwrap();
        let skodar = parse(fg_def, "skodar").unwrap();
        let mut opt = Opt { def: fg_def, wanted: dlss, running: dlss, launch_value: None, queued: None, title: None, env: None };
        assert_eq!(opt.when(true), When::Now);
        opt.wanted = fsr;
        assert_eq!(opt.when(true), When::Now);
        opt.wanted = skodar;
        assert!(matches!(opt.when(true), When::Start(_)));
        opt.running = skodar;
        opt.wanted = dlss;
        assert!(matches!(opt.when(true), When::Start(_)));
    }

    #[test]
    fn the_resolved_pipeline_value_starts_the_title_while_the_saved_choice_is_kept() {
        let opt_for = |key: &str, saved: &str| {
            let def = SETTINGS.iter().find(|s| s.key == key).unwrap();
            let pick = parse(def, saved).unwrap();
            Opt { def, wanted: pick, running: pick, launch_value: None, queued: None, title: None, env: None }
        };
        let mut opts = vec![opt_for("frame_generation", "4x"), opt_for("reflex", "off"), opt_for("upscaler", "dlss")];
        let resolved = |var: &str| match var {
            "LARP_FRAME_GENERATION" => Some("2x".to_owned()),
            "LARP_REFLEX" => Some("on".to_owned()),
            _ => None,
        };
        hold_resolved_pipeline(&mut opts, resolved);
        let mut applied = Vec::new();
        apply_startup_with(&mut opts, |target, value| applied.push((target, value)));
        let given = |key: &str| {
            let def = SETTINGS.iter().find(|s| s.key == key).unwrap();
            applied.iter().find(|(target, _)| *target == def.target).and_then(|(_, value)| *value)
        };
        let value_of = |key: &str, text: &str| {
            let def = SETTINGS.iter().find(|s| s.key == key).unwrap();
            def.choices[parse(def, text).unwrap().unwrap()].value
        };
        assert_eq!(given("frame_generation"), Some(value_of("frame_generation", "2x")));
        assert_eq!(given("reflex"), Some(value_of("reflex", "on")));
        assert_eq!(given("upscaler"), Some(value_of("upscaler", "dlss")));
        assert_eq!(opts[0].wanted, parse(opts[0].def, "4x").unwrap());
    }

    #[test]
    fn only_a_generator_other_than_dlss_waits_for_the_restart_under_the_streamline_proxy() {
        let def = SETTINGS.iter().find(|s| s.key == "frame_generator").unwrap();
        let dlss = parse(def, "dlss").unwrap();
        let mut opt = Opt { def, wanted: dlss, running: dlss, launch_value: None, queued: None, title: None, env: None };
        for proxied in [false, true] {
            super::STREAMLINE_ARMED.set(Some(proxied));
            for (i, choice) in def.choices.iter().enumerate() {
                opt.wanted = Some(i);
                let waits = matches!(opt.when(true), super::When::Start(_));
                assert_eq!(waits, matches!(choice.text, "skodar" | "xess") || (proxied && choice.text != "dlss"), "{proxied} {}", choice.text);
            }
            opt.wanted = None;
            assert_eq!(opt.when(true), super::When::Now, "{proxied} default");
        }
        super::STREAMLINE_ARMED.set(None);
    }

    #[test]
    fn every_choice_reaches_its_readers() {
        let mut no_variable = Vec::new();
        for s in SETTINGS {
            for (i, c) in s.choices.iter().enumerate() {
                assert_eq!(parse(s, c.text), Some(Some(i)), "{} {}", s.key, c.text);
            }
            if s.env.is_some() && !super::env_takes_every_choice(s) {
                no_variable.push(s.key);
            }
        }
        assert_eq!(no_variable, ["hdr_gamma_correction", "hdr_hue_processor", "hdr_per_channel", "hdr_renodx_upgrade"]);
        let restarting: Vec<&str> = SETTINGS.iter().filter(|s| super::restarts_title(s)).map(|s| s.key).collect();
        assert_eq!(restarting.len(), 4, "{restarting:?}");
        assert!(restarting.contains(&"frame_generator"));
        let unlocked: Vec<&str> = SETTINGS.iter().filter(|s| s.env.is_some() && !super::env_locks(s)).map(|s| s.key).collect();
        assert!(unlocked.contains(&"texture_bias") && unlocked.contains(&"hdr_tonemap") && !unlocked.contains(&"frame_rate"));
    }

    #[test]
    fn start_rows_reach_their_readers() {
        use crate::modules::gameinput::mouse::{AutoCenterMode, ControlsMode};
        let rows = super::start_rows();
        let row = |k: &str| rows.iter().find(|r| r.key == k).unwrap_or_else(|| panic!("{k}"));
        assert_eq!(row("panel_scale").default, Some("100"));
        assert_eq!(row("controls").default, Some("auto"));
        assert_eq!([row("stream_budget").default, row("mixed_input").default, row("panel_shown").default], [None; 3]);
        assert_eq!(row("depth_of_field").variable, Some("LARP_DOF"));
        assert_eq!(row("weather_fix").variable, Some("LARP_WEATHER_FIX"));
        assert_eq!(row("rain_fix").variable, Some("LARP_RAIN_FIX"));
        assert_eq!(row("mixed_input").variable, Some("LARP_MIXED_INPUT"));
        assert_eq!(row("stream_budget").variable, None);
        assert!(["mixed_input", "depth_of_field", "rain_fix", "panel_scale", "sensitivity", "display_mode"].iter().all(|k| row(k).live));
        assert!(["advisor", "fg_backend", "controls", "stream_budget", "aim_vignette", "weather_fix"].iter().all(|k| !row(k).live));
        assert!(!row("panel_shown").kept && row("panel_scale").kept);
        for r in &rows {
            assert!(r.default.is_none_or(|d| r.values.contains(&d)), "{}", r.key);
        }
        for v in &row("depth_of_field").values {
            assert_eq!(super::parse_dof_value(v), Some(*v == "on"));
        }
        for v in &row("mixed_input").values {
            assert_eq!(super::parse_dof_value(v), Some(*v == "on"));
            for mode in [ControlsMode::Pad, ControlsMode::Mnk] {
                assert_eq!(crate::modules::gameinput::parse_mixed_input_env(Some(v), mode), *v == "on");
            }
        }
        for v in &row("vehicle_auto_center").values {
            assert_eq!(AutoCenterMode::parse(v).map(AutoCenterMode::ini_value), Some(*v));
        }
        for v in &row("sensitivity").values {
            assert!(v.parse::<f32>().is_ok_and(|n| n > 0.05), "{v}");
        }
        for key in ["invert_y", "wheel_invert"] {
            assert_eq!(row(key).values, ["0", "1"]);
        }
    }

    #[test]
    fn texture_bias_explicit_env_seeds_startup_and_stays_f10_editable() {
        use super::{Opt, apply_startup_with, env_value, parse};

        let def = SETTINGS.iter().find(|s| s.key == "texture_bias").expect("texture_bias exists");
        let zero_pick = parse(def, "0").expect("valid choice");
        let auto_pick = parse(def, "auto").expect("valid choice");
        let half_pick = parse(def, "0.5").expect("valid choice");

        for (label, initial_wanted) in [
            ("unset", None),
            ("saved auto", auto_pick),
            ("saved 0.5", half_pick),
        ] {
            let mut opts = vec![Opt {
                def,
                wanted: initial_wanted,
                running: None,
                launch_value: None,
                queued: None,
                title: None,
                env: env_value(def, "0").map(|v| ("0".to_owned(), v)),
            }];
            let mut applied = Vec::new();
            apply_startup_with(&mut opts, |t, v| applied.push((t, v)));
            assert_eq!(applied, [(Target::TextureBias, Some(0.0))], "{label}");
            assert!(opts[0].env.is_none(), "{label}: must remain unlocked for F10");
            assert_eq!(opts[0].wanted, zero_pick, "{label}: wanted seeded to 0");
            assert_eq!(opts[0].running, zero_pick, "{label}: running seeded to 0");
            assert_eq!(opts[0].written(), Some(0.0), "{label}");
        }

        // Off-grid manual env value (within 0.0..=2.0) passes exact float without quantization
        // and clears stale saved auto while remaining unlocked for F10.
        let mut off_grid = vec![Opt {
            def,
            wanted: auto_pick,
            running: None,
            launch_value: None,
            queued: None,
            title: None,
            env: env_value(def, "0.1").map(|v| ("0.1".to_owned(), v)),
        }];
        let mut applied = Vec::new();
        apply_startup_with(&mut off_grid, |t, v| applied.push((t, v)));
        assert_eq!(applied, [(Target::TextureBias, Some(0.1))]);
        assert!(off_grid[0].env.is_none());
        assert_eq!(off_grid[0].wanted, None);
    }

    #[test]
    fn texture_bias_auto_env_preserves_saved_ini_and_default() {
        use super::{Opt, apply_startup_with, env_value, parse};

        let def = SETTINGS.iter().find(|s| s.key == "texture_bias").expect("texture_bias exists");
        let half_pick = parse(def, "0.5").expect("valid choice");
        for curve in [" NVIDIA ", "nyquist", " Soft "] {
            assert_eq!(env_value(def, curve), env_value(def, "auto"), "{curve}");
        }
        assert_eq!(env_value(def, "auto"), Some(-1.0));

        let mut saved = vec![Opt {
            def,
            wanted: half_pick,
            running: None,
            launch_value: None,
            queued: None,
            title: None,
            env: env_value(def, "auto").map(|v| ("auto".to_owned(), v)),
        }];
        let mut applied = Vec::new();
        apply_startup_with(&mut saved, |t, v| applied.push((t, v)));
        assert_eq!(applied, [(Target::TextureBias, Some(0.5))]);
        assert!(saved[0].env.is_none());
        assert_eq!(saved[0].wanted, half_pick);
        assert_eq!(saved[0].running, half_pick);

        let mut default_ini = vec![Opt {
            def,
            wanted: None,
            running: None,
            launch_value: None,
            queued: None,
            title: None,
            env: env_value(def, "auto").map(|v| ("auto".to_owned(), v)),
        }];
        let mut applied_default = Vec::new();
        apply_startup_with(&mut default_ini, |t, v| applied_default.push((t, v)));
        assert_eq!(applied_default, [(Target::TextureBias, None)]);
        assert!(default_ini[0].env.is_none());
        assert_eq!(default_ini[0].wanted, None);
        assert_eq!(default_ini[0].running, None);
    }

    #[test]
    fn hdr_tonemap_env_seeds_unset_options_while_preserving_saved_ini_and_f10_unlock() {
        use super::{Opt, apply_startup_with, env_value, parse};

        let game_nits = SETTINGS.iter().find(|s| s.key == "hdr_game_nits").expect("hdr_game_nits exists");
        let tonemap = SETTINGS.iter().find(|s| s.key == "hdr_tonemap").expect("hdr_tonemap exists");
        let peak_nits = SETTINGS.iter().find(|s| s.key == "hdr_peak_nits").expect("hdr_peak_nits exists");
        let gamma = SETTINGS.iter().find(|s| s.key == "hdr_gamma_correction").expect("hdr_gamma_correction exists");

        // Unset settings.ini entries seed from LARP_HDR_* env vars and clear o.env.
        let mut opts = vec![
            Opt {
                def: game_nits,
                wanted: None,
                running: None,
                launch_value: None,
                queued: None,
                title: None,
                env: env_value(game_nits, "200").map(|v| ("200".to_owned(), v)),
            },
            Opt {
                def: tonemap,
                wanted: parse(tonemap, "aces").expect("aces choice"),
                running: None,
                launch_value: None,
                queued: None,
                title: None,
                env: env_value(tonemap, "renodrt").map(|v| ("renodrt".to_owned(), v)),
            },
            Opt {
                def: peak_nits,
                wanted: None,
                running: None,
                launch_value: None,
                queued: None,
                title: None,
                env: env_value(peak_nits, "1037").map(|v| ("1037".to_owned(), v)),
            },
            Opt {
                def: gamma,
                wanted: None,
                running: None,
                launch_value: None,
                queued: None,
                title: None,
                env: env_value(gamma, "2.2").map(|v| ("2.2".to_owned(), v)),
            },
        ];
        let mut applied = Vec::new();
        apply_startup_with(&mut opts, |t, v| applied.push((t, v)));

        assert_eq!(
            applied,
            [
                (Target::HdrTonemap { field: 2 }, Some(200.0)),
                (Target::HdrTonemap { field: 0 }, Some(2.0)),
                (Target::HdrTonemap { field: 1 }, Some(1037.0)),
                (Target::HdrTonemap { field: 17 }, Some(1.0)),
            ]
        );
        assert!(opts.iter().all(|o| o.env.is_none()), "all HDR options stay unlocked for F10");
        assert_eq!(opts[0].wanted, parse(game_nits, "200").unwrap());
        assert_eq!(opts[0].running, parse(game_nits, "200").unwrap());
        assert_eq!(opts[1].wanted, parse(tonemap, "aces").unwrap(), "saved F10 tonemap wins over launcher env");
        assert_eq!(opts[2].wanted, None, "off-grid peak nits passes exact startup float without snapping");
        assert_eq!(opts[3].wanted, parse(gamma, "2.2").unwrap(), "gamma 2.2 maps to choice 1.0, not 2.2");
    }
}
