//! Experimental minimap placement and scale, applied before HUD composition.
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

static EDGES: AtomicBool = AtomicBool::new(false);
static SCALE: AtomicU32 = AtomicU32::new(1.0f32.to_bits());
static LIVE: AtomicBool = AtomicBool::new(false);
static AUTO_VIRTUAL: AtomicBool = AtomicBool::new(false);
static ACTIVE_STAGE: AtomicU64 = AtomicU64::new(0);

/// Enable the virtual HUD stage automatically when the output layout needs it
/// and the user did not explicitly set `LARP_EXPERIMENTAL_VIRTUAL_HUD`.
pub fn enable_auto_virtual_hud() {
    AUTO_VIRTUAL.store(true, Ordering::Release);
}

pub fn enable_live(stage: (u32, u32)) {
    set_active_virtual_size(stage);
    LIVE.store(true, Ordering::Release);
}

pub fn live() -> bool {
    LIVE.load(Ordering::Acquire)
}

pub fn set_active_virtual_size(stage: (u32, u32)) {
    ACTIVE_STAGE.store(u64::from(stage.0) | u64::from(stage.1) << 32, Ordering::Release);
}

pub fn active_virtual_size() -> Option<(u32, u32)> {
    let value = ACTIVE_STAGE.load(Ordering::Acquire);
    (value != 0).then_some((value as u32, (value >> 32) as u32))
}

/// The most pixels an interface plane may have: the title's own target heap
/// holds this much beside its picture (12900x5400 ran out of it).
const MOST_PIXELS: u64 = 6450 * 2700;

/// The interface plane for a wide output with `screen edges`: the authored
/// layout at the output's shape. A `scale` that would need more than the
/// title has room for is left out. None: the interface stays 16:9.
fn wide_stage(output: (u32, u32), edges: bool, scale: f32) -> Option<(u32, u32)> {
    let wide = |(w, h): (u32, u32)| h != 0 && u64::from(w) * 9 > u64::from(h) * 16;
    if !edges || !wide(output) {
        return None;
    }
    [scale, 1.0]
        .into_iter()
        .filter_map(|scale| virtual_size(output, true, scale))
        .find(|&(w, h)| u64::from(w) * u64::from(h) <= MOST_PIXELS)
}

/// The converted title: lays the whole interface out for `output`, once, before
/// the title starts. What it chose, for the boot cells ([`native_wide_hud`]).
pub fn choose_native_wide_hud(output: (u32, u32)) -> Option<(u32, u32)> {
    let scale = f32::from_bits(SCALE.load(Ordering::Relaxed));
    let stage = wide_stage(output, selected_edges(), scale)?;
    enable_auto_virtual_hud();
    if !virtual_hud() {
        // LARP_EXPERIMENTAL_VIRTUAL_HUD=0
        return None;
    }
    set_active_virtual_size(stage);
    Some(stage)
}

/// The wide interface plane this run has, if any.
pub fn native_wide_hud() -> Option<(u32, u32)> {
    virtual_hud().then(active_virtual_size).flatten()
}

pub fn ask_placement(value: f64) {
    EDGES.store(value == 1.0, Ordering::Relaxed);
}

pub fn ask_scale(value: f64) {
    let value = if value.is_finite() { value.clamp(0.5, 1.5) as f32 } else { 1.0 };
    SCALE.store(value.to_bits(), Ordering::Relaxed);
}

/// `LARP_EXPERIMENTAL_VIRTUAL_HUD=1`: the experimental virtual HUD, read
/// once for the run (`Some(true)` for `"1"`, `Some(false)` for `"0"`, else
/// `None` so an automatic native layout can opt in).
pub fn virtual_hud() -> bool {
    static EXPLICIT: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let explicit = *EXPLICIT.get_or_init(|| {
        let value = std::env::var("LARP_EXPERIMENTAL_VIRTUAL_HUD").ok();
        virtual_hud_explicit(value.as_deref())
    });
    explicit.unwrap_or_else(|| AUTO_VIRTUAL.load(Ordering::Acquire))
}

fn virtual_hud_explicit(value: Option<&str>) -> Option<bool> {
    match value.map(str::trim) {
        Some("1") => Some(true),
        Some("0") => Some(false),
        _ => None,
    }
}

pub(crate) fn active() -> bool {
    !virtual_hud()
        && larp_core::NATIVE_OUTPUT.get().is_some()
        && (EDGES.load(Ordering::Relaxed) || f32::from_bits(SCALE.load(Ordering::Relaxed)) != 1.0)
}

/// Virtual dimensions used for layout. A larger virtual surface makes the
/// authored UI proportionally smaller when the title maps it to the output.
/// The centered mode uses the 16:9 authored stage, while the edge mode
/// spans the actual output aspect ratio.
pub(crate) fn virtual_size(output: (u32, u32), edges: bool, scale: f32) -> Option<(u32, u32)> {
    let (width, height) = output;
    if width == 0 || height == 0 || !scale.is_finite() || !(0.5..=1.5).contains(&scale) {
        return None;
    }
    let (base_width, base_height) = if u64::from(width) * 9 < u64::from(height) * 16 {
        // Taller than 16:9 (e.g. 2560x1600 / 1920x1200): allocate the full 16:10 UI/map stage.
        let base_width = 3840.0_f64 / f64::from(scale);
        let base_height = base_width * f64::from(height) / f64::from(width);
        (base_width, base_height)
    } else {
        let base_height = 2160.0_f64 / f64::from(scale);
        let base_width = if edges {
            base_height * f64::from(width) / f64::from(height)
        } else {
            base_height * 16.0 / 9.0
        };
        (base_width, base_height)
    };
    if base_width > 16384.0 || base_height > 16384.0 {
        return None;
    }
    Some((base_width.round() as u32, base_height.round() as u32))
}

/// Whether the screen-edge layout was selected for this run.
pub fn selected_edges() -> bool {
    EDGES.load(Ordering::Relaxed)
}

/// Read the choices fixed for this run before title initialization.
pub fn selected_virtual_size(output: (u32, u32)) -> Option<(u32, u32)> {
    virtual_size(
        output,
        EDGES.load(Ordering::Relaxed),
        f32::from_bits(SCALE.load(Ordering::Relaxed)),
    )
}

pub(crate) fn viewport(
    original: windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT,
    minimap: bool,
) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT> {
    if !active() {
        return None;
    }
    let &(width, height) = larp_core::NATIVE_OUTPUT.get()?;
    let edges = EDGES.load(Ordering::Relaxed);
    let scale = f32::from_bits(SCALE.load(Ordering::Relaxed));
    let (left, top, viewport_width, viewport_height) =
        viewport_rect((width, height), minimap, edges, scale)?;
    Some(windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT {
        TopLeftX: left,
        TopLeftY: top,
        Width: viewport_width,
        Height: viewport_height,
        ..original
    })
}

fn viewport_rect(
    output: (u32, u32),
    minimap: bool,
    selected_edges: bool,
    selected_scale: f32,
) -> Option<(f32, f32, f32, f32)> {
    let (width, height) = output;
    if width == 0 || height == 0 {
        return None;
    }
    let scale = if minimap { selected_scale } else { 1.0 };
    let edges = minimap && selected_edges;
    virtual_size(output, edges, scale)?;
    let ratio = (height as f32 * 16.0) / (width as f32 * 9.0);
    if u64::from(width) * 9 < u64::from(height) * 16 {
        let h = 2160.0 * ratio * scale;
        let top = if edges {
            2160.0 * (1.0 - scale)
        } else {
            1080.0 * (1.0 - ratio) + 2160.0 * ratio * (1.0 - scale)
        };
        return Some((0.0, top, 3840.0 * scale, h));
    }
    let left = if edges { 0.0 } else { 1920.0 * (1.0 - ratio) };
    Some((
        left,
        2160.0 * (1.0 - scale),
        3840.0 * ratio * scale,
        2160.0 * scale,
    ))
}

#[cfg(test)]
mod tests {
    use super::{viewport_rect, virtual_hud_explicit, virtual_size, wide_stage};

    #[test]
    fn a_wide_output_with_screen_edges_gets_an_interface_of_its_shape() {
        for (output, stage) in [
            ((5120, 1440), (7680, 2160)),
            ((3440, 1440), (5160, 2160)),
            ((2560, 1080), (5120, 2160)),
            ((3840, 1600), (5184, 2160)),
            ((5120, 2160), (5120, 2160)),
        ] {
            assert_eq!(wide_stage(output, true, 1.0), Some(stage));
            assert_eq!(wide_stage(output, false, 1.0), None, "centered stays as it was");
        }
        for output in [(3840, 2160), (2560, 1440), (2560, 1600), (1920, 1200), (0, 0), (1920, 0)] {
            assert_eq!(wide_stage(output, true, 1.0), None, "{output:?}");
        }
        assert_eq!(wide_stage((5120, 1440), true, 1.25), Some((6144, 1728)), "larger");
        // Smaller than the title has room for: the usual size.
        assert_eq!(wide_stage((5120, 1440), true, 0.5), Some((7680, 2160)));
        assert_eq!(wide_stage((5120, 1440), true, f32::NAN), Some((7680, 2160)));
    }

    /// cmd keeps the space in `set LARP_EXPERIMENTAL_VIRTUAL_HUD=1 && larp ...`.
    #[test]
    fn explicit_virtual_hud_env_allows_opt_in_and_opt_out() {
        for on in ["1", "1 ", " 1", "1\r\n"] {
            assert_eq!(virtual_hud_explicit(Some(on)), Some(true), "{on:?} turns it on");
        }
        assert_eq!(virtual_hud_explicit(Some("0")), Some(false));
        for unset in ["", " ", "10", "on"] {
            assert_eq!(virtual_hud_explicit(Some(unset)), None, "{unset:?} leaves auto");
        }
        assert_eq!(virtual_hud_explicit(None), None);
    }

    #[test]
    fn virtual_dimensions_preserve_layout_across_aspects_and_scales() {
        assert_eq!(virtual_size((3440, 1440), false, 1.0), Some((3840, 2160)));
        assert_eq!(virtual_size((3440, 1440), true, 1.0), Some((5160, 2160)));
        assert_eq!(virtual_size((3440, 1440), true, 0.75), Some((6880, 2880)));
        assert_eq!(virtual_size((5120, 1440), true, 1.0), Some((7680, 2160)));
        assert_eq!(virtual_size((2560, 1600), false, 1.0), Some((3840, 2400)));
        assert_eq!(virtual_size((2560, 1600), true, 1.0), Some((3840, 2400)));
        assert_eq!(virtual_size((1920, 1200), false, 1.0), Some((3840, 2400)));
        assert_eq!(virtual_size((1920, 1200), true, 1.0), Some((3840, 2400)));
        assert_eq!(virtual_size((2560, 1440), true, 1.0), Some((3840, 2160)));
        assert_eq!(virtual_size((0, 1440), true, 1.0), None);
        assert_eq!(virtual_size((3440, 1440), true, f32::NAN), None);
        assert_eq!(virtual_size((16384, 360), true, 0.5), None);
    }

    #[test]
    fn screen_edge_radar_uses_the_selected_ultrawide_viewport() {
        let (left, top, width, height) = viewport_rect((3440, 1440), true, true, 1.0).unwrap();
        assert_eq!(left, 0.0);
        assert_eq!(top, 0.0);
        assert!((width - 2857.67).abs() < 0.02);
        assert_eq!(height, 2160.0);

        let (left_75, top_75, width_75, height_75) =
            viewport_rect((3440, 1440), true, true, 0.75).unwrap();
        assert_eq!(left_75, 0.0);
        assert_eq!(top_75, 540.0);
        assert!((width_75 - 2143.26).abs() < 0.02);
        assert_eq!(height_75, 1620.0);

        let (left_2560, _, width_2560, _) = viewport_rect((2560, 1080), true, true, 1.0).unwrap();
        assert_eq!(left_2560, 0.0);
        assert!((width_2560 - 2880.0).abs() < 0.02);

        let (left_32x9, _, width_32x9, _) = viewport_rect((5120, 1440), true, true, 1.0).unwrap();
        assert_eq!(left_32x9, 0.0);
        assert!((width_32x9 - 1920.0).abs() < 0.02);

        assert_eq!(
            viewport_rect((2560, 1440), true, true, 1.0),
            Some((0.0, 0.0, 3840.0, 2160.0)),
        );
        assert_eq!(
            viewport_rect((3840, 2160), true, true, 1.0),
            viewport_rect((3840, 2160), true, false, 1.0),
        );
        let (left, top, width, height) = viewport_rect((3440, 1440), true, false, 1.0).unwrap();
        assert!((left - 491.16).abs() < 0.02);
        assert_eq!(top, 0.0);
        assert!((width - 2857.67).abs() < 0.02);
        assert_eq!(height, 2160.0);
        assert_eq!(
            viewport_rect((3440, 1440), false, true, 1.0),
            viewport_rect((3440, 1440), false, false, 1.0),
        );
    }

    #[test]
    fn a_3840x1600_radar_keeps_its_16_9_width_at_the_screen_edge_and_in_the_middle() {
        let (edge_left, edge_top, edge_width, edge_height) = viewport_rect((3840, 1600), true, true, 1.0).unwrap();
        assert_eq!((edge_left, edge_top, edge_height), (0.0, 0.0, 2160.0));
        assert!((edge_width - 2844.44).abs() < 0.02);
        let (small_left, small_top, small_width, small_height) =
            viewport_rect((3840, 1600), true, true, 0.75).unwrap();
        assert_eq!((small_left, small_top, small_height), (0.0, 540.0, 1620.0));
        assert!((small_width - 2133.33).abs() < 0.02);
        let (left, top, width, height) = viewport_rect((3840, 1600), true, false, 1.0).unwrap();
        assert!((left - 497.78).abs() < 0.02);
        assert_eq!(top, 0.0);
        assert!((width - 2844.44).abs() < 0.02);
        assert_eq!(height, 2160.0);
        assert_eq!(
            viewport_rect((3840, 1600), false, true, 1.0),
            viewport_rect((3840, 1600), false, false, 1.0),
        );
    }

    #[test]
    fn viewport_geometry_covers_portrait_16_10_and_changed_output_sizes() {
        let (portrait_left, portrait_top, portrait_width, portrait_height) =
            viewport_rect((1440, 2560), true, true, 1.0).unwrap();
        assert_eq!((portrait_left, portrait_top, portrait_width), (0.0, 0.0, 3840.0));
        assert!((portrait_height - 6826.67).abs() < 0.5);

        let (pillarbox_left, _, pillarbox_width, _) =
            viewport_rect((2560, 1080), true, false, 1.0).unwrap();
        assert!((pillarbox_left - 480.0).abs() < 0.02);
        assert!((pillarbox_width - 2880.0).abs() < 0.02);

        for res in [(2560, 1600), (1920, 1200)] {
            let (left, top, width, height) = viewport_rect(res, true, false, 1.0).unwrap();
            assert_eq!(left, 0.0, "{res:?}");
            assert!((top - (-120.0)).abs() < 0.5, "{res:?}");
            assert_eq!(width, 3840.0, "{res:?}");
            assert!((height - 2400.0).abs() < 0.5, "{res:?}");

            let (e_left, e_top, e_width, e_height) = viewport_rect(res, true, true, 1.0).unwrap();
            assert_eq!((e_left, e_top, e_width), (0.0, 0.0, 3840.0), "{res:?}");
            assert!((e_height - 2400.0).abs() < 0.5, "{res:?}");
        }

        let original = viewport_rect((3440, 1440), true, false, 1.0).unwrap();
        let resized = viewport_rect((5120, 1440), true, false, 1.0).unwrap();
        assert_ne!(original, resized);
        assert!((resized.0 - 960.0).abs() < 0.02);
        assert!((resized.2 - 1920.0).abs() < 0.02);
    }
}
