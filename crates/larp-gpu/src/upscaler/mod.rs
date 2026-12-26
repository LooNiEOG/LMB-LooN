pub(crate) mod camera;
pub mod control;
pub mod hosted_shim;
pub(crate) mod mask_combine;
pub(crate) mod ngx;
pub(crate) mod streamline;

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};
use std::sync::{Arc, Mutex, MutexGuard, Weak};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATES, ID3D12Resource,
};
use windows::core::Interface;

use crate::ffx::Library;
use crate::fsr::{
    DittoNativeBackend, FsrNativeBackend, NativePcTexture, NativePcUpscaleConfig, NativePcUpscaleInput,
};
use crate::host::HostList;
use crate::object::This;
use crate::rrdecode::frontdoor::{GuideRequest, PtGuideOverrides, evaluate_guides};
use crate::rrdecode::{Outputs, RecordError};
pub use crate::rrdecode::{set_specular_motion_enabled, specular_motion_enabled};
use crate::xess::XessNativeBackend;
use control::{DITTO, DLSS, DLSS_RR, FSR, RrMaskMode, XESS};

/// One upscaler's inputs for one frame: host resources in their shader-read
/// states (the output writable), sizes, and the camera's true near and far.
pub struct UpscaleInputs<'a> {
    pub color: &'a ID3D12Resource,
    pub depth: &'a ID3D12Resource,
    pub vectors: &'a ID3D12Resource,
    pub exposure: Option<&'a ID3D12Resource>,
    pub output: &'a ID3D12Resource,
    pub(crate) descs: Option<&'a Descs>,
    pub render: [u32; 2],
    pub display: [u32; 2],
    pub jitter: [f32; 2],
    pub vectors_scale: [f32; 2],
    pub vectors_jittered: bool,
    pub frame_ms: f32,
    pub pre_exposure: f32,
    pub near: f32,
    pub far: f32,
    pub vfov_rad: f32,
    pub depth_inverted: bool,
    pub hdr: bool,
    pub auto_exposure: bool,
    pub reset: bool,
    pub simulation: u64,
}

pub(crate) struct Descs {
    color: D3D12_RESOURCE_DESC,
    depth: D3D12_RESOURCE_DESC,
    vectors: D3D12_RESOURCE_DESC,
    exposure: Option<D3D12_RESOURCE_DESC>,
    output: D3D12_RESOURCE_DESC,
}

impl Descs {
    fn of(frame: &TitleFrame) -> Option<Self> {
        let desc = |at: usize| crate::resource::with_host_side(at as This, |copy, _| *copy.desc());
        Some(Descs {
            color: desc(frame.color)?,
            depth: desc(frame.depth)?,
            vectors: desc(frame.vectors)?,
            exposure: desc(frame.exposure),
            output: desc(frame.output)?,
        })
    }
}

/// What an evaluation did with the frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Evaluated {
    pub reconstructed: bool,
    pub reset: bool,
}

pub(crate) trait PcUpscaler: Send {
    fn phase_count(&self, render: u32, display: u32) -> i32;
    fn record(&mut self, list: &HostList, inputs: &UpscaleInputs<'_>) -> Result<Evaluated, &'static str>;
    fn invalidate_history(&mut self);
    fn vram_bytes(&self) -> u64 {
        0
    }
    fn lists_done(&mut self) {}
}

static PATH_TRACED: Mutex<Option<PtGuideOverrides>> = Mutex::new(None);
static PATH_TRACED_WAITS: AtomicBool = AtomicBool::new(false);

const RR_FAILED_EARLIER: &str = "Ray Reconstruction failed since the last frame reset";
const SETTINGS_CHANGED: &str = "Ray Reconstruction was chosen after this frame's guides were due";

/// Hands over a path tracer's guides for the frame they name.
pub fn publish_path_traced_guides(guides: PtGuideOverrides) {
    *held(&PATH_TRACED) = Some(guides);
    PATH_TRACED_WAITS.store(true, Release);
}

pub(crate) fn native_guides_ready() {
    PATH_TRACED_WAITS.store(true, Release);
}

fn held<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// The sizes and formats an upscaler object is made for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObjectConfig {
    pub max_render: [u32; 2],
    pub output: [u32; 2],
    pub hdr: bool,
    pub depth_inverted: bool,
    pub depth_infinite: bool,
    pub auto_exposure: bool,
    pub vectors_jittered: bool,
    pub vectors_at_output: bool,
}

/// One frame as the title hands it to its upscaler: its own texture objects by
/// address, jitter in render pixels and motion vectors scaled into them.
#[derive(Clone, Copy, Debug)]
pub struct TitleFrame {
    pub color: usize,
    pub depth: usize,
    pub vectors: usize,
    pub exposure: usize,
    pub scene_exposure: usize,
    pub output: usize,
    pub jitter: [f32; 2],
    pub vectors_scale: [f32; 2],
    pub render: [u32; 2],
    pub output_size: [u32; 2],
    pub frame_ms: f32,
    pub pre_exposure: f32,
    pub reset: bool,
    pub near: f32,
    pub far: f32,
    pub vfov_rad: f32,
    pub readable: [bool; 4],
    pub camera: Option<crate::dlssfg::Camera>,
}

/// Whether the title should hand its G-buffer guides over in a layout shaders read.
pub fn reads_guides() -> bool {
    control::answering() == DLSS_RR && !control::RR_BROKEN.load(Relaxed)
}

pub(crate) fn rr_exposure_tagged() -> bool {
    control::upscaler() == DLSS_RR && streamline::rr_exposure_tagged()
}

/// Whether Ray Reconstruction takes the scene's own exposure texture this frame (`LARP_DLSS_RR_EXPOSURE`).
pub fn reads_scene_exposure() -> bool {
    reads_guides() && control::rr_exposure()
}

/// Logs, for the exit report, where the cameras of Ray Reconstruction and frame generation came from.
pub fn report_exit() {
    tracing::info!("{}", control::rr_camera_summary());
    tracing::info!("{}", crate::dlssfg::camera_summary());
    streamline::report_specular_bindings();
    crate::rrdecode::report_motion_refusals();
}

/// Where an upscaler takes the scene's exposure from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exposure {
    Texture,
    Automatic,
    Fixed,
}

impl Exposure {
    fn of(kind: u32, config: &ObjectConfig, texture: bool, fsr_measures: bool) -> Self {
        if kind != DLSS_RR && config.auto_exposure && (kind != FSR || fsr_measures) {
            return Self::Automatic;
        }
        match (texture, kind) {
            (true, _) => Self::Texture,
            (false, XESS) => Self::Automatic,
            (false, _) => Self::Fixed,
        }
    }
}

struct Shared(Box<dyn PcUpscaler>);

impl Drop for Shared {
    fn drop(&mut self) {
        self.0.lists_done();
    }
}

struct Native {
    shared: Arc<Mutex<Shared>>,
    exposure: Exposure,
}

impl Native {
    fn made(kind: u32, config: &ObjectConfig, exposure: Exposure) -> Result<Self, &'static str> {
        let _zone = larp_tracy::zone!("upscaler: native context");
        let host = crate::host::host().ok_or("there is no host device")?;
        if crate::ffx::device_removed() {
            return Err("the host device is removed");
        }
        let queue = host.with_queue(crate::queues::GRAPHICS, Clone::clone);
        let asked = NativePcUpscaleConfig {
            max_render: config.max_render,
            display: config.output,
            depth_inverted: config.depth_inverted,
            depth_infinite: config.depth_infinite,
            hdr: config.hdr,
            motion_vectors_at_display: config.vectors_at_output,
            motion_vectors_jittered: config.vectors_jittered,
            dynamic_resolution: false,
            exposure,
        };
        host.log_video_memory("right before the native upscaler is made");
        let made: anyhow::Result<Box<dyn PcUpscaler>> = match kind {
            FSR => FsrNativeBackend::new(&host.device, &queue, asked).map(|made| Box::new(made) as _),
            DITTO => DittoNativeBackend::new(&host.device, &queue, asked).map(|made| Box::new(made) as _),
            XESS => XessNativeBackend::new(&host.device, &queue, asked).map(|made| Box::new(made) as _),
            _ => return Err("no upscaler has this number"),
        };
        host.log_video_memory("right after the native upscaler is made");
        match made {
            Ok(made) => {
                tracing::info!(upscaler = control::name(kind), ?asked, "upscaler: the native backend is made");
                Ok(Native { shared: Arc::new(Mutex::new(Shared(made))), exposure })
            }
            Err(error) => {
                tracing::error!(upscaler = control::name(kind), "upscaler: the native backend was not made: {error:#}");
                Err("its runtime refused the title's sizes or settings")
            }
        }
    }
}

enum Backend {
    Streamline(Box<streamline::Streamline>),
    Native(Native),
}

impl Backend {
    fn made(kind: u32, config: &ObjectConfig) -> Result<Backend, &'static str> {
        match kind {
            DLSS | DLSS_RR => Ok(Backend::Streamline(Box::new(streamline::Streamline::new(kind == DLSS_RR)))),
            FSR | DITTO | XESS => {
                let exposure = Exposure::of(kind, config, true, !crate::fsr::without_auto_exposure());
                Native::made(kind, config, exposure).map(Backend::Native)
            }
            _ => Err("no upscaler has this number"),
        }
    }

    fn answering(kind: u32, config: &ObjectConfig) -> Option<Backend> {
        if kind == DLSS_RR {
            crate::rrdecode::prepare();
        }
        Backend::made(kind, config)
            .inspect_err(|why| tracing::error!(kind, "upscaler: {why}; the output keeps what it had"))
            .ok()
    }
}

fn texture<'a>(resource: &'a ID3D12Resource, desc: &'a D3D12_RESOURCE_DESC, state: D3D12_RESOURCE_STATES) -> NativePcTexture<'a> {
    NativePcTexture { resource, desc, state, format: desc.Format }
}

fn native_input<'a>(inputs: &UpscaleInputs<'a>, exposure: Exposure) -> Result<NativePcUpscaleInput<'a>, &'static str> {
    const READ: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    let descs = inputs.descs.ok_or("a texture the title named has no record")?;
    Ok(NativePcUpscaleInput {
        color: texture(inputs.color, &descs.color, READ),
        depth: texture(inputs.depth, &descs.depth, READ),
        motion_vectors: texture(inputs.vectors, &descs.vectors, READ),
        exposure: inputs
            .exposure
            .zip(descs.exposure.as_ref())
            .filter(|_| exposure == Exposure::Texture)
            .map(|(resource, desc)| texture(resource, desc, READ)),
        output: texture(inputs.output, &descs.output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        render: inputs.render,
        display: inputs.display,
        jitter_px: inputs.jitter,
        motion_vector_scale_px: inputs.vectors_scale,
        near: inputs.near,
        far: inputs.far,
        vfov_rad: inputs.vfov_rad,
        depth_inverted: inputs.depth_inverted,
        hdr: inputs.hdr,
        pre_exposure: inputs.pre_exposure,
        reset: inputs.reset,
        frame_time_ms: inputs.frame_ms,
        sharpness: 0.0,
        meters: 1.0,
        flags: 0,
    })
}

fn native_phases(answered: Option<u32>, render: u32, display: u32) -> i32 {
    answered
        .and_then(|count| i32::try_from(count).ok())
        .unwrap_or_else(|| control::jitter_phase_count_for(render, display, false, false))
}

fn native_result(inputs: &UpscaleInputs<'_>, result: anyhow::Result<()>) -> Result<Evaluated, &'static str> {
    static SAID: AtomicU32 = AtomicU32::new(0);
    match result {
        Ok(()) => Ok(Evaluated { reconstructed: false, reset: inputs.reset }),
        Err(error) => {
            if SAID.fetch_add(1, Relaxed) < 8 {
                tracing::error!("upscaler: a native backend did not upscale a frame: {error:#} (said 8 times at most; counted)");
            }
            Err("the native backend refused the frame")
        }
    }
}

impl PcUpscaler for FsrNativeBackend {
    fn phase_count(&self, render: u32, display: u32) -> i32 {
        native_phases(self.jitter_phase_count(render, display), render, display)
    }

    fn record(&mut self, list: &HostList, inputs: &UpscaleInputs<'_>) -> Result<Evaluated, &'static str> {
        let mut input = native_input(inputs, self.exposure())?;
        input.sharpness = crate::sharpen::strength();
        input.pre_exposure = crate::fsr::pre_exposure_override().unwrap_or(input.pre_exposure);
        let result = crate::mini_pix::record_upscaler(list, "fsr", inputs.render, inputs.display, || unsafe {
            self.evaluate(list.list(), &input)
        });
        native_result(inputs, result)
    }

    fn invalidate_history(&mut self) {
        FsrNativeBackend::invalidate_history(self);
    }

    fn vram_bytes(&self) -> u64 {
        FsrNativeBackend::vram_bytes(self)
    }

    fn lists_done(&mut self) {
        FsrNativeBackend::lists_done(self);
    }
}

impl PcUpscaler for DittoNativeBackend {
    fn phase_count(&self, render: u32, display: u32) -> i32 {
        native_phases(self.jitter_phase_count(render, display), render, display)
    }

    fn record(&mut self, list: &HostList, inputs: &UpscaleInputs<'_>) -> Result<Evaluated, &'static str> {
        let mut input = native_input(inputs, self.exposure())?;
        input.sharpness = crate::sharpen::strength();
        let result = crate::mini_pix::record_upscaler(list, "dittosr", inputs.render, inputs.display, || unsafe {
            self.evaluate(list.list(), &input)
        });
        native_result(inputs, result)
    }

    fn invalidate_history(&mut self) {
        DittoNativeBackend::invalidate_history(self);
    }

    fn vram_bytes(&self) -> u64 {
        DittoNativeBackend::vram_bytes(self)
    }

    fn lists_done(&mut self) {
        DittoNativeBackend::lists_done(self);
    }
}

impl PcUpscaler for XessNativeBackend {
    fn phase_count(&self, render: u32, display: u32) -> i32 {
        native_phases(Some(XessNativeBackend::jitter_phase_count(render, display)), render, display)
    }

    fn record(&mut self, list: &HostList, inputs: &UpscaleInputs<'_>) -> Result<Evaluated, &'static str> {
        let mut input = native_input(inputs, self.exposure())?;
        if crate::xess::negate_jitter() {
            input.jitter_px = input.jitter_px.map(|v| -v);
        }
        let result = crate::mini_pix::record_upscaler(list, "xess", inputs.render, inputs.display, || unsafe {
            self.evaluate(list.list(), &input)
        });
        native_result(inputs, result)
    }

    fn invalidate_history(&mut self) {
        XessNativeBackend::invalidate_history(self);
    }

    fn vram_bytes(&self) -> u64 {
        XessNativeBackend::vram_bytes(self)
    }

    fn lists_done(&mut self) {
        XessNativeBackend::lists_done(self);
    }
}

struct Object {
    backend: Option<Backend>,
    recovery: control::RrRecovery,
    gone: bool,
}

struct Slot {
    kind: AtomicU32,
    config: ObjectConfig,
    phases_for: AtomicU64,
    owed_reset: AtomicBool,
    last_us: AtomicU64,
    object: Mutex<Object>,
}

static SLOTS: Mutex<Vec<(usize, Arc<Slot>)>> = Mutex::new(Vec::new());
static SLOTS_CHANGED: AtomicU64 = AtomicU64::new(1);

struct Remembered {
    change: u64,
    id: usize,
    slot: Weak<Slot>,
}

thread_local! {
    static LAST_SLOT: RefCell<Remembered> = const { RefCell::new(Remembered { change: 0, id: 0, slot: Weak::new() }) };
}

fn slot(id: usize) -> Option<Arc<Slot>> {
    LAST_SLOT.with_borrow_mut(|last| {
        let change = SLOTS_CHANGED.load(Acquire);
        if last.change != change || last.id != id {
            let found = held(&SLOTS).iter().find(|(at, _)| *at == id).map(|(_, slot)| Arc::downgrade(slot));
            *last = Remembered { change, id, slot: found.unwrap_or_default() };
        }
        last.slot.upgrade()
    })
}

/// Makes the upscaler of the object `id`: the one the settings name.
pub fn create(id: usize, config: ObjectConfig) -> bool {
    let _zone = larp_tracy::zone!("upscaler: create");
    destroy(id);
    let kind = control::answering();
    let backend = Backend::answering(kind, &config);
    let made = backend.is_some();
    if matches!(backend, Some(Backend::Streamline(_))) {
        crate::sharpen::prewarm_in_background(config.hdr);
    }
    if kind == DLSS_RR {
        mask_combine::prepare_responsivity();
    }
    tracing::info!(upscaler = control::name(kind), ?config, "upscaler: made for the title's frame reset");
    note_mismatch(kind, &config);
    let object = Object { backend, recovery: control::RrRecovery::default(), gone: false };
    let slot = Slot {
        kind: AtomicU32::new(kind),
        config,
        phases_for: AtomicU64::new(0),
        owed_reset: AtomicBool::new(true),
        last_us: AtomicU64::new(0),
        object: Mutex::new(object),
    };
    held(&SLOTS).push((id, Arc::new(slot)));
    SLOTS_CHANGED.fetch_add(1, AcqRel);
    control::register_live_context(id, config.max_render, config.output, kind == DLSS_RR);
    made
}

/// Drops the upscaler of the object `id` once the card is done with it.
pub fn destroy(id: usize) {
    let gone = {
        let mut slots = held(&SLOTS);
        slots.iter().position(|(at, _)| *at == id).map(|at| slots.swap_remove(at))
    };
    if let Some((_, slot)) = gone {
        SLOTS_CHANGED.fetch_add(1, AcqRel);
        control::unregister_live_context(id);
        let mut object = held(&slot.object);
        object.gone = true;
        object.backend = None;
    }
}

fn note_mismatch(kind: u32, config: &ObjectConfig) {
    if control::RESET_REQUEST.load(Relaxed) == 0 {
        return;
    }
    let asked = control::asked_for();
    let wanted = control::upscaler_of(asked);
    let wrong_upscaler = wanted == control::OWN || (wanted == DLSS_RR) != (kind == DLSS_RR);
    let wrong_scale =
        control::expected_render_for_asked(asked, config.output).is_some_and(|expected| expected != config.max_render);
    if wrong_upscaler || wrong_scale {
        control::note_boot_mismatch(asked);
    }
}

/// How many jitter phases the object's upscaler wants from `render` to `display` pixels across.
pub fn phase_count(id: usize, render: u32, display: u32) -> i32 {
    control::QUERIES[0].fetch_add(1, Relaxed);
    let Some(slot) = slot(id) else {
        let kind = control::upscaler();
        return control::jitter_phase_count_for(render, display, matches!(kind, DLSS | DLSS_RR), kind == DLSS_RR);
    };
    let object = held(&slot.object);
    match &object.backend {
        Some(Backend::Streamline(backend)) => backend.phase_count(render, display),
        Some(Backend::Native(native)) => held(&native.shared).0.phase_count(render, display),
        None => control::jitter_phase_count_for(render, display, false, false),
    }
}

/// Changes the object `id` to the upscaler the last frame reset took, before anything asks for its jitter.
pub fn follow_taken_choice(id: usize) {
    if let Some(slot) = slot(id) {
        slot.follow_settings(id, control::answering());
    }
}

pub fn changed_phase_count(id: usize, render: u32, display: u32) -> Option<i32> {
    let slot = slot(id)?;
    let asked = u64::from(slot.kind.load(Acquire)) << 48 | u64::from(render) << 24 | u64::from(display);
    (slot.phases_for.swap(asked, AcqRel) != asked).then(|| phase_count(id, render, display))
}

pub fn trained_on_halton() -> bool {
    takes_halton(control::answering(), control::jitter_seq_r2())
}

fn takes_halton(kind: u32, r2_asked: bool) -> bool {
    matches!(kind, DLSS | DLSS_RR) && !r2_asked
}

/// The jitter of phase `index` of `count`, in render pixels.
pub fn jitter(index: u32, count: u32) -> [f32; 2] {
    control::QUERIES[1].fetch_add(1, Relaxed);
    crate::flicker::jitter_query(index as i32, count as i32);
    camera::halton_jitter(index, count)
}

/// The jitter of phase `index` of the title's own endless sequence, in render pixels.
pub fn endless_jitter(index: u32) -> [f32; 2] {
    control::QUERIES[1].fetch_add(1, Relaxed);
    camera::r2(index)
}

/// The card memory the object's upscaler says it holds.
pub fn vram_bytes(id: usize) -> u64 {
    control::QUERIES[2].fetch_add(1, Relaxed);
    let Some(slot) = slot(id) else { return 0 };
    let object = held(&slot.object);
    match &object.backend {
        Some(Backend::Streamline(backend)) => backend.vram_bytes(),
        Some(Backend::Native(native)) => held(&native.shared).0.vram_bytes(),
        None => 0,
    }
}

/// The title shows its last upscaled picture again instead of a new one.
pub fn skipped(id: usize) {
    crate::dlssfg::missed_upscale(None);
    crate::slfg::upscale_skipped();
    if let Some(slot) = slot(id) {
        slot.owed_reset.store(true, Release);
    }
}

fn finite(v: f32, or: f32) -> f32 {
    if v.is_finite() { v } else { or }
}

fn sound(frame: &TitleFrame, reset: bool) -> TitleFrame {
    TitleFrame {
        jitter: frame.jitter.map(|v| finite(v, 0.0)),
        vectors_scale: frame.vectors_scale.map(|v| if v == 0.0 { 1.0 } else { finite(v, 1.0) }),
        frame_ms: if frame.frame_ms >= 0.0 { finite(frame.frame_ms, 16.667) } else { 16.667 },
        pre_exposure: if frame.pre_exposure > 0.0 { finite(frame.pre_exposure, 1.0) } else { 1.0 },
        reset,
        ..*frame
    }
}

impl Slot {
    fn follow_settings(&self, id: usize, kind: u32) -> bool {
        if self.kind.load(Acquire) == kind {
            return false;
        }
        let mut object = held(&self.object);
        let from = self.kind.load(Acquire);
        if object.gone || from == kind {
            return false;
        }
        tracing::info!(from = control::name(from), to = control::name(kind), "upscaler: another one answers from this frame on");
        object.backend = None;
        object.backend = Backend::answering(kind, &self.config);
        self.kind.store(kind, Release);
        self.owed_reset.store(true, Release);
        control::register_live_context(id, self.config.max_render, self.config.output, kind == DLSS_RR);
        true
    }
}

#[derive(Clone, Copy)]
struct Moment {
    rendered: u64,
    simulation: u64,
}

impl Moment {
    fn now() -> Self {
        Moment { rendered: crate::frame::current(), simulation: crate::slfg::recording_frame() }
    }
}

/// Records the object's upscaler into the title's open list, or puts Ray
/// Reconstruction behind the list's earlier passes. False leaves the output
/// as it was.
pub fn evaluate(id: usize, title_list: usize, frame: &TitleFrame) -> bool {
    let title_list = title_list as This;
    let Some(slot) = slot(id) else {
        crate::dlssfg::missed_upscale(Some(title_list));
        return false;
    };
    let at = Moment::now();
    let title = crate::dlssfg::TitleFrameInputs::capture(frame.camera);
    if control::answering() != DLSS_RR {
        return title.replay(|| record(&slot, id, title_list, frame, at, None));
    }
    title.replay(|| match reconstruct(&slot, id, title_list, frame, at, title) {
        Ok(()) => true,
        Err(why) => record(&slot, id, title_list, frame, at, Some(Err(why))),
    })
}

pub(crate) struct Guided {
    outputs: Arc<Outputs>,
    hit_distance: bool,
    override_hit: Option<ID3D12Resource>,
    view: crate::dlssfg::View,
    carried_pose: bool,
    title_jitter: [f32; 2],
}

impl Guided {
    fn specular_hit(&self) -> Option<&ID3D12Resource> {
        self.hit_distance.then_some(self.override_hit.as_ref().unwrap_or(&self.outputs.hit_distance))
    }
}

fn reason(error: RecordError) -> &'static str {
    match error {
        RecordError::Transient(why) => why,
        RecordError::Permanent(why) => {
            control::rr_broke(why);
            why
        }
    }
}

fn reconstruct(
    slot: &Arc<Slot>,
    id: usize,
    title_list: This,
    frame: &TitleFrame,
    at: Moment,
    title: crate::dlssfg::TitleFrameInputs,
) -> Result<(), &'static str> {
    crate::gbuffer::guides_planned();
    let (path_traced, _pending) = take_path_traced(at.rendered);
    if control::RR_BROKEN.load(Relaxed) {
        return Err(RR_FAILED_EARLIER);
    }
    let planes = [frame.near, frame.far];
    let inverted = slot.config.depth_inverted;
    if frame.reset {
        control::LAST_VALID_RR_CAMERA.lock().unwrap_or_else(|e| e.into_inner()).0 = None;
    }
    // Match the original dispatch jitter before any backend sign override.
    let (view, carried) = control::rr_camera_view(
        [frame.render, frame.output_size], planes, frame.vfov_rad, inverted, Some((at.rendered, frame.jitter)),
    )?;
    let mut camera = control::matrices_of(&view);
    if control::rr_camera_rh() {
        camera = control::apply_rr_camera_rh(camera);
    }
    let ticket = path_traced.is_none().then(|| crate::pt::ticket(frame, carried)).flatten();
    let request = GuideRequest {
        material_id: at.rendered,
        size: frame.render,
        depth: frame.depth,
        planes,
        inverted,
        camera,
        prefix: frame.readable.map(|readable| readable.then_some(crate::barriers::LAYOUT_SHADER_RESOURCE)),
        reflection_rays: control::rr_denoising(),
        wet: None,
        continuation: None,
        ticket,
        pt: path_traced,
        reset_or_carried: frame.reset || carried,
    };
    let named = [frame.color, frame.vectors, frame.exposure, frame.scene_exposure, frame.output].map(|resource| resource as This);
    crate::list::retain_until_translated(title_list, &named);
    let slot = slot.clone();
    let frame = *frame;
    let evaluated = move |back: usize, guides: Result<(Arc<Outputs>, bool, Option<ID3D12Resource>), RecordError>| {
        let guides = guides
            .map(|(outputs, hit, override_hit)| Guided {
                outputs,
                override_hit,
                hit_distance: hit && crate::rrhit::hit_distance_enabled(),
                view,
                carried_pose: carried,
                title_jitter: frame.jitter,
            })
            .map_err(reason);
        title.replay(|| record(&slot, id, back as This, &frame, at, Some(guides)));
    };
    unsafe { evaluate_guides(title_list as usize, request, evaluated) }.map_err(reason)
}

type Guides = Option<Result<Guided, &'static str>>;

fn record(slot: &Slot, id: usize, title_list: This, frame: &TitleFrame, at: Moment, guides: Guides) -> bool {
    let _zone = larp_tracy::zone!("upscaler: evaluate");
    slot.follow_settings(id, control::answering());
    let owed = slot.owed_reset.swap(false, AcqRel);
    let asked = control::reset_req_gen();
    let forced = asked != 0 && asked > control::reset_done_gen();
    let paused = control::pause(&slot.last_us, crate::host::now_us());
    if let Some(gap) = paused
        && control::PAUSES.fetch_add(1, Relaxed) < 8
    {
        tracing::info!(gap_ms = gap / 1000, "upscaler: history restarted after a pause over a second between frames (said 8 times at most)");
    }
    let frame = sound(frame, frame.reset || forced || owed || paused.is_some());
    note_frame(&frame);
    let done = match slot.kind.load(Acquire) {
        DLSS => dlss(slot, None, owed, title_list, &frame, at),
        DLSS_RR => dlss(slot, Some(guides.unwrap_or(Err(SETTINGS_CHANGED))), owed, title_list, &frame, at),
        kind => native(slot, kind, title_list, &frame, at),
    };
    if !done.as_ref().is_some_and(|evaluated| evaluated.reconstructed) {
        streamline::forget_rr_exposure();
    }
    match done {
        Some(evaluated) => {
            control::EVALUATED.fetch_add(1, Relaxed);
            control::RECONSTRUCTED.fetch_add(u64::from(evaluated.reconstructed), Relaxed);
            control::RESETS.fetch_add(u64::from(evaluated.reset), Relaxed);
            if evaluated.reset && forced {
                control::note_reset_done(asked);
            }
        }
        None => {
            control::FAILED.fetch_add(1, Relaxed);
            slot.owed_reset.store(true, Release);
        }
    }
    done.is_some()
}

fn upscaler_jitter(frame: &TitleFrame) -> [f32; 2] {
    if control::negates_jitter() { frame.jitter.map(|v| -v) } else { frame.jitter }
}

fn note_frame(frame: &TitleFrame) {
    crate::flicker::jitter_offset(frame.jitter);
    for (i, v) in frame.render.iter().chain(&frame.output_size).enumerate() {
        control::SIZES[i].store(*v, Relaxed);
    }
    #[cfg(feature = "diagnostics")]
    {
        let [x, y] = upscaler_jitter(frame);
        let mut span = held(&control::JITTER);
        let span = span.get_or_insert([f32::MAX, f32::MIN, f32::MAX, f32::MIN]);
        *span = [span[0].min(x), span[1].max(x), span[2].min(y), span[3].max(y)];
    }
    control::record_dispatched_sizes(frame.render, frame.output_size);
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        tracing::info!(?frame, "upscaler: the title's first frame");
    }
}

struct Resolved<'a> {
    color: &'a ID3D12Resource,
    depth: &'a ID3D12Resource,
    vectors: &'a ID3D12Resource,
    exposure: Option<&'a ID3D12Resource>,
    scene_exposure: Option<&'a ID3D12Resource>,
    output: &'a ID3D12Resource,
}

fn one_float_texel(desc: &D3D12_RESOURCE_DESC) -> bool {
    desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && (desc.Width, desc.Height, desc.DepthOrArraySize) == (1, 1, 1)
        && desc.SampleDesc.Count == 1
        && crate::rrdecode::frontdoor::exposure_format(desc.Format)
}

fn resolved<'a>(list: &HostList, frame: &TitleFrame) -> Option<Resolved<'a>> {
    let input = |at: usize| control::input_resource(list, at as This);
    let found = (input(frame.color), input(frame.depth), input(frame.vectors), control::output_resource(list, frame.output as This));
    let (Some(color), Some(depth), Some(vectors), Some(output)) = found else {
        control::SKIPPED.fetch_add(1, Relaxed);
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(
                colour = found.0.is_some(),
                depth = found.1.is_some(),
                motion_vectors = found.2.is_some(),
                output = found.3.is_some(),
                "upscaler: a frame recorded nothing; a texture the title named has no host copy (false) (said once; counted)"
            );
        }
        return None;
    };
    let exposure = input(frame.exposure);
    if exposure.is_none() {
        control::NO_EXPOSURE.fetch_add(1, Relaxed);
    }
    let scene_exposure = if frame.scene_exposure == frame.exposure {
        exposure
    } else {
        input(frame.scene_exposure)
    };
    let scene_exposure = scene_exposure.filter(|texture| {
        let desc = unsafe { texture.GetDesc() };
        let usable = one_float_texel(&desc);
        static SAID: AtomicBool = AtomicBool::new(false);
        if !usable && !SAID.swap(true, Relaxed) {
            tracing::warn!(
                format = desc.Format.0,
                size = ?[desc.Width, u64::from(desc.Height)],
                "DLSS Ray Reconstruction: the title's exposure is not one float texel; it is not tagged (said once)"
            );
        }
        usable
    });
    Some(Resolved { color, depth, vectors, exposure, scene_exposure, output })
}

fn inputs_of<'a>(
    config: &ObjectConfig,
    found: &Resolved<'a>,
    output: &'a ID3D12Resource,
    frame: &TitleFrame,
    simulation: u64,
) -> UpscaleInputs<'a> {
    UpscaleInputs {
        color: found.color,
        depth: found.depth,
        vectors: found.vectors,
        exposure: found.exposure,
        output,
        descs: None,
        render: frame.render,
        display: frame.output_size,
        jitter: upscaler_jitter(frame),
        vectors_scale: frame.vectors_scale,
        vectors_jittered: config.vectors_jittered,
        frame_ms: frame.frame_ms,
        pre_exposure: frame.pre_exposure,
        near: frame.near,
        far: frame.far,
        vfov_rad: frame.vfov_rad,
        depth_inverted: config.depth_inverted,
        hdr: config.hdr,
        auto_exposure: config.auto_exposure,
        reset: frame.reset,
        simulation,
    }
}

fn reconstruction_inputs<'a>(
    inputs: UpscaleInputs<'a>,
    found: &Resolved<'a>,
    clean: Option<&'a ID3D12Resource>,
) -> UpscaleInputs<'a> {
    UpscaleInputs {
        color: clean.unwrap_or(found.color),
        // Only scene_exposure passed the RR opt-out and the host format,
        // extent and sample checks. The SR texture may alias it unchecked.
        exposure: found.scene_exposure,
        auto_exposure: false,
        ..inputs
    }
}

fn take_path_traced(rendered: u64) -> (Option<PtGuideOverrides>, bool) {
    if !PATH_TRACED_WAITS.swap(false, AcqRel) {
        return (None, false);
    }
    (held(&PATH_TRACED).take().filter(|guides| guides.render == rendered), true)
}

fn dlss(slot: &Slot, guides: Guides, owed: bool, title_list: This, frame: &TitleFrame, at: Moment) -> Option<Evaluated> {
    let config = &slot.config;
    if let Some(ngx) = ngx::ngx() {
        crate::nr::choose_route(ngx);
    }
    let reconstruction = guides.is_some();
    let mut why = guides.as_ref().and_then(|guides| guides.as_ref().err().copied());
    let guides = guides.and_then(Result::ok);
    let mut done = None;
    let mut ran = false;
    crate::list::with_state(title_list, |list, state| {
        ran = true;
        let mut object = held(&slot.object);
        let Object { backend: Some(Backend::Streamline(backend)), recovery, .. } = &mut *object else { return };
        if owed {
            backend.invalidate_history();
        }
        let retried = if reconstruction {
            recovery.eligible(crate::frame::current(), guides.is_some())
        } else {
            *recovery = control::RrRecovery::default();
            None
        };
        if reconstruction && why.is_none() && retried.is_none() {
            why = Some("waiting for six consecutive frames with valid guides");
        }
        let mut frame = *frame;
        frame.reset |= retried == Some(true);
        let tried = guides.as_ref().filter(|_| retried.is_some());
        let recorded = streamlined(list, state, backend, config, &frame, at, tried, &mut why);
        done = recorded.as_ref().and_then(|(evaluated, ..)| *evaluated);
        if let Some(evaluated) = done {
            backend.release_idle(evaluated.reconstructed);
        }
        if retried.is_some() {
            recovery.evaluated(done.is_some_and(|evaluated| evaluated.reconstructed));
        }
        drop(object);
        let Some((evaluated, found, sharpened)) = recorded else { return };
        if let Some(evaluated) = evaluated {
            after(list, state, title_list, config, &found, &frame, evaluated, sharpened);
        }
        crate::cardzones::own(list, crate::cardzones::AFTER_UPSCALER);
    });
    if reconstruction && !ran {
        held(&slot.object).recovery.fallback();
    }
    let reconstructed = done.map(|evaluated| evaluated.reconstructed);
    if reconstruction {
        control::rr_fell_back(why);
        if let Some(reconstructed) = reconstructed {
            control::note_rr_evaluated(reconstructed);
        }
    }
    crate::flicker::upscaled(reconstruction, reconstructed, why);
    crate::rr_sun::upscaled(reconstructed == Some(true));
    if done.is_none() {
        crate::dlssfg::missed_upscale(ran.then_some(title_list));
    }
    done
}

fn streamlined<'a>(
    list: &'a HostList,
    state: &mut crate::draw::State,
    backend: &mut streamline::Streamline,
    config: &ObjectConfig,
    frame: &TitleFrame,
    at: Moment,
    tried: Option<&Guided>,
    why: &mut Option<&'static str>,
) -> Option<(Option<Evaluated>, Resolved<'a>, crate::sharpen::Output)> {
    let found = resolved(list, frame)?;
    crate::barriers::flush(list);
    list.mark_work();
    let driver = crate::host::host().and_then(|host| host.nvidia_driver_version());
    let preset = control::rr_preset_for(driver);
    let (sanitized, masks) = match tried {
        Some(guided) => rr_masks(list, state, config, &found, guided, frame, preset),
        None => (None, streamline::Masks::default()),
    };
    crate::cardzones::own(list, control::CARD_UPSCALING);
    let sharpened = crate::sharpen::prepare(list, found.output.as_raw(), frame.output_size, config.hdr, !crate::nr::upscale_wanted());
    let done = sharpened.evaluate(list, |target| {
        let target = unsafe { ID3D12Resource::from_raw_borrowed(&target) }?;
        let inputs = inputs_of(config, &found, target, frame, at.simulation);
        if let Some(guided) = tried {
            let clean = sanitized.as_ref().and_then(|raw| unsafe { ID3D12Resource::from_raw_borrowed(raw) });
            let inputs = reconstruction_inputs(inputs, &found, clean);
            list.hold(Box::new(guided.outputs.clone()));
            let result = list.foreign(|| backend.ray_reconstruction(list, &inputs, guided, masks, preset));
            state.after_foreign(list);
            match result {
                Ok(evaluated) => return Some(evaluated),
                Err(failed) => {
                    *why = Some(failed);
                    control::rr_broke(failed);
                    crate::barriers::compute_uav(list);
                }
            }
        }
        let inputs = inputs_of(config, &found, target, frame, at.simulation);
        let result = list.foreign(|| backend.record(list, &inputs));
        state.after_foreign(list);
        result.inspect_err(|failed| once_failed(failed)).ok()
    });
    Some((done, found, sharpened))
}

type Sanitized = Option<*mut std::ffi::c_void>;

fn rr_masks(
    list: &HostList,
    state: &mut crate::draw::State,
    config: &ObjectConfig,
    found: &Resolved<'_>,
    guided: &Guided,
    frame: &TitleFrame,
    preset: u32,
) -> (Sanitized, streamline::Masks) {
    let mode = control::rr_mask_mode();
    let signed = responsivity_wanted(mode, preset);
    let bias = (mode == RrMaskMode::Bias && !signed).then_some(mask_combine::RrMaskFormat::BiasR8Unorm);
    let prepared = mask_combine::record_rr(
        list,
        state,
        None,
        None,
        found.color,
        bias,
        control::rr_sanitize_color(),
        frame.render,
        config.max_render,
    );
    let responsivity = signed
        .then(|| {
            let inputs = mask_combine::ResponseInputs {
                reactive: None,
                transparency: None,
                color: found.color,
                normal_roughness: &guided.outputs.normal_roughness,
                motion: Some(found.vectors),
                hit: guided.specular_hit(),
                motion_scale_px: frame.vectors_scale,
                reset_cooldown: u8::from(frame.reset),
                render: frame.render,
            };
            mask_combine::record_responsivity(list, state, &inputs, config.max_render)
        })
        .flatten();
    (prepared.color, streamline::Masks { bias: prepared.mask, responsivity })
}

fn responsivity_wanted(mode: RrMaskMode, preset: u32) -> bool {
    mode == RrMaskMode::Responsivity && preset == control::RR_PRESET_F
}

fn once_failed(why: &'static str) {
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        tracing::error!("upscaler: DLSS did not upscale a frame ({why}); the output keeps what it had (said once; counted)");
    }
}

fn after(
    list: &HostList,
    state: &mut crate::draw::State,
    title_list: This,
    config: &ObjectConfig,
    found: &Resolved<'_>,
    frame: &TitleFrame,
    evaluated: Evaluated,
    sharpened: crate::sharpen::Output,
) {
    if crate::nr::upscale_wanted()
        && let Some(ngx) = ngx::ngx()
    {
        crate::nr::record(
            list,
            state,
            ngx,
            &crate::nr::Frame {
                output: found.output.as_raw(),
                depth: found.depth.as_raw(),
                vectors: found.vectors.as_raw(),
                render: frame.render,
                upscale: frame.output_size,
                vectors_scale: frame.vectors_scale,
                jitter: upscaler_jitter(frame),
                reset: evaluated.reset,
                depth_inverted: config.depth_inverted,
            },
        );
    }
    crate::sharpen::record(list, state, sharpened);
    if crate::mv_flicker::enabled() {
        crate::mv_flicker::inspect_hdr(
            list,
            state,
            Some(found.color),
            Some(found.output),
            frame.render,
            frame.output_size,
            config.hdr,
        );
    }
    crate::dlssfg::dispatched(list, title_list, &dispatched(config, frame, evaluated.reset));
}

fn dispatched(config: &ObjectConfig, frame: &TitleFrame, reset: bool) -> crate::dlssfg::Dispatched {
    crate::dlssfg::Dispatched {
        depth: frame.depth as This,
        vectors: frame.vectors as This,
        render: frame.render,
        upscale: frame.output_size,
        vectors_scale: frame.vectors_scale,
        jitter: frame.jitter,
        reset,
        planes: [frame.near, frame.far],
        fov: frame.vfov_rad,
        depth_inverted: config.depth_inverted,
        vectors_jittered: config.vectors_jittered,
        vectors_at_output: config.vectors_at_output,
        camera: frame.camera,
    }
}

fn native(slot: &Slot, kind: u32, title_list: This, frame: &TitleFrame, at: Moment) -> Option<Evaluated> {
    let mut done = None;
    let mut ran = false;
    crate::list::with_state(title_list, |list, state| {
        ran = true;
        done = natively(slot, kind, list, state, title_list, frame, at);
        crate::cardzones::own(list, crate::cardzones::AFTER_UPSCALER);
    });
    if done.is_none() {
        crate::dlssfg::missed_upscale(ran.then_some(title_list));
    }
    done
}

fn native_card_name(kind: u32) -> &'static str {
    match kind {
        FSR => crate::fsr::card_name(Library::Amd),
        DITTO => crate::fsr::card_name(Library::Ditto),
        _ => "layer: upscaler (XeSS)",
    }
}

fn natively(
    slot: &Slot,
    kind: u32,
    list: &HostList,
    state: &mut crate::draw::State,
    title_list: This,
    frame: &TitleFrame,
    at: Moment,
) -> Option<Evaluated> {
    let config = &slot.config;
    let mut object = held(&slot.object);
    let Some(Backend::Native(native)) = &mut object.backend else { return None };
    let found = resolved(list, frame)?;
    let descs = Descs::of(frame);
    let exposure = Exposure::of(kind, config, found.exposure.is_some(), !crate::fsr::without_auto_exposure());
    if native.exposure != exposure {
        *native = Native::made(kind, config, exposure).ok()?;
    }
    crate::barriers::flush(list);
    list.mark_work();
    crate::cardzones::own(list, native_card_name(kind));
    list.hold(Box::new(native.shared.clone()));
    let inputs = UpscaleInputs {
        descs: descs.as_ref(),
        jitter: frame.jitter,
        ..inputs_of(config, &found, found.output, frame, at.simulation)
    };
    let result = list.foreign(|| held(&native.shared).0.record(list, &inputs));
    state.after_foreign(list);
    drop(object);
    let evaluated = result.ok()?;
    if crate::mv_flicker::enabled() {
        crate::mv_flicker::inspect_hdr(
            list,
            state,
            Some(found.color),
            Some(found.output),
            frame.render,
            frame.output_size,
            config.hdr,
        );
    }
    crate::dlssfg::dispatched(list, title_list, &dispatched(config, frame, evaluated.reset));
    if kind == XESS {
        let target = crate::sharpen::prepare(list, found.output.as_raw(), frame.output_size, config.hdr, false);
        crate::sharpen::record(list, state, target);
    }
    Some(evaluated)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame() -> TitleFrame {
        TitleFrame {
            color: 1,
            depth: 2,
            vectors: 3,
            exposure: 4,
            scene_exposure: 0,
            output: 5,
            jitter: [0.25, -0.25],
            vectors_scale: [1.0, 1.0],
            render: [1920, 1080],
            output_size: [3840, 2160],
            frame_ms: 8.0,
            pre_exposure: 1.0,
            reset: false,
            near: 0.1,
            far: 5000.0,
            vfov_rad: 0.9,
            readable: [true; 4],
            camera: None,
        }
    }

    #[test]
    fn a_dispatch_carries_the_pose_its_frame_was_recorded_with() {
        let viewport = |eye: f32| crate::dlssfg::Camera {
            matrix: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [eye, 2.0, 3.0, 1.0]],
            near: 0.1,
            far: 5000.0,
            fov_degrees: 0.9_f32.to_degrees(),
            aspect: 16.0 / 9.0,
        };
        let live = std::cell::Cell::new(viewport(10.0));
        let recorded = TitleFrame { camera: Some(live.get()), ..frame() };
        let title = crate::dlssfg::TitleFrameInputs::capture(recorded.camera);
        live.set(viewport(11.0));
        let later = crate::dlssfg::TitleFrameInputs::capture(Some(live.get()));

        let eye = |frame: &TitleFrame| dispatched(&config(), &sound(frame, true), false).camera.map(|camera| camera.matrix[3][0]);
        assert_eq!(eye(&recorded), Some(10.0));
        assert_eq!(eye(&TitleFrame { camera: Some(live.get()), ..frame() }), Some(11.0));
        assert_eq!(eye(&frame()), None);

        let replayed = || crate::dlssfg::title_view([0.1, 5000.0], 0.9, true).map(|view| view.axes()[3][0]);
        assert_eq!(replayed(), None);
        later.replay(|| {
            assert_eq!(title.replay(replayed), Some(10.0));
            assert_eq!(replayed(), Some(11.0));
        });
        assert_eq!(replayed(), None);
    }

    #[test]
    fn only_one_float_texel_is_taken_as_the_scene_s_exposure() {
        use windows::Win32::Graphics::Dxgi::Common::*;
        let desc = |format, width, height, samples| D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: width,
            Height: height,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: samples, Quality: 0 },
            ..Default::default()
        };
        for format in [
            DXGI_FORMAT_R16_FLOAT,
            DXGI_FORMAT_R32_FLOAT,
            DXGI_FORMAT_R16G16_FLOAT,
            DXGI_FORMAT_R32G32_FLOAT,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
        ] {
            assert!(one_float_texel(&desc(format, 1, 1, 1)), "{format:?}");
            assert!(!one_float_texel(&desc(format, 4, 4, 1)), "{format:?}");
            assert!(!one_float_texel(&desc(format, 1, 1, 4)), "{format:?}");
            assert!(!one_float_texel(&D3D12_RESOURCE_DESC { DepthOrArraySize: 2, ..desc(format, 1, 1, 1) }), "{format:?}");
        }
        for format in [DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R16_UNORM, DXGI_FORMAT_UNKNOWN] {
            assert!(!one_float_texel(&desc(format, 1, 1, 1)), "{format:?}");
        }
    }

    #[test]
    fn the_scene_s_exposure_reaches_ray_reconstruction_alone() {
        use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON};
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_FLOAT;
        let [picture, scene, title] = [(); 3].map(|()| {
            crate::test_images::texture(DXGI_FORMAT_R32_FLOAT, [1, 1], D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON)
        });
        let given = |exposure, scene_exposure| {
            let found = Resolved {
                color: &picture,
                depth: &picture,
                vectors: &picture,
                exposure,
                scene_exposure,
                output: &picture,
            };
            let inputs = || inputs_of(&config(), &found, &picture, &frame(), 0);
            [inputs().exposure, reconstruction_inputs(inputs(), &found, None).exposure].map(|e| e.map(Interface::as_raw))
        };
        let [scene_at, title_at] = [&scene, &title].map(|texture| Some(texture.as_raw()));
        assert_eq!(given(None, None), [None, None]);
        assert_eq!(given(None, Some(&scene)), [None, scene_at]);
        assert_eq!(given(Some(&title), Some(&scene)), [title_at, scene_at]);
        assert_eq!(given(Some(&title), None), [title_at, None]);
    }

    #[test]
    fn numbers_a_temporal_history_cannot_take_are_replaced() {
        let bad = TitleFrame {
            jitter: [f32::NAN, f32::INFINITY],
            vectors_scale: [0.0, f32::NAN],
            frame_ms: f32::NAN,
            pre_exposure: -1.0,
            ..frame()
        };
        let good = sound(&bad, true);
        assert_eq!((good.jitter, good.vectors_scale), ([0.0; 2], [1.0; 2]));
        assert_eq!((good.frame_ms, good.pre_exposure, good.reset), (16.667, 1.0, true));
        let kept = sound(&frame(), false);
        assert_eq!((kept.jitter, kept.frame_ms, kept.reset), ([0.25, -0.25], 8.0, false));
    }

    #[test]
    fn the_signed_mask_goes_only_to_preset_f() {
        assert!(responsivity_wanted(RrMaskMode::Responsivity, control::RR_PRESET_F));
        assert!(!responsivity_wanted(RrMaskMode::Bias, control::RR_PRESET_F));
        assert!(!responsivity_wanted(RrMaskMode::Off, control::RR_PRESET_F));
        for preset in [control::RR_PRESET_D, control::RR_PRESET_E, control::RR_PRESET_DEFAULT] {
            assert!(!responsivity_wanted(RrMaskMode::Responsivity, preset));
        }
    }

    #[test]
    fn the_signed_mask_is_only_sent_when_asked_for_by_name() {
        let wanted = |asked| responsivity_wanted(control::parse_rr_mask_env(asked), control::RR_PRESET_F);
        for asked in [None, Some(""), Some("bias"), Some("on"), Some("off")] {
            assert!(!wanted(asked), "{asked:?}");
        }
        for asked in ["responsivity", " Responsivity ", "resp", "r16f"] {
            assert!(wanted(Some(asked)), "{asked}");
        }
    }

    #[test]
    fn only_dlss_and_ray_reconstruction_take_halton_jitter() {
        for kind in [DLSS, DLSS_RR] {
            assert!(takes_halton(kind, false), "{kind}");
            assert!(!takes_halton(kind, true), "{kind} with LARP_DLSS_JITTER_SEQ=r2");
        }
        for kind in [control::OWN, FSR, DITTO, XESS] {
            assert!(!takes_halton(kind, false) && !takes_halton(kind, true), "{kind}");
        }
    }

    #[test]
    fn a_live_change_of_upscaler_or_size_refreshes_the_phase_count_once() {
        assert!(std::env::var_os("LARP_DLSS_JITTER_32").is_none(), "pins the default phase floor: unset LARP_DLSS_JITTER_32");
        let slot = made(0x76);
        held(&slot.object).backend = Backend::made(DLSS, &config()).ok();
        let phases = |render| changed_phase_count(0x76, render, 3840);
        assert_eq!([phases(2560), phases(2560)], [Some(18), None]);
        assert!(slot.follow_settings(0x76, DLSS_RR));
        assert_eq!([phases(2560), phases(2560)], [Some(32), None]);
        assert_eq!([phases(1280), phases(1280)], [Some(72), None]);
        assert!(slot.follow_settings(0x76, DLSS));
        assert_eq!([phases(2560), phases(2560)], [Some(18), None]);
        assert_eq!([phases(1920), phases(1920)], [Some(32), None]);
        destroy(0x76);
        assert_eq!(phases(2560), None);
    }

    #[test]
    fn a_choice_taken_at_a_reset_changes_the_phases_before_a_frame_is_evaluated_and_owes_a_history_reset() {
        crate::cardmem::isolated_gpu_test_env(
            concat!(
                module_path!(),
                "::a_choice_taken_at_a_reset_changes_the_phases_before_a_frame_is_evaluated_and_owes_a_history_reset"
            ),
            None,
            &[("LARP_DLSS_JITTER_32", None)],
            || {
                let take = |kind: u32| control::TAKEN.store(u64::from(kind) << control::UPSCALER_SHIFT, Release);
                take(DLSS);
                let slot = made(0x77);
                held(&slot.object).backend = Backend::made(DLSS, &config()).ok();
                let phases = || {
                    follow_taken_choice(0x77);
                    changed_phase_count(0x77, 2560, 3840)
                };
                assert_eq!([phases(), phases()], [Some(18), None]);
                slot.owed_reset.store(false, Release);
                take(DLSS_RR);
                assert_eq!([phases(), phases()], [Some(32), None]);
                assert!(slot.owed_reset.load(Acquire));
                destroy(0x77);
            },
        );
    }

    fn config() -> ObjectConfig {
        ObjectConfig {
            max_render: [1920, 1080],
            output: [3840, 2160],
            hdr: true,
            depth_inverted: true,
            depth_infinite: false,
            auto_exposure: false,
            vectors_jittered: false,
            vectors_at_output: false,
        }
    }

    #[test]
    fn only_a_known_upscaler_gets_a_backend() {
        for (kind, reconstruction) in [(DLSS, false), (DLSS_RR, true)] {
            let Ok(Backend::Streamline(made)) = Backend::made(kind, &config()) else { panic!("{kind}") };
            let expected = streamline::Streamline::new(reconstruction).phase_count(1920, 3840);
            assert_eq!(made.phase_count(1920, 3840), expected);
        }
        for kind in [control::OWN, DLSS_RR + 1, u32::MAX] {
            assert!(Backend::made(kind, &config()).is_err(), "{kind}");
            assert!(Backend::answering(kind, &config()).is_none(), "{kind}");
        }
    }

    #[test]
    fn a_frame_with_the_same_upscaler_takes_no_lock_and_a_gone_object_gets_none() {
        let slot = made(0x74);
        let recording = held(&slot.object);
        assert!(!slot.follow_settings(0x74, DLSS));
        drop(recording);
        assert!(slot.follow_settings(0x74, DLSS_RR));
        assert_eq!(slot.kind.load(Acquire), DLSS_RR);
        destroy(0x74);
        assert!(!slot.follow_settings(0x74, DLSS));
        assert!(held(&slot.object).backend.is_none());
    }

    #[test]
    fn the_object_is_not_locked_before_the_list_is_ready_for_it() {
        let slot = made(0x75);
        let busy = held(&slot.object);
        let (said, heard) = std::sync::mpsc::channel();
        let recording = slot.clone();
        std::thread::spawn(move || {
            let at = Moment { rendered: 1, simulation: 0 };
            said.send(record(&recording, 0x75, std::ptr::null(), &frame(), at, None))
        });
        assert_eq!(heard.recv_timeout(std::time::Duration::from_secs(5)), Ok(false));
        drop(busy);
        destroy(0x75);
    }

    #[test]
    fn exposure_comes_from_the_texture_the_runtime_or_the_title_s_own_scale() {
        let measured = ObjectConfig { auto_exposure: true, ..config() };
        assert_eq!(Exposure::of(DLSS_RR, &measured, true, true), Exposure::Texture);
        assert_eq!(Exposure::of(DLSS_RR, &measured, false, true), Exposure::Fixed);
        assert_eq!(Exposure::of(DLSS, &measured, true, true), Exposure::Automatic);
        for kind in [FSR, DITTO, XESS] {
            assert_eq!(Exposure::of(kind, &config(), true, true), Exposure::Texture);
            assert_eq!(Exposure::of(kind, &measured, true, true), Exposure::Automatic);
        }
        assert_eq!(Exposure::of(FSR, &measured, false, false), Exposure::Fixed);
        assert_eq!(Exposure::of(FSR, &measured, true, false), Exposure::Texture);
        assert_eq!(Exposure::of(DITTO, &measured, false, false), Exposure::Automatic);
        assert_eq!(Exposure::of(XESS, &config(), false, true), Exposure::Automatic);
        assert_eq!(Exposure::of(FSR, &config(), false, true), Exposure::Fixed);
    }

    struct Told(Arc<AtomicU32>);

    impl PcUpscaler for Told {
        fn phase_count(&self, _: u32, _: u32) -> i32 {
            8
        }

        fn record(&mut self, _: &HostList, _: &UpscaleInputs<'_>) -> Result<Evaluated, &'static str> {
            Err("nothing to record")
        }

        fn invalidate_history(&mut self) {}

        fn lists_done(&mut self) {
            self.0.fetch_add(1, Relaxed);
        }
    }

    #[test]
    fn a_replaced_backend_stays_until_the_last_list_that_recorded_it_lets_go() {
        let done = Arc::new(AtomicU32::new(0));
        let native = Native { shared: Arc::new(Mutex::new(Shared(Box::new(Told(done.clone()))))), exposure: Exposure::Fixed };
        let lists: Vec<Box<dyn std::any::Any + Send>> = vec![Box::new(native.shared.clone()), Box::new(native.shared.clone())];
        drop(native);
        let mut lists = lists.into_iter();
        drop(lists.next());
        assert_eq!(done.load(Relaxed), 0);
        drop(lists.next());
        assert_eq!(done.load(Relaxed), 1);
    }

    fn made(id: usize) -> Arc<Slot> {
        let object = Object { backend: None, recovery: control::RrRecovery::default(), gone: false };
        let slot = Arc::new(Slot {
            kind: AtomicU32::new(DLSS),
            config: config(),
            phases_for: AtomicU64::new(0),
            owed_reset: AtomicBool::new(false),
            last_us: AtomicU64::new(0),
            object: Mutex::new(object),
        });
        held(&SLOTS).push((id, slot.clone()));
        SLOTS_CHANGED.fetch_add(1, AcqRel);
        slot
    }

    #[test]
    fn a_skipped_frame_owes_the_next_one_a_reset() {
        let slot = made(0x71);
        skipped(0x71);
        assert!(slot.owed_reset.swap(false, AcqRel));
        destroy(0x71);
        skipped(0x71);
        assert!(!slot.owed_reset.load(Acquire));
    }

    #[test]
    fn a_remembered_object_is_found_again_until_it_goes() {
        let kept = made(0x72);
        assert!(Arc::ptr_eq(&slot(0x72).unwrap(), &kept));
        assert!(Arc::ptr_eq(&slot(0x72).unwrap(), &kept));
        assert!(slot(0x73).is_none());
        destroy(0x72);
        assert!(slot(0x72).is_none());
        let object = held(&kept.object);
        assert!(object.gone && object.backend.is_none());
    }

}
