//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees. Planned:
//! `present` (swap chain).

mod submitzones;
pub mod slot_census;
pub mod reverse_va;
pub mod gut_uma;
pub mod uma_harvest;
pub mod framewaits;
pub mod framewarp;
pub mod nr;
mod nrpresent;
#[cfg(feature = "aftermath")]
mod aftermath;
mod allocators;
mod askwhy;
mod texheap;
mod keptagain;
mod ui_half;
mod barriers;
mod byteviews;
mod pix;
mod made;
mod heaps;
mod drivercache;
mod ownedslab;
mod ramtrim;
mod bufahead;
mod sparse;
pub mod cardmem;
mod hostmem;
mod placedrt;
mod poolheap;
pub mod heapfeed;
pub(crate) mod heapahead;
pub mod inplace;
/// What ends the host's render passes, counted.
#[cfg(feature = "diagnostics")]
mod passes;
pub mod pager;
mod pagetable;
pub mod pieces;
/// Streamed mip levels on the card, under handles (in the title's memory's place).
pub mod mips;
/// Runtime `NVTEX1` final-form texture store reader and request-log recorder (default-OFF).
pub mod nvtex_store;
mod untile_sw4kb;
mod bufobj;
/// The title's freed view slots, held back from its pool while lists in flight can name them.
pub mod slotfree;
/// Diagnostics: what each host descriptor shows, and those that show a destroyed object.
mod shows;
/// Diagnostics: the slots a material's texture-index table names, by what each names.
#[cfg(feature = "diagnostics")]
pub mod tableslots;
pub mod bvh;
pub mod dlss;
pub mod dlssfg;
mod present_queue;
mod gbuffer;
pub mod rrdecode;
pub mod rrhit;
pub mod rrraw;
mod rr_sun;
pub mod hot_swap;
pub mod qa_remote;
pub mod mv_flicker;
/// The programs of the title's depth of field, listed; nothing acts on them yet.
pub mod dof;
pub mod mfg;
pub mod slfg;
pub mod ffx;
pub mod fsr;
mod fsrfg;
pub mod xess;
pub mod xefg;
mod mvfg;
pub mod capture;
mod card_pool;
pub mod console;
pub mod copyback;
mod copyslab;
mod directslab;
#[cfg(feature = "diagnostics")]
mod constcheck;
#[cfg(feature = "diagnostics")]
pub mod passrec;
#[cfg(feature = "diagnostics")]
mod copystat;
#[cfg(feature = "diagnostics")]
pub use copystat::Counting;
mod cullfirst;
pub mod descriptor;
pub mod device;
mod draw;
pub use draw::set_defer_heap_pass;
mod perf_flags;
pub use perf_flags::opt_fence_wait;
pub mod dxgi;
pub mod fence;
pub mod frame;
mod finals;
pub mod cardzones;
mod fillclose;
mod formatviews;
mod hags;
pub use hags::scheduling_requested as hags_scheduling_requested;
mod halves;
pub mod hdr;
pub mod hdrauto;
mod burst_diff;
mod mini_pix;
mod runtime_truth;
pub mod bug_bundle;
pub mod hdrshot;
pub mod monitor;
pub mod tonemap;
pub(crate) mod hudless;
mod host;
pub use host::probe_primary_gpu;
pub mod nvapi;
mod indirect;
pub mod list;
#[cfg(feature = "diagnostics")]
mod loopreport;
pub mod object;
pub mod overlay;
mod output_mode;
pub mod pacing;
mod outputrate;
pub mod pipeline;
pub mod progress;
mod primitive;
pub mod query;
pub mod queue;
mod queues;
pub mod sga_bridge;
mod t4;
mod uber_dump;
mod uber_guard;
mod uber_spec;
pub mod reflex;
pub mod regions;
mod residency;
pub mod resource;
pub mod root;
pub mod rootsize;
mod rt;
pub use host::{adapter_info, host_started, log_native_fence_wait_summary};
pub mod sysprobe;
pub mod sampler;
pub mod shader_cache;
pub mod shader_replace;
pub mod sharpen;
mod memory;
mod shadow;
mod safecopy;
mod staging;
#[cfg(feature = "diagnostics")]
mod nullviews;
#[cfg(feature = "diagnostics")]
mod skinstat;
pub mod signature;
pub mod texevents;
#[cfg(feature = "diagnostics")]
mod pickwatch;
#[cfg(feature = "diagnostics")]
mod texlevels;
mod tdr;
mod texture;
mod titleviews;
pub mod planes;
mod stall;
pub mod streamed;
pub mod tablefill;
mod vmcalls;
mod viking_drop;
mod flicker;
mod flicker_indirect;
mod w4;
mod watch;
pub mod wcheap;
pub mod wcdemand;
#[cfg(feature = "diagnostics")]
mod writers;

pub use host::{alt_enter, explicit_sync_interval, gameplay_ready, gameplay_t0_instant, gameplay_t0_qpc, menu_accept_window, world_entered, on_alt_enter, on_every_report, on_failure, on_frame_present, on_frame_thread, on_pgo_reset, on_report, record_bench_input_activity, set_borderless, set_sync_interval, set_vsync};
pub use output_mode::{set_default_present_cap, set_present_size};
pub use hostmem::title_wc_heap;
pub use titleviews::title_memory_view;
/// For the runtime's changes of mapping (`larp-hle` xmem): `f`, a call
/// that maps (`unmap` false) or takes away (true) a view of title memory,
/// timed with our own memory-map calls in diagnostics builds.
pub fn mapping_call<T>(unmap: bool, f: impl FnOnce() -> T) -> T {
    let _zone = if unmap {
        larp_tracy::zone!("title memory: unmap a view")
    } else {
        larp_tracy::zone!("title memory: map a view")
    };
    vmcalls::timed(f, |_| if unmap { vmcalls::Vm::Unmap } else { vmcalls::Vm::Map })
}
/// The runtime's memory-map calls other than mapping a view into a
/// placeholder and taking one away ([`mapping_call`]).
#[derive(Clone, Copy)]
pub enum MappingCall {
    /// Splitting a placeholder around a range before mapping a view there,
    /// or joining the placeholders a range lies over.
    Split,
}
/// For the runtime's other memory-map calls: `f`, a call of kind `kind`,
/// timed with our own memory-map calls in diagnostics builds; `ok` says
/// whether it did what it was asked (a split that failed is counted apart).
pub fn mapping_call_of<T>(kind: MappingCall, f: impl FnOnce() -> T, ok: impl FnOnce(&T) -> bool) -> T {
    let _zone = match kind {
        MappingCall::Split => larp_tracy::zone!("title memory: split a placeholder"),
    };
    vmcalls::timed(f, |r| match kind {
        MappingCall::Split if ok(r) => vmcalls::Vm::Split,
        MappingCall::Split => vmcalls::Vm::SplitFailed,
    })
}
/// Diagnostics, for the runtime's changes of mapping: counts `n` under
/// `what` (0 scattered mappings, 1 their pages, 2 their runs of addresses
/// that follow one another, 3 pages mapped where they are shown already,
/// 4 placeholder splits not made as the range was known to be one
/// placeholder, 5 of those mappings failing all the same).
pub fn mapping_note(what: usize, n: u64) {
    #[cfg(feature = "diagnostics")]
    vmcalls::mapping_note(what, n);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (what, n);
}
/// Where a change of title memory's mapping comes from ([`mapping_change`]).
#[derive(Clone, Copy)]
pub enum MappingOrigin {
    /// `XMemMapPhysicalPages` called by `XMemMapPhysicalPagesScatter`, page
    /// by page.
    Scatter,
    /// `XMemMapPhysicalPages` called by the title, returning to `at`; the
    /// title's image is at `image` (0 unknown).
    Title { at: usize, image: usize },
}
/// Diagnostics: one change of title memory's mapping from `origin`, mapping
/// (`map`) or clearing `pages` pages.
pub fn mapping_change(origin: MappingOrigin, map: bool, pages: u64) {
    #[cfg(feature = "diagnostics")]
    vmcalls::mapping_change(origin, map, pages);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (origin, map, pages);
}
pub use watch::{
    ViewShort, kernel_write_begins, kernel_wrote, storage_wrote, title_memory_reading, title_memory_remapped,
    title_memory_remapping,
    title_memory_view_again, title_memory_view_call, title_memory_view_cut, title_memory_view_short,
};

pub mod hud_layout;

/// Drains and joins the async 5-second frame-meter writer thread (if active)
/// and logs final descriptor contention stats before process exit.
pub fn finish_meter_reports() {
    host::finish_meter_reports_then(|| {
        descriptor::log_read_record_stats(true);
        rt::log_shutdown_stats();
    });
}

/// Logs final ray-tracing opt-in telemetry (`LARP_PTLAS` / `LARP_ASYNC_BLAS`) once at shutdown.
pub fn log_rt_shutdown_stats() {
    rt::log_shutdown_stats();
}

#[cfg(test)]
#[test]
fn submit_and_present_pgo_boundaries_preserve_zen5_l1i_budget() {
    // The release PDB checks the actual lengths. These boundaries keep
    // LLVM from folding submission and present phases back into one body.
    for (source, declarations) in [
        (include_str!("host.rs"), &[
            "    fn submit_held<'a>(",
            "    fn begin_submission(",
            "    fn send_open_buffer_objects(",
            "    fn collect_flight_writes(",
            "    fn ask_submission_watches(",
            "    fn prepare_submission_lists<'a>(",
            "    fn send_submission_textures(",
            "    fn send_submission_buffers(",
            "    fn record_submission_compaction(",
            "    fn send_late_submission(",
            "    fn run_synchronous_groups(",
            "    fn frame(&mut self, hwnd: HWND)",
            "    fn report_second(",
            "    fn report_submission_counters(",
            "fn lander(",
            "fn late_helper(",
            "    fn relay_land(",
            "    fn relay_copy_back(",
            "    fn relay_card_back(",
            "    fn relay_card_inflight(",
            "    pub(crate) fn present(",
            "    fn resize_presenter(",
            "    fn present_plain(",
            "    fn execute_own(",
        ][..]),
        (include_str!("rt.rs"), &[
            "fn record_jobs(",
            "fn reuse_job_indices(",
            "fn prevalidate_rt_builds(",
            "fn decode_job_inputs(",
            "fn translate_job_instances(",
            "fn plan_job_builds(",
            "fn prepare_job_build_barriers(",
            "fn finish_instance_inputs(",
            "fn try_record_t4_jobs(",
            "fn regenerate_job_instances(",
            "fn record_direct_job_builds(",
        ]),
        (include_str!("list.rs"), &["pub(crate) fn recycle("]),
        (include_str!("queue.rs"), &["pub(crate) fn release_held(", "fn drain_held("]),
        (include_str!("overlay/painted.rs"), &["fn paint_loop("]),
        (include_str!("overlay/painted/small.rs"), &["pub(super) fn paint("]),
        (include_str!("overlay/painted/canvas.rs"), &["    pub fn text("]),
        (include_str!("dlssfg.rs"), &[
            "pub(crate) fn present(",
            "fn make_feature(",
            "fn make_ngx(",
            "    fn run(&mut self, host:",
            "    fn pictures_for(",
            "fn give_up(",
            "fn switch(",
        ]),
        (include_str!("framewarp.rs"), &["    pub fn new("]),
    ] {
        for declaration in declarations {
            let preceding = source.split_once(declaration).expect(declaration).0;
            assert!(
                preceding
                    .lines()
                    .rev()
                    .map(str::trim)
                    .take_while(|line| line.starts_with("#["))
                    .any(|line| line == "#[inline(never)]"),
                "{declaration}",
            );
        }
    }
}
