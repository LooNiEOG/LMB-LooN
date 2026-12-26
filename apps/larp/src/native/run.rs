#[path = "aim_selection.rs"]
mod aim_selection;
#[path = "mod_view.rs"]
mod mod_view;
#[path = "vi_native.rs"]
mod vi_native;
#[path = "../baked_v2.rs"]
mod baked_v2;
#[path = "list_slices.rs"]
mod list_slices;
#[path = "gi_probe_latch.rs"]
mod gi_probe_latch;
#[path = "reflection_cut.rs"]
mod reflection_cut;
#[path = "pt_frontdoor.rs"]
mod pt_frontdoor;
#[path = "rt_distant.rs"]
mod rt_distant;
#[path = "rt_scene.rs"]
mod rt_scene;
#[path = "pt_lights.rs"]
mod pt_lights;
#[path = "pt_scene_hook.rs"]
mod pt_scene_hook;
#[path = "stream_tick.rs"]
mod stream_tick;
#[path = "upscaler_vtable.rs"]
mod upscaler_vtable;

use std::path::Path;

use anyhow::{Context, Result};

use crate::Console;

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn SetThreadExecutionState(flags: u32) -> u32;
}

#[cfg(windows)]
const ES_CONTINUOUS: u32 = 0x8000_0000;

#[cfg(windows)]
struct KeepDisplayAwake(u32);

#[cfg(windows)]
impl KeepDisplayAwake {
    fn begin() -> Self {
        const ES_SYSTEM_REQUIRED: u32 = 1;
        const ES_DISPLAY_REQUIRED: u32 = 2;
        // SAFETY: valid Windows execution state flags on the calling thread.
        Self(unsafe { SetThreadExecutionState(ES_CONTINUOUS | ES_DISPLAY_REQUIRED | ES_SYSTEM_REQUIRED) })
    }
}

#[cfg(windows)]
impl Drop for KeepDisplayAwake {
    fn drop(&mut self) {
        if self.0 != 0 {
            // SAFETY: restores the execution state of the same thread.
            unsafe { SetThreadExecutionState(ES_CONTINUOUS | self.0) };
        }
    }
}

fn sga_record_bridge() -> larp_recomp::sga_record::Bridge {
    use larp_gpu::sga_bridge as gpu;
    use larp_recomp::sga_record as sga;
    use std::ffi::c_void;

    const {
        assert!(size_of::<sga::IndexBufferView>() == size_of::<gpu::IndexBufferView>());
        assert!(align_of::<sga::IndexBufferView>() == align_of::<gpu::IndexBufferView>());
        assert!(size_of::<sga::VertexBufferView>() == size_of::<gpu::VertexBufferView>());
        assert!(align_of::<sga::VertexBufferView>() == align_of::<gpu::VertexBufferView>());
    }

    unsafe extern "system" fn ia_set_index_buffer(
        list: *mut c_void,
        view: *const sga::IndexBufferView,
    ) {
        unsafe { gpu::ia_set_index_buffer(list, view.cast()) }
    }

    unsafe extern "system" fn ia_set_vertex_buffers(
        list: *mut c_void,
        start_slot: u32,
        count: u32,
        views: *const sga::VertexBufferView,
    ) {
        unsafe { gpu::ia_set_vertex_buffers(list, start_slot, count, views.cast()) }
    }

    sga::Bridge {
        take_layout: gpu::take_layout,
        apply_roots: gpu::apply_roots,
        emits: gpu::emits,
        emit_flush: gpu::emit_flush,
        draw_instanced: gpu::draw_instanced,
        draw_indexed_instanced: gpu::draw_indexed_instanced,
        dispatch: gpu::dispatch,
        dispatch_mesh: gpu::dispatch_mesh,
        execute_indirect: gpu::execute_indirect,
        ia_set_primitive_topology: gpu::ia_set_primitive_topology,
        ia_set_index_buffer,
        ia_set_vertex_buffers,
        om_set_stencil_ref: gpu::om_set_stencil_ref,
        rs_set_shading_rate_image: gpu::rs_set_shading_rate_image,
        set_pipeline_state: gpu::set_pipeline_state,
        set_compute_root_signature: gpu::set_compute_root_signature,
        set_root_descriptor_table: gpu::set_root_descriptor_table,
        set_root_constants: gpu::set_root_constants,
        set_root_view: gpu::set_root_view,
    }
}

fn sga_step3_bridge() -> larp_recomp::sga_step3::Step3Bridge {
    use larp_gpu::sga_bridge as gpu;
    use larp_recomp::sga_step3 as sga;
    use std::ffi::c_void;

    const {
        assert!(size_of::<sga::BarrierGroup>() == size_of::<gpu::BarrierGroup>());
        assert!(align_of::<sga::BarrierGroup>() == align_of::<gpu::BarrierGroup>());
    }

    unsafe extern "system" fn barrier_groups(
        list: *mut c_void,
        count: u32,
        groups: *const sga::BarrierGroup,
    ) {
        unsafe { gpu::barrier_groups(list, count, groups.cast()) }
    }

    sga::Step3Bridge {
        close: gpu::close,
        reset_x: gpu::reset_x,
        copy_resource_x: gpu::copy_resource_x,
        barrier_groups,
    }
}

fn sga_step4_bridge() -> larp_recomp::sga_step4::Step4Bridge {
    use larp_gpu::sga_bridge as gpu;

    larp_recomp::sga_step4::Step4Bridge {
        set_descriptor_heaps: gpu::set_descriptor_heaps,
        set_packed_state: gpu::set_packed_state,
        pipeline_sync: gpu::pipeline_sync,
        register_allocator: gpu::register_allocator,
        create_command_allocator: gpu::create_command_allocator,
        create_descriptor_heap: gpu::create_descriptor_heap,
        descriptor_increment: gpu::descriptor_increment,
        create_fence: gpu::create_fence,
        create_query_heap: gpu::create_query_heap,
        create_committed_resource: gpu::create_committed_resource,
        heap_cpu_start: gpu::heap_cpu_start,
        heap_gpu_start: gpu::heap_gpu_start,
        release: gpu::release,
    }
}

fn sga_step4b_bridge() -> larp_recomp::sga_step4b::Step4bBridge {
    use larp_gpu::sga_bridge as gpu;

    larp_recomp::sga_step4b::Step4bBridge {
        constant_buffer_view: gpu::create_constant_buffer_view,
        shader_resource_view: gpu::create_shader_resource_view,
        unordered_access_view: gpu::create_unordered_access_view,
        render_target_view: gpu::create_render_target_view,
        depth_stencil_view: gpu::create_depth_stencil_view,
        copy_descriptors: gpu::copy_descriptors_simple,
        sampler: gpu::create_sampler,
        placed_shader_resource_view: gpu::create_placed_shader_resource_view,
        placed_unordered_access_view: gpu::create_placed_unordered_access_view,
        placed_resource: gpu::create_placed_resource,
    }
}

fn sga_step5_bridge() -> larp_recomp::sga_step5::Step5Bridge {
    use larp_gpu::sga_bridge as gpu;

    larp_recomp::sga_step5::Step5Bridge {
        create_placed_shader_resource_view: gpu::create_placed_shader_resource_view,
        copy_descriptors_simple: gpu::copy_descriptors_simple,
        begin_query: gpu::begin_query,
        end_query: gpu::end_query,
        resolve_query_data: gpu::resolve_query_data,
        write_value32: gpu::write_value32,
        write_value64: gpu::write_value64,
        wait_value64: gpu::wait_value64,
        b2: larp_recomp::sga_step5_b2::Step5B2Bridge {
            get_resource_allocation_info: gpu::get_resource_allocation_info,
            device_console_190: gpu::device_console_190,
            set_frame_interval_x: gpu::set_frame_interval_x,
            schedule_frame_event_x: gpu::schedule_frame_event_x,
            get_frame_statistics_x: gpu::get_frame_statistics_x,
            queue_get_timestamp_frequency: gpu::queue_get_timestamp_frequency,
            pipeline_sync_wait_u32: gpu::pipeline_sync_wait_u32,
        },
        b3: larp_recomp::sga_step5_b3::Step5B3Bridge {
            release_object: gpu::release,
            resource_barrier: gpu::resource_barrier,
            get_resource_allocation_info: gpu::get_resource_allocation_info,
            create_pipeline_state_x_218: gpu::create_pipeline_state_x_218,
            wait_frame_event_x: gpu::wait_frame_event_x,
        },
        b6: larp_recomp::sga_step5_b6::Step5B6Bridge { texture_contents_created: gpu::texture_contents_created },
        writeback_gpu_pools: {
            let fast = crate::heap_events::writeback_fast_on();
            larp_gpu::heapfeed::writeback_banner(fast);
            (crate::heap_events::writeback_timing_on() || fast).then_some(crate::heap_events::writeback_gpu_pools_2678250)
        },
    }
}


#[cfg(windows)]
fn name_direct_main_thread() {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadDescription};
    let name: Vec<u16> = "title-main\0".encode_utf16().collect();
    // SAFETY: current thread pseudo-handle and NUL-terminated UTF-16 string.
    let _ = unsafe { SetThreadDescription(GetCurrentThread(), name.as_ptr()) };
}

#[cfg(not(windows))]
fn name_direct_main_thread() {}

fn is_native_ultrawide(res: (u32, u32)) -> bool {
    matches!(
        res,
        (1920, 1200) | (2560, 1080) | (2560, 1600) | (3440, 1440) | (3840, 1600) | (5120, 1440) | (5120, 2160)
    )
}

fn resolve_match_monitor(w: u32, h: u32, series_s: bool) -> (u32, u32) {
    let clamped = larp_gpu::monitor::clamp_match_monitor(w, h, series_s);
    if series_s && (clamped.0 > 2560 || clamped.1 > 1440) {
        (2560, 1440)
    } else {
        clamped
    }
}

pub(crate) struct DirectTitle {
    pub module: windows_sys::Win32::Foundation::HMODULE,
    pub size: usize,
    pub hal_module: windows_sys::Win32::Foundation::HMODULE,
    pub hal_path: std::path::PathBuf,
    pub game_dir: std::path::PathBuf,
}

fn observe_frames(trace_jobs: bool) {
    fn on_present<const TRACE_JOBS: bool>(interval: u32, draws: u64) {
        larp_hle::settings::inbox::poll_present();
        larp_gpu::qa_remote::set_inbox_seq(larp_hle::settings::inbox::last_inbox_seq());
        if TRACE_JOBS {
            crate::tupdate_trace::frame(interval, draws);
        } else {
            larp_loader::rea_profiler_frame(interval, draws);
        }
    }
    larp_hle::on_frame_present(if trace_jobs { on_present::<true> } else { on_present::<false> });
}

pub fn run(
    exe: &Path,
    stream_budget: Option<u64>,
    card_budget: Option<u64>,
    title_args: &[String],
    deferred_mods: crate::mods::DeferredMods,
    direct: DirectTitle,
) -> Result<()> {
    use larp_hle::{HleResolver, HostPolicy};
    use larp_loader::{BindReport, WithTitleDlls};

    // A title that relaunched itself: the old process must be gone first.
    larp_hle::modules::lifecycle::wait_for_previous();
    let cfg = larp_core::Config::load()?;
    let exe_dir = exe.parent().unwrap_or(Path::new("."));
    let title_dir = direct.game_dir.as_path();
    larp_hle::modules::gameinput::mouse::detect_native_kbm_mod(title_dir, deferred_mods.libraries());
    let original = std::fs::read(exe).with_context(|| format!("reading {}", exe.display()))?;
    let info = larp_pe::ImageInfo::parse(&original)?;
    let original_hash = blake3::hash(&original);
    let hash = original_hash.to_hex();
    let has_nvi = larp_loader::has_nvi_section(&info);
    let uses_native_vi_hal = larp_hle::hal_bridge::imports_hal(&info);
    let http_slots = direct_http_slots(&info)?;
    let bink_slots = direct_bink_slots(&info)?;
    let baked_sga = BakedSga::from_imports(&info)?;
    anyhow::ensure!(!larp_hle::modules::d3d12x::virtual_hud(), "virtual HUD is not supported with baked SGA");
    let baked_sga = baked_sga
        .filter(|_| uses_native_vi_hal && larp_loader::has_nvi_direct_tls_in_pe(&info, &original))
        .context("direct startup requires the full baked SGA and TLS image")?;
    anyhow::ensure!(info.size_of_image as usize == direct.size && !info.is_dll(),
        "direct startup file does not describe the main process image");
    let build = identify_build(&hash, has_nvi, uses_native_vi_hal, Some(std::ffi::OsStr::new("1")));
    let rva_hash_hex = build.map_or(hash.as_str(), |b| b.canonical_blake3).to_owned();
    let rva_hash = rva_hash_hex
        .parse::<blake3::Hash>()
        .unwrap_or(original_hash);
    match build {
        Some(build) => {
            println!("build          {} ({hash})", build.label);
            if !rva_hash_hex.eq_ignore_ascii_case(&hash) {
                println!("larp           retail RVA alias ({rva_hash_hex})");
            }
        }
        None => println!("build          unknown ({hash})"),
    }

    // A missing manifest leaves id 0 and no storage quota.
    let manifest =
        std::fs::read_to_string(title_dir.join("MicrosoftGame.config")).unwrap_or_default();
    let title = larp_hle::runtime::Title::from_manifest(&manifest);
    let settings = cfg.data_dir.join(format!("{:08X}", title.id)).join("settings.ini");
    if larp_hle::settings::lmb_config::active_path().is_none() {
        let saved = larp_hle::settings::layer_value(&settings, "frame_rate");
        let env = std::env::var_os("LARP_FRAME_RATE");
        if let Some(rate) = direct_frame_rate_default(env.as_deref(), saved.as_deref()) {
            unsafe { std::env::set_var("LARP_FRAME_RATE", rate) };
            tracing::info!("larp: no frame-rate cap is chosen: LARP_FRAME_RATE={rate}");
        }
    }
    let keep = larp_hle::settings::layer_value(&settings, "keep_graphics_pipelines");
    let keep_env = std::env::var_os("LARP_KEEP_GRAPHICS_PIPELINES");
    larp_hle::modules::d3d12x::configure_graphics_pipeline_residency(keep_graphics_pipelines(
        keep_env.as_deref(),
        keep.as_deref(),
    ));
    if let Some(build) = build {
        let seed = build.seed_pipelines;
        larp_hle::modules::d3d12x::seed_pipelines(seed.drawn, seed.quads);
    }
    larp_hle::modules::d3d12x::use_shader_cache(cfg.cache_subdir("shaders")?, pipelines_dir(&cfg, &settings)?);
    // Our replacement shaders, before the title starts.
    larp_hle::modules::d3d12x::shader_replace::open().map_err(anyhow::Error::msg)?;
    larp_hle::modules::dstorage::warm_start(title_dir);
    // SAFETY: the HAL passes the live Windows main-module handle.
    let image = unsafe { larp_loader::LoadedImage::from_process_module(direct.module, exe.to_owned(), info) }?;
    validate_direct_header(&image)?;
    // SAFETY: The direct image is validated and no title threads have started.
    unsafe { gi_probe_latch::install(&image, &rva_hash_hex) };
    let v2 = baked_v2::Boot::detect(&image)?.context("direct startup requires the .nvbc boot cells and HAL v2")?;
    // The title's watchdog is fed while a draw or dispatch waits for its
    // pipeline (`larp_gpu::pipeline`, "wait for every pipeline").
    if let Some(heartbeat) = larp_loader::watchdog_heartbeat(image.base(), &rva_hash) {
        larp_hle::modules::d3d12x::feed_watchdog_at(heartbeat);
    }
    larp_hle::runtime::set_main_image(image.base());
    larp_hle::runtime::set_image_path(image.base(), exe);
    larp_hle::modules::kernel::set_title_args(exe, title_args);
    println!(
        "mapped at      {:#x} (preferred {:#x})",
        image.base(),
        image.info().image_base
    );
    larp_hle::spin_floor::configure();
    let resolver = HleResolver::new(HostPolicy::default());
    let storage = cfg.data_subdir(&format!("{:08X}/storage", title.id))?;
    println!(
        "title          {:08X}, storage {} ({} MB)",
        title.id,
        storage.display(),
        title.storage_bytes >> 20
    );
    // The console's fixed drives: the package as `G:`, temporary files `T:`.
    larp_hle::modules::files::mount_at('G', title_dir);
    let temp = cfg.data_subdir(&format!("{:08X}/temp", title.id))?;
    larp_hle::modules::files::mount_at('T', &temp);
    larp_hle::runtime::set_title(larp_hle::runtime::Title { storage, ..title });
    let chosen = larp_hle::settings::chosen_console(&larp_hle::runtime::title().settings_file());
    larp_hle::settings::console_from_command_line(false);
    let console = if chosen == Some(true) { Console::SeriesS } else { Console::SeriesX };
    larp_hle::console::set(match console {
        Console::SeriesX => larp_hle::console::Console::SeriesX,
        Console::SeriesS => larp_hle::console::Console::SeriesS,
    });
    println!("console        {}", larp_hle::console::current().name());
    larp_hle::cardmem::ask(card_budget.map(|mb| mb << 20));
    let dlls = crate::direct::title_dlls(image.info(), exe_dir)?;
    for (name, dll) in &dlls {
        println!("title dll      {name} at {:#x}", dll.base());
        larp_hle::runtime::set_image_path(dll.base(), &exe_dir.join(name));
    }

    let with_dlls = WithTitleDlls {
        inner: &resolver,
        dlls: &dlls,
    };
    // The title's Bink exports go through the movie skipper when
    // LARP_SKIP_BINK / LARP_SKIP_INTRO ask for it (bound as before otherwise).
    let with_dlls = larp_hle::modules::bink::SkipMovies { inner: &with_dlls };
    let show = |name: &str, report: BindReport| {
        println!(
            "bound          {name}: {} hle, {} host, {} title, {} missing",
            report.hle,
            report.host,
            report.title,
            report.missing.len()
        );
        for m in &report.missing {
            println!("  missing      {}!{}", m.dll, m.symbol);
        }
    };
    for (name, dll) in &dlls {
        show(name, dll.overlay_imports(&with_dlls)?);
    }
    let exe_name = exe.file_name().unwrap_or_default().to_string_lossy();
    // SAFETY: the HAL supplied its own static module handle.
    let session = unsafe {
        larp_hle::hal_bridge::HalSession::register_loaded(direct.hal_module, direct.hal_path.clone())
    }.map_err(anyhow::Error::msg)?;
    let extras = v2.count();
    register_direct_slots(&image, &session, extras, http_slots, bink_slots)?;
    baked_sga.validate(&image, &session)?;
    show(&exe_name, image.overlay_imports(&crate::direct::DirectImports(&with_dlls))?);
    tracing::info!("larp: Windows bound {} HAL imports and the runtime registered 49 platform slots", 207 + extras + http_slots + bink_slots);
    #[cfg(windows)]
    let _display_awake = KeepDisplayAwake::begin();
    // Reserve a virtual-only cushion below 4 GiB before the host D3D12 device
    // (e.g. AMD `amdxc64.dll`) is created, so the title's 32-bit descriptor
    // heap reservation always fits.
    larp_hle::modules::xmem::reserve_low4g_cushion();
    // Release DualSense adaptive triggers and stop pad rumble if `run` returns
    // normally or unwinds after startup.
    struct PadReleaseGuard;
    impl Drop for PadReleaseGuard {
        fn drop(&mut self) {
            larp_hle::modules::gameinput::shutdown();
        }
    }
    let _pad_release = PadReleaseGuard;
    struct HdrAutoGuard;
    impl Drop for HdrAutoGuard {
        fn drop(&mut self) {
            larp_gpu::hdrauto::restore();
        }
    }
    larp_gpu::hdrauto::start();
    let _hdr_auto = HdrAutoGuard;
    struct SessionTelemetry;
    impl Drop for SessionTelemetry {
        fn drop(&mut self) {
            larp_gpu::log_native_fence_wait_summary();
            larp_gpu::log_rt_shutdown_stats();
            larp_hle::modules::dstorage::log_low_io_priority_summary();
            larp_gpu::pc_dstorage::report_exit();
            larp_gpu::pc_bindless::report_exit();
            larp_gpu::pipeline::log_shader_pack_only_summary();
            larp_hle::hal_bridge::log_exit_summary();
            if crate::heap_events::writeback_timing_on() {
                crate::heap_events::log_writeback_timing_summary();
            }
            crate::mips::log_budget_summary();
        }
    }
    let _session_telemetry = SessionTelemetry;
    // Which processors title threads run on, before anything starts one.
    larp_hle::modules::placement::start();
    // The settings file before the hooks that read it.
    larp_hle::settings::load(larp_hle::runtime::title().settings_file());
    larp_hle::settings::inbox::start();
    let series_s = matches!(console, Console::SeriesS);
    let resolved_res = larp_hle::settings::requested_resolution().or_else(|| {
        let (w, h) = larp_gpu::monitor::chosen_physical_size()?;
        let clamped = resolve_match_monitor(w, h, series_s);
        larp_hle::settings::set_match_monitor_resolution(clamped);
        larp_hle::modules::d3d12x::set_default_present_cap(clamped.0, clamped.1);
        larp_gpu::set_present_size(clamped.0, clamped.1);
        println!(
            "resolution     match_monitor: {}x{} (monitor {}x{})",
            clamped.0, clamped.1, w, h
        );
        Some(clamped)
    });
    if let Some(res) = resolved_res {
        if is_native_ultrawide(res) {
            let _ = larp_core::NATIVE_OUTPUT.set(res);
            println!("resolution     native SDR display mode {}x{}", res.0, res.1);
            // Before the boot cells and the title's first settings: both take the interface's size from here.
            if hash.as_str() == vi_native::NATIVE
                && rva_hash_hex == vi_native::RETAIL
                && vi_native::wanted(res, series_s, true, std::env::var("LMB_NATIVE_UW").as_deref() != Ok("0"))
            {
                match larp_hle::modules::d3d12x::choose_native_wide_hud(res) {
                    Some((w, h)) => println!("ultrawide     full-width interface {w}x{h} for {}x{}", res.0, res.1),
                    None => println!("ultrawide     interface stays 16:9 in the middle (hud_placement is not \"screen edges\", or it is turned off)"),
                }
            }
        }
    } else if series_s {
        larp_hle::modules::d3d12x::set_default_present_cap(1920, 1080);
    }
    drop(original);
    larp_gpu::pieces::arm_eviction();
    larp_loader::report_crashes();
    larp_loader::log_crashes_to(temp.with_file_name("crashes.log"));
    larp_hle::modules::kernel::report_host_aborts();
    larp_hle::runtime::use_console_timers();
    // Every thread's stack when the title stops for good (the stall observer).
    larp_hle::modules::d3d12x::stacks_at_stall(larp_loader::dump_stacks);
    larp_core::phase::init();
    larp_core::flight::init();
    larp_loader::start_rea_profiler(
        image.base(),
        image.info().size_of_image as usize,
        larp_gpu::bench_score_window_source(),
    );
    larp_gpu::title_address::set_title(image.base(), image.info().size_of_image as usize);
    larp_gpu::slot_census::set_title(image.base(), image.info().size_of_image as usize);
    larp_gpu::uma_harvest::start();
    #[cfg(feature = "diagnostics")]
    diagnostics();
    // Before any hook: it aims the title's instructions at moved arrays, and a detour's copy of some would not follow.
    let baked_subrender = baked_subrender_homes(&image, &rva_hash_hex)?;
    crate::constant_uploads::align(&rva_hash_hex, image.base());
    baked_sga.register_baked_sga(&image, &session)?;
    let hal = baked_v2::Hal::from_session(&session)?;
    let table = v2.bridge(image.base())?;
    let options = baked_v2::Options {
        hash: &rva_hash_hex,
        homes: baked_subrender.context("missing .nvsr")?,
        series_s: matches!(console, Console::SeriesS),
        budget: stream_budget.map(|mb| mb << 20),
        bridge: table.as_ref().map(|t| t.as_slice()),
        trace_path: std::env::var_os("LARP_TUPDATE_TRACE_OUT")
            .filter(|path| !path.is_empty())
            .map_or_else(|| temp.with_file_name("tupdate-jobs.tsv"), std::path::PathBuf::from),
        capture_ped: crate::spawn_spot::ped_detour_allowed(&deferred_mods),
    };
    let trace_jobs = v2.initialize(&image, &hal, options, || dlss(&rva_hash_hex, &image))?;
    // The native build may alias an unknown conversion to the retail layout.
    // Require the exact tested conversion as well as the matching retail layout.
    if hash.as_str() == vi_native::NATIVE && rva_hash_hex == vi_native::RETAIL {
        if let Some(res) = resolved_res.filter(|&res| vi_native::wanted(
            res, series_s, is_native_ultrawide(res), std::env::var("LMB_NATIVE_UW").as_deref() != Ok("0"),
        )) {
            // SAFETY: the exact verified image is mapped, before title threads start.
            // Keep the baked SGA interface intact and use the native output surface.
            unsafe { vi_native::install(image.base(), image.info().size_of_image as usize, &rva_hash_hex, res)? };
        }
        // SAFETY: same verified mapping and startup phase as above.
        unsafe { aim_selection::install(&rva_hash_hex, image.base()) };
    } else {
        tracing::warn!("Native aiming and ultrawide skipped for an untested conversion");
    }
    crate::spawn_spot::start_route(image.base());
    crate::hooks::start_empty_wake_gate();
    crate::hooks::start_ready_wake_cap();
    crate::worker_poll::start(image.base());
    crate::audio_cmd_ring::start(image.base());
    crate::rain::install(&rva_hash_hex, image.base(), image.info().size_of_image as usize, true);
    crate::pc_binds::install(&rva_hash_hex, image.base());
    crate::phone_exposure::install(&rva_hash_hex, image.base());
    crate::frustum::install(&rva_hash_hex, image.base());
    crate::loading_guard::install(image.base());
    observe_frames(trace_jobs);
    larp_hle::modules::lifecycle::log_at_exit(larp_hle::hal_bridge::log_exit_summary);
    larp_hle::modules::lifecycle::log_at_exit(crate::subrender::log_a2_first_exit_summary);
    larp_hle::modules::lifecycle::log_at_exit(crate::subrender::log_fast_pop_exit_summary);
    larp_hle::modules::lifecycle::log_at_exit(crate::subrender::log_lighting_seed_exit_summary);
    if crate::subrender::lighting_slot_probe_enabled() {
        larp_hle::modules::lifecycle::log_at_exit(crate::subrender::log_lighting_slot_probe_exit_summary);
    }
    larp_hle::modules::lifecycle::log_at_exit(larp_gpu::pieces::log_answer_shared_exit_summary);
    larp_hle::modules::lifecycle::log_at_exit(larp_recomp::alloc::pressure::report);
    larp_hle::modules::lifecycle::log_at_exit(larp_recomp::sga_step5_b2::report_material_pool);
    larp_recomp::view_pool::on_starved(larp_hle::slotfree::reclaim);
    larp_hle::modules::lifecycle::log_at_exit(larp_recomp::view_pool::log_exit_summary);
    larp_hle::modules::lifecycle::log_at_exit(larp_recomp::tables::log_exit_summary);
    larp_hle::modules::lifecycle::log_at_exit(larp_hle::slotfree::log_exit_summary);
    larp_hle::modules::lifecycle::log_at_exit(larp_gpu::upscaler::report_exit);
    if larp_gpu::uma_harvest::on() {
        larp_hle::modules::lifecycle::log_at_exit(larp_gpu::uma_harvest::finish);
    }
    if larp_gpu::wcdemand::lazy_taken_enabled() {
        larp_hle::modules::lifecycle::log_at_exit(larp_gpu::wcdemand::log_lazy_taken_exit_summary);
    }
    if crate::heap_events::writeback_timing_on() {
        larp_hle::modules::lifecycle::log_at_exit(crate::heap_events::log_writeback_timing_summary);
    }
    larp_hle::modules::lifecycle::log_at_exit(crate::mips::log_budget_summary);
    baked_sga.validate(&image, &session)?;
    crate::xbox_rip::install(&image)?;
    larp_hle::modules::lifecycle::log_at_exit(crate::xbox_rip::log_exit_summary);
    // SAFETY: direct image is validated, baked_v2 is initialized, and no title threads have started.
    unsafe { crate::async_lend::install(&image, &rva_hash_hex)? };
    let lend_mask = crate::async_lend::enabled_mask();
    tracing::info!(on = lend_mask != 0, mask = format_args!("{lend_mask:#x}"), "LARP_ASYNC_LEND");
    if lend_mask != 0 {
        larp_hle::modules::lifecycle::log_at_exit(crate::async_lend::log_exit_summary);
    }
    crate::buffer_deadline::install(&rva_hash_hex, image.base())?;
    crate::mesh_producer::start(image.base());
    // Start only after setup succeeds, immediately before title code runs.
    larp_loader::report_fixup_misses(image.base(), &rva_hash);
    larp_loader::know_watchdog_kills(image.base(), &rva_hash);
    let _title_watchdog = quiet_title_watchdog(image.base(), &rva_hash);
    // SAFETY: imports are bound; from here on we run title code.
    let start = if trace_jobs {
        crate::tupdate_trace::start_main
    } else {
        larp_hle::modules::placement::title_thread
    };
    crate::direct::start_stop_timer().context("starting LARP_STOP_AFTER_S timer")?;
    start();
    v2.audit()?;
    name_direct_main_thread();
    let deferred_mods = deferred_mods.with_native_vise();
    if !deferred_mods.is_empty() {
        // SAFETY: the mapped image, whose checks are done.
        match unsafe { mod_view::show_retail_headers(image.base(), image.info()) } {
            Ok(size) => tracing::info!(size, "mods: the title's headers show its size before the conversion"),
            Err(error) => tracing::warn!(%error, "mods: the title's headers keep the converted size; mods may not know the game"),
        }
    }
    deferred_mods.load();
    std::mem::forget(_title_watchdog);
    #[cfg(windows)]
    std::mem::forget(_display_awake);
    std::mem::forget(_pad_release);
    std::mem::forget(_hdr_auto);
    // The title runs after this stack returns. Lifecycle shutdown flushes
    // the pipeline cache and each registered exit summary before terminating.
    std::mem::forget(_session_telemetry);
    if trace_jobs {
        larp_hle::modules::lifecycle::before_exit(crate::tupdate_trace::exit);
    }
    tracing::info!("larp: direct startup complete on the Windows main thread");
    Ok(())
}

/// The folder compiled pipelines are kept in: `LARP_PIPELINE_CACHE_DIR`,
/// else `pipeline_cache_dir` of the title's settings file (read here, before
/// the title starts), else the cache's `pipelines`. A folder asked for that
/// is inside the source tree or cannot be made is said once, and the
/// cache's is used.
fn pipelines_dir(cfg: &larp_core::Config, settings: &Path) -> Result<std::path::PathBuf> {
    use larp_core::config::{PipelinesFrom, cache_dir_at, pipelines_override};
    let setting = larp_hle::settings::layer_value(settings, "pipeline_cache_dir");
    let env = std::env::var_os("LARP_PIPELINE_CACHE_DIR");
    if let Some((dir, from)) = pipelines_override(env.as_deref(), setting.as_deref()) {
        let by = match from {
            PipelinesFrom::Env => "LARP_PIPELINE_CACHE_DIR".to_owned(),
            PipelinesFrom::Settings => format!("pipeline_cache_dir in {}", settings.display()),
        };
        match cache_dir_at(&dir) {
            Ok(dir) => {
                let fixed = from == PipelinesFrom::Env && pipelines_override(None, setting.as_deref()).is_some();
                println!(
                    "pipelines      kept in {} (from {by}){}",
                    dir.display(),
                    if fixed { "; fixed by the environment: pipeline_cache_dir (LARP_PIPELINE_CACHE_DIR)" } else { "" }
                );
                return Ok(dir);
            }
            Err(e) => tracing::warn!(
                "pipeline cache: {} (from {by}) cannot be used ({e:#}); the cache's pipelines folder is used",
                dir.display()
            ),
        }
    }
    cfg.cache_subdir("pipelines")
}

fn keep_graphics_pipelines(env: Option<&std::ffi::OsStr>, setting: Option<&str>) -> bool {
    env.map_or(setting == Some("on"), |value| value == "1")
}

fn direct_frame_rate_default(env: Option<&std::ffi::OsStr>, saved: Option<&str>) -> Option<&'static str> {
    let chosen = saved.is_some_and(|value| !value.trim().eq_ignore_ascii_case("default"));
    (env.is_none() && !chosen).then_some("unlimited")
}

#[cfg(test)]
#[test]
fn direct_boot_runs_uncapped_unless_a_frame_rate_is_chosen() {
    let env = |value: &'static str| Some(std::ffi::OsStr::new(value));
    assert_eq!(direct_frame_rate_default(None, None), Some("unlimited"));
    assert_eq!(direct_frame_rate_default(None, Some(" Default ")), Some("unlimited"));
    assert_eq!(direct_frame_rate_default(env("60"), None), None);
    assert_eq!(direct_frame_rate_default(env("60"), Some("default")), None);
    assert_eq!(direct_frame_rate_default(None, Some("30")), None);
    assert_eq!(direct_frame_rate_default(env("240"), Some("30")), None);
    let frame_rate = larp_game::settings::SETTINGS.iter().find(|setting| setting.key == "frame_rate").unwrap();
    assert_eq!(larp_hle::settings::env_value(frame_rate, "unlimited"), Some(1000.0));
}

// The identified title's sampler key rewrite (new keys and the live rebuild).
const SAMPLER_KEY_BIAS_RVA: usize = 0x12B_9680;
const SAMPLER_KEY_BIAS_ENTRY: &[u8] = &[
    0x80, 0x39, 0x00, 0x74, 0x14, 0xC5, 0xFA, 0x10, 0x05, 0x93, 0x9A, 0x2F, 0x06,
];
static SAMPLER_TITLE_BASE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

unsafe extern "system" fn sampler_key_bias(key: *mut u8) {
    use std::sync::atomic::Ordering::Relaxed;
    let base = SAMPLER_TITLE_BASE.load(Relaxed);
    // SAFETY: the matched title function receives a writable 36-byte key.
    // These image globals are the same operands used by the replaced function.
    unsafe {
        if key.read() == 0
            || ((base + 0x75B_311C) as *const u8).read_volatile() == 1 && key.add(8).read() & 0x20 == 0
        {
            return;
        }
        let global = ((base + 0x75B_3120) as *const f32).read_volatile();
        let secondary = key.add(4).cast::<f32>();
        secondary.write_unaligned(larp_gpu::sampler::title_secondary_mip_bias(secondary.read_unaligned(), global));
    }
}

fn dlss(hash: &str, image: &larp_loader::LoadedImage) -> Result<bool> {
    use larp_hle::dlss;
    let mode = larp_game::hooks::hooks(hash).and_then(|h| h.upscaler_mode);
    dlss::keep_own_until_asked();
    let not_used = |why: &str| {
        println!("dlss           not used: {why}");
        dlss::not_used(why);
    };
    let Some(mode) = mode else {
        println!("dlss           not used: no hooks for this build (the upscaler's pick)");
        dlss::not_used("no hooks for this build (the upscaler's pick)");
        return Ok(false);
    };
    // Each upscaler readied by itself: one missing leaves the other.
    let mut ready = false;
    let (amd, ditto) = (larp_hle::ffx::Library::Amd, larp_hle::ffx::Library::Ditto);
    for (upscaler, name, prepared) in [
        (dlss::DLSS, "DLSS", dlss::prepare()),
        (dlss::FSR, "FSR", larp_hle::fsr::prepare(amd)),
        (dlss::DITTO, "DittoSR", larp_hle::fsr::prepare(ditto)),
        (dlss::XESS, "XeSS", larp_hle::xess::prepare()),
    ] {
        match prepared {
            Ok(line) => {
                println!("dlss           {name}: {line}");
                ready = true;
            }
            Err(why) => {
                println!("dlss           {name} not there: {why}");
                dlss::missing(upscaler, &why);
                if upscaler == dlss::DLSS {
                    dlss::missing(dlss::DLSS_RR, &why);
                }
            }
        }
    }
    if !ready {
        not_used("neither DLSS, FSR nor DittoSR is there");
        return Ok(false);
    }
    let f = &mode.mip_bias;
    // The build identifies this entry and its two-width ABI before title threads start.
    let hook = larp_gpu::sampler::upscaler_mip_bias as *const () as usize;
    match unsafe { larp_loader::replace(image.base() + f.rva, f.entry, hook) } {
        Ok(()) => {
            tracing::info!(rva = f.rva, "upscaler mip bias: title function replaced");
            if f.rva == 0x28F_19D0 {
                SAMPLER_TITLE_BASE.store(image.base(), std::sync::atomic::Ordering::Relaxed);
                // SAFETY: this title build and the replacement entry are both verified before title threads run.
                if let Err(error) = unsafe {
                    larp_loader::replace(
                        image.base() + SAMPLER_KEY_BIAS_RVA,
                        SAMPLER_KEY_BIAS_ENTRY,
                        sampler_key_bias as *const () as usize,
                    )
                } {
                    tracing::warn!(%error, "upscaler mip bias: native sampler easing unavailable");
                }
            }
        }
        Err(error) => {
            upscaler_vtable::use_manual_mip_bias();
            tracing::warn!(rva = f.rva, %error, "upscaler mip bias: using manual mode 2 in the native vtable");
        }
    }
    let f = &mode.stream_tick;
    match unsafe { stream_tick::place(image.base(), f) } {
        Ok(()) => tracing::info!(rva = f.rva, "texture streaming tick: title function replaced"),
        Err(error) => tracing::warn!(rva = f.rva, %error, "texture streaming tick: not replaced"),
    }
    // Frame generation goes by the upscaler dispatch's inputs.
    crate::hooks::camera_source(hash, image.base());
    // Each generator's answer: NGX's where DLSS's prepare made it
    // ready, AMD's where its runtime loads (`larp_hle::ffx::prepare`).
    for line in larp_hle::dlssfg::prepare() {
        println!("dlss           {line}");
    }
    Ok(true)
}

/// The debugging aids (README): scheduled stack dumps.
#[cfg(feature = "diagnostics")]
fn diagnostics() {
    larp_loader::dump_stacks_on_schedule();
    larp_hle::modules::audio::timing_probe();
}

/// Identifies the title build from its BLAKE3 hash, with opt-in
/// `LARP_NATIVE_VI_BOOT=1` fallback for freshly rebuilt `.nvi` executables
/// that import `native_vi_hal.dll`.
fn identify_build(
    hash: &str,
    has_nvi: bool,
    imports_native_vi_hal: bool,
    native_vi_boot_env: Option<&std::ffi::OsStr>,
) -> Option<&'static larp_game::KnownBuild> {
    if let Some(build) = larp_game::identify(hash) {
        return Some(build);
    }
    let opt_in = native_vi_boot_env
        .and_then(std::ffi::OsStr::to_str)
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"));
    if opt_in && has_nvi && imports_native_vi_hal {
        return Some(&larp_game::KNOWN_BUILDS[0]);
    }
    None
}

struct BakedSga {
    slots: [(larp_recomp::baked_sga::Entry, u32); larp_recomp::baked_sga::SLOT_COUNT],
}

impl BakedSga {
    fn from_imports(info: &larp_pe::ImageInfo) -> Result<Option<Self>> {
        use larp_hle::hal_bridge::is_hal_dll;
        use larp_pe::ImportSymbol;
        use larp_recomp::baked_sga;

        let sga_imports = |modules: &[larp_pe::ImportModule]| {
            modules.iter().filter(|module| is_hal_dll(&module.dll))
                .flat_map(|module| &module.entries).filter_map(|entry| {
                    match &entry.symbol {
                        ImportSymbol::Name { name, .. } if name.starts_with("nvi_sga_") =>
                            Some((name.clone(), entry.iat_slot_rva)),
                        _ => None,
                    }
                }).collect::<Vec<_>>()
        };
        let normal = sga_imports(&info.imports);
        anyhow::ensure!(sga_imports(&info.delay_imports).is_empty(), "baked SGA imports must be static");
        if normal.is_empty() {
            return Ok(None);
        }
        let mut by_name = std::collections::BTreeMap::new();
        let mut iats = std::collections::BTreeSet::new();
        for (name, iat) in normal {
            anyhow::ensure!(iats.insert(iat) && by_name.insert(name.clone(), iat).is_none(),
                "duplicate baked SGA HAL import {name}");
        }
        let entries = baked_sga::entries().map_err(anyhow::Error::msg)?;
        let mut slots = entries.map(|entry| (entry, 0));
        for (entry, iat) in &mut slots {
            *iat = by_name.remove(entry.export).with_context(|| {
                format!("baked SGA title is missing import {}", entry.export)
            })?;
        }
        anyhow::ensure!(by_name.is_empty(), "unexpected baked SGA HAL imports: {:?}", by_name.keys());
        Ok(Some(Self { slots }))
    }

    fn register_baked_sga(
        &self,
        image: &larp_loader::LoadedImage,
        session: &larp_hle::hal_bridge::HalSession,
    ) -> Result<()> {
        let continuation = self.validate(image, session)?;
        // SAFETY: validation passed after the host hooks and the subrender
        // relocation. No title thread has run.
        unsafe {
            larp_recomp::baked_sga::init_state(
                image.base(), image.info().size_of_image as usize, continuation, larp_recomp::baked_sga::Bridges {
                    record: sga_record_bridge(),
                    step3: sga_step3_bridge(),
                    step4: sga_step4_bridge(),
                    step4b: sga_step4b_bridge(),
                    step5: sga_step5_bridge(),
                },
            ).map_err(anyhow::Error::msg)?;
            session.register_baked_sga(self.slots.map(|(entry, _)| (entry.rva, entry.address)))
                .map_err(anyhow::Error::msg)?;
        }
        larp_recomp::bridge::claim_baked_sga(self.slots.map(|(entry, _)| entry.rva))
            .map_err(anyhow::Error::msg)?;
        tracing::info!("larp-hal: registered 157/157 baked SGA dispatch slots and installed native upload entries");
        Ok(())
    }

    fn validate(
        &self,
        image: &larp_loader::LoadedImage,
        session: &larp_hle::hal_bridge::HalSession,
    ) -> Result<usize> {
        use larp_recomp::baked_sga;
        anyhow::ensure!(larp_loader::title_tls_index().is_some(), "baked SGA requires the title TLS index");
        anyhow::ensure!(session.supports_baked_sga(), "{} lacks nvi_hal_register_sga157_v1", session.loaded_from().display());
        let nvi = image.info().sections.iter().find(|section| section.name == ".nvi")
            .context("baked SGA title is missing .nvi")?;
        let nvid = image.info().sections.iter().find(|section| section.name == ".nvid")
            .context("baked SGA title is missing .nvid")?;
        anyhow::ensure!(nvid.characteristics & 0xe000_0000 == 0xc000_0000, "invalid .nvid permissions");
        for &(entry, iat) in &self.slots {
            let prefix = read_baked_code(image, ".text", entry.rva)
                .with_context(|| format!("reading baked entry {}", entry.export))?;
            anyhow::ensure!(baked_sga::detour_iat(entry.rva, prefix, |rva| read_baked_code(image, ".nvi", rva)) == Some(iat),
                "baked SGA entry {} at {:#x} does not jump to its HAL IAT slot", entry.export, entry.rva);
            anyhow::ensure!(iat.checked_sub(nvid.rva).and_then(|offset| offset.checked_add(8))
                .is_some_and(|end| end <= nvid.virtual_size), "SGA HAL slot is outside .nvid");
            let symbol = larp_pe::ImportSymbol::Name { hint: 0, name: entry.export.to_owned() };
            let addr = session.resolve_symbol(&symbol).with_context(|| format!("HAL is missing {}", entry.export))?;
            // SAFETY: the verified, bound .nvid slot remains mapped until title entry.
            let bound = unsafe { image.read_pointer(iat) }
                .map_err(|err| anyhow::anyhow!("cannot read HAL slot {iat:#x}: {err:?}"))?;
            anyhow::ensure!(bound == addr, "baked SGA HAL slot for {} was rebound", entry.export);
        }
        let header: [u8; 16] = read_baked_code(image, ".nvi", nvi.rva)
            .context("missing SGA continuation header")?;
        anyhow::ensure!(&header[..8] == baked_sga::CONTINUATION_MAGIC && header[12..] == [0; 4],
            "invalid SGA continuation header");
        let rva = u32::from_le_bytes(header[8..12].try_into().unwrap());
        let stub = read_baked_code(image, ".nvi", rva).context("missing SGA continuation stub")?;
        anyhow::ensure!(baked_sga::valid_flush_continuation(rva, stub), "invalid graphics-state continuation");
        Ok(image.base() + rva as usize)
    }
}

pub(crate) fn read_baked_code<const N: usize>(image: &larp_loader::LoadedImage, name: &str, rva: u32) -> Option<[u8; N]> {
    let section = image.info().sections.iter().find(|section| section.name == name)?;
    let end = rva.checked_sub(section.rva)?.checked_add(u32::try_from(N).ok()?)?;
    if section.characteristics & 0xe000_0000 != 0x6000_0000 ||
        end > section.virtual_size.min(section.file_size) ||
        rva.checked_add(N as u32)? > image.info().size_of_image {
        return None;
    }
    let address = image.base().checked_add(rva as usize)?;
    // SAFETY: image retains the loader mapping and the entire span is in a
    // verified readable executable section, before any title thread runs.
    Some(unsafe { (address as *const [u8; N]).read() })
}

const BAKED_SUBRENDER_SECTION: &str = ".nvsr";
const BAKED_SUBRENDER_FLAGS: u32 = 0xc000_0040;

fn baked_subrender_section(sections: &[larp_pe::SectionInfo], size_of_image: u32) -> Result<Option<&larp_pe::SectionInfo>> {
    let mut named = sections.iter().filter(|section| section.name == BAKED_SUBRENDER_SECTION);
    let Some(section) = named.next() else { return Ok(None) };
    anyhow::ensure!(named.next().is_none(), "the image has more than one .nvsr section");
    anyhow::ensure!(section.characteristics == BAKED_SUBRENDER_FLAGS,
        ".nvsr must be initialized read-write data, not {:#x}", section.characteristics);
    anyhow::ensure!(section.rva != 0 && section.rva.is_multiple_of(64), ".nvsr at {:#x} is not on 64 bytes", section.rva);
    anyhow::ensure!(section.virtual_size != 0 && section.virtual_size <= section.file_size,
        ".nvsr is not completely backed by the file");
    let end = section.rva.checked_add(section.file_size).filter(|&end| end <= size_of_image)
        .context(".nvsr reaches beyond the image")?;
    for other in sections.iter().filter(|other| !std::ptr::eq(*other, section)) {
        let other_end = other.rva.checked_add(other.virtual_size.max(other.file_size))
            .with_context(|| format!("section {} overflows the image", other.name))?;
        anyhow::ensure!(other_end <= section.rva || other.rva >= end, ".nvsr overlaps {}", other.name);
    }
    Ok(Some(section))
}

fn baked_subrender_rvas<'a>(
    sections: &[larp_pe::SectionInfo],
    size_of_image: u32,
    table: Option<&larp_game::subrender::Subrender>,
    mapped: impl FnOnce(&larp_pe::SectionInfo) -> &'a [u8],
) -> Result<Option<Vec<u32>>> {
    let Some(section) = baked_subrender_section(sections, size_of_image)? else { return Ok(None) };
    let table = table.context(".nvsr on a build without a recording-thread table")?;
    crate::subrender::baked_homes(table, section.rva, section.virtual_size, mapped(section))
        .map(Some)
        .map_err(anyhow::Error::msg)
}

fn baked_subrender_homes(image: &larp_loader::LoadedImage, blake3_hex: &str) -> Result<Option<Vec<usize>>> {
    let info = image.info();
    let table = larp_game::hooks::hooks(blake3_hex).and_then(|hooks| hooks.subrender);
    let rvas = baked_subrender_rvas(&info.sections, info.size_of_image, table, |section| unsafe {
        std::slice::from_raw_parts((image.base() + section.rva as usize) as *const u8, section.virtual_size as usize)
    })?;
    let Some(rvas) = rvas else { return Ok(None) };
    let homes = rvas
        .into_iter()
        .map(|rva| image.base().checked_add(rva as usize).context("a baked array home overflows the address space"))
        .collect::<Result<Vec<_>>>()?;
    tracing::info!("larp: validated {} baked recording-thread arrays in .nvsr", homes.len());
    Ok(Some(homes))
}

fn validate_direct_header(image: &larp_loader::LoadedImage) -> Result<()> {
    let section = |name| image.info().sections.iter().find(|s| s.name == name);
    let nvi = section(".nvi").context("direct startup is missing .nvi")?;
    let nvpd = section(".nvpd").context("direct startup is missing .nvpd")?;
    anyhow::ensure!(nvpd.characteristics == 0x4000_0040, ".nvpd must be read-only");
    let entry = image.info().entry_rva;
    let mut expected = *b"NVIENT01\xc8\x1e\x6a\x05\0\0\0\0";
    expected[12..].copy_from_slice(&entry.to_le_bytes());
    anyhow::ensure!(nvi.rva.checked_add(16).and_then(|rva| read_baked_code(image, ".nvi", rva)) == Some(expected)
        && read_baked_code::<28>(image, ".nvi", entry).is_some(), "invalid direct startup entry header");
    Ok(())
}

fn direct_rehosted_slots(
    info: &larp_pe::ImageInfo,
    label: &str,
    retail_dll: &str,
    iat_start: u32,
    imports: &[&str],
) -> Result<usize> {
    use larp_hle::hal_bridge::is_hal_dll;
    use larp_pe::ImportSymbol;

    let rehosted = |module: &larp_pe::ImportModule| {
        is_hal_dll(&module.dll) && module.entries.iter().any(|entry| {
            let iat = entry.iat_slot_rva;
            (iat_start..iat_start + (imports.len() as u32 * 8)).contains(&iat)
                || matches!(&entry.symbol, ImportSymbol::Name { name, .. } if imports.contains(&name.as_str()))
        })
    };
    anyhow::ensure!(!info.delay_imports.iter().any(rehosted), "{label} HAL imports must be static");
    let mut modules = info.imports.iter().filter(|module| rehosted(module));
    let Some(module) = modules.next() else { return Ok(0) };
    anyhow::ensure!(modules.next().is_none() && module.entries.len() == imports.len(),
        "expected one descriptor covering the {} {label} HAL imports", imports.len());
    anyhow::ensure!(!info.imports.iter().chain(&info.delay_imports).any(|module| {
        module.dll.eq_ignore_ascii_case(retail_dll)
    }), "rehosted {label} image still imports {retail_dll}");
    for (index, (entry, expected)) in module.entries.iter().zip(imports).enumerate() {
        anyhow::ensure!(entry.iat_slot_rva == iat_start + index as u32 * 8
            && matches!(&entry.symbol, ImportSymbol::Name { name, .. } if name == expected),
            "incorrect {label} HAL import {expected} at slot {index}");
    }
    Ok(imports.len())
}

fn direct_http_slots(info: &larp_pe::ImageInfo) -> Result<usize> {
    use larp_hle::modules::hc::{IAT_START, IMPORTS};
    direct_rehosted_slots(info, "HC", "libHttpClient.GDK.dll", IAT_START, &IMPORTS)
}

fn direct_bink_slots(info: &larp_pe::ImageInfo) -> Result<usize> {
    use larp_hle::modules::bink_native::{IAT_START, IMPORTS};
    direct_rehosted_slots(info, "Bink", "Bink2Scarlett.dll", IAT_START, &IMPORTS)
}

fn register_direct_slots(
    image: &larp_loader::LoadedImage,
    session: &larp_hle::hal_bridge::HalSession,
    extras: usize,
    http_slots: usize,
    bink_slots: usize,
) -> Result<()> {
    use larp_hle::hal_bridge::{NVI_HAL_REQUIRED_TITLE_SLOTS, is_hal_dll};
    let mut count = 0;
    for module in image.info().imports.iter().filter(|module| is_hal_dll(&module.dll)) {
        for entry in &module.entries {
            let expected = session.resolve_symbol(&entry.symbol)
                .with_context(|| format!("missing HAL export {}", entry.symbol))?;
            // SAFETY: the OS mapped and populated the verified IAT.
            let found = unsafe { image.read_pointer(entry.iat_slot_rva) }
                .map_err(|error| anyhow::anyhow!("cannot read HAL IAT slot: {error:?}"))?;
            anyhow::ensure!(found == expected, "incorrect HAL IAT target for {}", entry.symbol);
            count += 1;
        }
    }
    anyhow::ensure!(count == 207 + extras + http_slots + bink_slots && session.required_slots() == NVI_HAL_REQUIRED_TITLE_SLOTS,
        "direct startup requires 207 base IAT entries, {extras} extra entries, {http_slots} HC entries, {bink_slots} Bink entries and all 49 platform slots");
    if http_slots != 0 {
        anyhow::ensure!(session.register_http().map_err(anyhow::Error::msg)?,
            "{} lacks nvi_hal_register_hc_v1", session.loaded_from().display());
    }
    if bink_slots != 0 {
        anyhow::ensure!(session.register_bink().map_err(anyhow::Error::msg)?,
            "{} lacks nvi_hal_register_bink_v1", session.loaded_from().display());
    }
    Ok(())
}

#[cfg(test)]
mod baked_subrender_tests {
    use super::{BAKED_SUBRENDER_FLAGS, baked_subrender_rvas, baked_subrender_section};
    use crate::subrender::nvsr_fixture::{HOMES, RVA, SIZE, marker, retail};
    use larp_pe::SectionInfo;

    const IMAGE: u32 = 0x0B4C_7000;

    fn section(name: &str, rva: u32, virtual_size: u32, file_size: u32, characteristics: u32) -> SectionInfo {
        SectionInfo { name: name.into(), rva, virtual_size, file_offset: 0, file_size, characteristics }
    }

    fn direct_sections() -> Vec<SectionInfo> {
        vec![
            section(".text", 0x1000, 0x5F3_F966, 0x5F3_FA00, 0x6000_0020),
            section(".rdata", 0x5F4_1000, 0x8A_0C0C, 0x8A_0E00, 0x4000_0040),
            section(".data", 0x67E_2000, 0x43E_C398, 0x62_2E00, 0xC000_0040),
            section(".pdata", 0xABC_F000, 0x36_CBAC, 0x36_CC00, 0x4000_0040),
            section(".retplne", 0xAF3_C000, 0xE4, 0x200, 0),
            section(".tls", 0xAF3_D000, 0x1481, 0x1600, 0xC000_0040),
            section(".voltbl", 0xAF3_F000, 0x724, 0x800, 0),
            section(".xbld", 0xAF4_0000, 0x6B9, 0x800, 0xC000_0040),
            section(".reloc", 0xAF4_1000, 0x12_A350, 0x12_A400, 0x4200_0040),
            section(".xbld", 0xB06_C000, 0xDC, 0x200, 0xC200_0040),
            section(".nvid", 0xB06_D000, 0x2810, 0x2A00, 0xC000_0040),
            section(".nvi", 0xB07_0000, 0x1_057B, 0x1_0600, 0x6000_0020),
            section(".nvpd", 0xB08_1000, 0x36_CBD8, 0x36_CC00, 0x4000_0040),
            section(".nvsr", RVA, SIZE, 0xD_8C00, BAKED_SUBRENDER_FLAGS),
        ]
    }

    fn rvas(sections: &[SectionInfo], image: u32, marker: &[u8]) -> anyhow::Result<Option<Vec<u32>>> {
        baked_subrender_rvas(sections, image, Some(retail()), |_| marker)
    }

    fn with_nvsr(change: impl FnOnce(&mut SectionInfo)) -> Vec<SectionInfo> {
        let mut sections = direct_sections();
        change(sections.last_mut().expect(".nvsr"));
        sections
    }

    #[test]
    fn the_patcher_section_and_marker_give_the_52_baked_homes() {
        let sections = direct_sections();
        let found = baked_subrender_section(&sections, IMAGE).expect("a valid section").expect(".nvsr");
        assert_eq!((found.rva, found.virtual_size), (RVA, SIZE));
        assert_eq!(rvas(&sections, IMAGE, &marker()).expect("a valid marker"), Some(HOMES.to_vec()));
    }

    #[test]
    fn an_image_without_nvsr_keeps_the_runtime_relocation_and_reads_nothing() {
        let mut sections = direct_sections();
        sections.pop();
        let none = baked_subrender_rvas(&sections, IMAGE, Some(retail()), |_| panic!("no section to read"));
        assert_eq!(none.expect("absence is no error"), None);
        let unknown = baked_subrender_rvas(&sections, IMAGE, None, |_| panic!("no section to read"));
        assert_eq!(unknown.expect("absence is no error"), None);
    }

    #[test]
    fn a_duplicate_executable_or_read_only_nvsr_fails_closed() {
        let mut twice = direct_sections();
        twice.push(section(".nvsr", 0xB4C_7000, 0x400, 0x400, BAKED_SUBRENDER_FLAGS));
        assert!(rvas(&twice, IMAGE + 0x1000, &marker()).is_err());
        for flags in [0x6000_0020, 0x4000_0040, 0xE000_0040, 0xC000_0080, 0xC200_0040, 0] {
            let sections = with_nvsr(|nvsr| nvsr.characteristics = flags);
            assert!(rvas(&sections, IMAGE, &marker()).is_err(), "{flags:#x}");
        }
    }

    #[test]
    fn a_misplaced_unbacked_or_overlapping_nvsr_fails_closed() {
        let misaligned = with_nvsr(|nvsr| nvsr.rva += 32);
        assert!(rvas(&misaligned, IMAGE, &marker()).is_err());
        assert!(rvas(&direct_sections(), RVA + 0xD_8BFF, &marker()).is_err());
        assert!(rvas(&direct_sections(), RVA + SIZE, &marker()).is_err());
        assert!(rvas(&with_nvsr(|nvsr| nvsr.file_size = SIZE - 1), IMAGE, &marker()).is_err());
        assert!(rvas(&with_nvsr(|nvsr| nvsr.file_size = 0), IMAGE, &marker()).is_err());
        assert!(rvas(&with_nvsr(|nvsr| nvsr.virtual_size = 0), IMAGE, &marker()).is_err());
        assert!(rvas(&with_nvsr(|nvsr| nvsr.rva = u32::MAX - 63), u32::MAX, &marker()).is_err());
        let mut inside = direct_sections();
        inside.push(section(".late", RVA + 0x1000, 0x40, 0x200, 0xC000_0040));
        assert!(rvas(&inside, IMAGE, &marker()).is_err());
        let mut covering = direct_sections();
        covering[12].virtual_size = 0x36_E000;
        assert!(rvas(&covering, IMAGE, &marker()).is_err());
    }

    #[test]
    fn a_bad_marker_cursor_or_unknown_build_fails_closed() {
        let sections = direct_sections();
        let mut magic = marker();
        magic[6] = b'2';
        assert!(rvas(&sections, IMAGE, &magic).is_err());
        assert!(rvas(&sections, IMAGE, &marker()[..0x34F]).is_err());
        let longer = with_nvsr(|nvsr| nvsr.virtual_size += 64);
        assert!(rvas(&longer, IMAGE, &marker()).is_err());
        let shorter = with_nvsr(|nvsr| nvsr.virtual_size -= 64);
        assert!(rvas(&shorter, IMAGE, &marker()).is_err());
        let unknown = baked_subrender_rvas(&sections, IMAGE, None, |_| panic!("an unknown build reads nothing"));
        assert!(unknown.is_err());
    }
}

#[cfg(test)]
mod native_vi_boot_tests {
    use super::identify_build;
    use std::ffi::OsStr;

    #[test]
    fn baketls_identifies_by_hash_and_rebuilt_nvi_requires_opt_in() {
        let b = identify_build(larp_game::NATIVE_VI_BAKETLS_BLAKE3, true, true, None)
            .expect("Native-VI-baketls.exe must match KNOWN_BUILDS without env var");
        assert!(larp_game::is_retail_equivalent(b));
        assert_eq!(b.canonical_blake3, larp_game::RETAIL_BLAKE3);

        let rebuilt = "1111111111111111111111111111111111111111111111111111111111111111";
        assert!(identify_build(rebuilt, true, true, None).is_none());
        assert!(identify_build(rebuilt, false, true, Some(OsStr::new("1"))).is_none());
        assert!(identify_build(rebuilt, true, false, Some(OsStr::new("1"))).is_none());
        let opt = identify_build(rebuilt, true, true, Some(OsStr::new("1")))
            .expect("LARP_NATIVE_VI_BOOT=1 recognizes rebuilt .nvi + native_vi_hal image");
        assert_eq!(opt.canonical_blake3, larp_game::RETAIL_BLAKE3);
    }
}

/// The prompt style `LARP_PROMPTS=auto` picks, once at start: key caps when
/// mouse & keyboard is asked for (`LARP_CONTROLS=mnk`) or no controller is
/// connected, PlayStation symbols for a DualSense/DS4, else the stock Xbox
/// prompts (`None`).
fn auto_prompt_style() -> Option<larp_game::prompts::Style> {
    use larp_hle::modules::gameinput::{self, mouse::ControlsMode};
    let mode = gameinput::mouse::controls_mode();
    let style = pick_prompt_style(
        mode,
        gameinput::playstation_pad_present,
        gameinput::xinput_pad_present,
    );
    tracing::info!(
        controls = match mode {
            ControlsMode::Mnk => "mnk",
            ControlsMode::Pad => "pad",
            ControlsMode::Auto => "auto",
        },
        style = match style {
            Some(larp_game::prompts::Style::KeyCaps) => "key caps",
            Some(larp_game::prompts::Style::PlayStation) => "PlayStation",
            Some(larp_game::prompts::Style::Steam) => "Steam",
            None => "Xbox",
        },
        "prompts: LARP_PROMPTS=auto picked the button style"
    );
    style
}

/// [`auto_prompt_style`]'s choice; the pad checks are asked only when needed
/// (an empty XInput slot is slow to answer).
fn pick_prompt_style(
    mode: larp_hle::modules::gameinput::mouse::ControlsMode,
    playstation_pad: impl FnOnce() -> bool,
    xinput_pad: impl FnOnce() -> bool,
) -> Option<larp_game::prompts::Style> {
    use larp_game::prompts::Style;
    use larp_hle::modules::gameinput::mouse::ControlsMode;
    if mode == ControlsMode::Mnk {
        Some(Style::KeyCaps)
    } else if playstation_pad() {
        Some(Style::PlayStation)
    } else if mode == ControlsMode::Pad || xinput_pad() {
        None
    } else {
        Some(Style::KeyCaps)
    }
}

#[cfg(test)]
mod prompt_style_tests {
    use super::pick_prompt_style;
    use larp_game::prompts::Style;
    use larp_hle::modules::gameinput::mouse::ControlsMode;

    #[test]
    fn mouse_and_keyboard_asked_for_shows_key_caps_even_with_pads() {
        assert_eq!(pick_prompt_style(ControlsMode::Mnk, || true, || true), Some(Style::KeyCaps));
    }

    #[test]
    fn playstation_pad_shows_playstation_symbols() {
        assert_eq!(pick_prompt_style(ControlsMode::Auto, || true, || false), Some(Style::PlayStation));
        assert_eq!(pick_prompt_style(ControlsMode::Pad, || true, || false), Some(Style::PlayStation));
    }

    #[test]
    fn xbox_pad_or_pad_mode_keeps_xbox_prompts() {
        assert_eq!(pick_prompt_style(ControlsMode::Auto, || false, || true), None);
        assert_eq!(pick_prompt_style(ControlsMode::Pad, || false, || false), None);
    }

    #[test]
    fn no_controller_shows_key_caps() {
        assert_eq!(pick_prompt_style(ControlsMode::Auto, || false, || false), Some(Style::KeyCaps));
    }

    #[test]
    fn mnk_never_asks_about_pads() {
        let style = pick_prompt_style(
            ControlsMode::Mnk,
            || panic!("PlayStation check asked"),
            || panic!("XInput check asked"),
        );
        assert_eq!(style, Some(Style::KeyCaps));
    }
}

include!("../startup_settings.rs");

#[cfg(test)]
mod output_tests {
    use super::{is_native_ultrawide, resolve_match_monitor};

    #[test]
    fn match_monitor_keeps_series_s_capped_at_1440p_on_4k_and_1440p_monitors() {
        assert_eq!(resolve_match_monitor(3840, 2160, true), (2560, 1440));
        assert_eq!(resolve_match_monitor(2560, 1440, true), (2560, 1440));
        assert_eq!(resolve_match_monitor(3440, 1440, true), (2560, 1440));
        assert_eq!(resolve_match_monitor(2560, 1600, true), (2560, 1440));
        assert_eq!(resolve_match_monitor(1920, 1080, true), (1920, 1080));
        assert_eq!(resolve_match_monitor(1280, 800, true), (1280, 720));
        assert_eq!(resolve_match_monitor(3840, 2160, false), (3840, 2160));
        assert_eq!(resolve_match_monitor(2560, 1440, false), (2560, 1440));
        assert_eq!(resolve_match_monitor(3440, 1440, false), (3440, 1440));
        assert_eq!(resolve_match_monitor(2560, 1600, false), (2560, 1600));
        assert_eq!(resolve_match_monitor(1920, 1200, false), (1920, 1200));
        assert_eq!(resolve_match_monitor(2880, 1800, false), (2560, 1440));
    }

    #[test]
    fn native_ultrawide_output_routing() {
        for size in [(1920, 1200), (2560, 1080), (2560, 1600), (3440, 1440), (3840, 1600), (5120, 1440), (5120, 2160)] {
            assert!(is_native_ultrawide(size), "{size:?}");
        }
        for size in [(3840, 2160), (2560, 1440), (1920, 1080)] {
            assert!(!is_native_ultrawide(size), "{size:?}");
        }
    }
}

/// `LARP_TITLE_WATCHDOG=0`: the title's watchdog is told to quit. It ends
/// the process when its heartbeat has not changed for 30 one-second ticks,
/// by writing to address 0 (`+0x23cf683`, which reads as a crash); larp
/// feeds the heartbeat while a draw waits for its pipeline, but a stall
/// elsewhere (stream-in, a long driver call) still trips it. In
/// previous runs on an RTX 5060 Laptop that ended at
/// `+0x23cf683` had stood 30 s with its frames stopped first. The flag is
/// set again every half second, as the title may clear it while it starts.
/// Off by default: with it a real hang stays a hang instead of ending.
struct QuietTitleWatchdog {
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl Drop for QuietTitleWatchdog {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Release);
        if let Some(worker) = self.worker.take() {
            worker.thread().unpark();
            let _ = worker.join();
        }
    }
}

fn quiet_title_watchdog(base: usize, hash: &blake3::Hash) -> Option<QuietTitleWatchdog> {
    if !std::env::var("LARP_TITLE_WATCHDOG").is_ok_and(|v| v.trim() == "0") {
        return None;
    }
    let Some(flag) = larp_loader::watchdog_quit_flag(base, hash) else {
        eprintln!("LARP_TITLE_WATCHDOG=0: the title's watchdog is not where it is in 1.0.2.1; left alone");
        return None;
    };
    eprintln!("LARP_TITLE_WATCHDOG=0: the title's 30 s watchdog is told to quit");
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let worker_stop = std::sync::Arc::clone(&stop);
    let worker = std::thread::Builder::new().name("larp-watchdog-off".to_owned()).spawn(move || {
        // SAFETY: `QuietTitleWatchdog::drop` joins this thread before the mapped image is dropped.
        let byte = unsafe { &*(flag as *const std::sync::atomic::AtomicU8) };
        while !worker_stop.load(std::sync::atomic::Ordering::Acquire) {
            byte.fetch_or(1, std::sync::atomic::Ordering::SeqCst);
            std::thread::park_timeout(std::time::Duration::from_millis(500));
        }
    });
    match worker {
        Ok(worker) => Some(QuietTitleWatchdog { stop, worker: Some(worker) }),
        Err(error) => {
            eprintln!("LARP_TITLE_WATCHDOG=0: the title's watchdog could not be told to quit: {error}");
            None
        }
    }
}

#[cfg(test)]
mod v070_ux_tests {
    use super::{SHEET_VARS, is_native_ultrawide};

    #[test]
    fn ultrawide_and_dlss_preset_m_are_supported() {
        assert!(is_native_ultrawide((2560, 1080)));
        assert!(is_native_ultrawide((3440, 1440)));
        assert!(!is_native_ultrawide((2560, 1440)));

        let (_, _, normalize) = SHEET_VARS
            .iter()
            .find(|(key, _, _)| *key == "dlss_preset")
            .expect("dlss_preset in SHEET_VARS");
        assert_eq!(normalize("m"), Some("m"), "dlss_preset must allow preset M");
        assert_eq!(normalize("k"), Some("k"));
    }

    #[test]
    fn native_uma_harvest_wiring_sets_slot_census_title_and_is_noop_when_off() {
        let base = 0x1_4000_0000usize;
        let size = 0x0800_0000usize;
        larp_gpu::slot_census::set_title(base, size);
        assert_eq!(larp_gpu::slot_census::title_offset(base + 0x1234), 0x1234);
        assert_ne!(larp_gpu::slot_census::title_offset(base + size + 0x10) & larp_gpu::slot_census::NOT_TITLE, 0);
        if std::env::var_os("LARP_UMA_HARVEST").is_none() && std::env::var_os("LARP_WRITE_WINDOW_CHECK").is_none() {
            assert!(!larp_gpu::uma_harvest::on());
            larp_gpu::uma_harvest::start();
            larp_gpu::uma_harvest::ranges_published(&[(base, 0x1000)]);
            larp_gpu::uma_harvest::finish();
        }
        larp_gpu::slot_census::set_title(0, 0);
    }
}
