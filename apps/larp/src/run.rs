use std::path::Path;

use anyhow::{Context, Result};

use crate::{Console, Unimplemented};

mod tree_quality;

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

/// # Safety
/// The known title image must remain mapped at `base` and be idle during install.
pub(crate) unsafe fn install_spin_and_recomp(hash: &str, base: usize, size: usize) {
    // Claim the lock, queue and frameheap before opt-in recomp checks live entries.
    crate::hooks::spin_fixes(hash, base);
    unsafe { larp_recomp::sga_record::apply_asked(base, size, Some(sga_record_bridge())) };
    unsafe { larp_recomp::sga_step3::apply_asked(base, size, Some(sga_step3_bridge())) };
    unsafe { larp_recomp::sga_step4::apply_asked(base, size, Some(sga_step4_bridge())) };
    unsafe { larp_recomp::sga_step4b::apply_asked(base, size, Some(sga_step4b_bridge())) };
    // SAFETY: same mapped image and startup window as the host hooks.
    unsafe { larp_recomp::apply_asked(base, size, 0, 256, mem_callbacks()) };
}

fn mem_callbacks() -> larp_recomp::mem::Callbacks {
    if !larp_gpu::gut_uma::on() {
        return larp_recomp::mem::Callbacks::default();
    }
    larp_recomp::mem::Callbacks {
        on_place: larp_gpu::gut_uma::title_place as *const () as usize,
        on_release: larp_gpu::gut_uma::title_release as *const () as usize,
        ..larp_recomp::mem::Callbacks::default()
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

fn is_native_ultrawide(res: (u32, u32)) -> bool {
    matches!(
        res,
        (1920, 1200) | (2560, 1080) | (2560, 1600) | (3440, 1440) | (3840, 1600) | (5120, 1440) | (5120, 2160)
    )
}

fn should_auto_enable_virtual_hud(res: (u32, u32), series_s: bool, hash: &str) -> bool {
    u64::from(res.0) * 9 < u64::from(res.1) * 16 && !series_s && crate::hud_virtual::supports(hash)
}

pub fn run(
    exe: &Path,
    unimplemented: Unimplemented,
    strict: bool,
    execute: bool,
    console: Option<Console>,
    stream_budget: Option<u64>,
    card_budget: Option<u64>,
    title_args: &[String],
    deferred_mods: crate::mods::DeferredMods,
) -> Result<()> {
    use std::sync::Arc;
    use larp_hle::{HleResolver, HostPolicy};
    use larp_loader::{BindReport, UnimplementedPolicy, WithTitleDlls};

    // A title that relaunched itself: the old process must be gone first.
    larp_hle::modules::lifecycle::wait_for_previous();
    let cfg = larp_core::Config::load()?;
    let original = std::fs::read(exe).with_context(|| format!("reading {}", exe.display()))?;
    let prepared = larp_loader::prepare(&original)?;
    let hash = prepared.original_hash.to_hex();
    let build = larp_game::identify(&hash);
    match build {
        Some(build) => println!("build          {} ({hash})", build.label),
        None => println!("build          unknown ({hash})"),
    }

    let title_dir = exe.parent().unwrap_or(Path::new("."));
    // A missing manifest leaves id 0 and no storage quota.
    let manifest =
        std::fs::read_to_string(title_dir.join("MicrosoftGame.config")).unwrap_or_default();
    let title = larp_hle::runtime::Title::from_manifest(&manifest);
    let settings = cfg.data_dir.join(format!("{:08X}", title.id)).join("settings.ini");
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
    let images = cfg.cache_subdir("images")?;
    larp_hle::modules::d3d12x::use_shader_cache(cfg.cache_subdir("shaders")?, pipelines_dir(&cfg, &settings)?);
    // Our replacement shaders, before the title starts.
    larp_hle::modules::d3d12x::shader_replace::open().map_err(anyhow::Error::msg)?;
    // DirectStorage's decoded results, beside the translations.
    larp_hle::modules::dstorage::use_cache(cfg.cache_subdir("dstorage")?);
    let image = larp_loader::load(&prepared, &images)?;
    // The title's watchdog is fed while a draw or dispatch waits for its
    // pipeline (`larp_gpu::pipeline`, "wait for every pipeline").
    if let Some(heartbeat) = larp_loader::watchdog_heartbeat(image.base(), &prepared.original_hash) {
        larp_hle::modules::d3d12x::feed_watchdog_at(heartbeat);
    }
    let original_hash = prepared.original_hash;
    // The program is mapped from the copy `load` wrote: the file's bytes
    // and their patched copy are not read again, and were held for the
    // whole run (two blocks of 114.7 MB each for the title, in
    // physical memory: one run's memory map).
    drop(prepared);
    larp_hle::runtime::set_main_image(image.base());
    larp_hle::runtime::set_image_path(image.base(), exe);
    larp_hle::modules::kernel::set_title_args(exe, title_args);
    println!(
        "mapped at      {:#x} (preferred {:#x})",
        image.base(),
        image.info().image_base
    );
    larp_hle::spin_floor::configure();
    let resolver = HleResolver::new(if strict {
        HostPolicy::none()
    } else {
        HostPolicy::default()
    });
    let wanted = |dll: &str| title_dll(&resolver.host, dll);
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
    // The command line's console, else the one chosen in the settings menu
    // (kept beside the settings file), else Series X.
    let chosen = larp_hle::settings::chosen_console(&larp_hle::runtime::title().settings_file());
    larp_hle::settings::console_from_command_line(console.is_some());
    let console = console.unwrap_or(if chosen == Some(true) { Console::SeriesS } else { Console::SeriesX });
    larp_hle::console::set(match console {
        Console::SeriesX => larp_hle::console::Console::SeriesX,
        Console::SeriesS => larp_hle::console::Console::SeriesS,
    });
    println!("console        {}", larp_hle::console::current().name());
    larp_hle::cardmem::ask(card_budget.map(|mb| mb << 20));
    let dlls = larp_loader::load_title_dlls(image.info(), title_dir, &images, &wanted)?;
    for (name, dll) in &dlls {
        println!("title dll      {name} at {:#x}", dll.base());
        larp_hle::runtime::set_image_path(dll.base(), &title_dir.join(name));
    }

    let policy = match unimplemented {
        Unimplemented::Trap => UnimplementedPolicy::Trap,
        Unimplemented::Zero => UnimplementedPolicy::ReturnZero,
    };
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
        show(name, dll.bind_imports(&with_dlls, policy)?);
    }
    let exe_name = exe.file_name().unwrap_or_default().to_string_lossy();
    show(&exe_name, image.bind_imports(&with_dlls, policy)?);
    if !execute {
        println!("not executing (pass --execute to start the title)");
        return Ok(());
    }
    #[cfg(windows)]
    let _display_awake = KeepDisplayAwake::begin();
    {
        use crate::prompt_switch::{self, Selection};
        use larp_game::prompts::{Style, hook::Looks};
        let mode = match prompt_switch::selection(std::env::var("LARP_PROMPTS").ok().as_deref()) {
            Selection::Live => 0,
            Selection::Stock => 1,
            Selection::Pinned(Style::PlayStation) => 2,
            Selection::Pinned(Style::KeyCaps) => 3,
            Selection::Pinned(Style::Steam) => 4,
        };
        larp_game::prompts::hook::set_mode(mode);
        let looks = Looks::Live(Box::new(prompt_switch::follow_inputs(auto_prompt_style())));
        if larp_hle::modules::gameinput::mouse::mnk_enabled() {
            larp_game::prompts::use_bound_keys(larp_hle::modules::gameinput::mouse::bound_keys());
        }
        if let Some(b) = build {
            match unsafe { larp_game::prompts::hook::install(&image, b.key_prompts, looks) } {
                Ok(()) => println!("prompts        live button prompts: hook placed"),
                Err(refused) => println!("prompts        live button prompts: {refused}"),
            }
        }
        if larp_hle::modules::gameinput::DUALSENSE_MOD
            .iter()
            .any(|name| deferred_mods.contains_library(name))
        {
            larp_hle::modules::gameinput::defer_dualsense_haptics_to_mod();
        }
        larp_hle::modules::gameinput::install_dualsense_triggers();
    }
    if build.is_some_and(|build| build.blake3 == larp_game::KNOWN_BUILDS[0].blake3) {
        // SAFETY: the recognized title image is mapped and has not started yet.
        let events = unsafe { larp_hle::scriptevents::install(&image) };
        if let Err(why) = install_pause_after_dispatcher(events, || {
            // SAFETY: the recognized title image is mapped and has not started yet.
            unsafe { larp_hle::native_pause::install(&image) }
        }) {
            tracing::warn!(why, "pause menu: installation skipped");
        }
    }
    // Reserve a virtual-only cushion below 4 GiB before the host D3D12 device
    // (e.g. AMD `amdxc64.dll`) is created, so the title's 32-bit descriptor
    // heap reservation always fits.
    larp_hle::modules::xmem::reserve_low4g_cushion();
    larp_gpu::gut_uma::protect_low_4gib(larp_hle::modules::xmem::low4g_window().map(|(at, len)| (at as u64, len as u64)));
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
            larp_gpu::slot_census::finish();
            larp_gpu::uma_harvest::finish();
            larp_gpu::gut_uma::finish();
            larp_hle::modules::dstorage::log_low_io_priority_summary();
            larp_gpu::nvtex_store::shutdown();
            larp_recomp::sga_live::log_exit_summary();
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
        if larp_hle::settings::external_ultrawide() {
            tracing::info!("LARP_EXTERNAL_ULTRAWIDE: external output and HUD selected");
            return None;
        }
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
            if should_auto_enable_virtual_hud(res, series_s, &hash) {
                larp_hle::modules::d3d12x::enable_auto_virtual_hud();
            }
            let legacy = if larp_hle::modules::d3d12x::virtual_hud() {
                anyhow::ensure!(!series_s, "experimental virtual HUD requires Series X");
                let size = larp_hle::modules::d3d12x::selected_virtual_size(res)
                    .context("HUD dimensions exceed supported texture limits")?;
                crate::hud_virtual::install(image.base(), &hash, &original, res)?;
                size
            } else {
                (3840, 2160)
            };
            // SAFETY: the mapped image is live and no title thread has started.
            unsafe { crate::hooks::ultrawide_output(&hash, image.base(), series_s, res, legacy)? };
            let _ = larp_core::NATIVE_OUTPUT.set(res);
            println!("resolution     native SDR display mode {}x{}", res.0, res.1);
        } else {
            crate::hooks::ui_pool_for_resolution(&hash, image.base(), series_s, res);
        }
    } else if series_s {
        larp_hle::modules::d3d12x::set_default_present_cap(1920, 1080);
    }
    drop(original);
    larp_gpu::gut_uma::arm();
    larp_loader::report_crashes();
    larp_loader::log_crashes_to(temp.with_file_name("crashes.log"));
    larp_hle::modules::kernel::report_host_aborts();
    larp_hle::runtime::use_console_timers();
    // Every thread's stack when the title stops for good (the stall observer).
    larp_hle::modules::d3d12x::stacks_at_stall(larp_loader::dump_stacks);
    larp_core::phase::init();
    larp_core::flight::init();
    larp_loader::start_rea_profiler(image.base(), image.info().size_of_image as usize);
    larp_gpu::slot_census::set_title(image.base(), image.info().size_of_image as usize);
    larp_gpu::uma_harvest::start();
    #[cfg(feature = "diagnostics")]
    diagnostics();
    // Before any hook: it aims the title's instructions at moved arrays, and a detour's copy of some would not follow.
    crate::subrender::recording_threads(&hash, image.base());
    bvh_builder(&image, &hash)?;
    crate::hooks::constant_uploads(&hash, image.base());
    crate::hooks::fence_wait(&hash, image.base());
    crate::hooks::audio_mix_unlock(&hash, image.base());
    crate::hooks::capacities(&hash, image.base());
    crate::hooks::range_allocator(&hash, image.base());
    // More parallel-for batch contexts (prevents `int3` at title+0x8F67E7, LARP_JOBPOOL_SCALE=4)
    // and vehicle pool free-list cycle/OOB guards (prevents 30 s watchdog freeze, LARP_VEH_FREELIST_GUARD).
    crate::jobpool::install(&hash, image.base());
    crate::poolfix::install(&hash, image.base());
    crate::poolfull::install(&hash, image.base());
    crate::vehfree::install(&hash, image.base(), image.info().size_of_image as usize);
    crate::pieces::install(&hash, image.base()).map_err(anyhow::Error::msg)?;
    crate::hooks::stream_pager(&hash, image.base(), stream_budget.map(|mb| mb << 20)).map_err(anyhow::Error::msg)?;
    crate::mips::install(&hash, image.base()).map_err(anyhow::Error::msg)?;
    crate::hooks::streamed_final(&hash, image.base());
    // Join wake verifies the stock wake entry before reflex detours it.
    let known = larp_game::hooks::hooks(&hash).is_some();
    let image_size = image.info().size_of_image as usize;
    let trace_jobs = crate::tupdate_trace::install(
        &hash,
        image.base(),
        image_size,
        temp.with_file_name("tupdate-jobs.tsv"),
    );
    if trace_jobs {
        crate::tupdate_trace::install_push_observers(image.base(), image_size);
        larp_hle::on_frame_present(|interval, draws| {
            crate::tupdate_trace::frame(interval, draws);
            larp_hle::settings::inbox::poll_present();
            larp_gpu::qa_remote::set_inbox_seq(larp_hle::settings::inbox::last_inbox_seq());
        });
    } else {
        larp_hle::on_frame_present(|interval, draws| {
            larp_loader::rea_profiler_frame(interval, draws);
            larp_hle::settings::inbox::poll_present();
            larp_gpu::qa_remote::set_inbox_seq(larp_hle::settings::inbox::last_inbox_seq());
        });
    }
    unsafe {
        larp_hle::joinwake::install(
            &hash,
            image.base(),
            image_size,
            trace_jobs.then_some(crate::tupdate_trace::descriptor_wait),
        )
    };
    if trace_jobs
        && larp_hle::joinwake::descriptor_wait_requested()
        && !larp_hle::joinwake::descriptor_wait_installed()
    {
        crate::tupdate_trace::install_descriptor_wait(image.base(), image_size);
    }
    crate::hooks::render_phases(&hash, image.base());
    crate::hooks::render_phases_create(&hash, image.base());
    crate::hooks::reflex(&hash, image.base(), trace_jobs, known);
    crate::hooks::global_tables(&hash, image.base());
    crate::hooks::descriptor_tables(&hash, image.base());
    crate::hooks::wcheap_final(&hash, image.base());
    dlss(&hash, &image)?;
    if larp_hle::modules::d3d12x::virtual_hud()
        && let Some(mode) = larp_game::hooks::hooks(&hash).and_then(|hooks| hooks.upscaler_mode)
        && let Some(&output) = larp_core::NATIVE_OUTPUT.get()
        && crate::hooks::frame_reset_for_hud(image.base(), &mode)
    {
        crate::hud_virtual::configure_live(image.base(), image.base() + mode.reset_request, output);
    }
    crate::hooks::ultra_plus_structures(&hash, image.base());
    larp_hle::settings::set_tree_quality_hook(unsafe { tree_quality::install(&hash, &image)? });
    crate::hooks::view_pool_free(&hash, image.base());
    crate::hooks::stream_band_choice(&hash, image.base());
    crate::hooks::settings(&hash, image.base());
    crate::hooks::lod_scale(&hash, image.base());
    crate::hooks::rt_ultra(&hash, image.base())?;
    crate::hooks::first_person(&hash, image.base());
    crate::hooks::turn_limit(&hash, image.base());
    crate::hooks::dyn_compaction(&hash, image.base());
    crate::hooks::tlas_audit(&hash, image.base());
    crate::letterbox::install(&hash, image.base(), image.info().size_of_image as usize);
    crate::hooks::aim_vignette(&hash, image.base());
    crate::hooks::rain_height_range(&hash, image.base());
    crate::spawn_spot::install(&hash, image.base(), &deferred_mods);
    crate::weather::install(&hash, image.base());
    crate::rain::install(
        &hash,
        image.base(),
        image.info().size_of_image as usize,
        crate::weather::installed(),
    );
    // The mouse on the world map (build 1.0.2.1 only), before the title runs.
    // SAFETY: the mapped title image; no title thread runs yet.
    unsafe { larp_hle::mapmouse::install(image.base()) };
    // The water disturbers' order against their rotation (LARP_WATER_DISTURBER_ORDER,
    // build 1.0.2.1 only), before the title runs.
    // SAFETY: the mapped title image; no title thread runs yet.
    unsafe { larp_hle::water_order::install(&hash, image.base(), image.info().size_of_image as usize) };
    crate::copyback::install(&hash, image.base()).map_err(anyhow::Error::msg)?;
    #[cfg(feature = "diagnostics")]
    crate::hooks::mip_counts(&hash, image.base());
    crate::hooks::mip_lower_caps_observe(&hash, image.base());
    #[cfg(feature = "diagnostics")]
    crate::hooks::speech(&hash, image.base());
    crate::hooks::video_planes(&hash, image.base());
    crate::heap_events::heap_events(&hash, image.base());
    // Direct 1:1 mouse camera (`LARP_MOUSE_CAMERA=direct`), before the title runs.
    // SAFETY: the mapped title image; no title thread runs yet.
    unsafe { larp_hle::mousehook::install(image.base()) };
    // Keyboard driving and the vehicle camera auto-center switch (both opt-in).
    // SAFETY: the mapped title image; no title thread runs yet.
    unsafe { larp_hle::vehicle::install(&hash, image.base()) };
    // Null-vtable child entity guard (0xC0000005 read 0x28; LARP_CHILD_GUARD=0 disables).
    // SAFETY: the mapped title image; no title thread runs yet.
    unsafe { larp_hle::crashguard::install(&hash, image.base()) };
    // 16-bit record-set overflow guard (byte-verified retail build only; LARP_RECSET_GUARD=0 disables).
    {
        let size = image_size;
        // SAFETY: mapped title image of `size` bytes; no title thread runs yet.
        unsafe { larp_hle::recguard::install(image.base(), size, known) };
        crate::hair::install(image.base(), size);
        if known {
            // SAFETY: mapped known image, before any title thread runs.
            unsafe { install_spin_and_recomp(&hash, image.base(), size) };
            // Direct guest engine CPU optimizations (content-keyed L1 PSO cache + teardown hook,
            // 44-site byte-verified CAS->lock add/xadd, 0x4d9f200 div4->shr2, fast tanf,
            // 0x4da9ec0 AVX2 scan; each independently toggleable via LARP_* env vars).
            crate::title_opt::install(&hash, image.base(), image.info());
            // SAFETY: all other host CPU hooks are placed and no guest code runs.
            unsafe { larp_recomp::tupdate::install(image.base(), size) };
        }
    }
    let late = LateDlls {
        host: resolver.host.clone(),
        title_dir: title_dir.to_owned(),
        cache_dir: images,
        policy,
        mapped: std::sync::Mutex::new(dlls.clone()),
        lock: LoaderLock::default(),
    };
    larp_hle::runtime::set_title_dll_loader(Box::new(move |file| {
        late.load(file, show).map_err(|e| format!("{e:#}"))
    }));
    // CPUID-aware console instruction patching (auto-enabled on Intel / non-Zen CPUs lacking
    // hardware clzero/mwaitx; cleanly skipped on AMD Zen CPUs with native hardware support).
    larp_hle::modules::lifecycle::log_at_exit(larp_loader::patches_start(image.base()));
    larp_hle::modules::lifecycle::log_at_exit(larp_recomp::sga_live::log_exit_summary);
    // Title image writes are complete. These mods can now install their hooks.
    deferred_mods.load();
    // Start only after setup succeeds, immediately before title code runs.
    // Dropped & joined before `image` is unloaded (#2248).
    let image = Arc::new(image);
    larp_loader::report_fixup_misses(image.base(), &original_hash);
    larp_loader::know_watchdog_kills(image.base(), &original_hash);
    let _title_watchdog = quiet_title_watchdog(image.base(), &original_hash);
    // SAFETY: imports are bound; from here on we run title code.
    let start = if trace_jobs {
        crate::tupdate_trace::start_main
    } else {
        larp_hle::modules::placement::title_thread
    };
    let main = unsafe { image.clone().spawn_main(dlls, start)? };
    let result = main.join();
    if trace_jobs {
        crate::tupdate_trace::exit();
    }
    let code = result.map_err(|_| anyhow::anyhow!("title main thread panicked"))??;
    drop(_title_watchdog);
    let _ = larp_gpu::shader_cache::flush_timeout(larp_gpu::shader_cache::EXIT_FLUSH_TIMEOUT);
    println!("title exited with {code}");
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

/// Resolves physical monitor dimensions for `match_monitor` startup, keeping
/// `Console::SeriesS` capped at `2560x1440` even on 4K monitors
/// unless the user explicitly overrides `LARP_RESOLUTION` / `display.resolution`.
fn resolve_match_monitor(w: u32, h: u32, series_s: bool) -> (u32, u32) {
    let clamped = larp_gpu::monitor::clamp_match_monitor(w, h, series_s);
    if series_s && (clamped.0 > 2560 || clamped.1 > 1440) {
        (2560, 1440)
    } else {
        clamped
    }
}

fn install_pause_after_dispatcher(
    dispatcher: Result<(), &'static str>,
    install_pause: impl FnOnce() -> Result<(), &'static str>,
) -> Result<(), &'static str> {
    dispatcher.and_then(|()| install_pause())
}

#[cfg(test)]
#[test]
fn pause_hooks_are_not_installed_without_the_dispatcher() {
    assert_eq!(
        install_pause_after_dispatcher(Err("slot write failed"), || panic!("pause hooks ran")),
        Err("slot write failed"),
    );
    assert_eq!(install_pause_after_dispatcher(Ok(()), || Ok(())), Ok(()));
}

#[cfg(test)]
mod pipeline_residency_tests {
    use super::keep_graphics_pipelines;
    use std::ffi::OsStr;

    #[test]
    fn residency_is_opt_in_and_environment_overrides_the_settings_file() {
        assert!(!keep_graphics_pipelines(None, None));
        assert!(!keep_graphics_pipelines(None, Some("default")));
        assert!(!keep_graphics_pipelines(None, Some("off")));
        assert!(keep_graphics_pipelines(None, Some("on")));
        assert!(keep_graphics_pipelines(Some(OsStr::new("1")), Some("off")));
        assert!(!keep_graphics_pipelines(Some(OsStr::new("0")), Some("on")));
        assert!(!keep_graphics_pipelines(Some(OsStr::new("invalid")), Some("on")));
    }
}

/// The title's calls into the console's ray-tracing structure builder
/// (`XboxBvhBuilder.dll`) go to `larp_gpu::bvh`, which answers the prebuild with the host's
/// sizes and the build, rehydrate and copy calls with host structures alone (the prebuild with
/// the DLL's own when the host has no ray tracing), and the title's structure memory is the
/// layer's buffers (`crate::hooks::bvh_memory`). Only if all four imports are there and both
/// memory functions are detoured; else no import is touched (a detour placed runs the function
/// as it was), and nothing builds the title's structures.
fn bvh_builder(image: &larp_loader::LoadedImage, hash: &str) -> Result<()> {
    use larp_hle::bvh;
    const DLL: &str = "xboxbvhbuilder";
    const PREBUILD: &str = "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@";
    let imports = [
        (PREBUILD, bvh::prebuild as *const () as usize),
        ("?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@", bvh::build as *const () as usize),
        ("?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@", bvh::rehydrate as *const () as usize),
        ("?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@", bvh::copy as *const () as usize),
    ];
    // All four first: one missing, or bound to nothing (the prebuild's is called without host
    // ray tracing), leaves every slot as it was.
    let bound = |symbol: &str| image.bound_import(DLL, symbol).is_some_and(|(_, at)| at != 0);
    if let Some((missing, _)) = imports.iter().find(|(symbol, _)| !bound(symbol)) {
        tracing::warn!("hook: none for the ray-tracing structure builder: no bound import {missing}");
        return Ok(());
    }
    if !crate::hooks::bvh_memory(hash, image.base()) {
        tracing::warn!("hook: none for the ray-tracing structure builder: its structure memory's functions are not detoured");
        return Ok(());
    }
    let mut console_prebuild = 0;
    for (symbol, entry) in imports {
        let original = image.hook_import(DLL, symbol, entry)?;
        if symbol == PREBUILD {
            console_prebuild = original.unwrap_or(0);
        }
        tracing::debug!("hook: {symbol} (host ray tracing)");
    }
    bvh::now_hooked(console_prebuild);
    Ok(())
}

/// Unless `LARP_UPSCALER=off` (or `0`): the title's FidelityFX upscaler is answered
/// by DLSS, FSR or DittoSR (`larp_gpu::dlss`, `larp_gpu::fsr`): the four
/// FidelityFX imports go to the layer and the title's upscaler pick is
/// detoured to the FidelityFX path. Everything is checked first (the build's
/// hooks, the imports, NGX, AMD's runtime and DittoSR's on the host device);
/// each one missing is said, and with none the title is left as it is.
fn dlss(hash: &str, image: &larp_loader::LoadedImage) -> Result<()> {
    use larp_hle::dlss;
    const DLL: &str = "amd_fidelityfx_loader_xbox";
    let mode = larp_game::hooks::hooks(hash).and_then(|h| h.upscaler_mode);
    if !dlss::wanted() {
        if let Some(mode) = mode {
            crate::hooks::upscaler_mode_pick_only(image.base(), &mode);
        }
        return Ok(());
    }
    let not_used = |why: &str| {
        println!("dlss           not used: {why}");
        dlss::not_used(why);
        if let Some(mode) = mode {
            crate::hooks::upscaler_mode_pick_only(image.base(), &mode);
        }
    };
    let Some(mode) = mode else {
        println!("dlss           not used: no hooks for this build (the upscaler's pick)");
        dlss::not_used("no hooks for this build (the upscaler's pick)");
        return Ok(());
    };
    let imports = [
        ("ffxCreateContext", dlss::create_context as *const () as usize),
        ("ffxDestroyContext", dlss::destroy_context as *const () as usize),
        ("ffxDispatch", dlss::dispatch as *const () as usize),
        ("ffxQuery", dlss::query as *const () as usize),
    ];
    if let Some((missing, _)) = imports.iter().find(|(symbol, _)| image.bound_import(DLL, symbol).is_none()) {
        not_used(&format!("no import {missing}"));
        return Ok(());
    }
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
        return Ok(());
    }
    // The imports first: only the FidelityFX path calls them, and it is not
    // taken until the pick is detoured. The console's FidelityFX code is
    // never called.
    for (symbol, entry) in imports {
        image.hook_import(DLL, symbol, entry)?;
        tracing::debug!("hook: {symbol} (LARP_UPSCALER)");
    }
    if crate::hooks::upscaler_mode(image.base(), &mode) {
        // Frame generation goes by the upscaler dispatch's inputs.
        crate::hooks::camera_source(hash, image.base());
        // Each generator's answer: NGX's where DLSS's prepare made it
        // ready, AMD's where its runtime loads (`larp_hle::ffx::prepare`).
        for line in larp_hle::dlssfg::prepare() {
            println!("dlss           {line}");
        }
    }
    Ok(())
}

/// The debugging aids (README): scheduled stack dumps.
#[cfg(feature = "diagnostics")]
fn diagnostics() {
    larp_loader::dump_stacks_on_schedule();
    larp_hle::modules::audio::timing_probe();
}

/// DLLs the host or our runtime provide are never taken from the title.
fn title_dll(host: &larp_hle::HostPolicy, dll: &str) -> bool {
    !host.allows(dll) && !larp_hle::registry().iter().any(|m| m.serves(dll))
}

/// Title DLLs the title loads itself (`LoadLibrary`) that nothing imports,
/// e.g. The title's upscaler behind its FidelityFX loader.
struct LateDlls {
    host: larp_hle::HostPolicy,
    title_dir: std::path::PathBuf,
    cache_dir: std::path::PathBuf,
    policy: larp_loader::UnimplementedPolicy,
    /// Every title DLL mapped so far, to bind new ones against.
    mapped: std::sync::Mutex<Vec<(String, larp_loader::LoadedImage)>>,
    lock: LoaderLock,
}

impl LateDlls {
    /// Every `LoadLibrary` of the title comes here first. Returns a title
    /// image called `file`, mapping it and the title DLLs it needs first,
    /// binding them and running their `DllMain` on the calling thread, as
    /// the Windows loader would; `None` if `file` is no title image.
    fn load(
        &self,
        file: &str,
        show: impl Fn(&str, larp_loader::BindReport),
    ) -> Result<Option<usize>> {
        use larp_hle::runtime::{forget_image, image_named, set_image_path};
        // Waits while another thread initialises a DLL; a `DllMain` that
        // loads another DLL re-enters.
        self.lock.hold(|| {
            if let Some(base) = image_named(file) {
                return Ok(Some(base));
            }
            let new = {
                let mut mapped = self.mapped.lock().unwrap_or_else(|e| e.into_inner());
                let wanted = |dll: &str| title_dll(&self.host, dll) && image_named(dll).is_none();
                let new = larp_loader::load_title_dll(
                    file,
                    &self.title_dir,
                    &self.cache_dir,
                    &wanted,
                )?;
                let hle = larp_hle::HleResolver::new(self.host.clone());
                let old = larp_loader::WithTitleDlls {
                    inner: &hle,
                    dlls: &mapped,
                };
                let resolver = larp_loader::WithTitleDlls {
                    inner: &old,
                    dlls: &new,
                };
                // As at startup: Bink imports of DLLs loaded later too.
                let resolver = larp_hle::modules::bink::SkipMovies { inner: &resolver };
                for (name, dll) in &new {
                    println!(
                        "title dll      {name} at {:#x} (loaded by the title)",
                        dll.base()
                    );
                    show(name, dll.bind_imports(&resolver, self.policy)?);
                    set_image_path(dll.base(), &self.title_dir.join(name));
                }
                // Visible before their `DllMain`s run, which may load more.
                mapped.extend(new.iter().cloned());
                new
            };
            let failed = new.iter().enumerate().find_map(|(i, (name, dll))| {
                // SAFETY: bound above, dependencies attached first.
                let attached = unsafe { dll.attach() };
                attached
                    .err()
                    .map(|e| (i, e.context(format!("attaching {name}"))))
            });
            let Some((i, error)) = failed else {
                return Ok(new.last().map(|(_, dll)| dll.base()));
            };
            // As `LoadLibrary` does when a `DllMain` fails: detach what this
            // load attached (the failed one too) and unmap all of it.
            let bases: Vec<_> = new.iter().map(|(_, d)| d.base()).collect();
            self.mapped
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .retain(|(_, d)| !bases.contains(&d.base()));
            for (_, done) in new[..=i].iter().rev() {
                // SAFETY: attached (or failing to) on this thread just now.
                unsafe { done.detach() };
            }
            for (_, dll) in new {
                forget_image(dll.base());
                // SAFETY: detached, and no title code holds it yet.
                unsafe { dll.unload() };
            }
            Err(error)
        })
    }
}

/// The Windows loader lock's shape: one thread at a time, re-entered by
/// the thread that holds it.
#[derive(Default)]
struct LoaderLock {
    owner: std::sync::Mutex<(Option<std::thread::ThreadId>, usize)>,
    free: std::sync::Condvar,
}

impl LoaderLock {
    fn hold<T>(&self, f: impl FnOnce() -> T) -> T {
        let me = std::thread::current().id();
        let lock = || self.owner.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut owner = lock();
            while owner.0.is_some_and(|o| o != me) {
                owner = self.free.wait(owner).unwrap_or_else(|e| e.into_inner());
            }
            *owner = (Some(me), owner.1 + 1);
        }
        let result = f();
        let mut owner = lock();
        owner.1 -= 1;
        if owner.1 == 0 {
            owner.0 = None;
            self.free.notify_one();
        }
        result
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

pub(crate) const MENU_VARS: [(&str, &str, fn(&str) -> Option<&'static str>); 17] = [
    ("controls", "LARP_CONTROLS", |v| match v {
        "mnk" => Some("mnk"),
        "pad" => Some("pad"),
        _ => None,
    }),
    ("prompts", "LARP_PROMPTS", |v| match v {
        "xbox" => Some("xbox"),
        "playstation" => Some("playstation"),
        "keys" => Some("keys"),
        "steam" => Some("steam"),
        _ => None,
    }),
    ("ds_triggers", "LARP_DS_TRIGGERS", |v| match v {
        "0" => Some("0"),
        "1" => Some("1"),
        _ => None,
    }),
    ("mfg_unlocker", "LARP_MFG_UNLOCKER", |v| match v {
        "1" => Some("1"),
        "0" => Some("0"),
        _ => None,
    }),
    ("fg_camera", "LARP_FG_CAMERA", |v| match v {
        "projection" => Some("projection"),
        "synced" => Some("synced"),
        "real" => Some("real"),
        _ => None,
    }),
    ("fg_backend", "LARP_FG_BACKEND", |v| (v == "streamline").then_some("streamline")),
    ("perf_overlay", "LARP_PERF_OVERLAY", |v| match v {
        "mini" => Some("mini"),
        "1" | "medium" => Some("medium"),
        _ => None,
    }),
    ("advisor", "LARP_NO_ADVISOR", |v| (v == "0").then_some("1")),
    ("stretch", "LARP_STRETCH", |v| (v == "1").then_some("1")),
    ("display_mode", "LARP_DISPLAY_MODE", |v| match v {
        "borderless" => Some("borderless"),
        "fullscreen" => Some("fullscreen"),
        "windowed" => Some("windowed"),
        _ => None,
    }),
    ("perf_overlay_style", "LARP_PERF_OVERLAY_STYLE", |v| match v {
        "classic" | "v063" | "v0.6.3" | "legacy" => Some("classic"),
        "modern" => Some("modern"),
        _ => None,
    }),
    ("panel_corner", "LARP_PANEL_CORNER", |v| match v {
        "top-left" | "top_left" => Some("top-left"),
        "top-center" | "top_center" => Some("top-center"),
        "top-right" | "top_right" => Some("top-right"),
        "bottom-left" | "bottom_left" => Some("bottom-left"),
        "bottom-right" | "bottom_right" => Some("bottom-right"),
        _ => None,
    }),
    ("shader_toast", "LARP_SHADER_TOAST", |v| match v {
        "0" | "off" | "false" => Some("0"),
        "1" | "on" | "true" => Some("1"),
        _ => None,
    }),
    ("panel_opacity", "LARP_PANEL_OPACITY", |v| match v {
        "0" => Some("0"),
        "25" => Some("25"),
        "75" => Some("75"),
        "100" => Some("100"),
        _ => None,
    }),
    ("panel_small_detail", "LARP_PANEL_SMALL_DETAIL", |v| (v == "0").then_some("0")),
    ("panel_scale", "LARP_PANEL_SCALE", |v| match v {
        "50" => Some("50"),
        "60" => Some("60"),
        "70" => Some("70"),
        "80" => Some("80"),
        "90" => Some("90"),
        "110" => Some("110"),
        "120" => Some("120"),
        "130" => Some("130"),
        "140" => Some("140"),
        "150" => Some("150"),
        _ => None,
    }),
    ("panel_color", "LARP_PANEL_COLOR", |v| match v {
        "plum" => Some("plum"),
        "graphite" => Some("graphite"),
        "navy" => Some("navy"),
        "petrol" => Some("petrol"),
        "forest" => Some("forest"),
        "wine" => Some("wine"),
        "violet" => Some("violet"),
        "brown" => Some("brown"),
        "midnight" => Some("midnight"),
        _ => None,
    }),
];

fn saved_switch(value: &str) -> Option<&'static str> {
    match value { "0" => Some("0"), "1" => Some("1"), _ => None }
}

const SHEET_VARS: [(&str, &str, fn(&str) -> Option<&'static str>); 9] = [
    ("vsync", "LARP_VSYNC", saved_switch),
    ("vignette", "LARP_VIGNETTE", saved_switch),
    ("ds_haptics", "LARP_DS_HAPTICS", saved_switch),
    ("rt_gi_ultra", "LARP_RT_GI_ULTRA", saved_switch),
    ("hdr", "LARP_HDR", |v| (v == "1").then_some("1")),
    ("rt_ultra", "LARP_RT_ULTRA", |v| match v {
        "crisp" => Some("crisp"),
        "max" => Some("max"),
        "auto" => Some("auto"),
        _ => None,
    }),
    ("dlss_preset", "LARP_DLSS_PRESET", |v| {
        larp_hle::settings::lmb_config::dlss_preset_choice(v).filter(|p| !p.is_empty())
    }),
    ("frame_warp", "LARP_FRAME_WARP", |v| (v == "on").then_some("on")),
    ("dlss_nr", "LARP_DLSS_NR", |v| (v == "1").then_some("1")),
];

/// The start options chosen in the settings menu (its own file beside the
/// title's settings file, `larp_hle::settings`): each variable the
/// environment does not set is set from it, each budget the command line
/// does not give is taken from it. Run before startup probes, mods and the title.
const PIPELINE_VARS: [&str; 15] = [
    "LARP_UPSCALER",
    "LARP_DLSS_RR",
    "LARP_RR_RAW",
    "LARP_RR_RAW_TITLE",
    "LARP_FG_BACKEND",
    "LARP_FRAME_GENERATOR",
    "LARP_XESS_FG",
    "LARP_FRAME_GENERATION",
    "LARP_MFG_UNLOCKER",
    "LARP_REFLEX",
    "LARP_FRAME_WARP",
    "LARP_FRAME_WARP_WITH_FG",
    "LARP_DLSS_NR",
    "LARP_DLSS_NR_BUILD",
    "LARP_HDR",
];

fn claim_and_migrate(lmb_path: &Path) {
    use larp_hle::settings::boot;
    match boot::acquire_lock(lmb_path) {
        Ok(boot::Claim::HeldBy(pid)) => {
            println!(
                "settings       {} is in use by larp process {pid}; this session reads it but will not save changes",
                lmb_path.display()
            );
            return;
        }
        Ok(boot::Claim::Owned) => {}
        Err(e) => tracing::warn!("settings: {} not created ({e})", boot::lock_path(lmb_path).display()),
    }
    match boot::migrate_file(lmb_path) {
        Ok(Some(report)) => println!(
            "settings       {} moved to the shared layout ({} keys moved, {} duplicates dropped); the original is {}",
            lmb_path.display(),
            report.moved_keys.len(),
            report.removed_duplicates.len(),
            boot::backup_path(lmb_path).display()
        ),
        Ok(None) => {}
        Err(e) => tracing::warn!("settings: {} not migrated ({e})", lmb_path.display()),
    }
}

fn enforce_pipeline_flag(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"))
}

fn should_enforce_pipeline(bench: bool, enforce_flag: Option<&str>) -> bool {
    !bench || enforce_pipeline_flag(enforce_flag)
}

fn apply_pipeline(
    doc: &larp_hle::settings::lmb_config::LmbDocument,
    overridden: std::collections::BTreeSet<String>,
    bench: bool,
    enforce_pipeline: bool,
    probe_caps: impl FnOnce(&Path) -> larp_hle::settings::boot::SystemCaps,
) {
    use larp_hle::settings::boot;
    let exe_dir = std::env::current_exe().ok().and_then(|exe| exe.parent().map(Path::to_path_buf)).unwrap_or_default();
    let caps = probe_caps(&exe_dir);
    let canonical = doc.canonical_doc();
    let (_, effective) = boot::resolve(&canonical, caps, overridden.clone());
    let receipt = effective.format_boot_receipt();
    tracing::info!("{receipt}");
    for line in receipt.lines() {
        println!("settings       {line}");
    }
    larp_hle::settings::audit::arm(bench);
    if bench && !enforce_pipeline {
        return;
    }
    let nr_override = boot::nr_override_dir();
    let env = boot::pipeline_env(&effective, &exe_dir, nr_override.as_deref());
    for (var, value) in env
        .into_iter()
        .chain(boot::beer_rr_env(&canonical, &effective))
    {
        if overridden.contains(var) {
            continue;
        }
        unsafe { std::env::set_var(var, &value) };
        larp_hle::settings::set_by_menu(var);
        boot::note_pipeline_var(var);
        println!("settings       pipeline: {var}={value}");
    }
}

pub fn menu_choices(exe: &Path, stream: Option<u64>, card: Option<u64>) -> (Option<u64>, Option<u64>) {
    menu_choices_with_probe(exe, stream, card, larp_hle::settings::boot::probe_caps)
}

fn menu_choices_with_probe(
    exe: &Path,
    stream: Option<u64>,
    card: Option<u64>,
    probe_caps: impl FnOnce(&Path) -> larp_hle::settings::boot::SystemCaps,
) -> (Option<u64>, Option<u64>) {
    let bench = larp_gpu::overlay::ingame::bench_mode(std::env::vars());
    if let Some(lmb_path) = larp_hle::settings::lmb_config::active_path() {
        let inherited: std::collections::BTreeSet<String> = PIPELINE_VARS
            .iter()
            .filter(|var| std::env::var_os(var).is_some())
            .map(|var| (*var).to_owned())
            .collect();
        claim_and_migrate(&lmb_path);
        let doc = match larp_hle::settings::lmb_config::LmbDocument::load_file(&lmb_path) {
            Ok(d) => d,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                larp_hle::settings::lmb_config::LmbDocument::new()
            }
            Err(e) => {
                tracing::warn!("settings: {} not read ({e})", lmb_path.display());
                larp_hle::settings::lmb_config::LmbDocument::new()
            }
        };
        let mut ach_cfg = larp_hle::settings::lmb_config::read_achievements_config(&doc);
        if larp_hle::achievements::apply_env_override(
            &mut ach_cfg,
            std::env::var("LARP_ACHIEVEMENTS").ok().as_deref(),
        ) {
            larp_hle::settings::record_override("LARP_ACHIEVEMENTS");
            println!("settings       override: LARP_ACHIEVEMENTS={}", u8::from(ach_cfg.enabled));
        }
        larp_hle::achievements::set_config(ach_cfg);
        let enforce_pipeline = enforce_pipeline_flag(std::env::var("LARP_ENFORCE_PIPELINE").ok().as_deref());
        let plan = larp_hle::settings::lmb_config::build_startup_plan(&doc, bench && !enforce_pipeline);
        // The launcher can already have exported an explicit override. Preserve
        // its ownership when the environment resolver correctly skips a duplicate.
        for (key, value) in &plan.overrides {
            if value.as_ref().is_some_and(|v| std::env::var(key).as_ref() == Ok(v)) {
                larp_hle::settings::record_override(key);
            }
        }
        let mut applied_lmb_vars: Vec<String> = Vec::new();
        for change in plan.resolve(|var| std::env::var_os(var).is_some()) {
            match change {
                larp_hle::settings::lmb_config::StartupEnv::Unset(k) => {
                    larp_hle::settings::record_override(&k);
                    // SAFETY: single-threaded startup before worker threads spawn.
                    unsafe { std::env::remove_var(&k) };
                    println!("settings       override: unset {k}");
                }
                larp_hle::settings::lmb_config::StartupEnv::Override(k, val) => {
                    larp_hle::settings::record_override(&k);
                    // SAFETY: single-threaded startup before worker threads spawn.
                    unsafe { std::env::set_var(&k, &val) };
                    println!("settings       override: {k}={val}");
                    applied_lmb_vars.push(k);
                }
                larp_hle::settings::lmb_config::StartupEnv::Menu(var, val) => {
                    // SAFETY: single-threaded startup before worker threads spawn.
                    unsafe { std::env::set_var(var, &val) };
                    larp_hle::settings::set_by_menu(var);
                    applied_lmb_vars.push(var.to_owned());
                    println!("settings       lmb.toml: {var}={val}");
                }
            }
        }
        if !applied_lmb_vars.is_empty() {
            larp_gpu::bug_bundle::note_lmb_vars(applied_lmb_vars);
        }
        if plan.heatwave_off && !plan.clears("LARP_SKIP_PIPELINES") {
            let existing = std::env::var("LARP_SKIP_PIPELINES").ok();
            let merged = larp_hle::settings::lmb_config::append_skip_pipelines(
                existing.as_deref(),
                larp_hle::settings::lmb_config::HEATWAVE_SKIP_HASHES,
            );
            // SAFETY: single-threaded startup before worker threads spawn.
            unsafe { std::env::set_var("LARP_SKIP_PIPELINES", &merged) };
            if existing.is_none() {
                larp_hle::settings::set_by_menu("LARP_SKIP_PIPELINES");
            }
            println!("settings       lmb.toml: LARP_SKIP_PIPELINES={merged}");
        }
        let mut overridden = inherited;
        overridden.extend(plan.overrides.iter().map(|(key, _)| key.clone()));
        apply_pipeline(&doc, overridden, bench, enforce_pipeline, probe_caps);
        larp_hle::settings::prime_frame_generation();
        return (stream.or(plan.stream_budget_mb), card.or(plan.card_budget_mb));
    }

    let mut ach_cfg = larp_hle::achievements::AchievementsConfig::default();
    if larp_hle::achievements::apply_env_override(
        &mut ach_cfg,
        std::env::var("LARP_ACHIEVEMENTS").ok().as_deref(),
    ) {
        larp_hle::settings::record_override("LARP_ACHIEVEMENTS");
        larp_hle::achievements::set_config(ach_cfg);
        println!("settings       override: LARP_ACHIEVEMENTS={}", u8::from(ach_cfg.enabled));
    }

    let Ok(cfg) = larp_core::Config::load() else { return (stream, card) };
    let title_dir = exe.parent().unwrap_or(Path::new("."));
    let manifest = std::fs::read_to_string(title_dir.join("MicrosoftGame.config")).unwrap_or_default();
    let title = larp_hle::runtime::Title::from_manifest(&manifest);
    let Ok(storage) = cfg.data_subdir(&format!("{:08X}/storage", title.id)) else { return (stream, card) };
    let settings = storage.with_file_name("settings.ini");
    let value = |key: &str| larp_hle::settings::menu_value(&settings, key);
    for (key, var, to) in MENU_VARS.into_iter().chain(SHEET_VARS) {
        if !menu_sets(key, std::env::var_os(var).is_some(), bench) {
            continue;
        }
        if let Some(to) = value(key).as_deref().and_then(to) {
            // SAFETY: at the start, before any thread of ours reads the environment.
            unsafe { std::env::set_var(var, to) };
            larp_hle::settings::set_by_menu(var);
            println!("settings       menu: {var}={to}");
        }
    }
    if value("fg_backend").as_deref() == Some("mvfg")
        && std::env::var_os("LARP_FG_BACKEND").is_none()
        && std::env::var_os("LARP_FRAME_GENERATOR").is_none()
    {
        // SAFETY: single-threaded startup before worker threads spawn.
        unsafe { std::env::set_var("LARP_FRAME_GENERATOR", "mvfg") };
        larp_hle::settings::set_by_menu("LARP_FRAME_GENERATOR");
        larp_hle::settings::boot::note_pipeline_var("LARP_FRAME_GENERATOR");
    }
    if std::env::var("LARP_FRAME_GENERATOR").as_deref() == Ok("mvfg") {
        if std::env::var_os("LARP_FG_BACKEND").is_none() {
            // SAFETY: single-threaded startup before worker threads spawn.
            unsafe { std::env::set_var("LARP_FG_BACKEND", "mvfg") };
            larp_hle::settings::set_by_menu("LARP_FG_BACKEND");
        }
        if std::env::var_os("LARP_FRAME_GENERATION").is_none()
            && let Some(multiplier) = value("frame_generation")
            && matches!(
                multiplier.as_str(),
                "off" | "2x" | "3x" | "4x" | "5x" | "6x"
            )
        {
            // SAFETY: single-threaded startup before worker threads spawn.
            unsafe { std::env::set_var("LARP_FRAME_GENERATION", &multiplier) };
            larp_hle::settings::set_by_menu("LARP_FRAME_GENERATION");
        }
        larp_hle::settings::prime_frame_generation();
    }
    let budget = |key: &str| value(key).and_then(|v| crate::parse_budget_mb(&v).ok());
    (stream.or_else(|| budget("stream_budget")), card.or_else(|| budget("card_budget")))
}

fn menu_sets(key: &str, in_env: bool, bench: bool) -> bool {
    !in_env && !(bench && matches!(key, "perf_overlay" | "hdr" | "rt_ultra" | "dlss_preset" | "frame_warp" | "dlss_nr" | "vsync" | "vignette" | "ds_haptics" | "rt_gi_ultra"))
}

#[cfg(test)]
mod output_tests {
    use super::{is_native_ultrawide, should_auto_enable_virtual_hud, should_enforce_pipeline};

    #[test]
    fn bench_skips_pipeline_env_unless_larp_enforce_pipeline_is_set() {
        assert!(should_enforce_pipeline(false, None));
        assert!(!should_enforce_pipeline(true, None));
        assert!(!should_enforce_pipeline(true, Some("0")));
        assert!(!should_enforce_pipeline(true, Some("off")));
        assert!(should_enforce_pipeline(true, Some("1")));
        assert!(should_enforce_pipeline(true, Some("true")));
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

    #[test]
    fn taller_16_10_auto_enables_virtual_hud_on_supported_series_x() {
        let retail = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
        for res in [(2560, 1600), (1920, 1200)] {
            assert!(should_auto_enable_virtual_hud(res, false, retail), "{res:?}");
            assert!(!should_auto_enable_virtual_hud(res, true, retail), "{res:?}");
            assert!(!should_auto_enable_virtual_hud(res, false, "other"), "{res:?}");
        }
        assert!(!should_auto_enable_virtual_hud((3440, 1440), false, retail));
        assert!(!should_auto_enable_virtual_hud((2560, 1440), false, retail));
    }
}

#[cfg(test)]
mod menu_choice_tests {
    use super::menu_sets;

    #[test]
    fn launcher_handoff_primes_fg_before_loading_title_settings() {
        use larp_hle::settings::{self, lmb_config};
        const CHILD: &str = "LARP_TEST_LMB_HANDOFF";
        if std::env::var_os(CHILD).is_none() {
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "run::menu_choice_tests::launcher_handoff_primes_fg_before_loading_title_settings"])
                .env(CHILD, "1").env("LARP_REFLEX", "boost").status().unwrap();
            assert!(result.success());
            return;
        }
        let dir = std::env::temp_dir().join(format!("larp-handoff-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let config = dir.join("lmb.toml");
        std::fs::write(&config, "[graphics]\nupscaler = 'fsr'\nframe_generation = '2x'\nframe_generator = 'dlss'\nstreamline = 'auto'\n[ui]\nperf_overlay = 'mini'\n[overrides]\nLARP_REFLEX = 'boost'\n").unwrap();
        let stale = dir.join("settings.ini");
        std::fs::write(&stale, "frame_generation = off\n").unwrap();
        lmb_config::set_active_path(lmb_config::resolve_active_path(Some(&config)));
        super::menu_choices(&dir.join("title.exe"), None, None);
        assert_eq!(larp_gpu::dlssfg::asked_count(), 1);
        assert!(
            std::env::var_os("LARP_FG_BACKEND").is_none(),
            "streamline=auto leaves LARP_FG_BACKEND unset for soft fallback"
        );
        assert_eq!(std::env::var("LARP_PERF_OVERLAY").as_deref(), Ok("mini"));
        settings::load(stale);
        assert_eq!(larp_gpu::dlssfg::asked_count(), 1);
    }

    #[test]
    fn mvfg_boot_keeps_the_native_generator_through_title_settings_load() {
        use larp_gpu::{dlssfg, mfg, slfg};
        use larp_hle::settings::{self, lmb_config};
        use settings::boot::{FgBackend, GpuVendor, NvidiaArch, SystemCaps};

        const CHILD: &str = "LARP_TEST_MVFG_BOOT";
        let Ok(case) = std::env::var(CHILD) else {
            for case in ["canonical", "overrides", "backend_only"] {
                let mut child = std::process::Command::new(std::env::current_exe().unwrap());
                child
                    .args(["--exact", "run::menu_choice_tests::mvfg_boot_keeps_the_native_generator_through_title_settings_load"])
                    .env(CHILD, case);
                for var in super::PIPELINE_VARS {
                    child.env_remove(var);
                }
                assert!(child.status().unwrap().success(), "{case}");
            }
            return;
        };

        let (text, count, backend) = match case.as_str() {
            "canonical" => (
                "[graphics]\nupscaler = \"dlss\"\nfg_backend = \"mvfg\"\nfg_multiplier = \"3x\"\n",
                2,
                "mvfg",
            ),
            "overrides" => (
                "[graphics]\nupscaler = \"dlss\"\n[overrides]\nLARP_FRAME_GENERATOR = \"mvfg\"\nLARP_FRAME_GENERATION = \"2x\"\nLARP_FG_BACKEND = \"off\"\n",
                1,
                "off",
            ),
            "backend_only" => (
                "[graphics]\nupscaler = \"dlss\"\n[overrides]\nLARP_FG_BACKEND = \"mvfg\"\nLARP_FRAME_GENERATION = \"2x\"\n",
                1,
                "mvfg",
            ),
            _ => panic!("unknown case {case}"),
        };
        let dir = std::env::temp_dir().join(format!("larp-mvfg-boot-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let config = dir.join("lmb.toml");
        std::fs::write(&config, text).unwrap();
        let stale = dir.join("settings.ini");
        std::fs::write(&stale, "frame_generation = off\nframe_generator = dlss\n").unwrap();
        lmb_config::set_active_path(lmb_config::resolve_active_path(Some(&config)));

        super::menu_choices_with_probe(&dir.join("title.exe"), None, None, |_| SystemCaps {
            gpu_vendor: GpuVendor::Nvidia,
            nvidia_arch: NvidiaArch::Ada40,
            hags_enabled: true,
            has_mfg_unlocker_dll: true,
            has_streamline_dll: true,
            has_dlssg_dll: true,
            ..SystemCaps::default()
        });

        assert_eq!(settings::boot::boot_effective().unwrap().fg_backend, FgBackend::Mvfg);
        assert_eq!(std::env::var("LARP_FRAME_GENERATOR").as_deref(), Ok("mvfg"));
        assert_eq!(std::env::var("LARP_FG_BACKEND").as_deref(), Ok(backend));
        assert_eq!(dlssfg::chosen(), dlssfg::Generator::Mvfg);
        assert_eq!(dlssfg::asked_count(), count);

        settings::load(stale);
        mfg::set_external_loaded(true);
        assert!(!slfg::backend_streamline());
        assert!(!dlssfg::dlss_generator_selected());
        assert_eq!(dlssfg::chosen(), dlssfg::Generator::Mvfg);
        assert_eq!(dlssfg::asked_count(), count);
        settings::boot::release_lock();
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn the_mfg_unlocker_menu_choice_passes_only_an_explicit_on_or_off() {
        let (_, var, to) = super::MENU_VARS.into_iter().find(|(key, ..)| *key == "mfg_unlocker").unwrap();
        assert_eq!(var, "LARP_MFG_UNLOCKER");
        assert_eq!(to("1"), Some("1"));
        assert_eq!(to("0"), Some("0"));
        for auto in ["auto", "", "on", "off", "2"] {
            assert_eq!(to(auto), None, "{auto}");
        }
    }

    #[test]
    fn saved_native_window_prompt_and_switch_choices_reach_startup_without_toml() {
        for (key, values) in [
            ("display_mode", &["borderless", "fullscreen", "windowed"][..]),
            ("prompts", &["steam", "keys", "xbox", "playstation"]),
            ("vsync", &["0", "1"]), ("ds_haptics", &["0", "1"]),
            ("rt_gi_ultra", &["0", "1"]), ("vignette", &["0", "1"]),
        ] {
            let (_, _, decode) = super::MENU_VARS.into_iter().chain(super::SHEET_VARS)
                .find(|(name, ..)| *name == key).unwrap();
            for &value in values { assert_eq!(decode(value), Some(value), "{key}"); }
        }
    }

    #[test]
    fn the_dlss_preset_menu_choice_passes_only_explicit_presets() {
        let (_, var, to) = super::SHEET_VARS.into_iter().find(|(key, ..)| *key == "dlss_preset").unwrap();
        assert_eq!(var, "LARP_DLSS_PRESET");
        for preset in ["j", "k", "l", "m"] {
            assert_eq!(to(preset), Some(preset));
        }
        assert_eq!(to(" K "), Some("k"));
        assert_eq!(to("13"), Some("m"));
        for unset in ["", "default", "auto", "0", "e"] {
            assert_eq!(to(unset), None, "{unset}");
        }
    }

    #[test]
    fn a_bench_run_keeps_its_own_hud_and_never_takes_the_saved_one() {
        assert!(menu_sets("perf_overlay", false, false));
        assert!(!menu_sets("perf_overlay", false, true), "a saved size never reaches a bench run");
        assert!(!menu_sets("perf_overlay", true, true), "an explicit LARP_PERF_OVERLAY stays as the recipe set it");
        assert!(!menu_sets("perf_overlay", true, false));
        for key in ["hdr", "rt_ultra", "dlss_preset", "frame_warp", "dlss_nr"] {
            assert!(menu_sets(key, false, false));
            assert!(!menu_sets(key, false, true));
            assert!(!menu_sets(key, true, true));
        }
        assert!(menu_sets("fg_backend", false, true));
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
    use super::{SHEET_VARS, is_native_ultrawide, resolve_match_monitor};

    #[test]
    fn match_monitor_keeps_series_s_capped_at_1440p_on_4k_and_1440p_monitors() {
        // Series S stays <= 2560x1440 under match_monitor (explicit LARP_RESOLUTION bypasses this helper).
        assert_eq!(resolve_match_monitor(3840, 2160, true), (2560, 1440));
        assert_eq!(resolve_match_monitor(2560, 1440, true), (2560, 1440));
        assert_eq!(resolve_match_monitor(3440, 1440, true), (2560, 1440));
        assert_eq!(resolve_match_monitor(2560, 1600, true), (2560, 1440));
        assert_eq!(resolve_match_monitor(1920, 1080, true), (1920, 1080));
        assert_eq!(resolve_match_monitor(1280, 800, true), (1280, 720));
        // Series X preserves native 16:9, ultrawide, and 16:10 (2560x1600 / 1920x1200) monitor resolutions.
        assert_eq!(resolve_match_monitor(3840, 2160, false), (3840, 2160));
        assert_eq!(resolve_match_monitor(2560, 1440, false), (2560, 1440));
        assert_eq!(resolve_match_monitor(3440, 1440, false), (3440, 1440));
        assert_eq!(resolve_match_monitor(2560, 1600, false), (2560, 1600));
        assert_eq!(resolve_match_monitor(1920, 1200, false), (1920, 1200));
        assert_eq!(resolve_match_monitor(2880, 1800, false), (2560, 1440));
    }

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
}

#[cfg(test)]
mod patch_ownership {
    use larp_recomp::sync::{
        CRIT_SECTION_LOCK_RVA, MARK_STREAMING_RAW_RVA, MPMC_PRIORITY_POP_RVA, TARGET_RANGES,
    };
    use larp_recomp::tupdate::PATCH_RANGES;

    type Span = (usize, usize);

    fn recomp_spans(ranges: &[(&'static str, usize, usize)]) -> Vec<Span> {
        ranges
            .iter()
            .map(|&(_, start, end)| {
                assert!(end > start);
                (start, end - start)
            })
            .collect()
    }
    const DESCRIPTOR: Span = (0x5df640, 5);
    const JOIN: Span = (0x5098940, 5);
    const END: Span = (0x5098990, 7);
    const FUTEX: [Span; 2] = [(0x4da4240, 16), (0x221c3b9, 9)];
    const PHASE: Span = (0x43c4370, 16);

    #[derive(Clone, Copy, Debug)]
    struct Write {
        owner: &'static str,
        start: usize,
        end: usize,
    }

    impl Write {
        fn new(owner: &'static str, (start, len): Span) -> Self {
            assert_ne!(len, 0);
            Self {
                owner,
                start,
                end: start.checked_add(len).unwrap(),
            }
        }

        fn overlaps(self, other: Self) -> bool {
            self.start < other.end && other.start < self.end
        }
    }

    fn conflicts(writes: &[Write]) -> Vec<(Write, Write)> {
        let mut pairs = vec![];
        for (i, &a) in writes.iter().enumerate() {
            for &b in &writes[..i] {
                if a.overlaps(b) {
                    pairs.push((a, b));
                }
            }
        }
        pairs
    }

    fn host_sites() -> [Span; 3] {
        let hooks = larp_game::hooks::hooks(
            "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93",
        )
        .unwrap();
        let f = hooks.spin_fixes.unwrap();
        [f.critical_lock, f.mpmc_pop, f.frameheap_alloc].map(|s| (s.rva, s.entry.len()))
    }

    #[test]
    fn candidates_intersect_only_at_the_lock() {
        let trace = crate::tupdate_trace::patch_ranges().collect::<Vec<_>>();
        assert_eq!(trace.len(), 27);
        assert_eq!(
            &trace[22..],
            &[
                (0x221c315, 5),
                (0x221c34a, 5),
                (0x4da415c, 5),
                (0x50f6be1, 5),
                (0x5271933, 5)
            ]
        );
        assert_eq!(host_sites(), [(0x4b40, 12), (0x4d9da60, 8), (0x31e30, 16)]);
        assert_eq!(TARGET_RANGES.len(), 16);
        assert_eq!(PATCH_RANGES.len(), 3);
        let sync_spans = recomp_spans(TARGET_RANGES);
        let update_spans = recomp_spans(PATCH_RANGES);
        let mut all = vec![];
        for (owner, sites) in [
            ("trace", trace.as_slice()),
            ("descriptor", &[DESCRIPTOR][..]),
            ("join", &[JOIN, END][..]),
            ("sysdep", &FUTEX[..]),
            ("phase", &[PHASE][..]),
            ("host", &host_sites()[..]),
            ("sync", sync_spans.as_slice()),
            ("update", update_spans.as_slice()),
        ] {
            all.extend(sites.iter().map(|&s| Write::new(owner, s)));
        }
        let mut pairs = conflicts(&all);
        pairs.sort_by_key(|p| p.0.start);
        assert_eq!(pairs.len(), 2, "{pairs:#x?}");
        assert_eq!(
            (pairs[0].0.owner, pairs[0].1.owner, pairs[0].0.start, pairs[0].1.start),
            ("sync", "host", 0x4b40, 0x4b40)
        );
        assert_eq!(
            (pairs[1].0.owner, pairs[1].1.owner, pairs[1].0.start, pairs[1].1.start),
            ("update", "sync", MARK_STREAMING_RAW_RVA, MARK_STREAMING_RAW_RVA)
        );
        assert!(!Write::new("a", (0, 5)).overlaps(Write::new("b", (5, 1))));
        assert!(Write::new("a", (0, 5)).overlaps(Write::new("b", (4, 2))));
    }

    #[test]
    fn resolved_writes_are_disjoint_for_every_owner_choice() {
        // A partial installation or a missing TLS index can only remove
        // writes from these maximal sets. The futex escape still patches
        // both wrappers. Report always needs the join end.
        let host = host_sites();
        let sync_spans = recomp_spans(TARGET_RANGES);
        let update_spans = recomp_spans(PATCH_RANGES);
        for flags in 0u32..(1 << 15) {
            let on = |bit: u32| flags & (1 << bit) != 0;
            let trace = on(0);
            let join_mode = (flags >> 1) & 3;
            let lean = join_mode >= 2 && on(3);
            let descriptor = on(4);
            let desc_active = join_mode != 0 && on(5);
            let mut writes = vec![Write::new("phase", PHASE)];
            if trace {
                writes.extend(crate::tupdate_trace::patch_ranges().map(|s| Write::new("trace", s)));
            }
            if join_mode != 0 {
                writes.push(Write::new("join", JOIN));
                if !lean {
                    writes.push(Write::new("join end", END));
                }
            }
            if descriptor && desc_active {
                writes.push(Write::new("join descriptor", DESCRIPTOR));
            } else if descriptor && trace {
                writes.push(Write::new("trace descriptor", DESCRIPTOR));
            }
            if on(6) {
                writes.extend(FUTEX.map(|s| Write::new("sysdep", s)));
            }
            for (i, site) in host.into_iter().enumerate() {
                if on(7 + i as u32) {
                    writes.push(Write::new("host", site));
                }
            }
            let mut sync_owns_streaming_raw = false;
            if on(10) {
                for &(rva, len) in &sync_spans {
                    if (on(7) && rva == CRIT_SECTION_LOCK_RVA)
                        || (on(8) && rva == MPMC_PRIORITY_POP_RVA)
                    {
                        continue;
                    }
                    if rva == MARK_STREAMING_RAW_RVA {
                        sync_owns_streaming_raw = true;
                    }
                    writes.push(Write::new("sync", (rva, len)));
                }
            }
            if on(11) {
                writes.push(Write::new("update", update_spans[0]));
            }
            if on(13) {
                writes.push(Write::new("update", update_spans[1]));
            }
            if on(14) && !sync_owns_streaming_raw {
                writes.push(Write::new("update", update_spans[2]));
            }
            // The alloc module shares the heap entry only when host placement failed.
            if on(12) && !on(9) {
                writes.push(Write::new(
                    "alloc",
                    (larp_recomp::alloc::ALLOC_LCM_BUMP_RVA, 5),
                ));
            }
            let pairs = conflicts(&writes);
            assert!(pairs.is_empty(), "flags {flags:#x}: {pairs:#x?}");
        }
    }
}
