//! `larp`: the command-line front end.
//!
//! Every command reads the user's own files and writes only to stdout or to
//! the user's cache directory (outside the repository).

mod advisor;
mod agility;
mod census;
mod copyback;
#[cfg(windows)]
mod cpu_guard;
mod first_person_fov;
mod hair;
mod heap_events;
mod hooks;
mod host_name;
mod hud_virtual;
mod inspect;
mod jobpool;
mod letterbox;
mod mips;
mod mods;
#[cfg(windows)]
mod nvprofile;
mod pieces;
mod poolfix;
mod poolfull;
#[cfg(windows)]
mod precompile;
mod prompt_switch;
mod rain;
mod run;
mod settings_schema;
mod shader;
mod shader_cert;
mod bench_route;
mod spawn_spot;
mod subrender;
mod thread_policy;
mod title_opt;
mod tupdate_trace;
mod translate;
mod vehfree;
mod vehlock;
mod weather;
mod ziplogs;

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};

/// The process's global allocator: mimalloc v3 (bundled by `mimalloc`, no
/// CRT `malloc` override) so multi-threaded translation and recording avoid
/// Windows system-heap lock contention (PR #2100).
#[cfg(not(feature = "diagnostics"))]
#[global_allocator]
static HEAP: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[cfg(feature = "diagnostics")]
#[global_allocator]
static HEAP: larp_gpu::Counting<mimalloc::MiMalloc> = larp_gpu::Counting(mimalloc::MiMalloc);

/// Note on mimalloc large OS pages: on MSVC, mimalloc initializes inside its
/// PE TLS callback (`.CRT$XLB`) before C/C++ initializers run, so enabling
/// mimalloc OS large pages requires `MIMALLOC_ALLOW_LARGE_OS_PAGES=1` in the
/// launcher environment (with `SeLockMemoryPrivilege` granted). `LARP_LARGE_PAGES`
/// independently controls explicit `VirtualAlloc(MEM_LARGE_PAGES)` buffers in
/// `larp-core::large_pages` and `larp-hle::modules::xmem`.
#[cfg(test)]
mod mimalloc_allocator_tests {
    #[test]
    fn mimalloc_global_allocator_round_trips_and_large_pages_default_off() {
        let mut buf: Vec<u64> = Vec::with_capacity(4096);
        for i in 0..4096u64 {
            buf.push(i.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        }
        assert_eq!(buf[4095], 4095u64.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        if std::env::var_os("LARP_LARGE_PAGES").is_none()
            && std::env::var_os("LARP_OPT_ACTIVE").is_none()
        {
            assert!(!larp_core::large_pages::is_active());
        }
    }
}

const MI_OPTION_PURGE_DELAY: std::ffi::c_int = 15;
const MI_DEFAULT_PURGE_DELAY_MS: std::ffi::c_long = 1000;
const LOW_RAM_PURGE_DELAY_MS: std::ffi::c_long = 10;
const LOW_RAM_MOST_GIB: u64 = 16;

unsafe extern "C" {
    fn mi_option_get(option: std::ffi::c_int) -> std::ffi::c_long;
    fn mi_option_set(option: std::ffi::c_int, value: std::ffi::c_long);
    fn mi_collect(force: bool);
}

fn explicit_purge_delay() -> Option<String> {
    ["MIMALLOC_PURGE_DELAY", "MIMALLOC_RESET_DELAY"]
        .into_iter()
        .filter_map(|name| std::env::var(name).ok())
        .find(|value| !value.trim().is_empty())
}

fn wants_low_ram_purge_delay(explicit: Option<&str>, ram_gib: Option<u64>) -> bool {
    explicit.is_none() && ram_gib.is_some_and(|gib| (1..=LOW_RAM_MOST_GIB).contains(&gib))
}

#[cfg(windows)]
fn total_ram_gib() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut status = MEMORYSTATUSEX { dwLength: size_of::<MEMORYSTATUSEX>() as u32, ..Default::default() };
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some(status.ullTotalPhys >> 30)
}

#[cfg(not(windows))]
fn total_ram_gib() -> Option<u64> {
    None
}

enum PurgeDelay {
    Lowered { ram_gib: u64 },
    Kept,
    Unexpected { found: std::ffi::c_long },
}

fn tune_mimalloc_purge_delay() -> PurgeDelay {
    let ram_gib = total_ram_gib();
    if !wants_low_ram_purge_delay(explicit_purge_delay().as_deref(), ram_gib) {
        return PurgeDelay::Kept;
    }
    let found = unsafe { mi_option_get(MI_OPTION_PURGE_DELAY) };
    if found != MI_DEFAULT_PURGE_DELAY_MS {
        return PurgeDelay::Unexpected { found };
    }
    unsafe { mi_option_set(MI_OPTION_PURGE_DELAY, LOW_RAM_PURGE_DELAY_MS) };
    PurgeDelay::Lowered { ram_gib: ram_gib.unwrap_or_default() }
}

fn report_mimalloc_purge_delay(tuned: &PurgeDelay) {
    match *tuned {
        PurgeDelay::Lowered { ram_gib } => {
            tracing::info!(ram_gib, "mimalloc: purge_delay=10 ms (<=16 GiB host, MIMALLOC_PURGE_DELAY unset)")
        }
        PurgeDelay::Unexpected { found } => tracing::warn!(
            found,
            expected = MI_DEFAULT_PURGE_DELAY_MS,
            "mimalloc: purge_delay option did not read its default; left unchanged"
        ),
        PurgeDelay::Kept => {}
    }
}

type WorkingSetSample = (&'static str, u64);

#[cfg(windows)]
fn private_working_set() -> Option<WorkingSetSample> {
    #[repr(C)]
    #[derive(Default)]
    struct Counters {
        cb: u32,
        _page_faults: u32,
        _sizes: [usize; 6],
        pagefile: usize,
        _peak_pagefile: usize,
        _private_usage: usize,
        private_working_set: usize,
        _shared_commit: u64,
    }
    const SHORT_FORM: u32 = 72;
    unsafe extern "system" {
        fn K32GetProcessMemoryInfo(process: windows_sys::Win32::Foundation::HANDLE, counters: *mut Counters, cb: u32) -> i32;
    }
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = Counters { cb: size_of::<Counters>() as u32, ..Default::default() };
    let filled = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) } != 0;
    if filled && c.private_working_set != 0 {
        return Some(("private_ws", c.private_working_set as u64));
    }
    c = Counters { cb: SHORT_FORM, ..Default::default() };
    let filled = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, SHORT_FORM) } != 0;
    filled.then_some(("pagefile", c.pagefile as u64))
}

#[cfg(not(windows))]
fn private_working_set() -> Option<WorkingSetSample> {
    None
}

fn comparable_samples(
    before: Option<WorkingSetSample>,
    after: Option<WorkingSetSample>,
) -> Option<(&'static str, u64, u64)> {
    let ((counter, before), (after_counter, after)) = (before?, after?);
    (counter == after_counter).then_some((counter, before, after))
}

fn post_warmup_mimalloc_collect() {
    let before = private_working_set();
    unsafe { mi_collect(true) };
    match comparable_samples(before, private_working_set()) {
        Some((counter, before, after)) => tracing::info!(
            counter,
            ws_before_mb = before >> 20,
            ws_after_mb = after >> 20,
            freed_mb = before.saturating_sub(after) >> 20,
            "mimalloc: post-warmup mi_collect(true)"
        ),
        None => tracing::info!("mimalloc: post-warmup mi_collect(true); working-set samples not comparable"),
    }
}

#[cfg(test)]
mod mimalloc_option_tests {
    use super::*;

    #[test]
    fn purge_delay_option_index_reads_its_default_and_round_trips() {
        let original = unsafe { mi_option_get(MI_OPTION_PURGE_DELAY) };
        if explicit_purge_delay().is_none() {
            assert_eq!(original, MI_DEFAULT_PURGE_DELAY_MS);
        }
        unsafe { mi_option_set(MI_OPTION_PURGE_DELAY, 37) };
        assert_eq!(unsafe { mi_option_get(MI_OPTION_PURGE_DELAY) }, 37);
        unsafe { mi_option_set(MI_OPTION_PURGE_DELAY, original) };
        assert_eq!(unsafe { mi_option_get(MI_OPTION_PURGE_DELAY) }, original);
        drop(vec![1u8; 4 << 20]);
        unsafe { mi_collect(true) };
    }

    #[test]
    fn only_hosts_up_to_16_gib_without_an_explicit_delay_lower_it() {
        for (explicit, ram, lowered) in [
            (None, Some(8), true),
            (None, Some(15), true),
            (None, Some(16), true),
            (None, Some(17), false),
            (None, Some(23), false),
            (None, Some(31), false),
            (None, Some(63), false),
            (None, Some(0), false),
            (None, None, false),
            (Some("1000"), Some(15), false),
            (Some("0"), Some(8), false),
        ] {
            assert_eq!(wants_low_ram_purge_delay(explicit, ram), lowered, "{explicit:?} {ram:?}");
        }
    }

    #[test]
    fn the_post_warmup_collect_runs_and_reads_the_working_set() {
        let held: Vec<Vec<u8>> = (0..64).map(|i| vec![i as u8; 64 << 10]).collect();
        drop(held);
        post_warmup_mimalloc_collect();
        if cfg!(windows) {
            assert!(private_working_set().is_some_and(|(_, bytes)| bytes > 0));
        }
    }

    #[test]
    fn working_set_samples_compare_only_when_both_read_one_counter() {
        assert_eq!(
            comparable_samples(Some(("private_ws", 900)), Some(("private_ws", 400))),
            Some(("private_ws", 900, 400))
        );
        assert_eq!(comparable_samples(Some(("private_ws", 900)), Some(("pagefile", 400))), None);
        assert_eq!(comparable_samples(Some(("pagefile", 900)), Some(("private_ws", 400))), None);
        assert_eq!(comparable_samples(None, Some(("private_ws", 400))), None);
        assert_eq!(comparable_samples(Some(("private_ws", 900)), None), None);
    }
}

#[derive(Parser)]
#[command(
    name = "larp",
    version,
    about = "Run an Xbox Series title natively on Windows"
)]
struct Cli {
    /// Display language (e.g. en, de, fr, es, pl, pt-BR, ru, tr, zh-CN, zh-TW, auto).
    #[arg(long, global = true, value_name = "TAG")]
    lang: Option<String>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Summarise one PE image: headers, sections, imports, TLS, build id.
    Inspect {
        file: PathBuf,
        /// List every imported function.
        #[arg(long)]
        imports: bool,
        /// List every exported function.
        #[arg(long)]
        exports: bool,
    },
    /// Aggregate the imports of every PE image under the given paths and
    /// show which ones our runtime covers. Defaults to the game directory
    /// (`LARP_GAME_DIR`).
    Census {
        paths: Vec<PathBuf>,
        /// Do not count host pass-through as covered.
        #[arg(long)]
        strict: bool,
        /// List every missing `dll!function`, most used first.
        #[arg(long)]
        missing: bool,
    },
    /// List the `dll!export` pairs an import library describes.
    LibExports {
        lib: PathBuf,
        /// List every export, not just per-DLL counts.
        #[arg(long)]
        list: bool,
    },
    /// Find shader containers in files or directories (also inside engine
    /// archives, if uncompressed) and report their layout.
    ShaderInfo {
        paths: Vec<PathBuf>,
        /// Print one line per container found.
        #[arg(long)]
        verbose: bool,
        /// Also list the decoded native instructions (implies --verbose).
        #[arg(long)]
        disasm: bool,
    },
    /// Run every shader found (containers, SGD5 files) through the
    /// translator and report what it cannot handle yet.
    Translate {
        paths: Vec<PathBuf>,
        /// Check emitted DXIL with dxil.dll's validator (`LARP_DXIL`,
        /// else the newest Windows SDK's).
        #[arg(long)]
        validate: bool,
        /// Also create a host D3D12 pipeline for each emitted shader.
        #[arg(long)]
        pipelines: bool,
        /// Print one line per program and outcome.
        #[arg(long)]
        list: bool,
        /// Worker threads (default: every logical core).
        #[arg(long)]
        jobs: Option<std::num::NonZeroUsize>,
    },
    /// Read the ray-tracing sites of every program found (the site finder) and write each
    /// entry the checker accepts to a folder: `<hash>.sites`, read back by the translator
    /// where `LARP_SITES_LOCAL` names the folder. From your own copy of the programs; data only.
    Sites {
        paths: Vec<PathBuf>,
        /// The folder the entries are written to (default: `sites` in larp's data folder,
        /// which the translator reads when explicitly enabled).
        #[arg(long)]
        out: Option<PathBuf>,
        /// Also write entries for the programs larp's own table lists.
        #[arg(long)]
        listed: bool,
        /// Only these programs: the starts of their hashes, separated by commas.
        #[arg(long)]
        only: Option<String>,
        /// Every line of the finder's reading (`RT-DERIVE <hash>: ...`), not the verdict alone.
        #[arg(long)]
        verbose: bool,
        /// Print the walks of these programs as the finder sees them (`RT-DUMP`: the native
        /// instructions before, inside and after each walk); whole hashes, separated by commas.
        #[arg(long)]
        dump: Option<String>,
        /// Do not run the finder: translate with the folder's entries and validate the result
        /// (`RT-LOCAL` says what was read, `RT-HOST` what became of each program).
        #[arg(long)]
        check: bool,
        /// With --check: the folder's entries alone, larp's own table set aside (to try an
        /// entry for a program the table lists).
        #[arg(long)]
        alone: bool,
        /// Worker threads (default: every logical core).
        #[arg(long)]
        jobs: Option<usize>,
    },
    /// Prepare, map and bind a title executable; with --execute, run it.
    Run {
        exe: PathBuf,
        /// What unimplemented imports do when called.
        #[arg(long, value_enum, default_value_t = Unimplemented::Trap)]
        unimplemented: Unimplemented,
        /// Disable host pass-through (everything must be implemented by us).
        #[arg(long)]
        strict: bool,
        /// Actually start the title. Without it, stop after binding.
        #[arg(long)]
        execute: bool,
        /// The console model the title sees (device type, memory). Without
        /// it, the one chosen in the settings menu, else Series X.
        #[arg(long, value_enum)]
        console: Option<Console>,
        /// The title's budget for streamed memory (texture levels and
        /// geometry) in MB, in place of the one it sets for the console it
        /// sees: for a card with less memory than that console. Lower
        /// only; the title drops levels to fit.
        #[arg(long, value_name = "MB", value_parser = parse_budget_mb)]
        stream_budget: Option<u64>,
        /// The budget of the card's memory the layer goes by, in MB, in
        /// place of the system's where it is lower: for a card other
        /// programs share, or to run as a smaller card.
        #[arg(long, value_name = "MB", value_parser = parse_budget_mb)]
        card_budget: Option<u64>,
        /// Unified v0.7.0 `lmb.toml` config file path (fallback: `LARP_CONFIG`).
        #[arg(long, value_name = "PATH")]
        config: Option<PathBuf>,
        /// Atomic JSON startup/prewarm progress file path (fallback: `LARP_PROGRESS_FILE`).
        #[arg(long, value_name = "PATH")]
        progress_file: Option<PathBuf>,
        /// Arguments for the title, after `--` (it reads the whole command
        /// line; a title that relaunches itself passes some).
        #[arg(last = true)]
        title_args: Vec<String>,
    },
    /// Show the paths the environment gives (`LARP_GAME_DIR`,
    /// `LARP_CACHE_DIR`, `LARP_DATA_DIR`) and check them.
    Config,
    /// Bundle the latest logs and settings into a `.zip` with the Windows
    /// username stripped out for safe bug reports.
    ZipLogs,
    /// Work with pipeline recipe catalogs.
    Catalog {
        #[command(subcommand)]
        action: CatalogAction,
    },
    /// Inspect or set NVIDIA's shader heap (driver setting `0x001ABC0F`) to
    /// 1024 or 2048 MiB to prevent `0x887A0005` Device Lost crashes.
    #[cfg(windows)]
    NvProfile {
        /// Set the shader heap to 1024 or 2048 MiB (requires Administrator).
        #[arg(long, value_name = "MB")]
        mb: Option<u32>,
        /// Set only the shader heap, leaving the driver's disk cache unchanged.
        #[arg(long, requires = "mb", conflicts_with_all = ["remove", "settings"])]
        heap_only: bool,
        /// Remove the "Larp (shader heap)" profile (requires Administrator).
        #[arg(long)]
        remove: bool,
        /// Remove the profile even while `LARP_CACHE_DIR` names a preset cache.
        #[arg(long, requires = "remove")]
        force: bool,
        /// Extra executable names to include alongside `larp.exe`.
        #[arg(long = "exe", value_name = "EXE")]
        exes: Vec<String>,
        /// Additional driver profile settings offered by the launcher (ID=VALUE).
        #[arg(long = "set", value_name = "ID=VALUE", value_parser = nvprofile::parse_driver_setting, requires = "mb", conflicts_with = "remove")]
        settings: Vec<(u32, u32)>,
        /// Internal marker set when self-elevated via Windows UAC to prevent re-elevation loops.
        #[arg(long, hide = true)]
        elevated: bool,
    },
    #[cfg(windows)]
    #[command(about = "Print the build this CPU should run: znver5, alderlake or x86-64-v3")]
    CpuVariant,
    #[cfg(windows)]
    #[command(about = "Compile the host pipelines a cache's recipe catalog lists, in worker processes, into its packfile")]
    Precompile(precompile::Args),
    #[command(about = "Produce or inspect VICCERT2 incremental shader translation certificates")]
    ShaderCert {
        #[command(subcommand)]
        action: shader_cert::Action,
    },
    #[command(about = "Print every setting the layer reads as canonical JSON")]
    SettingsSchema {
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum CatalogAction {
    /// Merge the drawn and quad key lists and the recipe lists of each input
    /// directory into sorted lists and one sanitized `VICPSOS2` catalog.
    Merge {
        /// Directory to write the merged files into.
        #[arg(long)]
        out: PathBuf,
        /// Directories holding `drawn-pipelines.txt`, `quad-pipelines.txt`
        /// or `created-pipelines.bin`.
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum Unimplemented {
    Trap,
    Zero,
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Console {
    SeriesX,
    SeriesS,
}

const MAX_BUDGET_MB: u64 = 1_048_576;

fn parse_budget_mb(value: &str) -> Result<u64, String> {
    let mb = value
        .parse::<u64>()
        .map_err(|_| format!("budget must be a positive integer in MB (1..={MAX_BUDGET_MB})"))?;
    if (1..=MAX_BUDGET_MB).contains(&mb) {
        Ok(mb)
    } else {
        Err(format!(
            "budget must be a positive integer in MB (1..={MAX_BUDGET_MB})"
        ))
    }
}

#[cfg(any(windows, test))]
fn only_asks_cpu_variant(args: impl IntoIterator<Item = std::ffi::OsString>) -> bool {
    let mut rest = args.into_iter().skip(1);
    rest.next().is_some_and(|arg| arg == "cpu-variant") && rest.next().is_none()
}

fn only_asks_settings_schema(args: impl IntoIterator<Item = std::ffi::OsString>) -> bool {
    let rest: Vec<_> = args.into_iter().skip(1).collect();
    rest == ["settings-schema", "--json"]
}

fn print_settings_schema() -> Result<()> {
    use std::io::Write;
    let mut out = std::io::stdout().lock();
    out.write_all(settings_schema::render().as_bytes())?;
    out.flush()?;
    Ok(())
}

fn main() -> Result<()> {
    if only_asks_settings_schema(std::env::args_os()) {
        return print_settings_schema();
    }
    #[cfg(windows)]
    if only_asks_cpu_variant(std::env::args_os()) {
        println!("{}", cpu_guard::host_variant());
        return Ok(());
    }
    let purge_delay = tune_mimalloc_purge_delay();
    larp_core::ram_hooks::register_post_warmup(post_warmup_mimalloc_collect);
    agility::choose();
    larp_core::logging::init();
    larp_gpu::bug_bundle::set_commit(env!("LARP_SOURCE_COMMIT"));
    tracing::info!(
        allocator = if cfg!(feature = "diagnostics") {
            "Counting<mimalloc-v3>"
        } else {
            "mimalloc-v3"
        },
        "global allocator: active"
    );
    report_mimalloc_purge_delay(&purge_delay);
    let _ = larp_core::large_pages::init();
    larp_tracy::thread_name("larp-main");
    larp_tracy::wait_for_profiler();
    let cli = Cli::parse();
    larp_core::i18n::initialize(cli.lang.as_deref());
    let result = match cli.command {
        Command::Inspect {
            file,
            imports,
            exports,
        } => inspect::run(&file, imports, exports),
        Command::Census {
            paths,
            strict,
            missing,
        } => census::run(paths, strict, missing),
        Command::LibExports { lib, list } => inspect::lib_exports(&lib, list),
        Command::ShaderInfo {
            paths,
            verbose,
            disasm,
        } => shader::run(paths, verbose || disasm, disasm),
        Command::Translate {
            paths,
            validate,
            pipelines,
            list,
            jobs,
        } => {
            // `LARP_VIEW_LIMIT=<null slot>`: translate as on a host whose view heap is capped
            // there, with the end of the title's slots that follows from it.
            if let Some(n) = view_limit_from_env(std::env::var("LARP_VIEW_LIMIT").ok().as_deref()) {
                larp_hle::translate_as_host(n);
            }
            translate::run(paths, validate, pipelines, list, jobs.map(std::num::NonZeroUsize::get))
        }
        Command::Sites { paths, out, listed, only, verbose, dump, check, alone, jobs } => {
            let out = match out.or_else(sites_folder) {
                Some(out) => out,
                None => anyhow::bail!("no data folder is configured: name a folder with --out"),
            };
            // SAFETY: set before any other thread is started.
            unsafe {
                // The finder and validator work on the translated program.
                std::env::set_var("LARP_SHADER_REPLACE", "0");
                if let Some(only) = only.as_deref().or(dump.as_deref()) {
                    std::env::set_var("LARP_TRANSLATE_ONLY", only);
                }
                if check {
                    std::env::remove_var("LARP_SITES_DERIVE");
                    std::env::set_var("LARP_SITES_LOCAL", &out);
                    if alone {
                        std::env::set_var("LARP_SITES_LOCAL_ONLY", "1");
                    }
                } else {
                    std::env::set_var("LARP_SITES_DERIVE", if verbose || dump.is_some() { "1" } else { "brief" });
                    std::env::set_var("LARP_SITES_WRITE", &out);
                    if listed {
                        std::env::set_var("LARP_SITES_WRITE_LISTED", "1");
                    }
                    if let Some(dump) = &dump {
                        std::env::set_var("LARP_SITES_DERIVE_DUMP", dump);
                    }
                }
            }
            if check {
                return translate::run(paths, true, false, false, jobs);
            }
            translate::run(paths, false, false, false, jobs)?;
            let written = std::fs::read_dir(&out).map(|d| d.filter_map(Result::ok).filter(|e| e.path().extension().is_some_and(|x| x == "sites")).count()).unwrap_or(0);
            println!("sites: {written} entries in {} (set LARP_SITES_LOCAL to this folder for the translator to read them)", out.display());
            Ok(())
        }
        Command::Run {
            exe,
            unimplemented,
            strict,
            execute,
            console,
            stream_budget,
            card_budget,
            config,
            progress_file,
            title_args,
        } => {
            let active_cfg = larp_hle::settings::lmb_config::resolve_active_path(config.as_deref());
            larp_gpu::bug_bundle::set_lmb_config_path(active_cfg.clone());
            larp_gpu::bug_bundle::set_runtime_meta_provider(collect_host_runtime_meta);
            larp_hle::settings::lmb_config::set_active_path(active_cfg);
            if let Some(pf) = progress_file.as_deref() {
                if !pf.as_os_str().is_empty() {
                    // SAFETY: startup single-threaded before worker threads spawn.
                    unsafe { std::env::set_var("LARP_PROGRESS_FILE", pf) };
                }
            }
            larp_gpu::progress::init_from_env();
            larp_gpu::progress::emit("starting", 0, 0, "Starting engine...");
            #[cfg(windows)]
            let real_exe = std::env::current_exe().ok();
            // Establish the host name and all configuration seeds before a proxy DLL
            // or the NVIDIA probe can observe them in its initialization routine.
            let host = execute.then(host_name::apply);
            let _settings_claim = larp_hle::settings::boot::ReleaseOnDrop;
            let (stream_budget, card_budget) = run::menu_choices(&exe, stream_budget, card_budget);
            if execute {
                #[cfg(windows)]
                larp_hle::settings::configure_external_ultrawide(real_exe.as_deref());
                mods::load_xinput()?;
            }
            #[cfg(windows)]
            {
                let startup_heap = nvprofile::startup_shader_heap();
                larp_hle::settings::shader_heap_is(startup_heap, nvprofile::running_heap_mb);
                if execute {
                    match nvprofile::guard_startup_shader_heap(
                        real_exe.as_deref(),
                        startup_heap,
                        &title_args,
                    ) {
                        nvprofile::StartupGuardOutcome::Continue => {}
                        nvprofile::StartupGuardOutcome::Exit(code) => {
                            drop(host);
                            larp_hle::settings::boot::release_lock();
                            larp_core::logging::flush(larp_core::logging::FLUSH_LIMIT);
                            std::process::exit(code);
                        }
                        nvprofile::StartupGuardOutcome::Relaunch => {
                            drop(host);
                            larp_hle::settings::boot::release_lock();
                            larp_core::logging::flush(larp_core::logging::FLUSH_LIMIT);
                            let code = nvprofile::relaunch_and_wait(real_exe.as_deref());
                            std::process::exit(code);
                        }
                    }
                }
            }
            let deferred = host.map(|host| {
                // Load early mods before `advisor::check()` (which pulls in `nvapi64.dll` ->
                // `winmm.dll` proxies like OptiScaler; loading mods first avoids re-entrant
                // DllMain AV / stack overflow).
                let deferred = mods::load_early(host);
                advisor::check();
                thread_policy::start();
                deferred
            }).unwrap_or_default();
            run::run(
                &exe,
                unimplemented,
                strict,
                execute,
                console,
                stream_budget,
                card_budget,
                &title_args,
                deferred,
            )
        }
        Command::Config => show_config(),
        Command::ZipLogs => ziplogs::run(),
        Command::Catalog { action: CatalogAction::Merge { out, inputs } } => {
            larp_pipeline::catalog::merge(&inputs, &out).map(|stats| println!("{stats}"))
        }
        #[cfg(windows)]
        Command::NvProfile {
            mb,
            heap_only,
            remove,
            force,
            exes,
            settings,
            elevated,
        } => {
            let running = std::env::current_exe().ok();
            let own = running
                .as_deref()
                .and_then(std::path::Path::file_name)
                .map(|n| n.to_string_lossy().into_owned());
            if remove {
                nvprofile::remove(force)
            } else if let Some(mb) = mb {
                let names = nvprofile::install_exe_names(running.as_deref(), &exes);
                nvprofile::install_cli(
                    running.as_deref(),
                    mb,
                    &names,
                    &settings,
                    heap_only,
                    elevated,
                )
            } else {
                let names = nvprofile::exe_names(own.as_deref(), &exes);
                nvprofile::status(&names)
            }
        }
        #[cfg(windows)]
        Command::CpuVariant => {
            println!("{}", cpu_guard::host_variant());
            Ok(())
        }
        #[cfg(windows)]
        Command::Precompile(args) => precompile::run(&args),
        Command::ShaderCert { action } => shader_cert::run(action),
        Command::SettingsSchema { json } => {
            if json {
                print_settings_schema()
            } else {
                Err(anyhow::anyhow!("settings-schema prints JSON only: pass --json"))
            }
        }
    };
    larp_core::logging::flush(larp_core::logging::FLUSH_LIMIT);
    result
}

#[cfg(test)]
mod tests {
    use super::{only_asks_cpu_variant, only_asks_settings_schema, parse_budget_mb, CatalogAction, Cli, Command};
    use clap::Parser;

    #[test]
    fn only_settings_schema_json_takes_the_quiet_path() {
        let asks = |args: &[&str]| only_asks_settings_schema(args.iter().map(std::ffi::OsString::from));
        assert!(asks(&["larp.exe", "settings-schema", "--json"]));
        assert!(!asks(&["larp.exe", "settings-schema"]));
        assert!(!asks(&["larp.exe", "settings-schema", "--json", "extra"]));
        assert!(!asks(&["larp.exe", "--json", "settings-schema"]));
        assert!(!asks(&["larp.exe"]));
        let parsed = Cli::try_parse_from(["larp", "settings-schema", "--json"]).unwrap();
        assert!(matches!(parsed.command, Command::SettingsSchema { json: true }));
    }

    #[test]
    fn only_a_bare_cpu_variant_takes_the_quiet_path() {
        let asks = |args: &[&str]| only_asks_cpu_variant(args.iter().map(std::ffi::OsString::from));
        assert!(asks(&["larp.exe", "cpu-variant"]));
        assert!(!asks(&["larp.exe"]));
        assert!(!asks(&["larp.exe", "cpu-variant", "extra"]));
        assert!(!asks(&["larp.exe", "--lang", "fr", "cpu-variant"]));
        assert!(!asks(&["larp.exe", "CPU-VARIANT"]));
        assert!(!asks(&["larp.exe", "run"]));
    }

    #[cfg(windows)]
    #[test]
    fn cpu_variant_is_a_subcommand_without_arguments() {
        let parsed = Cli::try_parse_from(["larp", "cpu-variant"]).unwrap();
        assert!(matches!(parsed.command, Command::CpuVariant));
        assert!(Cli::try_parse_from(["larp", "cpu-variant", "extra"]).is_err());
    }

    #[cfg(windows)]
    #[test]
    fn nv_profile_parses_mb_exes_and_hidden_elevated_flag() {
        let parsed = Cli::try_parse_from(["larp-znver5.exe", "nv-profile", "--mb", "2048"]).unwrap();
        assert!(matches!(
            parsed.command,
            Command::NvProfile {
                mb: Some(2048),
                remove: false,
                heap_only: false,
                elevated: false,
                ..
            }
        ));
        let elev = Cli::try_parse_from([
            "larp-znver5.exe", "nv-profile", "--mb", "2048", "--elevated", "--exe", "larp-znver5.exe",
        ]).unwrap();
        assert!(matches!(
            elev.command,
            Command::NvProfile { mb: Some(2048), remove: false, elevated: true, .. }
        ));
    }

    #[cfg(windows)]
    #[test]
    fn nv_profile_heap_only_requires_mb_and_excludes_other_writes() {
        let parsed = Cli::try_parse_from([
            "larp.exe",
            "nv-profile",
            "--mb",
            "2048",
            "--heap-only",
            "--elevated",
        ])
        .unwrap();
        assert!(matches!(
            parsed.command,
            Command::NvProfile {
                mb: Some(2048),
                heap_only: true,
                elevated: true,
                ..
            }
        ));

        for args in [
            &["--heap-only"][..],
            &["--heap-only", "--mb", "2048", "--remove"],
            &["--heap-only", "--mb", "2048", "--set", "0x00AC8497=16384"],
        ] {
            let command = ["larp.exe", "nv-profile"]
                .into_iter()
                .chain(args.iter().copied());
            assert!(Cli::try_parse_from(command).is_err(), "{args:?}");
        }
    }

    #[test]
    fn catalog_merge_takes_an_output_and_at_least_one_input() {
        let parsed = Cli::try_parse_from(["larp", "catalog", "merge", "--out", "o", "a", "b"]);
        let Ok(Cli { command: Command::Catalog { action }, .. }) = parsed else {
            panic!("catalog merge did not parse");
        };
        let CatalogAction::Merge { out, inputs } = action;
        assert_eq!(out, std::path::Path::new("o"));
        assert_eq!(inputs, ["a", "b"].map(std::path::PathBuf::from));
        assert!(Cli::try_parse_from(["larp", "catalog", "merge", "--out", "o"]).is_err());
        assert!(Cli::try_parse_from(["larp", "catalog", "merge", "a"]).is_err());
    }

    #[test]
    fn budget_parser_accepts_positive_values_without_shift_overflow() {
        assert_eq!(parse_budget_mb("1").unwrap(), 1);
        assert_eq!(parse_budget_mb("1048576").unwrap(), 1_048_576);
        assert!(parse_budget_mb("0").is_err());
        assert!(parse_budget_mb("1048577").is_err());
        assert!(parse_budget_mb("18446744073709551615").is_err());
    }

    #[test]
    fn run_budgets_reject_zero_and_values_above_one_tib() {
        for option in ["--stream-budget", "--card-budget"] {
            for value in ["0", "1048577"] {
                let parsed = Cli::try_parse_from(["larp", "run", "game.exe", option, value]);
                assert!(parsed.is_err(), "{option} {value} should be rejected");
            }
        }
        assert!(Cli::try_parse_from([
            "larp",
            "run",
            "game.exe",
            "--stream-budget",
            "1048576",
            "--card-budget",
            "1"
        ])
        .is_ok());
    }
}

/// Where the user's own sites entries are kept: `sites` in the data folder.
fn sites_folder() -> Option<PathBuf> {
    larp_core::Config::load().ok().map(|cfg| cfg.data_dir.join("sites"))
}

fn show_config() -> Result<()> {
    let cfg = larp_core::Config::load()?;
    let game = match &cfg.game_dir {
        Some(p) if p.exists() => format!("{}", p.display()),
        Some(p) => format!("{}  (does not exist)", p.display()),
        None => "(not set)".to_owned(),
    };
    let tag = larp_core::i18n::language();
    let lang_name = larp_core::i18n::language_name(tag).unwrap_or(tag);
    println!("language    : {tag} ({lang_name})");
    println!("game_dir    : {game}");
    println!("cache_dir   : {}", cfg.cache_dir.display());
    println!("data_dir    : {}", cfg.data_dir.display());
    for p in cfg.game_dir.iter().chain([&cfg.cache_dir, &cfg.data_dir]) {
        if let Err(e) = larp_core::ensure_outside_repo(p) {
            println!("POLICY VIOLATION: {e}");
        }
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn translate_requires_a_positive_worker_count() {
    let zero = Cli::try_parse_from(["larp", "translate", "--jobs", "0"]);
    assert_eq!(zero.err().unwrap().kind(), clap::error::ErrorKind::ValueValidation);
    assert!(Cli::try_parse_from(["larp", "translate", "--jobs", "1"]).is_ok());
    assert!(Cli::try_parse_from(["larp", "translate"]).is_ok());
}

/// Paths given on the command line, or the game directory (`LARP_GAME_DIR`).
pub(crate) fn default_paths(paths: Vec<PathBuf>) -> Result<Vec<PathBuf>> {
    use anyhow::Context;

    let paths = if paths.is_empty() {
        vec![larp_core::Config::load()?.game_dir.context("no paths given and LARP_GAME_DIR is not set")?]
    } else {
        paths
    };
    for root in &paths {
        std::fs::metadata(root).with_context(|| format!("opening scan root {}", root.display()))?;
    }
    Ok(paths)
}

#[cfg(test)]
#[test]
fn scans_report_a_missing_root_even_when_another_exists() {
    let file = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    let missing = file.join("missing");
    assert!(default_paths(vec![file.clone()]).is_ok());
    let err = default_paths(vec![file, missing.clone()]).unwrap_err();
    assert!(err.to_string().contains(&*missing.to_string_lossy()));
}

/// Parses the diagnostic null-slot override. Trim shell-added whitespace, as other LARP switches do.
fn view_limit_from_env(value: Option<&str>) -> Option<u32> {
    value.and_then(|value| value.trim().parse().ok())
}

#[cfg(test)]
mod view_limit_tests {
    use super::view_limit_from_env;

    #[test]
    fn view_limit_accepts_shell_whitespace() {
        assert_eq!(view_limit_from_env(Some(" 1024 ")), Some(1024));
        assert_eq!(view_limit_from_env(Some("1024 ")), Some(1024));
        assert_eq!(view_limit_from_env(Some("\t1024\n")), Some(1024));
    }

    #[test]
    fn view_limit_ignores_missing_or_invalid_values() {
        for value in [None, Some(""), Some("   "), Some("abc"), Some("4294967296")] {
            assert_eq!(view_limit_from_env(value), None, "{value:?}");
        }
    }
}

fn collect_host_runtime_meta() -> larp_gpu::bug_bundle::HostRuntimeMeta {
    let (gpu_name, driver_version) = match advisor::detected_gpu() {
        Some((g, d)) => (Some(g), d),
        None => (None, None),
    };
    let driver_outdated = driver_version
        .as_deref()
        .and_then(advisor::parse_nvidia_driver_version)
        .is_some_and(advisor::is_nvidia_driver_outdated);
    #[cfg(windows)]
    let nv_heap_mb = nvprofile::running_heap_mb().flatten();
    #[cfg(not(windows))]
    let nv_heap_mb = None;
    larp_gpu::bug_bundle::HostRuntimeMeta {
        winmm_proxy: mods::winmm_proxy_loaded(),
        mfg_loaded: mods::mfg_loaded(),
        gpu_name,
        driver_version,
        driver_outdated,
        nv_heap_mb,
    }
}
