#[path = "combinatorial_tests.rs"]
mod combinatorial_tests;
#[path = "feedback_tests.rs"]
mod feedback_tests;
#[path = "polish_tests.rs"]
mod polish_tests;
#[path = "safety_tests.rs"]
mod safety_tests;

use super::*;
use larp_launcher::{native_preflight as probe, native_setup as setup};
use native_setup_view::{
    NATIVE_SETUP_BAKE, NATIVE_SETUP_PLAY, NATIVE_SETUP_SHADER_MODE, NATIVE_SETUP_START,
    SetupStageKind, ShaderSetupMode,
};
use sha2::{Digest, Sha256};
use smoke::{click, confirm_click, fixture, frame};
use std::sync::{Mutex, atomic::AtomicBool, mpsc};

fn app(dir: &Path) -> Result<AppState> {
    let mut a = fixture(dir, None, dir.join("art"))?;
    a.save_now("Setup complete", |c| {
        c.meta.setup_done = true;
        Ok(())
    })?;
    a.goto(Page::Home);
    a.until = 0.;
    frame(&mut a)?;
    Ok(a)
}

#[test]
fn first_person_fov_row_is_marked_experimental() {
    assert_eq!(
        ROWS[key("first_person_fov")].title,
        "First-person FOV (Experimental)"
    );
}

fn key(name: &str) -> usize {
    rows::index(name)
}

fn row_id(name: &str) -> u32 {
    ROW + key(name) as u32
}

fn show(a: &mut AppState, name: &str) -> Result<()> {
    a.focus = row_id(name);
    a.reveal = true;
    frame(a)?;
    frame(a)
}

fn parts(a: &AppState, id: u32) -> Vec<Part> {
    a.hits
        .iter()
        .filter(|h| h.node == id)
        .map(|h| h.part)
        .collect()
}

fn saved(a: &AppState) -> Result<LmbConfig> {
    store::load_lmb(&a.root)
}

fn pixel(a: &AppState, x: f32, y: f32) -> [u8; 4] {
    let img = a.software();
    let i = ((y as u32 * img.width + x as u32) * 4) as usize;
    [
        img.rgba[i],
        img.rgba[i + 1],
        img.rgba[i + 2],
        img.rgba[i + 3],
    ]
}

fn tab_active(a: &AppState, i: usize) -> bool {
    a.hits
        .iter()
        .find(|hit| hit.node == NAV + i as u32)
        .is_some_and(|hit| {
            let fill = pixel(a, hit.rect.x + 8., hit.rect.y + hit.rect.h * 0.5);
            fill == design::SELECTED.pack().to_le_bytes()
        })
}

struct Fake {
    code: Arc<Mutex<Option<i32>>>,
    killed: Arc<AtomicBool>,
}

impl GameProcess for Fake {
    fn try_wait(&mut self) -> Result<Option<i32>> {
        Ok(*self.code.lock().unwrap())
    }
    fn kill(&mut self) -> Result<()> {
        self.killed.store(true, Ordering::SeqCst);
        *self.code.lock().unwrap() = Some(1);
        Ok(())
    }
}

fn launch(a: &mut AppState) -> (Arc<Mutex<Option<i32>>>, Arc<AtomicBool>) {
    let code = Arc::new(Mutex::new(None));
    let killed = Arc::new(AtomicBool::new(false));
    a.begin_launch(Box::new(Fake {
        code: code.clone(),
        killed: killed.clone(),
    }));
    (code, killed)
}

fn poll_now(a: &mut AppState) -> Result<Action> {
    if let Some(l) = &mut a.launch {
        l.next_read = Instant::now();
    }
    a.poll()
}

fn finish_task(a: &mut AppState) -> Result<()> {
    let deadline = Instant::now() + Duration::from_secs(30);
    while a.busy() {
        ensure!(Instant::now() < deadline, "Task did not finish");
        poll_now(a)?;
        std::thread::sleep(Duration::from_millis(5));
    }
    Ok(())
}

fn files_under(dir: &Path) -> Result<Vec<(PathBuf, Vec<u8>)>> {
    let mut found = Vec::new();
    let mut pending = vec![dir.to_path_buf()];
    while let Some(current) = pending.pop() {
        for entry in fs::read_dir(&current)? {
            let path = entry?.path();
            if path.is_dir() {
                pending.push(path);
            } else {
                found.push((path.strip_prefix(dir)?.to_path_buf(), fs::read(&path)?));
            }
        }
    }
    found.sort();
    Ok(found)
}

#[test]
fn save_import_before_a_game_folder_infers_the_title_or_asks_for_the_game() -> Result<()> {
    let d = tempfile::tempdir()?;
    let root = d.path().join("install");
    fs::create_dir_all(&root)?;
    let mut a = app(&root)?;
    fs::remove_dir_all(root.join("data"))?;
    assert_eq!(a.title_id(), "00000000");

    let loose = d.path().join("loose");
    fs::create_dir_all(&loose)?;
    fs::write(loose.join("slot1.sav"), b"loose")?;
    let refused = a.import_saves_from(loose).unwrap_err();
    assert_eq!(
        format!("{refused:#}"),
        "Select your game folder first, then import saves"
    );
    assert!(!a.busy());
    assert!(!root.join("data").exists());

    let old = d.path().join("LarpMoreBetter-v0.6.3");
    let slot = old.join("data/1234abcd/saves/0009000000000001");
    fs::create_dir_all(&slot)?;
    fs::write(slot.join("slot1.sav"), b"old-install")?;
    a.import_saves_from(old)?;
    finish_task(&mut a)?;
    assert_eq!(
        files_under(&root.join("data"))?,
        [(
            PathBuf::from("1234ABCD/saves/0009000000000001/slot1.sav"),
            b"old-install".to_vec()
        )]
    );
    assert_eq!(a.title_id(), "1234ABCD");
    Ok(())
}

fn write_logs(root: &Path, name: &str, body: &str) -> Result<()> {
    fs::create_dir_all(root.join("logs"))?;
    fs::write(root.join("logs").join(name), body)?;
    Ok(())
}

#[test]
fn settings_tabs_and_tools_highlight_on_each_view() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    assert_eq!(TABS.len(), 9);
    for i in 0..9 {
        assert!(!parts(&a, NAV + i).is_empty(), "tab {i} missing");
    }
    assert!(parts(&a, NAV + 9).is_empty());
    assert!(tab_active(&a, 0) && !tab_active(&a, 7) && !tab_active(&a, 8));
    click(&mut a, NAV + 7)?;
    assert_eq!(a.page, Page::Mods);
    frame(&mut a)?;
    assert!(tab_active(&a, 7) && !tab_active(&a, 8));
    for (id, page) in [
        (NAV + 8, Page::Tools),
        (SHADERS, Page::Shader),
        (BACK, Page::Tools),
        (SAVES, Page::Saves),
        (BACK, Page::Tools),
        (HISTORY, Page::Snapshots),
        (BACK, Page::Tools),
    ] {
        click(&mut a, id)?;
        assert_eq!(a.page, page);
        frame(&mut a)?;
        assert!(tab_active(&a, 8), "Tools tab dark on {page:?}");
        assert!(!tab_active(&a, 0) && !tab_active(&a, 1) && !tab_active(&a, 7));
    }
    for (i, page) in PAGES.iter().enumerate() {
        click(&mut a, NAV + i as u32)?;
        assert_eq!(a.page, *page);
        frame(&mut a)?;
        assert!(tab_active(&a, i));
    }
    Ok(())
}

const HASH_A: &str = "370024dc8f908449370c7dc41b9eb4fa7d3202002e6cbc29071bcbb5be347ecc";
const HASH_B: &str = "b1946ac92492d2347c6235b4d2611184b1946ac92492d2347c6235b4d2611184";

fn ship(a: &mut AppState, version: &str, epoch: Option<&str>, hash: Option<&str>) {
    let r = a.release.as_mut().unwrap();
    r.is_v07 = true;
    r.version = version.into();
    r.version_info = Some(discover::VersionManifest {
        version: version.into(),
        cache_epoch: epoch.map(Into::into),
        shader_hash: hash.map(Into::into),
        ..Default::default()
    });
    a.load_config();
    a.until = 0.;
}

fn notices(a: &AppState) -> Vec<String> {
    a.banners()
        .into_iter()
        .filter(|b| b.buttons.iter().any(|(id, _)| *id == UPDATE_DISMISS))
        .map(|b| b.text)
        .collect()
}

fn pack(dir: &Path) -> Result<()> {
    fs::create_dir_all(dir)?;
    Ok(fs::write(dir.join("pack.data"), b"cached")?)
}

#[test]
fn same_cache_epoch_or_shader_hash_keeps_the_cache_and_says_so_once() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let cache = a
        .local_app_data
        .as_ref()
        .unwrap()
        .join("larp-more-better/cache-v07");
    ship(&mut a, "v0.7.0", Some("v070-a"), Some(HASH_A));
    assert!(notices(&a).is_empty() && a.writable() && !a.external);
    let meta = saved(&a)?.meta;
    assert_eq!(
        (
            meta.cache_epoch.as_str(),
            meta.shader_hash.as_str(),
            meta.last_version.as_str()
        ),
        ("v070-a", HASH_A, "v0.7.0")
    );
    assert_eq!(
        (meta.cache_slot.as_str(), meta.old_cache_dir.as_str()),
        ("", "")
    );
    assert_eq!(a.cache_dir(), cache);
    pack(&cache)?;

    ship(&mut a, "v0.7.0", Some("v070-a"), Some(HASH_A));
    assert!(notices(&a).is_empty());

    ship(&mut a, "v0.7.1", Some("v070-a"), Some(HASH_B));
    let kept = "Updated to v0.7.1 — saves, settings, and shader cache kept (no recompile needed).";
    assert_eq!(notices(&a), [kept]);
    assert!(a.writable() && a.cache_dir() == cache);
    assert_eq!(saved(&a)?.meta.last_version, "v0.7.0");
    a.load_config();
    a.until = 0.;
    assert_eq!(notices(&a), [kept]);
    frame(&mut a)?;
    click(&mut a, UPDATE_DISMISS)?;
    assert!(notices(&a).is_empty() && !a.external);
    let meta = saved(&a)?.meta;
    assert_eq!(
        (
            meta.cache_epoch.as_str(),
            meta.shader_hash.as_str(),
            meta.last_version.as_str()
        ),
        ("v070-a", HASH_B, "v0.7.1")
    );
    a.load_config();
    assert!(notices(&a).is_empty());

    ship(&mut a, "v0.7.2", Some("v070-b"), Some(HASH_B));
    assert_eq!(
        notices(&a),
        ["Updated to v0.7.2 — saves, settings, and shader cache kept (no recompile needed)."]
    );
    assert_eq!(a.cache_dir(), cache);
    frame(&mut a)?;
    click(&mut a, UPDATE_DISMISS)?;
    let meta = saved(&a)?.meta;
    assert_eq!(
        (meta.cache_epoch.as_str(), meta.cache_slot.as_str()),
        ("v070-b", "")
    );
    assert!(cache.join("pack.data").is_file() && a.old_cache().is_none());
    Ok(())
}

#[test]
fn startup_movies_choices_keep_the_legacy_intro_default() {
    let mut cfg = LmbConfig::default();
    let row = ROWS[key("movies")];
    assert_eq!(row.get(&cfg), "off");
    let old = LmbConfig::parse("[graphics]\nmovies = \"intro\"\n").unwrap();
    assert_eq!(row.get(&old), "off");
    assert_eq!(row.choices(), [("off".into(), "Off".into()), ("all".into(), "On".into())]);
    for value in ["all", "off"] {
        row.set(&mut cfg, value);
        assert_eq!(row.get(&cfg), value);
        assert_eq!(cfg.graphics.movies, value);
    }
}

#[test]
fn memory_and_prewarm_rows_persist_all_engine_choices() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut app = app(d.path())?;
    for memory in ["on", "auto", "off"] {
        for tier in ["full", "smart", "essential", "fast", "off"] {
            app.save_now("Memory and shader prewarm", |cfg| {
                ROWS[key("low_memory")].set(cfg, memory);
                ROWS[key("prewarm_tier")].set(cfg, tier);
                Ok(())
            })?;
            let cfg = saved(&app)?;
            assert_eq!(cfg.graphics.low_memory, memory);
            assert_eq!(cfg.graphics.prewarm_tier, tier);
        }
    }
    Ok(())
}

#[test]
fn new_cache_epoch_rotates_the_default_cache_and_offers_one_click_cleanup() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let managed = a.local_app_data.as_ref().unwrap().join("larp-more-better");
    let old = managed.join("cache-v07");
    let fresh = managed.join("cache-v070-b");
    ship(&mut a, "v0.7.0", Some("v070-a"), Some(HASH_A));
    pack(&old)?;
    assert_eq!(a.cache_dir(), old);

    ship(&mut a, "v0.7.1", Some("v070-b"), Some(HASH_B));
    let rotated = "New shader version (v070-b) — started a fresh shader cache; old cache can be cleaned up in Tools.";
    assert_eq!(notices(&a), [rotated]);
    assert!(a.writable() && !a.external);
    assert_eq!(a.cache_dir(), fresh);
    assert_eq!(a.old_cache(), Some(old.clone()));
    let meta = saved(&a)?.meta;
    assert_eq!(
        (
            meta.cache_slot.as_str(),
            Path::new(&meta.old_cache_dir),
            meta.cache_epoch.as_str()
        ),
        ("v070-b", old.as_path(), "v070-a")
    );
    assert_eq!(
        frontier::resolved_cache_dir(&a.root, &saved(&a)?, a.local_app_data.as_deref()),
        fresh
    );
    a.load_config();
    a.until = 0.;
    assert_eq!(notices(&a), [rotated]);
    assert_eq!(a.cache_dir(), fresh);
    pack(&fresh)?;
    frame(&mut a)?;
    click(&mut a, UPDATE_DISMISS)?;
    assert!(notices(&a).is_empty());
    let meta = saved(&a)?.meta;
    assert_eq!(
        (
            meta.cache_epoch.as_str(),
            meta.last_version.as_str(),
            meta.cache_slot.as_str()
        ),
        ("v070-b", "v0.7.1", "v070-b")
    );
    a.load_config();
    a.until = 0.;
    assert!(notices(&a).is_empty() && a.cache_dir() == fresh);
    finish_carry(&mut a)?;

    frame(&mut a)?;
    click(&mut a, NAV + 8)?;
    frame(&mut a)?;
    click(&mut a, SHADERS)?;
    frame(&mut a)?;
    confirm_click(&mut a, OLD_CACHE)?;
    smoke::wait(&mut a)?;
    assert!(!old.exists(), "old cache left behind");
    assert!(fresh.join("pack.data").is_file(), "active cache touched");
    assert!(saved(&a)?.meta.old_cache_dir.is_empty() && a.old_cache().is_none() && !a.external);
    frame(&mut a)?;
    assert!(parts(&a, OLD_CACHE).is_empty());
    Ok(())
}

fn rotated_slot_with_a_catalog_to_carry(a: &mut AppState) -> Result<(PathBuf, PathBuf, Vec<u8>)> {
    let managed = a.local_app_data.as_ref().unwrap().join("larp-more-better");
    let old = managed.join("cache-v07");
    ship(a, "v0.7.0", Some("v070-a"), Some(HASH_A));
    pack(&old)?;
    fs::create_dir_all(old.join("pipelines"))?;
    let catalog = vec![0x5a; 3 << 20];
    for name in ["created-pipelines.bin", "created-shaders.bin"] {
        fs::write(old.join("pipelines").join(name), &catalog)?;
    }
    Ok((old, managed.join("cache-v070-b"), catalog))
}

fn slot_lock(slot: &Path) -> Result<fs::File> {
    let name = slot.file_name().unwrap().to_str().unwrap();
    Ok(fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(slot.with_file_name(format!(".{name}.catalog.lock")))?)
}

fn finish_carry(a: &mut AppState) -> Result<()> {
    let deadline = Instant::now() + Duration::from_secs(60);
    while a.carry_status().is_some() {
        ensure!(Instant::now() < deadline, "carry never finished");
        a.poll()?;
        std::thread::sleep(Duration::from_millis(10));
    }
    Ok(())
}

fn carried(slot: &Path) -> Result<Vec<String>> {
    let mut names: Vec<String> = match fs::read_dir(slot.join("pipelines")) {
        Ok(entries) => entries
            .map(|entry| Ok(entry?.file_name().to_string_lossy().into_owned()))
            .collect::<Result<_>>()?,
        Err(_) => Vec::new(),
    };
    names.sort();
    Ok(names)
}

#[test]
fn rotation_carries_the_pipeline_catalog_in_the_background_and_reports_it() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let (old, fresh, catalog) = rotated_slot_with_a_catalog_to_carry(&mut a)?;
    assert!(a.carry_status().is_none() && !a.finishing());

    ship(&mut a, "v0.7.1", Some("v070-b"), Some(HASH_B));
    assert_eq!(saved(&a)?.meta.cache_slot, "v070-b");
    assert_eq!(a.cache_dir(), fresh);
    let status = a.carry_status().context("carry not reported")?;
    assert!(
        status.starts_with("Carrying compiled pipelines"),
        "{status}"
    );
    assert!(a.polling() && !a.busy());
    assert!(a.banners().iter().any(|b| b.text == status));
    for tool in [OLD_CACHE, CACHE_CLEAR] {
        assert_eq!(
            a.activate(tool, 1, None).unwrap_err().to_string(),
            "Wait for the shader cache carry-over to finish"
        );
    }
    let deadline = Instant::now() + Duration::from_secs(30);
    while !a.carry_status().is_some_and(|status| status.ends_with('%')) {
        ensure!(Instant::now() < deadline, "the carry never took the slot");
        std::thread::sleep(Duration::from_millis(5));
    }
    let lock = slot_lock(&fresh)?;
    assert!(
        lock.try_lock().is_err(),
        "the rotated slot was saved without its carry holding the slot"
    );

    finish_carry(&mut a)?;
    assert!(a.banners().iter().all(|b| !b.text.starts_with("Carrying")));
    lock.try_lock()
        .map_err(|_| anyhow::anyhow!("the finished carry kept the slot"))?;
    for name in ["created-pipelines.bin", "created-shaders.bin"] {
        assert_eq!(fs::read(fresh.join("pipelines").join(name))?, catalog);
        assert_eq!(fs::read(old.join("pipelines").join(name))?, catalog);
    }
    assert_eq!(fs::read_dir(fresh.join("pipelines"))?.count(), 2);
    Ok(())
}

#[test]
fn a_carry_that_could_not_take_the_slot_runs_on_the_next_open() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let (_, fresh, catalog) = rotated_slot_with_a_catalog_to_carry(&mut a)?;
    let playing = slot_lock(&fresh)?;
    playing.lock()?;

    ship(&mut a, "v0.7.1", Some("v070-b"), Some(HASH_B));
    assert_eq!(saved(&a)?.meta.cache_slot, "v070-b");
    finish_carry(&mut a)?;
    assert_eq!(carried(&fresh)?, [String::new(); 0]);
    drop(a);

    let mut reopened = fixture(d.path(), None, d.path().join("art"))?;
    ship(&mut reopened, "v0.7.1", Some("v070-b"), Some(HASH_B));
    finish_carry(&mut reopened)?;
    assert_eq!(
        carried(&fresh)?,
        [String::new(); 0],
        "a carry ran under a running game"
    );
    drop(reopened);
    playing.unlock()?;

    let mut reopened = fixture(d.path(), None, d.path().join("art"))?;
    ship(&mut reopened, "v0.7.1", Some("v070-b"), Some(HASH_B));
    assert!(reopened.carry_status().is_some());
    finish_carry(&mut reopened)?;
    for name in ["created-pipelines.bin", "created-shaders.bin"] {
        assert_eq!(fs::read(fresh.join("pipelines").join(name))?, catalog);
    }

    let playing = slot_lock(&fresh)?;
    playing.lock()?;
    let mut settled = fixture(d.path(), None, d.path().join("art"))?;
    ship(&mut settled, "v0.7.1", Some("v070-b"), Some(HASH_B));
    finish_carry(&mut settled)?;
    playing.unlock()?;
    for name in ["created-pipelines.bin", "created-shaders.bin"] {
        assert_eq!(fs::read(fresh.join("pipelines").join(name))?, catalog);
    }
    assert_eq!(carried(&fresh)?.len(), 2);
    Ok(())
}

#[test]
fn quitting_stops_the_carry_at_once_and_the_next_open_finishes_it() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let (_, fresh, catalog) = rotated_slot_with_a_catalog_to_carry(&mut a)?;
    ship(&mut a, "v0.7.1", Some("v070-b"), Some(HASH_B));
    assert!(a.carry_status().is_some());

    a.prepare_close();
    assert!(a.carry_status().is_none() && !a.finishing());
    let published = |slot: &Path| -> Result<Vec<String>> {
        Ok(carried(slot)?
            .into_iter()
            .filter(|name| !name.ends_with(".carrying"))
            .collect())
    };
    let at_quit = published(&fresh)?;
    slot_lock(&fresh)?
        .try_lock()
        .map_err(|_| anyhow::anyhow!("quitting kept the slot"))?;
    drop(a);
    std::thread::sleep(Duration::from_millis(200));
    assert_eq!(
        published(&fresh)?,
        at_quit,
        "a stopped carry published after the launcher quit"
    );

    let mut reopened = fixture(d.path(), None, d.path().join("art"))?;
    ship(&mut reopened, "v0.7.1", Some("v070-b"), Some(HASH_B));
    finish_carry(&mut reopened)?;
    for name in ["created-pipelines.bin", "created-shaders.bin"] {
        assert_eq!(fs::read(fresh.join("pipelines").join(name))?, catalog);
    }
    assert_eq!(carried(&fresh)?.len(), 2);
    Ok(())
}

#[test]
fn quitting_keeps_a_stalled_carry_and_its_slot_until_the_worker_exits() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let (_, fresh, _) = rotated_slot_with_a_catalog_to_carry(&mut a)?;
    let playing = slot_lock(&fresh)?;
    playing.lock()?;
    ship(&mut a, "v0.7.1", Some("v070-b"), Some(HASH_B));
    finish_carry(&mut a)?;
    playing.unlock()?;
    let carry = frontier::CatalogCarry::pending(&a.root, &a.cfg, a.local_app_data.as_deref())
        .context("carry still pending")?;
    let (job, resume) = frontier::CarryJob::stalled(carry, Duration::from_secs(60))?;
    a.carry_job = Some(job);

    a.prepare_close();
    assert!(
        a.carry_status().is_some(),
        "quitting dropped a carry whose worker still owns the slot"
    );
    for tool in [OLD_CACHE, CACHE_CLEAR] {
        assert_eq!(
            a.activate(tool, 1, None).unwrap_err().to_string(),
            "Wait for the shader cache carry-over to finish"
        );
    }
    assert!(
        slot_lock(&fresh)?.try_lock().is_err(),
        "the slot was free while the stopped carry still ran"
    );

    resume.send(())?;
    finish_carry(&mut a)?;
    assert_eq!(carried(&fresh)?, [String::new(); 0]);
    slot_lock(&fresh)?
        .try_lock()
        .map_err(|_| anyhow::anyhow!("the finished carry kept the slot"))?;
    Ok(())
}

#[test]
fn quit_and_restart_wait_for_a_stalled_carry_to_release_the_slot() -> Result<()> {
    for restart in [false, true] {
        let d = tempfile::tempdir()?;
        let mut a = app(d.path())?;
        let (_, fresh, _) = rotated_slot_with_a_catalog_to_carry(&mut a)?;
        let playing = slot_lock(&fresh)?;
        playing.lock()?;
        ship(&mut a, "v0.7.1", Some("v070-b"), Some(HASH_B));
        finish_carry(&mut a)?;
        playing.unlock()?;
        let carry = frontier::CatalogCarry::pending(&a.root, &a.cfg, a.local_app_data.as_deref())
            .context("carry still pending")?;
        let (job, resume) = frontier::CarryJob::stalled(carry, Duration::from_secs(60))?;
        a.carry_job = Some(job);

        let exe = d.path().join("larp-launcher.exe");
        let act = if restart {
            Action::Restart(exe.clone())
        } else {
            Action::Quit
        };
        let relaunched = std::cell::RefCell::new(Vec::new());
        let relaunch = |exe: &Path| -> Result<()> {
            let free = slot_lock(&fresh)?.try_lock().is_ok();
            relaunched.borrow_mut().push((exe.to_owned(), free));
            Ok(())
        };
        let mut gate = CloseGate::default();
        assert!(
            !gate.request(&mut a, act, relaunch),
            "the window closed while a stalled carry owned the slot"
        );
        assert!(gate.closing() && a.finishing());
        assert!(!gate.settle(&mut a, relaunch));
        assert!(
            relaunched.borrow().is_empty(),
            "the replacement started before the carry settled"
        );
        assert!(slot_lock(&fresh)?.try_lock().is_err());

        resume.send(())?;
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            a.poll()?;
            if gate.settle(&mut a, relaunch) {
                break;
            }
            ensure!(Instant::now() < deadline, "the window never closed");
            std::thread::sleep(Duration::from_millis(10));
        }
        let expected = if restart { vec![(exe, true)] } else { vec![] };
        assert_eq!(*relaunched.borrow(), expected);
    }
    Ok(())
}

#[test]
fn an_idle_window_closes_at_once_and_a_failed_restart_keeps_it_open() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let exe = d.path().join("larp-launcher.exe");

    let mut gate = CloseGate::default();
    assert!(!gate.request(&mut a, Action::Restart(exe.clone()), |exe| {
        bail!("Updated launcher missing at {}", exe.display())
    }));
    assert!(!gate.closing());

    let mut spawned = None;
    assert!(
        CloseGate::default().request(&mut a, Action::Restart(exe.clone()), |exe| {
            spawned = Some(exe.to_owned());
            Ok(())
        })
    );
    assert_eq!(spawned, Some(exe));
    assert!(CloseGate::default().request(&mut a, Action::Quit, |_| bail!("Quit relaunched")));
    Ok(())
}

#[test]
fn clearing_the_cache_never_brings_back_a_carried_legacy_catalog() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let legacy = a
        .local_app_data
        .as_ref()
        .unwrap()
        .join("larp-epoch3-frontier/cache-v06");
    pack(&legacy)?;
    fs::create_dir_all(legacy.join("pipelines"))?;
    for name in ["created-pipelines.bin", "created-shaders.bin"] {
        fs::write(legacy.join("pipelines").join(name), b"v06 catalog")?;
    }
    ship(&mut a, "v0.7.0", Some("v070-a"), Some(HASH_A));
    assert_eq!(a.cache_dir(), legacy);
    ship(&mut a, "v0.7.1", Some("v070-b"), Some(HASH_B));
    finish_carry(&mut a)?;
    let fresh = a.cache_dir();
    assert_ne!(fresh, legacy);
    assert_eq!(carried(&fresh)?.len(), 2);
    assert!(
        a.old_cache().is_none(),
        "a v06 cache was offered for deletion"
    );

    a.goto(Page::Shader);
    frame(&mut a)?;
    confirm_click(&mut a, CACHE_CLEAR)?;
    smoke::wait(&mut a)?;
    assert_eq!(carried(&fresh)?, [String::new(); 0]);
    assert!(saved(&a)?.meta.old_cache_dir.is_empty());
    drop(a);

    let mut reopened = fixture(d.path(), None, d.path().join("art"))?;
    ship(&mut reopened, "v0.7.1", Some("v070-b"), Some(HASH_B));
    finish_carry(&mut reopened)?;
    assert_eq!(
        carried(&fresh)?,
        [String::new(); 0],
        "a cleared cache got the legacy catalog back"
    );
    assert!(legacy.join("pipelines/created-shaders.bin").is_file());
    Ok(())
}

#[test]
fn new_cache_epoch_never_moves_a_custom_cache_folder() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let custom = a.root.join("my shaders");
    fs::create_dir_all(&custom)?;
    ship(&mut a, "v0.7.0", Some("v070-a"), Some(HASH_A));
    a.choose_cache_dir(custom.clone())?;
    a.until = 0.;
    ship(&mut a, "v0.7.1", Some("v070-b"), Some(HASH_B));
    assert_eq!(
        notices(&a),
        [
            "New shader version (v070-b) — custom shader cache folder kept; shaders recompile on next launch."
        ]
    );
    assert_eq!(a.cache_dir(), custom);
    assert_eq!(saved(&a)?.meta.cache_dir, custom.to_str().unwrap());
    assert!(a.old_cache().is_none());
    frame(&mut a)?;
    click(&mut a, UPDATE_DISMISS)?;
    assert_eq!(saved(&a)?.meta.cache_dir, custom.to_str().unwrap());
    a.save_now("Default cache", |c| {
        c.meta.cache_dir.clear();
        Ok(())
    })?;
    assert_eq!(
        a.cache_dir(),
        a.local_app_data
            .as_ref()
            .unwrap()
            .join("larp-more-better/cache-v070-b")
    );
    Ok(())
}

#[test]
fn old_cache_cleanup_refuses_paths_the_launcher_does_not_own() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    ship(&mut a, "v0.7.0", Some("v070-a"), Some(HASH_A));
    let active = a.cache_dir();
    pack(&active)?;
    let outside = tempfile::tempdir()?;
    pack(&outside.path().join("cache-v07"))?;
    pack(&a.root.join("cache-v06"))?;
    pack(&a.root.join("saves"))?;
    pack(&a.root.join("nested/cache-v07"))?;
    for target in [
        active.clone(),
        outside.path().join("cache-v07"),
        a.root.join("cache-v06"),
        a.root.join("saves"),
        a.root.join("nested/cache-v07"),
        a.root.clone(),
    ] {
        let raw = target.to_str().unwrap().to_owned();
        a.save_now("Hand edit", |c| {
            c.meta.old_cache_dir = raw;
            Ok(())
        })?;
        assert!(
            a.old_cache().is_none(),
            "{} offered for deletion",
            target.display()
        );
        assert!(a.activate(OLD_CACHE, 0, None).is_err());
        assert!(target.join("pack.data").is_file() || target == a.root);
    }
    Ok(())
}

#[test]
fn dualsense_vodka_and_hdr_steps() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.show_advanced = true;
    click(&mut a, NAV + 3)?;
    frame(&mut a)?;
    show(&mut a, "preset")?;
    a.activate(row_id("preset"), 1, None)?;
    a.activate(row_id("preset"), 1, None)?;
    show(&mut a, "ds_speaker")?;
    let speaker = a.cfg.controls.ds_speaker;
    click(&mut a, row_id("ds_speaker"))?;
    a.flush()?;
    let s = saved(&a)?;
    assert_eq!(s.controls.preset, "vodka");
    assert_eq!(
        s.controls.bindings.get("enter_vehicle").map(String::as_str),
        Some("F")
    );
    assert_eq!(
        s.controls.bindings.get("jump").map(String::as_str),
        Some("E")
    );
    assert_eq!(
        s.controls
            .bindings
            .get("partial_trigger")
            .map(String::as_str),
        Some("ALT")
    );
    assert_eq!(s.controls.ds_speaker, !speaker);
    click(&mut a, NAV + 2)?;
    a.save_now("HDR off", |c| {
        c.display.hdr = false;
        Ok(())
    })?;
    show(&mut a, "hdr_peak_nits")?;
    assert!(parts(&a, row_id("hdr_peak_nits")).contains(&Part::SliderTrack));
    show(&mut a, "hdr_brightness")?;
    assert_eq!(a.value_label(key("hdr_brightness")), "1.00×");
    a.activate(row_id("hdr_brightness"), 1, None)?;
    assert_eq!(a.value_label(key("hdr_brightness")), "1.05×");
    Ok(())
}

struct CountingHttp(Arc<AtomicUsize>);

impl updater::HttpClient for CountingHttp {
    fn get_bytes(&self, _url: &str, _max_bytes: usize) -> Result<Vec<u8>> {
        self.0.fetch_add(1, Ordering::SeqCst);
        bail!("offline")
    }
}

#[test]
fn recomplauncher_suppresses_the_startup_update_check() -> Result<()> {
    use std::ffi::OsStr;
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let calls = Arc::new(AtomicUsize::new(0));
    a.http = Arc::new(CountingHttp(calls.clone()));
    a.update_fallback_api = None;
    a.smoke = false;
    assert!(a.cfg.ui.check_updates && a.release.is_some() && a.update_job.is_none());
    a.passive_update_check(Some(OsStr::new("1")));
    assert!(a.update_job.is_none());
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    for allowed in [Some(OsStr::new("0")), None] {
        a.passive_update_check(allowed);
        let job = a.update_job.take().context("update check did not start")?;
        assert!(job.join().unwrap().is_err());
    }
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    Ok(())
}

#[test]
fn wheel_scrolls_without_leaving_pointer_mode() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.show_advanced = true;
    click(&mut a, NAV + 1)?;
    frame(&mut a)?;
    assert!(a.scroll_max > 132.);
    a.input(Input::Move(600., 300.))?;
    let focus = a.focus;
    a.input(Input::Wheel(-1.))?;
    assert_eq!(a.mode, InputMode::Pointer);
    assert_eq!(a.scroll, 132.);
    assert_eq!(a.focus, focus);
    a.input(Input::Wheel(3.))?;
    assert_eq!(a.scroll, 0.);
    assert_eq!(a.mode, InputMode::Pointer);
    Ok(())
}

#[test]
fn focus_reloads_external_edits_or_asks() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let outside = |heatwave: bool| -> Result<()> {
        let mut c = store::load_lmb(d.path())?;
        c.graphics.heatwave = heatwave;
        c.ui.hud_specs = !c.ui.hud_specs;
        store::save_lmb(d.path(), &c, "outside")?;
        Ok(())
    };
    let outside_vignette = |vignette: bool, heatwave: bool| -> Result<()> {
        let mut c = store::load_lmb(d.path())?;
        c.graphics.vignette = vignette;
        c.graphics.heatwave = heatwave;
        store::save_lmb(d.path(), &c, "outside conflict")?;
        Ok(())
    };
    // 1. Idle external edit reloads cleanly.
    let before = a.cfg.graphics.heatwave;
    outside(!before)?;
    a.check_external();
    assert_eq!(a.cfg.graphics.heatwave, !before);
    assert!(!a.external);

    // 2. Non-conflicting external edit rebases cleanly without forcing discard/overwrite.
    a.edit("Vignette", |c| c.graphics.vignette = !c.graphics.vignette)?;
    let mine = a.cfg.graphics.vignette;
    outside(before)?;
    a.check_external();
    assert!(
        !a.external,
        "non-conflicting external edit must rebase cleanly"
    );
    assert_eq!(a.cfg.graphics.vignette, mine);
    assert_eq!(a.cfg.graphics.heatwave, before);
    a.flush()?;
    let merged = saved(&a)?;
    assert_eq!(merged.graphics.vignette, mine);
    assert_eq!(merged.graphics.heatwave, before);

    // 3. Conflicting external edit on the SAME key still shows Reload / Keep mine banner.
    a.edit("Frame rate", |c| c.display.frame_rate = 120)?;
    let mut disk = store::load_lmb(d.path())?;
    disk.display.frame_rate = 90;
    store::save_lmb(d.path(), &disk, "outside conflict")?;
    a.check_external();
    assert!(
        a.external
            && a.notices()
                .iter()
                .any(|b| b.buttons.iter().any(|(id, _)| *id == EXT_RELOAD))
    );
    assert!(a.flush().is_err());
    a.activate(EXT_KEEP, 1, None)?;
    assert!(!a.external);
    assert_eq!(saved(&a)?.display.frame_rate, 120);

    a.edit("Frame rate", |c| c.display.frame_rate = 144)?;
    outside_vignette(!mine, !before)?;
    let mut disk = store::load_lmb(d.path())?;
    disk.display.frame_rate = 60;
    store::save_lmb(d.path(), &disk, "outside conflict 2")?;
    a.check_external();
    assert!(a.external);
    frame(&mut a)?;
    click(&mut a, EXT_RELOAD)?;
    assert!(!a.external && a.pending.is_none());
    assert_eq!(a.cfg.display.frame_rate, 60);
    assert_eq!(a.cfg.graphics.vignette, !mine);
    assert_eq!(a.cfg.graphics.heatwave, !before);
    Ok(())
}

#[test]
fn typed_values_commit_on_blur_tab_switch_and_play() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    click(&mut a, NAV + 2)?;
    frame(&mut a)?;
    let rate = key("frame_rate");
    a.typing = Some((rate, "144".into()));
    click(&mut a, NAV + 3)?;
    a.flush()?;
    assert_eq!(saved(&a)?.display.frame_rate, 144);
    a.typing = Some((rate, "0".into()));
    a.goto(Page::Home);
    assert_eq!(a.cfg.display.frame_rate, 0);
    frame(&mut a)?;
    click(&mut a, NAV + 1)?;
    frame(&mut a)?;
    click(&mut a, NAV + 0)?;
    frame(&mut a)?;
    a.typing = Some((rate, "200".into()));
    assert_eq!(click(&mut a, PLAY)?, Action::Play);
    let s = saved(&a)?;
    assert_eq!(s.display.frame_rate, 200);
    Ok(())
}

#[test]
fn close_flush_logs_and_never_traps() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.edit("Vignette", |c| c.graphics.vignette = !c.graphics.vignette)?;
    let mut c = store::load_lmb(d.path())?;
    c.ui.hud_specs = !c.ui.hud_specs;
    store::save_lmb(d.path(), &c, "outside")?;
    a.prepare_close();
    assert!(a.save_error.is_some());
    assert!(
        fs::read_to_string(d.path().join("logs/launcher.log"))
            .is_ok_and(|l| l.contains("Close: unsaved changes dropped"))
    );
    Ok(())
}

#[test]
fn launching_hides_on_window_ready_and_restores_on_exit() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let (code, _) = launch(&mut a);
    assert_eq!(a.page, Page::Launching);
    frame(&mut a)?;
    assert!(parts(&a, NAV).is_empty() && !parts(&a, CANCEL).is_empty());
    assert!(a.edit("Blocked", |c| c.graphics.vignette = false).is_err());
    write_logs(
        d.path(),
        "prewarm-progress.json",
        r#"{"phase":"compiling_shaders","done":5,"total":10,"message":"Pipelines"}"#,
    )?;
    assert_eq!(poll_now(&mut a)?, Action::None);
    let l = a.launch.as_ref().unwrap();
    assert_eq!(l.fraction(), Some(0.5));
    assert_eq!(l.phase(), "Compiling shaders");
    frame(&mut a)?;
    write_logs(
        d.path(),
        "prewarm-progress.json",
        r#"{"phase":"window_ready","done":10,"total":10}"#,
    )?;
    assert_eq!(poll_now(&mut a)?, Action::Hide);
    assert_eq!(poll_now(&mut a)?, Action::None);
    let mut c = store::load_lmb(d.path())?;
    c.graphics.heatwave = !a.cfg.graphics.heatwave;
    store::save_lmb(d.path(), &c, "in game")?;
    *code.lock().unwrap() = Some(0);
    assert_eq!(poll_now(&mut a)?, Action::Restore);
    assert_eq!(a.page, Page::Home);
    assert!(a.launch.is_none());
    assert_eq!(a.cfg.graphics.heatwave, c.graphics.heatwave);
    assert!(!a.external);
    Ok(())
}

#[test]
fn cancel_stops_the_supervisor() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let (_, killed) = launch(&mut a);
    frame(&mut a)?;
    click(&mut a, CANCEL)?;
    assert!(killed.load(Ordering::SeqCst));
    assert_eq!(poll_now(&mut a)?, Action::Restore);
    assert_eq!(a.page, Page::Home);
    assert!(a.crash.is_none() && a.launch_error.is_none());
    Ok(())
}

#[test]
fn crash_page_offers_the_shader_heap_fix_only_on_nvidia() -> Result<()> {
    for (vendor, nvidia) in [
        (Some(0x10de), true),
        (Some(0x1002), false),
        (Some(0x8086), false),
        (None, false),
    ] {
        let d = tempfile::tempdir()?;
        let mut a = app(d.path())?;
        a.hw = discover::Hardware {
            vendor,
            ..Default::default()
        };
        let (code, _) = launch(&mut a);
        let exit = 0x887A0005_u32 as i32;
        write_logs(
            d.path(),
            "session.json",
            &format!(
                r#"{{"start":{},"exit_code":{exit},"pending":false}}"#,
                unix_now()
            ),
        )?;
        *code.lock().unwrap() = Some(exit);
        assert_eq!(poll_now(&mut a)?, Action::Restore);
        assert_eq!(a.crash_fixes().contains(&Fix::Heap), nvidia, "{vendor:?}");
        let summary = a.crash.clone().unwrap().summary;
        assert_eq!(summary.contains("NVIDIA"), nvidia, "{vendor:?}: {summary}");
        frame(&mut a)?;
    }
    Ok(())
}

#[test]
fn crash_page_decodes_device_removed_with_hashes() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.hw.vendor = Some(0x10de);
    let (code, _) = launch(&mut a);
    let exit = 0x887A0005_u32 as i32;
    write_logs(
        d.path(),
        "session.json",
        &format!(
            r#"{{"start":{},"exit_code":{exit},"pending":false}}"#,
            unix_now()
        ),
    )?;
    write_logs(
        d.path(),
        "pipelines-in-flight.txt",
        "0123456789abcdef\nfedcba9876543210\n",
    )?;
    *code.lock().unwrap() = Some(exit);
    assert_eq!(poll_now(&mut a)?, Action::Restore);
    assert_eq!(a.page, Page::Crash);
    let diag = a.crash.clone().unwrap();
    assert_eq!(diag.code_hex, "0x887A0005");
    assert_eq!(diag.faulting_pipelines.len(), 2);
    let fixes = a.crash_fixes();
    assert_eq!(
        fixes.iter().map(Fix::label).collect::<Vec<_>>(),
        [
            "Fix NVIDIA Shader Heap",
            "Skip Faulting Shader(s)",
            "Clear Shader Cache",
            "Restore Last Working Settings",
            "Create Bug Report Zip",
            "Dismiss"
        ]
    );
    assert!(fixes[0].recommended(&diag) && fixes[1].recommended(&diag));
    assert!(!fixes.contains(&Fix::V3));
    frame(&mut a)?;
    for i in 0..fixes.len() as u32 {
        assert!(!parts(&a, CRASH + i).is_empty());
    }
    click(&mut a, CRASH + 1)?;
    assert!(a.message.contains("2 shader pipeline"), "{}", a.message);
    frame(&mut a)?;
    click(&mut a, CRASH + (fixes.len() - 1) as u32)?;
    assert_eq!(a.page, Page::Home);
    Ok(())
}

#[test]
fn hosted_crash_page_offers_v3_for_illegal_instruction() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.hw.vendor = Some(0x10de);
    let (code, _) = launch(&mut a);
    let exit = 0xC000001D_u32 as i32;
    write_logs(
        d.path(),
        "session.json",
        &format!(
            r#"{{"start":{},"exit_code":{exit},"pending":false}}"#,
            unix_now()
        ),
    )?;
    *code.lock().unwrap() = Some(exit);
    poll_now(&mut a)?;
    assert_eq!(a.page, Page::Crash);
    let diag = a.crash.clone().unwrap();
    let fixes = a.crash_fixes();
    assert!(!fixes.iter().any(|f| matches!(f, Fix::Skip(_))));
    assert!(!fixes.contains(&Fix::Heap));
    let v3 = fixes.iter().position(|f| *f == Fix::V3).unwrap();
    assert!(fixes[v3].recommended(&diag));
    assert!(!Fix::ClearCache.recommended(&diag));
    frame(&mut a)?;
    click(&mut a, CRASH + v3 as u32)?;
    assert!(a.message.contains("x86-64-v3"));
    a.input(Input::Key(27))?;
    assert_eq!(a.page, Page::Home);
    Ok(())
}

#[test]
fn native_illegal_instruction_crash_recommends_native_setup() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    fs::write(d.path().join(setup::NATIVE_EXE), [])?;
    fs::write(d.path().join(setup::MANIFEST_FILE), "{}")?;
    let (code, _) = launch(&mut a);
    let exit = 0xC000001D_u32 as i32;
    write_logs(
        d.path(),
        "session.json",
        &format!(
            r#"{{"start":{},"exit_code":{exit},"pending":false}}"#,
            unix_now()
        ),
    )?;
    *code.lock().unwrap() = Some(exit);
    poll_now(&mut a)?;
    assert_eq!(a.page, Page::Crash);
    let diag = a.crash.as_ref().unwrap();
    assert!(diag.summary.contains("Native Setup"));
    assert!(!diag.summary.contains(r"bin\larp.exe"));
    assert!(!a.crash_fixes().contains(&Fix::V3));
    assert!(preflight::apply_force_v3(d.path()).is_err());
    frame(&mut a)?;
    Ok(())
}

#[test]
fn launcher_failure_without_receipt_shows_banner() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    write_logs(
        d.path(),
        "session.json",
        r#"{"start":1,"exit_code":1,"pending":false}"#,
    )?;
    write_logs(
        d.path(),
        "play.log.err",
        "old\nCould not start the game: Select target executable\n\n",
    )?;
    let (code, _) = launch(&mut a);
    *code.lock().unwrap() = Some(1);
    poll_now(&mut a)?;
    assert_eq!(a.page, Page::Home);
    assert!(a.crash.is_none());
    let reason = a.launch_error.clone().unwrap();
    assert_eq!(reason, "Could not start the game: Select target executable");
    frame(&mut a)?;
    click(&mut a, LAUNCH_DISMISS)?;
    assert!(a.launch_error.is_none());
    Ok(())
}

#[test]
fn migration_tree_and_quarantine_banners() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.save_now("Tree", |c| {
        c.graphics.tree_tessellation_enabled = true;
        Ok(())
    })?;
    a.migration = Some(migrate::MigrationReport {
        migrated: true,
        tree_tess_carryover: true,
        ..Default::default()
    });
    frame(&mut a)?;
    let texts: Vec<_> = a
        .banners()
        .iter()
        .flat_map(|b| b.buttons.iter().map(|(_, t)| *t))
        .collect();
    assert!(texts.contains(&"Turn Off"));
    click(&mut a, TREE_FIX)?;
    assert!(!saved(&a)?.graphics.tree_tessellation_enabled);
    frame(&mut a)?;
    click(&mut a, MIG_DISMISS)?;
    assert!(a.banners().is_empty());
    let sr = d.path().join("bin/shader-replace");
    fs::create_dir_all(&sr)?;
    fs::write(sr.join("b1.dxil"), b"old")?;
    let release = a.release.as_mut().unwrap();
    release.is_v07 = true;
    release.version = "v0.7.0-ux-preview".into();
    fs::write(
        sr.join("MANIFEST.json"),
        r#"{"release":"v0.7.0-ux-preview","version":"v0.7.0-ux-preview","compat_version":"v0.7.0","files":{"b1.dxil":"fixture"}}"#,
    )?;
    a.load_config();
    assert!(a.quarantine.is_none() && sr.join("b1.dxil").is_file());
    fs::write(
        sr.join("MANIFEST.json"),
        r#"{"release":"v0.6.3","files":{"b1.dxil":"fixture"}}"#,
    )?;
    a.load_config();
    assert_eq!(a.page, Page::Home);
    let notice = a.quarantine.clone().context("quarantine banner")?;
    assert!(!sr.join("b1.dxil").exists());
    let banner = &a.banners()[0];
    assert!(
        banner
            .text
            .contains(&notice.quarantined_to.display().to_string())
    );
    a.until = 0.;
    frame(&mut a)?;
    click(&mut a, QUAR_RESTORE)?;
    assert!(sr.join("b1.dxil").is_file() && a.quarantine.is_none());
    Ok(())
}

#[test]
fn update_banner_offers_preserving_update_or_download() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.version = "v0.7.0".into();
    a.update = Some(updater::ReleaseInfo {
        tag: "v0.7.1".into(),
        version: "0.7.1".into(),
        notes: "- Auto-updater with SHA-256 verification".into(),
        prerelease: false,
        html_url: None,
        asset_name: None,
        asset_url: None,
        asset_sha256: None,
        asset_parts: vec![],
        checksums_url: None,
        total_bytes: None,
        source: Some("github".into()),
    });
    frame(&mut a)?;
    assert_eq!(
        click(&mut a, UPDATE_OPEN)?,
        Action::Draft(format!("{RELEASES}/tag/v0.7.1"))
    );
    assert!(a.banners().iter().any(|b| {
        b.text.contains("v0.7.0 → v0.7.1 available")
            && b.text.contains("Auto-updater")
            && b.buttons == vec![(UPDATE_OPEN, "Release Notes"), (UPDATE_LATER, "Later")]
    }));

    a.update.as_mut().unwrap().asset_url = Some("https://example.invalid/lmb.zip".into());
    frame(&mut a)?;
    assert!(a.banners().iter().any(|b| {
        b.buttons
            == vec![
                (UPDATE_APPLY, "Update & Restart"),
                (UPDATE_OPEN, "Release Notes"),
                (UPDATE_LATER, "Later"),
            ]
    }));

    // Clicking Later hides the Home banner for this session.
    click(&mut a, UPDATE_LATER)?;
    frame(&mut a)?;
    assert!(
        !a.banners()
            .iter()
            .any(|b| b.buttons.iter().any(|(id, _)| *id == UPDATE_APPLY))
    );
    Ok(())
}

#[test]
fn setup_lists_titles_and_recommends_for_vram() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = fixture(d.path(), None, d.path().join("art"))?;
    a.goto(Page::Setup(1));
    a.hw.dedicated_mib = Some(8 * 1024);
    frame(&mut a)?;
    assert!(!parts(&a, BROWSE).is_empty());
    click(&mut a, NEXT)?;
    assert_eq!(a.page, Page::Setup(2));
    assert_eq!(a.focus, PRESET + a.recommended() as u32);
    frame(&mut a)?;
    click(&mut a, NEXT)?;
    assert_eq!(a.page, Page::Setup(3));
    assert_eq!(a.selected(), Some(a.recommended()));
    frame(&mut a)?;
    click(&mut a, DONE)?;
    assert!(saved(&a)?.meta.setup_done && a.page == Page::Home);
    Ok(())
}

#[test]
fn tools_open_files_and_folders() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    click(&mut a, NAV + 8)?;
    frame(&mut a)?;
    let Action::Open(path) = click(&mut a, LMB_FILE)? else {
        bail!("lmb.toml not opened")
    };
    assert!(path.ends_with("lmb.toml") && path.is_file());
    assert!(matches!(click(&mut a, LOGS)?, Action::Open(p) if p.ends_with("logs")));
    click(&mut a, SHADERS)?;
    frame(&mut a)?;
    let Action::Open(cache) = click(&mut a, CACHE_OPEN)? else {
        bail!("cache folder not opened")
    };
    assert_eq!(cache, a.cache_dir());
    Ok(())
}

#[test]
fn snapshots_show_time_and_summary_not_ids() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.preset(0)?;
    a.preset(4)?;
    click(&mut a, NAV + 8)?;
    frame(&mut a)?;
    click(&mut a, HISTORY)?;
    assert!(!a.snapshots.is_empty());
    frame(&mut a)?;
    let snap = a.snapshots[0].clone();
    assert!(!snap.display_time.is_empty() && !snap.display_time.contains(&snap.id));
    click(&mut a, RESTORE)?;
    assert!(a.message.contains("restored"));
    Ok(())
}

fn on_graphics(dir: &Path) -> Result<AppState> {
    let mut a = app(dir)?;
    click(&mut a, NAV + 1)?;
    frame(&mut a)?;
    Ok(a)
}

fn first_row_rect(a: &AppState) -> Result<(u32, Rect)> {
    let id = a.first_row();
    let r = a
        .hits
        .iter()
        .find(|h| h.node == id && h.part != Part::Label)
        .context("first row hit")?
        .rect;
    Ok((id, r))
}

#[test]
fn disabled_row_click_only_focuses_and_stale_frame_is_rejected() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.show_advanced = true;
    a.save_now("HDR override", |c| {
        c.overrides
            .insert("LARP_HDR_PAPER_WHITE".into(), "203".into());
        Ok(())
    })?;
    click(&mut a, NAV + 2)?;
    let name = "hdr_paper_white";
    show(&mut a, name)?;
    let id = row_id(name);
    let r = a
        .hits
        .iter()
        .find(|h| h.node == id && h.part == Part::Label)
        .context("dimmed row label")?
        .rect;
    let (x, y) = (r.x + r.w / 2., r.y + r.h / 2.);
    let bytes = fs::read(d.path().join("lmb.toml"))?;
    let snapshots = store::snapshots(d.path())?;
    let value = ROWS[key(name)].get(&a.cfg);
    a.input(Input::Down(x, y))?;
    a.input(Input::Up(x, y))?;
    assert_eq!(a.focus, id);
    assert_eq!(ROWS[key(name)].get(&a.cfg), value);
    assert!(a.pending.is_none());
    assert_eq!(fs::read(d.path().join("lmb.toml"))?, bytes);
    assert_eq!(store::snapshots(d.path())?, snapshots);
    a.focus = NAV;
    a.hits.restamp(Default::default());
    a.input(Input::Move(x + 1., y))?;
    assert_eq!(a.focus, NAV);
    Ok(())
}

#[test]
fn stationary_mouse_does_not_steal_focus() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = on_graphics(d.path())?;
    let (_, r) = first_row_rect(&a)?;
    let still = Input::Move(r.x + 3., r.y + 3.);
    a.input(still.clone())?;
    for input in [Input::Key(40), Input::Pad(2)] {
        a.input(input)?;
        let previous = (a.mode, a.focus, a.hover);
        assert_ne!(a.mode, InputMode::Pointer);
        a.input(still.clone())?;
        assert_eq!(previous, (a.mode, a.focus, a.hover));
    }
    Ok(())
}

#[test]
fn first_move_after_leave_preserves_keyboard_and_pad() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = on_graphics(d.path())?;
    let (id, r) = first_row_rect(&a)?;
    let (x, y) = (r.x + 5., r.y + 5.);
    for input in [Input::Pad(2), Input::Key(40)] {
        a.clear_pointer(true);
        a.input(input.clone())?;
        let before = (a.mode, a.focus, a.hover);
        a.input(Input::Move(x, y))?;
        assert_eq!(a.pointer, Some((x, y)));
        assert_eq!((a.mode, a.focus, a.hover), before);
        a.input(Input::Move(x + 1., y))?;
        assert_eq!((a.mode, a.focus), (InputMode::Pointer, id));
        a.clear_pointer(true);
        a.input(input)?;
        a.input(Input::Down(x, y))?;
        assert_eq!(a.mode, InputMode::Pointer);
        a.input(Input::Up(x, y))?;
        frame(&mut a)?;
    }
    Ok(())
}

#[test]
fn fork_without_release_is_read_only() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = AppState::open(d.path(), d.path().join("art"), true)?;
    frame(&mut a)?;
    assert!(!a.writable());
    assert!(!a.hits.iter().any(|h| (PRESET..NAV).contains(&h.node)));
    assert!(a.preset(3).is_err());
    assert!(!d.path().join("lmb.toml").exists());
    Ok(())
}

#[test]
fn coalesced_edits_write_one_snapshot_and_undo_restores_it() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = on_graphics(d.path())?;
    let before = fs::read(d.path().join("lmb.toml"))?;
    let count = store::snapshots(d.path())?.len();
    show(&mut a, "ray_reconstruction")?;
    let id = row_id("ray_reconstruction");
    for _ in 0..3 {
        click(&mut a, id)?;
        frame(&mut a)?;
    }
    assert_eq!(store::snapshots(d.path())?.len(), count);
    a.pending = Some(Instant::now());
    a.poll()?;
    assert_eq!(store::snapshots(d.path())?.len(), count + 1);
    assert_ne!(fs::read(d.path().join("lmb.toml"))?, before);
    a.activate(UNDO, 1, None)?;
    assert_eq!(fs::read(d.path().join("lmb.toml"))?, before);
    Ok(())
}

#[test]
fn probe_failure_and_steam_consent_never_block_play() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = fixture(d.path(), None, d.path().join("art"))?;
    a.probe = Some(std::thread::spawn(|| bail!("Driver unavailable")));
    assert!(!a.busy());
    a.first_steam = false;
    a.goto(Page::Setup(3));
    assert_eq!(a.activate(PLAY, 1, None)?, Action::Play);
    while !a.probe.as_ref().unwrap().is_finished() {
        std::thread::yield_now()
    }
    a.poll()?;
    assert!(a.heap_status.contains("Driver unavailable"));
    assert!(!a.close_steam);
    a.activate(CONSENT, 1, None)?;
    assert!(a.close_steam);
    a.steam.clear();
    a.first_steam = true;
    a.goto(Page::Setup(3));
    a.activate(PLAY, 1, None)?;
    assert!(a.message.contains("Tools") && !a.first_steam && !a.close_steam);
    Ok(())
}

#[test]
fn a_dropped_lmb_toml_without_a_usable_game_folder_opens_setup_and_keeps_its_settings() -> Result<()>
{
    for (setup_done, foreign) in [(true, false), (true, true), (false, false), (false, true)] {
        let d = tempfile::tempdir()?;
        let root = d.path().join("launcher");
        let mut a = fixture(&root, None, root.join("art"))?;
        fs::remove_file(root.join("title.exe"))?;
        for name in discover::GAME_FILES {
            fs::remove_file(root.join(name))?;
        }
        let mut shared = LmbConfig::default();
        shared.meta.setup_done = setup_done;
        if foreign {
            shared.meta.game_dir = d.path().join("not on this pc").to_string_lossy().into();
        }
        shared.graphics.frame_generation = "3x".into();
        shared.display.hdr = true;
        shared
            .overrides
            .insert("LARP_FRAME_RATE".into(), "90".into());
        fs::remove_file(root.join("lmb.toml")).ok();
        store::save_lmb(&root, &shared, "Shared")?;
        a.game = discover::game(&root, &[], &[]);
        a.load_config();
        assert_eq!(a.page, Page::Setup(1), "{setup_done} {foreign}");
        frame(&mut a)?;
        assert!(a.activate(NEXT, 1, None).is_err());

        let dir = d.path().join("title");
        fs::create_dir(&dir)?;
        fs::write(dir.join("title.exe"), [])?;
        a.choose(dir.clone())?;
        a.activate(NEXT, 1, None)?;
        a.activate(NEXT, 1, None)?;
        assert_eq!(a.page, Page::Setup(3));
        let mut kept = saved(&a)?;
        assert_eq!(PathBuf::from(&kept.meta.game_dir), dir);
        kept.meta.game_dir = shared.meta.game_dir.clone();
        assert_eq!(kept.meta, shared.meta);
        assert_eq!(kept.graphics, shared.graphics);
        assert_eq!(kept.display, shared.display);
        assert_eq!(kept.controls, shared.controls);
        assert_eq!(kept.overrides, shared.overrides);
    }
    Ok(())
}

#[test]
fn a_launch_without_a_game_folder_returns_to_the_folder_step() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.show_page_to_fix(&anyhow::Error::new(discover::GameFolderMissing {
        configured: true,
    }));
    assert!(a.game.is_none() && a.page == Page::Setup(1));
    Ok(())
}

#[test]
fn setup_saves_resolvable_folder_or_exact_exe() -> Result<()> {
    let d = tempfile::tempdir()?;
    let root = d.path();
    let mut a = fixture(root, None, root.join("art"))?;
    let dir = root.join("title");
    fs::create_dir(&dir)?;
    let exe = dir.join("selected.exe");
    fs::write(&exe, [])?;
    for mode in ["single", "ambiguous", "manifest"] {
        if mode == "ambiguous" {
            fs::write(dir.join("helper.exe"), [])?;
        }
        if mode == "manifest" {
            fs::write(
                dir.join("MicrosoftGame.config"),
                r#"<Game><Executable Name="selected.exe"/></Game>"#,
            )?;
        }
        let expected = if mode == "ambiguous" { &exe } else { &dir };
        a.goto(Page::Setup(1));
        a.choose(exe.clone())?;
        assert_eq!(PathBuf::from(saved(&a)?.meta.game_dir), *expected, "{mode}");
        assert_eq!(a.game.as_ref(), Some(&exe), "{mode}");
        a.activate(NEXT, 1, None)?;
        assert_eq!(a.page, Page::Setup(2));
    }
    Ok(())
}

#[cfg(unix)]
#[test]
fn open_lmb_rejects_links() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let real = d.path().join("elsewhere.toml");
    fs::rename(d.path().join("lmb.toml"), &real)?;
    std::os::unix::fs::symlink(&real, d.path().join("lmb.toml"))?;
    a.goto(Page::Tools);
    assert!(a.activate(LMB_FILE, 1, None).is_err());
    Ok(())
}

#[test]
fn developer_mode_probe_is_read_only() {
    let mode = developer_mode();
    assert_eq!(mode, developer_mode());
    #[cfg(not(windows))]
    assert_eq!(mode, None);
}

#[test]
#[ignore = "requires verified runtime in LARP_V06_ROOT"]
fn verified_runtime_edits_and_preflight() -> Result<()> {
    let d = tempfile::tempdir()?;
    let root = d.path();
    let source = PathBuf::from(std::env::var_os("LARP_V06_ROOT").context("v0.6.0 root")?);
    drop(fixture(root, Some(&source), root.join("art"))?);
    let mut a = AppState::open(root, root.join("art"), false)?;
    assert!(a.writable() && !a.smoke);
    a.goto(Page::Display);
    frame(&mut a)?;
    let slider = key("hdr_paper_white");
    a.save_now("HDR on", |c| {
        c.display.hdr = true;
        Ok(())
    })?;
    for _ in 0..10 {
        a.activate(ROW + slider as u32, 1, None)?;
    }
    a.flush()?;
    a.preflight()?;
    let lock = core::lock(root, ".launcher-start.lock")?;
    assert!(a.preflight().is_err());
    drop(lock);
    fs::remove_file(root.join("title.exe"))?;
    assert!(a.preflight().is_err() && a.page == Page::Setup(1));
    Ok(())
}

#[test]
fn mods_tab_dnd_gamepad_home_pill_and_crash_clean_launch() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    frame(&mut a)?;

    // Drop a .luau script from Home -> switches to Page::Mods and installs it asynchronously
    let dropped = d.path().join("incoming_script.luau");
    fs::write(&dropped, b"print('dropped')\n")?;
    a.input(Input::DropFiles(vec![dropped]))?;
    assert_eq!(a.page, Page::Mods);
    smoke::wait(&mut a)?;
    assert!(d.path().join("bin/scripts/incoming_script.luau").is_file());
    assert_eq!(a.mod_inv.mods.len(), 1);

    // Gamepad Y opens Add Mod picker; LB/RB wraps across all 6 tabs
    assert_eq!(a.input(Input::Pad(32768))?, Action::PickModFiles);
    a.input(Input::Pad(512))?;
    assert_eq!(a.page, Page::Tools);
    a.input(Input::Pad(512))?;
    assert_eq!(a.page, Page::Home);
    a.input(Input::Pad(256))?;
    assert_eq!(a.page, Page::Tools);
    a.input(Input::Pad(256))?;
    assert_eq!(a.page, Page::Mods);

    // Home Clean Session pill toggles clean_launch when mods are active
    a.goto(Page::Home);
    frame(&mut a)?;
    click(&mut a, HOME_MODS_PILL)?;
    assert!(saved(&a)?.mods.clean_launch);
    frame(&mut a)?;
    click(&mut a, HOME_MODS_PILL)?;
    assert!(!saved(&a)?.mods.clean_launch);

    // Crash screen recommends & executes Fix::CleanLaunch when session had mods_active
    fs::create_dir_all(d.path().join("logs"))?;
    fs::write(
        d.path().join("logs/session.json"),
        r#"{"mods_active":true,"clean_launch":false,"exit_code":-1073741819}"#,
    )?;
    a.crash = Some(preflight::decode_crash(
        0xC0000005u32 as i32,
        d.path(),
        a.hw.vendor_name(),
    ));
    a.goto(Page::Crash);
    frame(&mut a)?;
    assert_eq!(a.crash_fixes()[0], Fix::CleanLaunch);
    assert_eq!(click(&mut a, CRASH)?, Action::Play);
    assert!(saved(&a)?.mods.clean_launch);
    Ok(())
}

#[test]
fn achievements_page_navigation_settings_import_reset_and_gamepad_parity() -> Result<()> {
    let d = tempfile::tempdir()?;
    let root = d.path().join("lmb");
    let local = d.path().join("localappdata");
    fs::create_dir_all(&root)?;
    fs::create_dir_all(&local)?;

    let mut a = app(&root)?;
    a.local_app_data = Some(local.clone());
    let tid = a.title_id();
    frame(&mut a)?;

    // Top bar stays strictly 6 tabs
    assert_eq!(TABS.len(), 9);

    // Home Trophy pill navigates directly to Page::Achievements
    click(&mut a, HOME_ACHIEVEMENTS_PILL)?;
    assert_eq!(a.page, Page::Achievements);
    frame(&mut a)?;

    // Back returns to Home; Tools button also opens Page::Achievements
    click(&mut a, BACK)?;
    assert_eq!(a.page, Page::Home);
    a.goto(Page::Tools);
    frame(&mut a)?;
    click(&mut a, TOOLS_ACHIEVEMENTS)?;
    assert_eq!(a.page, Page::Achievements);
    frame(&mut a)?;

    // Live [achievements] settings persist immediately to lmb.toml
    click(&mut a, ACH_SET_ENABLED)?;
    assert!(!saved(&a)?.achievements.enabled);
    click(&mut a, ACH_SET_ENABLED)?;
    assert!(saved(&a)?.achievements.enabled);

    // Keyboard & Gamepad Left/Right steppers adjust Toasts, Volume, and Position
    a.focus = ACH_SET_TOASTS;
    a.input(Input::Key(39))?; // auto -> on
    assert_eq!(saved(&a)?.achievements.toasts, "on");
    a.input(Input::Pad(4))?; // D-Pad Left: on -> auto
    assert_eq!(saved(&a)?.achievements.toasts, "auto");

    a.focus = ACH_SET_VOLUME;
    a.input(Input::Key(39))?; // 50 -> 60
    assert_eq!(saved(&a)?.achievements.volume, 60);
    a.input(Input::Key(37))?; // 60 -> 50
    a.input(Input::Key(37))?; // 50 -> 40
    assert_eq!(saved(&a)?.achievements.volume, 40);

    a.focus = ACH_SET_POSITION;
    a.input(Input::Pad(8))?; // D-Pad Right: top_center -> bottom_center
    assert_eq!(saved(&a)?.achievements.position, "bottom_center");

    click(&mut a, ACH_SET_SOUND)?;
    assert!(!saved(&a)?.achievements.sound);
    click(&mut a, ACH_SET_HIDE_SECRETS)?;
    assert!(!saved(&a)?.achievements.hide_secrets);
    click(&mut a, ACH_SET_PROGRESS_TOASTS)?;
    assert!(saved(&a)?.achievements.progress_toasts);

    // Seed external progress in LarpCity achievements.txt + %LOCALAPPDATA%\ViceTrack
    fs::create_dir_all(root.join(format!("data/{tid}")))?;
    fs::write(
        root.join(format!("data/{tid}/achievements.txt")),
        "1\t100\n14\t49\n",
    )?;
    let vt = local.join("ViceTrack");
    fs::create_dir_all(&vt)?;
    fs::write(
        vt.join("progress.json"),
        r#"{"achievements":[{"id":12,"percentComplete":100,"unlockedAt":1797494400}]}"#,
    )?;

    // Trigger Import Progress via Gamepad Y shortcut
    frame(&mut a)?;
    a.input(Input::Pad(32768))?;
    smoke::wait(&mut a)?;
    assert_eq!(a.achievements.summary.base_unlocked, 2);
    assert_eq!(a.achievements.summary.gamerscore, 110); // ID 1 (10G) + ID 12 (100G)

    // Filter pills + keyboard Up/Down list navigation
    frame(&mut a)?;
    click(&mut a, ACH_FILTER_BASE + 1)?; // Unlocked
    assert_eq!(a.ach_filter, AchievementFilter::Unlocked);
    assert_eq!(a.filtered_achievement_indices().len(), 2);
    click(&mut a, ACH_FILTER_BASE)?; // All
    assert_eq!(a.filtered_achievement_indices().len(), 55);
    frame(&mut a)?;
    a.focus = ACH_ITEM_BASE;
    a.input(Input::Key(40))?; // Down -> item 1
    assert_eq!(a.focus, ACH_ITEM_BASE + 1);
    assert_eq!(a.ach_selected, 1);

    // 2-step safe Reset Progress with Esc cancel, then confirm + backup file verification
    frame(&mut a)?;
    click(&mut a, ACH_RESET)?;
    assert!(a.armed(&Destructive::ResetAchievements));
    assert_eq!(a.achievements.summary.base_unlocked, 2); // not cleared yet
    a.input(Input::Key(27))?; // Esc disarms instead of leaving page
    assert!(!a.armed(&Destructive::ResetAchievements));
    assert_eq!(a.page, Page::Achievements);

    confirm_click(&mut a, ACH_RESET)?;
    assert!(!a.armed(&Destructive::ResetAchievements));
    assert_eq!(a.achievements.summary.base_unlocked, 0);
    let backups: Vec<_> = fs::read_dir(root.join(format!("data/{tid}")))?
        .flatten()
        .filter(|e| {
            e.file_name()
                .to_string_lossy()
                .starts_with("achievements-backup-")
        })
        .collect();
    assert_eq!(backups.len(), 1, "Expected 1 backup JSON on reset");
    Ok(())
}

#[test]
fn settings_interface_achievements_toggle_persists_and_hides_home_trophy_badge() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.show_advanced = true;
    frame(&mut a)?;
    assert!(a.cfg.achievements.enabled);
    assert!(
        a.hits.iter().any(|h| h.node == HOME_ACHIEVEMENTS_PILL),
        "Home trophy pill should be visible when achievements are enabled"
    );

    // Toggle off from Settings -> In-Game Overlay & UI ("Achievements" row)
    a.goto(Page::Overlay);
    frame(&mut a)?;
    a.activate(row_id("enabled"), 1, None)?;
    a.flush()?;
    assert!(!saved(&a)?.achievements.enabled);

    // Return to Home: trophy badge is hidden
    a.goto(Page::Home);
    frame(&mut a)?;
    assert!(
        !a.hits.iter().any(|h| h.node == HOME_ACHIEVEMENTS_PILL),
        "Home trophy pill should be hidden when achievements are disabled"
    );

    // Toggle back on from Settings -> In-Game Overlay & UI: badge returns
    a.goto(Page::Overlay);
    frame(&mut a)?;
    a.activate(row_id("enabled"), 1, None)?;
    a.flush()?;
    assert!(saved(&a)?.achievements.enabled);

    a.goto(Page::Home);
    frame(&mut a)?;
    assert!(
        a.hits.iter().any(|h| h.node == HOME_ACHIEVEMENTS_PILL),
        "Home trophy pill should reappear once achievements are re-enabled"
    );
    Ok(())
}

struct MapHttp(larp_settings::Map<Result<Vec<u8>, String>>);

impl updater::HttpClient for MapHttp {
    fn get_bytes(&self, url: &str, _max_bytes: usize) -> Result<Vec<u8>> {
        match self.0.get(url) {
            Some(Ok(b)) => Ok(b.clone()),
            Some(Err(e)) => bail!("{e}"),
            None => bail!("404 {url}"),
        }
    }
}

fn finish_update_check(a: &mut AppState) -> Result<()> {
    while a.update_job.as_ref().is_some_and(|j| !j.is_finished()) {
        std::thread::sleep(Duration::from_millis(5));
    }
    let _ = a.poll()?;
    Ok(())
}

#[test]
fn startup_update_check_silent_offline_and_tools_overlay_controls() -> Result<()> {
    const TEST_FALLBACK_RELEASE_API: &str = "https://mirror.example/api/v1/releases";
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.show_advanced = true;
    a.version = "v0.7.0".into();
    a.smoke = false;

    a.update_fallback_api = Some(TEST_FALLBACK_RELEASE_API);

    // 1. Offline startup check fails silently into subtle status text (no scary toast).
    a.message.clear();
    a.until = 0.;
    a.http = Arc::new(MapHttp(larp_settings::Map::from([
        (updater::DEFAULT_RELEASE_API.into(), Err("offline".into())),
        (TEST_FALLBACK_RELEASE_API.into(), Err("offline".into())),
    ])));
    a.passive_update_check(None);
    finish_update_check(&mut a)?;
    assert!(a.update.is_none());
    assert!(a.message.is_empty());
    assert_eq!(a.update_status_line(), "Offline · update check unavailable");

    let release_json = br#"[{
        "tag_name": "v0.7.1",
        "draft": false,
        "prerelease": false,
        "html_url": "https://mirror.example/larp-more-better/larp-more-better/releases/tag/v0.7.1",
        "body": "Performance and auto-update fixes",
        "assets": [
            {"name": "LarpMoreBetter-v0.7.1.zip", "browser_download_url": "https://mirror.example/dl/lmb-071.zip"},
            {"name": "SHA256SUMS.txt", "browser_download_url": "https://mirror.example/dl/SHA256SUMS.txt"}
        ]
    }]"#;
    a.http = Arc::new(MapHttp(larp_settings::Map::from([
        (
            updater::DEFAULT_RELEASE_API.into(),
            Err("HTTP 403 rate limit".into()),
        ),
        (TEST_FALLBACK_RELEASE_API.into(), Ok(release_json.to_vec())),
    ])));
    a.goto(Page::PreLaunch);
    frame(&mut a)?;
    click(&mut a, UPDATE_CHECK)?;
    finish_update_check(&mut a)?;
    assert_eq!(a.update.as_ref().map(|u| u.tag.as_str()), Some("v0.7.1"));
    assert_eq!(a.update_status_line(), "Update available (v0.7.1)");

    // 3. Overlay & UI page shows Update channel + Check on startup + Skip this version.
    a.goto(Page::PreLaunch);
    frame(&mut a)?;
    click(&mut a, UPDATE_SKIP)?;
    a.flush()?;
    assert!(a.update.is_none());
    assert_eq!(saved(&a)?.updates.skipped_version, "v0.7.1");

    // Subsequent passive startup check suppresses the skipped version.
    a.passive_update_check(None);
    finish_update_check(&mut a)?;
    assert!(a.update.is_none());
    assert!(matches!(a.update_check_state, UpdateCheckState::Skipped(_)));

    // Toggle update channel -> persists to lmb.toml [updates].
    a.activate(row_id("channel"), 1, None)?;
    a.flush()?;
    assert_eq!(saved(&a)?.updates.channel, "stable");

    // Toggle check_updates off -> persists and disables startup check.
    a.activate(row_id("check_on_startup"), 1, None)?;
    a.flush()?;
    assert!(!saved(&a)?.updates.check_on_startup);
    assert!(!saved(&a)?.ui.check_updates);
    a.passive_update_check(None);
    assert!(a.update_job.is_none());
    Ok(())
}

#[test]
fn gui_update_apply_downloads_verifies_sha256_and_preserves_user_files() -> Result<()> {
    use sha2::{Digest, Sha256};
    use std::io::Write;

    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.version = "v0.7.0".into();
    fs::create_dir_all(d.path().join("saves"))?;
    fs::create_dir_all(d.path().join("bin/dlssnr"))?;
    fs::create_dir_all(d.path().join("mods"))?;
    fs::create_dir_all(d.path().join("logs"))?;
    fs::write(d.path().join("saves/slot0.sav"), b"precious-save")?;
    fs::write(d.path().join("bin/dlssnr/user.bin"), b"keep-dlssnr")?;
    fs::write(d.path().join("mods/my.asi"), b"keep-mod")?;
    fs::write(d.path().join("logs/launcher.log"), b"keep-log")?;
    let lmb_before = fs::read_to_string(d.path().join("lmb.toml"))?;

    let mut zip_buf = std::io::Cursor::new(Vec::new());
    {
        let mut zw = zip::ZipWriter::new(&mut zip_buf);
        let opts = zip::write::SimpleFileOptions::default();
        zw.start_file("LarpMoreBetter-v0.7.1/bin/version.json", opts)?;
        zw.write_all(br#"{"version":"v0.7.1"}"#)?;
        zw.start_file("LarpMoreBetter-v0.7.1/lmb.toml", opts)?;
        zw.write_all(b"OVERWRITE_ATTEMPT")?;
        zw.start_file("LarpMoreBetter-v0.7.1/saves/slot0.sav", opts)?;
        zw.write_all(b"OVERWRITE_ATTEMPT")?;
        zw.start_file("LarpMoreBetter-v0.7.1/bin/dlssnr/user.bin", opts)?;
        zw.write_all(b"OVERWRITE_ATTEMPT")?;
        zw.finish()?;
    }
    let zip_bytes = zip_buf.into_inner();
    let sha = format!("{:x}", Sha256::digest(&zip_bytes));
    let sums = format!("{sha}  LarpMoreBetter-v0.7.1.zip\n");

    a.http = Arc::new(MapHttp(larp_settings::Map::from([
        (
            "https://example.test/LarpMoreBetter-v0.7.1.zip".into(),
            Ok(zip_bytes),
        ),
        (
            "https://example.test/SHA256SUMS.txt".into(),
            Ok(sums.into_bytes()),
        ),
    ])));
    a.update = Some(updater::ReleaseInfo {
        tag: "v0.7.1".into(),
        version: "0.7.1".into(),
        notes: "Fix crash".into(),
        prerelease: false,
        html_url: None,
        asset_name: Some("LarpMoreBetter-v0.7.1.zip".into()),
        asset_url: Some("https://example.test/LarpMoreBetter-v0.7.1.zip".into()),
        asset_sha256: None,
        asset_parts: vec![],
        checksums_url: Some("https://example.test/SHA256SUMS.txt".into()),
        total_bytes: None,
        source: Some("github".into()),
    });

    frame(&mut a)?;
    click(&mut a, UPDATE_APPLY)?;
    assert!(a.task.as_ref().is_some_and(|t| t.update_progress.is_some()));
    // Paint once while update progress bar is active to validate UI packet invariants.
    frame(&mut a)?;
    finish_task(&mut a)?;

    assert!(a.update.is_none());
    assert_eq!(
        fs::read_to_string(d.path().join("bin/version.json"))?,
        r#"{"version":"v0.7.1"}"#
    );
    assert_eq!(fs::read_to_string(d.path().join("lmb.toml"))?, lmb_before);
    assert_eq!(
        fs::read(d.path().join("saves/slot0.sav"))?,
        b"precious-save"
    );
    assert_eq!(
        fs::read(d.path().join("bin/dlssnr/user.bin"))?,
        b"keep-dlssnr"
    );
    assert_eq!(fs::read(d.path().join("mods/my.asi"))?, b"keep-mod");
    Ok(())
}

#[test]
fn hdr_defaults_display_auto_edid_and_vanilla_without_clamping_zero() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.show_advanced = true;
    assert_eq!(a.cfg.display.hdr_tonemap, "vanilla");
    assert_eq!(a.cfg.display.hdr_peak_nits, 0);
    assert_eq!(a.cfg.display.hdr_paper_white, 203);
    assert_eq!(a.value_label(key("hdr_peak_nits")), "Auto (EDID)");
    assert_eq!(a.value_label(key("hdr_tonemap")), "Vanilla (Game)");
    assert_eq!(a.value_label(key("hdr_paper_white")), "203 nits");

    // Legacy "game" value also renders cleanly as Vanilla (Game).
    a.cfg.display.hdr_tonemap = "game".into();
    assert_eq!(a.value_label(key("hdr_tonemap")), "Vanilla (Game)");

    // Enable HDR, step peak up to 100 and back down to 0, save, and verify 0 persists unclamped.
    a.cfg.display.hdr_tonemap = "vanilla".into();
    a.goto(Page::Display);
    show(&mut a, "hdr")?;
    click(&mut a, row_id("hdr"))?;
    show(&mut a, "hdr_peak_nits")?;
    a.activate(row_id("hdr_peak_nits"), 1, None)?;
    assert_eq!(a.cfg.display.hdr_peak_nits, 1);
    assert_eq!(a.value_label(key("hdr_peak_nits")), "1 nits");
    a.activate(row_id("hdr_peak_nits"), -1, None)?;
    assert_eq!(a.cfg.display.hdr_peak_nits, 0);
    assert_eq!(a.value_label(key("hdr_peak_nits")), "Auto (EDID)");
    a.flush()?;
    let disk = saved(&a)?;
    assert_eq!(disk.display.hdr_peak_nits, 0);
    assert_eq!(disk.display.hdr_tonemap, "vanilla");
    assert_eq!(disk.display.hdr_paper_white, 203);
    Ok(())
}

#[test]
fn preset_and_external_overrides_persist_across_reopen_setup_and_saves() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.hw.dedicated_mib = Some(32 * 1024); // 5090 -> recommends High-End PC
    assert_eq!(a.recommended(), 4);

    // Template selection persists as a label while settings are copied into the document.
    click(&mut a, PRESET)?;
    assert_eq!(a.active_preset(), "ps5_pro");
    let mut reopened = AppState::open(d.path(), d.path().join("art"), true)?;
    reopened.release = a.release.take();
    reopened.version = a.version.clone();
    reopened.banner = None;
    reopened.hw.dedicated_mib = Some(32 * 1024);
    assert_eq!(reopened.selected(), Some(0));
    assert_eq!(reopened.active_preset(), "ps5_pro");

    // Re-entering Setup ("Change game" -> Next through Setup(2)) must NOT overwrite PS5 Pro with High-End PC.
    reopened.goto(Page::Setup(1));
    frame(&mut reopened)?;
    click(&mut reopened, NEXT)?;
    assert_eq!(reopened.page, Page::Setup(2));
    assert_eq!(reopened.focus, PRESET);
    frame(&mut reopened)?;
    click(&mut reopened, NEXT)?;
    assert_eq!(reopened.page, Page::Setup(3));
    assert_eq!(reopened.active_preset(), "ps5_pro");

    // Hand-edit [overrides] externally in lmb.toml, then edit a setting in launcher -> [overrides] MUST survive!
    let mut disk = store::load_lmb(d.path())?;
    disk.overrides
        .insert("LARP_TEXTURE_BIAS".into(), "nvidia".into());
    disk.overrides
        .insert("LARP_LIGHTING_SPLIT".into(), "1".into());
    fs::write(d.path().join("lmb.toml"), disk.document().to_toml())?;

    reopened.goto(Page::Display);
    frame(&mut reopened)?;
    show(&mut reopened, "hdr")?;
    click(&mut reopened, row_id("hdr"))?;
    reopened.flush()?;
    let after = store::load_lmb(d.path())?;
    assert!(after.display.hdr);
    assert_eq!(
        after.overrides.get("LARP_TEXTURE_BIAS").map(String::as_str),
        Some("nvidia")
    );
    assert_eq!(
        after
            .overrides
            .get("LARP_LIGHTING_SPLIT")
            .map(String::as_str),
        Some("1")
    );
    Ok(())
}

#[test]
fn gui_vsync_survives_reopen_edits_presets_and_a_slider_back_to_zero() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.goto(Page::Display);
    frame(&mut a)?;
    a.set_row(key("vsync"), "on")?;
    a.set_row(key("sync_interval"), "2")?;
    a.flush()?;
    assert_eq!(saved(&a)?.display.sync_interval, 2);
    a.set_row(key("sync_interval"), "0")?;
    a.flush()?;
    let text = fs::read_to_string(d.path().join("lmb.toml"))?;
    assert!(!text.contains("sync_interval"), "{text}");
    assert!(saved(&a)?.display.vsync);

    let mut disk = store::load_lmb(d.path())?;
    disk.edit_document(|doc| {
        doc.set("graphics", "upscaler_mode", "balanced");
        doc.set("overrides", "LARP_TEXTURE_BIAS", "nvidia");
    });
    let damaged = format!(
        "{}\n[graphics.game]\nsync_interval = \"0\"\n",
        disk.document().to_toml()
    )
    .replace("vsync = true\n", "vsync = true\nsync_interval = 0\n");
    assert!(damaged.contains("sync_interval = 0\n"));
    fs::write(d.path().join("lmb.toml"), damaged)?;

    let mut reopened = AppState::open(d.path(), d.path().join("art"), true)?;
    reopened.release = a.release.take();
    reopened.version = a.version.clone();
    reopened.banner = None;
    assert_eq!(reopened.cfg.display.sync_interval, 0);

    reopened.goto(Page::Display);
    frame(&mut reopened)?;
    show(&mut reopened, "hdr")?;
    click(&mut reopened, row_id("hdr"))?;
    reopened.flush()?;
    let text = fs::read_to_string(d.path().join("lmb.toml"))?;
    assert!(!text.contains("sync_interval"), "{text}");
    let after = saved(&reopened)?;
    assert!(after.display.vsync && after.display.hdr);
    assert_eq!(after.graphics.upscaler_mode, "balanced");
    assert_eq!(after.overrides["LARP_TEXTURE_BIAS"], "nvidia");

    reopened.save_now("PS5 Pro preset", |c| c.apply_profile("ps5-pro"))?;
    let text = fs::read_to_string(d.path().join("lmb.toml"))?;
    assert!(!text.contains("sync_interval"), "{text}");
    let after = saved(&reopened)?;
    assert!(after.display.vsync);
    assert_eq!(after.overrides["LARP_TEXTURE_BIAS"], "nvidia");
    Ok(())
}

#[test]
fn gui_save_import_replaces_fresh_prologue_save_with_backup() -> Result<()> {
    let d = tempfile::tempdir()?;
    let root = d.path().join("install");
    let mut a = app(&root)?;
    let active = root.join("data/1234ABCD/saves/0009000000000001");
    fs::create_dir_all(&active)?;
    fs::write(active.join("slot0.sav"), b"fresh-prologue")?;

    let old = d
        .path()
        .join("old-install/data/1234ABCD/saves/0009000000000001");
    fs::create_dir_all(&old)?;
    fs::write(old.join("slot0.sav"), b"chapter-5-progress")?;

    a.import_saves_from(d.path().join("old-install"))?;
    finish_task(&mut a)?;
    assert_eq!(fs::read(active.join("slot0.sav"))?, b"chapter-5-progress");
    assert!(!saves::list_backups(&root, "1234ABCD")?.is_empty());
    Ok(())
}

#[test]
fn task4_sync_interval_hdr_1nit_tonemappers_and_classic_overlay_schema() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.show_advanced = true;
    assert_eq!(a.cfg.display.sync_interval, 0);
    assert_eq!(a.cfg.display.hdr_paper_white, 203);
    assert_eq!(a.cfg.ui.perf_overlay_style, "modern");
    assert_eq!(a.cfg.ui.panel_corner, "top-right");
    assert!(a.cfg.ui.shader_toast);

    // 1. HDR 1-nit paper white stepping (203 -> 204 -> 203) and RenoDX / PsychoV choices visible.
    let tonemappers = ROWS[key("hdr_tonemap")].choices();
    for token in ["vanilla", "renodrt", "renodx", "psychov"] {
        assert!(tonemappers.iter().any(|(choice, _)| choice == token));
    }
    a.goto(Page::Display);
    frame(&mut a)?;
    show(&mut a, "hdr")?;
    click(&mut a, row_id("hdr"))?;
    a.activate(row_id("hdr_paper_white"), 1, None)?;
    assert_eq!(a.cfg.display.hdr_paper_white, 204);
    a.activate(row_id("hdr_paper_white"), -1, None)?;
    assert_eq!(a.cfg.display.hdr_paper_white, 203);
    a.set_row(key("hdr_tonemap"), "psychov")?;
    a.set_row(key("sync_interval"), "2")?;

    // 2. Classic FPS monitor style, top-center HUD corner, shader compile banner toggle.
    a.goto(Page::Overlay);
    frame(&mut a)?;
    a.set_row(key("perf_overlay_style"), "classic")?;
    a.set_row(key("panel_corner"), "top-center")?;
    a.set_row(key("shader_toast"), "off")?;

    // 3. DualSense +12 dB speaker gain and mute.
    a.goto(Page::Controls);
    frame(&mut a)?;
    a.set_row(key("ds_speaker_gain"), "12")?;
    a.set_row(key("ds_speaker"), "off")?;
    a.flush()?;

    let disk = saved(&a)?;
    assert_eq!(disk.display.sync_interval, 2);
    assert_eq!(disk.display.hdr_paper_white, 203);
    assert_eq!(disk.display.hdr_tonemap, "psychov");
    assert_eq!(disk.ui.perf_overlay_style, "classic");
    assert_eq!(disk.ui.panel_corner, "top-center");
    assert!(!disk.ui.shader_toast);
    assert_eq!(disk.controls.ds_speaker_gain, 12);
    assert!(!disk.controls.ds_speaker);

    let (env, _) = frontier::v07_env(&a.root, &disk, &frontier::Host::default())?;
    // Menu-owned settings persist via lmb.toml so F10 stays live and unlocked.
    assert!(!env.contains_key("LARP_SYNC_INTERVAL"));
    assert!(!env.contains_key("LARP_PERF_OVERLAY_STYLE"));
    assert!(!env.contains_key("LARP_PANEL_CORNER"));
    assert!(!env.contains_key("LARP_SHADER_TOAST"));
    assert!(!env.contains_key("LARP_DS_SPEAKER"));
    assert!(!env.contains_key("LARP_DS_SPEAKER_GAIN_DB"));
    Ok(())
}

#[test]
fn the_f10_menu_style_row_sits_after_the_fps_monitor_style_and_saves_classic() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    assert_eq!(a.cfg.ui.overlay_style, "modern");
    let row = ROWS[key("overlay_style")];
    assert_eq!(key("overlay_style"), key("perf_overlay_style") + 1);
    assert_eq!(row.section, Section::Overlay);
    assert_eq!(row.default(), "modern");
    assert_eq!(
        row.choices(),
        [
            ("modern".to_owned(), "Modern (v0.8)".to_owned()),
            ("classic".to_owned(), "Classic (Legacy OG)".to_owned()),
        ]
    );
    assert!(row.about.contains("original OG F10 settings menu"));
    assert!(row.about.contains("multi-language"));
    assert!(row.about.contains("Press M"));

    a.goto(Page::Overlay);
    frame(&mut a)?;
    a.set_row(key("overlay_style"), "classic")?;
    a.flush()?;
    let disk = saved(&a)?;
    assert_eq!(disk.ui.overlay_style, "classic");
    assert_eq!(row.get(&disk), "classic");
    let (env, _) = frontier::v07_env(&a.root, &disk, &frontier::Host::default())?;
    assert!(!env.contains_key("LARP_OVERLAY_STYLE"), "the launcher never locks the F10 style row");

    a.set_row(key("overlay_style"), "modern")?;
    a.flush()?;
    assert_eq!(saved(&a)?.ui.overlay_style, "modern");
    Ok(())
}

#[test]
fn recomplauncher_manifest_is_valid() -> Result<()> {
    // Verify official recomplauncher.json at workspace root (#148)
    let manifest_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../recomplauncher.json");
    let raw = fs::read(&manifest_path).context("recomplauncher.json missing at workspace root")?;
    let json: serde_json::Value = larp_settings::parse(&raw)?;
    assert_eq!(json["format"], 1);
    assert_eq!(json["repo"], "larp-more-better/larp-more-better");
    assert_eq!(json["start"]["program"][0], "larp-launcher.exe");
    assert_eq!(json["start"]["args"][0], "--play");
    assert!(json["saves"].as_array().is_some_and(|s| !s.is_empty()));
    Ok(())
}

#[test]
fn preset_import_export_custom_exe_bypass_and_portable_cache_work_end_to_end() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let local = d.path().join("local-appdata");
    a.local_app_data = Some(local.clone());

    let src_cache = a.cache_dir();
    fs::create_dir_all(&src_cache)?;
    fs::write(src_cache.join("pack.data"), vec![7u8; 4096])?;
    click(&mut a, NAV + 8)?;
    frame(&mut a)?;
    assert_eq!(a.cache_bytes, 4096);

    click(&mut a, SHADERS)?;
    frame(&mut a)?;
    click(&mut a, CACHE_PORTABLE)?;
    finish_task(&mut a)?;
    let port = frontier::portable_cache_dir(&a.root, &a.cfg);
    assert_eq!(a.cache_dir(), port);
    assert!(a.is_portable_cache());
    assert_eq!(a.cache_bytes, 4096);
    assert!(port.join("pack.data").is_file());

    click(&mut a, BACK)?;
    assert_eq!(a.page, Page::Tools);
    a.goto(Page::Graphics);
    frame(&mut a)?;
    assert_eq!(click(&mut a, PRESET_IMPORT)?, Action::PickPresetImport);
    assert_eq!(click(&mut a, PRESET_EXPORT)?, Action::None);
    let exported = fs::read_dir(d.path())?
        .filter_map(std::result::Result::ok)
        .map(|entry| entry.path())
        .find(|path| {
            path.file_name()
                .is_some_and(|name| name.to_string_lossy().starts_with("lmb-preset-"))
        })
        .context("No exported preset")?;
    assert_eq!(
        a.message,
        format!("Preset exported to {}", exported.display())
    );

    let preset_path = d.path().join("community.toml");
    fs::write(
        &preset_path,
        "
[meta]
name = 'Community'
[graphics]
upscaler = 'dlss'
ray_reconstruction = true
upscaler_mode = 'ultra-quality'
vignette = false
[raw_block]
bvh_quality = 'ultra'
",
    )?;
    a.import_preset_file(preset_path)?;
    assert_eq!(a.cfg.graphics.upscaler, "dlss-rr");
    assert_eq!(a.cfg.graphics.upscaler_mode, "ultra-quality");
    assert!(!a.cfg.graphics.vignette);
    assert_eq!(a.cfg.graphics.game["bvh_quality"], "ultra");

    let out_toml = d.path().join("exported-preset.toml");
    a.export_preset_file(out_toml.clone())?;
    let exported = fs::read_to_string(&out_toml)?;
    assert!(exported.contains("upscaler_mode = \"ultra-quality\""));
    assert!(exported.contains("bvh_quality = \"ultra\""));
    assert!(!exported.contains("cache_dir"));

    assert!(!a.cfg.launcher.allow_custom_binary);
    a.goto(Page::Tools);
    frame(&mut a)?;
    click(&mut a, ALLOW_CUSTOM_EXE)?;
    assert!(a.cfg.launcher.allow_custom_binary);
    assert!(saved(&a)?.launcher.allow_custom_binary);
    assert!(
        a.banners()
            .iter()
            .any(|b| b.text.contains("Custom larp.exe bypass"))
    );
    click(&mut a, ALLOW_CUSTOM_EXE)?;
    assert!(!a.cfg.launcher.allow_custom_binary);
    Ok(())
}

#[test]
fn settings_search_bar_filters_across_sections_by_label_key_help_and_clears() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.hw.vendor = Some(0x10de);
    a.hw.gpu = Some("NVIDIA GeForce RTX 5090".into());
    click(&mut a, NAV + 1)?; // Graphics
    assert!(!a.raw_tweaks);
    frame(&mut a)?;

    // Zero-friction direct typing starts filtering and finds rows across sections (including collapsed Advanced & Display)
    for ch in "vsync".chars() {
        a.input(Input::Char(ch))?;
    }
    assert!(a.search_focused);
    assert_eq!(a.settings_search, "vsync");
    let vsync_rows: Vec<&str> = a
        .items()
        .into_iter()
        .filter_map(|item| match item {
            Item::Row(i) => Some(ROWS[i].key),
            _ => None,
        })
        .collect();
    assert!(vsync_rows.contains(&"vsync"), "got {vsync_rows:?}");
    frame(&mut a)?;

    // Clear via × button
    click(&mut a, SETTINGS_SEARCH_CLEAR)?;
    assert!(a.settings_search.is_empty());
    assert!(!a.search_focused);

    // Ctrl+F focuses search and filters by description/key inside collapsed Advanced
    a.input(Input::Search)?;
    assert!(a.search_focused);
    for ch in "stream_budget".chars() {
        a.input(Input::Char(ch))?;
    }
    let budget_rows: Vec<&str> = a
        .items()
        .into_iter()
        .filter_map(|item| match item {
            Item::Row(i) => Some(ROWS[i].key),
            _ => None,
        })
        .collect();
    assert_eq!(budget_rows, vec!["stream_budget"]);

    // Esc clears filter and unfocuses search without leaving Graphics
    a.input(Input::Key(27))?;
    assert_eq!(a.page, Page::Graphics);
    assert!(a.settings_search.is_empty());
    assert!(!a.search_focused);

    // Search by help text matches water_disturber_order (LARP_WATER_DISTURBER_ORDER)
    a.input(Input::Search)?;
    for ch in "water disturber".chars() {
        a.input(Input::Char(ch))?;
    }
    assert!(a.items().contains(&Item::Row(key("water_disturber_order"))));
    Ok(())
}

#[test]
fn gui_update_rollback_button_restores_previous_version_and_lmb_toml() -> Result<()> {
    use sha2::{Digest, Sha256};
    use std::io::Write;

    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    fs::create_dir_all(d.path().join("bin"))?;
    fs::write(
        d.path().join("bin/version.json"),
        br#"{"version":"v0.7.0"}"#,
    )?;
    fs::write(d.path().join("bin/larp.exe"), b"old-engine-bytes")?;
    let lmb_before = fs::read_to_string(d.path().join("lmb.toml"))?;

    let mut zip_buf = std::io::Cursor::new(Vec::new());
    {
        let mut zw = zip::ZipWriter::new(&mut zip_buf);
        let opts = zip::write::SimpleFileOptions::default();
        zw.start_file("LarpMoreBetter-v0.7.1/bin/version.json", opts)?;
        zw.write_all(br#"{"version":"v0.7.1"}"#)?;
        zw.start_file("LarpMoreBetter-v0.7.1/bin/larp.exe", opts)?;
        zw.write_all(b"new-engine-bytes")?;
        zw.finish()?;
    }
    let zip_bytes = zip_buf.into_inner();
    let sha = format!("{:x}", Sha256::digest(&zip_bytes));
    let sums = format!("{sha}  LarpMoreBetter-v0.7.1.zip\n");

    a.http = Arc::new(MapHttp(larp_settings::Map::from([
        (
            "https://example.test/LarpMoreBetter-v0.7.1.zip".into(),
            Ok(zip_bytes),
        ),
        (
            "https://example.test/SHA256SUMS.txt".into(),
            Ok(sums.into_bytes()),
        ),
    ])));
    a.update = Some(updater::ReleaseInfo {
        tag: "v0.7.1".into(),
        version: "0.7.1".into(),
        notes: "Test release".into(),
        prerelease: false,
        html_url: None,
        asset_name: Some("LarpMoreBetter-v0.7.1.zip".into()),
        asset_url: Some("https://example.test/LarpMoreBetter-v0.7.1.zip".into()),
        asset_sha256: None,
        asset_parts: vec![],
        checksums_url: Some("https://example.test/SHA256SUMS.txt".into()),
        total_bytes: None,
        source: Some("github".into()),
    });

    frame(&mut a)?;
    click(&mut a, UPDATE_APPLY)?;
    finish_task(&mut a)?;
    assert_eq!(
        fs::read(d.path().join("bin/larp.exe"))?,
        b"new-engine-bytes"
    );
    assert!(a.rollback.is_some());

    // Change a setting post-update, then click Roll back on Overlay page.
    a.save_now("Post-update tweak", |c| {
        c.display.sync_interval = 3;
        Ok(())
    })?;
    a.goto(Page::PreLaunch);
    frame(&mut a)?;
    click(&mut a, UPDATE_ROLLBACK)?;
    a.input(Input::Key(27))?;
    assert!(a.confirm.is_none() && !a.busy() && a.page == Page::PreLaunch);
    assert!(a.rollback.is_some());
    confirm_click(&mut a, UPDATE_ROLLBACK)?;
    finish_task(&mut a)?;

    assert!(a.rollback.is_none());
    assert_eq!(
        fs::read(d.path().join("bin/larp.exe"))?,
        b"old-engine-bytes"
    );
    assert_eq!(
        fs::read_to_string(d.path().join("bin/version.json"))?,
        r#"{"version":"v0.7.0"}"#
    );
    assert_eq!(fs::read_to_string(d.path().join("lmb.toml"))?, lmb_before);
    assert_eq!(a.cfg.display.sync_interval, 0);
    Ok(())
}

#[test]
fn large_pages_ui_renders_active_button_and_post_uac_states() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;

    // Unknown status: no button clutter on Experimental or Tools.
    a.large_pages = large_pages::LargePageStatus::Unknown;
    for page in [Page::Experimental, Page::Tools] {
        a.goto(page);
        frame(&mut a)?;
        assert!(
            !a.hits.iter().any(|h| h.node == LARGE_PAGES),
            "Unknown status must not render LARGE_PAGES button on {page:?}"
        );
    }

    // Available status: subtle active status, no button.
    a.large_pages = large_pages::LargePageStatus::Available;
    for page in [Page::Experimental, Page::Tools] {
        a.goto(page);
        frame(&mut a)?;
        assert!(
            !a.hits.iter().any(|h| h.node == LARGE_PAGES),
            "Available status must not render LARGE_PAGES button on {page:?}"
        );
    }

    // NeedsPrivilege status: button is rendered and hit-testable on Experimental and Tools.
    a.large_pages = large_pages::LargePageStatus::NeedsPrivilege;
    for page in [Page::Experimental, Page::Tools] {
        a.goto(page);
        frame(&mut a)?;
        assert!(
            a.hits.iter().any(|h| h.node == LARGE_PAGES),
            "NeedsPrivilege must render LARGE_PAGES button on {page:?}"
        );
    }

    // UAC canceled: keeps button visible and shows canceled notice.
    a.large_pages_note = Some(LargePageNotice::Canceled);
    a.goto(Page::Experimental);
    frame(&mut a)?;
    assert!(a.hits.iter().any(|h| h.node == LARGE_PAGES));

    // UAC succeeded (standard user): hides button and displays sign-out/reboot notice.
    a.large_pages_note = Some(LargePageNotice::EnabledNeedsSignOut);
    for page in [Page::Experimental, Page::Tools] {
        a.goto(page);
        frame(&mut a)?;
        assert!(
            !a.hits.iter().any(|h| h.node == LARGE_PAGES),
            "EnabledNeedsSignOut must replace button with sign-out notice on {page:?}"
        );
    }

    // UAC-filtered local Administrator token: shows non-looping grant button before grant,
    // then replaces it with GrantedRebootAndRunAsAdmin after grant.
    a.large_pages = large_pages::LargePageStatus::FilteredAdminToken;
    a.large_pages_note = None;
    for page in [Page::Experimental, Page::Tools] {
        a.goto(page);
        frame(&mut a)?;
        assert!(
            a.hits.iter().any(|h| h.node == LARGE_PAGES),
            "FilteredAdminToken must render Grant button before grant on {page:?}"
        );
    }
    a.large_pages_note = Some(LargePageNotice::GrantedRebootAndRunAsAdmin);
    for page in [Page::Experimental, Page::Tools] {
        a.goto(page);
        frame(&mut a)?;
        assert!(
            !a.hits.iter().any(|h| h.node == LARGE_PAGES),
            "GrantedRebootAndRunAsAdmin must replace button with non-looping admin notice on {page:?}"
        );
    }
    Ok(())
}

#[test]
fn fps_cap_slider_supports_expanded_hit_area_drag_and_clamping() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.goto(Page::Display);
    frame(&mut a)?;
    show(&mut a, "frame_rate")?;
    let rate_idx = key("frame_rate");
    let rate_id = ROW + rate_idx as u32;
    let track = a
        .hits
        .iter()
        .find(|h| h.node == rate_id && h.part == Part::SliderTrack)
        .unwrap()
        .rect;
    assert!(track.h >= 30.0, "expected expanded slider hit height, got {}", track.h);

    // Press off-center vertically inside expanded target (outside legacy 6px strip).
    let start_y = track.y + 4.0;
    a.input(Input::Down(track.x + track.w * 0.5, start_y))?;
    assert_eq!(a.cfg.display.frame_rate, 500);

    // Drag vertically far outside the track bounds to 144 fps.
    a.input(Input::Move(track.x + track.w * 0.144, start_y - 60.0))?;
    assert_eq!(a.cfg.display.frame_rate, 144);

    // Drag past left edge and release -> clamps to 0.
    a.input(Input::Move(track.x - 100.0, start_y + 80.0))?;
    assert_eq!(a.cfg.display.frame_rate, 0);
    a.input(Input::Up(track.x - 100.0, start_y + 80.0))?;
    assert_eq!(a.cfg.display.frame_rate, 0);

    // Grab knob overhang at 0 and drag past right edge -> clamps to 1000.
    frame(&mut a)?;
    let knob = a
        .hits
        .iter()
        .find(|h| h.node == rate_id && h.part == Part::SliderKnob)
        .unwrap()
        .rect;
    a.input(Input::Down(knob.x + 2.0, knob.y + 2.0))?;
    a.input(Input::Move(track.right() + 100.0, knob.y + 90.0))?;
    assert_eq!(a.cfg.display.frame_rate, 1000);
    a.input(Input::Up(track.right() + 100.0, knob.y + 90.0))?;
    assert_eq!(a.cfg.display.frame_rate, 1000);
    Ok(())
}

#[test]
fn fps_cap_slider_releases_on_capture_loss_before_hover_or_next_click() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.goto(Page::Display);
    frame(&mut a)?;
    show(&mut a, "frame_rate")?;
    let track = a
        .hits
        .iter()
        .find(|h| h.node == row_id("frame_rate") && h.part == Part::SliderTrack)
        .unwrap()
        .rect;
    let y = track.y + track.h * 0.5;
    a.input(Input::Down(track.x + track.w * 0.5, y))?;
    assert_eq!(a.cfg.display.frame_rate, 500);
    a.clear_pointer(false);
    a.input(Input::Move(track.x + track.w * 0.25, y))?;
    assert_eq!(a.cfg.display.frame_rate, 500);
    click(&mut a, NAV)?;
    assert_eq!(a.page, Page::Home);
    assert_eq!(a.cfg.display.frame_rate, 500);
    Ok(())
}

#[test]
fn wine_skips_heap_action_and_allows_play_without_blocking() -> Result<()> {
    let _wine = nv_heap::override_wine_for_test(true);
    let d = tempfile::tempdir()?;
    let mut a = fixture(d.path(), None, d.path().join("art"))?;
    a.hw.vendor = Some(0x10de);
    a.hw.dedicated_mib = Some(24 * 1024);
    assert_eq!(a.activate(HEAP, 1, None)?, Action::None);
    assert_eq!(a.heap_status, nv_heap::WINE_SKIP_STATUS);
    assert!(a.task.is_none());
    a.first_steam = false;
    a.goto(Page::Setup(3));
    assert_eq!(a.activate(PLAY, 1, None)?, Action::Play);
    Ok(())
}

#[test]
fn shipped_preset_stamps_survive_upgrade_and_personal_edits() -> Result<()> {
    for version in ["v0.8.0", "v0.8.1"] {
        for (name, label) in [
            ("ps5_pro", "PS5 Pro"),
            ("series_x", "Series X"),
            ("series_s", "Series S"),
            ("low_spec_8gb", "Low-Spec 8GB"),
            ("high_end_pc", "High-End PC"),
        ] {
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures")
                .join(version)
                .join(format!("{name}.toml"));
            let text = fs::read_to_string(path)?;
            let original = LmbDoc::parse(&text);
            let stored = original
                .get("meta", "launcher_preset_settings")
                .unwrap()
                .as_str()
                .unwrap();
            let computed = match version {
                "v0.8.0" => preset_library::legacy_v080_settings_fingerprint(&original),
                _ => preset_library::legacy_v081_settings_fingerprint(&original),
            };
            assert_eq!(computed, stored, "{version} {name}");

            let d = tempfile::tempdir()?;
            let mut a = fixture(d.path(), None, d.path().join("art"))?;
            a.hw.dedicated_mib = Some(16 * 1024);
            let config = d.path().join("lmb.toml");
            fs::write(&config, &text)?;
            a.reload_cfg();
            assert_eq!(a.preset_label(), label, "{version} before migration");
            assert_eq!(fs::read_to_string(&config)?, text);

            ship(&mut a, "v0.8.2", None, None);
            let disk = LmbDoc::parse(&fs::read_to_string(&config)?);
            let current = preset_library::settings_fingerprint(&disk);
            assert_ne!(stored, current);
            assert_eq!(
                disk.get("meta", "launcher_preset_settings")
                    .and_then(|v| v.as_str()),
                Some(current.as_str()),
                "{version} {name}"
            );
            if version == "v0.8.0" && name == "low_spec_8gb" {
                assert_eq!(
                    original.get("graphics", "ui_half").unwrap().as_str(),
                    Some("half")
                );
                assert_eq!(
                    disk.get("graphics", "ui_half").unwrap().as_str(),
                    Some("default")
                );
            }
            assert_eq!(a.preset_label(), label, "{version} after migration");

            a.set_row(key("gamma"), "22")?;
            a.set_row(key("prompts"), "xbox")?;
            a.flush()?;
            a.reload_cfg();
            assert_eq!(a.cfg.controls.prompts, "xbox");
            assert_eq!(a.preset_label(), label, "{version} personal edits");

            a.set_row(key("upscaler_mode"), "perf")?;
            a.flush()?;
            a.reload_cfg();
            assert_eq!(
                a.preset_label(),
                format!("{label} (modified)"),
                "{version} quality edit"
            );
        }
    }
    Ok(())
}

#[test]
fn low_spec_v080_via_v081_to_v082_preserves_preset_label() -> Result<()> {
    const V080_LOW_SPEC_STAMP: &str =
        "d9ff72afad05afc95b4bdcb928498273ffb187f735e7b3f8917f589bedb2c0f7";
    let mut doc = LmbDoc::parse(include_str!(
        "../../tests/fixtures/v0.8.0/low_spec_8gb.toml"
    ));
    assert_eq!(
        doc.get("meta", "launcher_preset_settings")
            .and_then(|v| v.as_str()),
        Some(V080_LOW_SPEC_STAMP)
    );
    // Simulate v0.8.1 migrating ui_half = "half" -> "default" without updating the v0.8.0 stamp.
    larp_settings_core::toml::migrate_in_place(&mut doc);
    assert_eq!(
        doc.get("graphics", "ui_half").and_then(|v| v.as_str()),
        Some("default")
    );
    assert_eq!(
        doc.get("meta", "launcher_preset_settings")
            .and_then(|v| v.as_str()),
        Some(V080_LOW_SPEC_STAMP)
    );
    assert_ne!(
        preset_library::legacy_v080_settings_fingerprint(&doc),
        V080_LOW_SPEC_STAMP
    );
    assert_ne!(
        preset_library::legacy_v081_settings_fingerprint(&doc),
        V080_LOW_SPEC_STAMP
    );
    assert_eq!(
        preset_library::preset_stamp(&doc),
        preset_library::PresetStamp::Legacy
    );

    let d = tempfile::tempdir()?;
    let mut a = fixture(d.path(), None, d.path().join("art"))?;
    a.hw.dedicated_mib = Some(8 * 1024);
    let config = d.path().join("lmb.toml");
    let v081_text = doc.to_toml();
    fs::write(&config, &v081_text)?;

    a.reload_cfg();
    assert_eq!(a.active_preset(), "low_spec_8gb");
    assert_eq!(a.preset_label(), "Low-Spec 8GB");
    assert_eq!(fs::read_to_string(&config)?, v081_text);

    ship(&mut a, "v0.8.2", None, None);
    let disk = LmbDoc::parse(&fs::read_to_string(&config)?);
    let current = preset_library::settings_fingerprint(&disk);
    assert_ne!(current, V080_LOW_SPEC_STAMP);
    assert_eq!(
        disk.get("meta", "launcher_preset_settings")
            .and_then(|v| v.as_str()),
        Some(current.as_str())
    );
    assert_eq!(a.active_preset(), "low_spec_8gb");
    assert_eq!(a.preset_label(), "Low-Spec 8GB");

    a.set_row(key("gamma"), "22")?;
    a.set_row(key("prompts"), "xbox")?;
    a.flush()?;
    a.reload_cfg();
    assert_eq!(a.preset_label(), "Low-Spec 8GB");

    a.set_row(key("upscaler_mode"), "perf")?;
    a.flush()?;
    a.reload_cfg();
    assert_eq!(a.preset_label(), "Low-Spec 8GB (modified)");

    // Editing ui_half to "off" or changing a quality setting still fails the legacy stamp.
    let mut ui_off = doc.clone();
    ui_off.set("graphics", "ui_half", "off");
    assert_eq!(
        preset_library::preset_stamp(&ui_off),
        preset_library::PresetStamp::Modified
    );
    let mut quality_edited = doc.clone();
    quality_edited.set("graphics", "upscaler_mode", "perf");
    assert_eq!(
        preset_library::preset_stamp(&quality_edited),
        preset_library::PresetStamp::Modified
    );
    Ok(())
}

#[test]
fn stale_or_missing_legacy_stamp_does_not_override_quality_edits() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = fixture(d.path(), None, d.path().join("art"))?;
    let mut doc = LmbDoc::parse(include_str!(
        "../../tests/fixtures/v0.8.0/low_spec_8gb.toml"
    ));
    doc.set("graphics", "upscaler_mode", "perf");
    let config = d.path().join("lmb.toml");
    fs::write(&config, doc.to_toml())?;
    ship(&mut a, "v0.8.2", None, None);
    assert_eq!(a.preset_label(), "Low-Spec 8GB (modified)");
    assert_eq!(
        saved(&a)?
            .document()
            .get("meta", "launcher_preset_settings"),
        doc.get("meta", "launcher_preset_settings")
    );
    doc.remove("meta", "launcher_preset_settings");
    fs::write(&config, doc.to_toml())?;
    a.reload_cfg();
    assert_eq!(a.preset_label(), "Low-Spec 8GB (modified)");
    Ok(())
}

#[test]
fn preset_label_keeps_personal_edits_and_marks_quality_edits_modified() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.hw.dedicated_mib = Some(16 * 1024);
    a.preset(0)?; // PS5 Pro
    assert_eq!(a.active_preset(), "ps5_pro");
    assert_eq!(a.preset_label(), "PS5 Pro");
    assert_eq!(a.selected(), Some(0));
    assert_eq!(a.modified_base_index(), None);

    // Personal edits (gamma, controller icons, card_budget) must not drop PS5 Pro label.
    a.set_row(key("gamma"), "22")?;
    a.set_row(key("prompts"), "xbox")?;
    a.set_row(key("card_budget"), "8192")?;
    assert_eq!(a.active_preset(), "ps5_pro");
    assert_eq!(a.preset_label(), "PS5 Pro");
    assert_eq!(a.selected(), Some(0));

    // Editing a quality key retains "PS5 Pro (modified)" and marks its base card.
    a.set_row(key("upscaler_mode"), "quality")?;
    assert_eq!(a.active_preset(), "Custom");
    assert_eq!(a.preset_label(), "PS5 Pro (modified)");
    assert_eq!(a.value_label(key("profile")), "PS5 Pro (modified)");
    assert_eq!(a.selected(), None);
    assert_eq!(a.modified_base_index(), Some(0));
    a.flush()?;
    a.reload_cfg();
    assert_eq!(a.preset_label(), "PS5 Pro (modified)");
    assert_eq!(a.modified_base_index(), Some(0));
    Ok(())
}

#[test]
fn cache_picker_replaces_overrides_and_only_moves_into_empty_folders() -> Result<()> {
    for populated in [false, true] {
        let d = tempfile::tempdir()?;
        let mut a = app(d.path())?;
        let src = d.path().join("old shaders");
        let dst = d.path().join("new shaders");
        pack(&src)?;
        fs::create_dir(&dst)?;
        if populated {
            fs::write(dst.join("pack.data"), b"keep")?;
        }
        a.save_now("Override", |cfg| {
            cfg.overrides
                .insert("Larp_Cache_Dir".into(), src.display().to_string());
            cfg.overrides.insert("LARP_KEEP".into(), "1".into());
            Ok(())
        })?;
        a.load_config();
        assert_eq!(a.cache_dir(), src);
        a.choose_cache_dir(dst.clone())?;
        assert_eq!(a.task.is_some(), !populated);
        finish_task(&mut a)?;
        assert_eq!(src.join("pack.data").exists(), populated);
        let expected: &[u8] = if populated { b"keep" } else { b"cached" };
        assert_eq!(fs::read(dst.join("pack.data"))?, expected);
        assert_eq!(a.cache_bytes, expected.len() as u64);
        let cfg = saved(&a)?;
        assert_eq!(cfg.overrides.len(), 1);
        assert_eq!(cfg.overrides["LARP_KEEP"], "1");
        assert_eq!(Path::new(&cfg.meta.cache_dir), dst);
        assert_eq!(a.cache_dir(), dst);
        let (vars, _) = frontier::v07_env(&a.root, &cfg, &frontier::Host::default())?;
        assert_eq!(Path::new(&vars["LARP_CACHE_DIR"]), dst);
    }
    Ok(())
}

fn assert_cache_switch_without_move(a: &mut AppState, src: &Path, dst: &Path) -> Result<()> {
    a.save_now("Override", |cfg| {
        cfg.overrides
            .insert("larp_cache_dir".into(), src.display().to_string());
        Ok(())
    })?;
    a.choose_cache_dir(dst.to_owned())?;
    assert!(a.task.is_none());
    assert!(
        a.message.contains("old cache left in place"),
        "{}",
        a.message
    );
    let cfg = saved(a)?;
    assert!(cfg.overrides.is_empty());
    assert_eq!(Path::new(&cfg.meta.cache_dir), dst);
    assert_eq!(a.cache_dir(), dst);
    assert_eq!(fs::read(src.join("pack.data"))?, b"cached");
    assert!(fs::read_dir(dst)?.next().is_none());
    Ok(())
}

#[test]
fn switching_from_a_mixed_folder_leaves_all_files_in_place() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let src = d.path().join("shared");
    let dst = d.path().join("new");
    pack(&src)?;
    fs::write(src.join("notes.txt"), b"personal")?;
    fs::create_dir(&dst)?;
    assert_cache_switch_without_move(&mut a, &src, &dst)?;
    assert_eq!(fs::read(src.join("notes.txt"))?, b"personal");
    Ok(())
}

#[test]
fn cache_picker_accepts_excluded_and_overlapping_paths_without_moving() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    for (from, to) in [
        ("first", "Cache"),
        ("Cache/second", "other"),
        ("cache-v07", "cache-v07/nested"),
    ] {
        let src = d.path().join(from);
        let dst = d.path().join(to);
        pack(&src)?;
        fs::create_dir_all(&dst)?;
        assert_cache_switch_without_move(&mut a, &src, &dst)?;
    }
    Ok(())
}

#[cfg(unix)]
#[test]
fn cache_picker_saves_writable_destination_under_read_only_parent() -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let src = d.path().join("old");
    let parent = d.path().join("drive");
    let dst = parent.join("LarpCache");
    pack(&src)?;
    fs::create_dir_all(&dst)?;
    let original = parent.metadata()?.permissions();
    fs::set_permissions(&parent, fs::Permissions::from_mode(0o555))?;
    fs::write(dst.join("probe"), b"writable")?;
    fs::remove_file(dst.join("probe"))?;
    let result = assert_cache_switch_without_move(&mut a, &src, &dst);
    fs::set_permissions(&parent, original)?;
    result?;
    assert_eq!(fs::read_dir(parent)?.count(), 1);
    Ok(())
}

#[cfg(unix)]
#[test]
fn cache_picker_accepts_a_directory_link_without_moving() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let src = d.path().join("old");
    let dst = d.path().join("link");
    let target = d.path().join("target-dir");
    pack(&src)?;
    fs::create_dir(&target)?;
    std::os::unix::fs::symlink(&target, &dst)?;
    assert_cache_switch_without_move(&mut a, &src, &dst)?;
    assert!(dst.is_symlink());
    Ok(())
}

#[test]
fn portable_and_reset_replace_cache_overrides_even_at_the_same_path() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let default = a.cache_dir();
    let port = frontier::portable_cache_dir(&a.root, &a.cfg);
    a.cfg
        .overrides
        .insert(" Larp_CACHE_Dir ".into(), port.display().to_string());
    a.use_portable_cache()?;
    assert!(a.cfg.overrides.is_empty());
    assert!(a.is_portable_cache());
    assert_eq!(Path::new(&saved(&a)?.meta.cache_dir), port);

    for inherited in [false, true] {
        let mut host = frontier::Host::default();
        host.local = a.local_app_data.clone();
        if inherited {
            let parent = d.path().join("parent");
            host.inherited
                .insert("LARP_CACHE_DIR".into(), parent.display().to_string());
            a.inherited_cache_dir = Some(parent);
        }
        a.save_now("Override", |cfg| {
            cfg.overrides
                .insert("larp_cache_dir".into(), port.display().to_string());
            Ok(())
        })?;
        a.activate(CACHE_RESET, 1, None)?;
        let cfg = saved(&a)?;
        assert!(cfg.overrides.is_empty());
        if inherited {
            assert_eq!(Path::new(&cfg.meta.cache_dir), default);
        } else {
            assert!(cfg.meta.cache_dir.is_empty());
        }
        assert_eq!(a.cache_dir(), default);
        let (vars, _) = frontier::v07_env(&a.root, &cfg, &host)?;
        assert_eq!(Path::new(&vars["LARP_CACHE_DIR"]), a.cache_dir());
    }
    Ok(())
}

#[test]
fn read_only_cache_actions_explain_why_they_failed() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.release = None;
    for id in [CACHE_PICK, CACHE_PORTABLE, CACHE_RESET] {
        assert_eq!(
            a.activate(id, 1, None).unwrap_err().to_string(),
            "Read only"
        );
    }
    Ok(())
}

fn cold_install(root: &Path) -> Result<AppState> {
    let mut a = app(root)?;
    ship(&mut a, "v0.8.2", Some("v082"), Some(HASH_A));
    a.smoke = false;
    a.preset(0)?;
    a.save_now("Legacy full prewarm", |c| {
        c.graphics.prewarm_tier = "full".into();
        c.meta.smart_prewarm_offered = false;
        Ok(())
    })?;
    a.flush()?;
    a.goto(Page::Home);
    frame(&mut a)?;
    Ok(a)
}

#[test]
fn smart_prewarm_offer_saves_each_choice_before_play_and_never_repeats() -> Result<()> {
    for choice in [USE_SMART, KEEP_FULL] {
        let d = tempfile::tempdir()?;
        let mut a = cold_install(d.path())?;
        let stamp = preset_library::settings_fingerprint(&a.settings);
        assert_eq!(click(&mut a, PLAY)?, Action::None);
        assert!(a.smart_offer);
        assert_eq!(a.focus, KEEP_FULL);
        assert!(!saved(&a)?.meta.smart_prewarm_offered);
        for (w, h) in [(1280, 800), (1024, 680)] {
            a.paint(OutputSpec::new(w, h, 1))?;
            a.soft_publish();
            assert_eq!(
                a.hits.iter().map(|h| h.node).collect::<Vec<_>>(),
                [USE_SMART, KEEP_FULL]
            );
            for hit in a.hits.iter() {
                let x = hit.rect.x + hit.rect.w / 2.;
                let y = hit.rect.y + hit.rect.h / 2.;
                assert_eq!(
                    a.hits.test(x, y, a.displayed, a.mask).unwrap().node,
                    hit.node
                );
            }
        }
        assert_eq!(click(&mut a, choice)?, Action::Play);
        assert!(!a.smart_offer);
        let cfg = saved(&a)?;
        assert!(cfg.meta.smart_prewarm_offered);
        let tier = if choice == USE_SMART { "smart" } else { "full" };
        assert_eq!(cfg.graphics.prewarm_tier, tier);
        assert_eq!(
            cfg.document()
                .get("graphics", "prewarm_tier")
                .and_then(|v| v.as_str()),
            Some(tier)
        );
        assert_eq!(preset_library::settings_fingerprint(&cfg.document()), stamp);
        assert_eq!(
            preset_library::preset_stamp(&cfg.document()),
            preset_library::PresetStamp::Current
        );
        let (vars, _) = frontier::v07_env(&a.root, &cfg, &frontier::Host::default())?;
        assert_eq!(
            vars.get("LARP_PREWARM_TIER").map(String::as_str),
            (choice == USE_SMART).then_some("smart")
        );
        a.reload_cfg();
        assert_eq!(a.activate(PLAY, 1, None)?, Action::Play);
        assert!(!a.smart_offer);
    }
    Ok(())
}

#[test]
fn smart_prewarm_offer_supports_keyboard_and_gamepad_and_blocks_background_actions() -> Result<()> {
    for (navigate, choose, tier) in [
        (Input::Key(9), Input::Key(27), "full"),
        (Input::Pad(4), Input::Pad(8192), "full"),
        (Input::Pad(4), Input::Pad(4096), "smart"),
        (Input::Key(37), Input::Key(13), "smart"),
    ] {
        let d = tempfile::tempdir()?;
        let mut a = cold_install(d.path())?;
        assert_eq!(a.input(Input::Key(13))?, Action::None);
        frame(&mut a)?;
        a.input(Input::Search)?;
        a.input(Input::Pad(512))?;
        assert_eq!(a.page, Page::Home);
        a.input(navigate)?;
        assert_eq!(a.focus, USE_SMART);
        assert_eq!(a.input(choose)?, Action::Play);
        let cfg = saved(&a)?;
        assert_eq!(cfg.graphics.prewarm_tier, tier);
        assert!(cfg.meta.smart_prewarm_offered);
    }
    Ok(())
}

#[test]
fn smart_prewarm_offer_does_not_repeat_after_a_failed_save() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = cold_install(d.path())?;
    assert_eq!(click(&mut a, PLAY)?, Action::None);
    let lock = core::lock(d.path(), ".launcher-start.lock")?;
    assert!(a.activate(USE_SMART, 1, None).is_err());
    drop(lock);
    assert!(!a.smart_offer && !a.cfg.meta.smart_prewarm_offered);
    assert_eq!(saved(&a)?.graphics.prewarm_tier, "full");
    assert_eq!(a.activate(PLAY, 1, None)?, Action::Play);
    assert!(!a.smart_offer);
    Ok(())
}

#[test]
fn smart_prewarm_offer_allows_play_with_read_only_settings() -> Result<()> {
    for choice in [USE_SMART, KEEP_FULL, 0] {
        let d = tempfile::tempdir()?;
        let mut a = cold_install(d.path())?;
        let path = d.path().join("lmb.toml");
        let before = fs::read(&path)?;
        let original = path.metadata()?.permissions();
        let mut read_only = original.clone();
        read_only.set_readonly(true);
        fs::set_permissions(&path, read_only)?;

        assert_eq!(click(&mut a, PLAY)?, Action::None);
        assert!(a.smart_offer);
        frame(&mut a)?;
        let answer = if choice == 0 {
            a.input(Input::Key(27))
        } else {
            click(&mut a, choice)
        };
        assert!(answer.is_err() && a.save_error.is_some());
        assert!(!a.smart_offer && !a.cfg.meta.smart_prewarm_offered);
        assert_eq!(a.cfg.graphics.prewarm_tier, "full");
        frame(&mut a)?;
        assert_eq!(click(&mut a, PLAY)?, Action::Play);
        assert!(!a.smart_offer);
        assert_eq!(fs::read(&path)?, before);
        fs::set_permissions(&path, original)?;
    }
    Ok(())
}

#[test]
fn smart_prewarm_offer_skips_warm_smoke_overridden_and_manual_choices() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = cold_install(d.path())?;
    a.smoke = true;
    assert_eq!(a.activate(PLAY, 1, None)?, Action::Play);
    a.smoke = false;
    a.cache_bytes = 10;
    assert_eq!(a.activate(PLAY, 1, None)?, Action::Play);
    a.cache_bytes = 0;
    pack(&a.cache_dir())?;
    assert_eq!(a.activate(PLAY, 1, None)?, Action::Play);
    fs::remove_file(a.cache_dir().join("pack.data"))?;
    a.cfg
        .overrides
        .insert("LARP_PREWARM_TIER".into(), "fast".into());
    assert_eq!(a.activate(PLAY, 1, None)?, Action::Play);
    a.cfg.overrides.remove("LARP_PREWARM_TIER");
    for tier in ["smart", "essential", "fast", "off"] {
        a.cfg.graphics.prewarm_tier = tier.into();
        assert_eq!(a.activate(PLAY, 1, None)?, Action::Play);
    }
    assert!(!a.cfg.meta.smart_prewarm_offered);
    a.reload_cfg();
    a.goto(Page::Shader);
    a.activate(row_id("prewarm_tier"), 1, None)?;
    a.activate(row_id("prewarm_tier"), -1, None)?;
    a.flush()?;
    assert_eq!(saved(&a)?.graphics.prewarm_tier, "full");
    assert!(saved(&a)?.meta.smart_prewarm_offered);
    a.goto(Page::Home);
    assert_eq!(a.activate(PLAY, 1, None)?, Action::Play);
    Ok(())
}

#[test]
fn shader_page_controls_persist_without_changing_the_preset() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.preset(0)?;
    a.flush()?;
    let stamp = preset_library::settings_fingerprint(&a.settings);
    let host = frontier::Host::default();
    let (mut baseline, _) = frontier::v07_env(&a.root, &saved(&a)?, &host)?;
    assert_eq!(
        baseline.remove("LARP_PREWARM_TIER").as_deref(),
        Some("smart")
    );
    assert!(!baseline.contains_key("LARP_PIPELINE_WORKERS"));
    a.goto(Page::Shader);
    let prewarm = rows::index("prewarm_tier");
    assert_eq!(a.value_label(prewarm), "Smart (Recommended)");
    for (tier, speed) in [
        ("essential", "max"),
        ("fast", "high"),
        ("off", "low"),
        ("full", "auto"),
        ("smart", "auto"),
    ] {
        for (w, h) in [(1280, 800), (1024, 680)] {
            a.paint(OutputSpec::new(w, h, 1))?;
            a.soft_publish();
            for id in [row_id("prewarm_tier"), row_id("compile_speed")] {
                assert!(parts(&a, id).contains(&Part::StepRight));
                for hit in a.hits.iter().filter(|hit| hit.node == id) {
                    let x = hit.rect.x + hit.rect.w * 0.5;
                    let y = hit.rect.y + hit.rect.h * 0.5;
                    let got = a.hits.test(x, y, a.displayed, a.mask).unwrap();
                    assert_eq!((got.node, got.part), (id, hit.part));
                }
            }
        }
        click(&mut a, row_id("prewarm_tier"))?;
        if tier == "smart" {
            assert_eq!(a.value_label(prewarm), "Smart (Recommended)");
        } else {
            click(&mut a, row_id("compile_speed"))?;
        }
        a.flush()?;
        let cfg = saved(&a)?;
        assert_eq!(cfg.graphics.prewarm_tier, tier);
        assert_eq!(cfg.graphics.compile_speed, speed);
        assert_eq!(preset_library::settings_fingerprint(&cfg.document()), stamp);
        assert_eq!(
            preset_library::preset_stamp(&cfg.document()),
            preset_library::PresetStamp::Current
        );
        let (mut vars, _) = frontier::v07_env(&a.root, &cfg, &host)?;
        assert_eq!(
            vars.remove("LARP_PREWARM_TIER").as_deref(),
            (tier == "smart").then_some("smart")
        );
        assert_eq!(
            vars.remove("LARP_PIPELINE_WORKERS").as_deref(),
            (speed != "auto").then_some(speed)
        );
        assert_eq!(vars, baseline);
    }
    Ok(())
}

#[test]
fn cache_dir_ui_matches_v07_env_for_inherited_parent_cache() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let parent = d.path().join("env-cache");
    a.inherited_cache_dir = Some(parent.clone());
    let mut host = frontier::Host::default();
    host.local = a.local_app_data.clone();
    host.inherited
        .insert("LARP_CACHE_DIR".into(), parent.to_string_lossy().into_owned());
    let (vars, _) = frontier::v07_env(&a.root, &a.cfg, &host)?;
    assert_eq!(a.cache_dir(), PathBuf::from(&vars["LARP_CACHE_DIR"]));
    assert_eq!(a.cache_dir(), parent);
    Ok(())
}

#[test]
fn fit_does_not_pretruncate_long_strings_at_150_chars() {
    let mut packet = larp_ui::primitives::FramePacket::with_capacity();
    packet.reset(OutputSpec::new(1280, 800, 1), 1);
    let mut text = larp_ui::text::TextSystem::new();
    text.set_scale(1.0);
    let mut p = larp_ui::views::Painter::new(&mut packet, &mut text);
    p.s = 1.0;
    let long = "a".repeat(220);
    assert_eq!(paint::fit(&mut p, &long, 4000.0, design::font::LABEL), long);
    let clipped = paint::fit(&mut p, &long, 120.0, design::font::LABEL);
    assert!(clipped.ends_with('…'));
    assert!(clipped.len() < long.len());
}

#[test]
fn sun_shadow_sharpness_row_persistence_env_and_preset_invariance() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    let idx = key("sun_shadow_sharpness");
    assert_eq!(idx, key("directional_shadow_quality") + 1);
    let row = ROWS[idx];
    assert_eq!(row.section, Section::Core);
    assert_eq!(row.title, "Sun shadow sharpness");
    assert_eq!(row.default(), "100");
    assert_eq!(row.help, "Can be changed in F10 during play.");
    assert!(row.about.contains("100 = stock"));
    assert_eq!(
        row.choices(),
        [
            ("100".to_owned(), "100%".to_owned()),
            ("150".to_owned(), "150%".to_owned()),
            ("200".to_owned(), "200%".to_owned()),
            ("300".to_owned(), "300%".to_owned()),
            ("400".to_owned(), "400%".to_owned()),
            ("500".to_owned(), "500%".to_owned()),
            ("700".to_owned(), "700%".to_owned()),
            ("1000".to_owned(), "1000%".to_owned()),
            ("2000".to_owned(), "2000%".to_owned()),
        ]
    );
    assert_eq!(row.get(&a.cfg), "100");

    let (default_env, _) = frontier::v07_env(&a.root, &a.cfg, &frontier::Host::default())?;
    assert!(!default_env.contains_key("LARP_SUN_SHADOW_SHARPNESS"));

    a.goto(Page::Graphics);
    frame(&mut a)?;
    a.set_row(idx, "1000")?;
    a.flush()?;
    let reloaded = saved(&a)?;
    assert_eq!(row.get(&reloaded), "1000");
    assert_eq!(
        reloaded
            .document()
            .get("graphics", "sun_shadow_sharpness")
            .and_then(|v| v.as_str()),
        Some("1000")
    );
    let (set_env, _) = frontier::v07_env(&a.root, &reloaded, &frontier::Host::default())?;
    assert!(!set_env.contains_key("LARP_SUN_SHADOW_SHARPNESS"));

    let mut pinned = reloaded.clone();
    pinned
        .overrides
        .insert("LARP_SUN_SHADOW_SHARPNESS".into(), "1000".into());
    let (override_env, _) = frontier::v07_env(&a.root, &pinned, &frontier::Host::default())?;
    assert_eq!(
        override_env.get("LARP_SUN_SHADOW_SHARPNESS").map(String::as_str),
        Some("1000")
    );

    a.set_row(idx, "100")?;
    a.flush()?;
    assert_eq!(row.get(&saved(&a)?), "100");

    let mut ini_cfg = LmbConfig::default();
    larp_settings::preset_io::import_preset_str(
        &mut ini_cfg,
        "sun_shadow_sharpness = 1000\n",
        Some("sharp.ini"),
    )?;
    assert_eq!(
        ini_cfg
            .document()
            .get("graphics", "sun_shadow_sharpness")
            .and_then(|v| v.as_str()),
        Some("1000")
    );

    a.hw.dedicated_mib = Some(16 * 1024);
    for (preset_idx, label) in [
        (0, "PS5 Pro"),
        (1, "Series X"),
        (2, "Series S"),
        (3, "Low-Spec 8GB"),
        (4, "High-End PC"),
    ] {
        a.preset(preset_idx)?;
        assert_eq!(a.preset_label(), label);
        assert_eq!(row.get(&a.cfg), "100");
        a.set_row(idx, "1000")?;
        assert_eq!(a.preset_label(), format!("{label} (modified)"));
        a.set_row(idx, "100")?;
        assert_eq!(a.preset_label(), label);
    }

    for version in ["v0.8.0", "v0.8.1"] {
        for name in [
            "ps5_pro",
            "series_x",
            "series_s",
            "low_spec_8gb",
            "high_end_pc",
        ] {
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures")
                .join(version)
                .join(format!("{name}.toml"));
            let original = LmbDoc::parse(&fs::read_to_string(path)?);
            assert_eq!(
                preset_library::preset_stamp(&original),
                preset_library::PresetStamp::Legacy,
                "{version} {name}"
            );
            let mut at_default = original.clone();
            at_default.set("graphics", "sun_shadow_sharpness", "100");
            assert_eq!(
                preset_library::preset_stamp(&at_default),
                preset_library::PresetStamp::Legacy,
                "{version} {name} default"
            );
            let mut edited = original.clone();
            edited.set("graphics", "sun_shadow_sharpness", "1000");
            assert_eq!(
                preset_library::preset_stamp(&edited),
                preset_library::PresetStamp::Modified,
                "{version} {name} edited"
            );
        }
    }
    Ok(())
}

fn native_setup_ready_state(root: &Path) -> native_setup_view::NativeSetupViewState {
    let mut state = native_setup_view::NativeSetupViewState::new(Some(root.join("native-install")));
    state.source_dir = Some(root.join("source-title"));
    state.source_status = native_setup_view::SourceFolderStatus::Ready;
    state.available_bytes = 128 * 1024 * 1024 * 1024;
    state
}

#[test]
fn native_setup_idle_fresh_renders_and_starts_or_toggles_shader_mode() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut a = app(dir.path())?;
    a.open_native_setup(native_setup_ready_state(dir.path()));
    frame(&mut a)?;

    assert!(!parts(&a, native_setup_view::NATIVE_SETUP_START).is_empty());
    assert!(parts(&a, native_setup_view::NATIVE_SETUP_RESUME).is_empty());
    assert!(parts(&a, native_setup_view::NATIVE_SETUP_CANCEL).is_empty());
    assert!(!parts(&a, native_setup_view::NATIVE_SETUP_SHADER_MODE).is_empty());

    // Toggle Local Shader Setup mode: Runtime Compiler -> Local Baker
    assert_eq!(
        a.native_setup().shader_mode,
        native_setup_view::ShaderSetupMode::RuntimeCompiler
    );
    click(&mut a, native_setup_view::NATIVE_SETUP_SHADER_MODE)?;
    assert_eq!(
        a.native_setup().shader_mode,
        native_setup_view::ShaderSetupMode::LocalBaker
    );
    assert_eq!(
        a.take_native_setup_actions(),
        vec![SetupUiAction::ToggleShaderMode(
            native_setup_view::ShaderSetupMode::LocalBaker
        )]
    );

    // Mutate current item through native_setup_mut() and click Start Setup
    a.native_setup_mut().current_item = "Ready to bake native packs".into();
    frame(&mut a)?;
    click(&mut a, native_setup_view::NATIVE_SETUP_START)?;
    assert_eq!(a.take_native_setup_actions(), vec![SetupUiAction::StartSetup]);

    // Verify HiDPI 2x scaling renders cleanly with no packet errors
    a.paint(OutputSpec::new(2560, 1600, 2))?;
    a.soft_publish();
    assert!(!parts(&a, native_setup_view::NATIVE_SETUP_START).is_empty());
    Ok(())
}

#[test]
fn native_setup_partial_resume_23_of_57_renders_resume_action() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut a = app(dir.path())?;
    let mut state = native_setup_ready_state(dir.path());
    state.set_stage_status(
        native_setup_view::SetupStageKind::ConvertExecutable,
        SetupStageStatus::Done {
            summary: "Converted executable".into(),
        },
    );
    state.set_stage_status(
        native_setup_view::SetupStageKind::BakeTexturePacks,
        SetupStageStatus::Resumable {
            done: 23,
            total: 57,
        },
    );
    a.open_native_setup(state);
    frame(&mut a)?;

    assert!(a.native_setup().has_partial_resume());
    assert!(parts(&a, native_setup_view::NATIVE_SETUP_START).is_empty());
    assert!(!parts(&a, native_setup_view::NATIVE_SETUP_RESUME).is_empty());

    click(&mut a, native_setup_view::NATIVE_SETUP_RESUME)?;
    assert_eq!(a.take_native_setup_actions(), vec![SetupUiAction::ResumeSetup]);
    Ok(())
}

#[test]
fn native_setup_active_baking_renders_progress_and_handles_cancel() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut a = app(dir.path())?;
    let mut state = native_setup_ready_state(dir.path());
    state.running = true;
    state.elapsed_secs = 95;
    state.current_item = "Baking texture pack 31/57".into();
    state.set_stage_status(
        native_setup_view::SetupStageKind::ConvertExecutable,
        SetupStageStatus::Done {
            summary: "Converted executable".into(),
        },
    );
    state.set_stage_status(
        native_setup_view::SetupStageKind::BakeTexturePacks,
        SetupStageStatus::Running {
            done: 31,
            total: 57,
            detail: "pack_031.txp".into(),
        },
    );
    a.open_native_setup(state);
    frame(&mut a)?;

    // No dead Start/Resume/Browse/ShaderMode controls while baking
    assert!(parts(&a, native_setup_view::NATIVE_SETUP_START).is_empty());
    assert!(parts(&a, native_setup_view::NATIVE_SETUP_BROWSE_SOURCE).is_empty());
    assert!(parts(&a, native_setup_view::NATIVE_SETUP_SHADER_MODE).is_empty());
    assert!(parts(&a, BACK).is_empty());
    assert!(!parts(&a, native_setup_view::NATIVE_SETUP_CANCEL).is_empty());

    // Esc is ignored while setup is running
    assert_eq!(a.input(Input::Key(27))?, Action::None);
    assert_eq!(a.page, Page::NativeSetup);

    click(&mut a, native_setup_view::NATIVE_SETUP_CANCEL)?;
    assert!(a.native_setup().canceling);
    assert_eq!(a.take_native_setup_actions(), vec![SetupUiAction::CancelSetup]);

    // After cancel requested, Cancel button disappears (no dead control)
    frame(&mut a)?;
    assert!(parts(&a, native_setup_view::NATIVE_SETUP_CANCEL).is_empty());
    Ok(())
}

#[test]
fn native_setup_error_and_retry_recovers_to_resumable_state() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut a = app(dir.path())?;
    let mut state = native_setup_ready_state(dir.path());
    state.texture_packs_done = 14;
    state.last_error = Some("Read error on source archive 15".into());
    state.set_stage_status(
        native_setup_view::SetupStageKind::BakeTexturePacks,
        SetupStageStatus::Failed {
            error: "Read error on source archive 15".into(),
        },
    );
    a.open_native_setup(state);
    frame(&mut a)?;

    assert!(!parts(&a, native_setup_view::NATIVE_SETUP_RETRY).is_empty());
    assert!(parts(&a, native_setup_view::NATIVE_SETUP_START).is_empty());

    click(&mut a, native_setup_view::NATIVE_SETUP_RETRY)?;
    assert_eq!(a.take_native_setup_actions(), vec![SetupUiAction::RetrySetup]);
    assert!(!a.native_setup().has_error());
    assert!(a.native_setup().has_partial_resume());

    frame(&mut a)?;
    assert!(!parts(&a, native_setup_view::NATIVE_SETUP_RESUME).is_empty());
    Ok(())
}

#[test]
fn native_setup_blocked_capabilities_and_advisory_rebar_behave_correctly() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut a = app(dir.path())?;

    // Low disk space blocks native setup.
    let mut low_disk = native_setup_ready_state(dir.path());
    low_disk.available_bytes = 22 * 1024 * 1024 * 1024;
    low_disk.capabilities[4] = CapabilityBadge::required(
        "disk_space",
        "NTFS / Disk Space",
        "Only 22 GiB free on target drive",
        "Free space for the required texture packs.",
    );
    a.open_native_setup(low_disk);
    frame(&mut a)?;
    assert!(parts(&a, native_setup_view::NATIVE_SETUP_START).is_empty());
    assert!(parts(&a, native_setup_view::NATIVE_SETUP_RESUME).is_empty());
    assert!(!parts(&a, native_setup_view::NATIVE_SETUP_BROWSE_INSTALL).is_empty());
    // Clicking a capability badge selects it cleanly
    click(&mut a, native_setup_view::NATIVE_SETUP_BADGE_BASE + 4)?;
    assert_eq!(a.native_setup().selected_badge, Some(4));

    // 2. Missing ReBAR is Advisory -> Start Setup remains live
    let mut no_rebar = native_setup_ready_state(dir.path());
    no_rebar.capabilities[1] = CapabilityBadge::advisory(
        "rebar",
        "ReBAR / GPU Upload",
        "Resizable BAR disabled",
        "Enable Above 4G Decoding and Resizable BAR in BIOS for faster streaming.",
    );
    a.open_native_setup(no_rebar);
    frame(&mut a)?;
    assert!(!parts(&a, native_setup_view::NATIVE_SETUP_START).is_empty());
    assert_eq!(a.native_setup().active_badge_index(None), Some(1));

    // 3. Missing SM 6.6 Bindless when Required -> blocks Start Setup cleanly
    let mut no_sm66 = native_setup_ready_state(dir.path());
    no_sm66.capabilities[2] = CapabilityBadge::required(
        "sm66",
        "SM 6.6 Bindless",
        "Shader Model 6.6 not reported by adapter",
        "Install a DirectX 12 Ultimate driver supporting Shader Model 6.6 dynamic resources.",
    );
    a.open_native_setup(no_sm66);
    frame(&mut a)?;
    assert!(parts(&a, native_setup_view::NATIVE_SETUP_START).is_empty());
    assert_eq!(a.native_setup().active_badge_index(None), Some(2));
    Ok(())
}

#[test]
fn native_setup_ready_to_play_triggers_play_and_settings_navigation() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut a = app(dir.path())?;
    let mut state = native_setup_ready_state(dir.path());
    for kind in native_setup_view::SetupStageKind::ALL {
        state.set_stage_status(
            kind,
            SetupStageStatus::Done {
                summary: "Complete".into(),
            },
        );
    }
    state.ready_to_play = true;
    a.open_native_setup(state);
    frame(&mut a)?;

    assert!(!parts(&a, native_setup_view::NATIVE_SETUP_PLAY).is_empty());
    assert!(!parts(&a, native_setup_view::NATIVE_SETUP_SETTINGS).is_empty());
    assert!(parts(&a, native_setup_view::NATIVE_SETUP_START).is_empty());

    assert_eq!(click(&mut a, native_setup_view::NATIVE_SETUP_PLAY)?, Action::Play);
    assert_eq!(a.take_native_setup_actions(), vec![SetupUiAction::Play]);

    click(&mut a, native_setup_view::NATIVE_SETUP_SETTINGS)?;
    assert_eq!(
        a.take_native_setup_actions(),
        vec![SetupUiAction::OpenSettings]
    );
    assert_eq!(a.page, Page::Graphics);
    Ok(())
}

#[test]
fn native_setup_page_runs_setup_and_reaches_direct_launch() -> Result<()> {
    run_native_setup_page(false)
}

#[test]
fn hosted_update_offers_native_setup_and_keeps_the_hosted_install_until_success() -> Result<()> {
    run_native_setup_page(true)
}

struct Script {
    in_conversion: mpsc::Sender<()>,
    continue_conversion: Mutex<mpsc::Receiver<()>>,
    pause_first_bake: AtomicBool,
    in_bake: mpsc::Sender<()>,
    wait_for_shader_cancel: AtomicBool,
    fail_shaders: AtomicBool,
    shader_profiles: Mutex<Vec<String>>,
    packs_before_verify_pause: AtomicUsize,
}

impl setup::ToolRunner for Script {
    fn run(
        &self,
        command: &setup::ToolCommand,
        cancel: &AtomicBool,
        output: &mut dyn FnMut(setup::ToolStream, &str),
    ) -> Result<setup::ToolExit> {
        let args = &command.args;
        let path = |flag: &str| -> PathBuf {
            let at = args.iter().position(|arg| arg == flag).unwrap();
            PathBuf::from(&args[at + 1])
        };
        let mut say = |line: &str| output(setup::ToolStream::Stdout, line);
        if command.tool == setup::Tool::ShaderBaker && args[0] != "--version" {
            if self.wait_for_shader_cancel.load(Ordering::Relaxed) {
                self.in_bake.send(())?;
                let deadline = Instant::now() + Duration::from_secs(20);
                while !cancel.load(Ordering::Relaxed) {
                    ensure!(Instant::now() < deadline, "Shader bake was not canceled");
                    std::thread::sleep(Duration::from_millis(2));
                }
                return Err(setup::SetupCancelled.into());
            }
            if self.fail_shaders.load(Ordering::Relaxed) {
                output(setup::ToolStream::Stderr, "the graphics card stopped");
                return Ok(setup::ToolExit { code: Some(1) });
            }
            let baking = args[0] == "bake";
            let report = serde_json::json!({
                "record_format": setup::BINDLESS_RECORDS, "profile_name": "auto", "build_digest": "b",
                "host_profile_digest": "h", "alias_build": "a", "variants_attempted": 1,
                "variants_baked": 1, "variants_failed": 0, "variants_panicked": 0,
                "dropped_puts": 0, "pack_entries": 1, "checked_variants": 1, "misses": 0,
                "compiler_free": true, "passed": true,
            });
            if baking {
                for name in setup::SHADER_PACK_FILES {
                    fs::write(path("--out").join(name), name)?;
                }
                fs::write(path("--summary-out"), report.to_string())?;
                let profile = path("--profile").to_string_lossy().into_owned();
                self.shader_profiles.lock().unwrap().push(profile);
            } else {
                say(&report.to_string());
            }
            return Ok(setup::ToolExit { code: Some(0) });
        }
        match args[0].to_str().unwrap() {
            "--version" => say("fixture 1.0"),
            "convert" => {
                say("[1/5] Preparing fixture executable");
                self.in_conversion.send(())?;
                self.continue_conversion
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(20))?;
                let root = path("--out-dir");
                let source = path("--game-dir");
                let runtime = fs::read(path("--runtime-dll"))?;
                let hal = fs::read(path("--tools-dir").join(setup::HAL_DLL))?;
                let source_hint = source.to_string_lossy().into_owned();
                let mut hashes = serde_json::Map::new();
                fs::create_dir_all(&root)?;
                for (name, bytes) in [
                    (setup::NATIVE_EXE, b"converted fixture".as_slice()),
                    (setup::RUNTIME_DLL, runtime.as_slice()),
                    (setup::HAL_DLL, hal.as_slice()),
                    (setup::GAME_DIR_FILE, source_hint.as_bytes()),
                ] {
                    fs::write(root.join(name), bytes)?;
                    hashes.insert(name.into(), format!("{:x}", Sha256::digest(bytes)).into());
                }
                let manifest = serde_json::to_vec(&serde_json::json!({
                    "schema_version": 1,
                    "input_sha256": {
                        "title_exe": format!("{:x}", Sha256::digest(fs::read(source.join(setup::SOURCE_EXE))?)),
                    },
                    "output_sha256": hashes,
                    "flags": {"direct_boot": true, "skip_shaders": true},
                }))?;
                fs::write(root.join(setup::MANIFEST_FILE), &manifest)?;
                fs::write(
                    root.join(setup::MANIFEST_SHA_FILE),
                    format!("{:x}\n", Sha256::digest(&manifest)),
                )?;
            }
            "verify" => say("PASS"),
            "verify-pack" => {
                if self.packs_before_verify_pause.load(Ordering::Relaxed) == 0 {
                    self.in_bake.send(())?;
                    let deadline = Instant::now() + Duration::from_secs(20);
                    while !cancel.load(Ordering::Relaxed) {
                        ensure!(Instant::now() < deadline, "Verification was not canceled");
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    return Err(setup::SetupCancelled.into());
                }
                self.packs_before_verify_pause.fetch_sub(1, Ordering::Relaxed);
                say("verify-pack PASS NVTXP001");
            }
            "ttpf-bake" => {
                let first_bake = self.pause_first_bake.swap(false, Ordering::Relaxed);
                let folder = path("--out-dir").join("sub");
                fs::create_dir_all(&folder)?;
                for index in 0..55 {
                    let pack = folder.join(format!("{index:02}.txp"));
                    if first_bake && index == 37 {
                        fs::write(pack.with_extension("txp.part"), b"incomplete")?;
                        self.in_bake.send(())?;
                        while !cancel.load(Ordering::Relaxed) {
                            std::thread::sleep(Duration::from_millis(1));
                        }
                        return Err(setup::SetupCancelled.into());
                    }
                    let kept = pack.exists();
                    let mut header = [0; 128];
                    header[..12].copy_from_slice(b"NVTXP001\x01\x00\x00\x00");
                    header[16..20].copy_from_slice(&1u32.to_le_bytes());
                    header[80..88].copy_from_slice(&128u64.to_le_bytes());
                    header[96..].fill(1);
                    if !kept {
                        fs::write(&pack, header)?;
                    }
                    say(&format!(
                        "TXP_COMPLETE {}",
                        serde_json::json!({
                            "archive": format!("sub/{index:02}.ttpf"),
                            "kept": kept, "units": 1, "size": 128, "blake3": "01".repeat(32),
                        })
                    ));
                }
            }
            action => bail!("Unexpected test tool action {action}"),
        }
        Ok(setup::ToolExit { code: Some(0) })
    }
}

struct NativeFixture {
    _dir: tempfile::TempDir,
    root: PathBuf,
    source: PathBuf,
    free_bytes: u64,
    capabilities: probe::NativeCapabilities,
    runner: Arc<Script>,
    entered: mpsc::Receiver<()>,
    resume: mpsc::Sender<()>,
    bake_entered: mpsc::Receiver<()>,
}

impl NativeFixture {
    fn new(hosted: bool) -> Result<Self> {
        let dir = tempfile::tempdir()?;
        let base = core::resolved_root(dir.path())?;
        let root = base.join("install");
        let source = base.join("source");
        let tools = root.join(setup::TOOLS_DIR);
        fs::create_dir_all(&tools)?;
        for name in [
            setup::CONVERTER,
            setup::PE_TOOL,
            setup::TEXTURE_BAKER,
            setup::DETOURS_MANIFEST,
            setup::SHADER_BAKER,
            setup::RUNTIME_DLL,
            setup::HAL_DLL,
        ] {
            fs::write(tools.join(name), name)?;
        }
        for name in setup::DIRECT_STORAGE_DLLS {
            fs::write(root.join(name), name)?;
        }
        fs::write(
            root.join(setup::RELEASE_MANIFEST),
            r#"{"version":"0.8.3","shader_cache_epoch":"fixture"}"#,
        )?;
        fs::create_dir_all(source.join("sub"))?;
        for (name, data) in [
            (setup::SOURCE_EXE, "source fixture"),
            (
                setup::SOURCE_CONFIG,
                "<Game><TitleId>1234ABCD</TitleId></Game>",
            ),
            (setup::SOURCE_SHADERS, "synthetic shader archive"),
            ("content.rpf", "synthetic archive"),
        ] {
            fs::write(source.join(name), data)?;
        }

        for index in 0..55 {
            fs::write(
                source.join(format!("sub/{index:02}.ttpf")),
                b"synthetic texture archive",
            )?;
        }

        if hosted {
            fs::create_dir_all(root.join("bin"))?;
            fs::write(root.join("bin/larp.exe"), b"hosted fixture")?;
            fs::write(root.join("bin/version.json"), br#"{"version":"0.8.1"}"#)?;
            fs::create_dir(root.join("saves"))?;
            fs::create_dir(root.join("mods"))?;
            fs::write(root.join("saves/profile.sav"), b"saved progress")?;
            fs::write(root.join("mods/addon.ini"), b"mod settings")?;

            let mut cfg = LmbConfig::default();
            cfg.launcher.allow_custom_binary = true;
            cfg.meta.setup_done = true;
            cfg.meta.game_dir = source.to_string_lossy().into_owned();
            cfg.edit_document(|doc| {
                doc.set("graphics", "upscaler", "off");
                doc.set("personal", "saved_setting", "keep");
            });
            store::save_lmb(&root, &cfg, "fixture")?;
            // The hosted launch checks for its dependencies beside the source executable.
            for name in discover::GAME_FILES {
                if !source.join(name).is_file() {
                    fs::write(source.join(name), b"hosted dependency")?;
                }
            }
        }
        let free_bytes = 128 << 30;
        let disk = probe::VolumeCapabilities {
            file_system: probe::FileSystem::Ntfs,
            free_bytes: Some(free_bytes),
            nvme: Some(true),
        };
        let dll = probe::DllMetadata {
            bytes: 20,
            file_version: None,
        };
        let capabilities = probe::NativeCapabilities {
            windows: Some(probe::WindowsBuild {
                build: 26100,
                revision: 1,
            }),
            gpu: Some(probe::GpuCapabilities::default()),
            d3d12: probe::D3d12Runtime::Agility { sdk_version: 621 },
            cpu: probe::CpuCapabilities {
                avx2: true,
                fma: true,
                bmi2: true,
                ..Default::default()
            },
            source: disk.clone(),
            install: disk,
            dstorage: Some(dll.clone()),
            dstoragecore: Some(dll.clone()),
            d3d12core: Some(dll),
            pack_gpu_match: probe::PackGpuMatch::Absent,
        };
        let (in_conversion, entered) = mpsc::channel();
        let (resume, continue_conversion) = mpsc::channel();
        let (in_bake, bake_entered) = mpsc::channel();
        let runner = Arc::new(Script {
            in_conversion,
            continue_conversion: Mutex::new(continue_conversion),
            pause_first_bake: AtomicBool::new(!hosted),
            in_bake,
            wait_for_shader_cancel: AtomicBool::new(false),
            fail_shaders: AtomicBool::new(true),
            shader_profiles: Mutex::default(),
            packs_before_verify_pause: AtomicUsize::new(usize::MAX),
        });
        Ok(Self {
            _dir: dir,
            root,
            source,
            free_bytes,
            capabilities,
            runner,
            entered,
            resume,
            bake_entered,
        })
    }

    fn open(&self) -> Result<AppState> {
        let mut app = AppState::open(&self.root, self.root.join("art"), true)?;
        self.use_tools(&mut app, self.capabilities.clone());
        Ok(app)
    }

    fn use_tools(&self, app: &mut AppState, capabilities: probe::NativeCapabilities) {
        app.use_native_test_tools(
            Arc::new(probe::FixtureCapabilityProbe(capabilities)),
            self.runner.clone(),
        );
    }

    fn rescan(&self, app: &mut AppState, source: &Path) -> Result<()> {
        app.choose_native_source(source.to_owned())?;
        finish_scan(app)
    }

    fn set_up(&self) -> Result<AppState> {
        let mut app = self.open()?;
        self.rescan(&mut app, &self.source)?;
        self.resume.send(())?;
        app.activate_native_setup(NATIVE_SETUP_START)?;
        finish_task(&mut app)?;
        self.runner.pause_first_bake.store(false, Ordering::Relaxed);
        app.activate_native_setup(NATIVE_SETUP_BAKE)?;
        finish_task(&mut app)?;
        ensure!(app.native_setup().ready_to_play, "{:?}", app.native_setup());
        Ok(app)
    }

    fn reopen_ready(&self) -> Result<AppState> {
        drop(self.set_up()?);
        let mut app = self.open()?;
        app.start_native_scan()?;
        Ok(app)
    }
}

fn finish_scan(app: &mut AppState) -> Result<()> {
    let deadline = Instant::now() + Duration::from_secs(20);
    while app.native_polling() {
        ensure!(Instant::now() < deadline, "Installation check did not finish");
        app.poll()?;
        std::thread::sleep(Duration::from_millis(5));
    }
    Ok(())
}

fn run_native_setup_page(hosted: bool) -> Result<()> {
    let fixture = NativeFixture::new(hosted)?;
    let (root, source) = (fixture.root.as_path(), &fixture.source);
    let mut app = AppState::open(root, root.join("art"), true)?;
    let hosted_settings = if hosted {
        assert_eq!(app.page, Page::Home);
        assert_eq!(app.version, "0.8.3");
        assert!(app.has_hosted_release());
        frame(&mut app)?;
        assert_eq!(click(&mut app, PLAY)?, Action::Play);
        app.preflight()?;
        let settings = fs::read(root.join("lmb.toml"))?;
        assert_eq!(click(&mut app, OPEN_NATIVE_SETUP)?, Action::None);
        Some(settings)
    } else {
        None
    };
    assert_eq!(app.page, Page::NativeSetup);
    fixture.use_tools(&mut app, fixture.capabilities.clone());
    fixture.rescan(&mut app, source)?;

    assert_eq!(app.native_setup().available_bytes, fixture.free_bytes);
    assert_eq!(app.native_setup().texture_packs_total, 55);
    assert_eq!(app.native_setup().capabilities.len(), 5);
    assert!(
        app.native_setup()
            .capabilities
            .iter()
            .any(|badge| badge.id == "native.dstorage")
    );
    assert_eq!(
        app.native_setup().primary_action(),
        Some(SetupUiAction::StartSetup)
    );
    assert!(app.native_setup().shader_baker_available);
    assert_eq!(
        app.native_setup().shader_mode,
        ShaderSetupMode::RuntimeCompiler
    );
    app.activate_native_setup(NATIVE_SETUP_START)?;
    fixture.entered.recv_timeout(Duration::from_secs(20))?;
    app.poll()?;
    assert!(app.native_setup().running);
    assert_eq!(
        app.native_setup().texture_progress_text(),
        "Texture packs: Pending — waiting for Shader setup"
    );
    assert_eq!(app.native_setup().texture_percent(), None);
    assert!(
        app.native_setup()
            .stage(SetupStageKind::ConvertExecutable)
            .status
            .is_active()
    );
    assert!(updater::ensure_idle_for_update(root).is_err());
    if hosted {
        assert_eq!(
            migrate::detect_hosted_install(root)?.unwrap().state,
            migrate::HostedMigrationState::LegacyAvailable
        );
    }
    fixture.resume.send(())?;

    finish_task(&mut app)?;
    assert!(
        !app.native_setup().ready_to_play,
        "{:?}",
        app.native_setup()
    );
    assert_eq!(
        app.native_setup().texture_progress_text(),
        "0 / 55 texture packs ready — 55 remaining"
    );
    assert_eq!(app.activate_native_setup(NATIVE_SETUP_PLAY)?, Action::None);
    assert!(app.native_setup().free_space_text().contains("~65 GB"));
    assert!(app.native_setup().can_bake_textures());

    if let Some(settings) = hosted_settings {
        let hosted = migrate::detect_hosted_install(root)?.unwrap();
        assert_eq!(hosted.version.as_deref(), Some("0.8.1"));
        assert_eq!(hosted.state, migrate::HostedMigrationState::Superseded);
        assert_eq!(fs::read(root.join("lmb.toml"))?, settings);
        assert_eq!(fs::read(root.join("saves/profile.sav"))?, b"saved progress");
        assert_eq!(fs::read(root.join("mods/addon.ini"))?, b"mod settings");
        assert_eq!(fs::read(root.join("bin/larp.exe"))?, b"hosted fixture");
    }
    let hardware = discover::Hardware {
        vendor: Some(0x1002),
        ..Default::default()
    };
    assert!(launch::preflight(root, &hardware).is_err());
    let pack_directory = root.join(setup::PACKS_DIR);
    app.activate_native_setup(NATIVE_SETUP_BAKE)?;
    if !hosted {
        fixture.bake_entered.recv_timeout(Duration::from_secs(20))?;
        app.poll()?;
        assert_eq!(app.native_setup().texture_packs_done, 37);
        assert_eq!(
            app.native_setup().texture_progress_text(),
            "Baking texture packs: 37 / 55"
        );
        assert_eq!(app.native_setup().texture_percent(), Some(67));
        assert!(!app.native_setup().ready_to_play);
        assert_eq!(app.activate_native_setup(NATIVE_SETUP_PLAY)?, Action::None);
        assert!(!app.native_setup().play_pending);
        app.activate_native_setup(native_setup_view::NATIVE_SETUP_CANCEL)?;
        finish_task(&mut app)?;
        assert!(!pack_directory.join("sub/37.txp.part").exists());
        let first_stamp = fs::metadata(pack_directory.join("sub/00.txp"))?.modified()?;
        drop(app);

        app = fixture.open()?;
        fixture.rescan(&mut app, source)?;
        assert_eq!(
            app.native_setup().texture_progress_text(),
            "37 / 55 texture packs ready — 18 remaining"
        );
        assert!(!app.native_setup().ready_to_play);
        assert!(app.native_setup().can_bake_textures());
        app.goto(Page::Home);
        frame(&mut app)?;
        assert!(!app.available(PLAY));
        app.goto(Page::NativeSetup);

        let mut low_space = fixture.capabilities.clone();
        low_space.install.free_bytes = Some(15 << 30);
        fixture.use_tools(&mut app, low_space);
        fixture.rescan(&mut app, source)?;
        assert_eq!(app.native_setup().available_bytes, 15 << 30);
        assert_eq!(app.native_setup().texture_packs_done, 37);
        assert!(!app.native_setup().can_bake_textures());
        assert_eq!(app.activate_native_setup(NATIVE_SETUP_PLAY)?, Action::None);

        fixture.use_tools(&mut app, fixture.capabilities.clone());
        fixture.rescan(&mut app, source)?;
        app.activate_native_setup(NATIVE_SETUP_BAKE)?;
        finish_task(&mut app)?;
        assert_eq!(
            fs::metadata(pack_directory.join("sub/00.txp"))?.modified()?,
            first_stamp
        );
    } else {
        finish_task(&mut app)?;
    }
    assert!(app.native_setup().ready_to_play);
    assert_eq!(
        app.native_setup().texture_progress_text(),
        "55 / 55 texture packs ready"
    );
    assert_eq!(
        launch::preflight(root, &hardware)?.runtime_variables()["LARP_TTPF_PACKS"],
        pack_directory.to_string_lossy()
    );
    assert_eq!(
        setup::SetupJournal::load(root)?
            .unwrap()
            .textures
            .verified
            .len(),
        55
    );
    let exe = fs::metadata(root.join(setup::NATIVE_EXE))?.modified()?;
    frame(&mut app)?;
    assert!(!parts(&app, NATIVE_SETUP_SHADER_MODE).is_empty());
    app.activate_native_setup(NATIVE_SETUP_SHADER_MODE)?;
    assert!(app.native_setup().running && app.native_setup().ready_to_play);
    finish_task(&mut app)?;
    assert!(app.native_setup().ready_to_play);
    assert_eq!(
        app.native_setup().shader_mode,
        ShaderSetupMode::RuntimeCompiler
    );
    let problem = app.native_setup().error_message().unwrap();
    assert!(problem.contains("the graphics card stopped"), "{problem}");
    fixture.runner.fail_shaders.store(false, Ordering::Relaxed);
    app.activate_native_setup(NATIVE_SETUP_SHADER_MODE)?;
    finish_task(&mut app)?;
    assert!(app.native_setup().ready_to_play);
    assert_eq!(app.native_setup().error_message(), None);
    assert_eq!(app.native_setup().shader_mode, ShaderSetupMode::LocalBaker);
    assert_eq!(*fixture.runner.shader_profiles.lock().unwrap(), ["auto"]);
    let plan = launch::preflight(root, &hardware)?;
    assert_eq!(
        Path::new(&plan.runtime_variables()["LARP_CACHE_DIR"]),
        root.join("cache/baked")
    );
    drop(plan);
    app.activate_native_setup(NATIVE_SETUP_SHADER_MODE)?;
    finish_task(&mut app)?;
    assert_eq!(
        app.native_setup().shader_mode,
        ShaderSetupMode::RuntimeCompiler
    );
    assert_eq!(
        fs::metadata(root.join(setup::NATIVE_EXE))?.modified()?,
        exe
    );
    assert_eq!(app.activate_native_setup(NATIVE_SETUP_PLAY)?, Action::Play);
    app.preflight()?;
    let plan = launch::preflight(
        root,
        &discover::Hardware {
            vendor: Some(0x1002),
            ..Default::default()
        },
    )?;
    assert_eq!(
        plan.release().launch_target(),
        discover::LaunchTarget::NativeDirect
    );
    assert_eq!(plan.release().exe, root.join(setup::NATIVE_EXE));
    let vars = plan.runtime_variables();
    assert!(vars.contains_key("LARP_TTPF_PACKS"));
    assert_eq!(vars["LARP_PC_DSTORAGE"], "1");
    assert_eq!(vars["LARP_SHADER_PACK_ONLY"], "0");
    assert!(
        !vars
            .keys()
            .any(|key| larp_settings::lmb_config::is_retired_ownership_override(key))
    );
    updater::ensure_idle_for_update(root)?;
    Ok(())
}

fn assert_buttons_are_apart(a: &AppState) {
    let hits: Vec<_> = a.hits.iter().collect();
    for (n, first) in hits.iter().enumerate() {
        for second in &hits[n + 1..] {
            let apart = first.rect.right() <= second.rect.x
                || second.rect.right() <= first.rect.x
                || first.rect.bottom() <= second.rect.y
                || second.rect.bottom() <= first.rect.y;
            assert!(apart, "{} covers {}", first.node, second.node);
        }
    }
}

fn assert_recovery_actions(a: &AppState) {
    for id in [LOGS, REPORT, UPDATE_CHECK] {
        assert_eq!(parts(a, id).len(), 1, "{id} on {:?}", a.native_setup().phase());
    }
    assert_buttons_are_apart(a);
}

#[test]
fn ready_native_install_opens_on_home_and_back_or_esc_returns_there() -> Result<()> {
    let fixture = NativeFixture::new(false)?;
    drop(fixture.set_up()?);
    let mut app = fixture.open()?;
    assert!(app.cfg.meta.setup_done);
    assert_eq!(app.page, Page::Home);
    assert!(app.native_setup().ready_to_play && app.native_polling());
    assert!(!app.available(PLAY));
    app.start_native_scan()?;
    finish_scan(&mut app)?;
    assert_eq!(app.page, Page::Home);
    assert!(app.native_setup().ready_to_play && !app.native_setup_needs_attention());
    assert_eq!(app.request_play()?, Action::Play);
    app.preflight()?;

    for leave in [None, Some(Input::Key(27)), Some(Input::Pad(8192))] {
        frame(&mut app)?;
        assert_eq!(click(&mut app, OPEN_NATIVE_SETUP)?, Action::None);
        assert_eq!(app.page, Page::NativeSetup);
        finish_scan(&mut app)?;
        assert_eq!(app.page, Page::NativeSetup);
        frame(&mut app)?;
        let left = match leave {
            Some(input) => app.input(input)?,
            None => click(&mut app, BACK)?,
        };
        assert_eq!((left, app.page), (Action::None, Page::Home));
    }
    Ok(())
}

#[test]
fn unfinished_native_setup_opens_on_setup_without_a_back_button_and_esc_stays() -> Result<()> {
    let fixture = NativeFixture::new(false)?;
    let mut app = fixture.open()?;
    for scanned in [false, true] {
        if scanned {
            fixture.rescan(&mut app, &fixture.source)?;
        }
        frame(&mut app)?;
        assert!(parts(&app, BACK).is_empty());
        for input in [Input::Key(27), Input::Pad(8192)] {
            assert_eq!(app.input(input)?, Action::None);
            assert_eq!(app.page, Page::NativeSetup);
        }
    }
    Ok(())
}

#[test]
fn a_moved_source_reopens_setup_and_still_leaves_for_home() -> Result<()> {
    let fixture = NativeFixture::new(false)?;
    drop(fixture.set_up()?);
    fs::rename(&fixture.source, fixture.source.with_extension("moved"))?;
    let mut app = fixture.open()?;
    assert_eq!(app.page, Page::NativeSetup);
    app.start_native_scan()?;
    finish_scan(&mut app)?;
    assert!(matches!(
        app.native_setup().source_status,
        native_setup_view::SourceFolderStatus::Moved { .. }
    ));
    app.input(Input::Key(27))?;
    assert_eq!(app.page, Page::Home);
    assert!(app.writable());
    frame(&mut app)?;
    assert!(!parts(&app, OPEN_NATIVE_SETUP).is_empty());
    assert!(
        app.banners()
            .iter()
            .any(|banner| banner.text.starts_with("Native Setup needs attention"))
    );
    assert_eq!(click(&mut app, PLAY)?, Action::None);
    assert_eq!(app.page, Page::NativeSetup);
    Ok(())
}

#[test]
fn esc_on_home_never_quits() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut a = app(dir.path())?;
    for input in [Input::Key(27), Input::Key(27), Input::Pad(8192)] {
        assert_eq!(a.input(input)?, Action::None);
        assert_eq!(a.page, Page::Home);
    }
    Ok(())
}

#[test]
fn a_pack_removed_after_setup_disables_home_play_until_repaired() -> Result<()> {
    let fixture = NativeFixture::new(false)?;
    let mut app = fixture.reopen_ready()?;
    finish_scan(&mut app)?;
    assert_eq!(app.page, Page::Home);
    assert!(app.available(PLAY));
    fs::remove_file(fixture.root.join(setup::PACKS_DIR).join("sub/00.txp"))?;
    assert!(app.preflight().is_err());
    assert_eq!(app.page, Page::NativeSetup);
    finish_scan(&mut app)?;
    assert_eq!(
        app.native_setup().texture_progress_text(),
        "54 / 55 texture packs ready — 1 remaining"
    );
    app.input(Input::Key(27))?;
    assert_eq!(app.page, Page::Home);
    assert!(!app.available(PLAY));
    assert_eq!(app.request_play()?, Action::None);

    finish_scan(&mut app)?;
    app.activate_native_setup(NATIVE_SETUP_BAKE)?;
    finish_task(&mut app)?;
    assert!(app.native_setup().ready_to_play);
    app.preflight()
}

#[test]
fn change_game_on_a_native_install_opens_native_setup_on_browse() -> Result<()> {
    let fixture = NativeFixture::new(false)?;
    let mut app = fixture.reopen_ready()?;
    finish_scan(&mut app)?;
    frame(&mut app)?;
    assert_eq!(click(&mut app, GAME)?, Action::None);
    assert_eq!(app.page, Page::NativeSetup);
    assert_eq!(app.focus, NATIVE_SETUP_BROWSE_SOURCE);
    finish_scan(&mut app)?;
    assert_eq!(app.focus, NATIVE_SETUP_BROWSE_SOURCE);
    frame(&mut app)?;
    assert_eq!(
        click(&mut app, NATIVE_SETUP_BROWSE_SOURCE)?,
        Action::PickNativeSource
    );

    let other = fixture.source.with_extension("other");
    fs::create_dir(&other)?;
    fixture.rescan(&mut app, &other)?;
    assert!(!app.native_setup().ready_to_play);
    app.input(Input::Key(27))?;
    assert_eq!(app.page, Page::Home);
    assert!(app.native_setup().ready_to_play);
    finish_scan(&mut app)?;
    assert!(app.native_setup().ready_to_play);
    assert_eq!(app.native_setup().source_dir.as_ref(), Some(&fixture.source));
    Ok(())
}

#[test]
fn change_game_on_a_hosted_install_keeps_the_hosted_wizard() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut a = app(dir.path())?;
    click(&mut a, GAME)?;
    assert_eq!(a.page, Page::Setup(1));
    Ok(())
}

#[test]
fn native_setup_shows_one_checking_state_during_a_scan() -> Result<()> {
    use native_setup_view::{CapabilityLevel, SetupPhase};

    let fixture = NativeFixture::new(false)?;
    let mut app = fixture.open()?;
    app.choose_native_source(fixture.source.clone())?;
    let state = app.native_setup();
    assert_eq!(state.phase(), SetupPhase::Checking);
    assert_eq!(state.capabilities.len(), 5);
    assert!(
        state
            .capabilities
            .iter()
            .all(|badge| badge.level == CapabilityLevel::Checking)
    );
    assert_eq!((state.primary_action(), state.blocked_summary()), (None, None));
    frame(&mut app)?;
    assert_recovery_actions(&app);
    for id in [
        NATIVE_SETUP_START,
        NATIVE_SETUP_PLAY,
        native_setup_view::NATIVE_SETUP_RETRY,
        native_setup_view::NATIVE_SETUP_RESUME,
    ] {
        assert!(parts(&app, id).is_empty());
    }
    for (x, y) in [(1130., 46.), (1130., 730.)] {
        let [red, green, _, _] = pixel(&app, x, y);
        assert!(red < 120 && green < 120, "coloured status at {x},{y}");
    }

    finish_scan(&mut app)?;
    assert_eq!(app.native_setup().phase(), SetupPhase::Fresh);
    assert!(
        app.native_setup()
            .capabilities
            .iter()
            .all(|badge| badge.level != CapabilityLevel::Checking)
    );
    Ok(())
}

#[test]
fn every_native_setup_state_offers_logs_a_report_and_updates() -> Result<()> {
    use native_setup_view::SetupPhase;

    let dir = tempfile::tempdir()?;
    let mut a = app(dir.path())?;
    let fresh = native_setup_ready_state(dir.path());
    let with = |change: &dyn Fn(&mut NativeSetupViewState)| {
        let mut state = fresh.clone();
        change(&mut state);
        state
    };
    for (expected, state) in [
        (SetupPhase::Fresh, fresh.clone()),
        (SetupPhase::Checking, with(&|s| s.scanning = true)),
        (SetupPhase::Checking, with(&|s| (s.scanning, s.ready_to_play) = (true, true))),
        (SetupPhase::Ready, with(&|s| s.ready_to_play = true)),
        (SetupPhase::Ready, with(&|s| (s.running, s.ready_to_play) = (true, true))),
        (SetupPhase::Running, with(&|s| s.running = true)),
        (SetupPhase::Failed, with(&|s| s.last_error = Some("Tool stopped".into()))),
        (SetupPhase::Blocked, with(&|s| s.source_status = Default::default())),
        (SetupPhase::Resumable, with(&|s| s.texture_packs_done = 3)),
    ] {
        a.open_native_setup(state);
        assert_eq!(a.native_setup().phase(), expected);
        frame(&mut a)?;
        assert_recovery_actions(&a);
    }
    Ok(())
}

#[test]
fn long_native_setup_errors_wrap_and_copy_in_full() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut a = app(dir.path())?;
    let error = format!(
        "The converter stopped while reading {} because {}",
        "segment/".repeat(30),
        "the staged runtime does not match the converted executable ".repeat(4)
    );
    let mut state = native_setup_ready_state(dir.path());
    state.last_error = Some(error.clone());
    a.open_native_setup(state);
    frame(&mut a)?;
    assert_recovery_actions(&a);
    assert_eq!(
        click(&mut a, native_setup_view::NATIVE_SETUP_COPY_ERROR)?,
        Action::Copy(error.clone())
    );

    let mut packet = FramePacket::with_capacity();
    packet.reset(smoke::SPEC, 1);
    let mut text = TextSystem::new();
    let mut p = Painter::new(&mut packet, &mut text);
    let token = design::font::CAPTION;
    let lines = paint::wrap_clamped(&mut p, &error, 540., token, 3);
    assert_eq!(lines.len(), 3);
    assert!(lines.iter().all(|line| p.measure(line, token, false) <= 540.));
    assert!(lines[2].ends_with('…') && error.starts_with(&lines[0]));
    assert_eq!(
        paint::wrap_clamped(&mut p, "Tool stopped", 540., token, 3),
        ["Tool stopped"]
    );
    Ok(())
}

#[test]
fn a_broken_native_setup_can_still_reach_logs_reports_and_updates() -> Result<()> {
    let fixture = NativeFixture::new(false)?;
    drop(fixture.set_up()?);
    fs::write(
        fixture.root.join(setup::TOOLS_DIR).join(setup::RUNTIME_DLL),
        b"replaced runtime",
    )?;
    let mut app = fixture.open()?;
    app.start_native_scan()?;
    finish_scan(&mut app)?;
    assert_eq!(app.page, Page::NativeSetup);
    assert!(app.release.is_none() && app.native_setup().error_message().is_some());

    frame(&mut app)?;
    assert_recovery_actions(&app);
    let Action::Open(log) = click(&mut app, LOGS)? else {
        bail!("setup log not opened")
    };
    assert_eq!(log, fixture.root.join("logs").join(setup::SETUP_LOG));

    let calls = Arc::new(AtomicUsize::new(0));
    app.http = Arc::new(CountingHttp(calls.clone()));
    app.update_fallback_api = None;
    click(&mut app, UPDATE_CHECK)?;
    let deadline = Instant::now() + Duration::from_secs(20);
    while app.update_job.is_some() {
        ensure!(Instant::now() < deadline, "The update check did not finish");
        app.poll()?;
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    app.ensure_update_allowed()?;
    app.game_running = true;
    assert!(app.ensure_update_allowed().is_err());
    app.game_running = false;

    frame(&mut app)?;
    click(&mut app, REPORT)?;
    let mut reported = Action::None;
    while app.busy() {
        ensure!(Instant::now() < deadline, "The report did not finish");
        reported = app.poll()?;
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(matches!(reported, Action::Reveal(path) if path.is_file()));
    Ok(())
}

#[cfg(unix)]
#[test]
fn updates_need_a_writable_install_folder() -> Result<()> {
    use std::os::unix::fs::PermissionsExt;

    let fixture = NativeFixture::new(false)?;
    let mut app = fixture.open()?;
    finish_scan(&mut app)?;
    app.ensure_update_allowed()?;
    let original = fs::metadata(&fixture.root)?.permissions();
    fs::set_permissions(&fixture.root, fs::Permissions::from_mode(0o555))?;
    let refused = app.ensure_update_allowed();
    fs::set_permissions(&fixture.root, original)?;
    assert!(format!("{:#}", refused.unwrap_err()).contains("not writable"));
    app.ensure_update_allowed()
}

#[test]
fn fresh_install_defaults_to_smart_prewarm_and_reveals_bug_reports_folder() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    assert_eq!(a.cfg.graphics.prewarm_tier, "smart");
    let (vars, _) = frontier::v07_env(&a.root, &a.cfg, &frontier::Host::default())?;
    assert_eq!(
        vars.get("LARP_PREWARM_TIER").map(String::as_str),
        Some("smart")
    );
    assert_eq!(a.bug_reports_dir(), d.path().join("bug-reports"));
    a.goto(Page::Tools);
    frame(&mut a)?;
    assert!(!parts(&a, BUG_REPORTS).is_empty());
    let Action::Open(opened) = click(&mut a, BUG_REPORTS)? else {
        bail!("expected Action::Open for BUG_REPORTS");
    };
    assert_eq!(opened, d.path().join("bug-reports"));
    assert!(opened.is_dir());
    Ok(())
}

#[test]
fn converted_game_crash_screen_gates_nvidia_heap_action_by_relevance_and_support() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut a = app(d.path())?;
    a.hw.vendor = Some(0x10de);
    let release = a.release.as_mut().unwrap();
    release.exe = d.path().join(core::native_setup::NATIVE_EXE);
    release.target = core::discover::LaunchTarget::NativeDirect;
    assert!(a.nv_heap_supported());

    a.crash = Some(preflight::decode_crash(
        0x887A0005_u32 as i32,
        d.path(),
        "nvidia",
    ));
    assert!(a.crash_fixes().contains(&Fix::Heap));

    a.crash = Some(preflight::decode_crash(
        0xC0000005_u32 as i32,
        d.path(),
        "nvidia",
    ));
    assert!(!a.crash_fixes().contains(&Fix::Heap));

    // Arbitrary unsupported executable leaf -> never offers Fix NVIDIA Shader Heap.
    a.release.as_mut().unwrap().exe = d.path().join("evil.exe");
    assert!(!a.nv_heap_supported());
    a.crash = Some(preflight::decode_crash(
        0x887A0005_u32 as i32,
        d.path(),
        "nvidia",
    ));
    assert!(!a.crash_fixes().contains(&Fix::Heap));
    Ok(())
}

#[test]
fn gui_start_returns_while_verification_is_blocked() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path().to_owned();
    let (entered, wait_for_entry) = mpsc::channel();
    let (resume, blocked) = mpsc::channel();
    let caller = std::thread::current().id();
    let startup = AppState::start_gui(root.clone(), move || {
        entered.send(std::thread::current().id())?;
        blocked.recv_timeout(Duration::from_secs(10))?;
        Ok(root.join("art"))
    })?;
    assert_ne!(
        wait_for_entry.recv_timeout(Duration::from_secs(10))?,
        caller
    );
    assert!(!startup.is_finished());
    resume.send(())?;
    let a = startup.join().unwrap()?;
    assert_eq!(a.page, Page::Home);
    Ok(())
}

#[test]
fn slider_changes_and_ticks_share_one_background_process_probe() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut a = app(dir.path())?;
    a.goto(Page::Display);
    let count = Arc::new(AtomicUsize::new(0));
    let ui = std::thread::current().id();
    let tick = |a: &mut AppState| {
        let count = count.clone();
        a.refresh_game_owner(move |_| {
            assert_ne!(std::thread::current().id(), ui);
            count.fetch_add(1, Ordering::SeqCst);
            Ok(())
        })
    };
    a.next_game_probe = Instant::now();
    tick(&mut a);
    let deadline = Instant::now() + Duration::from_secs(10);
    while a.game_probe.is_some() {
        ensure!(Instant::now() < deadline, "Process probe did not finish");
        tick(&mut a);
        std::thread::yield_now();
    }
    for i in 1..=20 {
        a.row_activate(key("frame_rate"), 1, Some(i as f32 / 100.))?;
        assert!(!tick(&mut a));
    }
    a.flush()?;
    assert_eq!(count.load(Ordering::SeqCst), 1);
    assert!(a.game_probe.is_none());
    let (exit, _) = launch(&mut a);
    assert!(a.process_running);
    *exit.lock().unwrap() = Some(0);
    assert_eq!(a.poll()?, Action::Restore);
    assert!(!a.process_running && a.next_game_probe <= Instant::now());
    Ok(())
}

#[test]
fn common_defaults_and_search_reach_every_advanced_setting() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut a = app(dir.path())?;
    assert!(!a.show_advanced);
    let mut common = 0;
    for page in PAGES.into_iter().filter(|page| page.list()) {
        a.goto(page);
        for item in a.items() {
            if let Item::Row(i) = item {
                assert!(ROWS[i].common() && !ROWS[i].about.is_empty());
                common += 1;
            }
        }
    }
    assert_eq!(common, 26);
    a.goto(Page::PreLaunch);
    for name in ["ultimate_edition", "vice_city_pack"] {
        assert!(a.items().contains(&Item::Row(key(name))), "{name} missing from Launch");
    }
    assert!(
        ROWS[key("stream_budget")]
            .about
            .contains("MB (0 = Automatic)")
    );
    a.goto(Page::Graphics);
    for (i, row) in ROWS.iter().enumerate() {
        a.settings_search = row.key.into();
        assert!(a.items().contains(&Item::Row(i)), "{}", row.key);
        assert_eq!(a.row_badge(i), (!row.common()).then_some("Advanced"));
    }
    a.settings_search.clear();
    frame(&mut a)?;
    click(&mut a, ADVANCED_TOGGLE)?;
    assert!(a.items().contains(&Item::Row(key("fg_camera"))));
    a.goto(Page::Display);
    assert!(a.items().contains(&Item::Row(key("hdr_peak_nits"))));
    frame(&mut a)?;
    click(&mut a, ADVANCED_TOGGLE)?;
    assert!(!a.items().contains(&Item::Row(key("hdr_peak_nits"))));
    for mib in [None, Some(0)] {
        a.hw.dedicated_mib = mib;
        assert!(a.recommendation_label().starts_with("Recommended preset: "));
    }
    Ok(())
}

#[test]
fn loon_pack_choices_survive_launcher_reopen() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut a = app(dir.path())?;
    a.goto(Page::PreLaunch);
    a.set_row(key("ultimate_edition"), "on")?;
    a.set_row(key("vice_city_pack"), "on")?;
    a.set_row(key("ultimate_edition"), "off")?;
    a.flush()?;
    drop(a);
    let cfg = crate::store::load_lmb(dir.path())?;
    assert_eq!(ROWS[key("ultimate_edition")].value(&cfg.document()), "off");
    assert_eq!(ROWS[key("vice_city_pack")].value(&cfg.document()), "on");
    Ok(())
}

#[test]
fn fresh_setup_has_no_invented_hardware_results() {
    let state = NativeSetupViewState::new(None);
    assert_eq!(state.filesystem_name, "Checking…");
    assert_eq!(state.free_space_text(), "Checking…");
    assert_eq!(launching::format_gib(54_169_444_352), "50.4 GB");
    assert_eq!(state.capabilities.len(), 5);
    assert!(
        state
            .capabilities
            .iter()
            .all(|badge| badge.status_text == "Checking…")
    );
}

#[test]
fn native_setup_respects_existing_quality_choices() -> Result<()> {
    for custom in [true, false] {
        let fixture = NativeFixture::new(false)?;
        let mut cfg = LmbConfig::default();
        if custom {
            ROWS[key("upscaler")].set(&mut cfg, "off");
        } else {
            preset_library::apply(&mut cfg, &BUILTIN_PRESETS[2]);
        }
        store::save_lmb(&fixture.root, &cfg, "Personal settings")?;
        let path = fixture.root.join("lmb.toml");
        let before = fs::read(&path)?;
        let a = fixture.set_up()?;
        assert!(a.recommendation.is_none());
        assert_eq!(fs::read(path)?, before);
    }
    Ok(())
}

#[test]
fn play_stops_optional_shaders_then_launches_once() -> Result<()> {
    let fixture = NativeFixture::new(false)?;
    let mut a = fixture.set_up()?;
    fixture
        .runner
        .wait_for_shader_cancel
        .store(true, Ordering::Relaxed);
    frame(&mut a)?;
    click(&mut a, NATIVE_SETUP_SHADER_MODE)?;
    fixture.bake_entered.recv_timeout(Duration::from_secs(20))?;
    frame(&mut a)?;
    assert!(a.native_setup().ready_to_play && a.native_busy());
    assert_eq!(click(&mut a, NATIVE_SETUP_PLAY)?, Action::None);
    assert!(a.native_setup.play_pending);
    assert_eq!(a.request_play()?, Action::None);
    let deadline = Instant::now() + Duration::from_secs(20);
    let mut plays = 0;
    while a.native_busy() {
        ensure!(Instant::now() < deadline, "Shader bake did not stop");
        plays += usize::from(a.poll()? == Action::Play);
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(plays, 1);
    assert_eq!(a.native_setup.shader_mode, ShaderSetupMode::RuntimeCompiler);
    a.preflight()
}

#[test]
fn verifying_existing_packs_moves_the_live_count_and_bar() -> Result<()> {
    use native_setup_view::{NATIVE_SETUP_BAKE, NATIVE_SETUP_CANCEL, SetupStageKind};

    let fixture = NativeFixture::new(false)?;
    for index in 0..57 {
        fs::write(
            fixture.source.join(format!("sub/{index:02}.ttpf")),
            b"synthetic texture archive",
        )?;
    }
    let mut app = fixture.open()?;
    fixture.rescan(&mut app, &fixture.source)?;
    fixture.resume.send(())?;
    app.activate_native_setup(NATIVE_SETUP_START)?;
    finish_task(&mut app)?;
    let packs = fixture.root.join(setup::PACKS_DIR).join("sub");
    fs::create_dir_all(&packs)?;
    for index in 0..57 {
        fs::write(packs.join(format!("{index:02}.txp")), [index; 128])?;
    }

    fixture
        .runner
        .packs_before_verify_pause
        .store(22, Ordering::Relaxed);
    app.activate_native_setup(NATIVE_SETUP_BAKE)?;
    assert_eq!(
        app.native_setup().texture_progress_text(),
        "Checking texture packs…"
    );
    assert_eq!(app.native_setup().texture_percent(), None);
    fixture.bake_entered.recv_timeout(Duration::from_secs(20))?;
    app.poll()?;
    let state = app.native_setup();
    assert_eq!(
        state.texture_progress_text(),
        "Verifying existing texture packs: 22 / 57"
    );
    assert_eq!(state.texture_percent(), Some(39));
    assert_eq!(state.texture_fraction(), 22.0 / 57.0);
    assert_eq!(
        state
            .stage(SetupStageKind::BakeTexturePacks)
            .status
            .badge_text(),
        "22/57"
    );
    assert!(state.current_item.contains("pack 23 of 57"));
    frame(&mut app)?;
    app.activate_native_setup(NATIVE_SETUP_CANCEL)?;
    finish_task(&mut app)?;
    assert_eq!(
        app.native_setup().texture_progress_text(),
        "22 / 57 texture packs ready — 35 remaining"
    );
    assert_eq!(app.native_setup().texture_percent(), Some(39));
    Ok(())
}

fn put_launcher_package(root: &Path) -> Result<()> {
    fs::write(root.join(setup::LAUNCHER_EXE), b"launcher")?;
    let files: serde_json::Map<_, _> = files_under(root)?
        .into_iter()
        .map(|(path, _)| {
            let name = path.to_string_lossy().replace('\\', "/");
            (name, serde_json::json!({}))
        })
        .collect();
    fs::write(
        root.join(setup::RELEASE_MANIFEST),
        serde_json::json!({
            "version": "0.8.3", "shader_cache_epoch": "fixture", "files": files,
        })
        .to_string(),
    )?;
    Ok(())
}

fn copy_tree(from: &Path, to: &Path) -> Result<()> {
    for (path, bytes) in files_under(from)? {
        let copy = to.join(path);
        fs::create_dir_all(copy.parent().unwrap())?;
        fs::write(copy, bytes)?;
    }
    Ok(())
}

fn restart_target(app: &mut AppState) -> Result<PathBuf> {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        ensure!(Instant::now() < deadline, "The launcher was not copied");
        if let Action::Restart(exe) = app.poll()? {
            return Ok(exe);
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn a_launcher_in_or_under_the_source_folder_is_never_ready_and_moves_to_a_sibling() -> Result<()> {
    use native_setup_view::{
        NATIVE_SETUP_BROWSE_INSTALL, SetupPhase, SourceFolderStatus::InstallInsideSource,
    };

    for nested in [false, true] {
        let mut fixture = NativeFixture::new(false)?;
        put_launcher_package(&fixture.root)?;
        if nested {
            let root = fixture.source.join("launcher");
            copy_tree(&fixture.root, &root)?;
            fixture.root = root;
        } else {
            copy_tree(&fixture.source, &fixture.root)?;
            fixture.source = fixture.root.clone();
        }
        let suggested = fixture
            .source
            .with_file_name(setup::SUGGESTED_INSTALL);
        let mut app = fixture.open()?;
        if nested {
            fixture.rescan(&mut app, &fixture.source)?;
        } else {
            finish_scan(&mut app)?;
            app.start_native_scan()?;
            finish_scan(&mut app)?;
        }
        let state = app.native_setup();
        assert_eq!(state.source_dir.as_ref(), Some(&fixture.source));
        assert_eq!(
            state.source_status,
            InstallInsideSource {
                suggested: Some(suggested.clone())
            }
        );
        assert_eq!(
            state.source_status.pill_label(),
            "Choose different install folder"
        );
        assert_eq!(state.phase(), SetupPhase::Blocked);
        assert!(!state.can_start_or_resume());
        assert!(
            state
                .blocked_summary()
                .unwrap()
                .contains(suggested.to_str().unwrap())
        );
        frame(&mut app)?;
        assert_buttons_are_apart(&app);
        assert!(parts(&app, NATIVE_SETUP_START).is_empty());
        app.activate_native_setup(NATIVE_SETUP_START)?;
        assert!(!app.busy());
        assert_eq!(
            click(&mut app, NATIVE_SETUP_BROWSE_INSTALL)?,
            Action::PickNativeInstall
        );
        assert!(
            app.choose_native_install(&fixture.source.join("sub"))
                .is_err()
        );

        frame(&mut app)?;
        assert_eq!(click(&mut app, NATIVE_SETUP_MOVE_INSTALL)?, Action::None);
        assert_eq!(
            restart_target(&mut app)?,
            suggested.join(setup::LAUNCHER_EXE)
        );
        assert!(fixture.root.join(setup::LAUNCHER_EXE).is_file());
        assert!(!suggested.join(setup::SOURCE_EXE).exists());
        drop(app);

        fixture.root = suggested;
        let mut moved = fixture.open()?;
        finish_scan(&mut moved)?;
        moved.start_native_scan()?;
        finish_scan(&mut moved)?;
        let state = moved.native_setup();
        assert_eq!(state.source_dir.as_ref(), Some(&fixture.source));
        assert_eq!(state.source_status.pill_label(), "Ready");
        assert_eq!(state.primary_action(), Some(SetupUiAction::StartSetup));
    }
    Ok(())
}

#[test]
fn an_install_conflict_accepts_an_empty_folder_and_explains_a_missing_package() -> Result<()> {
    let mut fixture = NativeFixture::new(false)?;
    copy_tree(&fixture.source, &fixture.root)?;
    fixture.source = fixture.root.clone();
    let mut app = fixture.open()?;
    fixture.rescan(&mut app, &fixture.source)?;
    assert_eq!(app.native_setup().suggested_install(), None);
    assert_eq!(app.native_setup().primary_action(), None);
    frame(&mut app)?;
    assert!(parts(&app, NATIVE_SETUP_MOVE_INSTALL).is_empty());
    assert_eq!(
        click(&mut app, NATIVE_SETUP_CHOOSE_INSTALL)?,
        Action::PickNativeInstall
    );

    put_launcher_package(&fixture.root)?;
    let chosen = fixture.root.with_file_name("chosen");
    fs::create_dir(&chosen)?;
    assert_eq!(app.choose_native_install(&chosen)?, Action::None);
    assert_eq!(restart_target(&mut app)?, chosen.join(setup::LAUNCHER_EXE));
    Ok(())
}
