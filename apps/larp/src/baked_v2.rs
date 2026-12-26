//! Cut 10c. Only the direct, pre-entry startup path may publish these tables.
//! The static imports identify the set, not its order (PE imports are sorted).
//! HAL checks every (title, continuation) pair in manifest order before it
//! publishes any target. No entry falls back to calling its own patched RVA.
use super::*;
use crate::{
    copyback, heap_events as heap, hooks as h, jobpool, letterbox, mips, pieces, poolfix, poolfull, subrender as sr, title_opt as opt,
    weather,
};
use anyhow::{bail, ensure};
use larp_hle::hal_bridge::{HalSession, is_hal_dll};
use larp_loader::{LoadedImage, callhook::Regs};
use larp_pe::{ImportSymbol, SectionInfo};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{
    AtomicUsize,
    Ordering::{Acquire, Release},
};
use windows_sys::Win32::System::Memory::*;

#[path = "baked_v2/m6.rs"]
mod m6;

const SIZE: usize = 1216 + 65535 * 8;
const PAGE: usize = 4096;
const M6: std::ops::Range<usize> = 272..294;
const ROWS: usize = 387;

unsafe fn pristine(p: *const u8) -> Result<()> {
    ensure!(
        unsafe {
            p.cast::<[u8; 8]>().read() == *b"NVIBC001"
                && p.add(8).cast::<[u32; 9]>().read() == [1, SIZE as u32, 64, 32, 35, 1216, 65535, 8, 0]
        },
        "invalid or previously published .nvbc"
    );
    Ok(())
}
fn section<'a>(sections: &'a [SectionInfo], size: u32, name: &str, flags: u32) -> Result<&'a SectionInfo> {
    let mut it = sections.iter().filter(|s| s.name == name);
    let s = it.next().with_context(|| format!("missing {name}"))?;
    ensure!(
        it.next().is_none()
            && s.characteristics == flags
            && s.rva != 0
            && s.rva.is_multiple_of(PAGE as u32)
            && s.virtual_size > 0
            && s.file_size >= s.virtual_size,
        "invalid or duplicate {name}"
    );
    let end = s
        .rva
        .checked_add(s.file_size)
        .filter(|&n| n <= size)
        .context("section outside image")?;
    for other in sections.iter().filter(|o| !std::ptr::eq(*o, s)) {
        let limit = other
            .rva
            .checked_add(other.virtual_size.max(other.file_size))
            .context("invalid section range")?;
        ensure!(limit <= s.rva || other.rva >= end, "{name} overlaps {}", other.name);
    }
    Ok(s)
}

fn pages(at: usize, len: usize, code: bool) -> Result<usize> {
    ensure!(at != 0 && at.is_multiple_of(PAGE) && len != 0, "invalid page range");
    let end = at.checked_add(len).context("page range overflow")?;
    let mut count = 0;
    for page in (at..end).step_by(PAGE) {
        let mut m = MEMORY_BASIC_INFORMATION::default();
        let n = size_of_val(&m);
        ensure!(
            unsafe { VirtualQuery(page as _, &mut m, n) } == n && m.State == MEM_COMMIT && m.RegionSize >= PAGE,
            "unmapped page {page:#x}"
        );
        let p = m.Protect;
        if code {
            ensure!(
                p & (PAGE_EXECUTE_READWRITE | PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_WRITECOPY) == 0,
                "writable code page {page:#x} protection {p:#x}"
            );
            ensure!(p & (0xff | PAGE_GUARD) == PAGE_EXECUTE_READ, "invalid code protection at {page:#x}");
        } else {
            ensure!(
                matches!(p, PAGE_READWRITE | PAGE_WRITECOPY),
                ".nvbc must be writable, NX and unguarded"
            );
        }
        count += 1;
    }
    Ok(count)
}

pub(super) struct Boot {
    cells: usize,
    text: usize,
    length: usize,
    nvi: usize,
    nvi_len: usize,
    m6: bool,
}
impl Boot {
    pub(super) fn detect(image: &LoadedImage) -> Result<Option<Self>> {
        let info = image.info();
        if !info.sections.iter().any(|s| s.name == ".nvbc") {
            return Ok(None);
        }
        let get = |name, flags| section(&info.sections, info.size_of_image, name, flags);
        let data = get(".nvbc", 0xc0000040)?;
        ensure!(data.virtual_size as usize == SIZE, "wrong .nvbc length");
        let code = get(".text", 0x60000020)?;
        let base = image.base();
        base.checked_add(info.size_of_image as usize).context("image wraps")?;
        let cells = base + data.rva as usize;
        pages(cells, SIZE, false)?;
        ensure!(
            code.rva == 0x1000 && code.virtual_size == 0x5f3f966,
            "unexpected retail .text extent"
        );
        let text = base + code.rva as usize;
        let length = code.virtual_size as usize;
        pages(text, length, true)?;
        let adapters = get(".nvi", 0x60000020)?;
        let nvi = base + adapters.rva as usize;
        let nvi_len = adapters.virtual_size as usize;
        pages(nvi, nvi_len, true).context(".nvi")?;
        let names = |modules: &[larp_pe::ImportModule]| {
            modules
                .iter()
                .filter(|m| is_hal_dll(&m.dll))
                .flat_map(|m| &m.entries)
                .filter_map(|e| match &e.symbol {
                    ImportSymbol::Name { name, .. } if name.starts_with("cut10") || name.starts_with("m6_") => {
                        Some((name.clone(), e.iat_slot_rva))
                    }
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        ensure!(names(&info.delay_imports).is_empty(), "delay-loaded extra imports");
        let found = names(&info.imports);
        let m6 = found.iter().any(|(s, _)| s.starts_with("m6_"));
        let mut imports: BTreeMap<_, _> = found.iter().map(|(name, iat)| (name.as_str(), *iat)).collect();
        ensure!(imports.len() == found.len(), "duplicate extra import");
        let iats = get(".nvid", 0xc0000040)?;
        let mut seen = BTreeSet::new();
        for row in plan(m6) {
            let slot = imports.remove(row.name).with_context(|| format!("missing {}", row.name))?;
            ensure!(
                slot.is_multiple_of(8)
                    && slot
                        .checked_sub(iats.rva)
                        .and_then(|off| off.checked_add(8))
                        .is_some_and(|end| end <= iats.virtual_size)
                    && seen.insert(slot)
                    && row.iat(image) == Some(slot),
                "misdirected extra detour {}",
                row.name
            );
        }
        ensure!(imports.is_empty(), "unexpected extra imports");
        // Verify the mapped section before initializing any direct-only runtime state.
        // HAL checks the full pristine template before writing.
        unsafe { pristine(cells as *const u8)? };
        larp_gpu::configure_m6(m6);
        Ok(Some(Self {
            cells,
            text,
            length,
            nvi,
            nvi_len,
            m6,
        }))
    }
    pub(super) fn count(&self) -> usize {
        if self.m6 { ROWS } else { ROWS - M6.len() }
    }
    pub(super) fn audit(&self) -> Result<(usize, usize)> {
        let n = pages(self.text, self.length, true).context(".text")?;
        let adapters = pages(self.nvi, self.nvi_len, true).context(".nvi")?;
        tracing::info!("larp: verified .nvi ({adapters} RX pages, 0 writable)");
        let m = self.count();
        tracing::info!("larp: verified 100% read-only .text ({n} pages, 0 writable, {m} HAL v2 callbacks, 35 .nvbc cells)");
        Ok((n, adapters))
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Binding {
    title: u32,
    continuation: u32,
    entry: usize,
}
#[repr(C)]
struct Registration {
    version: u32,
    size: u32,
    count: usize,
    slots: *const Binding,
}
const _: () = {
    assert!(size_of::<Binding>() == 16 && size_of::<Registration>() == 24);
};
type Configure = unsafe extern "system" fn(*mut u8, usize, *const u64, usize) -> i32;
pub(super) struct Hal {
    configure: Configure,
    continuation: unsafe extern "system" fn(u32) -> u32,
    register: unsafe extern "system" fn(*const Registration) -> i32,
}
impl Hal {
    pub(super) fn from_session(session: &HalSession) -> Result<Self> {
        unsafe {
            Self::resolve(|name| {
                session.resolve_symbol(&ImportSymbol::Name {
                    hint: 0,
                    name: name.to_owned(),
                })
            })
        }
    }
    unsafe fn resolve(mut get: impl FnMut(&str) -> Option<usize>) -> Result<Self> {
        let mut export = |name: &str| get(name).filter(|&p| p != 0).with_context(|| format!("missing {name}"));
        // The loaded module is the same pinned HAL whose IAT we validated.
        unsafe {
            let version: unsafe extern "system" fn() -> u32 = std::mem::transmute(export("nvi_hal_extra_abi_version")?);
            ensure!(version() == 2, "unsupported extra ABI");
            Ok(Self {
                configure: std::mem::transmute(export("nvi_hal_configure_boot_v1")?),
                continuation: std::mem::transmute(export("nvi_hal_extra_continuation_rva")?),
                register: std::mem::transmute(export("nvi_hal_register_extra_detours")?),
            })
        }
    }
    unsafe fn publish(&self, cells: usize, values: &[u64; 35]) -> Result<()> {
        let p = cells as *mut u8;
        // HAL additionally compares all descriptor defaults, bounds, padding,
        // reserved alias storage and cross-field constraints before writing.
        unsafe {
            pristine(p)?;
            let hr = (self.configure)(p, SIZE, values.as_ptr(), values.len());
            ensure!(hr == 0 && p.add(40).cast::<u32>().read() == 1, ".nvbc rejected ({hr:#x})");
            for (i, &v) in values.iter().enumerate() {
                ensure!(p.add(80 + i * 32).cast::<u64>().read() == v, "wrong boot cell {i}")
            }
        }
        Ok(())
    }
    fn bind(&self, m6: bool, slots: &[Binding]) -> Result<()> {
        ensure!(
            plan(m6).map(|r| r.rva).eq(slots.iter().map(|s| s.title)),
            "wrong extra callback order or count"
        );
        ensure!(slots.iter().all(|s| s.entry != 0), "null extra callback");
        let reg = Registration {
            version: 2,
            size: size_of::<Registration>() as _,
            count: slots.len(),
            slots: slots.as_ptr(),
        };
        let hr = unsafe { (self.register)(&reg) };
        ensure!(hr == 0, "HAL rejected extra registration ({hr:#x})");
        Ok(())
    }
}

fn cells(series_s: bool, res: Option<(u32, u32)>, threads: usize, pause: bool) -> Result<[u64; 35]> {
    let hud = larp_hle::settings::legacy_ui_size(larp_hle::modules::d3d12x::native_wide_hud());
    cells_with_hud(series_s, res, threads, pause, hud)
}

/// `hud`: the size of the interface plane. All of the image's reads of it, the
/// settings copy and the pool below take this one value.
fn cells_with_hud(
    series_s: bool,
    res: Option<(u32, u32)>,
    threads: usize,
    pause: bool,
    hud: (u32, u32),
) -> Result<[u64; 35]> {
    let stock = if series_s { (1920, 1080) } else { (3840, 2160) };
    let output = res.unwrap_or(stock);
    let display = is_native_ultrawide(output);
    // Past 16:9 the title narrows the interface window to the middle unless told not to.
    let wide_hud = u64::from(hud.0) * 9 > u64::from(hud.1) * 16;
    ensure!(!wide_hud || (display && !series_s), "a wide interface needs a native ultrawide output on Series X");
    ensure!(
        (1..=16384).contains(&output.0) && (1..=16384).contains(&output.1),
        "unsupported output size"
    );
    ensure!((1..=8).contains(&threads), "unsupported recording thread count");
    let mut pools = [0x5200000u64, 0x4000000];
    if output != stock {
        pools[usize::from(!series_s)] = u64::from(if display {
            h::ui_pool_bytes_for_layout(hud, output)
        } else {
            h::ui_pool_bytes_for(output.0, output.1)
        });
    }
    let pair = |(w, h): (u32, u32)| u64::from(w) | (u64::from(h) << 32);
    let expanded = threads > sr::BUILT;
    let env = |key| std::env::var(key).ok();
    let bars = letterbox::resolve_mode(env("LARP_NO_LETTERBOX").as_deref(), env("LARP_ULTRAWIDE_LETTERBOX").as_deref())
        .unwrap_or(letterbox::Mode::Auto);
    // Indices are part of NVIBC001. The HAL enforces the corresponding
    // descriptor names, defaults and maxima on the complete mapped section.
    let mut v = [
        // 0..8: sizes, display override, temporal scale, model pools, HUD overrides.
        pair(hud),
        pair(output),
        display as u64,
        if display { 0x3f800000 } else { 0x3f2aaaab },
        pools[0],
        pools[1],
        // The pool is sized for exactly these surfaces, so its check stays on.
        0,
        wide_hud as u64,
        // 8..16: alias counts, pieces, bars, audio, weather, pause, compaction.
        h::ALIAS_PAGES as u64,
        h::ALIAS_PAGES as u64,
        1,
        letterbox::should_apply(bars, res) as u64,
        1,
        weather::env_enabled() as u64,
        pause as u64,
        opt::env_default_on("LARP_GUT_DYN_COMPACTION") as u64,
        // 16..21: recording count, context mask, rank, async, expansion.
        threads as u64,
        (1 << threads) - 1,
        if expanded { 9 } else { 4 },
        (!expanded) as u64,
        expanded as u64,
        // 21..26: radio, route, speaker, RT prefetch, child guard.
        0,
        2,
        0,
        opt::env_opt_in("LARP_RT_COLLECTOR_PREFETCH") as u64,
        (env("LARP_CHILD_GUARD").as_deref().map(str::trim) != Some("0")) as u64,
        // 26..35: six object sizes and three particle-array offsets.
        0x73c0,
        0x9960,
        0x2be0,
        0x2b90,
        0x860,
        0x2b7b0,
        0x295e8,
        0x295fc,
        0x29610,
    ];
    if expanded {
        v[26..].copy_from_slice(&[0x11510, 0xc290, 0xc2a0, 0xc260, 0x910, 0x2b8a0, 0x2b7b0, 0x2b818, 0x2b880])
    }
    Ok(v)
}

#[derive(Clone, Copy)]
struct Row {
    rva: u32,
    name: &'static str,
    kind: Kind,
    continuation: bool,
}
#[derive(Clone, Copy)]
enum Kind {
    Typed,
    Before(usize),
    Replay(usize),
    M6(usize),
    Call(u32),
    Observer,
    Indirect,
    After,
    Track,
    Shadow,
    Speaker,
}
impl Row {
    // Cut 10c template offsets. Follow the mapped E8/E9 and then the
    // adapter's FF15/FF25 operand to the actual IAT, independent of layout.
    fn iat(&self, image: &LoadedImage) -> Option<u32> {
        let r = self.rva;
        let (delta, op, inside) = match self.kind {
            Kind::Before(_) | Kind::Typed | Kind::Replay(_) | Kind::M6(_) => {
                let delta = match r {
                    0x4d9da60 => -5,
                    0x4fa8650 => -55,
                    _ => 0,
                };
                if delta != 0 && read_baked_code(image, ".text", r) != Some([0xeb, (delta - 2) as u8]) {
                    return None;
                }
                (delta, 0xe9, 0)
            }
            Kind::Call(_) => (if r == 0x221c3b9 { 4 } else { 0 }, if r == 0x5cb302b { 0xe9 } else { 0xe8 }, 0),
            Kind::Indirect => match r {
                0xdab0ee => (1, 0xe8, 143),
                0xdab157 => (12, 0xe8, 154),
                0x63e71 | 0x2570357 | 0x258dc16 => (2, 0xe8, 124),
                0x256fb79 | 0x256fbd5 | 0x2570651 => (5, 0xe8, 127),
                _ => (0, 0xe8, 122),
            },
            Kind::Observer => (0, 0xe8, 116),
            Kind::After => (0, 0xe8, 35),
            Kind::Shadow => (0, 0xe8, 131),
            Kind::Track => (0, 0xe8, if r < 0x4dbe000 { 134 } else { 135 }),
            Kind::Speaker => (-12, 0xe8, 140),
        };
        let site = r.checked_add_signed(delta)?;
        let branch = read_baked_code::<5>(image, ".text", site)?;
        if branch[0] != op {
            return None;
        }
        let rel = |at: u32, bytes: &[u8]| at.checked_add_signed(i32::from_le_bytes(bytes.try_into().ok()?));
        let stub = rel(site.checked_add(5)?, &branch[1..])?;
        read_baked_code::<1>(image, ".nvi", stub)?;
        let at = stub.checked_add(inside)?;
        let jump = read_baked_code::<6>(image, ".nvi", at)?;
        if jump[..2] != [0xff, if inside == 0 { 0x25 } else { 0x15 }] {
            return None;
        }
        rel(at.checked_add(6)?, &jump[2..])
    }
}
fn plan(m6: bool) -> impl Iterator<Item = &'static Row> {
    PLAN.iter().enumerate().filter(move |(i, _)| m6 || !M6.contains(i)).map(|(_, r)| r)
}

// The app and larp-loader link the same replay thunk. Keep this repr(C)
// prefix in sync with replay::Entry. The thunk consumes its address in R11.
#[repr(C)]
struct Replay {
    original: AtomicUsize,
    dirty: std::sync::atomic::AtomicU32,
}
const _: () = {
    assert!(size_of::<Replay>() == 16 && std::mem::offset_of!(Replay, dirty) == 8);
};
static REPLAY: [Replay; 100] = [const {
    Replay {
        original: AtomicUsize::new(0),
        dirty: std::sync::atomic::AtomicU32::new(0),
    }
}; 100];
unsafe extern "C" {
    fn larp_replay_thunk();
}
macro_rules! replay{
    ($n:literal)=>{{
        #[unsafe(naked)]
        unsafe extern "system" fn adapter(){
            core::arch::naked_asm!("lea r11, [rip+{table}+{offset}]","jmp {thunk}",
                table=sym REPLAY,offset=const $n*size_of::<Replay>(),thunk=sym larp_replay_thunk);
        }
        adapter as *const () as usize
    }}
}
fn replay_entries() -> [usize; 100] {
    [
        replay!(0),
        replay!(1),
        replay!(2),
        replay!(3),
        replay!(4),
        replay!(5),
        replay!(6),
        replay!(7),
        replay!(8),
        replay!(9),
        replay!(10),
        replay!(11),
        replay!(12),
        replay!(13),
        replay!(14),
        replay!(15),
        replay!(16),
        replay!(17),
        replay!(18),
        replay!(19),
        replay!(20),
        replay!(21),
        replay!(22),
        replay!(23),
        replay!(24),
        replay!(25),
        replay!(26),
        replay!(27),
        replay!(28),
        replay!(29),
        replay!(30),
        replay!(31),
        replay!(32),
        replay!(33),
        replay!(34),
        replay!(35),
        replay!(36),
        replay!(37),
        replay!(38),
        replay!(39),
        replay!(40),
        replay!(41),
        replay!(42),
        replay!(43),
        replay!(44),
        replay!(45),
        replay!(46),
        replay!(47),
        replay!(48),
        replay!(49),
        replay!(50),
        replay!(51),
        replay!(52),
        replay!(53),
        replay!(54),
        replay!(55),
        replay!(56),
        replay!(57),
        replay!(58),
        replay!(59),
        replay!(60),
        replay!(61),
        replay!(62),
        replay!(63),
        replay!(64),
        replay!(65),
        replay!(66),
        replay!(67),
        replay!(68),
        replay!(69),
        replay!(70),
        replay!(71),
        replay!(72),
        replay!(73),
        replay!(74),
        replay!(75),
        replay!(76),
        replay!(77),
        replay!(78),
        replay!(79),
        replay!(80),
        replay!(81),
        replay!(82),
        replay!(83),
        replay!(84),
        replay!(85),
        replay!(86),
        replay!(87),
        replay!(88),
        replay!(89),
        replay!(90),
        replay!(91),
        replay!(92),
        replay!(93),
        replay!(94),
        replay!(95),
        replay!(96),
        replay!(97),
        replay!(98),
        replay!(99),
    ]
}

struct Before {
    observer: AtomicUsize,
    original: AtomicUsize,
}
static BEFORE: [Before; 11] = [const {
    Before {
        observer: AtomicUsize::new(0),
        original: AtomicUsize::new(0),
    }
}; 11];
// Flags and seven volatile GPRs form Regs immediately below the real
// return address. The observer may rewrite that address. Reserve separate
// home and vector space, with RSP aligned at the nested Win64 call.
macro_rules! before{
    ($n:literal)=>{{
        #[unsafe(naked)]
        unsafe extern "system" fn adapter(){
            core::arch::naked_asm!(
                "pushfq","push rax","push rcx","push rdx","push r8","push r9","push r10","push r11",
                "sub rsp,136",
                "movdqu [rsp+32],xmm0","movdqu [rsp+48],xmm1","movdqu [rsp+64],xmm2",
                "movdqu [rsp+80],xmm3","movdqu [rsp+96],xmm4","movdqu [rsp+112],xmm5",
                "lea rcx,[rsp+136]","call qword ptr [rip+{slots}+{observer}]",
                "movdqu xmm0,[rsp+32]","movdqu xmm1,[rsp+48]","movdqu xmm2,[rsp+64]",
                "movdqu xmm3,[rsp+80]","movdqu xmm4,[rsp+96]","movdqu xmm5,[rsp+112]",
                "add rsp,136","pop r11","pop r10","pop r9","pop r8","pop rdx","pop rcx","pop rax","popfq",
                "jmp qword ptr [rip+{slots}+{original}]",
                slots=sym BEFORE, observer=const $n*size_of::<Before>()+std::mem::offset_of!(Before,observer),
                original=const $n*size_of::<Before>()+std::mem::offset_of!(Before,original));
        }
        adapter as *const () as usize
    }}
}
fn before_entries() -> [usize; 11] {
    [
        before!(0),
        before!(1),
        before!(2),
        before!(3),
        before!(4),
        before!(5),
        before!(6),
        before!(7),
        before!(8),
        before!(9),
        before!(10),
    ]
}

extern "system" fn observe(_: *mut Regs) {}
extern "system" fn indirect(_: *mut Regs, _: usize, _: usize) {}
extern "system" fn built(first: usize, cookie: u32) {
    sr::built(first, cookie as usize)
}
extern "system" fn track_made(first: usize, cookie: u32) {
    sr::track_made(first, cookie as usize)
}

macro_rules! ptr {
    ($f:expr) => {
        $f as *const () as usize
    };
}
#[derive(Default)]
struct Targets(BTreeMap<u32, usize>);
impl Targets {
    fn put(&mut self, rva: u32, p: usize) {
        assert!(p != 0 && self.0.insert(rva, p).is_none(), "duplicate/null callback {rva:#x}");
    }
    fn before(&mut self, rva: u32, f: larp_loader::callhook::Before) {
        self.put(rva, ptr!(f));
    }
}
struct Originals(BTreeMap<u32, usize>);
impl Originals {
    fn get(&self, rva: u32) -> usize {
        self.0[&rva]
    }
    fn load(hal: &Hal, m6: bool, nvi: &SectionInfo, base: usize) -> Result<Self> {
        let mut map = BTreeMap::new();
        let mut seen = BTreeSet::new();
        for row in plan(m6) {
            let cont = unsafe { (hal.continuation)(row.rva) };
            ensure!((cont != 0) == row.continuation, "unexpected continuation for {}", row.name);
            if cont != 0 {
                ensure!(
                    cont.checked_sub(nvi.rva).is_some_and(|x| x < nvi.virtual_size) && seen.insert(cont),
                    "invalid continuation for {}",
                    row.name
                );
                map.insert(row.rva, base + cont as usize);
            }
        }
        Ok(Self(map))
    }
}

fn assemble(
    base: usize,
    m6: bool,
    bridge: Option<&[usize]>,
    originals: &Originals,
    mut targets: Targets,
    replay: &[(usize, u32)],
    expanded: bool,
) -> Result<Vec<Binding>> {
    let mut slots = Vec::with_capacity(ROWS);
    let mut replay_masks: BTreeMap<_, _> = replay.iter().copied().collect();
    ensure!(
        replay.len() == 100 && replay_masks.len() == 100 && replay_masks.get(&0x4fa8650) == Some(&0),
        "unexpected replay table"
    );
    let replays = replay_entries();
    let observers = before_entries();
    let stock;
    let bridge = match (m6, bridge) {
        (true, Some(b)) if b.len() == 22 && !b.contains(&0) => b,
        (true, None) => {
            stock = stock_m6(base);
            &stock
        }
        (false, None) => &[] as &[usize],
        _ => bail!("M6 callback set differs from image"),
    };
    for &Row {
        rva,
        kind,
        name,
        continuation,
    } in plan(m6)
    {
        let original = if continuation { originals.get(rva) } else { 0 };
        let supplied = targets.0.remove(&rva);
        let entry = match kind {
            Kind::Typed => supplied.unwrap_or(original),
            Kind::Before(i) => {
                BEFORE[i].original.store(original, Release);
                BEFORE[i].observer.store(supplied.unwrap_or(ptr!(observe)), Release);
                observers[i]
            }
            Kind::Replay(i) => {
                let mask = replay_masks.remove(&(rva as usize)).context("unknown replay setter")?;
                REPLAY[i].dirty.store(mask, Release);
                REPLAY[i].original.store(original, Release);
                if expanded { replays[i] } else { original }
            }
            Kind::M6(i) => bridge[i],
            Kind::Call(target) => supplied.unwrap_or(base + target as usize),
            Kind::Observer => supplied.unwrap_or(ptr!(observe)),
            Kind::Indirect => supplied.unwrap_or(ptr!(indirect)),
            Kind::After => {
                if rva == 0x48d881 {
                    ptr!(track_made)
                } else {
                    ptr!(built)
                }
            }
            Kind::Track => ptr!(sr::track_cell),
            Kind::Shadow => ptr!(sr::shadow_view),
            Kind::Speaker => ptr!(speaker),
        };
        ensure!(entry != 0 && entry != base + rva as usize, "missing or recursive callback {name}");
        slots.push(Binding {
            title: rva,
            continuation: if continuation { (original - base) as u32 } else { 0 },
            entry,
        });
    }
    ensure!(targets.0.is_empty() && replay_masks.is_empty(), "unmatched callback or replay row");
    Ok(slots)
}
// c60b377: cut10_runtime_entry_detours, optional ring + escaped +
// readbacks, cut10c_calls. Keep in plan order, never PE name order.
const fn row(rva: u32, name: &'static str, kind: Kind, continuation: bool) -> Row {
    Row {
        rva,
        name,
        kind,
        continuation,
    }
}
#[rustfmt::skip]
static PLAN:[Row;ROWS]=[
    row(0x4b40,"cut10_hooks_critical_lock_hook_4b40",Kind::Typed,false),
    row(0x31890,"cut10_heap_events_view_finished_31890",Kind::Typed,true),
    row(0x31e30,"cut10_hooks_frameheap_alloc_hook_31e30",Kind::Typed,true),
    row(0x47640,"cut10_copyback_set_b_sampled_47640",Kind::Typed,true),
    row(0x57300,"cut10_heap_events_kicking_57300",Kind::Typed,true),
    row(0x60780,"cut10_heap_events_phase_submitting_60780",Kind::Typed,true),
    row(0x6dc20,"cut10_pieces_create_6dc20",Kind::Typed,false),
    row(0x94460,"cut10_heap_events_kicking_async_94460",Kind::Typed,true),
    row(0xb4670,"cut10_mips_fill0_b4670",Kind::Typed,false),
    row(0xb46e0,"cut10_mips_fill1_b46e0",Kind::Typed,false),
    row(0xb4760,"cut10_mips_fill2_b4760",Kind::Typed,false),
    row(0xfcf00,"cut10_hooks_mip_eligible_fcf00",Kind::Typed,true),
    row(0xfcfb0,"cut10_hooks_mip_add_entry_fcfb0",Kind::Typed,true),
    row(0x102830,"cut10_hooks_global_table_bound_compute_102830",Kind::Typed,true),
    row(0x121c70,"cut10_mips_release_levels_121c70",Kind::Typed,false),
    row(0x122ce0,"cut10_mips_residency_update_122ce0",Kind::Typed,false),
    row(0x123730,"cut10_mips_readback_once_123730",Kind::Typed,false),
    row(0x14c640,"cut10_hooks_pager_alloc_map_14c640",Kind::Typed,false),
    row(0x1f2960,"cut10_mips_fill3_1f2960",Kind::Typed,false),
    row(0x1f6130,"cut10_heap_events_discarding_1f6130",Kind::Typed,true),
    row(0x206ea0,"cut10_subrender_replay_206ea0",Kind::Replay(0),true),
    row(0x209050,"cut10_subrender_replay_209050",Kind::Replay(1),true),
    row(0x22c990,"cut10_hooks_taken_rings_made_22c990",Kind::Typed,true),
    row(0x2a42d0,"cut10_heap_events_enqueueing_lists_2a42d0",Kind::Typed,true),
    row(0x2dec90,"cut10_mips_fill4_2dec90",Kind::Typed,false),
    row(0x325090,"cut10_mips_init_loaded_325090",Kind::Typed,false),
    row(0x369a50,"cut10_subrender_light_parity_marker_369a50",Kind::Typed,true),
    row(0x4d5880,"cut10_hooks_global_table_bound_gfx_4d5880",Kind::Typed,true),
    row(0x4f6c90,"cut10_hooks_settings_asked_4f6c90",Kind::Typed,true),
    row(0x607530,"cut10_heap_events_enqueueing_batch_607530",Kind::Typed,true),
    row(0x6aff40,"cut10_hle_native_settings_preview_hdr_predicate_6aff40",Kind::Typed,true),
    row(0x6eb570,"cut10_pieces_uav_alias_6eb570",Kind::Typed,false),
    row(0x7e93f0,"cut10_hooks_upscaler_mode_picked_7e93f0",Kind::Typed,true),
    row(0x812620,"cut10_hooks_ingame_ticking_812620",Kind::Typed,true),
    row(0x8317a0,"cut10_before_hooks_first_person_select_8317a0",Kind::Before(0),true),
    row(0x8cbed0,"cut10_subrender_replay_8cbed0",Kind::Replay(2),true),
    row(0x8cc5d0,"cut10_subrender_replay_8cc5d0",Kind::Replay(3),true),
    row(0x9782f0,"cut10_mips_wind_levels_9782f0",Kind::Typed,false),
    row(0x978e60,"cut10_subrender_replay_978e60",Kind::Replay(4),true),
    row(0x979650,"cut10_copyback_copy_from_texture_979650",Kind::Typed,false),
    row(0x9799e0,"cut10_hooks_readback_dest_9799e0",Kind::Typed,false),
    row(0x9b1cc0,"cut10_hooks_vertex_copy_filled_0_9b1cc0",Kind::Typed,true),
    row(0xa689c0,"cut10_subrender_replay_a689c0",Kind::Replay(5),true),
    row(0xad5100,"cut10_vehfree_freed_ad5100",Kind::Typed,true),
    row(0xb5a5d0,"cut10_title_opt_hook_pso_lookup_b5a5d0",Kind::Typed,true),
    row(0xb99f80,"cut10_hle_modules_gameinput_haptics_radio_update_b99f80",Kind::Typed,true),
    row(0xbc0380,"cut10_hooks_slot_ensuring_bc0380",Kind::Typed,true),
    row(0xbfafb0,"cut10_hooks_bvh_freed_bfafb0",Kind::Typed,true),
    row(0xc32580,"cut10_poolfull_take_c32580",Kind::Typed,true),
    row(0xcab420,"cut10_hooks_settings_updated_cab420",Kind::Typed,true),
    row(0xcbbfe0,"cut10_hooks_object_rings_made_cbbfe0",Kind::Typed,true),
    row(0xcbc970,"cut10_hooks_taken_rings_made_cbc970",Kind::Typed,true),
    row(0xcc8170,"cut10_poolfix_hook_frameheap_layout_init_cc8170",Kind::Typed,true),
    row(0xe4e3d0,"cut10_before_hle_mousehook_look_entered_e4e3d0",Kind::Before(1),true),
    row(0xf833e0,"cut10_hooks_vertex_copy_filled_1_f833e0",Kind::Typed,true),
    row(0xff0120,"cut10_subrender_replay_ff0120",Kind::Replay(6),true),
    row(0x1034a30,"cut10_subrender_replay_1034a30",Kind::Replay(7),true),
    row(0x1181470,"cut10_subrender_replay_1181470",Kind::Replay(8),true),
    row(0x11818d0,"cut10_subrender_replay_11818d0",Kind::Replay(9),true),
    row(0x124e100,"cut10_copyback_set_a_sampled_124e100",Kind::Typed,true),
    row(0x12808c0,"cut10_heap_events_material_param_copied_12808c0",Kind::Typed,true),
    row(0x15bfc30,"cut10_subrender_replay_15bfc30",Kind::Replay(10),true),
    row(0x15e1170,"cut10_hooks_taken_rings_made_15e1170",Kind::Typed,true),
    row(0x175e380,"cut10_subrender_replay_175e380",Kind::Replay(11),true),
    row(0x1aa9bb0,"cut10_hooks_speech_line_play_1aa9bb0",Kind::Typed,true),
    row(0x1b50880,"cut10_hle_native_settings_preview_ui_fade_set_1b50880",Kind::Typed,true),
    row(0x1d70c40,"cut10_hooks_settings_applied_1d70c40",Kind::Typed,true),
    row(0x1d87ef0,"cut10_hooks_phases_created_1d87ef0",Kind::Typed,true),
    row(0x1e6c110,"cut10_hooks_pager_init_1e6c110",Kind::Typed,false),
    row(0x1eea9e0,"cut10_before_hle_rtultra_on_sr_reset_1eea9e0",Kind::Before(2),true),
    row(0x1f79130,"cut10_copyback_free_copy_dest_1f79130",Kind::Typed,false),
    row(0x1fe2e30,"cut10_copyback_view_init_1fe2e30",Kind::Typed,false),
    row(0x200e050,"cut10_hooks_rain_collision_prepared_200e050",Kind::Typed,true),
    row(0x204fec0,"cut10_subrender_replay_204fec0",Kind::Replay(12),true),
    row(0x2050590,"cut10_subrender_replay_2050590",Kind::Replay(13),true),
    row(0x2053340,"cut10_subrender_replay_2053340",Kind::Replay(14),true),
    row(0x2053670,"cut10_subrender_replay_2053670",Kind::Replay(15),true),
    row(0x2053d20,"cut10_subrender_replay_2053d20",Kind::Replay(16),true),
    row(0x20543e0,"cut10_subrender_replay_20543e0",Kind::Replay(17),true),
    row(0x2054740,"cut10_subrender_replay_2054740",Kind::Replay(18),true),
    row(0x20cf700,"cut10_hooks_mip_job_alloc_clamped_20cf700",Kind::Typed,true),
    row(0x221a620,"cut10_hooks_wc_heap_alloc_221a620",Kind::Typed,true),
    row(0x22470e0,"cut10_hle_native_settings_rows_focused_description_22470e0",Kind::Typed,true),
    row(0x2322a20,"cut10_before_hle_mapmouse_map_unbind_or_dtor_entered_2322a20",Kind::Before(3),true),
    row(0x2322dc0,"cut10_before_hle_mapmouse_map_unbind_or_dtor_entered_2322dc0",Kind::Before(4),true),
    row(0x2322ea0,"cut10_before_hle_mapmouse_map_update_entered_2322ea0",Kind::Before(5),true),
    row(0x2323df0,"cut10_before_hle_mapmouse_map_bind_entered_2323df0",Kind::Before(6),true),
    row(0x2350ee0,"cut10_hle_native_settings_preview_settings_open_hook_2350ee0",Kind::Typed,true),
    row(0x2350ff0,"cut10_hle_native_settings_preview_update_2350ff0",Kind::Typed,true),
    row(0x2370a60,"cut10_weather_hook_find_weather_in_season_2370a60",Kind::Typed,true),
    row(0x2370c10,"cut10_weather_hook_handoff_to_dynamic_2370c10",Kind::Typed,true),
    row(0x2370e40,"cut10_weather_hook_eval_offset_hours_2370e40",Kind::Typed,true),
    row(0x2370f00,"cut10_weather_hook_get_prev_day_pattern_2370f00",Kind::Typed,true),
    row(0x2370f50,"cut10_weather_hook_update_dynamic_2370f50",Kind::Typed,true),
    row(0x2371b40,"cut10_weather_hook_update_overtime_2371b40",Kind::Typed,true),
    row(0x239d470,"cut10_hle_native_settings_rows_build_rows_239d470",Kind::Typed,true),
    row(0x23a3420,"cut10_hle_native_settings_dump_post_change_23a3420",Kind::Typed,true),
    row(0x23a5790,"cut10_hle_native_settings_tabs_add_tab_23a5790",Kind::Typed,true),
    row(0x23a59a0,"cut10_hle_native_settings_preview_close_23a59a0",Kind::Typed,true),
    row(0x23a7a20,"cut10_hle_native_settings_rows_apply_change_23a7a20",Kind::Typed,true),
    row(0x2478440,"cut10_hooks_frame_ring_graphics_init_2478440",Kind::Typed,true),
    row(0x2482c70,"cut10_title_opt_hook_pso_teardown_2482c70",Kind::Typed,true),
    row(0x24844d0,"cut10_hooks_frame_token_posting_24844d0",Kind::Typed,true),
    row(0x248ff90,"cut10_pieces_compute_root_view_248ff90",Kind::Typed,false),
    row(0x2493310,"cut10_subrender_viewports_refresh_2493310",Kind::Typed,true),
    row(0x24959d0,"cut10_hooks_ring_filled_24959d0",Kind::Typed,true),
    row(0x249a790,"cut10_heap_events_material_textures_rebuilt_249a790",Kind::Typed,true),
    row(0x26192a0,"cut10_hooks_reset_sizes_26192a0",Kind::Typed,true),
    row(0x2626830,"cut10_vehfree_first_fit_alloc_2626830",Kind::Typed,true),
    row(0x2626930,"cut10_vehfree_last_fit_alloc_2626930",Kind::Typed,true),
    row(0x26784b0,"cut10_heap_events_flipping_26784b0",Kind::Typed,true),
    row(0x2880cb0,"cut10_weather_hook_weather_clock_save_2880cb0",Kind::Typed,true),
    row(0x2880d50,"cut10_weather_hook_weather_clock_load_2880d50",Kind::Typed,true),
    row(0x28ef680,"cut10_hooks_fsr_render_size_28ef680",Kind::Typed,true),
    row(0x2913410,"cut10_copyback_target_create_2913410",Kind::Typed,false),
    row(0x29260e0,"cut10_copyback_query_item_create_29260e0",Kind::Typed,false),
    row(0x2a9b810,"cut10_hooks_speech_prepare_sound_2a9b810",Kind::Typed,true),
    row(0x2a9c100,"cut10_hooks_speech_prepare_with_dsp_2a9c100",Kind::Typed,true),
    row(0x2e78200,"cut10_mips_fill5_2e78200",Kind::Typed,false),
    row(0x2e782a0,"cut10_mips_fill6_2e782a0",Kind::Typed,false),
    row(0x2e78340,"cut10_mips_fill7_2e78340",Kind::Typed,false),
    row(0x3361680,"cut10_hooks_vertex_copy_filled_2_3361680",Kind::Typed,true),
    row(0x358d170,"cut10_before_hle_rtultra_on_sr_destroy_358d170",Kind::Before(7),true),
    row(0x35a3b80,"cut10_heap_events_drawpacket_built_35a3b80",Kind::Typed,true),
    row(0x37510c0,"cut10_subrender_replay_37510c0",Kind::Replay(19),true),
    row(0x37517b0,"cut10_subrender_replay_37517b0",Kind::Replay(20),true),
    row(0x37521b0,"cut10_subrender_replay_37521b0",Kind::Replay(21),true),
    row(0x37580d0,"cut10_hle_ui_text_find_entry_37580d0",Kind::Typed,true),
    row(0x375d280,"cut10_hle_ui_text_lookup_text_375d280",Kind::Typed,true),
    row(0x3e45000,"cut10_hooks_mip_lower_caps_3e45000",Kind::Typed,true),
    row(0x3e8fc40,"cut10_weather_hook_reset_weather_overrides_3e8fc40",Kind::Typed,true),
    row(0x3eb8510,"cut10_weather_hook_clear_weather_persist_3eb8510",Kind::Typed,true),
    row(0x404d770,"cut10_mips_rows_from_memory_404d770",Kind::Typed,false),
    row(0x43c3890,"cut10_hooks_phase_invoke_43c3890",Kind::Typed,true),
    row(0x43c38a0,"cut10_subrender_run_phases_43c38a0",Kind::Typed,true),
    row(0x43c4370,"cut10_hooks_phase_subrender_task_43c4370",Kind::Typed,true),
    row(0x43c4bf0,"cut10_mips_swap_in_43c4bf0",Kind::Typed,false),
    row(0x4504480,"cut10_spawn_spot_player_ped_id_detour_4504480",Kind::Typed,true),
    row(0x4d9d9f0,"cut10_title_opt_priority_scan_scan_4d9d9f0",Kind::Typed,false),
    row(0x4d9efd0,"cut10_hooks_table_filled_gfx_4d9efd0",Kind::Typed,true),
    row(0x4da4240,"cut10_hooks_sysdep_wake_workers_4da4240",Kind::Typed,true),
    row(0x4da8bd0,"cut10_heap_events_material_binding_4da8bd0",Kind::Typed,true),
    row(0x4da9ec0,"cut10_title_opt_hook_scan_4da9ec0_4da9ec0",Kind::Typed,true),
    row(0x4dac230,"cut10_hooks_mip_set_band_4dac230",Kind::Typed,true),
    row(0x4e35520,"cut10_subrender_replay_4e35520",Kind::Replay(22),true),
    row(0x4e3af50,"cut10_hooks_mip_release_4e3af50",Kind::Typed,true),
    row(0x4e463f0,"cut10_hooks_mip_expire_4e463f0",Kind::Typed,true),
    row(0x4e4b670,"cut10_heap_events_written_back_4e4b670",Kind::Typed,true),
    row(0x4e4e010,"cut10_before_hle_recguard_e_pusher_4e4e010",Kind::Before(8),true),
    row(0x4e55390,"cut10_subrender_replay_4e55390",Kind::Replay(23),true),
    row(0x4e55600,"cut10_subrender_replay_4e55600",Kind::Replay(24),true),
    row(0x4e55d80,"cut10_subrender_replay_4e55d80",Kind::Replay(25),true),
    row(0x4e565a0,"cut10_subrender_replay_4e565a0",Kind::Replay(26),true),
    row(0x4e57340,"cut10_subrender_replay_4e57340",Kind::Replay(27),true),
    row(0x4e59960,"cut10_hle_modules_gameinput_haptics_output_step_4e59960",Kind::Typed,true),
    row(0x4e7bd10,"cut10_subrender_replay_4e7bd10",Kind::Replay(28),true),
    row(0x4e8abe0,"cut10_hooks_tex_unlocking_4e8abe0",Kind::Typed,true),
    row(0x4e96e50,"cut10_subrender_replay_4e96e50",Kind::Replay(29),true),
    row(0x4ea5b20,"cut10_subrender_safe_free_phase_4ea5b20",Kind::Typed,true),
    row(0x4ecc510,"cut10_mips_rewrite_view_4ecc510",Kind::Typed,false),
    row(0x4ecc8f0,"cut10_mips_gpu_address_4ecc8f0",Kind::Typed,false),
    row(0x4ee0430,"cut10_pieces_bvh_geometry_4ee0430",Kind::Typed,false),
    row(0x4ee0570,"cut10_heap_events_hit_record_built_4ee0570",Kind::Typed,true),
    row(0x4eec8e0,"cut10_hooks_table_filled_compute_4eec8e0",Kind::Typed,true),
    row(0x4efbe60,"cut10_subrender_replay_4efbe60",Kind::Replay(30),true),
    row(0x4f192a0,"cut10_subrender_replay_4f192a0",Kind::Replay(31),true),
    row(0x4f19610,"cut10_subrender_replay_4f19610",Kind::Replay(32),true),
    row(0x4f199d0,"cut10_subrender_replay_4f199d0",Kind::Replay(33),true),
    row(0x4f19dc0,"cut10_subrender_replay_4f19dc0",Kind::Replay(34),true),
    row(0x4f3f640,"cut10_heap_events_record_rebuilt_4f3f640",Kind::Typed,true),
    row(0x4f41850,"cut10_copyback_views_setup_4f41850",Kind::Typed,false),
    row(0x4f4dc10,"cut10_subrender_replay_4f4dc10",Kind::Replay(35),true),
    row(0x4f50520,"cut10_hooks_stream_band_4f50520",Kind::Typed,false),
    row(0x4f669b0,"cut10_heap_events_material_texture_set_4f669b0",Kind::Typed,true),
    row(0x4f80240,"cut10_pieces_graphics_root_view_4f80240",Kind::Typed,false),
    row(0x4f8ea40,"cut10_hooks_map_released_4f8ea40",Kind::Typed,true),
    row(0x4f8eb60,"cut10_hooks_chunk_released_4f8eb60",Kind::Typed,true),
    row(0x4f8ed40,"cut10_hooks_pager_free_map_4f8ed40",Kind::Typed,false),
    row(0x4f966a0,"cut10_heap_events_material_created_4f966a0",Kind::Typed,true),
    row(0x4f96890,"cut10_heap_events_material_param_set_4f96890",Kind::Typed,true),
    row(0x4fa7ad0,"cut10_subrender_replay_4fa7ad0",Kind::Replay(36),true),
    row(0x4fa8840,"cut10_subrender_replay_4fa8840",Kind::Replay(37),true),
    row(0x4fafdb0,"cut10_hooks_buffer_released_4fafdb0",Kind::Typed,true),
    row(0x4fafe10,"cut10_hooks_buffer_parts_released_4fafe10",Kind::Typed,true),
    row(0x4fb0460,"cut10_mips_release_4fb0460",Kind::Typed,false),
    row(0x4fb0580,"cut10_hooks_view_pool_freed_4fb0580",Kind::Typed,true),
    row(0x4fb0ad0,"cut10_hooks_fence_wait_detour_4fb0ad0",Kind::Typed,true),
    row(0x4fd2620,"cut10_mips_release_ready_4fd2620",Kind::Typed,false),
    row(0x4fd26e0,"cut10_mips_drop_ready_4fd26e0",Kind::Typed,false),
    row(0x4ffd920,"cut10_hooks_pager_span_encode_4ffd920",Kind::Typed,false),
    row(0x5004200,"cut10_subrender_replay_5004200",Kind::Replay(38),true),
    row(0x5004850,"cut10_subrender_replay_5004850",Kind::Replay(39),true),
    row(0x5004c30,"cut10_subrender_replay_5004c30",Kind::Replay(40),true),
    row(0x50050d0,"cut10_subrender_replay_50050d0",Kind::Replay(41),true),
    row(0x5005bc0,"cut10_subrender_replay_5005bc0",Kind::Replay(42),true),
    row(0x50178c0,"cut10_subrender_replay_50178c0",Kind::Replay(43),true),
    row(0x501f530,"cut10_mips_write_view_501f530",Kind::Typed,false),
    row(0x5095490,"cut10_subrender_replay_5095490",Kind::Replay(44),true),
    row(0x5095de0,"cut10_subrender_replay_5095de0",Kind::Replay(45),true),
    row(0x5096530,"cut10_subrender_replay_5096530",Kind::Replay(46),true),
    row(0x5098940,"cut10_before_hle_joinwake_wait_entered_5098940",Kind::Before(9),true),
    row(0x50cd410,"cut10_subrender_replay_50cd410",Kind::Replay(47),true),
    row(0x50cef10,"cut10_poolfix_hook_gpupool_count_lookup_50cef10",Kind::Typed,true),
    row(0x50cf790,"cut10_subrender_replay_50cf790",Kind::Replay(48),true),
    row(0x50d2200,"cut10_subrender_replay_50d2200",Kind::Replay(49),true),
    row(0x50d30e0,"cut10_subrender_replay_50d30e0",Kind::Replay(50),true),
    row(0x50d3fc0,"cut10_subrender_replay_50d3fc0",Kind::Replay(51),true),
    row(0x50d4700,"cut10_subrender_replay_50d4700",Kind::Replay(52),true),
    row(0x50d4dc0,"cut10_subrender_replay_50d4dc0",Kind::Replay(53),true),
    row(0x50d54e0,"cut10_subrender_replay_50d54e0",Kind::Replay(54),true),
    row(0x50d6c20,"cut10_subrender_replay_50d6c20",Kind::Replay(55),true),
    row(0x50d75d0,"cut10_subrender_replay_50d75d0",Kind::Replay(56),true),
    row(0x50eb750,"cut10_heap_events_view_guard_fill_50eb750",Kind::Typed,true),
    row(0x50f75c0,"cut10_hooks_chunks_placed_50f75c0",Kind::Typed,false),
    row(0x5121550,"cut10_hooks_ring_locked_5121550",Kind::Typed,true),
    row(0x5121690,"cut10_pieces_lock_5121690",Kind::Typed,false),
    row(0x516b5d0,"cut10_mips_slot_free_memory_516b5d0",Kind::Typed,false),
    row(0x51ac1f0,"cut10_hooks_mip_record_init_51ac1f0",Kind::Typed,true),
    row(0x51da8c0,"cut10_subrender_replay_51da8c0",Kind::Replay(57),true),
    row(0x51dcff0,"cut10_copyback_region_sampled_51dcff0",Kind::Typed,true),
    row(0x51fab80,"cut10_subrender_replay_51fab80",Kind::Replay(58),true),
    row(0x5216120,"cut10_subrender_replay_5216120",Kind::Replay(59),true),
    row(0x52168a0,"cut10_subrender_replay_52168a0",Kind::Replay(60),true),
    row(0x525c1f0,"cut10_subrender_replay_525c1f0",Kind::Replay(61),true),
    row(0x525cb20,"cut10_subrender_replay_525cb20",Kind::Replay(62),true),
    row(0x532f140,"cut10_hooks_planes_written_back_532f140",Kind::Typed,true),
    row(0x5339be0,"cut10_subrender_replay_5339be0",Kind::Replay(63),true),
    row(0x5339f90,"cut10_subrender_replay_5339f90",Kind::Replay(64),true),
    row(0x533a630,"cut10_subrender_replay_533a630",Kind::Replay(65),true),
    row(0x533ada0,"cut10_subrender_replay_533ada0",Kind::Replay(66),true),
    row(0x533b480,"cut10_subrender_replay_533b480",Kind::Replay(67),true),
    row(0x533bb70,"cut10_subrender_replay_533bb70",Kind::Replay(68),true),
    row(0x533c260,"cut10_subrender_replay_533c260",Kind::Replay(69),true),
    row(0x533c970,"cut10_subrender_replay_533c970",Kind::Replay(70),true),
    row(0x533d270,"cut10_subrender_replay_533d270",Kind::Replay(71),true),
    row(0x533db70,"cut10_subrender_replay_533db70",Kind::Replay(72),true),
    row(0x533e470,"cut10_subrender_replay_533e470",Kind::Replay(73),true),
    row(0x533ed70,"cut10_subrender_replay_533ed70",Kind::Replay(74),true),
    row(0x533f4a0,"cut10_subrender_replay_533f4a0",Kind::Replay(75),true),
    row(0x533fe70,"cut10_subrender_replay_533fe70",Kind::Replay(76),true),
    row(0x5340b70,"cut10_subrender_replay_5340b70",Kind::Replay(77),true),
    row(0x5341290,"cut10_subrender_replay_5341290",Kind::Replay(78),true),
    row(0x53419f0,"cut10_subrender_replay_53419f0",Kind::Replay(79),true),
    row(0x5342b30,"cut10_subrender_replay_5342b30",Kind::Replay(80),true),
    row(0x5343c80,"cut10_subrender_replay_5343c80",Kind::Replay(81),true),
    row(0x53b3b70,"cut10_subrender_replay_53b3b70",Kind::Replay(82),true),
    row(0x53c8630,"cut10_subrender_replay_53c8630",Kind::Replay(83),true),
    row(0x53c8f20,"cut10_subrender_replay_53c8f20",Kind::Replay(84),true),
    row(0x53cb980,"cut10_subrender_replay_53cb980",Kind::Replay(85),true),
    row(0x53ea000,"cut10_hooks_wc_heap_free_53ea000",Kind::Typed,true),
    row(0x550dc10,"cut10_subrender_replay_550dc10",Kind::Replay(86),true),
    row(0x557cd60,"cut10_subrender_replay_557cd60",Kind::Replay(87),true),
    row(0x557d730,"cut10_subrender_replay_557d730",Kind::Replay(88),true),
    row(0x557de80,"cut10_subrender_replay_557de80",Kind::Replay(89),true),
    row(0x557e540,"cut10_subrender_replay_557e540",Kind::Replay(90),true),
    row(0x557ec50,"cut10_subrender_replay_557ec50",Kind::Replay(91),true),
    row(0x557f310,"cut10_subrender_replay_557f310",Kind::Replay(92),true),
    row(0x557f9d0,"cut10_subrender_replay_557f9d0",Kind::Replay(93),true),
    row(0x5580080,"cut10_subrender_replay_5580080",Kind::Replay(94),true),
    row(0x5580730,"cut10_subrender_replay_5580730",Kind::Replay(95),true),
    row(0x5580de0,"cut10_subrender_replay_5580de0",Kind::Replay(96),true),
    row(0x5581630,"cut10_subrender_replay_5581630",Kind::Replay(97),true),
    row(0x5581dc0,"cut10_subrender_replay_5581dc0",Kind::Replay(98),true),
    row(0x56abf90,"cut10_hooks_bvh_alloc_56abf90",Kind::Typed,true),
    row(0x56e1990,"cut10_mips_bc_level0_56e1990",Kind::Typed,false),
    row(0x58045b0,"cut10_subrender_viewports_create_58045b0",Kind::Typed,true),
    row(0x58a4210,"cut10_subrender_particles_58a4210",Kind::Typed,true),
    row(0x58f2b90,"cut10_game_prompts_hook_class_lookup_58f2b90",Kind::Typed,true),
    row(0x5a65430,"cut10_before_hooks_audio_output_mode_5a65430",Kind::Before(10),true),
    row(0x5c5ff00,"cut10_poolfix_hook_gpu_slabs_init_5c5ff00",Kind::Typed,true),
    row(0x5d158a0,"cut10_hooks_taken_rings_made_5d158a0",Kind::Typed,true),
    row(0x5ebea10,"cut10_copyback_targets_a_clear_5ebea10",Kind::Typed,false),
    row(0xff9680,"m6_ring_rmw_ff9680",Kind::M6(0),false),
    row(0x1f50b0,"m6_ring_rmw_1f50b0",Kind::M6(1),false),
    row(0x2bc4b30,"m6_ring_rmw_2bc4b30",Kind::M6(2),false),
    row(0x1f48c0,"m6_ring_rmw_1f48c0",Kind::M6(3),false),
    row(0x1cc900,"m6_escaped_rmw_1cc900",Kind::M6(4),false),
    row(0x1ccd50,"m6_escaped_rmw_1ccd50",Kind::M6(5),false),
    row(0x501ea20,"m6_escaped_rmw_501ea20",Kind::M6(6),false),
    row(0x527ace0,"m6_escaped_rmw_527ace0",Kind::M6(7),false),
    row(0x3dc0a0,"m6_volume_3dc0a0",Kind::M6(8),false),
    row(0x3dc0bf,"m6_volume_copy_1f4c70",Kind::M6(9),false),
    row(0x3dc0cf,"m6_volume_close_1f4c78",Kind::M6(10),false),
    row(0x51aab0,"m6_read_51aab0",Kind::M6(11),false),
    row(0x51aac7,"m6_rows_3a08719",Kind::M6(12),false),
    row(0x51aade,"m6_snapshot_13a0dbd",Kind::M6(13),false),
    row(0x51aaf2,"m6_clear_15d673c",Kind::M6(14),false),
    row(0xb9705f,"m6_result_b9705f",Kind::M6(15),false),
    row(0xb97080,"m6_close_b97080",Kind::M6(16),false),
    row(0x15db7f0,"m6_destroy_format_15db7f0",Kind::M6(17),false),
    row(0x1f79b60,"m6_seed_1f79b60",Kind::M6(18),false),
    row(0x33657f0,"m6_vfx_33657f0",Kind::M6(19),false),
    row(0x43a4ba0,"m6_format_43a4ba0",Kind::M6(20),false),
    row(0x5f0b800,"m6_end_format_5f0b800",Kind::M6(21),false),
    row(0x63e71,"cut10c_indirect_63e71",Kind::Indirect,false),
    row(0x1dc3de,"cut10c_after_1dc3de",Kind::After,false),
    row(0x48d881,"cut10c_after_48d881",Kind::After,false),
    row(0x511a91,"cut10c_redirect_511a91",Kind::Call(0x511b10),false),
    row(0x592e7e,"cut10c_before_592e7e",Kind::Observer,false),
    row(0x5df640,"cut10c_redirect_5df640",Kind::Call(0x1784d0),false),
    row(0x654996,"cut10c_after_654996",Kind::After,false),
    row(0x77a75d,"cut10c_redirect_77a75d",Kind::Call(0x4fd2940),false),
    row(0x77a876,"cut10c_redirect_77a876",Kind::Call(0x979bc0),false),
    row(0x7c5ee1,"cut10c_before_7c5ee1",Kind::Observer,false),
    row(0xcdfe4d,"cut10c_after_cdfe4d",Kind::After,false),
    row(0xd1ab6a,"cut10c_redirect_d1ab6a",Kind::Call(0xd1b510),false),
    row(0xdab0ee,"cut10c_indirect_dab0ee",Kind::Indirect,false),
    row(0xdab157,"cut10c_indirect_dab157",Kind::Indirect,false),
    row(0x1064b45,"cut10c_shadow_1064b45",Kind::Shadow,false),
    row(0x1065347,"cut10c_shadow_1065347",Kind::Shadow,false),
    row(0x1065707,"cut10c_after_1065707",Kind::After,false),
    row(0x1065e98,"cut10c_after_1065e98",Kind::After,false),
    row(0x1258b62,"cut10c_redirect_1258b62",Kind::Call(0x369a50),false),
    row(0x12590ba,"cut10c_redirect_12590ba",Kind::Call(0x369a50),false),
    row(0x1491356,"cut10c_redirect_1491356",Kind::Call(0x4fd2940),false),
    row(0x15b4b71,"cut10c_redirect_15b4b71",Kind::Call(0x369a50),false),
    row(0x15b5120,"cut10c_redirect_15b5120",Kind::Call(0x50ccb70),false),
    row(0x15b58ae,"cut10c_redirect_15b58ae",Kind::Call(0x369a50),false),
    row(0x15b5c14,"cut10c_redirect_15b5c14",Kind::Call(0x369a50),false),
    row(0x15b5c66,"cut10c_redirect_15b5c66",Kind::Call(0x369a50),false),
    row(0x15b6207,"cut10c_redirect_15b6207",Kind::Call(0x3298510),false),
    row(0x15b63b4,"cut10c_redirect_15b63b4",Kind::Call(0x52d22e0),false),
    row(0x15b644a,"cut10c_redirect_15b644a",Kind::Call(0x369a50),false),
    row(0x16efb58,"cut10c_before_16efb58",Kind::Observer,false),
    row(0x1d18650,"cut10c_after_1d18650",Kind::After,false),
    row(0x1f6587d,"cut10c_redirect_1f6587d",Kind::Call(0x5930),false),
    row(0x200ec63,"cut10c_after_200ec63",Kind::After,false),
    row(0x2064e5a,"cut10c_redirect_2064e5a",Kind::Call(0x1784d0),false),
    row(0x21c3b7d,"cut10c_redirect_21c3b7d",Kind::Call(0x5930),false),
    row(0x221c297,"cut10c_indirect_221c297",Kind::Indirect,false),
    row(0x221c315,"cut10c_redirect_221c315",Kind::Call(0x4da41a0),false),
    row(0x221c34a,"cut10c_redirect_221c34a",Kind::Call(0x4da41a0),false),
    row(0x221c3b9,"cut10c_redirect_221c3b9",Kind::Call(0x1784d0),false),
    row(0x2322ec3,"cut10c_before_2322ec3",Kind::Observer,false),
    row(0x2323392,"cut10c_before_2323392",Kind::Observer,false),
    row(0x232470f,"cut10c_before_232470f",Kind::Observer,false),
    row(0x24789c8,"cut10c_redirect_24789c8",Kind::Call(0x247a670),false),
    row(0x24792e5,"cut10c_after_24792e5",Kind::After,false),
    row(0x256fb79,"cut10c_indirect_256fb79",Kind::Indirect,false),
    row(0x256fbd5,"cut10c_indirect_256fbd5",Kind::Indirect,false),
    row(0x2570357,"cut10c_indirect_2570357",Kind::Indirect,false),
    row(0x2570651,"cut10c_indirect_2570651",Kind::Indirect,false),
    row(0x258dba1,"cut10c_redirect_258dba1",Kind::Call(0x1784d0),false),
    row(0x258dc16,"cut10c_indirect_258dc16",Kind::Indirect,false),
    row(0x325219d,"cut10c_after_325219d",Kind::After,false),
    row(0x32b2e09,"cut10c_after_32b2e09",Kind::After,false),
    row(0x32b439b,"cut10c_after_32b439b",Kind::After,false),
    row(0x32b5cb1,"cut10c_after_32b5cb1",Kind::After,false),
    row(0x354c846,"cut10c_after_354c846",Kind::After,false),
    row(0x359defd,"cut10c_redirect_359defd",Kind::Call(0x11a9430),false),
    row(0x359df10,"cut10c_redirect_359df10",Kind::Call(0x11a9430),false),
    row(0x3921c1c,"cut10c_redirect_3921c1c",Kind::Call(0x5930),false),
    row(0x3d97304,"cut10c_redirect_3d97304",Kind::Call(0x26786c0),false),
    row(0x3d97310,"cut10c_redirect_3d97310",Kind::Call(0x2097ac0),false),
    row(0x3d9731c,"cut10c_redirect_3d9731c",Kind::Call(0x3d97350),false),
    row(0x3d9739a,"cut10c_redirect_3d9739a",Kind::Call(0x1784d0),false),
    row(0x43c3b41,"cut10c_redirect_43c3b41",Kind::Call(0x4e9b640),false),
    row(0x43c3b96,"cut10c_redirect_43c3b96",Kind::Call(0x4e9b630),false),
    row(0x43c3c08,"cut10c_redirect_43c3c08",Kind::Call(0x4e9b630),false),
    row(0x43c407a,"cut10c_redirect_43c407a",Kind::Call(0x5930),false),
    row(0x43c42ac,"cut10c_redirect_43c42ac",Kind::Call(0x4e9b640),false),
    row(0x43c430f,"cut10c_redirect_43c430f",Kind::Call(0x43c4370),false),
    row(0x48b46b9,"cut10c_indirect_48b46b9",Kind::Indirect,false),
    row(0x48b471d,"cut10c_indirect_48b471d",Kind::Indirect,false),
    row(0x4d9da60,"cut10c_short_entry_4d9da60",Kind::Typed,false),
    row(0x4da415c,"cut10c_redirect_4da415c",Kind::Call(0x4da41a0),false),
    row(0x4dbd74d,"cut10c_track_4dbd74d",Kind::Track,false),
    row(0x4dbd7e0,"cut10c_track_4dbd7e0",Kind::Track,false),
    row(0x4dbd7e9,"cut10c_track_4dbd7e9",Kind::Track,false),
    row(0x4dbe4ef,"cut10c_track_4dbe4ef",Kind::Track,false),
    row(0x4dbe572,"cut10c_track_4dbe572",Kind::Track,false),
    row(0x4dbe57c,"cut10c_track_4dbe57c",Kind::Track,false),
    row(0x4de6bc0,"cut10c_speaker_4de6bc0",Kind::Speaker,false),
    row(0x4e53aac,"cut10c_redirect_4e53aac",Kind::Call(0x5930),false),
    row(0x4fa8650,"cut10c_short_entry_4fa8650",Kind::Replay(99),true),
    row(0x5098988,"cut10c_redirect_5098988",Kind::Call(0x1784d0),false),
    row(0x5098990,"cut10c_ended_5098990",Kind::Observer,false),
    row(0x50f6be1,"cut10c_redirect_50f6be1",Kind::Call(0x4da41a0),false),
    row(0x5180d5e,"cut10c_redirect_5180d5e",Kind::Call(0x1784d0),false),
    row(0x5271933,"cut10c_redirect_5271933",Kind::Call(0x4da41a0),false),
    row(0x55774cc,"cut10c_after_55774cc",Kind::After,false),
    row(0x5ada160,"cut10c_redirect_5ada160",Kind::Call(0x50cef40),false),
    row(0x5c0c668,"cut10c_after_5c0c668",Kind::After,false),
    row(0x5c0c6a4,"cut10c_after_5c0c6a4",Kind::After,false),
    row(0x5c0c6e0,"cut10c_after_5c0c6e0",Kind::After,false),
    row(0x5cb302b,"cut10c_tail_5cb302b",Kind::Call(0x58fbaa0),false),
    row(0x5d448d7,"cut10c_after_5d448d7",Kind::After,false),
];

// M6 entries have no HAL continuations. In stock mode resume at the
// manifest's first complete instruction boundary, preserving the parent's
// frame. The two functions containing relays cannot resume in-place.
// Their replacements and the five relay consumers below retain the old
// read/close semantics (including all 32 rows and snapshot failure clear).
static IMAGE: AtomicUsize = AtomicUsize::new(0);
static RESUME: [AtomicUsize; 22] = [const { AtomicUsize::new(0) }; 22];
macro_rules! resume{
    ($i:literal,$base:ident,$rva:literal,$($op:literal),+)=>{{
        #[unsafe(naked)]
        unsafe extern "system" fn entry(){
            core::arch::naked_asm!($($op,)+ "jmp qword ptr [rip+{next}+{off}]",next=sym RESUME,off=const $i*8);
        }
        RESUME[$i].store($base+$rva,Release);
        ptr!(entry)
    }}
}
fn stock_m6(base: usize) -> [usize; 22] {
    [
        resume!(0, base, 0xff9686, "push rsi", "push rdi", "sub rsp,0x78"),
        resume!(1, base, 0x1f50b5, "push r15", "push r14", "push rsi"),
        resume!(2, base, 0x2bc4b36, "push rsi", "push rdi", "sub rsp,0x68"),
        resume!(3, base, 0x1f48c5, "push r15", "push r14", "push rsi"),
        resume!(4, base, 0x1cc906, "push rsi", "push rdi", "sub rsp,0x28"),
        resume!(5, base, 0x1ccd57, "push rsi", "push rdi", "push rbx", "sub rsp,0x70"),
        resume!(6, base, 0x501ea25, "push r14", "push rsi", "push rdi", "push rbx"),
        resume!(7, base, 0x527ace7, "push rsi", "push rdi", "push rbx", "sub rsp,0x20"),
        ptr!(volume),
        ptr!(volume_copy),
        base + 0x4e8abd0,
        ptr!(read),
        ptr!(rows),
        ptr!(snapshot),
        ptr!(clear),
        ptr!(result),
        resume!(16, base, 0xb9708a, "push rsi", "push rdi", "push rbx", "sub rsp,0xb0"),
        resume!(17, base, 0x15db7f5, "push rsi", "sub rsp,0x20"),
        resume!(18, base, 0x1f79b66, "push rsi", "push rdi", "sub rsp,0x28"),
        resume!(19, base, 0x33657f6, "push rsi", "push rdi", "sub rsp,0x28"),
        resume!(20, base, 0x43a4ba7, "push rsi", "push rdi", "push rbx", "sub rsp,0x20"),
        resume!(21, base, 0x5f0b805, "push rsi", "sub rsp,0x20"),
    ]
}

unsafe extern "system" fn volume(owner: usize) {
    unsafe {
        let resource = *((owner + 0x130) as *const usize);
        let open: unsafe extern "system" fn(usize, usize) -> u8 = std::mem::transmute(IMAGE.load(Acquire) + 0x524dab0);
        if resource != 0 && open(resource, owner + 0x138) != 0 {
            let header = *(resource as *const usize);
            let bytes = (*((header + 12) as *const u16) as u32 & 4095).wrapping_mul(*((header + 8) as *const u32));
            *((owner + 0x140) as *mut u32) = bytes;
            *((owner + 0x144) as *mut u32) = bytes;
        }
    }
}
unsafe extern "system" fn volume_copy(dst: *mut u8, record: *const *const u8, len: usize) -> u8 {
    unsafe { std::ptr::copy_nonoverlapping(*record, dst, len) };
    1
}
unsafe fn open_record(record: usize) -> u8 {
    let open: unsafe extern "system" fn(usize) -> u8 = unsafe { std::mem::transmute(IMAGE.load(Acquire) + 0x5121690) };
    unsafe { open(record) }
}
unsafe extern "system" fn read(resource: usize) -> u64 {
    #[repr(align(16))]
    struct Record([usize; 8]);
    let mut data = Record([0; 8]);
    data.0[6] = resource;
    data.0[7] = 1 << 32;
    let record = data.0.as_mut_ptr() as usize;
    unsafe {
        if open_record(record) == 0 {
            return 0;
        }
        let value = *(data.0[0] as *const u64);
        let close: unsafe extern "system" fn(usize) = std::mem::transmute(IMAGE.load(Acquire) + 0x4e8abe0);
        close(record);
        value
    }
}
unsafe extern "system" fn rows(record: usize, owner: usize) -> u8 {
    unsafe {
        if open_record(record) == 0 {
            return 0;
        }
        let src = *(record as *const *const u8);
        let stride = *((record + 8) as *const u32) as usize;
        for i in 0..32 {
            std::ptr::copy_nonoverlapping(src.add(i * stride), (owner + 0x400 + 32 * i) as *mut u8, 32)
        }
        1
    }
}
unsafe extern "system" fn snapshot(record: usize) -> u8 {
    unsafe {
        let ok = open_record(record);
        let base = IMAGE.load(Acquire);
        let index = *((base + 0x6b4e148) as *const u32);
        let slot = (base + 0x9588ae0 + 0x256d88 + index as usize * 8) as *mut usize;
        *slot = if ok != 0 { *(record as *const usize) } else { 0 };
        ok
    }
}
unsafe extern "system" fn clear(owner: usize, index: u32) {
    unsafe { *((owner + 0x256d88 + index as usize * 8) as *mut usize) = 0 }
}
unsafe extern "system" fn result(record: usize, _owner: usize) -> u8 {
    unsafe {
        *((record + 0x38) as *mut u32) = 0;
        open_record(record)
    }
}

use crate::vehfree;
fn engine(
    t: &mut Targets,
    o: &Originals,
    base: usize,
    image_size: usize,
    hash: &str,
    budget: Option<u64>,
    expanded: bool,
    upscale: bool,
    phase_timing: bool,
) -> Result<()> {
    let hooks = larp_game::hooks::hooks(hash).context("missing retail hook table")?;
    let env = |k| std::env::var(k).ok();
    macro_rules! field {
        ($key:ident) => {
            hooks.$key.context(stringify!($key))?
        };
    }
    macro_rules! init {
        ($at:expr,$value:expr) => {
            ensure!($at.set($value).is_ok(), "already initialized {}", stringify!($at))
        };
    }
    macro_rules! bind {
        ($r:literal,$f:expr) => {
            t.put($r, ptr!($f))
        };
        ($r:literal,$f:expr,$slot:expr) => {{
            $slot.store(o.get($r), Release);
            t.put($r, ptr!($f));
        }};
    }
    let p = field!(pieces);
    init!(pieces::AT, pieces::At { p, base });
    larp_hle::pieces::classes(base + p.globals.placed_vtable, base + p.globals.vertex_vtable);
    larp_hle::rootsize::hooked();
    pieces::wcheap_hooked(true);
    larp_hle::wcheap::borrowed_releases_seen();
    init!(
        copyback::AT,
        copyback::At {
            c: field!(copy_back),
            base
        }
    );
    init!(
        mips::AT,
        mips::At {
            m: larp_game::mips::mips(hash).context("missing mip table")?,
            base
        }
    );
    init!(
        poolfull::AT,
        poolfull::At {
            base,
            p: field!(pool_full)
        }
    );
    init!(heap::TABLE, (field!(heap_events), base));
    let records = poolfix::parse_config(env("LARP_RECORD_POOL").as_deref()).unwrap_or(Some(poolfix::PoolConfig::Default));
    let material = poolfix::parse_material_budget(env("LARP_MATERIAL_POOL_MIB").as_deref()).unwrap_or_else(|error| {
        tracing::warn!("poolfix: {error}; using the default");
        Some(poolfix::MaterialBudget::DEFAULT)
    });
    let slabs_grow = records.is_some() || material.is_some();
    if slabs_grow {
        init!(
            poolfix::AT,
            poolfix::At {
                rp: field!(record_pools),
                base,
                records,
                material
            }
        );
    }
    if weather::env_enabled() {
        init!(
            weather::AT,
            weather::At { w: field!(weather), base, globe_model: hash.eq_ignore_ascii_case(larp_game::RETAIL_BLAKE3) }
        );
    }
    let (guard, realloc_free) = vehfree::switches(env("LARP_VEH_FREELIST_GUARD").as_deref(), env("LARP_VEH_REALLOC_FREE").as_deref());
    let v = field!(veh_free_list);
    if guard || realloc_free {
        init!(
            vehfree::PLACES,
            vehfree::Places {
                base,
                image_size,
                records: v.records,
                record_count: v.record_count,
                count: v.count,
                table: v.table,
                first_free: v.first_free,
                head: v.head,
                sentinel: v.sentinel,
                header: v.header,
                header_len: v.header_len,
                realloc_free
            }
        );
    }
    let p = field!(job_pool);
    jobpool::LOOKUP.store(base + p.lookup, Release);
    jobpool::HASH.store(p.hash, Release);
    jobpool::SCALE.store(
        jobpool::parse_scale(env("LARP_JOBPOOL_SCALE").as_deref())
            .ok()
            .flatten()
            .unwrap_or(1),
        Release,
    );
    let ring = h::parse_frame_ring_config(env("LARP_FRAME_RING_PAGES").as_deref(), env("LARP_FRAME_RING_PAGE_KB").as_deref()).0;
    if let Some(cfg) = ring {
        init!(
            h::FRAME_RING_AT,
            h::FrameRingAt {
                fr: field!(frame_ring),
                base,
                cfg
            }
        );
    }
    let view_census = larp_gpu::pc_bindless::identity_mode();
    if view_census {
        h::VIEW_CENSUS_BASE.store(base, Release);
    }
    let p = field!(stream_pager);
    {
        use h::*;

        let _ = PAGER_GLOBALS.set(PagerGlobals {
            window_a: base + p.window_a,
            window_size: base + p.window_size,
            window_b: base + p.window_b,
            prereserved: base + p.prereserved,
            prereserved_size: base + p.prereserved_size,
            readback: p.readback_calls,
            base,
        });
        larp_hle::pager::install(
            larp_hle::pager::Title {
                lock: base + p.lock,
                lock_fn: base + p.lock_fn,
                unlock_fn: base + p.unlock_fn,
                used: base + p.used,
                budget: base + p.budget,
                starved: base + p.starved,
                peak: base + p.peak,
                categories: base + p.categories,
                pause: base + p.pause,
                pressure: base + p.pressure,
            },
            larp_hle::modules::dstorage::destination_in_flight,
            budget,
        );

        let fixes = field!(spin_fixes);
        TID_OFFSET.store(fixes.tls_tid_at, Release);
        GET_TID.store(base + fixes.get_current_tid, Release);
        SLOW_WAIT.store(base + fixes.critical_slow_wait, Release);
        FRAMEHEAP_ALIGN_TABLE.store(base + fixes.frameheap_align_table, Release);
        FRAMEHEAP_BIAS.store(base + fixes.frameheap_bias, Release);
        FRAMEHEAP_BASE.store(base + fixes.frameheap_base, Release);
        FRAMEHEAP_BUFFERS.store(base + fixes.frameheap_buffers, Release);
        FRAMEHEAP_STATE.store(base + fixes.frameheap_state, Release);
        FRAMEHEAP_BUFFER_STRIDE.store(fixes.frameheap_buffer_stride, Release);
        TLS_INDEX.store(larp_loader::title_tls_index().unwrap_or(u32::MAX), Release);

        // SAFETY: known mapped image, before title execution. State is published above.

        let v = field!(video_planes);
        let fields = [
            v.no_textures_at,
            v.state_at,
            usize::from(v.playing),
            v.set_at,
            v.sets_at,
            v.set_stride,
            v.plane_stride,
            v.sets as usize,
            v.planes as usize,
        ];
        for (slot, value) in VIDEO_FIELDS.iter().zip(fields) {
            slot.store(value, Release);
        }

        let r = field!(range_allocator);
        for (slot, rva) in RANGE_LOCK.iter().zip([r.lock_fn, r.unlock_fn, r.lock]) {
            slot.store(base + rva, Release);
        }
        let chunks = field!(streamed);
        for (slot, rva) in WINDOW_GLOBALS.iter().zip([chunks.window_a, chunks.window_size, chunks.window_b]) {
            slot.store(base + rva, Release);
        }
        let tables = field!(global_tables);
        GLOBAL_TABLE_WRITTEN[0].store(base + tables.written, Release);
        GLOBAL_TABLE_WRITTEN[1].store(tables.blocks, Release);
        let tables = field!(descriptor_tables);
        larp_hle::tablefill::persistent_tables(
            base + tables.objects,
            tables.count,
            base + tables.made,
            tables.layout_at,
            tables.table_at,
        );
        DEFAULT_COMPARE.store(base + field!(fence_wait).default_compare, Release);
        PHASE_BASE.store(base, Release);
        if larp_tracy::ON {
            h::prepare_phase_names(field!(render_phases));
        }
        SYSDEP_BASE.store(base, Release);
        let p = field!(first_person);
        FIRST_PERSON_STATE.store(base + p.view_state, Release);
        FIRST_PERSON_MODE_AT.store(p.view_mode_at, Release);
        let mode = field!(upscaler_mode);
        UPSCALER_CAPS.store(base + mode.caps, Release);
        if upscale {
            larp_hle::dlss::reset_hooked(base + mode.reset_request);
        }
    }
    // Both PSO lookup and the fast scan resolve guest state through this base.
    opt::TITLE_BASE.store(base, Release);
    opt::PSO_CACHE_VERIFY.store(opt::env_opt_in("LARP_PSO_CACHE_VERIFY"), Release);
    larp_hle::dlss::render_thread_hooked();
    larp_hle::bvh::arena_at(base + field!(bvh_arena), hooks.bvh_alloc_fail.map(|rva| base + rva));
    larp_hle::bvh::now_hooked();
    larp_hle::settings::hooked(hooks.settings.as_ref().context("settings")?, true);
    larp_hle::settings::lod_scale_at(base + field!(lod_scale).scale);
    larp_hle::rainrange::hooked(hooks.rain_height_range.as_ref().context("rain")?);
    larp_hle::cardmem::texture_drop_placed();
    larp_hle::pager::set_mip_job_clamp_installed(larp_hle::pager::stream_pool_12g_enabled());
    larp_hle::pager::lower_caps_hooked();
    let c = field!(capacities);
    larp_hle::title_wc_heap(base + c.wc_heap_allocator);
    larp_hle::wcdemand::wire_lazy_taken();
    larp_hle::wcdemand::arm(base + c.wc_heap_allocator);
    larp_hle::alias_pool_pages(h::ALIAS_PAGES as usize);
    // Typed handlers are paired with the continuation slot they call.

    bind!(0x4b40, h::critical_lock_hook);
    bind!(0x31890, heap::view_finished, heap::ORIGINALS[heap::VIEW_FINISH]);
    bind!(0x31e30, h::frameheap_alloc_hook, h::FRAMEHEAP_ALLOC_ORIG);
    #[cfg(feature = "diagnostics")]
    {
        bind!(0x47640, copyback::set_b_sampled, copyback::SET_B_SAMPLE);
    }
    bind!(0x57300, heap::kicking, heap::ORIGINALS[heap::KICK]);
    bind!(0x60780, heap::phase_submitting, heap::ORIGINALS[heap::END_PHASE_SUBMIT]);
    bind!(0x6dc20, pieces::create);
    bind!(0x94460, heap::kicking_async, heap::ORIGINALS[heap::KICK_ASYNC]);
    bind!(0xb4670, mips::fill0);
    bind!(0xb46e0, mips::fill1);
    bind!(0xb4760, mips::fill2);
    bind!(0x102830, h::global_table_bound_compute, h::GLOBAL_TABLE_BINDS[1]);
    bind!(0x121c70, mips::release_levels);
    bind!(0x122ce0, mips::residency_update);
    bind!(0x123730, mips::readback_once);
    bind!(0x14c640, h::pager_alloc_map);
    bind!(0x1f2960, mips::fill3);
    bind!(0x1f6130, heap::discarding, heap::ORIGINALS[heap::DISCARD_BATCH]);
    bind!(0x22c990, h::taken_rings_made::<1>, h::TAKEN_RINGS[1]);
    bind!(0x2a42d0, heap::enqueueing_lists, heap::ORIGINALS[heap::ENQUEUE_LISTS]);
    bind!(0x2dec90, mips::fill4);
    bind!(0x325090, mips::init_loaded);
    bind!(0x4d5880, h::global_table_bound_gfx, h::GLOBAL_TABLE_BINDS[0]);
    bind!(0x4f6c90, h::settings_asked, h::SETTINGS_ASK);
    bind!(0x607530, heap::enqueueing_batch, heap::ORIGINALS[heap::ENQUEUE_BATCH]);
    bind!(0x6eb570, pieces::uav_alias);
    bind!(0x7e93f0, h::upscaler_mode_picked, h::PICK_MODE);
    bind!(0x812620, h::ingame_ticking, h::INGAME_TICK);
    bind!(0x9782f0, mips::wind_levels);
    bind!(0x979650, copyback::copy_from_texture);
    bind!(0x9799e0, h::readback_dest);
    bind!(0x9b1cc0, h::vertex_copy_filled_0, h::VERTEX_FILLS[0]);
    if guard || realloc_free {
        bind!(0xad5100, vehfree::freed, vehfree::FREE);
    }
    if opt::env_default_on("LARP_PSO_CACHE") {
        bind!(0xb5a5d0, opt::hook_pso_lookup, opt::ORIG_PSO_LOOKUP);
    }
    bind!(0xbc0380, h::slot_ensuring, h::SLOT_ENSURE);
    bind!(0xbfafb0, h::bvh_freed, h::BVH_FREE);
    bind!(0xc32580, poolfull::take, poolfull::ORIGINAL);
    #[cfg(feature = "diagnostics")]
    bind!(0xcab420, h::settings_updated, h::SETTINGS_UPDATE);
    bind!(0xcbbfe0, h::object_rings_made::<0>, h::OBJECT_RINGS[0]);
    bind!(0xcbc970, h::taken_rings_made::<3>, h::TAKEN_RINGS[3]);
    if slabs_grow {
        bind!(0xcc8170, poolfix::hook_frameheap_layout_init, poolfix::ORIG_FRAMEHEAP_LAYOUT_INIT);
    }
    bind!(0xf833e0, h::vertex_copy_filled_1, h::VERTEX_FILLS[1]);
    #[cfg(feature = "diagnostics")]
    {
        bind!(0x124e100, copyback::set_a_sampled, copyback::SET_A_SAMPLE);
    }
    bind!(0x12808c0, heap::material_param_copied, heap::ORIGINALS[heap::MATERIAL_COPY_PARAM]);
    bind!(0x15e1170, h::taken_rings_made::<2>, h::TAKEN_RINGS[2]);
    bind!(0x1d70c40, h::settings_applied, h::SETTINGS_APPLY);
    bind!(0x1d87ef0, h::phases_created, h::PHASES_CREATE);
    bind!(0x1e6c110, h::pager_init);
    bind!(0x1f79130, copyback::free_copy_dest);
    bind!(0x1fe2e30, copyback::view_init);
    bind!(0x200e050, h::rain_collision_prepared, h::RAIN_PREPARE);
    if larp_hle::pager::stream_pool_12g_enabled() {
        bind!(0x20cf700, h::mip_job_alloc_clamped, h::MIP_JOB_ALLOC_ORIG);
    }
    bind!(0x221a620, h::wc_heap_alloc, h::WC_HEAP_ALLOC);
    if weather::env_enabled() {
        bind!(
            0x2370a60,
            weather::hook_find_weather_in_season,
            weather::ORIG_FIND_WEATHER_IN_SEASON
        );
    }
    if weather::env_enabled() {
        bind!(0x2370c10, weather::hook_handoff_to_dynamic, weather::ORIG_HANDOFF_TO_DYNAMIC);
    }
    if weather::env_enabled() {
        bind!(0x2370e40, weather::hook_eval_offset_hours, weather::ORIG_EVAL_OFFSET_HOURS);
    }
    if weather::env_enabled() {
        bind!(0x2370f00, weather::hook_get_prev_day_pattern, weather::ORIG_GET_PREV_DAY_PATTERN);
    }
    if weather::env_enabled() {
        bind!(0x2370f50, weather::hook_update_dynamic, weather::ORIG_UPDATE_DYNAMIC);
    } else {
        bind!(0x2370f50, crate::rain::hook_update_dynamic, crate::rain::ORIG_UPDATE_DYNAMIC);
    }
    if weather::env_enabled() {
        bind!(0x2371b40, weather::hook_update_overtime, weather::ORIG_UPDATE_OVERTIME);
    }
    if ring.is_some() || view_census {
        bind!(0x2478440, h::frame_ring_graphics_init, h::FRAME_RING_INIT_ORIG);
    }
    if opt::env_default_on("LARP_PSO_CACHE") {
        bind!(0x2482c70, opt::hook_pso_teardown, opt::ORIG_PSO_TEARDOWN);
    }
    bind!(0x24844d0, h::frame_token_posting, h::POST_FRAME_TOKEN);
    bind!(0x248ff90, pieces::compute_root_view);
    if expanded {
        bind!(0x2493310, sr::viewports_refresh, sr::VIEWPORTS_REFRESH);
    }
    bind!(0x24959d0, h::ring_filled, h::RING_FILL);
    bind!(
        0x249a790,
        heap::material_textures_rebuilt,
        heap::ORIGINALS[heap::MATERIAL_REBUILD_TEXTURES]
    );
    if upscale {
        bind!(0x26192a0, h::reset_sizes, h::RESET_SIZES);
    }
    if guard || realloc_free {
        bind!(0x2626830, vehfree::first_fit_alloc, vehfree::FIRST_FIT);
    }
    if guard || realloc_free {
        bind!(0x2626930, vehfree::last_fit_alloc, vehfree::LAST_FIT);
    }
    bind!(0x26784b0, heap::flipping, heap::ORIGINALS[heap::FLIP]);
    if weather::env_enabled() {
        bind!(0x2880cb0, weather::hook_weather_clock_save, weather::ORIG_WEATHER_CLOCK_SAVE);
    }
    if weather::env_enabled() {
        bind!(0x2880d50, weather::hook_weather_clock_load, weather::ORIG_WEATHER_CLOCK_LOAD);
    }
    bind!(0x2913410, copyback::target_create);
    bind!(0x29260e0, copyback::query_item_create);
    bind!(0x2e78200, mips::fill5);
    bind!(0x2e782a0, mips::fill6);
    bind!(0x2e78340, mips::fill7);
    bind!(0x3361680, h::vertex_copy_filled_2, h::VERTEX_FILLS[2]);
    bind!(0x35a3b80, heap::drawpacket_built, heap::ORIGINALS[heap::DRAWPACKET_BUILD]);
    bind!(0x3e45000, h::mip_lower_caps, h::LOWER_CAPS_ORIGINAL);
    if weather::env_enabled() {
        bind!(
            0x3e8fc40,
            weather::hook_reset_weather_overrides,
            weather::ORIG_RESET_WEATHER_OVERRIDES
        );
    }
    if weather::env_enabled() {
        bind!(0x3eb8510, weather::hook_clear_weather_persist, weather::ORIG_CLEAR_WEATHER_PERSIST);
    }
    bind!(0x404d770, mips::rows_from_memory);
    if larp_tracy::ON {
        bind!(0x43c3890, h::phase_invoke, h::PHASE_INVOKE);
    }
    // Select callback instantiations once so scored boots never enter the
    // timing path, including any timing enablement test.
    if phase_timing {
        if expanded {
            bind!(0x43c38a0, sr::run_phases::<true>, sr::RUN_PHASES);
        } else {
            bind!(0x43c38a0, sr::tracked_native_phases::<true>, sr::TRACKED_NATIVE_PHASES);
        }
        bind!(0x43c4370, h::phase_subrender_task::<true>, h::ORIG_SUBRENDER_TASK);
    } else {
        if expanded {
            bind!(0x43c38a0, sr::run_phases::<false>, sr::RUN_PHASES);
        } else {
            bind!(0x43c38a0, sr::tracked_native_phases::<false>, sr::TRACKED_NATIVE_PHASES);
        }
        bind!(0x43c4370, h::phase_subrender_task::<false>, h::ORIG_SUBRENDER_TASK);
    }
    bind!(0x43c4bf0, mips::swap_in);
    if crate::worker_poll::requested() {
        bind!(0x4d9d9f0, crate::worker_poll::take);
    } else {
        bind!(0x4d9d9f0, opt::priority_scan::scan);
    }
    bind!(0x4d9efd0, h::table_filled_gfx, h::TABLE_FILLS[0]);
    bind!(0x4da4240, h::sysdep_wake_workers, h::ORIG_SYSDEP_WAKE);
    bind!(0x4da8bd0, heap::material_binding, heap::ORIGINALS[heap::MATERIAL_BIND]);
    if opt::env_default_on("LARP_FAST_SCAN_4DA9EC0") {
        bind!(0x4da9ec0, opt::hook_scan_4da9ec0, opt::ORIG_SCAN_4DA9EC0);
    }
    bind!(0x4e4b670, heap::written_back, heap::ORIGINALS[heap::WRITEBACK]);
    bind!(0x4e8abe0, h::tex_unlocking, h::TEX_UNLOCK);
    bind!(0x4ecc510, mips::rewrite_view);
    bind!(0x4ecc8f0, mips::gpu_address);
    bind!(0x4ee0430, pieces::bvh_geometry);
    bind!(0x4eec8e0, h::table_filled_compute, h::TABLE_FILLS[1]);
    bind!(0x4f3f640, heap::record_rebuilt, heap::ORIGINALS[heap::RECORD_REBUILD]);
    bind!(0x4f41850, copyback::views_setup);
    bind!(0x4f50520, h::stream_band);
    bind!(0x4f669b0, heap::material_texture_set, heap::ORIGINALS[heap::MATERIAL_SET_TEXTURE]);
    bind!(0x4f80240, pieces::graphics_root_view);
    bind!(0x4f8ea40, h::map_released, h::RELEASE_MAP);
    bind!(0x4f8eb60, h::chunk_released, h::RELEASE);
    bind!(0x4f8ed40, h::pager_free_map);
    bind!(0x4f966a0, heap::material_created, heap::ORIGINALS[heap::MATERIAL_CREATE]);
    bind!(0x4f96890, heap::material_param_set, heap::ORIGINALS[heap::MATERIAL_SET_PARAM]);
    bind!(0x4fafdb0, h::buffer_released, h::BUFFER_RELEASE);
    bind!(0x4fafe10, h::buffer_parts_released, h::RELEASE_PARTS);
    bind!(0x4fb0460, mips::release);
    bind!(0x4fb0580, h::view_pool_freed, h::VIEW_POOL_FREE);
    if larp_hle::opt_fence_wait() {
        bind!(0x4fb0ad0, h::fence_wait_detour, h::FENCE_WAIT_ORIG);
    }
    bind!(0x4fd2620, mips::release_ready);
    bind!(0x4fd26e0, mips::drop_ready);
    bind!(0x4ffd920, h::pager_span_encode);
    bind!(0x501f530, mips::write_view);
    if records.is_some() {
        bind!(0x50cef10, poolfix::hook_gpupool_count_lookup, poolfix::ORIG_GPUPOOL_COUNT_LOOKUP);
    }
    bind!(0x50f75c0, h::chunks_placed);
    bind!(0x5121690, pieces::lock);
    bind!(0x516b5d0, mips::slot_free_memory);
    #[cfg(feature = "diagnostics")]
    {
        bind!(0x51dcff0, copyback::region_sampled, copyback::REGION_SAMPLE);
    }
    bind!(0x532f140, h::planes_written_back, h::WRITEBACK);
    bind!(0x53ea000, h::wc_heap_free, h::WC_HEAP_FREE);
    bind!(0x56abf90, h::bvh_alloc, h::BVH_ALLOC);
    bind!(0x56e1990, mips::bc_level0);
    if expanded {
        bind!(0x58045b0, sr::viewports_create, sr::VIEWPORTS_CREATE);
    }
    if expanded {
        bind!(0x58a4210, sr::particles, sr::PARTICLES);
    }
    if slabs_grow {
        bind!(0x5c5ff00, poolfix::hook_gpu_slabs_init, poolfix::ORIG_GPU_SLABS_INIT);
    }
    bind!(0x5d158a0, h::taken_rings_made::<0>, h::TAKEN_RINGS[0]);
    bind!(0x5ebea10, copyback::targets_a_clear);

    bind!(0x4d9da60, h::mpmc_pop_hook);
    bind!(0x77a75d, mips::ramp_address);
    bind!(0x77a876, mips::ramp_layout);
    bind!(0x1491356, copyback::query_target);
    bind!(0x359defd, h::rain_height_range_read);
    bind!(0x359df10, h::rain_height_range_read);
    bind!(0x5ada160, jobpool::size_looked_up);
    if expanded {
        bind!(0x24789c8, sr::async_queue);
    }
    #[cfg(feature = "diagnostics")]
    {
        let m = field!(mip_counts);
        larp_hle::texevents::mips::hooked(larp_hle::texevents::mips::Globals {
            slots: base + m.slots,
            classes: base + m.classes,
            limits: base + m.limits,
            starved: base + m.starved,
            pressure: base + m.pressure,
            reserve: base + m.reserve,
            used: base + m.used,
            budget: base + m.budget,
            step: base + m.step,
            view: base + m.view,
            scales: base + m.scales,
            mip_bias: base + m.mip_bias,
            motion: base + m.motion,
        });

        bind!(0xfcfb0, h::mip_add_entry, h::MIP_COUNTS[0]);
        bind!(0xfcf00, h::mip_eligible, h::MIP_COUNTS[1]);
        bind!(0x4e463f0, h::mip_expire, h::MIP_COUNTS[2]);
        bind!(0x4e3af50, h::mip_release, h::MIP_COUNTS[3]);
        bind!(0x51ac1f0, h::mip_record_init, h::MIP_COUNTS[4]);
        bind!(0x4dac230, h::mip_set_band, h::MIP_COUNTS[5]);
        bind!(0x1aa9bb0, h::speech_line_play, h::LINE_PLAY);
        bind!(0x2a9b810, h::speech_prepare_sound, h::PREPARE_SOUND);
        bind!(0x2a9c100, h::speech_prepare_with_dsp, h::PREPARE_WITH_DSP);
        bind!(0x4ee0570, heap::hit_record_built, heap::ORIGINALS[heap::HIT_RECORD]);
        bind!(0x5121550, h::ring_locked, h::RING_LOCK);
    }
    // The baked site retains its event load. RSI still carries the slot.
    h::worker_events::init(true);
    t.put(0x221c3b9, ptr!(sysdep));
    h::SYSDEP_FUTEX_READY.store(true, Release);
    larp_recomp::bridge::host_owns(0x4da8bd0, &heap::ORIGINALS[heap::MATERIAL_BIND]);
    Ok(())
}

use heap::view_guard as view;
use larp_hle::modules::gameinput::{haptics as pad, mouse as input};
use larp_hle::{joinwake as jw, mapmouse as map, mousehook as mouse, recguard as rec, rtultra as rt, vehicle as veh};

fn observers(t: &mut Targets, o: &Originals, base: usize, size: usize, trace: bool) -> Result<()> {
    let env = |key| std::env::var(key).ok();
    // The before adapter, including the camera selector, preserves volatile
    // vectors as well as flags. Never install a Regs callback as an entry.
    unsafe extern "C" fn camera(_: *mut Regs) {
        h::first_person_selecting()
    }
    t.before(0x8317a0, camera);
    t.before(0x5a65430, h::audio_output_mode);
    rt::prepare_baked(base);
    t.before(0x1eea9e0, rt::on_sr_reset);
    t.before(0x358d170, rt::on_sr_destroy);
    if *map::ON {
        map::BASE.store(base, Release);
        map::verify_helpers(base);
        map::MAP_CAM_AFTER.store(larp_loader::callhook::after_stub(map::map_cam_returned)?, Release);
        t.before(0x2322a20, map::map_unbind_or_dtor_entered);
        t.before(0x2322dc0, map::map_unbind_or_dtor_entered);
        t.before(0x2322ea0, map::map_update_entered);
        t.before(0x2323df0, map::map_bind_entered);
        t.before(0x2322ec3, map::map_get_cam_before);
        if map::helper_status().2 {
            t.before(0x2323392, map::map_center_cursor_before);
        }
    }
    if larp_hle::modules::d3d12x::native_wide_hud().is_some() {
        // The map's cursor ring lies in a 16:9 canvas in the middle of the wide interface.
        let [set, bind] = map::baked_wide_reticle(base);
        t.before(0x232470f, set);
        t.before(0x592e7e, bind);
        if !*map::ON {
            // (With the mouse on the map its own hook above forgets a cursor that goes.)
            t.before(0x2322dc0, map::map_unbind_or_dtor_entered);
        }
        tracing::info!("ultrawide: map cursor follows the wide interface");
    }
    mouse::know_title(base);
    let warp = larp_gpu::framewarp::wanted();
    if warp {
        mouse::WARP_BASE.store(base, Release);
        larp_gpu::framewarp::set_input_source(mouse::warp_input);
        larp_hle::modules::gameinput::start_late_stick();
    }
    if mouse::wants_direct_camera(
        input::mnk_enabled(),
        warp,
        input::controls_mode(),
        env("LARP_MOUSE_CAMERA").as_deref(),
    ) {
        mouse::AFTER.store(larp_loader::callhook::after_stub(mouse::look_returned)?, Release);
        mouse::BASE.store(base, Release);
        t.before(0xe4e3d0, mouse::look_entered);
    }
    veh::BASE.store(base, Release);
    veh::KNOWN_BUILD.store(true, Release);
    unsafe { larp_hle::modules::gameinput::prompted::install(base) };
    veh::AUTO_CENTER_MODE.store(input::vehicle_auto_center_mode() as u8, Release);
    veh::KEYBOARD_DRIVING.store(input::keyboard_driving_wanted(), Release);
    veh::AC_AFTER.store(larp_loader::callhook::after_stub(veh::ac_returned)?, Release);
    veh::AC_HOOKED.store(true, Release);
    t.before(0x7c5ee1, veh::ac_entered);
    let t0 = std::time::Instant::now();
    let ticks = unsafe { core::arch::x86_64::_rdtsc() };
    std::thread::sleep(std::time::Duration::from_millis(20));
    let per_us = (unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(ticks) / (t0.elapsed().as_micros() as u64).max(1)).max(1);
    h::worker_events::TSC_PER_US.store(per_us, Release);
    if let Some(mode) = rec::parse(env("LARP_RECSET_GUARD").as_deref()) {
        rec::TSC_PER_US.store(per_us, Release);
        rec::BASE.store(base as _, Release);
        rec::SIZE.store(size as _, Release);
        rec::ACT.store(mode == rec::Mode::Act, Release);
        if let Ok(mut start) = rec::T0.lock() {
            *start = Some(t0);
        }
        rec::PLACED.store(true, Release);
        t.before(0x4e4e010, rec::e_pusher);
    }
    let mode = match env("LARP_VIEW_FINISH_GUARD").as_deref().map(str::trim) {
        None | Some("" | "1" | "on" | "true") => view::ACT,
        Some("report") => view::REPORT,
        _ => 0,
    };
    view::MODE.store(mode, Release);
    view::TSC_PER_US.store(per_us, Release);
    view::BASE.store(base, Release);
    view::ORIGINAL.store(o.get(0x50eb750), Release);
    t.put(0x50eb750, ptr!(view::fill));
    let mode = jw::requested();
    let lean = jw::lean_requested(mode, env("LARP_JOIN_WAKE_LEAN").as_deref());
    tracing::info!(join_wake = ?mode, lean, "join wake: baked hooks");
    if mode != jw::Mode::Off {
        jw::BASE.store(base, Release);
        jw::MODE.store(
            match mode {
                jw::Mode::Off => 0,
                jw::Mode::Report => 1,
                jw::Mode::Queued => 2,
                jw::Mode::All => 3,
            },
            Release,
        );
        if let Some(ms) = env("LARP_JOIN_WAKE_MS").and_then(|x| x.parse::<u64>().ok()) {
            jw::MARK_MS.store(ms.clamp(1, 1000), Release);
        }
        jw::LEAN.store(lean, Release);
        jw::TICKS_PER_MS.store(per_us * 1000, Release);
        jw::POOLS_OK.store(true, Release);
        jw::ACTIVE.store(true, Release);
        t.before(0x5098940, if lean { jw::lean_entered } else { jw::wait_entered });
        if !lean {
            t.before(0x5098990, jw::ended);
        }
        jw::DESC_ACTIVE.store(jw::descriptor_wait_requested(), Release);
        if jw::descriptor_wait_requested() && !trace {
            t.put(0x5df640, ptr!(jw::desc_wait));
        }
    }
    Ok(())
}

// Data in the read-only constants section gets a short RW (NX) window.
// Refuse code and spans crossing section/page boundaries, even on bad input.
fn change<const N: usize>(image: &LoadedImage, rva: u32, new: [u8; N], expected: impl FnOnce([u8; N]) -> bool) -> Result<()> {
    let info = image.info();
    let at = image.base() + rva as usize;
    ensure!(
        rva.checked_add(N as u32).is_some_and(|end| end <= info.size_of_image)
            && at % PAGE + N <= PAGE
            && info.sections.iter().any(|s| s.characteristics & 0x60000000 == 0x40000000
                && rva
                    .checked_sub(s.rva)
                    .is_some_and(|off| off as usize + N <= s.virtual_size as usize)),
        "invalid data RVA {rva:#x}"
    );
    let mut m = MEMORY_BASIC_INFORMATION::default();
    unsafe {
        let n = size_of_val(&m);
        ensure!(
            VirtualQuery(at as _, &mut m, n) == n
                && m.State == MEM_COMMIT
                && matches!(m.Protect, PAGE_READONLY | PAGE_READWRITE | PAGE_WRITECOPY),
            "expected NX data at {rva:#x}"
        );
        let dst = at as *mut [u8; N];
        ensure!(expected(dst.read()), "unexpected original data at {rva:#x}");
        let mut old = 0;
        ensure!(
            VirtualProtect(at as _, N, PAGE_READWRITE, &mut old) != 0,
            "cannot write data {rva:#x}"
        );
        dst.write(new);
        let mut ignored = 0;
        ensure!(VirtualProtect(at as _, N, old, &mut ignored) != 0, "cannot restore data {rva:#x}");
    }
    Ok(())
}
fn data(image: &LoadedImage, hash: &str, v: &[u64; 35]) -> Result<()> {
    let caps = larp_game::hooks::hooks(hash)
        .and_then(|h| h.capacities.as_ref())
        .context("missing WC sizes")?;
    for &(at, old) in &caps.wc_heap {
        ensure!(matches!(at, 0x6186268 | 0x61862b8), "unexpected WC size slot");
        change(image, at as _, h::WC_HEAP.to_le_bytes(), |b| b == old.to_le_bytes())?;
    }
    if v[2] != 0 {
        let at = 0x615c100;
        let stock = unsafe { ((image.base() + at) as *const [u8; 16]).read() };
        ensure!(
            blake3::hash(&stock).to_hex().as_str() == "abfb5438d8153b6a0b8d08f33f4f0066e5383925b55aacc5f669131f3f51d4cf",
            "unexpected SDR mode"
        );
        let mut mode = stock;
        mode[..8].copy_from_slice(&v[1].to_le_bytes());
        change(image, at as _, mode, |old| old == stock)?;
    }
    if opt::env_default_on("LARP_FAST_TANF") {
        ensure!(
            read_baked_code(image, ".text", 0x5f40840) == Some([0xff, 0x25, 0xca, 0x3e, 0x85, 0]),
            "tanf thunk mismatch"
        );
        change(image, 0x6794710, ptr!(opt::hook_fast_tanf).to_le_bytes(), |b| {
            let old = usize::from_le_bytes(b);
            opt::ORIG_TANF.store(old, Release);
            old != 0
        })?;
    }
    Ok(())
}
unsafe extern "system" fn speaker(_: *mut Regs, gain: f32, output: usize, zero: u32) {
    if pad::speaker_live() {
        let send: unsafe extern "system" fn(u32, f32, usize, u32) = unsafe { std::mem::transmute(IMAGE.load(Acquire) + pad::SEND) };
        unsafe { send(pad::PAD_ROUTE.load(Acquire), gain, output, zero) }
    }
}

fn controller(image: &LoadedImage, t: &mut Targets, o: &Originals, values: &mut [u64; 35]) -> Result<Option<pad::HapticsSetting>> {
    if gameinput::script::physical_input_locked() {
        return Ok(None);
    }
    pad_data(image, t)?;
    gameinput::install_console_ctrl_handler();
    let set = |key| pad::parse_haptics_setting(std::env::var(key).ok().as_deref());
    let Some(setting) = pad::prepare_mixer() else { return Ok(None) };
    pad::IMAGE.store(image.base(), Release);
    pad::TRAMPOLINE.store(o.get(0x4e59960), Release);
    pad::RADIO_ORIGINAL.store(o.get(0xb99f80), Release);
    pad::RADIO_BASE.store(image.base(), Release);
    pad::GAIN.store(pad::gain_from_env(false).to_bits(), Release);
    pad::SPEAKER_GAIN.store(pad::speaker_gain_from_env().to_bits(), Release);
    pad::SPEAKER.store(set("LARP_DS_SPEAKER") != pad::HapticsSetting::Off, Release);
    pad::RADIO.store(set("LARP_DS_POLICE_RADIO") != pad::HapticsSetting::Off, Release);
    t.put(0x4e59960, ptr!(pad::output_step));
    t.put(0xb99f80, ptr!(pad::radio_update));
    t.put(0x5cb302b, ptr!(pad::after_pad_haptics));
    // The route table uses signed, table-relative offsets. Allocate a
    // separate leaf relay RW then seal RX before publishing its address.
    let table = image.base() + pad::ROUTE_TABLE;
    let relay = larp_loader::near_data(table, PAGE)?;
    let offset = i32::try_from(relay as i64 - table as i64)?;
    unsafe {
        (relay as *mut [u8; 6]).write([0xff, 0x25, 0, 0, 0, 0]);
        ((relay + 6) as *mut usize).write_unaligned(ptr!(pad::speaker_route));
        let mut was = 0;
        ensure!(
            VirtualProtect(relay as _, PAGE, PAGE_EXECUTE_READ, &mut was) != 0,
            "cannot seal route relay"
        );
        use windows_sys::Win32::System::{Diagnostics::Debug::FlushInstructionCache, Threading::GetCurrentProcess};
        ensure!(
            FlushInstructionCache(GetCurrentProcess(), relay as _, 14) != 0,
            "cannot flush route relay"
        );
    }
    change(image, 0x674f480, offset.to_le_bytes(), |old| {
        i32::from_le_bytes(old) as i64 == pad::ROUTE_NONE_TARGET as i64 - pad::ROUTE_TABLE as i64
    })?;
    values[21] = pad::radio_on() as u64;
    values[22] = pad::route_six() as u64;
    values[23] = pad::SPEAKER.load(Acquire) as u64;
    Ok(Some(setting))
}

pub(super) struct Options<'a> {
    pub hash: &'a str,
    pub homes: Vec<usize>,
    pub series_s: bool,
    pub budget: Option<u64>,
    // v5 supplies the 22 image-lifetime addresses in manifest order.
    pub bridge: Option<&'a [usize]>,
    pub trace_path: std::path::PathBuf,
    pub capture_ped: bool,
}

// Legacy place_all required these 17 announcements. HIT_RECORD is
// diagnostic-only and the independently switchable view guard is not a feed.
fn check_heap_events(slots: &[Binding]) -> Result<()> {
    let required = [
        (0x31890, ptr!(heap::view_finished), heap::VIEW_FINISH),
        (0x57300, ptr!(heap::kicking), heap::KICK),
        (0x60780, ptr!(heap::phase_submitting), heap::END_PHASE_SUBMIT),
        (0x94460, ptr!(heap::kicking_async), heap::KICK_ASYNC),
        (0x1f6130, ptr!(heap::discarding), heap::DISCARD_BATCH),
        (0x2a42d0, ptr!(heap::enqueueing_lists), heap::ENQUEUE_LISTS),
        (0x607530, ptr!(heap::enqueueing_batch), heap::ENQUEUE_BATCH),
        (0x12808c0, ptr!(heap::material_param_copied), heap::MATERIAL_COPY_PARAM),
        (0x249a790, ptr!(heap::material_textures_rebuilt), heap::MATERIAL_REBUILD_TEXTURES),
        (0x26784b0, ptr!(heap::flipping), heap::FLIP),
        (0x35a3b80, ptr!(heap::drawpacket_built), heap::DRAWPACKET_BUILD),
        (0x4da8bd0, ptr!(heap::material_binding), heap::MATERIAL_BIND),
        (0x4e4b670, ptr!(heap::written_back), heap::WRITEBACK),
        (0x4f3f640, ptr!(heap::record_rebuilt), heap::RECORD_REBUILD),
        (0x4f669b0, ptr!(heap::material_texture_set), heap::MATERIAL_SET_TEXTURE),
        (0x4f966a0, ptr!(heap::material_created), heap::MATERIAL_CREATE),
        (0x4f96890, ptr!(heap::material_param_set), heap::MATERIAL_SET_PARAM),
    ];
    for (rva, callback, index) in required {
        ensure!(
            slots.iter().any(|b| b.title == rva && b.entry == callback)
                && heap::ORIGINALS[index].load(Acquire) != 0,
            "missing baked heap announcement at {rva:#x}"
        );
    }
    Ok(())
}

const VIEW_POOL_FREE_RVA: u32 = 0x4fb0580;

fn check_view_pool_free(slots: &[Binding], base: usize) -> Result<usize> {
    let mut matches = slots.iter().filter(|b| b.title == VIEW_POOL_FREE_RVA);
    let slot = matches.next().context("missing baked view_pool_freed row")?;
    ensure!(matches.next().is_none(), "duplicate baked view_pool_freed row");
    ensure!(slot.entry == ptr!(h::view_pool_freed), "unexpected baked view_pool_freed callback");
    ensure!(slot.continuation != 0, "missing baked view_pool_freed continuation");
    let expected = base
        .checked_add(slot.continuation as usize)
        .context("baked view_pool_freed continuation overflow")?;
    ensure!(h::VIEW_POOL_FREE.load(Acquire) == expected, "baked view_pool_freed continuation mismatch");
    Ok(expected)
}

fn bind_and_enable(hal: &Hal, m6: bool, slots: &[Binding], view_pool_free: usize) -> Result<()> {
    hal.bind(m6, slots)?;
    larp_hle::heapfeed::hooked();
    larp_hle::slotfree::placed(view_pool_free);
    Ok(())
}

impl Boot {
    pub(super) fn bridge(&self, base: usize) -> Result<Option<[usize; 22]>> {
        use larp_recomp::m6_bridge;
        let enabled = larp_gpu::m6_de_uma();
        ensure!(self.m6 || !enabled, "M6 requested without baked M6 sites");
        // The pinned image has been validated and HAL dispatch has not started.
        let rows = unsafe { m6_bridge::install_and_table(enabled, || Ok(m6::hosts(base))) }
            .map_err(|e| anyhow::anyhow!("M6 installation failed: {e:?}"))?;
        let Some(rows) = rows else { return Ok(None) };
        ensure!(rows.len() == M6.len() && rows.iter().zip(&PLAN[M6]).all(|(b, r)|
            b.title_rva == r.rva && b.continuation_rva == 0 && !b.entry.is_null()), "invalid M6 bindings");
        Ok(Some(std::array::from_fn(|i| rows[i].entry as usize)))
    }

    pub(super) fn initialize(
        &self,
        image: &LoadedImage,
        hal: &Hal,
        options: Options<'_>,
        upscaling: impl FnOnce() -> Result<bool>,
    ) -> Result<bool> {
        let Options {
            hash,
            homes,
            series_s,
            budget,
            bridge,
            trace_path,
            capture_ped,
        } = options;
        let base = image.base();
        let info = image.info();
        let nvi = section(&info.sections, info.size_of_image, ".nvi", 0x60000020)?;

        let o = Originals::load(hal, self.m6, nvi, base)?;
        let enabled = larp_gpu::m6_de_uma();
        ensure!(
            enabled == bridge.is_some() && (!enabled || self.m6),
            "M6 requested without matching v5 bridge/image"
        );
        let table = larp_game::hooks::hooks(hash)
            .and_then(|h| h.subrender)
            .context("missing recording table")?;
        let threads = sr::asked((sr::BUILT + table.added.len().min(larp_loader::MAX_ADDED)).min(8));
        let expanded = threads > sr::BUILT;
        let tls = larp_loader::title_tls_index().context("missing title TLS")?;
        let pause = larp_hle::native_pause::exitgame::enabled();
        let mut v = cells(series_s, larp_hle::settings::effective_resolution(), threads, pause)?;
        ensure!(IMAGE.compare_exchange(0, base, Release, Acquire).is_ok(), "duplicate direct boot");
        unsafe { larp_hle::scriptevents::install(image) }.map_err(anyhow::Error::msg)?;
        if pause {
            larp_hle::native_pause::exitgame::install().map_err(anyhow::Error::msg)?;
        }
        data(image, hash, &v)?;
        if let Some(events) = sr::baked_wait_events(table, &homes) {
            larp_recomp::sync::set_gfx_flush_event_table(events);
        }
        if expanded {
            let added = &table.added[..threads - sr::BUILT];
            let dirty = homes[table.dirty_words];
            larp_loader::replay_bytes(tls, table.flag_at, table.index_at);
            larp_loader::replay_dirty(std::array::from_fn(|row| dirty + table.tables[table.dirty_words].rows[row]));
            let live = sr::LIVE.get_or_init(|| sr::Live { table, base, homes, added });
            for (i, item) in table.tables.iter().enumerate() {
                if item.fill == larp_game::subrender::Fill::Ones {
                    live.added_elements(i, |at, _| unsafe { std::ptr::write_bytes(at as *mut u8, 0xff, item.stride) });
                }
            }
        }
        larp_hle::spin_floor::set_recorders(threads as _, expanded || larp_hle::spin_floor::enabled());
        larp_core::thread_policy::log_startup_cpu_topology(larp_hle::modules::placement::active_placement_mode(), threads);
        let mut t = Targets::default();
        let upscale = upscaling()?;
        if upscale {
            let title = upscaler_vtable::title_table(base);
            change(image, upscaler_vtable::TABLE, upscaler_vtable::native_table(base), |table| table == title)?;
            ensure!(
                unsafe { larp_hle::rtultra::install_baked_frame_update(base) },
                "unexpected reflection frame-update entry"
            );
            unsafe { super::reflection_cut::install(base)? };
            unsafe { super::pt_frontdoor::install(base)? };
            unsafe { super::pt_scene_hook::install(base)? };
            unsafe { super::pt_lights::install(base)? };
        }
        unsafe { super::list_slices::install(base)? };
        unsafe { super::rt_scene::install(base)? };
        unsafe { super::rt_distant::install(base)? };
        let size = info.size_of_image as usize;
        let phase_timing = sr::phase_timing::init(base, size);
        engine(&mut t, &o, base, size, hash, budget, expanded, upscale, phase_timing)?;
        scheduler(&mut t, &o, base, tls, threads);
        let trace = tracing_hooks(&mut t, base, info.size_of_image as usize, trace_path)?;
        observers(&mut t, &o, base, info.size_of_image as usize, trace)?;
        ui_callbacks(image, &mut t, &o, capture_ped, hash)?;
        let mixer = controller(image, &mut t, &o, &mut v)?;
        let slots = assemble(base, self.m6, bridge, &o, t, table.replay, expanded)?;
        check_heap_events(&slots)?;
        let view_pool_free = check_view_pool_free(&slots, base)?;
        unsafe { hal.publish(self.cells, &v)? };
        bind_and_enable(hal, self.m6, &slots, view_pool_free)?;
        if let Some(setting) = mixer {
            pad::RADIO_SLOT.store(self.cells + 80 + 21 * 32, Release);
            pad::ROUTE_SLOT.store(self.cells + 80 + 22 * 32, Release);
            pad::mixer_ready(setting);
        }
        Ok(trace)
    }
}

#[unsafe(naked)]
unsafe extern "system" fn sysdep() {
    core::arch::naked_asm!("mov rcx,rsi","jmp {wait}",wait=sym h::sysdep_worker_wait);
}
#[unsafe(naked)]
unsafe extern "system" fn profiled_sysdep() {
    core::arch::naked_asm!("mov rcx,rsi","jmp {wait}",wait=sym h::profiled_sysdep_wait);
}
fn scheduler(t: &mut Targets, o: &Originals, base: usize, tls: u32, threads: usize) {
    sr::LPT_THREADS.store(threads as _, Release);
    sr::LPT_BASE.store(base, Release);
    sr::TITLE_TLS_INDEX.store(tls as _, Release);
    sr::LIGHT_MARKER_TARGET.store(base + 0x369a50, Release);
    sr::LIGHT_5120_TARGET.store(base + 0x50ccb70, Release);
    sr::LIGHT_63B4_TARGET.store(base + 0x52d22e0, Release);
    t.put(0x43c3b41, ptr!(sr::lpt_lock_and_wake));
    t.put(0x43c407a, ptr!(sr::lpt_defer_wake));
    if sr::unlock_wake_enabled() {
        t.put(0x43c3b96, ptr!(sr::lpt_unlock_and_wake));
        t.put(0x43c3c08, ptr!(sr::lpt_unlock_and_wake));
        sr::UNLOCK_WAKE_READY.store(true, Release);
        tracing::info!("subrender LPT: worker wakes fire after queue_mutex unlock (LARP_SUBRENDER_UNLOCK_WAKE=1)");
    } else {
        tracing::info!("subrender LPT: worker wakes fire under queue_mutex (LARP_SUBRENDER_UNLOCK_WAKE=0)");
    }
    t.put(0x43c42ac, ptr!(sr::lpt_worker_lock_and_pick));
    t.put(0x43c430f, ptr!(sr::recording_task));
    sr::CREDIT_HOOKS_READY.store(true, Release);
    tracing::info!("subrender LPT: installed (mode={:?})", sr::lpt_mode());
    larp_core::phase::parity_init();
    if larp_core::phase::parity_active() {
        sr::ORIG_MARKER_369A50.store(o.get(0x369a50), Release);
        t.put(0x369a50, ptr!(sr::light_parity_marker));
    }
    let lighting_split = threads > sr::BUILT && sr::lighting_split_enabled();
    sr::init_lighting_slot_flags();
    if sr::lighting_slot_probe_enabled() {
        if !lighting_split {
            t.put(0x15b5c66, ptr!(sr::larp_light_at_49));
            t.put(0x15b63b4, ptr!(sr::larp_light_at_63b4));
            tracing::info!(
                "lighting slot probe: installed unsplit hooks at 0x15b5c66 and 0x15b63b4 (LARP_LIGHTING_SLOT_PROBE=1)"
            );
        } else {
            tracing::info!(
                "lighting slot probe: active under lighting split (LARP_LIGHTING_SLOT_PROBE=1, seed_6slots={})",
                sr::lighting_seed_6slots_enabled()
            );
        }
    }
    if threads <= sr::BUILT {
        return;
    }
    if sr::lighting_split_enabled() || sr::p11_split_enabled() {
        sr::ORIG_FREE_PHASE.store(o.get(0x4ea5b20), Release);
        t.put(0x4ea5b20, ptr!(sr::safe_free_phase));
    }
    if sr::lighting_split_enabled() {
        t.put(0x15b4b71, ptr!(sr::larp_light_at_3f));
        t.put(0x15b5120, ptr!(sr::larp_light_at_5120));
        t.put(0x15b58ae, ptr!(sr::light_at_47));
        t.put(0x15b5c14, ptr!(sr::light_at_48));
        t.put(0x15b5c66, ptr!(sr::larp_light_at_49));
        t.put(0x15b6207, ptr!(sr::light_at_49b));
        t.put(0x15b63b4, ptr!(sr::larp_light_at_63b4));
        t.put(0x15b644a, ptr!(sr::light_at_4e));
        sr::SPLIT_INSTALLED.store(true, Release);
        sr::SPLIT_3WAY_INSTALLED.store(true, Release);
        sr::SPLIT_4WAY_INSTALLED.store(true, Release);
        tracing::info!(
            "lighting split: installed (3-way={} 4-way={} sync={:?}: A1=0x3e..0x15b511b, A2=0x15b5120..0x48, B=0x49..0x4b, C=0x15b63ab..0x53)",
            sr::lighting_split_3way_enabled(),
            sr::lighting_split_4way_enabled(),
            sr::lighting_3way_sync()
        );
    }
    if sr::p11_split_enabled() {
        t.put(0x1258b62, ptr!(sr::larp_p11_at_58));
        t.put(0x12590ba, ptr!(sr::larp_p11_at_6d));
        sr::P11_SPLIT_INSTALLED.store(true, Release);
    }
}

use crate::tupdate_trace as jobs;
// HAL tail-dispatches the operand. Calling the old timing wrappers here
// would execute it twice.
unsafe extern "system" fn dispatch(regs: *mut Regs, rsp: usize, target: usize) {
    if jobs::active() {
        let regs = unsafe { &*regs };
        jobs::dispatched(jobs::Dispatched {
            target,
            rsp,
            returns_to: regs.ret as usize,
            context: regs.rcx as usize,
            node: regs.rdx as usize,
        });
    }
}
fn tracing_hooks(t: &mut Targets, base: usize, size: usize, trace_path: std::path::PathBuf) -> Result<bool> {
    if std::env::var_os("LARP_TUPDATE_JOB_TRACE").as_deref() != Some(std::ffi::OsStr::new("1")) {
        return Ok(false);
    }
    jobs::BASE.store(base, Release);
    jobs::SIZE.store(size, Release);
    jobs::RING.store(jobs::ring_len(std::env::var("LARP_TUPDATE_RING").ok().as_deref()), Release);
    jobs::MIN_TICKS.store(
        jobs::calibrated_ticks(jobs::min_us(std::env::var("LARP_TUPDATE_MIN_US").ok().as_deref())),
        Release,
    );
    ensure!(
        jobs::REPORT
            .set(jobs::Report {
                start: std::time::Instant::now(),
                tsc: jobs::tsc(),
                trace_path
            })
            .is_ok(),
        "already tracing jobs"
    );
    let sites = jobs::core_sites();
    for site in sites.iter().chain(&jobs::push_sites()) {
        let row = PLAN.iter().find(|row| row.rva as usize == site.rva).context("unknown trace site")?;
        let target = match row.kind {
            Kind::Indirect => ptr!(dispatch),
            Kind::Call(_) => site.target,
            _ => bail!("trace ABI mismatch"),
        };
        t.put(row.rva, target);
    }
    jw::BASE.store(base, Release);
    t.put(0x5df640, ptr!(jobs::descriptor_wait));
    *t.0.get_mut(&0x812620).context("missing tick")? = ptr!(h::profiled_ingame_tick);
    *t.0.get_mut(&0x221c3b9).context("missing SysDep wait")? = ptr!(profiled_sysdep);
    jobs::CORE_INSTALLED.store(sites.len(), Release);
    jobs::PUSH_MASK.store((1 << jobs::push_sites().len()) - 1, Release);
    jobs::init_tables();
    jobs::ACTIVE.store(true, Release);
    let worker = std::thread::Builder::new()
        .name("larp-tupdate-report".into())
        .spawn(jobs::report_worker)?;
    let _ = jobs::REPORT_THREAD.set(worker.thread().clone());
    Ok(true)
}

use crate::spawn_spot as spawn;
use larp_hle::modules::gameinput::{self, playstation as ps};


fn ui_callbacks(image: &LoadedImage, t: &mut Targets, o: &Originals, capture_ped: bool, hash: &str) -> Result<()> {
    let base = image.base();
    let hooks = larp_game::hooks::hooks(hash).context("no retail table")?;
    macro_rules! bind {
        ($r:literal,$f:expr,$slot:expr) => {{
            $slot.store(o.get($r), Release);
            t.put($r, ptr!($f));
        }};
    }
    let weather = hooks.weather.context("weather")?;
    let _ = spawn::WEATHER_GLOBALS.set((weather.globals, base));
    // Mods use the baked row even when built-in capture is disabled.
    bind!(0x4504480, spawn::player_ped_id_detour, spawn::ORIG_PLAYER_PED_ID);
    spawn::install_warp(base, weather);
    if capture_ped || larp_gpu::qa_remote::enabled() {
        spawn::TITLE_BASE.store(base, Release);
    }
    if capture_ped {
        spawn::DETOUR_INSTALLED.store(true, Release);
    }
    larp_gpu::bug_bundle::set_spawn_spot_provider(spawn::capture_for_bundle);
    if h::parse_opt_in(std::env::var("LARP_TLAS_AUDIT").ok().as_deref()) {
        let _ = h::TLAS_AUDIT_AT.set((base, hooks.tlas_audit.context("TLAS audit")?));
        t.before(0x16efb58, h::tlas_audit_before);
    }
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
        let offsets = larp_game::KNOWN_BUILDS[0].key_prompts;
        let rva = 0x58f2b90;
        ensure!(offsets.class_lookup.0 == rva, "unexpected class lookup");
        // SAFETY: Originals validated this entry and its continuation before
        // any title thread starts. Only the data pointer is written here.
        let (result, callback) = unsafe {
            larp_loader::baked_entry(base + rva as usize, o.get(rva), || {
                larp_game::prompts::hook::install(image, offsets, looks)
            })
        };
        result.map_err(|e| anyhow::anyhow!("movie pointer: {e:?}"))?;
        ensure!(callback != 0, "missing baked class lookup");
        t.put(rva, callback);
    }
    // Testing owns settings through F10. Unselected native menu rows
    // retain the image's verified continuations.
    Ok(())
}

fn pad_data(image: &LoadedImage, t: &mut Targets) -> Result<()> {
    use larp_loader::vehicle_notch as notch;
    let base = image.base();
    ps::CONNECTED_NOW.store(ps::present(), Release);
    if ps::hooks_enabled() {
        let original = base + ps::APPLY_RVA;
        change(image, ps::APPLY_SLOT_RVA as _, ptr!(ps::apply_hook).to_le_bytes(), |old| {
            old == original.to_le_bytes()
        })?;
        ps::ORIGINAL.store(original, Release);
        notch::BASE.store(base, Release);
        notch::LOG.store(ps::env_flag("LARP_PAD_EFFECTS_LOG") as usize, Release);
        notch::set_active(ps::enabled());
        t.put(0xd1ab6a, ptr!(notch::producer));
        // This updates only a non-executable function pointer slot.
        unsafe { larp_loader::ps5_rumble::install(base, image.info().size_of_image as usize, ps::enabled()) };
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicBool, AtomicU32};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_POINTERS, RemoveVectoredExceptionHandler,
    };

    #[test]
    fn strict_section_ranges_and_flags() {
        let valid = SectionInfo {
            name: ".nvbc".into(),
            rva: 0x2000,
            virtual_size: SIZE as u32,
            file_offset: 512,
            file_size: 0x80600,
            characteristics: 0xc0000040,
        };
        let check = |ss: &[SectionInfo]| section(ss, 0x90000, ".nvbc", 0xc0000040).is_ok();
        assert!(check(std::slice::from_ref(&valid)));
        assert!(!check(&[valid.clone(), valid.clone()]));
        for bad in [
            SectionInfo {
                rva: 0xfffff000,
                ..valid.clone()
            },
            SectionInfo {
                rva: 0x2001,
                ..valid.clone()
            },
            SectionInfo {
                file_size: 1,
                ..valid.clone()
            },
            SectionInfo {
                characteristics: 0xe0000040,
                ..valid.clone()
            },
        ] {
            assert!(!check(&[bad]));
        }
        assert!(!check(&[
            valid.clone(),
            SectionInfo {
                name: ".other".into(),
                rva: 0x1000,
                ..valid
            }
        ]));
    }

    #[test]
    fn all_cell_indices_and_both_layouts() {
        let small = cells(true, None, 3, false).unwrap();
        assert_eq!(small[0], 3840 | (2160u64 << 32));
        assert_eq!(small[1], 1920 | (1080u64 << 32));
        assert_eq!(small[2..11], [0, 0x3f2aaaab, 0x5200000, 0x4000000, 0, 0, 65535, 65535, 1]);
        assert_eq!(small[16..24], [3, 7, 4, 1, 0, 0, 2, 0]);
        assert_eq!(
            small[26..],
            [0x73c0, 0x9960, 0x2be0, 0x2b90, 0x860, 0x2b7b0, 0x295e8, 0x295fc, 0x29610]
        );
        let wide = cells(false, Some((3440, 1440)), 8, true).unwrap();
        assert_eq!(wide[0..4], [3840 | (2160u64 << 32), 3440 | (1440u64 << 32), 1, 0x3f800000]);
        assert_eq!(wide[14], 1);
        assert_eq!(wide[16..21], [8, 255, 9, 0, 1]);
        assert_eq!(
            wide[26..],
            [0x11510, 0xc290, 0xc2a0, 0xc260, 0x910, 0x2b8a0, 0x2b7b0, 0x2b818, 0x2b880]
        );
        for output in [(1280, 720), (1664, 936), (1920, 1080), (2560, 1440), (3840, 2160), (3440, 1440)] {
            let (w, h) = larp_hle::settings::legacy_ui_size(None);
            for series_s in [false, true] {
                let cells = cells(series_s, Some(output), 5, false).unwrap();
                assert_eq!(cells[0], u64::from(w) | (u64::from(h) << 32), "{output:?}");
            }
        }
        for (output, hud, pool) in [
            ((5120, 1440), (7680, 2160), 188u64),
            ((3440, 1440), (5160, 2160), 128),
            ((2560, 1080), (5120, 2160), 108),
            ((3840, 1600), (5184, 2160), 136),
        ] {
            let wide = cells_with_hud(false, Some(output), 5, false, hud).unwrap();
            let centred = cells(false, Some(output), 5, false).unwrap();
            assert_eq!(wide[0], u64::from(hud.0) | (u64::from(hud.1) << 32), "{output:?}");
            assert_eq!((wide[5], wide[6], wide[7]), (pool << 20, 0, 1), "{output:?}");
            assert_eq!((centred[6], centred[7]), (0, 0), "{output:?}");
            // Nothing else of the image changes with the interface's size.
            assert_eq!((wide[1..5].to_vec(), &wide[8..]), (centred[1..5].to_vec(), &centred[8..]), "{output:?}");
            assert!(cells_with_hud(true, Some(output), 5, false, hud).is_err(), "Series S");
        }
        assert!(cells_with_hud(false, Some((2560, 1440)), 5, false, (7680, 2160)).is_err());
        for n in [0, 9] {
            assert!(cells(false, None, n, false).is_err());
        }
        assert!(cells(false, Some((0, 100)), 5, false).is_err());
    }

    #[test]
    fn compaction_cell_defaults_on_and_honors_opt_out() {
        const EXPECTED: &str = "LARP_TEST_COMPACTION_CELL_EXPECTED";
        if let Ok(expected) = std::env::var(EXPECTED) {
            assert_eq!(cells(false, None, 5, false).unwrap()[15], expected.parse::<u64>().unwrap());
            return;
        }
        for setting in [None, Some("0"), Some("oFf"), Some(" false "), Some("no")] {
            let mut child = std::process::Command::new(std::env::current_exe().unwrap());
            child.args(["--exact", "run::baked_v2::tests::compaction_cell_defaults_on_and_honors_opt_out"]);
            if let Some(setting) = setting {
                child.env("LARP_GUT_DYN_COMPACTION", setting).env(EXPECTED, "0");
            } else {
                child.env_remove("LARP_GUT_DYN_COMPACTION").env(EXPECTED, "1");
            }
            let output = child.output().unwrap();
            assert!(output.status.success(), "compaction {setting:?}: {}", String::from_utf8_lossy(&output.stdout));
            assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
        }
    }

    #[test]
    fn order_and_single_publication() {
        static CALLS: AtomicU32 = AtomicU32::new(0);
        unsafe extern "system" fn register(r: *const Registration) -> i32 {
            let r = unsafe { &*r };
            if r.version != 2 || r.size != 24 || r.count != 387 {
                return -1;
            }
            CALLS.fetch_add(1, Release) as i32
        }
        unsafe extern "system" fn continuation(_: u32) -> u32 {
            0
        }
        unsafe extern "system" fn configure(p: *mut u8, n: usize, v: *const u64, k: usize) -> i32 {
            if n != SIZE || k != 35 {
                return -1;
            }
            unsafe {
                for i in 0..k {
                    p.add(80 + i * 32).cast::<u64>().write(*v.add(i))
                }
                p.add(40).cast::<u32>().write(1);
            }
            0
        }
        let hal = Hal {
            register,
            continuation,
            configure,
        };
        let mut rows: Vec<_> = plan(true)
            .map(|r| Binding {
                title: r.rva,
                continuation: 0,
                entry: ptr!(observe),
            })
            .collect();
        assert_eq!(plan(false).count(), 365);
        assert_eq!(plan(true).filter(|r| matches!(r.kind, Kind::Replay(_))).count(), 100);
        assert_eq!(plan(true).filter(|r| matches!(r.kind, Kind::Before(_))).count(), 11);
        assert_eq!(plan(true).map(|r| r.rva).collect::<BTreeSet<_>>().len(), ROWS);
        assert!(hal.bind(true, &rows[1..]).is_err());
        rows.swap(271, 272);
        assert!(hal.bind(true, &rows).is_err());
        rows.swap(271, 272);
        hal.bind(true, &rows).unwrap();
        assert!(hal.bind(true, &rows).is_err());
        let mut mem = vec![0u64; SIZE / 8];
        let ptr = mem.as_mut_ptr().cast::<u8>();
        let values = cells(false, None, 5, true).unwrap();
        unsafe {
            assert!(hal.publish(ptr as usize, &values).is_err());
            ptr.cast::<[u8; 8]>().write(*b"NVIBC001");
            ptr.add(8).cast::<[u32; 9]>().write([1, SIZE as u32, 64, 32, 35, 1216, 65535, 8, 0]);
            hal.publish(ptr as usize, &values).unwrap();
            assert!(hal.publish(ptr as usize, &values).is_err());
        }
    }

    static ADAPTER_TEST: std::sync::Mutex<()> = std::sync::Mutex::new(());
    #[test]
    fn m6_table_is_optional_but_indivisible() {
        let _guard = ADAPTER_TEST.lock().unwrap();
        let original = Originals(
            plan(true)
                .filter(|r| r.continuation)
                .map(|r| (r.rva, 0x1000000 + r.rva as usize))
                .collect(),
        );
        let table = larp_game::hooks::hooks(larp_game::KNOWN_BUILDS[0].canonical_blake3)
            .unwrap()
            .subrender
            .unwrap();
        let build = |include, bridge: Option<&[usize]>| {
            let mut t = Targets::default();
            for r in plan(include).filter(|r| matches!(r.kind, Kind::Typed) && !r.continuation) {
                t.put(r.rva, ptr!(observe));
            }
            assemble(0x10000, include, bridge, &original, t, table.replay, true)
        };
        let bridge: [usize; 22] = std::array::from_fn(|i| 0x500000 + i);
        let slots = build(true, Some(&bridge)).unwrap();
        assert!(slots[M6].iter().map(|s| s.entry).eq(bridge));
        assert!(build(true, Some(&bridge[..21])).is_err());
        assert!(build(true, Some(&[0; 22])).is_err());
        assert!(build(false, Some(&bridge)).is_err());
        assert_eq!(build(false, None).unwrap().len(), 365);
        let mut out = [0u8; 3];
        let src = [1u8, 2, 3];
        unsafe { volume_copy(out.as_mut_ptr(), &src.as_ptr(), 3) };
        assert_eq!(out, src);
    }

    #[test]
    fn before_and_replay_keep_win64_registers_and_stack() {
        let _guard = ADAPTER_TEST.lock().unwrap();
        unsafe extern "C" fn adjust(p: *mut Regs) {
            unsafe { (*p).rcx += 10 }
        }
        type Call = unsafe extern "system" fn(u64, f64, u64, u64, u64) -> f64;
        unsafe extern "system" fn sum(a: u64, b: f64, c: u64, d: u64, e: u64) -> f64 {
            (a + c + d + e) as f64 + b
        }
        BEFORE[0].observer.store(ptr!(adjust), Release);
        BEFORE[0].original.store(ptr!(sum), Release);
        let before: Call = unsafe { std::mem::transmute(before_entries()[0]) };
        assert_eq!(unsafe { before(1, 2.5, 3, 4, 5) }, 25.5);
        REPLAY[0].original.store(ptr!(sum), Release);
        let replay: Call = unsafe { std::mem::transmute(replay_entries()[0]) };
        assert_eq!(unsafe { replay(1, 2.5, 3, 4, 5) }, 15.5);
    }

    #[unsafe(naked)]
    unsafe extern "system" fn try_write(_p: *mut u8) {
        core::arch::naked_asm!("mov byte ptr [rcx],1", "ret");
    }
    static PAGE_AT: AtomicUsize = AtomicUsize::new(0);
    static FAULT: AtomicBool = AtomicBool::new(false);
    unsafe extern "system" fn trap(e: *mut EXCEPTION_POINTERS) -> i32 {
        unsafe {
            let r = &*(*e).ExceptionRecord;
            if r.ExceptionCode as u32 != 0xc0000005
                || r.ExceptionAddress as usize != ptr!(try_write)
                || r.NumberParameters < 2
                || r.ExceptionInformation[0] != 1
                || r.ExceptionInformation[1] != PAGE_AT.load(Acquire)
            {
                return 0;
            }
            FAULT.store(true, Release);
            (*(*e).ContextRecord).Rip += 3; // C6 01 01, resume at ret
            -1
        }
    }
    #[test]
    fn writable_second_page_is_rejected_and_rx_write_raises_access_violation() {
        unsafe {
            let mem = VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE);
            assert!(!mem.is_null());
            let mut old = 0;
            assert_ne!(VirtualProtect(mem, PAGE, PAGE_EXECUTE_READ, &mut old), 0);
            assert!(pages(mem as usize, PAGE + 1, true).unwrap_err().to_string().contains("writable"));
            let second = mem.cast::<u8>().add(PAGE);
            let boot = Boot {
                cells: 0,
                text: mem as usize,
                length: PAGE,
                nvi: second as usize,
                nvi_len: PAGE,
                m6: false,
            };
            assert_eq!(boot.audit().unwrap_err().to_string(), ".nvi");
            assert_ne!(VirtualProtect(second.cast(), PAGE, PAGE_EXECUTE_READ, &mut old), 0);
            assert_eq!(pages(mem as usize, PAGE + 1, true).unwrap(), 2);
            assert_eq!(boot.audit().unwrap(), (1, 1));
            PAGE_AT.store(second as usize, Release);
            let handler = AddVectoredExceptionHandler(1, Some(trap));
            assert!(!handler.is_null());
            try_write(second);
            assert_ne!(RemoveVectoredExceptionHandler(handler), 0);
            assert!(FAULT.load(Acquire));
            assert_eq!(second.read_volatile(), 0);
            assert_ne!(VirtualFree(mem, 0, MEM_RELEASE), 0);
        }
    }

    fn probe_http(
        image: &LoadedImage,
        initialize: unsafe extern "system" fn(*mut c_void) -> i32,
    ) -> Result<()> {
        use larp_hle::modules::{hc::IAT_START, xasync};
        use std::ptr::{null, null_mut};

        macro_rules! slot {
            ($index:expr, $ty:ty) => {{
                let rva = IAT_START + $index * 8;
                let address = unsafe { image.read_pointer(rva) }.map_err(|e| anyhow::anyhow!("{e:?}"))?;
                unsafe { std::mem::transmute::<usize, $ty>(address) }
            }};
        }
        extern "system" fn done(block: *mut xasync::AsyncBlock) {
            let count = unsafe { &*(*block).context.cast::<AtomicU32>() };
            count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let create = slot!(2, unsafe extern "system" fn(*mut *mut c_void) -> i32);
        let perform = slot!(5, unsafe extern "system" fn(*mut c_void, *mut xasync::AsyncBlock) -> i32);
        let error = slot!(26, unsafe extern "system" fn(*mut c_void, *mut i32, *mut u32) -> i32);
        let close = slot!(1, unsafe extern "system" fn(*mut c_void) -> i32);
        let cleanup = slot!(0, unsafe extern "system" fn(*mut xasync::AsyncBlock) -> i32);

        let mut queue = null();
        assert_eq!(xasync::XTaskQueueCreate(3, 0, &mut queue), 0);
        let count = AtomicU32::new(0);
        let mut block = xasync::AsyncBlock {
            queue,
            context: std::ptr::from_ref(&count).cast_mut().cast(),
            callback: Some(done),
            internal: [0; 4],
        };
        let mut call = null_mut();
        assert_eq!(unsafe { initialize(null_mut()) }, 0);
        assert_eq!(unsafe { create(&mut call) }, 0);
        assert_eq!(unsafe { perform(call, &mut block) }, 0);
        assert_eq!(xasync::XAsyncGetStatus(&mut block, true), 0);
        assert_eq!(count.load(std::sync::atomic::Ordering::Relaxed), 0);
        assert!(xasync::XTaskQueueDispatch(queue, 1, 1000));
        assert_eq!(count.load(std::sync::atomic::Ordering::Relaxed), 1);
        let (mut network, mut platform) = (0, 0);
        assert_eq!(unsafe { error(call, &mut network, &mut platform) }, 0);
        assert_eq!((network as u32, platform), (0x8923_5006, 0x8007_2efd));
        assert_eq!(unsafe { close(call) }, 0);
        assert_eq!(unsafe { cleanup(&mut block) }, 0);
        assert_eq!(xasync::XAsyncGetStatus(&mut block, true), 0);
        assert!(xasync::XTaskQueueDispatch(queue, 1, 1000));
        assert_eq!(count.load(std::sync::atomic::Ordering::Relaxed), 2);
        xasync::XTaskQueueCloseHandle(queue);
        println!("HTTP HAL: all 38 IAT slots bound, failed closed before registration, offline callback and HRESULTs verified");
        Ok(())
    }

    fn probe_bink(image: &LoadedImage, registered: bool) -> Result<()> {
        use larp_hle::modules::bink_native::IAT_START;
        use std::ptr::null;
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Threading::OpenThread;

        macro_rules! slot {
            ($index:expr, $ty:ty) => {{
                let address = unsafe { image.read_pointer(IAT_START + $index * 8) }.map_err(|e| anyhow::anyhow!("{e:?}"))?;
                unsafe { std::mem::transmute::<usize, $ty>(address) }
            }};
        }
        let info = slot!(7, unsafe extern "system" fn(i32, *mut u64) -> i32);
        let open = slot!(10, unsafe extern "system" fn(*const c_void, *const c_void, u32) -> *mut c_void);
        let request_stop = slot!(13, unsafe extern "system" fn(*const u32, i32));
        let start = slot!(20, unsafe extern "system" fn(i32, *const c_void) -> i32);
        let wait_stop = slot!(22, unsafe extern "system" fn(*const u32, i32));

        let mut thread = u64::MAX;
        assert!(unsafe { open(null(), null(), 0x0400_0000) }.is_null());
        assert_eq!(unsafe { start(0, null()) }, i32::from(registered));
        assert_eq!(unsafe { info(0x400, &mut thread) }, i32::from(registered));
        if !registered {
            assert_eq!(thread, u64::MAX);
            return Ok(());
        }
        let handle = unsafe { OpenThread(0x1f_ffff, 0, thread as u32) };
        ensure!(!handle.is_null(), "OpenThread refused the Bink async thread id {thread}");
        unsafe { CloseHandle(handle) };
        unsafe { request_stop([0].as_ptr(), 1) };
        unsafe { wait_stop([0].as_ptr(), 1) };
        assert_eq!(unsafe { info(0x400, &mut thread) }, 0);
        println!("Bink HAL: all 23 IAT slots bound, failed closed before registration, async thread id {thread} opened");
        Ok(())
    }

    // Run in a fresh Wine process with a verified Cut 10c fixture and its
    // matching HAL in cwd. Neither is distributed with the runtime.
    #[test]
    #[ignore = "requires the offline Cut 10c PE and matching HAL"]
    fn verified_image_and_real_hal() -> Result<()> {
        use windows_sys::Win32::System::LibraryLoader::LoadLibraryA;
        let path = std::path::PathBuf::from("fixture.exe");
        let bytes = std::fs::read(&path)?;
        let info = larp_pe::ImageInfo::parse(&bytes)?;
        let base =
            unsafe { VirtualAlloc(std::ptr::null(), info.size_of_image as _, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) } as usize;
        ensure!(base != 0, "allocating test image");
        // Map helpers read SizeOfImage from the in-memory PE headers.
        let headers = info
            .sections
            .iter()
            .filter(|s| s.file_size != 0)
            .map(|s| s.file_offset)
            .min()
            .unwrap() as usize;
        ensure!(headers <= PAGE && headers <= bytes.len(), "invalid retail headers");
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), base as *mut u8, headers) };
        for s in &info.sections {
            let start = s.file_offset as usize;
            let dst = base + s.rva as usize;
            let data = &bytes[start..start + s.file_size as usize];
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), dst as *mut u8, data.len()) };
            if s.name == ".rdata" {
                // Relocate data pointers used by the offline harness.
                for chunk in unsafe { std::slice::from_raw_parts_mut(dst as *mut u64, data.len() / 8) } {
                    if let Some(off) = chunk
                        .checked_sub(info.image_base)
                        .filter(|&off| off < u64::from(info.size_of_image))
                    {
                        *chunk = base as u64 + off;
                    }
                }
                // Synthetic loader TLS index, no title thread is started.
                let tls = info.tls.as_ref().unwrap().directory_rva as usize;
                unsafe { ((base + tls + 16) as *mut usize).write_unaligned(base + PAGE - 4) };
            }
            let protection = match s.characteristics >> 29 {
                3 => PAGE_EXECUTE_READ,
                2 => PAGE_READONLY,
                _ => continue,
            };
            let mut old = 0;
            ensure!(
                unsafe { VirtualProtect(dst as _, s.virtual_size as _, protection, &mut old) } != 0,
                "test protection"
            );
        }
        let image = unsafe { LoadedImage::from_process_module(base as _, Default::default(), info) }?;
        let boot = Boot::detect(&image)?.context("missing boot cells")?;
        let hash = larp_game::KNOWN_BUILDS[0].canonical_blake3;
        let homes = baked_subrender_homes(&image, hash)?.unwrap();
        let dll = unsafe { LoadLibraryA(c".\\larp_hal.dll".as_ptr().cast()) };
        ensure!(!dll.is_null(), "LoadLibrary failed {}", std::io::Error::last_os_error());
        validate_direct_header(&image)?;
        let session = unsafe { HalSession::register_loaded(dll, "larp_hal.dll".into()) }.map_err(anyhow::Error::msg)?;
        let hal = Hal::from_session(&session)?;
        for module in image.info().imports.iter().filter(|m| is_hal_dll(&m.dll)) {
            for e in &module.entries {
                let ptr = session.resolve_symbol(&e.symbol).context("missing real HAL export")?;
                unsafe { image.write_pointer(e.iat_slot_rva, ptr) }.map_err(|e| anyhow::anyhow!("{e:?}"))?;
            }
        }
        let http_slots = direct_http_slots(image.info())?;
        let bink_slots = direct_bink_slots(image.info())?;
        if bink_slots != 0 {
            probe_bink(&image, false)?;
        }
        if http_slots != 0 {
            use larp_hle::modules::hc::IAT_START;
            let initialize = unsafe { image.read_pointer(IAT_START + 34 * 8) }.map_err(|e| anyhow::anyhow!("{e:?}"))?;
            let initialize: unsafe extern "system" fn(*mut c_void) -> i32 =
                unsafe { std::mem::transmute(initialize) };
            assert_eq!(unsafe { initialize(std::ptr::null_mut()) }, 0x8923_5001_u32 as i32);
            register_direct_slots(&image, &session, boot.count(), http_slots, bink_slots)?;
            probe_http(&image, initialize)?;
        } else {
            register_direct_slots(&image, &session, boot.count(), 0, bink_slots)?;
        }
        if bink_slots != 0 {
            probe_bink(&image, true)?;
        }
        let sga = BakedSga::from_imports(image.info())?.context("missing SGA")?;
        let text = || unsafe { std::slice::from_raw_parts(boot.text as *const u8, boot.length) }.to_vec();
        let mut patched = text();
        ensure!(boot.count() == 387, "expected the combined Cut 10c fixture");
        ensure!(pages(boot.text, boot.length, true)? == 24384, "incomplete retail audit");
        sga.register_baked_sga(&image, &session)?;
        let table = boot.bridge(base)?;
        let options = Options {
            hash,
            homes,
            series_s: false,
            budget: None,
            bridge: table.as_ref().map(|t| t.as_slice()),
            trace_path: "trace.tsv".into(),
            capture_ped: false,
        };
        let env = |key| std::env::var(key).ok();
        assert!(!larp_hle::heapfeed::on());
        assert_eq!(larp_hle::slotfree::push_target(), 0);
        boot.initialize(&image, &hal, options, || Ok(false))?;
        let take_stub = session.resolve_symbol(&ImportSymbol::Name {
            hint: 0,
            name: "cut10_title_opt_priority_scan_scan_4d9d9f0".into(),
        }).context("missing job take stub")?;
        let take_entry = unsafe {
            assert_eq!((take_stub as *const u16).read_unaligned(), 0x25ff);
            let rel = ((take_stub + 2) as *const i32).read_unaligned();
            ((take_stub + 6).wrapping_add_signed(rel as isize) as *const usize).read()
        };
        crate::worker_poll::start(base);
        let polling = crate::worker_poll::requested();
        assert_eq!(take_entry, if polling { ptr!(crate::worker_poll::take) } else { ptr!(opt::priority_scan::scan) });
        assert_eq!(crate::worker_poll::take_return(), if polling { base + 0x221c261 } else { 0 });
        let polled = crate::worker_poll::polled_pools();
        assert_eq!(polling, !polled.is_empty());
        if std::env::var_os("LARP_WORKER_POLL_POOLS").is_none() {
            let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
            let default_us = crate::worker_poll::default_poll_for_threads(threads).0;
            let us = std::env::var_os("LARP_WORKER_POLL_US")
                .map_or(u64::from(default_us), |v| v.to_string_lossy().trim().parse().unwrap_or(0));
            assert_eq!(polling, us > 0);
            if polling {
                assert_eq!(polled, [0]);
            }
        }
        println!("worker poll requested={polling} pools={polled:?}, job take destination verified");
        crate::rain::install(hash, base, image.info().size_of_image as usize, true);
        assert!(larp_hle::settings::rain_hook_available());
        let weather_stub = session.resolve_symbol(&ImportSymbol::Name {
            hint: 0,
            name: "cut10_weather_hook_update_dynamic_2370f50".into(),
        }).context("missing weather update stub")?;
        let weather_entry = unsafe {
            assert_eq!((weather_stub as *const u16).read_unaligned(), 0x25ff);
            let rel = ((weather_stub + 2) as *const i32).read_unaligned();
            ((weather_stub + 6).wrapping_add_signed(rel as isize) as *const usize).read()
        };
        let (expected_entry, original) = if weather::env_enabled() {
            (ptr!(weather::hook_update_dynamic), &weather::ORIG_UPDATE_DYNAMIC)
        } else {
            (ptr!(crate::rain::hook_update_dynamic), &crate::rain::ORIG_UPDATE_DYNAMIC)
        };
        assert_eq!(weather_entry, expected_entry);
        let weather_cont = unsafe { (hal.continuation)(0x2370f50) };
        assert_ne!(weather_cont, 0);
        assert_eq!(original.load(Acquire), base + weather_cont as usize);
        assert!(larp_hle::heapfeed::on());
        // Read the real HAL destinations back. Removing any required
        // callback must invalidate the whole set.
        let mut announcements = Vec::new();
        for row in plan(true).filter(|r| r.name.starts_with("cut10_heap_events_")) {
            let stub = session.resolve_symbol(&ImportSymbol::Name { hint: 0, name: row.name.into() }).unwrap();
            unsafe {
                assert_eq!((stub as *const u16).read_unaligned(), 0x25ff);
                let rel = ((stub + 2) as *const i32).read_unaligned();
                let entry = ((stub + 6).wrapping_add_signed(rel as isize) as *const usize).read();
                announcements.push(Binding { title: row.rva, continuation: 0, entry });
            }
        }
        assert_eq!(announcements.len(), 19);
        check_heap_events(&announcements)?;
        let mut required = 0;
        for i in 0..announcements.len() {
            let entry = std::mem::take(&mut announcements[i].entry);
            required += usize::from(check_heap_events(&announcements).is_err());
            announcements[i].entry = entry;
        }
        assert_eq!(required, 17);
        assert_eq!(heap::TABLE.get().unwrap().1, base);
        assert!(larp_gpu::rootsize::is_hooked() && larp_gpu::bvh::hooked());
        assert!(larp_gpu::pager::hooks_ready());
        assert!(larp_gpu::dlss::render_hook_ready());
        assert!(larp_hle::settings::live() && larp_hle::rainrange::is_hooked());
        #[cfg(feature = "diagnostics")]
        assert!(larp_gpu::texevents::mips::is_hooked());
        assert!(pieces::AT.get().is_some() && copyback::AT.get().is_some() && mips::AT.get().is_some());
        assert!(poolfull::AT.get().is_some());
        if env("LARP_RECORD_POOL").is_none() || env("LARP_MATERIAL_POOL_MIB").is_none() {
            assert!(poolfix::AT.get().is_some());
        }
        let view_stub = session
            .resolve_symbol(&ImportSymbol::Name {
                hint: 0,
                name: "cut10_hooks_view_pool_freed_4fb0580".into(),
            })
            .unwrap();
        let view_entry = unsafe {
            assert_eq!((view_stub as *const u16).read_unaligned(), 0x25ff);
            let rel = ((view_stub + 2) as *const i32).read_unaligned();
            ((view_stub + 6).wrapping_add_signed(rel as isize) as *const usize).read()
        };
        assert_eq!(view_entry, ptr!(h::view_pool_freed));
        let view_cont = unsafe { (hal.continuation)(VIEW_POOL_FREE_RVA) };
        assert_ne!(view_cont, 0);
        let expected_view_free = base + view_cont as usize;
        assert_eq!(h::VIEW_POOL_FREE.load(Acquire), expected_view_free);
        assert_eq!(larp_hle::slotfree::push_target(), expected_view_free);
        extern "win64" fn ped_probe(ctx: *mut c_void) {
            unsafe { *ctx.cast::<u32>() += 1 };
        }
        let ped_stub = session.resolve_symbol(&ImportSymbol::Name {
            hint: 0,
            name: "cut10_spawn_spot_player_ped_id_detour_4504480".into(),
        }).context("missing PLAYER_PED_ID stub")?;
        let continuation = unsafe { (hal.continuation)(0x4504480) };
        assert_ne!(continuation, 0);
        let orig = spawn::nvi_register_ped_hook_v1(Some(ped_probe));
        assert_eq!(orig, base + continuation as usize);
        let dispatch: unsafe extern "win64" fn(*mut c_void) = unsafe { std::mem::transmute(ped_stub) };
        let mut calls = 0u32;
        unsafe { dispatch(std::ptr::addr_of_mut!(calls).cast()) };
        assert_eq!(calls, 1);
        assert_eq!(spawn::nvi_register_ped_hook_v1(None), orig);
        println!("slotfree::placed={expected_view_free:#x}, ped trampoline={orig:#x}, callbacks={calls}");
        assert_ne!(jobpool::LOOKUP.load(Acquire), 0);
        assert_eq!(h::SYSDEP_BASE.load(Acquire), base);
        assert!(h::SYSDEP_FUTEX_READY.load(Acquire));
        assert_eq!(sr::LPT_BASE.load(Acquire), base);
        assert!(sr::CREDIT_HOOKS_READY.load(Acquire));
        if sr::LPT_THREADS.load(Acquire) as usize > sr::BUILT {
            assert!(sr::LIVE.get().is_some());
        }
        assert_eq!(veh::BASE.load(Acquire), base);
        assert!(veh::KNOWN_BUILD.load(Acquire) && veh::AC_HOOKED.load(Acquire));
        assert_eq!(rec::PLACED.load(Acquire), rec::parse(env("LARP_RECSET_GUARD").as_deref()).is_some());
        if env("LARP_VIEW_FINISH_GUARD").is_none() {
            assert_eq!(view::MODE.load(Acquire), view::ACT);
            assert_ne!(view::ORIGINAL.load(Acquire), 0);
        }
        assert_eq!(jw::ACTIVE.load(Acquire), jw::requested() != jw::Mode::Off);
        if jw::ACTIVE.load(Acquire) {
            assert!(jw::POOLS_OK.load(Acquire));
            assert_eq!(jw::DESC_ACTIVE.load(Acquire), jw::descriptor_wait_requested());
        }
        println!("baked heapfeed on, guards, scheduler, vehicle and engine signals verified");
        let enabled = larp_gpu::m6_de_uma();
        assert_eq!(table.is_some(), enabled);
        let expected = table.unwrap_or_else(|| stock_m6(base));
        for (row, entry) in PLAN[M6].iter().zip(expected) {
            let stub = session.resolve_symbol(&ImportSymbol::Name { hint: 0, name: row.name.into() }).unwrap();
            // Check the published destination of the real HAL's RIP-relative jump.
            unsafe {
                assert_eq!((stub as *const u16).read_unaligned(), 0x25ff);
                let rel = ((stub + 2) as *const i32).read_unaligned();
                assert_eq!(((stub + 6).wrapping_add_signed(rel as isize) as *const usize).read(), entry);
            }
        }
        println!("M6 enabled={enabled}, verified all 22 real HAL jump destinations");
        if enabled { m6::check_cpu_rings(); }
        sga.validate(&image, &session)?;
        assert!(unsafe { hal.publish(boot.cells, &cells(false, None, 5, false)?) }.is_err());
        let text_rva = boot.text - base;
        super::list_slices::patch_text(&mut patched, text_rva)?;
        let now = text();
        for rva in [
            larp_recomp::ring::RING_BUMP_FAST_RVA, larp_recomp::ring::RING_ALLOC_GFX_RVA,
            larp_recomp::ring::RING_ALLOC_CMP_RVA, larp_recomp::sga_step4b::title_rva::GFX_SRV_CALLBACK,
        ] {
            let jump = rva - text_rva..rva - text_rva + 5;
            ensure!(now[jump.start] == 0xe9, "no detour at {rva:#x}");
            patched[jump.clone()].copy_from_slice(&now[jump]);
        }
        ensure!(now == patched, ".text changed outside the detours and the list slices");
        assert_eq!(opt::TITLE_BASE.load(Acquire), base);
        assert_eq!(opt::PSO_CACHE_VERIFY.load(Acquire), opt::env_opt_in("LARP_PSO_CACHE_VERIFY"));
        if opt::env_default_on("LARP_PSO_CACHE") {
            assert_ne!(opt::ORIG_PSO_LOOKUP.load(Acquire), 0);
            assert_ne!(opt::ORIG_PSO_TEARDOWN.load(Acquire), 0);
        }
        if opt::env_default_on("LARP_FAST_SCAN_4DA9EC0") {
            assert_ne!(opt::ORIG_SCAN_4DA9EC0.load(Acquire), 0);
        }
        if opt::env_default_on("LARP_FAST_TANF") {
            assert_ne!(opt::ORIG_TANF.load(Acquire), 0);
        }
        assert!(larp_hle::cardmem::texture_drop_status().is_empty());
        assert_eq!(weather::AT.get().is_some(), weather::env_enabled());
        assert!(spawn::WEATHER_GLOBALS.get().is_some());
        if ps::hooks_enabled() {
            assert_eq!(larp_loader::vehicle_notch::BASE.load(Acquire), base);
            assert_ne!(ps::ORIGINAL.load(Acquire), 0);
        }
        let lod = larp_game::hooks::hooks(hash).unwrap().lod_scale.unwrap();
        assert_eq!(larp_hle::settings::lod_scale_address(), base + lod.scale);
        assert!(rt::UPSCALE_OK.load(Acquire));
        assert_eq!(rt::BASE.load(Acquire), base);
        let on = |name| std::env::var(name).ok().is_some_and(|v| matches!(v.trim(), "1" | "true" | "on"));
        if std::env::var_os("LARP_RT_EXPERIMENTAL").is_none() {
            assert!(!rt::experimental() && !rt::q3_ready());
        }
        if on("LARP_RT_EXPERIMENTAL") {
            assert!(rt::experimental() && rt::q3_ready());
            assert!(rt::tuning_status().0);
        }
        if std::env::var("LARP_RT_ULTRA").as_deref() == Ok("crisp") {
            assert_eq!(rt::tuning_status(), (true, true));
        }
        if std::env::var("LARP_DUALSENSE").as_deref() == Ok("0") {
            assert_eq!(pad::HOOKED.load(Acquire), on("LARP_DS_HAPTICS"));
        }
        assert!(*map::ON, "fixture requires map mouse enabled");
        assert_eq!(map::helper_status(), (true, true, true));
        let (text_pages, adapter_pages) = boot.audit()?;
        assert_eq!(text_pages, 24384);
        assert!(matches!(adapter_pages, 6 | 21), "unexpected .nvi RX pages: {adapter_pages}");
        println!(
            "RT stock/tuning {:?}, Q3 {}, map {:?}, .nvi {adapter_pages} RX pages",
            rt::tuning_status(),
            rt::q3_ready(),
            map::helper_status()
        );
        println!(
            "mapped offline fixture: {} RX pages, {} registrations, 35 published cells, unchanged .text",
            text_pages,
            boot.count()
        );
        Ok(())
    }

    #[test]
    fn view_pool_free_validation_and_rejected_hal_keep_push_zero() {
        let exe = std::env::current_exe().unwrap();
        let output = std::process::Command::new(&exe)
            .args(["--exact", "run::baked_v2::tests::view_pool_free_gate_child", "--nocapture"])
            .env("NVI_TEST_VIEW_POOL_FREE_GATE", "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(0), "stdout={stdout}\nstderr={stderr}");
        assert!(stdout.contains("1 passed"), "child test did not run: {stdout}");
        assert!(stdout.contains("VIEW_POOL_FREE_GATE_OK"), "missing marker: {stdout}");
    }

    #[test]
    fn view_pool_free_gate_child() {
        if std::env::var_os("NVI_TEST_VIEW_POOL_FREE_GATE").is_none() {
            return;
        }
        unsafe extern "system" fn reject(_: *const Registration) -> i32 {
            0x8000_4005u32 as i32
        }
        unsafe extern "system" fn accept(_: *const Registration) -> i32 {
            0
        }
        unsafe extern "system" fn continuation(_: u32) -> u32 {
            0
        }
        unsafe extern "system" fn configure(_: *mut u8, _: usize, _: *const u64, _: usize) -> i32 {
            0
        }

        let base = 0x1_4000_0000usize;
        let view_cont = 0x5678_0000u32;
        let expected_push = base + view_cont as usize;
        let slots: Vec<_> = plan(false)
            .map(|r| Binding {
                title: r.rva,
                continuation: if r.rva == VIEW_POOL_FREE_RVA { view_cont } else { 0 },
                entry: if r.rva == VIEW_POOL_FREE_RVA {
                    ptr!(h::view_pool_freed)
                } else {
                    ptr!(observe)
                },
            })
            .collect();

        assert_eq!(larp_hle::slotfree::push_target(), 0);
        h::VIEW_POOL_FREE.store(expected_push, Release);

        let without_row: Vec<_> = slots.iter().copied().filter(|b| b.title != VIEW_POOL_FREE_RVA).collect();
        assert!(check_view_pool_free(&without_row, base).is_err());
        assert_eq!(larp_hle::slotfree::push_target(), 0);

        let mut wrong_cb = slots.clone();
        wrong_cb.iter_mut().find(|b| b.title == VIEW_POOL_FREE_RVA).unwrap().entry = expected_push;
        assert!(check_view_pool_free(&wrong_cb, base).is_err());
        assert_eq!(larp_hle::slotfree::push_target(), 0);

        let mut zero_cont = slots.clone();
        zero_cont.iter_mut().find(|b| b.title == VIEW_POOL_FREE_RVA).unwrap().continuation = 0;
        assert!(check_view_pool_free(&zero_cont, base).is_err());
        assert_eq!(larp_hle::slotfree::push_target(), 0);

        h::VIEW_POOL_FREE.store(0, Release);
        assert!(check_view_pool_free(&slots, base).is_err());
        h::VIEW_POOL_FREE.store(expected_push + 8, Release);
        assert!(check_view_pool_free(&slots, base).is_err());
        assert_eq!(larp_hle::slotfree::push_target(), 0);

        h::VIEW_POOL_FREE.store(expected_push, Release);
        let validated = check_view_pool_free(&slots, base).unwrap();
        assert_eq!(validated, expected_push);
        assert_eq!(larp_hle::slotfree::push_target(), 0);

        let rejecting = Hal { configure, continuation, register: reject };
        assert!(bind_and_enable(&rejecting, false, &slots, validated).is_err());
        assert_eq!(larp_hle::slotfree::push_target(), 0);
        assert!(!larp_hle::heapfeed::on());

        let accepting = Hal { configure, continuation, register: accept };
        bind_and_enable(&accepting, false, &slots, validated).unwrap();
        assert_eq!(larp_hle::slotfree::push_target(), expected_push);
        assert!(larp_hle::heapfeed::on());

        println!("VIEW_POOL_FREE_GATE_OK");
    }
}
