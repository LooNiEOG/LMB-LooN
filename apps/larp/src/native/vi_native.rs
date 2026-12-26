//! Native Series X edge layout for supported widescreen modes.
//! Camera, canvas and loading logic adapted from outcome/VI-Ultrawide
//! v0.1.11 (b97f616), supplied custom snapshot. No proxy or disk edits.
//! LMB owns the display mode, temporal upscaler, HUD allocation and cutscene bars.
use anyhow::{Result, ensure};
pub(super) const RETAIL: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
pub(super) const NATIVE: &str = "2944a68e7111d7d71efb2dfba3cc9d09972f0b93cbde1743ff5752bcb2fadb7a";
type Patch = (usize, Vec<u8>, Vec<u8>);

pub(super) fn wanted((w, h): (u32, u32), series_s: bool, supported: bool, edges: bool) -> bool {
    !series_s && supported && edges && h != 0 && u64::from(w) * 9 > u64::from(h) * 16
}

const ASPECT_TABLE: usize = 0x654FC80;
const BASE_ASPECT_GETTER: usize = 0x73C0D0;
const CAMERA_ASPECT_CALLS: [usize; 5] = [0x417AB11, 0x4193A69, 0x418AAC9, 0x41798AA, 0x4163225];
const STUB: usize = 0x5F409EE;
const FOV_ASPECT_DISP: usize = 0x4163244;
/// The camera's FOV scaling is `fov * aspect / nearest(aspect)`, where this
/// call snaps the aspect to the title's preset table. 32:9 snaps to 16:9, which
/// doubles the FOV. Without the call xmm0 is still the real aspect, so the
/// ratio is 1 and the height of the view is the same as at 16:9.
/// From VI-Ultrawide c1e5a4f (#25, Selene0623, MIT).
const FOV_ASPECT_CALL: usize = 0x416323B;
const NEAREST_ASPECT: usize = 0x3DDC350;
fn rel(target: usize, next: usize) -> [u8; 4] {
    (target as i64 - next as i64).to_le_bytes()[..4]
        .try_into()
        .unwrap()
}
fn hex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}
/// Tiny assembler: bytes at RVA `at`, rel32 to RVAs or to labels resolved by `done`.
struct Asm {
    at: usize,
    c: Vec<u8>,
    labels: Vec<(&'static str, usize)>,
    fix: Vec<(usize, &'static str)>,
}
impl Asm {
    fn b(&mut self, h: &str) -> &mut Self {
        self.c.extend(hex(h));
        self
    }
    fn d(&mut self, v: u32) -> &mut Self {
        self.c.extend(v.to_le_bytes());
        self
    }
    fn to(&mut self, rva: usize) -> &mut Self {
        let n = self.at + self.c.len() + 4;
        self.c.extend(rel(rva, n));
        self
    }
    fn j(&mut self, op: &str, l: &'static str) -> &mut Self {
        self.b(op);
        self.fix.push((self.c.len(), l));
        self.c.extend([0; 4]);
        self
    }
    fn l(&mut self, l: &'static str) -> &mut Self {
        self.labels.push((l, self.c.len()));
        self
    }
    fn resolve(&mut self) {
        for (p, l) in std::mem::take(&mut self.fix) {
            let t = self
                .labels
                .iter()
                .find(|x| x.0 == l)
                .unwrap_or_else(|| panic!("label {l}"))
                .1;
            self.c[p..p + 4].copy_from_slice(&rel(t, p + 4));
        }
    }
}
/// "LOAD SAVED GAME?" and its like are full-screen 3840x2160 canvases set to stretch, so on a wider screen the text
/// was drawn stretched. Where the layout fetches such a canvas's design size (+0x12a5002, rbx its owner, rdi the
/// viewport size), first widen the design to the viewport's aspect: the stretch is then uniform and the band still
/// spans the screen. Any other fit mode, design size, or a screen no wider than 16:9 is left as it was.
const FIT_HOOK: usize = 0x12a5002;
const FIT_CAVE: usize = 0x5F40A00; // zero-filled .text tail, before MENU_CAVE
const DESIGN_GETTER: usize = 0x7bcd50;

fn fit_cave() -> Vec<u8> {
    let mut a = Asm {
        at: FIT_CAVE,
        c: vec![],
        labels: vec![],
        fix: vec![],
    };
    a.b("488b83e8000000")
        .b("4885c0")
        .j("0f84", "out") // mov rax, [rbx+0xe8]; test rax, rax
        .b("83781c01")
        .j("0f85", "out") // cmp dword [rax+0x1c], 1: stretch
        .b("80b95501000000")
        .j("0f84", "out") // cmp byte [rcx+0x155], 0: has its own design size
        .b("48b8")
        .d(3840f32.to_bits())
        .d(2160f32.to_bits()) // mov rax, (3840.0, 2160.0)
        .b("48398198000000")
        .j("0f85", "out") // cmp [rcx+0x98], rax
        .b("837f0400")
        .j("0f84", "out") // cmp dword [rdi+4], 0
        .b("c5fa10819c000000c5fa5907c5fa5e4704") // xmm0 = design.h * view.w / view.h
        .b("c5fa5f8198000000c5fa118198000000") // design.w = max(xmm0, design.w)
        .l("out")
        .b("e9")
        .to(DESIGN_GETTER);
    a.resolve();
    assert!(a.c.len() <= SHOWALL_CAVE - FIT_CAVE);
    a.c
}

/// Loading screen art: Scaleform movies of the loading screens (2560x1440 stage) are set to NoBorder (scale mode 3),
/// which zooms the stage until it covers the viewport, so on a wider screen the top and bottom of the art are cut off.
/// Where MovieImpl's view update reads the scale mode (+0x13cc16f `mov eax, [rsi+0xf0]`, the jump table over 0..3
/// next), NoBorder is taken as ShowAll (1): the whole stage, centred. Their layers reach past the stage (made to be
/// cropped), so at the update's entry (+0x13cc090, rcx the movie) such a movie also gets a scissor rect of the 16:9
/// stage (viewport at +0xa8: left, top, width, height at +0xb0..+0xbc, scissor +0xc0..+0xcc, flags +0xd0, 4 = use
/// scissor). SetViewport hands the game's viewport (no scissor) back each time it changes, and the update clips it
/// again. Only the loading screens were seen using NoBorder (every other movie is NoScale, laid out by the game).
const VIEW_UPDATE: usize = 0x13CC090;
const VIEW_ENTRY: &str = "565755534881ecc8000000";
const SCALE_MODE_READ: usize = 0x13CC16F;
const SHOWALL_CAVE: usize = FIT_CAVE + 0x6E; // right after FIT_CAVE's code (0x6e bytes), up to MENU_CAVE

fn showall_cave() -> (Vec<u8>, usize) {
    let mut a = Asm {
        at: SHOWALL_CAVE,
        c: vec![],
        labels: vec![],
        fix: vec![],
    };
    a.b("83b9f000000003")
        .j("0f85", "out") // cmp dword [rcx+0xf0], 3 (NoBorder); jne out
        .b("8b81bc000000")
        .b("6bc010")
        .b("99")
        .b("41b809000000")
        .b("41f7f8") // eax = height * 16 / 9: the stage's width
        .b("448b89b8000000")
        .b("4439c8")
        .j("0f8d", "out") // r9d = width; cmp eax, r9d; jge out (not wider than 16:9)
        .b("4129c1")
        .b("41d1f9")
        .b("440389b0000000") // r9d = left + (width - eax) / 2
        .b("448989c0000000")
        .b("448b91b4000000")
        .b("448991c4000000") // scissor left; scissor top = top
        .b("8981c8000000")
        .b("448b91bc000000")
        .b("448991cc000000") // scissor width = eax; scissor height = height
        .b("8389d000000004") // or dword [rcx+0xd0], 4: use the scissor rect
        .l("out")
        .b(VIEW_ENTRY)
        .b("e9")
        .to(VIEW_UPDATE + VIEW_ENTRY.len() / 2);
    let mode_at = a.c.len();
    a.b("8b86f0000000") // mov eax, [rsi+0xf0]: the movie's scale mode
        .b("83f803")
        .b("7505")
        .b("b801000000") // cmp eax, 3 (NoBorder); jne +5; mov eax, 1 (ShowAll)
        .b("e9")
        .to(SCALE_MODE_READ + 6);
    a.resolve();
    (a.c, mode_at)
}

fn loading_art() -> Vec<Patch> {
    let (cave, mode_at) = showall_cave();
    let jmp = |from: usize, to: usize, len: usize| {
        let mut j = vec![0xe9];
        j.extend(rel(to, from + 5));
        j.resize(len, 0x90);
        j
    };
    vec![
        (SHOWALL_CAVE, vec![0; cave.len()], cave),
        (
            VIEW_UPDATE,
            hex(VIEW_ENTRY),
            jmp(VIEW_UPDATE, SHOWALL_CAVE, VIEW_ENTRY.len() / 2),
        ),
        (
            SCALE_MODE_READ,
            hex("8b86f0000000"),
            jmp(SCALE_MODE_READ, SHOWALL_CAVE + mode_at, 6),
        ),
    ]
}

fn plan(aspect: f32, table: &[f32; 8]) -> Vec<Patch> {
    let mut p = Vec::new();
    let entry = if let Some(i) = table.iter().position(|x| (*x - aspect).abs() < 0.005) {
        ASPECT_TABLE + i * 4
    } else {
        let slot = ASPECT_TABLE + 20;
        p.push((
            slot,
            1.25f32.to_le_bytes().to_vec(),
            aspect.to_le_bytes().to_vec(),
        ));
        slot
    };
    let mut stub = hex("c5fa1005");
    stub.extend(rel(entry, STUB + 8));
    stub.push(0xc3);
    p.push((STUB, vec![0xcc; 9], stub));
    for site in CAMERA_ASPECT_CALLS {
        let call = |dest| [vec![0xe8], rel(dest, site + 5).to_vec()].concat();
        p.push((site, call(BASE_ASPECT_GETTER), call(STUB)));
    }
    p.push((
        FOV_ASPECT_DISP,
        rel(0x615A1C0, FOV_ASPECT_DISP + 4).to_vec(),
        rel(entry, FOV_ASPECT_DISP + 4).to_vec(),
    ));
    let nearest = [vec![0xe8], rel(NEAREST_ASPECT, FOV_ASPECT_CALL + 5).to_vec()].concat();
    p.push((FOV_ASPECT_CALL, nearest, vec![0x90; 5]));
    let fit = fit_cave();
    p.push((FIT_CAVE, vec![0; fit.len()], fit));
    let call = |to| [vec![0xe8], rel(to, FIT_HOOK + 5).to_vec()].concat();
    p.push((FIT_HOOK, call(DESIGN_GETTER), call(FIT_CAVE)));
    p.extend(loading_art());
    p
}

fn validate(edits: &[Patch], len: usize, matches: impl Fn(usize, &[u8]) -> bool) -> Result<()> {
    for (i, (rva, before, after)) in edits.iter().enumerate() {
        ensure!(
            !before.is_empty() && before.len() == after.len(),
            "invalid canvas edit"
        );
        ensure!(
            rva.checked_add(before.len()).is_some_and(|end| end <= len),
            "canvas site outside image"
        );
        ensure!(
            edits[..i]
                .iter()
                .all(|(at, bytes, _)| *at + bytes.len() <= *rva || *rva + before.len() <= *at),
            "overlapping canvas edits"
        );
        ensure!(
            matches(*rva, before),
            "native ultrawide conflict at {rva:#x}, check for an external plugin"
        );
    }
    Ok(())
}

/// SAFETY: verified retail image mapped at base, readable at the fixed
/// code and data sites, before any title threads start.
pub(super) unsafe fn install(base: usize, len: usize, hash: &str, res: (u32, u32)) -> Result<()> {
    ensure!(
        hash == RETAIL && len >= ASPECT_TABLE + 32,
        "unsupported ultrawide image"
    );
    // SAFETY: verified retail image, eight consecutive aspect entries.
    let table = unsafe { ((base + ASPECT_TABLE) as *const [f32; 8]).read_unaligned() };
    let edits = plan(res.0 as f32 / res.1 as f32, &table);
    validate(&edits, len, |rva, bytes| {
        // SAFETY: validate checks bounds before each read.
        unsafe { std::slice::from_raw_parts((base + rva) as *const u8, bytes.len()) == bytes }
    })?;
    for (i, (rva, before, after)) in edits.iter().enumerate() {
        // SAFETY: all locations verified in the same single-threaded startup phase.
        if let Err(err) = unsafe { larp_loader::patch(base + *rva, before, after) } {
            for (at, old, new) in edits[..i].iter().rev() {
                // SAFETY: only undo our own verified writes.
                unsafe { larp_loader::patch(base + *at, new, old)? };
            }
            return Err(err.into());
        }
    }
    println!(
        "ultrawide     native VI camera, canvas and loading art active at {}x{}",
        res.0, res.1
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_vi_wide_edges_only() {
        for res in [
            (2560, 1080),
            (3440, 1440),
            (3840, 1600),
            (5120, 1440),
            (5120, 2160),
        ] {
            assert!(wanted(res, false, true, true));
            assert!(!wanted(res, true, true, true));
            assert!(!wanted(res, false, false, true));
            assert!(!wanted(res, false, true, false));
            let aspect = res.0 as f32 / res.1 as f32;
            for initial in [1.25, aspect] {
                let mut table = [1.0; 8];
                table[5] = initial;
                let edits = plan(aspect, &table);
                assert_eq!(
                    edits.iter().any(|x| x.0 == ASPECT_TABLE + 20),
                    initial != aspect
                );
                assert!(validate(&edits, ASPECT_TABLE + 32, |_, _| true).is_ok());
                assert!(validate(&edits, ASPECT_TABLE + 32, |at, _| at != FIT_HOOK).is_err());
                assert!(validate(&edits, 1, |_, _| true).is_err());
                let snap = edits.iter().find(|x| x.0 == FOV_ASPECT_CALL).unwrap();
                assert_eq!((snap.1.as_slice(), snap.2.as_slice()), (&hex("e81091c7ff")[..], &[0x90; 5][..]));
            }
        }
        for res in [(1920, 1080), (3840, 2160), (2560, 1600), (0, 0)] {
            assert!(!wanted(res, false, true, true));
        }
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires a local converted image"]
fn native_image_compatibility() -> Result<()> {
    let data = std::fs::read(std::env::var_os("LMB_TEST_NATIVE").expect("set LMB_TEST_NATIVE"))?;
    assert_eq!(blake3::hash(&data).to_hex().as_str(), NATIVE);
    let image = larp_pe::ImageInfo::parse(&data)?;
    let read = |at: usize, n: usize| -> Vec<u8> {
        let s = image
            .sections
            .iter()
            .find(|s| {
                at >= s.rva as usize
                    // Windows zero-fills the rest of the final mapped page.
                    && at + n <= s.rva as usize + (s.virtual_size.max(s.file_size) as usize).next_multiple_of(4096)
            })
            .expect("mapped section");
        let offset = at - s.rva as usize;
        let available = n.min((s.file_size as usize).saturating_sub(offset));
        let mut bytes = vec![0; n];
        if available > 0 {
            let pos = s.file_offset as usize + offset;
            bytes[..available].copy_from_slice(&data[pos..pos + available]);
        }
        bytes
    };
    assert_eq!(read(0x3e57433, 8), hex("c5fa1105cd23e102"));
    assert_eq!(read(0x3e57405, 5), hex("e8560f44ff"));
    let table = std::array::from_fn(|i| {
        f32::from_le_bytes(read(ASPECT_TABLE + i * 4, 4).try_into().unwrap())
    });
    let edits = plan(5120.0 / 1440.0, &table);
    validate(&edits, image.size_of_image as usize, |at, bytes| {
        read(at, bytes.len()) == bytes
    })?;
    println!(
        "Checked two aiming sites and {} ultrawide sites",
        edits.len()
    );
    Ok(())
}
