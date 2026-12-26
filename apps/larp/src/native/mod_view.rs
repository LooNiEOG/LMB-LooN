//! The title's headers as mods look for them.
//!
//! The conversion appends its own sections to the title, which leaves every
//! address of the retail image as it was but makes `SizeOfImage` larger. Mods
//! (VISE, and most that patch the title) know the game by its build time and
//! that size, and stay off otherwise. Once the runtime has checked the image,
//! the mapped headers are given the retail size and exception directory back.
//! Windows took its own copies of both when it loaded the program.

use anyhow::{Context, Result, ensure};
use larp_pe::ImageInfo;

/// The first section the conversion appends.
const FIRST_ADDED: &str = ".nvbc";
const PAGE: u32 = 0x1000;

#[derive(Debug, PartialEq, Eq)]
struct Retail {
    size: u32,
    exceptions: [u32; 2],
}

/// From each section's name, RVA and virtual size, in the image's order.
fn retail<'a>(sections: impl Iterator<Item = (&'a str, u32, u32)>) -> Option<Retail> {
    let mut size = None;
    let mut exceptions = None;
    for (name, rva, len) in sections {
        if name == FIRST_ADDED {
            return Some(Retail { size: size.filter(|&end| end == rva)?, exceptions: exceptions? });
        }
        if name == ".pdata" {
            exceptions = Some([rva, len]);
        }
        size = Some(rva.checked_add(len)?.checked_next_multiple_of(PAGE)?);
    }
    None
}

/// Gives the mapped headers the retail values and returns the retail size.
///
/// # Safety
/// `base` is where the image `info` describes is mapped, for the run.
pub(super) unsafe fn show_retail_headers(base: usize, info: &ImageInfo) -> Result<u32> {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};

    let retail = retail(info.sections.iter().map(|s| (s.name.as_str(), s.rva, s.virtual_size)))
        .context("the converted image's sections are not as expected")?;
    // PE32+: NT headers at e_lfanew; SizeOfImage at +0x50, the exception
    // directory (the fourth of 8 bytes each, from +0x88) at +0xa0.
    // SAFETY: a mapped image keeps its headers.
    let nt = unsafe { ((base + 0x3c) as *const u32).read_unaligned() } as usize;
    ensure!(nt + 0xa8 <= PAGE as usize, "the headers are past the first page");
    let field = |offset: usize| (base + nt + offset) as *mut u32;
    // SAFETY: as above.
    ensure!(unsafe { field(0x50).read_unaligned() } == info.size_of_image, "the headers are not the image's");
    let mut old = 0;
    // SAFETY: the image's own header page, whose protection is put back.
    unsafe {
        ensure!(VirtualProtect(base as _, PAGE as usize, PAGE_READWRITE, &mut old) != 0, "the header page stayed read-only");
        field(0x50).write_unaligned(retail.size);
        field(0xa0).write_unaligned(retail.exceptions[0]);
        field(0xa4).write_unaligned(retail.exceptions[1]);
        VirtualProtect(base as _, PAGE as usize, old, &mut old);
    }
    Ok(retail.size)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_converted_1_0_2_1_image_shows_its_retail_size() {
        let sections = [
            (".text", 0x1000, 99_875_174),
            (".pdata", 0xabc_f000, 3_591_084),
            (".reloc", 0xaf4_1000, 1_221_456),
            (".xbld", 0xb06_c000, 220),
            (".nvbc", 0xb06_d000, 525_496),
            (".nvpd", 0xb0f_c000, 3_602_912),
        ];
        assert_eq!(
            retail(sections.into_iter()),
            Some(Retail { size: 184_995_840, exceptions: [0xabc_f000, 3_591_084] })
        );
        assert_eq!(retail(sections[..4].iter().copied()), None);
        assert_eq!(retail([(".text", 0x1000, 10), (".nvbc", 0x9000, 1)].into_iter()), None);
    }
}
