//! Automatic Ada temporal adjustment, limited to the verified DLSS-G 310.9.16.
//! Independent implementation of the midpoint approach described by
//! https://github.com/mavismmg/MFGAdaUnlock-RenoDx/blob/main/docs/architecture.md
//! No NVIDIA kernel payload is included. Derive the replacement from the
//! authenticated, already mapped local provider, before NGX initialization.

use std::sync::atomic::{AtomicBool, Ordering};

const FAT_RVA: usize = 0x6a2a20;
const FAT_SIZE: usize = 0x18190;
const FAT_FNV: u64 = 0xe2eb54ee22f59ba3;
const ADA_HEADER: usize = 0x6e00;
const ADA_PAYLOAD: usize = 0x6e68;
const ADA_COMPRESSED: usize = 0x76c2;
const ADA_PTX_SIZE: usize = 99626;
const ADA_PTX_FNV: u64 = 0xce32d9752b578d88;
// Independent offline rebuild of the exact signed provider: fail closed if
// the runtime encoder or rewrite produces anything different.
const CORRECTED_PTX_FNV: u64 = 0x935f64f4286d6759;
const REBUILT_FAT_FNV: u64 = 0x683f2acc4d722750;
const REBUILT_FAT_SIZE: usize = 0x10900;
const HALF: &str = "0f3F000000;\r\n";
const FIRST_INSTRUCTION: &str = "mov.b64 %rd9, Kernel_EstimateIntermMvecsScatter_param_0;\r\n";
static APPLIED: AtomicBool = AtomicBool::new(false);

pub(super) fn requested() -> bool {
    super::enabled() && super::arch() == super::Arch::Ada
        && !super::external_loaded() && !super::winmm_proxy_loaded()
        && !crate::host::on_wine()
}

pub(super) fn applied() -> bool {
    APPLIED.load(Ordering::Acquire)
}

fn fnv(data: &[u8]) -> u64 {
    data.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    })
}

fn read_length(input: &[u8], pos: &mut usize, mut len: usize) -> Option<usize> {
    if len == 15 {
        loop {
            let ext = usize::from(*input.get(*pos)?);
            *pos += 1;
            len = len.checked_add(ext)?;
            if ext != 255 {
                break;
            }
        }
    }
    Some(len)
}

/// Decode a bounded raw LZ4 block, including overlapping backreferences.
fn decode_lz4(input: &[u8], expected: usize) -> Option<Vec<u8>> {
    if expected > 256 * 1024 {
        return None;
    }
    let mut output = Vec::with_capacity(expected);
    let mut pos = 0;
    while pos < input.len() {
        let token = input[pos];
        pos += 1;
        let literals = read_length(input, &mut pos, usize::from(token >> 4))?;
        let end = pos.checked_add(literals)?;
        if output.len().checked_add(literals)? > expected {
            return None;
        }
        output.extend_from_slice(input.get(pos..end)?);
        pos = end;
        if pos == input.len() {
            break;
        }
        let offset = usize::from(u16::from_le_bytes(input.get(pos..pos.checked_add(2)?)?.try_into().ok()?));
        pos += 2;
        if offset == 0 || offset > output.len() {
            return None;
        }
        let len = read_length(input, &mut pos, usize::from(token & 15))?.checked_add(4)?;
        if output.len().checked_add(len)? > expected {
            return None;
        }
        for _ in 0..len {
            output.push(output[output.len() - offset]);
        }
    }
    (output.len() == expected).then_some(output)
}

fn write_length(output: &mut Vec<u8>, len: usize) {
    if len >= 15 {
        let mut remaining = len - 15;
        while remaining >= 255 {
            output.push(255);
            remaining -= 255;
        }
        output.push(remaining as u8);
    }
}

fn emit_sequence(output: &mut Vec<u8>, literals: &[u8], offset: usize, match_len: usize) {
    let code = match_len.saturating_sub(4);
    output.push(((literals.len().min(15) as u8) << 4) | code.min(15) as u8);
    write_length(output, literals.len());
    output.extend_from_slice(literals);
    if match_len != 0 {
        output.extend_from_slice(&(offset as u16).to_le_bytes());
        write_length(output, code);
    }
}

/// Small greedy raw-LZ4 encoder: preserve the final five literal bytes
/// and do not start a match within twelve bytes of the original block end.
fn encode_lz4(input: &[u8]) -> Vec<u8> {
    let mut last = vec![usize::MAX; 65536];
    let mut output = Vec::new();
    let mut anchor = 0;
    let mut pos = 0;
    while pos + 12 <= input.len() {
        let key = u32::from_le_bytes(input[pos..pos + 4].try_into().unwrap());
        let slot = (key.wrapping_mul(2654435761) >> 16) as usize;
        let previous = last[slot];
        last[slot] = pos;
        if previous != usize::MAX
            && pos - previous <= u16::MAX as usize
            && input[previous..previous + 4] == input[pos..pos + 4]
        {
            let mut len = 4;
            while pos + len < input.len() - 5
                && input[previous + len] == input[pos + len]
            {
                len += 1;
            }
            emit_sequence(&mut output, &input[anchor..pos], pos - previous, len);
            pos += len;
            anchor = pos;
        } else {
            pos += 1;
        }
    }
    emit_sequence(&mut output, &input[anchor..], 0, 0);
    output
}

/// Match the exact verified compiler output, not an arbitrary PTX program.
/// Blackwell consumes parameter +32 for prev-to-current and 1-t in reverse.
/// Ada omits that load and uses 52 half multiplies for each direction.
fn transform_ptx(original: &[u8]) -> Result<Vec<u8>, &'static str> {
    if original.len() != ADA_PTX_SIZE || fnv(original) != ADA_PTX_FNV {
        return Err("Ada PTX fingerprint mismatch");
    }
    let source = std::str::from_utf8(original).map_err(|_| "PTX is not UTF-8")?;
    if !source.contains(".target sm_89\r\n")
        || !source.contains("Kernel_EstimateIntermMvecsScatter_param_0[144]")
        || source.matches(FIRST_INSTRUCTION).count() != 1
        || !source.ends_with('\0')
    {
        return Err("unexpected PTX entry or parameter layout");
    }

    let mut rewritten = String::with_capacity(source.len() + 512);
    let mut half_muls = 0;
    let mut half_adds = 0;
    for line in source.split_inclusive('\n') {
        if line == FIRST_INSTRUCTION {
            rewritten.push_str(
                ".reg .f32 %lmb_t, %lmb_inv_t;\r\n\
                 ld.param.f32 %lmb_t, [Kernel_EstimateIntermMvecsScatter_param_0+32];\r\n\
                 mov.f32 %lmb_inv_t, 0f3F800000;\r\n\
                 sub.ftz.f32 %lmb_inv_t, %lmb_inv_t, %lmb_t;\r\n",
            );
        }
        if line.starts_with("mul.ftz.f32 ") && line.ends_with(HALF) {
            let weight = if half_muls < 52 { "%lmb_inv_t" } else { "%lmb_t" };
            rewritten.push_str(line.strip_suffix(HALF).ok_or("unexpected multiply")?);
            rewritten.push_str(weight);
            rewritten.push_str(";\r\n");
            half_muls += 1;
        } else {
            if line.starts_with("add.ftz.f32 ") && line.ends_with(HALF) {
                half_adds += 1;
            }
            rewritten.push_str(line);
        }
    }
    if half_muls != 104 || half_adds != 6
        || rewritten.lines().filter(|line| line.starts_with("mul.ftz.f32 ") && line.ends_with(", %lmb_t;")).count() != 52
        || rewritten.lines().filter(|line| line.starts_with("mul.ftz.f32 ") && line.ends_with(", %lmb_inv_t;")).count() != 52
        || !rewritten.ends_with('\0')
    {
        return Err("unexpected temporal rewrite count");
    }
    Ok(rewritten.into_bytes())
}

/// Retain the original Blackwell PTX entry, rebuild the Ada PTX entry, and
/// end the fatbin before the original Ada cubin so the driver selects PTX.
/// The original descriptor address stays intact and no payload exceeds its
/// existing mapped slot. The source patch carries no NVIDIA CUDA payload.
fn rebuild_fatbin(original: &[u8]) -> Result<Vec<u8>, &'static str> {
    if original.len() != FAT_SIZE || fnv(original) != FAT_FNV {
        return Err("motion-vector fatbin fingerprint mismatch");
    }
    let bytes = original.get(ADA_PAYLOAD..ADA_PAYLOAD + ADA_COMPRESSED)
        .ok_or("Ada PTX outside fatbin")?;
    let ptx = decode_lz4(bytes, ADA_PTX_SIZE).ok_or("Ada PTX decompression failed")?;
    let corrected = transform_ptx(&ptx)?;
    if fnv(&corrected) != CORRECTED_PTX_FNV {
        return Err("corrected PTX differs from offline validation");
    }
    let compressed = encode_lz4(&corrected);
    if decode_lz4(&compressed, corrected.len()).as_deref() != Some(corrected.as_slice()) {
        return Err("corrected PTX compression roundtrip failed");
    }
    let padded = compressed.len().checked_add(7).ok_or("size overflow")? & !7;
    let end = ADA_PAYLOAD.checked_add(padded).ok_or("size overflow")?;
    if end > FAT_SIZE || compressed.len() > u32::MAX as usize {
        return Err("corrected PTX does not fit original fatbin slot");
    }
    let mut rebuilt = original[..ADA_PAYLOAD].to_vec();
    rebuilt[8..16].copy_from_slice(&((end - 16) as u64).to_le_bytes());
    rebuilt[ADA_HEADER + 8..ADA_HEADER + 16].copy_from_slice(&(padded as u64).to_le_bytes());
    rebuilt[ADA_HEADER + 16..ADA_HEADER + 20].copy_from_slice(&(compressed.len() as u32).to_le_bytes());
    rebuilt[ADA_HEADER + 56..ADA_HEADER + 64].copy_from_slice(&(corrected.len() as u64).to_le_bytes());
    rebuilt.extend_from_slice(&compressed);
    rebuilt.resize(end, 0);
    if rebuilt.len() != REBUILT_FAT_SIZE || fnv(&rebuilt) != REBUILT_FAT_FNV {
        return Err("rebuilt fatbin differs from offline validation");
    }
    Ok(rebuilt)
}

/// Only reached from the signature-verified bundled provider preload.
pub(super) fn prepare(module: windows_sys::Win32::Foundation::HMODULE) -> Result<(), &'static str> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_IMAGE, MEMORY_BASIC_INFORMATION, PAGE_GUARD,
        PAGE_READWRITE, PAGE_WRITECOPY, VirtualQuery,
    };

    if !requested() || applied() {
        return Ok(());
    }
    let base = module as *const u8;
    let layout = super::loaded_layout(base)?;
    if layout.timestamp != super::ADA_TEST_TIMESTAMP
        || layout.size_of_image != super::ADA_TEST_IMAGE_SIZE
        || super::module_version(base, &layout) != Some(super::ADA_TEST_VERSION)
        || FAT_RVA + FAT_SIZE > layout.size_of_image as usize
    {
        return Err("provider header/version does not match 310.9.16");
    }
    let start = unsafe { base.add(FAT_RVA) };
    if !super::range_is_readable(start, FAT_SIZE) {
        return Err("motion-vector fatbin is not readable");
    }
    // Only the already-writable image data is eligible. Do not change page
    // protections, execute permissions, descriptor pointers or disk bytes.
    let mut cursor = start as usize;
    let end = cursor.checked_add(FAT_SIZE).ok_or("address overflow")?;
    while cursor < end {
        let mut mbi = MEMORY_BASIC_INFORMATION::default();
        if unsafe { VirtualQuery(cursor as *const _, &mut mbi, size_of_val(&mbi)) } == 0
            || mbi.AllocationBase as *const u8 != base
            || mbi.State != MEM_COMMIT
            || mbi.Type != MEM_IMAGE
            || (mbi.Protect & PAGE_GUARD) != 0
            || !matches!(mbi.Protect & 0xff, PAGE_READWRITE | PAGE_WRITECOPY)
        {
            return Err("fatbin is not in the provider's writable image data");
        }
        let next = (mbi.BaseAddress as usize).saturating_add(mbi.RegionSize);
        if next <= cursor {
            return Err("invalid fatbin region");
        }
        cursor = next.min(end);
    }
    // SAFETY: the full range was validated, this runs before slInit on a
    // pinned provider, and the exact original hash is checked before writes.
    let original = unsafe { std::slice::from_raw_parts(start, FAT_SIZE) };
    let rebuilt = rebuild_fatbin(original)?;
    // Commit the complete bounded replacement. Leave unused cubin bytes
    // physically untouched beyond the newly declared end of the fatbin.
    unsafe { std::ptr::copy_nonoverlapping(rebuilt.as_ptr(), start.cast_mut(), rebuilt.len()) };
    APPLIED.store(true, Ordering::Release);
    tracing::info!(old_bytes = FAT_SIZE, new_bytes = rebuilt.len(), temporal_multiplies = 104,
        "MFG Unlocker: experimental Ada 310.9.16 temporal PTX prepared");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ada_temporal_lz4_roundtrip_and_rejects_bad_input() {
        for data in [
            Vec::new(),
            b"small".to_vec(),
            vec![b'a'; 100000],
            (0..100000).map(|i| (i % 251) as u8).collect(),
        ] {
            let compressed = encode_lz4(&data);
            assert_eq!(decode_lz4(&compressed, data.len()), Some(data));
        }
        assert!(decode_lz4(&[0, 0, 0], 4).is_none());
        assert!(decode_lz4(&[0xf0, 255], 1).is_none());
        assert!(decode_lz4(&[0], 256 * 1024 + 1).is_none());
        assert!(rebuild_fatbin(&vec![0; FAT_SIZE]).is_err());
        assert!(transform_ptx(&vec![0; ADA_PTX_SIZE]).is_err());
    }

    // Optional real-provider regression. User supplies the original signed
    // DLL locally; no NVIDIA bytes are committed into this repository.
    #[test]
    #[ignore = "requires a local DLSS-G 310.9.16 fixture via LARP_TEST_DLSSG_DLL"]
    fn ada_temporal_exact_provider() {
        let path = std::env::var_os("LARP_TEST_DLSSG_DLL").expect("set LARP_TEST_DLSSG_DLL");
        let file = std::fs::read(path).expect("read local signed DLSS-G");
        const FAT_FILE_OFFSET: usize = 0x6a0c20;
        let original = file.get(FAT_FILE_OFFSET..FAT_FILE_OFFSET + FAT_SIZE)
            .expect("incomplete DLSS-G 310.9.16 fixture");
        let rebuilt = rebuild_fatbin(original).expect("verified 310.9.16 fatbin");
        assert!(rebuilt.len() <= FAT_SIZE);
        assert_eq!(&rebuilt[16..ADA_HEADER], &original[16..ADA_HEADER]);
        let size = u64::from_le_bytes(rebuilt[8..16].try_into().unwrap()) as usize;
        assert_eq!(size + 16, rebuilt.len());
        let comp = u32::from_le_bytes(rebuilt[ADA_HEADER + 16..ADA_HEADER + 20].try_into().unwrap()) as usize;
        let plain = u64::from_le_bytes(rebuilt[ADA_HEADER + 56..ADA_HEADER + 64].try_into().unwrap()) as usize;
        let ptx = decode_lz4(&rebuilt[ADA_PAYLOAD..ADA_PAYLOAD + comp], plain).unwrap();
        let ptx = std::str::from_utf8(&ptx).unwrap();
        assert!(ptx.contains("ld.param.f32 %lmb_t"));
        let weights: Vec<_> = ptx.lines()
            .filter(|line| line.starts_with("mul.ftz.f32 "))
            .filter_map(|line| line.rsplit_once(", ").map(|(_, arg)| arg))
            .filter(|arg| matches!(*arg, "%lmb_t;" | "%lmb_inv_t;"))
            .collect();
        assert_eq!(weights.len(), 104);
        assert_eq!(weights[..52], ["%lmb_inv_t;"; 52]);
        assert_eq!(weights[52..], ["%lmb_t;"; 52]);
        assert_eq!(ptx.lines().filter(|line| line.starts_with("add.ftz.f32 ") && line.ends_with(", 0f3F000000;")).count(), 6);
        assert!(!ptx.lines().any(|line| line.starts_with("mul.ftz.f32 ") && line.ends_with("0f3F000000;")));
    }
}
