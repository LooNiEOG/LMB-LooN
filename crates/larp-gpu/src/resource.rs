//! Heaps, committed and placed resources, and resource sizes.
//!
//! Heaps and resources are host memory and a resource's GPU address is its
//! CPU address, as on the console; textures also get a host copy, and
//! buffers a host copy when a draw reads them (`shadow`).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ffi::c_void;
use std::ptr::NonNull;

use larp_formats::texture;

use crate::object::{
    self, E_INVALIDARG, E_NOTIMPL, E_OUTOFMEMORY, HEAP, HRESULT, Iid, Object, RESOURCE, S_OK,
    Table, This, guid,
};

/// The interfaces every device child also answers for.
pub(crate) const PAGEABLE_IIDS: [Iid; 3] = [
    guid(
        0x63ee58fb,
        0x1268,
        0x4835,
        [0x86, 0xda, 0xf0, 0x08, 0xce, 0x62, 0xf0, 0xd6],
    ),
    guid(
        0x905db94b,
        0xa00c,
        0x4140,
        [0x9d, 0xf5, 0x2b, 0x64, 0xca, 0x9e, 0xa3, 0x57],
    ),
    guid(
        0xc4fec28f,
        0x7966,
        0x4e95,
        [0x9f, 0x94, 0xf4, 0x31, 0xcb, 0x56, 0xc3, 0xb8],
    ),
];
const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x6b3b2502,
        0x6e51,
        0x45b3,
        [0x90, 0xee, 0x98, 0x84, 0x26, 0x5e, 0x8d, 0xf3],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];
const RESOURCE_IIDS: [Iid; 4] = [
    guid(
        0x696442be,
        0xa72e,
        0x4059,
        [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

const KIB_64: u64 = 64 << 10;
const MIB_4: u64 = 4 << 20;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapProperties {
    kind: u32,
    cpu_pages: u32,
    pool: u32,
    creation_nodes: u32,
    visible_nodes: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    size: u64,
    properties: HeapProperties,
    alignment: u64,
    flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ResourceDesc {
    dimension: u32,
    alignment: u64,
    width: u64,
    height: u32,
    depth_or_array_size: u16,
    mip_levels: u16,
    format: u32,
    sample_count: u32,
    sample_quality: u32,
    layout: u32,
    flags: u32,
}

impl ResourceDesc {
    /// Diagnostics: width, height, depth or slices, levels and format.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn brief(&self) -> (u64, u32, u32, u32, u32) {
        (self.width, self.height, u32::from(self.depth_or_array_size), u32::from(self.mip_levels), self.format)
    }

    /// Diagnostics: [`ResourceDesc::brief`] of a description as words.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn brief_of(desc: &[u32; 14]) -> (u64, u32, u32, u32, u32) {
        // SAFETY: 56 bytes in the description's layout.
        unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() }.brief()
    }

    /// The bind flags (target 0x1, depth 0x2, unordered access 0x4).
    pub(crate) fn flags(&self) -> u32 {
        self.flags
    }

    pub(crate) fn samples(&self) -> u32 {
        self.sample_count
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AllocationInfo {
    size: u64,
    alignment: u64,
}

const _: () = assert!(size_of::<HeapProperties>() == 20);
const _: () = assert!(size_of::<HeapDesc>() == 48);
const _: () = assert!(size_of::<ResourceDesc>() == 56);

const BUFFER: u32 = 1;
const TEXTURE_2D: u32 = 3;
const TEXTURE_3D: u32 = 4;

/// Bytes per element and the element's width in texels (4 for block
/// compression), by DXGI format number. `None` for 1-bit and video
/// formats. The console adds 116/117 (10-bit float color), 118-120 (16-bit
/// depth with 8-bit stencil, two planes: 3 bytes per texel), 189 (signed
/// 10-bit color), 190 (two 4-bit channels) and 191 (24/8 color).
pub(crate) fn element(format: u32) -> Option<(u64, u64)> {
    Some(match format {
        1..=4 => (16, 1),
        5..=8 => (12, 1),
        9..=22 => (8, 1),
        23..=47 | 67 | 87..=93 | 116 | 117 | 189 | 191 => (4, 1),
        118..=120 => (3, 1),
        48..=59 | 68 | 69 | 85 | 86 | 115 => (2, 1),
        60..=65 | 190 => (1, 1),
        70..=72 | 79..=81 => (8, 4),
        73..=78 | 82..=84 | 94..=99 => (16, 4),
        _ => return None,
    })
}

/// A texture's layout in console memory, as the console's layout library
/// gives it (`larp-hle`'s `xg` serves the same): the description's
/// layout field is `0x100 | swizzle mode`, 1 linear, 0 the library's pick.
pub(crate) fn texture_layout(desc: &ResourceDesc) -> Option<texture::Texture> {
    use texture::{Dimension, Swizzle, TextureDesc};
    const TEXTURE_1D: u32 = 2;
    const RENDER_TARGET: u32 = 1;
    const DEPTH: u32 = 2;
    let dimension = match desc.dimension {
        TEXTURE_1D => Dimension::Tex1d,
        TEXTURE_2D => Dimension::Tex2d,
        TEXTURE_3D => Dimension::Tex3d,
        _ => return None,
    };
    let swizzle = match desc.layout {
        0 if dimension == Dimension::Tex1d => Swizzle::LINEAR,
        0 if desc.flags & DEPTH != 0 => Swizzle::SW_64KB_Z_X,
        0 if desc.flags & RENDER_TARGET != 0 => Swizzle::SW_64KB_R_X,
        0 => Swizzle::SW_4KB_S,
        1 => Swizzle::LINEAR,
        l if l & !0xff == 0x100 => Swizzle(l & 0xff),
        _ => return None,
    };
    texture::Texture::new(&TextureDesc {
        dimension,
        width: u32::try_from(desc.width).ok()?,
        height: desc.height,
        depth_or_array: u32::from(desc.depth_or_array_size),
        mips: u32::from(desc.mip_levels),
        format: desc.format,
        samples: desc.sample_count.max(1),
        swizzle,
    })
    .ok()
}

/// Bytes and alignment a resource takes: buffers their width (64 KiB
/// aligned), textures their console layout (formats it does not know:
/// every mip of every array slice and sample, packed, 64 KiB aligned),
/// rounded up to the alignment.
fn footprint(desc: &ResourceDesc) -> Option<AllocationInfo> {
    if desc.dimension != BUFFER
        && let Some(t) = texture_layout(desc)
    {
        // As the console: the layout's own alignment unless more is asked
        // (4 KiB for 4 KiB modes, where PC says 64 KiB).
        // The title keeps these sizes in its texture tables, and its streaming
        // asserts when they disagree with the streamed layout.
        let alignment = desc.alignment.max(t.alignment);
        if !alignment.is_power_of_two() {
            return None;
        }
        return Some(AllocationInfo {
            size: t.size.checked_next_multiple_of(alignment)?,
            alignment,
        });
    }
    let bytes = if desc.dimension == BUFFER {
        desc.width
    } else {
        let (element, block) = element(desc.format)?;
        let (depth, slices) = if desc.dimension == TEXTURE_3D {
            (u64::from(desc.depth_or_array_size), 1)
        } else {
            (1, u64::from(desc.depth_or_array_size))
        };
        let height = u64::from(desc.height);
        let mips = mip_count(desc);
        let mut chain = 0u64;
        for mip in 0..mips.min(64) {
            let w = (desc.width >> mip).max(1).div_ceil(block);
            let h = (height >> mip).max(1).div_ceil(block);
            let d = (depth >> mip).max(1);
            chain = chain.checked_add(w.checked_mul(h)?.checked_mul(d)?.checked_mul(element)?)?;
        }
        chain
            .checked_mul(slices)?
            .checked_mul(u64::from(desc.sample_count.max(1)))?
    };
    if bytes == 0 {
        return None;
    }
    let minimum = if desc.sample_count > 1 { MIB_4 } else { KIB_64 };
    let alignment = desc.alignment.max(minimum);
    if !alignment.is_power_of_two() {
        return None;
    }
    Some(AllocationInfo {
        size: bytes.checked_next_multiple_of(KIB_64)?,
        alignment,
    })
}

/// A format as the host has it. The console's 16-bit depth with stencil
/// (and its typeless views) has no PC format: the 24-bit ones stand in.
pub(crate) fn pc_format(format: u32) -> u32 {
    match format {
        118 => 45,
        119 => 46,
        120 => 47,
        other => other,
    }
}

/// The format of a texture the host GPU renders to or writes as unordered
/// access, for the title's `format`. The console's GPU does both with the
/// 16-bit colour formats B5G5R5A1 (86) and B4G4R4A4 (115), and
/// the title has full-screen targets in both; a host that refuses either use
/// (NVIDIA) refused the whole texture, so every pass that wrote it drew
/// nothing. There 8-bit RGBA stands in: the same channels in the same
/// order, every 4-bit level exact and every 5-bit level within 1/510.
/// The console also renders to and writes R9G9B9E5 (67): the output of
/// the title's FidelityFX path is such a texture, and no pass of its
/// other path made one (one run: the host refused the texture, so the
/// upscaler had nothing to write). There 16-bit float RGBA stands in:
/// every value of the format is a 16-bit float exactly (nine bits of
/// mantissa, from 2^-24 to 65408).
/// The title's pipelines and views of such targets name the stand-in too
/// ([`view_format`], the host view checks).
/// shortcut: copies between such a target and a texture the title fills
/// itself in the 16-bit format are skipped ([`stands_in`]); convert them
/// if a pass turns out to need one.
pub(crate) fn target_format(format: u32) -> u32 {
    const STAND_INS: [(u32, u32); 3] = [(86, 28), (115, 28), (67, 10)];
    let Some(i) = STAND_INS.iter().position(|&(f, _)| f == format) else {
        return format;
    };
    use windows::Win32::Graphics::Direct3D12::*;
    static REFUSED: std::sync::OnceLock<[bool; 3]> = std::sync::OnceLock::new();
    let refused = REFUSED.get_or_init(|| {
        STAND_INS.map(|(f, stand_in)| {
            let Some(host) = crate::host::host() else {
                return false;
            };
            let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
                Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(f as i32),
                ..Default::default()
            };
            // SAFETY: a plain query into our own structure.
            let asked = unsafe {
                host.device.CheckFeatureSupport(
                    D3D12_FEATURE_FORMAT_SUPPORT,
                    (&raw mut support).cast(),
                    size_of_val(&support) as u32,
                )
            };
            let both = D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0
                | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0;
            let refused = asked.is_err() || support.Support1.0 & both != both;
            if refused {
                tracing::debug!(
                    format = f,
                    stand_in,
                    "formats: the host does not render to this one: another stands in (28: 8-bit RGBA, 10: 16-bit float RGBA)"
                );
            }
            refused
        })
    });
    if refused[i] {
        return STAND_INS[i].1;
    }
    format
}

/// Whether the host copy of the title texture `this` is in a stand-in
/// format ([`target_format`]): its texels are not laid out as the title's.
pub(crate) fn stands_in(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let own = pc_format(resource(this).desc.format);
    target_format(own) != own
        && host_resource(this)
            // SAFETY: a live resource.
            .is_some_and(|host| unsafe { host.GetDesc() }.Format.0 as u32 == target_format(own))
}

/// Depth textures the title also asks unordered access for (the console
/// allows both; the host copy loses the unordered access): how many were
/// made, and how often such a texture was bound as the depth target,
/// cleared as depth, and asked for an unordered access view the host could
/// not give. Measured to decide what such textures need (a colour twin, or
/// to be colour textures altogether).
pub(crate) static DEPTH_UNORDERED: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Whether the title asked for both depth and unordered access for `this`.
pub(crate) fn depth_and_unordered(this: This) -> bool {
    !this.is_null() && resource(this).desc.flags & 6 == 6
}

/// The colour twin of a depth texture the title also writes as unordered
/// access. The console allows both on one texture; the host gives a depth
/// texture no unordered access, so shaders write a colour texture of the
/// same size and format family instead, and one is copied into the other
/// where the title's barriers take the depth texture into the unordered
/// access layout and out of it (`crate::barriers`, `HostList::twin_in`,
/// `twin_out`). Its textures are the layer's own: they rest in the
/// unordered access state, and each copy brackets them in its list.
/// A depth texture with a stencil plane gets a twin for each plane (
/// the title's tiled lighting writes each pixel's material class into
/// the depth plane and masks into the stencil plane, then draws each class
/// with the depth test "equal"): the stencil plane's is copied through a
/// buffer, the depth plane's is drawn into the plane by a pass of ours
/// (`HostList::twin_out`). Unordered access views of a multisampled
/// texture stay null.
pub(crate) struct Twin {
    /// The colour texture.
    pub(crate) colour: std::sync::Arc<HostTexture>,
    /// For a depth texture with a stencil plane, `colour` is the twin of
    /// that plane (8 bits a texel) and this the buffer the two are copied
    /// through: no colour format shares a family with a depth-stencil
    /// format, but the host copies between a buffer and one plane.
    pub(crate) through: Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource>,
    /// Cached copyable footprints for the stencil plane's mips and slices
    /// in [`Twin::through`], computed once at twin creation.
    pub(crate) through_rows: Box<[windows::Win32::Graphics::Direct3D12::D3D12_PLACED_SUBRESOURCE_FOOTPRINT]>,
    /// For a depth texture with a stencil plane: the lazily-created twin of its
    /// depth plane, 16 bits a texel for the console's 16-bit depth-stencil
    /// formats and a 32-bit float otherwise. Allocated only when a shader binds a
    /// depth-plane UAV ([`Twin::plane_or_make`]).
    plane: std::sync::OnceLock<Option<std::sync::Arc<HostTexture>>>,
    /// Host resource description for [`Twin::plane`] when the depth texture has a
    /// stencil plane; `None` for single-plane depth formats.
    plane_desc: Option<ResourceDesc>,
    /// Whether `colour` (`[0]`) and `plane` (`[1]`) were handed out for an unordered
    /// access view (`twin_resource_if`, `twin_plane_resource_if`) or legacy
    /// barrier (`twin_resource`) since they were made: what shaders write a
    /// twin through. Used both to skip unused `twin_in`/`twin_out` transfers
    /// (`LARP_TWIN_ASKED_GATE`) and for the memory census (`diagnostics`).
    asked: [std::sync::atomic::AtomicBool; 2],
    census_placed: bool,
}

impl Twin {
    /// Whether this twin has a stencil/depth split (a depth-plane twin is supported).
    pub(crate) fn has_plane(&self) -> bool {
        self.plane_desc.is_some()
    }

    /// Returns the depth-plane twin if it has already been allocated (never triggers creation).
    pub(crate) fn plane_if_made(&self) -> Option<&std::sync::Arc<HostTexture>> {
        self.plane.get().and_then(|p| p.as_ref())
    }

    /// Lazily allocates and returns the depth-plane twin when a shader binds a UAV on it.
    fn plane_or_make(&self) -> Option<&std::sync::Arc<HostTexture>> {
        let d = self.plane_desc?;
        self.plane
            .get_or_init(|| {
                use windows::Win32::Graphics::Direct3D12::*;
                const UNORDERED_ACCESS: u32 = 0x8;
                let host = crate::host::host()?;
                let heap = D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_DEFAULT,
                    ..Default::default()
                };
                let mut texture: Option<ID3D12Resource> = None;
                // SAFETY: `d` is a valid host texture description; out pointer ours.
                let made = unsafe {
                    host.device.CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        (&raw const d).cast(),
                        D3D12_RESOURCE_STATES(UNORDERED_ACCESS as i32),
                        None,
                        &mut texture,
                    )
                };
                if let Err(e) = made {
                    tracing::warn!(error = %e, desc = ?d, "no twin for a depth plane");
                }
                texture.map(|texture| {
                    crate::hostmem::committed(crate::hostmem::Pool::Textures, &heap, &texture);
                    crate::residency::set_resource(&host.device, &texture, crate::residency::Priority::Critical);
                    crate::host::name(&texture, || {
                        format!("depth plane twin {}x{} f{}", d.width, d.height, d.format)
                    });
                    let host = std::sync::Arc::new(HostTexture::own(texture, UNORDERED_ACCESS));
                    if self.census_placed {
                        PLACED_TEXTURE_BYTES.fetch_add(host.bytes, std::sync::atomic::Ordering::Relaxed);
                    }
                    host
                })
            })
            .as_ref()
    }

    /// Whether the colour (`[0]`) and depth-plane (`[1]`) twins have ever been
    /// bound for unordered access.
    pub(crate) fn asked(&self) -> (bool, bool) {
        (
            self.asked[0].load(std::sync::atomic::Ordering::Relaxed),
            self.asked[1].load(std::sync::atomic::Ordering::Relaxed),
        )
    }
}

impl Drop for Twin {
    fn drop(&mut self) {
        TWINS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Colour twins alive, depth textures with unordered access left without
/// one, and the copies recorded into depth textures and into twins since
/// the last frame-rate line.
pub(crate) static TWINS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Depth planes drawn from their twins by the pass since the last
/// frame-rate line; and since the start, how often a depth plane's twin
/// lacked what was written to the plane (not given to it).
pub(crate) static PLANES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The twin's texture, for legacy barrier diagnostics of `this`.
pub(crate) fn twin_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (_, twin) = hosted_fixed_ref(this, true)?;
    if let Some(t) = twin {
        t.asked[0].store(true, std::sync::atomic::Ordering::Relaxed);
    }
    // SAFETY: as in `host_resource`: the twin lives as long as the host
    // copy, which a depth texture keeps until the title releases it.
    twin.as_ref().map(|t| unsafe { &*std::ptr::from_ref(&t.colour.texture) })
}

/// Calls `f` with the colour twin's texture of `this`, and marks `asked[0]`
/// only when `f` succeeds (`Some(r)`), so depth-plane UAV probes that fall back
/// to `twin_plane_resource_if` never falsely mark the stencil twin as used.
pub(crate) fn twin_resource_if<'a, R>(
    this: This,
    f: impl FnOnce(&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource) -> Option<R>,
) -> Option<(&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource, R)> {
    if this.is_null() {
        return None;
    }
    let (_, twin) = hosted_fixed_ref(this, true)?;
    let twin = twin.as_ref()?;
    // SAFETY: as in `host_resource`: the twin lives as long as the host
    // copy, which a depth texture keeps until the title releases it.
    let tex = unsafe { &*std::ptr::from_ref(&twin.colour.texture) };
    let r = f(tex)?;
    twin.asked[0].store(true, std::sync::atomic::Ordering::Relaxed);
    Some((tex, r))
}

/// Calls `f` with the lazily-allocated depth-plane twin's texture of `this`,
/// and marks `asked[1]` only when `f` succeeds (`Some(r)`).
pub(crate) fn twin_plane_resource_if<'a, R>(
    this: This,
    f: impl FnOnce(&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource) -> Option<R>,
) -> Option<(&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource, R)> {
    if this.is_null() {
        return None;
    }
    let (_, twin) = hosted_fixed_ref(this, true)?;
    let twin = twin.as_ref()?;
    let plane = twin.plane_or_make()?;
    // SAFETY: as in `twin_resource_if`; `OnceLock` keeps `plane` alive until `Twin` drops.
    let tex = unsafe { &*std::ptr::from_ref(&plane.texture) };
    let r = f(tex)?;
    twin.asked[1].store(true, std::sync::atomic::Ordering::Relaxed);
    Some((tex, r))
}

/// The colour twin for a texture described by `desc` whose host copy is
/// `depth`, if the title asks for depth and unordered access both and the
/// host can copy between the two: the same size, mips and slices in the
/// depth format's typeless family (R16 for 16-bit depth, R32 for 32-bit),
/// or R8 for the stencil plane of a format that has one, with unordered
/// access only. A format with a stencil plane gets a twin for its depth
/// plane too, R16 for the console's 16-bit depth-stencil formats and R32
/// otherwise. Without a twin such views stay null.
fn twin_texture(
    desc: &ResourceDesc,
    depth: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    census_placed: bool,
) -> Option<std::sync::Arc<Twin>> {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::Win32::Graphics::Direct3D12::*;
    const DEPTH_AND_UNORDERED: u32 = 6;
    const UNORDERED: u32 = 4;
    const UNORDERED_ACCESS: u32 = 0x8;
    // R32 and R16 typeless: the families of the depth formats of one plane.
    const ONE_PLANE: [u32; 2] = [39, 53];
    if desc.dimension == BUFFER || desc.flags & DEPTH_AND_UNORDERED != DEPTH_AND_UNORDERED {
        return None;
    }
    // R32G8X24 and R24G8 typeless: depth with a stencil plane, whose twin
    // is R8 typeless.
    const WITH_STENCIL: [u32; 2] = [19, 44];
    const R8_TYPELESS: u32 = 60;
    let typeless = family(pc_format(desc.format));
    let stencil = WITH_STENCIL.contains(&typeless);
    if !(stencil || ONE_PLANE.contains(&typeless)) || desc.sample_count > 1 {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    }
    let host = crate::host::host()?;
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags = UNORDERED;
    d.format = if stencil { R8_TYPELESS } else { typeless };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: the description has the host layout, as in `host_texture`;
    // the out pointer is ours.
    let made = unsafe {
        host.device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            (&raw const d).cast(),
            D3D12_RESOURCE_STATES(UNORDERED_ACCESS as i32),
            None,
            &mut texture,
        )
    };
    if let Err(e) = made {
        tracing::warn!(error = %e, desc = ?d, "no colour twin for a depth texture");
    }
    let Some(texture) = texture else {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    };
    crate::hostmem::committed(crate::hostmem::Pool::Textures, &heap, &texture);
    crate::residency::set_resource(&host.device, &texture, crate::residency::Priority::Critical);
    crate::host::name(&texture, || {
        format!("depth twin {}x{} f{}", d.width, d.height, d.format)
    });
    crate::host::note_texture("depth twin", &texture);
    // The buffer a stencil plane and its twin are copied through: as big
    // as the plane's mips and slices laid out for a copy (they follow the
    // depth plane's in the texture's subresources).
    let (through, through_rows) = if stencil {
        // SAFETY: a live texture.
        let of = unsafe { depth.GetDesc() };
        let planes = u32::from(of.MipLevels) * u32::from(of.DepthOrArraySize);
        let mut rows = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); planes as usize];
        let mut bytes = 0;
        // SAFETY: a plain query; `rows` has `planes` entries and `bytes` is ours.
        unsafe {
            host.device.GetCopyableFootprints(
                &of,
                planes,
                planes,
                0,
                Some(rows.as_mut_ptr()),
                None,
                None,
                Some(&mut bytes),
            );
        }
        let Some(buffer) = host.uav_buffer(crate::hostmem::Pool::Textures, bytes) else {
            TWINS[1].fetch_add(1, Relaxed);
            return None;
        };
        (Some(buffer), rows.into_boxed_slice())
    } else {
        (None, Vec::new().into_boxed_slice())
    };
    // The twin of the depth plane of a format with a stencil plane: R16
    // typeless (53) for the console's 16-bit depth-stencil formats (118 to
    // 120), whose shaders write 16-bit steps, R32 typeless (39) otherwise.
    // Allocated lazily on first UAV bind (`Twin::plane_or_make`).
    let plane_desc = if stencil {
        d.format = if (118..=120).contains(&desc.format) {
            53
        } else {
            39
        };
        Some(d)
    } else {
        None
    };
    TWINS[0].fetch_add(1, Relaxed);
    Some(std::sync::Arc::new(Twin {
        colour: std::sync::Arc::new(HostTexture::own(texture, UNORDERED_ACCESS)),
        through,
        through_rows,
        plane: std::sync::OnceLock::new(),
        plane_desc,
        asked: Default::default(),
        census_placed,
    }))
}

/// The typeless format of a format's family (itself if it has none).
pub(crate) fn family(format: u32) -> u32 {
    const FAMILIES: [(u32, u32); 22] = [
        (1, 4),
        (5, 8),
        (9, 14),
        (15, 18),
        (19, 22),
        (23, 25),
        (27, 32),
        (33, 38),
        (39, 43),
        (44, 47),
        (48, 52),
        (53, 59),
        (60, 65),
        (70, 72),
        (73, 75),
        (76, 78),
        (79, 81),
        (82, 84),
        (90, 91),
        (92, 93),
        (94, 96),
        (97, 99),
    ];
    match format {
        87 => 90,
        88 => 92,
        f => FAMILIES
            .iter()
            .find(|&&(first, last)| (first..=last).contains(&f))
            .map_or(f, |&(first, _)| first),
    }
}

/// sRGB formats and their linear twins.
pub(crate) const SRGB: [(u32, u32); 3] = [(29, 28), (91, 87), (93, 88)];

/// The format a view of a title texture must name when its host copy is
/// typeless (see [`DEPTH_FORMATS`], [`SRGB`]): the title's own; `None` if
/// the host copy is typed.
pub(crate) fn view_format(this: This) -> Option<u32> {
    // First: a view of no resource (a typed null view) has none.
    let host = host_resource(this)?;
    let own = pc_format(resource(this).desc.format);
    // SAFETY: a live resource.
    let format = unsafe { host.GetDesc() }.Format.0 as u32;
    // Concrete depth backing already supplies a legal default DSV for a typeless guest.
    if matches!((format, own), (40, 39) | (55, 53)) {
        return None;
    }
    // A stand-in target is typed.
    (format != own && format != target_format(own)).then_some(own)
}

/// Exact default RTV (`depth == false`) or DSV (`depth == true`) description words
/// for a typeless host copy when the title passed `pDesc == NULL` (`R21 ef166ce`).
pub(crate) fn default_target_view_words(this: This, depth: bool) -> Option<[u32; 6]> {
    let own = view_format(this)?;
    let d = &resource(this).desc;
    let slices = u32::from(d.depth_or_array_size).max(1);
    let msaa = d.sample_count > 1;
    if depth {
        match d.dimension {
            2 => Some(if slices > 1 {
                [own, 2, 0, 0, 0, slices]
            } else {
                [own, 1, 0, 0, 0, 0]
            }),
            3 => Some(if msaa && slices > 1 {
                [own, 6, 0, 0, slices, 0]
            } else if msaa {
                [own, 5, 0, 0, 0, 0]
            } else if slices > 1 {
                [own, 4, 0, 0, 0, slices]
            } else {
                [own, 3, 0, 0, 0, 0]
            }),
            _ => None,
        }
    } else {
        match d.dimension {
            2 => Some(if slices > 1 {
                [own, 3, 0, 0, slices, 0]
            } else {
                [own, 2, 0, 0, 0, 0]
            }),
            3 => Some(if msaa && slices > 1 {
                [own, 7, 0, slices, 0, 0]
            } else if msaa {
                [own, 6, 0, 0, 0, 0]
            } else if slices > 1 {
                [own, 5, 0, 0, slices, 0]
            } else {
                [own, 4, 0, 0, 0, 0]
            }),
            TEXTURE_3D => Some([own, 8, 0, 0, slices, 0]),
            _ => None,
        }
    }
}

/// Depth formats with their typeless family: depth textures that shaders
/// read are made typeless on the host, which only allows views of
/// typeless depth resources.
pub(crate) const DEPTH_FORMATS: [(u32, u32); 4] = [(20, 19), (40, 39), (45, 44), (55, 53)];

/// The 2D mip dimensions at descriptor creation, while the caller owns
/// the resource. The recorded extent outlives this borrow, not the view's
/// generation.
pub(crate) fn texture_view_extent(this: This, mip: u32) -> Option<(u32, u32)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    let d = &r.desc;
    if d.dimension != TEXTURE_2D {
        return None;
    }
    let (w, h) = if crate::ui_half::wanted_now(d.width, d.height, d.format, d.flags, d.mip_levels, r.data() as usize) {
        crate::ui_half::HALF
    } else {
        (d.width, d.height)
    };
    extent_at_mip(u32::try_from(w).ok()?, h, mip_count(d), mip)
}

pub(crate) fn extent_at_mip(width: u32, height: u32, levels: u32, mip: u32) -> Option<(u32, u32)> {
    if width == 0 || height == 0 {
        return None;
    }
    let levels = if levels == 0 { u32::BITS - width.max(height).leading_zeros() } else { levels };
    if mip >= levels {
        return None;
    }
    Some((width.checked_shr(mip)?.max(1), height.checked_shr(mip)?.max(1)))
}

/// Mip levels, the full chain for 0.
fn mip_count(desc: &ResourceDesc) -> u32 {
    let depth = if desc.dimension == TEXTURE_3D {
        u64::from(desc.depth_or_array_size)
    } else {
        1
    };
    match desc.mip_levels {
        0 => {
            64 - desc
                .width
                .max(u64::from(desc.height))
                .max(depth)
                .max(1)
                .leading_zeros()
        }
        n => u32::from(n),
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlacedFootprint {
    pub(crate) offset: u64,
    format: u32,
    width: u32,
    height: u32,
    depth: u32,
    row_pitch: u32,
}

impl PlacedFootprint {
    /// The bytes it spans in a buffer: every row pitched but the last.
    pub(crate) fn bytes(&self) -> Option<u64> {
        let (element, block) = element(self.format)?;
        let lines = u64::from(self.height).div_ceil(block) * u64::from(self.depth);
        let last = u64::from(self.width).div_ceil(block) * element;
        Some(u64::from(self.row_pitch) * lines.saturating_sub(1) + last)
    }

    /// For a read back through a host buffer: this footprint at offset 0
    /// with its rows pitched as the host wants them (multiples of 256
    /// bytes), then the bytes that buffer needs, the bytes of a row, the
    /// rows, and the title's own pitch.
    pub(crate) fn host_rows(&self) -> Option<(PlacedFootprint, [u64; 4])> {
        let (element, block) = element(self.format)?;
        let lines = (u64::from(self.height).div_ceil(block) * u64::from(self.depth)).max(1);
        let row = u64::from(self.width).div_ceil(block) * element;
        let pitch = row.max(1).next_multiple_of(256);
        let host = PlacedFootprint {
            offset: 0,
            row_pitch: u32::try_from(pitch).ok()?,
            ..*self
        };
        Some((host, [pitch * lines, row, lines, u64::from(self.row_pitch)]))
    }
}
const _: () = assert!(size_of::<PlacedFootprint>() == 32);

const NO_FOOTPRINT: PlacedFootprint = PlacedFootprint {
    offset: u64::MAX,
    format: 0,
    width: 0,
    height: 0,
    depth: 0,
    row_pitch: 0,
};

/// One subresource's size in an upload buffer: footprint (offset 0), rows
/// and bytes per row. Planes of depth-stencil formats are not told apart.
fn subresource(desc: &ResourceDesc, index: u32) -> Option<(PlacedFootprint, u32, u64)> {
    const PITCH: u64 = 256;
    if desc.dimension == BUFFER {
        let footprint = PlacedFootprint {
            offset: 0,
            format: 0,
            width: u32::try_from(desc.width).ok()?,
            height: 1,
            depth: 1,
            row_pitch: u32::try_from(desc.width.next_multiple_of(PITCH)).ok()?,
        };
        return (index == 0).then_some((footprint, 1, desc.width));
    }
    let mips = mip_count(desc);
    let slices = if desc.dimension == TEXTURE_3D {
        1
    } else {
        u32::from(desc.depth_or_array_size).max(1)
    };
    let (mip, slice) = (index % mips, index / mips);
    if slice >= slices {
        return None;
    }
    let (element, block) = element(desc.format)?;
    let width = (desc.width >> mip).max(1).next_multiple_of(block);
    let height = (u64::from(desc.height) >> mip)
        .max(1)
        .next_multiple_of(block);
    let depth = if desc.dimension == TEXTURE_3D {
        (u32::from(desc.depth_or_array_size) >> mip).max(1)
    } else {
        1
    };
    let row_size = width / block * element;
    let footprint = PlacedFootprint {
        offset: 0,
        format: desc.format,
        width: u32::try_from(width).ok()?,
        height: u32::try_from(height).ok()?,
        depth,
        row_pitch: u32::try_from(row_size.next_multiple_of(PITCH)).ok()?,
    };
    Some((footprint, u32::try_from(height / block).ok()?, row_size))
}

/// Device method: where each subresource goes in an upload buffer, rows
/// 256-byte and subresources 512-byte aligned, as on PC. Unknown sizes give
/// the documented all-ones values.
pub(crate) extern "system" fn copyable_footprints(
    _: This,
    desc: *const ResourceDesc,
    first: u32,
    count: u32,
    base: u64,
    layouts: *mut PlacedFootprint,
    rows: *mut u32,
    row_sizes: *mut u64,
    total: *mut u64,
) {
    const PLACEMENT: u64 = 512;
    // SAFETY: the title passes a description (null is tolerated).
    let desc = unsafe { desc.as_ref() };
    let mut end = base;
    let mut known = desc.is_some();
    for i in 0..count {
        let one = desc.and_then(|d| subresource(d, first + i));
        let (layout, row_count, row_size) = match one {
            Some((mut footprint, row_count, row_size)) => {
                footprint.offset = end.next_multiple_of(PLACEMENT);
                let pitch = u64::from(footprint.row_pitch);
                let lines = u64::from(row_count) * u64::from(footprint.depth);
                end = footprint.offset + pitch * lines.saturating_sub(1) + row_size;
                (footprint, row_count, row_size)
            }
            None => {
                known = false;
                (NO_FOOTPRINT, u32::MAX, u64::MAX)
            }
        };
        let i = i as usize;
        // SAFETY: each output is null or holds `count` entries.
        unsafe {
            if !layouts.is_null() {
                layouts.add(i).write(layout);
            }
            if !rows.is_null() {
                rows.add(i).write(row_count);
            }
            if !row_sizes.is_null() {
                row_sizes.add(i).write(row_size);
            }
        }
    }
    if !known {
        tracing::warn!(?desc, "no footprint for this resource");
    }
    if !total.is_null() {
        // SAFETY: checked non-null.
        unsafe { total.write(if known { end - base } else { u64::MAX }) };
    }
}

/// Device method: the footprint of resources placed one after another.
/// Returns a 16-byte value, through a hidden first argument. Invalid input
/// gives the documented size `u64::MAX`.
pub(crate) extern "system" fn allocation_info(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(place(descs.iter().copied().map(Some), |_, _| ())) };
    out
}

/// The newer description (`D3D12_RESOURCE_DESC1`, its layout checked against
/// the windows crate's type below): the plain description and the sampler
/// feedback mip region.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ResourceDesc1 {
    dimension: u32,
    alignment: u64,
    width: u64,
    height: u32,
    depth_or_array_size: u16,
    mip_levels: u16,
    format: u32,
    sample_count: u32,
    sample_quality: u32,
    layout: u32,
    flags: u32,
    mip_region: [u32; 3],
}
const _: () = {
    use core::mem::{align_of, offset_of, size_of};
    use windows::Win32::Graphics::Direct3D12::{D3D12_MIP_REGION, D3D12_RESOURCE_DESC1};

    assert!(size_of::<ResourceDesc1>() == 64);
    assert!(size_of::<ResourceDesc1>() == size_of::<D3D12_RESOURCE_DESC1>());
    assert!(align_of::<ResourceDesc1>() == align_of::<D3D12_RESOURCE_DESC1>());
    assert!(offset_of!(ResourceDesc1, dimension) == offset_of!(D3D12_RESOURCE_DESC1, Dimension));
    assert!(offset_of!(ResourceDesc1, alignment) == offset_of!(D3D12_RESOURCE_DESC1, Alignment));
    assert!(offset_of!(ResourceDesc1, width) == offset_of!(D3D12_RESOURCE_DESC1, Width));
    assert!(offset_of!(ResourceDesc1, height) == offset_of!(D3D12_RESOURCE_DESC1, Height));
    assert!(
        offset_of!(ResourceDesc1, depth_or_array_size)
            == offset_of!(D3D12_RESOURCE_DESC1, DepthOrArraySize)
    );
    assert!(offset_of!(ResourceDesc1, mip_levels) == offset_of!(D3D12_RESOURCE_DESC1, MipLevels));
    assert!(offset_of!(ResourceDesc1, format) == offset_of!(D3D12_RESOURCE_DESC1, Format));
    assert!(
        offset_of!(ResourceDesc1, sample_count)
            == offset_of!(D3D12_RESOURCE_DESC1, SampleDesc.Count)
    );
    assert!(
        offset_of!(ResourceDesc1, sample_quality)
            == offset_of!(D3D12_RESOURCE_DESC1, SampleDesc.Quality)
    );
    assert!(offset_of!(ResourceDesc1, layout) == offset_of!(D3D12_RESOURCE_DESC1, Layout));
    assert!(offset_of!(ResourceDesc1, flags) == offset_of!(D3D12_RESOURCE_DESC1, Flags));
    assert!(
        offset_of!(ResourceDesc1, mip_region)
            == offset_of!(D3D12_RESOURCE_DESC1, SamplerFeedbackMipRegion)
    );
    assert!(size_of::<[u32; 3]>() == size_of::<D3D12_MIP_REGION>());
};

impl ResourceDesc1 {
    fn is_sampler_feedback(&self) -> bool {
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_SAMPLER_FEEDBACK_MIN_MIP_OPAQUE,
            DXGI_FORMAT_SAMPLER_FEEDBACK_MIP_REGION_USED_OPAQUE,
        };
        self.format == DXGI_FORMAT_SAMPLER_FEEDBACK_MIN_MIP_OPAQUE.0 as u32
            || self.format == DXGI_FORMAT_SAMPLER_FEEDBACK_MIP_REGION_USED_OPAQUE.0 as u32
    }

    /// Projects a non-sampler-feedback `D3D12_RESOURCE_DESC1` onto the 56-byte
    /// [`ResourceDesc`]. `DXGI_FORMAT_SAMPLER_FEEDBACK_*` descriptors are
    /// rejected at every [`ResourceDesc1`] entry point (`u64::MAX` from
    /// [`allocation_info2`], [`E_NOTIMPL`] from [`create_committed3`] and
    /// [`create_at_address`]) before calling `as_desc`, so
    /// `SamplerFeedbackMipRegion` is never discarded on sampler-feedback
    /// resources.
    fn as_desc(self) -> ResourceDesc {
        ResourceDesc {
            dimension: self.dimension,
            alignment: self.alignment,
            width: self.width,
            height: self.height,
            depth_or_array_size: self.depth_or_array_size,
            mip_levels: self.mip_levels,
            format: self.format,
            sample_count: self.sample_count,
            sample_quality: self.sample_quality,
            layout: self.layout,
            flags: self.flags,
        }
    }

    fn from_desc(desc: ResourceDesc) -> Self {
        Self {
            dimension: desc.dimension,
            alignment: desc.alignment,
            width: desc.width,
            height: desc.height,
            depth_or_array_size: desc.depth_or_array_size,
            mip_levels: desc.mip_levels,
            format: desc.format,
            sample_count: desc.sample_count,
            sample_quality: desc.sample_quality,
            layout: desc.layout,
            flags: desc.flags,
            mip_region: [0; 3],
        }
    }
}

/// Reads a canonical 14-word `D3D12_RESOURCE_DESC` image from a raw 64-byte
/// `D3D12_RESOURCE_DESC1` pointer before struct conversion: word 1 (alignment
/// padding after `dimension`) is left untouched via `MaybeUninit<u32>` so
/// uninitialized struct padding bytes are never read as `u32`, and word 13
/// (`SamplerFeedbackMipRegion.Width` in `DESC1`, tail padding in `DESC`) is
/// zeroed. `DXGI_FORMAT_SAMPLER_FEEDBACK_*` descriptors are rejected at every
/// [`ResourceDesc1`] entry point (`E_NOTIMPL` / `u64::MAX`) before reaching
/// `desc1_words`, so `SamplerFeedbackMipRegion` is never discarded on
/// sampler-feedback resources.
unsafe fn desc1_words(desc: *const ResourceDesc1) -> [u32; 14] {
    // SAFETY: caller ensures `desc` points to a readable 64-byte `ResourceDesc1`.
    let raw = unsafe {
        desc.cast::<[std::mem::MaybeUninit<u32>; 16]>()
            .read_unaligned()
    };
    let mut words = [0u32; 14];
    // SAFETY: word 0 (`dimension`) and words 2..13 (`alignment`..`flags`) are
    // initialized non-padding fields of `ResourceDesc1`.
    unsafe {
        words[0] = raw[0].assume_init();
        for i in 2..13 {
            words[i] = raw[i].assume_init();
        }
    }
    words
}

/// Where one resource goes in [`allocation_info2`]'s placement.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AllocationInfo1 {
    offset: u64,
    alignment: u64,
    size: u64,
}

/// Device method 0x360 (`ID3D12Device8::GetResourceAllocationInfo2`, inferred
/// from the title's calls): [`allocation_info`] for 64-byte
/// `D3D12_RESOURCE_DESC1` descriptions, also telling where each resource goes.
pub(crate) extern "system" fn allocation_info2(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc1,
    each: *mut AllocationInfo1,
) -> *mut AllocationInfo {
    let count = if descs.is_null() { 0 } else { count as usize };
    let total = place(
        (0..count).map(|i| {
            // SAFETY: the title passes `count` contiguous 64-byte descriptions.
            let desc1 = unsafe { descs.add(i).read_unaligned() };
            if desc1.is_sampler_feedback() {
                tracing::warn!(?desc1, "sampler feedback resources are not supported");
                None
            } else {
                Some(desc1.as_desc())
            }
        }),
        |i, info| {
            if !each.is_null() {
                // SAFETY: the title passes room for `count` entries.
                unsafe { each.add(i).write(info) };
            }
        },
    );
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(total) };
    out
}

/// Resources placed one after another: the whole footprint, telling `each`
/// where every resource goes. Unknown sizes give `u64::MAX`.
fn place(
    descs: impl Iterator<Item = Option<ResourceDesc>>,
    mut each: impl FnMut(usize, AllocationInfo1),
) -> AllocationInfo {
    let mut total = AllocationInfo {
        size: 0,
        alignment: KIB_64,
    };
    for (i, desc) in descs.enumerate() {
        let Some((desc, one)) = desc.and_then(|desc| {
            let Some(one) = footprint(&desc) else {
                tracing::warn!(?desc, "no size for this resource");
                return None;
            };
            Some((desc, one))
        }) else {
            each(
                i,
                AllocationInfo1 {
                    offset: u64::MAX,
                    alignment: 0,
                    size: u64::MAX,
                },
            );
            return AllocationInfo {
                size: u64::MAX,
                alignment: 0,
            };
        };
        tracing::trace!(?desc, ?one, "allocation info");
        let offset = total.size.next_multiple_of(one.alignment);
        each(
            i,
            AllocationInfo1 {
                offset,
                alignment: one.alignment,
                size: one.size,
            },
        );
        total.size = offset + one.size;
        total.alignment = total.alignment.max(one.alignment);
    }
    total
}

/// Zeroed host memory standing in for GPU memory.
pub(crate) struct Memory {
    ptr: NonNull<u8>,
    layout: Layout,
    /// Set when the memory came from the title's allocator, with these
    /// allocation attributes (it goes back there).
    attributes: Option<u64>,
}

pub type AllocRoutine = extern "system" fn(usize, u64) -> *mut c_void;
pub type FreeRoutine = extern "system" fn(*mut c_void, u64);
static ALLOCATOR: std::sync::OnceLock<(AllocRoutine, FreeRoutine)> = std::sync::OnceLock::new();

/// Committed resources get their memory from the title's general
/// allocator, as on the console, where titles hook it to place graphics
/// memory themselves (the title places its back buffers in a
/// block of its own and checks they fill it). The runtime names it before
/// the device exists.
pub fn use_allocator(alloc: AllocRoutine, free: FreeRoutine) {
    let _ = ALLOCATOR.set((alloc, free));
}

/// Allocation attributes for resource memory: allocator id, page size
/// (bits 14-15: 2 MiB pages from 2 MiB up, else 64 KiB), alignment as log2
/// (bits 24-28) and memory type (bits 29-32: write-combined for GPU-only
/// heaps, cacheable for the CPU-visible ones).
/// shortcut: the console runtime's own choice of page size and memory type
/// is not known; this is the plausible one.
fn resource_attributes(info: AllocationInfo, heap_kind: u32) -> u64 {
    const GRAPHICS_ALLOCATOR: u64 = 128 << 16;
    const DEFAULT_HEAP: u32 = 1;
    let pages: u64 = if info.size >= 2 << 20 { 2 } else { 1 };
    let memory: u64 = if heap_kind == DEFAULT_HEAP { 1 } else { 3 };
    let alignment = u64::from(info.alignment.max(1).trailing_zeros());
    GRAPHICS_ALLOCATOR | pages << 14 | alignment << 24 | memory << 29
}

impl Memory {
    /// A committed resource's memory: from the title's allocator if the
    /// runtime named one, else our own; zeroed either way.
    fn for_resource(info: AllocationInfo, heap_kind: u32) -> Result<Memory, HRESULT> {
        let Some(&(alloc, _)) = ALLOCATOR.get() else {
            return Memory::new(info);
        };
        let layout = Layout::from_size_align(info.size as usize, info.alignment as usize)
            .map_err(|_| E_INVALIDARG)?;
        let attributes = resource_attributes(info, heap_kind);
        let ptr =
            NonNull::new(alloc(layout.size(), attributes).cast::<u8>()).ok_or(E_OUTOFMEMORY)?;
        // SAFETY: the allocator handed out `size` bytes.
        unsafe { ptr.as_ptr().write_bytes(0, layout.size()) };
        Ok(Memory {
            ptr,
            layout,
            attributes: Some(attributes),
        })
    }

    /// `size` zeroed bytes aligned to `alignment` (a power of two).
    pub(crate) fn zeroed(size: u64, alignment: u64) -> Result<Memory, HRESULT> {
        Memory::new(AllocationInfo { size, alignment })
    }

    pub(crate) fn address(&self) -> u64 {
        self.ptr.as_ptr() as u64
    }

    fn new(info: AllocationInfo) -> Result<Memory, HRESULT> {
        let layout = usize::try_from(info.size)
            .ok()
            .zip(usize::try_from(info.alignment).ok())
            .filter(|&(size, _)| size > 0)
            .and_then(|(size, align)| Layout::from_size_align(size, align).ok())
            .ok_or(E_INVALIDARG)?;
        // SAFETY: the size is non-zero.
        let ptr = NonNull::new(unsafe { alloc_zeroed(layout) }).ok_or(E_OUTOFMEMORY)?;
        // SAFETY: this is our committed, unguarded heap memory. Placed
        // resources retain the heap, and Drop retires it before deallocating.
        unsafe { crate::regions::note_live_read_source(ptr.as_ptr() as usize, layout.size()) };
        // The big ones are named in the log: the memory line counts our own
        // allocations by size, and these are the title's memory given out
        // of ours (a heap it made through the device, a descriptor heap).
        if info.size >= 32 << 20 {
            tracing::debug!(mb = info.size >> 20, at = ?ptr, "memory for the title from our allocator (a heap or a descriptor heap)");
        }
        Ok(Memory {
            ptr,
            layout,
            attributes: None,
        })
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        match (self.attributes, ALLOCATOR.get()) {
            (Some(attributes), Some(&(_, free))) => free(self.ptr.as_ptr().cast(), attributes),
            _ => {
                crate::regions::forget_live_read_source(self.ptr.as_ptr() as usize);
                // SAFETY: allocated in `new` with this layout.
                unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
            }
        }
    }
}

#[cfg(all(test, windows))]
mod memory_read_source_tests {
    use super::Memory;
    use crate::{regions, safecopy};

    #[test]
    fn safecopy_resource_memory_registers_its_exact_bytes() {
        let memory = Memory::zeroed(65536, 65536).expect("resource heap memory");
        let base = memory.address() as usize;
        assert!(regions::in_live_read_source(base, 65536));
        assert!(!regions::in_live_read_source(base, 65537));
        let before = safecopy::kernel_probes_here();
        assert!(safecopy::kernel_may_read(base + 4096, 65536 - 4096));
        assert_eq!(safecopy::kernel_probes_here(), before);
    }

    #[test]
    fn safecopy_resource_memory_retires_even_a_warm_answer() {
        let memory = Memory::zeroed(65536, 65536).expect("resource heap memory");
        let base = memory.address() as usize;
        assert!(regions::in_live_read_source(base, 65536));
        drop(memory);
        assert!(!regions::in_live_read_source(base, 65536));
    }
}

#[repr(C)]
struct Heap {
    object: Object,
    desc: HeapDesc,
    memory: Memory,
}

pub(crate) extern "system" fn create_heap(
    _: This,
    desc: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(
        size = desc.size,
        kind = desc.properties.kind,
        flags = format_args!("{:#x}", desc.flags),
        "heaps: the title makes one"
    );
    if desc.alignment != 0 && !desc.alignment.is_power_of_two() {
        return E_INVALIDARG;
    }
    let info = AllocationInfo {
        size: desc.size,
        alignment: desc.alignment.max(KIB_64),
    };
    let memory = match Memory::new(info) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    let heap = Box::new(Heap {
        object: Object::new(&HEAP_FUNCTIONS),
        desc,
        memory,
    });
    object::hand_out(HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn heap_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(HEAP, iid, object::is(iid, &HEAP_IIDS).then_some(this), out)
}
extern "system" fn heap_release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn heap_desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: `this` is a heap; the title passes room for a description.
        unsafe { out.write((*this.cast::<Heap>()).desc) };
    }
}

/// A resource's memory: its own, or a range of a heap it holds a reference
/// to.
enum Backing {
    Committed(Memory),
    Placed {
        heap: This,
        offset: u64,
    },
    /// Memory the title mapped itself, at this address.
    Address(*mut u8),
    /// No memory: an object at a loaded handle (`crate::mips`), whose
    /// texture is the handle's ([`create_at_address`]). The handle stands
    /// where an address would be.
    Handle(u64),
}

impl Drop for Backing {
    fn drop(&mut self) {
        if let Backing::Placed { heap, .. } = *self {
            heap_release(heap);
        }
    }
}

#[repr(C)]
struct Resource {
    object: Object,
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    /// Textures also live on the host GPU (decision 0007); buffers do not
    /// yet. With, for a depth texture the title also writes as unordered
    /// access, the colour texture shaders write instead ([`Twin`]).
    host: Hosted,
}

/// A title texture's host copy and the state it is in. The title's barriers
/// name console states (looser than the host's), so we transition from this
/// one. Lists that use the texture hold it until they are reset: the title
/// may release a resource whose commands it recorded but not yet submitted
/// (console memory outlives the object; a host texture must outlive the
/// lists that name it).
pub(crate) struct HostTexture {
    pub(crate) texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    /// For a title texture's host copy: the layout the title's barriers in
    /// the lists submitted so far left each subresource in, as the host
    /// has it (`crate::barriers`; applied as each list is submitted,
    /// `HostList::layouts_submitted`, under the submission lock). What the
    /// layer records of its own on the texture at a submission brackets
    /// from it (`crate::barriers::bracket`).
    layouts: std::sync::Mutex<Submitted>,
    /// Latest host layout recorded for subresource 0 on any open command list
    /// (`HostList::stated_all`), used by `HostList::guide_layout_of_now` when an earlier
    /// G-buffer command list has recorded a non-undefined layout but not yet submitted.
    recorded_layout0: std::sync::atomic::AtomicU32,
    pub(crate) id: u64,
    depth_render: std::sync::atomic::AtomicU64,
    /// Its mips, array slices (one for a volume) and planes.
    shape: [u32; 3],
    /// Cached `(MipLevels.max(1), DepthOrArraySize.max(1))` from the host
    /// texture's description, avoiding `GetDesc()` on every RTV bind.
    view_bounds: (u32, u32),
    /// The bytes the host gives it.
    bytes: u64,
    /// The host texture's resource flags, as made (a description never
    /// changes): what the list's moves and [`HostTexture::title_written`]
    /// read in place of asking the texture (`GetDesc`) at every use.
    flags: u32,
    /// Whether its contents come from title memory ([`fills`]), for the
    /// memory line ([`census`]).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    filled: bool,
    /// Its contents went up at one of the title's events (`crate::texevents`,
    /// the video write-back) since it was made.
    fed: std::sync::atomic::AtomicBool,
    /// Diagnostics: a list recorded it in a write state since its last
    /// upload at a lock of a texture the host writes (`crate::texevents`
    /// `lock_written`; set in `HostList::uses`).
    #[cfg(feature = "diagnostics")]
    list_wrote: std::sync::atomic::AtomicBool,
    /// The formats outside its family it was made castable to
    /// (`crate::formatviews`): views in them are made of it
    /// (`crate::descriptor::host` `fits`). Empty for most.
    casts: Box<[u32]>,
    /// A view in one of [`HostTexture::casts`] was made of it
    /// ([`cast_at`]): counted while it lives.
    cast_viewed: std::sync::atomic::AtomicBool,
    /// For a texture of the layer's own, which no barrier of the title's
    /// is passed to: the legacy state it is in whenever no command of a
    /// list is using it otherwise. A list that needs another state for a
    /// use moves it there and back before it closes
    /// (`HostList::own_use`), so every list finds it there with no word
    /// from another. A depth texture's twins (unordered access), and the
    /// texture of a loaded handle (`crate::mips`) whose object this is
    /// ([`HostTexture::at_handle`]: the state its uploads' drains leave it
    /// in, which holds the views' reads and the copies out of it). None
    /// for a title texture's host copy.
    rest: Option<u32>,
    /// It lies in the alias pool's heap (`crate::poolheap::pooled`).
    pooled: bool,
    /// Title texture backed by an address in the render-target alias pool
    /// (`crate::regions::pool_range_of`), whether placed in a shared pool heap
    /// or committed with memory of its own (e.g., 16-32 GB GPUs with
    /// `LARP_ALIAS_SHARE=0`).
    in_alias_pool: bool,
    title_render_target: bool,
    tenancy: Option<crate::poolheap::Tenancy>,
    /// Cached DXGI format & sample count from `GetDesc()` at creation so
    /// `barriers.rs` classifies `LAYOUT_UNDEFINED` discards without a hot-path
    /// COM `GetDesc()` call.
    format: u32,
    samples: u32,
    /// Immutable host resource description captured once in [`HostTexture::new`]
    /// so discard-zeroing never re-queries `ID3D12Resource::GetDesc` per frame.
    desc: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
    /// Pre-resolved concrete RTV format for zero-clears (`None` when ineligible).
    clear_format: Option<u32>,
    /// The color in the title's creation clear value, when supplied.
    clear_color: Option<[f32; 4]>,
    /// Lazy per-resource `GetCopyableFootprints` table for `DISCARD_ZERO` copies.
    zero_copy: std::sync::OnceLock<Option<ZeroCopyPlan>>,
    /// Lazy persistent non-shader-visible CPU RTV handles for `DISCARD_ZERO` clears.
    zero_rtvs: std::sync::OnceLock<Option<CachedRtvViews>>,
    /// Frame throttle tag when `DISCARD_RTV_ARENA` cannot grow transiently.
    zero_rtvs_failed: std::sync::atomic::AtomicU64,
}

#[derive(Clone, Copy)]
pub(crate) struct ZeroCopySubresource {
    pub(crate) footprint: windows::Win32::Graphics::Direct3D12::D3D12_SUBRESOURCE_FOOTPRINT,
    pub(crate) num_rows: u32,
    pub(crate) row_bytes: u64,
}

pub(crate) struct ZeroCopyPlan {
    pub(crate) mips: u32,
    pub(crate) array_size: u32,
    pub(crate) planes: u32,
    pub(crate) subs: Box<[ZeroCopySubresource]>,
}

pub(crate) struct CachedRtvViews {
    mips: u32,
    slices: u32,
    handles: Box<[usize]>,
}

impl CachedRtvViews {
    pub(crate) fn handle(
        &self,
        mip: u32,
        slice: u32,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_CPU_DESCRIPTOR_HANDLE> {
        if mip >= self.mips || slice >= self.slices {
            return None;
        }
        let idx = mip.checked_add(slice.checked_mul(self.mips)?)? as usize;
        self.handles
            .get(idx)
            .map(|&ptr| windows::Win32::Graphics::Direct3D12::D3D12_CPU_DESCRIPTOR_HANDLE { ptr })
    }
}

impl Drop for CachedRtvViews {
    fn drop(&mut self) {
        if !self.handles.is_empty() {
            DISCARD_RTV_ARENA
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .release(&self.handles);
        }
    }
}

#[derive(Default)]
struct DiscardRtvArena {
    device_raw: usize,
    step: usize,
    _heaps: Vec<windows::Win32::Graphics::Direct3D12::ID3D12DescriptorHeap>,
    free: Vec<usize>,
}

impl DiscardRtvArena {
    fn alloc(
        &mut self,
        device: &windows::Win32::Graphics::Direct3D12::ID3D12Device,
        count: usize,
    ) -> Option<Box<[usize]>> {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, ID3D12DescriptorHeap,
        };
        use windows::core::Interface;
        if count == 0 {
            return Some(Box::default());
        }
        let raw = device.as_raw() as usize;
        if self.device_raw == 0 {
            // SAFETY: plain query on a live device.
            let step = unsafe { device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) } as usize;
            if step == 0 {
                return None;
            }
            self.device_raw = raw;
            self.step = step;
        } else if self.device_raw != raw || self.step == 0 {
            return None;
        }
        while self.free.len() < count {
            let slab = (count - self.free.len()).max(256);
            let Ok(num) = u32::try_from(slab) else {
                return None;
            };
            // SAFETY: non-shader-visible CPU RTV heap creation on our live device.
            let heap = unsafe {
                device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: num,
                    ..Default::default()
                })
            }
            .ok()?;
            // SAFETY: plain query on the newly created heap.
            let base = unsafe { heap.GetCPUDescriptorHandleForHeapStart() }.ptr;
            self.free.reserve(slab);
            for slot in (0..slab).rev() {
                self.free.push(base + slot * self.step);
            }
            self._heaps.push(heap);
        }
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            out.push(self.free.pop()?);
        }
        Some(out.into_boxed_slice())
    }

    fn release(&mut self, slots: &[usize]) {
        self.free.extend_from_slice(slots);
    }
}

static DISCARD_RTV_ARENA: std::sync::Mutex<DiscardRtvArena> = std::sync::Mutex::new(DiscardRtvArena {
    device_raw: 0,
    step: 0,
    _heaps: Vec::new(),
    free: Vec::new(),
});

/// The layouts of a host texture's subresources ([`HostTexture::layouts`]):
/// one for all, or one each (by subresource index: mip, then slice, then
/// plane) once the title named some apart.
struct Layouts {
    all: u32,
    each: Vec<u32>,
}

const SYNC_UNSTATED: u32 = u32::MAX;

struct Submitted {
    layouts: Layouts,
    syncs: Layouts,
}

fn apply_stated(layouts: &mut Layouts, shape: [u32; 3], sub: [u32; 6], layout: u32) {
    if layout == crate::barriers::LAYOUT_KEEP {
        return;
    }
    let [mips, slices, planes] = shape;
    if sub[1] == 0 && sub[0] == u32::MAX {
        layouts.all = layout;
        layouts.each.clear();
        return;
    }
    if layouts.each.is_empty() {
        if layouts.all == layout {
            return;
        }
        layouts.each = vec![layouts.all; (mips * slices * planes) as usize];
    }
    if sub[1] == 0 {
        if let Some(l) = layouts.each.get_mut(sub[0] as usize) {
            *l = layout;
        }
    } else {
        for plane in sub[4]..sub[4].saturating_add(sub[5]).min(planes) {
            for slice in sub[2]..sub[2].saturating_add(sub[3]).min(slices) {
                for mip in sub[0]..sub[0].saturating_add(sub[1]).min(mips) {
                    layouts.each[(mip + slice * mips + plane * mips * slices) as usize] = layout;
                }
            }
        }
    }
    if layouts.each.iter().all(|&l| l == layout) {
        layouts.all = layout;
        layouts.each.clear();
    }
}

/// What a title texture has on the host: its host copy and, for a depth
/// texture shaders also write, the colour twin.
pub(crate) type Made = (std::sync::Arc<HostTexture>, Option<std::sync::Arc<Twin>>);

/// A title texture's host side. The host copy is made when something first
/// uses the texture, not when the title creates it: the title
/// had created 3,871 textures (9.2 GB on the host) before its world's first
/// frame, of which a frame's lists name some hundreds, on a card
/// with 12 GB. A title texture is memory the title has either way; its host
/// copy is the card's.
struct Hosted {
    /// Non-trimmable textures (`!fills(&desc)`: render targets, depth-stencil,
    /// UAVs): write-once, 100% lock-free on the hot path.
    made_fixed: std::sync::OnceLock<Made>,
    /// Re-creatable read-only title textures (`fills(&desc)`): shared-read
    /// lock supporting lossless proactive trim + on-demand remake without
    /// blocking render or recording threads.
    made_trimmable: std::sync::RwLock<Option<Made>>,
    /// Serializes creation into `made_fixed` / `made_trimmable`.
    making: std::sync::Mutex<()>,
    /// Packed `(frame << 32) | tenths` timestamp of last use (`crate::host::moment`).
    used: std::sync::atomic::AtomicU64,
    /// Packed timestamp when the host copy was last proactively trimmed (`0` if not).
    trimmed: std::sync::atomic::AtomicU64,
    /// True once a proactively trimmed texture had to be re-created (`made_again`).
    back: std::sync::atomic::AtomicBool,
    /// The layout (a `D3D12_BARRIER_LAYOUT`; for a creation with a legacy
    /// state, the layout of that state) and clear value the title created
    /// the texture with.
    layout: u32,
    clear: Option<[u32; 5]>,
    /// The host refused to make it: not tried again.
    refused: std::sync::atomic::AtomicBool,
    /// A texture of [`PLACED_TEXTURES`].
    placed: std::sync::atomic::AtomicBool,
    /// This resource was created for the append-only placed-texture table.
    census_placed: bool,
    /// Its contents come from the title's events (`crate::texevents`). Its
    /// host copy is filled whole from title memory when it is made (the
    /// last event left the memory as it is) and again at each event (an
    /// Unmap after a write lock, the video write-back).
    /// Set at the creation of a texture object the title fills, and for a
    /// texture [`texture_at`] makes for views placed at such an object's
    /// memory.
    evented: std::sync::atomic::AtomicBool,
    /// The host wrote it by a copy or resolve (`crate::texture::host_written`):
    /// its contents are on the host, not in title memory.
    host_written: std::sync::atomic::AtomicBool,
    /// The title wrote it by a lock although its contents are the host's
    /// (its flags, or `host_written`): from that Unmap on its lock writes
    /// are its content events (`crate::texevents` `lock_written`), and a host
    /// copy made after one is filled from its memory. It stays the host's
    /// otherwise.
    locked: std::sync::atomic::AtomicBool,
    /// The formats the title's own castable list names (device 0x3f8,
    /// [`create_committed3`]): its host copy is made castable to them too
    /// (`crate::formatviews`).
    casts: Box<[u32]>,
}

impl Hosted {
    fn get_made(&self, trimmable: bool) -> Option<Made> {
        if trimmable {
            self.made_trimmable.read().unwrap_or_else(|e| e.into_inner()).clone()
        } else {
            self.made_fixed.get().cloned()
        }
    }

    fn has_made(&self, trimmable: bool) -> bool {
        if trimmable {
            self.made_trimmable.read().unwrap_or_else(|e| e.into_inner()).is_some()
        } else {
            self.made_fixed.get().is_some()
        }
    }

    fn set_made(&self, trimmable: bool, value: Made) -> bool {
        if trimmable {
            let mut guard = self.made_trimmable.write().unwrap_or_else(|e| e.into_inner());
            let was_empty = guard.is_none();
            *guard = Some(value);
            was_empty
        } else {
            self.made_fixed.set(value).is_ok()
        }
    }

    fn take_made(&mut self) -> Option<Made> {
        self.made_fixed
            .take()
            .or_else(|| self.made_trimmable.get_mut().unwrap_or_else(|e| e.into_inner()).take())
    }
}

/// How a title texture came to be, for the texture events' counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Creation {
    /// The title's object at an address of its own (device 0x428): its
    /// initial data is tiled there before the call.
    Address,
    /// A committed resource (0x3f8): memory of ours, zeros until the title
    /// writes it through a Map.
    Committed,
    /// Placed in a heap (memory of ours).
    Heap,
    /// Made by [`texture_at`] for views placed at an object's memory.
    PlacedView,
}

impl Creation {
    pub(crate) fn index(self) -> usize {
        self as usize
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn name(self) -> &'static str {
        match self {
            Creation::Address => "the title's object at an address",
            Creation::Committed => "committed",
            Creation::Heap => "placed in a heap",
            Creation::PlacedView => "made for placed views at an object's memory",
        }
    }
}

/// How `this` (a texture) came to be.
pub(crate) fn creation(this: This) -> Creation {
    let r = resource(this);
    match r.backing {
        Backing::Committed(_) => Creation::Committed,
        Backing::Placed { .. } => Creation::Heap,
        Backing::Address(_) if r.host.placed.load(std::sync::atomic::Ordering::Relaxed) => Creation::PlacedView,
        // (An object at a loaded handle is the title's object at its
        // texture's place; it has no memory and no events.)
        Backing::Address(_) | Backing::Handle(_) => Creation::Address,
    }
}

/// Whether `this` takes its contents from the title's texture events
/// ([`Hosted::evented`]).
pub(crate) fn evented(this: This) -> bool {
    !this.is_null() && resource(this).host.evented.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether `this` is one of the title's own texture objects at an address
/// ([`ADDRESSED`]): the textures [`textures_at`] its memory gives are those
/// its events reach.
pub(crate) fn addressed(this: This) -> bool {
    !this.is_null() && matches!(resource(this).backing, Backing::Address(_)) && creation(this) == Creation::Address
}

/// A texture object the title fills was created (`kind`): its contents come
/// from the title's texture events from now on ([`Hosted::evented`]).
/// The textures [`texture_at`] made for placed views at the memory of the
/// title's own object take theirs from the same events: the creation is the
/// first, so those with a host copy are filled now.
fn evented_from_creation(this: This, kind: Creation) {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() {
        return;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return;
    }
    crate::texevents::object_created(this, kind);
    if !fills(&r.desc) {
        return;
    }
    r.host.evented.store(true, Relaxed);
    if kind != Creation::Address {
        return;
    }
    let address = r.data() as u64;
    let size = footprint(&r.desc).map_or(0, |f| f.size);
    let placed = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner()).pins_at(address);
    for pin in &placed {
        let p = pin.this();
        if !within(p, size) {
            continue;
        }
        resource(p).host.evented.store(true, Relaxed);
        if let Some(host) = host_copy_made(p) {
            crate::texevents::object_made(p, &host);
        }
    }
}

/// Whether placed texture `placed` lies within `size` bytes of its start.
fn within(placed: This, size: u64) -> bool {
    footprint(&resource(placed).desc).is_some_and(|f| f.size <= size)
}

/// For the memory line: host copies of title textures made since the
/// start.
pub(crate) static COPIES_MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Every title texture alive (not buffers), by address: for the statements
/// that find a texture by address after the fact ([`host_copy_stated`]) and
/// the memory line. A texture leaves the table before it is freed.
static TEXTURES: std::sync::Mutex<std::collections::BTreeSet<usize>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

fn textures() -> std::sync::MutexGuard<'static, std::collections::BTreeSet<usize>> {
    TEXTURES.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) type TextureTable = std::sync::MutexGuard<'static, std::collections::BTreeSet<usize>>;

#[inline(never)]
pub(crate) fn lock_texture_table() -> TextureTable {
    textures()
}

pub(crate) fn pooled_copies(ids: &[usize]) -> u64 {
    let live = lock_texture_table();
    let pooled = |&&id: &&usize| {
        if id == 0 || !live.contains(&id) {
            return false;
        }
        let backing = alias_of(id as This).map_or(id, |alias| alias as usize);
        live.contains(&backing) && host_copy_made(backing as This).is_some_and(|copy| copy.pooled())
    };
    ids.iter().filter(pooled).count() as u64
}

pub(crate) enum LiveTextureLock {
    Live(TextureTable),
    Busy,
    Missing,
}

#[inline(never)]
pub(crate) fn try_lock_live_texture(resource: usize) -> LiveTextureLock {
    let live = match TEXTURES.try_lock() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::WouldBlock) => return LiveTextureLock::Busy,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
    };
    if live.contains(&resource) {
        LiveTextureLock::Live(live)
    } else {
        LiveTextureLock::Missing
    }
}

/// The title textures the host renders to or writes (targets, depth,
/// unordered access), by the address of their memory: what a view the
/// title places in that memory in another format shows ([`alias_of`]). A
/// texture leaves the table before it is freed.
#[inline(never)]
pub(crate) fn lock_live_texture(resource: usize) -> Option<TextureTable> {
    let live = textures();
    live.contains(&resource).then_some(live)
}

static TARGETS_AT: std::sync::Mutex<std::collections::BTreeMap<u64, usize>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// For `this`, a texture made for a view the title placed in memory
/// ([`texture_at`]): the title texture the host writes that lies in the
/// same memory, if there is one of the same size, levels and layers with
/// texels of the same width. The console reads such a texture through the
/// view as it is
/// (the title packs light as R9G9B9E5 into R32_UINT textures
/// with compute shaders, which cannot write R9G9B9E5, and samples them
/// through R9G9B9E5 views placed at the textures' addresses: the sky, the
/// sky and light probes, the bounced light the lighting pass adds). On the
/// host the two are two textures and what the shaders wrote exists in one
/// of them only: the other's contents are the title memory's, which
/// nothing writes, so everything read through such a view was black.
/// Textures of several levels or layers count too (the screen probes'
/// light atlas has four levels, the camera's sky light cache six layers,
/// the cloud and sky tables are volumes): only textures of one level and
/// one layer were found at first, and the programs behind the others read
/// the title's unwritten memory - the sky light cache's second stage wrote
/// all zeros from a first stage that held light.
/// With `crate::formatviews` such a view of a pair its table casts is a
/// view of the written texture itself ([`cast_at`]), and has no texture of
/// its own.
pub(crate) fn alias_of(this: This) -> Option<This> {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if !r.host.placed.load(Relaxed) || !fills(&r.desc) || !one_texture(&r.desc) {
        return None;
    }
    // Under the table's lock: a texture leaves it before it is freed.
    let targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
    let other = *targets.get(&(r.data() as u64))? as This;
    same_shape(&resource(other).desc, &r.desc).then_some(other)
}

pub(crate) fn same_backing(a: This, b: This) -> bool {
    if a.is_null() || b.is_null() {
        return false;
    }
    let live = textures();
    if !live.contains(&(a as usize)) || !live.contains(&(b as usize)) {
        return false;
    }
    let (a, b) = (resource(a), resource(b));
    let memory = |r: &Resource| (!matches!(r.backing, Backing::Handle(_))).then(|| r.data());
    let shape = |d: &ResourceDesc| (d.dimension, d.width, d.height, d.mip_levels, d.depth_or_array_size);
    memory(a).is_some_and(|at| memory(b) == Some(at)) && shape(&a.desc) == shape(&b.desc)
}

/// Whether `d` describes a texture of a counted level chain and layers
/// and one sample (a level count of 0 asks for a full chain: not counted
/// here).
fn one_texture(d: &ResourceDesc) -> bool {
    d.dimension != BUFFER && d.mip_levels >= 1 && d.depth_or_array_size >= 1 && d.sample_count <= 1
}

/// Whether a texture the host writes, described by `written`, and a view's
/// texture placed in its memory, described by `read`, have the same
/// dimension, size, levels and layers and uncompressed texels of one width
/// ([`alias_of`], [`cast_at`]).
fn same_shape(written: &ResourceDesc, read: &ResourceDesc) -> bool {
    const DEPTH: u32 = 0x2;
    one_texture(written)
        && written.dimension == read.dimension
        && written.width == read.width
        && written.height == read.height
        && written.mip_levels == read.mip_levels
        && written.depth_or_array_size == read.depth_or_array_size
        && written.flags & DEPTH == 0
        && target_format(written.format) == written.format
        && element(written.format).is_some_and(|e| e.1 == 1 && Some(e) == element(read.format))
}

/// Why a shader view placed in the memory of a texture the host writes, in
/// a format the pair table casts that texture's format to
/// (`crate::formatviews`), is left to the copy ([`cast_at`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Left {
    /// A shape [`alias_of`] would not take either.
    Shape,
    /// The texture's host copy is not castable to the format (made before
    /// the rule, without the host's answer, or refused).
    NotCastable,
}

/// For a shader view placed at `address` with the resource description
/// `desc` (words), in `format` (the view's): the title texture the host
/// writes there, if the pair table casts its format to `format`
/// (`crate::formatviews`). `Ok`: that texture and its host copy (made now
/// if it is not: whether it is castable is known only once it is made),
/// castable to `format`, of the shape [`alias_of`] takes: the view is a
/// view of it. `Err`: why the view is left to the copy. `None`: no such
/// pair at that address.
pub(crate) fn cast_at(
    address: u64,
    desc: &[u32; 14],
    format: u32,
    live: Option<&TextureTable>,
) -> Option<Result<(This, std::sync::Arc<HostTexture>), Left>> {
    // SAFETY: 56 bytes in the description's layout.
    let read = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    let written = {
        // Under the table's lock: a texture leaves it before it is freed.
        let targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
        let written = *targets.get(&address)?;
        if live.is_some_and(|live| !live.contains(&written)) {
            return None;
        }
        let written = written as This;
        let w = &resource(written).desc;
        if !crate::formatviews::pair(w.format, format) {
            return None;
        }
        if !fills(&read) || !one_texture(&read) || !same_shape(w, &read) {
            return Some(Err(Left::Shape));
        }
        written
    };
    // shortcut: as for `alias_of`'s answer, the texture is used after the
    // table's lock is let go: the title releases a texture only after the
    // lists that name it ran, and rewrites the views placed at it.
    match hosted(written, true) {
        Some((copy, _)) if copy.casts().contains(&format) => Some(Ok((written, copy))),
        _ => Some(Err(Left::NotCastable)),
    }
}

/// Whether `texture` is the host copy of the title texture the host writes
/// at `address`. Makes none, and waits for none being made, which is then
/// taken for `texture`.
pub(crate) fn written_is(address: u64, texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource) -> bool {
    // Under the table's lock to the end: a texture leaves it before it is
    // freed.
    let targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
    let Some(&at) = targets.get(&address) else { return false };
    let r = resource(at as This);
    let trimmable = fills(&r.desc);
    if let Some((copy, _)) = r.host.get_made(trimmable) {
        return copy.texture == *texture;
    }
    // (Not waited for: `making` is held over a copy's making, which may take
    // the table's.)
    let _making = match r.host.making.try_lock() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return true,
    };
    r.host.get_made(trimmable).is_some_and(|(copy, _)| copy.texture == *texture)
}

pub(crate) fn written_address(texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource) -> Option<u64> {
    let targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
    targets.iter().find_map(|(&address, &at)| {
        let r = resource(at as This);
        r.host.get_made(fills(&r.desc)).is_some_and(|(copy, _)| copy.texture == *texture).then_some(address)
    })
}

/// Whether `this` is a texture [`texture_at`] made for views placed in
/// memory (not a title object).
pub(crate) fn made_for_views(this: This) -> bool {
    !this.is_null() && resource(this).host.placed.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether a texture described by `desc` takes its contents from title
/// memory: one the host neither renders to nor writes (no target, depth or
/// unordered access flag). Its host copy can be made again from that
/// memory; any other texture's contents exist on the host alone.
fn fills(desc: &ResourceDesc) -> bool {
    const TARGET_DEPTH_UNORDERED: u32 = 0x7;
    desc.dimension != BUFFER && desc.flags & TARGET_DEPTH_UNORDERED == 0
}

/// Whether the title fills texture `this` itself ([`fills`]).
pub(crate) fn title_fills(this: This) -> bool {
    !this.is_null() && fills(&resource(this).desc)
}

/// The title wrote texture `this`, one the host writes or wrote, by a lock:
/// its lock writes are its content events from now on ([`Hosted::locked`]).
/// Whether this is the first.
pub(crate) fn follow_locks(this: This) -> bool {
    !this.is_null() && !resource(this).host.locked.swap(true, std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn contents_follow_title(this: This) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let host = &resource(this).host;
    host.evented.load(Relaxed) || host.locked.load(Relaxed)
}

/// Why a lock's write of texture `this` cannot go into its host copy, if
/// it cannot: a depth texture (the host copies whole subresources of depth
/// only, and one shaders also write has a colour twin the copy would miss;
/// the title locks none for writing) or one of several samples (no copy
/// from a buffer reaches it).
pub(crate) fn lock_excluded(this: This) -> Option<&'static str> {
    const DEPTH: u32 = 0x2;
    let d = &resource(this).desc;
    if d.flags & DEPTH != 0 {
        Some("depth")
    } else if d.sample_count > 1 {
        Some("multisampled")
    } else {
        None
    }
}

/// Texture `this`'s description as a line names it: dimension, width x
/// height x depth or layers, levels, format, flags, samples.
pub(crate) fn shape(this: This) -> String {
    let d = &resource(this).desc;
    let dimension = match d.dimension {
        2 => "1D",
        3 => "2D",
        TEXTURE_3D => "3D",
        _ => "?",
    };
    format!(
        "{dimension} {}x{}x{} levels {} format {} flags {:#x} samples {}",
        d.width, d.height, d.depth_or_array_size, d.mip_levels, d.format, d.flags, d.sample_count
    )
}

/// Whether `this` is a texture whose host copy is not made yet (and may
/// still be; host copies are made on first use): a descriptor slot written
/// with a view of it waits (`crate::descriptor::make_waiting`).
pub(crate) fn host_waits(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let r = resource(this);
    r.desc.dimension != BUFFER
        && !r.host.refused.load(std::sync::atomic::Ordering::Relaxed)
        && !r.host.has_made(fills(&r.desc))
}

/// Borrowed host side for non-trimmable textures (`!fills(&desc)`): lock-free
/// fast path with zero atomic RMW once made.
fn hosted_fixed_ref<'a>(this: This, make: bool) -> Option<&'a Made> {
    let r = resource(this);
    if r.desc.dimension == BUFFER || fills(&r.desc) {
        return None;
    }
    if let Some(made) = r.host.made_fixed.get() {
        return Some(made);
    }
    let _ = hosted(this, make)?;
    r.host.made_fixed.get()
}

/// The host side of title texture `this`: made now if absent and `make` is
/// true. Lock-free on the hot path for non-trimmable textures (`!fills`), and
/// shared-read / remake-capable for trimmable read-only title textures (`fills`).
fn hosted(this: This, make: bool) -> Option<Made> {
    use std::sync::atomic::Ordering::{AcqRel, Relaxed};
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let trimmable = fills(&r.desc);
    if make {
        // Release store BEFORE reading `made_trimmable` pairs with Acquire load
        // inside `trim_let_go`'s write lock so a live use can never race eviction.
        crate::host::note_used(&r.host.used);
    }
    if let Some(made) = r.host.get_made(trimmable) {
        return Some(made);
    }
    if !make || r.host.refused.load(Relaxed) {
        return None;
    }
    let _guard = r.host.making.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(made) = r.host.get_made(trimmable) {
        return Some(made);
    }
    if r.host.refused.load(Relaxed) {
        return None;
    }
    let clear = r
        .host
        .clear
        .as_ref()
        .map_or(std::ptr::null(), |c| std::ptr::from_ref(c).cast::<c_void>());
    // In the layout the title created it with, as the host has that
    // layout (`crate::barriers`): the title's barriers of it start
    // there.
    // A title's object at an address may be a member of the alias
    // pool, placed in its heap (`crate::poolheap`).
    let at = match r.backing {
        Backing::Address(at) if !r.host.placed.load(Relaxed) => at as usize,
        _ => 0,
    };
    let depth_uav = r.desc.flags & 6 == 6;
    let native = depth_uav.then(|| crate::host::host()?.caps.depth_casts(r.desc.format, r.desc.sample_count))
        .flatten()
        .filter(|_| crate::formatviews::casting().is_some());
    let make = |plan: Option<[u32; 3]>| {
        let layout = crate::barriers::made_in(r.host.layout, depth_uav && plan.is_none());
        let (texture, casts) = host_texture(
            &r.desc, layout, clear, Some(&r.host.casts), (at, std::ptr::from_ref(r) as usize), None, plan,
        )?;
        Some((texture, casts, layout, plan.is_some()))
    };
    // A failed native allocation must retry with the fallback layout as well as the old flags.
    let Some((texture, casts, layout, direct)) = native.and_then(|plan| make(Some(plan))).or_else(|| make(None)) else {
        r.host.refused.store(true, Relaxed);
        return None;
    };
    // Over the name `host_texture` gave it: the title's object, and the
    // name the title gave that, for a report of a fault on the card.
    crate::host::name(&texture, || {
        format!(
            "title texture {this:p} {}x{} f{} flags {:#x}{}",
            r.desc.width,
            r.desc.height,
            r.desc.format,
            r.desc.flags,
            crate::object::title_name(this).map(|n| format!(" \"{n}\"")).unwrap_or_default()
        )
    });
    let twin = if direct { None } else { twin_texture(&r.desc, &texture, r.host.census_placed) };
    // One line per depth texture with unordered access: its address is
    // the one target dumps and the captured frame's list of commands
    // name.
    if r.desc.flags & 6 == 6 {
        tracing::debug!(
            resource = ?this,
            desc = ?r.desc,
            twin = twin.is_some(),
            "depth textures: one with unordered access made"
        );
    }
    let mut host = HostTexture::new(texture, layout);
    host.in_alias_pool = host.pooled || (at != 0 && crate::regions::pool_range_of(at).is_some());
    host.title_render_target = r.desc.flags & windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 as u32 != 0;
    if host.pooled {
        host.tenancy = crate::poolheap::tenancy(std::ptr::from_ref(r) as usize, at, host.shape);
    }
    let depth = windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    if r.desc.flags & depth.0 as u32 == 0 {
        let (clear_fmt, clear_color) = resolve_host_clear(host.format, host.clear_format, r.desc.flags, r.host.clear);
        host.clear_format = clear_fmt;
        host.clear_color = clear_color;
    }
    host.filled = fills(&r.desc);
    if !casts.is_empty() {
        use crate::formatviews::{N, add};
        add(N::Made, 1);
        add(N::Alive, 1);
        add(N::AliveBytes, host.bytes);
        host.casts = casts;
    }
    COPIES_MADE.fetch_add(1, Relaxed);
    let trimmed = r.host.trimmed.swap(0, AcqRel);
    if trimmed != 0 {
        r.host.back.store(true, Relaxed);
        crate::cardmem::trim::made_again(crate::cardmem::trim::Kind::Texture, trimmed);
    }
    let host = std::sync::Arc::new(host);
    // A texture of the title's events: filled whole from title memory
    // now (what its last event left there), ahead of the next
    // submission, and fed from then on. Under the lock: a thread that
    // asks for the host copy finds it fed once its upload is queued.
    // So is one the host writes that the title wrote by a lock.
    if contents_follow_title(this) {
        crate::texevents::object_made(this, &host);
    }
    let census_bytes = r.host.census_placed.then(|| host.bytes + twin.as_ref().map_or(0, |t| t.colour.bytes));
    let out = (host, twin);
    if r.host.set_made(trimmable, out.clone()) && let Some(bytes) = census_bytes {
        PLACED_TEXTURE_BYTES.fetch_add(bytes, Relaxed);
    }
    // Slots the title wrote with views of it while it had no host copy
    // are made before the next submission runs.
    crate::descriptor::texture_made(this as usize);
    Some(out)
}

/// A statement of the title's said the memory of texture `resource` written
/// while it had no host copy (`crate::texevents` `feed`), or a slot made
/// inside a submission's drain found it so (`crate::descriptor`
/// `stated_late`): if slots wait for its copy, the copy is made now, and its
/// making fills it from the statement. Whether it was. `resource` may be
/// gone by now (whoever found it holds nothing of it): it is looked up
/// under the table's lock, which a texture leaves before it is freed.
pub(crate) fn host_copy_stated(resource: This) -> bool {
    let all = textures();
    all.contains(&(resource as usize))
        && crate::descriptor::waits(resource as usize)
        && host_waits(resource)
        && hosted(resource, true).is_some()
}

/// The host copy of title texture `this` if it is made, without making it
/// (for diagnostics, which must not count as a use).
#[cfg(feature = "diagnostics")]
pub(crate) fn host_made<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (host, _) = hosted(this, false)?;
    // SAFETY: as in `host_resource`.
    Some(unsafe { &*std::ptr::from_ref(&host.texture) })
}

/// For the memory line ([`Census::by`]): the kinds of title textures by
/// the bind flags the title gave them (depth; else render target; else
/// unordered access; else none of these).
#[cfg(feature = "diagnostics")]
pub(crate) const KINDS: [&str; 4] = ["depth", "render target", "unordered access only", "none of these"];

/// For the memory line ([`Census::by`]): the size classes of host copies,
/// by their bytes.
#[cfg(feature = "diagnostics")]
pub(crate) const SIZES: [&str; 5] = ["under 1 MiB", "1 to 4 MiB", "4 to 16 MiB", "16 to 64 MiB", "64 MiB and over"];

/// What [`census`] finds.
#[cfg(feature = "diagnostics")]
pub(crate) struct Census {
    /// Title textures with a host copy the host renders to or writes and
    /// those copies' bytes (colour twins included); title textures without
    /// a host copy and the bytes of title memory they are; host copies of
    /// textures the title fills and their bytes; of all title textures,
    /// the placed ones with a host copy; the bytes of the colour twins
    /// alone (the layer's own: the console has no second texture for a
    /// depth texture shaders write); and, of the host copies of placed
    /// textures the title fills, the bytes of those whose title memory is
    /// not mapped any more and of those a descriptor slot still shows (the
    /// card holds a texture the title has given up for as long as a slot
    /// shows it). The last two are estimates from every 16th such texture:
    /// asking Windows about the memory of all 16,000 takes too long.
    pub(crate) counts: [u64; 10],
    /// Title textures with a host copy, by where the title's object lies
    /// (0: in the alias pool's reservation, `crate::regions::pool_ranges`;
    /// 1: elsewhere), by [`KINDS`] and by the [`SIZES`] of the host copy:
    /// how many, and the host copies' bytes (twins not included).
    pub(crate) by: [[[[u64; 2]; SIZES.len()]; KINDS.len()]; 2],
    /// Title textures with no host copy yet, by the same place: how many,
    /// and the bytes of title memory they are.
    pub(crate) unmade: [[u64; 2]; 2],
    /// The largest host copies, largest first: their bytes and what they
    /// are.
    pub(crate) largest: Vec<(u64, String)>,
    /// Depth textures' twins ([`Twin`]): colour twins, depth plane twins
    /// and through buffers, how many and their bytes (0 to 5); the colour
    /// twins and the plane twins ever asked for ([`Twin::asked`]), how many
    /// and their bytes (6 to 9); the depth textures none of whose twins was
    /// ever asked for, and the bytes of all their twins and through
    /// buffers (10, 11).
    pub(crate) twins: [u64; 12],
    /// The textures with a host copy whose object lies in the alias pool:
    /// their title memory (start, end) and their host copies' bytes.
    pub(crate) in_pool: Vec<(usize, usize, u64)>,
    /// Every texture whose object lies in the alias pool, with a host copy
    /// or not: its title memory (start, end), its host copy's bytes (0:
    /// none yet) and its kind (an index of [`KINDS`]).
    pub(crate) pool_all: Vec<(usize, usize, u64, usize)>,
}

/// For the memory lines: the title textures alive and their host copies
/// ([`Census`]), in one walk of the table.
#[cfg(feature = "diagnostics")]
pub(crate) fn census() -> Census {
    use std::sync::atomic::Ordering::Relaxed;
    const EVERY: u64 = 16;
    const LARGEST: usize = 10;
    const MIB: u64 = 1 << 20;
    let mut c = Census {
        counts: [0; 10],
        by: [[[[0; 2]; SIZES.len()]; KINDS.len()]; 2],
        unmade: [[0; 2]; 2],
        largest: Vec::new(),
        twins: [0; 12],
        in_pool: Vec::new(),
        pool_all: Vec::new(),
    };
    let count = &mut c.counts;
    let mut placed_filled = 0u64;
    // Asked before the table is locked: no lock of the reservations' is
    // held with it.
    let pool = crate::regions::pool_ranges();
    let mut sizes: Vec<(u64, usize)> = Vec::new();
    let all = textures();
    for &at in all.iter() {
        // SAFETY: a texture leaves the table before it is freed, under the
        // lock held here (`Drop for Resource`).
        let r = unsafe { &*(at as *const Resource) };
        let start = r.data() as usize;
        let place = usize::from(!(matches!(r.backing, Backing::Address(_)) && pool.iter().any(|&(s, e)| s <= start && start < e)));
        let made = r.host.get_made(fills(&r.desc));
        if place == 0 {
            let kind = match r.desc.flags {
                f if f & 2 != 0 => 0,
                f if f & 1 != 0 => 1,
                f if f & 4 != 0 => 2,
                _ => 3,
            };
            let title = footprint(&r.desc).map_or(0, |f| f.size) as usize;
            c.pool_all.push((start, start + title, made.as_ref().map_or(0, |(host, _)| host.bytes), kind));
        }
        match made.as_ref() {
            Some((host, twin)) => {
                let kind = if host.filled { 4 } else { 0 };
                count[kind] += 1;
                count[kind + 1] += host.bytes + twin.as_ref().map_or(0, |t| t.colour.bytes);
                count[7] += twin.as_ref().map_or(0, |t| t.colour.bytes);
                let placed = r.host.placed.load(Relaxed);
                if placed {
                    count[6] += 1;
                }
                if placed && host.filled {
                    placed_filled += 1;
                    // Its first page: a texture's smallest mips lie there,
                    // and are mapped first and unmapped last.
                    if placed_filled.is_multiple_of(EVERY) && !crate::texture::committed(r.data().cast_const(), 1) {
                        count[8] += host.bytes * EVERY;
                        if crate::host::references(&host.texture) > 1 {
                            count[9] += host.bytes * EVERY;
                        }
                    }
                }
                let kind = match r.desc.flags {
                    f if f & 2 != 0 => 0,
                    f if f & 1 != 0 => 1,
                    f if f & 4 != 0 => 2,
                    _ => 3,
                };
                let size = match host.bytes {
                    b if b < MIB => 0,
                    b if b < 4 * MIB => 1,
                    b if b < 16 * MIB => 2,
                    b if b < 64 * MIB => 3,
                    _ => 4,
                };
                let cell = &mut c.by[place][kind][size];
                cell[0] += 1;
                cell[1] += host.bytes;
                sizes.push((host.bytes, at));
                if place == 0 {
                    let title = footprint(&r.desc).map_or(0, |f| f.size) as usize;
                    c.in_pool.push((start, start + title, host.bytes));
                }
                if let Some(t) = twin {
                    let mut all_bytes = t.colour.bytes;
                    c.twins[0] += 1;
                    c.twins[1] += t.colour.bytes;
                    let colour_asked = t.asked[0].load(Relaxed);
                    if colour_asked {
                        c.twins[6] += 1;
                        c.twins[7] += t.colour.bytes;
                    }
                    let mut plane_asked = false;
                    if let Some(p) = t.plane_if_made() {
                        all_bytes += p.bytes;
                        c.twins[2] += 1;
                        c.twins[3] += p.bytes;
                        plane_asked = t.asked[1].load(Relaxed);
                        if plane_asked {
                            c.twins[8] += 1;
                            c.twins[9] += p.bytes;
                        }
                    }
                    if let Some(through) = &t.through {
                        // As `crate::hostmem` counts a buffer.
                        // SAFETY: a plain query of a live resource.
                        let bytes = unsafe { through.GetDesc() }.Width.next_multiple_of(KIB_64);
                        all_bytes += bytes;
                        c.twins[4] += 1;
                        c.twins[5] += bytes;
                    }
                    if !colour_asked && !plane_asked {
                        c.twins[10] += 1;
                        c.twins[11] += all_bytes;
                    }
                }
            }
            None => {
                let bytes = footprint(&r.desc).map_or(0, |f| f.size);
                count[2] += 1;
                count[3] += bytes;
                c.unmade[place][0] += 1;
                c.unmade[place][1] += bytes;
            }
        }
    }
    sizes.sort_unstable_by_key(|&(bytes, _)| std::cmp::Reverse(bytes));
    for &(bytes, at) in sizes.iter().take(LARGEST) {
        // SAFETY: as above, under the same lock.
        let r = unsafe { &*(at as *const Resource) };
        let (width, height, slices, mips, format) = r.desc.brief();
        let start = r.data() as usize;
        let in_pool = matches!(r.backing, Backing::Address(_)) && pool.iter().any(|&(s, e)| s <= start && start < e);
        let twin = r
            .host
            .get_made(fills(&r.desc))
            .and_then(|(_, t)| t.as_ref().map(|t| t.colour.bytes + t.plane_if_made().map_or(0, |p| p.bytes)));
        c.largest.push((
            bytes,
            format!(
                "{width}x{height}x{slices} {mips} mips f{format}{} flags {:#x}, {:.1} MiB{} ({:.1} MiB of title memory), {}, \
                 {} at {start:#x}",
                if r.desc.sample_count > 1 { format!(" {} samples", r.desc.sample_count) } else { String::new() },
                r.desc.flags,
                bytes as f64 / MIB as f64,
                twin.map_or(String::new(), |t| format!(" and twins {:.1} MiB", t as f64 / MIB as f64)),
                footprint(&r.desc).map_or(0, |f| f.size) as f64 / MIB as f64,
                creation(at as This).name(),
                if in_pool { "in the alias pool" } else { "outside the alias pool" },
            ),
        ));
    }
    c
}

/// Host textures alive (the title's and the twins) and the bytes the host
/// gives them, for the memory line.
pub(crate) static HOST_TEXTURES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The bytes the host allocates for a texture described by `desc`.
fn host_bytes(desc: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC) -> u64 {
    let Some(host) = crate::host::host() else {
        return 0;
    };
    // SAFETY: a plain query on a live device.
    unsafe { host.device.GetResourceAllocationInfo(0, &[desc]).SizeInBytes }
}

pub(crate) fn new_depth_render() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

impl HostTexture {
    pub(crate) fn depth_render(&self) -> u64 {
        self.depth_render.load(std::sync::atomic::Ordering::Acquire)
    }

    pub(crate) fn start_depth_render(&self) {
        self.depth_render.store(new_depth_render(), std::sync::atomic::Ordering::Release);
    }

    /// The host copy of a title texture, made in host layout `layout`.
    #[cfg(test)]
    pub(crate) fn new_for_test(texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource, layout: u32) -> HostTexture {
        Self::new(texture, layout)
    }

    #[cfg(test)]
    pub(crate) fn new_pooled_for_test(texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource, layout: u32) -> Self {
        let mut copy = Self::new_for_test(texture, layout);
        copy.pooled = true;
        copy
    }

    fn new(texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource, layout: u32) -> HostTexture {
        use std::sync::atomic::Ordering::Relaxed;
        // SAFETY: a plain query on a live resource.
        let desc = unsafe { texture.GetDesc() };
        let bytes = host_bytes(desc);
        HOST_TEXTURES[0].fetch_add(1, Relaxed);
        HOST_TEXTURES[1].fetch_add(bytes, Relaxed);
        let format = desc.Format.0 as u32;
        let id = new_depth_render();
        HostTexture {
            id,
            depth_render: std::sync::atomic::AtomicU64::new(id),
            layouts: std::sync::Mutex::new(Submitted {
                layouts: Layouts { all: layout, each: Vec::new() },
                syncs: Layouts { all: SYNC_UNSTATED, each: Vec::new() },
            }),
            recorded_layout0: std::sync::atomic::AtomicU32::new(layout),
            shape: shape_of(&texture, &desc),
            view_bounds: (u32::from(desc.MipLevels).max(1), u32::from(desc.DepthOrArraySize).max(1)),
            pooled: crate::poolheap::pooled(&texture),
            in_alias_pool: false,
            title_render_target: false,
            tenancy: None,
            format,
            samples: desc.SampleDesc.Count,
            desc,
            clear_format: crate::barriers::clear_format(format),
            clear_color: None,
            zero_copy: std::sync::OnceLock::new(),
            zero_rtvs: std::sync::OnceLock::new(),
            zero_rtvs_failed: std::sync::atomic::AtomicU64::new(0),
            texture,
            bytes,
            flags: desc.Flags.0 as u32,
            filled: false,
            fed: std::sync::atomic::AtomicBool::new(false),
            #[cfg(feature = "diagnostics")]
            list_wrote: std::sync::atomic::AtomicBool::new(false),
            casts: Box::default(),
            cast_viewed: std::sync::atomic::AtomicBool::new(false),
            rest: None,
        }
    }

    /// A texture of the layer's own that rests in legacy state `rest`
    /// ([`HostTexture::rest`]).
    pub(crate) fn own(texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource, rest: u32) -> HostTexture {
        let mut own = HostTexture::new(texture, crate::barriers::LAYOUT_COMMON);
        own.rest = Some(rest);
        own
    }

    /// The host copy of a resource object at a loaded handle
    /// (`crate::mips`): the handle's own texture, which rests in `rest`
    /// ([`HostTexture::rest`]). Its bytes on the card are counted with the
    /// handle's texture (`crate::texevents`), not here.
    fn at_handle(texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource, rest: u32) -> HostTexture {
        use std::sync::atomic::Ordering::Relaxed;
        let mut own = HostTexture::own(texture, rest);
        HOST_TEXTURES[1].fetch_sub(own.bytes, Relaxed);
        own.bytes = 0;
        own
    }

    /// The state it rests in, if it is a texture of the layer's own
    /// ([`HostTexture::rest`]).
    pub(crate) fn rest(&self) -> Option<u32> {
        self.rest
    }

    /// Whether it lies in the alias pool's heap, where its memory may be
    /// other members' too.
    pub(crate) fn pooled(&self) -> bool {
        self.pooled
    }

    /// Whether this title texture belongs to the render-target alias pool
    /// (shared in `poolheap` OR committed with memory of its own when alias
    /// sharing is off on 16-32 GB GPUs).
    pub(crate) fn in_alias_pool(&self) -> bool {
        self.pooled || self.in_alias_pool
    }

    pub(crate) fn title_render_target(&self) -> bool {
        self.title_render_target
    }

    pub(crate) fn tenancy(&self) -> Option<&crate::poolheap::Tenancy> {
        self.tenancy.as_ref()
    }

    /// Cached `(D3D12_RESOURCE_FLAGS, DXGI_FORMAT, SampleDesc.Count)` captured
    /// at creation for lock-free/COM-free `LAYOUT_UNDEFINED` discard checks.
    pub(crate) fn discard_zero_props(
        &self,
    ) -> (windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAGS, u32, u32) {
        (
            windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAGS(self.flags as i32),
            self.format,
            self.samples,
        )
    }

    /// Cached host resource description captured once at creation.
    pub(crate) fn desc(&self) -> &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC {
        &self.desc
    }

    /// Cached concrete RTV clear format (`None` for non-RTV / typeless BC / depth).
    pub(crate) fn clear_format(&self) -> Option<u32> {
        self.clear_format
    }

    /// Cached host allocation size in bytes (`GetResourceAllocationInfo` at creation).
    pub(crate) fn allocated_bytes(&self) -> u64 {
        self.bytes
    }

    /// Already-initialized [`ZeroCopyPlan`], if any, without triggering device queries.
    pub(crate) fn cached_zero_copy_plan(&self) -> Option<&ZeroCopyPlan> {
        self.zero_copy.get().and_then(Option::as_ref)
    }

    /// Lazily resolves and caches all subresource copyable footprints for
    /// single-plane uncompressed 1D/2D/3D textures via one `GetCopyableFootprints`
    /// call. Returns `None` for multi-plane, MSAA, BC, or exotic resources so the
    /// caller falls back cleanly without guessing.
    pub(crate) fn zero_copy_plan(&self, max_source_bytes: u64) -> Option<&ZeroCopyPlan> {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RESOURCE_DIMENSION_TEXTURE1D,
            D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        };
        if let Some(cached) = self.zero_copy.get() {
            return cached.as_ref();
        }
        let host = crate::host::host()?;
        self.zero_copy
            .get_or_init(|| {
                let [mips, array_size, planes] = self.shape;
                if planes != 1 || self.samples != 1 {
                    return None;
                }
                if !matches!(
                    self.desc.Dimension,
                    D3D12_RESOURCE_DIMENSION_TEXTURE1D
                        | D3D12_RESOURCE_DIMENSION_TEXTURE2D
                        | D3D12_RESOURCE_DIMENSION_TEXTURE3D
                ) {
                    return None;
                }
                let total = mips.checked_mul(array_size)?;
                if total == 0 || total > 4096 {
                    return None;
                }
                let len = total as usize;
                let mut placed = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); len];
                let mut num_rows = vec![0u32; len];
                let mut row_bytes = vec![0u64; len];
                // SAFETY: plain device footprint query across `[0..total)` of `self.desc`.
                unsafe {
                    host.device.GetCopyableFootprints(
                        &self.desc,
                        0,
                        total,
                        0,
                        Some(placed.as_mut_ptr()),
                        Some(num_rows.as_mut_ptr()),
                        Some(row_bytes.as_mut_ptr()),
                        None,
                    );
                }
                let mut subs = Vec::with_capacity(len);
                for k in 0..len {
                    let fp = placed[k].Footprint;
                    let rows = num_rows[k];
                    let rb = row_bytes[k];
                    // Require 1 storage row == 1 texel row (`rows == fp.Height`) so BC
                    // block-compressed or invalid 0-pitch formats fall back safely, and
                    // verify a single row fits inside the fixed `zero_texels` buffer.
                    if fp.Width == 0
                        || fp.Height == 0
                        || fp.Depth == 0
                        || fp.RowPitch == 0
                        || rows != fp.Height
                        || u64::from(fp.RowPitch) > max_source_bytes
                        || rb > u64::from(fp.RowPitch)
                    {
                        return None;
                    }
                    subs.push(ZeroCopySubresource {
                        footprint: fp,
                        num_rows: rows,
                        row_bytes: rb,
                    });
                }
                Some(ZeroCopyPlan {
                    mips,
                    array_size,
                    planes,
                    subs: subs.into_boxed_slice(),
                })
            })
            .as_ref()
    }

    /// Lazily allocates and initializes persistent non-shader-visible CPU RTV
    /// handles for all `(mip, slice)` plane-0 targets of this texture so
    /// `clear_range` skips per-frame `GetDesc` + `CreateRenderTargetView`.
    pub(crate) fn ensure_clear_rtvs(&self) -> Option<&CachedRtvViews> {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_RENDER_TARGET_VIEW_DESC, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAGS, D3D12_RTV_DIMENSION_TEXTURE1D,
            D3D12_RTV_DIMENSION_TEXTURE1DARRAY, D3D12_RTV_DIMENSION_TEXTURE2D, D3D12_RTV_DIMENSION_TEXTURE2DARRAY,
            D3D12_RTV_DIMENSION_TEXTURE3D, D3D12_TEX1D_ARRAY_RTV, D3D12_TEX1D_RTV, D3D12_TEX2D_ARRAY_RTV,
            D3D12_TEX2D_RTV, D3D12_TEX3D_RTV, ID3D12Device,
        };
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
        use windows::core::Interface;

        if let Some(cached) = self.zero_rtvs.get() {
            return cached.as_ref();
        }
        let [mips, slices, planes] = self.shape;
        let flags = D3D12_RESOURCE_FLAGS(self.flags as i32);
        let kind = crate::barriers::rtv_kind(self.desc.Dimension, self.desc.DepthOrArraySize > 1);
        let total = mips.checked_mul(slices).unwrap_or(0);
        let (Some(rtv_fmt_raw), Some(kind)) = (self.clear_format, kind) else {
            let _ = self.zero_rtvs.set(None);
            return None;
        };
        if planes != 1
            || self.samples != 1
            || total == 0
            || total > 4096
            || !flags.contains(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET)
            || flags.contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)
        {
            let _ = self.zero_rtvs.set(None);
            return None;
        }
        let tag = crate::frame::current().wrapping_add(1);
        if self.zero_rtvs_failed.load(Relaxed) == tag {
            return None;
        }
        let host = crate::host::host()?;
        let mut tex_dev: Option<ID3D12Device> = None;
        // SAFETY: plain device query on a live texture.
        let same_dev = unsafe { self.texture.GetDevice(&mut tex_dev) }.is_ok()
            && tex_dev
                .as_ref()
                .is_some_and(|d| d.as_raw() == host.device.as_raw());
        if !same_dev {
            let _ = self.zero_rtvs.set(None);
            return None;
        }
        let Some(handles) = DISCARD_RTV_ARENA
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .alloc(&host.device, total as usize)
        else {
            self.zero_rtvs_failed.store(tag, Relaxed);
            return None;
        };

        // Wrap immediately so any race loser or unwind recycles slots via `Drop`.
        let views = CachedRtvViews {
            mips,
            slices,
            handles,
        };
        let rtv_format = DXGI_FORMAT(rtv_fmt_raw as i32);
        for slice in 0..slices {
            for mip in 0..mips {
                let idx = (mip + slice * mips) as usize;
                let handle = D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: views.handles[idx],
                };
                let mut view = D3D12_RENDER_TARGET_VIEW_DESC {
                    Format: rtv_format,
                    ..Default::default()
                };
                match kind {
                    crate::barriers::RtvKind::Texture3D => {
                        view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE3D;
                        view.Anonymous.Texture3D = D3D12_TEX3D_RTV {
                            MipSlice: mip,
                            FirstWSlice: 0,
                            WSize: u32::MAX,
                        };
                    }
                    crate::barriers::RtvKind::Texture2DArray => {
                        view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
                        view.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_RTV {
                            MipSlice: mip,
                            FirstArraySlice: slice,
                            ArraySize: 1,
                            PlaneSlice: 0,
                        };
                    }
                    crate::barriers::RtvKind::Texture2D => {
                        view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
                        view.Anonymous.Texture2D = D3D12_TEX2D_RTV {
                            MipSlice: mip,
                            PlaneSlice: 0,
                        };
                    }
                    crate::barriers::RtvKind::Texture1DArray => {
                        view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE1DARRAY;
                        view.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_RTV {
                            MipSlice: mip,
                            FirstArraySlice: slice,
                            ArraySize: 1,
                        };
                    }
                    crate::barriers::RtvKind::Texture1D => {
                        view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE1D;
                        view.Anonymous.Texture1D = D3D12_TEX1D_RTV { MipSlice: mip };
                    }
                }
                // SAFETY: exclusive arena CPU RTV slot, live resource and valid subresource view.
                unsafe {
                    host.device
                        .CreateRenderTargetView(&self.texture, Some(&view), handle);
                }
            }
        }
        let _ = self.zero_rtvs.set(Some(views));
        self.zero_rtvs.get().and_then(Option::as_ref)
    }

    /// The layout each of its subresources has after the lists submitted
    /// so far ([`HostTexture::layouts`]), as barrier ranges: the whole
    /// texture, or each subresource by its index.
    pub(crate) fn layouts(&self) -> Vec<([u32; 6], u32)> {
        let submitted = self.layouts.lock().unwrap_or_else(|e| e.into_inner());
        let layouts = &submitted.layouts;
        if layouts.each.is_empty() {
            vec![(crate::barriers::WHOLE, layouts.all)]
        } else {
            layouts.each.iter().enumerate().map(|(i, &layout)| ([i as u32, 0, 0, 0, 0, 0], layout)).collect()
        }
    }

    /// A barrier of the title's in a list now submitted leaves the
    /// subresources `sub` (a barrier's range) in host layout `layout`.
    pub(crate) fn stated(&self, sub: [u32; 6], layout: u32, sync_after: u32) {
        let mut submitted = self.layouts.lock().unwrap_or_else(|e| e.into_inner());
        apply_stated(&mut submitted.layouts, self.shape, sub, layout);
        apply_stated(&mut submitted.syncs, self.shape, sub, sync_after);
        drop(submitted);
        if let Some(tenancy) = &self.tenancy {
            tenancy.settle(sub, layout);
        }
    }

    /// Records the latest host layout covering subresource 0 written during open-list
    /// barrier translation (`HostList::stated_all`) so cross-list guide planning can observe
    /// non-undefined layouts before the producer command list submits.
    pub(crate) fn note_recorded_layout0(&self, layout: u32) {
        self.recorded_layout0.store(layout, std::sync::atomic::Ordering::Release);
    }

    /// The latest host layout covering subresource 0 recorded on any open command list.
    pub(crate) fn recorded_layout0(&self) -> u32 {
        self.recorded_layout0.load(std::sync::atomic::Ordering::Acquire)
    }

    /// The layout of flattened subresource `subresource` after the lists
    /// submitted so far, or `None` if out of range for `self.shape`.
    pub(crate) fn layout_of(&self, subresource: u32) -> Option<u32> {
        self.layout_and_sync_of(subresource).map(|(layout, _)| layout)
    }

    pub(crate) fn layout_and_sync_of(&self, subresource: u32) -> Option<(u32, Option<u32>)> {
        let [mips, slices, planes] = self.shape;
        let total = mips.checked_mul(slices)?.checked_mul(planes)?;
        if subresource >= total {
            return None;
        }
        let submitted = self.layouts.lock().unwrap_or_else(|e| e.into_inner());
        let [layout, sync] = [&submitted.layouts, &submitted.syncs]
            .map(|stated| stated.each.get(subresource as usize).copied().unwrap_or(stated.all));
        Some((layout, (sync != SYNC_UNSTATED).then_some(sync)))
    }

    /// Its mips, array slices and planes.
    pub(crate) fn shape(&self) -> [u32; 3] {
        self.shape
    }

    /// The formats outside its family it was made castable to
    /// ([`HostTexture::casts`]).
    pub(crate) fn casts(&self) -> &[u32] {
        &self.casts
    }

    /// A view in one of its castable formats was made of it: counted once.
    pub(crate) fn note_cast_view(&self) {
        if !self.cast_viewed.swap(true, std::sync::atomic::Ordering::Relaxed) {
            crate::formatviews::add(crate::formatviews::N::AliveViewed, 1);
        }
    }

    /// The host texture's resource flags ([`HostTexture::flags`]).
    pub(crate) fn flags(&self) -> u32 {
        self.flags
    }

    /// Whether its contents come from title memory: the host GPU neither
    /// renders to it nor writes it (no target, depth or unordered access
    /// flag), as `crate::texture::title_written` asks the texture.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn title_written(&self) -> bool {
        const TARGET_DEPTH_UNORDERED: u32 = 0x7;
        self.flags & TARGET_DEPTH_UNORDERED == 0
    }

    /// Whether its contents go up at the title's events ([`HostTexture::fed`]).
    pub(crate) fn fed(&self) -> bool {
        self.fed.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Its contents go up at the title's events from now on; whether they
    /// did before.
    pub(crate) fn feed(&self) -> bool {
        self.fed.swap(true, std::sync::atomic::Ordering::Relaxed)
    }

    /// Diagnostics: a list records it in a write state ([`HostTexture::list_wrote`]).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_list_write(&self) {
        self.list_wrote.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// Diagnostics: whether a list recorded it in a write state since the
    /// last ask.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn take_list_write(&self) -> bool {
        self.list_wrote.swap(false, std::sync::atomic::Ordering::Relaxed)
    }

    pub(crate) fn clear_color(&self) -> Option<[f32; 4]> {
        self.clear_color
    }
}

impl Drop for HostTexture {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        HOST_TEXTURES[0].fetch_sub(1, Relaxed);
        HOST_TEXTURES[1].fetch_sub(self.bytes, Relaxed);
        if !self.casts.is_empty() {
            use crate::formatviews::{N, sub};
            sub(N::Alive, 1);
            sub(N::AliveBytes, self.bytes);
            if self.cast_viewed.load(Relaxed) {
                sub(N::AliveViewed, 1);
            }
        }
    }
}

/// Resolves `(clear_format, clear_color)` for discard-zero RTV clears from the
/// resource's DXGI format, creation flags, and optional `D3D12_CLEAR_VALUE`
/// (`[fmt, r, g, b, a]`).
/// - Rejects non-finite clear channels (NaN/Inf).
/// - For `TYPELESS` resources, translates `clear_fmt` through `pc_format` (and
///   `target_format` for RT/UAV textures) and adopts it only when it is a
///   concrete color RTV format in the same DXGI format `family` as
///   `resource_format`; otherwise falls back to `(default_clear_format, None)` so
///   any fallback clear stays format-invariant all-zeros `[0.0; 4]`.
fn resolve_host_clear(
    resource_format: u32,
    default_clear_format: Option<u32>,
    desc_flags: u32,
    clear_value: Option<[u32; 5]>,
) -> (Option<u32>, Option<[f32; 4]>) {
    const TARGET_OR_UNORDERED: u32 = 1 | 4;
    let Some([clear_fmt, cr, cg, cb, ca]) = clear_value else {
        return (default_clear_format, None);
    };
    let color = [cr, cg, cb, ca].map(f32::from_bits);
    let finite = color.iter().all(|c| c.is_finite());
    if crate::barriers::is_typeless_format(resource_format) {
        let mut mapped = pc_format(clear_fmt);
        if desc_flags & TARGET_OR_UNORDERED != 0 {
            mapped = target_format(mapped);
        }
        if let Some(concrete) = crate::barriers::clear_format_from_clear_value(mapped)
            && family(concrete) == family(resource_format)
        {
            (Some(concrete), finite.then_some(color))
        } else {
            (default_clear_format, None)
        }
    } else {
        (default_clear_format, finite.then_some(color))
    }
}

/// The mips, array slices (one for a volume) and planes of host texture
/// `texture`, of description `desc`.
fn shape_of(
    texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    desc: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
) -> [u32; 3] {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_FEATURE_DATA_FORMAT_INFO, D3D12_FEATURE_FORMAT_INFO, D3D12_RESOURCE_DIMENSION_TEXTURE3D, ID3D12Device,
    };
    let mut info = D3D12_FEATURE_DATA_FORMAT_INFO { Format: desc.Format, PlaneCount: 1 };
    let mut device: Option<ID3D12Device> = None;
    // SAFETY: plain queries: the texture's device, and a format's planes
    // into a structure of the given size.
    unsafe {
        if texture.GetDevice(&mut device).is_ok()
            && let Some(device) = &device
        {
            let asked =
                device.CheckFeatureSupport(D3D12_FEATURE_FORMAT_INFO, (&raw mut info).cast(), size_of_val(&info) as u32);
            if asked.is_err() {
                info.PlaneCount = 1;
            }
        }
    }
    let slices = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(desc.DepthOrArraySize) };
    [u32::from(desc.MipLevels).max(1), slices.max(1), u32::from(info.PlaneCount).max(1)]
}

pub(crate) fn placed_textures() -> u64 {
    PLACED_TEXTURE_COUNT.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn placed_texture_vram_snapshot() -> (u64, u64) {
    (placed_textures(), PLACED_TEXTURE_BYTES.load(std::sync::atomic::Ordering::Relaxed))
}

/// The host GPU's copy of a title resource, if it has one: made now if
/// this is the texture's first use ([`Hosted`]). Asking is a use; what must
/// not count as one asks `host_made`.
pub(crate) fn host_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    host_resource_with_bounds(this).map(|(r, _)| r)
}

/// Like [`host_resource`], also returning the host texture's cached
/// `(MipLevels, DepthOrArraySize)` bounds so callers skip `GetDesc()`.
pub(crate) fn host_resource_with_bounds<'a>(
    this: This,
) -> Option<(&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource, (u32, u32))> {
    if this.is_null() {
        return None;
    }
    if let Some((host, _)) = hosted_fixed_ref(this, true) {
        // SAFETY: `made_fixed` is write-once until `Resource::drop`.
        return Some((unsafe { &*std::ptr::from_ref(&host.texture) }, host.view_bounds));
    }
    let (host, _) = hosted(this, true)?;
    // SAFETY: `hosted(this, true)` stamped `r.host.used = now` (Release) before
    // reading `made_trimmable`; `trim_let_go` requires `idle >= 2 s / 60 frames`
    // and re-checks `used == c.used` (Acquire) under the write lock, so the
    // backing `HostTexture` remains live throughout this synchronous call.
    Some((unsafe { &*std::ptr::from_ref(&host.texture) }, host.view_bounds))
}

/// A title texture's host copy, shared, for a list to hold.
pub(crate) fn host_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    if let Some((host, _)) = hosted_fixed_ref(this, true) {
        return Some(host.clone());
    }
    hosted(this, true).map(|made| made.0)
}

/// A title texture's host copy and twin, made now if this is its first use,
/// in one ask ([`hosted`]): what a use passes down to the steps that need
/// either. Asking is a use.
pub(crate) fn host_side(this: This) -> Option<Made> {
    if this.is_null() {
        return None;
    }
    hosted(this, true)
}

/// Scoped borrow of a title texture's host copy and optional twin without
/// cloning `Arc`s on repeated barrier entries in the same call.
pub(crate) fn with_host_side<R>(
    this: This,
    f: impl FnOnce(&std::sync::Arc<HostTexture>, Option<&std::sync::Arc<Twin>>) -> R,
) -> Option<R> {
    if this.is_null() {
        return None;
    }
    if let Some((copy, twin)) = hosted_fixed_ref(this, true) {
        return Some(f(copy, twin.as_ref()));
    }
    let (copy, twin) = hosted(this, true)?;
    Some(f(&copy, twin.as_ref()))
}

/// Whether the host wrote texture `this` by a copy or resolve
/// ([`Hosted::host_written`]). `this` is a live resource.
pub(crate) fn host_wrote(this: This) -> bool {
    !this.is_null() && resource(this).host.host_written.load(std::sync::atomic::Ordering::Relaxed)
}

/// The host writes texture `this` by a copy or resolve: whether it had not
/// before.
pub(crate) fn note_host_written(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let r = resource(this);
    let was = r.host.host_written.swap(true, std::sync::atomic::Ordering::Release);
    !was
}

/// Diagnostics: whether a title texture's host copy is fed by the title's
/// events (`None`: no host copy), asked without counting as a use.
#[cfg(feature = "diagnostics")]
pub(crate) fn host_copy_fed(this: This) -> Option<bool> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    r.host.get_made(fills(&r.desc)).map(|(h, _)| h.fed())
}

/// A title texture's host copy if it is made, without making it.
pub(crate) fn host_copy_made(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    if let Some((host, _)) = hosted_fixed_ref(this, false) {
        return Some(host.clone());
    }
    hosted(this, false).map(|made| made.0)
}

/// Whether `r` can be losslessly re-created on demand from live title CPU/pool
/// memory: read-only (`fills`), event-fed, never GPU-written, not a placed-view
/// alias or handle-backed mip, and not residing in the RT alias pool.
fn made_again_whole(r: &Resource, pool: &[(usize, usize)]) -> bool {
    use std::sync::atomic::Ordering::Acquire;
    if !fills(&r.desc)
        || !r.host.evented.load(Acquire)
        || r.host.host_written.load(Acquire)
        || r.host.placed.load(Acquire)
    {
        return false;
    }
    match r.backing {
        Backing::Handle(_) => false,
        Backing::Address(a) => !pool.iter().any(|&(s, e)| s <= a as usize && (a as usize) < e),
        Backing::Committed(_) | Backing::Placed { .. } => true,
    }
}

fn copy_held(host: &std::sync::Arc<HostTexture>) -> bool {
    std::sync::Arc::strong_count(host) > 1
        || crate::host::references(&host.texture) > 1
        || host.pooled
        || host.in_alias_pool
}

/// Offers cold re-creatable title texture host copies to the proactive VRAM
/// trimmer (`Kind::Texture`). Strictly non-blocking (`try_lock` / `try_read`).
pub(crate) fn trim_offer(ms: u64, frames: u64, out: &mut Vec<crate::cardmem::trim::Candidate>) {
    use std::sync::atomic::Ordering::{Acquire, Relaxed};
    let pool = crate::regions::pool_ranges();
    let Ok(all) = TEXTURES.try_lock() else { return };
    for &at in all.iter() {
        // SAFETY: every texture removes itself from `TEXTURES` under this lock in `Drop`.
        let r = unsafe { &*(at as *const Resource) };
        if !made_again_whole(r, &pool) {
            continue;
        }
        let used = r.host.used.load(Acquire);
        if !crate::host::long_ago(used, ms, frames) {
            continue;
        }
        let Ok(made) = r.host.made_trimmable.try_read() else { continue };
        let Some((host, None)) = made.as_ref() else { continue };
        out.push(crate::cardmem::trim::Candidate {
            kind: crate::cardmem::trim::Kind::Texture,
            key: [at as u64, 0],
            used,
            bytes: host.bytes,
            held: copy_held(host),
            back: r.host.back.load(Relaxed),
        });
    }
}

/// Evicts the chosen cold re-creatable title texture host copies after
/// re-verifying re-creatability, TOCTOU `used == c.used` under the write lock,
/// and `!copy_held(host)`. Invalidates only targeted address ranges (never
/// bumping global `SEQ`) and returns payloads for fence-gated retirement
/// outside all table locks.
pub(crate) fn trim_let_go(chosen: &[crate::cardmem::trim::Candidate]) -> crate::cardmem::trim::Gone {
    use std::sync::atomic::Ordering::{Acquire, Release};
    let pool = crate::regions::pool_ranges();
    let now = crate::host::moment().max(1);
    let mut gone = crate::cardmem::trim::Gone::none();
    let mut invalidated: Vec<u64> = Vec::new();
    {
        let Ok(all) = TEXTURES.try_lock() else { return gone };
        for c in chosen {
            let at = c.key[0] as usize;
            if !all.contains(&at) {
                continue;
            }
            // SAFETY: `at` is verified live in `TEXTURES` under its lock.
            let r = unsafe { &*(at as *const Resource) };
            if !made_again_whole(r, &pool) {
                continue;
            }
            let Ok(mut made) = r.host.made_trimmable.try_write() else { continue };
            if r.host.used.load(Acquire) != c.used {
                continue;
            }
            if !matches!(made.as_ref(), Some((host, None)) if !copy_held(host)) {
                continue;
            }
            if let Some(m) = made.take() {
                r.host.trimmed.store(now, Release);
                let addr = r.data() as u64;
                if addr != 0 {
                    invalidated.push(addr);
                }
                gone.push(m.0.bytes, m);
            }
        }
    }
    for addr in invalidated {
        crate::descriptor::stage::texture_trimmed(addr, addr.saturating_add(1));
    }
    gone
}

/// Whether `this` is one of our resources (a pointer the title hands back).
pub(crate) fn is_resource(this: This) -> bool {
    // SAFETY: the caller's pointer is an object of ours or null.
    !this.is_null() && unsafe { (*this).table() } == RESOURCE_FUNCTIONS.0.as_ptr()
}

/// The host's description of the texture the title describes with `desc`:
/// what [`host_texture`] makes it with.
fn host_desc(desc: &ResourceDesc, keeps_concrete: impl Fn(u32, u32) -> bool) -> ResourceDesc {
    const PC_FLAGS: u32 = 0xf; // render target, depth, UAV, no shader access
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags &= PC_FLAGS;
    // Portable description. Only a verified native depth cast list restores UAV access below.
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    if d.flags & DEPTH != 0 {
        d.flags &= !UNORDERED;
    }
    d.format = pc_format(d.format);
    const TARGET: u32 = 1;
    if d.flags & (TARGET | UNORDERED) != 0 {
        d.format = target_format(d.format);
    }
    const DENY_SHADER_RESOURCE: u32 = 8;
    if keeps_concrete(d.format, d.flags) {
        return d;
    }
    if d.flags & DENY_SHADER_RESOURCE == 0
        && let Some(&(_, typeless)) = DEPTH_FORMATS.iter().find(|&&(f, _)| f == d.format)
    {
        d.format = typeless;
    }
    // The host has no sRGB unordered access: such textures are typeless,
    // their unordered access views plain UNORM.
    if d.flags & UNORDERED != 0 && SRGB.iter().any(|&(srgb, _)| srgb == d.format) {
        d.format = family(d.format);
    }
    d
}

/// A host texture like the title's: same description, in GPU memory,
/// without the console's layout and flags. With the formats outside its
/// family it is castable to (`crate::formatviews::casts_for`; `title`: the
/// title's own castable list, none for a texture that is never castable: one
/// made for views placed in memory). A title texture's is made through
/// `ID3D12Device10` in host layout `state` (the title's barriers name it,
/// `crate::barriers`), with that list where the host casts, and without it
/// (and none) where it does not or refuses it; one made for views placed in
/// memory is the layer's own, placed in a heap in legacy state `state`.
/// `at`: the address of a title's object at an address (0: none): one in
/// the alias pool is placed in the pool's heap where its host copies share
/// memory (`crate::poolheap`), else and otherwise committed.
fn host_texture(
    desc: &ResourceDesc,
    state: u32,
    clear: *const c_void,
    title: Option<&[u32]>,
    (at, object): (usize, usize),
    placed_bytes: Option<&mut u64>,
    native_depth: Option<[u32; 3]>,
) -> Option<(windows::Win32::Graphics::Direct3D12::ID3D12Resource, Box<[u32]>)> {
    // (The description it is made with: [`host_desc`].)
    use windows::Win32::Graphics::Direct3D12::*;
    if desc.dimension == BUFFER {
        return None;
    }
    let host = crate::host::host()?;
    let typeless = host_desc(desc, |_, _| false);
    let mut d = if title.is_some() { host_desc(desc, crate::formatviews::keeps_concrete) } else { typeless };
    if let Some([depth, ..]) = native_depth {
        d.format = depth;
        d.flags |= UNORDERED;
    }
    let half = title.is_some() && crate::ui_half::wanted_now(d.width, d.height, d.format, d.flags, d.mip_levels, at);
    if half {
        (d.width, d.height) = crate::ui_half::HALF;
    }
    const TARGET: u32 = 1;
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    // SAFETY: the descriptions have the same host layout and fields.
    let base = unsafe { std::ptr::from_ref(&d).cast::<D3D12_RESOURCE_DESC>().read() };
    let pool = if title.is_some() && at != 0 { crate::poolheap::texture(object, at, &base) } else { None };
    if desc.flags & DEPTH != 0 && desc.flags & UNORDERED != 0 {
        DEPTH_UNORDERED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    // The clear value names the format too: format, then color or depth
    // and stencil (5 words).
    let clear_value = (!clear.is_null()).then(|| {
        // SAFETY: the title passes a whole clear value.
        let mut value = unsafe { clear.cast::<[u32; 5]>().read_unaligned() };
        value[0] = pc_format(value[0]);
        if d.flags & (TARGET | UNORDERED) != 0 {
            value[0] = target_format(value[0]);
        }
        value
    });
    let in_alias_pool = at != 0 && crate::regions::pool_range_of(at).is_some();
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    // For `crate::host::note_texture`: a title's texture object, or one made
    // for a texture the title placed in memory itself.
    let what = if title.is_some() { "texture" } else { "placed texture" };
    let name = |t: &ID3D12Resource, flags: u32, castable: bool| {
        crate::host::name(t, || {
            format!(
                "texture {}x{} f{} flags {:#x}{}",
                d.width,
                d.height,
                d.format,
                flags,
                if castable { " castable" } else { "" }
            )
        });
    };
    // A texture the title placed ([`placed_host_texture_with`]): a piece of a
    // heap that stays (`crate::texheap`), not a committed texture of its
    // own, which the title's streaming would make by the thousand a second.
    let Some(title) = title else {
        let _zone = larp_tracy::zone!("host texture: placed in a heap");
        let state = if state == u32::MAX {
            crate::texheap::STATE_COMMON_LAYOUT
        } else {
            D3D12_RESOURCE_STATES(crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32)
        };
        let (texture, bytes) = crate::texheap::texture(host, (&raw const d).cast(), state)?;
        if let Some(out) = placed_bytes {
            *out = bytes;
        }
        name(&texture, d.flags, false);
        crate::host::note_texture(what, &texture);
        return Some((texture, Box::default()));
    };
    let device = host.device10()?;
    let mut casts = if let Some(required) = native_depth {
        // Keep explicit guest casts alongside the DSV, float/UNORM and UINT views.
        let mut formats = required.to_vec();
        for cast in title.iter().copied().map(pc_format) {
            if cast != 0 && cast != family(required[0]) && !formats.contains(&cast) {
                formats.push(cast);
            }
        }
        formats
    } else {
        crate::formatviews::casts_for(d.format, d.flags, d.sample_count, title)
    };
    if !casts.is_empty() && crate::formatviews::casting().is_none() {
        crate::formatviews::add(crate::formatviews::N::NoCap, 1);
        casts.clear();
    }
    // SAFETY: the description has the host layout (checked size, same
    // fields).
    let plain = unsafe { std::ptr::from_ref(&d).cast::<D3D12_RESOURCE_DESC>().read() };
    let desc1 = D3D12_RESOURCE_DESC1 {
        Dimension: plain.Dimension,
        Alignment: plain.Alignment,
        Width: plain.Width,
        Height: plain.Height,
        DepthOrArraySize: plain.DepthOrArraySize,
        MipLevels: plain.MipLevels,
        Format: plain.Format,
        SampleDesc: plain.SampleDesc,
        Layout: plain.Layout,
        Flags: plain.Flags,
        SamplerFeedbackMipRegion: D3D12_MIP_REGION::default(),
    };
    crate::placedrt::announce(host);
    let pooled = std::cell::Cell::new(false);
    let placed_rt = std::cell::Cell::new(false);
    // A committed read-only texture (no target, depth, or unordered flag) is
    // created not resident and handed to the paging queue (`crate::residency`,
    // `LARP_ASYNC_RESIDENT`), so creation never blocks the title thread on
    // synchronous WDDM paging.
    let heap_flags = std::cell::Cell::new(if d.flags & (TARGET | DEPTH | UNORDERED) == 0 {
        crate::residency::texture_heap_flag(&host.device)
    } else {
        D3D12_HEAP_FLAG_NONE
    });
    let make = |desc1_use: &D3D12_RESOURCE_DESC1,
                use_pool: bool,
                casts: &[u32]| {
        let formats: Vec<windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT> =
            casts.iter().map(|&f| windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(f as i32)).collect();
        let mut texture: Option<ID3D12Resource> = None;
        if use_pool
            && let Some(place) = &pool
        {
            let offset = match place {
                crate::poolheap::Where::Placed(_, offset) => *offset,
                crate::poolheap::Where::Tiled(..) => 0,
            };
            let made = match place {
                crate::poolheap::Where::Placed(pool_heap, offset) => {
                    let _zone = larp_tracy::zone!("host texture: CreatePlacedResource2");
                    // SAFETY: as the committed creation below, in a live heap at
                    // an offset of its layout's.
                    unsafe {
                        device.CreatePlacedResource2(
                            pool_heap,
                            *offset,
                            desc1_use,
                            D3D12_BARRIER_LAYOUT(state as i32),
                            clear_value.as_ref().map(|v| std::ptr::from_ref(v).cast()),
                            (!formats.is_empty()).then_some(formats.as_slice()),
                            &mut texture,
                        )
                    }
                }
                crate::poolheap::Where::Tiled(..) => {
                    let _zone = larp_tracy::zone!("host texture: CreateReservedResource2");
                    let reserved = crate::poolheap::reserved_desc(&plain);
                    unsafe {
                        device.CreateReservedResource2(
                            &reserved,
                            D3D12_BARRIER_LAYOUT(state as i32),
                            clear_value.as_ref().map(|v| std::ptr::from_ref(v).cast()),
                            None::<&ID3D12ProtectedResourceSession>,
                            (!formats.is_empty()).then_some(formats.as_slice()),
                            &mut texture,
                        )
                    }
                }
            };
            let held = |t: &ID3D12Resource| match place {
                crate::poolheap::Where::Placed(pool_heap, _) => crate::poolheap::hold(t, pool_heap),
                crate::poolheap::Where::Tiled(pool_heap, tiles) => crate::poolheap::map(t, pool_heap, tiles),
            };
            match (made, texture.take()) {
                (Ok(()), Some(t)) if held(&t) => {
                    pooled.set(true);
                    return Ok(Some(t));
                }
                (made, _) => {
                    crate::poolheap::refused();
                    static SAID: std::sync::Once = std::sync::Once::new();
                    SAID.call_once(|| {
                        tracing::warn!(
                            error = ?made.err(),
                            desc = ?d,
                            offset,
                            "a texture of the alias pool could not be placed in the pool's heap: committed instead (said \
                             once; counted)"
                        );
                    });
                }
            }
        }
        if heap_flags.get() == D3D12_HEAP_FLAG_NONE
            && let Some(t) =
                crate::placedrt::texture(host, device, desc1_use, state, clear_value.as_ref(), &formats, in_alias_pool)
        {
            placed_rt.set(true);
            return Ok(Some(t));
        }
        let _zone = larp_tracy::zone!("host texture: CreateCommittedResource3");
        // SAFETY: a description of the host's layout, a clear value of the
        // same (format, then color or depth and stencil), the formats as
        // many as given; the out pointer is ours.
        let mut committed = *desc1_use;
        if committed.Alignment == 0 && committed.Layout == D3D12_TEXTURE_LAYOUT_UNKNOWN && committed.SampleDesc.Count == 1 {
            committed.Flags = host.caps.committed_flags(committed.Flags);
        }
        let made = unsafe {
            device.CreateCommittedResource3(
                &heap,
                heap_flags.get(),
                &committed,
                D3D12_BARRIER_LAYOUT(state as i32),
                clear_value.as_ref().map(|v| std::ptr::from_ref(v).cast()),
                None::<&ID3D12ProtectedResourceSession>,
                (!formats.is_empty()).then_some(formats.as_slice()),
                &mut texture,
            )
        };
        made.map(|()| texture)
    };
    let mut desc1_use = desc1;
    let mut use_pool = true;
    let mut made = make(&desc1_use, use_pool, &casts);
    // A host that refuses a not-resident texture creates it resident, as before.
    if heap_flags.get() != D3D12_HEAP_FLAG_NONE && !matches!(made, Ok(Some(_))) {
        heap_flags.set(D3D12_HEAP_FLAG_NONE);
        made = make(&desc1_use, use_pool, &casts);
    }
    if native_depth.is_none() && !casts.is_empty() && !matches!(made, Ok(Some(_))) {
        crate::formatviews::add(crate::formatviews::N::Failed, 1);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                error = ?made.as_ref().err(),
                desc = ?d,
                ?casts,
                "format views: the host refused a castable texture; made without the list, its views in another \
                 format copied into (said once; counted)"
            );
        });
        casts.clear();
        use_pool = d.format == typeless.format;
        desc1_use.Format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(typeless.format as i32);
        made = make(&desc1_use, use_pool, &casts);
    }
    // Not resident: hand to the paging queue before publication; if refused,
    // recreate resident, as before.
    if heap_flags.get() != D3D12_HEAP_FLAG_NONE
        && !pooled.get()
        && let Ok(Some(t)) = &made
        && !crate::residency::enqueue(&host.device, t)
    {
        drop(made);
        heap_flags.set(D3D12_HEAP_FLAG_NONE);
        made = make(&desc1_use, use_pool, &casts);
    }
    // OS / D3D12 commit-refusal single retry (LARP_COMMIT_GIVE_BACK).
    if let Err(ref err) = made
        && crate::cardmem::commit::is_oom_hresult(err.code())
    {
        let est_bytes = footprint(&d).map_or(0, |f| f.size);
        let mut first = Some(err.clone());
        let retry = crate::cardmem::commit::retry_once_with(
            crate::cardmem::commit::give_back_on(),
            "host texture",
            est_bytes,
            |e: &windows::core::Error| crate::cardmem::commit::is_oom_hresult(e.code()),
            crate::cardmem::commit::reclaim_emergency,
            || {
                if let Some(e) = first.take() {
                    return Err(e);
                }
                match make(&desc1_use, use_pool, &casts) {
                    Ok(Some(t)) => Ok(t),
                    Ok(None) => Err(windows::core::Error::from(windows::Win32::Foundation::E_OUTOFMEMORY)),
                    Err(e) => Err(e),
                }
            },
        );
        if let Ok(t) = retry {
            made = Ok(Some(t));
        }
    }
    match made {
        Ok(Some(t)) => {
            // (One placed in the alias pool's heap is counted with the heap.)
            if !pooled.get() && !placed_rt.get() {
                crate::hostmem::committed(crate::hostmem::Pool::Textures, &heap, &t);
                if let Some(priority) = crate::residency::for_texture_flags(desc1_use.Flags.0 as u32) {
                    crate::residency::set_resource(&host.device, &t, priority);
                }
            }
            name(&t, desc1_use.Flags.0 as u32, !casts.is_empty());
            crate::host::note_texture(what, &t);
            if half {
                crate::ui_half::halved(&t);
            }
            Some((t, casts.into_boxed_slice()))
        }
        made => {
            tracing::warn!(error = ?made.err(), desc = ?d, layout = state, "no host texture");
            None
        }
    }
}

/// A texture's console memory and description; `None` for buffers and for
/// an object at a loaded handle, which has no memory.
pub(crate) fn texture_memory(this: This) -> Option<(*const u8, ResourceDesc)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension != BUFFER && !matches!(r.backing, Backing::Handle(_))).then(|| (r.data().cast_const(), r.desc))
}

/// A buffer's host memory and size; `None` for textures.
pub(crate) fn buffer_bytes(this: This) -> Option<(*mut u8, u64)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension == BUFFER).then(|| (r.data(), r.desc.width))
}

impl Resource {
    fn data(&self) -> *mut u8 {
        match self.backing {
            Backing::Committed(ref memory) => memory.ptr.as_ptr(),
            // SAFETY: placement checked the range lies inside the heap.
            Backing::Placed { heap, offset } => unsafe {
                (*heap.cast::<Heap>())
                    .memory
                    .ptr
                    .as_ptr()
                    .add(offset as usize)
            },
            Backing::Address(at) => at,
            // Not memory: what the object's GPU address answers.
            Backing::Handle(handle) => handle as *mut u8,
        }
    }
}

fn resource<'a>(this: This) -> &'a Resource {
    // SAFETY: called from resource methods only.
    unsafe { &*this.cast::<Resource>() }
}

// The creation methods' own arguments, passed on.
#[allow(clippy::too_many_arguments)]
fn hand_out_resource(
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    state: u32,
    clear: *const c_void,
    casts: &[u32],
    iid: *const Iid,
    out: *mut This,
    census_placed: bool,
) -> HRESULT {
    let mut resource = new_resource(desc, heap, heap_flags, backing, state, clear, casts);
    // Mark census membership before the resource can be found and hosted.
    resource.host.census_placed = census_placed;
    if crate::perf_flags::m6_de_uma() {
        crate::m6_host::retail::created_at(
            std::ptr::from_ref::<Resource>(&resource) as usize,
            resource.data() as usize,
            usize::try_from(desc.width).unwrap_or(0),
            match resource.backing {
                // SAFETY: the placed resource retains its owning heap.
                Backing::Placed { heap, .. } => unsafe { (*heap.cast::<Heap>()).memory.address() as usize },
                _ => resource.data() as usize,
            },
            matches!(resource.backing, Backing::Committed(_)) && desc.dimension == BUFFER,
        );
    }
    // The host copy waits for the texture's first use ([`Hosted`]).
    if desc.dimension != BUFFER {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        textures().insert(at);
        if !fills(&desc) {
            let _changing = crate::pc_bindless::watch::evicting(resource.data() as u64);
            TARGETS_AT
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(resource.data() as u64, at);
            object_changed(resource.data() as u64);
        }
    }
    // A buffer at a piece's address (`crate::pieces`) is no title buffer:
    // binds there are the piece's buffer's.
    if desc.dimension == BUFFER && !crate::pieces::holds(resource.data() as u64, desc.width) {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        crate::shadow::register(at, resource.data() as u64, desc.width);
    }
    object::hand_out(RESOURCE, resource, iid, &RESOURCE_IIDS, out)
}

/// A resource of the layer's, not yet in any table and not handed out.
fn new_resource(
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    layout: u32,
    clear: *const c_void,
    casts: &[u32],
) -> Box<Resource> {
    Box::new(Resource {
        object: Object::new(&RESOURCE_FUNCTIONS),
        desc,
        heap,
        heap_flags,
        backing,
        host: Hosted {
            made_fixed: std::sync::OnceLock::new(),
            made_trimmable: std::sync::RwLock::new(None),
            making: std::sync::Mutex::new(()),
            used: std::sync::atomic::AtomicU64::new(crate::host::moment()),
            trimmed: std::sync::atomic::AtomicU64::new(0),
            back: std::sync::atomic::AtomicBool::new(false),
            layout,
            // SAFETY: the title passes a whole clear value (the format,
            // then color or depth and stencil: 5 words) or null.
            clear: (!clear.is_null()).then(|| unsafe { clear.cast::<[u32; 5]>().read_unaligned() }),
            refused: std::sync::atomic::AtomicBool::new(false),
            placed: std::sync::atomic::AtomicBool::new(false),
            census_placed: false,
            evented: std::sync::atomic::AtomicBool::new(false),
            host_written: std::sync::atomic::AtomicBool::new(false),
            locked: std::sync::atomic::AtomicBool::new(false),
            casts: casts.into(),
        },
    })
}

fn placed_made_bytes(host: &HostTexture, twin: Option<&Twin>) -> u64 {
    host.bytes + twin.map_or(0, |t| t.colour.bytes + t.plane_if_made().map_or(0, |p| p.bytes))
}

impl Drop for Resource {
    fn drop(&mut self) {
        if crate::perf_flags::m6_de_uma() {
            crate::m6_host::retail::destroyed(std::ptr::from_ref::<Resource>(self) as usize);
        }
        // Out of the table of textures first: whoever looks at the ones in
        // it does so under its lock.
        if self.desc.dimension != BUFFER {
            textures().remove(&(std::ptr::from_ref::<Resource>(self) as usize));
            crate::texevents::object_released(std::ptr::from_ref::<Resource>(self).cast());
            if !fills(&self.desc) {
                let at = self.data() as u64;
                let mut targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
                if targets.get(&at) == Some(&(std::ptr::from_ref::<Resource>(self) as usize)) {
                    let _changing = crate::pc_bindless::watch::evicting(at);
                    targets.remove(&at);
                    object_changed(at);
                }
            }
            // One the title created at an address ([`ADDRESSED`]; those
            // `texture_at` makes are marked placed).
            if let Backing::Address(at) = self.backing
                && self.desc.dimension != BUFFER
                && !self.host.placed.load(std::sync::atomic::Ordering::Relaxed)
            {
                let this = std::ptr::from_ref::<Resource>(self) as usize;
                let mut addressed = ADDRESSED.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(objects) = addressed.get_mut(&(at as u64)).filter(|objects| objects.contains(&this)) {
                    let _changing = crate::pc_bindless::watch::evicting(at as u64);
                    objects.retain(|&o| o != this);
                    if objects.is_empty() {
                        addressed.remove(&(at as u64));
                    }
                    object_changed(at as u64);
                }
            }
        }
        crate::texture::forget(std::ptr::from_ref::<Resource>(self) as usize);
        crate::descriptor::forget(std::ptr::from_ref::<Resource>(self) as usize);
        let made = self.host.take_made();
        if self.host.census_placed
            && let Some((host, twin)) = made.as_ref()
        {
            PLACED_TEXTURE_BYTES.fetch_sub(placed_made_bytes(host, twin.as_deref()), std::sync::atomic::Ordering::Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        if made
            .as_ref()
            .is_some_and(|(h, _)| std::sync::Arc::strong_count(h) > 1)
        {
            // Before lists held their textures, this freed a texture that
            // lists not yet run still named (a GPU page fault). (A staged
            // view of the texture not yet let go holds it too,
            // `crate::descriptor::stage`'s `Kept::texture`.)
            static OUTLIVED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = OUTLIVED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::debug!(
                    n,
                    desc = ?self.desc,
                    "a title texture was released while a list not yet reset, or a staged view not yet let go, \
                     holds its host copy"
                );
            }
        }
        // A running submission may still read the host copy (and a depth
        // texture's colour twin).
        if let Some((host, twin)) = made {
            crate::host::retire_release(host.bytes as usize, host);
            if let Some(twin) = twin {
                crate::host::retire_release(0, twin);
            }
        }
        if let Backing::Address(at) = self.backing {
            crate::poolheap::gone(std::ptr::from_ref::<Resource>(self) as usize, at as usize);
        }
        crate::copyback::buffers::forget(std::ptr::from_ref::<Resource>(self) as usize);
        if self.desc.dimension == BUFFER {
            crate::shadow::unregister(
                std::ptr::from_ref::<Resource>(self) as usize,
                self.data() as u64,
            );
        }
        // The title's last Release of an object at a loaded handle: the
        // object names the handle no longer (its host copy, the handle's
        // texture, was retired above with the lists that hold it).
        if let Backing::Handle(handle) = self.backing {
            crate::mips::object_gone(handle);
        }
    }
}

#[cfg(test)]
#[inline(never)]
pub(crate) fn committed_for_paging_test() -> This {
    let desc = ResourceDesc {
        dimension: 3, alignment: 0, width: 16, height: 16, depth_or_array_size: 1,
        mip_levels: 1, format: 28, sample_count: 1, sample_quality: 0, layout: 0, flags: 0,
    };
    let heap = HeapProperties { kind: 1, cpu_pages: 0, pool: 0, creation_nodes: 1, visible_nodes: 1 };
    let mut this = std::ptr::null();
    let hr = create_committed(
        std::ptr::null(), &heap, 0, &desc, 0, std::ptr::null(), &RESOURCE_IIDS[0], &mut this,
    );
    assert_eq!(hr, S_OK);
    this
}

#[cfg(test)]
#[inline(never)]
pub(crate) fn addressed_for_paging_test(address: u64, words: &[u32; 14]) -> This {
    let desc = unsafe { words.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    let desc = ResourceDesc1::from_desc(desc);
    let mut this = std::ptr::null();
    let hr = create_at_address(
        crate::device::device(), address, &desc, 0, std::ptr::null(), &RESOURCE_IIDS[0], &mut this,
    );
    assert_eq!(hr, S_OK);
    this
}

#[cfg(test)]
pub(crate) fn texture_at_address_for_test(address: u64, format: u32, flags: u32, size: [u32; 2]) -> This {
    let desc = ResourceDesc {
        dimension: 3, alignment: 0, width: u64::from(size[0]), height: size[1], depth_or_array_size: 1,
        mip_levels: 1, format, sample_count: 1, sample_quality: 0, layout: 0, flags,
    };
    let mut this = std::ptr::null();
    let hr = create_at_address_impl(
        std::ptr::null(), address, &ResourceDesc1::from_desc(desc), 0, std::ptr::null(), &RESOURCE_IIDS[0], &mut this, false,
    );
    assert_eq!(hr, S_OK);
    this
}

#[cfg(all(test, feature = "runtime-shader-compiler"))]
pub(crate) fn owned_uav_for_test(
    address: u64, texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource, rest: u32,
) -> This {
    let desc = unsafe { texture.GetDesc() };
    let this = texture_at_address_for_test(address, desc.Format.0 as u32, desc.Flags.0 as u32, [desc.Width as u32, desc.Height]);
    let copy = std::sync::Arc::new(HostTexture::own(texture, rest));
    assert!(resource(this).host.set_made(false, (copy, None)));
    this
}

#[cfg(test)]
pub(crate) fn placed_view_for_test(address: u64, format: u32, size: [u32; 2]) -> This {
    texture_at(address, &[3, 0, 0, 0, size[0], 0, size[1], 0x10001, format, 1, 0, 0, 0, 0]).expect("a placed view")
}

#[cfg(test)]
#[inline(never)]
pub(crate) fn release_paging_test_texture(this: This) {
    assert_eq!(resource_release(this), 0);
}

pub(crate) extern "system" fn create_committed(
    _: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    committed(heap, heap_flags, desc, crate::barriers::state_layout(state), clear, &[], iid, out)
}

/// [`create_committed`] with the title's castable formats (`casts`), a
/// texture in `layout` (a `D3D12_BARRIER_LAYOUT`).
#[allow(clippy::too_many_arguments)] // the method's own arguments
fn committed(
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    layout: u32,
    clear: *const c_void,
    casts: &[u32],
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes both descriptions (null is tolerated).
    let (Some(&heap), Some(&desc)) = (unsafe { (heap.as_ref(), desc.as_ref()) }) else {
        return E_INVALIDARG;
    };
    let Some(info) = footprint(&desc) else {
        tracing::warn!(?desc, "no size for this resource");
        return E_INVALIDARG;
    };
    tracing::trace!(
        dimension = desc.dimension,
        size = info.size,
        heap = heap.kind,
        "committed resource"
    );
    let memory = match Memory::for_resource(info, heap.kind) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    let made = hand_out_resource(
        desc,
        heap,
        heap_flags,
        Backing::Committed(memory),
        layout,
        clear,
        casts,
        iid,
        out,
        false,
    );
    if made == S_OK {
        // SAFETY: on success the title's out pointer holds the resource.
        evented_from_creation(unsafe { out.read() }, Creation::Committed);
    }
    made
}

/// Device method 0x3f8, inferred from the title's calls
/// (title+0x193e1b4: its back buffers, heap flag "allow display"): the
/// committed resource creation of the enhanced-barrier interfaces,
/// `(heap, heap flags, desc1, initial layout, clear value, protected
/// session, castable format count, castable formats, iid, out)`. The host
/// copy starts in the common state, as layouts are not tracked. The
/// castable formats are kept for the host copy (`crate::formatviews`;
/// the title's calls read pass none: counted, the first said).
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn create_committed3(
    _: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc1,
    layout: u32,
    clear: *const c_void,
    _protected: This,
    castable_count: u32,
    castable: *const u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let desc = if desc.is_null() {
        None
    } else {
        // SAFETY: when non-null, the title passes a readable 64-byte `D3D12_RESOURCE_DESC1`.
        let desc1 = unsafe { desc.read_unaligned() };
        if desc1.is_sampler_feedback() {
            tracing::warn!(?desc1, "sampler feedback resources are not supported");
            if !out.is_null() {
                // SAFETY: checked non-null; the title passes room for a pointer.
                unsafe { out.write(std::ptr::null()) };
            }
            return E_NOTIMPL;
        }
        Some(desc1.as_desc())
    };
    let casts: &[u32] = if castable_count == 0 || castable.is_null() {
        &[]
    } else {
        // SAFETY: the title passes `castable_count` formats.
        unsafe { std::slice::from_raw_parts(castable, castable_count as usize) }
    };
    if !casts.is_empty() {
        crate::formatviews::add(crate::formatviews::N::TitleLists, 1);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::debug!(
                ?desc,
                ?casts,
                "format views: the title made a committed resource with a castable list (said once; counted)"
            );
        });
    }
    let desc_ptr = desc.as_ref().map_or(std::ptr::null(), std::ptr::from_ref);
    committed(heap, heap_flags, desc_ptr, layout, clear, casts, iid, out)
}

/// Device method 0x428, one of the `ID3D12Device9` to `ID3D12Device11`
/// additions. From the title's call: a resource at a virtual
/// address the title mapped itself, `(address, desc1, initial barrier
/// layout, clear value, iid, out)`, as `CreatePlacedResourceX` with
/// enhanced barriers. GPU addresses are CPU addresses, so the resource is
/// a view of that memory. `D3D12_RESOURCE_DESC1` starts like the plain
/// description; `DXGI_FORMAT_SAMPLER_FEEDBACK_*` descriptors are rejected at
/// every [`ResourceDesc1`] entry point (`E_NOTIMPL` / `u64::MAX`), so
/// `SamplerFeedbackMipRegion` is never discarded on sampler-feedback
/// resources.
pub(crate) extern "system" fn create_at_address(
    this: This,
    address: u64,
    desc: *const ResourceDesc1,
    layout: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    create_at_address_impl(this, address, desc, layout, clear, iid, out, false)
}

#[allow(clippy::too_many_arguments)]
fn create_at_address_impl(
    this: This,
    address: u64,
    desc: *const ResourceDesc1,
    layout: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
    census_placed: bool,
) -> HRESULT {
    if desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: `desc` is non-null; the title passes a readable 64-byte `D3D12_RESOURCE_DESC1`.
    let desc1 = unsafe { desc.read_unaligned() };
    if desc1.is_sampler_feedback() {
        tracing::warn!(?desc1, "sampler feedback resources are not supported");
        if !out.is_null() {
            // SAFETY: checked non-null; the title passes room for a pointer.
            unsafe { out.write(std::ptr::null()) };
        }
        return E_NOTIMPL;
    }
    // Read raw words from the caller's `D3D12_RESOURCE_DESC1` pointer before
    // `as_desc()` constructs a Rust `ResourceDesc` with uninitialized padding.
    // SAFETY: `desc` is non-null; the title passes a readable 64-byte `D3D12_RESOURCE_DESC1`.
    let (words, desc) = (unsafe { desc1_words(desc) }, desc1.as_desc());
    if address == 0 {
        return E_INVALIDARG;
    }
    if crate::mips::is_handle(address) {
        return at_handle(address, desc, &words, layout, clear, iid, out);
    }
    // A texture object of the title's in the streaming arena: in a
    // resource's chunk, where a loaded texture's object is at its handle,
    // it is counted (`crate::mips::arena_texture`).
    if !this.is_null() && desc.dimension != BUFFER && crate::pager::in_arena(address as usize, 1) {
        crate::mips::arena_texture(address, false, &words);
    }
    tracing::trace!(
        address = format_args!("{address:#x}"),
        dimension = desc.dimension,
        width = desc.width,
        layout,
        "resource at an address"
    );
    const DEFAULT: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 1,
        visible_nodes: 1,
    };
    let made = hand_out_resource(
        desc,
        DEFAULT,
        0,
        Backing::Address(address as *mut u8),
        layout,
        clear,
        &[],
        iid,
        out,
        census_placed,
    );
    // A member of the alias pool, if it lies there (`crate::poolheap`):
    // with its host copy's description, a buffer's as
    // `crate::shadow` makes the copy of memory the GPU owns.
    if made == S_OK && !this.is_null() && !out.is_null() {
        // SAFETY: on success the title's out pointer holds the resource.
        let object = unsafe { out.read() } as usize;
        if desc.dimension == BUFFER {
            let size = desc.width.next_multiple_of(1 << 16);
            crate::poolheap::member(
                object,
                address as usize,
                (address + desc.width) as usize,
                crate::poolheap::buffer_desc(size),
                Box::default(),
            );
        } else if let Some(title) = footprint(&desc) {
            let d = host_desc(&desc, crate::formatviews::keeps_concrete);
            // SAFETY: the description has the host layout (as in
            // `host_texture`).
            let plain = unsafe { std::ptr::from_ref(&d).cast::<windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC>().read() };
            // (The title gives an object at an address no castable list.)
            let casts = if crate::formatviews::casting().is_some() {
                crate::formatviews::casts_for(d.format, d.flags, d.sample_count, &[])
            } else {
                Vec::new()
            };
            crate::poolheap::member(object, address as usize, (address + title.size) as usize, plain, casts.into_boxed_slice());
        }
    }
    // The title's own texture objects at addresses (not those `texture_at`
    // makes, which pass no device): placed views of their memory are
    // theirs ([`object_at`]).
    if made == S_OK && !this.is_null() && desc.dimension != BUFFER {
        // SAFETY: on success the title's out pointer holds the resource.
        let object = unsafe { out.read() } as usize;
        let _changing = crate::pc_bindless::watch::evicting(address);
        ADDRESSED.lock().unwrap_or_else(|e| e.into_inner()).entry(address).or_default().push(object);
        object_changed(address);
        evented_from_creation(object as This, Creation::Address);
    }
    made
}

/// [`create_at_address`] at a handle (`crate::mips`).
///
/// A mip handle: the title's `tex_create_d3d_resource` asks for an object
/// at the texture's memory for a class that is always in place. Such a
/// texture has no resource object, like every other mip texture: the
/// title's paths to one test for it. Success, with none.
///
/// A loaded handle: a resource object whose host copy is the handle's own
/// texture, so the title's lists use it (copies, barriers, the states its
/// uses need) as any object's. It has no memory: nothing reads or uploads
/// one for it ([`texture_memory`] has none; it counts as written by the
/// host, so no sweep takes it), and its GPU address is the
/// handle. The handle's texture is the layer's own
/// ([`HostTexture::rest`]): the title's barriers of the object are not
/// passed to it, and it is in its resting state when any list that names
/// it runs (its upload's drain goes ahead of every list of the submission
/// that first could; `crate::mips` counts a layout that writes).
fn at_handle(
    handle: u64,
    desc: ResourceDesc,
    words: &[u32; 14],
    layout: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let (texture, rest) = match crate::mips::object_asked(handle, words, layout) {
        crate::mips::AtHandle::Mip => {
            if !out.is_null() {
                // SAFETY: the title's out pointer.
                unsafe { out.write(std::ptr::null()) };
            }
            return S_OK;
        }
        crate::mips::AtHandle::Refused => return E_OUTOFMEMORY,
        crate::mips::AtHandle::Loaded(texture, rest) => (texture, rest),
    };
    const COMMON: u32 = 0;
    const DEFAULT: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 1,
        visible_nodes: 1,
    };
    let resource = new_resource(desc, DEFAULT, 0, Backing::Handle(handle), COMMON, clear, &[]);
    let host = std::sync::Arc::new(HostTexture::at_handle(texture, rest));
    let _ = resource.host.set_made(fills(&resource.desc), (host, None));
    resource.host.host_written.store(true, std::sync::atomic::Ordering::Relaxed);
    // (Refused, the object is dropped here, and names the handle no more.)
    object::hand_out(RESOURCE, resource, iid, &RESOURCE_IIDS, out)
}

/// Texture objects the title created at an address of its own
/// ([`create_at_address`]), by address while they live. A texture leaves
/// the table before it is freed.
static ADDRESSED: std::sync::Mutex<std::collections::BTreeMap<u64, Vec<usize>>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// A title texture whose memory starts at an address ([`textures_at`]).
pub(crate) struct AtAddress {
    /// The resource (an object the title created there, or one
    /// [`texture_at`] made for placed views there); a key only once the
    /// lock that found it is let go.
    pub(crate) resource: This,
    /// Made by [`texture_at`] for placed views (else the title's object).
    pub(crate) placed: bool,
    pub(crate) desc: ResourceDesc,
    /// Its host copy if one is made (asking is not a use).
    pub(crate) host: Option<std::sync::Arc<HostTexture>>,
}

/// The textures the title fills ([`fills`]) whose memory starts at
/// `address`: those it created there itself and those placed views there
/// are shown through ([`texture_at`], one per description). For the video
/// planes' write-back (`crate::texevents`): draws sample a plane through a
/// view the title placed at its address, so through the second kind.
pub(crate) fn textures_at(address: u64) -> Vec<AtAddress> {
    let at = |this: This, placed: bool| {
        let r = resource(this);
        let host = r.host.get_made(fills(&r.desc)).map(|(h, _)| h);
        AtAddress { resource: this, placed, desc: r.desc, host }
    };
    let placed = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner()).pins_at(address);
    let mut found: Vec<AtAddress> = placed.iter().map(|pin| at(pin.this(), true)).collect();
    drop(placed);
    // Under the table's lock: a texture leaves it before it is freed.
    let addressed = ADDRESSED.lock().unwrap_or_else(|e| e.into_inner());
    found.extend(addressed.get(&address).into_iter().flatten().map(|&r| at(r as This, false)));
    drop(addressed);
    found.retain(|t| fills(&t.desc));
    found
}

/// What title texture object has its memory at `address`, if any: one the
/// title created there ([`create_at_address`]), or one the host writes
/// (target, depth, unordered access) wherever its memory is. A placed view
/// of such memory shows that object's contents, whose events are the
/// object's (`crate::texevents`).
pub(crate) fn object_at(address: u64) -> Option<ObjectAt> {
    if TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner()).contains_key(&address) {
        return Some(ObjectAt::HostWritten);
    }
    ADDRESSED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains_key(&address)
        .then_some(ObjectAt::Created)
}

/// Diagnostics: what is known of the textures whose memory starts at
/// `address` (and of `viewed`, the resource a slot's view names): the
/// title's objects there, a texture the host writes there, the textures
/// made for placed views there; each with its description, how it came to
/// be, whether its contents come from the title's events and its host copy
/// is fed, whether the host wrote it, and its maps and unmaps.
#[cfg(feature = "diagnostics")]
pub(crate) fn describe_at(address: u64, viewed: Option<This>) -> String {
    use std::fmt::Write;
    let one = |this: This| {
        let r = resource(this);
        let d = &r.desc;
        // (Not asked through `hosted`: looking is no use.)
        let fed = r.host.get_made(fills(&r.desc)).map(|(h, _)| h.fed());
        let host = match fed {
            None => "none",
            Some(true) => "fed",
            Some(false) => "not fed",
        };
        format!(
            "{this:?} {}x{}x{} format {} levels {} flags {:#x} ({}; {}), contents {}, host copy {host}, the host wrote \
             it {}, {}",
            d.width,
            d.height,
            d.depth_or_array_size,
            d.format,
            d.mip_levels,
            d.flags,
            creation(this).name(),
            if fills(d) { "the title fills it" } else { "the host writes it" },
            if evented(this) { "from the title's events" } else { "not from the title's events" },
            crate::texture::host_wrote(this as usize),
            crate::texevents::seen(this),
        )
    };
    let mut out = String::new();
    let _ = write!(
        out,
        "{}",
        match object_at(address) {
            Some(ObjectAt::Created) => "the title's object lies there",
            Some(ObjectAt::HostWritten) => "a texture the host writes lies there",
            None => "no texture object lies there",
        }
    );
    // The viewed texture and the title's objects under their tables' locks
    // (a texture leaves them before it is freed); the textures for placed
    // views are kept for the run.
    if let Some(v) = viewed {
        let all = textures();
        if all.contains(&(v as usize)) {
            let _ = write!(out, "; the slot's view names {}", one(v));
        }
    }
    {
        let addressed = ADDRESSED.lock().unwrap_or_else(|e| e.into_inner());
        for &o in addressed.get(&address).into_iter().flatten().filter(|&&o| Some(o as This) != viewed) {
            let _ = write!(out, "; object {}", one(o as This));
        }
    }
    let placed = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner()).pins_at(address);
    for p in placed.iter().map(PlacedPin::this).filter(|&p| Some(p) != viewed) {
        let _ = write!(out, "; for placed views {}", one(p));
    }
    out
}

/// What [`object_at`] says for `address` may be another answer from now
/// on (with the title's texture events, and with `crate::formatviews`: a
/// view there in another format may be a view of another texture, or of
/// none): a staged view of a placed texture there
/// (`crate::descriptor::stage`) is made again at its next use.
fn object_changed(address: u64) {
    let _changing = crate::pc_bindless::watch::evicting(address);
    crate::descriptor::stage::placed_texture_changed(address);
}

/// The kind of texture object [`object_at`] found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ObjectAt {
    /// One the host writes.
    HostWritten,
    /// One the title created at that address.
    Created,
}

/// `desc` (resource description words, of a texture of `mips` levels)
/// with its levels from `first` on as the whole texture: width and height
/// halved `first` times (at least 1), `first` fewer levels.
pub(crate) fn placed_desc_from(desc: &[u32; 14], first: u32, mips: u32) -> [u32; 14] {
    // SAFETY: 56 bytes in the description's layout.
    let mut d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    d.width = (d.width >> first.min(63)).max(1);
    d.height = (d.height >> first.min(31)).max(1);
    d.mip_levels = mips.saturating_sub(first).clamp(1, u32::from(u16::MAX)) as u16;
    let mut out = [0u32; 14];
    // SAFETY: as above, into 56 bytes.
    unsafe { out.as_mut_ptr().cast::<ResourceDesc>().write_unaligned(d) };
    out
}

/// The console layout of plane 0 of a texture with the resource
/// description `desc` (words); `None` for a buffer or a description the
/// layout library does not know.
pub(crate) fn placed_layout(desc: &[u32; 14]) -> Option<texture::Layout> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    let t = texture_layout(&d)?;
    Some(t.planes.first()?.layout.clone())
}

/// The description [`placed_host_texture_with`] makes the host texture of
/// `desc` (words) with; `None` for a buffer's. The host texture's
/// subresources and their footprints follow from it alone.
pub(crate) fn placed_host_desc(desc: &[u32; 14]) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    let d = host_desc(&d, |_, _| false);
    // SAFETY: the description has the host layout (checked size, same
    // fields).
    Some(unsafe { std::ptr::from_ref(&d).cast::<windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC>().read() })
}

/// A host texture for a texture the title placed in memory, with the
/// resource description `desc` (words), made in the copy destination state.
#[cfg(test)]
pub(crate) fn title_texture_for_test(desc: &[u32; 14]) -> Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    host_texture(&d, 0, std::ptr::null(), Some(&[]), (0, 0), None, None).map(|(texture, _)| texture)
}

#[cfg(test)]
pub(crate) fn placed_host_texture(
    desc: &[u32; 14],
) -> Option<(windows::Win32::Graphics::Direct3D12::ID3D12Resource, u64)> {
    placed_host_texture_with(desc, false)
}

pub(crate) fn placed_host_texture_with(
    desc: &[u32; 14],
    common_layout: bool,
) -> Option<(windows::Win32::Graphics::Direct3D12::ID3D12Resource, u64)> {
    const COPY_DEST: u32 = 0x400;
    const COMMON_LAYOUT: u32 = u32::MAX;
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    let mut bytes = 0;
    let state = if common_layout { COMMON_LAYOUT } else { COPY_DEST };
    let (texture, _) = host_texture(&d, state, std::ptr::null(), None, (0, 0), Some(&mut bytes), None)?;
    Some((texture, bytes))
}

/// Textures the title placed in its own memory and views without a
/// resource object (device 0x230, the title's streamed and
/// interface textures), by address and description: a resource at that
/// address, made the first time a draw reads one.
static PLACED_TEXTURES: std::sync::Mutex<PlacedTable> = std::sync::Mutex::new(PlacedTable::new());
static PLACED_TEXTURE_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PLACED_TEXTURE_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PLACED_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PLACED_REMAPS: std::sync::Mutex<Vec<(u64, u64)>> = std::sync::Mutex::new(Vec::new());
static PLACED_RELEASES: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

const PLACED_IDLE_FRAMES: u64 = 300;
const PLACED_REMAPPED_IDLE_FRAMES: u64 = 8;
const PLACED_PRESSURE_IDLE_FRAMES: u64 = 60;
const PLACED_PRESSURE_CAP: usize = 4_096;
const PLACED_SWEEP_FRAMES: u64 = 8;
const PLACED_REMAPS_MOST: usize = 4_096;
const PLACED_RELEASES_PER_SWEEP: usize = 128;

pub(crate) struct PlacedEntry {
    this: usize,
    address: u64,
    bytes: u64,
    last_used: std::sync::atomic::AtomicU64,
    remapped: std::sync::atomic::AtomicBool,
    pins: std::sync::atomic::AtomicU32,
}

impl PlacedEntry {
    fn new(this: usize, address: u64, bytes: u64, now: u64) -> Self {
        Self {
            this,
            address,
            bytes,
            last_used: std::sync::atomic::AtomicU64::new(now),
            remapped: std::sync::atomic::AtomicBool::new(false),
            pins: std::sync::atomic::AtomicU32::new(0),
        }
    }

    fn touch(&self, now: u64) {
        use std::sync::atomic::Ordering::SeqCst;
        if self.last_used.load(SeqCst) < now {
            self.last_used.store(now, SeqCst);
        }
    }

    fn idle_limit(&self, count: usize) -> u64 {
        if self.remapped.load(std::sync::atomic::Ordering::SeqCst) {
            PLACED_REMAPPED_IDLE_FRAMES
        } else if count > PLACED_PRESSURE_CAP {
            PLACED_PRESSURE_IDLE_FRAMES
        } else {
            PLACED_IDLE_FRAMES
        }
    }

    fn evictable(&self, now: u64, count: usize) -> bool {
        use std::sync::atomic::Ordering::SeqCst;
        self.pins.load(SeqCst) == 0 && now.saturating_sub(self.last_used.load(SeqCst)) > self.idle_limit(count)
    }

    fn overlaps(&self, start: u64, end: u64) -> bool {
        self.address < end && start < self.address.saturating_add(self.bytes.max(1))
    }
}

pub(crate) struct PlacedPin(std::sync::Arc<PlacedEntry>);

impl PlacedPin {
    fn hold(entry: &std::sync::Arc<PlacedEntry>) -> Self {
        entry.pins.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Self(entry.clone())
    }

    pub(crate) fn this(&self) -> This {
        self.0.this as This
    }
}

impl Drop for PlacedPin {
    fn drop(&mut self) {
        self.0.touch(crate::frame::current());
        self.0.pins.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

pub(crate) struct PlacedTable {
    by_key: std::collections::BTreeMap<(u64, [u32; 14]), std::sync::Arc<PlacedEntry>>,
    by_this: std::collections::BTreeMap<usize, std::sync::Arc<PlacedEntry>>,
    widest: u64,
}

impl PlacedTable {
    const fn new() -> Self {
        Self {
            by_key: std::collections::BTreeMap::new(),
            by_this: std::collections::BTreeMap::new(),
            widest: 0,
        }
    }

    fn insert(&mut self, key: (u64, [u32; 14]), entry: std::sync::Arc<PlacedEntry>) {
        self.widest = self.widest.max(entry.bytes);
        self.by_this.insert(entry.this, entry.clone());
        self.by_key.insert(key, entry);
    }

    fn get(&self, key: &(u64, [u32; 14]), now: u64) -> Option<&std::sync::Arc<PlacedEntry>> {
        let entry = self.by_key.get(key)?;
        entry.touch(now);
        Some(entry)
    }

    fn at(&self, address: u64) -> impl Iterator<Item = &std::sync::Arc<PlacedEntry>> {
        self.by_key.range((address, [0; 14])..=(address, [u32::MAX; 14])).map(|(_, e)| e)
    }

    fn pins_at(&self, address: u64) -> Vec<PlacedPin> {
        self.at(address).map(PlacedPin::hold).collect()
    }

    fn pin(&self, this: usize) -> Option<PlacedPin> {
        self.by_this.get(&this).map(PlacedPin::hold)
    }

    fn mark_remapped(&self, start: u64, end: u64) -> usize {
        if start >= end {
            return 0;
        }
        let from = start.saturating_sub(self.widest);
        let mut marked = 0;
        for (_, entry) in self.by_key.range((from, [0; 14])..(end, [0; 14])) {
            if entry.overlaps(start, end) && !entry.remapped.swap(true, std::sync::atomic::Ordering::SeqCst) {
                marked += 1;
            }
        }
        marked
    }

    fn evict_idle(&mut self, now: u64, epoch: &std::sync::atomic::AtomicU64) -> Vec<std::sync::Arc<PlacedEntry>> {
        let count = self.by_key.len();
        let candidates: Vec<(u64, [u32; 14])> =
            self.by_key.iter().filter(|(_, e)| e.evictable(now, count)).map(|(k, _)| *k).collect();
        if candidates.is_empty() {
            return Vec::new();
        }
        let _evicting: Vec<_> =
            candidates.iter().map(|&(address, _)| crate::pc_bindless::watch::evicting(address)).collect();
        epoch.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let mut gone = Vec::with_capacity(candidates.len());
        for key in candidates {
            if !self.by_key.get(&key).is_some_and(|e| e.evictable(now, count)) {
                continue;
            }
            if let Some(entry) = self.by_key.remove(&key) {
                self.by_this.remove(&entry.this);
                gone.push(entry);
            }
        }
        gone
    }
}

fn parse_placed_evict(raw: Option<&str>) -> bool {
    !raw.map(str::trim).is_some_and(|v| {
        v.eq_ignore_ascii_case("0")
            || v.eq_ignore_ascii_case("off")
            || v.eq_ignore_ascii_case("false")
            || v.eq_ignore_ascii_case("no")
    })
}

fn placed_evict_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_placed_evict(std::env::var("LARP_PLACED_TEX_EVICT").ok().as_deref());
        if !on {
            tracing::info!("resource: LARP_PLACED_TEX_EVICT=0, idle placed textures are kept");
        }
        on
    })
}

pub(crate) fn placed_left(start: u64, end: u64) {
    if start >= end {
        return;
    }
    let mut remaps = PLACED_REMAPS.lock().unwrap_or_else(|e| e.into_inner());
    if remaps.len() < PLACED_REMAPS_MOST {
        remaps.push((start, end));
    }
}

pub(crate) fn pin_placed(this: This) -> Option<PlacedPin> {
    if this.is_null() {
        return None;
    }
    PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner()).pin(this as usize)
}

struct PlacedRelease(usize, &'static std::sync::Mutex<Vec<usize>>);

impl Drop for PlacedRelease {
    fn drop(&mut self) {
        self.1.lock().unwrap_or_else(|e| e.into_inner()).push(self.0);
    }
}

fn release_evicted() {
    for this in take_releases(&PLACED_RELEASES, PLACED_RELEASES_PER_SWEEP) {
        resource_release(this as This);
    }
}

fn take_releases(queue: &std::sync::Mutex<Vec<usize>>, most: usize) -> Vec<usize> {
    let mut queue = queue.lock().unwrap_or_else(|e| e.into_inner());
    let rest = queue.len().saturating_sub(most);
    let mut ready = queue.split_off(0);
    queue.extend(ready.drain(most.min(ready.len())..));
    debug_assert_eq!(queue.len(), rest);
    ready
}

fn sweep_placed_table(
    table: &std::sync::Mutex<PlacedTable>,
    remaps: &std::sync::Mutex<Vec<(u64, u64)>>,
    count: &std::sync::atomic::AtomicU64,
    epoch: &std::sync::atomic::AtomicU64,
    now: u64,
) -> Vec<std::sync::Arc<PlacedEntry>> {
    let remaps = std::mem::take(&mut *remaps.lock().unwrap_or_else(|e| e.into_inner()));
    let mut table = table.lock().unwrap_or_else(|e| e.into_inner());
    for (start, end) in remaps {
        table.mark_remapped(start, end);
    }
    let gone = table.evict_idle(now, epoch);
    if !gone.is_empty() {
        count.fetch_sub(gone.len() as u64, std::sync::atomic::Ordering::Relaxed);
    }
    gone
}

#[cfg(test)]
pub(crate) fn evict_idle_placed_for_test() -> usize {
    let now = crate::frame::current() + PLACED_IDLE_FRAMES + 1;
    let gone = sweep_placed_table(&PLACED_TEXTURES, &PLACED_REMAPS, &PLACED_TEXTURE_COUNT, &PLACED_EPOCH, now);
    for entry in &gone {
        resource_release(entry.this as This);
    }
    gone.len()
}

pub(crate) fn sweep_placed() {
    static SWEPT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    use std::sync::atomic::Ordering::Relaxed;
    release_evicted();
    let frame = crate::frame::current();
    let last = SWEPT.load(Relaxed);
    if frame < last + PLACED_SWEEP_FRAMES || SWEPT.compare_exchange(last, frame, Relaxed, Relaxed).is_err() {
        return;
    }
    if !placed_evict_on() {
        PLACED_REMAPS.lock().unwrap_or_else(|e| e.into_inner()).clear();
        return;
    }
    let gone = sweep_placed_table(&PLACED_TEXTURES, &PLACED_REMAPS, &PLACED_TEXTURE_COUNT, &PLACED_EPOCH, frame);
    if gone.is_empty() {
        return;
    }
    let evicted = gone.len();
    for entry in gone {
        crate::descriptor::stage::retire_after_lists(Box::new(PlacedRelease(entry.this, &PLACED_RELEASES)));
    }
    tracing::debug!(evicted, "resource: idle placed textures released behind the lists that may name them");
}

/// The placed textures asked for with filler words set, as asked
/// (address and description): for [`PLACED_TWINS`]. Diagnostics builds
/// only: the filler is whatever the title's stack held, so the set has an
/// entry for every value it ever saw there and none ever leaves it, and
/// only the memory line reads the count.
#[cfg(feature = "diagnostics")]
static PLACED_RAW: std::sync::Mutex<std::collections::BTreeSet<(u64, [u32; 14])>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

/// Placed textures asked for a second time with other filler words in
/// their description: each was a second resource and host copy before the
/// filler was left out of the key ([`texture_at`]).
#[cfg(feature = "diagnostics")]
static PLACED_TWINS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// See [`PLACED_TWINS`]. Read by the memory line (`crate::copystat`).
#[cfg(feature = "diagnostics")]
pub(crate) fn placed_filler_twins() -> u64 {
    PLACED_TWINS.load(std::sync::atomic::Ordering::Relaxed)
}

/// The bytes of title memory a texture with the resource description
/// `desc` (as words) takes where the title placed it; `None` for a buffer
/// and for a description without a size.
pub(crate) fn placed_bytes(desc: &[u32; 14]) -> Option<u64> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    footprint(&d).map(|f| f.size)
}

/// Normalizes a placed resource description for keying: words 1 and 13 are
/// struct padding (after `dimension`, and at the end) where the title leaves
/// uninitialized stack values, so two views of the same texture can differ
/// only there.
pub(crate) fn placed_desc_key(desc: &[u32; 14]) -> [u32; 14] {
    let mut key = *desc;
    key[1] = 0;
    key[13] = 0;
    key
}

/// The bytes of title memory the mips from `first` on of a texture with the
/// resource description `desc` take where the title placed it. A title that
/// streams textures describes every mip of them and has memory for the ones
/// it streamed in, which a view of it shows: the title puts the
/// next texture right behind a 1024x1024 one of which 128x128 is there.
/// (Taken for as long as its description, such a texture lay over its
/// neighbours: 109,638 views were taken for stale in 8 minutes and showed
/// nothing from then on, and 700 KB were read for the 12 KB there.)
pub(crate) fn placed_bytes_from(desc: &[u32; 14], first: u32) -> Option<u64> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if first == 0 || d.dimension == BUFFER {
        return placed_bytes(desc);
    }
    let whole = placed_bytes(desc)?;
    let Some(t) = texture_layout(&d).filter(|t| t.planes.len() == 1) else {
        return Some(whole);
    };
    let bytes = t.planes[0].layout.bytes_from(first);
    Some(bytes.next_multiple_of(t.alignment.max(1)).min(whole))
}

/// The first mip a placed texture's view shows. Every view kind with
/// levels has it in the same word (2D, 2D array, 3D, cube, cube array), and
/// the title's rewrite after a mip swap (`desc_rewrite_texture_srv_mip_range`
/// 0x144ECC510) writes it into each: a 2D array view also for a texture of
/// one slice (its flag at +69 bit 7).
pub(crate) fn first_mip(view: &[u32]) -> u32 {
    const TEXTURE_2D: u32 = 4;
    const TEXTURE_2D_ARRAY: u32 = 5;
    const TEXTURE_3D: u32 = 8;
    const TEXTURE_CUBE: u32 = 9;
    const TEXTURE_CUBE_ARRAY: u32 = 10;
    match *view {
        [_, TEXTURE_2D | TEXTURE_2D_ARRAY | TEXTURE_3D | TEXTURE_CUBE | TEXTURE_CUBE_ARRAY, _, _, first, ..] => {
            first.min(15)
        }
        _ => 0,
    }
}

fn parse_texture_at_cache(raw: Option<&str>) -> bool {
    raw.map(str::trim).is_some_and(|v| {
        v.eq_ignore_ascii_case("1")
            || v.eq_ignore_ascii_case("on")
            || v.eq_ignore_ascii_case("true")
            || v.eq_ignore_ascii_case("yes")
    })
}

/// Opt-in per-thread cache for [`texture_at`] (`LARP_TEXTURE_AT_CACHE`, default
/// off / `0`; `1`/`on`/`true`/`yes` enables).
fn texture_at_cache_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_texture_at_cache(std::env::var("LARP_TEXTURE_AT_CACHE").ok().as_deref());
        if on {
            tracing::info!("resource: LARP_TEXTURE_AT_CACHE=1, per-thread texture_at cache enabled");
        }
        on
    })
}

/// Maximum entries kept per thread in [`TextureAtCache`] before clearing.
const TEXTURE_AT_TLS_MAX: usize = 16_384;

struct TextureAtCache {
    entries: crate::host::FastMap<(u64, [u32; 14]), std::sync::Arc<PlacedEntry>>,
    epoch: u64,
    max: usize,
}

impl TextureAtCache {
    fn new(max: usize) -> Self {
        Self { entries: crate::host::FastMap::default(), epoch: 0, max }
    }

    fn get_or_insert_with(
        &mut self,
        address: u64,
        key: [u32; 14],
        now: u64,
        epoch: &std::sync::atomic::AtomicU64,
        lookup: impl FnOnce(u64, &[u32; 14]) -> Option<std::sync::Arc<PlacedEntry>>,
    ) -> Option<usize> {
        use std::sync::atomic::Ordering::SeqCst;
        if let Some(entry) = self.entries.get(&(address, key)) {
            entry.touch(now);
            if epoch.load(SeqCst) == self.epoch {
                return Some(entry.this);
            }
        }
        let seen = epoch.load(SeqCst);
        if seen != self.epoch {
            self.entries.clear();
            self.epoch = seen;
        }
        let entry = lookup(address, &key)?;
        if self.entries.len() >= self.max {
            self.entries.clear();
        }
        let this = entry.this;
        self.entries.insert((address, key), entry);
        Some(this)
    }
}

/// The resource for a texture placed at `address` with the resource
/// description `desc` (as words), made on first use.
///
pub(crate) fn texture_at(address: u64, desc: &[u32; 14]) -> Option<This> {
    #[cfg(feature = "diagnostics")]
    let raw = *desc;
    let key = placed_desc_key(desc);
    // How many resources the filler alone would have added (a count for
    // the log: `placed_filler_twins`).
    #[cfg(feature = "diagnostics")]
    if raw != key {
        let mut seen = PLACED_RAW.lock().unwrap_or_else(|e| e.into_inner());
        if seen.insert((address, raw)) {
            let others = seen.range((address, [0; 14])..=(address, [u32::MAX; 14])).filter(|(_, r)| {
                let mut blank = *r;
                blank[1] = 0;
                blank[13] = 0;
                blank == key
            });
            if others.count() > 1 {
                PLACED_TWINS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }
    let now = crate::frame::current();
    if !texture_at_cache_on() {
        return placed_entry(address, &key, now).map(|e| e.this as This);
    }
    thread_local! {
        static SEEN: std::cell::RefCell<TextureAtCache> =
            std::cell::RefCell::new(TextureAtCache::new(TEXTURE_AT_TLS_MAX));
    }
    SEEN.with(|s| {
        s.borrow_mut()
            .get_or_insert_with(address, key, now, &PLACED_EPOCH, |a, k| placed_entry(a, k, now))
            .map(|r| r as This)
    })
}

fn placed_entry(address: u64, desc: &[u32; 14], now: u64) -> Option<std::sync::Arc<PlacedEntry>> {
    let mut map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(entry) = map.get(&(address, *desc), now) {
        return Some(entry.clone());
    }
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    let d1 = ResourceDesc1::from_desc(d);
    let mut out = std::ptr::null();
    let made = create_at_address_impl(
        std::ptr::null(),
        address,
        &d1,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
        true,
    );
    if made != S_OK {
        return None;
    }
    let entry = std::sync::Arc::new(PlacedEntry::new(out as usize, address, footprint(&d).map_or(1, |f| f.size), now));
    map.insert((address, *desc), entry.clone());
    PLACED_TEXTURE_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    crate::texture::placed_in_host_written(address, desc);
    resource(out)
        .host
        .placed
        .store(true, std::sync::atomic::Ordering::Relaxed);
    // Views placed at the memory of the title's own object there show what
    // that object's events put there: so does this texture's host copy.
    if fills(&d) {
        let covered = ADDRESSED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&address)
            .into_iter()
            .flatten()
            .any(|&o| evented(o as This) && footprint(&resource(o as This).desc).is_some_and(|f| within(out, f.size)));
        if covered {
            resource(out).host.evented.store(true, std::sync::atomic::Ordering::Relaxed);
            crate::texevents::object_created(out, Creation::PlacedView);
        }
    }
    Some(entry)
}

pub(crate) extern "system" fn create_placed(
    _: This,
    heap: This,
    offset: u64,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if heap.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes one of our heaps.
    let h = unsafe { &*heap.cast::<Heap>() };
    let fits = footprint(&desc).is_some_and(|info| {
        offset.is_multiple_of(info.alignment)
            && offset
                .checked_add(info.size)
                .is_some_and(|end| end <= h.desc.size)
    });
    if !fits {
        tracing::warn!(
            ?desc,
            offset,
            heap = h.desc.size,
            "placed resource does not fit"
        );
        return E_INVALIDARG;
    }
    object::add_ref(heap);
    let backing = Backing::Placed { heap, offset };
    let made = hand_out_resource(
        desc,
        h.desc.properties,
        h.desc.flags,
        backing,
        crate::barriers::state_layout(state),
        clear,
        &[],
        iid,
        out,
        false,
    );
    if made == S_OK {
        // SAFETY: on success the title's out pointer holds the resource.
        evented_from_creation(unsafe { out.read() }, Creation::Heap);
    }
    made
}

extern "system" fn resource_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        RESOURCE,
        iid,
        object::is(iid, &RESOURCE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn resource_release(this: This) -> u32 {
    object::release_boxed_quarantined::<Resource>(this)
}
/// Memory is always mapped (subresources are not told apart yet); a null
/// `out` only asks for residency.
extern "system" fn map(this: This, _sub: u32, read: *const c_void, out: *mut *mut u8) -> HRESULT {
    // An object at a loaded handle has no memory: the title's use of the
    // pointer faults at the instruction that names the reader (said here
    // first, counted).
    if let Backing::Handle(handle) = resource(this).backing {
        crate::mips::object_mapped(handle);
        if !out.is_null() {
            // SAFETY: checked non-null; the title passes room for a pointer.
            unsafe { out.write(handle as *mut u8) };
        }
        return S_OK;
    }
    if !out.is_null() {
        if crate::perf_flags::m6_de_uma() {
            crate::m6_host::retail::mapped(this as usize);
        }
        // A buffer at a piece's address (`crate::pieces`): its system copy.
        let data = resource(this).data();
        let data = if resource(this).desc.dimension == BUFFER && crate::pieces::holds(data as u64, 1) {
            crate::pieces::readable(data as u64, resource(this).desc.width, crate::pieces::Reader::Map) as *mut u8
        } else {
            data
        };
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(data) };
        // A texture's map opens (its Unmap is the event, `crate::texevents`).
        if resource(this).desc.dimension != BUFFER {
            crate::texevents::object_mapped(this);
        }
        // A read lock of a texture the GPU writes: answered with its
        // readback buffer (`crate::copyback::mapped`).
        if resource(this).desc.dimension != BUFFER
            && let Some(buffer) = crate::copyback::mapped(this, read, out)
        {
            // SAFETY: as above.
            unsafe { out.write(buffer) };
        }
    }
    S_OK
}
/// A texture's Unmap after a lock that may have written it is the title's
/// statement that its memory holds new contents (`crate::texevents`); the
/// written range is not used (the title passes none for textures).
extern "system" fn unmap(this: This, _sub: u32, _written: *const c_void) {
    if resource(this).desc.dimension != BUFFER && !matches!(resource(this).backing, Backing::Handle(_)) {
        crate::texevents::object_unmapped(this);
    }
}
extern "system" fn resource_desc(this: This, out: *mut ResourceDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(resource(this).desc) };
    }
}
/// Device method `GetCustomHeapProperties`, returning its struct through a
/// hidden first argument: what a standard heap type is as a custom heap.
/// Memory is unified and cache-coherent (as the architecture query says),
/// so every type is in pool L0, default heaps are not CPU-visible and the
/// others are write-back.
pub(crate) extern "system" fn custom_heap_properties(
    out: *mut HeapProperties,
    _: This,
    nodes: u32,
    kind: u32,
) -> *mut HeapProperties {
    const CUSTOM: u32 = 4;
    const NOT_AVAILABLE: u32 = 1;
    const WRITE_BACK: u32 = 3;
    const L0: u32 = 1;
    let nodes = nodes.max(1);
    let cpu_pages = match kind {
        1 => NOT_AVAILABLE,
        2 | 3 => WRITE_BACK,
        _ => 0,
    };
    let properties = HeapProperties {
        kind: CUSTOM,
        cpu_pages,
        pool: if cpu_pages == 0 { 0 } else { L0 },
        creation_nodes: nodes,
        visible_nodes: nodes,
    };
    // SAFETY: the title passes room for the result (null is tolerated).
    if let Some(out) = unsafe { out.as_mut() } {
        *out = properties;
    }
    out
}

extern "system" fn gpu_address(this: This) -> u64 {
    let r = resource(this);
    // (An object at a loaded handle answers with the handle: no title code
    // left standing asks a loaded texture's object for it, and one not found
    // faults on the value.)
    let at = r.data() as u64;
    // The console's GPU addresses fit in 40 bits; its ray-tracing builder
    // refuses others (diagnostics: which memory breaks that).
    #[cfg(feature = "diagnostics")]
    if at >> 40 != 0 && !matches!(r.backing, Backing::Handle(_)) {
        static ONCE: [std::sync::Once; 2] = [std::sync::Once::new(), std::sync::Once::new()];
        let backing = match r.backing {
            Backing::Committed(ref m) => format!("committed, attributes {:?}", m.attributes),
            Backing::Placed { offset, .. } => format!("placed in a heap at {offset:#x}"),
            Backing::Address(_) => "at a title address".into(),
            Backing::Handle(_) => "at a loaded handle".into(),
        };
        ONCE[usize::from(r.desc.dimension == BUFFER)].call_once(|| {
            tracing::warn!(address = format_args!("{at:#x}"), backing, desc = ?r.desc, "a GPU address above 40 bits")
        });
    }
    at
}
extern "system" fn heap_properties(
    this: This,
    properties: *mut HeapProperties,
    flags: *mut u32,
) -> HRESULT {
    let r = resource(this);
    // SAFETY: either pointer may be null; otherwise the title passes room.
    unsafe {
        if let Some(p) = properties.as_mut() {
            *p = r.heap;
        }
        if let Some(f) = flags.as_mut() {
            *f = r.heap_flags;
        }
    }
    S_OK
}

/// IUnknown 3, object 4, device child 1, heap 1.
static HEAP_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<HEAP, 24>());
    f[0] = heap_query as *const ();
    f[2] = heap_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = heap_desc as *const (); // 0x40
    Table(f)
};

/// IUnknown 3, object 4, device child 1, resource 10 (7 as on PC, then 3
/// console ones).
static RESOURCE_FUNCTIONS: Table<32> = {
    let mut f = object::d3d12_object(object::missing_table::<RESOURCE, 32>());
    f[0] = resource_query as *const ();
    f[2] = resource_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = map as *const (); // 0x40
    f[9] = unmap as *const (); // 0x48
    f[10] = resource_desc as *const (); // 0x50
    f[11] = gpu_address as *const (); // 0x58
    f[14] = heap_properties as *const (); // 0x70
    Table(f)
};

#[cfg(test)]
mod texture_at_cache_tests {
    use super::*;

    #[test]
    fn texture_at_cache_defaults_off_and_honors_enable_values() {
        assert!(!parse_texture_at_cache(None));
        assert!(!parse_texture_at_cache(Some("")));
        assert!(!parse_texture_at_cache(Some("0")));
        assert!(!parse_texture_at_cache(Some("off")));
        assert!(!parse_texture_at_cache(Some("FALSE")));
        assert!(!parse_texture_at_cache(Some(" no ")));
        assert!(!parse_texture_at_cache(Some("invalid")));

        assert!(parse_texture_at_cache(Some("1")));
        assert!(parse_texture_at_cache(Some("on")));
        assert!(parse_texture_at_cache(Some("TRUE")));
        assert!(parse_texture_at_cache(Some(" yes ")));
    }

    fn entry(this: usize) -> std::sync::Arc<PlacedEntry> {
        std::sync::Arc::new(PlacedEntry::new(this, 0x1000, 0x100, 0))
    }

    #[test]
    fn texture_at_tls_cache_hits_canonical_key_skips_none_and_bounds_size() {
        let epoch = std::sync::atomic::AtomicU64::new(0);
        let mut cache = TextureAtCache::new(2);
        let mut raw_a = [0u32; 14];
        raw_a[0] = 3;
        raw_a[1] = 0xDEAD_BEEF;
        raw_a[13] = 0xCAFE_BABE;
        let mut raw_a_other_filler = raw_a;
        raw_a_other_filler[1] = 0x1111_2222;
        raw_a_other_filler[13] = 0x3333_4444;
        let key_a = placed_desc_key(&raw_a);
        assert_eq!(key_a, placed_desc_key(&raw_a_other_filler));

        let mut key_b = key_a;
        key_b[2] = 1024;
        let mut key_c = key_a;
        key_c[2] = 2048;

        let mut misses = 0u32;
        assert_eq!(
            cache.get_or_insert_with(0x1000, key_a, 1, &epoch, |_, _| {
                misses += 1;
                Some(entry(0xA001))
            }),
            Some(0xA001)
        );
        assert_eq!(misses, 1);

        assert_eq!(
            cache.get_or_insert_with(0x1000, placed_desc_key(&raw_a_other_filler), 1, &epoch, |_, _| {
                misses += 1;
                Some(entry(0xBAD0))
            }),
            Some(0xA001)
        );
        assert_eq!(misses, 1);

        assert_eq!(
            cache.get_or_insert_with(0x2000, key_a, 1, &epoch, |_, _| {
                misses += 1;
                None
            }),
            None
        );
        assert_eq!(
            cache.get_or_insert_with(0x2000, key_a, 1, &epoch, |_, _| {
                misses += 1;
                None
            }),
            None
        );
        assert_eq!(misses, 3);

        assert_eq!(
            cache.get_or_insert_with(0x1000, key_b, 1, &epoch, |_, _| {
                misses += 1;
                Some(entry(0xB002))
            }),
            Some(0xB002)
        );
        assert_eq!(cache.entries.len(), 2);
        assert_eq!(
            cache.get_or_insert_with(0x1000, key_c, 1, &epoch, |_, _| {
                misses += 1;
                Some(entry(0xC003))
            }),
            Some(0xC003)
        );
        assert_eq!(cache.entries.len(), 1);
        assert_eq!(misses, 5);
    }

    #[test]
    fn texture_at_tls_cache_drops_every_entry_when_the_placed_epoch_moves() {
        let epoch = std::sync::atomic::AtomicU64::new(0);
        let mut cache = TextureAtCache::new(16);
        let key = [7u32; 14];
        let first = entry(0xA001);
        assert_eq!(cache.get_or_insert_with(0x1000, key, 5, &epoch, |_, _| Some(first.clone())), Some(0xA001));
        assert_eq!(cache.get_or_insert_with(0x2000, key, 5, &epoch, |_, _| Some(entry(0xA002))), Some(0xA002));
        assert_eq!(cache.get_or_insert_with(0x1000, key, 9, &epoch, |_, _| panic!("a hit")), Some(0xA001));
        assert_eq!(first.last_used.load(std::sync::atomic::Ordering::SeqCst), 9);

        epoch.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let mut looked = 0;
        assert_eq!(
            cache.get_or_insert_with(0x1000, key, 10, &epoch, |_, _| {
                looked += 1;
                Some(entry(0xB001))
            }),
            Some(0xB001)
        );
        assert_eq!(looked, 1);
        assert_eq!(cache.entries.len(), 1, "the stale entry at 0x2000 went with the epoch");
        assert_eq!(cache.get_or_insert_with(0x2000, key, 10, &epoch, |_, _| None), None);
    }
}

#[cfg(test)]
mod host_desc_tests {
    use super::*;

    const TARGET: u32 = 1;
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    const DENY_SHADER_RESOURCE: u32 = 8;

    fn made(format: u32, flags: u32, casts: bool) -> (u32, u32) {
        let desc = ResourceDesc {
            dimension: 3, alignment: 0, width: 64, height: 64, depth_or_array_size: 1, mip_levels: 1, format,
            sample_count: 1, sample_quality: 0, layout: 0, flags,
        };
        let host = host_desc(&desc, |f, flags| casts && crate::formatviews::own_family_casts(f, flags).is_some());
        (host.format, host.flags)
    }

    #[test]
    fn single_plane_depth_and_srgb_storage_keep_their_formats_where_the_host_casts() {
        for (format, typeless) in [(40, 39), (55, 53)] {
            assert_eq!(made(format, DEPTH, true), (format, DEPTH));
            assert_eq!(made(format, DEPTH | UNORDERED, true), (format, DEPTH));
            assert_eq!(made(format, DEPTH, false), (typeless, DEPTH));
            assert_eq!(made(format, DEPTH | DENY_SHADER_RESOURCE, true), (format, DEPTH | DENY_SHADER_RESOURCE));
        }
        for (format, typeless) in [(29, 27), (91, 90)] {
            for flags in [UNORDERED, TARGET | UNORDERED] {
                assert_eq!(made(format, flags, true), (format, flags));
                assert_eq!(made(format, flags, false), (typeless, flags));
            }
            assert_eq!(made(format, TARGET, true), (format, TARGET));
        }
    }

    #[test]
    fn planar_depth_stays_typeless_where_the_host_casts() {
        for (format, typeless) in [(20, 19), (45, 44)] {
            assert_eq!(made(format, DEPTH, true), (typeless, DEPTH));
        }
    }
}

#[cfg(test)]
mod placed_evict_tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering::SeqCst};

    fn key(address: u64, n: u32) -> (u64, [u32; 14]) {
        let mut desc = [0u32; 14];
        desc[2] = n;
        (address, desc)
    }

    fn table_of(entries: &[(u64, u64, u64)]) -> PlacedTable {
        let mut table = PlacedTable::new();
        for (n, &(address, bytes, used)) in entries.iter().enumerate() {
            table.insert(key(address, n as u32), Arc::new(PlacedEntry::new(0x1_0000 + n, address, bytes, used)));
        }
        table
    }

    fn evicted(table: &mut PlacedTable, now: u64) -> Vec<usize> {
        let epoch = AtomicU64::new(0);
        let mut gone: Vec<usize> = table.evict_idle(now, &epoch).iter().map(|e| e.this).collect();
        gone.sort_unstable();
        gone
    }

    #[test]
    fn kill_switch_is_on_by_default_and_off_only_for_the_off_words() {
        assert!(parse_placed_evict(None));
        assert!(parse_placed_evict(Some("")));
        assert!(parse_placed_evict(Some("1")));
        assert!(parse_placed_evict(Some("on")));
        assert!(parse_placed_evict(Some("garbage")));
        assert!(!parse_placed_evict(Some("0")));
        assert!(!parse_placed_evict(Some(" OFF ")));
        assert!(!parse_placed_evict(Some("False")));
        assert!(!parse_placed_evict(Some("no")));
    }

    #[test]
    fn idle_limit_is_300_frames_and_exactly_300_stays() {
        let mut table = table_of(&[(0x1000, 0x100, 100)]);
        assert!(evicted(&mut table, 400).is_empty());
        assert_eq!(evicted(&mut table, 401), vec![0x1_0000]);
        assert!(table.by_key.is_empty() && table.by_this.is_empty());
    }

    #[test]
    fn remapped_entries_go_after_8_idle_frames() {
        let mut table = table_of(&[(0x1000, 0x100, 100), (0x9000, 0x100, 100)]);
        assert_eq!(table.mark_remapped(0x1080, 0x1081), 1);
        assert_eq!(table.mark_remapped(0x1080, 0x1081), 0, "marked once");
        assert!(evicted(&mut table, 108).is_empty());
        assert_eq!(evicted(&mut table, 109), vec![0x1_0000]);
        assert_eq!(table.by_key.len(), 1);
    }

    #[test]
    fn a_remap_marks_only_overlapping_entries_including_one_that_starts_lower() {
        let table = table_of(&[(0x1000, 0x2000, 0), (0x3000, 0x100, 0), (0x4000, 0x100, 0)]);
        assert_eq!(table.mark_remapped(0x2800, 0x3001), 2);
        let marked: Vec<u64> =
            table.by_key.values().filter(|e| e.remapped.load(SeqCst)).map(|e| e.address).collect();
        assert_eq!(marked, vec![0x1000, 0x3000]);
        assert_eq!(table.mark_remapped(0x5000, 0x5000), 0);
    }

    #[test]
    fn past_the_pressure_cap_idle_entries_go_after_60_frames() {
        let entries: Vec<(u64, u64, u64)> =
            (0..=PLACED_PRESSURE_CAP as u64).map(|n| (0x10_0000 + n * 0x1000, 0x100, 1_000)).collect();
        let mut table = table_of(&entries);
        assert!(evicted(&mut table, 1_060).is_empty());
        assert_eq!(evicted(&mut table, 1_061).len(), PLACED_PRESSURE_CAP + 1);

        let mut table = table_of(&entries[..PLACED_PRESSURE_CAP]);
        assert!(evicted(&mut table, 1_061).is_empty(), "at the cap the 300-frame limit holds");
    }

    #[test]
    fn a_pin_holds_its_entry_and_its_drop_touches_it() {
        let mut table = table_of(&[(0x1000, 0x100, 0)]);
        let pin = table.pin(0x1_0000).expect("pinned");
        assert_eq!(pin.this() as usize, 0x1_0000);
        assert!(evicted(&mut table, 1_000).is_empty());
        let entry = table.by_this[&0x1_0000].clone();
        drop(pin);
        assert_eq!(entry.pins.load(SeqCst), 0);
        assert_eq!(entry.last_used.load(SeqCst), crate::frame::current());
        let pins = table.pins_at(0x1000);
        assert_eq!(pins.len(), 1);
        assert!(evicted(&mut table, crate::frame::current() + 1_000).is_empty());
        drop(pins);
        assert_eq!(evicted(&mut table, crate::frame::current() + 1_000), vec![0x1_0000]);
        assert!(table.pin(0x1_0000).is_none());
    }

    #[test]
    fn a_lookup_touches_and_keeps_an_entry() {
        let mut table = table_of(&[(0x1000, 0x100, 0)]);
        assert!(table.get(&key(0x1000, 0), 500).is_some());
        assert!(evicted(&mut table, 800).is_empty());
        assert_eq!(evicted(&mut table, 801), vec![0x1_0000]);
    }

    #[test]
    fn eviction_moves_the_epoch_once_and_a_quiet_sweep_does_not() {
        let mut table = table_of(&[(0x1000, 0x100, 0), (0x2000, 0x100, 0)]);
        let epoch = AtomicU64::new(3);
        assert!(table.evict_idle(10, &epoch).is_empty());
        assert_eq!(epoch.load(SeqCst), 3);
        assert_eq!(table.evict_idle(1_000, &epoch).len(), 2);
        assert_eq!(epoch.load(SeqCst), 4);
    }

    #[test]
    fn a_sweep_marks_queued_remaps_and_lowers_the_count_under_the_lock() {
        let table = std::sync::Mutex::new(table_of(&[(0x7000, 0x100, 100), (0x8000, 0x100, 100)]));
        let remaps = std::sync::Mutex::new(vec![(0x7010, 0x7020)]);
        let count = AtomicU64::new(2);
        let epoch = AtomicU64::new(0);
        let gone = sweep_placed_table(&table, &remaps, &count, &epoch, 109);
        assert_eq!(gone.iter().map(|e| e.this).collect::<Vec<_>>(), vec![0x1_0000]);
        assert!(remaps.lock().unwrap().is_empty());
        assert_eq!(count.load(SeqCst), 1);
        assert_eq!(epoch.load(SeqCst), 1);
        assert!(sweep_placed_table(&table, &remaps, &count, &epoch, 300).is_empty());
        assert_eq!(count.load(SeqCst), 1);
    }

    #[test]
    fn an_evicted_texture_is_queued_for_release_when_its_retirement_ends() {
        static QUEUE: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
        let release = PlacedRelease(0xA0, &QUEUE);
        assert!(QUEUE.lock().unwrap().is_empty());
        drop(release);
        drop(PlacedRelease(0xB0, &QUEUE));
        assert_eq!(*QUEUE.lock().unwrap(), vec![0xA0, 0xB0]);
    }

    #[test]
    fn a_sweep_releases_at_most_its_share_oldest_first_and_carries_the_rest() {
        static QUEUE: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
        QUEUE.lock().unwrap().extend(1..=300);
        assert_eq!(take_releases(&QUEUE, PLACED_RELEASES_PER_SWEEP), (1..=128).collect::<Vec<_>>());
        assert_eq!(*QUEUE.lock().unwrap(), (129..=300).collect::<Vec<_>>());
        assert_eq!(take_releases(&QUEUE, PLACED_RELEASES_PER_SWEEP), (129..=256).collect::<Vec<_>>());
        assert_eq!(take_releases(&QUEUE, PLACED_RELEASES_PER_SWEEP), (257..=300).collect::<Vec<_>>());
        assert!(QUEUE.lock().unwrap().is_empty());
        assert!(take_releases(&QUEUE, PLACED_RELEASES_PER_SWEEP).is_empty());
    }

    #[test]
    fn an_eviction_ends_its_own_address_and_no_neighbour_or_far_page() {
        use crate::pc_bindless::placed::{MadePlaced, PlacedCell};
        use crate::pc_bindless::watch::Watched;
        let address = 0x7_0005_0000u64;
        let others = [address + 0x100, address + (1 << 16), address - (1 << 16), address + (4 << 20), address + (256 << 20)];
        let slot = |at: u64| {
            let made = MadePlaced::default();
            made.store(PlacedCell::at(at).stamp());
            (at, made, Watched::placed(at).unwrap())
        };
        let own = slot(address);
        let kept = others.map(slot);
        let mut table = PlacedTable::new();
        table.insert((address, [9; 14]), std::sync::Arc::new(PlacedEntry::new(0xC0, address, 64, 0)));
        let epoch = std::sync::atomic::AtomicU64::new(0);
        assert_eq!(table.evict_idle(1_000, &epoch).len(), 1);
        assert!(!own.1.stands(address) && !own.2.stands());
        for (at, made, watched) in &kept {
            assert!(made.stands(*at) && watched.stands(), "{at:#x} is not {address:#x}");
        }
    }

    #[test]
    fn every_texture_made_or_released_at_an_address_ends_what_was_resolved_there() {
        use crate::pc_bindless::watch;
        const R32_UINT: u32 = 42;
        const UNORDERED: u32 = 4;
        watch::open(1);
        let memory = Memory::zeroed(1 << 16, 1 << 16).unwrap();
        let address = memory.address() as u64;
        let ends_views = |what: &str, change: &mut dyn FnMut()| {
            let watched = watch::Watched::placed(address).expect("nothing is being evicted");
            let slot = crate::pc_bindless::placed::MadePlaced::default();
            slot.store(crate::pc_bindless::placed::PlacedCell::at(address).stamp());
            assert!(slot.stands(address));
            change();
            assert!(!watched.stands(), "{what}: bindless views");
            assert!(!slot.stands(address), "{what}: descriptor slots");
        };
        let desc = ResourceDesc1::from_desc(ResourceDesc {
            dimension: 3, alignment: 0, width: 16, height: 16, depth_or_array_size: 1, mip_levels: 1,
            format: R32_UINT, sample_count: 1, sample_quality: 0, layout: 0, flags: UNORDERED,
        });
        let title_device: This = std::ptr::dangling();
        let make = || {
            let mut made = std::ptr::null();
            let clear = std::ptr::null();
            let hr = super::create_at_address_impl(title_device, address, &desc, 0, clear, &RESOURCE_IIDS[0], &mut made, false);
            assert_eq!(hr, S_OK);
            made
        };
        let release = super::release_paging_test_texture;
        for older_first in [true, false] {
            let mut pair = [std::ptr::null(); 2];
            ends_views("the first is made", &mut || pair[0] = make());
            ends_views("the second is made", &mut || pair[1] = make());
            if older_first {
                pair.reverse();
            }
            ends_views("one of two is released", &mut || release(pair[1]));
            ends_views("the last is released", &mut || release(pair[0]));
        }
    }

    #[test]
    fn a_pin_and_an_absent_pin_are_one_word() {
        assert_eq!(std::mem::size_of::<PlacedPin>(), std::mem::size_of::<usize>());
        assert_eq!(std::mem::size_of::<Option<PlacedPin>>(), std::mem::size_of::<usize>());
    }
}

#[cfg(test)]
mod resource_desc1_tests {
    use core::mem::{align_of, offset_of, size_of};
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_MIP_REGION, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DESC1,
        D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        D3D12_TEXTURE_LAYOUT_UNKNOWN,
    };
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_SAMPLER_FEEDBACK_MIN_MIP_OPAQUE,
        DXGI_FORMAT_SAMPLER_FEEDBACK_MIP_REGION_USED_OPAQUE, DXGI_SAMPLE_DESC,
    };

    use super::*;

    fn plain(d: &D3D12_RESOURCE_DESC1) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: d.Dimension,
            Alignment: d.Alignment,
            Width: d.Width,
            Height: d.Height,
            DepthOrArraySize: d.DepthOrArraySize,
            MipLevels: d.MipLevels,
            Format: d.Format,
            SampleDesc: d.SampleDesc,
            Layout: d.Layout,
            Flags: d.Flags,
        }
    }

    #[test]
    fn resource_desc1_matches_d3d12_abi_layout_and_allocation_info2_stride() {
        assert_eq!(size_of::<ResourceDesc>(), size_of::<D3D12_RESOURCE_DESC>());
        assert_eq!(size_of::<D3D12_RESOURCE_DESC>(), 56);
        assert_eq!(size_of::<D3D12_RESOURCE_DESC1>(), 64);
        assert_eq!(size_of::<ResourceDesc1>(), size_of::<D3D12_RESOURCE_DESC1>());
        assert_eq!(align_of::<ResourceDesc1>(), align_of::<D3D12_RESOURCE_DESC1>());
        assert_eq!(
            offset_of!(D3D12_RESOURCE_DESC1, Flags) + size_of::<u32>(),
            offset_of!(D3D12_RESOURCE_DESC1, SamplerFeedbackMipRegion),
            "SamplerFeedbackMipRegion follows Flags in D3D12_RESOURCE_DESC's 4-byte tail padding"
        );

        let descs = [
            D3D12_RESOURCE_DESC1 {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Alignment: 0,
                Width: 256,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: Default::default(),
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: Default::default(),
                SamplerFeedbackMipRegion: D3D12_MIP_REGION {
                    Width: 1,
                    Height: 2,
                    Depth: 3,
                },
            },
            D3D12_RESOURCE_DESC1 {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Alignment: 0,
                Width: 512,
                Height: 256,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: Default::default(),
                SamplerFeedbackMipRegion: D3D12_MIP_REGION {
                    Width: 4,
                    Height: 4,
                    Depth: 1,
                },
            },
            D3D12_RESOURCE_DESC1 {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Alignment: 0,
                Width: 192 * 1024,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: Default::default(),
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: Default::default(),
                SamplerFeedbackMipRegion: D3D12_MIP_REGION {
                    Width: 8,
                    Height: 8,
                    Depth: 1,
                },
            },
        ];
        assert_eq!(size_of_val(&descs), 3 * 64);

        let plain_descs = descs.each_ref().map(plain);
        let mut expected_total = AllocationInfo {
            size: 0,
            alignment: 0,
        };
        allocation_info(
            &mut expected_total,
            std::ptr::null(),
            0,
            plain_descs.len() as u32,
            plain_descs.as_ptr().cast::<ResourceDesc>(),
        );

        let mut total = AllocationInfo {
            size: 0,
            alignment: 0,
        };
        let mut each = [
            AllocationInfo1 {
                offset: 0,
                alignment: 0,
                size: 0,
            },
            AllocationInfo1 {
                offset: 0,
                alignment: 0,
                size: 0,
            },
            AllocationInfo1 {
                offset: 0,
                alignment: 0,
                size: 0,
            },
        ];
        allocation_info2(
            &mut total,
            std::ptr::null(),
            0,
            descs.len() as u32,
            descs.as_ptr().cast::<ResourceDesc1>(),
            each.as_mut_ptr(),
        );
        assert_eq!(each[0].offset, 0);
        assert_eq!(each[0].size, KIB_64);
        assert_eq!(each[0].alignment, KIB_64);
        assert!(each[1].size >= 512 * 256 * 4);
        assert_eq!(each[1].offset, KIB_64.next_multiple_of(each[1].alignment));
        assert_eq!(
            each[2].offset,
            (each[1].offset + each[1].size).next_multiple_of(KIB_64)
        );
        assert_eq!(each[2].size, 192 * 1024);
        assert_eq!(each[2].alignment, KIB_64);
        assert_eq!(total.size, expected_total.size);
        assert_eq!(total.alignment, expected_total.alignment);
        assert_eq!(total.size, each[2].offset + each[2].size);

        // Also verify `allocation_info2` handles a 4-byte-aligned (not 8-byte-aligned) pointer.
        #[repr(align(8))]
        struct MisalignedBuf([u8; 4 + 3 * 64]);
        let mut unaligned = MisalignedBuf([0u8; 4 + 3 * 64]);
        // SAFETY: `descs` is 192 initialized bytes copied into `unaligned.0[4..196]`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                descs.as_ptr().cast::<u8>(),
                unaligned.0.as_mut_ptr().add(4),
                size_of_val(&descs),
            );
        }
        let unaligned_ptr = unsafe { unaligned.0.as_ptr().add(4) }.cast::<ResourceDesc1>();
        assert_eq!(unaligned_ptr as usize % 8, 4);

        let mut unaligned_total = AllocationInfo {
            size: 0,
            alignment: 0,
        };
        let mut unaligned_each = [
            AllocationInfo1 {
                offset: 0,
                alignment: 0,
                size: 0,
            },
            AllocationInfo1 {
                offset: 0,
                alignment: 0,
                size: 0,
            },
            AllocationInfo1 {
                offset: 0,
                alignment: 0,
                size: 0,
            },
        ];
        allocation_info2(
            &mut unaligned_total,
            std::ptr::null(),
            0,
            descs.len() as u32,
            unaligned_ptr,
            unaligned_each.as_mut_ptr(),
        );
        assert_eq!(unaligned_total.size, total.size);
        assert_eq!(unaligned_total.alignment, total.alignment);
        for i in 0..3 {
            assert_eq!(unaligned_each[i].offset, each[i].offset);
            assert_eq!(unaligned_each[i].alignment, each[i].alignment);
            assert_eq!(unaligned_each[i].size, each[i].size);
        }
    }

    #[test]
    fn create_committed3_and_create_at_address_accept_desc1_without_reading_padding_or_requiring_align8() {
        use std::mem::MaybeUninit;

        // Build a raw 16-word `D3D12_RESOURCE_DESC1` image where word 1 (alignment
        // padding) stays `MaybeUninit::uninit()` and words 13..16 hold non-zero
        // `SamplerFeedbackMipRegion` values.
        let mut raw = [MaybeUninit::<u32>::uninit(); 16];
        raw[0].write(3); // TEXTURE2D
        // raw[1] intentionally stays uninitialized padding!
        raw[2].write(0x1_0000);
        raw[3].write(0);
        raw[4].write(512);
        raw[5].write(0);
        raw[6].write(256);
        raw[7].write(1 | (4 << 16)); // depth_or_array_size = 1, mip_levels = 4
        raw[8].write(28); // DXGI_FORMAT_R8G8B8A8_UNORM
        raw[9].write(1);
        raw[10].write(0);
        raw[11].write(0);
        raw[12].write(0x4); // ALLOW_UNORDERED_ACCESS
        raw[13].write(0xCAFE_BABE); // SamplerFeedbackMipRegion.Width
        raw[14].write(0xBAAD_F00D); // SamplerFeedbackMipRegion.Height
        raw[15].write(0x1234_5678); // SamplerFeedbackMipRegion.Depth

        // SAFETY: `raw` is a 64-byte `ResourceDesc1` with all non-padding fields initialized.
        let words = unsafe { desc1_words(raw.as_ptr().cast::<ResourceDesc1>()) };
        assert_eq!(words[0], 3);
        assert_eq!(
            words[1], 0,
            "struct alignment padding word 1 must be zeroed"
        );
        assert_eq!(words[2], 0x1_0000);
        assert_eq!(words[4], 512);
        assert_eq!(words[6], 256);
        assert_eq!(words[7], 1 | (4 << 16));
        assert_eq!(words[8], 28);
        assert_eq!(words[9], 1);
        assert_eq!(words[12], 0x4);
        assert_eq!(
            words[13], 0,
            "SamplerFeedbackMipRegion.Width at word 13 must not leak into 14-word desc"
        );
        assert_eq!(placed_desc_key(&words), words);

        let desc1 = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Alignment: 0,
            Width: 4096,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: Default::default(),
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: Default::default(),
            SamplerFeedbackMipRegion: D3D12_MIP_REGION {
                Width: 4,
                Height: 8,
                Depth: 1,
            },
        };
        // Place `desc1` at a 4-byte-aligned (not 8-byte-aligned) address to exercise
        // unaligned reads in both `create_committed3` and `create_at_address`.
        #[repr(align(8))]
        struct MisalignedDesc1([u8; 4 + 64]);
        let mut unaligned_desc1 = MisalignedDesc1([0u8; 4 + 64]);
        // SAFETY: `desc1` is 64 initialized bytes copied into `unaligned_desc1.0[4..68]`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&raw const desc1).cast::<u8>(),
                unaligned_desc1.0.as_mut_ptr().add(4),
                size_of::<D3D12_RESOURCE_DESC1>(),
            );
        }
        let desc1_ptr = unsafe { unaligned_desc1.0.as_ptr().add(4) }.cast::<ResourceDesc1>();
        assert_eq!(desc1_ptr as usize % 8, 4);

        let heap = HeapProperties {
            kind: 1,
            cpu_pages: 0,
            pool: 0,
            creation_nodes: 1,
            visible_nodes: 1,
        };
        let casts = [28u32, 29u32];

        let mut out = std::ptr::null();
        assert_eq!(
            create_committed3(
                std::ptr::null(),
                &heap,
                0,
                std::ptr::null(),
                0,
                std::ptr::null(),
                std::ptr::null(),
                0,
                std::ptr::null(),
                &RESOURCE_IIDS[0],
                &mut out,
            ),
            E_INVALIDARG
        );
        assert_eq!(
            create_committed3(
                std::ptr::null(),
                &heap,
                0,
                desc1_ptr,
                0,
                std::ptr::null(),
                std::ptr::null(),
                casts.len() as u32,
                casts.as_ptr(),
                &RESOURCE_IIDS[0],
                &mut out,
            ),
            S_OK
        );
        assert!(!out.is_null());
        assert_eq!(resource(out).desc.dimension, BUFFER);
        assert_eq!(resource(out).desc.width, 4096);
        assert_eq!(&*resource(out).host.casts, &casts);
        assert_eq!(resource_release(out), 0);

        let backing = [0u8; 4096];
        let addr = backing.as_ptr() as u64;
        let mut placed_out = std::ptr::null();
        assert_eq!(
            create_at_address(
                std::ptr::null(),
                addr,
                std::ptr::null(),
                0,
                std::ptr::null(),
                &RESOURCE_IIDS[0],
                &mut placed_out,
            ),
            E_INVALIDARG
        );
        assert_eq!(
            create_at_address(
                std::ptr::null(),
                0,
                desc1_ptr,
                0,
                std::ptr::null(),
                &RESOURCE_IIDS[0],
                &mut placed_out,
            ),
            E_INVALIDARG
        );
        assert_eq!(
            create_at_address(
                std::ptr::null(),
                addr,
                desc1_ptr,
                0,
                std::ptr::null(),
                &RESOURCE_IIDS[0],
                &mut placed_out,
            ),
            S_OK
        );
        assert!(!placed_out.is_null());
        assert_eq!(resource(placed_out).desc.dimension, BUFFER);
        assert_eq!(resource(placed_out).desc.width, 4096);
        assert_eq!(gpu_address(placed_out), addr);
        assert_eq!(resource_release(placed_out), 0);
    }

    #[test]
    fn desc1_entry_points_reject_sampler_feedback_formats() {
        let valid_buf = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Alignment: 0,
            Width: 256,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: Default::default(),
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: Default::default(),
            SamplerFeedbackMipRegion: Default::default(),
        };
        let valid_tex = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: 512,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: Default::default(),
            SamplerFeedbackMipRegion: Default::default(),
        };
        let heap = HeapProperties {
            kind: 1,
            cpu_pages: 0,
            pool: 0,
            creation_nodes: 1,
            visible_nodes: 1,
        };
        let backing = [0u8; 4096];
        let addr = backing.as_ptr() as u64;
        let sentinel: This = (&raw const heap).cast::<Object>();

        for format in [
            DXGI_FORMAT_SAMPLER_FEEDBACK_MIN_MIP_OPAQUE,
            DXGI_FORMAT_SAMPLER_FEEDBACK_MIP_REGION_USED_OPAQUE,
        ] {
            let feedback_tex = D3D12_RESOURCE_DESC1 {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Alignment: 0,
                Width: 512,
                Height: 256,
                DepthOrArraySize: 1,
                MipLevels: 4,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                SamplerFeedbackMipRegion: D3D12_MIP_REGION {
                    Width: 4,
                    Height: 4,
                    Depth: 1,
                },
            };
            let descs = [valid_buf, feedback_tex, valid_tex];

            #[repr(align(8))]
            struct MisalignedBuf([u8; 4 + 3 * 64]);
            let mut unaligned = MisalignedBuf([0u8; 4 + 3 * 64]);
            // SAFETY: `descs` is 192 initialized bytes copied into `unaligned.0[4..196]`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    descs.as_ptr().cast::<u8>(),
                    unaligned.0.as_mut_ptr().add(4),
                    size_of_val(&descs),
                );
            }
            let unaligned_array_ptr =
                unsafe { unaligned.0.as_ptr().add(4) }.cast::<ResourceDesc1>();
            let unaligned_feedback_ptr = unsafe { unaligned_array_ptr.add(1) };
            assert_eq!(unaligned_array_ptr as usize % 8, 4);
            assert_eq!(unaligned_feedback_ptr as usize % 8, 4);
            assert!(!unsafe { unaligned_array_ptr.read_unaligned() }.is_sampler_feedback());
            assert!(unsafe { unaligned_feedback_ptr.read_unaligned() }.is_sampler_feedback());

            let mut single_total = AllocationInfo {
                size: 123,
                alignment: 456,
            };
            let mut single_each = AllocationInfo1 {
                offset: 1,
                alignment: 2,
                size: 3,
            };
            allocation_info2(
                &mut single_total,
                std::ptr::null(),
                0,
                1,
                unaligned_feedback_ptr,
                &mut single_each,
            );
            assert_eq!(
                single_total,
                AllocationInfo {
                    size: u64::MAX,
                    alignment: 0,
                }
            );
            assert_eq!(
                single_each,
                AllocationInfo1 {
                    offset: u64::MAX,
                    alignment: 0,
                    size: u64::MAX,
                }
            );

            let mut multi_total = AllocationInfo {
                size: 123,
                alignment: 456,
            };
            let mut multi_each = [AllocationInfo1 {
                offset: 11,
                alignment: 22,
                size: 33,
            }; 3];
            allocation_info2(
                &mut multi_total,
                std::ptr::null(),
                0,
                descs.len() as u32,
                unaligned_array_ptr,
                multi_each.as_mut_ptr(),
            );
            assert_eq!(
                multi_total,
                AllocationInfo {
                    size: u64::MAX,
                    alignment: 0,
                }
            );
            assert_eq!(
                multi_each[0],
                AllocationInfo1 {
                    offset: 0,
                    alignment: KIB_64,
                    size: KIB_64,
                }
            );
            assert_eq!(
                multi_each[1],
                AllocationInfo1 {
                    offset: u64::MAX,
                    alignment: 0,
                    size: u64::MAX,
                }
            );

            let casts = [28u32];
            let mut committed_out: This = sentinel;
            assert_eq!(
                create_committed3(
                    std::ptr::null(),
                    &heap,
                    0,
                    unaligned_feedback_ptr,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    casts.len() as u32,
                    casts.as_ptr(),
                    &RESOURCE_IIDS[0],
                    &mut committed_out,
                ),
                E_NOTIMPL
            );
            assert!(committed_out.is_null());

            let mut placed_out: This = sentinel;
            assert_eq!(
                create_at_address(
                    std::ptr::null(),
                    addr,
                    unaligned_feedback_ptr,
                    0,
                    std::ptr::null(),
                    &RESOURCE_IIDS[0],
                    &mut placed_out,
                ),
                E_NOTIMPL
            );
            assert!(placed_out.is_null());
        }
    }

    #[test]
    fn resolve_host_clear_preserves_typeless_clear_format_and_rejects_non_finite() {
        let white = [1.0f32.to_bits(); 4];
        // Typeless R8G8B8A8_TYPELESS (27) with same-family SRGB clear value (29) adopts format 29.
        let (fmt, color) = super::resolve_host_clear(27, Some(28), 1, Some([29, white[0], white[1], white[2], white[3]]));
        assert_eq!(fmt, Some(29));
        assert_eq!(color, Some([1.0; 4]));

        // Cross-family concrete format on typeless resource (e.g. R16G16B16A16_FLOAT=10 or
        // R11G11B10_FLOAT=26 or R9G9B9E5_SHAREDEXP=67 on R8G8B8A8_TYPELESS=27) is rejected.
        for mismatched in [10u32, 26, 67, 85] {
            let (fmt, color) =
                super::resolve_host_clear(27, Some(28), 1, Some([mismatched, white[0], white[1], white[2], white[3]]));
            assert_eq!(fmt, Some(28), "mismatched clear fmt {mismatched}");
            assert_eq!(color, None, "mismatched clear fmt {mismatched}");
        }

        // Typeless with non-color or console-remapped depth clear format (118 -> 45) falls back to zero-only clear.
        for bad_depth in [40u32, 118] {
            let (fmt, color) =
                super::resolve_host_clear(39, Some(41), 1, Some([bad_depth, white[0], white[1], white[2], white[3]]));
            assert_eq!(fmt, Some(41), "depth clear fmt {bad_depth}");
            assert_eq!(color, None, "depth clear fmt {bad_depth}");
        }

        // Non-finite clear value (NaN) is rejected on both concrete and typeless textures.
        let nan = f32::NAN.to_bits();
        let (fmt, color) = super::resolve_host_clear(28, Some(28), 1, Some([28, nan, 0, 0, 0]));
        assert_eq!(fmt, Some(28));
        assert_eq!(color, None);
    }

    #[test]
    fn stated_subresource_range_clamps_u32_max_all_remaining_without_overflow() {
        let shape = [4, 3, 2]; // 4 mips x 3 slices x 2 planes = 24 subresources
        let mut layouts = super::Layouts { all: 0, each: Vec::new() };

        // Start at non-zero mip/slice/plane with u32::MAX ("all remaining") counts.
        super::apply_stated(&mut layouts, shape, [1, u32::MAX, 1, u32::MAX, 1, u32::MAX], 7);
        assert_eq!(layouts.each.len(), 24);
        for plane in 0..2u32 {
            for slice in 0..3u32 {
                for mip in 0..4u32 {
                    let idx = (mip + slice * 4 + plane * 12) as usize;
                    let want = if plane >= 1 && slice >= 1 && mip >= 1 { 7 } else { 0 };
                    assert_eq!(layouts.each[idx], want, "mip={mip} slice={slice} plane={plane}");
                }
            }
        }

        // Covering the whole texture with u32::MAX counts collapses back to `all`.
        super::apply_stated(&mut layouts, shape, [0, u32::MAX, 0, u32::MAX, 0, u32::MAX], 9);
        assert_eq!(layouts.all, 9);
        assert!(layouts.each.is_empty());
    }

    #[test]
    fn stated_keep_leaves_submitted_layouts_untouched() {
        let shape = [2, 1, 1];
        let mut layouts = super::Layouts { all: 5, each: Vec::new() };
        super::apply_stated(&mut layouts, shape, [u32::MAX, 0, 0, 0, 0, 0], crate::barriers::LAYOUT_KEEP);
        assert_eq!((layouts.all, layouts.each.len()), (5, 0));
        super::apply_stated(&mut layouts, shape, [1, 0, 0, 0, 0, 0], 3);
        super::apply_stated(&mut layouts, shape, [1, 1, 0, 1, 0, 1], crate::barriers::LAYOUT_KEEP);
        assert_eq!(layouts.each, vec![5, 3]);
    }

    #[test]
    fn recreatability_filter_rejects_rt_ds_uav_unfed_host_written_placed_handle_and_alias_pool() {
        use std::sync::atomic::Ordering::Relaxed;
        use super::{Backing, HeapProperties, ResourceDesc, made_again_whole, new_resource};

        let pool = [(0x2000_0000usize, 0x3000_0000usize)];
        let default_heap = HeapProperties { kind: 1, cpu_pages: 0, pool: 0, creation_nodes: 1, visible_nodes: 1 };
        let base_desc = ResourceDesc {
            dimension: 3, // TEXTURE2D
            alignment: 0,
            width: 512,
            height: 512,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 28,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 0,
        };
        let make = |desc: ResourceDesc, backing: Backing, evented: bool, host_written: bool, placed: bool| {
            let r = new_resource(desc, default_heap, 0, backing, 0, std::ptr::null(), &[]);
            r.host.evented.store(evented, Relaxed);
            r.host.host_written.store(host_written, Relaxed);
            r.host.placed.store(placed, Relaxed);
            r
        };

        // Clean evented read-only title texture outside alias pool -> eligible!
        let ok = make(base_desc, Backing::Address(0x1000_0000 as *mut u8), true, false, false);
        assert!(made_again_whole(&ok, &pool));

        // Forbidden: render target (1), depth-stencil (2), UAV (4), buffer (dim 1).
        for flags in [1u32, 2, 4, 3, 5, 6, 7] {
            let r = make(ResourceDesc { flags, ..base_desc }, Backing::Address(0x1000_0000 as *mut u8), true, false, false);
            assert!(!made_again_whole(&r, &pool), "flags={flags:#x} must never be trimmable");
        }
        let buf = make(ResourceDesc { dimension: 1, ..base_desc }, Backing::Address(0x1000_0000 as *mut u8), true, false, false);
        assert!(!made_again_whole(&buf, &pool));

        // Forbidden: not evented, host-written, placed view, handle-backed mip, inside alias pool.
        assert!(!made_again_whole(&make(base_desc, Backing::Address(0x1000_0000 as *mut u8), false, false, false), &pool));
        assert!(!made_again_whole(&make(base_desc, Backing::Address(0x1000_0000 as *mut u8), true, true, false), &pool));
        assert!(!made_again_whole(&make(base_desc, Backing::Address(0x1000_0000 as *mut u8), true, false, true), &pool));
        assert!(!made_again_whole(&make(base_desc, Backing::Handle(0x4000_0000_0000_0001), true, false, false), &pool));
        assert!(!made_again_whole(&make(base_desc, Backing::Address(0x2500_0000 as *mut u8), true, false, false), &pool));
    }
}
