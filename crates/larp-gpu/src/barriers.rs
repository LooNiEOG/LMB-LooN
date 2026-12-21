//! The title's barrier groups and the layer's own waits on host lists.
//!
//! The title records its orderings as barrier groups only (`BarrierX`,
//! `crate::list` `barrier_groups`): PC `D3D12_BARRIER_GROUP`s of buffer and
//! texture barriers, the values PC sync, access and layout constants.
//! Each call goes to the host as one `Barrier` call: its buffer
//! entries as global barriers, one per entry with its four values
//! unchanged (those that order nothing on the host, SyncBefore or
//! SyncAfter NONE, are dropped), and its texture entries as texture
//! barriers on the host textures ([`Read::texture`]). A buffer barrier's
//! resource has no host counterpart: a title buffer's bytes are served by
//! whichever host buffer holds their address (its host copy,
//! `crate::shadow`; the graphics heap's one buffer, `crate::heapfeed`; a
//! piece's buffer, `crate::pieces`), so no one host
//! resource stands for it. The layer's own waits become global barriers
//! that name what follows them ([`Wait`]).
//!
//! # Textures
//!
//! A title texture's host texture is in the layout the title's records
//! state, subresource by subresource, at every point of the order in which
//! the lists are submitted. The title makes that true by itself: it creates
//! the texture with its initial layout (the host texture is made in it,
//! `crate::resource` `hosted`, at its first use or at the first barrier
//! that names it, so that none is recorded without it), records a barrier
//! wherever a use needs another layout, and states a list's first use of a
//! texture in a list of its own that it submits ahead.
//! The layer changes no title texture's
//! layout for a use that mirrors a title command (a draw's targets, a
//! table's views, a copy, a clear, a resolve): the title recorded the
//! layout each needs. A host texture named by enhanced barriers is named by
//! no legacy `ResourceBarrier` (the specification allows the two on one
//! texture only through the common state): a legacy transition of the
//! title's is recorded as the texture barrier it stands for
//! ([`title_transition`]), its other legacy barriers of a texture name no
//! resource (`crate::list` `host_barrier`). The layer's own textures (a
//! depth texture's twins, an object at a loaded handle,
//! `crate::resource::HostTexture::rest`) keep legacy states, and an entry
//! of the title's that names one is not passed.
//!
//! An entry is translated by itself, so the layout before one entry is the
//! layout after the entry before it without the layer keeping any
//! ([`side`]):
//! - SHADER_RESOURCE becomes GENERIC_READ (and DIRECT_QUEUE_SHADER_RESOURCE
//!   becomes DIRECT_QUEUE_GENERIC_READ, COMPUTE_QUEUE_SHADER_RESOURCE becomes
//!   COMPUTE_QUEUE_GENERIC_READ), and an access SHADER_RESOURCE
//!   in a read layout also has COPY_SOURCE, its sync COPY: a texture the
//!   title's shaders read is one the layer's copies read too (frame
//!   generation's copies of the upscaler's inputs, a cast view's copy),
//!   with no barrier of the layer's. A list cannot bracket such a read: it
//!   does not know the layout a texture has at its start.
//! - Layout 31, the back buffer handed to the display (state 22), becomes
//!   the common layout with any access: the layer reads the frame from it
//!   there (`crate::host` `present`).
//! - UNORDERED_ACCESS on a depth texture becomes the common layout with
//!   any access. The host gives a depth texture no unordered access: the
//!   shaders write its colour twin (`crate::resource::Twin`), and the
//!   common layout holds the reads and writes of the copies between the
//!   two, which stand at these entries: behind one that enters the layout
//!   the depth texture is copied to the twin, ahead of one that leaves it
//!   the twin to the depth texture ([`Read::twins`]). The entry's sync
//!   and access are also passed as a global barrier, which orders the
//!   twin's writes and reads: the texture barrier does not name the twin.
//! - A texture in the alias pool's heap (`crate::poolheap`) that an entry
//!   takes out of the undefined layout with the discard flag, for shaders,
//!   is given zeros at that entry ([`taken`]): the host's discard leaves in
//!   it what the last member to use that memory wrote.
//! - Everything else, the subresource range and the flags, is the title's.
//!
//! What the layer records of its own on a title texture outside these: at
//! a submission, ahead of or behind its lists (uploads, the copy back of
//! written textures, the capture, the present), bracketed from and to the
//! layout each subresource has there ([`bracket`]), which each list's
//! entries are applied to when the list is submitted
//! (`crate::host::HostList::layouts_submitted`).
//!
//! An indirect record is ordered before its fetch by the title's barriers
//! alone, passed through, wherever they stand on the one host queue, and by
//! its waits for memory values, which need no barrier: the write a queue
//! waits for ends its `ExecuteCommandLists` call
//! (`crate::host::Host::send_groups`), the waiter's list is sent after it,
//! and D3D12 finishes and flushes a call's work at its completion
//! (DirectX-Specs `D3D12EnhancedBarriers.md`). The layer orders only what it
//! writes itself, the clamp's scratch ([`Wait::ClampAfter`]).
//!
//! With diagnostics each call and each wait of the layer's own is a line of
//! the frame dump's ops file, and the diagnostics report counts them.

use windows::Win32::Graphics::Direct3D12::{
    D3D12_BARRIER_GROUP, D3D12_BARRIER_GROUP_0, D3D12_BARRIER_TYPE_BUFFER, D3D12_BARRIER_TYPE_GLOBAL,
    D3D12_BARRIER_TYPE_TEXTURE, D3D12_BUFFER_BARRIER, D3D12_GLOBAL_BARRIER, D3D12_RESOURCE_DIMENSION,
    D3D12_TEXTURE_BARRIER, ID3D12DescriptorHeap, ID3D12GraphicsCommandList, ID3D12GraphicsCommandList7,
    ID3D12Resource,
};
use windows::core::Interface;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::host::HostList;

// D3D12_BARRIER_SYNC bits.
pub(crate) const SYNC_NONE: u32 = 0;
pub(crate) const SYNC_ALL: u32 = 0x1;
const SYNC_DRAW: u32 = 0x2;
const SYNC_INDEX_INPUT: u32 = 0x4;
const SYNC_VERTEX_SHADING: u32 = 0x8;
const SYNC_PIXEL_SHADING: u32 = 0x10;
const SYNC_DEPTH_STENCIL: u32 = 0x20;
const SYNC_RENDER_TARGET: u32 = 0x40;
const SYNC_COMPUTE_SHADING: u32 = 0x80;
const SYNC_RAYTRACING: u32 = 0x100;
pub(crate) const SYNC_COPY: u32 = 0x200;
const SYNC_SPLIT: u32 = 0x8000_0000;
const SYNC_RESOLVE: u32 = 0x400;
pub(crate) const SYNC_EXECUTE_INDIRECT: u32 = 0x800;
pub(crate) const SYNC_ALL_SHADING: u32 = 0x1000;
const SYNC_NON_PIXEL_SHADING: u32 = 0x2000;
const SYNC_EMIT_RTAS_POSTBUILD_INFO: u32 = 0x4000;
const SYNC_CLEAR_UAV: u32 = 0x8000;
const SYNC_BUILD_RTAS: u32 = 0x0080_0000;
const SYNC_COPY_RTAS: u32 = 0x0100_0000;
const SYNC_SHADING_STAGES: u32 = SYNC_VERTEX_SHADING | SYNC_PIXEL_SHADING | SYNC_COMPUTE_SHADING | SYNC_RAYTRACING;
const SYNC_SHADING: u32 = SYNC_SHADING_STAGES | SYNC_ALL_SHADING | SYNC_NON_PIXEL_SHADING;
const SYNC_HAS_COMPUTE: u32 = SYNC_COMPUTE_SHADING | SYNC_ALL_SHADING | SYNC_NON_PIXEL_SHADING | SYNC_ALL;
// D3D12_BARRIER_ACCESS bits.
pub(crate) const ACCESS_COMMON: u32 = 0;
const ACCESS_VERTEX_BUFFER: u32 = 0x1;
const ACCESS_CONSTANT_BUFFER: u32 = 0x2;
const ACCESS_INDEX_BUFFER: u32 = 0x4;
const ACCESS_RENDER_TARGET: u32 = 0x8;
pub(crate) const ACCESS_UNORDERED_ACCESS: u32 = 0x10;
const ACCESS_DEPTH_STENCIL_WRITE: u32 = 0x20;
const ACCESS_DEPTH_STENCIL_READ: u32 = 0x40;
pub(crate) const ACCESS_SHADER_RESOURCE: u32 = 0x80;
const ACCESS_STREAM_OUTPUT: u32 = 0x100;
pub(crate) const ACCESS_INDIRECT_ARGUMENT: u32 = 0x200;
pub(crate) const ACCESS_COPY_DEST: u32 = 0x400;
pub(crate) const ACCESS_COPY_SOURCE: u32 = 0x800;
const ACCESS_RESOLVE_DEST: u32 = 0x1000;
const ACCESS_RESOLVE_SOURCE: u32 = 0x2000;
const ACCESS_RTAS_READ: u32 = 0x4000;
const ACCESS_RTAS_WRITE: u32 = 0x8000;
const ACCESS_SHADING_RATE_SOURCE: u32 = 0x1_0000;
const ACCESS_COMPUTE: u32 = ACCESS_CONSTANT_BUFFER | ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE;
pub(crate) const ACCESS_NO_ACCESS: u32 = 0x8000_0000;
// D3D12_BARRIER_LAYOUT values; 31 is the console's for a back buffer handed
// to the display.
pub(crate) const LAYOUT_UNDEFINED: u32 = u32::MAX;
pub(crate) const LAYOUT_KEEP: u32 = u32::MAX - 1;

pub(crate) fn stated_layout(layout: [u32; 2]) -> u32 {
    if layout == [LAYOUT_UNDEFINED, LAYOUT_UNDEFINED] { LAYOUT_KEEP } else { layout[1] }
}
pub(crate) const LAYOUT_COMMON: u32 = 0;
const LAYOUT_GENERIC_READ: u32 = 1;
const LAYOUT_RENDER_TARGET: u32 = 2;
pub(crate) const LAYOUT_UNORDERED_ACCESS: u32 = 3;
const LAYOUT_DEPTH_STENCIL_WRITE: u32 = 4;
const LAYOUT_DEPTH_STENCIL_READ: u32 = 5;
const LAYOUT_SHADER_RESOURCE: u32 = 6;
pub(crate) const LAYOUT_COPY_SOURCE: u32 = 7;
pub(crate) const LAYOUT_COPY_DEST: u32 = 8;
const LAYOUT_RESOLVE_SOURCE: u32 = 9;
const LAYOUT_RESOLVE_DEST: u32 = 10;
const LAYOUT_SHADING_RATE_SOURCE: u32 = 11;
const LAYOUT_DIRECT_GENERIC_READ: u32 = 19;
const LAYOUT_DIRECT_UNORDERED_ACCESS: u32 = 20;
const LAYOUT_DIRECT_SHADER_RESOURCE: u32 = 21;
const LAYOUT_DIRECT_COPY_SOURCE: u32 = 22;
const LAYOUT_COMPUTE_GENERIC_READ: u32 = 25;
const LAYOUT_COMPUTE_UNORDERED_ACCESS: u32 = 26;
const LAYOUT_COMPUTE_SHADER_RESOURCE: u32 = 27;
const LAYOUT_COMPUTE_COPY_SOURCE: u32 = 28;
const LAYOUT_COMPUTE_COPY_DEST: u32 = 29;
const LAYOUT_DISPLAYED: u32 = 31;
const _: () = assert!(
    LAYOUT_DIRECT_GENERIC_READ == windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ.0 as u32
);
const _: () = assert!(
    LAYOUT_DIRECT_SHADER_RESOURCE == windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE.0 as u32
);
const _: () = assert!(
    LAYOUT_COMPUTE_GENERIC_READ == windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_GENERIC_READ.0 as u32
);
const _: () = assert!(
    LAYOUT_COMPUTE_SHADER_RESOURCE == windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE.0 as u32
);
const _: () = assert!(
    LAYOUT_COMPUTE_UNORDERED_ACCESS == windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS.0 as u32
);
const _: () = assert!(
    LAYOUT_COMPUTE_COPY_SOURCE == windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_SOURCE.0 as u32
);
const _: () = assert!(
    LAYOUT_COMPUTE_COPY_DEST == windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_DEST.0 as u32
);

/// The sync bits the title's sync mapping gives (`gctx_state_code_to_barrier_sync`
/// 0x144E3A780; the title's global barrier ORs pending ones): ALL,
/// INDEX_INPUT, VERTEX_SHADING, PIXEL_SHADING, DEPTH_STENCIL, RENDER_TARGET,
/// COMPUTE_SHADING, COPY, RESOLVE, EXECUTE_INDIRECT, ALL_SHADING.
const SYNC_IMAGE: u32 = 0x1 | 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80 | 0x200 | 0x400 | 0x800 | 0x1000;
/// The access bits its access mapping gives (`gctx_state_code_to_barrier_access`
/// 0x144E3A820); NO_ACCESS only alone.
const ACCESS_IMAGE: u32 =
    0x1 | 0x2 | 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80 | 0x200 | 0x400 | 0x800 | 0x1000 | 0x2000 | 0x10000;

/// The accesses each texture layout allows, for the layouts no other
/// contains (the specification's "Layout Access Compatibility", a direct
/// queue's): COMMON (SHADER_RESOURCE, COPY_DEST, COPY_SOURCE,
/// UNORDERED_ACCESS), GENERIC_READ (SHADER_RESOURCE, COPY_SOURCE,
/// DEPTH_STENCIL_READ, RESOLVE_SOURCE, SHADING_RATE_SOURCE), RENDER_TARGET,
/// DEPTH_STENCIL_WRITE (with DEPTH_STENCIL_READ), RESOLVE_DEST. The other
/// access bits are a buffer's, which has no layout.
const LAYOUTS: [u32; 5] = [0x80 | 0x400 | 0x800 | 0x10, 0x80 | 0x800 | 0x40 | 0x2000 | 0x10000, 0x8, 0x20 | 0x40, 0x1000];

/// The most groups a title call has (its batch holds 256), and records of
/// one kind (1,024).
const MOST_GROUPS: u32 = 256;
const MOST_RECORDS: u32 = 1024;

const GROUP_TEXTURE: u32 = 1;
const GROUP_BUFFER: u32 = 2;

/// `D3D12_BARRIER_GROUP` as the title builds it.
#[repr(C)]
struct Group {
    kind: u32,
    count: u32,
    records: *const u8,
}

/// `D3D12_BUFFER_BARRIER`.
#[repr(C)]
struct BufferRecord {
    sync: [u32; 2],
    access: [u32; 2],
    resource: usize,
    offset: u64,
    size: u64,
}

/// `D3D12_TEXTURE_BARRIER`, with its `D3D12_BARRIER_SUBRESOURCE_RANGE`
/// (first mip, mips, first slice, slices, first plane, planes).
#[repr(C)]
struct TextureRecord {
    sync: [u32; 2],
    access: [u32; 2],
    layout: [u32; 2],
    resource: usize,
    sub: [u32; 6],
    flags: u32,
    _pad: u32,
}
/// A texture barrier's first mip level when it names every subresource.
const ALL_SUBRESOURCES: u32 = u32::MAX;
const _: () = assert!(size_of::<Group>() == 16);
const _: () = assert!(size_of::<BufferRecord>() == 40);
const _: () = assert!(size_of::<Buffer>() == size_of::<D3D12_BUFFER_BARRIER>());
const _: () = assert!(size_of::<Buffer>() == size_of::<BufferRecord>());

/// A buffer barrier on a host buffer (`D3D12_BUFFER_BARRIER`'s layout):
/// sync and access before and after, the buffer (borrowed: whoever records
/// the barrier holds it), offset 0, and size `u64::MAX` (whole resource, as
/// D3D12 Enhanced Barriers requires for buffer barriers).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Buffer {
    sync: [u32; 2],
    access: [u32; 2],
    resource: *mut core::ffi::c_void,
    offset: u64,
    size: u64,
}

impl Buffer {
    pub(crate) fn whole(sync: [u32; 2], access: [u32; 2], resource: &ID3D12Resource) -> Self {
        Self { sync, access, resource: resource.as_raw(), offset: 0, size: u64::MAX }
    }
}
const _: () = assert!(size_of::<TextureRecord>() == 64);
const _: () = assert!(size_of::<Global>() == size_of::<D3D12_GLOBAL_BARRIER>());
const _: () = assert!(size_of::<Texture>() == size_of::<D3D12_TEXTURE_BARRIER>());
const _: () = assert!(size_of::<Texture>() == size_of::<TextureRecord>());

/// A texture barrier on a host texture (`D3D12_TEXTURE_BARRIER`'s layout):
/// sync, access and layout before and after, the texture (borrowed: whoever
/// records the barrier holds it), the subresource range (an index with no
/// mip count, all of them for `u32::MAX`; or first mip, mips, first slice,
/// slices, first plane, planes) and the flags (1: discard).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Texture {
    pub(crate) sync: [u32; 2],
    pub(crate) access: [u32; 2],
    pub(crate) layout: [u32; 2],
    resource: *mut core::ffi::c_void,
    pub(crate) sub: [u32; 6],
    flags: u32,
}

impl Texture {
    #[inline]
    pub(crate) fn resource(&self) -> *mut core::ffi::c_void {
        self.resource
    }
}

/// Every subresource of a texture, as a barrier's range.
pub(crate) const WHOLE: [u32; 6] = [ALL_SUBRESOURCES, 0, 0, 0, 0, 0];

/// The title layouts in which the title writes a texture (target,
/// unordered access, depth write, copy and resolve destination, the direct
/// queue's of these): a list whose entry takes a texture to one names it
/// as written for the order between the host queues
/// (`crate::host::HostList::stated`).
fn written_layout(layout: u32) -> bool {
    matches!(layout, 2 | 3 | 4 | 8 | 10 | 20 | 23 | 26 | 29)
}

/// Union of D3D12 Enhanced Barrier access bits legal with stage mask `sync`.
#[inline]
const fn allowed_access_for_sync(sync: u32) -> u32 {
    const VERTEX_ACC: u32 = ACCESS_VERTEX_BUFFER
        | ACCESS_CONSTANT_BUFFER
        | ACCESS_UNORDERED_ACCESS
        | ACCESS_SHADER_RESOURCE
        | ACCESS_STREAM_OUTPUT
        | ACCESS_RTAS_READ;
    const PIXEL_ACC: u32 = ACCESS_CONSTANT_BUFFER
        | ACCESS_UNORDERED_ACCESS
        | ACCESS_SHADER_RESOURCE
        | ACCESS_RTAS_READ
        | ACCESS_SHADING_RATE_SOURCE;
    const COMPUTE_ACC: u32 = ACCESS_CONSTANT_BUFFER
        | ACCESS_UNORDERED_ACCESS
        | ACCESS_SHADER_RESOURCE
        | ACCESS_RTAS_READ
        | ACCESS_RTAS_WRITE;
    const DRAW_ACC: u32 = VERTEX_ACC
        | PIXEL_ACC
        | ACCESS_INDEX_BUFFER
        | ACCESS_RENDER_TARGET
        | ACCESS_DEPTH_STENCIL_WRITE
        | ACCESS_DEPTH_STENCIL_READ
        | ACCESS_INDIRECT_ARGUMENT;

    let mut allowed = 0u32;
    if sync & SYNC_DRAW != 0 {
        allowed |= DRAW_ACC;
    }
    if sync & SYNC_INDEX_INPUT != 0 {
        allowed |= ACCESS_INDEX_BUFFER;
    }
    if sync & SYNC_VERTEX_SHADING != 0 {
        allowed |= VERTEX_ACC;
    }
    if sync & SYNC_PIXEL_SHADING != 0 {
        allowed |= PIXEL_ACC;
    }
    if sync & SYNC_DEPTH_STENCIL != 0 {
        allowed |= ACCESS_DEPTH_STENCIL_WRITE | ACCESS_DEPTH_STENCIL_READ;
    }
    if sync & SYNC_RENDER_TARGET != 0 {
        allowed |= ACCESS_RENDER_TARGET;
    }
    if sync & (SYNC_COMPUTE_SHADING | SYNC_RAYTRACING) != 0 {
        allowed |= COMPUTE_ACC;
    }
    if sync & SYNC_COPY != 0 {
        allowed |= ACCESS_COPY_DEST | ACCESS_COPY_SOURCE;
    }
    if sync & SYNC_RESOLVE != 0 {
        allowed |= ACCESS_RESOLVE_DEST | ACCESS_RESOLVE_SOURCE;
    }
    if sync & SYNC_EXECUTE_INDIRECT != 0 {
        allowed |= ACCESS_INDIRECT_ARGUMENT;
    }
    if sync & SYNC_ALL_SHADING != 0 {
        allowed |= VERTEX_ACC | PIXEL_ACC | COMPUTE_ACC;
    }
    if sync & SYNC_NON_PIXEL_SHADING != 0 {
        allowed |= VERTEX_ACC | COMPUTE_ACC;
    }
    if sync & SYNC_EMIT_RTAS_POSTBUILD_INFO != 0 {
        allowed |= ACCESS_UNORDERED_ACCESS | ACCESS_RTAS_READ;
    }
    if sync & SYNC_CLEAR_UAV != 0 {
        allowed |= ACCESS_UNORDERED_ACCESS;
    }
    if sync & SYNC_BUILD_RTAS != 0 {
        allowed |= ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE | ACCESS_RTAS_READ | ACCESS_RTAS_WRITE;
    }
    if sync & SYNC_COPY_RTAS != 0 {
        allowed |= ACCESS_RTAS_READ | ACCESS_RTAS_WRITE;
    }
    allowed
}

/// Validates a single D3D12 Enhanced Barrier `(sync, access)` side against the
/// spec's Sync/Access compatibility rules.
#[inline]
const fn pair_legal(sync: u32, access: u32) -> bool {
    if (sync & SYNC_ALL != 0 && sync != SYNC_ALL) || (sync & SYNC_SPLIT != 0 && sync != SYNC_SPLIT) {
        return false;
    }
    if access & ACCESS_NO_ACCESS != 0 && access != ACCESS_NO_ACCESS {
        return false;
    }
    if sync == SYNC_NONE {
        return access == ACCESS_NO_ACCESS;
    }
    if sync == SYNC_SPLIT {
        // Spec: SYNC_SPLIT imposes no restrictions on access bits (only NO_ACCESS
        // mixed with other access bits is invalid, already rejected above).
        return true;
    }
    if access == ACCESS_NO_ACCESS || access == ACCESS_COMMON || sync == SYNC_ALL {
        return true;
    }
    (access & !allowed_access_for_sync(sync)) == 0
}

#[inline]
const fn sync_for_missing_access(missing: u32) -> u32 {
    let mut add = 0u32;
    if missing
        & (ACCESS_VERTEX_BUFFER
            | ACCESS_CONSTANT_BUFFER
            | ACCESS_UNORDERED_ACCESS
            | ACCESS_SHADER_RESOURCE
            | ACCESS_STREAM_OUTPUT)
        != 0
    {
        add |= SYNC_ALL_SHADING;
    }
    if missing & ACCESS_INDEX_BUFFER != 0 {
        add |= SYNC_INDEX_INPUT;
    }
    if missing & ACCESS_RENDER_TARGET != 0 {
        add |= SYNC_RENDER_TARGET;
    }
    if missing & (ACCESS_DEPTH_STENCIL_WRITE | ACCESS_DEPTH_STENCIL_READ) != 0 {
        add |= SYNC_DEPTH_STENCIL;
    }
    if missing & ACCESS_INDIRECT_ARGUMENT != 0 {
        add |= SYNC_EXECUTE_INDIRECT;
    }
    if missing & (ACCESS_COPY_DEST | ACCESS_COPY_SOURCE) != 0 {
        add |= SYNC_COPY;
    }
    if missing & (ACCESS_RESOLVE_DEST | ACCESS_RESOLVE_SOURCE) != 0 {
        add |= SYNC_RESOLVE;
    }
    if missing & (ACCESS_RTAS_READ | ACCESS_RTAS_WRITE) != 0 {
        add |= SYNC_BUILD_RTAS | SYNC_COPY_RTAS;
    }
    if missing & ACCESS_SHADING_RATE_SOURCE != 0 {
        add |= SYNC_PIXEL_SHADING;
    }
    add
}

/// Repairs an illegal Enhanced Barrier `(sync, access)` pair conservatively by
/// widening `sync` (never dropping required synchronization or cache access).
#[inline]
const fn sanitize_pair(sync: u32, mut access: u32) -> (u32, u32) {
    if pair_legal(sync, access) {
        return (sync, access);
    }
    if access & ACCESS_NO_ACCESS != 0 && access != ACCESS_NO_ACCESS {
        access &= !ACCESS_NO_ACCESS;
    }
    if sync & SYNC_SPLIT != 0 {
        // Keep split barrier semantics and the caller's well-formed access bits so
        // begin/end split halves continue to share matching AccessBefore/AccessAfter.
        return (SYNC_SPLIT, access);
    }
    if sync & SYNC_ALL != 0 {
        return (SYNC_ALL, access);
    }
    if sync == SYNC_NONE {
        return if access == ACCESS_NO_ACCESS {
            (SYNC_NONE, ACCESS_NO_ACCESS)
        } else {
            (SYNC_ALL, access)
        };
    }
    if access == ACCESS_NO_ACCESS || access == ACCESS_COMMON {
        return (sync, access);
    }
    let missing = access & !allowed_access_for_sync(sync);
    if missing == 0 {
        return (sync, access);
    }
    let widened = sync | sync_for_missing_access(missing);
    if pair_legal(widened, access) {
        (widened, access)
    } else {
        (SYNC_ALL, access)
    }
}

#[inline]
const fn global_legal(g: &Global) -> bool {
    pair_legal(g.sync[0], g.access[0]) && pair_legal(g.sync[1], g.access[1])
}

#[inline]
const fn buffer_legal(b: &Buffer) -> bool {
    pair_legal(b.sync[0], b.access[0]) && pair_legal(b.sync[1], b.access[1])
}

#[inline]
const fn texture_legal(t: &Texture) -> bool {
    pair_legal(t.sync[0], t.access[0]) && pair_legal(t.sync[1], t.access[1])
}

#[inline]
const fn sanitize_global(mut g: Global) -> Global {
    let (s0, a0) = sanitize_pair(g.sync[0], g.access[0]);
    let (s1, a1) = sanitize_pair(g.sync[1], g.access[1]);
    g.sync = [s0, s1];
    g.access = [a0, a1];
    g
}

#[inline]
const fn sanitize_buffer(mut b: Buffer) -> Buffer {
    let (s0, a0) = sanitize_pair(b.sync[0], b.access[0]);
    let (s1, a1) = sanitize_pair(b.sync[1], b.access[1]);
    b.sync = [s0, s1];
    b.access = [a0, a1];
    b
}

#[inline]
const fn sanitize_texture(mut t: Texture) -> Texture {
    let (s0, a0) = sanitize_pair(t.sync[0], t.access[0]);
    let (s1, a1) = sanitize_pair(t.sync[1], t.access[1]);
    t.sync = [s0, s1];
    t.access = [a0, a1];
    t
}

/// One side of a title texture entry on the host: the layout, access and
/// sync of the title's `(layout, access, sync)` (the module's notes say why
/// each). `depth_unordered`: the texture is a depth texture the title also
/// asks unordered access for.
fn side(layout: u32, access: u32, sync: u32, depth_unordered: bool) -> (u32, u32, u32) {
    // (ALL and SPLIT stand alone; NONE goes only with NO_ACCESS.)
    let with_copy = |sync: u32| {
        if sync & SYNC_ALL != 0 || sync == SYNC_NONE || sync == SYNC_SPLIT {
            sync
        } else {
            sync | SYNC_COPY
        }
    };
    let (layout, access, sync) = match layout {
        LAYOUT_DISPLAYED => {
            if access == ACCESS_NO_ACCESS {
                (LAYOUT_COMMON, ACCESS_NO_ACCESS, sync)
            } else if sync == SYNC_SPLIT {
                (LAYOUT_COMMON, ACCESS_COMMON, SYNC_SPLIT)
            } else {
                (LAYOUT_COMMON, ACCESS_COMMON, SYNC_ALL)
            }
        }
        LAYOUT_UNORDERED_ACCESS if depth_unordered => {
            if access == ACCESS_NO_ACCESS {
                (LAYOUT_COMMON, ACCESS_NO_ACCESS, sync)
            } else {
                (LAYOUT_COMMON, ACCESS_COMMON, with_copy(sync))
            }
        }
        LAYOUT_SHADER_RESOURCE
        | LAYOUT_GENERIC_READ
        | LAYOUT_DIRECT_SHADER_RESOURCE
        | LAYOUT_DIRECT_GENERIC_READ
        | LAYOUT_COMPUTE_SHADER_RESOURCE
        | LAYOUT_COMPUTE_GENERIC_READ => {
            let layout = match layout {
                LAYOUT_SHADER_RESOURCE => LAYOUT_GENERIC_READ,
                LAYOUT_DIRECT_SHADER_RESOURCE => LAYOUT_DIRECT_GENERIC_READ,
                LAYOUT_COMPUTE_SHADER_RESOURCE => LAYOUT_COMPUTE_GENERIC_READ,
                _ => layout,
            };
            if access != ACCESS_NO_ACCESS && access & ACCESS_SHADER_RESOURCE != 0 {
                (layout, access | ACCESS_COPY_SOURCE, with_copy(sync))
            } else {
                (layout, access, sync)
            }
        }
        _ => (layout, access, sync),
    };
    let (sync, access) = sanitize_pair(sync, access);
    (layout, access, sync)
}

/// Maps both sides of a title texture barrier. Only when exactly one side is
/// `LAYOUT_UNDEFINED` does the spec require `ACCESS_NO_ACCESS` on that side;
/// `UNDEFINED -> UNDEFINED` is an access-only memory barrier and preserves
/// both sides' access bits.
fn texture_sides(
    layout: [u32; 2],
    access: [u32; 2],
    sync: [u32; 2],
    depth_unordered: bool,
) -> [(u32, u32, u32); 2] {
    let one_undefined = (layout[0] == LAYOUT_UNDEFINED) != (layout[1] == LAYOUT_UNDEFINED);
    [0, 1].map(|i| {
        let acc = if one_undefined && layout[i] == LAYOUT_UNDEFINED {
            ACCESS_NO_ACCESS
        } else {
            access[i]
        };
        side(layout[i], acc, sync[i], depth_unordered)
    })
}

/// The layout a title texture's host texture is made in for the layout the
/// title creates it with ([`side`]'s; a texture the title creates in no
/// layout, a member of its alias pool, in the common one: the first
/// barrier that names it leaves UNDEFINED, which any layout may be left
/// as).
pub(crate) fn made_in(layout: u32, depth_unordered: bool) -> u32 {
    match side(layout, ACCESS_COMMON, SYNC_ALL, depth_unordered).0 {
        LAYOUT_UNDEFINED => LAYOUT_COMMON,
        layout => layout,
    }
}

/// A legacy resource state the title creates a texture in, as the layout
/// the enhanced barriers specification gives a texture created in it.
pub(crate) fn state_layout(state: u32) -> u32 {
    match crate::host::texture_state(state) {
        0 => LAYOUT_COMMON,
        0x4 => LAYOUT_RENDER_TARGET,
        0x8 => LAYOUT_UNORDERED_ACCESS,
        0x10 => LAYOUT_DEPTH_STENCIL_WRITE,
        0x20 => LAYOUT_DEPTH_STENCIL_READ,
        0x40 | 0x80 | 0xc0 => LAYOUT_SHADER_RESOURCE,
        0x400 => LAYOUT_COPY_DEST,
        0x800 => LAYOUT_COPY_SOURCE,
        0x1000 => LAYOUT_RESOLVE_DEST,
        0x2000 => LAYOUT_RESOLVE_SOURCE,
        0x100_0000 => LAYOUT_SHADING_RATE_SOURCE,
        // Several read states together: with the depth read, the direct
        // queue's (every host queue is one), which holds it.
        state if state & 0x20 != 0 => LAYOUT_DIRECT_GENERIC_READ,
        _ => LAYOUT_GENERIC_READ,
    }
}

/// Whether a texture in host layout `layout` may be used with `access`
/// (one of COPY_SOURCE, COPY_DEST, SHADER_RESOURCE, UNORDERED_ACCESS) with no change of
/// layout, by the specification's table of the accesses each layout is
/// compatible with.
pub(crate) fn holds(layout: u32, access: u32) -> bool {
    match access {
        ACCESS_SHADER_RESOURCE => matches!(layout, 0 | 1 | 6 | 18 | 19 | 21 | 24 | 25 | 27),
        ACCESS_COPY_SOURCE => matches!(layout, 0 | 1 | 7 | 18 | 19 | 22 | 24 | 25 | 28),
        ACCESS_COPY_DEST => matches!(layout, 0 | 8 | 18 | 23 | 24 | 29),
        ACCESS_UNORDERED_ACCESS => matches!(layout, LAYOUT_UNORDERED_ACCESS | LAYOUT_DIRECT_UNORDERED_ACCESS | LAYOUT_COMPUTE_UNORDERED_ACCESS),
        _ => false,
    }
}

/// Whether `D3D12_BARRIER_SUBRESOURCE_RANGE` `sub` covers flattened
/// `subresource` on a texture of `shape = [mips, slices, planes]`.
pub(crate) fn subresource_in_range(shape: [u32; 3], sub: [u32; 6], subresource: u32) -> bool {
    let [mips, slices, planes] = shape;
    let Some(total) = mips.checked_mul(slices).and_then(|n| n.checked_mul(planes)) else {
        return false;
    };
    if subresource >= total {
        return false;
    }
    if sub[1] == 0 {
        return sub[0] == u32::MAX || sub[0] == subresource;
    }
    let mip = subresource % mips;
    let slice = (subresource / mips) % slices;
    let plane = subresource / (mips * slices);
    mip >= sub[0]
        && mip < sub[0].saturating_add(sub[1])
        && slice >= sub[2]
        && slice < sub[2].saturating_add(sub[3])
        && plane >= sub[4]
        && plane < sub[4].saturating_add(sub[5])
}

/// Resolves the current host layout of flattened `subresource` starting from
/// `initial` and applying barrier `(sub, layout)` entries in recording order.
pub(crate) fn resolve_subresource_layout(
    shape: [u32; 3],
    initial: u32,
    entries: impl IntoIterator<Item = ([u32; 6], u32)>,
    subresource: u32,
) -> Option<u32> {
    let [mips, slices, planes] = shape;
    let total = mips.checked_mul(slices)?.checked_mul(planes)?;
    if subresource >= total {
        return None;
    }
    let mut layout = initial;
    for (sub, stated) in entries {
        if stated != LAYOUT_KEEP && subresource_in_range(shape, sub, subresource) {
            layout = stated;
        }
    }
    Some(layout)
}

/// The texture barriers that take host texture `texture` of a title
/// texture, at a submission (ahead of or behind its lists: the layouts it
/// has are those of the lists submitted, `HostTexture::layouts`), to a
/// layout in which a list of the layer's may use it with `access`
/// ([`ACCESS_COPY_SOURCE`], [`ACCESS_COPY_DEST`] or, for a shader of the
/// layer's that reads it, [`ACCESS_SHADER_RESOURCE`]), and those that take
/// it back: none for a subresource whose layout holds the access. One in
/// no layout (the title's last barrier left it UNDEFINED) is taken from
/// and back to UNDEFINED with no access, as the specification asks.
pub(crate) fn bracket(texture: &crate::resource::HostTexture, access: u32) -> (Vec<Texture>, Vec<Texture>) {
    let mut there = Vec::new();
    let mut back = Vec::new();
    for (sub, layout) in texture.layouts() {
        if holds(layout, access) {
            continue;
        }
        let [to, from] = around(&texture.texture, sub, layout, access);
        there.push(to);
        back.push(from);
    }
    #[cfg(feature = "diagnostics")]
    stats::add(stats::BRACKETS, there.len() as u64);
    (there, back)
}

/// Tracked prior state of a texture on the currently open `HostList` before a
/// `Taken::Cleared` discard barrier is recorded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PriorInList {
    Untouched,
    Uniform(u32, u32),
    Ambiguous,
}

/// Resolves whether prior barrier entries (iterated most-recent-first) on this
/// open `HostList` leave every subresource covered by `target_sub` in a single
/// concrete layout (`!= LAYOUT_UNDEFINED`) and combines their latest
/// SyncAfter scopes. Stops at the first `WHOLE` entry
/// for O(1) resolution on the steady path.
///
/// Returns:
/// - `None`: no prior entry on this list named this texture at all.
/// - `Some(Some((layout, sync_after)))`: at least one prior entry existed, and every
///   subresource in `target_sub` is uniformly in concrete `layout`.
/// - `Some(None)`: prior entries existed, but subresources are partially
///   uncovered, mixed across layouts, or left in `LAYOUT_UNDEFINED`.
pub(crate) fn resolve_in_list_range_state_rev(
    shape: [u32; 3],
    entries_rev: impl Iterator<Item = ([u32; 6], u32, u32)>,
    target_sub: [u32; 6],
) -> Option<Option<(u32, u32)>> {
    let [mips, slices, planes] = shape;
    let total = mips.checked_mul(slices)?.checked_mul(planes)?;
    if total == 0 {
        return None;
    }
    let mut tail_rev = Vec::new();
    for (sub, layout, sync_after) in entries_rev {
        if sub[0] == ALL_SUBRESOURCES || total == 1 {
            if tail_rev.is_empty() {
                return Some((layout != LAYOUT_UNDEFINED).then_some((layout, sync_after)));
            }
            tail_rev.push((WHOLE, layout, sync_after));
            break;
        }
        tail_rev.push((sub, layout, sync_after));
    }
    if tail_rev.is_empty() {
        return None;
    }
    // General subresource-exact check for partial mip/slice transitions.
    // `tail_rev` is ordered most-recent-first, so the first matching entry wins.
    let mut uniform = None;
    let mut combined_sync_after = SYNC_NONE;
    for subresource in 0..total {
        if !subresource_in_range(shape, target_sub, subresource) {
            continue;
        }
        let Some(&(_, layout, sync_after)) = tail_rev
            .iter()
            .find(|&&(sub, _, _)| subresource_in_range(shape, sub, subresource))
            .filter(|&&(_, layout, _)| layout != LAYOUT_UNDEFINED)
        else {
            return Some(None);
        };
        match uniform {
            None => uniform = Some(layout),
            Some(prev) if prev == layout => {}
            Some(_) => return Some(None),
        }
        combined_sync_after = if sync_after & (SYNC_ALL | SYNC_SPLIT) != 0 || combined_sync_after == SYNC_ALL {
            SYNC_ALL
        } else {
            combined_sync_after | sync_after
        };
    }
    Some(uniform.map(|layout| (layout, combined_sync_after)))
}

/// Narrow `(sync, access)` pair matching what a texture in `layout` can hold,
/// avoiding full-pipe `SYNC_ALL / ACCESS_COMMON` flushes for specific layouts.
fn layout_sync_access(layout: u32) -> (u32, u32) {
    match layout {
        LAYOUT_UNDEFINED => (SYNC_NONE, ACCESS_NO_ACCESS),
        LAYOUT_DEPTH_STENCIL_WRITE => (SYNC_DEPTH_STENCIL, ACCESS_DEPTH_STENCIL_WRITE | ACCESS_DEPTH_STENCIL_READ),
        LAYOUT_DEPTH_STENCIL_READ => (SYNC_DEPTH_STENCIL, ACCESS_DEPTH_STENCIL_READ),
        _ => s3_prior_layout_sync_access(layout).unwrap_or((SYNC_ALL, ACCESS_COMMON)),
    }
}

/// Direct-queue-legal `(SyncBefore, AccessBefore)` for an S3 pre-clear barrier transitioning
/// from a tracked layout into `LAYOUT_RENDER_TARGET`. Returns `None` for unsupported layouts
/// (`COMPUTE_QUEUE_*`, `VIDEO_*`, `LAYOUT_UNDEFINED`, unknown), forcing the
/// caller onto the safe `Ambiguous` + `FLUSH_FOR_RT_CLEAR` fallback.
fn s3_prior_layout_sync_access(layout: u32) -> Option<(u32, u32)> {
    match layout {
        LAYOUT_COMMON | 18 => Some((SYNC_ALL, ACCESS_COMMON)),
        LAYOUT_RENDER_TARGET => Some((SYNC_RENDER_TARGET, ACCESS_RENDER_TARGET)),
        LAYOUT_UNORDERED_ACCESS | LAYOUT_DIRECT_UNORDERED_ACCESS => {
            Some((SYNC_ALL_SHADING | SYNC_CLEAR_UAV, ACCESS_UNORDERED_ACCESS))
        }
        LAYOUT_SHADER_RESOURCE | LAYOUT_DIRECT_SHADER_RESOURCE => Some((SYNC_ALL_SHADING, ACCESS_SHADER_RESOURCE)),
        LAYOUT_GENERIC_READ => Some((SYNC_ALL_SHADING | SYNC_COPY, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE)),
        LAYOUT_DIRECT_GENERIC_READ => Some((
            SYNC_ALL_SHADING | SYNC_COPY | SYNC_RESOLVE,
            ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE | ACCESS_RESOLVE_SOURCE,
        )),
        LAYOUT_COPY_SOURCE | LAYOUT_DIRECT_COPY_SOURCE => Some((SYNC_COPY, ACCESS_COPY_SOURCE)),
        LAYOUT_COPY_DEST | 23 => Some((SYNC_COPY, ACCESS_COPY_DEST)),
        LAYOUT_RESOLVE_SOURCE => Some((SYNC_RESOLVE, ACCESS_RESOLVE_SOURCE)),
        LAYOUT_RESOLVE_DEST => Some((SYNC_RESOLVE, ACCESS_RESOLVE_DEST)),
        LAYOUT_SHADING_RATE_SOURCE => Some((SYNC_PIXEL_SHADING, ACCESS_SHADING_RATE_SOURCE)),
        _ => None,
    }
}

/// The two barriers that take the subresources `sub` of `texture` from
/// `layout` to the layout of `access` ([`ACCESS_COPY_SOURCE`],
/// [`ACCESS_COPY_DEST`] or [`ACCESS_SHADER_RESOURCE`]) and back.
pub(crate) fn around(texture: &ID3D12Resource, sub: [u32; 6], layout: u32, access: u32) -> [Texture; 2] {
    use windows::core::Interface;
    let (to, used) = match access {
        ACCESS_COPY_DEST => (LAYOUT_COPY_DEST, SYNC_COPY),
        ACCESS_SHADER_RESOURCE => (LAYOUT_SHADER_RESOURCE, SYNC_ALL_SHADING),
        _ => (LAYOUT_COPY_SOURCE, SYNC_COPY),
    };
    let resource = texture.as_raw();
    // (UNDEFINED holds no access, and is left and entered with no sync;
    // restore barriers use the exact stage/access of the restored layout.)
    let (sync, held) = layout_sync_access(layout);
    // These layouts previously entered a bracket with ALL. The caller may
    // be in a title list with a wider preceding barrier (including an H2
    // restore), so keep that coverage on entry and scope the restore.
    let (before_sync, before_access) = match layout {
        LAYOUT_DIRECT_UNORDERED_ACCESS
        | LAYOUT_DIRECT_SHADER_RESOURCE
        | LAYOUT_GENERIC_READ
        | LAYOUT_DIRECT_GENERIC_READ
        | LAYOUT_DIRECT_COPY_SOURCE
        | 23
        | LAYOUT_SHADING_RATE_SOURCE => (SYNC_ALL, ACCESS_COMMON),
        _ => (sync, held),
    };
    [
        Texture {
            sync: [before_sync, used],
            access: [before_access, access],
            layout: [layout, to],
            resource,
            sub,
            flags: 0,
        },
        Texture { sync: [used, sync], access: [access, held], layout: [to, layout], resource, sub, flags: 0 },
    ]
}

/// The two barriers around a compute write to `texture`'s first subresource,
/// from `LAYOUT_COMMON` to `LAYOUT_UNORDERED_ACCESS` and back.
pub(crate) fn around_uav(texture: &ID3D12Resource) -> [Texture; 2] {
    let resource = texture.as_raw();
    [
        Texture {
            sync: [SYNC_ALL, SYNC_ALL_SHADING],
            access: [ACCESS_COMMON, ACCESS_UNORDERED_ACCESS],
            layout: [LAYOUT_COMMON, LAYOUT_UNORDERED_ACCESS],
            resource,
            sub: [0; 6],
            flags: 0,
        },
        Texture {
            sync: [SYNC_ALL_SHADING, SYNC_ALL],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_COMMON],
            layout: [LAYOUT_UNORDERED_ACCESS, LAYOUT_COMMON],
            resource,
            sub: [0; 6],
            flags: 0,
        },
    ]
}

/// Diagnostics (the pass recorder's and the capture's copies inside a
/// title list): the two barriers around a copy out of the first
/// subresource of title texture `texture` where a command of the title's
/// in the list just used it with legacy state `last`
/// (`crate::host::HostList::last_use`), by the layout that use needs: a
/// target's, an unordered access view's, a written depth plane's. None
/// where the layout holds the copy's read: any use that reads the texture
/// through a shader's view ([`side`]), and unordered access to a depth
/// texture, which is its twin's. (Not told apart: a depth view that
/// writes the stencil plane alone, which has the depth plane in a read
/// layout; a depth view that writes no plane and is not sampled, whose
/// layout, DEPTH_STENCIL_READ, does not hold the copy's read.)
#[cfg(feature = "diagnostics")]
pub(crate) fn read_first(texture: &ID3D12Resource, last: u32, depth: bool) -> Option<[Texture; 2]> {
    let layout = match last {
        0x4 => LAYOUT_RENDER_TARGET,
        0x8 if !depth => LAYOUT_UNORDERED_ACCESS,
        0x10 => LAYOUT_DEPTH_STENCIL_WRITE,
        _ => return None,
    };
    Some(around(texture, [0, 0, 0, 0, 0, 0], layout, ACCESS_COPY_SOURCE))
}

/// One `Barrier` call of the texture barriers `barriers` into `list`, a
/// list of the layer's own (nothing for none).
pub(crate) fn record_textures(list: &ID3D12GraphicsCommandList, barriers: &[Texture]) {
    if barriers.is_empty() {
        return;
    }
    match list.cast::<ID3D12GraphicsCommandList7>() {
        Ok(list7) => record(&list7, &[], barriers),
        Err(e) => crate::host::fail(format_args!("a host list is no ID3D12GraphicsCommandList7 ({e})")),
    }
}

/// Like [`record_textures`], using an already-held `ID3D12GraphicsCommandList7`
/// to avoid a COM `QueryInterface` per call.
pub(crate) fn record_textures7(list7: &ID3D12GraphicsCommandList7, barriers: &[Texture]) {
    if !barriers.is_empty() {
        record(list7, &[], barriers);
    }
}

/// Records buffer and texture barriers together in a single `ID3D12GraphicsCommandList7::Barrier`
/// call (skipping when both slices are empty).
pub(crate) fn record_buffers_and_textures(
    list7: &ID3D12GraphicsCommandList7,
    buffers: &[Buffer],
    textures: &[Texture],
) {
    if buffers.is_empty() && textures.is_empty() {
        return;
    }
    if buffers.iter().all(buffer_legal) && textures.iter().all(texture_legal) {
        emit_buffers_and_textures(list7, buffers, textures);
    } else {
        record_buffers_and_textures_sanitized(list7, buffers, textures);
    }
}

#[cold]
fn record_buffers_and_textures_sanitized(
    list7: &ID3D12GraphicsCommandList7,
    buffers: &[Buffer],
    textures: &[Texture],
) {
    let buffers: Vec<Buffer> = buffers.iter().copied().map(sanitize_buffer).collect();
    let textures: Vec<Texture> = textures.iter().copied().map(sanitize_texture).collect();
    emit_buffers_and_textures(list7, &buffers, &textures);
}

#[inline]
fn emit_buffers_and_textures(
    list7: &ID3D12GraphicsCommandList7,
    buffers: &[Buffer],
    textures: &[Texture],
) {
    let mut groups = [D3D12_BARRIER_GROUP::default(), D3D12_BARRIER_GROUP::default()];
    let mut count = 0;
    if !buffers.is_empty() {
        groups[count] = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: buffers.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: buffers.as_ptr().cast() },
        };
        count += 1;
    }
    if !textures.is_empty() {
        groups[count] = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: textures.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: textures.as_ptr().cast() },
        };
        count += 1;
    }
    // SAFETY: an open list; `Buffer` has `D3D12_BUFFER_BARRIER`'s layout and
    // `Texture` has `D3D12_TEXTURE_BARRIER`'s layout; resources live while held by caller.
    unsafe { list7.Barrier(&groups[..count]) };
    if crate::mini_pix::active() {
        let deep = crate::perf_flags::deep_barriers();
        for b in buffers {
            crate::mini_pix::record_global_op(
                0,
                crate::mini_pix::OpKind::Barrier {
                    res_addr: b.resource as u64,
                    sb: b.sync[0],
                    sa: b.sync[1],
                    ab: b.access[0],
                    aa: b.access[1],
                    lb: 0,
                    la: 0,
                    site: "buf",
                    deep,
                },
            );
        }
        for t in textures {
            crate::mini_pix::record_global_op(
                0,
                crate::mini_pix::OpKind::Barrier {
                    res_addr: t.resource as u64,
                    sb: t.sync[0],
                    sa: t.sync[1],
                    ab: t.access[0],
                    aa: t.access[1],
                    lb: t.layout[0],
                    la: t.layout[1],
                    site: "tex",
                    deep,
                },
            );
        }
    }
}

/// The barriers that take the whole of a depth texture from the common
/// layout to DEPTH_STENCIL_WRITE and back: around the pass that draws a
/// depth plane's twin into the plane (`crate::host::HostList::twin_out`),
/// where an entry takes the whole texture out of UNORDERED_ACCESS.
pub(crate) fn depth_written(texture: &crate::resource::HostTexture) -> [Texture; 2] {
    use windows::core::Interface;
    let resource = texture.texture.as_raw();
    let (common, write) = (LAYOUT_COMMON, LAYOUT_DEPTH_STENCIL_WRITE);
    [
        Texture {
            sync: [SYNC_ALL, SYNC_DEPTH_STENCIL],
            access: [ACCESS_COMMON, ACCESS_DEPTH_STENCIL_WRITE],
            layout: [common, write],
            resource,
            sub: WHOLE,
            flags: 0,
        },
        Texture {
            sync: [SYNC_DEPTH_STENCIL, SYNC_ALL],
            access: [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_COMMON],
            layout: [write, common],
            resource,
            sub: WHOLE,
            flags: 0,
        },
    ]
}

/// A global barrier: sync before and after, access before and after
/// (`D3D12_GLOBAL_BARRIER`'s layout).
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct Global {
    pub(crate) sync: [u32; 2],
    pub(crate) access: [u32; 2],
}

/// What a group of an unknown type or an entry with a value outside the
/// title's mappings becomes: everything before, everything after.
pub(crate) const FULL: Global = Global { sync: [SYNC_ALL, SYNC_ALL], access: [ACCESS_COMMON, ACCESS_COMMON] };

impl Global {
    /// Whether what follows it reads indirect arguments behind it: SyncAfter
    /// covers execute-indirect and AccessAfter names indirect arguments or
    /// any access (the test vkd3d-proton makes,
    /// `d3d12_barrier_invalidates_indirect_arguments`).
    pub(crate) fn orders_indirect(&self) -> bool {
        self.sync[1] & (SYNC_ALL | SYNC_EXECUTE_INDIRECT) != 0
            && (self.access[1] == ACCESS_COMMON || self.access[1] & ACCESS_INDIRECT_ARGUMENT != 0)
    }

    /// Whether D3D12 takes its access pair in a global barrier. A global
    /// barrier changes no texture's layout, so it "may not be used in
    /// transitions that otherwise would require a layout change"
    /// (Microsoft's D3D12EnhancedBarriers.md, "Global Barriers"; the debug
    /// layer's id 1331, and the list does not close): the accesses a
    /// texture can be given, before and after together, must be ones a
    /// single layout allows ([`LAYOUTS`]; that this is the runtime's test
    /// is read from its two refusals, DEPTH_STENCIL_WRITE to
    /// SHADER_RESOURCE and the rule for COMMON, not from the
    /// specification). Any access before (COMMON) goes with any after
    /// alone, and NO_ACCESS is no global barrier's.
    fn global_takes(&self) -> bool {
        let [before, after] = self.access;
        if before == ACCESS_NO_ACCESS || after == ACCESS_NO_ACCESS {
            return false;
        }
        if before == ACCESS_COMMON {
            return after == ACCESS_COMMON;
        }
        let all_textures = LAYOUTS.iter().fold(0, |all, l| all | l);
        if after == ACCESS_COMMON {
            return (before & all_textures) & !LAYOUTS[0] == 0;
        }
        let textures = (before | after) & all_textures;
        LAYOUTS.iter().any(|layout| textures & !layout == 0)
    }

    /// Whether its values are in the image of the title's mappings.
    fn known(&self) -> bool {
        let access = |a: u32| a == ACCESS_NO_ACCESS || a & !ACCESS_IMAGE == 0;
        self.sync.iter().all(|&s| s & !SYNC_IMAGE == 0) && self.access.iter().all(|&a| access(a))
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn text(&self) -> String {
        format!(
            "sync {}>{} access {}>{}",
            sync_name(self.sync[0]),
            sync_name(self.sync[1]),
            access_name(self.access[0]),
            access_name(self.access[1])
        )
    }
}

#[cfg(feature = "diagnostics")]
const SYNC_NAMES: [(u32, &str); 19] = [
    (0x1, "ALL"),
    (0x2, "DRAW"),
    (0x4, "INDEX_INPUT"),
    (0x8, "VERTEX_SHADING"),
    (0x10, "PIXEL_SHADING"),
    (0x20, "DEPTH_STENCIL"),
    (0x40, "RENDER_TARGET"),
    (0x80, "COMPUTE_SHADING"),
    (0x100, "RAYTRACING"),
    (0x200, "COPY"),
    (0x400, "RESOLVE"),
    (0x800, "EXECUTE_INDIRECT"),
    (0x1000, "ALL_SHADING"),
    (0x2000, "NON_PIXEL_SHADING"),
    (0x4000, "EMIT_RTAS_POSTBUILD_INFO"),
    (0x8000, "CLEAR_UAV"),
    (0x80_0000, "BUILD_RTAS"),
    (0x100_0000, "COPY_RTAS"),
    (0x8000_0000, "SPLIT"),
];

#[cfg(feature = "diagnostics")]
const ACCESS_NAMES: [(u32, &str); 18] = [
    (0x1, "VERTEX_BUFFER"),
    (0x2, "CONSTANT_BUFFER"),
    (0x4, "INDEX_BUFFER"),
    (0x8, "RENDER_TARGET"),
    (0x10, "UNORDERED_ACCESS"),
    (0x20, "DEPTH_STENCIL_WRITE"),
    (0x40, "DEPTH_STENCIL_READ"),
    (0x80, "SHADER_RESOURCE"),
    (0x100, "STREAM_OUTPUT"),
    (0x200, "INDIRECT_ARGUMENT"),
    (0x400, "COPY_DEST"),
    (0x800, "COPY_SOURCE"),
    (0x1000, "RESOLVE_DEST"),
    (0x2000, "RESOLVE_SOURCE"),
    (0x4000, "RTAS_READ"),
    (0x8000, "RTAS_WRITE"),
    (0x1_0000, "SHADING_RATE_SOURCE"),
    (0x8000_0000, "NO_ACCESS"),
];

/// The names of the bits of `value`, joined by `|`; bits without a name in
/// hex; `zero` for none.
#[cfg(feature = "diagnostics")]
fn bit_names(value: u32, names: &[(u32, &str)], zero: &str) -> String {
    if value == 0 {
        return zero.to_owned();
    }
    let mut text = String::new();
    let mut left = value;
    for &(bit, name) in names {
        if value & bit != 0 {
            if !text.is_empty() {
                text.push('|');
            }
            text.push_str(name);
            left &= !bit;
        }
    }
    if left != 0 {
        if !text.is_empty() {
            text.push('|');
        }
        text.push_str(&format!("{left:#x}"));
    }
    text
}

#[cfg(feature = "diagnostics")]
fn sync_name(sync: u32) -> String {
    bit_names(sync, &SYNC_NAMES, "NONE")
}

#[cfg(feature = "diagnostics")]
fn access_name(access: u32) -> String {
    bit_names(access, &ACCESS_NAMES, "COMMON")
}

#[cfg(feature = "diagnostics")]
fn layout_name(layout: u32) -> String {
    if layout == u32::MAX { "UNDEFINED".to_owned() } else { layout.to_string() }
}

/// What a title call states, read.
#[derive(Default)]
pub(crate) struct Read {
    /// Entries kept, as global barriers, in the title's order.
    pub(crate) kept: Vec<Global>,
    /// Entries dropped: SyncBefore NONE; SyncAfter NONE (SyncBefore not).
    pub(crate) dropped: [u32; 2],
    /// Whether a kept entry orders execute-indirect after it
    /// ([`Global::orders_indirect`]).
    pub(crate) orders_indirect: bool,
    /// Kept entries given the clamp's read ([`Read::widen`]).
    widened: u32,
    /// Kept entries given any access ([`Read::host_access`]).
    any_access: u32,
    /// The call's texture entries as barriers on the host textures, in the
    /// title's order ([`Read::texture`]), and the host textures they
    /// borrow.
    textures: Vec<Texture>,
    copies: Vec<std::sync::Arc<crate::resource::HostTexture>>,
    /// What each of `textures` says of its texture to the list
    /// (`crate::host::HostList::stated`): its place in `copies`, and
    /// whether the entry goes to a layout the title writes it in (or the
    /// layer gives it zeros there).
    says: Vec<(usize, bool)>,
    /// The entries that take a depth texture with a colour twin into
    /// UNORDERED_ACCESS (true) or out of it: the texture's place in
    /// `copies`, its twin and the entry's subresource range. The twin is
    /// given what the depth texture holds behind the first kind, the depth
    /// texture what the twin holds ahead of the second (not where the
    /// other layout is UNDEFINED: nothing is held).
    twins: Vec<(bool, usize, std::sync::Arc<crate::resource::Twin>, [u32; 6])>,
    /// Texture entries whose texture has no host texture (the host refused
    /// it): not passed.
    refused: u32,
    /// The places in `textures` of the entries whose texture is
    /// [`Taken::Cleared`]: each is recorded first as a barrier to
    /// RENDER_TARGET, its subresources cleared to zero, then taken on to the
    /// layout the title named ([`title_groups`]).
    zeroed: Vec<usize>,
    /// As `zeroed`, of those that are [`Taken::Copied`]: recorded as the
    /// title states them, the zeros copied in behind ([`copied_batch`]).
    copied: Vec<usize>,
    /// `(texture_idx, PriorInList)` pairs resolved before `HostList::stated_all`
    /// appends this batch (reused across calls, matched by texture index).
    prior_in_list: Vec<(usize, PriorInList)>,
    promoted_clears: Vec<usize>,
    guide_discard: Option<(usize, [u32; 2], bool)>,
    guide_discard_flag: Option<(usize, [u32; 2], u32)>,
    /// The call is on a direct list, the only kind a target can be cleared
    /// on.
    direct: bool,
    /// Diagnostics: what the call's texture entries that name a whole
    /// texture state of its layout, one entry a texture in the title's
    /// order: the resource and the layout its last entry goes to; and the
    /// textures of the entries that name a range ([`stated`]).
    #[cfg(feature = "diagnostics")]
    told: Vec<(usize, u32)>,
    #[cfg(feature = "diagnostics")]
    ranged_named: Vec<usize>,
}

/// The groups of a title call `(count, groups)`, read into `read` (emptied
/// first). A group of an unknown type or with a record count outside
/// 1..=1024, a call of more than 256 groups, and an entry with a value
/// outside the title's mappings, become [`FULL`] (counted).
pub(crate) fn read(count: u32, groups: *const u8, read: &mut Read) {
    read.kept.clear();
    read.dropped = [0; 2];
    read.orders_indirect = false;
    read.widened = 0;
    read.any_access = 0;
    read.textures.clear();
    read.copies.clear();
    read.says.clear();
    read.twins.clear();
    read.refused = 0;
    read.zeroed.clear();
    read.copied.clear();
    read.prior_in_list.clear();
    read.promoted_clears.clear();
    read.guide_discard = None;
    read.guide_discard_flag = None;
    #[cfg(feature = "diagnostics")]
    {
        read.told.clear();
        read.ranged_named.clear();
    }
    if groups.is_null() || count > MOST_GROUPS {
        #[cfg(feature = "diagnostics")]
        stats::add(stats::UNKNOWN_GROUPS, 1);
        read.keep(FULL);
    } else {
        // SAFETY: the title passes `count` groups.
        let groups = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
        #[cfg(feature = "diagnostics")]
        let mut pairs = stats::PAIRS.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(feature = "diagnostics")]
        let pairs = pairs.get_or_insert_with(Default::default);
        #[cfg(feature = "diagnostics")]
        let mut objects = stats::OBJECTS.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(feature = "diagnostics")]
        let objects = objects.get_or_insert_with(Default::default);
        for group in groups {
            if group.records.is_null() || group.count == 0 || group.count > MOST_RECORDS {
                #[cfg(feature = "diagnostics")]
                stats::add(stats::UNKNOWN_GROUPS, 1);
                read.keep(FULL);
                continue;
            }
            match group.kind {
                GROUP_BUFFER => {
                    // SAFETY: the group holds `count` buffer barriers.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<BufferRecord>(), group.count as usize)
                    };
                    #[cfg(feature = "diagnostics")]
                    stats::add(stats::BUFFER_ENTRIES, u64::from(group.count));
                    for r in records {
                        let g = Global { sync: r.sync, access: r.access };
                        #[cfg(feature = "diagnostics")]
                        {
                            *pairs.entry(g).or_insert(0) += 1;
                            *objects.entry(r.resource).or_insert(0) += 1;
                        }
                        read.take(g);
                    }
                }
                GROUP_TEXTURE => {
                    // SAFETY: the group holds `count` texture barriers.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<TextureRecord>(), group.count as usize)
                    };
                    #[cfg(feature = "diagnostics")]
                    stats::add(stats::TEXTURE_ENTRIES, u64::from(group.count));
                    for r in records {
                        #[cfg(feature = "diagnostics")]
                        {
                            *pairs.entry(Global { sync: r.sync, access: r.access }).or_insert(0) += 1;
                            if r.sub[1] != 0 || r.sub[0] != ALL_SUBRESOURCES {
                                read.ranged_named.push(r.resource);
                            } else if let Some(t) = read.told.iter_mut().find(|t| t.0 == r.resource) {
                                t.1 = r.layout[1];
                            } else {
                                read.told.push((r.resource, r.layout[1]));
                            }
                        }
                        read.texture(r);
                    }
                }
                _ => {
                    #[cfg(feature = "diagnostics")]
                    stats::add(stats::UNKNOWN_GROUPS, 1);
                    read.keep(FULL);
                }
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    {
        stats::add(stats::PASSED, read.kept.len() as u64);
        stats::add(stats::DROPPED_BEFORE, u64::from(read.dropped[0]));
        stats::add(stats::DROPPED_AFTER, u64::from(read.dropped[1]));
        stats::add(stats::CALLS, 1);
        stats::add(stats::TEXTURES_PASSED, read.textures.len() as u64);
        stats::add(stats::TEXTURES_REFUSED, u64::from(read.refused));
        if read.kept.is_empty() && read.textures.is_empty() {
            stats::add(stats::EMPTY_CALLS, 1);
        }
        if read.orders_indirect {
            stats::add(stats::CALLS_ORDERING_INDIRECT, 1);
        }
    }
}

const BARRIER_FLAG_DISCARD: u32 = 1;

/// Queue-specific UAV / COMMON enhanced-barrier layout values that may touch a
/// depth texture's colour twin alongside generic `UNORDERED_ACCESS` / `COMMON`.
fn layout_touches_twin(layout: u32) -> bool {
    matches!(layout, LAYOUT_COMMON | LAYOUT_UNORDERED_ACCESS | 18 | 20 | 24 | 26)
}

/// True when an enhanced texture barrier is a pure read-after-read no-op on the
/// same read-only layout without discard flags or a depth-twin transfer.
#[inline]
fn is_noop_rar_texture(before_layout: u32, after_layout: u32, flags: u32, has_transfer: bool) -> bool {
    flags == 0
        && !has_transfer
        && before_layout == after_layout
        && matches!(
            before_layout,
            LAYOUT_GENERIC_READ
                | LAYOUT_DIRECT_GENERIC_READ
                | LAYOUT_SHADER_RESOURCE
                | LAYOUT_DIRECT_SHADER_RESOURCE
                | LAYOUT_DEPTH_STENCIL_READ
                | LAYOUT_COPY_SOURCE
                | LAYOUT_DIRECT_COPY_SOURCE
                | LAYOUT_COMPUTE_GENERIC_READ
                | LAYOUT_COMPUTE_SHADER_RESOURCE
                | LAYOUT_COMPUTE_COPY_SOURCE
                | LAYOUT_RESOLVE_SOURCE
                | LAYOUT_SHADING_RATE_SOURCE
        )
}

/// Whether `r`'s side `i` is a `LAYOUT_COMMON` transition with shader/all visibility
/// that could synchronize a depth texture's colour twin.
#[inline]
fn common_shading_side(layout: u32, access: u32, sync: u32) -> bool {
    layout == LAYOUT_COMMON
        && access == ACCESS_COMMON
        && (sync & (SYNC_ALL | SYNC_ALL_SHADING | SYNC_COMPUTE_SHADING | SYNC_PIXEL_SHADING) != 0)
}

/// Pure decision helper for a depth-twin texture barrier: returns
/// `(emit_global, twin_copy)` where `twin_copy` is `Some(true)` for `twin_in`
/// (`depth -> twin`), `Some(false)` for `twin_out` (`twin -> depth`), or `None`.
fn twin_barrier_actions(from: u32, to: u32, flags: u32) -> (bool, Option<bool>) {
    let emit_global = layout_touches_twin(from) || layout_touches_twin(to);
    let discarded = (flags & BARRIER_FLAG_DISCARD) != 0;
    let copy = if to == LAYOUT_UNORDERED_ACCESS
        && !discarded
        && !matches!(from, LAYOUT_UNORDERED_ACCESS | LAYOUT_UNDEFINED)
    {
        Some(true)
    } else if from == LAYOUT_UNORDERED_ACCESS
        && !discarded
        && !matches!(to, LAYOUT_UNORDERED_ACCESS | LAYOUT_UNDEFINED)
    {
        Some(false)
    } else {
        None
    };
    (emit_global, copy)
}

/// True when a title texture-barrier batch contains at least one outgoing depth twin (`!into`).
#[inline]
fn has_out_twins<T>(twins: &[(bool, usize, T, [u32; 6])]) -> bool {
    twins.iter().any(|t| !t.0)
}

/// Tighter global-barrier check for a depth-twin texture barrier: avoids emitting
/// a global barrier on non-shader `LAYOUT_COMMON` transitions (such as
/// `COMMON / NO_ACCESS -> DEPTH_STENCIL_WRITE`) while keeping every UAV and
/// shader-visible `COMMON` synchronization covered.
fn twin_needs_global(r: &TextureRecord) -> bool {
    let uav_or_queue_twin = |l: u32| matches!(l, LAYOUT_UNORDERED_ACCESS | 18 | 20 | 24 | 26);
    uav_or_queue_twin(r.layout[0])
        || uav_or_queue_twin(r.layout[1])
        || common_shading_side(r.layout[0], r.access[0], r.sync[0])
        || common_shading_side(r.layout[1], r.access[1], r.sync[1])
        || (r.access[0] | r.access[1]) & ACCESS_UNORDERED_ACCESS != 0
}

impl Read {
    /// The kept entries that order execute-indirect after them also order
    /// the clamp's read of the record, a compute shader's (`crate::indirect`)
    /// that stands between them and the fetch: SyncAfter EXECUTE_INDIRECT gets
    /// COMPUTE_SHADING, AccessAfter INDIRECT_ARGUMENT gets SHADER_RESOURCE.
    /// (vkd3d-proton's mapping of the two has both already; D3D12 does not
    /// promise it.)
    fn widen(&mut self) {
        for g in &mut self.kept {
            let before = *g;
            if g.sync[1] & SYNC_EXECUTE_INDIRECT != 0 {
                g.sync[1] |= SYNC_COMPUTE_SHADING;
            }
            if g.access[1] & ACCESS_INDIRECT_ARGUMENT != 0 {
                g.access[1] |= ACCESS_SHADER_RESOURCE;
            }
            self.widened += u32::from(*g != before);
        }
    }

    /// The kept entries whose access pair D3D12 refuses in a global barrier
    /// ([`Global::global_takes`]: the title states them of one buffer)
    /// keep their syncs, which order, and name any access before and
    /// after.
    fn host_access(&mut self) {
        for g in &mut self.kept {
            if !g.global_takes() {
                g.access = [ACCESS_COMMON, ACCESS_COMMON];
                self.any_access += 1;
            }
        }
        #[cfg(feature = "diagnostics")]
        stats::add(stats::ANY_ACCESS, u64::from(self.any_access));
    }

    /// Whether sync mask `sup` covers every stage in `sub`.
    #[inline]
    fn sync_covers(sup: u32, sub: u32) -> bool {
        if sup & SYNC_ALL != 0 {
            return true;
        }
        let expanded = if sup & SYNC_ALL_SHADING != 0 { sup | SYNC_SHADING_STAGES } else { sup };
        let sub_expanded = if sub & SYNC_ALL_SHADING != 0 { sub | SYNC_SHADING_STAGES } else { sub };
        sub_expanded & !expanded == 0
    }

    /// Whether access mask `sup` covers every cache access in `sub`,
    /// preserving `ACCESS_NO_ACCESS` (`0x8000_0000`) semantics.
    #[inline]
    fn access_covers(sup: u32, sub: u32) -> bool {
        sub == ACCESS_NO_ACCESS
            || sup == ACCESS_COMMON
            || (sup != ACCESS_NO_ACCESS && sub != ACCESS_COMMON && (sub & !sup) == 0)
    }

    /// Whether global barrier `sup` strictly subsumes `sub` (synchronizing all
    /// stages and flushing/invalidating all caches that `sub` does).
    #[inline]
    fn subsumes(sup: Global, sub: Global) -> bool {
        Self::sync_covers(sup.sync[0], sub.sync[0])
            && Self::sync_covers(sup.sync[1], sub.sync[1])
            && Self::access_covers(sup.access[0], sub.access[0])
            && Self::access_covers(sup.access[1], sub.access[1])
    }

    /// Deduplicates identical `(sync, access)` global barriers, merges
    /// compatible barriers with identical `sync` pairs, and drops any barrier
    /// strictly subsumed by a broader barrier in the same `Barrier` call.
    fn dedup_global(&mut self) {
        if self.kept.len() <= 1 {
            return;
        }
        if self.kept.contains(&FULL) {
            self.kept.clear();
            self.kept.push(FULL);
            return;
        }
        // Pass 1: exact dedup + same-sync compatible access union.
        let mut write = 0usize;
        for read in 0..self.kept.len() {
            let g = self.kept[read];
            let mut merged = false;
            for prev in &mut self.kept[..write] {
                if *prev == g {
                    merged = true;
                    break;
                }
                if prev.sync == g.sync
                    && prev.access[0] != ACCESS_NO_ACCESS
                    && prev.access[1] != ACCESS_NO_ACCESS
                    && g.access[0] != ACCESS_NO_ACCESS
                    && g.access[1] != ACCESS_NO_ACCESS
                {
                    let a0 = if prev.access[0] == ACCESS_COMMON || g.access[0] == ACCESS_COMMON {
                        ACCESS_COMMON
                    } else {
                        prev.access[0] | g.access[0]
                    };
                    let a1 = if prev.access[1] == ACCESS_COMMON || g.access[1] == ACCESS_COMMON {
                        ACCESS_COMMON
                    } else {
                        prev.access[1] | g.access[1]
                    };
                    let candidate = Global { sync: prev.sync, access: [a0, a1] };
                    if candidate.global_takes() {
                        *prev = candidate;
                        merged = true;
                        break;
                    }
                }
            }
            if !merged {
                self.kept[write] = g;
                write += 1;
            }
        }
        self.kept.truncate(write);
        if self.kept.len() <= 1 {
            return;
        }
        // Pass 2: drop barriers strictly subsumed by another kept barrier.
        let mut out = 0usize;
        let len = self.kept.len();
        for i in 0..len {
            let g = self.kept[i];
            let covered = (0..len).any(|j| j != i && Self::subsumes(self.kept[j], g) && (self.kept[j] != g || j < i));
            if !covered {
                self.kept[out] = g;
                out += 1;
            }
        }
        self.kept.truncate(out);
    }

    /// One texture entry of a group, as a barrier on the texture's host
    /// texture (made now if it is not: the module's notes), with what it
    /// says to the list and to the texture's twin.
    #[inline(never)]
    fn texture(&mut self, r: &TextureRecord) {
        use windows::core::Interface;
        let resource = r.resource as crate::object::This;
        const DISCARD_FLAG: u32 = 1;
        let is_undef_transition = r.layout[1] == LAYOUT_UNDEFINED && r.layout[0] != LAYOUT_UNDEFINED;
        let has_discard_flag = r.flags & DISCARD_FLAG != 0;
        let guide = (is_undef_transition || has_discard_flag)
            .then(|| crate::gbuffer::guide_slot(r.resource))
            .flatten();
        let aliased = guide.is_some() && crate::resource::alias_of(resource).is_some();
        let found = crate::resource::with_host_side(resource, |copy, twin| {
            // A texture of the layer's own (an object at a loaded handle,
            // `crate::resource::HostTexture::rest`): its uses move it.
            if copy.rest().is_some() {
                return;
            }
            let depth_unordered = crate::resource::depth_and_unordered(resource);
            let [before, after] = texture_sides(r.layout, r.access, r.sync, depth_unordered);
            let twin_copy = twin.and_then(|_| twin_barrier_actions(r.layout[0], r.layout[1], r.flags).1);
            if is_noop_rar_texture(before.0, after.0, r.flags, twin_copy.is_some()) {
                return;
            }
            let mut after = after;
            if let Some(slot) = guide {
                if has_discard_flag {
                    self.guide_discard_flag = Some((slot, r.layout, r.flags));
                }
                if is_undef_transition {
                    let kept = crate::gbuffer::keeps_guide_layout(r.layout, r.flags, true, copy.pooled(), aliased);
                    if kept {
                        after = (before.0, ACCESS_NO_ACCESS, SYNC_NONE);
                    }
                    self.guide_discard = Some((slot, r.layout, kept));
                }
            }
            let at = match self.copies.iter().position(|c| std::sync::Arc::ptr_eq(c, copy)) {
                Some(at) => at,
                None => {
                    self.copies.push(copy.clone());
                    self.copies.len() - 1
                }
            };
            if let Some(twin) = twin {
                if twin_needs_global(r) {
                    // The shaders' unordered access is the twin's, a texture the
                    // entry does not name: its sync and access also as a global
                    // barrier when touching UAV or shader-visible COMMON.
                    self.take(Global { sync: r.sync, access: r.access });
                }
                if let Some(into_twin) = twin_copy {
                    self.twins.push((into_twin, at, twin.clone(), r.sub));
                }
            }
            let mut zeros = false;
            let mut elided_known_zero = false;
            // (Only an entry out of the undefined layout takes a texture into
            // use; props are cached on `HostTexture`, so zero COM calls here.)
            if self.direct && r.layout[0] == LAYOUT_UNDEFINED && r.layout[1] != LAYOUT_UNDEFINED {
                let (made_flags, format, samples) = copy.discard_zero_props();
                if should_zero_on_discard(
                    discard_zero_mode(),
                    copy.pooled(),
                    copy.in_alias_pool(),
                    copy.clear_color().is_some(),
                    false,
                ) && let Some(taken) = taken(r.layout, r.flags, made_flags, format, samples)
                {
                    if matches!(taken, Taken::Cleared | Taken::Copied)
                        && s3_fast_clear_enabled()
                        && copy.clear_color_is_zero()
                        && copy.take_known_zero_at_birth()
                    {
                        elided_known_zero = true;
                        note_known_zero_elided();
                    } else {
                        note_taken(taken, copy, r.sub, r.layout[1]);
                        if taken == Taken::Cleared && copy.pooled_clearable_uav() {
                            self.promoted_clears.push(self.textures.len());
                        }
                        let list = match taken {
                            Taken::Cleared => Some(&mut self.zeroed),
                            Taken::Copied => Some(&mut self.copied),
                            _ => None,
                        };
                        zeros = list.is_some();
                        list.into_iter().for_each(|list| list.push(self.textures.len()));
                    }
                }
            }
            if !elided_known_zero {
                copy.clear_known_zero_at_birth();
            }
            self.textures.push(Texture {
                sync: [before.2, after.2],
                access: [before.1, after.1],
                layout: [before.0, after.0],
                resource: copy.texture.as_raw(),
                sub: r.sub,
                flags: r.flags,
            });
            self.says.push((at, zeros || written_layout(r.layout[1])));
        });
        if found.is_none() {
            self.refused += 1;
        }
    }

    fn keep(&mut self, g: Global) {
        self.orders_indirect |= g.orders_indirect();
        self.kept.push(g);
    }

    /// One entry of a group: kept, dropped, or made [`FULL`].
    fn take(&mut self, g: Global) {
        if !g.known() {
            #[cfg(feature = "diagnostics")]
            stats::add(stats::UNKNOWN_VALUES, 1);
            self.keep(FULL);
        } else if g.sync[0] == SYNC_NONE {
            self.dropped[0] += 1;
        } else if g.sync[1] == SYNC_NONE {
            self.dropped[1] += 1;
        } else {
            self.keep(g);
        }
    }
}

/// The ops line of a title call `(count, groups)` that [`read`] read into
/// `read`: each entry in the title's order, then what was kept, and what the
/// host was given (`recorded`).
#[cfg(feature = "diagnostics")]
pub(crate) fn describe(count: u32, groups: *const u8, read: &Read, recorded: &str) -> String {
    let mut text = String::from("title barriers:");
    if groups.is_null() || count > MOST_GROUPS {
        text.push_str(&format!(" {count} groups at {groups:?}: not read"));
    } else {
        // SAFETY: as in `read`.
        let groups = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
        let mut first = true;
        for group in groups {
            let mut entry = |s: String| {
                text.push_str(if first { " " } else { "; " });
                text.push_str(&s);
                first = false;
            };
            match group.kind {
                _ if group.records.is_null() || group.count == 0 || group.count > MOST_RECORDS => {
                    entry(format!("group of type {} with {} records: not read", group.kind, group.count))
                }
                GROUP_BUFFER => {
                    // SAFETY: as in `read`.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<BufferRecord>(), group.count as usize)
                    };
                    for r in records {
                        let range = if (r.offset, r.size) == (0, u64::MAX) {
                            String::new()
                        } else {
                            format!(" range {:#x}+{:#x}", r.offset, r.size)
                        };
                        entry(format!(
                            "buffer {:#x}{range} {}",
                            r.resource,
                            Global { sync: r.sync, access: r.access }.text()
                        ));
                    }
                }
                GROUP_TEXTURE => {
                    // SAFETY: as in `read`.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<TextureRecord>(), group.count as usize)
                    };
                    for r in records {
                        let s = r.sub;
                        entry(format!(
                            "texture {:#x} sub {}+{} {}+{} plane {}+{} {} layout {}>{} flags {:#x}",
                            r.resource,
                            s[0],
                            s[1],
                            s[2],
                            s[3],
                            s[4],
                            s[5],
                            Global { sync: r.sync, access: r.access }.text(),
                            layout_name(r.layout[0]),
                            layout_name(r.layout[1]),
                            r.flags
                        ));
                    }
                }
                kind => entry(format!("group of unknown type {kind} with {} records", group.count)),
            }
        }
    }
    let widened = if read.widened > 0 {
        format!(" ({} given COMPUTE_SHADING / SHADER_RESOURCE for the clamp's read)", read.widened)
    } else {
        String::new()
    };
    let widened = if read.any_access > 0 {
        format!("{widened} ({} given any access: pairs no global barrier takes)", read.any_access)
    } else {
        widened
    };
    text.push_str(&format!(
        " -> {} global{widened}, {} dropped (SyncBefore NONE {}, SyncAfter NONE {}){}; {recorded}",
        read.kept.len(),
        read.dropped[0] + read.dropped[1],
        read.dropped[0],
        read.dropped[1],
        if read.orders_indirect { ", orders execute-indirect" } else { "" },
    ));
    text
}

/// A wait of the layer's own: what follows it, and why.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Wait {
    /// Before a copy on the card (texture or general copy).
    CopyBefore,
    /// Before a buffer-only copy on the card (`copy_owned`, buffer readbacks).
    BufferCopyBefore,
    /// Between two copies on the card (`CopyAfter + CopyBefore` collapsed or
    /// through-buffer self-copy).
    CopyBetween,
    /// After a copy on the card (texture or general copy).
    CopyAfter,
    /// After a buffer-only copy on the card.
    BufferCopyAfter,
    /// Before the byte dump's copies (`LARP_DUMP_DRAW_BYTES`).
    #[cfg(feature = "diagnostics")]
    Dump,
}

impl Wait {
    /// The global barrier it is: from the accesses that may have written
    /// what follows reads, to the access that follows.
    ///
    /// A global barrier whose access before is any (COMMON) has any after:
    /// D3D12 refuses another (the list does not close; vkd3d-proton takes
    /// it), so such a wait names what follows by its sync.
    fn global(self) -> Global {
        let scoped = crate::perf_flags::deep_barriers();
        let buffer_sync = SYNC_INDEX_INPUT
            | SYNC_ALL_SHADING
            | SYNC_COPY
            | SYNC_EXECUTE_INDIRECT
            | SYNC_CLEAR_UAV
            | SYNC_BUILD_RTAS
            | SYNC_COPY_RTAS;
        let buffer_access = ACCESS_VERTEX_BUFFER
            | ACCESS_CONSTANT_BUFFER
            | ACCESS_INDEX_BUFFER
            | ACCESS_UNORDERED_ACCESS
            | ACCESS_SHADER_RESOURCE
            | ACCESS_INDIRECT_ARGUMENT
            | ACCESS_COPY_DEST
            | ACCESS_COPY_SOURCE
            | ACCESS_RTAS_READ
            | ACCESS_RTAS_WRITE;
        match self {
            Wait::BufferCopyBefore if scoped => Global {
                sync: [buffer_sync, SYNC_COPY],
                access: [buffer_access, ACCESS_COPY_SOURCE | ACCESS_COPY_DEST],
            },
            Wait::CopyBefore | Wait::BufferCopyBefore => {
                Global { sync: [SYNC_ALL, SYNC_COPY], access: [ACCESS_COMMON, ACCESS_COMMON] }
            }
            Wait::CopyBetween => Global {
                sync: [SYNC_COPY, SYNC_COPY],
                access: [ACCESS_COPY_SOURCE | ACCESS_COPY_DEST, ACCESS_COPY_SOURCE | ACCESS_COPY_DEST],
            },
            Wait::BufferCopyAfter if scoped => Global {
                sync: [SYNC_COPY, buffer_sync],
                access: [ACCESS_COPY_SOURCE | ACCESS_COPY_DEST, buffer_access],
            },
            Wait::CopyAfter | Wait::BufferCopyAfter => {
                Global { sync: [SYNC_COPY, SYNC_ALL], access: [ACCESS_COPY_SOURCE | ACCESS_COPY_DEST, ACCESS_COMMON] }
            }
            #[cfg(feature = "diagnostics")]
            Wait::Dump => Global { sync: [SYNC_ALL, SYNC_COPY], access: [ACCESS_COMMON, ACCESS_COMMON] },
        }
    }

    #[cfg(feature = "diagnostics")]
    fn name(self) -> &'static str {
        match self {
            Wait::CopyBefore => "before a copy on the card",
            Wait::BufferCopyBefore => "before a buffer copy on the card",
            Wait::CopyBetween => "between the copies through a list buffer",
            Wait::CopyAfter => "after a copy on the card",
            Wait::BufferCopyAfter => "after a buffer copy on the card",
            Wait::Dump => "before the dump's copies of the draw above",
        }
    }

    #[cfg(feature = "diagnostics")]
    fn site(self) -> usize {
        match self {
            Wait::CopyBefore | Wait::BufferCopyBefore => stats::SITE_COPY_BEFORE,
            Wait::CopyBetween => stats::SITE_COPY_BETWEEN,
            Wait::CopyAfter | Wait::BufferCopyAfter => stats::SITE_COPY_AFTER,
            Wait::Dump => stats::SITE_DUMP,
        }
    }
}

/// Texture layouts that compute dispatches can use without graphics-only writes
/// (never RT/DSV/copy-dest).
fn compute_layout(layout: u32) -> bool {
    matches!(
        layout,
        LAYOUT_COMMON
            | LAYOUT_GENERIC_READ
            | LAYOUT_UNORDERED_ACCESS
            | LAYOUT_SHADER_RESOURCE
            | LAYOUT_DIRECT_GENERIC_READ
    )
}

/// (Loom C51A/C67B) Narrows pure-compute-writer shading (and `SHADING | COPY` read)
/// `SyncAfter` on global and UAV-to-read texture barriers before a compute `Dispatch`
/// to `SYNC_COMPUTE_SHADING` (preserving `SYNC_COPY` where present), returning
/// `(narrowed_count, deferred_gfx_access_mask, deferred_gfx_common)`.
///
/// Only barriers whose `SyncBefore`/`AccessBefore` are proved compute UAV writes
/// (`SYNC_COMPUTE_SHADING / ACCESS_UNORDERED_ACCESS`) are narrowed: `flush_slow()`
/// replays deferred graphics visibility with
/// `SYNC_COMPUTE_SHADING / ACCESS_UNORDERED_ACCESS -> SYNC_ALL_SHADING`, and
/// `deferred_gfx_common` tracks `AccessAfter == ACCESS_COMMON (0)` explicitly so
/// zero-valued `COMMON` obligations are never lost or narrowed by bitwise OR.
fn narrow_sync_after_for_dispatch(globals: &mut [Global], textures: &mut [Texture]) -> (u32, u32, bool) {
    let mut n = 0u32;
    let mut deferred = 0u32;
    let mut deferred_common = false;
    for g in globals.iter_mut() {
        let before_compute_uav = g.sync[0] == SYNC_COMPUTE_SHADING && g.access[0] == ACCESS_UNORDERED_ACCESS;
        if !before_compute_uav {
            continue;
        }
        let after = g.sync[1];
        let wider = after & !SYNC_COMPUTE_SHADING != 0 && after & SYNC_HAS_COMPUTE != 0;
        let shading_only = after & !SYNC_SHADING == 0;
        let access_ok = g.access[1] == ACCESS_COMMON || g.access[1] & !ACCESS_COMPUTE == 0;
        if wider && shading_only && access_ok {
            g.sync[1] = SYNC_COMPUTE_SHADING;
            if g.access[1] == ACCESS_COMMON {
                deferred_common = true;
            } else {
                deferred |= g.access[1];
            }
            n += 1;
        } else if (after & SYNC_HAS_COMPUTE != 0)
            && (after & !(SYNC_SHADING | SYNC_COPY) == 0)
            && (after & SYNC_SHADING & !SYNC_COMPUTE_SHADING != 0)
        {
            if g.access[1] == ACCESS_COMMON {
                g.sync[1] = SYNC_COMPUTE_SHADING | (after & SYNC_COPY);
                deferred_common = true;
                n += 1;
            } else {
                let rem = g.access[1] & !ACCESS_COPY_SOURCE;
                if rem != 0 && (rem & !ACCESS_COMPUTE == 0) {
                    // (Loom C67B) Mirror C51A for global barriers carrying `SYNC_ALL_SHADING | SYNC_COPY`.
                    g.sync[1] = SYNC_COMPUTE_SHADING | (after & SYNC_COPY);
                    deferred |= rem;
                    n += 1;
                }
            }
        }
    }
    for t in textures.iter_mut() {
        let before_compute_uav = t.sync[0] == SYNC_COMPUTE_SHADING
            && t.access[0] == ACCESS_UNORDERED_ACCESS
            && t.layout[0] == LAYOUT_UNORDERED_ACCESS;
        if !before_compute_uav {
            continue;
        }
        let after = t.sync[1];
        let wider = after & !SYNC_COMPUTE_SHADING != 0 && after & SYNC_HAS_COMPUTE != 0;
        let shading_only = after & !SYNC_SHADING == 0;
        let access_ok = t.access[1] == ACCESS_COMMON || t.access[1] & !ACCESS_COMPUTE == 0;
        if wider && shading_only && access_ok && compute_layout(t.layout[1]) {
            t.sync[1] = SYNC_COMPUTE_SHADING;
            if t.access[1] == ACCESS_COMMON {
                deferred_common = true;
            } else {
                deferred |= t.access[1];
            }
            n += 1;
        } else if t.layout[1] == LAYOUT_GENERIC_READ
            && (after & SYNC_HAS_COMPUTE != 0)
            && (after & !(SYNC_SHADING | SYNC_COPY) == 0)
            && (after & SYNC_SHADING & !SYNC_COMPUTE_SHADING != 0)
        {
            if t.access[1] == ACCESS_COMMON {
                t.sync[1] = SYNC_COMPUTE_SHADING | (after & SYNC_COPY);
                deferred_common = true;
                n += 1;
            } else {
                let rem = t.access[1] & !ACCESS_COPY_SOURCE;
                if rem != 0 && (rem & !ACCESS_COMPUTE == 0) {
                    // (Loom C51A) `side()` adds SYNC_COPY|ACCESS_COPY_SOURCE to GENERIC_READ
                    // transitions; preserve SYNC_COPY while narrowing graphics shading to
                    // COMPUTE_SHADING and deferring graphics shader-resource sync.
                    t.sync[1] = SYNC_COMPUTE_SHADING | (after & SYNC_COPY);
                    deferred |= rem;
                    n += 1;
                }
            }
        }
    }
    (n, deferred, deferred_common)
}

/// Whether deep barrier refinement drops this same-layout read-to-read barrier.
pub(crate) fn elides_deep_read_barrier(t: &Texture) -> bool {
    const READ_ONLY_TEX: u32 =
        ACCESS_SHADER_RESOURCE | ACCESS_DEPTH_STENCIL_READ | ACCESS_COPY_SOURCE | ACCESS_RESOLVE_SOURCE;
    t.layout[0] == t.layout[1]
        && t.layout[0] != LAYOUT_UNDEFINED
        && t.flags == 0
        && t.access[0] != ACCESS_COMMON
        && t.access[1] != ACCESS_COMMON
        && (t.access[0] & !READ_ONLY_TEX == 0)
        && (t.access[1] & !READ_ONLY_TEX == 0)
}

/// Drops same-layout read-only no-ops and narrows SyncBefore on pure
/// render-target and depth-stencil writes (Loom C51B).
fn refine_textures(textures: &mut Vec<Texture>) -> u32 {
    let mut changed = 0u32;
    textures.retain_mut(|t| {
        if elides_deep_read_barrier(t) {
            changed += 1;
            return false;
        }
        if t.layout[0] == LAYOUT_RENDER_TARGET
            && t.access[0] == ACCESS_RENDER_TARGET
            && t.sync[0] != SYNC_RENDER_TARGET
            && (t.sync[0] & (SYNC_ALL | SYNC_ALL_SHADING | SYNC_RENDER_TARGET) != 0)
        {
            t.sync[0] = SYNC_RENDER_TARGET;
            changed += 1;
        } else if t.layout[0] == LAYOUT_DEPTH_STENCIL_WRITE
            && t.access[0] == ACCESS_DEPTH_STENCIL_WRITE
            && t.sync[0] != SYNC_DEPTH_STENCIL
            && (t.sync[0] & (SYNC_ALL | SYNC_ALL_SHADING | SYNC_DEPTH_STENCIL) != 0)
        {
            t.sync[0] = SYNC_DEPTH_STENCIL;
            changed += 1;
        }
        true
    });
    changed
}

/// Expands D3D12 compound barrier sync masks into their constituent stage bits
/// so wider scopes accurately subsume narrower ones.
fn sync_expand(sync: u32) -> u32 {
    let mut s = sync;
    if s & SYNC_ALL != 0 {
        return u32::MAX & !SYNC_SPLIT;
    }
    if s & SYNC_DRAW != 0 {
        s |= SYNC_INDEX_INPUT
            | SYNC_VERTEX_SHADING
            | SYNC_PIXEL_SHADING
            | SYNC_DEPTH_STENCIL
            | SYNC_RENDER_TARGET;
    }
    if s & SYNC_ALL_SHADING != 0 {
        s |= SYNC_VERTEX_SHADING
            | SYNC_PIXEL_SHADING
            | SYNC_COMPUTE_SHADING
            | SYNC_RAYTRACING
            | SYNC_NON_PIXEL_SHADING;
    }
    if s & SYNC_NON_PIXEL_SHADING != 0 {
        s |= SYNC_VERTEX_SHADING | SYNC_COMPUTE_SHADING | SYNC_RAYTRACING;
    }
    s
}

fn sync_covers(big: u32, small: u32) -> bool {
    if (big | small) & SYNC_SPLIT != 0 {
        return big == small;
    }
    if big & SYNC_ALL != 0 {
        return true;
    }
    let big_e = sync_expand(big);
    let small_e = sync_expand(small);
    (big_e & small_e) == small_e
}

fn access_covers(big: u32, small: u32) -> bool {
    if big == ACCESS_NO_ACCESS || small == ACCESS_NO_ACCESS {
        return big == small;
    }
    big == ACCESS_COMMON || (small != ACCESS_COMMON && (big & small) == small)
}

/// Whether global barrier `big` strictly covers every stage and access of `small`.
fn global_subsumes(big: Global, small: Global) -> bool {
    sync_covers(big.sync[0], small.sync[0])
        && sync_covers(big.sync[1], small.sync[1])
        && access_covers(big.access[0], small.access[0])
        && access_covers(big.access[1], small.access[1])
}

/// Drops any global barrier already subsumed by a wider global in `globals`.
fn subsume_globals(globals: &mut Vec<Global>) {
    if globals.len() <= 1 {
        return;
    }
    let mut kept: Vec<Global> = Vec::with_capacity(globals.len());
    for g in globals.drain(..) {
        if kept.iter().any(|&prev| global_subsumes(prev, g)) {
            continue;
        }
        kept.retain(|&prev| !global_subsumes(g, prev));
        kept.push(g);
    }
    *globals = kept;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TitleGroupPrePush {
    None,
    RecordPendingOnly,
    FullFlush,
}

/// (Loom C50A/C51/C56/C67A/C67B) Back-to-back title, RT, and copy barrier entries
/// buffered on a [`HostList`] until the next GPU command.
#[derive(Default)]
pub(crate) struct PendingBarriers {
    globals: Vec<Global>,
    textures: Vec<Texture>,
    calls: u32,
    /// Non-COMMON access mask for deferred `SYNC_COMPUTE_SHADING -> SYNC_ALL_SHADING` sync.
    deferred_gfx_access: u32,
    /// Explicit flag for deferred `AccessAfter == ACCESS_COMMON (0)` graphics visibility
    /// (since `ACCESS_COMMON == 0` cannot be distinguished from empty in `deferred_gfx_access`).
    deferred_gfx_common: bool,
    /// Deferred post-build/post-copy RT barrier for disjoint pure-BLAS or pure-TLAS batches.
    deferred_rt: bool,
    /// True when the in-flight deferred RT batch is top-level (TLAS); never overlap BLAS with TLAS.
    deferred_rt_is_top: bool,
    /// Scratch + destination GPU VA ranges `[start, end)` of the in-flight RT batch.
    rt_ranges: Vec<(u64, u64)>,
    /// Deferred post-copy barrier (`BufferCopyAfter` / `CopyAfter`) for collapsing
    /// back-to-back copies into `CopyBetween` and subsuming into title barriers.
    deferred_copy_after: Option<Wait>,
}

/// Count of `CopyAfter + CopyBefore` pairs collapsed into `CopyBetween` or subsumed (Loom C56).
static COPY_BATCH_COLLAPSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) static STORE_PROV_READONLY_DISPATCHES: AtomicU64 = AtomicU64::new(0);
pub(crate) static STORE_PROV_READONLY_UAV_BINDS_SKIPPED: AtomicU64 = AtomicU64::new(0);
static STORE_PROV_UAV_BARRIERS_ELIDED: AtomicU64 = AtomicU64::new(0);

struct StoreProvTlsCounters {
    readonly_dispatches: std::cell::Cell<u64>,
    readonly_uav_binds_skipped: std::cell::Cell<u64>,
}

impl StoreProvTlsCounters {
    fn flush(&self) {
        let dispatches = self.readonly_dispatches.replace(0);
        let binds = self.readonly_uav_binds_skipped.replace(0);
        if dispatches != 0 {
            STORE_PROV_READONLY_DISPATCHES.fetch_add(dispatches, Ordering::Relaxed);
        }
        if binds != 0 {
            STORE_PROV_READONLY_UAV_BINDS_SKIPPED.fetch_add(binds, Ordering::Relaxed);
        }
    }
}

impl Drop for StoreProvTlsCounters {
    fn drop(&mut self) {
        self.flush();
    }
}

thread_local! {
    static STORE_PROV_TLS: StoreProvTlsCounters = const {
        StoreProvTlsCounters {
            readonly_dispatches: std::cell::Cell::new(0),
            readonly_uav_binds_skipped: std::cell::Cell::new(0),
        }
    };
}

#[inline]
fn note_store_prov_readonly_dispatch() {
    STORE_PROV_TLS.with(|c| c.readonly_dispatches.set(c.readonly_dispatches.get().wrapping_add(1)));
}

#[inline]
pub(crate) fn note_store_prov_readonly_uav_bind_skipped() {
    STORE_PROV_TLS.with(|c| c.readonly_uav_binds_skipped.set(c.readonly_uav_binds_skipped.get().wrapping_add(1)));
}

pub(crate) fn flush_store_prov_tls_counters() {
    let _ = STORE_PROV_TLS.try_with(StoreProvTlsCounters::flush);
}

#[cfg(test)]
mod store_prov_tls_tests {
    use super::*;
    use std::{hint::black_box, sync::Barrier, thread, time::Instant};

    #[test]
    fn store_provenance_tls_flush_and_thread_exit_keep_exact_totals() {
        const WORKERS: u64 = 4;
        let read = || (
            STORE_PROV_READONLY_DISPATCHES.load(Ordering::Relaxed),
            STORE_PROV_READONLY_UAV_BINDS_SKIPPED.load(Ordering::Relaxed),
        );
        let before = read();
        let flushed = Barrier::new(WORKERS as usize + 1);
        let checked = Barrier::new(WORKERS as usize + 1);
        thread::scope(|scope| {
            let workers: Vec<_> = (1..=WORKERS).map(|work| {
                let (flushed, checked) = (&flushed, &checked);
                scope.spawn(move || {
                    for _ in 0..work {
                        note_store_prov_readonly_dispatch();
                    }
                    for _ in 0..work * 2 {
                        note_store_prov_readonly_uav_bind_skipped();
                    }
                    flush_store_prov_tls_counters();
                    flush_store_prov_tls_counters();
                    flushed.wait();
                    checked.wait();
                    for _ in 0..work {
                        note_store_prov_readonly_dispatch();
                        note_store_prov_readonly_uav_bind_skipped();
                    }
                })
            }).collect();
            let sum: u64 = (1..=WORKERS).sum();
            flushed.wait();
            let after_flush = read();
            checked.wait();
            for worker in workers {
                worker.join().unwrap();
            }
            assert_eq!(after_flush, (before.0 + sum, before.1 + 2 * sum));
        });
        let sum: u64 = (1..=WORKERS).sum();
        assert_eq!(read(), (before.0 + 2 * sum, before.1 + 3 * sum));
    }

    #[test]
    #[ignore = "timing-only four-thread counter benchmark"]
    fn store_provenance_four_thread_counter_microbench() {
        const WORKERS: usize = 4;
        const EVENTS_PER_WORKER: usize = 577_500;
        const EVENTS_PER_LIST: usize = 256;
        let atomic = AtomicU64::new(0);
        let mut samples = [[0.0; 9]; 2];
        for repeat in 0..=samples[0].len() {
            for shift in 0..samples.len() {
                let arm = (repeat + shift) % samples.len();
                let start_gate = Barrier::new(WORKERS + 1);
                let batched_before = STORE_PROV_READONLY_UAV_BINDS_SKIPPED.load(Ordering::Relaxed);
                atomic.store(0, Ordering::Relaxed);
                let elapsed = thread::scope(|scope| {
                    let workers: Vec<_> = (0..WORKERS).map(|_| {
                        let (start_gate, atomic) = (&start_gate, &atomic);
                        scope.spawn(move || {
                            start_gate.wait();
                            let mut remaining = EVENTS_PER_WORKER;
                            while remaining != 0 {
                                let events = remaining.min(EVENTS_PER_LIST);
                                if arm == 0 {
                                    for _ in 0..events {
                                        black_box(());
                                        atomic.fetch_add(1, Ordering::Relaxed);
                                    }
                                } else {
                                    for _ in 0..events {
                                        black_box(());
                                        note_store_prov_readonly_uav_bind_skipped();
                                    }
                                    flush_store_prov_tls_counters();
                                }
                                remaining -= events;
                            }
                        })
                    }).collect();
                    let start = Instant::now();
                    start_gate.wait();
                    for worker in workers {
                        worker.join().unwrap();
                    }
                    start.elapsed()
                });
                let expected = (WORKERS * EVENTS_PER_WORKER) as u64;
                let count = if arm == 0 {
                    atomic.load(Ordering::Relaxed)
                } else {
                    STORE_PROV_READONLY_UAV_BINDS_SKIPPED.load(Ordering::Relaxed) - batched_before
                };
                assert_eq!(count, expected);
                if repeat != 0 {
                    samples[arm][repeat - 1] = elapsed.as_secs_f64() * 1e9 / expected as f64;
                }
            }
        }
        for (name, mut ns) in ["atomic", "tls-batched"].into_iter().zip(samples) {
            ns.sort_unstable_by(f64::total_cmp);
            eprintln!("[store-provenance-counters] workers={WORKERS} events/worker={EVENTS_PER_WORKER} arm={name} median={:.2} p10={:.2} p90={:.2} ns/event", ns[4], ns[0], ns[8]);
        }
    }
}

pub(crate) fn store_provenance_report() {
    if crate::perf_flags::store_provenance() {
        flush_store_prov_tls_counters();
        tracing::debug!(
            store_prov_readonly_dispatches = STORE_PROV_READONLY_DISPATCHES.load(Ordering::Relaxed),
            store_prov_readonly_uav_binds_skipped = STORE_PROV_READONLY_UAV_BINDS_SKIPPED.load(Ordering::Relaxed),
            store_prov_uav_barriers_elided = STORE_PROV_UAV_BARRIERS_ELIDED.load(Ordering::Relaxed),
            "shader store provenance"
        );
    }
}

const COMPUTE_UAV: Global = Global {
    sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
    access: [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
};

/// The compute sync scope orders all compute work, including SRV and CBV
/// reads before a later UAV write. Only resource-free dispatches preserve
/// the proof that a second identical barrier adds no dependency.
fn exact_compute_uav(globals: &[Global], textures: &[Texture]) -> bool {
    textures.is_empty() && globals == [COMPUTE_UAV]
}

pub(crate) fn mark_dispatch(list: &HostList, read_only: bool, resource_free: bool) {
    if read_only {
        note_store_prov_readonly_dispatch();
    }
    if resource_free {
        list.mark_dispatch_without_resources();
    } else {
        list.mark_work();
    }
}

#[allow(dead_code)]
pub(crate) fn take_copy_batch_collapsed() -> u64 {
    COPY_BATCH_COLLAPSED.swap(0, std::sync::atomic::Ordering::Relaxed)
}

/// Scoped post-build/post-copy Enhanced Barrier for deferred RT batches (Loom C50A/C67A).
#[inline]
fn rt_post_global(is_compute_list: bool) -> Global {
    let shading = if is_compute_list { SYNC_COMPUTE_SHADING } else { SYNC_ALL_SHADING };
    Global {
        sync: [
            SYNC_BUILD_RTAS | SYNC_COPY_RTAS | SYNC_COMPUTE_SHADING,
            shading | SYNC_BUILD_RTAS | SYNC_COPY_RTAS | SYNC_COPY,
        ],
        access: [
            ACCESS_RTAS_WRITE | ACCESS_UNORDERED_ACCESS,
            ACCESS_RTAS_READ | ACCESS_SHADER_RESOURCE | ACCESS_UNORDERED_ACCESS | ACCESS_COPY_SOURCE,
        ],
    }
}

/// True if any half-open range `[s, e)` in `a` overlaps any range in `b`.
fn ranges_overlap(a: &[(u64, u64)], b: &[(u64, u64)]) -> bool {
    a.iter().any(|&(s1, e1)| b.iter().any(|&(s2, e2)| s1 < e2 && s2 < e1))
}

/// True if any half-open range `[s, e)` in `incoming` overlaps any range in
/// `sorted` (which must be sorted ascending by start and coalesced).
fn ranges_overlap_sorted(sorted: &[(u64, u64)], incoming: &[(u64, u64)]) -> bool {
    if sorted.is_empty() || incoming.is_empty() {
        return false;
    }
    let min_s = sorted[0].0;
    let max_e = sorted[sorted.len() - 1].1;
    for &(s, e) in incoming {
        if e <= s || e <= min_s || s >= max_e {
            continue;
        }
        let idx = sorted.partition_point(|&(es, _)| es < e);
        if idx > 0 && sorted[idx - 1].1 > s {
            return true;
        }
    }
    false
}

/// Inserts `incoming` into `dst` and keeps `dst` sorted ascending and coalesced
/// (merging overlapping or touching half-open intervals `[s1, e1)` and `[s2, e2)`).
fn merge_sorted_ranges(dst: &mut Vec<(u64, u64)>, incoming: &[(u64, u64)]) {
    if incoming.is_empty() {
        return;
    }
    dst.extend(incoming.iter().copied().filter(|&(s, e)| s < e));
    if dst.len() <= 1 {
        return;
    }
    dst.sort_unstable_by_key(|&(s, _)| s);
    let mut write = 0usize;
    for read in 1..dst.len() {
        let (s, e) = dst[read];
        if s <= dst[write].1 {
            if e > dst[write].1 {
                dst[write].1 = e;
            }
        } else {
            write += 1;
            dst[write] = (s, e);
        }
    }
    dst.truncate(write + 1);
}

// SAFETY: `Texture.resource` points to a live `HostTexture` retained by `HostList::stated` until reset.
unsafe impl Send for PendingBarriers {}

impl PendingBarriers {
    pub(crate) fn clear(&mut self) {
        self.clear_pending();
        self.deferred_gfx_access = 0;
        self.deferred_gfx_common = false;
        self.deferred_rt = false;
        self.deferred_rt_is_top = false;
        self.rt_ranges.clear();
        self.deferred_copy_after = None;
    }

    #[inline]
    fn has_deferred_gfx_sync(&self) -> bool {
        self.deferred_gfx_common || self.deferred_gfx_access != 0
    }

    /// Replays any pending deferred compute->graphics global barrier into
    /// `self.globals` (unless already subsumed by a buffered global) and clears
    /// the deferred graphics obligation.
    fn replay_deferred_gfx(&mut self) {
        if !self.has_deferred_gfx_sync() {
            return;
        }
        // `ACCESS_COMMON` (`0`) covers all shader/common accesses and absorbs narrower bits.
        let after_access = if self.deferred_gfx_common {
            ACCESS_COMMON
        } else {
            self.deferred_gfx_access
        };
        let g = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, after_access],
        };
        if !self.globals.iter().any(|e| global_subsumes(*e, g)) {
            self.globals.push(g);
        }
        self.deferred_gfx_access = 0;
        self.deferred_gfx_common = false;
    }

    fn clear_pending(&mut self) {
        self.globals.clear();
        self.textures.clear();
        self.calls = 0;
    }

    /// Resolves deferred RT, copy-after, and compute->graphics barriers into
    /// `self.globals` and subsumes redundant globals so callers can record
    /// `(self.globals, self.textures)` and call `self.clear_pending()`.
    fn prepare_flush(&mut self, is_compute_list: impl FnOnce() -> bool) -> bool {
        if self.deferred_rt {
            self.globals.push(rt_post_global(is_compute_list()));
            self.deferred_rt = false;
            self.deferred_rt_is_top = false;
            self.rt_ranges.clear();
        }
        if let Some(cw) = self.deferred_copy_after.take() {
            let g = cw.global();
            if self.globals.iter().any(|e| global_subsumes(*e, g)) {
                COPY_BATCH_COLLAPSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            } else {
                self.globals.push(g);
            }
        }
        self.replay_deferred_gfx();
        if !self.globals.is_empty() || !self.textures.is_empty() {
            subsume_globals(&mut self.globals);
            true
        } else {
            false
        }
    }

    /// Decides what must be drained before buffering a title barrier group with `incoming` textures.
    /// A deferred `CopyAfter` / `BufferCopyAfter` must be flushed in its own `Barrier()` call
    /// before any incoming title texture transition (even without a pending-texture conflict),
    /// because barriers inside a single `Barrier()` call are unordered against each other.
    #[inline]
    fn title_group_pre_push(&self, incoming: &[Texture]) -> TitleGroupPrePush {
        if self.deferred_copy_after.is_some() && !incoming.is_empty() {
            TitleGroupPrePush::FullFlush
        } else if self.conflicts_texture(incoming) {
            if self.deferred_rt || self.deferred_copy_after.is_some() {
                TitleGroupPrePush::FullFlush
            } else {
                TitleGroupPrePush::RecordPendingOnly
            }
        } else {
            TitleGroupPrePush::None
        }
    }

    /// Whether any texture in `incoming` names a resource already buffered in `self.textures`.
    fn conflicts_texture(&self, incoming: &[Texture]) -> bool {
        !self.textures.is_empty()
            && incoming.iter().any(|t| self.textures.iter().any(|p| p.resource == t.resource))
    }

    /// Appends `globals` (deduplicating and dropping subsumed entries) and `textures`.
    fn push(&mut self, globals: &[Global], textures: &[Texture]) {
        for &g in globals {
            if self.globals.iter().any(|&prev| global_subsumes(prev, g)) {
                continue;
            }
            self.globals.retain(|&prev| !global_subsumes(g, prev));
            self.globals.push(g);
        }
        self.textures.extend_from_slice(textures);
        self.calls += 1;
    }
}

/// Outcome of [`prepare_blas_batch`] for telemetry and barrier elision (Loom C50A/C67A).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BlasBatchPrep {
    /// Disjoint consecutive same-level RT batch: prior deferred RT barrier kept, pre-build barrier skipped.
    Overlap,
    /// First RT batch (no prior deferred RT barrier of the same level on this list).
    First,
    /// Prior deferred RT barrier existed, but pending title barriers or deferred gfx work forced a flush.
    PendingBarrier,
    /// Prior deferred RT barrier existed, but scratch/dest VA ranges overlapped (forced flush).
    ScratchOverlap,
}

impl BlasBatchPrep {
    #[inline]
    pub(crate) fn is_overlap(self) -> bool {
        matches!(self, Self::Overlap)
    }
}

/// Prepares a pure-BLAS (`is_top = false`) or pure-TLAS (`is_top = true`) batch
/// whose scratch/dest VA ranges are `ranges`. Never overlaps BLAS with TLAS.
pub(crate) fn prepare_blas_batch(list: &HostList, ranges: &[(u64, u64)], is_top: bool) -> BlasBatchPrep {
    let mut reason = BlasBatchPrep::First;
    if list.has_deferred_gfx.load(std::sync::atomic::Ordering::Relaxed) {
        let mut p = list.pending_barriers();
        if p.deferred_rt && p.deferred_rt_is_top == is_top {
            if !p.globals.is_empty()
                || !p.textures.is_empty()
                || p.has_deferred_gfx_sync()
                || p.deferred_copy_after.is_some()
            {
                reason = BlasBatchPrep::PendingBarrier;
            } else if crate::perf_flags::barriers_sorted_rt() {
                if ranges_overlap_sorted(&p.rt_ranges, ranges) {
                    reason = BlasBatchPrep::ScratchOverlap;
                } else {
                    merge_sorted_ranges(&mut p.rt_ranges, ranges);
                    return BlasBatchPrep::Overlap;
                }
            } else if ranges_overlap(&p.rt_ranges, ranges) {
                reason = BlasBatchPrep::ScratchOverlap;
            } else {
                p.rt_ranges.extend_from_slice(ranges);
                return BlasBatchPrep::Overlap;
            }
        }
    }
    flush(list);
    reason
}

/// Defers the post-build/post-copy RT barrier after a pure-BLAS or pure-TLAS batch
/// until the next opposite-level RT batch, compute dispatch, draw, copy, conflicting
/// RT batch, or `Close()`.
pub(crate) fn defer_rt_post_barrier(list: &HostList, ranges: &[(u64, u64)], is_top: bool) {
    let mut p = list.pending_barriers();
    if !p.deferred_rt {
        p.rt_ranges.clear();
        if crate::perf_flags::barriers_sorted_rt() {
            merge_sorted_ranges(&mut p.rt_ranges, ranges);
        } else {
            p.rt_ranges.extend_from_slice(ranges);
        }
        p.deferred_rt = true;
        p.deferred_rt_is_top = is_top;
    }
    list.has_pending_barriers.store(true, std::sync::atomic::Ordering::Relaxed);
    list.has_deferred_gfx.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// Flushes any buffered title barriers, deferred RT/copy barriers, and any deferred
/// compute->graphics sync on `list` before a non-compute command (draw, copy, clear,
/// resolve, indirect, close). Lock-free when nothing is buffered or deferred.
#[inline]
pub(crate) fn flush(list: &HostList) {
    if list.store_prov_compute_uav_clean.load(Ordering::Relaxed) {
        list.store_prov_compute_uav_clean.store(false, Ordering::Relaxed);
    }
    if !list.has_pending_barriers.load(std::sync::atomic::Ordering::Relaxed)
        && !list.has_deferred_gfx.load(std::sync::atomic::Ordering::Relaxed)
    {
        return;
    }
    flush_slow(list);
}

/// Flushes buffered title barriers right before a compute `Dispatch`, narrowing
/// pure-shading (and `SHADING | COPY`) `SyncAfter` to `SYNC_COMPUTE_SHADING`
/// when `LARP_DEEP_BARRIERS` is ON. Lock-free when nothing is buffered.
#[inline]
pub(crate) fn flush_for_dispatch(list: &HostList) {
    flush_for_shader_dispatch(list, false);
}

/// Only the title's direct, resource-free Dispatch path is allowed to
/// arm elision. Internal work and indirect paths use the ordinary flush.
#[inline]
pub(crate) fn flush_for_shader_dispatch(list: &HostList, resource_free: bool) {
    if !resource_free && list.store_prov_compute_uav_clean.load(Ordering::Relaxed) {
        list.store_prov_compute_uav_clean.store(false, Ordering::Relaxed);
    }
    if !list.has_pending_barriers.load(Ordering::Relaxed) {
        return;
    }
    flush_dispatch_slow(list, resource_free);
}

#[cold]
fn flush_slow(list: &HostList) {
    let mut p = list.pending_barriers();
    list.has_pending_barriers.store(false, std::sync::atomic::Ordering::Relaxed);
    list.has_deferred_gfx.store(false, std::sync::atomic::Ordering::Relaxed);
    let has_barriers = p.prepare_flush(|| {
        let ty = unsafe { list.list.GetType() };
        ty == windows::Win32::Graphics::Direct3D12::D3D12_COMMAND_LIST_TYPE_COMPUTE
    });
    if has_barriers {
        list.mark_work();
        record(&list.list7, &p.globals, &p.textures);
    }
    p.clear_pending();
}

#[cold]
fn flush_dispatch_slow(list: &HostList, resource_free: bool) {
    let mut p = list.pending_barriers();
    list.has_pending_barriers.store(false, std::sync::atomic::Ordering::Relaxed);
    let mut had_deferred_rt = false;
    if p.deferred_rt {
        had_deferred_rt = true;
        p.deferred_rt = false;
        p.deferred_rt_is_top = false;
        p.rt_ranges.clear();
        if !p.has_deferred_gfx_sync() && p.deferred_copy_after.is_none() {
            list.has_deferred_gfx.store(false, std::sync::atomic::Ordering::Relaxed);
        }
    }
    let deferred_copy = p.deferred_copy_after.take();
    if deferred_copy.is_some() && !p.has_deferred_gfx_sync() {
        list.has_deferred_gfx.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    if !p.globals.is_empty() || !p.textures.is_empty() || had_deferred_rt || deferred_copy.is_some() {
        if let Some(cw) = deferred_copy {
            let g = cw.global();
            if p.globals.iter().any(|e| global_subsumes(*e, g)) {
                COPY_BATCH_COLLAPSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            } else {
                p.globals.push(g);
            }
        }
        if crate::perf_flags::deep_barriers() && (!p.globals.is_empty() || !p.textures.is_empty()) {
            let pb = &mut *p;
            let (n, deferred, deferred_common) = narrow_sync_after_for_dispatch(&mut pb.globals, &mut pb.textures);
            if n > 0 {
                subsume_globals(&mut p.globals);
                // Guard against D3D12 validation fault on compute-only lists: compute lists
                // have no graphics stages, so emitting SYNC_ALL_SHADING on Close() is invalid.
                let is_compute_list = unsafe { list.list.GetType() }
                    == windows::Win32::Graphics::Direct3D12::D3D12_COMMAND_LIST_TYPE_COMPUTE;
                if !is_compute_list && (deferred_common || deferred != 0) {
                    p.deferred_gfx_common |= deferred_common;
                    p.deferred_gfx_access |= deferred;
                    list.has_deferred_gfx.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            }
        }
        if had_deferred_rt {
            let is_compute_list = unsafe { list.list.GetType() }
                == windows::Win32::Graphics::Direct3D12::D3D12_COMMAND_LIST_TYPE_COMPUTE;
            p.globals.push(rt_post_global(is_compute_list));
            subsume_globals(&mut p.globals);
        }
        list.mark_work();
        if resource_free && exact_compute_uav(&p.globals, &p.textures)
            && unsafe { list.list7.GetType() } == windows::Win32::Graphics::Direct3D12::D3D12_COMMAND_LIST_TYPE_DIRECT
        {
            list.store_prov_compute_uav_clean.store(true, Ordering::Relaxed);
        }
        record(&list.list7, &p.globals, &p.textures);
    }
    p.clear_pending();
}

/// Records the wait after an indirect-argument clamp on `list`'s scratch
/// buffer `dst`, scoped strictly to `dst` instead of a global pipeline barrier
/// so unrelated GPU work can overlap.
pub(crate) fn clamp_after(list: &HostList, dst: &ID3D12Resource) {
    #[cfg(feature = "diagnostics")]
    {
        list.note_op(|| {
            format!(
                "wait (ours, after a clamp): buffer ({:#x}) compute:uav -> execute-indirect:indirect-argument",
                dst.as_raw() as usize,
            )
        });
        recorded(list, stats::SITE_CLAMP_AFTER);
        crate::passes::by(stats::SITE_CLAMP_AFTER);
    }
    list.mark_work();
    let barrier = Buffer {
        sync: [SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT],
        access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT],
        resource: dst.as_raw(),
        offset: 0,
        size: u64::MAX,
    };
    let group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_BUFFER,
        NumBarriers: 1,
        Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: (&barrier as *const Buffer).cast() },
    };
    // SAFETY: an open list; `Buffer` has `D3D12_BUFFER_BARRIER`'s layout,
    // `barrier` outlives the call, and `dst` is borrowed from the caller.
    unsafe { list.list7.Barrier(&[group]) };
}

pub(crate) fn record_buffers(list: &HostList, barriers: &[Buffer]) {
    if barriers.is_empty() {
        return;
    }
    let group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_BUFFER,
        NumBarriers: barriers.len() as u32,
        Anonymous: D3D12_BARRIER_GROUP_0 {
            pBufferBarriers: barriers.as_ptr().cast(),
        },
    };
    // SAFETY: an open list; `Buffer` has `D3D12_BUFFER_BARRIER`'s layout,
    // `barriers` outlives the call, and the resources are held by the caller.
    unsafe { list.list7.Barrier(&[group]) };
}

fn card_copy_barriers_before(
    compute: bool,
    src: Option<*mut core::ffi::c_void>,
    dst: *mut core::ffi::c_void,
    dst_was_readable: bool,
) -> ([Buffer; 2], usize) {
    let shader_sync = if compute { SYNC_COMPUTE_SHADING | SYNC_RAYTRACING } else { SYNC_ALL_SHADING };
    // Graphics root/table descriptors use DATA_STATIC_WHILE_SET_AT_EXECUTE, which
    // requires SYNC_DRAW on direct lists in addition to shader/compute/RT stages.
    let dst_read_sync = if compute { SYNC_COMPUTE_SHADING | SYNC_RAYTRACING } else { SYNC_DRAW | SYNC_ALL_SHADING };
    // Scope source waits strictly to GPU buffer writers (UAV shaders, ClearUAV,
    // prior copies) — never SYNC_ALL / ACCESS_COMMON.
    let writer_sync = shader_sync | SYNC_CLEAR_UAV | SYNC_COPY;
    let writer_access = ACCESS_UNORDERED_ACCESS | ACCESS_COPY_DEST;
    let mut barriers = [Buffer {
        sync: [0, 0],
        access: [0, 0],
        resource: std::ptr::null_mut(),
        offset: 0,
        size: u64::MAX,
    }; 2];
    let mut count = 0;
    if dst_was_readable {
        barriers[count] = Buffer {
            sync: [dst_read_sync, SYNC_COPY],
            access: [ACCESS_CONSTANT_BUFFER | ACCESS_SHADER_RESOURCE, ACCESS_COPY_DEST],
            resource: dst,
            offset: 0,
            size: u64::MAX,
        };
        count += 1;
    }
    if let Some(src) = src {
        barriers[count] = Buffer {
            sync: [writer_sync, SYNC_COPY],
            access: [writer_access, ACCESS_COPY_SOURCE],
            resource: src,
            offset: 0,
            size: u64::MAX,
        };
        count += 1;
    }
    (barriers, count)
}

fn card_copy_barriers_after(
    compute: bool,
    src: Option<*mut core::ffi::c_void>,
    dst: *mut core::ffi::c_void,
) -> ([Buffer; 2], usize) {
    let shader_sync = if compute { SYNC_COMPUTE_SHADING | SYNC_RAYTRACING } else { SYNC_ALL_SHADING };
    let dst_read_sync = if compute { SYNC_COMPUTE_SHADING | SYNC_RAYTRACING } else { SYNC_DRAW | SYNC_ALL_SHADING };
    let writer_sync = shader_sync | SYNC_CLEAR_UAV | SYNC_COPY;
    let writer_access = ACCESS_UNORDERED_ACCESS | ACCESS_COPY_DEST;
    let mut barriers = [Buffer {
        sync: [SYNC_COPY, dst_read_sync],
        access: [ACCESS_COPY_DEST, ACCESS_CONSTANT_BUFFER | ACCESS_SHADER_RESOURCE],
        resource: dst,
        offset: 0,
        size: u64::MAX,
    }; 2];
    let mut count = 1;
    if let Some(src) = src {
        barriers[count] = Buffer {
            sync: [SYNC_COPY, writer_sync],
            access: [ACCESS_COPY_SOURCE, writer_access],
            resource: src,
            offset: 0,
            size: u64::MAX,
        };
        count += 1;
    }
    (barriers, count)
}

/// Synchronizes GPU-written source buffer and destination constant slab ahead of
/// a card-side `CopyBufferRegion` (`HostList::card_constants_at`), avoiding
/// legacy UAV barriers that miss `SYNC_COPY / ACCESS_COPY_SOURCE` visibility and
/// avoiding graphics-only states on compute command lists.
pub(crate) fn card_copy_before(
    list: &HostList,
    src: Option<&ID3D12Resource>,
    dst: &ID3D12Resource,
    dst_was_readable: bool,
) {
    // SAFETY: plain type query on a live command list.
    let compute = unsafe { list.list7.GetType() }
        == windows::Win32::Graphics::Direct3D12::D3D12_COMMAND_LIST_TYPE_COMPUTE;
    let (barriers, count) = card_copy_barriers_before(
        compute,
        src.map(ID3D12Resource::as_raw),
        dst.as_raw(),
        dst_was_readable,
    );
    record_buffers(list, &barriers[..count]);
}

/// Makes the destination constant slab readable by shaders and orders subsequent
/// GPU writes to `src` behind the `CopyBufferRegion`.
pub(crate) fn card_copy_after(list: &HostList, src: Option<&ID3D12Resource>, dst: &ID3D12Resource) {
    // SAFETY: plain type query on a live command list.
    let compute = unsafe { list.list7.GetType() }
        == windows::Win32::Graphics::Direct3D12::D3D12_COMMAND_LIST_TYPE_COMPUTE;
    let (barriers, count) = card_copy_barriers_after(compute, src.map(ID3D12Resource::as_raw), dst.as_raw());
    record_buffers(list, &barriers[..count]);
}

/// Records a compute-to-compute UAV global barrier on `list`.
/// Used before `214cae4f6e1ef745` (exposure histogram sums) which the title
/// dispatches right after clearing the histograms without a barrier.
pub(crate) fn compute_uav(list: &HostList) {
    flush_for_dispatch(list);
    list.mark_work();
    list.bump_indirect_epoch();
    record(
        &list.list7,
        &[COMPUTE_UAV],
        &[],
    );
}

/// Records the wait `wait` of the layer's own into `list`: its global
/// barrier ([`Wait::global`]).
pub(crate) fn wait(list: &HostList, wait: Wait) {
    list.bump_indirect_epoch();
    #[cfg(feature = "diagnostics")]
    {
        let line = || format!("wait (ours, {}): global {}", wait.name(), wait.global().text());
        if wait == Wait::Dump {
            // (Not the dump's draw's number for what follows.)
            crate::capture::keep_last_op(|| list.note_op(line));
        } else {
            list.note_op(line);
        }
        recorded(list, wait.site());
    }
    #[cfg(feature = "diagnostics")]
    crate::passes::by(wait.site());
    // Loom C56 (`LARP_COPY_BATCH_BARRIERS=1`): defer `BufferCopyAfter` / `CopyAfter`
    // so consecutive copies collapse `CopyAfter + CopyBefore` into one lightweight
    // `CopyBetween` (`SYNC_COPY -> SYNC_COPY`), and copies followed by a wider title
    // barrier subsume cleanly on flush.
    if crate::perf_flags::copy_batch_barriers() {
        match wait {
            Wait::BufferCopyAfter | Wait::CopyAfter => {
                let mut p = list.pending_barriers();
                p.deferred_copy_after = match (p.deferred_copy_after, wait) {
                    (Some(Wait::CopyAfter), _) | (_, Wait::CopyAfter) => Some(Wait::CopyAfter),
                    _ => Some(Wait::BufferCopyAfter),
                };
                list.has_pending_barriers.store(true, std::sync::atomic::Ordering::Relaxed);
                list.has_deferred_gfx.store(true, std::sync::atomic::Ordering::Relaxed);
                return;
            }
            Wait::BufferCopyBefore | Wait::CopyBefore => {
                let collapsed = {
                    let mut p = list.pending_barriers();
                    if can_collapse_copy_wait(
                        p.deferred_copy_after,
                        wait,
                        crate::perf_flags::deep_barriers(),
                    )
                        && p.globals.is_empty()
                        && p.textures.is_empty()
                        && !p.deferred_rt
                    {
                        p.deferred_copy_after = None;
                        list.has_pending_barriers.store(false, std::sync::atomic::Ordering::Relaxed);
                        if !p.has_deferred_gfx_sync() {
                            list.has_deferred_gfx.store(false, std::sync::atomic::Ordering::Relaxed);
                        }
                        true
                    } else {
                        false
                    }
                };
                if collapsed {
                    COPY_BATCH_COLLAPSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    list.mark_work();
                    record(&list.list7, &[Wait::CopyBetween.global()], &[]);
                    return;
                }
            }
            _ => {}
        }
    }
    flush(list);
    list.mark_work();
    record(&list.list7, &[wait.global()], &[]);
}

/// Whether a deferred copy-after barrier and an incoming copy-before wait may
/// collapse into `Wait::CopyBetween` (`SYNC_COPY -> SYNC_COPY`).
///
/// Under `LARP_DEEP_BARRIERS=1`, `BufferCopyBefore` narrows its `SyncBefore`
/// to `buffer_sync` (excluding `SYNC_RENDER_TARGET | SYNC_DEPTH_STENCIL |
/// SYNC_RESOLVE`), so a subsequent full `Wait::CopyBefore` (texture copy) must
/// NOT collapse with `Wait::BufferCopyAfter` or prior RT/DS writes would lose
/// their sync to `SYNC_COPY`.
#[inline]
fn can_collapse_copy_wait(deferred: Option<Wait>, incoming: Wait, deep_barriers: bool) -> bool {
    match (deferred, incoming) {
        (Some(Wait::CopyAfter), Wait::CopyBefore | Wait::BufferCopyBefore) => true,
        (Some(Wait::BufferCopyAfter), Wait::BufferCopyBefore) => true,
        (Some(Wait::BufferCopyAfter), Wait::CopyBefore) => !deep_barriers,
        _ => false,
    }
}

/// One `Barrier` call of the global barriers `globals` and the texture
/// barriers `textures` (not both empty), a group of each kind there is.
fn record(list7: &ID3D12GraphicsCommandList7, globals: &[Global], textures: &[Texture]) {
    if globals.iter().all(global_legal) && textures.iter().all(texture_legal) {
        emit_globals_and_textures(list7, globals, textures);
    } else {
        record_sanitized(list7, globals, textures);
    }
}

#[cold]
fn record_sanitized(list7: &ID3D12GraphicsCommandList7, globals: &[Global], textures: &[Texture]) {
    let globals: Vec<Global> = globals.iter().copied().map(sanitize_global).collect();
    let textures: Vec<Texture> = textures.iter().copied().map(sanitize_texture).collect();
    emit_globals_and_textures(list7, &globals, &textures);
}

#[inline]
fn emit_globals_and_textures(
    list7: &ID3D12GraphicsCommandList7,
    globals: &[Global],
    textures: &[Texture],
) {
    let mut groups = [D3D12_BARRIER_GROUP::default(), D3D12_BARRIER_GROUP::default()];
    let mut count = 0;
    if !globals.is_empty() {
        groups[count] = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_GLOBAL,
            NumBarriers: globals.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: globals.as_ptr().cast() },
        };
        count += 1;
    }
    if !textures.is_empty() {
        groups[count] = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: textures.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: textures.as_ptr().cast() },
        };
        count += 1;
    }
    // SAFETY: an open list; `Global` has `D3D12_GLOBAL_BARRIER`'s layout
    // and `Texture` `D3D12_TEXTURE_BARRIER`'s, the barriers outlive the
    // call, and the textures they borrow are held by the caller.
    unsafe { list7.Barrier(&groups[..count]) };
    if crate::mini_pix::active() {
        let deep = crate::perf_flags::deep_barriers();
        for g in globals {
            crate::mini_pix::record_global_op(
                0,
                crate::mini_pix::OpKind::Barrier {
                    res_addr: 0,
                    sb: g.sync[0],
                    sa: g.sync[1],
                    ab: g.access[0],
                    aa: g.access[1],
                    lb: 0,
                    la: 0,
                    site: "global",
                    deep,
                },
            );
        }
        for t in textures {
            crate::mini_pix::record_global_op(
                0,
                crate::mini_pix::OpKind::Barrier {
                    res_addr: t.resource as u64,
                    sb: t.sync[0],
                    sa: t.sync[1],
                    ab: t.access[0],
                    aa: t.access[1],
                    lb: t.layout[0],
                    la: t.layout[1],
                    site: "tex",
                    deep,
                },
            );
        }
    }
}

/// A title call `(count, groups)` on `list`: read, and recorded as one
/// `Barrier` call of its buffer entries as global barriers (those
/// ordering execute-indirect widened for the clamp's read,
/// [`Read::widen`]) and its texture entries as texture barriers (nothing
/// when no entry is left), with the copies of depth textures' twins ahead
/// of and behind it ([`Read::twins`]). The list is told what the entries
/// say of each texture (`HostList::stated`). Whether an entry orders
/// execute-indirect after it.
#[inline(never)]
fn capture_prior_before_stated(list: &HostList, read: &mut Read) {
    if !read.zeroed.is_empty() && s3_fast_clear_enabled() {
        list.prior_in_list_states(
            &read.copies,
            &read.textures,
            &read.says,
            &read.zeroed,
            &mut read.prior_in_list,
        );
    } else {
        read.prior_in_list.clear();
    }
}

pub(crate) fn title_groups(list: &HostList, count: u32, groups: *const u8) -> bool {
    if crate::t4::enabled() && count != 0 {
        list.t4_join_before_tex_barrier();
    }
    thread_local! {
        static READ: std::cell::RefCell<Read> = Default::default();
    }
    READ.with_borrow_mut(|read| {
        // SAFETY: a plain query on a live list.
        read.direct = unsafe { list.list7.GetType() } == windows::Win32::Graphics::Direct3D12::D3D12_COMMAND_LIST_TYPE_DIRECT;
        self::read(count, groups, read);
        if let Some((slot, layout, kept)) = read.guide_discard {
            crate::gbuffer::guide_discarded(slot, layout, kept, list.id());
        }
        if let Some((slot, layout, flags)) = read.guide_discard_flag {
            crate::gbuffer::guide_discard_flagged(slot, layout, flags, list.id());
        }
        if crate::t4::enabled() {
            let has_split = read.kept.iter().any(|g| g.sync.iter().any(|s| s & SYNC_SPLIT != 0))
                || read.textures.iter().any(|t| t.sync.iter().any(|s| s & SYNC_SPLIT != 0));
            if has_split {
                list.t4_note_split_barrier();
            }
            // Non-texture barriers (global, buffer, unknown group, split, or zero/copy
            // side-effects) must join pending async BLAS flights; pure texture layout
            // barriers cannot touch vertex/index buffers or RTAS.
            if has_split
                || !read.kept.is_empty()
                || !read.zeroed.is_empty()
                || !read.copied.is_empty()
            {
                list.t4_note_non_tex_barrier();
            }
        }
        read.widen();
        read.host_access();
        read.dedup_global();
        if crate::perf_flags::store_provenance()
            && read.direct
            && !read.orders_indirect
            && read.twins.is_empty()
            && read.zeroed.is_empty()
            && read.copied.is_empty()
            && exact_compute_uav(&read.kept, &read.textures)
            && list.store_prov_compute_uav_clean.load(Ordering::Relaxed)
            && !list.has_pending_barriers.load(Ordering::Relaxed)
            && !list.has_deferred_gfx.load(Ordering::Relaxed)
        {
            read.kept.clear();
            STORE_PROV_UAV_BARRIERS_ELIDED.fetch_add(1, Ordering::Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            let recorded = if read.kept.is_empty() && read.textures.is_empty() {
                "nothing recorded".to_owned()
            } else {
                format!(
                    "one Barrier call of {} global and {} texture barriers ({} twins given their depth textures, {} depth textures their twins)",
                    read.kept.len(),
                    read.textures.len(),
                    read.twins.iter().filter(|t| t.0).count(),
                    read.twins.iter().filter(|t| !t.0).count(),
                )
            };
            describe(count, groups, read, &recorded)
        });
        #[cfg(feature = "diagnostics")]
        stated(list, read);
        let has_zeros = !read.zeroed.is_empty() || !read.copied.is_empty();
        let refine = crate::perf_flags::deep_barriers() && !has_zeros;
        capture_prior_before_stated(list, read);
        let base_idx = list.stated_all(&read.copies, &read.textures, &read.says, refine);
        // If any depth out-twin (`twin -> depth`, `!t.0`) is about to copy or run
        // a plane pass on `list`, flush buffered barriers first so an earlier
        // pending layout transition (such as `UNDEFINED -> UAV + DISCARD` on the
        // same depth texture) has already been recorded on the command list.
        if has_out_twins(&read.twins) {
            flush(list);
        }
        for (_, at, twin, sub) in read.twins.iter().filter(|t| !t.0) {
            list.twin_out(&read.copies[*at], twin, *sub);
        }
        // `refine_textures` compacts `read.textures` in place (`retain_mut`),
        // which would invalidate `read.zeroed`/`read.copied` indices and could
        // hide same-resource entries from `chain_end`. Skip it when zeroing.
        if refine && !read.textures.is_empty() {
            refine_textures(&mut read.textures);
        }
        if !(read.kept.is_empty() && read.textures.is_empty()) {
            #[cfg(feature = "diagnostics")]
            crate::passes::by(stats::SITE_TITLE);
            list.mark_title_barrier(|| {
                !list.has_pending_barriers.load(std::sync::atomic::Ordering::Relaxed)
                    && !has_zeros
                    && read.textures.iter().all(|t| {
                        t.flags & BARRIER_FLAG_DISCARD == 0 && !t.layout.contains(&LAYOUT_UNDEFINED)
                    })
            });
            if refine && read.twins.is_empty() {
                let mut p = list.pending_barriers();
                match p.title_group_pre_push(&read.textures) {
                    TitleGroupPrePush::FullFlush => {
                        drop(p);
                        flush(list);
                        p = list.pending_barriers();
                    }
                    TitleGroupPrePush::RecordPendingOnly => {
                        record(&list.list7, &p.globals, &p.textures);
                        p.clear_pending();
                    }
                    TitleGroupPrePush::None => {}
                }
                p.push(&read.kept, &read.textures);
                list.has_pending_barriers.store(true, std::sync::atomic::Ordering::Relaxed);
            } else {
                flush(list);
                if !has_zeros {
                    record(&list.list7, &read.kept, &read.textures);
                } else {
                    zero_textures(list, read, base_idx);
                }
            }
            list.bump_indirect_epoch();
            #[cfg(feature = "diagnostics")]
            recorded(list, stats::SITE_TITLE);
        }
        for (_, at, twin, sub) in read.twins.iter().filter(|t| t.0) {
            list.twin_in(&read.copies[*at], twin, *sub);
        }
        // (The list holds the textures from here: `HostList::stated`.)
        read.textures.clear();
        read.copies.clear();
        read.says.clear();
        read.twins.clear();
        read.zeroed.clear();
        read.copied.clear();
        read.prior_in_list.clear();
        read.promoted_clears.clear();
        read.orders_indirect
    })
}

/// Which textures receive zero-initialization when transitioned
/// `LAYOUT_UNDEFINED -> SRV/UAV + DISCARD` (`LARP_DISCARD_ZERO`):
/// - `Auto` (default): `poolheap::pooled()` textures (`#5320`) plus committed
///   alias-pool RTVs that carry an explicit `D3D12_CLEAR_VALUE` (fixing stale
///   frame N->N+1 water-wake / blood-decal RTV texels on 16-32 GB GPUs where
///   `LARP_ALIAS_SHARE=0`, `#8`), while never zero-copying non-pooled UAV-only
///   volumetric/GI textures (which lack console CMASK fast-clear metadata).
/// - `Pooled`: only `poolheap::pooled()` textures whose VRAM is shared (`#5320`).
/// - `All`: every title texture (`rest().is_none()`, for diagnostics/A/B).
/// - `Off`: disabled (`0`/`off`/`false`/`no`, for A/B testing).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum DiscardZeroMode {
    Auto,
    Pooled,
    All,
    Off,
}

fn parse_discard_zero_mode(raw: Option<&str>) -> DiscardZeroMode {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("auto") => DiscardZeroMode::Auto,
        Some("pooled") => DiscardZeroMode::Pooled,
        Some("all") => DiscardZeroMode::All,
        Some("0" | "off" | "false" | "no") => DiscardZeroMode::Off,
        _ => DiscardZeroMode::Auto,
    }
}

pub(crate) fn discard_zero_mode() -> DiscardZeroMode {
    static MODE: std::sync::OnceLock<DiscardZeroMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse_discard_zero_mode(std::env::var("LARP_DISCARD_ZERO").ok().as_deref());
        if mode != DiscardZeroMode::Auto {
            tracing::info!(?mode, "barriers: discard zeroing scope overridden (LARP_DISCARD_ZERO)");
        }
        mode
    })
}

fn parse_s3_fast_clear(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// Runtime A/B toggle for S3 hardware ROP fast-clear + `KnownZero` birth
/// elision (`LARP_S3_FAST_CLEAR`, default `true`, disabled on `0`/`off`/`false`/`no`).
pub(crate) fn s3_fast_clear_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        let enabled = parse_s3_fast_clear(std::env::var("LARP_S3_FAST_CLEAR").ok().as_deref());
        tracing::info!(enabled, "barriers: S3 ROP fast-clear + KnownZero mode (LARP_S3_FAST_CLEAR)");
        enabled
    })
}

#[cfg(any(test, feature = "diagnostics"))]
static KNOWN_ZERO_ELIDED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn note_known_zero_elided() {
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    #[cfg(any(test, feature = "diagnostics"))]
    KNOWN_ZERO_ELIDED.fetch_add(1, Relaxed);
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.load(Relaxed) && !SAID.swap(true, Relaxed) {
        tracing::info!("alias pool: KnownZero elided birth discard-zero on freshly committed texture (said once)");
    }
}

#[cfg(test)]
pub(crate) fn known_zero_elided_count() -> u64 {
    KNOWN_ZERO_ELIDED.load(std::sync::atomic::Ordering::Relaxed)
}

#[inline]
fn should_zero_on_discard(
    mode: DiscardZeroMode,
    pooled: bool,
    in_alias_pool: bool,
    has_clear_color: bool,
    is_own: bool,
) -> bool {
    if is_own {
        return false;
    }
    match mode {
        // Non-pooled UAV-only textures have no console CMASK fast-clear metadata and
        // own private VRAM; zeroing them on DISCARD corrupts volumetric/GI UAVs.
        DiscardZeroMode::Auto => pooled || (in_alias_pool && has_clear_color),
        DiscardZeroMode::Pooled => pooled,
        DiscardZeroMode::All => true,
        DiscardZeroMode::Off => false,
    }
}

/// What becomes of an alias-pool texture (pooled or committed) at a title
/// entry that takes it into use out of the undefined layout ([`taken`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Taken {
    /// Given zeros, by a clear of it as a render target.
    Cleared,
    /// Given zeros, by a copy: one that shaders write and that is no render
    /// target.
    Copied,
    // Left as it is, holding what shares its memory, and counted
    // ([`note_taken`]).
    /// Discarded into a layout only draws, clears, copies or resolves
    /// write it in.
    Written,
    /// With no discard flag.
    Kept,
    /// Of several samples.
    Samples,
    /// A depth texture, a render target of a typeless format (no view of it
    /// clears it, and D3D12 takes only a copy of a whole subresource as a
    /// target's initialisation, not [`copy_zeros`]' parts), or one that
    /// neither draws nor shaders write.
    Other,
}

/// What becomes of a pooled texture of resource flags `made`, `format` and
/// `samples` at a title entry of `layout` (before and after) and `flags`;
/// `None` where the entry does not take it into use.
///
/// The title discards textures straight into a layout its shaders read,
/// or read and write, and then reads texels it has not written (the Series
/// S profile's focus view samples two 1920x1080 targets so every frame; its
/// water reads a target a compute shader wrote part of): the console's
/// discard of a compressed target leaves its metadata saying cleared, and
/// the reads give zero. The host's discard leaves the memory as it is, here
/// other members' last writes: the focus view drew them as green and yellow
/// blocks, the water as fringes. A texture of memory of its own came out
/// right only because nothing else wrote that memory. So such a texture is
/// given zeros on the host instead.
fn taken(
    layout: [u32; 2],
    flags: u32,
    made: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAGS,
    format: u32,
    samples: u32,
) -> Option<Taken> {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    };
    if layout[0] != LAYOUT_UNDEFINED || layout[1] == LAYOUT_UNDEFINED {
        return None;
    }
    let unordered = matches!(
        layout[1],
        LAYOUT_UNORDERED_ACCESS | LAYOUT_DIRECT_UNORDERED_ACCESS | LAYOUT_COMPUTE_UNORDERED_ACCESS
    );
    let target = made.contains(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let depth = made.contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
    Some(if flags & 1 == 0 {
        Taken::Kept
    } else if written_layout(layout[1]) && !unordered {
        Taken::Written
    } else if samples > 1 {
        Taken::Samples
    } else if target && !depth && clear_format(format).is_some() {
        Taken::Cleared
    } else if !target && made.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) {
        Taken::Copied
    } else {
        Taken::Other
    })
}

/// True when `layout` is a strictly read-only enhanced-barrier layout (neither
/// `COMMON` nor any render-target, UAV, depth-write, copy-dest, or resolve-dest
/// layout), so a whole-resource discard-zero leaves the subresource clean.
#[inline]
fn pure_read_layout(layout: u32) -> bool {
    matches!(
        layout,
        LAYOUT_GENERIC_READ
            | LAYOUT_DEPTH_STENCIL_READ
            | LAYOUT_SHADER_RESOURCE
            | LAYOUT_COPY_SOURCE
            | LAYOUT_RESOLVE_SOURCE
            | LAYOUT_SHADING_RATE_SOURCE
            | LAYOUT_DIRECT_GENERIC_READ
            | LAYOUT_DIRECT_SHADER_RESOURCE
            | LAYOUT_DIRECT_COPY_SOURCE
            | LAYOUT_COMPUTE_GENERIC_READ
            | LAYOUT_COMPUTE_SHADER_RESOURCE
            | LAYOUT_COMPUTE_COPY_SOURCE
    )
}

/// Logical texel byte size of `format` when uncompressed, for `SAID_AT`
/// discard-zero byte accounting before `ZeroCopyPlan` initialization.
fn uncompressed_texel_bytes(format: u32) -> Option<u64> {
    match format {
        1..=4 => Some(16),                          // R32G32B32A32_*
        5..=8 => Some(12),                          // R32G32B32_*
        9..=18 | 20..=22 => Some(8),                // RGBA16 / RG32 / D32FS8
        19 | 23..=47 | 87..=93 => Some(4),          // RGBA8 / R10G10B10A2 / R11G11B10 / RG16 / R32 / BGRA8
        48..=59 | 85..=86 | 115 => Some(2),         // RG8 / R16 / B5G6R5 / B5G5R5A1 / B4G4R4A4
        60..=65 => Some(1),                         // R8 / A8
        _ => None,
    }
}

/// Estimates the logical bytes zeroed across `sub` of `copy` during the first
/// `SAID_AT` discard events so one boot prices `KnownZero` elision volume.
fn zeroed_range_bytes(copy: &crate::resource::HostTexture, sub: [u32; 6]) -> u64 {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    if let Some(plan) = copy.cached_zero_copy_plan()
        && plan.planes == 1
    {
        let (mip_range, slice_range) = clear_ranges(plan.mips, plan.array_size, sub);
        let mut total = 0u64;
        for slice in slice_range {
            for mip in mip_range.clone() {
                if let Some(s) = plan.subs.get((mip + slice * plan.mips) as usize) {
                    let slice_bytes = u64::from(s.num_rows)
                        .saturating_mul(u64::from(s.footprint.Depth))
                        .saturating_mul(s.row_bytes);
                    total = total.saturating_add(slice_bytes);
                }
            }
        }
        return total;
    }
    let [mips, slices, _] = copy.shape();
    let (mip_range, slice_range) = clear_ranges(mips, slices, sub);
    if mip_range.is_empty() || slice_range.is_empty() {
        return 0;
    }
    let desc = copy.desc();
    if let Some(bpp) = uncompressed_texel_bytes(desc.Format.0 as u32) {
        let mut per_slice = 0u64;
        let is_3d = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        let base_depth = u64::from(desc.DepthOrArraySize.max(1));
        for mip in mip_range {
            let w = (desc.Width >> mip).max(1);
            let h = u64::from((desc.Height >> mip).max(1));
            let d = if is_3d { (base_depth >> mip).max(1) } else { 1 };
            per_slice = per_slice.saturating_add(w.saturating_mul(h).saturating_mul(d).saturating_mul(bpp));
        }
        return per_slice.saturating_mul(slice_range.len() as u64);
    }
    copy.allocated_bytes()
}

/// Counts what became of pooled textures taken into use, and says the
/// counts once, some way into play: what is left as it is then names what a
/// picture still wrong with the pool shared may come from. Once the line is
/// said nothing is counted: a load, and no write to the shared counters.
fn note_taken(taken: Taken, copy: &crate::resource::HostTexture, sub: [u32; 6], final_layout: u32) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    /// A few hundred a frame: about half a minute.
    const SAID_AT: u64 = 1 << 17;
    static SEEN: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
    static ZEROED_BYTES: AtomicU64 = AtomicU64::new(0);
    static PURE_READ_FINAL: AtomicU64 = AtomicU64::new(0);
    static WRITABLE_FINAL: AtomicU64 = AtomicU64::new(0);
    static ALL: AtomicU64 = AtomicU64::new(0);
    if ALL.load(Relaxed) >= SAID_AT {
        return;
    }
    SEEN[taken as usize].fetch_add(1, Relaxed);
    if matches!(taken, Taken::Cleared | Taken::Copied) {
        ZEROED_BYTES.fetch_add(zeroed_range_bytes(copy, sub), Relaxed);
        if pure_read_layout(final_layout) {
            PURE_READ_FINAL.fetch_add(1, Relaxed);
        } else {
            WRITABLE_FINAL.fetch_add(1, Relaxed);
        }
    }
    if ALL.fetch_add(1, Relaxed) + 1 == SAID_AT {
        let n = |taken: Taken| SEEN[taken as usize].load(Relaxed);
        let bytes = ZEROED_BYTES.load(Relaxed);
        let pure_read = PURE_READ_FINAL.load(Relaxed);
        let writable = WRITABLE_FINAL.load(Relaxed);
        tracing::info!(
            zeroed_bytes = bytes,
            pure_read_final_layout = pure_read,
            writable_final_layout = writable,
            "alias pool: of the first {SAID_AT} times the title took a texture that shares memory into use, {} were given \
             zeros by a clear and {} by a copy ({} bytes total; {} pure_read_final_layout, {} writable_final_layout); left \
             holding what shares their memory: {} discarded to be drawn, cleared or copied into, {} with no discard, {} of \
             several samples, {} depth textures, typeless targets and others (said once)",
            n(Taken::Cleared),
            n(Taken::Copied),
            bytes,
            pure_read,
            writable,
            n(Taken::Written),
            n(Taken::Kept),
            n(Taken::Samples),
            n(Taken::Other),
        );
    }
}

/// Concrete `DXGI_FORMAT` raw value suitable for a zero `ClearRenderTargetView`
/// of a colour render target of `format`, or `None` for typeless formats that
/// cannot take a colour RTV (96-bit RGB, depth-stencil, or BC block-compressed).
/// All-zero float/UNORM/UINT bit patterns are identical (`0x0000_0000`), so
/// clearing a typeless render target through a compatible concrete format zeroes
/// every bit for every subsequent shader view.
pub(crate) fn clear_format(format: u32) -> Option<u32> {
    match format {
        1 => Some(2),   // R32G32B32A32_TYPELESS -> R32G32B32A32_FLOAT
        9 => Some(10),  // R16G16B16A16_TYPELESS -> R16G16B16A16_FLOAT
        15 => Some(16), // R32G32_TYPELESS -> R32G32_FLOAT
        23 => Some(24), // R10G10B10A2_TYPELESS -> R10G10B10A2_UNORM
        27 => Some(28), // R8G8B8A8_TYPELESS -> R8G8B8A8_UNORM
        33 => Some(34), // R16G16_TYPELESS -> R16G16_FLOAT
        39 => Some(41), // R32_TYPELESS -> R32_FLOAT
        48 => Some(49), // R8G8_TYPELESS -> R8G8_UNORM
        53 => Some(54), // R16_TYPELESS -> R16_FLOAT
        60 => Some(61), // R8_TYPELESS -> R8_UNORM
        90 => Some(87), // B8G8R8A8_TYPELESS -> B8G8R8A8_UNORM
        92 => Some(88), // B8G8R8X8_TYPELESS -> B8G8R8X8_UNORM
        5 | 19 | 44 | 70 | 73 | 76 | 79 | 82 | 94 | 97 => None,
        _ => Some(format),
    }
}

/// True when raw `DXGI_FORMAT` `format` is any `DXGI_FORMAT_*_TYPELESS` value.
pub(crate) const fn is_typeless_format(format: u32) -> bool {
    matches!(
        format,
        1 | 5 | 9 | 15 | 19 | 23 | 27 | 33 | 39 | 44 | 48 | 53 | 60 | 70 | 73 | 76 | 79 | 82 | 90 | 92 | 94 | 97
    )
}

/// Validates a concrete colour RTV `DXGI_FORMAT` coming from a title's
/// `D3D12_CLEAR_VALUE.Format`: rejects `UNKNOWN (0)`, typeless formats,
/// depth-stencil concrete formats, 96-bit RGB, and BC/planar formats so a
/// typeless render target's non-zero clear uses the title's exact view format.
pub(crate) const fn clear_format_from_clear_value(clear_fmt: u32) -> Option<u32> {
    if clear_fmt == 0 || is_typeless_format(clear_fmt) {
        return None;
    }
    // Reject 96-bit RGB (6..=8), depth-stencil/stencil concrete views (20, 21, 22, 40, 45, 46, 47, 55),
    // BC compressed formats (71..=84, 95..=99), and video/planar formats (>= 100 except B4G4R4A4=115).
    if matches!(
        clear_fmt,
        6..=8 | 20..=22 | 40 | 45..=47 | 55 | 71..=84 | 95..=99 | 100..=114 | 116..
    ) {
        return None;
    }
    Some(clear_fmt)
}

#[cfg(test)]
fn zeroed_batch(textures: &[Texture], zeroed: &[usize], scratch: &mut BatchScratch) {
    zeroed_batch_with_prior(textures, zeroed, &[], &[], false, scratch);
}

/// The batches [`zero_textures`] records: the call's entries with each
/// picked entry (one per resource and subresource range) sent to
/// RENDER_TARGET in place, the clears' entries, and the transitions back.
///
/// When `s3_enabled`, picks with a direct-queue-legal `PriorInList::Uniform`
/// layout rewrite their pre-clear transition to synchronize directly from that
/// concrete layout (without `DISCARD`),
/// flushing dirty L2 UAV/RT/copy lines on Blackwell without a global barrier.
/// Other S3 picks use `SYNC_ALL / ACCESS_NO_ACCESS` for `LAYOUT_UNDEFINED`
/// and request a companion `FLUSH_FOR_RT_CLEAR` global barrier for prior writers.
fn zeroed_batch_with_prior(
    textures: &[Texture],
    zeroed: &[usize],
    prior_in_list: &[(usize, PriorInList)],
    promoted_clears: &[usize],
    s3_enabled: bool,
    scratch: &mut BatchScratch,
) {
    scratch.split(textures.len(), zeroed.len());
    for &i in zeroed {
        let t = textures[i];
        if scratch.cleared.iter().any(|&c| textures[c].resource == t.resource && textures[c].sub == t.sub) {
            continue;
        }
        // Where the chain ends is where the restore lands.
        let Some(last) = chain_end(textures, i) else { continue };
        scratch.cleared.push(i);
        let prior = prior_in_list
            .iter()
            .find(|&&(ti, _)| ti == i)
            .map_or(PriorInList::Untouched, |&(_, p)| p);
        scratch.cleared_prior.push(prior);
        let fin = textures[last];
        let (after_sync, after_access) = post_zero_after(fin.sync[1], fin.access[1]);
        if after_sync != fin.sync[1] {
            scratch.widened_sync.push((last, after_sync));
        }
        scratch.then.push(Texture {
            sync: [SYNC_RENDER_TARGET, after_sync],
            access: [ACCESS_RENDER_TARGET, after_access],
            layout: [LAYOUT_RENDER_TARGET, fin.layout[1]],
            resource: t.resource,
            sub: t.sub,
            flags: 0,
        });
        for j in i + 1..=last {
            if textures[j].resource == t.resource && textures[j].sub == t.sub {
                scratch.dropped[j] = true;
            }
        }
    }
    for (idx, t) in textures.iter().enumerate() {
        if scratch.dropped[idx] {
            continue;
        }
        let mut e = *t;
        if let Some(cpos) = scratch.cleared.iter().position(|&c| c == idx) {
            let prior = scratch.cleared_prior[cpos];
            let promoted = promoted_clears.contains(&idx);
            let scoped_clear = (s3_enabled || promoted) && t.sync[0] != SYNC_SPLIT && t.sync[1] != SYNC_SPLIT;
            if scoped_clear && !promoted
                && let PriorInList::Uniform(prior_layout, prior_sync_after) = prior
                && let Some((layout_sync, access)) = s3_prior_layout_sync_access(prior_layout)
            {
                // Cover the last barrier's SyncAfter as well as the title
                // and layout scopes. ALL and SPLIT are standalone masks.
                let sync = if (t.sync[0] | prior_sync_after | layout_sync) & SYNC_ALL != 0
                    || prior_sync_after & SYNC_SPLIT != 0
                {
                    SYNC_ALL
                } else {
                    let mut scope = layout_sync | prior_sync_after | t.sync[0];
                    // ALL_SHADING already covers these individual stages.
                    if scope & SYNC_ALL_SHADING != 0 {
                        scope &= !(SYNC_VERTEX_SHADING | SYNC_PIXEL_SHADING | SYNC_COMPUTE_SHADING);
                    }
                    scope
                };
                e.sync = [sync, SYNC_RENDER_TARGET];
                e.access = [access, ACCESS_RENDER_TARGET];
                e.layout = [prior_layout, LAYOUT_RENDER_TARGET];
                e.flags &= !BARRIER_FLAG_DISCARD;
            } else {
                if scoped_clear {
                    // For pooled promotions, keep DISCARD so the new RTV's
                    // metadata initializes even when a sibling last wrote the tiles.
                    // UNDEFINED needs NO_ACCESS; drain alias writers globally.
                    e.sync[0] = SYNC_ALL;
                    e.access[0] = ACCESS_NO_ACCESS;
                    scratch.needs_rt_flush = true;
                }
                e.layout[1] = LAYOUT_RENDER_TARGET;
                e.access[1] = ACCESS_RENDER_TARGET;
                e.sync[1] = SYNC_RENDER_TARGET;
            }
        }
        scratch.first.push(e);
    }
}

/// Per-thread clear and copy batches. Only growth past the previous high
/// water mark needs to allocate.
#[derive(Default)]
struct BatchScratch {
    cleared: Vec<usize>,
    cleared_prior: Vec<PriorInList>,
    needs_rt_flush: bool,
    dropped: Vec<bool>,
    then: Vec<Texture>,
    first: Vec<Texture>,
    to_copy: Vec<Texture>,
    from_copy: Vec<Texture>,
    copied_picks: Vec<usize>,
    widened_sync: Vec<(usize, u32)>,
}

impl BatchScratch {
    fn new() -> Self {
        Self::default()
    }

    /// Clears the buffers and sizes them for this call: `dropped` one flag
    /// per entry, `then` room for the `zeroed` picks, `cleared` and `first`
    /// empty. [`zeroed_batch`] fills them through `scratch`.
    fn split(&mut self, textures: usize, zeroed: usize) {
        self.cleared.clear();
        self.cleared_prior.clear();
        self.needs_rt_flush = false;
        self.widened_sync.clear();
        self.dropped.clear();
        self.dropped.resize(textures, false);
        self.then.clear();
        self.then.reserve(zeroed);
        self.first.clear();
        self.first.reserve(textures);
    }
}

/// Returns `(SyncAfter, AccessAfter)` for the restore barrier emitted after an
/// injected `ClearRenderTargetView` or `CopyTextureRegion`. When the title's
/// discard barrier had `SyncAfter == SYNC_NONE` (layout-only transition), our
/// injected write still must synchronize against subsequent GPU work so shaders
/// never race with in-flight clear/copy writes.
#[inline]
const fn post_zero_after(sync_after: u32, access_after: u32) -> (u32, u32) {
    if sync_after == SYNC_NONE {
        (SYNC_ALL, ACCESS_COMMON)
    } else {
        (sync_after, access_after)
    }
}

/// The last of the call's entries of picked entry `i`'s resource and range:
/// its layout is the one the title's chain ends in, so the one zeros given
/// at `i` must leave the texture in. `None` where the texture is given none
/// and the entries stand as the title stated them: another entry's range
/// overlaps the picked one without being equal to it ([`zeroed_batch`]), or
/// the chain ends in the undefined layout. There the call has let the
/// texture go, and may have taken another that shares its memory into use:
/// zeros written behind the call would land in that one.
fn chain_end(textures: &[Texture], i: usize) -> Option<usize> {
    let t = textures[i];
    let of = |e: &Texture| e.resource == t.resource;
    if textures.iter().any(|e| of(e) && e.sub != t.sub && subresource_ranges_overlap(t.sub, e.sub)) {
        return None;
    }
    // Never inject clears/copies across an entry participating in a split barrier
    // (`SYNC_SPLIT`): altering intermediate layouts or emitting `-> SYNC_SPLIT`
    // corrupts the title's split-barrier state machine.
    if textures
        .iter()
        .any(|e| of(e) && e.sub == t.sub && (e.sync[0] == SYNC_SPLIT || e.sync[1] == SYNC_SPLIT))
    {
        return None;
    }
    let last = textures.iter().rposition(|e| of(e) && e.sub == t.sub)?;
    (textures[last].layout[1] != LAYOUT_UNDEFINED).then_some(last)
}

/// The barriers around the copies of zeros into the entries `copied`,
/// recorded behind the title's own batch: out of the layout that batch
/// leaves each texture in ([`chain_end`]) to where a copy writes it, and
/// back, one pair per resource and range. The title's discard makes the
/// texture's metadata valid before copies that each write a part of it
/// ([`zero_boxes`]). The first waits for
/// everything: what used the memory last may be any member of the pool.
fn copied_batch(textures: &[Texture], copied: &[usize], scratch: &mut BatchScratch) {
    let (there, back, picks) = (&mut scratch.to_copy, &mut scratch.from_copy, &mut scratch.copied_picks);
    there.clear();
    back.clear();
    picks.clear();
    for &i in copied {
        let Some(last) = chain_end(textures, i) else { continue };
        let t = textures[last];
        if there.iter().any(|e| e.resource == t.resource && e.sub == t.sub) {
            continue;
        }
        picks.push(i);
        let (after_sync, after_access) = post_zero_after(t.sync[1], t.access[1]);
        if after_sync != t.sync[1] {
            scratch.widened_sync.push((last, after_sync));
        }
        there.push(Texture {
            sync: [SYNC_ALL, SYNC_COPY],
            access: [after_access, ACCESS_COPY_DEST],
            layout: [t.layout[1], LAYOUT_COPY_DEST],
            flags: 0,
            ..t
        });
        back.push(Texture {
            sync: [SYNC_COPY, after_sync],
            access: [ACCESS_COPY_DEST, after_access],
            layout: [LAYOUT_COPY_DEST, t.layout[1]],
            flags: 0,
            ..t
        });
    }
}

/// Each planned copy follows the last title barrier for its range. A title
/// SyncAfter of NONE is only legal when no later barrier accesses the range.
fn prepare_copy_transitions(first: &mut [Texture], to_copy: &[Texture]) {
    for copy in to_copy {
        if let Some(last) = first.iter_mut().rfind(|t| t.resource == copy.resource && t.sub == copy.sub)
            && last.sync[1] == SYNC_NONE
        {
            (last.sync[1], last.access[1]) = post_zero_after(last.sync[1], last.access[1]);
        }
    }
}

/// Companion ROP-scoped global barrier emitted for S3 `Taken::Cleared` picks
/// that enter from `LAYOUT_UNDEFINED` without a uniform prior in-list layout
/// (e.g. cross-list producers, pooled alias siblings, or mixed subresources).
/// Flushes all prior writers into `RENDER_TARGET` without stalling unrelated
/// post-barrier compute/graphics/copy stages like `Global::FULL`; the full
/// `ClearRenderTargetView` immediately overwrites all pixels and compression tags.
const FLUSH_FOR_RT_CLEAR: Global = Global {
    sync: [SYNC_ALL, SYNC_RENDER_TARGET],
    access: [ACCESS_COMMON, ACCESS_COMMON],
};

fn ensure_rt_clear_flush(kept: &mut Vec<Global>) {
    if !kept.iter().any(|&g| g == FULL || g == FLUSH_FOR_RT_CLEAR) {
        kept.push(FLUSH_FOR_RT_CLEAR);
    }
}

/// Where the title's discard enters with `SYNC_NONE`, emit a companion
/// [`FULL`] global barrier for zero-copy picks and the legacy clear path to
/// drain and flush prior users of the aliased memory. This does not rewrite
/// the title entry.
fn ensure_memory_drain(kept: &mut Vec<Global>, textures: &[Texture], cleared: &[usize], copied_picks: &[usize]) -> bool {
    if cleared.iter().chain(copied_picks).any(|&i| textures[i].sync[0] == SYNC_NONE) {
        kept.clear();
        kept.push(FULL);
        true
    } else {
        false
    }
}

/// Whether two entries' subresource ranges of one resource can name a
/// subresource in common: the whole range meets every range; the single
/// form names one index and ignores the rest of its array
/// ([`subresource_in_range`]), so two singles meet when their indices are
/// equal; a single index cannot be placed against a range of mips and
/// slices without the texture's mip count, so it is always taken to meet
/// it; two ranges meet where their mip spans and slice spans cross.
/// Planes are not told apart (a clear takes plane 0 of each mip and slice
/// it names), so ranges differing only in planes are taken to meet.
fn subresource_ranges_overlap(a: [u32; 6], b: [u32; 6]) -> bool {
    if a == b {
        return true;
    }
    if a[0] == ALL_SUBRESOURCES || b[0] == ALL_SUBRESOURCES {
        return true;
    }
    let a_single = a[1] == 0;
    let b_single = b[1] == 0;
    if a_single && b_single {
        return a[0] == b[0];
    }
    if a_single || b_single {
        return true;
    }
    a[0] < b[0].saturating_add(b[1])
        && b[0] < a[0].saturating_add(a[1])
        && a[2] < b[2].saturating_add(b[3].max(1))
        && b[2] < a[2].saturating_add(a[3].max(1))
}

/// Records the call's barriers with the entries to clear ([`taken`]) sent to
/// RENDER_TARGET, clears what those name to zero, and takes them on to the
/// layout the title named (see [`zeroed_batch`] for a resource the call
/// names again after a picked entry); and behind them copies zeros into the
/// textures that cannot be cleared so ([`copied_batch`]). The clears' view slots are reserved
/// before any barrier is recorded: when they cannot be, the title's own
/// batch is recorded with nothing cleared and nothing restored, never a
/// transition through RENDER_TARGET as though the clear had happened
/// ([`zero_plan`]).
fn zero_textures(list: &HostList, read: &mut Read, base_idx: usize) {
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    // One-time notices. Each flag is read before it is taken, so once set the
    // steady path only reads the flag — no shared cache-line write per call —
    // and the first event takes it, so each line is said exactly once.
    static SAID: AtomicBool = AtomicBool::new(false);
    static SKIPPED: AtomicBool = AtomicBool::new(false);
    // Pre-warm persistent per-`HostTexture` RTV handles; `needed` is nonzero
    // only if a texture falls back to this thread's transient `RTV_VIEWS` heap.
    let needed = cleared_slots(&read.copies, &read.says, &read.textures, &read.zeroed);
    // Keep both clear and copy batches in this thread's scratch.
    SCRATCH.with(|scratch| {
        let mut scratch = scratch.borrow_mut();
        let scratch = scratch.get_or_insert_with(BatchScratch::new);
        let s3_enabled = s3_fast_clear_enabled();
        let planned = zero_plan_with_prior(
            &read.textures,
            &read.zeroed,
            &read.prior_in_list,
            &read.promoted_clears,
            s3_enabled,
            needed,
            reserve_views,
            scratch,
        );
        // Said once, and the flag is only read on the steady path: once it
        // is set, no write touches the shared cache line per call.
        if planned.is_none() {
            fallback_promoted_clears(&mut read.copied, &read.promoted_clears);
            if !SKIPPED.load(Relaxed) {
                SKIPPED.store(true, Relaxed);
                tracing::warn!("alias pool: RTV allocation failed; promoted UAVs use zero copies (said once)");
            }
        }
        let zeros = (!read.copied.is_empty()).then(zero_texels).flatten();
        if zeros.is_some() {
            copied_batch(&read.textures, &read.copied, scratch);
        } else {
            scratch.to_copy.clear();
            scratch.from_copy.clear();
            scratch.copied_picks.clear();
        }
        let _ = (!s3_enabled || !scratch.copied_picks.is_empty())
            && ensure_memory_drain(&mut read.kept, &read.textures, &scratch.cleared, &scratch.copied_picks);
        if scratch.needs_rt_flush {
            ensure_rt_clear_flush(&mut read.kept);
        }
        // If RTV reservation failed, use the title batch without any clear
        // transitions. Copies still run when their zero buffer is available.
        let first = if planned.is_some() { &mut scratch.first } else { &mut read.textures };
        prepare_copy_transitions(first, &scratch.to_copy);
        record(&list.list7, &read.kept, first);
        for &i in &scratch.cleared {
            let t = &read.textures[i];
            if let Some(&(at, _)) = read.says.get(i)
                && let Some(host_tex) = read.copies.get(at)
            {
                clear_range_cached(&list.list7, host_tex, t.sub);
            }
        }
        // (Behind the title's batch and the clears, whose textures are others.)
        if let Some(zeros) = zeros
            && !scratch.to_copy.is_empty()
        {
            record(&list.list7, &[], &scratch.to_copy);
            for (t, &pick_idx) in scratch.to_copy.iter().zip(&scratch.copied_picks) {
                if let Some(&(at, _)) = read.says.get(pick_idx)
                    && let Some(host_tex) = read.copies.get(at)
                {
                    copy_zeros_cached(&list.list7, host_tex, t.sub, zeros);
                }
            }
            scratch.then.append(&mut scratch.from_copy);
        }
        if !scratch.then.is_empty() {
            record(&list.list7, &[], &scratch.then);
        }
        list.widen_stated_entry_sync(base_idx, &scratch.widened_sync);
        // Said once, and only when a clear was really recorded: a plan
        // with nothing picked (every candidate rejected) clears nothing.
        // The flag is only read on the steady path: once set, no write
        // touches the shared cache line per call.
        if !scratch.cleared.is_empty() && !SAID.load(Relaxed) {
            SAID.store(true, Relaxed);
            tracing::info!(
                "alias pool: a render target the title takes into use for its shaders with discard is cleared to zero, as the \
                 console's discard leaves it (said once)"
            );
        }
    });
}

/// Only promoted UAVs used the zero-copy path before promotion. Keep the
/// title's discard before copying so enhanced barriers initialize metadata.
fn fallback_promoted_clears(copied: &mut Vec<usize>, promoted: &[usize]) {
    if !promoted.is_empty() {
        copied.extend_from_slice(promoted);
        copied.sort_unstable();
    }
}

// This thread's scratch for [`zeroed_batch`], kept across calls and grown
// to the largest a call has needed: the batches are cleared and reused, so
// a call on the recording thread's barrier path allocates nothing.
thread_local! {
    static SCRATCH: std::cell::RefCell<Option<BatchScratch>> = const { std::cell::RefCell::new(None) };
}

/// The bytes of [`zero_texels`].
const ZERO_TEXELS: u64 = 8 << 20;

/// Cache a lazily allocated resource once it succeeds, retrying failed
/// allocations on later frames (at most once per `frame`) so transient VRAM
/// pressure does not permanently disable discard zeroing for the session.
fn kept_once_retry<'a, T>(
    cell: &'a std::sync::OnceLock<T>,
    failed: &std::sync::atomic::AtomicU64,
    frame: u64,
    make: impl FnOnce() -> Option<T>,
) -> Option<&'a T> {
    use std::sync::atomic::Ordering::Relaxed;
    if let Some(value) = cell.get() {
        return Some(value);
    }
    let tag = frame.wrapping_add(1);
    if failed.load(Relaxed) == tag {
        return None;
    }
    match make() {
        Some(value) => {
            let _ = cell.set(value);
            cell.get()
        }
        None => {
            failed.store(tag, Relaxed);
            None
        }
    }
}

/// [`ZERO_TEXELS`] bytes of zeros in the card's memory, the source of
/// [`copy_zeros`]: a committed buffer as the system made it, which nothing
/// writes. Made at the first successful call; failed allocations under VRAM
/// pressure retry in a later frame.
fn zero_texels() -> Option<&'static ID3D12Resource> {
    static ZEROS: std::sync::OnceLock<ID3D12Resource> = std::sync::OnceLock::new();
    static FAILED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    kept_once_retry(&ZEROS, &FAILED, crate::frame::current(), || {
        let zeros = crate::host::host()?.uav_buffer(crate::hostmem::Pool::Copies, ZERO_TEXELS)?;
        crate::host::name(&zeros, || "zeros for the alias pool's textures".to_owned());
        Some(zeros)
    })
}

/// The boxes `[y, z, height, depth]` in which a subresource of `height`
/// rows of `pitch` bytes and `depth` slices is filled from a buffer of
/// [`ZERO_TEXELS`] bytes: whole slices, as many as it holds, or rows of one
/// slice. (A 3840x2160 texture of 8 bytes a texel is 63 MB: a buffer as
/// large would take memory from the card the pool is shared to save.)
fn zero_boxes(height: u32, depth: u32, pitch: u32) -> impl Iterator<Item = [u32; 4]> {
    let slice = u64::from(height) * u64::from(pitch);
    let (rows, slices) = if slice <= ZERO_TEXELS {
        (height, ZERO_TEXELS / slice.max(1))
    } else {
        ((ZERO_TEXELS / u64::from(pitch)) as u32, 1)
    };
    (0..depth)
        .step_by(slices as usize)
        .flat_map(move |z| (0..height).step_by(rows as usize).map(move |y| [y, z, rows.min(height - y), depth.min(z + slices as u32) - z]))
}

/// Copies zeros from `zeros` ([`zero_texels`]) into subresource range `sub`
/// of `host_tex` using its cached [`crate::resource::ZeroCopyPlan`], falling
/// back cleanly to [`copy_zeros_fallback`] for any uncached/exotic format.
fn copy_zeros_cached(
    list: &ID3D12GraphicsCommandList7,
    host_tex: &crate::resource::HostTexture,
    sub: [u32; 6],
    zeros: &ID3D12Resource,
) {
    use windows::Win32::Graphics::Direct3D12::*;
    let Some(plan) = host_tex.zero_copy_plan(ZERO_TEXELS).filter(|p| p.planes == 1) else {
        copy_zeros_fallback(list, &host_tex.texture, host_tex.desc(), sub, zeros);
        return;
    };
    let (mip_range, slice_range) = clear_ranges(plan.mips, plan.array_size, sub);
    for index in slice_range.flat_map(|slice| mip_range.clone().map(move |mip| mip + slice * plan.mips)) {
        let Some(sub_plan) = plan.subs.get(index as usize) else {
            continue;
        };
        let fp = sub_plan.footprint;
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(&host_tex.texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: index,
            },
        };
        for [y, z, height, depth] in zero_boxes(fp.Height, fp.Depth, fp.RowPitch) {
            let from = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(zeros) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Height: height,
                            Depth: depth,
                            ..fp
                        },
                    },
                },
            };
            // SAFETY: an open list, a live texture the list holds
            // (`HostList::stated_all`) and a buffer that is never let go.
            unsafe { list.CopyTextureRegion(&to, 0, y, z, &from, None) };
        }
    }
}

/// Fallback uncached copy-zero path for formats rejected by [`ZeroCopyPlan`].
fn copy_zeros_fallback(
    list: &ID3D12GraphicsCommandList7,
    texture: &ID3D12Resource,
    desc: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
    sub: [u32; 6],
    zeros: &ID3D12Resource,
) {
    use windows::Win32::Graphics::Direct3D12::*;
    let Some(host) = crate::host::host() else { return };
    let mips = u32::from(desc.MipLevels).max(1);
    let slices = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(desc.DepthOrArraySize).max(1) };
    let (mip_range, slice_range) = clear_ranges(mips, slices, sub);
    for index in slice_range.flat_map(|slice| mip_range.clone().map(move |mip| mip + slice * mips)) {
        let mut whole = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        // SAFETY: a plain query of the device for one subresource.
        unsafe { host.device.GetCopyableFootprints(desc, index, 1, 0, Some(&mut whole), None, None, None) };
        if whole.Footprint.RowPitch == 0 || u64::from(whole.Footprint.RowPitch) > ZERO_TEXELS {
            continue;
        }
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: index },
        };
        for [y, z, height, depth] in zero_boxes(whole.Footprint.Height, whole.Footprint.Depth, whole.Footprint.RowPitch) {
            let from = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(zeros) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Height: height, Depth: depth, ..whole.Footprint },
                    },
                },
            };
            // SAFETY: an open list, a live texture the list holds
            // (`HostList::stated_all`) and a buffer that is never let go.
            unsafe { list.CopyTextureRegion(&to, 0, y, z, &from, None) };
        }
    }
}

#[cfg(test)]
fn zero_plan(
    textures: &[Texture],
    zeroed: &[usize],
    needed: usize,
    reserve: impl FnOnce(usize) -> Result<(), ()>,
    scratch: &mut BatchScratch,
) -> Option<()> {
    zero_plan_with_prior(textures, zeroed, &[], &[], false, needed, reserve, scratch)
}

/// The batches [`zero_textures`] records: [`zeroed_batch_with_prior`] of the
/// call's entries when the clears' `needed` view slots can be reserved, or
/// `None` when they cannot — then the title's own batch is recorded with
/// nothing cleared and nothing restored, never a transition through
/// RENDER_TARGET as though the clear had happened. Nothing to reserve (`needed`
/// zero): the injection stands without a reservation. The batches live in
/// `scratch`, reused across calls.
fn zero_plan_with_prior(
    textures: &[Texture],
    zeroed: &[usize],
    prior_in_list: &[(usize, PriorInList)],
    promoted_clears: &[usize],
    s3_enabled: bool,
    needed: usize,
    reserve: impl FnOnce(usize) -> Result<(), ()>,
    scratch: &mut BatchScratch,
) -> Option<()> {
    if needed > 0 && reserve(needed).is_err() {
        // The caller records the title's own batch; the scratch's buffers
        // must not carry the last call's clears or restores into it.
        scratch.cleared.clear();
        scratch.cleared_prior.clear();
        scratch.needs_rt_flush = false;
        scratch.widened_sync.clear();
        scratch.then.clear();
        scratch.first.clear();
        return None;
    }
    zeroed_batch_with_prior(textures, zeroed, prior_in_list, promoted_clears, s3_enabled, scratch);
    Some(())
}

/// Transient fallback RTV slots needed across `zeroed`: `0` on the steady
/// path where [`crate::resource::HostTexture::ensure_clear_rtvs`] supplies
/// persistent CPU RTV handles without touching `GetDesc()` or `RTV_VIEWS`.
fn cleared_slots(
    copies: &[std::sync::Arc<crate::resource::HostTexture>],
    says: &[(usize, bool)],
    textures: &[Texture],
    zeroed: &[usize],
) -> usize {
    let mut needed = 0usize;
    for &i in zeroed {
        let Some(&(at, _)) = says.get(i) else { continue };
        let Some(host_tex) = copies.get(at) else { continue };
        if host_tex.ensure_clear_rtvs().is_some() {
            continue;
        }
        let [mips, slices, _] = host_tex.shape();
        let (mip_range, slice_range) = clear_ranges(mips, slices, textures[i].sub);
        needed = needed.max(mip_range.len() * slice_range.len());
    }
    needed
}

/// Grows this thread's render target view heap to `capacity` slots, as the
/// clears of a call take them ([`RTV_VIEWS`], [`clear_range`]). Fails when
/// the host has no device or the heap cannot be made.
fn reserve_views(capacity: usize) -> Result<(), ()> {
    use windows::Win32::Graphics::Direct3D12::*;
    let Some(host) = crate::host::host() else { return Err(()) };
    RTV_VIEWS.with(|views| {
        let mut views = views.borrow_mut();
        if views.as_ref().is_none_or(|(_, held)| *held < capacity as u32) {
            // SAFETY: a plain creation on our device.
            let made = unsafe {
                host.device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: capacity.max(16) as u32,
                    ..Default::default()
                })
            };
            let Ok(made) = made else { return Err(()) };
            *views = Some((made, capacity.max(16) as u32));
        }
        Ok(())
    })
}

// This thread's render target view heap for the clears of a call
// ([`clear_range`]), grown to the most a call has needed
// ([`reserve_views`]). (A clear's view is read when the clear is
// recorded, as for every non-shader-visible view, so the slots are free
// again once the call returns.)
thread_local! {
    static RTV_VIEWS: std::cell::RefCell<Option<(ID3D12DescriptorHeap, u32)>> = const { std::cell::RefCell::new(None) };
}

/// The kind of render target view a clear's view of a texture takes:
/// every texture dimension the allocator places a render target in (its
/// `d3d12ma` resource classes) has one, so no pooled target's clear is
/// silently skipped. `array`: more than one array slice.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum RtvKind {
    Texture1D,
    Texture1DArray,
    Texture2D,
    Texture2DArray,
    Texture3D,
}

/// The [`RtvKind`] of a texture of `dimension`, which has more than one
/// array slice: none for a buffer, which is no render target.
pub(crate) fn rtv_kind(dimension: D3D12_RESOURCE_DIMENSION, array: bool) -> Option<RtvKind> {
    use windows::Win32::Graphics::Direct3D12::*;
    match dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE1D => Some(if array { RtvKind::Texture1DArray } else { RtvKind::Texture1D }),
        D3D12_RESOURCE_DIMENSION_TEXTURE2D => Some(if array { RtvKind::Texture2DArray } else { RtvKind::Texture2D }),
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => Some(RtvKind::Texture3D),
        _ => None,
    }
}

/// Clears subresource range `sub` of `host_tex` in `RENDER_TARGET` to zero,
/// using persistent per-`HostTexture` CPU RTV descriptors on the steady path
/// and falling back to thread-local `RTV_VIEWS` only if arena growth fails.
fn clear_range_cached(
    list: &ID3D12GraphicsCommandList7,
    host_tex: &crate::resource::HostTexture,
    sub: [u32; 6],
) {
    let [mips, slices, _] = host_tex.shape();
    let (mip_range, slice_range) = clear_ranges(mips, slices, sub);
    if mip_range.is_empty() || slice_range.is_empty() {
        return;
    }
    let color = if host_tex.pooled_clearable_uav() { [0.0; 4] } else { host_tex.clear_color().unwrap_or([0.0; 4]) };
    if let Some(cached) = host_tex.ensure_clear_rtvs() {
        for mip in mip_range {
            for slice in slice_range.clone() {
                if let Some(handle) = cached.handle(mip, slice) {
                    // SAFETY: persistent non-shader-visible CPU RTV handle for live `host_tex`.
                    unsafe { list.ClearRenderTargetView(handle, &color, None) };
                }
            }
        }
        return;
    }
    clear_range_fallback(list, &host_tex.texture, host_tex.desc(), host_tex.clear_format(), color, mip_range, slice_range);
}

fn clear_range_fallback(
    list: &ID3D12GraphicsCommandList7,
    texture: &ID3D12Resource,
    desc: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
    rtv_format: Option<u32>,
    color: [f32; 4],
    mip_range: std::ops::Range<u32>,
    slice_range: std::ops::Range<u32>,
) {
    use windows::Win32::Graphics::Direct3D12::*;
    let Some(rtv_format) = rtv_format else { return };
    let rtv_format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(rtv_format as i32);
    let Some(host) = crate::host::host() else { return };
    RTV_VIEWS.with(|views| {
        let held = views.borrow();
        let Some((heap, _)) = held.as_ref() else { return };
        // SAFETY: plain queries of a live heap and device.
        let (start, step) = unsafe {
            (heap.GetCPUDescriptorHandleForHeapStart(), host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV))
        };
        let mut slot = 0usize;
        for mip in mip_range {
            for slice in slice_range.clone() {
                let handle = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start.ptr + slot * step as usize };
                slot += 1;
                let mut view = D3D12_RENDER_TARGET_VIEW_DESC { Format: rtv_format, ..Default::default() };
                match rtv_kind(desc.Dimension, desc.DepthOrArraySize > 1) {
                    Some(RtvKind::Texture3D) => {
                        view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE3D;
                        view.Anonymous.Texture3D = D3D12_TEX3D_RTV { MipSlice: mip, FirstWSlice: 0, WSize: u32::MAX };
                    }
                    Some(RtvKind::Texture2DArray) => {
                        view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
                        view.Anonymous.Texture2DArray =
                            D3D12_TEX2D_ARRAY_RTV { MipSlice: mip, FirstArraySlice: slice, ArraySize: 1, PlaneSlice: 0 };
                    }
                    Some(RtvKind::Texture2D) => {
                        view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
                        view.Anonymous.Texture2D = D3D12_TEX2D_RTV { MipSlice: mip, PlaneSlice: 0 };
                    }
                    Some(RtvKind::Texture1DArray) => {
                        view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE1DARRAY;
                        view.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_RTV { MipSlice: mip, FirstArraySlice: slice, ArraySize: 1 };
                    }
                    Some(RtvKind::Texture1D) => {
                        view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE1D;
                        view.Anonymous.Texture1D = D3D12_TEX1D_RTV { MipSlice: mip };
                    }
                    None => return,
                }
                // SAFETY: a slot of our heap no other clear of this call
                // uses, a live resource and a view of a subresource it has.
                unsafe {
                    host.device.CreateRenderTargetView(texture, Some(&view), handle);
                    list.ClearRenderTargetView(handle, &color, None);
                }
            }
        }
    });
}

/// The plane-0 mips and slices cleared or zero-copied for a barrier's
/// subresource range `sub` of a texture of `mips` levels and `slices` slices:
/// all, one plane-0 subresource by index (`sub[1] == 0`), or an explicit
/// range touching plane 0 (`sub[4] == 0`), cut to the texture's bounds.
fn clear_ranges(mips: u32, slices: u32, sub: [u32; 6]) -> (std::ops::Range<u32>, std::ops::Range<u32>) {
    if mips == 0 || slices == 0 {
        return (0..0, 0..0);
    }
    if sub[0] == ALL_SUBRESOURCES {
        (0..mips, 0..slices)
    } else if sub[1] == 0 {
        let plane0_total = u64::from(mips) * u64::from(slices);
        if u64::from(sub[0]) >= plane0_total {
            return (0..0, 0..0);
        }
        let (mip, slice) = (sub[0] % mips, sub[0] / mips);
        (mip..mip + 1, slice..slice + 1)
    } else if sub[4] > 0 {
        (0..0, 0..0)
    } else {
        // (A count may be `u32::MAX`, all that remain: as `twin_copy_indices`.)
        (sub[0]..sub[0].saturating_add(sub[1]).min(mips), sub[2]..sub[2].saturating_add(sub[3].max(1)).min(slices))
    }
}

/// A legacy transition of the title's (`ResourceBarrier`) of title texture
/// `resource` from state `before` to `after`, of one subresource or all
/// (`u32::MAX`): the texture barrier between the layouts the specification
/// gives the two states, with every access either holds, recorded as a
/// title entry is ([`title_groups`]). A title texture is driven by
/// enhanced barriers alone.
pub(crate) fn title_transition(list: &HostList, resource: usize, subresource: u32, before: u32, after: u32) {
    if crate::t4::enabled() {
        list.t4_join_before_tex_barrier();
    }
    let record = TextureRecord {
        sync: [SYNC_ALL, SYNC_ALL],
        access: [ACCESS_COMMON, ACCESS_COMMON],
        layout: [state_layout(before), state_layout(after)],
        resource,
        sub: [subresource, 0, 0, 0, 0, 0],
        flags: 0,
        _pad: 0,
    };
    let group = Group { kind: GROUP_TEXTURE, count: 1, records: std::ptr::from_ref(&record).cast() };
    title_groups(list, 1, std::ptr::from_ref(&group).cast());
}

/// The title's wait for earlier work (pipeline sync 0x420) on `list`: a
/// global barrier ALL / COMMON to ALL / COMMON.
pub(crate) fn sync_wait(list: &HostList) {
    list.bump_indirect_epoch();
    flush(list);
    #[cfg(feature = "diagnostics")]
    crate::passes::by(stats::SITE_SYNC);
    list.mark_work();
    record(&list.list7, &[FULL], &[]);
    #[cfg(feature = "diagnostics")]
    recorded(list, stats::SITE_SYNC);
}

/// The title's wait for earlier work as [`sync_wait`] records it, into
/// `list`, a list of ours; the error of its cast to
/// `ID3D12GraphicsCommandList7` if that fails (the host device's lists
/// have the interface, `crate::host` `enhanced_barriers`).
pub(crate) fn sync_on(list: &ID3D12GraphicsCommandList) -> windows::core::Result<()> {
    record(&list.cast()?, &[FULL], &[]);
    Ok(())
}

/// What `crate::barriers` keeps of a host list's draws and barrier calls
/// (`crate::host::HostList::barrier_marks`), for the list numbered `id`
/// ([`HostList::id`]): taken anew when the number is not the list's now.
#[cfg(feature = "diagnostics")]
#[derive(Default)]
pub(crate) struct Marks {
    id: u64,
    /// A key of the target set of the list's last draw, and the barrier
    /// calls recorded since ([`drawn`]).
    targets: u64,
    since_draw: u32,
    /// Barrier calls of any kind recorded into the list ([`recorded`],
    /// [`other_barrier`]).
    calls: u64,
    /// The title's barrier calls ordering execute-indirect after them, and
    /// its syncs 0x420 ([`title_ordered_indirect`]).
    ordering: u64,
    /// The layout the title's barriers in this list last stated of each
    /// texture they named ([`stated`]): of the whole texture, or none where
    /// its last entry named a range of subresources.
    stated: std::collections::HashMap<usize, Option<u32>>,
    /// The uses in this list of textures no barrier of the list had named,
    /// each its texture, the host state the use needs and the use's place
    /// in the code: counted when the list is submitted ([`submitted`]).
    pending: Vec<(usize, u32, (&'static str, u32))>,
}

#[cfg(feature = "diagnostics")]
fn marks(list: &HostList) -> std::sync::MutexGuard<'_, Marks> {
    let mut marks = list.barrier_marks();
    let id = list.id();
    if marks.id != id {
        *marks = Marks { id, ..Default::default() };
    }
    marks
}

/// Diagnostics: the layouts a title call states of its textures are kept
/// for the list ([`Marks::stated`]), for [`used`] and
/// [`submitted`]. (A texture a call names both whole and by a range counts
/// as named by the range: the call's order between the two is not kept.)
#[cfg(feature = "diagnostics")]
fn stated(list: &HostList, read: &Read) {
    if read.told.is_empty() && read.ranged_named.is_empty() {
        return;
    }
    let mut marks = marks(list);
    for &(resource, after) in &read.told {
        marks.stated.insert(resource, Some(after));
    }
    for &resource in &read.ranged_named {
        marks.stated.insert(resource, None);
    }
}

/// The host states a texture in layout `layout` (a `D3D12_BARRIER_LAYOUT`)
/// may be used in, by the enhanced barriers specification's table of the
/// accesses each layout is compatible with: shader reads 0x40 | 0x80, depth
/// read 0x20 and write 0x10, render target 0x4, unordered access 0x8, copy
/// destination 0x400 and source 0x800, resolve destination 0x1000 and
/// source 0x2000; as the host has the title's layout ([`side`]). A layout
/// not in the table holds none.
#[cfg(feature = "diagnostics")]
fn layout_holds(layout: u32) -> u32 {
    const SHADER: u32 = 0x40 | 0x80;
    match layout {
        // COMMON; GENERIC_READ.
        0 => SHADER | 0x400 | 0x800,
        1 => SHADER | 0x800,
        // RENDER_TARGET, UNORDERED_ACCESS, DEPTH_STENCIL_WRITE and _READ,
        // SHADER_RESOURCE, COPY_SOURCE, COPY_DEST, RESOLVE_SOURCE and _DEST.
        2 => 0x4,
        3 => 0x8,
        4 => 0x10 | 0x20,
        5 => 0x20,
        // (GENERIC_READ on the host, [`side`].)
        6 => SHADER | 0x800,
        7 => 0x800,
        8 => 0x400,
        9 => 0x2000,
        10 => 0x1000,
        // The back buffer handed to the display: the common layout on the
        // host ([`side`]).
        31 => SHADER | 0x400 | 0x800,
        // The direct queue's COMMON, GENERIC_READ, UNORDERED_ACCESS,
        // SHADER_RESOURCE, COPY_SOURCE, COPY_DEST.
        18 => SHADER | 0x400 | 0x800 | 0x8,
        19 | 21 => SHADER | 0x800 | 0x20 | 0x2000,
        20 => 0x8,
        22 => 0x800,
        23 => 0x400,
        24 => SHADER | 0x400 | 0x800 | 0x8,
        25 | 27 => SHADER | 0x800,
        26 => 0x8,
        28 => 0x800,
        29 => 0x400,
        _ => 0,
    }
}

/// Diagnostics: a command of the title's in `list` uses title texture
/// `resource` in a way that needs host state `wanted` (the legacy state of
/// the use: a target, a depth target read or written, a shader's read or
/// unordered access, a copy's or resolve's side), at `at` in the code.
/// Counted by what the title's own barriers said of the texture
/// ([`stats::Moved`]): the layer records no layout change for the use, so
/// the layout the title states must hold it. With a barrier of the texture
/// in the list already, by that; else when the list is submitted
/// ([`submitted`]), by the barriers of the lists submitted before it: the
/// title states a list's first use of a texture in a list of its own,
/// recorded when the lists are submitted and submitted ahead of them
/// (`gctx_barrier_record_transition`'s first uses).
#[cfg(feature = "diagnostics")]
pub(crate) fn used(list: &HostList, resource: usize, wanted: u32, at: &'static std::panic::Location<'static>) {
    use stats::Moved;
    let site = (at.file(), at.line());
    let said = {
        let mut marks = marks(list);
        let Some(&said) = marks.stated.get(&resource) else {
            marks.pending.push((resource, wanted, site));
            return;
        };
        said
    };
    count_move(said, wanted, site, [Moved::Stated, Moved::Other, Moved::Ranged]);
}

/// Diagnostics: `list` is submitted, in the title's order. Its uses of
/// textures no barrier of its own had named ([`used`]) are counted
/// by what the lists submitted before it said, and what its own barriers
/// say is kept for the lists after it ([`stats::NAMED`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn submitted(list: &HostList) {
    use stats::Moved;
    let (pending, stated) = {
        let mut marks = marks(list);
        let stated: Vec<(usize, Option<u32>)> = marks.stated.iter().map(|(&r, &s)| (r, s)).collect();
        (std::mem::take(&mut marks.pending), stated)
    };
    if pending.is_empty() && stated.is_empty() {
        return;
    }
    let said: Vec<Option<Option<u32>>> = {
        let mut named = stats::NAMED.lock().unwrap_or_else(|e| e.into_inner());
        let named = named.get_or_insert_with(Default::default);
        let said = pending.iter().map(|p| named.get(&p.0).copied()).collect();
        named.extend(stated);
        said
    };
    for (&(_, wanted, site), said) in pending.iter().zip(said) {
        match said {
            Some(said) => count_move(said, wanted, site, [Moved::EarlierStated, Moved::EarlierOther, Moved::EarlierRanged]),
            None => count_move(None, wanted, site, [Moved::Never; 3]),
        }
    }
}

/// One use counted ([`stats::MOVED`]): `said`, the layout
/// the title's last barrier left the whole texture in (none: it named a
/// range), holds host state `wanted`, does not, or is none, as `classes`.
#[cfg(feature = "diagnostics")]
fn count_move(said: Option<u32>, wanted: u32, site: (&'static str, u32), classes: [stats::Moved; 3]) {
    // (The common state, no bit: held by the common layouts alone.)
    let holds = |layout: u32| {
        if wanted == 0 { matches!(layout, 0 | 18) } else { layout_holds(layout) & wanted == wanted }
    };
    let class = match said {
        Some(layout) if holds(layout) => classes[0],
        Some(layout) => {
            let mut other = stats::MOVED_OTHER.lock().unwrap_or_else(|e| e.into_inner());
            *other.get_or_insert_with(Default::default).entry((layout, wanted)).or_insert(0) += 1;
            classes[1]
        }
        None => classes[2],
    };
    let mut moved = stats::MOVED.lock().unwrap_or_else(|e| e.into_inner());
    moved.get_or_insert_with(Default::default).entry(site).or_insert([0; 7])[class as usize] += 1;
}

/// A host barrier call of site `site` was recorded into `list`.
#[cfg(feature = "diagnostics")]
pub(crate) fn recorded(list: &HostList, site: usize) {
    stats::add(site, 1);
    let mut marks = marks(list);
    marks.since_draw += 1;
    marks.calls += 1;
}

/// A barrier call of no site above was recorded into `list` (the title's
/// legacy barriers): for [`epochs`] only.
#[cfg(feature = "diagnostics")]
pub(crate) fn other_barrier(list: &HostList) {
    marks(list).calls += 1;
}

/// A title barrier call with an entry ordering execute-indirect after it,
/// or a sync 0x420, was recorded into `list`: for [`epochs`].
#[cfg(feature = "diagnostics")]
pub(crate) fn title_ordered_indirect(list: &HostList) {
    marks(list).ordering += 1;
}

/// The barrier calls of any kind recorded into `list` so far, and the
/// title's calls ordering execute-indirect ([`Marks`]): what
/// `crate::draw::State`'s count of unordered views compares.
#[cfg(feature = "diagnostics")]
pub(crate) fn epochs(list: &HostList) -> (u64, u64) {
    let marks = marks(list);
    (marks.calls, marks.ordering)
}

/// A draw into the target set `targets` (a key of its handles) is
/// recorded into `list`: the barrier calls recorded since the list's last
/// draw into the same set are counted (each may end a render pass that
/// the draws could have shared).
#[cfg(feature = "diagnostics")]
pub(crate) fn drawn(list: &HostList, targets: u64) {
    let mut marks = marks(list);
    if marks.targets == targets {
        stats::add(stats::BETWEEN_DRAWS, u64::from(marks.since_draw));
    }
    marks.targets = targets;
    marks.since_draw = 0;
}

/// What orders the record of an indirect execution of the title's own
/// record on the host (counted).
#[cfg(feature = "diagnostics")]
pub(crate) enum Execution {
    /// Unclamped, the record in an unordered access range bound earlier in
    /// its host list; whether a title barrier ordering execute-indirect
    /// stands after the last such bind.
    Bound(bool),
    /// Unclamped, the record bound as a UAV nowhere earlier in its host
    /// list (written in another list, or not by a shader).
    Elsewhere,
    /// Clamped (the clamp reads the record in a shader).
    Clamped,
}

/// An indirect execution of the title's record, `first` of its host list.
#[cfg(feature = "diagnostics")]
pub(crate) fn execution(e: Execution, first: bool) {
    stats::add(
        match e {
            Execution::Bound(true) => stats::INDIRECT_BOUND_ORDERED,
            Execution::Bound(false) => stats::INDIRECT_BOUND_OPEN,
            Execution::Elsewhere => stats::INDIRECT_ELSEWHERE,
            Execution::Clamped => stats::INDIRECT_CLAMPED,
        },
        1,
    );
    if first {
        stats::add(stats::INDIRECT_FIRST, 1);
    }
}

/// A command binding an unordered access view that a command which may
/// store bound earlier in its host list, with no barrier call between
/// (`indirect`: an indirect execution), counted.
#[cfg(feature = "diagnostics")]
pub(crate) fn unordered(indirect: bool) {
    stats::add(if indirect { stats::UNORDERED_INDIRECT } else { stats::UNORDERED_OTHER }, 1);
}

/// A pipeline sync of the title's: vt+0x418 (`cache`, a cache write-back
/// or invalidate) or vt+0x420 (a wait for earlier work), counted and noted.
#[cfg(feature = "diagnostics")]
pub(crate) fn sync_seen(list: &HostList, cache: bool, flags: u32, control: u32, recorded: &str) {
    stats::add(if cache { stats::SYNC_418 } else { stats::SYNC_420 }, 1);
    list.note_op(|| {
        format!(
            "pipeline sync {} flags {flags:#x} control {control:#x}: {recorded}",
            if cache { "0x418 (caches)" } else { "0x420 (wait for earlier work)" }
        )
    });
}

#[cfg(feature = "diagnostics")]
pub(crate) mod stats {
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use super::Global;

    pub(crate) const CALLS: usize = 0;
    pub(crate) const BUFFER_ENTRIES: usize = 1;
    pub(crate) const TEXTURE_ENTRIES: usize = 2;
    pub(crate) const PASSED: usize = 3;
    pub(crate) const DROPPED_BEFORE: usize = 4;
    pub(crate) const DROPPED_AFTER: usize = 5;
    pub(crate) const EMPTY_CALLS: usize = 6;
    pub(crate) const UNKNOWN_GROUPS: usize = 7;
    pub(crate) const UNKNOWN_VALUES: usize = 8;
    pub(crate) const CALLS_ORDERING_INDIRECT: usize = 9;
    pub(crate) const INDIRECT_FIRST: usize = 10;
    pub(crate) const INDIRECT_BOUND_ORDERED: usize = 11;
    pub(crate) const INDIRECT_BOUND_OPEN: usize = 12;
    pub(crate) const INDIRECT_ELSEWHERE: usize = 13;
    pub(crate) const INDIRECT_CLAMPED: usize = 14;
    pub(crate) const SITE_TITLE: usize = 15;
    pub(crate) const SITE_COPY_BEFORE: usize = 16;
    pub(crate) const SITE_COPY_BETWEEN: usize = 17;
    pub(crate) const SITE_COPY_AFTER: usize = 18;
    pub(crate) const SITE_DUMP: usize = 19;
    pub(crate) const SITE_SYNC: usize = 20;
    pub(crate) const BETWEEN_DRAWS: usize = 21;
    pub(crate) const SYNC_418: usize = 22;
    pub(crate) const SYNC_420: usize = 23;
    pub(crate) const SITE_CLAMP_AFTER: usize = 24;
    pub(crate) const UNORDERED_INDIRECT: usize = 25;
    pub(crate) const UNORDERED_OTHER: usize = 26;
    pub(crate) const ANY_ACCESS: usize = 27;
    pub(crate) const TEXTURES_PASSED: usize = 28;
    pub(crate) const TEXTURES_REFUSED: usize = 29;
    pub(crate) const BRACKETS: usize = 30;
    pub(crate) const TWINS_IN: usize = 31;
    pub(crate) const TWINS_OUT: usize = 32;
    pub(crate) const TWINS_NOT: usize = 33;
    const COUNTERS: usize = 34;

    static COUNT: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];
    /// Entries by their four values (all read, kept or not).
    pub(crate) static PAIRS: Mutex<Option<HashMap<Global, u64>>> = Mutex::new(None);
    /// Buffer entries by the object they name.
    pub(crate) static OBJECTS: Mutex<Option<HashMap<usize, u64>>> = Mutex::new(None);

    pub(crate) fn add(c: usize, n: u64) {
        COUNT[c].fetch_add(n, Relaxed);
    }

    /// What the title's barriers said of a texture a command of the
    /// title's uses (`super::used`). The last one in the same list: left the
    /// whole texture in a layout that holds the use; in one that does not;
    /// named a range of its subresources. With none in the list yet, the
    /// last one of the lists submitted before it (`super::submitted`), the
    /// same three. Or no barrier of the title's in a list submitted before
    /// named the texture.
    #[derive(Clone, Copy)]
    pub(crate) enum Moved {
        Stated = 0,
        Other = 1,
        Ranged = 2,
        EarlierStated = 3,
        EarlierOther = 4,
        EarlierRanged = 5,
        Never = 6,
    }
    /// The uses by their place in the code and [`Moved`].
    pub(crate) static MOVED: Mutex<Option<HashMap<(&'static str, u32), [u64; 7]>>> = Mutex::new(None);
    /// Those of [`Moved::Other`] and [`Moved::EarlierOther`] by the
    /// title's layout and the host state the use needs.
    pub(crate) static MOVED_OTHER: Mutex<Option<HashMap<(u32, u32), u64>>> = Mutex::new(None);
    /// The textures a title barrier named in a list submitted so far, each
    /// with the layout the last one left the whole of it in (none: it named
    /// a range), in the order of submission. By the resource object's
    /// address: one made again at an address has what was said of the one
    /// before.
    pub(crate) static NAMED: Mutex<Option<HashMap<usize, Option<u32>>>> = Mutex::new(None);

    /// The barrier lines of the diagnostics report, per frame.
    pub(crate) fn report(frames: f64) {
        let c: Vec<f64> = COUNT.iter().map(|a| a.swap(0, Relaxed) as f64 / frames).collect();
        let pairs = PAIRS.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        let objects = OBJECTS.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        let mut objects: Vec<(usize, u64)> = objects.into_iter().collect();
        objects.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
        let most = objects.first().map_or_else(
            || "none".to_owned(),
            |&(object, n)| {
                let size = crate::resource::buffer_bytes(object as crate::object::This)
                    .map_or_else(|| "not a title buffer now".to_owned(), |(_, size)| format!("{size:#x} bytes"));
                format!("{:.1} name the most-named object {object:#x} ({size})", n as f64 / frames)
            },
        );
        let others: u64 = objects.iter().skip(1).map(|&(_, n)| n).sum();
        tracing::debug!(
            "  title barriers per frame: {:.1} calls ({:.1} with nothing passed to the host, {:.1} with an entry \
             ordering execute-indirect after it); entries {:.1} buffer, {:.1} texture; of the buffer entries {:.1} \
             kept as global barriers ({:.1} of them given any access, their pair being none a global barrier takes), \
             dropped {:.1} with SyncBefore NONE and {:.1} with SyncAfter NONE; of the texture entries {:.1} passed as \
             texture barriers on their host textures and {:.1} not (the host refused the texture; must be 0); {:.1} \
             groups of an unknown type or count and {:.1} entries with a value outside the title's mappings, each \
             made a full barrier; of the buffer entries {most}, {:.1} name {} other objects",
            c[CALLS],
            c[EMPTY_CALLS],
            c[CALLS_ORDERING_INDIRECT],
            c[BUFFER_ENTRIES],
            c[TEXTURE_ENTRIES],
            c[PASSED],
            c[ANY_ACCESS],
            c[DROPPED_BEFORE],
            c[DROPPED_AFTER],
            c[TEXTURES_PASSED],
            c[TEXTURES_REFUSED],
            c[UNKNOWN_GROUPS],
            c[UNKNOWN_VALUES],
            others as f64 / frames,
            objects.len().saturating_sub(1),
        );
        tracing::debug!(
            "  the layer's own on title textures per frame: {:.1} subresource ranges taken to a copy layout and back at \
             a submission (uploads, the copy back, the capture, the present); at the title's barriers of depth \
             textures with a colour twin, {:.1} twins given what the depth texture holds (entering UNORDERED_ACCESS) \
             and {:.1} depth textures what the twin holds (leaving it), {:.1} not given (a range of a depth texture \
             with a stencil plane; must be 0)",
            c[BRACKETS],
            c[TWINS_IN],
            c[TWINS_OUT],
            c[TWINS_NOT],
        );
        {
            let moved = MOVED.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
            let other = MOVED_OTHER.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
            let mut sites: Vec<((&'static str, u32), [u64; 7])> = moved.into_iter().collect();
            sites.sort_by_key(|(_, n)| std::cmp::Reverse(n.iter().sum::<u64>()));
            let mut all = [0u64; 7];
            for (_, n) in &sites {
                for (a, n) in all.iter_mut().zip(n) {
                    *a += n;
                }
            }
            let per = |n: u64| n as f64 / frames;
            let row = |n: &[u64; 7]| {
                let n: Vec<String> = n.iter().map(|&n| format!("{:.1}", per(n))).collect();
                n.join(" / ")
            };
            let by_site: Vec<String> = sites
                .iter()
                .take(16)
                .map(|((file, line), n)| format!("{}:{line} {}", file.rsplit(['/', '\\']).next().unwrap_or(file), row(n)))
                .collect();
            let mut other: Vec<((u32, u32), u64)> = other.into_iter().collect();
            other.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
            let other: Vec<String> = other
                .iter()
                .take(8)
                .map(|((layout, wanted), n)| {
                    format!("layout {} for state {wanted:#x} {:.1}", super::layout_name(*layout), per(*n))
                })
                .collect();
            tracing::debug!(
                "  uses of title textures by the title's commands per frame (once a list and texture and kind of use), by \
                 what the title's barriers said of the texture (its last one in the same list left the whole texture \
                 in a layout that holds the use / in one that does not / named a range of it / none in the list yet, \
                 and the last one of the lists submitted before it left it in a layout that holds the use / in one \
                 that does not / named a range of it / no title barrier submitted before named it: a texture the \
                 title does not track, in the common layout): {} in all; by the use's place in the code: {}; those \
                 in a layout that does not hold the use (must be none): {}",
                row(&all),
                by_site.join("; "),
                if other.is_empty() { "none".to_owned() } else { other.join(", ") },
            );
        }
        let mut pairs: Vec<(Global, u64)> = pairs.into_iter().collect();
        pairs.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
        let all = pairs.len();
        let top: Vec<String> =
            pairs.iter().take(10).map(|(g, n)| format!("{} {:.1}", g.text(), *n as f64 / frames)).collect();
        tracing::debug!(
            "  title barrier entries per frame by their values, the ten most frequent of {all}: {}",
            top.join(", ")
        );
        tracing::debug!(
            "  indirect executions of the title's own record per frame, by what orders the record: {:.1} unclamped \
             with the record in a UAV range bound earlier in its host list, {:.1} of them with a title barrier \
             ordering execute-indirect after the last such bind and {:.1} with none; {:.1} unclamped with the record \
             bound as a UAV nowhere earlier in its host list (written in another list or not by a shader: the dump's \
             scan places them); {:.1} clamped; {:.1} the first of their host list",
            c[INDIRECT_BOUND_ORDERED] + c[INDIRECT_BOUND_OPEN],
            c[INDIRECT_BOUND_ORDERED],
            c[INDIRECT_BOUND_OPEN],
            c[INDIRECT_ELSEWHERE],
            c[INDIRECT_CLAMPED],
            c[INDIRECT_FIRST],
        );
        tracing::debug!(
            "  commands per frame binding an unordered access view that a command which may store bound earlier in \
             the same host list, with no barrier call between: {:.1} indirect executions, {:.1} draws and dispatches \
             (views: textures by resource, buffers by title range, root views by address and set size, a table \
             entry's first view; views a program picks from the heap by index are not seen)",
            c[UNORDERED_INDIRECT],
            c[UNORDERED_OTHER],
        );
        tracing::debug!(
            "  host barrier calls per frame by site: {:.1} for the title's groups, {:.1} before, {:.1} between and \
             {:.1} after copies on the card, {:.1} before the dump's copies, {:.1} for pipeline syncs, {:.1} after a \
             clamp; {:.1} of these between \
             two draws of one target set in a host list (an upper bound on the render passes they end); pipeline \
             syncs seen: {:.1} 0x420, {:.1} 0x418",
            c[SITE_TITLE],
            c[SITE_COPY_BEFORE],
            c[SITE_COPY_BETWEEN],
            c[SITE_COPY_AFTER],
            c[SITE_DUMP],
            c[SITE_SYNC],
            c[SITE_CLAMP_AFTER],
            c[BETWEEN_DRAWS],
            c[SYNC_420],
            c[SYNC_418],
        );
    }
}

#[cfg(test)]
mod scope_hardware_test;

#[cfg(test)]
mod gb202_probes_test;

#[cfg(test)]
mod s3_fastclear_test;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn promoted_alias_discard_keeps_metadata_initialization_and_restores_shader_layout() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET as RTV, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS as UAV,
        };
        for (layout, access) in [
            (LAYOUT_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS),
            (LAYOUT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE),
        ] {
            let mut entry = tex(0x2000, 0, LAYOUT_UNDEFINED, layout, BARRIER_FLAG_DISCARD);
            entry.sync = [SYNC_NONE, SYNC_COMPUTE_SHADING];
            entry.access = [ACCESS_NO_ACCESS, access];
            assert_eq!(taken(entry.layout, entry.flags, UAV, 28, 1), Some(Taken::Copied));
            assert_eq!(taken(entry.layout, entry.flags, UAV | RTV, 28, 1), Some(Taken::Cleared));
            for s3 in [true, false] {
                let mut scratch = BatchScratch::new();
                zeroed_batch_with_prior(
                    &[entry], &[0], &[(0, PriorInList::Uniform(layout, SYNC_COMPUTE_SHADING))], &[0], s3, &mut scratch,
                );
                assert!(scratch.needs_rt_flush);
                assert_eq!(scratch.first[0].layout, [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET]);
                assert_eq!(scratch.first[0].sync, [SYNC_ALL, SYNC_RENDER_TARGET]);
                assert_eq!(scratch.first[0].access, [ACCESS_NO_ACCESS, ACCESS_RENDER_TARGET]);
                assert_eq!(scratch.first[0].flags, BARRIER_FLAG_DISCARD);
                assert_eq!(scratch.then[0].layout, [LAYOUT_RENDER_TARGET, layout]);
                assert_eq!(scratch.then[0].sync, [SYNC_RENDER_TARGET, SYNC_COMPUTE_SHADING]);
                assert_eq!(scratch.then[0].access, [ACCESS_RENDER_TARGET, access]);
            }
        }
    }

    #[test]
    fn promoted_clear_falls_back_to_ordered_copy_when_rtv_reservation_fails() {
        let mut promoted = tex(0x2000, 0, LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, BARRIER_FLAG_DISCARD);
        promoted.sync = [SYNC_NONE, SYNC_COMPUTE_SHADING];
        promoted.access = [ACCESS_NO_ACCESS, ACCESS_UNORDERED_ACCESS];
        let ordinary = tex(0x3000, 0, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, BARRIER_FLAG_DISCARD);
        let textures = [promoted, ordinary];
        let mut scratch = BatchScratch::new();
        let mut copies = vec![1];
        assert!(zero_plan_with_prior(&textures, &[0], &[], &[0], true, 1, |_| Err(()), &mut scratch).is_none());
        fallback_promoted_clears(&mut copies, &[0]);
        copied_batch(&textures, &copies, &mut scratch);
        assert_eq!(scratch.copied_picks, [0, 1]);
        assert!(scratch.cleared.is_empty() && scratch.then.is_empty());
        assert_eq!(scratch.to_copy[0].layout, [LAYOUT_UNORDERED_ACCESS, LAYOUT_COPY_DEST]);
        assert_eq!(scratch.from_copy[0].layout, [LAYOUT_COPY_DEST, LAYOUT_UNORDERED_ACCESS]);
    }

    #[test]
    #[ignore = "requires native D3D12 tiled resources and enhanced barriers on GB202"]
    fn first_by_need_tiled_uav_discard_reads_zero_on_hardware() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_SAMPLE_DESC,
        };
        use windows::core::{IUnknown, Interface};

        const BASE: usize = 0x7000_0000_0000;
        const SPAN: usize = 512 << 20;
        const PAGE: usize = 64 << 10;
        const SIDE: usize = 256;
        fn pages(from: usize, to: usize, out: &mut Vec<(usize, [usize; 2])>) -> bool {
            out.extend((from..to).step_by(PAGE).map(|at| (at, [1, (at - BASE) % SPAN])));
            true
        }
        let run = |budget: u64, promoted: bool| {
            crate::cardmem::ask(Some(budget << 20));
            let host = crate::host::host().expect("native D3D12 device");
            assert!(host.is_nvidia_blackwell());
            assert!(crate::perf_flags::deep_barriers());
            assert_eq!(crate::cardmem::figures().unwrap().budget, budget << 20);
            assert!(!crate::cardmem::share_pool(), "no sharing before the first layout");
            let (kind, flags, protect) = crate::regions::POOL;
            crate::regions::mapped_pages_from(pages);
            crate::regions::reserved(BASE, 8 * SPAN, kind, flags, protect, false);
            let make = |index: usize, side: usize, format: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS| -> IUnknown {
                let desc = D3D12_RESOURCE_DESC1 {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: side as u64, Height: side as u32, DepthOrArraySize: 1, MipLevels: 1,
                    Format: format, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Flags: flags,
                    ..Default::default()
                };
                let mut raw = std::ptr::null();
                let device = host.device.as_raw().cast_const().cast();
                assert_eq!(crate::resource::create_at_address(
                    device, (BASE + index * SPAN) as u64, (&raw const desc).cast(), LAYOUT_UNDEFINED,
                    std::ptr::null(), &crate::resource::PAGEABLE_IIDS[0], &mut raw,
                ), crate::object::S_OK);
                assert!(!raw.is_null());
                // SAFETY: create_at_address returned an owning interface.
                unsafe { IUnknown::from_raw(raw.cast_mut().cast()) }
            };
            let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
            let first = make(0, SIDE, DXGI_FORMAT_R8G8B8A8_UNORM, uav | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
            let second = make(1, SIDE, DXGI_FORMAT_R8G8B8A8_UNORM, uav);
            // Six members use 3 GiB of untiled backing, above 20% of either budget.
            let _large: Vec<_> = (2..8).map(|i| make(i, 8192, DXGI_FORMAT_R16G16B16A16_FLOAT, uav)).collect();
            let resources = [&first, &second].map(|r| crate::resource::host_copy(r.as_raw().cast()).unwrap());
            assert!(crate::cardmem::share_pool(), "first layout must share by need");
            assert!(resources.iter().all(|tex| tex.pooled()
                && tex.desc().Layout == D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE));
            assert_eq!(resources[1].pooled_clearable_uav(), promoted);
            assert_eq!(resources[1].desc().Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET), promoted);
            assert!(crate::poolheap::same_tiles_for_test(BASE, BASE + SPAN), "the canary and UAV must use identical tiles");
            let snapshot = crate::poolheap::vram_snapshot();
            assert_eq!(snapshot.tiled, 8);
            assert_eq!(snapshot.placed, 0);
            let list = host.new_list().expect("direct command list");
            list.mark_work();
            let barrier = |r: &IUnknown, before: (u32, u32, u32), after: (u32, u32, u32), flags| {
                let record = TextureRecord {
                    sync: [before.0, after.0], access: [before.1, after.1], layout: [before.2, after.2],
                    resource: r.as_raw() as usize, sub: WHOLE, flags, _pad: 0,
                };
                let group = Group { kind: GROUP_TEXTURE, count: 1, records: (&raw const record).cast() };
                title_groups(&list, 1, (&raw const group).cast());
                flush(&list);
            };
            let undefined = (SYNC_NONE, ACCESS_NO_ACCESS, LAYOUT_UNDEFINED);
            let target = (SYNC_RENDER_TARGET, ACCESS_RENDER_TARGET, LAYOUT_RENDER_TARGET);
            let uav = (SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS);
            let srv = (SYNC_COMPUTE_SHADING, ACCESS_SHADER_RESOURCE, LAYOUT_SHADER_RESOURCE);
            let copy = (SYNC_COPY, ACCESS_COPY_SOURCE, LAYOUT_COPY_SOURCE);
            let mut painted = vec![0; SIDE * SIDE * 4];
            let mut zeroed = vec![0xff; SIDE * SIDE * 4];
            let readback = |tex: &crate::resource::HostTexture, out: &mut [u8]| {
                let (buffer, placed) = crate::capture::read_back(&host.device, &list.list, &tex.texture).unwrap();
                list.defer_read_back(buffer, out.as_mut_ptr(), [SIDE * 4, SIDE, placed.Footprint.RowPitch as usize]);
            };
            barrier(&first, undefined, target, BARRIER_FLAG_DISCARD);
            let rtv = resources[0].ensure_clear_rtvs().unwrap().handle(0, 0).unwrap();
            unsafe { list.list.ClearRenderTargetView(rtv, &[1.0; 4], None) };
            barrier(&first, target, copy, 0);
            readback(&resources[0], &mut painted);
            // Flush the first alias before the second alias takes the same tiles.
            barrier(&first, copy, undefined, 0);
            barrier(&second, undefined, uav, BARRIER_FLAG_DISCARD);
            barrier(&second, uav, srv, 0);
            barrier(&second, srv, copy, 0);
            readback(&resources[1], &mut zeroed);
            list.close();
            host.execute(&[&list]);
            unsafe { host.device.GetDeviceRemovedReason() }.expect("device removed");
            assert!(painted.iter().all(|&byte| byte == 0xff));
            assert!(zeroed.iter().all(|&byte| byte == 0), "every byte must be zero after UAV discard initialization");
            assert_eq!(host.log_messages(), None);
        };
        for (budget, promoted) in [(14_500, true), (11_229, true), (14_500, false)] {
            const CASE: &str = "LARP_TEST_P23_ALIAS_CASE";
            let name = concat!(module_path!(), "::first_by_need_tiled_uav_discard_reads_zero_on_hardware");
            let case = format!("{budget}-{promoted}");
            if let Ok(child_case) = std::env::var(CASE) {
                if child_case == case {
                    run(budget, promoted);
                    return;
                }
                continue;
            }
            crate::cardmem::isolated_gpu_test_env(
                name, None,
                &[
                    (CASE, Some(&case)), ("LARP_ALIAS_SHARE", None),
                    ("LARP_POOL_CLEARABLE_UAV_RTV", Some(if promoted { "1" } else { "0" })),
                    ("LARP_DISCARD_ZERO", Some("pooled")), ("LARP_DEEP_BARRIERS", Some("1")),
                ],
                || unreachable!("child runs the selected hardware case"),
            );
            eprintln!("first tiled layout: {budget} MiB budget, RTV promotion {promoted}, identical tiles, zero readback");
        }
    }

    /// The clears of a barrier's range: each named subresource once (each
    /// takes its own view slot in [`clear_range`], in this order), for all, one
    /// by index, and a range of mips and slices of an array.
    #[test]
    fn each_subresource_of_a_range_is_cleared_once() {
        let pairs = |(m, s): (std::ops::Range<u32>, std::ops::Range<u32>)| {
            m.flat_map(move |mip| s.clone().map(move |slice| (mip, slice))).collect::<Vec<_>>()
        };
        let all = pairs(clear_ranges(4, 3, [ALL_SUBRESOURCES, 0, 0, 0, 0, 0]));
        assert_eq!(all.len(), 12);
        let mut unique = all.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), 12, "a subresource cleared twice: {all:?}");
        // Subresource 5 of 4 mips: mip 1 of slice 1.
        assert_eq!(pairs(clear_ranges(4, 3, [5, 0, 0, 0, 0, 0])), [(1, 1)]);
        // Mips 1-2 of slices 0-2, and a range cut to the texture's.
        assert_eq!(pairs(clear_ranges(4, 3, [1, 2, 0, 3, 0, 0])), [(1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)]);
        assert_eq!(pairs(clear_ranges(4, 3, [3, 5, 2, 9, 0, 0])), [(3, 2)]);
    }

    /// A range's counts may name all that remain: neither runs past its
    /// type nor names nothing.
    #[test]
    fn a_range_of_all_that_remains_is_cut_to_the_texture() {
        assert_eq!(clear_ranges(4, 3, [1, u32::MAX, 2, u32::MAX, 0, 1]), (1..4, 2..3));
    }

    /// Which entries give a pooled texture zeros, and how: those that
    /// discard it into a layout its shaders read it in, or read and write
    /// it in. The others are told apart for the count.
    #[test]
    fn a_pooled_texture_discarded_for_shaders_is_given_zeros() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL as DEPTH, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET as TARGET,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS as UNORDERED, D3D12_RESOURCE_FLAG_NONE as NONE,
        };
        const R11G11B10: u32 = 26;
        const RGBA8_TYPELESS: u32 = 27;
        let u = LAYOUT_UNDEFINED;
        for to in [
            LAYOUT_UNORDERED_ACCESS,
            LAYOUT_DIRECT_UNORDERED_ACCESS,
            LAYOUT_SHADER_RESOURCE,
            LAYOUT_COPY_SOURCE,
            LAYOUT_DIRECT_GENERIC_READ,
        ] {
            let taken = |flags, made, format, samples| taken([u, to], flags, made, format, samples);
            assert_eq!(taken(1, TARGET | UNORDERED, R11G11B10, 1), Some(Taken::Cleared), "layout {to}");
            assert_eq!(taken(1, UNORDERED, R11G11B10, 1), Some(Taken::Copied), "layout {to}");
            assert_eq!(taken(1, UNORDERED, RGBA8_TYPELESS, 1), Some(Taken::Copied), "layout {to}");
            assert_eq!(taken(1, TARGET | UNORDERED, RGBA8_TYPELESS, 1), Some(Taken::Cleared), "layout {to}");
            assert_eq!(taken(1, TARGET | DEPTH, RGBA8_TYPELESS, 1), Some(Taken::Other), "layout {to}");
            assert_eq!(taken(1, TARGET, 70, 1), Some(Taken::Other), "BC1_TYPELESS layout {to}");
            assert_eq!(taken(0, TARGET | UNORDERED, R11G11B10, 1), Some(Taken::Kept), "layout {to}");
            assert_eq!(taken(1, TARGET, R11G11B10, 4), Some(Taken::Samples), "layout {to}");
            assert_eq!(taken(1, DEPTH, 40, 1), Some(Taken::Other), "layout {to}");
            assert_eq!(taken(1, NONE, R11G11B10, 1), Some(Taken::Other), "layout {to}");
        }
        for to in [LAYOUT_RENDER_TARGET, LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_COPY_DEST, LAYOUT_RESOLVE_DEST] {
            assert_eq!(taken([u, to], 1, TARGET | UNORDERED, R11G11B10, 1), Some(Taken::Written), "layout {to}");
        }
        // Not taken into use: it was before, or is let go.
        assert_eq!(taken([LAYOUT_RENDER_TARGET, LAYOUT_UNORDERED_ACCESS], 1, TARGET, R11G11B10, 1), None);
        assert_eq!(taken([LAYOUT_SHADER_RESOURCE, u], 1, TARGET, R11G11B10, 1), None);
        // The host's own constants for the clear's barriers (D3D12's).
        assert_eq!((SYNC_RENDER_TARGET, ACCESS_RENDER_TARGET), (0x40, 0x8));
    }

    #[test]
    fn sync_none_is_kept_only_with_no_access() {
        let cases = [
            (LAYOUT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE, false),
            (LAYOUT_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS, true),
            (LAYOUT_COPY_DEST, ACCESS_COPY_DEST, false),
            (LAYOUT_RENDER_TARGET, ACCESS_COMMON, false),
        ];
        for (layout, access, depth_unordered) in cases {
            let (_, actual_access, sync) = side(layout, access, SYNC_NONE, depth_unordered);
            assert_ne!(actual_access, ACCESS_NO_ACCESS);
            assert_eq!(sync, SYNC_ALL);
        }

        assert_eq!(
            side(LAYOUT_SHADER_RESOURCE, ACCESS_NO_ACCESS, SYNC_NONE, false),
            (LAYOUT_GENERIC_READ, ACCESS_NO_ACCESS, SYNC_NONE),
        );
        assert_eq!(
            side(LAYOUT_UNDEFINED, ACCESS_NO_ACCESS, SYNC_NONE, false),
            (LAYOUT_UNDEFINED, ACCESS_NO_ACCESS, SYNC_NONE),
        );
    }

    #[test]
    fn sync_all_is_never_combined_with_other_scopes() {
        let (_, _, sync) = side(
            LAYOUT_SHADER_RESOURCE,
            ACCESS_SHADER_RESOURCE,
            SYNC_ALL | SYNC_COPY,
            false,
        );
        assert_eq!(sync, SYNC_ALL);
    }

    #[test]
    fn dedup_global_merges_subsumes_and_guards_no_access() {
        let a = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        let b = Global {
            sync: [SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
        };
        let mut r = Read { kept: vec![a, b, a, a, b], ..Default::default() };
        r.dedup_global();
        assert_eq!(r.kept, vec![a, b]);

        r.kept = vec![a, FULL, b];
        r.dedup_global();
        assert_eq!(r.kept, vec![FULL]);

        // Same-sync barriers merge compatible accesses into one barrier.
        let c = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT],
        };
        r.kept = vec![a, c];
        r.dedup_global();
        assert_eq!(
            r.kept,
            vec![Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE | ACCESS_INDIRECT_ARGUMENT],
            }]
        );

        // Narrower shading barrier is subsumed by SYNC_ALL_SHADING.
        let broader = Global {
            sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        r.kept = vec![a, broader];
        r.dedup_global();
        assert_eq!(r.kept, vec![broader]);

        // ACCESS_NO_ACCESS is covered by any access, covers only itself, and never bitwise-OR merges.
        assert!(Read::access_covers(ACCESS_SHADER_RESOURCE, ACCESS_NO_ACCESS));
        assert!(!Read::access_covers(ACCESS_NO_ACCESS, ACCESS_SHADER_RESOURCE));
        assert!(Read::access_covers(ACCESS_NO_ACCESS, ACCESS_NO_ACCESS));
        let no_acc = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_NO_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        r.kept = vec![no_acc, c];
        r.dedup_global();
        assert_eq!(r.kept, vec![no_acc, c]);
    }

    #[test]
    fn around_uses_narrow_layout_sync_and_access() {
        assert_eq!(layout_sync_access(LAYOUT_UNDEFINED), (SYNC_NONE, ACCESS_NO_ACCESS));
        assert_eq!(layout_sync_access(LAYOUT_RENDER_TARGET), (SYNC_RENDER_TARGET, ACCESS_RENDER_TARGET));
        assert_eq!(
            layout_sync_access(LAYOUT_UNORDERED_ACCESS),
            (SYNC_ALL_SHADING | SYNC_CLEAR_UAV, ACCESS_UNORDERED_ACCESS)
        );
        assert_eq!(
            layout_sync_access(LAYOUT_DEPTH_STENCIL_WRITE),
            (SYNC_DEPTH_STENCIL, ACCESS_DEPTH_STENCIL_WRITE | ACCESS_DEPTH_STENCIL_READ)
        );
        assert_eq!(layout_sync_access(LAYOUT_COMMON), (SYNC_ALL, ACCESS_COMMON));
    }

    #[test]
    fn global_takes_rejects_non_common_layout_transitions_to_common() {
        let g = |access| Global { sync: [SYNC_ALL, SYNC_ALL], access };

        assert!(!g([ACCESS_DEPTH_STENCIL_WRITE, ACCESS_COMMON]).global_takes());
        assert!(!g([ACCESS_DEPTH_STENCIL_READ, ACCESS_COMMON]).global_takes());
        assert!(!g([ACCESS_RENDER_TARGET, ACCESS_COMMON]).global_takes());
        assert!(!g([ACCESS_RESOLVE_DEST, ACCESS_COMMON]).global_takes());
        assert!(!g([ACCESS_COMMON, ACCESS_COPY_SOURCE]).global_takes());

        assert!(g([ACCESS_COMMON, ACCESS_COMMON]).global_takes());
        assert!(g([ACCESS_UNORDERED_ACCESS, ACCESS_COMMON]).global_takes());
        assert!(g([ACCESS_COPY_SOURCE | ACCESS_COPY_DEST, ACCESS_COMMON]).global_takes());
        assert!(g([0x2, ACCESS_COMMON]).global_takes());
    }

    #[test]
    fn host_access_rewrites_depth_stencil_write_to_common_global_barrier() {
        let mut r = Read::default();
        r.take(Global {
            sync: [SYNC_DEPTH_STENCIL, SYNC_ALL],
            access: [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_COMMON],
        });
        r.host_access();
        assert_eq!(r.kept.len(), 1);
        assert_eq!(r.kept[0].sync, [SYNC_DEPTH_STENCIL, SYNC_ALL]);
        assert_eq!(r.kept[0].access, [ACCESS_COMMON, ACCESS_COMMON]);
        assert_eq!(r.any_access, 1);
    }

    #[test]
    fn multi_subresource_nonzero_mip_and_slice_layouts_require_copy_source_bracket() {
        let shape = [4, 3, 1];
        let mip2_slice0 = 2;
        let mip1_slice2 = 1 + 2 * 4;

        let entries = [
            (WHOLE, LAYOUT_SHADER_RESOURCE),
            ([mip2_slice0, 0, 0, 0, 0, 0], LAYOUT_RENDER_TARGET),
            ([1, 2, 1, 2, 0, 1], LAYOUT_UNORDERED_ACCESS),
            ([0, 0, 0, 0, 0, 0], LAYOUT_COPY_SOURCE),
        ];

        let rt_layout = resolve_subresource_layout(shape, LAYOUT_COMMON, entries, mip2_slice0).unwrap();
        assert_eq!(rt_layout, LAYOUT_RENDER_TARGET);
        assert!(!holds(rt_layout, ACCESS_COPY_SOURCE));

        let uav_layout = resolve_subresource_layout(shape, LAYOUT_COMMON, entries, mip1_slice2).unwrap();
        assert_eq!(uav_layout, LAYOUT_UNORDERED_ACCESS);
        assert!(!holds(uav_layout, ACCESS_COPY_SOURCE));

        let copy_layout = resolve_subresource_layout(shape, LAYOUT_COMMON, entries, 0).unwrap();
        assert_eq!(copy_layout, LAYOUT_COPY_SOURCE);
        assert!(holds(copy_layout, ACCESS_COPY_SOURCE));

        assert_eq!(resolve_subresource_layout(shape, LAYOUT_COMMON, entries, 12), None);
    }

    #[test]
    fn access_only_undefined_pair_keeps_the_tracked_layout() {
        let keep = stated_layout([LAYOUT_UNDEFINED, LAYOUT_UNDEFINED]);
        assert_eq!(keep, LAYOUT_KEEP);
        assert_eq!(stated_layout([LAYOUT_SHADER_RESOURCE, LAYOUT_UNDEFINED]), LAYOUT_UNDEFINED);
        assert_eq!(stated_layout([LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET]), LAYOUT_RENDER_TARGET);
        let entries = [(WHOLE, LAYOUT_RENDER_TARGET), (WHOLE, keep)];
        assert_eq!(resolve_subresource_layout([1, 1, 1], LAYOUT_COMMON, entries, 0), Some(LAYOUT_RENDER_TARGET));
        assert_eq!(resolve_subresource_layout([1, 1, 1], LAYOUT_SHADER_RESOURCE, [(WHOLE, keep)], 0), Some(LAYOUT_SHADER_RESOURCE));
        let discard = [(WHOLE, LAYOUT_RENDER_TARGET), (WHOLE, LAYOUT_UNDEFINED)];
        assert_eq!(resolve_subresource_layout([1, 1, 1], LAYOUT_COMMON, discard, 0), Some(LAYOUT_UNDEFINED));
    }

    #[test]
    fn twin_barrier_actions_gates_global_and_discard() {
        assert_eq!(twin_barrier_actions(LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_SHADER_RESOURCE, 0), (false, None));
        assert_eq!(twin_barrier_actions(LAYOUT_SHADER_RESOURCE, LAYOUT_DEPTH_STENCIL_WRITE, 0), (false, None));
        assert_eq!(twin_barrier_actions(LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_DEPTH_STENCIL_READ, 0), (false, None));

        assert_eq!(twin_barrier_actions(LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_UNORDERED_ACCESS, 0), (true, Some(true)));
        assert_eq!(
            twin_barrier_actions(LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_UNORDERED_ACCESS, BARRIER_FLAG_DISCARD),
            (true, None)
        );
        assert_eq!(twin_barrier_actions(LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, 0), (true, None));

        assert_eq!(twin_barrier_actions(LAYOUT_UNORDERED_ACCESS, LAYOUT_DEPTH_STENCIL_WRITE, 0), (true, Some(false)));
        assert_eq!(
            twin_barrier_actions(LAYOUT_UNORDERED_ACCESS, LAYOUT_DEPTH_STENCIL_WRITE, BARRIER_FLAG_DISCARD),
            (true, None)
        );
        assert_eq!(twin_barrier_actions(LAYOUT_UNORDERED_ACCESS, LAYOUT_UNDEFINED, 0), (true, None));

        assert_eq!(twin_barrier_actions(LAYOUT_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS, 0), (true, None));
        assert_eq!(twin_barrier_actions(20, LAYOUT_SHADER_RESOURCE, 0), (true, None));
    }

    #[test]
    fn rar_same_layout_elision_and_common_twin_scoping_preserve_hazards() {
        assert!(is_noop_rar_texture(LAYOUT_GENERIC_READ, LAYOUT_GENERIC_READ, 0, false));
        assert!(is_noop_rar_texture(LAYOUT_SHADER_RESOURCE, LAYOUT_SHADER_RESOURCE, 0, false));
        assert!(is_noop_rar_texture(LAYOUT_DEPTH_STENCIL_READ, LAYOUT_DEPTH_STENCIL_READ, 0, false));
        assert!(is_noop_rar_texture(LAYOUT_COPY_SOURCE, LAYOUT_COPY_SOURCE, 0, false));
        assert!(!is_noop_rar_texture(LAYOUT_COMMON, LAYOUT_COMMON, 0, false));
        assert!(!is_noop_rar_texture(LAYOUT_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS, 0, false));
        assert!(!is_noop_rar_texture(LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_DEPTH_STENCIL_WRITE, 0, false));
        assert!(!is_noop_rar_texture(LAYOUT_GENERIC_READ, LAYOUT_GENERIC_READ, 1, false));
        assert!(!is_noop_rar_texture(LAYOUT_GENERIC_READ, LAYOUT_GENERIC_READ, 0, true));

        let common_dsv = TextureRecord {
            sync: [SYNC_NONE, SYNC_DEPTH_STENCIL],
            access: [ACCESS_NO_ACCESS, ACCESS_DEPTH_STENCIL_WRITE],
            layout: [LAYOUT_COMMON, LAYOUT_DEPTH_STENCIL_WRITE],
            resource: 0x5000,
            sub: WHOLE,
            flags: 0,
            _pad: 0,
        };
        assert!(!twin_needs_global(&common_dsv));

        let common_cs = TextureRecord {
            sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_COMMON, ACCESS_SHADER_RESOURCE],
            layout: [LAYOUT_COMMON, LAYOUT_SHADER_RESOURCE],
            resource: 0x5000,
            sub: WHOLE,
            flags: 0,
            _pad: 0,
        };
        assert!(twin_needs_global(&common_cs));
    }

    #[test]
    fn loom_deep_barriers_narrow_refine_and_rt_ranges() {
        // C51A/C67B: narrow SYNC_ALL_SHADING | SYNC_COPY before compute dispatch only for
        // compute-UAV writes (never drop SYNC_RENDER_TARGET/DEPTH_STENCIL graphics sync).
        let mut globals = vec![Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING | SYNC_COPY],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE],
        }];
        let mut textures = vec![
            Texture {
                sync: [SYNC_RENDER_TARGET, SYNC_ALL_SHADING | SYNC_COPY],
                access: [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE],
                layout: [LAYOUT_RENDER_TARGET, LAYOUT_GENERIC_READ],
                resource: std::ptr::null_mut(),
                sub: WHOLE,
                flags: 0,
            },
            Texture {
                sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING | SYNC_COPY],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE],
                layout: [LAYOUT_UNORDERED_ACCESS, LAYOUT_GENERIC_READ],
                resource: std::ptr::null_mut(),
                sub: WHOLE,
                flags: 0,
            },
        ];
        let (n, deferred, deferred_common) = narrow_sync_after_for_dispatch(&mut globals, &mut textures);
        assert_eq!(n, 2);
        assert_eq!(globals[0].sync[1], SYNC_COMPUTE_SHADING | SYNC_COPY);
        assert_eq!(textures[0].sync[1], SYNC_ALL_SHADING | SYNC_COPY);
        assert_eq!(textures[1].sync[1], SYNC_COMPUTE_SHADING | SYNC_COPY);
        assert_eq!(deferred, ACCESS_SHADER_RESOURCE);
        assert!(!deferred_common);

        // C51B: refine_textures drops pure read-to-read and narrows RT/DSV SyncBefore.
        let mut tex = vec![
            Texture {
                sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING],
                access: [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE],
                layout: [LAYOUT_GENERIC_READ, LAYOUT_GENERIC_READ],
                resource: std::ptr::null_mut(),
                sub: WHOLE,
                flags: 0,
            },
            Texture {
                sync: [SYNC_ALL, SYNC_ALL_SHADING],
                access: [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
                layout: [LAYOUT_RENDER_TARGET, LAYOUT_GENERIC_READ],
                resource: std::ptr::null_mut(),
                sub: WHOLE,
                flags: 0,
            },
            Texture {
                sync: [SYNC_ALL, SYNC_ALL_SHADING],
                access: [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_SHADER_RESOURCE],
                layout: [LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_GENERIC_READ],
                resource: std::ptr::null_mut(),
                sub: WHOLE,
                flags: 0,
            },
        ];
        assert_eq!(refine_textures(&mut tex), 3);
        assert_eq!(tex.len(), 2);
        assert_eq!(tex[0].sync[0], SYNC_RENDER_TARGET);
        assert_eq!(tex[1].sync[0], SYNC_DEPTH_STENCIL);

        // C50A/C67A: RT VA-range overlap and rt_post_global scopes.
        assert!(!ranges_overlap(&[(0x1000, 0x2000)], &[(0x2000, 0x3000)]));
        assert!(ranges_overlap(&[(0x1000, 0x2000), (0x5000, 0x6000)], &[(0x5800, 0x5900)]));
        assert!(!ranges_overlap(&[], &[(0x1000, 0x2000)]));
        let g_direct = rt_post_global(false);
        assert_eq!(g_direct.sync[0], SYNC_BUILD_RTAS | SYNC_COPY_RTAS | SYNC_COMPUTE_SHADING);
        assert_ne!(g_direct.sync[1] & SYNC_ALL_SHADING, 0);
        assert_ne!(g_direct.sync[1] & SYNC_BUILD_RTAS, 0);
        assert_ne!(g_direct.sync[1] & SYNC_COPY_RTAS, 0);
        assert_ne!(g_direct.sync[1] & SYNC_COPY, 0);
        assert_ne!(g_direct.access[0] & ACCESS_RTAS_WRITE, 0);
        assert_ne!(g_direct.access[1] & ACCESS_RTAS_READ, 0);
        let g_compute = rt_post_global(true);
        assert_eq!(g_compute.sync[1] & SYNC_ALL_SHADING, 0);
        assert_ne!(g_compute.sync[1] & SYNC_COMPUTE_SHADING, 0);

        // Sorted/coalesced RT range tracking matches brute-force overlap exactly.
        let mut merged = Vec::new();
        merge_sorted_ranges(&mut merged, &[(0x3000, 0x4000), (0x1000, 0x2000), (0x2000, 0x2800)]);
        assert_eq!(merged, vec![(0x1000, 0x2800), (0x3000, 0x4000)]);
        assert!(!ranges_overlap_sorted(&merged, &[(0x2800, 0x3000), (0x4000, 0x5000)]));
        assert!(ranges_overlap_sorted(&merged, &[(0x27ff, 0x3000)]));
        assert!(ranges_overlap_sorted(&merged, &[(0x0, 0x1001)]));
        assert!(ranges_overlap_sorted(&merged, &[(0x3500, 0x3600)]));
        merge_sorted_ranges(&mut merged, &[(0x2800, 0x3000)]);
        assert_eq!(merged, vec![(0x1000, 0x4000)]);
    }
    fn tex(resource: usize, sub: u32, from: u32, to: u32, flags: u32) -> Texture {
        Texture {
            sync: [from, to],
            access: [from, to],
            layout: [from, to],
            resource: resource as *mut core::ffi::c_void,
            sub: [sub, 0, 0, 0, 0, 0],
            flags,
        }
    }

    /// [`tex`] with a whole subresource range of its own.
    fn ranged(resource: usize, sub: [u32; 6], from: u32, to: u32, flags: u32) -> Texture {
        Texture {
            sync: [from, to],
            access: [from, to],
            layout: [from, to],
            resource: resource as *mut core::ffi::c_void,
            sub,
            flags,
        }
    }

    /// Runs [`zeroed_batch`] on a fresh scratch and hands out copies of its
    /// three outputs, so the assertions read typed values.
    fn batch(textures: &[Texture], zeroed: &[usize]) -> (Vec<Texture>, Vec<Texture>, Vec<usize>) {
        let mut scratch = BatchScratch::new();
        zeroed_batch(textures, zeroed, &mut scratch);
        (scratch.first.clone(), scratch.then.clone(), scratch.cleared.clone())
    }

    /// A resource named again after its discard-into-read entry: cleared
    /// once in RENDER_TARGET, the intermediate entries dropped (they would
    /// transition it out of RENDER_TARGET, from a layout it is not in),
    /// and restored straight to the layout its last entry names.
    /// Unrelated entries pass through untouched; a different subresource
    /// range of the same resource never collapses.
    #[test]
    fn a_resource_named_twice_is_cleared_once_and_restored_to_its_final_layout() {
        let textures = [
            tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            tex(0x1000, 0, LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE, 0),
            tex(0x2000, 0, LAYOUT_UNDEFINED, 4, 0),
            tex(0x1000, 0, LAYOUT_COPY_SOURCE, LAYOUT_GENERIC_READ, 0),
            tex(0x1000, 1, LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE, 0),
        ];
        let (first, then, cleared) = batch(&textures, &[0]);
        assert_eq!(cleared, [0], "one clear, at the picked entry");
        assert_eq!(first.len(), 3, "both later same-range entries dropped, the rest kept");
        assert_eq!(first[0].layout, [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET]);
        assert_eq!(first[0].access[1], ACCESS_RENDER_TARGET);
        assert_eq!(first[0].sync[1], SYNC_RENDER_TARGET);
        assert_eq!(first[1].resource as usize, 0x2000, "the unrelated entry passes through");
        assert_eq!(first[1].layout, textures[2].layout);
        assert_eq!(first[2].sub, textures[4].sub, "another subresource range is not collapsed");
        assert_eq!(first[2].layout, textures[4].layout);
        assert_eq!(then.len(), 1);
        assert_eq!(then[0].layout, [LAYOUT_RENDER_TARGET, LAYOUT_GENERIC_READ], "restored to the final layout");
        assert_eq!(then[0].sync[1], textures[3].sync[1]);
        assert_eq!(then[0].access[1], textures[3].access[1]);
    }

    /// The common case is unchanged: a picked entry named nowhere else is
    /// retargeted, cleared, and restored to its own layout.
    #[test]
    fn a_resource_named_once_keeps_its_whole_batch() {
        let textures = [
            tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            tex(0x2000, 0, LAYOUT_UNDEFINED, LAYOUT_COPY_SOURCE, 0),
        ];
        let (first, then, cleared) = batch(&textures, &[0]);
        assert_eq!(cleared, [0]);
        assert_eq!(first.len(), 2);
        assert_eq!(first[0].layout, [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET]);
        assert_eq!(first[1].layout, textures[1].layout);
        assert_eq!(then.len(), 1);
        assert_eq!(then[0].layout, [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE]);
    }

    /// The overlap predicate: the whole meets every range; two singles meet
    /// only at the same index; a single meets a range without the mip count;
    /// two ranges meet where their mip and slice spans cross.
    #[test]
    fn ranges_overlap_is_whole_and_index_and_span() {
        let whole = WHOLE;
        let s0 = [0, 0, 0, 0, 0, 0];
        let s1 = [1, 0, 0, 0, 0, 0];
        let r12 = [1, 2, 0, 2, 0, 1];
        assert!(subresource_ranges_overlap(whole, s1));
        assert!(subresource_ranges_overlap(s1, whole));
        assert!(!subresource_ranges_overlap(s0, s1), "two different singles are different subresources");
        assert!(subresource_ranges_overlap([0, 0, 0, 1, 0, 1], s0), "singles of one index meet whatever the rest of their arrays carry");
        assert!(!subresource_ranges_overlap(s0, [1, 0, 0, 1, 0, 1]), "singles of distinct indices do not meet");
        assert!(subresource_ranges_overlap(s1, s1));
        assert!(subresource_ranges_overlap(s1, r12), "a single cannot be placed against a range without the mip count");
        assert!(subresource_ranges_overlap(r12, [2, 2, 1, 2, 0, 1]), "mips 1-2 slices 0-1 meet mips 2-3 slices 1-2");
        assert!(!subresource_ranges_overlap(r12, [3, 1, 2, 1, 0, 1]), "mips 1-2 slices 0-1 meet neither mip 3 slice 2");
        assert!(subresource_ranges_overlap(r12, r12));
    }

    /// A whole range picked, named again later by a single subresource: the
    /// ranges overlap without being equal, so the batch stays as the title
    /// stated it — no clear, no rewrite, no restore ([`zeroed_batch`]).
    #[test]
    fn an_overlapping_later_range_leaves_the_batch_as_the_title_stated() {
        let textures = [
            ranged(0x1000, WHOLE, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            tex(0x1000, 0, LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE, 0),
            tex(0x2000, 0, LAYOUT_UNDEFINED, LAYOUT_COPY_SOURCE, 0),
        ];
        let (first, then, cleared) = batch(&textures, &[0]);
        assert!(cleared.is_empty(), "the overlap leaves no clear");
        assert!(then.is_empty(), "the overlap leaves no restore");
        assert_eq!(first.len(), 3);
        for (kept, stated) in first.iter().zip(&textures) {
            assert_eq!(kept.layout, stated.layout, "the batch is as the title stated it");
            assert_eq!(kept.access, stated.access);
            assert_eq!(kept.sync, stated.sync);
            assert_eq!(kept.resource, stated.resource);
            assert_eq!(kept.sub, stated.sub);
        }
    }

    /// Two ranges of one resource that cross — mips 1-2 of slices 0-1 and
    /// mips 2-3 of slices 1-2 meet at mip 2, slice 1 — leave the batch as
    /// the title stated it; ranges that do not cross still collapse into
    /// the picked entry.
    #[test]
    fn crossing_ranges_leave_the_batch_and_disjoint_ones_collapse() {
        let crossing = [2, 2, 1, 2, 0, 1];
        let apart = [3, 1, 2, 1, 0, 1];
        let picked = [1, 2, 0, 2, 0, 1];
        let textures = [
            ranged(0x1000, picked, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            ranged(0x1000, crossing, LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE, 0),
        ];
        let (first, then, cleared) = batch(&textures, &[0]);
        assert!(cleared.is_empty(), "the crossing leaves no clear");
        assert!(then.is_empty(), "the crossing leaves no restore");
        assert_eq!(first.len(), 2);
        assert_eq!(first[0].layout, textures[0].layout);
        assert_eq!(first[1].layout, textures[1].layout);
        let textures = [
            ranged(0x1000, picked, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            ranged(0x1000, apart, LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE, 0),
            ranged(0x1000, picked, LAYOUT_COPY_SOURCE, LAYOUT_GENERIC_READ, 0),
        ];
        let (first, then, cleared) = batch(&textures, &[0]);
        assert_eq!(cleared, vec![0], "the disjoint range does not leave the batch");
        assert_eq!(first.len(), 2, "the equal later entry dropped, the disjoint one kept");
        assert_eq!(first[0].layout, [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET]);
        assert_eq!(first[1].sub, apart, "the disjoint range passes through");
        assert_eq!(then.len(), 1);
        assert_eq!(then[0].layout, [LAYOUT_RENDER_TARGET, LAYOUT_GENERIC_READ]);
    }

    /// A single subresource against a later range of mips and slices: the
    /// index cannot be placed against the range without the texture's mip
    /// count, so it is taken to meet it and the batch stays as stated.
    #[test]
    fn a_single_subresource_against_a_later_range_is_taken_to_meet_it() {
        let textures = [
            tex(0x1000, 5, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            ranged(0x1000, [1, 2, 0, 2, 0, 1], LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE, 0),
        ];
        let (first, then, cleared) = batch(&textures, &[0]);
        assert!(cleared.is_empty());
        assert!(then.is_empty());
        assert_eq!(first.len(), 2);
        assert_eq!(first[0].layout, textures[0].layout);
        assert_eq!(first[1].layout, textures[1].layout);
    }

    /// The single form names one index and ignores the rest of its array
    /// ([`subresource_in_range`]), so two singles of one resource with
    /// different arrays but the same index meet: the pick is not injected,
    /// the batch stands as the title stated it — no clear, no restore, and
    /// the later entry's shader-read-to-copy-source stands against the
    /// layout the resource is actually in ([`zeroed_batch`]).
    #[test]
    fn two_singles_of_one_index_leave_the_batch_as_the_title_stated() {
        let textures = [
            tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            ranged(0x1000, [0, 0, 0, 1, 0, 1], LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE, 0),
        ];
        let (first, then, cleared) = batch(&textures, &[0]);
        assert!(cleared.is_empty(), "the same-index single leaves no clear");
        assert!(then.is_empty(), "the same-index single leaves no restore");
        assert_eq!(first.len(), 2);
        for (kept, stated) in first.iter().zip(&textures) {
            assert_eq!(kept.layout, stated.layout, "the batch is as the title stated it");
            assert_eq!(kept.access, stated.access);
            assert_eq!(kept.sync, stated.sync);
            assert_eq!(kept.resource, stated.resource);
            assert_eq!(kept.sub, stated.sub);
        }
    }

    /// The boundary: singles of distinct indices are different
    /// subresources, so the pick still collapses — index 0 cleared in
    /// RENDER_TARGET and restored to its own layout, index 1's entry
    /// passing through as stated ([`zeroed_batch`]).
    #[test]
    fn singles_of_distinct_indices_still_collapse() {
        let textures = [
            tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            ranged(0x1000, [1, 0, 0, 1, 0, 1], LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE, 0),
        ];
        let (first, then, cleared) = batch(&textures, &[0]);
        assert_eq!(cleared, [0], "distinct indices do not meet: the pick stands");
        assert_eq!(first.len(), 2);
        assert_eq!(first[0].layout, [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET]);
        assert_eq!(first[1].layout, textures[1].layout);
        assert_eq!(then.len(), 1);
        assert_eq!(then[0].layout, [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE]);
    }

    /// Both overlapping entries picked: a whole range and a single
    /// subresource of one resource, both discarded into a read layout.
    /// The first sees the later overlap and the second sees the earlier
    /// one, so neither is injected — no clear, no restore, and every
    /// barrier stands as the title stated it ([`zeroed_batch`]).
    #[test]
    fn both_overlapping_entries_in_the_set_leave_the_batch_as_the_title_stated() {
        let textures = [
            ranged(0x1000, WHOLE, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
        ];
        let (first, then, cleared) = batch(&textures, &[0, 1]);
        assert!(cleared.is_empty(), "the overlap leaves no clear");
        assert!(then.is_empty(), "the overlap leaves no restore");
        assert_eq!(first.len(), 2);
        for (kept, stated) in first.iter().zip(&textures) {
            assert_eq!(kept.layout, stated.layout, "the batch is as the title stated it");
            assert_eq!(kept.access, stated.access);
            assert_eq!(kept.sync, stated.sync);
            assert_eq!(kept.resource, stated.resource);
            assert_eq!(kept.sub, stated.sub);
        }
    }

    /// A picked entry whose overlapping range comes first and is no
    /// candidate itself: the symmetric check still sees it, so the batch
    /// stays as the title stated it.
    #[test]
    fn an_overlapping_earlier_range_leaves_the_batch_as_the_title_stated() {
        let textures = [
            ranged(0x1000, WHOLE, LAYOUT_UNDEFINED, LAYOUT_COPY_SOURCE, 0),
            tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
        ];
        let (first, then, cleared) = batch(&textures, &[1]);
        assert!(cleared.is_empty(), "the earlier overlap leaves no clear");
        assert!(then.is_empty(), "the earlier overlap leaves no restore");
        assert_eq!(first.len(), 2);
        for (kept, stated) in first.iter().zip(&textures) {
            assert_eq!(kept.layout, stated.layout, "the batch is as the title stated it");
            assert_eq!(kept.access, stated.access);
            assert_eq!(kept.sync, stated.sync);
            assert_eq!(kept.resource, stated.resource);
            assert_eq!(kept.sub, stated.sub);
        }
    }

    /// When the clears' view slots cannot be reserved, the injection drops:
    /// the title's own batch stands with nothing cleared and nothing
    /// restored, never a transition through RENDER_TARGET as though the
    /// clear had happened ([`zero_plan`]). Nothing to reserve: the
    /// injection stands without a reservation.
    #[test]
    fn a_failed_view_reserve_leaves_the_batch_as_the_title_stated() {
        let textures = [
            tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            tex(0x2000, 0, LAYOUT_UNDEFINED, LAYOUT_COPY_SOURCE, 0),
        ];
        let mut scratch = BatchScratch::new();
        assert!(
            zero_plan(&textures, &[0], 16, |_| Err(()), &mut scratch).is_none(),
            "the reserve failure drops the injection"
        );
        assert!(zero_plan(&textures, &[0], 16, |_| Ok(()), &mut scratch).is_some());
        assert_eq!(scratch.cleared, vec![0]);
        assert_eq!(scratch.then.len(), 1);
        assert_eq!(scratch.first[0].layout, [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET]);
        let calls = std::cell::Cell::new(0);
        zero_plan(&textures, &[0], 0, |_| {
            calls.set(calls.get() + 1);
            Ok(())
        }, &mut scratch)
        .unwrap();
        assert_eq!(calls.get(), 0, "nothing to reserve: no reservation is made");
    }

    /// A failed plan after a planned one carries no stale state: the failure
    /// empties the scratch's clears and restores, so the caller's "nothing
    /// cleared, nothing restored" does not pick up the last call's
    /// ([`zero_plan`]). Without that emptying the next call would clear the
    /// last call's picks a second time and record its restores.
    #[test]
    fn a_failed_plan_after_a_planned_one_carries_no_stale_state() {
        let planned = [tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1)];
        let failed = [tex(0x2000, 0, LAYOUT_UNDEFINED, LAYOUT_COPY_SOURCE, 0)];
        let mut scratch = BatchScratch::new();
        assert!(zero_plan(&planned, &[0], 0, |_| Ok(()), &mut scratch).is_some());
        assert_eq!(scratch.cleared, vec![0], "the planned call clears its pick");
        assert!(zero_plan(&failed, &[0], 16, |_| Err(()), &mut scratch).is_none());
        assert!(scratch.cleared.is_empty(), "the failure leaves no clear behind");
        assert!(scratch.then.is_empty(), "the failure leaves no restore behind");
        assert!(scratch.first.is_empty(), "the failure leaves no rewritten entries behind");
    }

    /// A call that takes a texture into use and lets it go again may take
    /// another of the same memory into use behind it: the first is given no
    /// zeros, which would land in the second.
    #[test]
    fn a_texture_the_call_lets_go_again_is_given_no_zeros() {
        let textures = [
            tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            tex(0x1000, 0, LAYOUT_SHADER_RESOURCE, LAYOUT_UNDEFINED, 0),
            tex(0x2000, 0, LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, 1),
        ];
        let (first, then, cleared) = batch(&textures, &[0, 2]);
        assert_eq!(cleared, [2]);
        assert_eq!(first.iter().map(|t| t.layout).collect::<Vec<_>>(), [
            [LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE],
            [LAYOUT_SHADER_RESOURCE, LAYOUT_UNDEFINED],
            [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET],
        ]);
        assert_eq!(then.iter().map(|t| t.resource as usize).collect::<Vec<_>>(), [0x2000]);
        let mut scratch = BatchScratch::new();
        copied_batch(&textures, &[0, 2], &mut scratch);
        let (there, back) = (&scratch.to_copy, &scratch.from_copy);
        assert_eq!(there.iter().map(|t| t.resource as usize).collect::<Vec<_>>(), [0x2000]);
        assert_eq!(back.len(), 1);
    }

    /// The copies' barriers leave from and return to where the title's
    /// chain of the texture ends, once for a texture named twice, and wait
    /// for all work ahead; a range that overlaps another gets none.
    #[test]
    fn zeros_are_copied_in_behind_the_titles_batch() {
        let textures = [
            tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, 1),
            tex(0x1000, 0, LAYOUT_UNORDERED_ACCESS, LAYOUT_GENERIC_READ, 0),
            tex(0x2000, 0, LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, 1),
            ranged(0x2000, WHOLE, LAYOUT_UNORDERED_ACCESS, LAYOUT_GENERIC_READ, 0),
            tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_GENERIC_READ, 1),
        ];
        let mut scratch = BatchScratch::new();
        copied_batch(&textures, &[0, 2, 4], &mut scratch);
        let (there, back) = (&scratch.to_copy, &scratch.from_copy);
        assert_eq!((there.len(), back.len()), (1, 1));
        let (there, back) = (there[0], back[0]);
        assert_eq!((there.resource as usize, back.resource as usize), (0x1000, 0x1000));
        assert_eq!((there.layout, back.layout), ([LAYOUT_GENERIC_READ, LAYOUT_COPY_DEST], [LAYOUT_COPY_DEST, LAYOUT_GENERIC_READ]));
        assert_eq!((there.sync, back.sync), ([SYNC_ALL, SYNC_COPY], [SYNC_COPY, textures[4].sync[1]]));
        assert_eq!((there.access[1], back.access), (ACCESS_COPY_DEST, [ACCESS_COPY_DEST, textures[4].access[1]]));
        assert_eq!((there.flags, back.flags), (0, 0), "the zeros are not discarded");
    }

    #[test]
    fn copy_batches_reuse_capacity_and_forget_previous_ranges() {
        let textures = [
            tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_GENERIC_READ, 1),
            tex(0x2000, 0, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
        ];
        let mut scratch = BatchScratch::new();
        copied_batch(&textures, &[0, 1], &mut scratch);
        let capacity = (scratch.to_copy.capacity(), scratch.from_copy.capacity());
        assert_eq!((scratch.to_copy.len(), scratch.from_copy.len()), (2, 2));
        copied_batch(&textures, &[], &mut scratch);
        assert!(scratch.to_copy.is_empty() && scratch.from_copy.is_empty());
        scratch.then.push(textures[0]);
        copied_batch(&textures, &[1, 1], &mut scratch);
        scratch.then.append(&mut scratch.from_copy);
        assert_eq!(scratch.to_copy.len(), 1);
        assert_eq!(scratch.then.iter().map(|t| t.resource as usize).collect::<Vec<_>>(), [0x1000, 0x2000]);
        assert_eq!((scratch.to_copy.capacity(), scratch.from_copy.capacity()), capacity);
    }

    /// `DZ-1`: an admitted discard-zero pick with `SyncBefore == SYNC_NONE`
    /// keeps its legal `(SYNC_NONE, ACCESS_NO_ACCESS, LAYOUT_UNDEFINED)` pair
    /// on the texture entry and emits a companion `Global::FULL` barrier in
    /// the same `Barrier` call; picks with explicit `SyncBefore != SYNC_NONE`
    /// add no redundant `FULL` drain.
    #[test]
    fn zeros_wait_for_what_used_the_memory_before() {
        let mut entry = tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, 1);
        entry.sync = [SYNC_NONE, SYNC_COMPUTE_SHADING];
        entry.access = [ACCESS_NO_ACCESS, ACCESS_UNORDERED_ACCESS];
        let textures = [entry];
        let mut kept = vec![Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        }];
        assert!(ensure_memory_drain(&mut kept, &textures, &[0], &[]));
        assert_eq!(kept, vec![FULL]);
        assert_eq!(
            (textures[0].sync[0], textures[0].access[0], textures[0].layout[0]),
            (SYNC_NONE, ACCESS_NO_ACCESS, LAYOUT_UNDEFINED)
        );

        // Explicit title SyncBefore != SYNC_NONE keeps existing globals untouched.
        let mut explicit = entry;
        explicit.sync[0] = SYNC_COMPUTE_SHADING;
        explicit.access[0] = ACCESS_COMMON;
        let textures_explicit = [explicit];
        let narrow = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        let mut kept_narrow = vec![narrow];
        assert!(!ensure_memory_drain(&mut kept_narrow, &textures_explicit, &[0], &[]));
        assert_eq!(kept_narrow, vec![narrow]);

        // Non-zero plane indices do not alias plane 0 in `clear_ranges`.
        assert_eq!(clear_ranges(4, 3, [12, 0, 0, 0, 0, 0]), (0..0, 0..0));
        assert_eq!(clear_ranges(4, 3, [0, 2, 0, 1, 1, 1]), (0..0, 0..0));
        assert!(pure_read_layout(LAYOUT_GENERIC_READ));
        assert!(pure_read_layout(LAYOUT_SHADER_RESOURCE));
        assert!(!pure_read_layout(LAYOUT_COMMON));
        assert!(!pure_read_layout(LAYOUT_UNORDERED_ACCESS));
    }

    /// The boxes of a subresource cover each row of each slice once, none
    /// taking more than the buffer of zeros holds.
    #[test]
    fn boxes_of_zeros_cover_a_subresource_once() {
        // 3840x2160 and 160x90x128 of 8 bytes a texel, one row past a
        // buffer, slices larger than it, and a single texel.
        for (height, depth, pitch) in [(2160, 1, 30720), (90, 128, 1280), (1025, 1, 8192), (1100, 3, 8192), (1, 1, 256)] {
            let mut seen = vec![0u8; (height * depth) as usize];
            for [y, z, rows, slices] in zero_boxes(height, depth, pitch) {
                assert!(u64::from(rows) * u64::from(slices) * u64::from(pitch) <= ZERO_TEXELS);
                for z in z..z + slices {
                    for y in y..y + rows {
                        seen[(z * height + y) as usize] += 1;
                    }
                }
            }
            assert!(seen.iter().all(|&n| n == 1), "{height} rows, {depth} slices of {pitch} bytes a row");
        }
        assert_eq!(zero_boxes(2160, 1, 30720).count(), 8);
        assert_eq!(zero_boxes(90, 128, 1280).count(), 2);
    }

    /// Every texture dimension the allocator places a render target in has
    /// a view kind, so no pooled target's clear is silently skipped; a
    /// buffer is no render target.
    #[test]
    fn every_texture_dimension_has_a_render_target_view_kind() {
        use windows::Win32::Graphics::Direct3D12::*;
        assert_eq!(rtv_kind(D3D12_RESOURCE_DIMENSION_TEXTURE1D, false), Some(RtvKind::Texture1D));
        assert_eq!(rtv_kind(D3D12_RESOURCE_DIMENSION_TEXTURE1D, true), Some(RtvKind::Texture1DArray));
        assert_eq!(rtv_kind(D3D12_RESOURCE_DIMENSION_TEXTURE2D, false), Some(RtvKind::Texture2D));
        assert_eq!(rtv_kind(D3D12_RESOURCE_DIMENSION_TEXTURE2D, true), Some(RtvKind::Texture2DArray));
        assert_eq!(rtv_kind(D3D12_RESOURCE_DIMENSION_TEXTURE3D, true), Some(RtvKind::Texture3D));
        assert_eq!(rtv_kind(D3D12_RESOURCE_DIMENSION_BUFFER, false), None);
    }

    /// Default `LARP_DISCARD_ZERO` is narrowed `Auto`: covers pooled targets plus
    /// committed alias-pool RTVs with explicit `D3D12_CLEAR_VALUE` (#8), while
    /// never zero-copying non-pooled UAV-only textures (which lack console CMASK).
    #[test]
    fn discard_zero_scope_defaults_to_narrowed_auto_and_skips_non_pooled_uavs() {
        assert_eq!(parse_discard_zero_mode(None), DiscardZeroMode::Auto);
        assert_eq!(parse_discard_zero_mode(Some("auto")), DiscardZeroMode::Auto);
        assert_eq!(parse_discard_zero_mode(Some(" POOLED ")), DiscardZeroMode::Pooled);
        assert_eq!(parse_discard_zero_mode(Some("ALL")), DiscardZeroMode::All);
        assert_eq!(parse_discard_zero_mode(Some("0")), DiscardZeroMode::Off);
        assert_eq!(parse_discard_zero_mode(Some("off")), DiscardZeroMode::Off);

        // Default narrowed Auto: pooled targets zero; committed alias-pool RTVs with
        // explicit clear_color zero; clearless / non-pooled UAV-only textures do NOT.
        assert!(should_zero_on_discard(DiscardZeroMode::Auto, true, true, false, false));
        assert!(!should_zero_on_discard(DiscardZeroMode::Auto, false, true, false, false));
        assert!(should_zero_on_discard(DiscardZeroMode::Auto, false, true, true, false));
        assert!(!should_zero_on_discard(DiscardZeroMode::Auto, false, false, true, false));
        assert!(!should_zero_on_discard(DiscardZeroMode::Auto, false, false, false, false));
        // Layer-owned textures (depth twins, loaded mip handles) never zero via title barriers.
        assert!(!should_zero_on_discard(DiscardZeroMode::Auto, true, true, true, true));
        assert!(!should_zero_on_discard(DiscardZeroMode::All, false, false, true, true));

        // Explicit Pooled mode zeros only actually shared pooled targets.
        assert!(should_zero_on_discard(DiscardZeroMode::Pooled, true, true, true, false));
        assert!(should_zero_on_discard(DiscardZeroMode::Pooled, true, true, false, false));
        assert!(!should_zero_on_discard(DiscardZeroMode::Pooled, false, true, true, false));
        assert!(!should_zero_on_discard(DiscardZeroMode::Pooled, false, true, false, false));

        // All mode includes non-pool title textures; Off disables completely.
        assert!(should_zero_on_discard(DiscardZeroMode::All, false, false, true, false));
        assert!(!should_zero_on_discard(DiscardZeroMode::Off, true, true, true, false));
    }

    /// End-to-end check on alias-pool textures: `UNDEFINED -> UAV + DISCARD`
    /// classifies as `Cleared` (typed RT) or `Copied` (non-RT UAV), while
    /// `UNDEFINED -> RENDER_TARGET + DISCARD` stays `Written` and non-discard
    /// stays `Kept`.
    #[test]
    fn committed_alias_pool_water_and_blood_targets_zero_without_touching_rt_writes() {
        use windows::Win32::Graphics::Direct3D12::*;
        let rt_uav = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        let uav_only = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        let r8g8b8a8 = 28u32;

        // Committed alias-pool target under default narrowed Auto: RTV+clear_color
        // zeros (#8); non-pooled UAV-only / clearless RTV do not; pooled UAV-only zeros.
        assert!(should_zero_on_discard(DiscardZeroMode::Auto, false, true, true, false));
        assert!(!should_zero_on_discard(DiscardZeroMode::Auto, false, true, false, false));
        assert!(should_zero_on_discard(DiscardZeroMode::Auto, true, true, false, false));
        assert!(should_zero_on_discard(DiscardZeroMode::Pooled, true, true, false, false));

        // Frame N+1 water wake / blood decal UAV discard -> zeroed!
        assert_eq!(taken([LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS], 1, rt_uav, r8g8b8a8, 1), Some(Taken::Cleared));
        assert_eq!(taken([LAYOUT_UNDEFINED, LAYOUT_DIRECT_UNORDERED_ACCESS], 1, uav_only, r8g8b8a8, 1), Some(Taken::Copied));
        assert_eq!(taken([LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE], 1, rt_uav, r8g8b8a8, 1), Some(Taken::Cleared));

        // Normal RT draw discard or non-discard transition -> NOT zeroed (fast path preserved).
        assert_eq!(taken([LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET], 1, rt_uav, r8g8b8a8, 1), Some(Taken::Written));
        assert_eq!(taken([LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS], 0, rt_uav, r8g8b8a8, 1), Some(Taken::Kept));
        assert_eq!(taken([LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE], 1, rt_uav, r8g8b8a8, 1), None);
    }

    #[test]
    fn clear_format_maps_all_rtv_typeless_formats_and_rejects_non_rtv() {
        for (typeless, concrete) in [
            (1u32, 2u32),
            (9, 10),
            (15, 16),
            (23, 24),
            (27, 28),
            (33, 34),
            (39, 41),
            (48, 49),
            (53, 54),
            (60, 61),
            (90, 87),
            (92, 88),
        ] {
            assert_eq!(clear_format(typeless), Some(concrete), "typeless {typeless}");
            assert_eq!(clear_format(concrete), Some(concrete), "concrete {concrete}");
        }
        // 96-bit RGB, depth-stencil typeless, and BC block-compressed typeless cannot take a colour RTV.
        for non_rtv in [5u32, 19, 44, 70, 73, 76, 79, 82, 94, 97] {
            assert_eq!(clear_format(non_rtv), None, "non-rtv typeless {non_rtv}");
        }
    }

    #[test]
    fn zero_texels_retry_recovers_on_next_frame_after_pressure() {
        use std::sync::OnceLock;
        use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

        let cell: OnceLock<u32> = OnceLock::new();
        let failed = AtomicU64::new(0);
        let calls = AtomicUsize::new(0);

        // Frame 0 fails once and stays throttled for the remainder of frame 0.
        assert_eq!(kept_once_retry(&cell, &failed, 0, || { calls.fetch_add(1, Relaxed); None }), None);
        assert_eq!(kept_once_retry(&cell, &failed, 0, || { calls.fetch_add(1, Relaxed); Some(1) }), None);
        assert_eq!(calls.load(Relaxed), 1);

        // Frame 1 retries and caches the allocation permanently once it succeeds.
        assert_eq!(kept_once_retry(&cell, &failed, 1, || { calls.fetch_add(1, Relaxed); Some(42) }), Some(&42));
        assert_eq!(kept_once_retry(&cell, &failed, 2, || { calls.fetch_add(1, Relaxed); Some(99) }), Some(&42));
        assert_eq!(calls.load(Relaxed), 2);
    }

    #[test]
    fn deep_barriers_common_deferral_replays_common_and_never_loses_zero_sentinel() {
        // 1. Solo `AccessAfter == ACCESS_COMMON` (0) sets `deferred_gfx_common` and replays `[UAV, COMMON]`.
        let mut globals = vec![Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_COMMON],
        }];
        let mut textures = Vec::new();
        let (n, bits, common) = narrow_sync_after_for_dispatch(&mut globals, &mut textures);
        assert_eq!((n, bits, common), (1, 0, true));
        assert_eq!(globals[0].sync[1], SYNC_COMPUTE_SHADING);

        let mut p = PendingBarriers::default();
        p.deferred_gfx_common |= common;
        p.deferred_gfx_access |= bits;
        assert!(p.has_deferred_gfx_sync());
        // A narrower buffered SRV barrier must NOT falsely subsume `ACCESS_COMMON` via `bits & 0 == 0`!
        p.globals.push(Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        });
        p.replay_deferred_gfx();
        assert!(!p.has_deferred_gfx_sync());
        assert_eq!(p.globals.len(), 2);
        assert_eq!(
            p.globals[1],
            Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_COMMON],
            }
        );
        assert!(p.globals[1].global_takes());

        // 2. Mixed `ACCESS_COMMON + ACCESS_SHADER_RESOURCE` keeps `ACCESS_COMMON` (never shrinks to `SRV`).
        let mut mixed_g = vec![
            Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_COMMON],
            },
            Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            },
        ];
        let (n2, bits2, common2) = narrow_sync_after_for_dispatch(&mut mixed_g, &mut []);
        assert_eq!((n2, bits2, common2), (2, ACCESS_SHADER_RESOURCE, true));
        p.clear();
        p.deferred_gfx_common |= common2;
        p.deferred_gfx_access |= bits2;
        p.replay_deferred_gfx();
        assert_eq!(
            p.globals,
            vec![Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_COMMON],
            }]
        );

        // 3. Pure `ACCESS_COPY_SOURCE` with `SHADING | COPY` has zero shader-access residual and is left intact.
        let mut copy_only = vec![Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING | SYNC_COPY],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_COPY_SOURCE],
        }];
        let (n3, bits3, common3) = narrow_sync_after_for_dispatch(&mut copy_only, &mut []);
        assert_eq!((n3, bits3, common3), (0, 0, false));
        assert_eq!(copy_only[0].sync[1], SYNC_ALL_SHADING | SYNC_COPY);
    }

    #[test]
    fn can_collapse_copy_wait_blocks_buffer_after_to_texture_before_under_deep_barriers() {
        assert!(!can_collapse_copy_wait(Some(Wait::BufferCopyAfter), Wait::CopyBefore, true));
        assert!(can_collapse_copy_wait(Some(Wait::CopyAfter), Wait::CopyBefore, true));
        assert!(can_collapse_copy_wait(Some(Wait::CopyAfter), Wait::BufferCopyBefore, true));
        assert!(can_collapse_copy_wait(Some(Wait::BufferCopyAfter), Wait::BufferCopyBefore, true));

        assert!(can_collapse_copy_wait(Some(Wait::CopyAfter), Wait::CopyBefore, false));
        assert!(can_collapse_copy_wait(Some(Wait::CopyAfter), Wait::BufferCopyBefore, false));
        assert!(can_collapse_copy_wait(Some(Wait::BufferCopyAfter), Wait::BufferCopyBefore, false));
        assert!(can_collapse_copy_wait(Some(Wait::BufferCopyAfter), Wait::CopyBefore, false));

        assert!(!can_collapse_copy_wait(None, Wait::CopyBefore, true));
        assert!(!can_collapse_copy_wait(None, Wait::BufferCopyBefore, false));
        assert!(!can_collapse_copy_wait(Some(Wait::CopyAfter), Wait::CopyAfter, false));
    }

    #[test]
    fn title_group_pre_push_flushes_deferred_copy_after_before_non_conflicting_texture() {
        let incoming = [tex(0x5000, 0, LAYOUT_COPY_SOURCE, LAYOUT_SHADER_RESOURCE, 0)];
        let mut p = PendingBarriers::default();
        p.deferred_copy_after = Some(Wait::CopyAfter);
        assert!(!p.conflicts_texture(&incoming));
        assert_eq!(p.title_group_pre_push(&incoming), TitleGroupPrePush::FullFlush);

        p.deferred_copy_after = Some(Wait::BufferCopyAfter);
        assert_eq!(p.title_group_pre_push(&incoming), TitleGroupPrePush::FullFlush);
        assert_eq!(p.title_group_pre_push(&[]), TitleGroupPrePush::None);

        p.deferred_copy_after = None;
        assert_eq!(p.title_group_pre_push(&incoming), TitleGroupPrePush::None);
        p.push(&[], &incoming);
        assert_eq!(p.title_group_pre_push(&incoming), TitleGroupPrePush::RecordPendingOnly);
        p.deferred_rt = true;
        assert_eq!(p.title_group_pre_push(&incoming), TitleGroupPrePush::FullFlush);
    }

    #[test]
    fn pending_barriers_prepare_flush_drains_buffered_title_texture_transition_and_deferred_sync() {
        let mut p = PendingBarriers::default();
        let mut title_tex = tex(0x4000, 0, LAYOUT_UNORDERED_ACCESS, LAYOUT_RENDER_TARGET, 0);
        title_tex.sync = [SYNC_COMPUTE_SHADING, SYNC_RENDER_TARGET];
        title_tex.access = [ACCESS_UNORDERED_ACCESS, ACCESS_RENDER_TARGET];
        p.push(&[], &[title_tex]);
        p.deferred_copy_after = Some(Wait::BufferCopyAfter);
        p.deferred_gfx_access = ACCESS_SHADER_RESOURCE;

        assert!(p.prepare_flush(|| false));
        assert_eq!(p.textures.len(), 1);
        assert_eq!(p.textures[0].layout, [LAYOUT_UNORDERED_ACCESS, LAYOUT_RENDER_TARGET]);
        assert!(p.deferred_copy_after.is_none());
        assert!(!p.has_deferred_gfx_sync());
        assert!(!p.globals.is_empty());

        p.clear_pending();
        assert!(!p.prepare_flush(|| false));
    }

    #[test]
    fn ranges_overlap_sorted_matches_brute_force_reference() {
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..200 {
            let mut raw = Vec::new();
            let mut sorted = Vec::new();
            for _ in 0..16 {
                let mut batch = Vec::new();
                for _ in 0..((next() % 4) + 1) {
                    let s = next() % 1024;
                    let len = (next() % 64) + 1;
                    batch.push((s, s + len));
                }
                let ref_hit = ranges_overlap(&raw, &batch);
                let opt_hit = ranges_overlap_sorted(&sorted, &batch);
                assert_eq!(opt_hit, ref_hit, "raw={raw:?} sorted={sorted:?} batch={batch:?}");
                if !ref_hit {
                    raw.extend_from_slice(&batch);
                    merge_sorted_ranges(&mut sorted, &batch);
                }
            }
        }
    }

    #[test]
    fn twin_out_preflush_predicate_detects_only_out_twins() {
        let empty: &[(bool, usize, u8, [u32; 6])] = &[];
        assert!(!has_out_twins(empty));
        assert!(!has_out_twins(&[(true, 0, 1u8, WHOLE)]));
        assert!(has_out_twins(&[(false, 0, 1u8, WHOLE)]));
        assert!(has_out_twins(&[(true, 0, 1u8, WHOLE), (false, 1, 2u8, WHOLE)]));
    }

    #[test]
    fn pair_legal_and_sanitize_repair_illegal_sync_access_without_dropping_sync() {
        // Legal pairs pass unchanged.
        for &(sync, access) in &[
            (SYNC_NONE, ACCESS_NO_ACCESS),
            (SYNC_SPLIT, ACCESS_NO_ACCESS),
            (SYNC_ALL, ACCESS_COMMON),
            (SYNC_ALL, ACCESS_RENDER_TARGET),
            (SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS),
            (SYNC_COPY, ACCESS_COPY_SOURCE | ACCESS_COPY_DEST),
            (SYNC_DEPTH_STENCIL, ACCESS_DEPTH_STENCIL_WRITE | ACCESS_DEPTH_STENCIL_READ),
            (SYNC_PIXEL_SHADING, ACCESS_SHADER_RESOURCE | ACCESS_SHADING_RATE_SOURCE),
            (SYNC_BUILD_RTAS, ACCESS_RTAS_WRITE | ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE),
        ] {
            assert!(pair_legal(sync, access), "expected legal ({sync:#x}, {access:#x})");
            assert_eq!(sanitize_pair(sync, access), (sync, access));
        }

        // Illegal NONE / SPLIT / ALL combinations are rejected and repaired conservatively.
        assert!(!pair_legal(SYNC_NONE, ACCESS_COMMON));
        assert_eq!(sanitize_pair(SYNC_NONE, ACCESS_COMMON), (SYNC_ALL, ACCESS_COMMON));
        assert!(!pair_legal(SYNC_NONE, ACCESS_SHADER_RESOURCE));
        assert_eq!(sanitize_pair(SYNC_NONE, ACCESS_SHADER_RESOURCE), (SYNC_ALL, ACCESS_SHADER_RESOURCE));

        assert!(!pair_legal(SYNC_ALL | SYNC_COPY, ACCESS_COPY_SOURCE));
        assert_eq!(sanitize_pair(SYNC_ALL | SYNC_COPY, ACCESS_COPY_SOURCE), (SYNC_ALL, ACCESS_COPY_SOURCE));

        assert!(pair_legal(SYNC_SPLIT, ACCESS_COMMON));
        assert!(pair_legal(SYNC_SPLIT, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE));
        assert!(pair_legal(SYNC_SPLIT, ACCESS_NO_ACCESS));
        assert!(!pair_legal(SYNC_SPLIT, ACCESS_NO_ACCESS | ACCESS_UNORDERED_ACCESS));
        assert_eq!(
            sanitize_pair(SYNC_SPLIT, ACCESS_NO_ACCESS | ACCESS_UNORDERED_ACCESS),
            (SYNC_SPLIT, ACCESS_UNORDERED_ACCESS)
        );

        assert!(!pair_legal(SYNC_SPLIT | SYNC_COPY, ACCESS_COPY_SOURCE));
        assert_eq!(
            sanitize_pair(SYNC_SPLIT | SYNC_COPY, ACCESS_COPY_SOURCE),
            (SYNC_SPLIT, ACCESS_COPY_SOURCE)
        );

        // Spec allows RTAS write with compute/raytracing/all-shading sync.
        assert!(pair_legal(SYNC_COMPUTE_SHADING, ACCESS_RTAS_WRITE));
        assert!(pair_legal(SYNC_RAYTRACING, ACCESS_RTAS_WRITE));
        assert!(pair_legal(SYNC_ALL_SHADING, ACCESS_RTAS_WRITE));

        assert!(!pair_legal(SYNC_COMPUTE_SHADING, ACCESS_NO_ACCESS | ACCESS_UNORDERED_ACCESS));
        assert_eq!(
            sanitize_pair(SYNC_COMPUTE_SHADING, ACCESS_NO_ACCESS | ACCESS_UNORDERED_ACCESS),
            (SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS)
        );

        // Stage/access mismatches widen sync minimally while preserving all access bits.
        assert!(!pair_legal(SYNC_PIXEL_SHADING, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE));
        let (s, a) = sanitize_pair(SYNC_PIXEL_SHADING, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE);
        assert!(pair_legal(s, a));
        assert_eq!(s, SYNC_PIXEL_SHADING | SYNC_COPY);
        assert_eq!(a, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE);

        assert!(!pair_legal(SYNC_COPY, ACCESS_RENDER_TARGET));
        let (s, a) = sanitize_pair(SYNC_COPY, ACCESS_RENDER_TARGET);
        assert!(pair_legal(s, a));
        assert_eq!(s, SYNC_COPY | SYNC_RENDER_TARGET);
        assert_eq!(a, ACCESS_RENDER_TARGET);

        // Unknown access bit falls back to SYNC_ALL legally.
        let (s, a) = sanitize_pair(SYNC_COPY, 0x0040_0000);
        assert!(pair_legal(s, a));
        assert_eq!((s, a), (SYNC_ALL, 0x0040_0000));

        // side() always emits legal Enhanced Barrier pairs (SPLIT keeps matching access).
        let (lay, acc, syn) = side(LAYOUT_DISPLAYED, ACCESS_COMMON, SYNC_SPLIT, false);
        assert_eq!((lay, acc, syn), (LAYOUT_COMMON, ACCESS_COMMON, SYNC_SPLIT));
        assert!(pair_legal(syn, acc));

        let (lay, acc, syn) = side(LAYOUT_DISPLAYED, ACCESS_NO_ACCESS, SYNC_SPLIT, false);
        assert_eq!((lay, acc, syn), (LAYOUT_COMMON, ACCESS_NO_ACCESS, SYNC_SPLIT));
        assert!(pair_legal(syn, acc));

        let (lay, acc, syn) = side(LAYOUT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE, SYNC_PIXEL_SHADING, false);
        assert_eq!((lay, acc, syn), (LAYOUT_GENERIC_READ, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE, SYNC_PIXEL_SHADING | SYNC_COPY));
        assert!(pair_legal(syn, acc));

        let bad_global = Global {
            sync: [SYNC_COPY, SYNC_NONE],
            access: [ACCESS_SHADER_RESOURCE, ACCESS_COMMON],
        };
        assert!(!global_legal(&bad_global));
        let fixed_global = sanitize_global(bad_global);
        assert!(global_legal(&fixed_global));
        assert_eq!(fixed_global.sync, [SYNC_COPY | SYNC_ALL_SHADING, SYNC_ALL]);
        assert_eq!(fixed_global.access, [ACCESS_SHADER_RESOURCE, ACCESS_COMMON]);
    }

    #[test]
    fn split_barrier_halves_preserve_matching_layout_and_access_through_side() {
        // Split UAV -> SRV transition: begin [COMPUTE, SPLIT], end [SPLIT, PIXEL].
        let begin_uav = side(LAYOUT_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS, SYNC_COMPUTE_SHADING, false);
        let begin_srv = side(LAYOUT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE, SYNC_SPLIT, false);
        let end_uav = side(LAYOUT_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS, SYNC_SPLIT, false);
        let end_srv = side(LAYOUT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE, SYNC_PIXEL_SHADING, false);
        assert_eq!((begin_uav.0, begin_uav.1), (end_uav.0, end_uav.1));
        assert_eq!((begin_srv.0, begin_srv.1), (end_srv.0, end_srv.1));
        assert_eq!(begin_srv, (LAYOUT_GENERIC_READ, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE, SYNC_SPLIT));
        assert_eq!(end_srv, (LAYOUT_GENERIC_READ, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE, SYNC_PIXEL_SHADING | SYNC_COPY));
        for (_, acc, syn) in [begin_uav, begin_srv, end_uav, end_srv] {
            assert!(pair_legal(syn, acc));
        }

        // Split RENDER_TARGET -> DISPLAYED transition: both halves match on Layout and Access.
        let begin_rt = side(LAYOUT_RENDER_TARGET, ACCESS_RENDER_TARGET, SYNC_RENDER_TARGET, false);
        let begin_disp = side(LAYOUT_DISPLAYED, ACCESS_COMMON, SYNC_SPLIT, false);
        let end_rt = side(LAYOUT_RENDER_TARGET, ACCESS_RENDER_TARGET, SYNC_SPLIT, false);
        let end_disp = side(LAYOUT_DISPLAYED, ACCESS_COMMON, SYNC_ALL, false);
        assert_eq!((begin_rt.0, begin_rt.1), (end_rt.0, end_rt.1));
        assert_eq!((begin_disp.0, begin_disp.1), (end_disp.0, end_disp.1));
        assert_eq!(begin_disp, (LAYOUT_COMMON, ACCESS_COMMON, SYNC_SPLIT));
        assert_eq!(end_disp, (LAYOUT_COMMON, ACCESS_COMMON, SYNC_ALL));

        // Split depth-unordered UAV -> SRV transition: both halves match on Layout and Access.
        let begin_duav = side(LAYOUT_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS, SYNC_COMPUTE_SHADING, true);
        let end_duav = side(LAYOUT_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS, SYNC_SPLIT, true);
        assert_eq!((begin_duav.0, begin_duav.1), (end_duav.0, end_duav.1));
        assert_eq!(end_duav, (LAYOUT_COMMON, ACCESS_COMMON, SYNC_SPLIT));
        assert_eq!(begin_duav, (LAYOUT_COMMON, ACCESS_COMMON, SYNC_COMPUTE_SHADING | SYNC_COPY));
    }

    #[test]
    fn queue_shader_resource_layouts_widen_to_queue_generic_read_with_copy_source() {
        assert_eq!(
            side(LAYOUT_DIRECT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE, SYNC_PIXEL_SHADING, false),
            (
                LAYOUT_DIRECT_GENERIC_READ,
                ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE,
                SYNC_PIXEL_SHADING | SYNC_COPY,
            ),
        );
        assert_eq!(
            side(LAYOUT_DIRECT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE, SYNC_ALL, false),
            (
                LAYOUT_DIRECT_GENERIC_READ,
                ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE,
                SYNC_ALL,
            ),
        );
        assert_eq!(
            side(LAYOUT_DIRECT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE, SYNC_SPLIT, false),
            (
                LAYOUT_DIRECT_GENERIC_READ,
                ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE,
                SYNC_SPLIT,
            ),
        );
        assert_eq!(
            side(LAYOUT_DIRECT_SHADER_RESOURCE, ACCESS_NO_ACCESS, SYNC_NONE, false),
            (LAYOUT_DIRECT_GENERIC_READ, ACCESS_NO_ACCESS, SYNC_NONE),
        );
        assert_eq!(
            side(LAYOUT_COMPUTE_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE, SYNC_COMPUTE_SHADING, false),
            (
                LAYOUT_COMPUTE_GENERIC_READ,
                ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE,
                SYNC_COMPUTE_SHADING | SYNC_COPY,
            ),
        );
        assert_eq!(
            side(LAYOUT_COMPUTE_GENERIC_READ, ACCESS_SHADER_RESOURCE, SYNC_COMPUTE_SHADING, false),
            (
                LAYOUT_COMPUTE_GENERIC_READ,
                ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE,
                SYNC_COMPUTE_SHADING | SYNC_COPY,
            ),
        );
        assert_eq!(
            side(LAYOUT_COMPUTE_SHADER_RESOURCE, ACCESS_NO_ACCESS, SYNC_NONE, false),
            (LAYOUT_COMPUTE_GENERIC_READ, ACCESS_NO_ACCESS, SYNC_NONE),
        );

        assert_eq!(made_in(LAYOUT_DIRECT_SHADER_RESOURCE, false), LAYOUT_DIRECT_GENERIC_READ);
        assert_eq!(made_in(LAYOUT_COMPUTE_SHADER_RESOURCE, false), LAYOUT_COMPUTE_GENERIC_READ);

        assert!(holds(LAYOUT_DIRECT_GENERIC_READ, ACCESS_SHADER_RESOURCE));
        assert!(holds(LAYOUT_DIRECT_GENERIC_READ, ACCESS_COPY_SOURCE));
        assert!(!holds(LAYOUT_DIRECT_SHADER_RESOURCE, ACCESS_COPY_SOURCE));
        assert!(holds(LAYOUT_COMPUTE_GENERIC_READ, ACCESS_SHADER_RESOURCE));
        assert!(holds(LAYOUT_COMPUTE_GENERIC_READ, ACCESS_COPY_SOURCE));
        assert!(!holds(LAYOUT_COMPUTE_SHADER_RESOURCE, ACCESS_COPY_SOURCE));
        assert!(holds(LAYOUT_COMPUTE_COPY_SOURCE, ACCESS_COPY_SOURCE));

        let enter = texture_sides(
            [LAYOUT_RENDER_TARGET, LAYOUT_DIRECT_SHADER_RESOURCE],
            [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
            [SYNC_RENDER_TARGET, SYNC_ALL],
            false,
        );
        let leave = texture_sides(
            [LAYOUT_DIRECT_SHADER_RESOURCE, LAYOUT_RENDER_TARGET],
            [ACCESS_SHADER_RESOURCE, ACCESS_RENDER_TARGET],
            [SYNC_PIXEL_SHADING, SYNC_RENDER_TARGET],
            false,
        );
        assert_eq!(enter[1].0, LAYOUT_DIRECT_GENERIC_READ);
        assert_eq!(leave[0].0, LAYOUT_DIRECT_GENERIC_READ);
        assert_eq!(enter[1].1, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE);
        assert_eq!(leave[0].1, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE);
        assert_eq!(enter[1].2, SYNC_ALL);
        assert_eq!(leave[0].2, SYNC_PIXEL_SHADING | SYNC_COPY);
        for (_, acc, syn) in enter.into_iter().chain(leave) {
            assert!(pair_legal(syn, acc));
        }

        let access_only = texture_sides(
            [LAYOUT_UNDEFINED, LAYOUT_UNDEFINED],
            [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE],
            [SYNC_ALL_SHADING, SYNC_ALL_SHADING],
            false,
        );
        assert_eq!(
            access_only,
            [
                (LAYOUT_UNDEFINED, ACCESS_SHADER_RESOURCE, SYNC_ALL_SHADING),
                (LAYOUT_UNDEFINED, ACCESS_SHADER_RESOURCE, SYNC_ALL_SHADING),
            ]
        );
    }

    #[test]
    fn undefined_to_undefined_access_only_barrier_preserves_access() {
        // Spec: UNDEFINED -> UNDEFINED is a memory-access-only barrier and must keep both accesses.
        let [before, after] = texture_sides(
            [LAYOUT_UNDEFINED, LAYOUT_UNDEFINED],
            [ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE],
            [SYNC_COPY, SYNC_PIXEL_SHADING],
            false,
        );
        assert_eq!(before, (LAYOUT_UNDEFINED, ACCESS_COPY_DEST, SYNC_COPY));
        assert_eq!(after, (LAYOUT_UNDEFINED, ACCESS_SHADER_RESOURCE, SYNC_PIXEL_SHADING));
        assert!(pair_legal(before.2, before.1));
        assert!(pair_legal(after.2, after.1));

        // One-sided UNDEFINED -> defined forces NO_ACCESS only on the UNDEFINED side.
        let [before, after] = texture_sides(
            [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET],
            [ACCESS_COMMON, ACCESS_RENDER_TARGET],
            [SYNC_NONE, SYNC_RENDER_TARGET],
            false,
        );
        assert_eq!(before, (LAYOUT_UNDEFINED, ACCESS_NO_ACCESS, SYNC_NONE));
        assert_eq!(after, (LAYOUT_RENDER_TARGET, ACCESS_RENDER_TARGET, SYNC_RENDER_TARGET));

        // One-sided defined -> UNDEFINED forces NO_ACCESS only on the UNDEFINED side.
        let [before, after] = texture_sides(
            [LAYOUT_RENDER_TARGET, LAYOUT_UNDEFINED],
            [ACCESS_RENDER_TARGET, ACCESS_COMMON],
            [SYNC_RENDER_TARGET, SYNC_NONE],
            false,
        );
        assert_eq!(before, (LAYOUT_RENDER_TARGET, ACCESS_RENDER_TARGET, SYNC_RENDER_TARGET));
        assert_eq!(after, (LAYOUT_UNDEFINED, ACCESS_NO_ACCESS, SYNC_NONE));
    }

    #[test]
    fn discard_zero_batches_sync_after_none_and_skip_split_barriers() {
        // Layout-only discard (`SyncAfter == SYNC_NONE, AccessAfter == ACCESS_NO_ACCESS`)
        // must still synchronize the injected RTV clear or zero-copy write before later shaders.
        let mut layout_only = tex(0x3000, 0, LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, 1);
        layout_only.sync = [SYNC_NONE, SYNC_NONE];
        layout_only.access = [ACCESS_NO_ACCESS, ACCESS_NO_ACCESS];

        let (_first, then, cleared) = batch(&[layout_only], &[0]);
        assert_eq!(cleared, [0]);
        assert_eq!(then.len(), 1);
        assert_eq!(then[0].sync, [SYNC_RENDER_TARGET, SYNC_ALL]);
        assert_eq!(then[0].access, [ACCESS_RENDER_TARGET, ACCESS_COMMON]);
        assert!(texture_legal(&then[0]));

        let mut scratch = BatchScratch::new();
        copied_batch(&[layout_only], &[0], &mut scratch);
        assert_eq!(scratch.to_copy.len(), 1);
        assert_eq!(scratch.from_copy.len(), 1);
        let mut first = [layout_only, tex(0x4000, 0, LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, 1)];
        first[1].sync = layout_only.sync;
        first[1].access = layout_only.access;
        prepare_copy_transitions(&mut first, &scratch.to_copy);
        assert_eq!(first[0].sync, [SYNC_NONE, SYNC_ALL]);
        assert_eq!(first[0].access, [ACCESS_NO_ACCESS, ACCESS_COMMON]);
        assert_eq!(first[0].layout, layout_only.layout);
        assert_eq!(first[0].flags, layout_only.flags);
        assert_eq!(first[1].sync, layout_only.sync, "an unpicked texture keeps the title transition");
        assert_eq!(scratch.to_copy[0].sync, [first[0].sync[1], SYNC_COPY]);
        assert_eq!(scratch.to_copy[0].access, [first[0].access[1], ACCESS_COPY_DEST]);
        assert_eq!(scratch.to_copy[0].layout, [first[0].layout[1], LAYOUT_COPY_DEST]);
        assert_eq!(scratch.from_copy[0].sync, [SYNC_COPY, SYNC_ALL]);
        assert_eq!(scratch.from_copy[0].access, [ACCESS_COPY_DEST, ACCESS_COMMON]);
        assert!(texture_legal(&scratch.to_copy[0]));
        assert!(texture_legal(&scratch.from_copy[0]));

        // Split barrier begin (`SyncAfter == SYNC_SPLIT`) must NEVER be rewritten by zeroed/copied batches.
        let mut split_begin = tex(0x4000, 0, LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, 1);
        split_begin.sync = [SYNC_NONE, SYNC_SPLIT];
        split_begin.access = [ACCESS_NO_ACCESS, ACCESS_NO_ACCESS];

        let (split_first, split_then, split_cleared) = batch(&[split_begin], &[0]);
        assert!(split_cleared.is_empty());
        assert!(split_then.is_empty());
        assert_eq!(split_first.len(), 1);
        assert_eq!(split_first[0].sync, split_begin.sync);
        assert_eq!(split_first[0].access, split_begin.access);
        assert_eq!(split_first[0].layout, split_begin.layout);
        assert_eq!(split_first[0].flags, split_begin.flags);

        copied_batch(&[split_begin], &[0], &mut scratch);
        assert!(scratch.to_copy.is_empty());
        assert!(scratch.from_copy.is_empty());
    }

    #[test]
    fn written_layout_and_taken_cover_compute_queue_write_layouts() {
        use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        assert!(written_layout(LAYOUT_COMPUTE_UNORDERED_ACCESS));
        assert!(written_layout(LAYOUT_COMPUTE_COPY_DEST));
        assert!(!written_layout(LAYOUT_COMPUTE_SHADER_RESOURCE));
        assert!(!written_layout(LAYOUT_COMPUTE_COPY_SOURCE));
        assert!(!written_layout(LAYOUT_COMPUTE_GENERIC_READ));
        // Compute-queue UAV discard classifies as Copied (not Written), matching direct UAV.
        assert_eq!(
            taken([LAYOUT_UNDEFINED, LAYOUT_COMPUTE_UNORDERED_ACCESS], 1, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, 28, 1),
            Some(Taken::Copied)
        );
        // Compute-queue COPY_DEST discard classifies as Written.
        assert_eq!(
            taken([LAYOUT_UNDEFINED, LAYOUT_COMPUTE_COPY_DEST], 1, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, 28, 1),
            Some(Taken::Written)
        );
    }

    #[test]
    fn clear_format_from_clear_value_accepts_concrete_color_and_rejects_typeless_depth_bc() {
        assert!(is_typeless_format(27)); // R8G8B8A8_TYPELESS
        assert!(is_typeless_format(9));  // R16G16B16A16_TYPELESS
        assert!(!is_typeless_format(28)); // R8G8B8A8_UNORM
        assert!(!is_typeless_format(29)); // R8G8B8A8_UNORM_SRGB

        for ok in [2u32, 10, 11, 24, 28, 29, 41, 42, 87, 91, 115] {
            assert_eq!(clear_format_from_clear_value(ok), Some(ok), "concrete color {ok}");
        }
        for bad in [0u32, 1, 5, 6, 9, 19, 20, 27, 39, 40, 44, 45, 55, 70, 71, 77, 90, 98, 103] {
            assert_eq!(clear_format_from_clear_value(bad), None, "rejected clear fmt {bad}");
        }
    }

    #[test]
    fn card_copy_barriers_scope_direct_and_compute_without_sync_all() {
        let src = 0x1000usize as *mut core::ffi::c_void;
        let dst = 0x2000usize as *mut core::ffi::c_void;
        let readable = ACCESS_CONSTANT_BUFFER | ACCESS_SHADER_RESOURCE;
        let writer_access = ACCESS_UNORDERED_ACCESS | ACCESS_COPY_DEST;

        for (compute, expected_shader_sync, expected_dst_read_sync) in [
            (false, SYNC_ALL_SHADING, SYNC_DRAW | SYNC_ALL_SHADING),
            (true, SYNC_COMPUTE_SHADING | SYNC_RAYTRACING, SYNC_COMPUTE_SHADING | SYNC_RAYTRACING),
        ] {
            let expected_writer_sync = expected_shader_sync | SYNC_CLEAR_UAV | SYNC_COPY;
            assert_eq!(expected_writer_sync & SYNC_ALL, 0);
            assert_eq!(expected_dst_read_sync & SYNC_ALL, 0);

            let (before, n) = card_copy_barriers_before(compute, Some(src), dst, false);
            assert_eq!(n, 1);
            assert!(buffer_legal(&before[0]));
            assert_eq!(before[0].resource, src);
            assert_eq!(before[0].sync, [expected_writer_sync, SYNC_COPY]);
            assert_eq!(before[0].access, [writer_access, ACCESS_COPY_SOURCE]);

            let (before, n) = card_copy_barriers_before(compute, Some(src), dst, true);
            assert_eq!(n, 2);
            assert!(buffer_legal(&before[0]) && buffer_legal(&before[1]));
            assert_eq!(before[0].resource, dst);
            assert_eq!(before[0].sync, [expected_dst_read_sync, SYNC_COPY]);
            assert_eq!(before[0].access, [readable, ACCESS_COPY_DEST]);
            assert_eq!(before[1].resource, src);
            assert_eq!(before[1].sync, [expected_writer_sync, SYNC_COPY]);
            assert_eq!(before[1].access, [writer_access, ACCESS_COPY_SOURCE]);

            let (after, n) = card_copy_barriers_after(compute, Some(src), dst);
            assert_eq!(n, 2);
            assert!(buffer_legal(&after[0]) && buffer_legal(&after[1]));
            assert_eq!(after[0].resource, dst);
            assert_eq!(after[0].sync, [SYNC_COPY, expected_dst_read_sync]);
            assert_eq!(after[0].access, [ACCESS_COPY_DEST, readable]);
            assert_eq!(after[1].resource, src);
            assert_eq!(after[1].sync, [SYNC_COPY, expected_writer_sync]);
            assert_eq!(after[1].access, [ACCESS_COPY_SOURCE, writer_access]);
        }
    }

    #[test]
    fn s3_upgraded_uav_only_alias_texture_zeros_only_when_pooled_in_auto() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        };
        // S3 supplies an optimized creation clear without adding title clear metadata.
        let in_alias_pool = true;
        let has_clear_color = false;
        let is_own = false;
        assert!(!should_zero_on_discard(DiscardZeroMode::Auto, false, in_alias_pool, has_clear_color, is_own));
        assert!(should_zero_on_discard(DiscardZeroMode::Auto, true, in_alias_pool, has_clear_color, is_own));

        let upgraded_flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        assert_eq!(
            taken([LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS], BARRIER_FLAG_DISCARD, upgraded_flags, 28, 1),
            Some(Taken::Cleared)
        );
    }

    #[test]
    fn s3_fast_clear_env_parser_defaults_on_and_disables_explicitly() {
        assert!(parse_s3_fast_clear(None));
        assert!(parse_s3_fast_clear(Some("")));
        assert!(parse_s3_fast_clear(Some("1")));
        assert!(parse_s3_fast_clear(Some("on")));
        assert!(parse_s3_fast_clear(Some("true")));
        assert!(parse_s3_fast_clear(Some("auto")));
        assert!(!parse_s3_fast_clear(Some("0")));
        assert!(!parse_s3_fast_clear(Some("off")));
        assert!(!parse_s3_fast_clear(Some("FALSE")));
        assert!(!parse_s3_fast_clear(Some(" no ")));
    }

    #[test]
    fn s3_resolve_in_list_range_layout_and_blackwell_pre_clear_barrier() {
        fn rev(slice: &[([u32; 6], u32)]) -> impl Iterator<Item = ([u32; 6], u32)> + '_ { slice.iter().copied().rev() }
        fn resolve_in_list_range_layout_rev(
            shape: [u32; 3],
            entries: impl Iterator<Item = ([u32; 6], u32)>,
            target: [u32; 6],
        ) -> Option<Option<u32>> {
            resolve_in_list_range_state_rev(shape, entries.map(|(sub, layout)| (sub, layout, SYNC_NONE)), target)
                .map(|state| state.map(|(layout, _)| layout))
        }
        // Untouched -> None.
        assert_eq!(resolve_in_list_range_layout_rev([1, 1, 1], std::iter::empty(), WHOLE), None);
        // Whole UAV -> Uniform(UAV).
        assert_eq!(
            resolve_in_list_range_layout_rev([1, 1, 1], rev(&[(WHOLE, LAYOUT_UNORDERED_ACCESS)]), WHOLE),
            Some(Some(LAYOUT_UNORDERED_ACCESS))
        );
        // UAV then UNDEFINED -> Some(None) (touched, not uniform concrete).
        assert_eq!(
            resolve_in_list_range_layout_rev(
                [1, 1, 1],
                rev(&[(WHOLE, LAYOUT_UNORDERED_ACCESS), (WHOLE, LAYOUT_UNDEFINED)]),
                WHOLE
            ),
            Some(None)
        );
        // Multi-mip: mip 0 UAV, mip 1 SRV -> WHOLE is mixed (Some(None)), mip 0 is Uniform(UAV).
        let mip0 = [0, 0, 0, 0, 0, 0];
        let mip1 = [1, 0, 0, 0, 0, 0];
        let mixed = [(mip0, LAYOUT_UNORDERED_ACCESS), (mip1, LAYOUT_SHADER_RESOURCE)];
        assert_eq!(resolve_in_list_range_layout_rev([2, 1, 1], rev(&mixed), WHOLE), Some(None));
        assert_eq!(
            resolve_in_list_range_layout_rev([2, 1, 1], rev(&mixed), mip0),
            Some(Some(LAYOUT_UNORDERED_ACCESS))
        );
        assert_eq!(
            resolve_in_list_range_layout_rev([2, 1, 1], rev(&mixed), mip1),
            Some(Some(LAYOUT_SHADER_RESOURCE))
        );
        // Partial coverage: only mip 0 set on 2-mip texture -> WHOLE is incomplete (Some(None)).
        assert_eq!(
            resolve_in_list_range_layout_rev([2, 1, 1], rev(&[(mip0, LAYOUT_UNORDERED_ACCESS)]), WHOLE),
            Some(None)
        );
        // WHOLE followed by partial override on mip 0 -> mip 0 wins, WHOLE is mixed.
        let override_mip0 = [(WHOLE, LAYOUT_UNORDERED_ACCESS), (mip0, LAYOUT_SHADER_RESOURCE)];
        assert_eq!(resolve_in_list_range_layout_rev([2, 1, 1], rev(&override_mip0), WHOLE), Some(None));
        assert_eq!(
            resolve_in_list_range_layout_rev([2, 1, 1], rev(&override_mip0), mip0),
            Some(Some(LAYOUT_SHADER_RESOURCE))
        );

        assert!(global_legal(&FLUSH_FOR_RT_CLEAR));
        assert!(FLUSH_FOR_RT_CLEAR.global_takes());

        // A layout-only discard is rewritten to a real clear followed by a
        // restore with SYNC_ALL. A later pre-clear from its tracked UAV layout
        // must wait on that same restore scope as well as prior UAV writes.
        let mut entry = tex(0x2000, 0, LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, 1);
        entry.sync = [SYNC_NONE, SYNC_NONE];
        entry.access = [ACCESS_NO_ACCESS, ACCESS_NO_ACCESS];
        let mut scratch = BatchScratch::new();
        zeroed_batch_with_prior(&[entry], &[0], &[], &[], true, &mut scratch);
        let restore = scratch.then[0];
        assert_eq!(restore.sync, [SYNC_RENDER_TARGET, SYNC_ALL]);
        assert_eq!(restore.access, [ACCESS_RENDER_TARGET, ACCESS_COMMON]);
        assert_eq!(scratch.widened_sync, [(0, SYNC_ALL)]);
        entry.sync = [SYNC_COPY, SYNC_COMPUTE_SHADING];
        entry.access = [ACCESS_NO_ACCESS, ACCESS_UNORDERED_ACCESS];
        zeroed_batch_with_prior(
            &[entry],
            &[0],
            &[(0, PriorInList::Uniform(restore.layout[1], restore.sync[1]))],
            &[],
            true,
            &mut scratch,
        );
        assert!(!scratch.needs_rt_flush);
        assert_eq!(scratch.first.len(), 1);
        let first = scratch.first[0];
        assert_eq!(first.layout, [LAYOUT_UNORDERED_ACCESS, LAYOUT_RENDER_TARGET]);
        assert_eq!(first.access, [ACCESS_UNORDERED_ACCESS, ACCESS_RENDER_TARGET]);
        assert_eq!(first.sync, [restore.sync[1], SYNC_RENDER_TARGET]);
        assert_eq!(first.flags, 0, "DISCARD must be stripped when flushing real prior layout");
        assert!(texture_legal(&first));

        // Neither an ambiguous result nor a tracking miss excludes earlier
        // accesses. The UNDEFINED side keeps NO_ACCESS and waits for ALL.
        for (prior, before) in [(PriorInList::Ambiguous, SYNC_COMPUTE_SHADING), (PriorInList::Untouched, SYNC_NONE)] {
            entry.sync = [before, SYNC_COMPUTE_SHADING];
            zeroed_batch_with_prior(&[entry], &[0], &[(0, prior)], &[], true, &mut scratch);
            assert!(scratch.needs_rt_flush);
            let first = scratch.first[0];
            assert_eq!(first.layout, [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET]);
            assert_eq!(first.sync, [SYNC_ALL, SYNC_RENDER_TARGET]);
            assert_eq!(first.access, [ACCESS_NO_ACCESS, ACCESS_RENDER_TARGET]);
            assert!(texture_legal(&first));
        }

        // P0-1 regression test: mixed Cleared (Ambiguous, title SyncBefore != SYNC_NONE) + Copied pick
        // MUST STILL emit FLUSH_FOR_RT_CLEAR even when ensure_memory_drain returns false!
        entry.sync[0] = SYNC_COMPUTE_SHADING;
        let mut copied_entry = tex(0x3000, 0, LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, 1);
        copied_entry.sync = [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING];
        copied_entry.access = [ACCESS_NO_ACCESS, ACCESS_UNORDERED_ACCESS];
        let mixed_textures = [entry, copied_entry];
        zeroed_batch_with_prior(&mixed_textures, &[0], &[(0, PriorInList::Ambiguous)], &[], true, &mut scratch);
        assert!(scratch.needs_rt_flush);
        let mut kept = vec![Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        }];
        let drained = ensure_memory_drain(&mut kept, &mixed_textures, &scratch.cleared, &[1]);
        assert!(!drained);
        if scratch.needs_rt_flush && !drained {
            ensure_rt_clear_flush(&mut kept);
        }
        assert!(kept.contains(&FLUSH_FOR_RT_CLEAR), "mixed Cleared+Copied batch must not lose RT flush");

        // ROP flush preserves narrow title globals instead of wiping to Global::FULL.
        let narrow = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        let mut kept2 = vec![narrow];
        ensure_rt_clear_flush(&mut kept2);
        assert_eq!(kept2, vec![narrow, FLUSH_FOR_RT_CLEAR]);
        ensure_rt_clear_flush(&mut kept2);
        assert_eq!(kept2.len(), 2);
    }

    #[test]
    fn s3_prior_sync_keeps_steady_pre_clear_narrow_and_covers_extra_stages() {
        let mut entry = tex(0x2000, 0, LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, BARRIER_FLAG_DISCARD);
        entry.access = [ACCESS_NO_ACCESS, ACCESS_UNORDERED_ACCESS];
        let mut scratch = BatchScratch::new();
        let narrow = SYNC_ALL_SHADING | SYNC_CLEAR_UAV | SYNC_COPY;
        for (before, prior_after, expected) in [
            (SYNC_COPY, SYNC_COMPUTE_SHADING, narrow),
            (SYNC_COPY, SYNC_COPY, narrow),
            (SYNC_NONE, SYNC_COPY, narrow),
            (SYNC_ALL, SYNC_COMPUTE_SHADING, SYNC_ALL),
            (SYNC_COPY, SYNC_SPLIT, SYNC_ALL),
        ] {
            entry.sync = [before, SYNC_COMPUTE_SHADING];
            zeroed_batch_with_prior(
                &[entry],
                &[0],
                &[(0, PriorInList::Uniform(LAYOUT_UNORDERED_ACCESS, prior_after))],
                &[],
                true,
                &mut scratch,
            );
            let first = scratch.first[0];
            assert_eq!(first.sync, [expected, SYNC_RENDER_TARGET]);
            assert_eq!(first.access, [ACCESS_UNORDERED_ACCESS, ACCESS_RENDER_TARGET]);
            assert_eq!(first.layout, [LAYOUT_UNORDERED_ACCESS, LAYOUT_RENDER_TARGET]);
            assert_eq!(first.flags, 0);
            assert!(!scratch.needs_rt_flush);
            assert!(texture_legal(&first));
        }
    }

    #[test]
    fn s3_range_state_combines_latest_sync_per_mip() {
        let mip0 = [0, 0, 0, 0, 0, 0];
        let mip1 = [1, 0, 0, 0, 0, 0];
        let uav = LAYOUT_UNORDERED_ACCESS;
        for (mip1_sync, expected) in [
            (SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING),
            (SYNC_COPY, SYNC_COMPUTE_SHADING | SYNC_COPY),
            (SYNC_ALL, SYNC_ALL),
            (SYNC_SPLIT, SYNC_ALL),
        ] {
            let entries = [(mip1, uav, mip1_sync), (mip0, uav, SYNC_COMPUTE_SHADING), (WHOLE, uav, SYNC_ALL)];
            assert_eq!(
                resolve_in_list_range_state_rev([2, 1, 1], entries.into_iter(), WHOLE),
                Some(Some((uav, expected)))
            );
        }
    }

    #[test]
    fn s3_prior_and_bracket_layout_sync_access_are_legal() {
        for layout in (0..=31).chain(std::iter::once(LAYOUT_UNDEFINED)) {
            let (sync, access) = layout_sync_access(layout);
            assert!(pair_legal(sync, access) && pair_legal(SYNC_ALL, access), "bracket layout {layout}");
            let prior = s3_prior_layout_sync_access(layout);
            if (12..=17).contains(&layout) || (24..=29).contains(&layout) {
                assert_eq!(prior, None);
            }
            if let Some((sync, access)) = prior {
                assert!(pair_legal(sync, access) && pair_legal(SYNC_ALL, access), "S3 prior layout {layout}");
                assert_eq!(Some(layout_sync_access(layout)), prior);
            }
        }
        assert_eq!(
            s3_prior_layout_sync_access(LAYOUT_GENERIC_READ),
            Some((SYNC_ALL_SHADING | SYNC_COPY, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE))
        );
        assert_eq!(
            s3_prior_layout_sync_access(LAYOUT_DIRECT_GENERIC_READ),
            Some((
                SYNC_ALL_SHADING | SYNC_COPY | SYNC_RESOLVE,
                ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE | ACCESS_RESOLVE_SOURCE,
            ))
        );
    }

    #[test]
    fn s3_tracks_only_emitted_restores_at_chain_tails() {
        let mut first = tex(0x2000, 0, LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, BARRIER_FLAG_DISCARD);
        first.sync = [SYNC_NONE, SYNC_COMPUTE_SHADING];
        first.access = [ACCESS_NO_ACCESS, ACCESS_UNORDERED_ACCESS];
        let mut last = tex(0x2000, 0, LAYOUT_UNORDERED_ACCESS, LAYOUT_COPY_SOURCE, 0);
        last.sync = [SYNC_COMPUTE_SHADING, SYNC_NONE];
        last.access = [ACCESS_UNORDERED_ACCESS, ACCESS_NO_ACCESS];
        let textures = [first, last];
        let mut scratch = BatchScratch::new();

        assert!(zero_plan(&textures, &[0], 0, |_| Ok(()), &mut scratch).is_some());
        assert_eq!(scratch.widened_sync, [(1, SYNC_ALL)]);
        assert_eq!(scratch.then[0].sync[1], SYNC_ALL);
        assert!(zero_plan(&textures, &[0], 1, |_| Err(()), &mut scratch).is_none());
        assert!(scratch.widened_sync.is_empty());

        copied_batch(&textures, &[0], &mut scratch);
        assert_eq!(scratch.widened_sync, [(1, SYNC_ALL)]);
        assert_eq!(scratch.from_copy[0].sync[1], SYNC_ALL);
    }
}

/// UAV ordering available on both DIRECT and COMPUTE. No texture layouts
/// or graphics-only sync/access flags enter the build packet.
pub(crate) unsafe fn t4_order_builds(list: &ID3D12GraphicsCommandList) {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_BARRIER_0, D3D12_RESOURCE_BARRIER_FLAG_NONE,
        D3D12_RESOURCE_BARRIER_TYPE_UAV, D3D12_RESOURCE_UAV_BARRIER,
    };

    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }),
        },
    };
    // SAFETY: the caller supplies an open DIRECT or COMPUTE list.
    unsafe { list.ResourceBarrier(&[barrier]) };

}
