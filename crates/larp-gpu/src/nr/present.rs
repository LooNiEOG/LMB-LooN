//! Present-stage neural rendering. The display proxy and resolve are
//! adapted from the user-supplied Vodka 0.8.1 NR implementation.
//! No title shader, RR, MFG, HDR configuration or HUD placement is changed.
//! Blackwell uses signed NGX; the direct runtime retains its existing guards.

use super::{Backend, Feature, Settings, give_up, query_capabilities, tune};
use crate::dlss::{Map, Ngx, Params, result_text, succeeded};
use crate::host::{Host, OwnRun, transition};
use crate::resource::HostTexture;
use std::any::Any;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

const PROXY_REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
const OUTPUT_REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
const PROXY_FORMAT: DXGI_FORMAT = DXGI_FORMAT_R8G8B8A8_UNORM;
const MAX_RATIO: f32 = 2.0;
#[derive(Clone, Copy, Debug, PartialEq)]
struct Picture {
    /// HDR10: PQ over BT.2020.
    hdr: bool,
    /// The format our passes view the picture in.
    view: DXGI_FORMAT,
    /// That view decodes sRGB itself.
    srgb_view: bool,
    /// The resolved picture's format: the view's without sRGB (an
    /// unordered access view cannot be sRGB), and one a copy takes to the
    /// picture.
    store: DXGI_FORMAT,
}

/// The picture's resource format as our passes take it, where they can:
/// 8 or 10 bits a channel, and HDR10 (`hdr`, the swap chain's colour
/// space) only in 10 bits.
fn picture(resource: DXGI_FORMAT, hdr: bool) -> Option<Picture> {
    let (view, srgb_view) = match resource.0 {
        27 | 28 => (28, false),
        29 => (29, true),
        87 | 90 => (87, false),
        91 => (91, true),
        23 | 24 => (24, false),
        _ => return None,
    };
    if hdr && view != 24 {
        return None;
    }
    let store = match view {
        29 => 28,
        91 => 87,
        v => v,
    };
    Some(Picture {
        hdr,
        view: DXGI_FORMAT(view),
        srgb_view,
        store: DXGI_FORMAT(store),
    })
}

fn valid_surface(
    desc: &D3D12_RESOURCE_DESC,
    size: [u32; 2],
    format: DXGI_FORMAT,
    kind: Picture,
) -> bool {
    desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && desc.Width == u64::from(size[0])
        && desc.Height == size[1]
        && size.into_iter().all(|side| side >= 64)
        && desc.MipLevels == 1
        && desc.DepthOrArraySize == 1
        && desc.SampleDesc.Count == 1
        && desc.SampleDesc.Quality == 0
        && desc.Flags.0 & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 == 0
        && format == kind.store
}

fn usable(device: &ID3D12Device, format: DXGI_FORMAT, store: bool, sample: bool) -> bool {
    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: format,
        ..Default::default()
    };
    // SAFETY: a plain query into a struct of its size.
    let asked = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_FORMAT_SUPPORT,
            (&raw mut support).cast(),
            size_of_val(&support) as u32,
        )
    };
    asked.is_ok()
        && support.Support1.0 & D3D12_FORMAT_SUPPORT1_SHADER_LOAD.0 != 0
        && (!sample || support.Support1.0 & D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE.0 != 0)
        && (!store
            || (support.Support1.0 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 != 0
                && support.Support2.0 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE.0 != 0))
}

fn scale_or_one(v: f32) -> f32 {
    if v == 0.0 { 1.0 } else { v }
}

/// The part of a guide texture the frame uses, within the texture: the
/// whole texture where the frame did not say (a size of 0).
fn guide_region(used: [u32; 2], texture: [u32; 2]) -> [u32; 2] {
    [
        if used[0] == 0 {
            texture[0]
        } else {
            used[0].min(texture[0])
        },
        if used[1] == 0 {
            texture[1]
        } else {
            used[1].min(texture[1])
        },
    ]
}

/// Our three textures: the proxy the model is shown and what it gives,
/// at its working size, and the resolved picture at the picture's.
struct Textures {
    proxy: ID3D12Resource,
    model: ID3D12Resource,
    resolved: Arc<HostTexture>,
}

/// What the textures and the feature are made for: made again when any of
/// it changes.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Made {
    size: [u32; 2],
    work: [u32; 2],
    picture: Picture,
}

/// Our compute passes (`nr/shader.hlsl`): the root signature, the
/// pipeline and a ring of descriptors.
#[derive(Clone)]
struct Pass {
    device: ID3D12Device,
    root: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
}

const SHADER: &str = include_str!("present.hlsl");

/// The shader's constants, as its `Params`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Constants {
    mode: u32,
    hdr: u32,
    src_srgb: u32,
    same_size: u32,
    src: [u32; 2],
    work: [u32; 2],
    white: f32,
    max_ratio: f32,
    pad: [f32; 2],
}

const CONSTANT_WORDS: u32 = (size_of::<Constants>() / 4) as u32;
const _: () = assert!(CONSTANT_WORDS == 12);

/// Descriptors a frame takes: three views read and one written, for each
/// of the two passes.
const VIEWS_PER_FRAME: u32 = 8;
/// Frames whose descriptors are kept before they are written again: more
/// than lists of ours are ever in flight.
const VIEW_RING: u32 = 16;

impl Pass {
    fn new(device: &ID3D12Device) -> Result<Pass, String> {
        let ranges = [
            D3D12_DESCRIPTOR_RANGE {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                NumDescriptors: 3,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 0,
            },
            D3D12_DESCRIPTOR_RANGE {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
                NumDescriptors: 1,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 3,
            },
        ];
        let params = [
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Constants: D3D12_ROOT_CONSTANTS {
                        ShaderRegister: 0,
                        RegisterSpace: 0,
                        Num32BitValues: CONSTANT_WORDS,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: ranges.len() as u32,
                        pDescriptorRanges: ranges.as_ptr(),
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let sampler = D3D12_STATIC_SAMPLER_DESC {
            Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
            AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            MaxLOD: f32::MAX,
            ShaderRegister: 0,
            RegisterSpace: 0,
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            ..Default::default()
        };
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            NumStaticSamplers: 1,
            pStaticSamplers: &sampler,
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        let code = crate::host::compile(
            SHADER,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
        )
        .map_err(|e| format!("its shader did not compile ({e})"))?;
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        // SAFETY: the descriptions point at live parameters, ranges, sampler
        // and code; the blob's bytes are used before it is dropped.
        unsafe {
            let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)
                .map_err(|e| format!("its root signature was refused ({e})"))?;
            let blob = blob.ok_or("no root signature blob")?;
            let bytes = std::slice::from_raw_parts(
                blob.GetBufferPointer().cast::<u8>(),
                blob.GetBufferSize(),
            );
            let root: ID3D12RootSignature = device
                .CreateRootSignature(0, bytes)
                .map_err(|e| format!("its root signature was not made ({e})"))?;
            let pipeline: ID3D12PipelineState = device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .map_err(|e| format!("its pipeline was not made ({e})"))?;
            let views: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: VIEWS_PER_FRAME * VIEW_RING,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(|e| format!("its descriptor heap was not made ({e})"))?;
            Ok(Pass {
                device: device.clone(),
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: device.GetDescriptorHandleIncrementSize(kind),
                root,
                pipeline,
                views,
            })
        }
    }

    /// Records one dispatch over `groups_of` pixels into `list`: `read` as
    /// t0 to t2 (none: a null view), `target` as u0, with `constants`.
    /// Descriptors from `slot` on are written: no list still to run may
    /// use them.
    ///
    /// # Safety
    /// An open list of ours; the resources live and in the states the
    /// views ask for until the list has run.
    unsafe fn dispatch(
        &self,
        list: &ID3D12GraphicsCommandList,
        slot: u32,
        read: [Option<(&ID3D12Resource, DXGI_FORMAT)>; 3],
        target: (&ID3D12Resource, DXGI_FORMAT),
        constants: &Constants,
        groups_of: [u32; 2],
    ) {
        let cpu = |at: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu + ((slot + at) * self.step) as usize,
        };
        let srv = |format: DXGI_FORMAT| D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MostDetailedMip: 0,
                    MipLevels: 1,
                    ..Default::default()
                },
            },
        };
        // SAFETY: the caller's.
        unsafe {
            for (at, view) in read.iter().enumerate() {
                let at = cpu(at as u32);
                match view {
                    Some((resource, format)) => {
                        self.device
                            .CreateShaderResourceView(*resource, Some(&srv(*format)), at)
                    }
                    None => self.device.CreateShaderResourceView(
                        None::<&ID3D12Resource>,
                        Some(&srv(PROXY_FORMAT)),
                        at,
                    ),
                }
                crate::shows::wrote(
                    at,
                    view.map(|(r, _)| r),
                    "as a view of neural rendering's passes",
                );
            }
            let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: target.1,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_UAV {
                        MipSlice: 0,
                        PlaneSlice: 0,
                    },
                },
            };
            self.device.CreateUnorderedAccessView(
                target.0,
                None::<&ID3D12Resource>,
                Some(&uav),
                cpu(3),
            );
            crate::shows::wrote(
                cpu(3),
                Some(target.0),
                "as the target of neural rendering's passes",
            );
            list.SetDescriptorHeaps(&[Some(self.views.clone())]);
            list.SetComputeRootSignature(&self.root);
            list.SetPipelineState(&self.pipeline);
            list.SetComputeRoot32BitConstants(0, CONSTANT_WORDS, (&raw const *constants).cast(), 0);
            list.SetComputeRootDescriptorTable(
                1,
                D3D12_GPU_DESCRIPTOR_HANDLE {
                    ptr: self.gpu + u64::from(slot * self.step),
                },
            );
            list.Dispatch(groups_of[0].div_ceil(8), groups_of[1].div_ceil(8), 1);
        }
    }
}

fn texture(
    host: &Host,
    [width, height]: [u32; 2],
    format: DXGI_FORMAT,
    flags: D3D12_RESOURCE_FLAGS,
    state: D3D12_RESOURCE_STATES,
) -> Result<ID3D12Resource, String> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(width),
        Height: height,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Flags: flags,
        ..Default::default()
    };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a texture.
    unsafe {
        host.device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            state,
            None,
            &mut made,
        )
    }
    .map_err(|e| {
        format!(
            "a {width}x{height} texture of format {} could not be made ({e})",
            format.0
        )
    })?;
    made.inspect(|t| crate::hostmem::committed(crate::hostmem::Pool::FrameGen, &heap, t))
        .ok_or_else(|| "a texture was not made".to_owned())
}

fn configure_creation(map: &Map, [width, height]: [u32; 2], settings: &Settings) {
    map.set_u32(c"DLSSNR.Enabled", 1);
    map.set_u32(c"DLSSNR.Width", width);
    map.set_u32(c"DLSSNR.Height", height);
    map.set_u32(c"CreationNodeMask", 1);
    map.set_u32(c"VisibilityNodeMask", 1);
    map.set_u32(c"DLSSNR.Hint.Render.Preset", settings.preset);
    tune(map, settings, true);
    map.set_u32(c"DLSSNR.UICorrection", 1);
    for name in [
        c"DLSSNR.ControlMask",
        c"DLSSNR.UI",
        c"DLSSNR.UIAlpha",
        c"DLSSNR.Backbuffer",
    ] {
        map.set_resource(name, std::ptr::null_mut());
    }
    for name in [
        c"DLSSNR.UISubrectBaseX",
        c"DLSSNR.UISubrectBaseY",
        c"DLSSNR.UISubrectWidth",
        c"DLSSNR.UISubrectHeight",
        c"DLSSNR.UIAlphaSubrectBaseX",
        c"DLSSNR.UIAlphaSubrectBaseY",
        c"DLSSNR.UIAlphaSubrectWidth",
        c"DLSSNR.UIAlphaSubrectHeight",
        c"DLSSNR.BackbufferSubrectBaseX",
        c"DLSSNR.BackbufferSubrectBaseY",
        c"DLSSNR.BackbufferSubrectWidth",
        c"DLSSNR.BackbufferSubrectHeight",
    ] {
        map.set_u32(name, 0);
    }
}

/// What one evaluation is given.
struct Frame<'a> {
    textures: &'a Textures,
    inputs: &'a crate::dlssfg::NrInputs,
    size: [u32; 2],
    reset: bool,
}

/// What the model reads at an evaluation: the frame's resources, the part
/// of each it uses, and how its guides are encoded.
fn set_evaluation(map: &Map, frame: &Frame, settings: &Settings) {
    let Frame {
        textures,
        inputs,
        size,
        reset,
    } = frame;
    map.set_resource(c"DLSSNR.Color", textures.proxy.as_raw());
    map.set_resource(c"DLSSNR.Depth", inputs.depth.as_raw());
    map.set_resource(c"DLSSNR.MVec", inputs.vectors.as_raw());
    map.set_resource(c"DLSSNR.Output", textures.model.as_raw());
    map.set_u32(c"DLSSNR.Enabled", 1);
    map.set_u32(c"DLSSNR.Width", size[0]);
    map.set_u32(c"DLSSNR.Height", size[1]);
    map.set_u32(c"DLSSNR.DepthInverted", u32::from(inputs.depth_inverted));
    map.set_u32(c"DLSSNR.Reset", u32::from(*reset));
    let extent = |texture: &ID3D12Resource| {
        // SAFETY: a live resource.
        let desc = unsafe { texture.GetDesc() };
        [desc.Width as u32, desc.Height]
    };
    let depth = guide_region(inputs.render, extent(&inputs.depth));
    let vectors = guide_region(inputs.vectors_size, extent(&inputs.vectors));
    for (base_x, base_y, width, height, region) in [
        (
            c"DLSSNR.ColorSubrectBaseX",
            c"DLSSNR.ColorSubrectBaseY",
            c"DLSSNR.ColorSubrectWidth",
            c"DLSSNR.ColorSubrectHeight",
            *size,
        ),
        (
            c"DLSSNR.OutputSubrectBaseX",
            c"DLSSNR.OutputSubrectBaseY",
            c"DLSSNR.OutputSubrectWidth",
            c"DLSSNR.OutputSubrectHeight",
            *size,
        ),
        (
            c"DLSSNR.DepthSubrectBaseX",
            c"DLSSNR.DepthSubrectBaseY",
            c"DLSSNR.DepthSubrectWidth",
            c"DLSSNR.DepthSubrectHeight",
            depth,
        ),
        (
            c"DLSSNR.MVecSubrectBaseX",
            c"DLSSNR.MVecSubrectBaseY",
            c"DLSSNR.MVecSubrectWidth",
            c"DLSSNR.MVecSubrectHeight",
            vectors,
        ),
    ] {
        map.set_u32(base_x, 0);
        map.set_u32(base_y, 0);
        map.set_u32(width, region[0]);
        map.set_u32(height, region[1]);
    }
    // The title's own encoding, as its upscaler is told it.
    map.set_f32(c"DLSSNR.MVecScaleX", scale_or_one(inputs.vectors_scale[0]));
    map.set_f32(c"DLSSNR.MVecScaleY", scale_or_one(inputs.vectors_scale[1]));
    tune(map, settings, true);
}

fn work_size(size: [u32; 2], scale: f32) -> [u32; 2] {
    if scale >= 1.0 {
        return size;
    }
    let side = |v: u32| (((v as f32 * scale).round() as u32) & !1).clamp(64.min(v), v);
    [side(size[0]), side(size[1])]
}


struct OwnList {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    sent: u64,
}

/// The first valid scene fixes the texture shape for this experimental session.
/// Keep the feature and its output until process exit. In particular, never
/// release anything whose GPU submission may have succeeded without a fence.
struct State {
    fence: ID3D12Fence,
    sent: u64,
    lists: Vec<OwnList>,
    made: Made,
    pass: Pass,
    textures: Textures,
    feature: Option<Arc<Feature>>,
    retiring: Vec<(u64, Box<dyn Any + Send>)>,
    last_serial: u64,
    gap: bool,
    failures: u32,
}

// SAFETY: D3D12 objects are free-threaded, and access is serialized by STATE.
unsafe impl Send for State {}

static STATE: Mutex<Option<State>> = Mutex::new(None);
static RESET_PENDING: AtomicBool = AtomicBool::new(true);

pub(super) fn invalidate() {
    RESET_PENDING.store(true, Relaxed);
}

impl State {
    fn new(host: &Host, made: Made) -> Result<Self, String> {
        let fence: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }
            .map_err(|e| format!("NR presentation fence: {e}"))?;
        let pass = Pass::new(&host.device)?;
        let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        let textures = Textures {
            proxy: texture(host, made.work, PROXY_FORMAT, uav, PROXY_REST)?,
            model: texture(host, made.work, PROXY_FORMAT, uav, OUTPUT_REST)?,
            resolved: Arc::new(HostTexture::own(
                texture(host, made.size, made.picture.store, uav, D3D12_RESOURCE_STATE_COMMON)?,
                D3D12_RESOURCE_STATE_COMMON.0 as u32,
            )),
        };
        Ok(Self {
            fence, pass, textures, made, sent: 0, lists: Vec::new(), feature: None,
            retiring: Vec::new(), last_serial: 0, gap: true, failures: 0,
        })
    }

    fn reap(&mut self) -> Option<u64> {
        let completed = unsafe { self.fence.GetCompletedValue() };
        if completed == u64::MAX {
            give_up("NR presentation fence reported device removal".into());
            return None;
        }
        self.retiring.retain(|(value, _)| *value > completed);
        Some(completed)
    }

    /// Run and retain by our private fence. On signal failure quarantine
    /// the whole static state and never record another NR list.
    fn run(&mut self, host: &Host, finished: u64, record: impl FnOnce(&ID3D12GraphicsCommandList)) -> bool {
        let index = if let Some(i) = self.lists.iter().position(|l| l.sent <= finished) {
            i
        } else {
            if self.lists.len() >= VIEW_RING as usize {
                return false;
            }
            let made = unsafe {
                (|| -> windows::core::Result<OwnList> {
                    let allocator: ID3D12CommandAllocator =
                        host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                    let list: ID3D12GraphicsCommandList = host.device.CreateCommandList(
                        0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None,
                    )?;
                    list.Close()?;
                    Ok(OwnList { allocator, list, sent: 0 })
                })()
            };
            match made {
                Ok(list) => self.lists.push(list),
                Err(e) => {
                    give_up(format!("NR presentation command list: {e}"));
                    return false;
                }
            }
            self.lists.len() - 1
        };
        let own = &mut self.lists[index];
        let recorded = unsafe {
            (|| -> windows::core::Result<()> {
                own.allocator.Reset()?;
                own.list.Reset(&own.allocator, None)?;
                record(&own.list);
                own.list.Close()
            })()
        };
        if let Err(e) = recorded {
            give_up(format!("NR presentation command list could not record: {e}"));
            return false;
        }
        let next = self.sent + 1;
        match host.run_own_over_picture(&own.list, &self.fence, next) {
            OwnRun::Submitted => {
                own.sent = next;
                self.sent = next;
                true
            }
            OwnRun::NotSubmitted(e) => {
                give_up(format!("NR presentation submission failed: {e}"));
                false
            }
            OwnRun::SignalFailed(e) => {
                own.sent = u64::MAX;
                self.sent = u64::MAX;
                give_up(format!("NR presentation signal failed: {e}"));
                false
            }
        }
    }

    fn keep(&mut self, value: Box<dyn Any + Send>) {
        self.retiring.push((self.sent, value));
    }
}

fn model_scale(value: Option<&str>) -> f32 {
    match value.map(str::trim) {
        Some("50" | "0.5") => 0.5,
        Some("100" | "1.0" | "1") => 1.0,
        _ => 0.75,
    }
}

fn requested_work_scale() -> f32 {
    static SCALE: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *SCALE.get_or_init(|| model_scale(std::env::var("LARP_NR_PRESENT_SCALE").ok().as_deref()))
}

fn scene_white() -> f32 {
    static WHITE: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *WHITE.get_or_init(|| {
        std::env::var("LARP_HDR_PAPER_WHITE").ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite()).unwrap_or(150.0).clamp(40.0, 1000.0)
    })
}

// The signed route is independently negotiated by the official NGX runtime.
// Never try the direct runtime or unspecified feature IDs on this route.
fn signed_nr_available(caps: super::Capabilities) -> bool {
    caps.available == Some(1)
        && !caps.needs_newer_driver.is_some_and(|v| v != 0)
        && caps.init_result != Some(0xBAD0_000Cu32 as i32)
}

fn create_signed_feature(state: &mut State, host: &Host, ngx: &Ngx, settings: &Settings, finished: u64) {
    let params = {
        let _held = crate::dlss::lock();
        let caps = query_capabilities(ngx);
        if !signed_nr_available(caps) {
            give_up("NR presentation: signed Blackwell NGX did not confirm Feature 18 support".into());
            return;
        }
        let mut params = std::ptr::null_mut();
        let result = unsafe { (ngx.allocate)(&mut params) };
        if !succeeded(result) || params.is_null() {
            give_up(format!("NR presentation signed parameter allocation failed ({})", result_text(result)));
            return;
        }
        let map = Map { params, layout: ngx.layout };
        let work = state.made.work;
        map.set_u32(c"Width", work[0]);
        map.set_u32(c"Height", work[1]);
        configure_creation(&map, work, settings);
        map.set_i32(c"FreeMemOnReleaseFeature", 1);
        params
    };
    let mut result = 0;
    let mut handle = std::ptr::null_mut();
    let ran = state.run(host, finished, |list| {
        let _held = crate::dlss::lock();
        result = unsafe { (ngx.create)(list.as_raw(), 18, params, &mut handle) };
    });
    // Keep resources even if a partially submitted list could not be fenced.
    state.feature = Some(Arc::new(Feature {
        handle: handle as usize,
        params: params as usize,
        output: state.made.work,
        backend: Backend::Signed,
        submitted: AtomicBool::new(ran),
        fresh: AtomicBool::new(true),
    }));
    state.gap = true;
    if !ran || !succeeded(result) || handle.is_null() {
        give_up(format!("NR presentation signed feature creation failed ({})", result_text(result)));
        return;
    }
    super::FEATURE.store(18, Relaxed);
    tracing::info!(
        picture = ?state.made.size, model = ?state.made.work, hdr10 = state.made.picture.hdr,
        "NR presentation: signed Blackwell Feature 18 created on private graphics list"
    );
}

fn create_feature(state: &mut State, host: &Host, ngx: &Ngx, settings: &Settings, finished: u64) {
    if super::signed_present_selected() {
        create_signed_feature(state, host, ngx, settings, finished);
        return;
    }
    let caps = {
        let _held = crate::dlss::lock();
        query_capabilities(ngx)
    };
    if !super::open_nr::eligible(settings, caps) {
        give_up("NR presentation experiment requires the existing eligible openNR direct route".into());
        return;
    }
    let session = match super::open_nr::session(ngx, host) {
        Ok(session) => session,
        Err(why) => {
            give_up(format!("NR presentation openNR: {why}"));
            return;
        }
    };
    let params = {
        let _held = crate::dlss::lock();
        let mut params = std::ptr::null_mut();
        let result = unsafe { (ngx.capability)(&mut params) };
        if !succeeded(result) || params.is_null() {
            give_up(format!("NR presentation parameter allocation failed ({})", result_text(result)));
            return;
        }
        let map = Map { params, layout: ngx.layout };
        if map.get_i32(c"DLSSNR.NeedsUpdatedDriver") != Some(0)
            || map.get_i32(c"DLSSNR.FeatureInitResult") == Some(0xBAD0_000Cu32 as i32)
        {
            unsafe { (ngx.destroy)(params) };
            give_up("NR presentation feature map does not confirm a current driver".into());
            return;
        }
        let work = state.made.work;
        // Same NR creation keys as the already tested direct runtime.
        map.set_u32(c"Width", work[0]);
        map.set_u32(c"Height", work[1]);
        configure_creation(&map, work, settings);
        map.set_i32(c"FreeMemOnReleaseFeature", 1);
        params
    };
    let mut result = 0;
    let mut handle = std::ptr::null_mut();
    let ran = state.run(host, finished, |list| {
        let _held = crate::dlss::lock();
        result = unsafe { session.create(list.as_raw(), params, &mut handle) };
    });
    // Even a partially created feature must be retained if submission or
    // signalling failed. This test's entire state lives for the process.
    let feature = Arc::new(Feature {
        handle: handle as usize,
        params: params as usize,
        output: state.made.work,
        backend: Backend::Direct(session),
        submitted: AtomicBool::new(ran),
        fresh: AtomicBool::new(true),
    });
    state.feature = Some(feature);
    state.gap = true;
    if !ran || !succeeded(result) || handle.is_null() {
        give_up(format!("NR presentation feature creation failed ({})", result_text(result)));
        return;
    }
    super::FEATURE.store(18, Relaxed);
    tracing::info!(
        picture = ?state.made.size, model = ?state.made.work, hdr10 = state.made.picture.hdr,
        "NR presentation: Feature 18 created on private graphics list"
    );
}

pub(crate) fn picture_for_present(
    host: &Host,
    shown: &HostTexture,
    size: [u32; 2],
    format: DXGI_FORMAT,
) -> Option<Arc<HostTexture>> {
    if !super::present_wanted() || !crate::dlss::on() {
        return None;
    }
    if !super::signed_present_selected() {
        if let Err(why) = super::open_nr::guard(host) {
            give_up(format!("NR presentation: {why}"));
            return None;
        }
    }
    let settings = super::settings()?;
    let ngx = crate::dlss::ngx()?;
    let mut slot = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(inputs) = crate::dlssfg::peek_for_nr() else {
        if let Some(state) = slot.as_mut() {
            state.gap = true;
        }
        return None;
    };
    // Reject duplicate or absent guides before creating/using temporal history.
    if inputs.serial == 0 {
        return None;
    }
    let desc = unsafe { shown.texture.GetDesc() };
    let hdr = crate::hdr::hdr_active();
    let kind = match picture(desc.Format, hdr).filter(|p| valid_surface(&desc, size, format, *p)) {
        Some(kind) => kind,
        None => {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::info!(format = desc.Format.0, hdr, ?size, "NR presentation: unsupported scene surface; showing original");
            }
            if let Some(state) = slot.as_mut() {
                state.gap = true;
            }
            return None;
        }
    };
    let work = work_size(size, requested_work_scale());
    let made = Made { size, work, picture: kind };
    if slot.is_none() {
        if !usable(&host.device, kind.view, false, false)
            || !usable(&host.device, kind.store, true, false)
            || !usable(&host.device, PROXY_FORMAT, true, true)
        {
            give_up("NR presentation format does not support the required views".into());
            return None;
        }
        match State::new(host, made) {
            Ok(state) => *slot = Some(state),
            Err(why) => {
                give_up(format!("NR presentation: {why}"));
                return None;
            }
        }
    }
    let state = slot.as_mut()?;
    let finished = state.reap()?;
    if state.made != made {
        state.gap = true;
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::info!("NR presentation: scene dimensions or format changed; showing original until original format returns (restart for new settings)");
        }
        return None;
    }
    if inputs.serial == state.last_serial {
        state.gap = true;
        return None;
    }
    // A missed submission breaks temporal continuity.
    let skipped = state.last_serial != 0 && inputs.serial != state.last_serial.wrapping_add(1);
    state.last_serial = inputs.serial;
    state.gap |= skipped || RESET_PENDING.swap(false, Relaxed);
    if state.feature.is_none() {
        create_feature(state, host, ngx, settings, finished);
        return None;
    }
    let feature = state.feature.as_ref()?.clone();
    if !feature.submitted.load(Relaxed) {
        return None;
    }
    // The very first evaluation waits for feature creation to complete.
    if feature.fresh.load(Relaxed) && finished < state.sent {
        state.gap = true;
        return None;
    }
    let next = state.sent + 1;
    if next.saturating_sub(u64::from(VIEW_RING)) > finished {
        state.gap = true;
        return None;
    }
    let textures = Textures {
        proxy: state.textures.proxy.clone(),
        model: state.textures.model.clone(),
        resolved: state.textures.resolved.clone(),
    };
    let pass = state.pass.clone();
    let frame = Frame {
        textures: &textures,
        inputs: &inputs,
        size: work,
        reset: inputs.reset || feature.fresh.load(Relaxed) || state.gap,
    };
    let constants = Constants {
        mode: 0,
        hdr: u32::from(kind.hdr),
        src_srgb: u32::from(kind.srgb_view),
        same_size: u32::from(work == size),
        src: size,
        work,
        white: scene_white(),
        max_ratio: MAX_RATIO,
        pad: [0.0; 2],
    };
    let view_slot = (next % u64::from(VIEW_RING)) as u32 * VIEWS_PER_FRAME;
    let (proxy, model, resolved) = (&textures.proxy, &textures.model, &textures.resolved.texture);
    let picture_view = Some((&shown.texture, kind.view));
    let mut result = None;
    let ran = state.run(host, finished, |list| {
        let (read, unread) = crate::barriers::bracket(shown, crate::barriers::ACCESS_SHADER_RESOURCE);
        unsafe {
            crate::barriers::record_textures(list, &read);
            list.ResourceBarrier(&[transition(proxy, PROXY_REST, OUTPUT_REST)]);
            pass.dispatch(list, view_slot, [picture_view, None, None], (proxy, PROXY_FORMAT), &constants, work);
            list.ResourceBarrier(&[transition(proxy, OUTPUT_REST, PROXY_REST)]);
        }
        let code = {
            let _held = crate::dlss::lock();
            let map = Map { params: feature.params as *mut Params, layout: ngx.layout };
            set_evaluation(&map, &frame, settings);
            match feature.backend {
                Backend::Direct(session) => unsafe {
                    session.evaluate(list.as_raw(), feature.handle as *const c_void, map.params)
                },
                Backend::Signed => unsafe {
                    (ngx.evaluate)(list.as_raw(), feature.handle as *const c_void, map.params, std::ptr::null())
                },
            }
        };
        result = Some(code);
        unsafe {
            if succeeded(code) {
                let read_back = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
                list.ResourceBarrier(&[
                    transition(model, OUTPUT_REST, read_back),
                    transition(resolved, D3D12_RESOURCE_STATE_COMMON, OUTPUT_REST),
                ]);
                pass.dispatch(list, view_slot + 4,
                    [picture_view, Some((proxy, PROXY_FORMAT)), Some((model, PROXY_FORMAT))],
                    (resolved, kind.store), &Constants { mode: 1, ..constants }, size);
                list.ResourceBarrier(&[
                    transition(model, read_back, OUTPUT_REST),
                    transition(resolved, OUTPUT_REST, D3D12_RESOURCE_STATE_COMMON),
                ]);
            }
            crate::barriers::record_textures(list, &unread);
        }
    });
    let output = if ran && result.is_some_and(succeeded) {
        feature.fresh.store(false, Relaxed);
        state.failures = 0;
        state.gap = false;
        if super::RUNS.fetch_add(1, Relaxed) == 0 {
            tracing::info!(
                picture = ?size, model = ?work, format = format.0, hdr10 = hdr,
                depth = ?inputs.render, motion_vectors = ?inputs.vectors_size,
                "NR presentation: first frame evaluated and resolved"
            );
        }
        Some(textures.resolved.clone())
    } else {
        state.gap = true;
        state.failures += 1;
        if state.failures == 1 {
            tracing::warn!(?result, "NR presentation evaluation did not complete; showing original");
        }
        if state.failures >= 8 {
            give_up("NR presentation: eight consecutive failures".into());
        }
        None
    };
    // Includes failure after submission; the sentinel fence never retires
    // these resources after a failed signal.
    state.keep(Box::new((inputs.hold, inputs.depth, inputs.vectors, shown.texture.clone(), textures)));
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_presentation_requires_native_feature_support() {
        use super::super::Capabilities;
        let supported = Capabilities { available: Some(1), needs_newer_driver: Some(0), init_result: Some(1), latewarp_available: false };
        assert!(signed_nr_available(supported));
        assert!(!signed_nr_available(Capabilities { available: Some(0), ..supported }));
        assert!(!signed_nr_available(Capabilities { available: None, ..supported }));
        assert!(!signed_nr_available(Capabilities { needs_newer_driver: Some(1), ..supported }));
        assert!(!signed_nr_available(Capabilities { init_result: Some(0xBAD0_000Cu32 as i32), ..supported }));
    }

    #[test]
    fn native_scale_defaults_to_the_tested_model_size() {
        assert_eq!(model_scale(None), 0.75);
        assert_eq!(model_scale(Some("50")), 0.5);
        assert_eq!(model_scale(Some("75")), 0.75);
        assert_eq!(model_scale(Some("100")), 1.0);
        assert_eq!(model_scale(Some("bad")), 0.75);
    }

    #[test]
    fn work_size_is_even_at_reduced_scale() {
        assert_eq!(work_size([5120, 1440], 0.5), [2560, 720]);
        assert_eq!(work_size([5120, 1440], 0.75), [3840, 1080]);
        assert_eq!(work_size([5120, 1440], 1.0), [5120, 1440]);
        assert_eq!(work_size([65, 65], 0.5), [64, 64]);
    }

    #[test]
    fn only_supported_display_formats() {
        assert!(picture(DXGI_FORMAT_R10G10B10A2_UNORM, true).unwrap().hdr);
        assert!(picture(DXGI_FORMAT_R8G8B8A8_UNORM, true).is_none());
        assert!(!picture(DXGI_FORMAT_R8G8B8A8_UNORM, false).unwrap().hdr);
        assert!(picture(DXGI_FORMAT_R16G16B16A16_FLOAT, false).is_none());
    }
}
