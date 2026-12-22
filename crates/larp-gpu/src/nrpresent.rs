//! Present-stage DLSS 5 neural rendering on the title's final picture.
//!
//! Adapted from the present-stage NR design used in my custom build (Deepy,
//! based on Funk v1.8.0) and Vodka (GPL-3.0-or-later), itself based on work
//! by bangforyourbuck-sudo, somacoder, Git-Uzair, morphberry, Giuseppe
//! Barchetta and Jx275.
//!
//! Runs on the title's final presented picture (HDR10 PQ BT.2020 or SDR),
//! after the title's tone mapping/grade, before frame generation and present.
//! The model sees an 8-bit sRGB proxy (hue-preserving shoulder, reversible
//! ratio composite) and its change is applied back to the HDR10/SDR picture.
//! This mirrors the proven present-stage NR path (Vodka / my custom build) instead of
//! feeding the pre-tonemap scene-linear FidelityFX output.

use std::mem::size_of;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use crate::barriers::{
    ACCESS_SHADER_RESOURCE, LAYOUT_COMMON, around, around_uav, bracket, record_textures,
};
use crate::dlss::{Map, Ngx, Params, succeeded};
use crate::host::{Host, HostList};
use crate::resource::HostTexture;

const SHADER: &str = include_str!("nrpresent.hlsl");
const PROXY_FORMAT: DXGI_FORMAT = DXGI_FORMAT_R8G8B8A8_UNORM;
const MAX_RATIO: f32 = 2.0;
const FIRST: [u32; 6] = [0; 6];
const VIEWS_PER_FRAME: u32 = 8;
const VIEW_RING: u32 = 16;
const RING: usize = 4;
const CONSTANT_WORDS: u32 = (size_of::<Constants>() / 4) as u32;

static OFF: AtomicBool = AtomicBool::new(false);
static DIRECT_FRESH: AtomicBool = AtomicBool::new(false);
static EVALUATED: AtomicU64 = AtomicU64::new(0);
static NEXT_VIEW: AtomicU64 = AtomicU64::new(0);
static LAST_SERIAL: AtomicU64 = AtomicU64::new(0);

/// Whether present-stage neural rendering is enabled for this run.
pub(crate) fn asked() -> bool {
    crate::nr::on() && !OFF.load(Relaxed)
}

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

const _: () = assert!(CONSTANT_WORDS == 12);

#[derive(Clone, Copy, Debug, PartialEq)]
struct Picture {
    hdr: bool,
    view: DXGI_FORMAT,
    srgb_view: bool,
    store: DXGI_FORMAT,
}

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
    Some(Picture { hdr, view: DXGI_FORMAT(view), srgb_view, store: DXGI_FORMAT(store) })
}

fn valid_surface(desc: &D3D12_RESOURCE_DESC, size: [u32; 2], format: DXGI_FORMAT, kind: Picture) -> bool {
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

fn scale_or_one(v: f32) -> f32 {
    if v == 0.0 { 1.0 } else { v }
}

struct Pass {
    device: ID3D12Device,
    root: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
}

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
        let code = crate::host::compile(SHADER, windows::core::s!("main"), windows::core::s!("cs_5_1"))
            .map_err(|e| format!("its shader did not compile ({e})"))?;
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        unsafe {
            let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)
                .map_err(|e| format!("its root signature was refused ({e})"))?;
            let blob = blob.ok_or("no root signature blob")?;
            let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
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
                Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
            },
        };
        unsafe {
            for (at, view) in read.iter().enumerate() {
                let at = cpu(at as u32);
                match view {
                    Some((resource, format)) => {
                        self.device.CreateShaderResourceView(*resource, Some(&srv(*format)), at)
                    }
                    None => self.device.CreateShaderResourceView(
                        None::<&ID3D12Resource>,
                        Some(&srv(PROXY_FORMAT)),
                        at,
                    ),
                }
            }
            let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: target.1,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 },
                },
            };
            self.device.CreateUnorderedAccessView(target.0, None::<&ID3D12Resource>, Some(&uav), cpu(3));
            list.SetDescriptorHeaps(&[Some(self.views.clone())]);
            list.SetComputeRootSignature(&self.root);
            list.SetPipelineState(&self.pipeline);
            list.SetComputeRoot32BitConstants(0, CONSTANT_WORDS, std::ptr::from_ref(constants).cast(), 0);
            list.SetComputeRootDescriptorTable(
                1,
                D3D12_GPU_DESCRIPTOR_HANDLE { ptr: self.gpu + u64::from(slot * self.step) },
            );
            list.Dispatch(groups_of[0].div_ceil(8), groups_of[1].div_ceil(8), 1);
        }
    }
}

static PASS: OnceLock<Option<Pass>> = OnceLock::new();

fn pass(device: &ID3D12Device) -> Option<&'static Pass> {
    PASS.get_or_init(|| match Pass::new(device) {
        Ok(p) => Some(p),
        Err(e) => {
            tracing::warn!("DLSS 5 neural rendering (present): pass unavailable ({e})");
            OFF.store(true, Relaxed);
            None
        }
    })
    .as_ref()
}

fn make_texture(host: &Host, [width, height]: [u32; 2], format: DXGI_FORMAT) -> Option<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(width),
        Height: height,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut made: Option<ID3D12Resource> = None;
    let result = unsafe {
        host.device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut made,
        )
    };
    match (result, made) {
        (Ok(()), Some(t)) => {
            crate::hostmem::committed(crate::hostmem::Pool::Sharpen, &heap, &t);
            Some(t)
        }
        _ => None,
    }
}

struct Textures {
    proxy: ID3D12Resource,
    model: ID3D12Resource,
    resolved: Arc<HostTexture>,
    resolved_raw: ID3D12Resource,
    size: [u32; 2],
    format: DXGI_FORMAT,
    hdr: bool,
    srgb: bool,
}

static RINGS: Mutex<Vec<Option<Textures>>> = Mutex::new(Vec::new());
struct FeatureSlot { feature: crate::nr::Feature, style: u32, preset: u32 }
static FEATURE: Mutex<Option<FeatureSlot>> = Mutex::new(None);
static LAST_TUNING: Mutex<Option<crate::nr::PresentTuning>> = Mutex::new(None);

fn textures_for(host: &Host, slot: usize, size: [u32; 2], format: DXGI_FORMAT, kind: Picture) -> Option<(ID3D12Resource, ID3D12Resource, Arc<HostTexture>, ID3D12Resource)> {
    let mut rings = RINGS.lock().unwrap_or_else(|e| e.into_inner());
    if rings.len() < RING {
        rings.resize_with(RING, || None);
    }
    let reuse = rings[slot].as_ref().is_some_and(|t| {
        t.size == size && t.format == format && t.hdr == kind.hdr && t.srgb == kind.srgb_view
    });
    if !reuse {
        if let Some(old) = rings[slot].take() {
            crate::host::retire(old.proxy);
            crate::host::retire(old.model);
            crate::host::retire(old.resolved_raw);
            crate::host::retire(old.resolved);
        }
        let proxy = make_texture(host, size, PROXY_FORMAT)?;
        let model = make_texture(host, size, PROXY_FORMAT)?;
        let resolved_raw = make_texture(host, size, kind.store)?;
        let resolved = Arc::new(HostTexture::own(
            resolved_raw.clone(),
            D3D12_RESOURCE_STATE_COMMON.0 as u32,
        ));
        rings[slot] = Some(Textures {
            proxy,
            model,
            resolved,
            resolved_raw,
            size,
            format,
            hdr: kind.hdr,
            srgb: kind.srgb_view,
        });
    }
    let t = rings[slot].as_ref()?;
    Some((t.proxy.clone(), t.model.clone(), t.resolved.clone(), t.resolved_raw.clone()))
}

fn set_common(map: &Map, t: &crate::nr::PresentTuning, inputs: &crate::dlssfg::NrInputs, size: [u32; 2], reset: bool) {
    map.set_resource(c"DLSSNR.MVec", inputs.vectors.as_raw());
    map.set_resource(c"DLSSNR.Depth", inputs.depth.as_raw());
    for (name, [x, y, w, h]) in [
        ("Color", [0, 0, size[0], size[1]]),
        ("Output", [0, 0, size[0], size[1]]),
        ("MVec", [0, 0, inputs.vectors_size[0], inputs.vectors_size[1]]),
        ("Depth", [0, 0, inputs.render[0], inputs.render[1]]),
    ] {
        let key = |part: &str| std::ffi::CString::new(format!("DLSSNR.{name}Subrect{part}")).unwrap_or_default();
        map.set_u32(&key("BaseX"), x);
        map.set_u32(&key("BaseY"), y);
        map.set_u32(&key("Width"), w);
        map.set_u32(&key("Height"), h);
    }
    map.set_f32(c"DLSSNR.MVecScaleX", scale_or_one(inputs.vectors_scale[0]));
    map.set_f32(c"DLSSNR.MVecScaleY", scale_or_one(inputs.vectors_scale[1]));
    map.set_u32(c"DLSSNR.Width", size[0]);
    map.set_u32(c"DLSSNR.Height", size[1]);
    map.set_u32(c"DLSSNR.Reset", u32::from(reset));
    map.set_u32(c"DLSSNR.DepthInverted", u32::from(inputs.depth_inverted));
    map.set_u32(c"DLSSNR.Enabled", 1);
    map.set_f32(c"DLSSNR.Intensity", t.intensity);
    map.set_f32(c"DLSSNR.LocalStructureStrength", t.local_structure);
    map.set_f32(c"DLSSNR.LocalToneStrength", t.local_tone);
    map.set_f32(c"DLSSNR.SkinStructureStrength", t.skin_structure);
    map.set_u32(c"DLSSNR.Style", t.style);
    map.set_u32(c"DLSSNR.UseAutoMask", u32::from(t.auto_mask));
}

/// Records the present-stage NR passes on `list` for `shown` and returns the
/// resolved HDR10/SDR picture, or None when NR is off/unavailable.
pub(crate) fn present(
    host: &Host,
    list: &HostList,
    shown: &HostTexture,
    size: [u32; 2],
    format: DXGI_FORMAT,
    slot_hint: usize,
) -> Option<Arc<HostTexture>> {
    if !asked() {
        return None;
    }
    let ngx: &'static Ngx = crate::dlss::ngx()?;
    // Only successful evaluations advance this serial. A skipped frame
    // must break temporal history even when the next guides are valid.
    let inputs = crate::dlssfg::peek_for_nr(LAST_SERIAL.load(Relaxed))?;
    let tuning = crate::nr::present_tuning()?;
    if crate::nr::direct_blocked(host) {
        return None;
    }
    // SAFETY: live resource.
    let desc = unsafe { shown.texture.GetDesc() };
    let kind = picture(desc.Format, crate::hdr::hdr_active())?;
    if !valid_surface(&desc, size, format, kind) {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::info!(
                format = desc.Format.0,
                size = format_args!("{}x{}", size[0], size[1]),
                hdr = crate::hdr::hdr_active(),
                "DLSS 5 neural rendering (present): picture format not handled; NR skipped"
            );
        }
        return None;
    }
    let pass = pass(&host.device)?;
    let slot = slot_hint % RING;
    let (proxy, model, resolved, resolved_raw) = textures_for(host, slot, size, format, kind)?;

    let mut feat_guard = FEATURE.lock().unwrap_or_else(|e| e.into_inner());
    let remake = feat_guard.as_ref().is_none_or(|f| {
        f.feature.output != size || f.style != tuning.style || f.preset != tuning.preset
    });
    if remake {
        let made = crate::nr::make_present_feature(ngx, host, list.list.as_raw(), size);
        let Some(made) = made else {
            OFF.store(true, Relaxed);
            return None;
        };
        let slot = FeatureSlot { feature: made, style: tuning.style, preset: tuning.preset };
        if let Some(old) = feat_guard.replace(slot) {
            crate::host::retire(old.feature);
        }
        // openNR records creation on this list: evaluate from the next
        // present, after it has been submitted.
        if feat_guard.as_ref().is_some_and(|f| f.feature.direct()) {
            DIRECT_FRESH.store(true, Relaxed);
            return None;
        }
    }
    let slot = feat_guard.as_ref()?;
    let map = Map { params: slot.feature.params as *mut Params, layout: ngx.layout };
    let first = EVALUATED.load(Relaxed) == 0 || remake || DIRECT_FRESH.swap(false, Relaxed);
    let mut tuning_changed = false;
    {
        let mut last = LAST_TUNING.lock().unwrap_or_else(|e| e.into_inner());
        if *last != Some(tuning) {
            tuning_changed = last.is_some();
            *last = Some(tuning);
        }
    }
    set_common(&map, &tuning, &inputs, size, inputs.reset || first || tuning_changed);

    let [proxy_uav, proxy_common] = around_uav(&proxy);
    let [proxy_read, proxy_restore] = around(&proxy, FIRST, LAYOUT_COMMON, ACCESS_SHADER_RESOURCE);
    let [model_uav, model_common] = around_uav(&model);
    let [model_read, model_restore] = around(&model, FIRST, LAYOUT_COMMON, ACCESS_SHADER_RESOURCE);
    let [resolved_uav, resolved_common] = around_uav(&resolved_raw);
    let (read, unread) = bracket(shown, ACCESS_SHADER_RESOURCE);

    let white = f32::from_bits(crate::tonemap::constants()[crate::tonemap::Field::GameNits as usize]).max(80.0);
    let base = Constants {
        mode: 0,
        hdr: u32::from(kind.hdr),
        src_srgb: u32::from(kind.srgb_view),
        same_size: 1,
        src: size,
        work: size,
        white,
        max_ratio: MAX_RATIO,
        pad: [0.0; 2],
    };
    let view_slot = ((NEXT_VIEW.fetch_add(1, Relaxed) % u64::from(VIEW_RING)) as u32) * VIEWS_PER_FRAME;

    record_textures(&list.list, &read);
    record_textures(&list.list, &[proxy_uav]);
    unsafe {
        pass.dispatch(
            &list.list,
            view_slot,
            [Some((&shown.texture, kind.view)), None, None],
            (&proxy, PROXY_FORMAT),
            &base,
            size,
        );
    }
    record_textures(&list.list, &[proxy_common, proxy_read, model_uav]);
    let result = {
        let _held = crate::dlss::lock();
        map.set_resource(c"DLSSNR.Color", proxy.as_raw());
        map.set_resource(c"DLSSNR.Output", model.as_raw());
        // SAFETY: open list, live feature and map under NGX lock.
        list.foreign(|| unsafe { slot.feature.evaluate(ngx, list.list.as_raw()) })
    };
    record_textures(&list.list, &[model_common, model_read, resolved_uav]);
    if succeeded(result) {
        let resolve = Constants { mode: 1, ..base };
        unsafe {
            pass.dispatch(
                &list.list,
                view_slot + 4,
                [
                    Some((&shown.texture, kind.view)),
                    Some((&proxy, PROXY_FORMAT)),
                    Some((&model, PROXY_FORMAT)),
                ],
                (&resolved_raw, kind.store),
                &resolve,
                size,
            );
        }
        record_textures(&list.list, &[resolved_common, model_restore, proxy_restore]);
        record_textures(&list.list, &unread);
        list.hold(inputs.hold);
        list.hold(Box::new(proxy.clone()));
        list.hold(Box::new(model.clone()));
        LAST_SERIAL.store(inputs.serial, Relaxed);
        let n = EVALUATED.fetch_add(1, Relaxed);
        if n == 0 {
            tracing::info!(
                picture = format_args!("{}x{} format {}", size[0], size[1], format.0),
                hdr10 = kind.hdr,
                depth = format_args!("{}x{}", inputs.render[0], inputs.render[1]),
                mvec = format_args!("{}x{}", inputs.vectors_size[0], inputs.vectors_size[1]),
                ?tuning,
                "DLSS 5 neural rendering (present): first frame evaluated"
            );
        }
        Some(resolved)
    } else {
        record_textures(&list.list, &[model_restore, proxy_restore]);
        record_textures(&list.list, &unread);
        OFF.store(true, Relaxed);
        tracing::warn!(
            result = format_args!("{result:#x}"),
            "DLSS 5 neural rendering (present): evaluation failed; NR off for this run"
        );
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_layout_matches_the_shader() {
        assert_eq!(size_of::<Constants>(), CONSTANT_WORDS as usize * 4);
    }

    #[test]
    fn picture_formats_cover_hdr10_and_sdr() {
        let hdr = picture(DXGI_FORMAT_R10G10B10A2_UNORM, true).expect("HDR10");
        assert!(hdr.hdr && !hdr.srgb_view);
        assert_eq!((hdr.view.0, hdr.store.0), (24, 24));
        assert!(picture(DXGI_FORMAT_R8G8B8A8_UNORM, true).is_none());
        let sdr = picture(DXGI_FORMAT_R8G8B8A8_UNORM, false).expect("SDR");
        assert_eq!((sdr.view.0, sdr.store.0, sdr.srgb_view), (28, 28, false));
        let srgb = picture(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, false).expect("sRGB");
        assert_eq!((srgb.view.0, srgb.store.0, srgb.srgb_view), (29, 28, true));
    }
}
