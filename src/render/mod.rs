//! GPU drawing of the tray: every film filled exactly with stencil-and-cover,
//! anti-aliased by multisampling, into an offscreen texture that the window
//! shows through egui (and that the headless runner saves as a PNG). The
//! samples are resolved with a filter a little wider than a pixel, so that
//! stripes combed thinner than a pixel show as steady faint lines rather
//! than dots that crawl as the paint moves.
//!
//! Each film's fill carries its pigment's grain and any pinholes, both drawn
//! through the surface's material map so they ride with the paint, and a
//! darker rim just inside its edge where pigment gathers. The live view adds
//! a faint sheen of light on the water, worked into every fill in float.

pub mod headless;

use crate::sim::contour::signed_area;
use crate::sim::geom::{Rect, V2};
use crate::sim::{Simulation, TRAY_H, TRAY_W};
use bytemuck::{Pod, Zeroable};
use eframe::wgpu;
use eframe::wgpu::util::DeviceExt;

/// Points per stencil fan chunk; must match `CHUNK` in `fill.wgsl`.
const CHUNK: usize = 64;
/// Linear RGB of the table around the tray.
pub const TABLE: [f32; 3] = [0.035, 0.032, 0.03];
/// Linear RGB of the tray rim.
pub const RIM: [f32; 3] = [0.16, 0.11, 0.07];
/// Width of the rim drawn around the tray, cm.
const RIM_W: f32 = 0.6;
/// Width of the darker edge inside each film, cm (never under ~1 pixel).
const EDGE_W: f32 = 0.05;
/// How strongly that edge shows.
const EDGE: f32 = 0.8;
/// How much thicker the pigment lies in grain clumps and at the edge.
const DENSE: f32 = 1.8;
/// Where pigment piles up it also packs tighter and shades itself, which
/// darkens even an opaque paint that extra thickness alone would not change.
const SHADE: f32 = 0.82;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct RegionGpu {
    start: u32,
    n: u32,
    chunks: u32,
    /// +1 when the inside lies to the left of the outline's direction.
    orient: f32,
    colour: [f32; 4],
    /// Colour where the pigment lies thicker: grain clumps and the edge.
    dense: [f32; 4],
    bbox: [f32; 4],
    /// Grain strength, pinhole amount, edge strength, unused.
    look: [f32; 4],
}

impl RegionGpu {
    fn rect(r: Rect, colour: [f32; 3]) -> Self {
        RegionGpu { colour: [colour[0], colour[1], colour[2], 1.0], bbox: [r.min.x, r.min.y, r.max.x, r.max.y], ..Default::default() }
    }
}

/// Everything the GPU needs to draw one picture of the surface.
#[derive(Default)]
pub struct Scene {
    pub points: Vec<V2>,
    /// `[rim, bath, films...]`, films in painter's order.
    pub regions: Vec<RegionGpu>,
    /// Bounding boxes of the films, for culling.
    pub boxes: Vec<Rect>,
    /// The surface's material map (empty while the surface is at rest).
    pub material: Vec<V2>,
    /// Its nodes across and down, and their spacing in cm.
    pub material_dims: [u32; 2],
    pub material_h: f32,
    /// Light on the water: for the live bath, not for prints.
    pub sheen: bool,
}

impl Scene {
    /// Packs the simulation's films. `base` is what the films are seen
    /// against: the bath, or paper for a print.
    pub fn build(&mut self, sim: &Simulation, base: [f32; 3]) {
        self.points.clear();
        self.regions.clear();
        self.boxes.clear();
        self.material.clear();
        self.sheen = false;
        let m = &sim.material;
        self.material_dims = [m.nx as u32, m.ny as u32];
        self.material_h = m.h;
        if !m.is_fresh() {
            self.material.extend_from_slice(&m.pts);
        }
        let tray = Rect::new(V2::ZERO, V2::new(TRAY_W, TRAY_H));
        self.regions.push(RegionGpu::rect(tray.expand(RIM_W), RIM));
        self.regions.push(RegionGpu::rect(tray, base));
        for r in &sim.regions {
            let pts = &r.contour.pts;
            if pts.len() < 3 {
                continue;
            }
            let n = pts.len();
            let colour = r.colour(base);
            let dense = r.colour_at(base, DENSE).map(|c| c * SHADE);
            let pigment = &r.paint.pigment;
            let mut g = RegionGpu::rect(r.contour.bbox, colour);
            g.start = self.points.len() as u32;
            g.n = n as u32;
            g.chunks = n.div_ceil(CHUNK) as u32;
            g.orient = if signed_area(pts) >= 0.0 { 1.0 } else { -1.0 };
            g.dense = [dense[0], dense[1], dense[2], 1.0];
            let edge = if pigment.is_clear() { 0.0 } else { EDGE };
            g.look = [pigment.granulation, r.pinholes(), edge, 0.0];
            self.points.extend_from_slice(pts);
            self.regions.push(g);
            self.boxes.push(r.contour.bbox);
        }
    }

    /// The films in painter's order: outline (tray cm) and linear RGB.
    pub fn films(&self) -> impl Iterator<Item = (&[V2], [f32; 3])> {
        self.regions.iter().skip(2).map(|g| {
            let (s, n) = (g.start as usize, g.n as usize);
            (&self.points[s..s + n], [g.colour[0], g.colour[1], g.colour[2]])
        })
    }
}

/// Where the camera looks: tray centimetres to pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    /// Tray point at the centre of the picture, cm.
    pub center: V2,
    /// Pixels per centimetre.
    pub scale: f32,
    /// Picture size in pixels.
    pub size: [u32; 2],
    /// Left-right mirror (a lifted print is the mirror image of the bath).
    pub mirror: bool,
}

impl Camera {
    /// Fits the whole tray with a margin.
    pub fn fit(size: [u32; 2], margin_px: f32) -> Self {
        let w = (size[0] as f32 - 2.0 * margin_px).max(1.0);
        let h = (size[1] as f32 - 2.0 * margin_px).max(1.0);
        let scale = (w / TRAY_W).min(h / TRAY_H);
        Camera { center: V2::new(0.5 * TRAY_W, 0.5 * TRAY_H), scale, size, mirror: false }
    }

    fn xform(&self) -> [f32; 4] {
        let sx = 2.0 * self.scale / self.size[0].max(1) as f32 * if self.mirror { -1.0 } else { 1.0 };
        let sy = -2.0 * self.scale / self.size[1].max(1) as f32;
        [sx, sy, -self.center.x * sx, -self.center.y * sy]
    }

    /// Tray point under pixel `px` (origin at the picture's top-left).
    pub fn to_tray(self, px: V2) -> V2 {
        let sx = if self.mirror { -1.0 } else { 1.0 };
        let half = V2::new(0.5 * self.size[0] as f32, 0.5 * self.size[1] as f32);
        let d = (px - half) / self.scale;
        V2::new(self.center.x + sx * d.x, self.center.y + d.y)
    }

    /// Pixel position of tray point `p`.
    pub fn to_px(self, p: V2) -> V2 {
        let sx = if self.mirror { -1.0 } else { 1.0 };
        let half = V2::new(0.5 * self.size[0] as f32, 0.5 * self.size[1] as f32);
        let d = p - self.center;
        V2::new(half.x + sx * d.x * self.scale, half.y + d.y * self.scale)
    }

    /// The part of the tray in view, cm.
    pub fn visible(&self) -> Rect {
        let half = V2::new(0.5 * self.size[0] as f32, 0.5 * self.size[1] as f32) / self.scale;
        Rect::new(self.center - half, self.center + half)
    }
}

/// An offscreen picture: a multisampled colour and stencil buffer resolved
/// into an RGBA8 texture. The texture stores sRGB bytes: it is drawn through
/// an sRGB view (so blending and resolve happen in linear light) and read
/// through a plain view (egui and PNG files expect encoded bytes).
pub struct Target {
    pub size: [u32; 2],
    pub texture: wgpu::Texture,
    /// Plain (non-sRGB) view of the resolved picture.
    pub view: wgpu::TextureView,
    srgb_view: wgpu::TextureView,
    msaa_view: Option<wgpu::TextureView>,
    stencil_view: wgpu::TextureView,
}

pub const OUT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const DRAW_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
const STENCIL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Stencil8;

impl Target {
    pub fn new(device: &wgpu::Device, size: [u32; 2], msaa: Msaa) -> Self {
        let samples = msaa.samples;
        let extent = wgpu::Extent3d { width: size[0].max(1), height: size[1].max(1), depth_or_array_layers: 1 };
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("tray picture"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: OUT_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[DRAW_FORMAT],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let srgb_view = texture.create_view(&wgpu::TextureViewDescriptor { format: Some(DRAW_FORMAT), ..Default::default() });
        let msaa_view = (samples > 1).then(|| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("tray msaa"),
                    size: extent,
                    mip_level_count: 1,
                    sample_count: samples,
                    dimension: wgpu::TextureDimension::D2,
                    format: DRAW_FORMAT,
                    usage: if msaa.wide {
                        // Read by the resolve pass.
                        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING
                    } else {
                        wgpu::TextureUsages::RENDER_ATTACHMENT
                    },
                    view_formats: &[],
                })
                .create_view(&wgpu::TextureViewDescriptor::default())
        });
        let stencil_view = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("tray stencil"),
                size: extent,
                mip_level_count: 1,
                sample_count: samples,
                dimension: wgpu::TextureDimension::D2,
                format: STENCIL_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor::default());
        Target { size, texture, view, srgb_view, msaa_view, stencil_view }
    }
}

/// The device feature that unlocks sample counts other than 1 and 4.
pub const MORE_SAMPLES: wgpu::Features = wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES;

/// Asks for [`MORE_SAMPLES`] when the adapter has it.
pub fn wanted_features(adapter: &wgpu::Adapter) -> wgpu::Features {
    adapter.features() & MORE_SAMPLES
}

/// How a picture is anti-aliased.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Msaa {
    /// Samples per pixel.
    pub samples: u32,
    /// Whether the samples go through the wide filter of `resolve.wgsl`
    /// rather than being averaged pixel by pixel.
    pub wide: bool,
}

/// The most samples (up to 8) usable for both attachments, filtered wide
/// unless the adapter is a software rasterizer: that runs on the CPU, where
/// the filter's nine-pixel gather costs more than it is worth and takes the
/// cores the simulation needs.
pub fn pick_msaa(adapter: &wgpu::Adapter, device: &wgpu::Device) -> Msaa {
    let samples = pick_samples(adapter, device);
    Msaa { samples, wide: samples > 1 && adapter.get_info().device_type != wgpu::DeviceType::Cpu }
}

fn pick_samples(adapter: &wgpu::Adapter, device: &wgpu::Device) -> u32 {
    let flags = |f: wgpu::TextureFormat| {
        if device.features().contains(MORE_SAMPLES) {
            adapter.get_texture_format_features(f).flags
        } else {
            f.guaranteed_format_features(device.features()).flags
        }
    };
    let (c, s) = (flags(DRAW_FORMAT), flags(STENCIL_FORMAT));
    [8, 4, 2].into_iter().find(|&n| c.sample_count_supported(n) && s.sample_count_supported(n)).unwrap_or(1)
}

/// The standard sample positions of an `n`-sample pixel (D3D, Vulkan and
/// Metal agree on them), in sixteenths of a pixel from its centre, y down.
fn sample_positions(n: u32) -> &'static [[i8; 2]] {
    match n {
        2 => &[[4, 4], [-4, -4]],
        4 => &[[-2, -6], [6, -2], [-6, 2], [2, 6]],
        8 => &[[1, -3], [-1, 3], [5, 1], [-3, -5], [-5, 5], [-7, -1], [3, 7], [7, -7]],
        16 => &[
            [1, 1],
            [-1, -3],
            [-3, 2],
            [4, -1],
            [-5, -2],
            [2, 5],
            [5, 3],
            [3, -5],
            [-2, 6],
            [0, -7],
            [-4, -6],
            [-6, 4],
            [-8, 0],
            [7, -4],
            [6, 7],
            [-7, -8],
        ],
        _ => &[[0, 0]],
    }
}

/// The resolve filter's weight at offset `(x, y)` pixels from a pixel's centre.
fn resolve_filter(x: f32, y: f32) -> f32 {
    let g = |d: f32| (-d * d / (2.0 * RESOLVE_SIGMA * RESOLVE_SIGMA)).exp();
    g(x) * g(y)
}

/// Width (standard deviation) of the resolve filter, pixels.
const RESOLVE_SIGMA: f32 = 0.42;

/// Weights for `resolve.wgsl`: `filter` at every sample of the 3x3 pixels
/// around a pixel, normalised to sum to one.
fn resolve_weights(samples: u32, filter: impl Fn(f32, f32) -> f32) -> [[f32; 4]; 36] {
    let pos = sample_positions(samples);
    let mut w = Vec::with_capacity(9 * pos.len());
    for dy in -1..=1 {
        for dx in -1..=1 {
            for p in pos {
                w.push(filter(dx as f32 + p[0] as f32 / 16.0, dy as f32 + p[1] as f32 / 16.0));
            }
        }
    }
    let sum: f32 = w.iter().sum();
    let mut out = [[0.0; 4]; 36];
    for (i, v) in w.iter().enumerate() {
        out[i / 4][i % 4] = v / sum;
    }
    out
}

pub struct TrayRenderer {
    pub msaa: Msaa,
    stencil_pipe: wgpu::RenderPipeline,
    /// Fills a film and clears its stencil.
    cover_pipe: wgpu::RenderPipeline,
    /// Fills a film and keeps its stencil for the edge.
    cover_keep_pipe: wgpu::RenderPipeline,
    edge_pipe: wgpu::RenderPipeline,
    clear_pipe: wgpu::RenderPipeline,
    plain_pipe: wgpu::RenderPipeline,
    /// Filters the samples into pixels (none unless [`Msaa::wide`]).
    resolve_pipe: Option<wgpu::RenderPipeline>,
    resolve_layout: wgpu::BindGroupLayout,
    resolve_weights: wgpu::Buffer,
    layout: wgpu::BindGroupLayout,
    uniform: wgpu::Buffer,
    points: wgpu::Buffer,
    regions: wgpu::Buffer,
    material: wgpu::Buffer,
    bind: wgpu::BindGroup,
    /// Uploaded films, in painter's order.
    films: Vec<FilmDraw>,
    /// Material map: nodes across and down (0 while at rest) and spacing, cm.
    material_dims: [u32; 2],
    material_h: f32,
    sheen: bool,
}

struct FilmDraw {
    bbox: Rect,
    /// Stencil fan vertices.
    fan: u32,
    /// Edge vertices (0 when the film has no edge).
    edge: u32,
}

/// The shader's per-picture constants: camera, material map and look.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ViewGpu {
    xform: [f32; 4],
    /// Nodes across, nodes down, node spacing (cm), unused.
    mat: [f32; 4],
    /// Pixels per cm, sheen strength, edge width (cm), unused.
    look: [f32; 4],
}

fn storage_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn make_buffer(device: &wgpu::Device, label: &str, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.max(256), usage, mapped_at_creation: false })
}

impl TrayRenderer {
    pub fn new(device: &wgpu::Device, msaa: Msaa) -> Self {
        let samples = msaa.samples;
        let shader = device.create_shader_module(wgpu::include_wgsl!("fill.wgsl"));
        let both = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tray layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: both,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage_entry(1, wgpu::ShaderStages::VERTEX),
                storage_entry(2, both),
                storage_entry(3, wgpu::ShaderStages::FRAGMENT),
            ],
        });
        let pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tray pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        struct Stencil {
            compare: wgpu::CompareFunction,
            pass_op: wgpu::StencilOperation,
            read_mask: u32,
            write_mask: u32,
        }
        let pipeline = |label: &str, vs: &str, fs: &str, writes: wgpu::ColorWrites, blend: Option<wgpu::BlendState>, st: Stencil| {
            let face = wgpu::StencilFaceState {
                compare: st.compare,
                fail_op: wgpu::StencilOperation::Keep,
                depth_fail_op: wgpu::StencilOperation::Keep,
                pass_op: st.pass_op,
            };
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipe_layout),
                vertex: wgpu::VertexState { module: &shader, entry_point: Some(vs), compilation_options: Default::default(), buffers: &[] },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: STENCIL_FORMAT,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    stencil: wgpu::StencilState { front: face, back: face, read_mask: st.read_mask, write_mask: st.write_mask },
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState { count: samples, mask: !0, alpha_to_coverage_enabled: false },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format: DRAW_FORMAT, blend, write_mask: writes })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        use wgpu::{ColorWrites as W, CompareFunction as C, StencilOperation as S};
        let blend = Some(wgpu::BlendState::ALPHA_BLENDING);
        let st = |compare, pass_op, read_mask, write_mask| Stencil { compare, pass_op, read_mask, write_mask };
        // Bit 0 of the stencil is the film's even-odd cover; bit 1 marks
        // samples its edge has already darkened, so overlapping edge quads
        // darken each sample once.
        let stencil_pipe = pipeline("film stencil", "vs_stencil", "fs_stencil", W::empty(), None, st(C::Always, S::Invert, 0xff, 0x01));
        let cover_pipe = pipeline("film cover", "vs_cover", "fs_cover", W::ALL, None, st(C::NotEqual, S::Zero, 0xff, 0xff));
        let cover_keep_pipe = pipeline("film cover, kept", "vs_cover", "fs_cover", W::ALL, None, st(C::NotEqual, S::Keep, 0xff, 0x00));
        let edge_pipe = pipeline("film edge", "vs_edge", "fs_edge", W::ALL, blend, st(C::Equal, S::Invert, 0x03, 0x02));
        let clear_pipe = pipeline("film clear", "vs_cover", "fs_flat", W::empty(), None, st(C::Always, S::Zero, 0xff, 0xff));
        let plain_pipe = pipeline("plain rect", "vs_cover", "fs_flat", W::ALL, None, st(C::Always, S::Keep, 0xff, 0x00));

        let resolve_shader = device.create_shader_module(wgpu::include_wgsl!("resolve.wgsl"));
        let resolve_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("resolve layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: true,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let resolve_pipe = msaa.wide.then(|| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("resolve pipeline layout"),
                bind_group_layouts: &[Some(&resolve_layout)],
                immediate_size: 0,
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("resolve"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &resolve_shader,
                    entry_point: Some("vs_full"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &resolve_shader,
                    entry_point: Some("fs_resolve"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format: DRAW_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL })],
                }),
                multiview_mask: None,
                cache: None,
            })
        });
        let weights = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("resolve weights"),
            contents: bytemuck::cast_slice(&resolve_weights(samples, resolve_filter)),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let uniform = make_buffer(
            device,
            "tray view",
            std::mem::size_of::<ViewGpu>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let points = make_buffer(device, "film points", 1 << 16, storage);
        let regions = make_buffer(device, "film records", 1 << 14, storage);
        let material = make_buffer(device, "material map", 256, storage);
        let bind = Self::bind(device, &layout, [&uniform, &points, &regions, &material]);
        TrayRenderer {
            msaa,
            stencil_pipe,
            cover_pipe,
            cover_keep_pipe,
            edge_pipe,
            clear_pipe,
            plain_pipe,
            resolve_pipe,
            resolve_layout,
            resolve_weights: weights,
            layout,
            uniform,
            points,
            regions,
            material,
            bind,
            films: Vec::new(),
            material_dims: [0, 0],
            material_h: 1.0,
            sheen: false,
        }
    }

    fn bind(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, buffers: [&wgpu::Buffer; 4]) -> wgpu::BindGroup {
        let entries: Vec<wgpu::BindGroupEntry> =
            buffers.iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect();
        device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("tray bind"), layout, entries: &entries })
    }

    /// Sends a scene to the GPU, growing the buffers if needed.
    pub fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, scene: &Scene) {
        let pts: &[u8] = bytemuck::cast_slice(&scene.points);
        let regs: &[u8] = bytemuck::cast_slice(&scene.regions);
        let mat: &[u8] = bytemuck::cast_slice(&scene.material);
        let mut rebind = false;
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let mut fit = |buf: &mut wgpu::Buffer, label: &str, len: usize| {
            if len as u64 > buf.size() {
                *buf = make_buffer(device, label, (len as u64 * 3 / 2).next_power_of_two(), storage);
                rebind = true;
            }
        };
        fit(&mut self.points, "film points", pts.len());
        fit(&mut self.regions, "film records", regs.len());
        fit(&mut self.material, "material map", mat.len());
        if rebind {
            self.bind = Self::bind(device, &self.layout, [&self.uniform, &self.points, &self.regions, &self.material]);
        }
        if !pts.is_empty() {
            queue.write_buffer(&self.points, 0, pts);
        }
        queue.write_buffer(&self.regions, 0, regs);
        let dims = scene.material_dims;
        let mapped = !mat.is_empty() && scene.material.len() == dims[0] as usize * dims[1] as usize;
        if mapped {
            queue.write_buffer(&self.material, 0, mat);
        }
        self.material_dims = if mapped { dims } else { [0, 0] };
        self.material_h = scene.material_h;
        self.sheen = scene.sheen;
        self.films.clear();
        self.films.extend(scene.boxes.iter().zip(&scene.regions[2..]).map(|(&bbox, g)| FilmDraw {
            bbox,
            fan: 3 * (g.n + g.chunks),
            edge: if g.look[2] > 0.0 { 6 * g.n } else { 0 },
        }));
    }

    /// Draws the uploaded scene into `target` and submits the work.
    pub fn render(&self, device: &wgpu::Device, queue: &wgpu::Queue, target: &Target, camera: &Camera) {
        let d = self.material_dims;
        let view = ViewGpu {
            xform: camera.xform(),
            mat: [d[0] as f32, d[1] as f32, self.material_h, 0.0],
            look: [camera.scale, if self.sheen { 1.0 } else { 0.0 }, EDGE_W, 0.0],
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&view));
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("tray") });
        {
            let (view, resolve_target) = match (&target.msaa_view, &self.resolve_pipe) {
                // Filtered by the resolve pass below.
                (Some(msaa), Some(_)) => (msaa, None),
                (Some(msaa), None) => (msaa, Some(&target.srgb_view)),
                (None, _) => (&target.srgb_view, None),
            };
            let t = TABLE;
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("tray pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r: t[0] as f64, g: t[1] as f64, b: t[2] as f64, a: 1.0 }),
                        store: if resolve_target.is_some() { wgpu::StoreOp::Discard } else { wgpu::StoreOp::Store },
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &target.stencil_view,
                    depth_ops: None,
                    stencil_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0), store: wgpu::StoreOp::Discard }),
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &self.bind, &[]);
            pass.set_stencil_reference(0);
            // Rim, then the bath.
            pass.set_pipeline(&self.plain_pipe);
            pass.draw(0..6, 0..2);
            let visible = camera.visible().expand(0.01);
            for (i, f) in self.films.iter().enumerate() {
                if !f.bbox.overlaps(&visible) {
                    continue;
                }
                let inst = (i + 2) as u32;
                pass.set_pipeline(&self.stencil_pipe);
                pass.draw(0..f.fan, inst..inst + 1);
                if f.edge == 0 {
                    pass.set_pipeline(&self.cover_pipe);
                    pass.draw(0..6, inst..inst + 1);
                    continue;
                }
                // Fill, darken the edge where the film's stencil is set, then
                // clear the stencil for the next film.
                pass.set_pipeline(&self.cover_keep_pipe);
                pass.draw(0..6, inst..inst + 1);
                pass.set_stencil_reference(1);
                pass.set_pipeline(&self.edge_pipe);
                pass.draw(0..f.edge, inst..inst + 1);
                pass.set_stencil_reference(0);
                pass.set_pipeline(&self.clear_pipe);
                pass.draw(0..6, inst..inst + 1);
            }
        }
        if let (Some(msaa), Some(pipe)) = (&target.msaa_view, &self.resolve_pipe) {
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("resolve bind"),
                layout: &self.resolve_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(msaa) },
                    wgpu::BindGroupEntry { binding: 1, resource: self.resolve_weights.as_entire_binding() },
                ],
            });
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("resolve pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target.srgb_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &bind, &[]);
            pass.draw(0..3, 0..1);
        }
        queue.submit(Some(encoder.finish()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(n: u32, filter: impl Fn(f32, f32) -> f32) -> Vec<f32> {
        resolve_weights(n, filter).iter().flatten().copied().collect()
    }

    #[test]
    fn resolve_weights_sum_to_one() {
        for n in [1, 2, 4, 8, 16] {
            let w = flat(n, resolve_filter);
            let used = 9 * sample_positions(n).len();
            assert!((w[..used].iter().sum::<f32>() - 1.0).abs() < 1e-5, "{n} samples");
            assert!(w[used..].iter().all(|&v| v == 0.0), "{n} samples");
        }
    }

    #[test]
    fn a_pixel_sized_box_is_the_plain_average() {
        // Only the pixel's own samples, equally weighted: the standard resolve.
        let w = flat(8, |x, y| if x.abs() < 0.5 && y.abs() < 0.5 { 1.0 } else { 0.0 });
        for (i, v) in w.iter().enumerate() {
            let own = (4 * 8..5 * 8).contains(&i);
            assert_eq!(*v, if own { 0.125 } else { 0.0 }, "weight {i}");
        }
    }

    #[test]
    fn resolve_does_not_shift_the_picture() {
        for n in [2, 4, 8, 16] {
            let pos = sample_positions(n);
            let w = flat(n, resolve_filter);
            let mut c = V2::ZERO;
            let mut k = 0;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    for p in pos {
                        c += V2::new(dx as f32 + p[0] as f32 / 16.0, dy as f32 + p[1] as f32 / 16.0) * w[k];
                        k += 1;
                    }
                }
            }
            assert!(c.len() < 0.01, "{n} samples: centre of weight at {c:?}");
        }
    }
}
