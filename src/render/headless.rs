//! Rendering without a window: the same renderer on a surfaceless device,
//! read back to the CPU for PNG files.

use super::{Camera, Scene, Target, TrayRenderer};
use eframe::wgpu;

pub struct Headless {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub renderer: TrayRenderer,
}

impl Headless {
    pub fn new() -> Result<Self, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .map_err(|e| format!("no GPU adapter: {e}"))?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("headless"),
            required_features: super::wanted_features(&adapter),
            required_limits: wgpu::Limits::default().using_resolution(adapter.limits()),
            ..Default::default()
        }))
        .map_err(|e| format!("no GPU device: {e}"))?;
        let renderer = TrayRenderer::new(&device, super::pick_msaa(&adapter, &device));
        Ok(Headless { device, queue, renderer })
    }

    /// Draws `scene` with `camera` and returns the picture as RGBA8 (sRGB).
    pub fn draw(&mut self, scene: &Scene, camera: &Camera) -> Result<image::RgbaImage, String> {
        let [w, h] = camera.size;
        let target = Target::new(&self.device, camera.size, self.renderer.msaa);
        self.renderer.upload(&self.device, &self.queue, scene);
        self.renderer.render(&self.device, &self.queue, &target, camera);
        read_back(&self.device, &self.queue, &target.texture, w, h)
    }
}

/// Copies an RGBA8 texture to the CPU.
pub fn read_back(device: &wgpu::Device, queue: &wgpu::Queue, texture: &wgpu::Texture, w: u32, h: u32) -> Result<image::RgbaImage, String> {
    let row = (w * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("read back"),
        size: row as u64 * h as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("read back") });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo { texture, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) },
        },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    queue.submit(Some(encoder.finish()));
    let (tx, rx) = std::sync::mpsc::channel();
    buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| format!("GPU wait failed: {e}"))?;
    rx.recv().map_err(|e| e.to_string())?.map_err(|e| format!("map failed: {e}"))?;
    let data = buffer.slice(..).get_mapped_range().map_err(|e| format!("map failed: {e:?}"))?;
    let mut out = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h as usize {
        let s = y * row as usize;
        out.extend_from_slice(&data[s..s + (w * 4) as usize]);
    }
    drop(data);
    buffer.unmap();
    image::RgbaImage::from_raw(w, h, out).ok_or_else(|| "bad image size".into())
}
