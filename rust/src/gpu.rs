use std::borrow::Cow;
use std::sync::mpsc;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

#[derive(Debug, Clone)]
pub struct GpuInfo {
    pub name: String,
    pub backend: String,
    pub device_type: String,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    rows: u32,
    cols: u32,
    specs: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuSpec {
    op: u32,
    left: u32,
    right: u32,
    _pad: u32,
}

fn instance() -> wgpu::Instance {
    wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle())
}

async fn adapter() -> Result<wgpu::Adapter, String> {
    instance()
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        })
        .await
        .map_err(|error| format!("No usable GPU adapter: {error}"))
}

pub fn discover_gpu() -> Result<GpuInfo, String> {
    pollster::block_on(async {
        let adapter = adapter().await?;
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            return Err("Only a CPU graphics adapter was discovered.".to_string());
        }
        Ok(GpuInfo { name: info.name, backend: format!("{:?}", info.backend), device_type: format!("{:?}", info.device_type) })
    })
}

pub fn transform_dense(
    data: &[f32],
    rows: usize,
    cols: usize,
    specs: &[(u32, u32, u32)],
) -> Result<Vec<f32>, String> {
    pollster::block_on(transform_dense_async(data, rows, cols, specs))
}

async fn transform_dense_async(
    data: &[f32], rows: usize, cols: usize, specs: &[(u32, u32, u32)]
) -> Result<Vec<f32>, String> {
    if rows == 0 || specs.is_empty() { return Ok(Vec::new()); }
    if data.len() != rows.checked_mul(cols).ok_or("GPU input dimensions overflow")? {
        return Err("GPU input length does not match shape".to_string());
    }
    let instance = instance();
    let adapter = instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }).await.map_err(|e| format!("No usable GPU adapter: {e}"))?;
    if adapter.get_info().device_type == wgpu::DeviceType::Cpu {
        return Err("GPU execution rejected a CPU graphics adapter.".to_string());
    }
    let (device, queue) = adapter.request_device(&wgpu::DeviceDescriptor { label: Some("ace-feature-eng-device"), ..Default::default() })
        .await.map_err(|e| format!("Failed to create GPU device: {e}"))?;

    let rows_u32 = u32::try_from(rows).map_err(|_| "Too many rows for GPU")?;
    let cols_u32 = u32::try_from(cols).map_err(|_| "Too many columns for GPU")?;
    let specs_u32 = u32::try_from(specs.len()).map_err(|_| "Too many specs for GPU")?;
    let output_len = rows.checked_mul(specs.len()).ok_or("GPU output size overflow")?;
    let output_bytes = u64::try_from(output_len.checked_mul(std::mem::size_of::<f32>()).ok_or("GPU output bytes overflow")?).map_err(|_| "GPU output too large")?;

    let input = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("ace-feature-eng-input"), contents: bytemuck::cast_slice(data), usage: wgpu::BufferUsages::STORAGE });
    let gpu_specs: Vec<GpuSpec> = specs.iter().map(|&(op,left,right)| GpuSpec { op, left, right, _pad:0 }).collect();
    let spec_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("ace-feature-eng-specs"), contents: bytemuck::cast_slice(&gpu_specs), usage: wgpu::BufferUsages::STORAGE });
    let params = Params { rows: rows_u32, cols: cols_u32, specs: specs_u32, _pad:0 };
    let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("ace-feature-eng-params"), contents: bytemuck::bytes_of(&params), usage: wgpu::BufferUsages::UNIFORM });
    let output = device.create_buffer(&wgpu::BufferDescriptor { label: Some("ace-feature-eng-output"), size: output_bytes, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation:false });
    let staging = device.create_buffer(&wgpu::BufferDescriptor { label: Some("ace-feature-eng-staging"), size: output_bytes, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation:false });
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("ace-feature-eng-shader"), source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!("transform.wgsl"))) });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("ace-feature-eng-pipeline"), layout:None, module:&shader, entry_point:Some("main"), compilation_options:Default::default(), cache:None });
    let layout = pipeline.get_bind_group_layout(0);
    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor { label:Some("ace-feature-eng-bind"), layout:&layout, entries:&[
        wgpu::BindGroupEntry{binding:0,resource:input.as_entire_binding()},
        wgpu::BindGroupEntry{binding:1,resource:spec_buffer.as_entire_binding()},
        wgpu::BindGroupEntry{binding:2,resource:output.as_entire_binding()},
        wgpu::BindGroupEntry{binding:3,resource:params_buffer.as_entire_binding()},
    ]});
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor{label:Some("ace-feature-eng-encoder")});
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor{label:Some("ace-feature-eng-pass"), timestamp_writes:None});
        pass.set_pipeline(&pipeline); pass.set_bind_group(0,&bind,&[]);
        let workgroups = u32::try_from(output_len).map_err(|_| "GPU output exceeds u32 index range")?.div_ceil(256);
        pass.dispatch_workgroups(workgroups,1,1);
    }
    encoder.copy_buffer_to_buffer(&output,0,&staging,0,output_bytes);
    queue.submit([encoder.finish()]);
    let slice = staging.slice(..);
    let (tx,rx)=mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| { let _=tx.send(r); });
    device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| format!("GPU poll failed: {e}"))?;
    rx.recv().map_err(|e| format!("GPU callback failed: {e}"))?.map_err(|e| format!("GPU map failed: {e}"))?;
    let mapped=slice.get_mapped_range().map_err(|e| format!("GPU mapped range failed: {e}"))?;
    let result=bytemuck::cast_slice::<u8,f32>(&mapped).to_vec();
    drop(mapped); staging.unmap(); Ok(result)
}
