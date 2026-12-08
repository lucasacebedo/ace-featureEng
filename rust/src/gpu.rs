#[derive(Debug, Clone)]
pub struct GpuInfo {
    pub name: String,
    pub backend: String,
    pub device_type: String,
}

#[cfg(feature = "gpu")]
pub fn discover_gpu() -> Result<GpuInfo, String> {
    use wgpu::{DeviceType, Instance, InstanceDescriptor, PowerPreference, RequestAdapterOptions};

    pollster::block_on(async {
        let instance = Instance::new(&InstanceDescriptor::new_without_display_handle());
        let adapter = instance
            .request_adapter(&RequestAdapterOptions {
                power_preference: PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
            .map_err(|error| format!("No usable GPU adapter: {error}"))?;
        let info = adapter.get_info();
        if info.device_type == DeviceType::Cpu {
            return Err("Only a CPU graphics adapter was discovered.".to_string());
        }
        Ok(GpuInfo {
            name: info.name,
            backend: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
        })
    })
}

#[cfg(not(feature = "gpu"))]
pub fn discover_gpu() -> Result<GpuInfo, String> {
    Err("GPU support is not compiled in this wheel; Rust CPU fallback is active".to_string())
}
