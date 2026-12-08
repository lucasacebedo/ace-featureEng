struct Params {
    rows: u32,
    cols: u32,
    specs: u32,
    _pad: u32,
};

struct Spec {
    op: u32,
    left: u32,
    right: u32,
    _pad: u32,
};

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> specs: array<Spec>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

fn safe_ratio(a: f32, b: f32) -> f32 {
    if abs(b) <= 1e-12 { return bitcast<f32>(0x7fc00000u); }
    return a / b;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let idx = id.x;
    let total = params.rows * params.specs;
    if idx >= total { return; }
    let row = idx / params.specs;
    let spec_id = idx % params.specs;
    let spec = specs[spec_id];
    let a = x[row * params.cols + spec.left];
    let b = x[row * params.cols + spec.right];
    var y = a;
    if spec.op == 0u { y = safe_ratio(a, b); }
    else if spec.op == 1u { y = a - b; }
    else if spec.op == 2u { y = a * b; }
    else if spec.op == 3u { y = sign(a) * log(1.0 + abs(a)); }
    out[idx] = y;
}
