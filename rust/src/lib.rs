mod cardinality;
mod cpu;
mod gpu;
mod grammar;
mod schema;
mod types;

use numpy::{IntoPyArray, PyArray2, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use types::{AutoConfig, SemanticRole};

#[pyfunction]
fn native_version() -> &'static str { env!("CARGO_PKG_VERSION") }

#[pyfunction]
fn gpu_info() -> (bool, String, String, String) {
    match gpu::discover_gpu() {
        Ok(info) => (true, info.name, info.backend, info.device_type),
        Err(error) => (false, String::new(), String::new(), error),
    }
}

#[pyfunction]
fn infer_role(name: &str, unique_count: usize, is_numeric: bool) -> String {
    schema::infer_role(name, unique_count, is_numeric).as_str().to_string()
}

#[pyfunction]
fn resolve_auto_config(rows: usize, cols: usize) -> PyResult<String> {
    serde_json::to_string(&AutoConfig::resolve(rows, cols)).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[pyfunction]
fn plan_feature_specs(
    names: Vec<String>,
    roles: Vec<String>,
    unique_counts: Vec<usize>,
    rows: usize,
) -> PyResult<String> {
    if names.len() != roles.len() || names.len() != unique_counts.len() {
        return Err(PyValueError::new_err("names, roles, and unique_counts must have equal length"));
    }
    let resolved_roles: Vec<SemanticRole> = roles.iter().map(|r| SemanticRole::from_str(r)).collect();
    let cfg = AutoConfig::resolve(rows, names.len());
    let specs = grammar::plan(&names, &resolved_roles, &unique_counts, &cfg);
    serde_json::to_string(&specs).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[pyfunction]
fn transform_cpu<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    specs_json: &str,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let shape = x.shape();
    let rows = shape[0];
    let cols = shape[1];
    let owned = x.as_array().to_owned();
    let data = owned.as_slice().ok_or_else(|| PyValueError::new_err("X could not be made contiguous"))?;
    let specs: Vec<types::FeatureSpec> = serde_json::from_str(specs_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let result = py.detach(|| cpu::transform(data, rows, cols, &specs));
    let array = numpy::ndarray::Array2::from_shape_vec((rows, specs.len()), result).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(array.into_pyarray(py))
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(native_version, module)?)?;
    module.add_function(wrap_pyfunction!(gpu_info, module)?)?;
    module.add_function(wrap_pyfunction!(infer_role, module)?)?;
    module.add_function(wrap_pyfunction!(resolve_auto_config, module)?)?;
    module.add_function(wrap_pyfunction!(plan_feature_specs, module)?)?;
    module.add_function(wrap_pyfunction!(transform_cpu, module)?)?;
    Ok(())
}
