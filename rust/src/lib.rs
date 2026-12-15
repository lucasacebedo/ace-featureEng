mod arrow_exec;
mod cardinality;
mod cpu;
mod gpu;
mod grammar;
mod reservoir;
mod schema;
mod state;
mod temporal;
mod types;

use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3_arrow::{PyRecordBatchReader, PyTable};

use types::{AutoConfig, SemanticRole};

#[pyfunction]
fn native_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[pyfunction]
fn gpu_info() -> (bool, String, String, String) {
    match gpu::discover_gpu() {
        Ok(info) => (true, info.name, info.backend, info.device_type),
        Err(error) => (false, String::new(), String::new(), error),
    }
}

#[pyfunction]
fn infer_role(name: &str, unique_count: usize, is_numeric: bool) -> String {
    schema::infer_role(name, unique_count, is_numeric)
        .as_str()
        .to_string()
}

#[pyfunction]
fn resolve_auto_config(rows: usize, cols: usize) -> PyResult<String> {
    serde_json::to_string(&AutoConfig::resolve(rows, cols))
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

#[pyfunction]
fn plan_feature_specs(
    names: Vec<String>,
    roles: Vec<String>,
    unique_counts: Vec<usize>,
    rows: usize,
) -> PyResult<String> {
    if names.len() != roles.len() || names.len() != unique_counts.len() {
        return Err(PyValueError::new_err(
            "names, roles, and unique_counts must have equal length",
        ));
    }
    let resolved_roles: Vec<SemanticRole> =
        roles.iter().map(|role| SemanticRole::parse(role)).collect();
    let cfg = AutoConfig::resolve(rows, names.len());
    let specs = grammar::plan(&names, &resolved_roles, &unique_counts, &cfg);
    serde_json::to_string(&specs).map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

#[pyfunction]
fn sufficient_stats_cpu(py: Python<'_>, x: PyReadonlyArray2<'_, f64>) -> PyResult<String> {
    let shape = x.shape();
    let rows = shape[0];
    let cols = shape[1];
    let view = x.as_array();
    let summary = if let Some(data) = view.as_slice() {
        // Zero-copy fast path for ordinary C-contiguous matrices.
        state::summarize(data, rows, cols)
    } else {
        let owned = view.as_standard_layout().into_owned();
        let data = owned
            .as_slice()
            .ok_or_else(|| PyValueError::new_err("failed to obtain standard contiguous buffer"))?;
        py.detach(|| state::summarize(data, rows, cols))
    };
    serde_json::to_string(&summary).map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

#[pyfunction]
fn feature_stats_cpu(
    py: Python<'_>,
    x: PyReadonlyArray2<'_, f64>,
    specs_json: &str,
) -> PyResult<String> {
    let shape = x.shape();
    let rows = shape[0];
    let cols = shape[1];
    let specs: Vec<types::FeatureSpec> = serde_json::from_str(specs_json)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let view = x.as_array();
    let summary = if let Some(data) = view.as_slice() {
        state::summarize_features(data, rows, cols, &specs)
    } else {
        let owned = view.as_standard_layout().into_owned();
        let data = owned
            .as_slice()
            .ok_or_else(|| PyValueError::new_err("failed to obtain standard contiguous buffer"))?;
        py.detach(|| state::summarize_features(data, rows, cols, &specs))
    };
    serde_json::to_string(&summary).map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

#[pyfunction]
#[pyo3(signature = (rows, capacity = 16384, seed = 20261215))]
fn uniform_sample_indices<'py>(
    py: Python<'py>,
    rows: u64,
    capacity: usize,
    seed: u64,
) -> Bound<'py, PyArray1<u64>> {
    reservoir::uniform_sample_indices(rows, capacity, seed).into_pyarray(py)
}

#[pyfunction]
#[pyo3(signature = (x, capacity = 16384, row_offset = 0, seed = 20261215))]
fn priority_reservoir_cpu<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    capacity: usize,
    row_offset: u64,
    seed: u64,
) -> PyResult<(
    Bound<'py, PyArray1<u64>>,
    Bound<'py, PyArray2<f32>>,
)> {
    let shape = x.shape();
    let rows = shape[0];
    let cols = shape[1];
    let view = x.as_array();
    let result = if let Some(data) = view.as_slice() {
        reservoir::from_matrix(data, rows, cols, capacity, row_offset, seed)
    } else {
        let owned = view.as_standard_layout().into_owned();
        let data = owned
            .as_slice()
            .ok_or_else(|| PyValueError::new_err("failed to obtain standard contiguous buffer"))?;
        py.detach(|| reservoir::from_matrix(data, rows, cols, capacity, row_offset, seed))
    };
    let values = numpy::ndarray::Array2::from_shape_vec(
        (result.priorities.len(), result.columns),
        result.values,
    )
    .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    Ok((
        result.priorities.into_pyarray(py),
        values.into_pyarray(py),
    ))
}

#[pyfunction]
#[pyo3(signature = (
    left_priorities,
    left_values,
    right_priorities,
    right_values,
    capacity = 16384
))]
fn merge_priority_reservoir<'py>(
    py: Python<'py>,
    left_priorities: PyReadonlyArray1<'py, u64>,
    left_values: PyReadonlyArray2<'py, f32>,
    right_priorities: PyReadonlyArray1<'py, u64>,
    right_values: PyReadonlyArray2<'py, f32>,
    capacity: usize,
) -> PyResult<(
    Bound<'py, PyArray1<u64>>,
    Bound<'py, PyArray2<f32>>,
)> {
    let left_shape = left_values.shape();
    let right_shape = right_values.shape();
    if left_shape[1] != right_shape[1] {
        return Err(PyValueError::new_err(
            "reservoir value matrices must have the same column count",
        ));
    }
    let columns = left_shape[1];
    let left_owned = left_values.as_array().as_standard_layout().into_owned();
    let right_owned = right_values.as_array().as_standard_layout().into_owned();
    let result = reservoir::merge(
        left_priorities.as_slice()?,
        left_owned
            .as_slice()
            .ok_or_else(|| PyValueError::new_err("left reservoir is not contiguous"))?,
        right_priorities.as_slice()?,
        right_owned
            .as_slice()
            .ok_or_else(|| PyValueError::new_err("right reservoir is not contiguous"))?,
        columns,
        capacity,
    )
    .map_err(PyValueError::new_err)?;
    let values = numpy::ndarray::Array2::from_shape_vec(
        (result.priorities.len(), result.columns),
        result.values,
    )
    .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    Ok((
        result.priorities.into_pyarray(py),
        values.into_pyarray(py),
    ))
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
    // Borrow ordinary C-contiguous NumPy buffers without copying. Only
    // normalize Fortran-contiguous or arbitrarily strided views.
    let view = x.as_array();
    let specs: Vec<types::FeatureSpec> = serde_json::from_str(specs_json)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let result = if let Some(data) = view.as_slice() {
        // Keep the GIL while borrowing Python-owned memory. Rayon still uses
        // native worker threads, and this avoids an unsafe concurrent mutation
        // window through another Python alias.
        cpu::transform(data, rows, cols, &specs)
    } else {
        let owned = view.as_standard_layout().into_owned();
        let data = owned
            .as_slice()
            .ok_or_else(|| PyValueError::new_err("failed to obtain standard contiguous buffer"))?;
        py.detach(|| cpu::transform(data, rows, cols, &specs))
    };
    let array = numpy::ndarray::Array2::from_shape_vec((rows, specs.len()), result)
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    Ok(array.into_pyarray(py))
}

#[pyfunction]
fn transform_temporal_cpu<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    groups_json: &str,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let shape = x.shape();
    let rows = shape[0];
    let cols = shape[1];
    // Same zero-copy C-layout fast path as transform_cpu.
    let view = x.as_array();
    let groups: Vec<temporal::TemporalGroupSpec> = serde_json::from_str(groups_json)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let output_width = groups.len() * temporal::TEMPORAL_METRIC_COUNT;
    let result = if let Some(data) = view.as_slice() {
        // Borrowed NumPy memory remains protected by the GIL.
        temporal::transform(data, rows, cols, &groups)
    } else {
        let owned = view.as_standard_layout().into_owned();
        let data = owned
            .as_slice()
            .ok_or_else(|| PyValueError::new_err("failed to obtain standard contiguous buffer"))?;
        py.detach(|| temporal::transform(data, rows, cols, &groups))
    };
    let array = numpy::ndarray::Array2::from_shape_vec((rows, output_width), result)
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    Ok(array.into_pyarray(py))
}

#[pyfunction]
fn transform_arrow<'py>(
    py: Python<'py>,
    table: PyTable,
    recipe_json: &str,
) -> PyResult<Bound<'py, PyAny>> {
    arrow_exec::transform_arrow(py, table, recipe_json)
}

#[pyfunction]
#[pyo3(signature = (table, names_json = "[]"))]
fn sufficient_stats_arrow(table: PyTable, names_json: &str) -> PyResult<String> {
    arrow_exec::sufficient_stats_arrow(table, names_json)
}

#[pyfunction]
fn feature_stats_arrow(table: PyTable, recipe_json: &str) -> PyResult<String> {
    arrow_exec::feature_stats_arrow(table, recipe_json)
}
#[pyfunction]
fn feature_stats_arrow_stream(
    reader: PyRecordBatchReader,
    recipe_json: &str,
) -> PyResult<String> {
    arrow_exec::feature_stats_arrow_stream(reader, recipe_json)
}

#[pyfunction]
fn merge_sufficient_stats(left_json: &str, right_json: &str) -> PyResult<String> {
    let left: state::MatrixSketch = serde_json::from_str(left_json)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let right: state::MatrixSketch = serde_json::from_str(right_json)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let merged = state::merge(&left, &right).map_err(PyValueError::new_err)?;
    serde_json::to_string(&merged).map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

#[pyfunction]
fn parquet_info(path: &str) -> PyResult<String> {
    arrow_exec::parquet_info(path)
}

#[pyfunction]
#[pyo3(signature = (path, recipe_json, sample_rows = 2048))]
fn calibrate_parquet(path: &str, recipe_json: &str, sample_rows: usize) -> PyResult<String> {
    arrow_exec::calibrate_parquet(path, recipe_json, sample_rows)
}

#[pyfunction]
#[pyo3(signature = (input_path, output_path, recipe_json, batch_rows = 32768))]
fn transform_parquet_to_file(
    input_path: &str,
    output_path: &str,
    recipe_json: &str,
    batch_rows: usize,
) -> PyResult<String> {
    arrow_exec::transform_parquet_to_file(input_path, output_path, recipe_json, batch_rows)
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(native_version, module)?)?;
    module.add_function(wrap_pyfunction!(gpu_info, module)?)?;
    module.add_function(wrap_pyfunction!(infer_role, module)?)?;
    module.add_function(wrap_pyfunction!(resolve_auto_config, module)?)?;
    module.add_function(wrap_pyfunction!(plan_feature_specs, module)?)?;
    module.add_function(wrap_pyfunction!(sufficient_stats_cpu, module)?)?;
    module.add_function(wrap_pyfunction!(feature_stats_cpu, module)?)?;
    module.add_function(wrap_pyfunction!(uniform_sample_indices, module)?)?;
    module.add_function(wrap_pyfunction!(priority_reservoir_cpu, module)?)?;
    module.add_function(wrap_pyfunction!(merge_priority_reservoir, module)?)?;
    module.add_function(wrap_pyfunction!(transform_cpu, module)?)?;
    module.add_function(wrap_pyfunction!(transform_temporal_cpu, module)?)?;
    module.add_function(wrap_pyfunction!(transform_arrow, module)?)?;
    module.add_function(wrap_pyfunction!(sufficient_stats_arrow, module)?)?;
    module.add_function(wrap_pyfunction!(feature_stats_arrow, module)?)?;
    module.add_function(wrap_pyfunction!(feature_stats_arrow_stream, module)?)?;
    module.add_function(wrap_pyfunction!(merge_sufficient_stats, module)?)?;
    module.add_function(wrap_pyfunction!(parquet_info, module)?)?;
    module.add_function(wrap_pyfunction!(calibrate_parquet, module)?)?;
    module.add_function(wrap_pyfunction!(transform_parquet_to_file, module)?)?;
    Ok(())
}
