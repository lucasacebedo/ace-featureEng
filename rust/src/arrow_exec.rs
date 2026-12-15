use std::fs::{File, remove_file, rename};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use arrow_array::{
    Array, ArrayRef, BooleanArray, Float32Array, Float64Array, Int8Array, Int16Array, Int32Array,
    Int64Array, RecordBatch, RecordBatchReader, StringArray, UInt8Array, UInt16Array, UInt32Array,
    UInt64Array,
};
use arrow_cast::cast;
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::{ArrowWriter, ProjectionMask};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3_arrow::{PyRecordBatchReader, PyTable};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::cpu;
use crate::state::{MatrixSketch, NumericSketch};
use crate::temporal::{self, TemporalGroupSpec};
use crate::types::FeatureSpec;

const FNV_OFFSET: u64 = 0xcbf29ce484222325;
const FNV_PRIME: u64 = 0x100000001b3;
const CODE_MASK: u64 = (1_u64 << 52) - 1;

#[derive(Debug, Deserialize)]
struct RecipePayload {
    expected_names: Vec<String>,
    specs: Vec<FeatureSpec>,
    groups: Vec<TemporalGroupSpec>,
    selected_temporal: Vec<usize>,
    generated_names: Vec<String>,
    keep_original: bool,
}

#[derive(Debug, Serialize)]
pub struct ParquetInfo {
    pub rows: usize,
    pub columns: usize,
    pub names: Vec<String>,
    pub file_bytes: u64,
}

#[derive(Debug, Serialize)]
pub struct ParquetTransformStats {
    pub rows: usize,
    pub input_features: usize,
    pub generated_features: usize,
    pub batch_rows: usize,
    pub elapsed_seconds: f64,
    pub output_bytes: u64,
}

#[derive(Debug, Serialize)]
pub struct ParquetCalibration {
    pub rows: usize,
    pub sample_rows: usize,
    pub sample_seconds: f64,
    pub file_bytes: u64,
}

#[inline]
fn stable_code(value: &str) -> f64 {
    let mut hash = FNV_OFFSET;
    for byte in value.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    (hash & CODE_MASK) as f64
}

fn array_to_f64(array: &ArrayRef) -> Result<Vec<f64>, String> {
    if let Some(values) = array.as_any().downcast_ref::<BooleanArray>() {
        return Ok((0..values.len())
            .map(|index| {
                if values.is_null(index) {
                    f64::NAN
                } else if values.value(index) {
                    1.0
                } else {
                    0.0
                }
            })
            .collect());
    }

    let string_like = matches!(
        array.data_type(),
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View | DataType::Dictionary(_, _)
    );
    if !string_like
        && let Ok(casted) = cast(array.as_ref(), &DataType::Float64)
        && let Some(values) = casted.as_any().downcast_ref::<Float64Array>()
    {
        return Ok((0..values.len())
            .map(|index| {
                if values.is_null(index) {
                    f64::NAN
                } else {
                    values.value(index)
                }
            })
            .collect());
    }

    let casted = cast(array.as_ref(), &DataType::Utf8).map_err(|error| {
        format!(
            "Unsupported Arrow feature type {:?}: {error}",
            array.data_type()
        )
    })?;
    let values = casted
        .as_any()
        .downcast_ref::<StringArray>()
        .ok_or_else(|| "Arrow string cast did not return Utf8".to_string())?;
    Ok((0..values.len())
        .map(|index| {
            if values.is_null(index) {
                f64::NAN
            } else {
                stable_code(values.value(index))
            }
        })
        .collect())
}

enum ColumnView<'a> {
    Boolean(&'a BooleanArray),
    Float32(&'a Float32Array),
    Float64(&'a Float64Array),
    Int8(&'a Int8Array),
    Int16(&'a Int16Array),
    Int32(&'a Int32Array),
    Int64(&'a Int64Array),
    UInt8(&'a UInt8Array),
    UInt16(&'a UInt16Array),
    UInt32(&'a UInt32Array),
    UInt64(&'a UInt64Array),
    Owned(Vec<f64>),
}

impl<'a> ColumnView<'a> {
    fn from_array(array: &'a ArrayRef) -> Result<Self, String> {
        if let Some(values) = array.as_any().downcast_ref::<Float64Array>() {
            return Ok(Self::Float64(values));
        }
        if let Some(values) = array.as_any().downcast_ref::<Float32Array>() {
            return Ok(Self::Float32(values));
        }
        if let Some(values) = array.as_any().downcast_ref::<Int64Array>() {
            return Ok(Self::Int64(values));
        }
        if let Some(values) = array.as_any().downcast_ref::<Int32Array>() {
            return Ok(Self::Int32(values));
        }
        if let Some(values) = array.as_any().downcast_ref::<Int16Array>() {
            return Ok(Self::Int16(values));
        }
        if let Some(values) = array.as_any().downcast_ref::<Int8Array>() {
            return Ok(Self::Int8(values));
        }
        if let Some(values) = array.as_any().downcast_ref::<UInt64Array>() {
            return Ok(Self::UInt64(values));
        }
        if let Some(values) = array.as_any().downcast_ref::<UInt32Array>() {
            return Ok(Self::UInt32(values));
        }
        if let Some(values) = array.as_any().downcast_ref::<UInt16Array>() {
            return Ok(Self::UInt16(values));
        }
        if let Some(values) = array.as_any().downcast_ref::<UInt8Array>() {
            return Ok(Self::UInt8(values));
        }
        if let Some(values) = array.as_any().downcast_ref::<BooleanArray>() {
            return Ok(Self::Boolean(values));
        }
        Ok(Self::Owned(array_to_f64(array)?))
    }

    #[inline]
    fn value(&self, index: usize) -> f64 {
        match self {
            Self::Boolean(values) => {
                if values.is_null(index) {
                    f64::NAN
                } else {
                    f64::from(values.value(index))
                }
            }
            Self::Float32(values) => {
                if values.is_null(index) {
                    f64::NAN
                } else {
                    f64::from(values.value(index))
                }
            }
            Self::Float64(values) => {
                if values.is_null(index) {
                    f64::NAN
                } else {
                    values.value(index)
                }
            }
            Self::Int8(values) => {
                if values.is_null(index) {
                    f64::NAN
                } else {
                    f64::from(values.value(index))
                }
            }
            Self::Int16(values) => {
                if values.is_null(index) {
                    f64::NAN
                } else {
                    f64::from(values.value(index))
                }
            }
            Self::Int32(values) => {
                if values.is_null(index) {
                    f64::NAN
                } else {
                    f64::from(values.value(index))
                }
            }
            Self::Int64(values) => {
                if values.is_null(index) {
                    f64::NAN
                } else {
                    values.value(index) as f64
                }
            }
            Self::UInt8(values) => {
                if values.is_null(index) {
                    f64::NAN
                } else {
                    f64::from(values.value(index))
                }
            }
            Self::UInt16(values) => {
                if values.is_null(index) {
                    f64::NAN
                } else {
                    f64::from(values.value(index))
                }
            }
            Self::UInt32(values) => {
                if values.is_null(index) {
                    f64::NAN
                } else {
                    f64::from(values.value(index))
                }
            }
            Self::UInt64(values) => {
                if values.is_null(index) {
                    f64::NAN
                } else {
                    values.value(index) as f64
                }
            }
            Self::Owned(values) => values.get(index).copied().unwrap_or(f64::NAN),
        }
    }

    fn is_borrowed(&self) -> bool {
        !matches!(self, Self::Owned(_))
    }
}

fn parse_json<T: serde::de::DeserializeOwned>(value: &str, label: &str) -> PyResult<T> {
    serde_json::from_str(value)
        .map_err(|error| PyValueError::new_err(format!("Invalid {label} JSON: {error}")))
}

fn parse_recipe(value: &str) -> PyResult<RecipePayload> {
    parse_json(value, "feature recipe")
}

fn expected_positions(schema: &Schema, expected_names: &[String]) -> Result<Vec<usize>, String> {
    expected_names
        .iter()
        .map(|name| {
            schema
                .index_of(name)
                .map_err(|_| format!("Missing required input column: {name}"))
        })
        .collect()
}

fn required_inputs(specs: &[FeatureSpec], groups: &[TemporalGroupSpec]) -> Vec<usize> {
    let mut required = vec![
        false;
        specs
            .iter()
            .flat_map(|spec| spec.inputs.iter().copied())
            .chain(groups.iter().flat_map(|group| group.inputs.iter().copied()))
            .max()
            .map_or(0, |value| value + 1)
    ];
    for index in specs
        .iter()
        .flat_map(|spec| spec.inputs.iter().copied())
        .chain(groups.iter().flat_map(|group| group.inputs.iter().copied()))
    {
        if index < required.len() {
            required[index] = true;
        }
    }
    required
        .iter()
        .enumerate()
        .filter_map(|(index, needed)| needed.then_some(index))
        .collect()
}

fn required_column_views<'a>(
    batch: &'a RecordBatch,
    input_width: usize,
    required: &[usize],
) -> Result<Vec<Option<ColumnView<'a>>>, String> {
    let mut columns: Vec<Option<ColumnView<'a>>> = (0..input_width).map(|_| None).collect();
    for &index in required {
        let array = batch
            .columns()
            .get(index)
            .ok_or_else(|| format!("Feature input index {index} is out of bounds"))?;
        columns[index] = Some(ColumnView::from_array(array)?);
    }
    Ok(columns)
}

#[inline]
fn view_value(columns: &[Option<ColumnView<'_>>], column: usize, row: usize) -> f64 {
    columns
        .get(column)
        .and_then(Option::as_ref)
        .map_or(f64::NAN, |values| values.value(row))
}

fn generated_columns(
    columns: &[Option<ColumnView<'_>>],
    rows: usize,
    specs: &[FeatureSpec],
    groups: &[TemporalGroupSpec],
    selected_temporal: &[usize],
) -> Result<Vec<ArrayRef>, String> {
    let mut output: Vec<ArrayRef> = specs
        .par_iter()
        .map(|spec| {
            let mut values = Vec::with_capacity(rows);
            for row in 0..rows {
                values.push(cpu::compute(spec, |column| {
                    view_value(columns, column, row)
                }));
            }
            Arc::new(Float64Array::from(values)) as ArrayRef
        })
        .collect();

    if !groups.is_empty() && !selected_temporal.is_empty() {
        let selected =
            temporal::transform_selected(rows, groups, selected_temporal, |column, row| {
                view_value(columns, column, row)
            });
        output.extend(
            selected
                .into_iter()
                .map(|values| Arc::new(Float64Array::from(values)) as ArrayRef),
        );
    }
    Ok(output)
}

fn borrowed_view_count(columns: &[Option<ColumnView<'_>>]) -> usize {
    columns
        .iter()
        .filter_map(Option::as_ref)
        .filter(|view| view.is_borrowed())
        .count()
}

fn output_schema(
    ordered_input_schema: &SchemaRef,
    generated_names: &[String],
    keep_original: bool,
) -> SchemaRef {
    let mut fields: Vec<Arc<Field>> = if keep_original {
        ordered_input_schema.fields().iter().cloned().collect()
    } else {
        Vec::new()
    };
    fields.extend(
        generated_names
            .iter()
            .map(|name| Arc::new(Field::new(name, DataType::Float64, true))),
    );
    Arc::new(Schema::new(fields))
}

fn transform_ordered_batch(
    batch: &RecordBatch,
    specs: &[FeatureSpec],
    groups: &[TemporalGroupSpec],
    selected_temporal: &[usize],
    generated_names: &[String],
    keep_original: bool,
) -> Result<RecordBatch, String> {
    let required = required_inputs(specs, groups);
    let columns = required_column_views(batch, batch.num_columns(), &required)?;
    debug_assert!(borrowed_view_count(&columns) <= required.len());
    let mut arrays: Vec<ArrayRef> = if keep_original {
        batch.columns().to_vec()
    } else {
        Vec::new()
    };
    arrays.extend(generated_columns(
        &columns,
        batch.num_rows(),
        specs,
        groups,
        selected_temporal,
    )?);
    if arrays.len()
        != (if keep_original {
            batch.num_columns()
        } else {
            0
        }) + generated_names.len()
    {
        return Err("Generated Arrow column count does not match feature names".to_string());
    }
    let schema = output_schema(&batch.schema(), generated_names, keep_original);
    RecordBatch::try_new(schema, arrays).map_err(|error| error.to_string())
}

pub fn transform_arrow<'py>(
    py: Python<'py>,
    table: PyTable,
    recipe_json: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let RecipePayload {
        expected_names,
        specs,
        groups,
        selected_temporal,
        generated_names,
        keep_original,
    } = parse_recipe(recipe_json)?;

    let (batches, schema) = table.into_inner();
    let positions =
        expected_positions(schema.as_ref(), &expected_names).map_err(PyValueError::new_err)?;
    let ordered_schema = Arc::new(
        schema
            .project(&positions)
            .map_err(|error| PyValueError::new_err(error.to_string()))?,
    );
    let mut output_batches = Vec::with_capacity(batches.len());
    for batch in batches {
        let ordered = batch
            .project(&positions)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        output_batches.push(
            transform_ordered_batch(
                &ordered,
                &specs,
                &groups,
                &selected_temporal,
                &generated_names,
                keep_original,
            )
            .map_err(PyRuntimeError::new_err)?,
        );
    }
    let final_schema = output_schema(&ordered_schema, &generated_names, keep_original);
    PyTable::try_new(output_batches, final_schema)?.into_arro3(py)
}

#[inline]
fn float64_value(array: &Float64Array, row: usize) -> f64 {
    if array.is_null(row) {
        f64::NAN
    } else {
        array.value(row)
    }
}

fn fast_float64_feature_stats(
    spec: &FeatureSpec,
    columns: &[Option<ColumnView<'_>>],
    rows: usize,
) -> Option<NumericSketch> {
    use crate::types::Operator;

    if spec.inputs.is_empty() {
        return None;
    }
    let arrays = spec
        .inputs
        .iter()
        .map(|&index| match columns.get(index).and_then(Option::as_ref) {
            Some(ColumnView::Float64(values)) => Some(*values),
            _ => None,
        })
        .collect::<Option<Vec<_>>>()?;

    let mut summary = NumericSketch::default();
    match spec.operator {
        Operator::Identity if arrays.len() == 1 => {
            let input = arrays[0];
            for row in 0..rows {
                summary.update(float64_value(input, row));
            }
        }
        Operator::SafeRatio if arrays.len() == 2 => {
            let left = arrays[0];
            let right = arrays[1];
            for row in 0..rows {
                let numerator = float64_value(left, row);
                let denominator = float64_value(right, row);
                let value = if numerator.is_finite()
                    && denominator.is_finite()
                    && denominator.abs() > 1.0e-12
                {
                    numerator / denominator
                } else {
                    f64::NAN
                };
                summary.update(value);
            }
        }
        Operator::Difference if arrays.len() == 2 => {
            let left = arrays[0];
            let right = arrays[1];
            for row in 0..rows {
                summary.update(float64_value(left, row) - float64_value(right, row));
            }
        }
        Operator::Product if arrays.len() == 2 => {
            let left = arrays[0];
            let right = arrays[1];
            for row in 0..rows {
                summary.update(float64_value(left, row) * float64_value(right, row));
            }
        }
        Operator::Mean if arrays.len() == 2 => {
            let left = arrays[0];
            let right = arrays[1];
            for row in 0..rows {
                let a = float64_value(left, row);
                let b = float64_value(right, row);
                let value = match (a.is_finite(), b.is_finite()) {
                    (true, true) => (a + b) * 0.5,
                    (true, false) => a,
                    (false, true) => b,
                    (false, false) => f64::NAN,
                };
                summary.update(value);
            }
        }
        _ => return None,
    }
    Some(summary)
}

fn feature_stats_ordered_batch(
    batch: &RecordBatch,
    specs: &[FeatureSpec],
    groups: &[TemporalGroupSpec],
    selected_temporal: &[usize],
) -> Result<Vec<NumericSketch>, String> {
    let required = required_inputs(specs, groups);
    let columns = required_column_views(batch, batch.num_columns(), &required)?;
    let rows = batch.num_rows();

    let mut output: Vec<NumericSketch> = specs
        .par_iter()
        .map(|spec| {
            if let Some(summary) = fast_float64_feature_stats(spec, &columns, rows) {
                return summary;
            }
            let mut summary = NumericSketch::default();
            for row in 0..rows {
                summary.update(cpu::compute(spec, |column| {
                    view_value(&columns, column, row)
                }));
            }
            summary
        })
        .collect();

    if groups.is_empty() || selected_temporal.is_empty() {
        return Ok(output);
    }

    let mut by_group = vec![Vec::<(usize, usize)>::new(); groups.len()];
    for (output_index, &flat_index) in selected_temporal.iter().enumerate() {
        let group_index = flat_index / temporal::TEMPORAL_METRIC_COUNT;
        let metric_index = flat_index % temporal::TEMPORAL_METRIC_COUNT;
        if group_index >= groups.len() {
            return Err(format!(
                "Temporal output index {flat_index} refers to missing group {group_index}"
            ));
        }
        by_group[group_index].push((output_index, metric_index));
    }

    let group_stats: Vec<Vec<(usize, NumericSketch)>> = by_group
        .into_par_iter()
        .enumerate()
        .filter(|(_, requested)| !requested.is_empty())
        .map(|(group_index, requested)| {
            let group = &groups[group_index];
            let mut summaries = requested
                .iter()
                .map(|(output_index, _)| (*output_index, NumericSketch::default()))
                .collect::<Vec<_>>();
            let mut metrics = [0.0_f64; temporal::TEMPORAL_METRIC_COUNT];
            for row in 0..rows {
                temporal::group_metrics(
                    &group.inputs,
                    |input| view_value(&columns, input, row),
                    &mut metrics,
                );
                for ((_, metric_index), (_, summary)) in requested.iter().zip(summaries.iter_mut())
                {
                    summary.update(metrics[*metric_index]);
                }
            }
            summaries
        })
        .collect();

    let mut temporal_stats = vec![NumericSketch::default(); selected_temporal.len()];
    for group in group_stats {
        for (index, summary) in group {
            temporal_stats[index] = summary;
        }
    }
    output.extend(temporal_stats);
    Ok(output)
}

fn merge_numeric_stats(target: &mut [NumericSketch], source: &[NumericSketch]) {
    for (left, right) in target.iter_mut().zip(source) {
        left.merge(right);
    }
}

pub fn feature_stats_arrow_stream(
    reader: PyRecordBatchReader,
    recipe_json: &str,
) -> PyResult<String> {
    let RecipePayload {
        expected_names,
        specs,
        groups,
        selected_temporal,
        generated_names,
        keep_original: _,
    } = parse_recipe(recipe_json)?;

    if generated_names.len() != specs.len() + selected_temporal.len() {
        return Err(PyValueError::new_err(
            "Generated feature names do not match regular + temporal outputs",
        ));
    }

    let mut reader = reader.into_reader()?;
    let schema = reader.schema();
    let positions =
        expected_positions(schema.as_ref(), &expected_names).map_err(PyValueError::new_err)?;
    let mut stats = vec![NumericSketch::default(); generated_names.len()];
    let mut rows = 0usize;

    for batch in reader.by_ref() {
        let batch = batch.map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        let ordered = batch
            .project(&positions)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        rows = rows.saturating_add(ordered.num_rows());
        let batch_stats =
            feature_stats_ordered_batch(&ordered, &specs, &groups, &selected_temporal)
                .map_err(PyRuntimeError::new_err)?;
        merge_numeric_stats(&mut stats, &batch_stats);
    }

    serde_json::to_string(&MatrixSketch {
        rows,
        columns: generated_names.len(),
        stats,
    })
    .map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

pub fn feature_stats_arrow(table: PyTable, recipe_json: &str) -> PyResult<String> {
    let RecipePayload {
        expected_names,
        specs,
        groups,
        selected_temporal,
        generated_names,
        keep_original: _,
    } = parse_recipe(recipe_json)?;

    if generated_names.len() != specs.len() + selected_temporal.len() {
        return Err(PyValueError::new_err(
            "Generated feature names do not match regular + temporal outputs",
        ));
    }

    let (batches, schema) = table.into_inner();
    let positions =
        expected_positions(schema.as_ref(), &expected_names).map_err(PyValueError::new_err)?;
    let mut stats = vec![NumericSketch::default(); generated_names.len()];
    let mut rows = 0usize;

    for batch in batches {
        let ordered = batch
            .project(&positions)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        rows = rows.saturating_add(ordered.num_rows());
        let batch_stats =
            feature_stats_ordered_batch(&ordered, &specs, &groups, &selected_temporal)
                .map_err(PyRuntimeError::new_err)?;
        merge_numeric_stats(&mut stats, &batch_stats);
    }

    serde_json::to_string(&MatrixSketch {
        rows,
        columns: generated_names.len(),
        stats,
    })
    .map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

pub fn sufficient_stats_arrow(table: PyTable, names_json: &str) -> PyResult<String> {
    let requested: Vec<String> = serde_json::from_str(names_json)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let (batches, schema) = table.into_inner();
    let positions = if requested.is_empty() {
        (0..schema.fields().len()).collect::<Vec<_>>()
    } else {
        expected_positions(schema.as_ref(), &requested).map_err(PyValueError::new_err)?
    };
    let mut stats = vec![NumericSketch::default(); positions.len()];
    let mut rows = 0usize;

    for batch in batches {
        let ordered = batch
            .project(&positions)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        rows = rows.saturating_add(ordered.num_rows());
        stats
            .par_iter_mut()
            .zip(ordered.columns().par_iter())
            .try_for_each(|(summary, array)| -> Result<(), String> {
                let view = ColumnView::from_array(array)?;
                for row in 0..ordered.num_rows() {
                    summary.update(view.value(row));
                }
                Ok(())
            })
            .map_err(PyRuntimeError::new_err)?;
    }

    serde_json::to_string(&MatrixSketch {
        rows,
        columns: positions.len(),
        stats,
    })
    .map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

pub fn parquet_info(path: &str) -> PyResult<String> {
    let file = File::open(path).map_err(|error| {
        PyValueError::new_err(format!("Cannot open Parquet file {path}: {error}"))
    })?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|error| PyValueError::new_err(format!("Invalid Parquet file {path}: {error}")))?;
    let rows = usize::try_from(builder.metadata().file_metadata().num_rows())
        .map_err(|_| PyValueError::new_err("Parquet row count does not fit usize"))?;
    let names = builder
        .schema()
        .fields()
        .iter()
        .map(|field| field.name().clone())
        .collect::<Vec<_>>();
    let file_bytes = std::fs::metadata(path).map(|meta| meta.len()).unwrap_or(0);
    serde_json::to_string(&ParquetInfo {
        rows,
        columns: names.len(),
        names,
        file_bytes,
    })
    .map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

pub fn calibrate_parquet(path: &str, recipe_json: &str, sample_rows: usize) -> PyResult<String> {
    let RecipePayload {
        expected_names,
        specs,
        groups,
        selected_temporal,
        generated_names,
        keep_original,
    } = parse_recipe(recipe_json)?;
    let sample_rows = sample_rows.clamp(256, 8_192);

    let file = File::open(path).map_err(|error| {
        PyValueError::new_err(format!("Cannot open Parquet file {path}: {error}"))
    })?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|error| PyValueError::new_err(format!("Invalid Parquet file {path}: {error}")))?;
    let total_rows = usize::try_from(builder.metadata().file_metadata().num_rows())
        .map_err(|_| PyValueError::new_err("Parquet row count does not fit usize"))?;
    let full_schema = builder.schema().clone();
    let root_positions =
        expected_positions(full_schema.as_ref(), &expected_names).map_err(PyValueError::new_err)?;
    let projection =
        ProjectionMask::roots(builder.parquet_schema(), root_positions.iter().copied());
    let started = Instant::now();
    let mut reader = builder
        .with_projection(projection)
        .with_batch_size(sample_rows)
        .with_limit(sample_rows)
        .build()
        .map_err(|error| {
            PyRuntimeError::new_err(format!("Cannot build Parquet reader: {error}"))
        })?;
    let projected_schema = reader.schema();
    let reorder = expected_positions(projected_schema.as_ref(), &expected_names)
        .map_err(PyValueError::new_err)?;
    let mut sampled = 0usize;
    if let Some(maybe_batch) = reader.next() {
        let batch = maybe_batch
            .map_err(|error| PyRuntimeError::new_err(format!("Parquet read failed: {error}")))?;
        let ordered = batch
            .project(&reorder)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        sampled = ordered.num_rows();
        let transformed = transform_ordered_batch(
            &ordered,
            &specs,
            &groups,
            &selected_temporal,
            &generated_names,
            keep_original,
        )
        .map_err(PyRuntimeError::new_err)?;
        debug_assert_eq!(transformed.num_rows(), sampled);
        let mut encoded = Vec::new();
        let mut writer =
            ArrowWriter::try_new(&mut encoded, transformed.schema(), None).map_err(|error| {
                PyRuntimeError::new_err(format!("Parquet calibration writer failed: {error}"))
            })?;
        writer.write(&transformed).map_err(|error| {
            PyRuntimeError::new_err(format!("Parquet calibration encode failed: {error}"))
        })?;
        writer.close().map_err(|error| {
            PyRuntimeError::new_err(format!("Parquet calibration close failed: {error}"))
        })?;
    }
    let elapsed = started.elapsed().as_secs_f64().max(1.0e-6);
    let file_bytes = std::fs::metadata(path).map(|meta| meta.len()).unwrap_or(0);
    serde_json::to_string(&ParquetCalibration {
        rows: total_rows,
        sample_rows: sampled,
        sample_seconds: elapsed,
        file_bytes,
    })
    .map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

fn temp_output_path(output: &Path) -> PathBuf {
    let file_name = output
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or("features.parquet");
    output.with_file_name(format!(".{file_name}.ace.tmp"))
}

pub fn transform_parquet_to_file(
    input_path: &str,
    output_path: &str,
    recipe_json: &str,
    batch_rows: usize,
) -> PyResult<String> {
    let RecipePayload {
        expected_names,
        specs,
        groups,
        selected_temporal,
        generated_names,
        keep_original,
    } = parse_recipe(recipe_json)?;
    let batch_rows = batch_rows.clamp(256, 262_144);

    let input = Path::new(input_path);
    let output = Path::new(output_path);
    let same_file = input == output
        || input
            .canonicalize()
            .ok()
            .zip(output.canonicalize().ok())
            .is_some_and(|(left, right)| left == right);
    if same_file {
        return Err(PyValueError::new_err(
            "input_path and output_path must be different to preserve the source Parquet file",
        ));
    }

    let input_file = File::open(input_path).map_err(|error| {
        PyValueError::new_err(format!("Cannot open Parquet file {input_path}: {error}"))
    })?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(input_file).map_err(|error| {
        PyValueError::new_err(format!("Invalid Parquet file {input_path}: {error}"))
    })?;
    let total_rows = usize::try_from(builder.metadata().file_metadata().num_rows())
        .map_err(|_| PyValueError::new_err("Parquet row count does not fit usize"))?;
    let full_schema = builder.schema().clone();
    let root_positions =
        expected_positions(full_schema.as_ref(), &expected_names).map_err(PyValueError::new_err)?;
    let projection =
        ProjectionMask::roots(builder.parquet_schema(), root_positions.iter().copied());
    let mut reader = builder
        .with_projection(projection)
        .with_batch_size(batch_rows)
        .build()
        .map_err(|error| {
            PyRuntimeError::new_err(format!("Cannot build Parquet reader: {error}"))
        })?;

    let projected_schema = reader.schema();
    let reorder = expected_positions(projected_schema.as_ref(), &expected_names)
        .map_err(PyValueError::new_err)?;
    let ordered_input_schema = Arc::new(
        projected_schema
            .project(&reorder)
            .map_err(|error| PyValueError::new_err(error.to_string()))?,
    );
    let final_schema = output_schema(&ordered_input_schema, &generated_names, keep_original);

    let temp = temp_output_path(output);
    if temp.exists() {
        let _ = remove_file(&temp);
    }
    let output_file = File::create(&temp).map_err(|error| {
        PyRuntimeError::new_err(format!("Cannot create {}: {error}", temp.display()))
    })?;
    let mut writer = ArrowWriter::try_new(output_file, final_schema, None).map_err(|error| {
        PyRuntimeError::new_err(format!("Cannot create Parquet writer: {error}"))
    })?;

    let started = Instant::now();
    let mut written_rows = 0usize;
    for maybe_batch in &mut reader {
        let batch = maybe_batch
            .map_err(|error| PyRuntimeError::new_err(format!("Parquet read failed: {error}")))?;
        let ordered = batch
            .project(&reorder)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        let transformed = transform_ordered_batch(
            &ordered,
            &specs,
            &groups,
            &selected_temporal,
            &generated_names,
            keep_original,
        )
        .map_err(PyRuntimeError::new_err)?;
        written_rows += transformed.num_rows();
        writer
            .write(&transformed)
            .map_err(|error| PyRuntimeError::new_err(format!("Parquet write failed: {error}")))?;
        writer
            .flush()
            .map_err(|error| PyRuntimeError::new_err(format!("Parquet flush failed: {error}")))?;
    }
    writer
        .close()
        .map_err(|error| PyRuntimeError::new_err(format!("Parquet close failed: {error}")))?;

    if written_rows != total_rows {
        let _ = remove_file(&temp);
        return Err(PyRuntimeError::new_err(format!(
            "Parquet transform row mismatch: expected {total_rows}, wrote {written_rows}"
        )));
    }
    if output.exists() {
        remove_file(output).map_err(|error| {
            PyRuntimeError::new_err(format!("Cannot replace {}: {error}", output.display()))
        })?;
    }
    rename(&temp, output).map_err(|error| {
        PyRuntimeError::new_err(format!(
            "Cannot move transformed Parquet into place {}: {error}",
            output.display()
        ))
    })?;
    let output_bytes = std::fs::metadata(output)
        .map(|meta| meta.len())
        .unwrap_or(0);
    serde_json::to_string(&ParquetTransformStats {
        rows: written_rows,
        input_features: expected_names.len(),
        generated_features: generated_names.len(),
        batch_rows,
        elapsed_seconds: started.elapsed().as_secs_f64(),
        output_bytes,
    })
    .map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{Int64Array, StringArray};

    #[test]
    fn categorical_codes_are_stable() {
        let a: ArrayRef = Arc::new(StringArray::from(vec![Some("north"), Some("south"), None]));
        let first = array_to_f64(&a).unwrap();
        let second = array_to_f64(&a).unwrap();
        assert_eq!(first[0], second[0]);
        assert_eq!(first[1], second[1]);
        assert!(first[2].is_nan());
    }

    #[test]
    fn numeric_arrow_cast_preserves_values_and_nulls() {
        let a: ArrayRef = Arc::new(Int64Array::from(vec![Some(1), None, Some(3)]));
        let values = array_to_f64(&a).unwrap();
        assert_eq!(values[0], 1.0);
        assert!(values[1].is_nan());
        assert_eq!(values[2], 3.0);
    }
}
