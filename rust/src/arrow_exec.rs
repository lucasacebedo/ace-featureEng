use std::fs::{File, remove_file, rename};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use arrow_array::{
    Array, ArrayRef, BooleanArray, Float32Array, Float64Array, Int8Array, Int16Array, Int32Array,
    Int64Array, LargeStringArray, RecordBatch, RecordBatchReader, StringArray, UInt8Array,
    UInt16Array, UInt32Array, UInt64Array,
};
use arrow_cast::cast;
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::{ArrowWriter, ProjectionMask};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3_arrow::PyTable;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::cpu;
use crate::temporal::{self, TemporalGroupSpec};
use crate::types::{FeatureSpec, Operator};

const FNV_OFFSET: u64 = 0xcbf29ce484222325;
const FNV_PRIME: u64 = 0x100000001b3;
const CODE_MASK: u64 = (1_u64 << 52) - 1;

fn unary_numeric_checksum<T, F>(
    values: &[T],
    rows: usize,
    operator: Operator,
    weight: f64,
    to_f64: F,
) -> Option<f64>
where
    T: Copy,
    F: Fn(T) -> f64,
{
    let values = &values[..rows.min(values.len())];
    let mut checksum = 0.0_f64;
    match operator {
        Operator::Identity => {
            for &raw in values {
                let value = to_f64(raw);
                if value.is_finite() {
                    checksum += value * weight;
                }
            }
        }
        Operator::SignedLog1p => {
            for &raw in values {
                let value = cpu::signed_log1p_fast(to_f64(raw));
                if value.is_finite() {
                    checksum += value * weight;
                }
            }
        }
        Operator::PositiveFlag => {
            for &raw in values {
                let value = to_f64(raw);
                checksum += f64::from(value.is_finite() && value > 0.0) * weight;
            }
        }
        Operator::MissingFlag => {
            for &raw in values {
                checksum += f64::from(!to_f64(raw).is_finite()) * weight;
            }
        }
        Operator::SeverityBucket => {
            for &raw in values {
                let value = to_f64(raw);
                let derived = if value.is_finite() {
                    value.max(0.0).floor().min(5.0)
                } else {
                    6.0
                };
                checksum += derived * weight;
            }
        }
        _ => return None,
    }
    Some(std::hint::black_box(checksum))
}

enum ColumnView<'a> {
    F64(&'a Float64Array),
    F32(&'a Float32Array),
    I64(&'a Int64Array),
    I32(&'a Int32Array),
    I16(&'a Int16Array),
    I8(&'a Int8Array),
    U64(&'a UInt64Array),
    U32(&'a UInt32Array),
    U16(&'a UInt16Array),
    U8(&'a UInt8Array),
    Bool(&'a BooleanArray),
    Utf8(&'a StringArray),
    LargeUtf8(&'a LargeStringArray),
    Owned(Vec<f64>),
}

impl ColumnView<'_> {
    #[inline]
    fn value(&self, row: usize) -> f64 {
        match self {
            Self::F64(values) => {
                if values.is_null(row) {
                    f64::NAN
                } else {
                    values.value(row)
                }
            }
            Self::F32(values) => {
                if values.is_null(row) {
                    f64::NAN
                } else {
                    f64::from(values.value(row))
                }
            }
            Self::I64(values) => {
                if values.is_null(row) {
                    f64::NAN
                } else {
                    values.value(row) as f64
                }
            }
            Self::I32(values) => {
                if values.is_null(row) {
                    f64::NAN
                } else {
                    f64::from(values.value(row))
                }
            }
            Self::I16(values) => {
                if values.is_null(row) {
                    f64::NAN
                } else {
                    f64::from(values.value(row))
                }
            }
            Self::I8(values) => {
                if values.is_null(row) {
                    f64::NAN
                } else {
                    f64::from(values.value(row))
                }
            }
            Self::U64(values) => {
                if values.is_null(row) {
                    f64::NAN
                } else {
                    values.value(row) as f64
                }
            }
            Self::U32(values) => {
                if values.is_null(row) {
                    f64::NAN
                } else {
                    f64::from(values.value(row))
                }
            }
            Self::U16(values) => {
                if values.is_null(row) {
                    f64::NAN
                } else {
                    f64::from(values.value(row))
                }
            }
            Self::U8(values) => {
                if values.is_null(row) {
                    f64::NAN
                } else {
                    f64::from(values.value(row))
                }
            }
            Self::Bool(values) => {
                if values.is_null(row) {
                    f64::NAN
                } else if values.value(row) {
                    1.0
                } else {
                    0.0
                }
            }
            Self::Utf8(values) => {
                if values.is_null(row) {
                    f64::NAN
                } else {
                    stable_code(values.value(row))
                }
            }
            Self::LargeUtf8(values) => {
                if values.is_null(row) {
                    f64::NAN
                } else {
                    stable_code(values.value(row))
                }
            }
            Self::Owned(values) => values.get(row).copied().unwrap_or(f64::NAN),
        }
    }

    fn checksum_unary(&self, rows: usize, operator: Operator, weight: f64) -> Option<f64> {
        match self {
            Self::F64(values) if values.null_count() == 0 => {
                unary_numeric_checksum(values.values().as_ref(), rows, operator, weight, |value| {
                    value
                })
            }
            Self::F32(values) if values.null_count() == 0 => {
                unary_numeric_checksum(values.values().as_ref(), rows, operator, weight, f64::from)
            }
            Self::I64(values) if values.null_count() == 0 => {
                unary_numeric_checksum(values.values().as_ref(), rows, operator, weight, |value| {
                    value as f64
                })
            }
            Self::I32(values) if values.null_count() == 0 => {
                unary_numeric_checksum(values.values().as_ref(), rows, operator, weight, f64::from)
            }
            Self::I16(values) if values.null_count() == 0 => {
                unary_numeric_checksum(values.values().as_ref(), rows, operator, weight, f64::from)
            }
            Self::I8(values) if values.null_count() == 0 => {
                unary_numeric_checksum(values.values().as_ref(), rows, operator, weight, f64::from)
            }
            Self::U64(values) if values.null_count() == 0 => {
                unary_numeric_checksum(values.values().as_ref(), rows, operator, weight, |value| {
                    value as f64
                })
            }
            Self::U32(values) if values.null_count() == 0 => {
                unary_numeric_checksum(values.values().as_ref(), rows, operator, weight, f64::from)
            }
            Self::U16(values) if values.null_count() == 0 => {
                unary_numeric_checksum(values.values().as_ref(), rows, operator, weight, f64::from)
            }
            Self::U8(values) if values.null_count() == 0 => {
                unary_numeric_checksum(values.values().as_ref(), rows, operator, weight, f64::from)
            }
            _ => None,
        }
    }

    fn is_zero_copy(&self) -> bool {
        !matches!(self, Self::Owned(_))
    }

    fn contains_missing(&self) -> bool {
        match self {
            Self::F64(values) => {
                values.null_count() > 0 || values.values().iter().any(|value| !value.is_finite())
            }
            Self::F32(values) => {
                values.null_count() > 0 || values.values().iter().any(|value| !value.is_finite())
            }
            Self::I64(values) => values.null_count() > 0,
            Self::I32(values) => values.null_count() > 0,
            Self::I16(values) => values.null_count() > 0,
            Self::I8(values) => values.null_count() > 0,
            Self::U64(values) => values.null_count() > 0,
            Self::U32(values) => values.null_count() > 0,
            Self::U16(values) => values.null_count() > 0,
            Self::U8(values) => values.null_count() > 0,
            Self::Bool(values) => values.null_count() > 0,
            Self::Utf8(values) => values.null_count() > 0,
            Self::LargeUtf8(values) => values.null_count() > 0,
            Self::Owned(values) => values.iter().any(|value| !value.is_finite()),
        }
    }

    fn dense_f64(&self) -> Option<&[f64]> {
        match self {
            Self::F64(values) if values.null_count() == 0 => Some(values.values().as_ref()),
            _ => None,
        }
    }
}

fn column_view(array: &ArrayRef) -> Result<ColumnView<'_>, String> {
    macro_rules! primitive {
        ($ty:ty, $variant:ident) => {
            if let Some(values) = array.as_any().downcast_ref::<$ty>() {
                return Ok(ColumnView::$variant(values));
            }
        };
    }
    primitive!(Float64Array, F64);
    primitive!(Float32Array, F32);
    primitive!(Int64Array, I64);
    primitive!(Int32Array, I32);
    primitive!(Int16Array, I16);
    primitive!(Int8Array, I8);
    primitive!(UInt64Array, U64);
    primitive!(UInt32Array, U32);
    primitive!(UInt16Array, U16);
    primitive!(UInt8Array, U8);
    if let Some(values) = array.as_any().downcast_ref::<BooleanArray>() {
        return Ok(ColumnView::Bool(values));
    }
    if let Some(values) = array.as_any().downcast_ref::<StringArray>() {
        return Ok(ColumnView::Utf8(values));
    }
    if let Some(values) = array.as_any().downcast_ref::<LargeStringArray>() {
        return Ok(ColumnView::LargeUtf8(values));
    }
    Ok(ColumnView::Owned(array_to_f64(array)?))
}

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

#[derive(Debug, Serialize)]
pub struct ScaleProbe {
    pub batch_rows: usize,
    pub processed_rows: u64,
    pub elapsed_seconds: f64,
    pub rows_per_second: f64,
}

#[derive(Debug, Serialize)]
pub struct KernelProbe {
    pub strategy: String,
    pub batch_rows: usize,
    pub processed_rows: u64,
    pub elapsed_seconds: f64,
    pub rows_per_second: f64,
}

#[derive(Clone, Copy)]
enum KernelStrategy {
    FeatureParallel,
    FusedByInput,
    UnaryDirect,
}

impl KernelStrategy {
    fn as_str(self) -> &'static str {
        match self {
            Self::FeatureParallel => "feature_parallel",
            Self::FusedByInput => "fused_by_input",
            Self::UnaryDirect => "unary_direct",
        }
    }
}

#[derive(Debug, Serialize)]
pub struct ArrowKernelBenchmark {
    pub physical_rows: u64,
    pub physical_columns: usize,
    pub target_rows: u64,
    pub target_columns: usize,
    pub target_cells: u64,
    pub required_input_columns: usize,
    pub zero_copy_required_columns: usize,
    pub zero_copy_ratio: f64,
    pub generated_features: usize,
    pub active_generated_features: usize,
    pub constant_folded_features: usize,
    pub logical_derived_values: u64,
    pub avoided_output_bytes: u64,
    pub best_batch_rows: usize,
    pub best_strategy: String,
    pub probe_rows: u64,
    pub probe_seconds: f64,
    pub rows_per_second: f64,
    pub derived_values_per_second: f64,
    pub active_derived_values_per_second: f64,
    pub effective_target_cells_per_second: f64,
    pub estimated_target_seconds: f64,
    pub measured_target_seconds: Option<f64>,
    pub measured_target_rows_per_second: Option<f64>,
    pub checksum: f64,
    pub probes: Vec<KernelProbe>,
}

#[derive(Debug, Serialize)]
pub struct ArrowScaleBenchmark {
    pub physical_rows: u64,
    pub physical_columns: usize,
    pub target_rows: u64,
    pub target_columns: usize,
    pub target_cells: u64,
    pub required_input_columns: usize,
    pub zero_copy_required_columns: usize,
    pub zero_copy_ratio: f64,
    pub generated_features: usize,
    pub best_batch_rows: usize,
    pub probe_rows: u64,
    pub probe_seconds: f64,
    pub rows_per_second: f64,
    pub effective_target_cells_per_second: f64,
    pub estimated_target_seconds: f64,
    pub full_scan_rows_per_second: f64,
    pub full_scan_cells_per_second: f64,
    pub full_scan_estimated_target_seconds: f64,
    pub theoretical_raw_input_bytes: u64,
    pub projected_required_input_bytes: u64,
    pub avoided_input_bytes: u64,
    pub measured_target_seconds: Option<f64>,
    pub measured_target_rows_per_second: Option<f64>,
    pub checksum: f64,
    pub probes: Vec<ScaleProbe>,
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
    let mut columns: Vec<Option<ColumnView<'a>>> =
        std::iter::repeat_with(|| None).take(input_width).collect();
    for &index in required {
        let array = batch
            .columns()
            .get(index)
            .ok_or_else(|| format!("Feature input index {index} is out of bounds"))?;
        columns[index] = Some(column_view(array)?);
    }
    Ok(columns)
}

fn generated_columns(
    columns: &[Option<ColumnView<'_>>],
    rows: usize,
    specs: &[FeatureSpec],
    groups: &[TemporalGroupSpec],
    selected_temporal: &[usize],
) -> Result<Vec<ArrayRef>, String> {
    let value_at = |column: usize, row: usize| {
        columns
            .get(column)
            .and_then(Option::as_ref)
            .map_or(f64::NAN, |values| values.value(row))
    };

    let generated: Vec<Vec<f64>> = specs
        .par_iter()
        .map(|spec| {
            let one = spec.inputs.first().copied();
            let two = if spec.inputs.len() >= 2 {
                Some((spec.inputs[0], spec.inputs[1]))
            } else {
                None
            };
            match (spec.operator, one, two) {
                (Operator::SignedLog1p, Some(input), _) => {
                    if let Some(values) = columns
                        .get(input)
                        .and_then(Option::as_ref)
                        .and_then(ColumnView::dense_f64)
                    {
                        return values
                            .iter()
                            .take(rows)
                            .map(|&value| cpu::signed_log1p_fast(value))
                            .collect();
                    }
                }
                (Operator::MissingFlag, Some(input), _) => {
                    if columns
                        .get(input)
                        .and_then(Option::as_ref)
                        .and_then(ColumnView::dense_f64)
                        .is_some()
                    {
                        return vec![0.0; rows];
                    }
                }
                (Operator::PositiveFlag, Some(input), _) => {
                    if let Some(values) = columns
                        .get(input)
                        .and_then(Option::as_ref)
                        .and_then(ColumnView::dense_f64)
                    {
                        return values
                            .iter()
                            .take(rows)
                            .map(|&value| f64::from(value > 0.0))
                            .collect();
                    }
                }
                (Operator::Difference, _, Some((left, right))) => {
                    let left_values = columns
                        .get(left)
                        .and_then(Option::as_ref)
                        .and_then(ColumnView::dense_f64);
                    let right_values = columns
                        .get(right)
                        .and_then(Option::as_ref)
                        .and_then(ColumnView::dense_f64);
                    if let (Some(left_values), Some(right_values)) = (left_values, right_values) {
                        return left_values
                            .iter()
                            .zip(right_values)
                            .take(rows)
                            .map(|(&left, &right)| left - right)
                            .collect();
                    }
                }
                (Operator::Product, _, Some((left, right))) => {
                    let left_values = columns
                        .get(left)
                        .and_then(Option::as_ref)
                        .and_then(ColumnView::dense_f64);
                    let right_values = columns
                        .get(right)
                        .and_then(Option::as_ref)
                        .and_then(ColumnView::dense_f64);
                    if let (Some(left_values), Some(right_values)) = (left_values, right_values) {
                        return left_values
                            .iter()
                            .zip(right_values)
                            .take(rows)
                            .map(|(&left, &right)| left * right)
                            .collect();
                    }
                }
                _ => {}
            }
            let mut output = Vec::with_capacity(rows);
            for row in 0..rows {
                output.push(cpu::compute(spec, |column| value_at(column, row)));
            }
            output
        })
        .collect();

    let mut output: Vec<ArrayRef> = generated
        .into_iter()
        .map(|values| Arc::new(Float64Array::from(values)) as ArrayRef)
        .collect();

    if !groups.is_empty() && !selected_temporal.is_empty() {
        let temporal = temporal::transform_accessor(rows, groups, value_at);
        let selected: std::collections::HashSet<usize> =
            selected_temporal.iter().copied().collect();
        for (index, values) in temporal.into_iter().enumerate() {
            if selected.contains(&index) {
                output.push(Arc::new(Float64Array::from(values)) as ArrayRef);
            }
        }
        if output.len() != specs.len() + selected_temporal.len() {
            return Err("Temporal output selection did not match requested indices".to_string());
        }
    }
    Ok(output)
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

fn checksum_unary_direct(
    columns: &[Option<ColumnView<'_>>],
    rows: usize,
    specs: &[FeatureSpec],
) -> f64 {
    specs
        .par_iter()
        .enumerate()
        .map(|(feature_index, spec)| {
            let weight = 1.0e-18 * (feature_index as f64 + 1.0);
            if spec.inputs.len() == 1
                && let Some(view) = columns.get(spec.inputs[0]).and_then(Option::as_ref)
                && let Some(checksum) = view.checksum_unary(rows, spec.operator, weight)
            {
                return checksum;
            }

            let mut checksum = 0.0_f64;
            for row in 0..rows {
                let derived = cpu::compute(spec, |column| {
                    columns
                        .get(column)
                        .and_then(Option::as_ref)
                        .map_or(f64::NAN, |values| values.value(row))
                });
                if derived.is_finite() {
                    checksum += derived * weight;
                }
            }
            std::hint::black_box(checksum)
        })
        .sum()
}

fn kernel_checksum_ordered_batch(
    batch: &RecordBatch,
    required: &[usize],
    specs: &[FeatureSpec],
    groups: &[TemporalGroupSpec],
    selected_temporal: &[usize],
    strategy: KernelStrategy,
    fused_program: &cpu::FusedChecksumProgram,
) -> Result<f64, String> {
    let columns = required_column_views(batch, batch.num_columns(), required)?;
    let value_at = |column: usize, row: usize| {
        columns
            .get(column)
            .and_then(Option::as_ref)
            .map_or(f64::NAN, |values| values.value(row))
    };
    let regular = match strategy {
        KernelStrategy::FeatureParallel => {
            cpu::checksum_accessor(batch.num_rows(), specs, value_at)
        }
        KernelStrategy::FusedByInput => {
            cpu::checksum_compiled_accessor(batch.num_rows(), fused_program, value_at)
        }
        KernelStrategy::UnaryDirect => checksum_unary_direct(&columns, batch.num_rows(), specs),
    };
    let temporal =
        temporal::checksum_accessor(batch.num_rows(), groups, selected_temporal, value_at);
    Ok(std::hint::black_box(regular + temporal))
}

#[allow(clippy::too_many_arguments)]
fn replay_kernel_batches(
    batches: &[RecordBatch],
    required: &[usize],
    specs: &[FeatureSpec],
    groups: &[TemporalGroupSpec],
    selected_temporal: &[usize],
    target_rows: u64,
    batch_rows: usize,
    strategy: KernelStrategy,
    fused_program: &cpu::FusedChecksumProgram,
) -> Result<(f64, u64, f64), String> {
    if batches.is_empty() || target_rows == 0 {
        return Ok((0.0, 0, 0.0));
    }
    let started = Instant::now();
    let mut processed = 0_u64;
    let mut checksum = 0.0_f64;
    while processed < target_rows {
        for batch in batches {
            if processed >= target_rows {
                break;
            }
            let mut offset = 0usize;
            while offset < batch.num_rows() && processed < target_rows {
                let remaining = (target_rows - processed) as usize;
                let take = batch_rows.min(batch.num_rows() - offset).min(remaining);
                if take == 0 {
                    break;
                }
                let slice = batch.slice(offset, take);
                checksum += kernel_checksum_ordered_batch(
                    &slice,
                    required,
                    specs,
                    groups,
                    selected_temporal,
                    strategy,
                    fused_program,
                )?;
                processed += take as u64;
                offset += take;
            }
        }
    }
    Ok((
        started.elapsed().as_secs_f64().max(1.0e-9),
        processed,
        checksum,
    ))
}

#[allow(clippy::too_many_arguments)]
fn replay_batches(
    batches: &[RecordBatch],
    specs: &[FeatureSpec],
    groups: &[TemporalGroupSpec],
    selected_temporal: &[usize],
    generated_names: &[String],
    keep_original: bool,
    target_rows: u64,
    batch_rows: usize,
) -> Result<(f64, u64, f64), String> {
    if batches.is_empty() || target_rows == 0 {
        return Ok((0.0, 0, 0.0));
    }
    let started = Instant::now();
    let mut processed = 0_u64;
    let mut checksum = 0.0_f64;
    while processed < target_rows {
        for batch in batches {
            if processed >= target_rows {
                break;
            }
            let mut offset = 0usize;
            while offset < batch.num_rows() && processed < target_rows {
                let remaining = (target_rows - processed) as usize;
                let take = batch_rows.min(batch.num_rows() - offset).min(remaining);
                if take == 0 {
                    break;
                }
                let slice = batch.slice(offset, take);
                let transformed = transform_ordered_batch(
                    &slice,
                    specs,
                    groups,
                    selected_temporal,
                    generated_names,
                    keep_original,
                )?;
                checksum += transformed.num_rows() as f64 * 1.0e-12
                    + transformed.num_columns() as f64 * 1.0e-9;
                std::hint::black_box(&transformed);
                processed += take as u64;
                offset += take;
            }
        }
    }
    Ok((
        started.elapsed().as_secs_f64().max(1.0e-9),
        processed,
        checksum,
    ))
}

fn scan_all_columns(batches: &[RecordBatch], target_rows: u64) -> Result<(f64, u64, f64), String> {
    if batches.is_empty() || target_rows == 0 {
        return Ok((0.0, 0, 0.0));
    }
    let started = Instant::now();
    let mut processed = 0_u64;
    let mut checksum = 0.0_f64;
    while processed < target_rows {
        for batch in batches {
            if processed >= target_rows {
                break;
            }
            let remaining = (target_rows - processed) as usize;
            let take = batch.num_rows().min(remaining);
            if take == 0 {
                continue;
            }
            let slice = batch.slice(0, take);
            let views = slice
                .columns()
                .iter()
                .map(column_view)
                .collect::<Result<Vec<_>, _>>()?;
            let batch_sum: f64 = views
                .par_iter()
                .map(|view| {
                    let mut sum = 0.0_f64;
                    for row in 0..take {
                        let value = view.value(row);
                        if value.is_finite() {
                            sum += value * 1.0e-18;
                        }
                    }
                    sum
                })
                .sum();
            checksum += batch_sum;
            processed += take as u64;
        }
    }
    Ok((
        started.elapsed().as_secs_f64().max(1.0e-9),
        processed,
        checksum,
    ))
}

fn fold_constant_specs(
    batches: &[RecordBatch],
    specs: &[FeatureSpec],
) -> Result<(Vec<FeatureSpec>, usize), String> {
    let mut missing_by_input = std::collections::HashMap::<usize, bool>::new();
    for spec in specs {
        if spec.operator != Operator::MissingFlag || spec.inputs.len() != 1 {
            continue;
        }
        let input = spec.inputs[0];
        if missing_by_input.contains_key(&input) {
            continue;
        }
        let mut has_missing = false;
        for batch in batches {
            let array = batch
                .columns()
                .get(input)
                .ok_or_else(|| format!("Feature input index {input} is out of bounds"))?;
            if column_view(array)?.contains_missing() {
                has_missing = true;
                break;
            }
        }
        missing_by_input.insert(input, has_missing);
    }

    let mut folded = 0usize;
    let active = specs
        .iter()
        .filter_map(|spec| {
            let constant_zero = spec.operator == Operator::MissingFlag
                && spec.inputs.len() == 1
                && !missing_by_input
                    .get(&spec.inputs[0])
                    .copied()
                    .unwrap_or(true);
            if constant_zero {
                folded += 1;
                None
            } else {
                Some(spec.clone())
            }
        })
        .collect();
    Ok((active, folded))
}

pub fn benchmark_arrow_kernel(
    table: PyTable,
    recipe_json: &str,
    target_rows: u64,
    target_columns: usize,
    probe_rows: usize,
    execute_if_estimated_under: f64,
) -> PyResult<String> {
    let RecipePayload {
        expected_names,
        specs,
        groups,
        selected_temporal,
        generated_names: _,
        keep_original: _,
    } = parse_recipe(recipe_json)?;
    let (batches, schema) = table.into_inner();
    if batches.is_empty() {
        return Err(PyValueError::new_err(
            "Arrow kernel benchmark requires at least one batch",
        ));
    }
    let positions =
        expected_positions(schema.as_ref(), &expected_names).map_err(PyValueError::new_err)?;
    let ordered_batches = batches
        .into_iter()
        .map(|batch| batch.project(&positions).map_err(|error| error.to_string()))
        .collect::<Result<Vec<_>, _>>()
        .map_err(PyRuntimeError::new_err)?;
    let physical_rows: u64 = ordered_batches
        .iter()
        .map(|batch| batch.num_rows() as u64)
        .sum();
    let physical_columns = expected_names.len();
    let (active_specs, constant_folded_features) =
        fold_constant_specs(&ordered_batches, &specs).map_err(PyRuntimeError::new_err)?;
    let required = required_inputs(&active_specs, &groups);
    let zero_copy_required_columns = required
        .iter()
        .filter(|&&index| {
            ordered_batches[0]
                .columns()
                .get(index)
                .and_then(|array| column_view(array).ok())
                .is_some_and(|view| view.is_zero_copy())
        })
        .count();
    let zero_copy_ratio = if required.is_empty() {
        1.0
    } else {
        zero_copy_required_columns as f64 / required.len() as f64
    };
    let generated_features = specs.len() + selected_temporal.len();
    let active_generated_features = active_specs.len() + selected_temporal.len();
    let fused_program = cpu::compile_checksum_program(&active_specs);
    if generated_features == 0 {
        return Err(PyValueError::new_err(
            "Arrow kernel benchmark requires at least one generated feature",
        ));
    }

    let probe_target = (probe_rows.max(1) as u64)
        .min(target_rows.max(1))
        .max(physical_rows.min(target_rows.max(1)));
    let max_batch = ordered_batches
        .iter()
        .map(RecordBatch::num_rows)
        .max()
        .unwrap_or(1)
        .max(1);
    let candidates = [2_048usize, 8_192, 32_768, 65_536, 131_072, 262_144];
    let strategies = [
        KernelStrategy::FeatureParallel,
        KernelStrategy::FusedByInput,
        KernelStrategy::UnaryDirect,
    ];
    let mut probes = Vec::new();
    let mut best_batch_rows = max_batch.clamp(1, 32_768);
    let mut best_strategy = KernelStrategy::FeatureParallel;
    let mut best_rows_per_second = 0.0_f64;
    let mut best_seconds = f64::INFINITY;
    let mut checksum = 0.0_f64;

    for strategy in strategies {
        for candidate in candidates {
            let batch_rows = candidate.min(max_batch).max(1);
            if probes.iter().any(|probe: &KernelProbe| {
                probe.batch_rows == batch_rows && probe.strategy == strategy.as_str()
            }) {
                continue;
            }
            let (seconds, processed, local_checksum) = replay_kernel_batches(
                &ordered_batches,
                &required,
                &active_specs,
                &groups,
                &selected_temporal,
                probe_target,
                batch_rows,
                strategy,
                &fused_program,
            )
            .map_err(PyRuntimeError::new_err)?;
            checksum += local_checksum;
            let rate = processed as f64 / seconds;
            probes.push(KernelProbe {
                strategy: strategy.as_str().to_string(),
                batch_rows,
                processed_rows: processed,
                elapsed_seconds: seconds,
                rows_per_second: rate,
            });
            if rate > best_rows_per_second {
                best_rows_per_second = rate;
                best_batch_rows = batch_rows;
                best_strategy = strategy;
                best_seconds = seconds;
            }
        }
    }

    if best_rows_per_second <= 0.0 {
        return Err(PyRuntimeError::new_err(
            "Arrow kernel benchmark produced zero throughput",
        ));
    }

    let estimated_target_seconds = target_rows as f64 / best_rows_per_second;
    let mut measured_target_seconds = None;
    let mut measured_target_rows_per_second = None;
    if execute_if_estimated_under > 0.0
        && estimated_target_seconds <= execute_if_estimated_under
        && target_rows > probe_target
    {
        let (seconds, processed, local_checksum) = replay_kernel_batches(
            &ordered_batches,
            &required,
            &active_specs,
            &groups,
            &selected_temporal,
            target_rows,
            best_batch_rows,
            best_strategy,
            &fused_program,
        )
        .map_err(PyRuntimeError::new_err)?;
        checksum += local_checksum;
        measured_target_seconds = Some(seconds);
        measured_target_rows_per_second = Some(processed as f64 / seconds);
    }

    let target_columns_u64 = u64::try_from(target_columns)
        .map_err(|_| PyValueError::new_err("target_columns does not fit u64"))?;
    let generated_u64 = u64::try_from(generated_features)
        .map_err(|_| PyValueError::new_err("generated feature count does not fit u64"))?;
    let target_cells = target_rows.saturating_mul(target_columns_u64);
    let logical_derived_values = target_rows.saturating_mul(generated_u64);
    let avoided_output_bytes = logical_derived_values.saturating_mul(8);

    serde_json::to_string(&ArrowKernelBenchmark {
        physical_rows,
        physical_columns,
        target_rows,
        target_columns,
        target_cells,
        required_input_columns: required.len(),
        zero_copy_required_columns,
        zero_copy_ratio,
        generated_features,
        active_generated_features,
        constant_folded_features,
        logical_derived_values,
        avoided_output_bytes,
        best_batch_rows,
        best_strategy: best_strategy.as_str().to_string(),
        probe_rows: probe_target,
        probe_seconds: best_seconds,
        rows_per_second: best_rows_per_second,
        derived_values_per_second: best_rows_per_second * generated_features as f64,
        active_derived_values_per_second: best_rows_per_second * active_generated_features as f64,
        effective_target_cells_per_second: best_rows_per_second * target_columns as f64,
        estimated_target_seconds,
        measured_target_seconds,
        measured_target_rows_per_second,
        checksum,
        probes,
    })
    .map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

pub fn benchmark_arrow_scale(
    table: PyTable,
    recipe_json: &str,
    target_rows: u64,
    target_columns: usize,
    probe_rows: usize,
    execute_if_estimated_under: f64,
) -> PyResult<String> {
    let RecipePayload {
        expected_names,
        specs,
        groups,
        selected_temporal,
        generated_names,
        keep_original,
    } = parse_recipe(recipe_json)?;
    let (batches, schema) = table.into_inner();
    if batches.is_empty() {
        return Err(PyValueError::new_err(
            "Arrow benchmark requires at least one batch",
        ));
    }
    let positions =
        expected_positions(schema.as_ref(), &expected_names).map_err(PyValueError::new_err)?;
    let ordered_batches = batches
        .into_iter()
        .map(|batch| batch.project(&positions).map_err(|error| error.to_string()))
        .collect::<Result<Vec<_>, _>>()
        .map_err(PyRuntimeError::new_err)?;
    let physical_rows: u64 = ordered_batches
        .iter()
        .map(|batch| batch.num_rows() as u64)
        .sum();
    let physical_columns = expected_names.len();
    let required = required_inputs(&specs, &groups);
    let zero_copy_required_columns = required
        .iter()
        .filter(|&&index| {
            ordered_batches[0]
                .columns()
                .get(index)
                .and_then(|array| column_view(array).ok())
                .is_some_and(|view| view.is_zero_copy())
        })
        .count();
    let zero_copy_ratio = if required.is_empty() {
        1.0
    } else {
        zero_copy_required_columns as f64 / required.len() as f64
    };

    let probe_target = (probe_rows.max(1) as u64)
        .min(target_rows.max(1))
        .max(physical_rows.min(target_rows.max(1)));
    let max_batch = ordered_batches
        .iter()
        .map(RecordBatch::num_rows)
        .max()
        .unwrap_or(1)
        .max(1);
    let candidates = [2_048usize, 8_192, 32_768, 65_536, 131_072, 262_144];
    let mut probes = Vec::new();
    let mut best_batch_rows = max_batch.clamp(1, 32_768);
    let mut best_rows_per_second = 0.0_f64;
    let mut best_seconds = f64::INFINITY;
    let mut checksum = 0.0_f64;

    for candidate in candidates {
        let batch_rows = candidate.min(max_batch).max(1);
        if probes
            .iter()
            .any(|probe: &ScaleProbe| probe.batch_rows == batch_rows)
        {
            continue;
        }
        let (seconds, processed, local_checksum) = replay_batches(
            &ordered_batches,
            &specs,
            &groups,
            &selected_temporal,
            &generated_names,
            keep_original,
            probe_target,
            batch_rows,
        )
        .map_err(PyRuntimeError::new_err)?;
        checksum += local_checksum;
        let rate = processed as f64 / seconds;
        probes.push(ScaleProbe {
            batch_rows,
            processed_rows: processed,
            elapsed_seconds: seconds,
            rows_per_second: rate,
        });
        if rate > best_rows_per_second {
            best_rows_per_second = rate;
            best_batch_rows = batch_rows;
            best_seconds = seconds;
        }
    }

    if best_rows_per_second <= 0.0 {
        return Err(PyRuntimeError::new_err(
            "Arrow scale benchmark produced zero throughput",
        ));
    }
    let estimated_target_seconds = target_rows as f64 / best_rows_per_second;

    // Honest worst-case lower bound: touch every physical source column without
    // generating outputs. This distinguishes raw full-scan bandwidth from the
    // sparse FeatureGraph path that projects unused columns away.
    let full_scan_probe = probe_target.min(1_000_000);
    let (full_scan_seconds, full_scan_rows, full_scan_checksum) =
        scan_all_columns(&ordered_batches, full_scan_probe).map_err(PyRuntimeError::new_err)?;
    checksum += full_scan_checksum;
    let full_scan_rows_per_second = full_scan_rows as f64 / full_scan_seconds.max(1.0e-9);
    let full_scan_cells_per_second = full_scan_rows_per_second * physical_columns as f64;
    let full_scan_estimated_target_seconds =
        target_rows as f64 / full_scan_rows_per_second.max(1.0e-9);

    let mut measured_target_seconds = None;
    let mut measured_target_rows_per_second = None;
    if execute_if_estimated_under > 0.0
        && estimated_target_seconds <= execute_if_estimated_under
        && target_rows > probe_target
    {
        let (seconds, processed, local_checksum) = replay_batches(
            &ordered_batches,
            &specs,
            &groups,
            &selected_temporal,
            &generated_names,
            keep_original,
            target_rows,
            best_batch_rows,
        )
        .map_err(PyRuntimeError::new_err)?;
        checksum += local_checksum;
        measured_target_seconds = Some(seconds);
        measured_target_rows_per_second = Some(processed as f64 / seconds);
    }

    let target_columns_u64 = u64::try_from(target_columns)
        .map_err(|_| PyValueError::new_err("target_columns does not fit u64"))?;
    let required_u64 = u64::try_from(required.len())
        .map_err(|_| PyValueError::new_err("required column count does not fit u64"))?;
    let target_cells = target_rows.saturating_mul(target_columns_u64);
    let theoretical_raw_input_bytes = target_cells.saturating_mul(8);
    let projected_required_input_bytes = target_rows.saturating_mul(required_u64).saturating_mul(8);
    let avoided_input_bytes =
        theoretical_raw_input_bytes.saturating_sub(projected_required_input_bytes);

    serde_json::to_string(&ArrowScaleBenchmark {
        physical_rows,
        physical_columns,
        target_rows,
        target_columns,
        target_cells,
        required_input_columns: required.len(),
        zero_copy_required_columns,
        zero_copy_ratio,
        generated_features: generated_names.len(),
        best_batch_rows,
        probe_rows: probe_target,
        probe_seconds: best_seconds,
        rows_per_second: best_rows_per_second,
        effective_target_cells_per_second: best_rows_per_second * target_columns as f64,
        estimated_target_seconds,
        full_scan_rows_per_second,
        full_scan_cells_per_second,
        full_scan_estimated_target_seconds,
        theoretical_raw_input_bytes,
        projected_required_input_bytes,
        avoided_input_bytes,
        measured_target_seconds,
        measured_target_rows_per_second,
        checksum,
        probes,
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

    #[test]
    fn numeric_column_view_borrows_without_copy() {
        let a: ArrayRef = Arc::new(Float64Array::from(vec![Some(1.5), None, Some(3.5)]));
        let view = column_view(&a).unwrap();
        assert!(view.is_zero_copy());
        assert_eq!(view.value(0), 1.5);
        assert!(view.value(1).is_nan());
        assert_eq!(view.value(2), 3.5);
    }

    #[test]
    fn unary_direct_matches_generic_kernel() {
        let batch = RecordBatch::try_from_iter(vec![
            (
                "u8",
                Arc::new(UInt8Array::from(vec![0_u8, 1, 2, 10, 255])) as ArrayRef,
            ),
            (
                "f64",
                Arc::new(Float64Array::from(vec![-3.0, -1.0, 0.0, 2.0, 8.0]))
                    as ArrayRef,
            ),
        ])
        .unwrap();
        let specs = vec![
            FeatureSpec {
                name: "u8_log".into(),
                family: "shape".into(),
                operator: Operator::SignedLog1p,
                inputs: vec![0],
                depth: 1,
                estimated_cardinality: 256,
                output_kind: crate::types::OutputKind::Numeric,
                priority: 1.0,
            },
            FeatureSpec {
                name: "f64_log".into(),
                family: "shape".into(),
                operator: Operator::SignedLog1p,
                inputs: vec![1],
                depth: 1,
                estimated_cardinality: 5,
                output_kind: crate::types::OutputKind::Numeric,
                priority: 1.0,
            },
            FeatureSpec {
                name: "f64_positive".into(),
                family: "flags".into(),
                operator: Operator::PositiveFlag,
                inputs: vec![1],
                depth: 1,
                estimated_cardinality: 2,
                output_kind: crate::types::OutputKind::Flag,
                priority: 1.0,
            },
        ];
        let required = required_inputs(&specs, &[]);
        let program = cpu::compile_checksum_program(&specs);
        let generic = kernel_checksum_ordered_batch(
            &batch,
            &required,
            &specs,
            &[],
            &[],
            KernelStrategy::FeatureParallel,
            &program,
        )
        .unwrap();
        let direct = kernel_checksum_ordered_batch(
            &batch,
            &required,
            &specs,
            &[],
            &[],
            KernelStrategy::UnaryDirect,
            &program,
        )
        .unwrap();
        assert!((generic - direct).abs() <= 1.0e-24);
    }

    #[test]
    fn utf8_column_view_hashes_without_staging_copy() {
        let a: ArrayRef = Arc::new(StringArray::from(vec![Some("a"), None, Some("b")]));
        let view = column_view(&a).unwrap();
        assert!(view.is_zero_copy());
        assert!(view.value(0).is_finite());
        assert!(view.value(1).is_nan());
        assert_ne!(view.value(0), view.value(2));
    }
}
