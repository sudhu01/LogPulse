//! Native Rust two-pass Parquet template-mining pipeline.
//!
//! Pass 1: reads only the `message` column, masks in parallel with Rayon, and feeds
//!         masked strings sequentially into Drain (preserving exact order semantics).
//! Pass 2: streams full batches from `raw_events.parquet`, extracts template parameters
//!         in parallel into zero-copy Arrow `ListArray`s, accumulates template metrics
//!         in memory (avoiding a 3rd DuckDB scan), and writes `events.parquet`,
//!         `templates.parquet`, and compressed Drain state.

use std::fs::File;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use arrow_array::builder::{Int32Builder, Int64Builder, ListBuilder, StringBuilder, TimestampMicrosecondBuilder};
use arrow_array::{Array, ArrayRef, Int32Array, ListArray, RecordBatch, StringArray, TimestampMicrosecondArray};
use arrow_buffer::{Buffer, OffsetBuffer, ScalarBuffer};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::{ArrowWriter, ProjectionMask};
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::drain::{extract_params_into, variable_positions, CachedDrainParser, EMPTY_MESSAGE};
use crate::masking::Masker;

pub struct ParseStats {
    pub dataset: String,
    pub events: usize,
    pub templates: usize,
    pub distinct_masked_messages: usize,
    pub cache_hit_rate: f64,
    pub mine_seconds: f64,
    pub seconds: f64,
}

#[derive(Default)]
struct TemplateAgg {
    count: i64,
    first_seen: i64,
    last_seen: i64,
    services: FxHashSet<String>,
}

struct ParamChunk {
    bytes: Vec<u8>,
    str_lens: Vec<i32>,
    list_lens: Vec<i32>,
}

fn build_params_list_array(
    messages: &StringArray,
    tids: &[i32],
    positions_by_tid: &[Vec<usize>],
) -> Result<ArrayRef, String> {
    let n = tids.len();
    const CHUNK_ROWS: usize = 8192;
    let n_chunks = n.div_ceil(CHUNK_ROWS);

    let chunks: Vec<ParamChunk> = (0..n_chunks)
        .into_par_iter()
        .map(|ci| {
            let start = ci * CHUNK_ROWS;
            let end = (start + CHUNK_ROWS).min(n);
            let len = end - start;
            let mut bytes = Vec::with_capacity(len * 16);
            let mut str_lens = Vec::with_capacity(len * 2);
            let mut list_lens = Vec::with_capacity(len);
            let mut scratch: Vec<&str> = Vec::with_capacity(16);

            for row in start..end {
                let tid = tids[row] as usize;
                let positions = &positions_by_tid[tid];
                if positions.is_empty() || messages.is_null(row) {
                    list_lens.push(0);
                    continue;
                }
                let msg = messages.value(row);
                extract_params_into(msg, positions, &mut scratch);
                list_lens.push(scratch.len() as i32);
                for tok in &scratch {
                    bytes.extend_from_slice(tok.as_bytes());
                    str_lens.push(tok.len() as i32);
                }
            }
            ParamChunk {
                bytes,
                str_lens,
                list_lens,
            }
        })
        .collect();

    let total_bytes: usize = chunks.iter().map(|c| c.bytes.len()).sum();
    let total_strs: usize = chunks.iter().map(|c| c.str_lens.len()).sum();

    let mut all_bytes = Vec::with_capacity(total_bytes);
    let mut str_offsets = Vec::with_capacity(total_strs + 1);
    let mut list_offsets = Vec::with_capacity(n + 1);
    str_offsets.push(0i32);
    list_offsets.push(0i32);

    let mut cur_byte_off: i32 = 0;
    let mut cur_str_off: i32 = 0;

    for chunk in chunks {
        all_bytes.extend_from_slice(&chunk.bytes);
        for slen in chunk.str_lens {
            cur_byte_off += slen;
            str_offsets.push(cur_byte_off);
        }
        for llen in chunk.list_lens {
            cur_str_off += llen;
            list_offsets.push(cur_str_off);
        }
    }

    let str_values = unsafe {
        // SAFETY: all slices pushed into `all_bytes` came from valid UTF-8 `&str` tokens,
        // and `str_offsets` are monotonically non-decreasing byte boundaries.
        StringArray::new_unchecked(
            OffsetBuffer::new_unchecked(ScalarBuffer::from(str_offsets)),
            Buffer::from_vec(all_bytes),
            None,
        )
    };

    let list_field = Arc::new(Field::new("item", DataType::Utf8, true));
    let list_array = ListArray::try_new(
        list_field,
        OffsetBuffer::new(ScalarBuffer::from(list_offsets)),
        Arc::new(str_values),
        None,
    )
    .map_err(|e| format!("failed to construct params ListArray: {e}"))?;

    Ok(Arc::new(list_array))
}

fn replace_file(tmp: &Path, dst: &Path) -> Result<(), String> {
    #[cfg(windows)]
    {
        if dst.exists() {
            std::fs::remove_file(dst)
                .map_err(|e| format!("failed to remove existing {}: {e}", dst.display()))?;
        }
    }
    std::fs::rename(tmp, dst).map_err(|e| {
        format!(
            "failed to move {} -> {}: {e}",
            tmp.display(),
            dst.display()
        )
    })
}

#[allow(clippy::too_many_arguments)]
pub fn parse_parquet_dataset(
    dataset: &str,
    source_path: &Path,
    events_path: &Path,
    templates_path: &Path,
    state_path: &Path,
    depth: usize,
    sim_th: f64,
    max_children: usize,
    batch_size: usize,
    masker: Masker,
) -> Result<ParseStats, String> {
    let started = Instant::now();
    let mut parser = CachedDrainParser::new(depth, sim_th, max_children, masker)?;

    // -----------------------------------------------------------------------
    // Pass 1: Read only `message` column, mask in parallel, mine sequentially.
    // -----------------------------------------------------------------------
    let file_p1 = File::open(source_path)
        .map_err(|e| format!("failed to open {}: {e}", source_path.display()))?;
    let builder_p1 = ParquetRecordBatchReaderBuilder::try_new(file_p1)
        .map_err(|e| format!("failed to read parquet metadata: {e}"))?;
    let total_rows = builder_p1.metadata().file_metadata().num_rows() as usize;
    let arrow_schema_p1 = builder_p1.schema().clone();
    let msg_col_idx = arrow_schema_p1
        .index_of("message")
        .map_err(|e| format!("source parquet missing 'message' column: {e}"))?;
    let proj_mask = ProjectionMask::roots(builder_p1.parquet_schema(), [msg_col_idx]);

    let reader_p1 = builder_p1
        .with_projection(proj_mask)
        .with_batch_size(batch_size)
        .build()
        .map_err(|e| format!("failed to build Pass 1 parquet reader: {e}"))?;

    let mut template_ids: Vec<i32> = Vec::with_capacity(total_rows);
    let masker_ref = parser.masker.clone();

    for batch_res in reader_p1 {
        let batch = batch_res.map_err(|e| format!("Pass 1 read error: {e}"))?;
        let msg_arr = batch
            .column(0)
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| "expected Utf8 'message' column".to_string())?;
        let n = msg_arr.len();

        // Parallel masking in chunks with a small chunk-local raw->masked shortcut.
        const MASK_CHUNK: usize = 4096;
        let n_chunks = n.div_ceil(MASK_CHUNK);
        let masked_chunks: Vec<Vec<String>> = (0..n_chunks)
            .into_par_iter()
            .map(|ci| {
                let start = ci * MASK_CHUNK;
                let end = (start + MASK_CHUNK).min(n);
                let mut local_raw: FxHashMap<&str, String> = FxHashMap::default();
                let mut out = Vec::with_capacity(end - start);
                for row in start..end {
                    let msg = if msg_arr.is_null(row) {
                        ""
                    } else {
                        msg_arr.value(row)
                    };
                    if let Some(cached) = local_raw.get(msg) {
                        out.push(cached.clone());
                        continue;
                    }
                    let masked_cow = masker_ref.mask(msg);
                    let trimmed = masked_cow.trim();
                    let key = if trimmed.is_empty() {
                        EMPTY_MESSAGE.to_string()
                    } else {
                        trimmed.to_string()
                    };
                    if local_raw.len() < 2048 {
                        local_raw.insert(msg, key.clone());
                    }
                    out.push(key);
                }
                out
            })
            .collect();

        // Sequential Drain mining in exact row order.
        for chunk in masked_chunks {
            for key in &chunk {
                let tid = parser.add_premasked(key);
                template_ids.push(tid);
            }
        }
    }

    let mine_seconds = started.elapsed().as_secs_f64();

    let template_list = parser.drain.template_vec();
    let max_tid = parser.drain.num_clusters();
    let mut positions_by_tid: Vec<Vec<usize>> = vec![Vec::new(); max_tid + 1];
    let mut template_text_by_tid: Vec<String> = vec![String::new(); max_tid + 1];
    for (tid, text) in template_list {
        positions_by_tid[tid as usize] = variable_positions(&text);
        template_text_by_tid[tid as usize] = text;
    }

    // -----------------------------------------------------------------------
    // Pass 2: Stream full batches, extract params in parallel, write events
    //         and accumulate per-template stats in memory.
    // -----------------------------------------------------------------------
    if let Some(parent) = events_path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    }
    let events_tmp = events_path.with_extension("tmp");

    let file_p2 = File::open(source_path)
        .map_err(|e| format!("failed to reopen {}: {e}", source_path.display()))?;
    let builder_p2 = ParquetRecordBatchReaderBuilder::try_new(file_p2)
        .map_err(|e| format!("failed to read Pass 2 metadata: {e}"))?;
    let raw_schema = builder_p2.schema().clone();
    let split_at = raw_schema
        .index_of("request_id")
        .map_err(|e| format!("missing 'request_id' column: {e}"))?;
    let msg_idx = raw_schema
        .index_of("message")
        .map_err(|e| format!("missing 'message' column: {e}"))?;
    let ts_idx = raw_schema
        .index_of("ts")
        .map_err(|e| format!("missing 'ts' column: {e}"))?;
    let svc_idx = raw_schema
        .index_of("service")
        .map_err(|e| format!("missing 'service' column: {e}"))?;

    let mut event_fields: Vec<Arc<Field>> = Vec::with_capacity(raw_schema.fields().len() + 2);
    for f in &raw_schema.fields()[..split_at] {
        event_fields.push(f.clone());
    }
    event_fields.push(Arc::new(Field::new("template_id", DataType::Int32, true)));
    event_fields.push(Arc::new(Field::new(
        "params",
        DataType::List(Arc::new(Field::new("item", DataType::Utf8, true))),
        true,
    )));
    for f in &raw_schema.fields()[split_at..] {
        event_fields.push(f.clone());
    }
    let event_schema = Arc::new(Schema::new(event_fields));

    let zstd_level = ZstdLevel::try_new(1).map_err(|e| format!("invalid zstd level: {e}"))?;
    let writer_props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(zstd_level))
        .build();

    let reader_p2 = builder_p2
        .with_batch_size(batch_size)
        .build()
        .map_err(|e| format!("failed to build Pass 2 parquet reader: {e}"))?;

    let mut aggs: Vec<TemplateAgg> = (0..=max_tid).map(|_| TemplateAgg::default()).collect();
    let mut offset = 0usize;

    {
        let out_file = File::create(&events_tmp)
            .map_err(|e| format!("failed to create {}: {e}", events_tmp.display()))?;
        let mut writer = ArrowWriter::try_new(out_file, event_schema.clone(), Some(writer_props.clone()))
            .map_err(|e| format!("failed to initialize events ArrowWriter: {e}"))?;

        for batch_res in reader_p2 {
            let batch = batch_res.map_err(|e| format!("Pass 2 read error: {e}"))?;
            let n = batch.num_rows();
            let batch_tids = &template_ids[offset..offset + n];
            offset += n;

            let msg_arr = batch
                .column(msg_idx)
                .as_any()
                .downcast_ref::<StringArray>()
                .ok_or_else(|| "expected Utf8 'message' column".to_string())?;
            let ts_arr = batch
                .column(ts_idx)
                .as_any()
                .downcast_ref::<TimestampMicrosecondArray>()
                .ok_or_else(|| "expected Timestamp(us) 'ts' column".to_string())?;
            let svc_arr = batch
                .column(svc_idx)
                .as_any()
                .downcast_ref::<StringArray>()
                .ok_or_else(|| "expected Utf8 'service' column".to_string())?;

            // Parallel param extraction -> Arrow ListArray
            let params_col = build_params_list_array(msg_arr, batch_tids, &positions_by_tid)?;

            // Accumulate per-template stats in O(n) with direct array indexing
            for row in 0..n {
                let tid = batch_tids[row] as usize;
                let agg = &mut aggs[tid];
                let ts = ts_arr.value(row);
                if agg.count == 0 {
                    agg.first_seen = ts;
                    agg.last_seen = ts;
                } else {
                    if ts < agg.first_seen {
                        agg.first_seen = ts;
                    }
                    if ts > agg.last_seen {
                        agg.last_seen = ts;
                    }
                }
                agg.count += 1;
                if !svc_arr.is_null(row) {
                    let svc = svc_arr.value(row);
                    if !agg.services.contains(svc) {
                        agg.services.insert(svc.to_string());
                    }
                }
            }

            let tid_col: ArrayRef = Arc::new(Int32Array::from(batch_tids.to_vec()));
            let mut out_cols: Vec<ArrayRef> = Vec::with_capacity(event_schema.fields().len());
            for c in &batch.columns()[..split_at] {
                out_cols.push(c.clone());
            }
            out_cols.push(tid_col);
            out_cols.push(params_col);
            for c in &batch.columns()[split_at..] {
                out_cols.push(c.clone());
            }

            let out_batch = RecordBatch::try_new(event_schema.clone(), out_cols)
                .map_err(|e| format!("failed to build output RecordBatch: {e}"))?;
            writer
                .write(&out_batch)
                .map_err(|e| format!("failed to write events batch: {e}"))?;
        }

        writer
            .close()
            .map_err(|e| format!("failed to close events parquet writer: {e}"))?;
    }

    replace_file(&events_tmp, events_path)?;

    // -----------------------------------------------------------------------
    // Write templates.parquet directly from in-memory aggregates.
    // -----------------------------------------------------------------------
    write_templates_parquet(
        dataset,
        templates_path,
        &template_text_by_tid,
        &aggs,
        writer_props,
    )?;

    // Save compressed Drain state.
    parser.drain.save_state(state_path)?;

    Ok(ParseStats {
        dataset: dataset.to_string(),
        events: offset,
        templates: max_tid,
        distinct_masked_messages: parser.masked_cache.len(),
        cache_hit_rate: parser.cache_hit_rate(),
        mine_seconds,
        seconds: started.elapsed().as_secs_f64(),
    })
}

fn write_templates_parquet(
    dataset: &str,
    templates_path: &Path,
    template_text_by_tid: &[String],
    aggs: &[TemplateAgg],
    writer_props: WriterProperties,
) -> Result<(), String> {
    if let Some(parent) = templates_path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    }
    let tmp = templates_path.with_extension("tmp");

    let utc: Arc<str> = Arc::from("UTC");
    let ts_type = DataType::Timestamp(TimeUnit::Microsecond, Some(utc.clone()));
    let schema = Arc::new(Schema::new(vec![
        Field::new("template_id", DataType::Int32, true),
        Field::new("dataset", DataType::Utf8, true),
        Field::new("template", DataType::Utf8, true),
        Field::new("count", DataType::Int64, true),
        Field::new("first_seen", ts_type.clone(), true),
        Field::new("last_seen", ts_type, true),
        Field::new(
            "services",
            DataType::List(Arc::new(Field::new("item", DataType::Utf8, true))),
            true,
        ),
    ]));

    let mut tid_b = Int32Builder::new();
    let mut ds_b = StringBuilder::new();
    let mut tpl_b = StringBuilder::new();
    let mut cnt_b = Int64Builder::new();
    let mut first_b = TimestampMicrosecondBuilder::new().with_timezone(utc.clone());
    let mut last_b = TimestampMicrosecondBuilder::new().with_timezone(utc);
    let mut svc_b = ListBuilder::new(StringBuilder::new());

    for tid in 1..aggs.len() {
        let agg = &aggs[tid];
        if agg.count == 0 {
            continue;
        }
        tid_b.append_value(tid as i32);
        ds_b.append_value(dataset);
        tpl_b.append_value(&template_text_by_tid[tid]);
        cnt_b.append_value(agg.count);
        first_b.append_value(agg.first_seen);
        last_b.append_value(agg.last_seen);

        let mut services: Vec<&str> = agg.services.iter().map(|s| s.as_str()).collect();
        services.sort_unstable();
        for svc in services {
            svc_b.values().append_value(svc);
        }
        svc_b.append(true);
    }

    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(tid_b.finish()),
            Arc::new(ds_b.finish()),
            Arc::new(tpl_b.finish()),
            Arc::new(cnt_b.finish()),
            Arc::new(first_b.finish()),
            Arc::new(last_b.finish()),
            Arc::new(svc_b.finish()),
        ],
    )
    .map_err(|e| format!("failed to build templates RecordBatch: {e}"))?;

    {
        let out_file = File::create(&tmp)
            .map_err(|e| format!("failed to create {}: {e}", tmp.display()))?;
        let mut writer = ArrowWriter::try_new(out_file, schema, Some(writer_props))
            .map_err(|e| format!("failed to create templates ArrowWriter: {e}"))?;
        writer
            .write(&batch)
            .map_err(|e| format!("failed to write templates batch: {e}"))?;
        writer
            .close()
            .map_err(|e| format!("failed to close templates writer: {e}"))?;
    }

    replace_file(&tmp, templates_path)
}
