//! Scores a JSON list of texts with the candle model and writes token ids, logits and
//! probabilities, in the same layout as `tools/parity.py reference`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail, ensure};
use candle_core::{DType, Device, Tensor};
use candle_roberta_parity::input::Batch;
use candle_roberta_parity::model::{Classifier, Trace};
use candle_roberta_parity::numerics::Numerics;
use clap::Parser;
use serde::Serialize;
use tokenizers::{Tokenizer, TruncationParams};

#[derive(Parser)]
#[command(about = "Score texts with the candle RoBERTa classifier")]
struct Args {
    /// Directory with config.json, tokenizer.json and model.safetensors
    #[arg(long)]
    model_dir: PathBuf,
    /// JSON file with a list of strings
    #[arg(long)]
    texts: PathBuf,
    /// Output JSON
    #[arg(long)]
    out: PathBuf,
    /// f32 or bf16
    #[arg(long, default_value = "f32")]
    dtype: String,
    /// Comma separated: native, faithful, ln, attn, softmax, act, bias, rne, p32
    #[arg(long, default_value = "native")]
    numerics: String,
    /// Texts per batch, in input order, each batch padded to its longest row
    #[arg(long, default_value_t = 32)]
    batch: usize,
    /// Truncation length in tokens, special tokens included
    #[arg(long, default_value_t = 512)]
    max_len: usize,
    /// Write per-layer outputs of the first `trace_n` texts to this safetensors file
    #[arg(long)]
    trace: Option<PathBuf>,
    #[arg(long, default_value_t = 32)]
    trace_n: usize,
    /// cpu, metal or cuda (the last two need the matching cargo feature)
    #[arg(long, default_value = "cpu")]
    device: String,
}

#[derive(Serialize)]
struct Meta {
    backend: String,
    dtype: String,
    numerics: String,
    device: String,
    batch: usize,
    max_len: usize,
    texts: usize,
    labels: usize,
    multi_label: bool,
    seconds: f64,
}

#[derive(Serialize)]
struct Output {
    meta: Meta,
    ids: Vec<Vec<u32>>,
    logits: Vec<Vec<f32>>,
    probs: Vec<Vec<f32>>,
}

fn device(name: &str) -> Result<Device> {
    Ok(match name {
        "cpu" => Device::Cpu,
        "metal" => Device::new_metal(0)?,
        "cuda" => Device::new_cuda(0)?,
        other => bail!("device {other:?}: cpu, metal or cuda"),
    })
}

fn tokenize(dir: &Path, texts: &[String], max_len: usize) -> Result<Vec<Vec<u32>>> {
    let mut tok = Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| anyhow!(e))?;
    tok.with_padding(None)
        .with_truncation(Some(TruncationParams {
            max_length: max_len,
            ..Default::default()
        }))
        .map_err(|e| anyhow!(e))?;
    let encoded = tok
        .encode_batch(texts.to_vec(), true)
        .map_err(|e| anyhow!(e))?;
    Ok(encoded.iter().map(|e| e.get_ids().to_vec()).collect())
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(args.batch > 0, "--batch must be positive");
    let dtype = match args.dtype.as_str() {
        "f32" => DType::F32,
        "bf16" => DType::BF16,
        other => bail!("dtype {other:?}: f32 or bf16"),
    };
    let numerics = Numerics::parse(&args.numerics)?;
    let dev = device(&args.device)?;
    let texts: Vec<String> = serde_json::from_str(
        &std::fs::read_to_string(&args.texts).with_context(|| args.texts.display().to_string())?,
    )?;
    let ids = tokenize(&args.model_dir, &texts, args.max_len)?;
    let model = Classifier::load(&args.model_dir, &dev, dtype, numerics)?;
    let pad = model.config.pad_id;

    let started = Instant::now();
    let mut logits = Vec::with_capacity(ids.len());
    let mut probs = Vec::with_capacity(ids.len());
    for chunk in ids.chunks(args.batch) {
        let rows: Vec<&[u32]> = chunk.iter().map(Vec::as_slice).collect();
        let batch = Batch::new(&rows, pad, &dev)?;
        let l = model.forward(&batch, None)?;
        probs.extend(model.probabilities(&l)?.to_vec2::<f32>()?);
        logits.extend(l.to_vec2::<f32>()?);
    }
    let seconds = started.elapsed().as_secs_f64();

    if let Some(path) = &args.trace {
        let n = args.trace_n.min(ids.len());
        let rows: Vec<&[u32]> = ids[..n].iter().map(Vec::as_slice).collect();
        let batch = Batch::new(&rows, pad, &dev)?;
        let mut trace = Trace::new();
        model.forward(&batch, Some(&mut trace))?;
        let mut tensors: HashMap<String, Tensor> = HashMap::new();
        tensors.insert("ids".into(), batch.ids.to_dtype(DType::I64)?);
        // 1 at real tokens, 0 at padding
        let mask: Vec<f32> = rows
            .iter()
            .flat_map(|r| (0..batch.width).map(|c| if c < r.len() { 1.0 } else { 0.0 }))
            .collect();
        tensors.insert(
            "mask".into(),
            Tensor::from_vec(mask, (n, batch.width), &Device::Cpu)?,
        );
        for (name, t) in trace {
            tensors.insert(name, t.to_dtype(DType::F32)?);
        }
        candle_core::safetensors::save(&tensors, path)?;
    }

    let out = Output {
        meta: Meta {
            backend: "candle".into(),
            dtype: args.dtype.clone(),
            numerics: numerics.name(),
            device: args.device.clone(),
            batch: args.batch,
            max_len: args.max_len,
            texts: texts.len(),
            labels: model.config.labels,
            multi_label: model.config.multi_label,
            seconds,
        },
        ids,
        logits,
        probs,
    };
    if let Some(parent) = args.out.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&args.out, serde_json::to_string(&out)?)?;
    eprintln!(
        "{} texts, {} {}, {:.1}s -> {}",
        out.meta.texts,
        out.meta.dtype,
        out.meta.numerics,
        seconds,
        args.out.display()
    );
    Ok(())
}
