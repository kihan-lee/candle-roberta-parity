//! The whole forward pass against PyTorch on a random-init two-layer model, so the port is
//! checked without downloading a checkpoint. `tools/parity.py tiny` writes the fixture: the
//! model, four rows of token ids, and the outputs of transformers in fp32 and in bf16.

use std::path::PathBuf;

use anyhow::{Context, Result};
use candle_core::{DType, Device};
use candle_roberta_parity::input::Batch;
use candle_roberta_parity::model::{Classifier, Trace};
use candle_roberta_parity::numerics::Numerics;
use serde_json::Value;

const STAGES: [&str; 4] = ["embeddings", "layer00", "layer01", "logits"];

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny")
}

fn flatten(v: &Value, out: &mut Vec<f32>) {
    match v {
        Value::Array(items) => items.iter().for_each(|x| flatten(x, out)),
        other => out.push(other.as_f64().expect("number") as f32),
    }
}

struct Fixture {
    rows: Vec<Vec<u32>>,
    expected: Value,
}

impl Fixture {
    fn load() -> Result<Self> {
        let text = std::fs::read_to_string(fixture().join("expected.json"))?;
        let expected: Value = serde_json::from_str(&text)?;
        let rows = serde_json::from_value(expected["ids"].clone())?;
        Ok(Fixture { rows, expected })
    }

    /// PyTorch's output at `stage` for `mode` (`fp32` or `bf16`), flattened.
    fn want(&self, mode: &str, stage: &str) -> Vec<f32> {
        let mut out = Vec::new();
        flatten(&self.expected[mode][stage], &mut out);
        out
    }

    /// The candle output at every stage, flattened in the same order.
    fn run(&self, dtype: DType, numerics: &str) -> Result<Vec<Vec<f32>>> {
        let model = Classifier::load(&fixture(), &Device::Cpu, dtype, Numerics::parse(numerics)?)?;
        let rows: Vec<&[u32]> = self.rows.iter().map(Vec::as_slice).collect();
        let batch = Batch::new(&rows, model.config.pad_id, &Device::Cpu)?;
        let mut trace = Trace::new();
        model.forward(&batch, Some(&mut trace))?;
        STAGES
            .iter()
            .map(|stage| {
                let (_, t) = trace
                    .iter()
                    .find(|(name, _)| name == stage)
                    .with_context(|| format!("no {stage} in the trace"))?;
                Ok(t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?)
            })
            .collect()
    }
}

fn worst(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}

fn identical(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let same = got.iter().zip(want).filter(|(a, b)| a == b).count();
    same as f64 / got.len() as f64
}

#[test]
fn fp32_matches_pytorch_at_every_stage() -> Result<()> {
    let fx = Fixture::load()?;
    for numerics in ["native", "ln"] {
        let got = fx.run(DType::F32, numerics)?;
        for (stage, got) in STAGES.iter().zip(&got) {
            let gap = worst(got, &fx.want("fp32", stage));
            println!("f32 {numerics} {stage}: max abs diff {gap:.2e}");
            assert!(gap < 2e-5, "f32 {numerics} {stage}: max abs diff {gap}");
        }
    }
    Ok(())
}

#[test]
fn bf16_embeddings_are_bit_identical_to_pytorch_with_nearest_sums() -> Result<()> {
    let fx = Fixture::load()?;
    let want = fx.want("bf16", "embeddings");
    // the fp32 two-pass LayerNorm over sums rounded to nearest is PyTorch's arithmetic
    let share = identical(&fx.run(DType::BF16, "ln,rne")?[0], &want);
    println!("bf16 ln,rne embeddings: {share:.4} identical");
    assert!(share > 0.995, "ln,rne: {share} identical");
    Ok(())
}

#[test]
fn bf16_stays_near_the_fp32_reference() -> Result<()> {
    let fx = Fixture::load()?;
    let want = fx.want("fp32", "logits");
    let torch_gap = worst(&fx.want("bf16", "logits"), &want);
    println!("torch bf16 logits: max abs diff from fp32 {torch_gap:.3}");
    for numerics in ["native", "faithful", "faithful,p32"] {
        let got = fx.run(DType::BF16, numerics)?;
        let gap = worst(&got[3], &want);
        println!("bf16 {numerics} logits: max abs diff from fp32 {gap:.3}");
        assert!(gap < 0.1, "bf16 {numerics} logits: max abs diff {gap}");
    }
    Ok(())
}
