//! `RobertaForSequenceClassification` in candle.
//!
//! The computation follows transformers:
//! - position ids come from the token ids (see [`crate::input::position_ids`])
//! - the embeddings are summed as `(word + token_type) + position`; in bf16 the order of
//!   the two additions changes the rounding
//! - the activation is the erf GELU (`hidden_act: gelu`); candle's `gelu()` is the tanh
//!   approximation and is not used
//! - the head is `RobertaClassificationHead`: first token, dense, tanh, out_proj
//!
//! [`Numerics`] decides which operations of a bf16 forward pass run in fp32.

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use candle_core::{D, DType, Device, IndexOp, Module, Tensor};
use candle_nn::{Embedding, VarBuilder};
use serde_json::Value;

use crate::input::Batch;
use crate::numerics::Numerics;

/// Per-layer outputs collected during a forward pass, in order: `embeddings`, `layer00`,
/// `layer01`, ..., `logits`.
pub type Trace = Vec<(String, Tensor)>;

#[derive(Clone, Debug)]
pub struct Config {
    pub vocab: usize,
    pub hidden: usize,
    pub heads: usize,
    pub layers: usize,
    pub intermediate: usize,
    pub max_positions: usize,
    pub type_vocab: usize,
    pub eps: f64,
    pub pad_id: u32,
    pub labels: usize,
    /// `problem_type: multi_label_classification`: one sigmoid per label instead of a
    /// softmax over the labels.
    pub multi_label: bool,
}

impl Config {
    pub fn from_json(v: &Value) -> Result<Self> {
        let get = |k: &str| {
            v[k].as_u64()
                .map(|n| n as usize)
                .with_context(|| format!("config.json: {k}"))
        };
        let kind = v["model_type"].as_str().unwrap_or("");
        ensure!(
            kind == "roberta" || kind == "xlm-roberta",
            "model_type {kind:?} is not a RoBERTa family model"
        );
        ensure!(
            v["hidden_act"] == "gelu",
            "only hidden_act gelu is implemented, got {}",
            v["hidden_act"]
        );
        if let Some(p) = v["position_embedding_type"].as_str() {
            ensure!(p == "absolute", "position_embedding_type {p:?}");
        }
        Ok(Config {
            vocab: get("vocab_size")?,
            hidden: get("hidden_size")?,
            heads: get("num_attention_heads")?,
            layers: get("num_hidden_layers")?,
            intermediate: get("intermediate_size")?,
            max_positions: get("max_position_embeddings")?,
            type_vocab: get("type_vocab_size").unwrap_or(1),
            eps: v["layer_norm_eps"]
                .as_f64()
                .context("config.json: layer_norm_eps")?,
            pad_id: get("pad_token_id")? as u32,
            labels: v["id2label"].as_object().map(|m| m.len()).unwrap_or(2),
            multi_label: v["problem_type"] == "multi_label_classification",
        })
    }
}

/// LayerNorm the way PyTorch computes it: the mean, then the variance of the centered
/// values, then `(x - mean) / sqrt(var + eps) * weight + bias`. All inputs are fp32.
pub fn layer_norm_two_pass(
    x: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    eps: f64,
) -> candle_core::Result<Tensor> {
    let centered = x.broadcast_sub(&x.mean_keepdim(D::Minus1)?)?;
    let var = centered.sqr()?.mean_keepdim(D::Minus1)?;
    let rstd = (var + eps)?.sqrt()?.recip()?;
    centered
        .broadcast_mul(&rstd)?
        .broadcast_mul(weight)?
        .broadcast_add(bias)
}

/// `a + b` for two tensors of the same reduced-precision dtype, computed in fp32 and rounded
/// to nearest once. The fp32 sum of two bf16 or f16 values is exact unless their exponents
/// are far apart, so this is the correctly rounded sum.
pub fn add_nearest(a: &Tensor, b: &Tensor) -> candle_core::Result<Tensor> {
    a.to_dtype(DType::F32)?
        .broadcast_add(&b.to_dtype(DType::F32)?)?
        .to_dtype(a.dtype())
}

/// Embedding sum in the order transformers uses: `(word + token_type) + position`. With
/// `nearest`, both additions go through [`add_nearest`].
pub fn embedding_sum(
    word: &Tensor,
    token_type: &Tensor,
    position: &Tensor,
    nearest: bool,
) -> candle_core::Result<Tensor> {
    if nearest {
        add_nearest(&add_nearest(word, token_type)?, position)
    } else {
        word.broadcast_add(token_type)? + position
    }
}

struct Precision {
    dtype: DType,
    numerics: Numerics,
}

impl Precision {
    /// Whether an operation guarded by `flag` leaves the model dtype for fp32. An fp32
    /// model is already there.
    fn widen(&self, flag: bool) -> bool {
        flag && self.dtype != DType::F32
    }

    /// Residual sum of two model-dtype tensors.
    fn add(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        Ok(if self.widen(self.numerics.rne) {
            add_nearest(a, b)?
        } else {
            (a + b)?
        })
    }
}

/// The parameters in the model dtype, and the ones the fp32 paths read: the fp32 originals
/// with `p32`, otherwise the same dtype-rounded values converted back to fp32.
struct Params<'a> {
    main: VarBuilder<'a>,
    wide: VarBuilder<'a>,
}

impl<'a> Params<'a> {
    fn pp(&self, name: &str) -> Params<'a> {
        Params {
            main: self.main.pp(name),
            wide: self.wide.pp(name),
        }
    }
}

struct Dense {
    /// Transposed weight, `(in, out)`.
    wt: Tensor,
    /// The same dtype-rounded weight in fp32, kept only for the single-rounding path.
    wt32: Option<Tensor>,
    b: Tensor,
    b32: Tensor,
}

impl Dense {
    fn load(p: &Params, px: &Precision, din: usize, dout: usize) -> Result<Self> {
        let wt = p.main.get((dout, din), "weight")?.t()?.contiguous()?;
        let wt32 = if px.widen(px.numerics.bias) {
            Some(wt.to_dtype(DType::F32)?)
        } else {
            None
        };
        Ok(Dense {
            wt,
            wt32,
            b: p.main.get(dout, "bias")?,
            b32: p.wide.get(dout, "bias")?.to_dtype(DType::F32)?,
        })
    }

    fn forward(&self, x: &Tensor, px: &Precision) -> Result<Tensor> {
        let mut dims = x.dims().to_vec();
        let din = *dims.last().context("scalar input to a linear layer")?;
        let x = x.reshape((x.elem_count() / din, din))?;
        let y = if let Some(wt32) = &self.wt32 {
            // one rounding: the product and the bias are summed in fp32
            x.to_dtype(DType::F32)?
                .matmul(wt32)?
                .broadcast_add(&self.b32)?
                .to_dtype(px.dtype)?
        } else if px.widen(px.numerics.rne) {
            // two roundings, both to nearest: the matmul result, then the sum
            x.matmul(&self.wt)?
                .to_dtype(DType::F32)?
                .broadcast_add(&self.b32)?
                .to_dtype(px.dtype)?
        } else {
            x.matmul(&self.wt)?.broadcast_add(&self.b)?
        };
        *dims.last_mut().unwrap() = self.wt.dim(1)?;
        Ok(y.reshape(dims)?)
    }
}

struct Norm {
    w: Tensor,
    b: Tensor,
    w32: Tensor,
    b32: Tensor,
    eps: f64,
}

impl Norm {
    fn load(p: &Params, dim: usize, eps: f64) -> Result<Self> {
        Ok(Norm {
            w: p.main.get(dim, "weight")?,
            b: p.main.get(dim, "bias")?,
            w32: p.wide.get(dim, "weight")?.to_dtype(DType::F32)?,
            b32: p.wide.get(dim, "bias")?.to_dtype(DType::F32)?,
            eps,
        })
    }

    fn forward(&self, x: &Tensor, px: &Precision) -> Result<Tensor> {
        if !px.numerics.ln {
            let x = x.contiguous()?;
            return Ok(candle_nn::ops::layer_norm(
                &x,
                &self.w,
                &self.b,
                self.eps as f32,
            )?);
        }
        let x32 = x.to_dtype(DType::F32)?;
        Ok(layer_norm_two_pass(&x32, &self.w32, &self.b32, self.eps)?.to_dtype(px.dtype)?)
    }
}

/// Applies `f` in fp32 and rounds once (`act`), or applies it in the model dtype.
fn activation(
    x: &Tensor,
    px: &Precision,
    f: impl Fn(&Tensor) -> candle_core::Result<Tensor>,
) -> Result<Tensor> {
    if px.widen(px.numerics.act) {
        Ok(f(&x.to_dtype(DType::F32)?)?.to_dtype(px.dtype)?)
    } else {
        Ok(f(x)?)
    }
}

struct Block {
    query: Dense,
    key: Dense,
    value: Dense,
    attn_out: Dense,
    attn_norm: Norm,
    up: Dense,
    down: Dense,
    out_norm: Norm,
    heads: usize,
    head_dim: usize,
}

impl Block {
    fn load(p: &Params, px: &Precision, c: &Config) -> Result<Self> {
        ensure!(
            c.hidden.is_multiple_of(c.heads),
            "hidden {} is not a multiple of heads {}",
            c.hidden,
            c.heads
        );
        let (h, m) = (c.hidden, c.intermediate);
        let sa = p.pp("attention.self");
        Ok(Block {
            query: Dense::load(&sa.pp("query"), px, h, h)?,
            key: Dense::load(&sa.pp("key"), px, h, h)?,
            value: Dense::load(&sa.pp("value"), px, h, h)?,
            attn_out: Dense::load(&p.pp("attention.output.dense"), px, h, h)?,
            attn_norm: Norm::load(&p.pp("attention.output.LayerNorm"), h, c.eps)?,
            up: Dense::load(&p.pp("intermediate.dense"), px, h, m)?,
            down: Dense::load(&p.pp("output.dense"), px, m, h)?,
            out_norm: Norm::load(&p.pp("output.LayerNorm"), h, c.eps)?,
            heads: c.heads,
            head_dim: h / c.heads,
        })
    }

    fn forward(&self, x: &Tensor, mask_bias: &Tensor, px: &Precision) -> Result<Tensor> {
        let (b, t, _) = x.dims3()?;
        let split = |y: Tensor| -> Result<Tensor> {
            Ok(y.reshape((b, t, self.heads, self.head_dim))?
                .transpose(1, 2)?
                .contiguous()?)
        };
        let q = split(self.query.forward(x, px)?)?;
        let k = split(self.key.forward(x, px)?)?;
        let v = split(self.value.forward(x, px)?)?;
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let probs = if px.dtype == DType::F32 || px.widen(px.numerics.attn) {
            let q = q.to_dtype(DType::F32)?;
            let k = k.to_dtype(DType::F32)?;
            let scores = (q.matmul(&k.t()?)? * scale)?.broadcast_add(mask_bias)?;
            candle_nn::ops::softmax_last_dim(&scores)?.to_dtype(px.dtype)?
        } else {
            let bias = mask_bias.to_dtype(px.dtype)?;
            let scores = (q.matmul(&k.t()?)? * scale)?.broadcast_add(&bias)?;
            if px.numerics.softmax {
                // scores as the model dtype rounded them, softmax over them in fp32
                candle_nn::ops::softmax_last_dim(&scores.to_dtype(DType::F32)?)?
                    .to_dtype(px.dtype)?
            } else {
                candle_nn::ops::softmax_last_dim(&scores)?
            }
        };
        let context =
            probs
                .matmul(&v)?
                .transpose(1, 2)?
                .reshape((b, t, self.heads * self.head_dim))?;
        let attended = self
            .attn_norm
            .forward(&px.add(&self.attn_out.forward(&context, px)?, x)?, px)?;
        let inner = activation(&self.up.forward(&attended, px)?, px, |y| y.gelu_erf())?;
        self.out_norm
            .forward(&px.add(&self.down.forward(&inner, px)?, &attended)?, px)
    }
}

pub struct Classifier {
    pub config: Config,
    pub dtype: DType,
    pub numerics: Numerics,
    device: Device,
    word: Embedding,
    position: Embedding,
    token_type: Tensor,
    emb_norm: Norm,
    blocks: Vec<Block>,
    head_dense: Dense,
    head_out: Dense,
}

impl Classifier {
    /// Loads `config.json` and `model.safetensors` from `dir`.
    pub fn load(dir: &Path, device: &Device, dtype: DType, numerics: Numerics) -> Result<Self> {
        ensure!(
            matches!(dtype, DType::F32 | DType::BF16 | DType::F16),
            "dtype {dtype:?}: f32, bf16 or f16"
        );
        let text = std::fs::read_to_string(dir.join("config.json"))
            .with_context(|| format!("{}/config.json", dir.display()))?;
        let config = Config::from_json(&serde_json::from_str(&text)?)?;
        let files = [dir.join("model.safetensors")];
        // SAFETY: the checkpoint file is not modified while the process runs
        let main = unsafe { VarBuilder::from_mmaped_safetensors(&files, dtype, device)? };
        let wide = if numerics.p32 {
            // SAFETY: as above
            unsafe { VarBuilder::from_mmaped_safetensors(&files, DType::F32, device)? }
        } else {
            main.clone()
        };
        let root = Params { main, wide };
        let px = Precision { dtype, numerics };
        if !root
            .main
            .contains_tensor("roberta.embeddings.word_embeddings.weight")
        {
            bail!("no roberta.* tensors in {}", files[0].display());
        }
        let h = config.hidden;
        let emb = root.pp("roberta.embeddings");
        let word = emb.main.get((config.vocab, h), "word_embeddings.weight")?;
        let position = emb
            .main
            .get((config.max_positions, h), "position_embeddings.weight")?;
        let token_type = emb
            .main
            .get((config.type_vocab, h), "token_type_embeddings.weight")?
            .i(0)?;
        let emb_norm = Norm::load(&emb.pp("LayerNorm"), h, config.eps)?;
        let blocks = (0..config.layers)
            .map(|i| {
                Block::load(
                    &root.pp(&format!("roberta.encoder.layer.{i}")),
                    &px,
                    &config,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let head = root.pp("classifier");
        Ok(Classifier {
            head_dense: Dense::load(&head.pp("dense"), &px, h, h)?,
            head_out: Dense::load(&head.pp("out_proj"), &px, h, config.labels)?,
            word: Embedding::new(word, h),
            position: Embedding::new(position, h),
            token_type,
            emb_norm,
            blocks,
            config,
            dtype,
            numerics,
            device: device.clone(),
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Logits in fp32, `(batch, labels)`. With `trace`, the output of the embeddings and of
    /// every layer is collected in the model dtype, followed by the logits.
    pub fn forward(&self, batch: &Batch, mut trace: Option<&mut Trace>) -> Result<Tensor> {
        ensure!(
            batch.width + (self.config.pad_id as usize) < self.config.max_positions,
            "width {} exceeds the position table",
            batch.width
        );
        let px = Precision {
            dtype: self.dtype,
            numerics: self.numerics,
        };
        let summed = embedding_sum(
            &self.word.forward(&batch.ids)?,
            &self.token_type,
            &self.position.forward(&batch.pos)?,
            px.widen(px.numerics.rne),
        )?;
        let mut x = self.emb_norm.forward(&summed, &px)?;
        if let Some(t) = trace.as_deref_mut() {
            t.push(("embeddings".into(), x.clone()));
        }
        for (i, block) in self.blocks.iter().enumerate() {
            x = block.forward(&x, &batch.mask_bias, &px)?;
            if let Some(t) = trace.as_deref_mut() {
                t.push((format!("layer{i:02}"), x.clone()));
            }
        }
        let first = x.i((.., 0, ..))?.contiguous()?;
        let pooled = activation(&self.head_dense.forward(&first, &px)?, &px, |y| y.tanh())?;
        let logits = self.head_out.forward(&pooled, &px)?.to_dtype(DType::F32)?;
        if let Some(t) = trace {
            t.push(("logits".into(), logits.clone()));
        }
        Ok(logits)
    }

    /// Scores from fp32 logits: a sigmoid per label for a multi-label model, otherwise a
    /// softmax over the labels.
    pub fn probabilities(&self, logits: &Tensor) -> Result<Tensor> {
        Ok(if self.config.multi_label {
            candle_nn::ops::sigmoid(logits)?
        } else {
            candle_nn::ops::softmax_last_dim(logits)?
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cpu(v: &[f32]) -> Tensor {
        Tensor::from_slice(v, v.len(), &Device::Cpu).unwrap()
    }

    #[test]
    fn gelu_is_the_erf_form() -> Result<()> {
        // x * Phi(x) for the standard normal CDF Phi
        let x = cpu(&[-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0]);
        let want = [
            -0.004_049_694,
            -0.158_655_25,
            -0.154_268_77,
            0.0,
            0.345_731_23,
            0.841_344_8,
            2.995_950_3,
        ];
        let erf = x.gelu_erf()?.to_vec1::<f32>()?;
        for (got, want) in erf.iter().zip(want) {
            assert!((got - want).abs() < 2e-7, "{got} vs {want}");
        }
        // candle's `gelu()` is the tanh approximation: close, but not the same function
        let tanh = x.gelu()?.to_vec1::<f32>()?;
        let gap = erf
            .iter()
            .zip(&tanh)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(gap > 1e-4, "gelu() matched the erf form, gap {gap}");
        Ok(())
    }

    #[test]
    fn two_pass_layer_norm_keeps_precision_the_fused_kernel_loses() -> Result<()> {
        // a large mean with a small spread: E[x^2] - mean^2 cancels in fp32
        let n = 768;
        let raw: Vec<f64> = (0..n)
            .map(|i| 300.0 + ((i * 37 % 101) as f64 - 50.0) * 1e-2)
            .collect();
        let mean = raw.iter().sum::<f64>() / n as f64;
        let var = raw.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64;
        let eps = 1e-5f64;
        let want: Vec<f64> = raw
            .iter()
            .map(|v| (v - mean) / (var + eps).sqrt())
            .collect();

        let x32: Vec<f32> = raw.iter().map(|&v| v as f32).collect();
        let x = Tensor::from_vec(x32, (1, n), &Device::Cpu)?;
        let w = Tensor::ones(n, DType::F32, &Device::Cpu)?;
        let b = Tensor::zeros(n, DType::F32, &Device::Cpu)?;
        let worst = |y: Tensor| -> Result<f64> {
            let y = y.flatten_all()?.to_vec1::<f32>()?;
            Ok(y.iter()
                .zip(&want)
                .map(|(a, b)| (*a as f64 - b).abs())
                .fold(0.0, f64::max))
        };
        let two_pass = worst(layer_norm_two_pass(&x, &w, &b, eps)?)?;
        let fused = worst(candle_nn::ops::layer_norm(&x, &w, &b, eps as f32)?)?;
        // the inputs themselves are fp32-rounded near 300, so 1e-3 is the floor here
        assert!(two_pass < 2e-3, "two-pass error {two_pass}");
        assert!(
            fused > 10.0 * two_pass,
            "fused {fused} is not worse than two-pass {two_pass}"
        );
        Ok(())
    }

    #[test]
    fn embedding_sum_adds_token_type_before_position() -> Result<()> {
        // bf16 keeps 8 significant bits: near 1.0 the spacing is 2^-7, so adding 0.003
        // twice is lost each time, while adding 0.006 once rounds up
        let bf16 = |v: f32| cpu(&[v]).to_dtype(DType::BF16).unwrap();
        let (word, small) = (bf16(1.0), bf16(0.003));
        let read = |t: Tensor| -> Result<f32> { Ok(t.to_dtype(DType::F32)?.to_vec1::<f32>()?[0]) };
        let type_first = read(((&word + &small)? + &small)?)?;
        let position_first = read((&word + (&small + &small)?)?)?;
        assert_eq!(type_first, 1.0);
        assert_eq!(position_first, 1.007_812_5);
        assert_eq!(
            read(embedding_sum(&word, &small, &small, false)?)?,
            type_first
        );
        assert_eq!(
            read(embedding_sum(&word, &small, &small, true)?)?,
            type_first
        );
        Ok(())
    }

    /// bf16 keeps the top 16 bits of the fp32 pattern; round to nearest, ties to even.
    fn nearest_bf16(x: f32) -> f32 {
        let bits = x.to_bits();
        let (mut high, low) = (bits >> 16, bits & 0xFFFF);
        if low > 0x8000 || (low == 0x8000 && high & 1 == 1) {
            high += 1;
        }
        f32::from_bits(high << 16)
    }

    fn bf16_pair(n: usize) -> Result<(Tensor, Tensor, Vec<f32>)> {
        let mut state = 12345u32;
        let mut next = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 24) as f32 * 4.0 - 2.0
        };
        let a: Vec<f32> = (0..n).map(|_| nearest_bf16(next())).collect();
        let b: Vec<f32> = (0..n).map(|_| nearest_bf16(next() * 0.01)).collect();
        let want = a.iter().zip(&b).map(|(x, y)| nearest_bf16(x + y)).collect();
        let t = |v: Vec<f32>| Tensor::from_vec(v, n, &Device::Cpu)?.to_dtype(DType::BF16);
        Ok((t(a)?, t(b)?, want))
    }

    #[test]
    fn add_nearest_is_the_correctly_rounded_sum() -> Result<()> {
        let (a, b, want) = bf16_pair(4096)?;
        let got = add_nearest(&a, &b)?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?;
        assert_eq!(got, want);
        Ok(())
    }

    /// Pins the README claim about candle-core 0.11.1 on aarch64: the NEON bf16 add kernel
    /// stores the top 16 bits of the fp32 sum, which truncates instead of rounding. If this
    /// starts failing after a candle upgrade, the `rne` flag has become a no-op here and the
    /// README numbers need a rerun.
    #[cfg(all(target_arch = "aarch64", not(target_feature = "bf16")))]
    #[test]
    fn candle_neon_bf16_add_truncates() -> Result<()> {
        let (a, b, want) = bf16_pair(4096)?;
        let got = (&a + &b)?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
        let a32 = a.to_dtype(DType::F32)?.to_vec1::<f32>()?;
        let b32 = b.to_dtype(DType::F32)?.to_vec1::<f32>()?;
        let truncated: Vec<f32> = a32
            .iter()
            .zip(&b32)
            .map(|(x, y)| f32::from_bits((x + y).to_bits() & 0xFFFF_0000))
            .collect();
        assert_eq!(got, truncated);
        let off = got.iter().zip(&want).filter(|(g, w)| g != w).count();
        assert!(off > 1000, "only {off} of 4096 sums differ from nearest");
        Ok(())
    }
}
