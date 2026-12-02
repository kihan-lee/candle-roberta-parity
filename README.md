# candle-roberta-parity

How closely does a Rust port of a RoBERTa classifier track PyTorch, in fp32 and in bf16, and
which numeric choices account for the gap?

A port can be correct and still disagree with the reference in the last bits. In fp32 that
disagreement is noise. In bf16 it reaches the third decimal of a score, and a score that sits
near a decision threshold can change sides. This repo ports
`RobertaForSequenceClassification` to [candle](https://github.com/huggingface/candle),
measures the disagreement on a public checkpoint, attributes it to individual operations, and
counts the decisions that flip.

## Findings

Mean absolute difference of the 28 scores from the PyTorch fp32 run:

| | Short texts (median 18 tokens) | Long texts (median 271 tokens) |
|---|---|---|
| PyTorch bf16 | 2.0e-04 | 5.6e-04 |
| candle CPU, stock kernels | 3.4e-04 | 2.5e-03 |
| candle CPU, best single switch | 2.3e-04 (`bias`) | 1.1e-03 (`attn`) |
| candle CPU, all switches | 2.0e-04 | 5.5e-04 |
| candle Metal, stock kernels | 3.4e-04 | 9.8e-04 |
| candle Metal, best single switch | 2.4e-04 (`ln`) | 6.6e-04 (`ln`) |
| candle Metal, all switches | 2.0e-04 | 5.6e-04 |

1. **fp32 is not a concern.** Token ids are identical for every text. Scores differ from
   PyTorch by 1.3e-07 or less on average and 1.8e-05 at most, and no decision changes, on
   both backends and both sets of texts.
2. **Stock bf16 drifts further from fp32 than PyTorch's own bf16 does**: 1.6 times as far on
   short texts and 4.4 times as far on long ones (CPU). In decisions, that is 40 flips
   against 22 out of 151,928 on short texts, and 24 against 1 out of 9,492 on long ones.
3. **Rounding where PyTorch rounds closes the gap** in all four combinations of backend and
   length. With every switch on, the port is also closer to PyTorch bf16 (1.8e-04 on short
   texts) than PyTorch's two bf16 modes are to each other (2.1e-04).
4. **Which operation is responsible depends on the backend and on the input length, not on
   the model.** On the CPU with short texts it is addition: candle's NEON bf16 add kernel
   truncates instead of rounding to nearest. On the CPU with long texts it is softmax, which
   sums the exponentials in a bf16 accumulator. On Metal it is LayerNorm at both lengths, and
   the addition switch leaves the output bit-identical. An ablation run on one backend or
   one length distribution does not transfer to another.
5. **How far from the threshold a decision can flip follows the drift.** On short texts every
   flip, in all 24 candle bf16 runs, was a decision whose fp32 score was within 0.022 of the
   threshold. On long texts with stock CPU kernels, scores move by up to 0.18 and decisions
   0.08 away from the threshold flip. A guard band has to be sized from a measurement like
   this one, on the real backend and the real input lengths.

## Setup

| | |
|---|---|
| Model | [SamLowe/roberta-base-go_emotions](https://huggingface.co/SamLowe/roberta-base-go_emotions) at revision `d7504834`, RoBERTa-base with 28 sigmoid outputs, MIT license |
| Texts | [GoEmotions](https://huggingface.co/datasets/google-research-datasets/go_emotions) `simplified` validation split at revision `add49224`, Apache-2.0: all 5,426 comments, 3 to 73 tokens, median 18 |
| Long texts | the same comments joined 16 at a time: 339 inputs of 165 to 389 tokens, median 271, 9,492 decisions. Out of distribution for the model; they are here to stress the arithmetic |
| Decision | score >= 0.5 per label, the threshold the model card uses: 151,928 decisions on the short texts, 4,755 positive, 201 within 0.01 of the threshold |
| Reference | transformers 5.25.0 on PyTorch 2.15.0, fp32, CPU |
| Yardsticks | the same model in bf16 two ways: `model.to(torch.bfloat16)` ("torch bf16") and fp32 weights under `torch.autocast("cpu", dtype=torch.bfloat16)` ("torch autocast") |
| Port | `src/model.rs` on candle-core 0.11.1, CPU (with Apple Accelerate for fp32 matmul) and Metal |
| Machine | Apple M4, 16 GB, macOS 27.3, rustc 1.100.0 |

Both sides tokenize on their own (transformers `AutoTokenizer` against the `tokenizers`
crate), batch 32 texts in input order, and pad each batch to its longest row. Scores are the
sigmoid of fp32 logits on both sides. Every number below is the absolute difference from the
PyTorch fp32 run unless a table says otherwise, and comes from `results/`. Runs are
deterministic: repeating a configuration reproduced its logits bit for bit on the CPU, on
Metal and in PyTorch bf16 (checked on the first 64 texts).

## The switches

`score --numerics` takes a comma separated list. Each switch moves one kind of operation of
the bf16 forward pass to fp32 and rounds the result to nearest once. `native` is none of
them, `faithful` is `rne,bias,attn,ln,act`.

| Switch | With the switch | Without it (stock candle kernels) |
|---|---|---|
| `rne` | sums of two bf16 tensors (embedding sum, residual connections, bias) are computed in fp32 and rounded to nearest | candle's bf16 add kernel, whose rounding depends on the backend |
| `bias` | Linear is one fp32 expression `x W^T + b`, rounded once | the matmul result is rounded, then the bias is added and rounded again |
| `attn` | `QK^T`, the padding mask and softmax in fp32; the probabilities are rounded before they multiply `V` | scores are rounded to bf16 and softmax runs in bf16 |
| `softmax` | the softmax half of `attn` alone: scores stay rounded to bf16, softmax over them runs in fp32 | as above |
| `ln` | LayerNorm in fp32, two passes (mean, then variance of the centered values) | candle's fused LayerNorm kernel in the model dtype |
| `act` | GELU and tanh in fp32 | the same functions on bf16 tensors |
| `p32` | LayerNorm parameters and biases keep their fp32 values where fp32 is used | they are rounded to bf16 first, as `model.to(torch.bfloat16)` does |

The five switches of `faithful` follow what PyTorch's CPU kernels do. `tools/parity.py probe` checks each
PyTorch bf16 operation against a candidate formulation and reports the share of bit-identical
outputs (`results/torch_bf16_arithmetic.json`): addition, Linear with a single rounding,
two-pass LayerNorm, GELU, tanh and softmax all match at 100%. Linear with two roundings
matches at 72%, so PyTorch does round once. Attention is the exception: none of the
formulations I tried reproduces PyTorch's CPU bf16 `scaled_dot_product_attention` (the best
reaches 66%), so `attn` is an approximation of it.

## Results on short texts

`results/summary.json`: 5,426 texts, 151,928 decisions.

### fp32

| Run | Score mean | Score max | Logit max | Flips |
|---|---|---|---|---|
| candle CPU f32 | 4.3e-08 | 1.2e-05 | 5.1e-05 | 0 |
| candle CPU f32, two-pass LayerNorm | 3.8e-08 | 1.2e-05 | 1.0e-04 | 0 |
| candle Metal f32 | 2.9e-08 | 1.8e-05 | 1.6e-04 | 0 |

Token ids are identical for 5,426 of 5,426 texts. Per-layer outputs stay within 3e-06 of the
mean activation at every layer.

### bf16 on the CPU

| Run | Score mean | Score p99 | Score max | Flips | Widest flip margin |
|---|---|---|---|---|---|
| torch bf16 | 2.0e-04 | 3.5e-03 | 6.0e-02 | 22 | 0.0512 |
| torch autocast | 1.5e-04 | 2.5e-03 | 2.6e-02 | 17 | 0.0067 |
| candle native | 3.4e-04 | 5.6e-03 | 5.0e-02 | 40 | 0.0175 |
| candle `ln` | 3.4e-04 | 5.6e-03 | 4.9e-02 | 39 | 0.0084 |
| candle `attn` | 3.4e-04 | 5.5e-03 | 4.8e-02 | 36 | 0.0124 |
| candle `act` | 3.4e-04 | 5.6e-03 | 4.8e-02 | 35 | 0.0124 |
| candle `bias` | 2.3e-04 | 4.1e-03 | 2.7e-02 | 29 | 0.0115 |
| candle `rne` | 2.5e-04 | 4.2e-03 | 2.7e-02 | 24 | 0.0148 |
| candle `bias,rne` | 2.3e-04 | 4.0e-03 | 2.8e-02 | 27 | 0.0087 |
| candle faithful | 2.0e-04 | 3.5e-03 | 2.5e-02 | 30 | 0.0087 |
| candle `faithful,p32` | 1.8e-04 | 3.1e-03 | 2.4e-02 | 19 | 0.0069 |

"Widest flip margin" is the largest distance from 0.5 of an fp32 score whose decision
flipped. Flip counts are small numbers: a difference of a few flips between two rows is
noise, and the mean drift is the stable statistic.

Taking one switch away from `faithful` shows what each contributes once the others are on:

| Run | Score mean | Score p99 | Flips |
|---|---|---|---|
| faithful | 2.0e-04 | 3.5e-03 | 30 |
| without `ln` | 2.0e-04 | 3.5e-03 | 25 |
| without `act` | 2.0e-04 | 3.5e-03 | 30 |
| without `rne` | 2.1e-04 | 3.5e-03 | 31 |
| without `bias` | 2.3e-04 | 3.8e-03 | 28 |
| without `attn` | 2.3e-04 | 4.0e-03 | 23 |

Reading the two tables together:

- The largest single effect is the bias addition. Both `bias` and `rne` remove the
  truncating add after each matmul, and either one alone recovers most of the gap. The
  residual additions matter less: with everything else on, leaving them truncated costs
  0.1e-04 (`without rne`).
- Rounding Linear once instead of twice is worth about 0.3e-04 (`without bias`).
- fp32 attention scores are worth about 0.3e-04, but only after the additions are fixed.
  Alone, `attn` is hidden under the larger error.
- `ln` and `act` change the output bits (26% and 18% of the logits differ from native) but
  not the drift: on this backend those kernels are already as accurate as the fp32 versions.
- `p32` goes past PyTorch bf16. If the goal is fidelity to fp32 rather than to PyTorch bf16,
  keeping the LayerNorm parameters and biases in fp32 is cheap: they are 0.1% of the weights.

Against PyTorch bf16 instead of fp32, candle faithful is at 1.8e-04 and candle native at
3.4e-04. The two PyTorch bf16 modes are 2.1e-04 apart.

### bf16 on Metal

The same binary with `--device metal`:

| Run | Score mean | Score p99 | Score max | Flips | Widest flip margin |
|---|---|---|---|---|---|
| candle native | 3.4e-04 | 6.0e-03 | 3.7e-02 | 50 | 0.0170 |
| candle `ln` | 2.4e-04 | 4.0e-03 | 4.3e-02 | 26 | 0.0148 |
| candle `attn` | 3.4e-04 | 5.9e-03 | 3.9e-02 | 49 | 0.0165 |
| candle `act` | 3.4e-04 | 6.0e-03 | 3.7e-02 | 50 | 0.0170 |
| candle `bias` | 3.3e-04 | 5.8e-03 | 3.4e-02 | 41 | 0.0131 |
| candle `rne` | 3.4e-04 | 6.0e-03 | 3.7e-02 | 50 | 0.0170 |
| candle `bias,rne` | 3.3e-04 | 5.8e-03 | 3.4e-02 | 41 | 0.0131 |
| candle faithful | 2.0e-04 | 3.6e-03 | 3.2e-02 | 24 | 0.0087 |

The native drift is the same size as on the CPU, and so is the faithful drift, but the cause
moved. `rne` and `act` produce logits bit-identical to native here, so the Metal add does
not have the CPU kernel's defect. The switch that matters is `ln`, which did nothing on the
CPU.

### Layer by layer

Drift relative to the mean absolute activation, over the real tokens of the first 32 texts:

| Run | embeddings | layer 0 | layer 5 | layer 11 |
|---|---|---|---|---|
| candle CPU f32 | 2.0e-07 | 9.0e-07 | 2.5e-06 | 1.9e-06 |
| torch bf16 | 3.3e-03 | 5.4e-03 | 1.2e-02 | 9.5e-03 |
| torch autocast | 0 | 3.0e-03 | 8.1e-03 | 6.0e-03 |
| candle CPU bf16 native | 3.5e-03 | 7.7e-03 | 1.6e-02 | 1.4e-02 |
| candle CPU bf16 `rne` | 3.3e-03 | 6.5e-03 | 1.4e-02 | 1.1e-02 |
| candle CPU bf16 faithful | 3.3e-03 | 5.4e-03 | 1.2e-02 | 9.2e-03 |
| candle Metal bf16 native | 4.2e-03 | 7.7e-03 | 1.9e-02 | 1.4e-02 |
| candle Metal bf16 `ln` | 3.3e-03 | 5.9e-03 | 1.3e-02 | 1.0e-02 |
| candle Metal bf16 faithful | 3.3e-03 | 5.4e-03 | 1.2e-02 | 9.7e-03 |

Share of values that are bit-identical to torch bf16:

| Run | embeddings | layer 0 | layer 5 | layer 11 |
|---|---|---|---|---|
| candle CPU bf16 native | 0.360 | 0.187 | 0.098 | 0.124 |
| candle CPU bf16 `rne` | 1.000 | 0.318 | 0.121 | 0.180 |
| candle CPU bf16 faithful | 1.000 | 0.508 | 0.167 | 0.229 |
| candle Metal bf16 native | 0.521 | 0.206 | 0.087 | 0.122 |
| candle Metal bf16 `ln` | 1.000 | 0.366 | 0.133 | 0.186 |
| candle Metal bf16 faithful | 1.000 | 0.509 | 0.167 | 0.228 |

The embedding output becomes bit-identical to PyTorch as soon as the backend's own defect is
switched off (`rne` on the CPU, `ln` on Metal). After the first attention block the share
drops to about half, which is the attention arithmetic that the probe could not pin down.

## Results on long texts

`results/summary_long.json`: 339 texts, 9,492 decisions, 356 positive, 27 within 0.01 of the
threshold. In fp32 the port is as close as on short texts (score max 7.1e-06 on the CPU,
2.2e-06 on Metal, no flips).

| Run | Score mean | Score p99 | Score max | Flips | Widest flip margin |
|---|---|---|---|---|---|
| torch bf16 | 5.6e-04 | 6.5e-03 | 1.9e-02 | 1 | 0.0041 |
| torch autocast | 4.1e-04 | 4.4e-03 | 1.2e-02 | 0 | |
| candle CPU native | 2.5e-03 | 2.9e-02 | 1.8e-01 | 24 | 0.0815 |
| candle CPU `bias,rne` | 2.8e-03 | 3.4e-02 | 1.8e-01 | 27 | 0.0815 |
| candle CPU `attn` | 1.1e-03 | 1.3e-02 | 3.3e-02 | 5 | 0.0208 |
| candle CPU `softmax` | 1.1e-03 | 1.3e-02 | 3.7e-02 | 5 | 0.0208 |
| candle CPU faithful | 5.5e-04 | 6.0e-03 | 1.8e-02 | 2 | 0.0119 |
| candle CPU faithful without `attn` | 2.8e-03 | 3.3e-02 | 1.9e-01 | 28 | 0.0815 |
| candle Metal native | 9.8e-04 | 1.1e-02 | 3.1e-02 | 4 | 0.0182 |
| candle Metal `attn` | 9.6e-04 | 1.0e-02 | 2.7e-02 | 6 | 0.0071 |
| candle Metal `ln` | 6.6e-04 | 7.1e-03 | 2.4e-02 | 3 | 0.0065 |
| candle Metal faithful | 5.6e-04 | 6.2e-03 | 1.4e-02 | 4 | 0.0065 |

On the CPU the ranking of the switches is the reverse of the short-text ranking. The
addition switches, which recovered most of the gap there, do not help here, and `attn`, which
was invisible on its own, is the one that matters. The error enters in the first attention
block: after layer 0 the native run is 2.1e-02 away from fp32 in relative terms, against
5.0e-03 for PyTorch bf16 and 5.1e-03 for faithful.

`softmax` alone recovers as much as `attn`, so the loss is in the softmax and not in the
rounding of the scores. candle-nn's CPU softmax (`ops.rs`, `SoftmaxLastDim::cpu_fwd`) sums
the exponentials with a running sum in the tensor dtype. A bf16 accumulator has 8 significant
bits, so once the sum is large, terms smaller than half its spacing are dropped. Over 18 keys
that costs little. Over 270 keys the normalizer is wrong enough to move a score by 0.18.
Metal does not show this: neither `attn` nor `softmax` moves its drift by more than 2% at
either length.

## The NEON add kernel

The short-text CPU result has a concrete cause too. In candle-core 0.11.1 the aarch64
kernels for bf16 `add` and `mul` (`cpu/neon.rs`, `vec_add_bf16` and `vec_mul_bf16`) widen both
operands to fp32, operate, and narrow with `vshrn_n_u32::<16>`, which keeps the top 16 bits
of each fp32 lane. That truncates toward zero. PyTorch rounds to nearest. The vector loop
takes 8 elements at a time, and the scalar tail and the matmul path do round to nearest, so a
test on a handful of values does not show it. From reading the source, the x86 kernel stores
with `bf16::from_f32`, which rounds to nearest, so this looks specific to aarch64. That part
is not measured.

`cargo test` pins this on aarch64: `candle_neon_bf16_add_truncates` asserts that the kernel
output equals the truncated fp32 sum for 4,096 values and differs from the correctly rounded
sum in more than 1,000 of them. If that test starts failing after a candle upgrade, `rne` has
become a no-op on the CPU and the tables above need a rerun.

## Parity details that are not floating point

These are checked by unit tests in `src/` and by `tests/tiny.rs`, which runs the whole
forward pass against PyTorch outputs for a committed two-layer random-init model.

- Position ids are `cumsum(id != pad) + pad`, taken from the token ids and not from the
  attention mask. A pad id inside the text keeps position `pad`.
- Embeddings are summed as `(word + token_type) + position`. In bf16 the other order gives a
  different result.
- `hidden_act: gelu` is the erf form. candle's `gelu()` is the tanh approximation;
  `gelu_erf()` is the one to use.
- This checkpoint's `tokenizer.json` has padding to 128 and truncation to 128 baked in.
  transformers overrides both from the call arguments. The `tokenizers` crate applies them
  unless they are reset, which `score` does.

## Not tested

- CUDA and x86. The PyTorch yardsticks here are CPU kernels, and candle's CUDA and AVX
  kernels are different code. Finding 4 is the reason to expect different numbers there: the
  ablation has to be rerun on the hardware that will serve the model.
- One checkpoint, one dataset, one threshold. Scores of a multi-label model are mostly far
  from 0.5; a calibrated model with more mass near its threshold will flip more.
- Inputs longer than 389 tokens, f16, compiled or fused PyTorch graphs, and batch
  composition effects (both sides used the same batches).
- Per-layer numbers come from the first 32 short texts and the first 4 long ones.
- PyTorch's CPU bf16 attention arithmetic was not identified, so `faithful` is not
  bit-faithful past the first attention block.

## Reproduce

```
python -m venv .venv && . .venv/bin/activate
pip install torch transformers tokenizers safetensors numpy pyarrow huggingface_hub

python tools/parity.py fetch          # checkpoint (500 MB) into models/, texts into data/
tools/run_all.sh                      # short texts, CPU  -> results/summary.json
METAL=1 tools/run_all.sh              # the same plus the Metal rows (macOS)
SET=long tools/run_all.sh             # joined texts      -> results/summary_long.json
METAL=1 SET=long tools/run_all.sh
python tools/parity.py tables results/summary.json
python tools/parity.py probe          # PyTorch kernel arithmetic

cargo test --release --features accelerate    # drop the feature outside macOS
```

One configuration at a time:

```
cargo build --release --features accelerate
./target/release/score --model-dir models/roberta-base-go_emotions --texts data/texts.json \
    --dtype bf16 --numerics faithful --out out/faithful.json
python tools/parity.py reference --mode fp32 --out out/py_fp32.json
python tools/parity.py compare --ref out/py_fp32.json --run out/faithful.json
```

A full CPU run of either set takes about 30 minutes on the machine above, a third of it in
the two PyTorch bf16 references. `tests/fixtures/tiny` is regenerated with
`python tools/parity.py tiny`.

## Layout

| Path | Contents |
|---|---|
| `src/model.rs` | the candle model and the precision switches |
| `src/numerics.rs`, `src/input.rs` | switch parsing, padded batches and position ids |
| `src/bin/score.rs` | scores a JSON list of texts, optionally writing per-layer outputs |
| `tools/parity.py` | fetch, PyTorch reference, compare, summarize, tables, probe, tiny fixture |
| `tools/run_all.sh` | every configuration on one set of texts |
| `tests/tiny.rs`, `tests/fixtures/tiny/` | forward pass against PyTorch on a 90 KB random-init model |
| `results/` | the summaries behind the tables above |

No checkpoint is stored here. `models/`, `data/` and `out/` are created by the commands above
and ignored by git.
