"""PyTorch side of the parity study.

Subcommands:
  fetch      download the pinned public checkpoint and the evaluation texts
  reference  score the texts with transformers (fp32, bf16, or bf16 autocast)
  compare    compare two score files, and optionally two per-layer traces
  summarize  compare every run in an output directory against the references
  tables     print the README tables from a summary
  probe      check which arithmetic PyTorch's CPU bf16 kernels follow
  tiny       regenerate the random-init test fixture under tests/fixtures/tiny
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

MODEL_ID = "SamLowe/roberta-base-go_emotions"
MODEL_REV = "d75048347613a25d77de8cf6412eaae9fa7b26be"
MODEL_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "model.safetensors",
)
DATA_ID = "google-research-datasets/go_emotions"
DATA_REV = "add492243ff905527e67aeb8b80c082af02207c3"
DATA_FILE = "simplified/validation-00000-of-00001.parquet"

MODEL_DIR = "models/roberta-base-go_emotions"
TEXTS = "data/texts.json"
# the model card binarizes each of the 28 sigmoid outputs at 0.5
THRESHOLD = 0.5
MODES = ("fp32", "bf16", "autocast")


def cmd_fetch(args: argparse.Namespace) -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    for name in MODEL_FILES:
        hf_hub_download(MODEL_ID, name, revision=MODEL_REV, local_dir=model_dir)
    texts_path = Path(args.texts)
    raw = hf_hub_download(
        DATA_ID,
        DATA_FILE,
        repo_type="dataset",
        revision=DATA_REV,
        local_dir=texts_path.parent / "raw",
    )
    texts = pq.read_table(raw, columns=["text"]).column("text").to_pylist()
    texts = texts[: args.n] if args.n else texts
    texts_path.write_text(json.dumps(texts, ensure_ascii=False))
    print(f"{MODEL_ID}@{MODEL_REV[:8]} -> {model_dir}")
    print(f"{len(texts)} texts from {DATA_ID}@{DATA_REV[:8]} {DATA_FILE} -> {texts_path}")
    # the comments are short, so a second set joins consecutive ones into long inputs
    groups = [texts[i : i + args.join] for i in range(0, len(texts), args.join)]
    long_texts = [" ".join(g) for g in groups if len(g) == args.join]
    long_path = texts_path.with_name(texts_path.stem + "_long.json")
    long_path.write_text(json.dumps(long_texts, ensure_ascii=False))
    print(f"{len(long_texts)} texts of {args.join} joined comments -> {long_path}")


def pad_rows(rows: list[list[int]], pad: int):
    """Right-pads to the longest row. The mask marks row length, not `id != pad`."""
    import torch

    width = max(len(r) for r in rows)
    ids = torch.full((len(rows), width), pad, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for i, row in enumerate(rows):
        ids[i, : len(row)] = torch.tensor(row, dtype=torch.long)
        mask[i, : len(row)] = 1
    return ids, mask


def load_model(model_dir: str | Path, mode: str):
    import torch
    from transformers import AutoModelForSequenceClassification

    model = AutoModelForSequenceClassification.from_pretrained(model_dir, use_safetensors=True)
    model.eval()
    if mode == "bf16":
        model = model.to(torch.bfloat16)
    return model


def forward(model, mode: str, ids, mask, hidden: bool = False):
    """Returns fp32 logits and, with `hidden`, the fp32 outputs of the embeddings and layers."""
    import torch

    with torch.inference_mode():
        if mode == "autocast":
            with torch.autocast("cpu", dtype=torch.bfloat16):
                out = model(input_ids=ids, attention_mask=mask, output_hidden_states=hidden)
        else:
            out = model(input_ids=ids, attention_mask=mask, output_hidden_states=hidden)
    states = [h.float() for h in out.hidden_states] if hidden else []
    return out.logits.float(), states


def probabilities(logits, multi_label: bool):
    import torch

    return torch.sigmoid(logits) if multi_label else torch.softmax(logits, dim=-1)


def cmd_reference(args: argparse.Namespace) -> None:
    import torch
    import transformers
    from safetensors.numpy import save_file
    from transformers import AutoTokenizer

    texts = json.loads(Path(args.texts).read_text())
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    rows = tok(texts, truncation=True, max_length=args.max_len)["input_ids"]
    model = load_model(args.model_dir, args.mode)
    multi_label = model.config.problem_type == "multi_label_classification"
    pad = model.config.pad_token_id

    started = time.perf_counter()
    logits, probs = [], []
    for at in range(0, len(rows), args.batch):
        ids, mask = pad_rows(rows[at : at + args.batch], pad)
        batch_logits, _ = forward(model, args.mode, ids, mask)
        logits.extend(batch_logits.tolist())
        probs.extend(probabilities(batch_logits, multi_label).tolist())
    seconds = time.perf_counter() - started

    if args.trace:
        ids, mask = pad_rows(rows[: args.trace_n], pad)
        batch_logits, states = forward(model, args.mode, ids, mask, hidden=True)
        tensors = {"ids": ids.numpy(), "mask": mask.float().numpy()}
        tensors["embeddings"] = states[0].numpy()
        for i, state in enumerate(states[1:]):
            tensors[f"layer{i:02d}"] = state.numpy()
        tensors["logits"] = batch_logits.numpy()
        Path(args.trace).parent.mkdir(parents=True, exist_ok=True)
        save_file(tensors, args.trace)

    out = {
        "meta": {
            "backend": "torch",
            "dtype": "f32" if args.mode == "fp32" else "bf16",
            "mode": args.mode,
            "device": "cpu",
            "batch": args.batch,
            "max_len": args.max_len,
            "texts": len(texts),
            "labels": len(logits[0]),
            "multi_label": multi_label,
            "seconds": seconds,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        "ids": rows,
        "logits": logits,
        "probs": probs,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out))
    print(f"{len(texts)} texts, torch {args.mode}, {seconds:.1f}s -> {args.out}")


def spread(diff: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(diff.mean()),
        "p99": float(np.quantile(diff, 0.99)),
        "max": float(diff.max()),
    }


def compare_scores(ref: dict, run: dict, threshold: float) -> dict:
    """Token id parity, logit and probability drift, and flipped decisions."""
    if len(ref["ids"]) != len(run["ids"]):
        raise SystemExit(f"text counts differ: {len(ref['ids'])} vs {len(run['ids'])}")
    ref_logits = np.asarray(ref["logits"], dtype=np.float64)
    run_logits = np.asarray(run["logits"], dtype=np.float64)
    ref_probs = np.asarray(ref["probs"], dtype=np.float64)
    run_probs = np.asarray(run["probs"], dtype=np.float64)
    prob_diff = np.abs(run_probs - ref_probs)
    out = {
        "texts": len(ref["ids"]),
        "labels": int(ref_logits.shape[1]),
        "ids_identical": sum(a == b for a, b in zip(ref["ids"], run["ids"], strict=True)),
        "logit_abs": spread(np.abs(run_logits - ref_logits)),
        "prob_abs": spread(prob_diff),
        "top1_changes": int((ref_probs.argmax(1) != run_probs.argmax(1)).sum()),
    }
    if ref["meta"].get("multi_label", True):
        ref_on, run_on = ref_probs >= threshold, run_probs >= threshold
        flipped = ref_on != run_on
        out |= {
            "threshold": threshold,
            "decisions": int(ref_on.size),
            "positives_ref": int(ref_on.sum()),
            "flips": int(flipped.sum()),
            "texts_with_flip": int(flipped.any(axis=1).sum()),
            # how far from the threshold the reference score of a flipped decision was
            "flip_margin_max": float(np.abs(ref_probs - threshold)[flipped].max(initial=0.0)),
            "within_0.01_of_threshold": int((np.abs(ref_probs - threshold) <= 0.01).sum()),
            # decisions the largest observed drift could have flipped
            "within_max_drift_of_threshold": int(
                (np.abs(ref_probs - threshold) <= prob_diff.max()).sum()
            ),
        }
    else:
        out |= {"decisions": len(ref["ids"]), "flips": out["top1_changes"]}
    return out


def compare_traces(ref_path: str | Path, run_path: str | Path) -> dict:
    """Per-layer drift over real token positions: mean and max absolute difference, the mean
    absolute difference relative to the mean absolute reference value, and the share of
    values that are bit-identical."""
    from safetensors.numpy import load_file

    ref, run = load_file(ref_path), load_file(run_path)
    if not np.array_equal(ref["ids"], run["ids"]):
        raise SystemExit(f"trace token ids differ: {ref_path} vs {run_path}")
    real = ref["mask"].astype(bool)
    layers = {}
    for name in sorted(k for k in ref if k not in ("ids", "mask", "logits")):
        a = ref[name].astype(np.float64)[real]
        b = run[name].astype(np.float64)[real]
        diff = np.abs(a - b)
        layers[name] = {
            "mean_abs": float(diff.mean()),
            "max_abs": float(diff.max()),
            "relative": float(diff.mean() / np.abs(a).mean()),
            "identical": float((diff == 0).mean()),
        }
    return {"texts": int(ref["ids"].shape[0]), "width": int(ref["ids"].shape[1]), "layers": layers}


def cmd_compare(args: argparse.Namespace) -> None:
    ref = json.loads(Path(args.ref).read_text())
    run = json.loads(Path(args.run).read_text())
    out = {"scores": compare_scores(ref, run, args.threshold)}
    if args.ref_trace and args.run_trace:
        out["trace"] = compare_traces(args.ref_trace, args.run_trace)
    print(json.dumps(out, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=2) + "\n")


def run_label(meta: dict) -> str:
    if meta["backend"] == "torch":
        return {"fp32": "torch fp32", "bf16": "torch bf16", "autocast": "torch autocast"}[
            meta["mode"]
        ]
    device = "" if meta["device"] == "cpu" else f"{meta['device']} "
    return f"candle {device}{meta['dtype']} {meta['numerics']}"


def cmd_summarize(args: argparse.Namespace) -> None:
    """Compares every `py_*.json` and `rs_*.json` run in the output directory against
    `py_fp32.json`, and every bf16 run against `py_bf16.json` as well."""
    out_dir = Path(args.out_dir)
    paths = sorted([*out_dir.glob("py_*.json"), *out_dir.glob("rs_*.json")])
    runs = {p.stem: json.loads(p.read_text()) for p in paths}
    for needed in ("py_fp32", "py_bf16"):
        if needed not in runs:
            raise SystemExit(f"{out_dir}/{needed}.json is missing")

    def trace_of(stem: str) -> Path | None:
        path = out_dir / f"{stem}.trace.safetensors"
        return path if path.exists() else None

    rows = []
    for stem, run in runs.items():
        refs = ["py_fp32"] if run["meta"]["dtype"] == "f32" else ["py_fp32", "py_bf16"]
        for ref in refs:
            if ref == stem:
                continue
            row = {
                "run": run_label(run["meta"]),
                "ref": run_label(runs[ref]["meta"]),
                "seconds": run["meta"]["seconds"],
                "scores": compare_scores(runs[ref], run, args.threshold),
            }
            if trace_of(stem) and trace_of(ref):
                row["trace"] = compare_traces(trace_of(ref), trace_of(stem))
            rows.append(row)

    lengths = np.array([len(r) for r in runs["py_fp32"]["ids"]])
    fp32 = runs["py_fp32"]["meta"]
    summary = {
        "model": {"id": MODEL_ID, "revision": MODEL_REV},
        "dataset": {"id": DATA_ID, "revision": DATA_REV, "file": DATA_FILE},
        "texts": int(lengths.size),
        "labels": fp32["labels"],
        "tokens_per_text": {
            "min": int(lengths.min()),
            "median": float(np.median(lengths)),
            "max": int(lengths.max()),
        },
        "batch": fp32["batch"],
        "threshold": args.threshold,
        "environment": {
            "machine": platform.machine(),
            "system": f"{platform.system()} {platform.release()}",
            "python": platform.python_version(),
            "torch": fp32["torch"],
            "transformers": fp32["transformers"],
            "note": args.note,
        },
        "rows": rows,
    }
    Path(args.results).parent.mkdir(parents=True, exist_ok=True)
    Path(args.results).write_text(json.dumps(summary, indent=2) + "\n")
    print(f"{len(rows)} comparisons -> {args.results}")


def sci(value: float) -> str:
    return "0" if value == 0 else f"{value:.1e}"


SINGLE_FLAGS = ("ln", "attn", "act", "bias", "rne")
WITHOUT = {
    ",".join(f for f in SINGLE_FLAGS if f != dropped): f"faithful without {dropped}"
    for dropped in SINGLE_FLAGS
}


def score_table(rows: list[dict], names: list[str], labels: dict[str, str] | None = None) -> None:
    by_run = {r["run"]: r for r in rows}
    print(
        "| Run | Score mean | Score p99 | Score max | Logit max | Flips | Widest flip margin "
        "| Top-1 changes |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for name in names:
        if name not in by_run:
            continue
        s = by_run[name]["scores"]
        label = (labels or {}).get(name, name)
        print(
            f"| {label} | {sci(s['prob_abs']['mean'])} | {sci(s['prob_abs']['p99'])} "
            f"| {sci(s['prob_abs']['max'])} | {sci(s['logit_abs']['max'])} "
            f"| {s['flips']} | {s['flip_margin_max']:.4f} | {s['top1_changes']} |"
        )


def cmd_tables(args: argparse.Namespace) -> None:
    summary = json.loads(Path(args.summary).read_text())
    vs_fp32 = [r for r in summary["rows"] if r["ref"] == "torch fp32"]
    vs_bf16 = [r for r in summary["rows"] if r["ref"] == "torch bf16"]
    tokens = summary["tokens_per_text"]
    decisions = vs_fp32[0]["scores"]["decisions"]
    print(
        f"{summary['texts']} texts, {tokens['min']} to {tokens['max']} tokens "
        f"(median {tokens['median']:g}), {decisions} decisions at threshold "
        f"{summary['threshold']}, {vs_fp32[0]['scores']['positives_ref']} positive in fp32, "
        f"{vs_fp32[0]['scores']['within_0.01_of_threshold']} within 0.01 of the threshold"
    )
    ids = {r["run"]: r["scores"]["ids_identical"] for r in vs_fp32}
    print(f"texts with identical token ids: {min(ids.values())} to {max(ids.values())}")

    shown_flags = ("native", "ln", "attn", "softmax", "act", "bias", "rne", "bias,rne", "faithful")
    candle = [f"candle bf16 {f}" for f in shown_flags]
    print("\nfp32 against torch fp32\n")
    score_table(vs_fp32, ["candle f32 native", "candle f32 ln"])
    print("\nbf16 against torch fp32\n")
    score_table(vs_fp32, ["torch bf16", "torch autocast", *candle, "candle bf16 faithful,p32"])
    print("\nbf16 against torch fp32, one flag removed\n")
    without = {f"candle bf16 {k}": f"candle bf16 {v}" for k, v in WITHOUT.items()}
    score_table(vs_fp32, ["candle bf16 faithful", *without], without)
    metal = [f"candle metal bf16 {f}" for f in shown_flags]
    if any(r["run"].startswith("candle metal") for r in vs_fp32):
        print("\nMetal backend against torch fp32\n")
        score_table(vs_fp32, ["candle metal f32 native", *metal])
    print("\nbf16 against torch bf16\n")
    score_table(vs_bf16, ["torch autocast", "candle bf16 native", "candle bf16 faithful"])

    traced = {r["run"]: r["trace"] for r in vs_fp32 if "trace" in r}
    if not traced:
        return
    first = next(iter(traced.values()))
    names = list(first["layers"])
    shown = [names[0], names[1], names[len(names) // 2], names[-1]]
    print(
        f"\nPer-layer drift against torch fp32, relative to the mean absolute activation "
        f"({first['texts']} texts)\n"
    )
    print("| Run | " + " | ".join(shown) + " |")
    print("|---|" + "---|" * len(shown))
    picked = ["candle f32 native", "torch bf16", "torch autocast", *candle]
    for name in picked:
        if name in traced:
            cells = [sci(traced[name]["layers"][n]["relative"]) for n in shown]
            print(f"| {name} | " + " | ".join(cells) + " |")
    same = {r["run"]: r["trace"] for r in vs_bf16 if "trace" in r}
    print("\nShare of values bit-identical to torch bf16\n")
    print("| Run | " + " | ".join(shown) + " |")
    print("|---|" + "---|" * len(shown))
    for name in candle:
        if name in same:
            cells = [f"{same[name]['layers'][n]['identical']:.3f}" for n in shown]
            print(f"| {name} | " + " | ".join(cells) + " |")


def cmd_probe(args: argparse.Namespace) -> None:
    """Which arithmetic PyTorch's CPU bf16 kernels follow: for each operation, the share of
    output values that are bit-identical to a candidate formulation."""
    import torch
    import torch.nn.functional as F

    bf16 = torch.bfloat16
    torch.manual_seed(0)

    def same(a, b) -> float:
        return float((a.float() == b.float()).float().mean())

    x = torch.randn(64, 768).to(bf16)
    w = (torch.randn(768, 768) * 0.05).to(bf16)
    b = (torch.randn(768) * 0.1).to(bf16)
    y = (torch.randn(64, 768) * 0.01).to(bf16)
    wide = x.double() @ w.double().T
    linear = F.linear(x, w, b)
    xf = x.float()
    centered = xf - xf.mean(-1, keepdim=True)
    var = (centered * centered).mean(-1, keepdim=True)
    two_pass = centered * torch.rsqrt(var + 1e-5) * w[0].float() + b.float()
    q, k, v = (torch.randn(2, 12, 24, 64).to(bf16) for _ in range(3))
    attention = F.scaled_dot_product_attention(q, k, v, scale=0.125)
    scores = (q.double() @ k.double().transpose(-1, -2)) * 0.125
    stepwise = torch.softmax((q @ k.transpose(-1, -2)) * 0.125, -1) @ v
    out = {
        "torch": torch.__version__,
        "add == fp32 sum rounded to nearest": same(x + y, (xf + y.float()).to(bf16)),
        "linear == (exact product + bias) rounded once": same(linear, (wide + b.double()).to(bf16)),
        "linear == product rounded, then + bias rounded": same(
            linear, (wide.to(bf16).double() + b.double()).to(bf16)
        ),
        "layer_norm == fp32 two-pass rounded once": same(
            F.layer_norm(x, (768,), w[0], b, 1e-5), two_pass.to(bf16)
        ),
        "gelu == fp32 gelu rounded once": same(F.gelu(x), F.gelu(xf).to(bf16)),
        "tanh == fp32 tanh rounded once": same(torch.tanh(x), torch.tanh(xf).to(bf16)),
        "softmax == fp32 softmax rounded once": same(
            torch.softmax(x, -1), torch.softmax(xf, -1).to(bf16)
        ),
        "attention == fp32 throughout, output rounded once": same(
            attention, (torch.softmax(scores, -1) @ v.double()).to(bf16)
        ),
        "attention == fp32 scores and softmax, probabilities rounded": same(
            attention, (torch.softmax(scores, -1).to(bf16).double() @ v.double()).to(bf16)
        ),
        "attention == bf16 matmul, softmax, matmul step by step": same(attention, stepwise),
    }
    print(json.dumps(out, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=2) + "\n")


def cmd_tiny(args: argparse.Namespace) -> None:
    """A two-layer random-init RoBERTa classifier with its PyTorch outputs, small enough to
    commit, so `cargo test` checks the whole forward pass without any download."""
    import torch
    from transformers import RobertaConfig, RobertaForSequenceClassification

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    config = RobertaConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=40,
        type_vocab_size=1,
        pad_token_id=1,
        bos_token_id=0,
        eos_token_id=2,
        layer_norm_eps=1e-5,
        num_labels=3,
        problem_type="multi_label_classification",
    )
    model = RobertaForSequenceClassification(config)
    with torch.no_grad():
        for name, param in model.named_parameters():
            # the default init leaves LayerNorm at (1, 0) and every bias at 0, which would
            # hide mistakes in how those parameters are applied
            if name.endswith("LayerNorm.weight"):
                param.copy_(1.0 + 0.2 * torch.randn_like(param))
            elif name.endswith("bias"):
                param.copy_(0.2 * torch.randn_like(param))
            else:
                param.copy_(0.3 * torch.randn_like(param))
    model.eval()
    model.save_pretrained(out, safe_serialization=True)

    # row 1 has a pad id inside the text, rows 0 and 3 need right padding
    rows = [
        [0, 17, 5, 44, 2],
        [0, 9, 1, 33, 21, 8, 60, 2],
        [0, 12, 12, 12, 7, 3, 50, 2],
        [0, 2],
    ]
    ids, mask = pad_rows(rows, config.pad_token_id)
    expected = {"ids": rows}
    for mode in ("fp32", "bf16"):
        logits, states = forward(load_model(out, mode), mode, ids, mask, hidden=True)
        expected[mode] = {"embeddings": states[0].tolist()}
        for i, state in enumerate(states[1:]):
            expected[mode][f"layer{i:02d}"] = state.tolist()
        expected[mode]["logits"] = logits.tolist()
    (out / "expected.json").write_text(json.dumps(expected) + "\n")
    print(f"tiny fixture -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("fetch")
    p.add_argument("--model-dir", default=MODEL_DIR)
    p.add_argument("--texts", default=TEXTS)
    p.add_argument("--n", type=int, default=0, help="first N texts of the split, 0 for all")
    p.add_argument("--join", type=int, default=16, help="comments per text in the long set")
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("reference")
    p.add_argument("--model-dir", default=MODEL_DIR)
    p.add_argument("--texts", default=TEXTS)
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--max-len", type=int, default=512)
    p.add_argument("--trace", help="write per-layer outputs of the first texts here")
    p.add_argument("--trace-n", type=int, default=32)
    p.set_defaults(func=cmd_reference)

    p = sub.add_parser("compare")
    p.add_argument("--ref", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--ref-trace")
    p.add_argument("--run-trace")
    p.add_argument("--threshold", type=float, default=THRESHOLD)
    p.add_argument("--out")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("summarize")
    p.add_argument("--out-dir", default="out")
    p.add_argument("--results", default="results/summary.json")
    p.add_argument("--threshold", type=float, default=THRESHOLD)
    p.add_argument("--note", default="", help="free text stored with the environment")
    p.set_defaults(func=cmd_summarize)

    p = sub.add_parser("tables")
    p.add_argument("summary", nargs="?", default="results/summary.json")
    p.set_defaults(func=cmd_tables)

    p = sub.add_parser("probe")
    p.add_argument("--out", default="results/torch_bf16_arithmetic.json")
    p.set_defaults(func=cmd_probe)

    p = sub.add_parser("tiny")
    p.add_argument("--out", default="tests/fixtures/tiny")
    p.set_defaults(func=cmd_tiny)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
