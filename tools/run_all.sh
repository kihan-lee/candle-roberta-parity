#!/usr/bin/env bash
# Runs every configuration on one set of texts and writes a summary.
#
#   tools/run_all.sh              short texts          -> results/summary.json
#   SET=long tools/run_all.sh     joined texts         -> results/summary_long.json
#   METAL=1 tools/run_all.sh      also the Metal backend (macOS), for either set
#
# PYTHON picks the interpreter with torch and transformers installed. FEATURES are the
# cargo features of the build: accelerate on macOS, none elsewhere. Outputs already under
# out/ are reused, so delete that directory to rerun from scratch. TEXTS, OUT, RESULTS and
# TRACE_N override the per-set defaults.
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-python}
SET=${SET:-short}
METAL=${METAL:-0}
MODEL=models/roberta-base-go_emotions
if [[ "$(uname)" == "Darwin" ]]; then FEATURES=${FEATURES-accelerate}; else FEATURES=${FEATURES-}; fi
if [[ "$METAL" == 1 ]]; then FEATURES=${FEATURES:+$FEATURES,}metal; fi

case "$SET" in
  short) texts=data/texts.json; out=out/short; results=results/summary.json; trace_n=32 ;;
  long) texts=data/texts_long.json; out=out/long; results=results/summary_long.json; trace_n=4 ;;
  *) echo "SET must be short or long" >&2; exit 1 ;;
esac
TEXTS=${TEXTS:-$texts}
OUT=${OUT:-$out}
RESULTS=${RESULTS:-$results}
TRACE_N=${TRACE_N:-$trace_n}

[[ -f "$TEXTS" && -f "$MODEL/model.safetensors" ]] || "$PYTHON" tools/parity.py fetch
cargo build --release ${FEATURES:+--features "$FEATURES"}
mkdir -p "$OUT"

for mode in fp32 bf16 autocast; do
  [[ -f "$OUT/py_$mode.json" ]] || "$PYTHON" tools/parity.py reference --texts "$TEXTS" \
    --mode "$mode" --out "$OUT/py_$mode.json" \
    --trace "$OUT/py_$mode.trace.safetensors" --trace-n "$TRACE_N"
done

score() { # device dtype numerics
  local name="rs_$2_${3//,/+}"
  [[ "$1" == cpu ]] || name="rs_$1_$2_${3//,/+}"
  [[ -f "$OUT/$name.json" ]] || ./target/release/score --model-dir "$MODEL" --texts "$TEXTS" \
    --device "$1" --dtype "$2" --numerics "$3" --out "$OUT/$name.json" \
    --trace "$OUT/$name.trace.safetensors" --trace-n "$TRACE_N"
}

score cpu f32 native
score cpu f32 ln
# one switch at a time, the two addition switches together, everything, everything but one
for numerics in native ln attn softmax act bias rne bias,rne faithful faithful,p32 \
  attn,act,bias,rne ln,act,bias,rne ln,attn,bias,rne ln,attn,act,rne ln,attn,act,bias; do
  score cpu bf16 "$numerics"
done

if [[ "$METAL" == 1 ]]; then
  score metal f32 native
  for numerics in native ln attn softmax act bias rne bias,rne faithful; do
    score metal bf16 "$numerics"
  done
fi

"$PYTHON" tools/parity.py summarize --out-dir "$OUT" --results "$RESULTS" --note "${NOTE:-}"
"$PYTHON" tools/parity.py tables "$RESULTS"
