//! A candle implementation of `RobertaForSequenceClassification` with switches for where
//! fp32 is used inside a bf16 forward pass, built to measure how closely a Rust port tracks
//! PyTorch. See the README for the question, the method, and the measured results.

pub mod input;
pub mod model;
pub mod numerics;
