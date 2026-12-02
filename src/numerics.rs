//! Which operations of a reduced-precision forward pass are computed in fp32.

use anyhow::{Result, bail};

/// Each flag moves one kind of operation to fp32 and rounds the result to the model dtype
/// once, to nearest. With every flag off (`native`) all operations run in the model dtype
/// with candle's stock kernels. In an fp32 model only `ln` has an effect: it selects the
/// two-pass LayerNorm instead of candle's fused kernel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Numerics {
    /// LayerNorm in fp32, two passes: subtract the mean, then take the variance of the
    /// centered values. Off: candle's fused kernel, which gets the variance in one pass as
    /// `E[x^2] - mean^2`.
    pub ln: bool,
    /// `QK^T`, the padding mask, and softmax in fp32. Only the probabilities are rounded
    /// before they multiply `V`.
    pub attn: bool,
    /// The softmax half of `attn` on its own: the scores are still rounded to the model
    /// dtype, and only the softmax over them runs in fp32. Ignored when `attn` is on.
    pub softmax: bool,
    /// GELU and tanh evaluated in fp32.
    pub act: bool,
    /// Linear as one fp32 expression, `x W^T + b`, rounded once. Off: the matmul result is
    /// rounded to the model dtype and the bias is added afterwards, which rounds twice.
    pub bias: bool,
    /// Additions of two model-dtype tensors (the embedding sum, the residual connections,
    /// and the bias when `bias` is off) are done in fp32 and rounded to nearest. Off:
    /// candle's add kernel for the dtype, whose rounding depends on the backend.
    pub rne: bool,
    /// The small parameters used by the fp32 paths (LayerNorm weight and bias, Linear bias)
    /// keep their original fp32 values. Off: they are first rounded to the model dtype, as
    /// they are in a PyTorch model converted with `model.to(torch.bfloat16)`.
    pub p32: bool,
}

impl Numerics {
    pub const NATIVE: Numerics = Numerics {
        ln: false,
        attn: false,
        softmax: false,
        act: false,
        bias: false,
        rne: false,
        p32: false,
    };
    pub const FAITHFUL: Numerics = Numerics {
        ln: true,
        attn: true,
        softmax: false,
        act: true,
        bias: true,
        rne: true,
        p32: false,
    };

    /// Comma separated flags, for example `ln,attn`. `faithful` turns on ln, attn, act, bias
    /// and rne; `native` turns on nothing. `p32` combines with either: `faithful,p32`.
    pub fn parse(s: &str) -> Result<Self> {
        let mut n = Self::NATIVE;
        for part in s.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            match part {
                "native" => {}
                "faithful" => {
                    n = Self {
                        p32: n.p32,
                        ..Self::FAITHFUL
                    }
                }
                "ln" => n.ln = true,
                "attn" => n.attn = true,
                "softmax" => n.softmax = true,
                "act" => n.act = true,
                "bias" => n.bias = true,
                "rne" => n.rne = true,
                "p32" => n.p32 = true,
                other => bail!(
                    "unknown numerics flag {other:?}: native, faithful, ln, attn, softmax, act, \
                     bias, rne, p32"
                ),
            }
        }
        // `attn` already runs the softmax in fp32
        n.softmax &= !n.attn;
        Ok(n)
    }

    /// Canonical name, the inverse of `parse`.
    pub fn name(&self) -> String {
        let core = Self {
            p32: false,
            ..*self
        };
        let mut out = if core == Self::FAITHFUL {
            "faithful".to_string()
        } else if core == Self::NATIVE {
            "native".to_string()
        } else {
            [
                ("ln", self.ln),
                ("attn", self.attn),
                ("softmax", self.softmax),
                ("act", self.act),
                ("bias", self.bias),
                ("rne", self.rne),
            ]
            .iter()
            .filter(|(_, on)| *on)
            .map(|(name, _)| *name)
            .collect::<Vec<_>>()
            .join(",")
        };
        if self.p32 {
            out.push_str(",p32");
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::Numerics;

    #[test]
    fn parse_and_name_round_trip() {
        for s in [
            "native",
            "faithful",
            "faithful,p32",
            "native,p32",
            "ln,attn",
            "bias,rne",
            "softmax",
            "ln,softmax,rne",
            "attn,act,bias,p32",
        ] {
            assert_eq!(Numerics::parse(s).unwrap().name(), s);
        }
        assert_eq!(
            Numerics::parse("p32, faithful").unwrap().name(),
            "faithful,p32"
        );
        assert_eq!(
            Numerics::parse("rne,ln,attn,act,bias").unwrap().name(),
            "faithful"
        );
        assert_eq!(
            Numerics::parse("ln,attn,act,bias").unwrap().name(),
            "ln,attn,act,bias"
        );
        assert_eq!(Numerics::parse("").unwrap(), Numerics::NATIVE);
        assert_eq!(Numerics::parse("softmax,attn").unwrap().name(), "attn");
        assert!(Numerics::parse("fast").is_err());
    }
}
