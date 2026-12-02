//! Padded model inputs.

use anyhow::{Result, ensure};
use candle_core::{Device, Tensor};

/// RoBERTa position ids, as in transformers `create_position_ids_from_input_ids`: the
/// running count of non-pad tokens plus `pad`, and `pad` itself at pad tokens. The ids come
/// from the token ids, not from the attention mask, so a pad id inside the text also takes
/// position `pad` and does not advance the count.
pub fn position_ids(row: &[u32], pad: u32) -> Vec<u32> {
    let mut seen = 0u32;
    row.iter()
        .map(|&id| {
            if id == pad {
                pad
            } else {
                seen += 1;
                seen + pad
            }
        })
        .collect()
}

/// One batch, padded on the right to the longest row.
pub struct Batch {
    /// Token ids, `(batch, width)`, u32.
    pub ids: Tensor,
    /// Position ids, `(batch, width)`, u32.
    pub pos: Tensor,
    /// Additive attention mask, `(batch, 1, 1, width)`, fp32: 0 at real tokens and `-inf`
    /// at padding added here. A pad id that is part of a row stays attendable, as it does
    /// with the attention mask a tokenizer returns.
    pub mask_bias: Tensor,
    pub width: usize,
}

impl Batch {
    pub fn new(rows: &[&[u32]], pad: u32, device: &Device) -> Result<Self> {
        ensure!(!rows.is_empty(), "empty batch");
        let b = rows.len();
        let width = rows.iter().map(|r| r.len()).max().unwrap_or(0);
        ensure!(width > 0, "batch of empty rows");
        let mut ids = vec![pad; b * width];
        let mut pos = vec![pad; b * width];
        let mut bias = vec![f32::NEG_INFINITY; b * width];
        for (r, row) in rows.iter().enumerate() {
            let at = r * width;
            ids[at..at + row.len()].copy_from_slice(row);
            pos[at..at + row.len()].copy_from_slice(&position_ids(row, pad));
            bias[at..at + row.len()].fill(0.0);
        }
        Ok(Batch {
            ids: Tensor::from_vec(ids, (b, width), device)?,
            pos: Tensor::from_vec(pos, (b, width), device)?,
            mask_bias: Tensor::from_vec(bias, (b, 1, 1, width), device)?,
            width,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn position_ids_count_non_pad_tokens() {
        // <s> a b </s>
        assert_eq!(position_ids(&[0, 9, 8, 2], 1), vec![2, 3, 4, 5]);
        // a pad id in the middle keeps position `pad` and does not advance the count
        assert_eq!(position_ids(&[0, 9, 1, 8, 2], 1), vec![2, 3, 1, 4, 5]);
        // a different pad id shifts the offset
        assert_eq!(position_ids(&[5, 0, 6], 0), vec![1, 0, 2]);
    }

    #[test]
    fn batch_pads_ids_positions_and_mask() -> Result<()> {
        let rows: [&[u32]; 2] = [&[0, 9, 2], &[0, 9, 1, 8, 2]];
        let b = Batch::new(&rows, 1, &Device::Cpu)?;
        assert_eq!(b.width, 5);
        assert_eq!(
            b.ids.to_vec2::<u32>()?,
            vec![vec![0, 9, 2, 1, 1], vec![0, 9, 1, 8, 2]]
        );
        assert_eq!(
            b.pos.to_vec2::<u32>()?,
            vec![vec![2, 3, 4, 1, 1], vec![2, 3, 1, 4, 5]]
        );
        let m = b.mask_bias.flatten_all()?.to_vec1::<f32>()?;
        let inf = f32::NEG_INFINITY;
        assert_eq!(m, vec![0.0, 0.0, 0.0, inf, inf, 0.0, 0.0, 0.0, 0.0, 0.0]);
        Ok(())
    }
}
