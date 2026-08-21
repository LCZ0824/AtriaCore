# Model card

## Model

- Architecture: single-stage 3D encoder-decoder with AHSR, training-only SRC,
  and a bounded BCC bottleneck update.
- Input: one LGE-MRI channel.
- Output: three-class voxel logits (`background`, `LA`, `RA`).
- Selected model: fold 4, `checkpoint_best.pth`, epoch 285.
- Validation-selected EMA Dice: 0.9353683.
- Original checkpoint SHA-256:
  `55f5f12ab8c2905b0a4e4d980c76ae38e5a27cfccff066dc3ba14138d67c67dc`.
- Inference: mirroring axes `(0, 1, 2)`, sliding window, Gaussian aggregation,
  argmax, no connected-component cleanup.
- Release verification: the cleaned architecture strict-loads all 567 network
  keys from the inference-only checkpoint without missing or unexpected keys.

## Intended use

The model supports research on automated biatrial cavity segmentation in
LGE-MRI. Performance was evaluated on public atrial-fibrillation cohorts. It
has not been validated as a clinical device or for autonomous care decisions.

## Limitations

Generalization may vary with scanner vendor, acquisition protocol, spatial
resolution, anatomy, pathology, and annotation style. The external study was
restricted to a public challenge cohort after source-center exclusions. Users
must perform independent validation for any new setting.

## Security

Load only official artifacts whose SHA-256 matches the published value. The
release checkpoint contains no unsafe globals and supports
`torch.load(..., weights_only=True)`.

## License and attribution

The official inference-only fold-4 checkpoint is distributed as the fixed
`v0.1.0` Release asset under CC BY 4.0. Attribute it to **AtriaCore authors**
and cite the AtriaCore manuscript and nnU-Net. The asset SHA-256 is
`b8fdd5fbbcaf1d5e567a6b0fd15d7d362bbeb5c7be1d118d5d85ad4420201edf`.
