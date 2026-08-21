# Model weights

The official paper model is the validation-selected fold-4 checkpoint from
`nnUNetTrainerAHSRSRCBCC__nnUNetPlans__3d_fullres`.

- Release asset: `atriacore-fold4-inference-v0.1.0.pth`
- Release URL:
  <https://github.com/LCZ0824/AtriaCore/releases/download/v0.1.0/atriacore-fold4-inference-v0.1.0.pth>
- Inference SHA-256:
  `b8fdd5fbbcaf1d5e567a6b0fd15d7d362bbeb5c7be1d118d5d85ad4420201edf`
- Original training checkpoint SHA-256:
  `55f5f12ab8c2905b0a4e4d980c76ae38e5a27cfccff066dc3ba14138d67c67dc`
- Mirroring axes: `(0, 1, 2)`

The Release asset retains only `network_weights`, `init_args`, `trainer_name`,
and `inference_allowed_mirroring_axes`. It is licensed under CC BY 4.0; see
`LICENSE`. Attribute the asset to **AtriaCore authors** and cite the AtriaCore
manuscript and nnU-Net.

The local `artifacts/` directory is ignored by Git. Verify the downloaded file
against `SHA256SUMS` before loading it. CC BY 4.0 applies only to the named
inference-only model asset; this repository-authored README, `LICENSE`,
`metadata.json`, and `SHA256SUMS` remain covered by the root Apache License 2.0.
