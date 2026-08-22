# AtriaCore

3D left- and right-atrial cavity segmentation for LGE-MRI using nnU-Net v2.

## Install

Python 3.10+ and PyTorch are required.

```bash
python -m pip install "git+https://github.com/LCZ0824/AtriaCore.git@v0.1.0"
```

The package uses `nnunetv2==2.6.2`.

## Inference

Predict from one `*_0000.nii.gz` file or a directory of such files:

```bash
atriacore_predict -i INPUT -o OUTPUT
```

For an offline run, provide the local checkpoint:

```bash
atriacore_predict -i INPUT -o OUTPUT --weights /path/to/atriacore-fold4-inference-v0.1.0.pth
```

Checkpoint SHA-256:

```text
b8fdd5fbbcaf1d5e567a6b0fd15d7d362bbeb5c7be1d118d5d85ad4420201edf
```

Labels: `0=background`, `1=LA`, `2=RA`.

## Data

`annotations/right_atrium/` contains 39 binary RA masks. See its README and
`manifest.csv` for details.

## License

Code and repository files: Apache-2.0. RA masks and the `v0.1.0` checkpoint:
CC BY 4.0. See the corresponding `LICENSE` files.

## Citation

Cite AtriaCore and nnU-Net. When using the RA masks, also cite the cDEMRIS
dataset. See `CITATION.cff`.
