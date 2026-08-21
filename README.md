# AtriaCore

AtriaCore is a single-stage three-dimensional nnU-Net v2 extension for joint
left-atrial (LA) and right-atrial (RA) cavity segmentation from LGE-MRI. This
repository contains the paper-matched network, its exact inference resources,
39 external RA reference masks, and a verified fold-4 inference release.

## Install

Python 3.10 or newer is required. Install PyTorch for the target hardware, then
install the released package:

```bash
python -m pip install "git+https://github.com/LCZ0824/AtriaCore.git@v0.1.0"
```

The package depends on `nnunetv2==2.6.2` and does not vendor or replace the
upstream `nnunetv2` package.

## Inference

The paper model is exposed through one command. A single NIfTI file or a
directory containing strictly named `*_0000.nii.gz` files is accepted:

```bash
atriacore_predict -i INPUT -o OUTPUT
```

The command downloads the fixed `v0.1.0` inference-only fold-4 asset to a
versioned local cache, verifies it, and reuses nnU-Net preprocessing, mirrored
sliding-window inference, Gaussian aggregation, and export. For an offline
run, provide a verified local asset:

```bash
atriacore_predict -i INPUT -o OUTPUT --weights /path/to/atriacore-fold4-inference-v0.1.0.pth
```

Expected model SHA-256:

```text
b8fdd5fbbcaf1d5e567a6b0fd15d7d362bbeb5c7be1d118d5d85ad4420201edf
```

Output labels are `0=background`, `1=LA`, and `2=RA`. The default paper path
uses fold 4, step size `0.5`, Gaussian aggregation, and mirroring axes
`(0, 1, 2)`. No cascade, ensemble, connected-component cleanup, or other
prediction-dependent postprocessing is applied.

## Data

`annotations/right_atrium/` contains the 39 binary RA-only reference masks used
for the independent external test cohort. They are not training labels and are
not complete biatrial references. The source images and published LA masks are
not redistributed here. See `annotations/right_atrium/README.md` and
`docs/DATA_CARD.md` for the exclusion list, integrity checks, source citation,
and CC BY 4.0 terms.

## Training boundary

The repository does not include the Dataset003_All training images or complete
biatrial training labels. The external RA masks are evaluation references, not
training labels. The source code and `configs/splits_final.json` document the
paper implementation, but the public `v0.1.0` interface promises inference only
through `atriacore_predict`.

## Limitations

This research model is not a medical device and is not intended for diagnosis,
treatment, or unsupervised clinical use. Performance may vary with scanner
vendor, acquisition protocol, resolution, anatomy, pathology, and annotation
style. Independent validation is required for any new setting.

## License

The AtriaCore code and repository-authored documentation and metadata,
including the supporting files under `annotations/right_atrium/` and
`weights/`, are distributed under the Apache License 2.0. That license does not
apply to the 39 RA mask files or the inference-only model asset; those files are
separately released under CC BY 4.0 with attribution to **AtriaCore authors**.
See `NOTICE`, the two controlling license files, and
`THIRD_PARTY_LICENSES.md`.

## Citation

Please cite the AtriaCore manuscript, nnU-Net, and (when using the RA masks) the
cDEMRIS source dataset. The author list and machine-readable citation metadata
are in `CITATION.cff`.
