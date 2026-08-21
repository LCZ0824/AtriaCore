# Third-party licenses

- nnU-Net v2.6.2: Apache License 2.0. The upstream license is retained in
  `LICENSE`. Source: <https://github.com/MIC-DKFZ/nnUNet/tree/v2.6.2>.
- dynamic-network-architectures 0.4.2: Apache License 2.0. AtriaCore imports its
  encoder, decoder, helpers, and initialization utilities as a Python
  dependency.
- PyTorch: BSD 3-Clause License.
- NumPy, SciPy, NiBabel, and other runtime dependencies retain their respective
  upstream licenses.

The repository-authored documentation and metadata, including the supporting
files under `annotations/right_atrium/` and `weights/`, remain covered by the
root Apache License 2.0. The exceptions are the 39 RA mask files and the
inference-only model asset described below; those files are released under CC
BY 4.0.

The external right-atrium annotation package is a derivative annotation layer
for the public cDEMRIS dataset. The 39 RA mask files are released under CC BY
4.0 with attribution to **AtriaCore authors**. Users must cite the AtriaCore
manuscript and Karim R. *CDEMRIS fibrosis scar challenge dataset*, version 5,
doi:10.6084/m9.figshare.4214532.v5. Users must obtain source images from the
original repository and comply with its terms. The source dataset license is
separate from the annotation license; see `annotations/right_atrium/LICENSE`.

The inference-only model asset is also released under CC BY 4.0 with
attribution to **AtriaCore authors**. It is a Release asset rather than a
Git-tracked file; see `weights/LICENSE`.
