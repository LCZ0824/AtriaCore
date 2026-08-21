# Right-atrium annotations

This directory contains the 39 binary RA masks used in the paper's independent
external test cohort. `manifest.csv` records phase, geometry, voxel count, and
SHA-256 for every mask. Values are `0=background` and `1=RA`.

The release excludes both phases for patients 6, 8, 13, 15, 16, 20, 22, 24,
27, and 30. It includes `case_p18_pre`; `case_p18_post` is unavailable because
of an incorrect imaging view.

Run `sha256sum -c SHA256SUMS` from this directory before use. Source images are
available separately from doi:10.6084/m9.figshare.4214532.v5 under CC BY 4.0.

The 39 masks are released under Creative Commons Attribution 4.0 International
(CC BY 4.0). The license applies only to these newly generated RA reference
masks; see `LICENSE` and <https://creativecommons.org/licenses/by/4.0/>.
The repository-authored `README.md`, `LICENSE`, `manifest.csv`,
`dataset_metadata.json`, and `SHA256SUMS` remain covered by the root Apache
License 2.0.

Required attribution: **AtriaCore authors**. Cite the AtriaCore manuscript and
the source cDEMRIS dataset: Karim R. *CDEMRIS fibrosis scar challenge dataset*,
version 5, doi:10.6084/m9.figshare.4214532.v5. The source images and published
LA masks are not redistributed here and remain subject to their source terms.
