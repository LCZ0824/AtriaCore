# Right-atrium annotations

Version 2 contains 38 binary RA masks (20 pre-ablation and 18 post-ablation). Values are `0=background` and `1=RA`.
`manifest.csv` records phase, geometry, voxel count, and SHA-256.

Entries `case_p21_post` and `case_p26_post` contain identical MRI
volumes with different left atrial contours. We retained `case_p26_post`
because its contours were more consistent across adjacent slices.
Review corrected isolated voxels, small holes, and local
boundary irregularities in nine RA masks.

Verify with `sha256sum -c SHA256SUMS`.

CC BY 4.0. Attribution: AtriaCore authors. Cite AtriaCore and the cDEMRIS
dataset (`doi:10.6084/m9.figshare.4214532.v5`). See `LICENSE`.
