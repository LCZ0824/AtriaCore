# Right-atrium annotations

39 binary RA masks for the paper's independent external test cohort.
`manifest.csv` records phase, geometry, voxel count, and SHA-256. Values are
`0=background` and `1=RA`.

Both phases are excluded for patients 6, 8, 13, 15, 16, 20, 22, 24, 27, and
30. `case_p18_pre` is included; `case_p18_post` is unavailable.

Verify with `sha256sum -c SHA256SUMS`.

The masks are released under CC BY 4.0. Required attribution: AtriaCore
authors. Cite the AtriaCore manuscript and the cDEMRIS dataset
(`doi:10.6084/m9.figshare.4214532.v5`). See `LICENSE`.
