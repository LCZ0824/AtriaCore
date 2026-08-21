# Data card: external right-atrium annotations

## Contents

The package contains the 39 RA-only binary NIfTI masks used in the paper's
independent external test. Values are `0=background` and `1=RA`. Twenty scans
from patients 6, 8, 13, 15, 16, 20, 22, 24, 27, and 30 in the
source-center-overlap group are not distributed in this paper-matched release.
Both pre- and post-ablation scans are excluded for each of these patients.
`case_p18_post` is absent because an incorrect imaging view prevented a
complete biatrial reference; `case_p18_pre` remains in the release.

## Annotation process

Two cardiologists independently delineated the external RA masks and a third
cardiologist reviewed all masks with disagreements resolved by consensus. The
three annotators were blinded to model identity, predictions, and performance
results during delineation and review. Mean interannotator Dice between the two
primary annotators was 0.9436.

## Source images

Images and published LA masks are not redistributed here. Obtain them from:

Karim R. *CDEMRIS fibrosis scar challenge dataset*. figshare; 2016, version 5.
doi:10.6084/m9.figshare.4214532.v5. The source dataset is licensed CC BY 4.0.

## Integrity and privacy

Each released label has an empty NIfTI description, auxiliary-file field,
intent name, and extension list. The files contain only binary arrays and image
geometry. Verify `SHA256SUMS` before use.

## License and attribution

The annotation package is released under CC BY 4.0. The license applies only to
the 39 newly generated RA reference masks and requires attribution to
**AtriaCore authors**. Cite the AtriaCore manuscript and the source dataset:
Karim R. *CDEMRIS fibrosis scar challenge dataset*, version 5,
doi:10.6084/m9.figshare.4214532.v5. The source dataset license does not by
itself authorize reuse of the newly generated RA annotations outside this
license. Any reuse must preserve source-dataset attribution and comply with
applicable ethics and institutional requirements.
