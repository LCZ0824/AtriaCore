#!/usr/bin/env python3
"""生成右心房标注 manifest 和可由 nnU-Net 直接加载的精简权重。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import tempfile

import nibabel as nib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
ANNOTATION_DIR = ROOT / "annotations/right_atrium"
LABEL_DIR = ANNOTATION_DIR / "masks"
MANIFEST = ANNOTATION_DIR / "manifest.csv"
DATASET_METADATA = ANNOTATION_DIR / "dataset_metadata.json"
ANNOTATION_HASHES = ANNOTATION_DIR / "SHA256SUMS"
RESOURCE_DIR = ROOT / "src/atriacore/resources"
WEIGHT_DIR = ROOT / "weights"
INFERENCE_ASSET_NAME = "atriacore-fold4-inference-v0.1.0.pth"
INFERENCE_SERIALIZATION_NAME = "atriacore_fold4_inference.pth"
INFERENCE_CHECKPOINT = WEIGHT_DIR / "artifacts" / INFERENCE_ASSET_NAME

ORIGINAL_CHECKPOINT_SHA256 = (
    "55f5f12ab8c2905b0a4e4d980c76ae38e5a27cfccff066dc3ba14138d67c67dc"
)
INFERENCE_CHECKPOINT_SHA256 = (
    "b8fdd5fbbcaf1d5e567a6b0fd15d7d362bbeb5c7be1d118d5d85ad4420201edf"
)
EXPECTED_PARAMETER_COUNT = 105_546_632
EXPECTED_CONFIG_HASHES = {
    "plans.json": "61beabb0ef33e0201962a8f7aceae063b399ad877599416e1ee747cdc381f521",
    "dataset.json": "12ada562367cb1d34c58155997e9f39f142b748d3b377577ee2212cd1f1ccf5b",
    "splits_final.json": "ccc9c977f15d9db9ba84fa5ebe3f4991dd70f37677d4e747d086abb6ad875d7a",
}
CONFIG_PATHS = {
    "plans.json": RESOURCE_DIR / "plans.json",
    "dataset.json": RESOURCE_DIR / "dataset.json",
    "splits_final.json": ROOT / "configs/splits_final.json",
}
RELEASE_CASES = (
    "case_p1_pre",
    "case_p1_post",
    "case_p2_pre",
    "case_p2_post",
    "case_p3_pre",
    "case_p3_post",
    "case_p4_pre",
    "case_p4_post",
    "case_p5_pre",
    "case_p5_post",
    "case_p7_pre",
    "case_p7_post",
    "case_p9_pre",
    "case_p9_post",
    "case_p10_pre",
    "case_p10_post",
    "case_p11_pre",
    "case_p11_post",
    "case_p12_pre",
    "case_p12_post",
    "case_p14_pre",
    "case_p14_post",
    "case_p17_pre",
    "case_p17_post",
    "case_p18_pre",
    "case_p19_pre",
    "case_p19_post",
    "case_p21_pre",
    "case_p23_pre",
    "case_p23_post",
    "case_p25_pre",
    "case_p25_post",
    "case_p26_pre",
    "case_p26_post",
    "case_p28_pre",
    "case_p28_post",
    "case_p29_pre",
    "case_p29_post",
)
EXCLUDED_SOURCE_CENTER_CASES = tuple(
    f"case_p{patient}_{phase}"
    for patient in (6, 8, 13, 15, 16, 20, 22, 24, 27, 30)
    for phase in ("pre", "post")
)
ALLOWED_SOURCE_CHECKPOINT_GLOBALS = {
    "numpy._core.multiarray.scalar",
    "numpy.core.multiarray.scalar",
    "numpy.dtype",
}
CC_BY_40_URL = "https://creativecommons.org/licenses/by/4.0/"
ANNOTATION_ATTRIBUTION = (
    "AtriaCore authors. Cite the AtriaCore manuscript and Karim R. CDEMRIS "
    "fibrosis scar challenge dataset, version 5, "
    "doi:10.6084/m9.figshare.4214532.v5."
)
WEIGHT_ATTRIBUTION = (
    "AtriaCore authors. Cite the AtriaCore manuscript and nnU-Net when using "
    "these weights."
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_annotation_manifest() -> None:
    paths = sorted(LABEL_DIR.glob("*.nii.gz"))
    actual_cases = {path.name.removesuffix(".nii.gz") for path in paths}
    expected_cases = set(RELEASE_CASES)
    if actual_cases != expected_cases:
        missing = sorted(expected_cases - actual_cases)
        unexpected = sorted(actual_cases - expected_cases)
        raise ValueError(
            f"标注病例集合与 external38 合同不一致：missing={missing}, "
            f"unexpected={unexpected}"
        )

    rows = []
    for path in paths:
        image = nib.load(path)
        if np.dtype(image.get_data_dtype()) != np.dtype(np.uint8):
            raise ValueError(f"{path.name} 的数据类型不是 uint8")
        data = np.asanyarray(image.dataobj)
        values = tuple(int(value) for value in np.unique(data))
        if values != (0, 1):
            raise ValueError(f"{path.name} 的标签值不是 0/1：{values}")
        if len(image.header.extensions) != 0:
            raise ValueError(f"{path.name} 含 NIfTI extension")
        for field in ("descrip", "aux_file", "intent_name", "db_name"):
            if bytes(image.header[field]).rstrip(b"\x00 "):
                raise ValueError(f"{path.name} 的 {field} 非空")
        spacing = image.header.get_zooms()[:3]
        rows.append(
            {
                "case_id": path.name.removesuffix(".nii.gz"),
                "filename": path.name,
                "relative_path": f"masks/{path.name}",
                "phase": "pre" if "_pre" in path.name else "post",
                "ra_voxels": int(np.count_nonzero(data)),
                "spacing_x": f"{spacing[0]:.9g}",
                "spacing_y": f"{spacing[1]:.9g}",
                "spacing_z": f"{spacing[2]:.9g}",
                "size_x": image.shape[0],
                "size_y": image.shape[1],
                "size_z": image.shape[2],
                "sha256": sha256(path),
            }
        )
    with MANIFEST.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "name": "AtriaCore paper-matched external right-atrium reference masks",
        "version": "2",
        "case_count": len(RELEASE_CASES),
        "pre_scans": sum(case.endswith("_pre") for case in RELEASE_CASES),
        "post_scans": sum(case.endswith("_post") for case in RELEASE_CASES),
        "source_dataset": (
            "Karim R. CDEMRIS fibrosis scar challenge dataset, version 5, "
            "doi:10.6084/m9.figshare.4214532.v5"
        ),
        "source_dataset_license": "CC BY 4.0",
        "license_status": "active",
        "annotation_license": "CC-BY-4.0",
        "annotation_license_url": CC_BY_40_URL,
        "public_redistribution_authorized": True,
        "attribution": ANNOTATION_ATTRIBUTION,
        "release_scope": "38 RA-only external reference masks listed in release_cases",
        "label_definition": {"0": "background", "1": "RA"},
        "release_cases": list(RELEASE_CASES),
        "excluded_source_center_cases": list(EXCLUDED_SOURCE_CENTER_CASES),
        "excluded_incorrect_view_scan": "case_p18_post",
        "excluded_duplicate_scan": "case_p21_post",
        "retained_duplicate_scan": "case_p26_post",
        "geometry": "NIfTI geometry preserved from the paper reference masks",
    }
    DATASET_METADATA.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    lines = [f"{row['sha256']}  {row['relative_path']}" for row in rows]
    lines.append(f"{sha256(MANIFEST)}  {MANIFEST.name}")
    lines.append(f"{sha256(DATASET_METADATA)}  {DATASET_METADATA.name}")
    ANNOTATION_HASHES.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_inference_checkpoint(original: Path) -> dict[str, object]:
    if sha256(original) != ORIGINAL_CHECKPOINT_SHA256:
        raise ValueError("原始 checkpoint SHA-256 不匹配，拒绝派生")
    unsafe_globals = set(torch.serialization.get_unsafe_globals_in_checkpoint(original))
    unexpected_globals = unsafe_globals - ALLOWED_SOURCE_CHECKPOINT_GLOBALS
    if unexpected_globals:
        raise ValueError(f"原始 checkpoint 含未授权全局对象：{unexpected_globals}")
    numpy_core = getattr(np, "_core", None)
    if numpy_core is None:
        numpy_core = np.core
    safe_globals = [
        numpy_core.multiarray.scalar,
        np.dtype,
        type(np.dtype(np.float32)),
        type(np.dtype(np.float64)),
    ]
    with torch.serialization.safe_globals(safe_globals):
        checkpoint = torch.load(original, map_location="cpu", weights_only=True)
    keep = (
        "network_weights",
        "init_args",
        "trainer_name",
        "inference_allowed_mirroring_axes",
    )
    inference = {key: checkpoint[key] for key in keep}
    source_state = checkpoint["network_weights"]
    INFERENCE_CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".atriacore-checkpoint-", dir=INFERENCE_CHECKPOINT.parent
    ) as temporary_directory:
        staged_checkpoint = Path(temporary_directory) / INFERENCE_SERIALIZATION_NAME
        torch.save(inference, staged_checkpoint)
        unsafe_globals = torch.serialization.get_unsafe_globals_in_checkpoint(
            staged_checkpoint
        )
        if unsafe_globals:
            raise ValueError(f"精简 checkpoint 含不安全全局对象：{unsafe_globals}")
        reloaded = torch.load(staged_checkpoint, map_location="cpu", weights_only=True)
        if set(reloaded) != set(keep):
            raise ValueError("精简 checkpoint 出现非推理字段")
        derived_state = reloaded["network_weights"]
        if len(derived_state) != 567:
            raise ValueError("精简 checkpoint 的 state-dict 键数不是 567")
        if source_state.keys() != derived_state.keys():
            raise ValueError("精简 checkpoint 的 state-dict 键不一致")
        for key in source_state:
            source_tensor = source_state[key]
            derived_tensor = derived_state[key]
            if not isinstance(source_tensor, torch.Tensor) or not isinstance(
                derived_tensor, torch.Tensor
            ):
                raise ValueError(f"精简 checkpoint 张量类型不一致：{key}")
            if (
                source_tensor.dtype != derived_tensor.dtype
                or source_tensor.shape != derived_tensor.shape
                or source_tensor.layout != derived_tensor.layout
                or source_tensor.stride() != derived_tensor.stride()
            ):
                raise ValueError(f"精简 checkpoint 张量元数据不一致：{key}")
            if not torch.equal(source_tensor, derived_tensor):
                raise ValueError(f"精简 checkpoint 张量不一致：{key}")
        inference_sha256 = sha256(staged_checkpoint)
        if inference_sha256 != INFERENCE_CHECKPOINT_SHA256:
            raise ValueError(
                "派生 checkpoint SHA-256 不匹配："
                f"expected={INFERENCE_CHECKPOINT_SHA256}, actual={inference_sha256}"
            )
        staged_checkpoint.replace(INFERENCE_CHECKPOINT)
    return {
        "original_sha256": ORIGINAL_CHECKPOINT_SHA256,
        "inference_sha256": inference_sha256,
        "network_key_count": len(source_state),
        "parameter_count": EXPECTED_PARAMETER_COUNT,
        "trainer_name": reloaded["trainer_name"],
        "configuration": reloaded["init_args"]["configuration"],
        "fold": reloaded["init_args"]["fold"],
        "mirroring_axes": list(reloaded["inference_allowed_mirroring_axes"]),
        "release_tag": "v0.1.0",
        "asset_name": INFERENCE_ASSET_NAME,
        "asset_url": (
            "https://github.com/LCZ0824/AtriaCore/releases/download/v0.1.0/"
            f"{INFERENCE_ASSET_NAME}"
        ),
        "license_status": "active",
        "license": "CC-BY-4.0",
        "license_url": CC_BY_40_URL,
        "attribution": WEIGHT_ATTRIBUTION,
        "release_scope": "inference-only fold-4 checkpoint asset",
    }


def verify_configs() -> None:
    for filename, expected in EXPECTED_CONFIG_HASHES.items():
        actual = sha256(CONFIG_PATHS[filename])
        if actual != expected:
            raise ValueError(f"配置哈希不匹配：{filename}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--original-checkpoint", type=Path)
    args = parser.parse_args()
    verify_configs()
    build_annotation_manifest()
    if args.original_checkpoint is not None:
        metadata = build_inference_checkpoint(args.original_checkpoint.resolve())
        (WEIGHT_DIR / "metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        lines = [
            f"{metadata['inference_sha256']}  artifacts/{INFERENCE_CHECKPOINT.name}",
            f"{sha256(WEIGHT_DIR / 'metadata.json')}  metadata.json",
        ]
        (WEIGHT_DIR / "SHA256SUMS").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
