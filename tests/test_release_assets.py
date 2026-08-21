from __future__ import annotations

import importlib
import json
from pathlib import Path
import sys
import tomllib
from zipfile import ZipFile

import nibabel as nib
import numpy as np
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
assets = importlib.import_module("prepare_release_assets")


def _fake_source_and_inference_checkpoints(
    derived_network_weights: dict[str, torch.Tensor] | None = None,
) -> tuple[dict, dict]:
    network_weights = {f"weight_{index}": torch.tensor(index) for index in range(567)}
    inference = {
        "network_weights": (
            network_weights
            if derived_network_weights is None
            else derived_network_weights
        ),
        "init_args": {"configuration": "3d_fullres", "fold": 4},
        "trainer_name": "nnUNetTrainerAHSRSRCBCC",
        "inference_allowed_mirroring_axes": (0, 1, 2),
    }
    return {
        **inference,
        "network_weights": network_weights,
        "optimizer_state": {},
    }, inference


def _stub_checkpoint_derivation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    derived_sha256: str,
    derived_network_weights: dict[str, torch.Tensor] | None = None,
) -> list[dict]:
    original = tmp_path / "checkpoint_best.pth"
    destination = tmp_path / "atriacore-fold4-inference-v0.1.0.pth"
    source, inference = _fake_source_and_inference_checkpoints(derived_network_weights)
    load_calls: list[dict] = []

    def fake_sha256(path: Path) -> str:
        if Path(path) == original:
            return assets.ORIGINAL_CHECKPOINT_SHA256
        return derived_sha256

    def fake_load(path: Path, *args, **kwargs):
        load_calls.append(kwargs)
        return source if Path(path) == original else inference

    monkeypatch.setattr(assets, "INFERENCE_CHECKPOINT", destination)
    monkeypatch.setattr(assets, "sha256", fake_sha256)
    monkeypatch.setattr(assets.torch, "load", fake_load)

    def fake_save(_, path: Path) -> None:
        Path(path).write_bytes(b"staged checkpoint")

    monkeypatch.setattr(assets.torch, "save", fake_save)
    monkeypatch.setattr(
        assets.torch.serialization,
        "get_unsafe_globals_in_checkpoint",
        lambda _: [],
    )
    return load_calls


def _write_mask(path: Path, *, dtype: np.dtype = np.dtype(np.uint8)) -> None:
    data = np.zeros((2, 2, 2), dtype=dtype)
    data[0, 0, 0] = 1
    nib.save(nib.Nifti1Image(data, np.eye(4)), path)


def test_manifest_builder_rejects_wrong_39_case_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    label_dir = tmp_path / "masks"
    label_dir.mkdir()
    wrong_cases = tuple(
        f"case_p{patient}_{phase}"
        for patient in range(11, 31)
        for phase in ("pre", "post")
        if not (patient == 18 and phase == "post")
    )
    for case in wrong_cases:
        _write_mask(label_dir / f"{case}.nii.gz")

    monkeypatch.setattr(assets, "LABEL_DIR", label_dir)
    monkeypatch.setattr(assets, "MANIFEST", tmp_path / "manifest.csv")
    monkeypatch.setattr(assets, "ANNOTATION_HASHES", tmp_path / "SHA256SUMS")

    with pytest.raises(ValueError, match="病例集合"):
        assets.build_annotation_manifest()


def test_public_builder_freezes_the_exact_external39_contract() -> None:
    assert len(assets.RELEASE_CASES) == 39
    assert "case_p18_pre" in assets.RELEASE_CASES
    assert "case_p18_post" not in assets.RELEASE_CASES
    assert not {
        f"case_p{patient}_{phase}"
        for patient in (6, 8, 13, 15, 16, 20, 22, 24, 27, 30)
        for phase in ("pre", "post")
    } & set(assets.RELEASE_CASES)


def test_manifest_builder_rejects_binary_mask_with_non_uint8_dtype(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    label_dir = tmp_path / "masks"
    label_dir.mkdir()
    case = "case_test_pre"
    _write_mask(label_dir / f"{case}.nii.gz", dtype=np.dtype(np.int16))
    monkeypatch.setattr(assets, "RELEASE_CASES", (case,))
    monkeypatch.setattr(assets, "LABEL_DIR", label_dir)
    monkeypatch.setattr(assets, "MANIFEST", tmp_path / "manifest.csv")
    monkeypatch.setattr(assets, "DATASET_METADATA", tmp_path / "metadata.json")
    monkeypatch.setattr(assets, "ANNOTATION_HASHES", tmp_path / "SHA256SUMS")

    with pytest.raises(ValueError, match="uint8"):
        assets.build_annotation_manifest()


def test_checkpoint_builder_uses_weights_only_for_all_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    load_calls = _stub_checkpoint_derivation(
        tmp_path,
        monkeypatch,
        derived_sha256="b8fdd5fbbcaf1d5e567a6b0fd15d7d362bbeb5c7be1d118d5d85ad4420201edf",
    )

    assets.build_inference_checkpoint(tmp_path / "checkpoint_best.pth")

    assert len(load_calls) == 2
    assert all(call["weights_only"] is True for call in load_calls)
    assert (
        tmp_path / "atriacore-fold4-inference-v0.1.0.pth"
    ).read_bytes() == b"staged checkpoint"
    assert not list(tmp_path.glob(".atriacore-checkpoint-*"))


def test_torch_save_archive_bytes_depend_on_destination_basename(
    tmp_path: Path,
) -> None:
    legacy = tmp_path / "atriacore_fold4_inference.pth"
    formal = tmp_path / "atriacore-fold4-inference-v0.1.0.pth"
    payload = {"network_weights": {"weight": torch.tensor([1, 2, 3])}}

    torch.save(payload, legacy)
    torch.save(payload, formal)

    assert legacy.read_bytes() != formal.read_bytes()
    with ZipFile(legacy) as archive:
        legacy_roots = {name.split("/", 1)[0] for name in archive.namelist()}
    with ZipFile(formal) as archive:
        formal_roots = {name.split("/", 1)[0] for name in archive.namelist()}
    assert legacy_roots == {"atriacore_fold4_inference"}
    assert formal_roots == {"atriacore-fold4-inference-v0.1.0"}


def test_checkpoint_builder_serializes_with_legacy_name_then_publishes_formal_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = tmp_path / "checkpoint_best.pth"
    destination = tmp_path / "atriacore-fold4-inference-v0.1.0.pth"
    source, inference = _fake_source_and_inference_checkpoints()
    save_paths: list[Path] = []
    real_save = torch.save

    def fake_sha256(path: Path) -> str:
        if Path(path) == original:
            return assets.ORIGINAL_CHECKPOINT_SHA256
        return assets.INFERENCE_CHECKPOINT_SHA256

    def fake_load(path: Path, *args, **kwargs):
        return source if Path(path) == original else inference

    def recording_save(payload, path: Path) -> None:
        save_paths.append(Path(path))
        real_save(payload, path)

    monkeypatch.setattr(assets, "INFERENCE_CHECKPOINT", destination)
    monkeypatch.setattr(assets, "sha256", fake_sha256)
    monkeypatch.setattr(assets.torch, "load", fake_load)
    monkeypatch.setattr(assets.torch, "save", recording_save)
    monkeypatch.setattr(
        assets.torch.serialization,
        "get_unsafe_globals_in_checkpoint",
        lambda _: [],
    )

    assets.build_inference_checkpoint(original)

    assert [path.name for path in save_paths] == ["atriacore_fold4_inference.pth"]
    assert destination.is_file()
    assert not (tmp_path / "atriacore_fold4_inference.pth").exists()
    with ZipFile(destination) as archive:
        roots = {name.split("/", 1)[0] for name in archive.namelist()}
    assert roots == {"atriacore_fold4_inference"}


def test_checkpoint_builder_rejects_derived_hash_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "atriacore-fold4-inference-v0.1.0.pth"
    destination.write_bytes(b"existing release asset")
    _stub_checkpoint_derivation(
        tmp_path,
        monkeypatch,
        derived_sha256="0" * 64,
    )

    with pytest.raises(ValueError, match="派生 checkpoint SHA-256"):
        assets.build_inference_checkpoint(tmp_path / "checkpoint_best.pth")

    assert destination.read_bytes() == b"existing release asset"


def test_checkpoint_builder_rejects_tensor_dtype_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    derived_weights = {f"weight_{index}": torch.tensor(index) for index in range(567)}
    derived_weights["weight_0"] = torch.tensor(0, dtype=torch.float32)
    _stub_checkpoint_derivation(
        tmp_path,
        monkeypatch,
        derived_sha256="b8fdd5fbbcaf1d5e567a6b0fd15d7d362bbeb5c7be1d118d5d85ad4420201edf",
        derived_network_weights=derived_weights,
    )

    with pytest.raises(ValueError, match="张量元数据不一致"):
        assets.build_inference_checkpoint(tmp_path / "checkpoint_best.pth")


def test_manifest_uses_portable_lf_line_endings() -> None:
    manifest = (ROOT / "annotations/right_atrium/manifest.csv").read_bytes()
    assert b"\r" not in manifest


EXPECTED_AUTHORS = [
    {"name": "Chengze Lin"},
    {"name": "Ning Zhang"},
    {"name": "Hanwen Ni"},
    {"name": "Qing Cao"},
    {"name": "Yongyin Lan"},
    {"name": "Zi Zeng"},
    {"name": "Lingfang Zhuang"},
    {"name": "Yun Xie"},
    {"name": "Kang Chen"},
]
CC_BY_40_URL = "https://creativecommons.org/licenses/by/4.0/"
REPOSITORY_URL = "https://github.com/LCZ0824/AtriaCore"


def test_repository_metadata_identifies_confirmed_authors_and_maintainer() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]
    assert project["authors"] == EXPECTED_AUTHORS
    assert project["maintainers"] == [{"name": "Chengze Lin"}]
    assert project["urls"]["Repository"] == REPOSITORY_URL
    assert "Development Status :: 3 - Alpha" in project["classifiers"]
    assert "Development Status :: 5 - Production/Stable" not in project["classifiers"]

    citation = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    assert citation["repository-code"] == REPOSITORY_URL
    assert citation["authors"] == [
        {
            "family-names": author["name"].split()[-1],
            "given-names": " ".join(author["name"].split()[:-1]),
        }
        for author in EXPECTED_AUTHORS
    ]
    preferred = citation["preferred-citation"]
    assert preferred["title"].startswith("Deep Learning for Automated Biatrial")
    assert preferred["type"] == "unpublished"
    assert "year" not in preferred
    assert "doi" not in preferred
    assert "journal" not in preferred


def test_minimum_torch_version_supports_safe_checkpoint_audit() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]
    assert "torch>=2.6" in project["dependencies"]
    workflow = (ROOT / ".github/workflows/tests.yml").read_text(encoding="utf-8")
    assert "torch==2.6.0" in workflow


def test_ci_rejects_regenerated_release_metadata_drift() -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/tests.yml").read_text(encoding="utf-8")
    )
    steps = workflow["jobs"]["test"]["steps"]
    generator_index = next(
        index
        for index, step in enumerate(steps)
        if step.get("run") == "python scripts/prepare_release_assets.py"
    )

    assert steps[generator_index + 1]["run"].split() == [
        "git",
        "diff",
        "--exit-code",
        "--",
        "annotations/right_atrium/manifest.csv",
        "annotations/right_atrium/dataset_metadata.json",
        "annotations/right_atrium/SHA256SUMS",
        "weights/metadata.json",
        "weights/SHA256SUMS",
    ]


def test_manifest_builder_emits_authorized_annotation_license(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    metadata_path = tmp_path / "dataset_metadata.json"
    monkeypatch.setattr(assets, "MANIFEST", tmp_path / "manifest.csv")
    monkeypatch.setattr(assets, "DATASET_METADATA", metadata_path)
    monkeypatch.setattr(assets, "ANNOTATION_HASHES", tmp_path / "SHA256SUMS")

    assets.build_annotation_manifest()

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["license_status"] == "active"
    assert metadata["annotation_license"] == "CC-BY-4.0"
    assert metadata["annotation_license_url"] == CC_BY_40_URL
    assert metadata["public_redistribution_authorized"] is True
    assert metadata["attribution"].startswith("AtriaCore authors")
    assert "10.6084/m9.figshare.4214532.v5" in metadata["attribution"]


def test_annotation_license_is_active_and_scoped() -> None:
    metadata = json.loads(
        (ROOT / "annotations/right_atrium/dataset_metadata.json").read_text(
            encoding="utf-8"
        )
    )
    assert metadata["license_status"] == "active"
    assert metadata["annotation_license"] == "CC-BY-4.0"
    assert metadata["annotation_license_url"] == CC_BY_40_URL
    assert metadata["public_redistribution_authorized"] is True
    assert "proposed_license" not in metadata

    license_text = (ROOT / "annotations/right_atrium/LICENSE").read_text(
        encoding="utf-8"
    )
    assert "CC BY 4.0" in license_text
    assert CC_BY_40_URL in license_text
    assert "AtriaCore authors" in license_text
    assert "39" in license_text

    data_card = " ".join(
        (ROOT / "docs/DATA_CARD.md").read_text(encoding="utf-8").split()
    )
    assert "annotation package is released under CC BY 4.0" in data_card
    assert "source dataset license does not by itself authorize" in data_card
    assert "AtriaCore manuscript" in data_card


def test_weight_license_is_active_and_scoped_to_release_asset() -> None:
    metadata = json.loads((ROOT / "weights/metadata.json").read_text(encoding="utf-8"))
    manifest = json.loads(
        (ROOT / "src/atriacore/resources/model_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    for payload in (metadata, manifest):
        assert payload["license_status"] == "active"
        assert payload["license"] == "CC-BY-4.0"
        assert payload["license_url"] == CC_BY_40_URL
        assert payload["attribution"].startswith("AtriaCore authors")
    assert manifest["asset_url"] == (
        f"{REPOSITORY_URL}/releases/download/v0.1.0/"
        "atriacore-fold4-inference-v0.1.0.pth"
    )
    assert manifest["sha256"] == (
        "b8fdd5fbbcaf1d5e567a6b0fd15d7d362bbeb5c7be1d118d5d85ad4420201edf"
    )

    license_text = (ROOT / "weights/LICENSE").read_text(encoding="utf-8")
    assert "atriacore-fold4-inference-v0.1.0.pth" in license_text
    assert "CC BY 4.0" in license_text
    assert CC_BY_40_URL in license_text


def test_weight_asset_name_is_consistent_across_release_assets() -> None:
    asset_name = "atriacore-fold4-inference-v0.1.0.pth"
    expected_path = ROOT / "weights/artifacts" / asset_name
    metadata = json.loads((ROOT / "weights/metadata.json").read_text(encoding="utf-8"))
    manifest = json.loads(
        (ROOT / "src/atriacore/resources/model_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    checksum_lines = (
        (ROOT / "weights/SHA256SUMS").read_text(encoding="utf-8").splitlines()
    )
    checksum_paths = [line.split(maxsplit=1)[1] for line in checksum_lines]

    assert assets.INFERENCE_CHECKPOINT == expected_path
    assert metadata["asset_name"] == asset_name
    assert manifest["asset_name"] == asset_name
    assert f"artifacts/{asset_name}" in checksum_paths
    for relative in ("README.md", "LICENSE"):
        assert asset_name in (ROOT / "weights" / relative).read_text(encoding="utf-8")


def test_public_release_files_contain_no_pending_authorization_markers() -> None:
    release_files = [
        "README.md",
        "NOTICE",
        "THIRD_PARTY_LICENSES.md",
        "docs/DATA_CARD.md",
        "docs/MODEL_CARD.md",
        "annotations/right_atrium/LICENSE",
        "annotations/right_atrium/README.md",
        "annotations/right_atrium/dataset_metadata.json",
        "weights/LICENSE",
        "weights/README.md",
        "weights/metadata.json",
        "src/atriacore/resources/model_manifest.json",
    ]
    forbidden = (
        "pending_authorization",
        "proposed_license",
        "authorization pending",
        "do not publish",
        "do not upload",
    )
    combined = "\n".join(
        (ROOT / relative).read_text(encoding="utf-8").lower()
        for relative in release_files
    )
    assert not [marker for marker in forbidden if marker in combined]


def test_training_instructions_do_not_imply_training_data_are_included() -> None:
    readme = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())

    assert "does not include the Dataset003_All training images" in readme
    assert "complete biatrial training labels" in readme
    assert "external RA masks are evaluation references, not training labels" in readme


def test_readme_uses_the_thin_paper_model_cli() -> None:
    readme = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())

    assert "atriacore_predict -i INPUT -o OUTPUT" in readme
    assert "nnunetv2==2.6.2" in readme
    assert "--weights" in readme
    assert "b8fdd5fbbcaf1d5e567a6b0fd15d7d362bbeb5c7be1d118d5d85ad4420201edf" in readme
    assert "nnUNetv2_predict" not in readme
    assert "nnUNetv2_train" not in readme
    assert "nnunetv2/atriacore" not in readme


def test_apache_license_scope_excludes_only_ra_masks_and_weight_asset() -> None:
    readme = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    notice = " ".join((ROOT / "NOTICE").read_text(encoding="utf-8").split())
    third_party = " ".join(
        (ROOT / "THIRD_PARTY_LICENSES.md").read_text(encoding="utf-8").split()
    )
    annotation_license = " ".join(
        (ROOT / "annotations/right_atrium/LICENSE").read_text(encoding="utf-8").split()
    )

    for text in (readme, notice, third_party):
        assert "Apache License 2.0" in text
        assert "39 RA mask files" in text
        assert "inference-only model asset" in text
        assert "repository-authored documentation and metadata" in text
        assert "CC BY 4.0" in text
    assert "root Apache License 2.0 does not apply to these 39 mask files" in (
        annotation_license
    )
