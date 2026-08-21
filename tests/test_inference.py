from __future__ import annotations

import inspect
from importlib.metadata import version
from pathlib import Path
from unittest.mock import ANY

import pytest
import torch

from atriacore import inference


class RecordingPredictor:
    def __init__(self, **kwargs) -> None:
        self.init_kwargs = kwargs
        self.manual_kwargs: dict | None = None
        self.predict_calls: list[tuple[tuple, dict]] = []

    def manual_initialization(self, **kwargs) -> None:
        self.manual_kwargs = kwargs

    def predict_from_files(self, *args, **kwargs) -> None:
        self.predict_calls.append((args, kwargs))


def test_nnunet_262_api_signatures_accept_wrapper_arguments() -> None:
    assert version("nnunetv2") == "2.6.2"

    inspect.signature(inference.nnUNetPredictor).bind(
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=True,
        perform_everything_on_device=False,
        device=torch.device("cpu"),
        verbose=False,
        verbose_preprocessing=False,
        allow_tqdm=True,
    )
    inspect.signature(inference.nnUNetPredictor.manual_initialization).bind(
        object(),
        network=object(),
        plans_manager=object(),
        configuration_manager=object(),
        parameters=[{}],
        dataset_json={},
        trainer_name="nnUNetTrainerAHSRSRCBCC",
        inference_allowed_mirroring_axes=(0, 1, 2),
    )
    inspect.signature(inference.nnUNetPredictor.predict_from_files).bind(
        object(),
        [["scan.nii.gz"]],
        ["output/scan"],
        save_probabilities=False,
        overwrite=False,
        num_processes_preprocessing=3,
        num_processes_segmentation_export=3,
        folder_with_segs_from_prev_stage=None,
        num_parts=1,
        part_id=0,
    )


def test_create_predictor_uses_single_fold_manual_initialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    weights = tmp_path / "weights.pth"
    weights.write_bytes(b"weights")
    state_dict = {"weight": torch.ones(1)}
    checkpoint = {
        "network_weights": state_dict,
        "init_args": {
            "plans": {"plans_name": "nnUNetPlans"},
            "dataset_json": {"file_ending": ".nii.gz"},
            "configuration": "3d_fullres",
        },
        "trainer_name": "nnUNetTrainerAHSRSRCBCC",
        "inference_allowed_mirroring_axes": (0, 1, 2),
    }
    network = object()
    configuration = object()
    observed: dict[str, object] = {}

    class FakePlansManager:
        def __init__(self, plans) -> None:
            observed["plans"] = plans

        def get_configuration(self, name: str):
            observed["configuration_name"] = name
            return configuration

    def fake_predictor(**kwargs):
        predictor = RecordingPredictor(**kwargs)
        observed["predictor"] = predictor
        return predictor

    monkeypatch.setattr(inference, "resolve_weights_path", lambda **_: weights)
    monkeypatch.setattr(inference, "load_checkpoint", lambda _: checkpoint)
    monkeypatch.setattr(inference, "build_network", lambda value: network)
    monkeypatch.setattr(inference, "PlansManager", FakePlansManager)
    monkeypatch.setattr(inference, "nnUNetPredictor", fake_predictor)

    predictor = inference.create_predictor(device="cpu")

    assert predictor is observed["predictor"]
    assert predictor.init_kwargs == {
        "tile_step_size": 0.5,
        "use_gaussian": True,
        "use_mirroring": True,
        "perform_everything_on_device": False,
        "device": torch.device("cpu"),
        "verbose": False,
        "verbose_preprocessing": False,
        "allow_tqdm": True,
    }
    assert observed["configuration_name"] == "3d_fullres"
    assert predictor.manual_kwargs == {
        "network": network,
        "plans_manager": ANY,
        "configuration_manager": configuration,
        "parameters": [state_dict],
        "dataset_json": checkpoint["init_args"]["dataset_json"],
        "trainer_name": "nnUNetTrainerAHSRSRCBCC",
        "inference_allowed_mirroring_axes": (0, 1, 2),
    }


def test_resolve_device_rejects_unavailable_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(inference.torch.cuda, "is_available", lambda: False)

    with pytest.raises(inference.InferenceError, match="CUDA"):
        inference.resolve_device("cuda")


def test_resolve_device_accepts_available_indexed_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(inference.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(inference.torch.cuda, "device_count", lambda: 2)

    assert inference.resolve_device(torch.device("cuda:0")) == torch.device("cuda:0")


def test_resolve_device_rejects_unavailable_indexed_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(inference.torch.cuda, "is_available", lambda: False)

    with pytest.raises(inference.InferenceError, match="CUDA"):
        inference.resolve_device(torch.device("cuda:0"))


def test_resolve_device_rejects_out_of_range_cuda_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(inference.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(inference.torch.cuda, "device_count", lambda: 1)

    with pytest.raises(inference.InferenceError, match="索引"):
        inference.resolve_device(torch.device("cuda:1"))


def test_resolve_device_auto_prefers_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(inference.torch.cuda, "is_available", lambda: True)

    assert inference.resolve_device("auto") == torch.device("cuda")


def test_resolve_device_rejects_unknown_value() -> None:
    with pytest.raises(inference.InferenceError, match="device"):
        inference.resolve_device("tpu")


@pytest.mark.parametrize("value", ["true", "TRUE", "TrUe", "1", "t", "T"])
def test_create_predictor_rejects_nnunet_compile_environment(
    value: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("nnUNet_compile", value)
    monkeypatch.setattr(
        inference,
        "resolve_weights_path",
        lambda **_: (_ for _ in ()).throw(
            AssertionError("compile 检查必须先于权重解析")
        ),
    )

    with pytest.raises(inference.InferenceError, match="nnUNet_compile"):
        inference.create_predictor(device="cpu")


def test_single_file_route_uses_explicit_nested_input_and_truncated_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_file = tmp_path / "scan.nii.gz"
    input_file.write_bytes(b"image")
    output_dir = tmp_path / "output"
    predictor = RecordingPredictor()
    monkeypatch.setattr(inference, "create_predictor", lambda **_: predictor)

    outputs = inference.predict(
        input_file,
        output_dir,
        num_processes_preprocessing=2,
        num_processes_export=4,
    )

    assert outputs == [output_dir / "scan.nii.gz"]
    assert predictor.predict_calls == [
        (
            ([[str(input_file)]], [str(output_dir / "scan")]),
            {
                "save_probabilities": False,
                "overwrite": False,
                "num_processes_preprocessing": 2,
                "num_processes_segmentation_export": 4,
                "folder_with_segs_from_prev_stage": None,
                "num_parts": 1,
                "part_id": 0,
            },
        )
    ]


@pytest.mark.parametrize(
    ("output_dir", "expected_output"),
    [
        (Path("."), Path("scan.nii.gz")),
        (Path("predictions"), Path("predictions/scan.nii.gz")),
    ],
)
def test_relative_output_dirs_use_absolute_paths_for_nnunet(
    output_dir: Path,
    expected_output: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    input_file = input_dir / "scan.nii.gz"
    input_file.write_bytes(b"image")
    predictor = RecordingPredictor()
    monkeypatch.setattr(inference, "create_predictor", lambda **_: predictor)
    monkeypatch.chdir(tmp_path)

    outputs = inference.predict(input_file, output_dir)

    assert outputs == [expected_output]
    upstream_outputs = predictor.predict_calls[0][0][1]
    assert upstream_outputs == [str((tmp_path / expected_output).resolve())[:-7]]
    assert Path(upstream_outputs[0]).is_absolute()
    assert Path(upstream_outputs[0]).parent.is_dir()


def test_directory_route_requires_channel_named_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "case_b_0000.nii.gz").write_bytes(b"image")
    (input_dir / "case_a_0000.nii.gz").write_bytes(b"image")
    output_dir = tmp_path / "output"
    predictor = RecordingPredictor()
    monkeypatch.setattr(inference, "create_predictor", lambda **_: predictor)

    outputs = inference.predict(input_dir, output_dir)

    assert outputs == [
        output_dir / "case_a.nii.gz",
        output_dir / "case_b.nii.gz",
    ]
    assert predictor.predict_calls[0][0] == (
        [
            [str(input_dir / "case_a_0000.nii.gz")],
            [str(input_dir / "case_b_0000.nii.gz")],
        ],
        [str(output_dir / "case_a"), str(output_dir / "case_b")],
    )


@pytest.mark.parametrize(
    "stray_name", ["stray.nii.gz", "stray_0000.nii", "stray.NII.GZ"]
)
def test_directory_with_non_strict_nifti_is_rejected(
    stray_name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "case_0000.nii.gz").write_bytes(b"image")
    (input_dir / stray_name).write_bytes(b"stray image")
    predictor = RecordingPredictor()
    monkeypatch.setattr(inference, "create_predictor", lambda **_: predictor)

    with pytest.raises(inference.InferenceError, match=r"\*_0000\.nii\.gz"):
        inference.predict(input_dir, tmp_path / "output")

    assert predictor.predict_calls == []


def test_directory_without_channel_zero_inputs_is_rejected(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "scan.nii.gz").write_bytes(b"image")

    with pytest.raises(inference.InferenceError, match="_0000"):
        inference.predict(input_dir, tmp_path / "output")


def test_directory_with_extra_channel_is_rejected(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "scan_0000.nii.gz").write_bytes(b"image")
    (input_dir / "scan_0001.nii.gz").write_bytes(b"unexpected channel")

    with pytest.raises(inference.InferenceError, match="单通道"):
        inference.predict(input_dir, tmp_path / "output")


def test_existing_output_requires_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_file = tmp_path / "scan.nii.gz"
    input_file.write_bytes(b"image")
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    existing = output_dir / "scan.nii.gz"
    existing.write_bytes(b"existing")
    predictor = RecordingPredictor()
    monkeypatch.setattr(inference, "create_predictor", lambda **_: predictor)

    with pytest.raises(inference.InferenceError, match="--overwrite"):
        inference.predict(input_file, output_dir)

    inference.predict(input_file, output_dir, overwrite=True)
    assert predictor.predict_calls[0][1]["overwrite"] is True


@pytest.mark.parametrize("suffix", [".nii.gz", ".npz", ".pkl"])
def test_probability_artifacts_require_overwrite(
    suffix: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    input_file = input_dir / "scan.nii.gz"
    input_file.write_bytes(b"image")
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    (output_dir / f"scan{suffix}").write_bytes(b"existing")
    predictor = RecordingPredictor()
    monkeypatch.setattr(inference, "create_predictor", lambda **_: predictor)

    with pytest.raises(inference.InferenceError, match="--overwrite"):
        inference.predict(input_file, output_dir, save_probabilities=True)

    assert predictor.predict_calls == []


@pytest.mark.parametrize(
    "metadata_name",
    ["predict_from_raw_data_args.json", "dataset.json", "plans.json"],
)
def test_existing_nnunet_metadata_requires_overwrite(
    metadata_name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_file = tmp_path / "scan.nii.gz"
    input_file.write_bytes(b"image")
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    (output_dir / metadata_name).write_text("existing")
    predictor = RecordingPredictor()
    monkeypatch.setattr(inference, "create_predictor", lambda **_: predictor)

    with pytest.raises(inference.InferenceError, match="--overwrite"):
        inference.predict(input_file, output_dir)

    assert predictor.predict_calls == []


@pytest.mark.parametrize("path_kind", ["direct", "relative", "symlink"])
def test_input_and_output_must_not_reference_same_file(
    path_kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if path_kind == "direct":
        input_file = tmp_path / "scan.nii.gz"
        output_dir = tmp_path
        input_file.write_bytes(b"image")
    elif path_kind == "relative":
        (tmp_path / "scan.nii.gz").write_bytes(b"image")
        monkeypatch.chdir(tmp_path)
        input_file = Path("scan.nii.gz")
        output_dir = Path(".")
    else:
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        target = output_dir / "scan.nii.gz"
        target.write_bytes(b"image")
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        input_file = input_dir / "scan.nii.gz"
        input_file.symlink_to(target)

    create_calls: list[dict] = []

    def record_create(**kwargs):
        create_calls.append(kwargs)
        return RecordingPredictor()

    monkeypatch.setattr(inference, "create_predictor", record_create)

    with pytest.raises(inference.InferenceError, match="同一文件"):
        inference.predict(input_file, output_dir, overwrite=True)

    assert create_calls == []


def test_any_planned_output_must_not_overwrite_another_case_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "case_0000.nii.gz").write_bytes(b"first image")
    (input_dir / "case_0000_0000.nii.gz").write_bytes(b"second image")
    create_calls: list[dict] = []

    def record_create(**kwargs):
        create_calls.append(kwargs)
        return RecordingPredictor()

    monkeypatch.setattr(inference, "create_predictor", record_create)

    with pytest.raises(inference.InferenceError, match="同一文件"):
        inference.predict(input_dir, input_dir, overwrite=True)

    assert create_calls == []


def test_missing_input_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(inference.InferenceError, match="不存在"):
        inference.predict(tmp_path / "missing.nii.gz", tmp_path / "output")


def test_output_path_cannot_be_a_file(
    tmp_path: Path,
) -> None:
    input_file = tmp_path / "scan.nii.gz"
    input_file.write_bytes(b"image")
    output_file = tmp_path / "output"
    output_file.write_bytes(b"not a directory")

    with pytest.raises(inference.InferenceError, match="输出路径"):
        inference.predict(input_file, output_file)
