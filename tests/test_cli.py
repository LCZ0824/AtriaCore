from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest

from atriacore import cli
from atriacore.inference import InferenceError


def test_cli_requires_input_and_output() -> None:
    with pytest.raises(SystemExit) as error:
        cli.main([])

    assert error.value.code == 2


def test_cli_rejects_unknown_device() -> None:
    with pytest.raises(SystemExit) as error:
        cli.main(["-i", "input", "-o", "output", "--device", "tpu"])

    assert error.value.code == 2


def test_help_is_single_paper_model_interface(capsys: pytest.CaptureFixture) -> None:
    with pytest.raises(SystemExit) as error:
        cli.main(["--help"])

    assert error.value.code == 0
    help_text = capsys.readouterr().out
    assert "atriacore_predict" in help_text
    assert "--weights" in help_text
    assert "--overwrite" in help_text
    assert "--trainer" not in help_text
    assert "--fold" not in help_text
    assert "--postprocess" not in help_text


def test_module_help_does_not_emit_nnunet_path_warnings() -> None:
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    completed = subprocess.run(
        [sys.executable, "-m", "atriacore.cli", "--help"],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )

    assert completed.returncode == 0
    assert completed.stderr == ""
    assert "nnUNet_raw is not defined" not in completed.stdout


def test_cli_forwards_inference_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_path = tmp_path / "input.nii.gz"
    output_path = tmp_path / "output"
    weights = tmp_path / "weights.pth"
    observed: dict = {}

    def fake_predict(input_value, output_value, **kwargs):
        observed["input"] = input_value
        observed["output"] = output_value
        observed.update(kwargs)
        return [output_path / "input.nii.gz"]

    monkeypatch.setattr(cli, "_predict", fake_predict)

    exit_code = cli.main(
        [
            "-i",
            str(input_path),
            "-o",
            str(output_path),
            "--weights",
            str(weights),
            "--device",
            "cpu",
            "--disable-tta",
            "--step-size",
            "0.75",
            "--overwrite",
            "--save-probabilities",
            "--num-processes-preprocessing",
            "2",
            "--num-processes-export",
            "4",
            "--verbose",
        ]
    )

    assert exit_code == 0
    assert observed == {
        "input": input_path,
        "output": output_path,
        "weights_path": weights,
        "cache_dir": None,
        "device": "cpu",
        "use_mirroring": False,
        "tile_step_size": 0.75,
        "overwrite": True,
        "save_probabilities": True,
        "num_processes_preprocessing": 2,
        "num_processes_export": 4,
        "verbose": True,
    }


def test_runtime_error_returns_one_and_is_printed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    def fail(*args, **kwargs):
        raise InferenceError("输出已存在；使用 --overwrite 覆盖")

    monkeypatch.setattr(cli, "_predict", fail)

    exit_code = cli.main(
        ["-i", str(tmp_path / "input"), "-o", str(tmp_path / "output")]
    )

    assert exit_code == 1
    assert "--overwrite" in capsys.readouterr().err


def test_numeric_options_must_be_positive() -> None:
    with pytest.raises(SystemExit) as error:
        cli.main(
            [
                "-i",
                "input",
                "-o",
                "output",
                "--num-processes-export",
                "0",
            ]
        )

    assert error.value.code == 2
