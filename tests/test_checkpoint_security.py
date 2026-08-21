from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
import torch

from atriacore import checkpoint as checkpoint_module
from atriacore.architecture import AHSRBCCPlainConvUNet


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "weights/artifacts/atriacore-fold4-inference-v0.1.0.pth"


@pytest.fixture()
def valid_small_checkpoint() -> tuple[dict, dict]:
    checkpoint = {
        "network_weights": {"weight": torch.ones(2)},
        "init_args": {
            "configuration": "test",
            "fold": 0,
            "plans": {},
            "dataset_json": {},
        },
        "trainer_name": "TestTrainer",
        "inference_allowed_mirroring_axes": (0, 1, 2),
    }
    manifest = {
        "trainer_name": "TestTrainer",
        "configuration": "test",
        "fold": 0,
        "mirroring_axes": [0, 1, 2],
        "network_key_count": 1,
        "parameter_count": 2,
    }
    return checkpoint, manifest


def test_hash_mismatch_is_rejected_before_torch_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "checkpoint.pth"
    path.write_bytes(b"not a checkpoint")

    def fail_if_called(*args, **kwargs):
        raise AssertionError("torch.load must not run after a hash mismatch")

    monkeypatch.setattr(checkpoint_module.torch, "load", fail_if_called)
    with pytest.raises(checkpoint_module.CheckpointError, match="SHA-256"):
        checkpoint_module.load_checkpoint(path, expected_sha256="0" * 64)


def test_loader_requests_weights_only_and_validates_schema(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    valid_small_checkpoint: tuple[dict, dict],
) -> None:
    checkpoint, manifest = valid_small_checkpoint
    path = tmp_path / "checkpoint.pth"
    path.write_bytes(b"checkpoint bytes")
    observed: dict = {}

    def observe_load(*args, **kwargs):
        observed.update(kwargs)
        return checkpoint

    monkeypatch.setattr(checkpoint_module, "sha256_file", lambda _: "a" * 64)
    monkeypatch.setattr(
        checkpoint_module.torch.serialization,
        "get_unsafe_globals_in_checkpoint",
        lambda _: [],
    )
    monkeypatch.setattr(checkpoint_module.torch, "load", observe_load)

    actual = checkpoint_module.load_checkpoint(
        path,
        expected_sha256="a" * 64,
        manifest=manifest,
    )

    assert actual is checkpoint
    assert observed["weights_only"] is True


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda value: value.update(extra=True), "顶层字段"),
        (lambda value: value.update(trainer_name="Other"), "trainer"),
        (lambda value: value["init_args"].update(fold=1), "fold"),
        (
            lambda value: value["init_args"].update(configuration="other"),
            "configuration",
        ),
        (
            lambda value: value.update(inference_allowed_mirroring_axes=(0, 1)),
            "mirroring",
        ),
        (
            lambda value: value["network_weights"].update(extra=torch.ones(1)),
            "state-dict",
        ),
    ],
)
def test_schema_rejects_contract_mutations(
    valid_small_checkpoint: tuple[dict, dict], mutation, message: str
) -> None:
    checkpoint, manifest = valid_small_checkpoint
    mutated = deepcopy(checkpoint)
    mutation(mutated)

    with pytest.raises(checkpoint_module.CheckpointError, match=message):
        checkpoint_module.validate_checkpoint_schema(mutated, manifest=manifest)


def test_unsafe_globals_are_rejected(
    valid_small_checkpoint: tuple[dict, dict], monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint, manifest = valid_small_checkpoint
    monkeypatch.setattr(
        checkpoint_module.torch.serialization,
        "get_unsafe_globals_in_checkpoint",
        lambda _: ["evil.Global"],
    )
    with pytest.raises(checkpoint_module.CheckpointError, match="不安全"):
        checkpoint_module._reject_unsafe_globals(Path("checkpoint.pth"))


def test_network_parameter_count_is_checked() -> None:
    network = torch.nn.Linear(2, 1)
    with pytest.raises(checkpoint_module.CheckpointError, match="参数量"):
        checkpoint_module._validate_network_parameter_count(
            network, {"parameter_count": 4}
        )


@pytest.mark.skipif(not CHECKPOINT.is_file(), reason="release asset is not in Git")
def test_real_release_checkpoint_builds_and_strict_loads() -> None:
    checkpoint = checkpoint_module.load_checkpoint(CHECKPOINT)
    network = checkpoint_module.build_network(checkpoint)
    assert isinstance(network, AHSRBCCPlainConvUNet)
    assert len(checkpoint["network_weights"]) == 567
    assert sum(parameter.numel() for parameter in network.parameters()) == 105_546_632
