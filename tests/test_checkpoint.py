from __future__ import annotations

import json
from pathlib import Path

from batchgenerators.utilities.file_and_folder_operations import load_json
import pytest
import torch

from atriacore.trainer import nnUNetTrainerAHSRSRCBCC
from nnunetv2.utilities.label_handling.label_handling import (
    determine_num_input_channels,
)
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "weights/artifacts/atriacore-fold4-inference-v0.1.0.pth"


@pytest.mark.skipif(not CHECKPOINT.is_file(), reason="release asset is not in Git")
def test_inference_checkpoint_strict_loads() -> None:
    resource_dir = ROOT / "src/atriacore/resources"
    plans = load_json(resource_dir / "plans.json")
    dataset = load_json(resource_dir / "dataset.json")
    plans_manager = PlansManager(plans)
    configuration = plans_manager.get_configuration("3d_fullres")
    network = nnUNetTrainerAHSRSRCBCC.build_network_architecture(
        configuration.network_arch_class_name,
        configuration.network_arch_init_kwargs,
        configuration.network_arch_init_kwargs_req_import,
        determine_num_input_channels(plans_manager, configuration, dataset),
        plans_manager.get_label_manager(dataset).num_segmentation_heads,
        False,
    )
    assert torch.serialization.get_unsafe_globals_in_checkpoint(CHECKPOINT) == []
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    assert set(checkpoint) == {
        "network_weights",
        "init_args",
        "trainer_name",
        "inference_allowed_mirroring_axes",
    }
    assert checkpoint["trainer_name"] == "nnUNetTrainerAHSRSRCBCC"
    assert len(checkpoint["network_weights"]) == 567
    assert checkpoint["init_args"]["fold"] == 4
    assert checkpoint["inference_allowed_mirroring_axes"] == (0, 1, 2)
    network.load_state_dict(checkpoint["network_weights"], strict=True)
    metadata = json.loads(
        (resource_dir / "model_manifest.json").read_text(encoding="utf-8")
    )
    assert metadata["parameter_count"] == 105_546_632
    assert (
        sum(parameter.numel() for parameter in network.parameters())
        == metadata["parameter_count"]
    )
