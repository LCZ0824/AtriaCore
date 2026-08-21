"""安全加载并构建 AtriaCore inference-only checkpoint。"""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
from importlib import resources
from pathlib import Path
from typing import Any

import torch
from nnunetv2.utilities.label_handling.label_handling import (
    determine_num_input_channels,
)
from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

from atriacore.architecture import AHSRBCCPlainConvUNet


class CheckpointError(ValueError):
    """表示 checkpoint 不满足公开模型合同。"""


ALLOWED_CHECKPOINT_FIELDS = frozenset(
    {
        "network_weights",
        "init_args",
        "trainer_name",
        "inference_allowed_mirroring_axes",
    }
)
NETWORK_CLASS_NAME = "atriacore.architecture.AHSRBCCPlainConvUNet"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest() -> dict[str, Any]:
    text = (resources.files("atriacore.resources") / "model_manifest.json").read_text(
        encoding="utf-8"
    )
    return json.loads(text)


def _contract_value(manifest: Mapping[str, Any], key: str) -> Any:
    try:
        return manifest[key]
    except KeyError as error:
        raise CheckpointError(f"发布 manifest 缺少字段：{key}") from error


def validate_checkpoint_schema(
    checkpoint: Mapping[str, Any], manifest: Mapping[str, Any] | None = None
) -> None:
    """验证推理 checkpoint 的字段、网络身份和张量规模。"""

    manifest = load_manifest() if manifest is None else manifest
    if not isinstance(checkpoint, Mapping):
        raise CheckpointError("checkpoint 顶层对象必须是 mapping")
    if set(checkpoint) != ALLOWED_CHECKPOINT_FIELDS:
        raise CheckpointError("checkpoint 顶层字段不符合公开合同")

    init_args = checkpoint["init_args"]
    network_weights = checkpoint["network_weights"]
    if not isinstance(init_args, Mapping) or not isinstance(network_weights, Mapping):
        raise CheckpointError("checkpoint 的 init_args 或 network_weights 类型错误")
    required_init_args = {"configuration", "fold", "plans", "dataset_json"}
    missing_init_args = required_init_args - set(init_args)
    if missing_init_args:
        raise CheckpointError(
            f"checkpoint init_args 缺少字段：{sorted(missing_init_args)}"
        )
    if not isinstance(init_args["plans"], Mapping) or not isinstance(
        init_args["dataset_json"], Mapping
    ):
        raise CheckpointError("checkpoint plans 或 dataset_json 类型错误")

    expected_trainer = _contract_value(manifest, "trainer_name")
    if checkpoint["trainer_name"] != expected_trainer:
        raise CheckpointError("checkpoint trainer 与 manifest 不一致")
    expected_configuration = _contract_value(manifest, "configuration")
    if init_args.get("configuration") != expected_configuration:
        raise CheckpointError("checkpoint configuration 与 manifest 不一致")
    expected_fold = int(_contract_value(manifest, "fold"))
    if init_args.get("fold") != expected_fold:
        raise CheckpointError("checkpoint fold 与 manifest 不一致")

    try:
        actual_axes = tuple(checkpoint["inference_allowed_mirroring_axes"])
    except TypeError as error:
        raise CheckpointError("checkpoint mirroring 类型错误") from error
    expected_axes = tuple(_contract_value(manifest, "mirroring_axes"))
    if actual_axes != expected_axes:
        raise CheckpointError("checkpoint mirroring 与 manifest 不一致")

    expected_key_count = int(_contract_value(manifest, "network_key_count"))
    if len(network_weights) != expected_key_count:
        raise CheckpointError("checkpoint state-dict 键数与 manifest 不一致")
    if any(not isinstance(key, str) for key in network_weights):
        raise CheckpointError("checkpoint state-dict 含非字符串 key")
    if any(not isinstance(value, torch.Tensor) for value in network_weights.values()):
        raise CheckpointError("checkpoint state-dict 含非 tensor 值")


def _validate_network_parameter_count(
    network: torch.nn.Module, manifest: Mapping[str, Any]
) -> None:
    expected = int(_contract_value(manifest, "parameter_count"))
    actual = sum(parameter.numel() for parameter in network.parameters())
    if actual != expected:
        raise CheckpointError(
            f"network 参数量与 manifest 不一致：expected={expected}, actual={actual}"
        )


def _reject_unsafe_globals(path: str | Path) -> None:
    unsafe_globals = torch.serialization.get_unsafe_globals_in_checkpoint(path)
    if unsafe_globals:
        raise CheckpointError(f"checkpoint 含不安全全局对象：{unsafe_globals}")


def load_checkpoint(
    path: str | Path,
    *,
    expected_sha256: str | None = None,
    manifest: Mapping[str, Any] | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """校验并安全读取 inference-only checkpoint。"""

    path = Path(path)
    if not path.is_file():
        raise CheckpointError(f"checkpoint 不存在：{path}")
    manifest = load_manifest() if manifest is None else manifest
    expected_sha256 = (
        _contract_value(manifest, "sha256")
        if expected_sha256 is None
        else expected_sha256
    )
    actual_sha256 = sha256_file(path)
    if actual_sha256 != expected_sha256:
        raise CheckpointError(
            f"checkpoint SHA-256 不匹配：expected={expected_sha256}, actual={actual_sha256}"
        )
    _reject_unsafe_globals(path)
    checkpoint = torch.load(path, map_location=map_location, weights_only=True)
    validate_checkpoint_schema(checkpoint, manifest=manifest)
    return checkpoint


def build_network(
    checkpoint: Mapping[str, Any],
    *,
    manifest: Mapping[str, Any] | None = None,
    device: str | torch.device | None = None,
) -> torch.nn.Module:
    """按 checkpoint 自带 plans 构建 AtriaCore 并 strict-load 参数。"""

    manifest = load_manifest() if manifest is None else manifest
    validate_checkpoint_schema(checkpoint, manifest=manifest)
    init_args = checkpoint["init_args"]
    plans_manager = PlansManager(init_args["plans"])
    configuration = plans_manager.get_configuration(init_args["configuration"])
    dataset_json = init_args["dataset_json"]
    num_input_channels = determine_num_input_channels(
        plans_manager, configuration, dataset_json
    )
    network = get_network_from_plans(
        NETWORK_CLASS_NAME,
        configuration.network_arch_init_kwargs,
        configuration.network_arch_init_kwargs_req_import,
        num_input_channels,
        plans_manager.get_label_manager(dataset_json).num_segmentation_heads,
        allow_init=True,
        deep_supervision=False,
    )
    if not isinstance(network, AHSRBCCPlainConvUNet):
        raise CheckpointError("构建出的网络不是 AHSRBCCPlainConvUNet")
    network.load_state_dict(checkpoint["network_weights"], strict=True)
    _validate_network_parameter_count(network, manifest)
    if device is not None:
        network = network.to(device)
    return network.eval()


__all__ = [
    "ALLOWED_CHECKPOINT_FIELDS",
    "CheckpointError",
    "build_network",
    "load_checkpoint",
    "load_manifest",
    "sha256_file",
    "validate_checkpoint_schema",
]
