"""AtriaCore 对 nnU-Net v2.6.2 正式推理流程的薄适配。"""

from __future__ import annotations

import os
from pathlib import Path

import torch
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

from atriacore.checkpoint import build_network, load_checkpoint
from atriacore.download import resolve_weights_path


FILE_ENDING = ".nii.gz"
NNUNET_METADATA_FILENAMES = (
    "predict_from_raw_data_args.json",
    "dataset.json",
    "plans.json",
)


class InferenceError(RuntimeError):
    """表示推理参数、输入或输出合同不成立。"""


def _mps_is_available() -> bool:
    backend = getattr(torch.backends, "mps", None)
    if backend is None or not backend.is_available():
        return False
    is_built = getattr(backend, "is_built", None)
    return True if is_built is None else bool(is_built())


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    """将公开设备选项解析成上游要求的 `torch.device`。"""

    requested_text = str(device)
    if requested_text == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if _mps_is_available():
            return torch.device("mps")
        return torch.device("cpu")

    try:
        requested = torch.device(device)
    except (RuntimeError, TypeError, ValueError) as error:
        raise InferenceError(f"不支持的 device：{requested_text}") from error

    if requested.type == "cuda":
        if not torch.cuda.is_available():
            raise InferenceError("请求了 CUDA，但当前环境没有可用 CUDA 设备")
        if requested.index is not None and requested.index >= torch.cuda.device_count():
            raise InferenceError(f"CUDA 设备索引超出可用范围：{requested.index}")
        return requested
    if requested.type == "mps":
        if not _mps_is_available():
            raise InferenceError("请求了 MPS，但当前环境没有可用 MPS 设备")
        return requested
    if requested.type == "cpu":
        return requested
    raise InferenceError(f"不支持的 device：{requested_text}")


def create_predictor(
    *,
    weights_path: str | Path | None = None,
    cache_dir: str | Path | None = None,
    device: str | torch.device = "auto",
    use_mirroring: bool = True,
    tile_step_size: float = 0.5,
    verbose: bool = False,
) -> nnUNetPredictor:
    """安全加载单个 fold-4 权重并手工初始化上游 predictor。"""

    compile_value = os.environ.get("nnUNet_compile")
    if compile_value is not None and compile_value.lower() in {"true", "1", "t"}:
        raise InferenceError(
            "正式 AtriaCore 推理不允许 nnUNet_compile 改变冻结执行路径"
        )
    if not 0 < tile_step_size <= 1:
        raise InferenceError("tile step size 必须位于 (0, 1] 区间")
    resolved_device = resolve_device(device)
    resolved_weights = resolve_weights_path(
        weights_path=weights_path,
        cache_dir=cache_dir,
    )
    checkpoint = load_checkpoint(resolved_weights)
    network = build_network(checkpoint)
    init_args = checkpoint["init_args"]
    plans_manager = PlansManager(init_args["plans"])
    configuration_manager = plans_manager.get_configuration(init_args["configuration"])
    predictor = nnUNetPredictor(
        tile_step_size=tile_step_size,
        use_gaussian=True,
        use_mirroring=use_mirroring,
        perform_everything_on_device=resolved_device.type == "cuda",
        device=resolved_device,
        verbose=verbose,
        verbose_preprocessing=verbose,
        allow_tqdm=True,
    )
    predictor.manual_initialization(
        network=network,
        plans_manager=plans_manager,
        configuration_manager=configuration_manager,
        parameters=[checkpoint["network_weights"]],
        dataset_json=init_args["dataset_json"],
        trainer_name=checkpoint["trainer_name"],
        inference_allowed_mirroring_axes=tuple(
            checkpoint["inference_allowed_mirroring_axes"]
        ),
    )
    return predictor


def _case_id_from_file(path: Path) -> str:
    if not path.name.endswith(FILE_ENDING):
        raise InferenceError(f"输入文件必须以 {FILE_ENDING} 结尾：{path}")
    case_id = path.name[: -len(FILE_ENDING)]
    if case_id.endswith("_0000"):
        case_id = case_id[:-5]
    if not case_id:
        raise InferenceError(f"无法从输入文件解析病例名：{path}")
    return case_id


def _discover_inputs(input_path: Path) -> tuple[list[Path], list[str]]:
    if not input_path.exists():
        raise InferenceError(f"输入路径不存在：{input_path}")
    if input_path.is_file():
        return [input_path], [_case_id_from_file(input_path)]
    if not input_path.is_dir():
        raise InferenceError(f"输入路径既不是文件也不是目录：{input_path}")

    nifti_files = sorted(
        path
        for path in input_path.iterdir()
        if path.is_file()
        and (
            path.name.lower().endswith(".nii")
            or path.name.lower().endswith(FILE_ENDING)
        )
    )
    invalid_nifti = [
        path for path in nifti_files if not path.name.endswith(f"_0000{FILE_ENDING}")
    ]
    if invalid_nifti:
        raise InferenceError(
            "AtriaCore 是单通道模型，输入目录中的 NIfTI 必须严格命名为 "
            f"*_0000{FILE_ENDING}：{invalid_nifti[0]}"
        )
    channel_zero = nifti_files
    if not channel_zero:
        raise InferenceError(
            f"输入目录没有符合 nnU-Net 约定的 *_0000{FILE_ENDING} 文件"
        )
    return channel_zero, [_case_id_from_file(path) for path in channel_zero]


def _paths_refer_to_same_file(first: Path, second: Path) -> bool:
    try:
        if first.resolve(strict=False) == second.resolve(strict=False):
            return True
    except (OSError, RuntimeError):
        pass
    try:
        return first.samefile(second)
    except OSError:
        return False


def _truncated_output(path: Path) -> str:
    return str(path)[: -len(FILE_ENDING)]


def _prepare_outputs(
    output_dir: Path,
    input_files: list[Path],
    case_ids: list[str],
    *,
    overwrite: bool,
    save_probabilities: bool,
) -> list[Path]:
    if output_dir.exists() and not output_dir.is_dir():
        raise InferenceError(f"输出路径必须是目录：{output_dir}")
    outputs = [output_dir / f"{case_id}{FILE_ENDING}" for case_id in case_ids]
    for input_file in input_files:
        for output in outputs:
            if _paths_refer_to_same_file(input_file, output):
                raise InferenceError(
                    f"输入 MRI 与计划输出 segmentation 指向同一文件：{input_file}"
                )

    if not overwrite:
        protected_paths = list(outputs)
        if save_probabilities:
            for output in outputs:
                truncated = _truncated_output(output)
                protected_paths.extend(
                    (Path(f"{truncated}.npz"), Path(f"{truncated}.pkl"))
                )
        protected_paths.extend(output_dir / name for name in NNUNET_METADATA_FILENAMES)
        conflicts = [path for path in protected_paths if path.exists()]
        if conflicts:
            raise InferenceError(
                f"输出已存在：{conflicts[0]}；如需覆盖请使用 --overwrite"
            )
    output_dir.mkdir(parents=True, exist_ok=True)
    return outputs


def predict(
    input_path: str | Path,
    output_path: str | Path,
    *,
    weights_path: str | Path | None = None,
    cache_dir: str | Path | None = None,
    device: str | torch.device = "auto",
    use_mirroring: bool = True,
    tile_step_size: float = 0.5,
    overwrite: bool = False,
    save_probabilities: bool = False,
    num_processes_preprocessing: int = 3,
    num_processes_export: int = 3,
    verbose: bool = False,
) -> list[Path]:
    """对单个 NIfTI 或 nnU-Net channel-named 目录执行正式推理。"""

    if num_processes_preprocessing < 1 or num_processes_export < 1:
        raise InferenceError("预处理与导出进程数必须为正整数")
    input_path = Path(input_path)
    output_dir = Path(output_path)
    input_files, case_ids = _discover_inputs(input_path)
    outputs = _prepare_outputs(
        output_dir,
        input_files,
        case_ids,
        overwrite=overwrite,
        save_probabilities=save_probabilities,
    )
    predictor = create_predictor(
        weights_path=weights_path,
        cache_dir=cache_dir,
        device=device,
        use_mirroring=use_mirroring,
        tile_step_size=tile_step_size,
        verbose=verbose,
    )
    common_options = {
        "save_probabilities": save_probabilities,
        "overwrite": overwrite,
        "num_processes_preprocessing": num_processes_preprocessing,
        "num_processes_segmentation_export": num_processes_export,
        "folder_with_segs_from_prev_stage": None,
        "num_parts": 1,
        "part_id": 0,
    }
    predictor.predict_from_files(
        [[str(path)] for path in input_files],
        [_truncated_output(path.resolve()) for path in outputs],
        **common_options,
    )
    return outputs


__all__ = [
    "InferenceError",
    "create_predictor",
    "predict",
    "resolve_device",
]
