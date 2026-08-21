"""Official AtriaCore trainer: AHSR + SRC + BCC."""

from __future__ import annotations

from typing import List, Tuple, Union

import torch
import torch.nn.functional as F
from torch import autocast

from nnunetv2.training.loss.dice import get_tp_fp_fn_tn
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.helpers import dummy_context


class nnUNetTrainerAHSRSRCBCC(nnUNetTrainer):
    """AtriaCore trainer with training-only surface-region cross-entropy."""

    surface_warmup_epochs: int = 40
    surface_ramp_epochs: int = 40
    surface_loss_weight_max: float = 0.03
    surface_band_iterations: int = 2

    @classmethod
    def build_network_architecture(
        cls,
        architecture_class_name: str,
        arch_init_kwargs: dict,
        arch_init_kwargs_req_import: Union[List[str], Tuple[str, ...]],
        num_input_channels: int,
        num_output_channels: int,
        enable_deep_supervision: bool = True,
    ):
        if architecture_class_name.endswith("PlainConvUNet"):
            architecture_class_name = "atriacore.architecture.AHSRBCCPlainConvUNet"
        return nnUNetTrainer.build_network_architecture(
            architecture_class_name,
            arch_init_kwargs,
            arch_init_kwargs_req_import,
            num_input_channels,
            num_output_channels,
            enable_deep_supervision,
        )

    def _current_surface_loss_weight(self) -> float:
        if self.current_epoch <= self.surface_warmup_epochs:
            return 0.0
        ramp_end = self.surface_warmup_epochs + self.surface_ramp_epochs
        if self.current_epoch >= ramp_end:
            return self.surface_loss_weight_max
        progress = (self.current_epoch - self.surface_warmup_epochs) / max(
            1, self.surface_ramp_epochs
        )
        return float(progress * self.surface_loss_weight_max)

    @staticmethod
    def _zero_loss_like(reference: torch.Tensor) -> torch.Tensor:
        return reference.new_tensor(0.0)

    @staticmethod
    def _dilate(mask: torch.Tensor, iterations: int) -> torch.Tensor:
        for _ in range(iterations):
            mask = F.max_pool3d(mask, kernel_size=3, stride=1, padding=1)
        return mask

    @staticmethod
    def _erode(mask: torch.Tensor, iterations: int) -> torch.Tensor:
        for _ in range(iterations):
            mask = -F.max_pool3d(-mask, kernel_size=3, stride=1, padding=1)
        return mask

    def _surface_band(self, target_label: torch.Tensor, class_idx: int) -> torch.Tensor:
        mask = (target_label == class_idx).float()
        dilated = self._dilate(mask, self.surface_band_iterations)
        eroded = self._erode(mask, self.surface_band_iterations)
        return (dilated - eroded).clamp_(0.0, 1.0)

    def _surface_role_loss(
        self, output: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        if isinstance(output, (list, tuple)):
            output = output[0]
        if isinstance(target, (list, tuple)):
            target = target[0]
        target_label = (
            target[:, 0].long()
            if target.ndim == output.ndim and target.shape[1] == 1
            else target.long()
        )
        losses = []
        for class_idx in (1, 2):
            band = self._surface_band(target_label, class_idx)
            if torch.count_nonzero(band) == 0:
                continue
            cross_entropy = F.cross_entropy(
                output.float(), target_label, reduction="none"
            )
            losses.append((cross_entropy * band).sum() / band.sum().clamp_min(1.0))
        return torch.stack(losses).mean() if losses else self._zero_loss_like(output)

    def _compute_total_loss(self, data, target):
        output = self.network(data)
        segmentation_loss = self.loss(output, target)
        surface_weight = self._current_surface_loss_weight()
        if surface_weight > 0:
            surface_loss = self._surface_role_loss(output, target)
            total_loss = segmentation_loss + surface_weight * surface_loss
        else:
            surface_loss = self._zero_loss_like(segmentation_loss)
            total_loss = segmentation_loss
        return output, total_loss, segmentation_loss, surface_loss, surface_weight

    def train_step(self, batch: dict) -> dict:
        data = batch["data"].to(self.device, non_blocking=True)
        target = batch["target"]
        if isinstance(target, list):
            target = [item.to(self.device, non_blocking=True) for item in target]
        else:
            target = target.to(self.device, non_blocking=True)

        self.optimizer.zero_grad(set_to_none=True)
        context = (
            autocast(self.device.type, enabled=True)
            if self.device.type == "cuda"
            else dummy_context()
        )
        with context:
            _, total_loss, segmentation_loss, surface_loss, surface_weight = (
                self._compute_total_loss(data, target)
            )

        if self.grad_scaler is not None:
            self.grad_scaler.scale(total_loss).backward()
            self.grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.optimizer.step()
        return {
            "loss": float(total_loss.detach().cpu().numpy()),
            "seg_loss": float(segmentation_loss.detach().cpu().numpy()),
            "surface_loss": float(surface_loss.detach().cpu().numpy()),
            "surface_weight": float(surface_weight),
        }

    def validation_step(self, batch: dict) -> dict:
        data = batch["data"].to(self.device, non_blocking=True)
        target = batch["target"]
        if isinstance(target, list):
            target = [item.to(self.device, non_blocking=True) for item in target]
        else:
            target = target.to(self.device, non_blocking=True)
        context = (
            autocast(self.device.type, enabled=True)
            if self.device.type == "cuda"
            else dummy_context()
        )
        with context:
            output, total_loss, _, _, _ = self._compute_total_loss(data, target)
            del data
        if self.enable_deep_supervision:
            output, target = output[0], target[0]
        axes = [0] + list(range(2, output.ndim))
        if self.label_manager.has_regions:
            predicted = (torch.sigmoid(output) > 0.5).long()
        else:
            output_segmentation = output.argmax(1)[:, None]
            predicted = torch.zeros_like(output, dtype=torch.float32)
            predicted.scatter_(1, output_segmentation, 1)
        if self.label_manager.has_ignore_label:
            if not self.label_manager.has_regions:
                mask = (target != self.label_manager.ignore_label).float()
                target[target == self.label_manager.ignore_label] = 0
            else:
                mask = (
                    ~target[:, -1:]
                    if target.dtype == torch.bool
                    else 1 - target[:, -1:]
                )
                target = target[:, :-1]
        else:
            mask = None
        tp, fp, fn, _ = get_tp_fp_fn_tn(predicted, target, axes=axes, mask=mask)
        tp_hard = tp.detach().cpu().numpy()
        fp_hard = fp.detach().cpu().numpy()
        fn_hard = fn.detach().cpu().numpy()
        if not self.label_manager.has_regions:
            tp_hard, fp_hard, fn_hard = tp_hard[1:], fp_hard[1:], fn_hard[1:]
        return {
            "loss": total_loss.detach().cpu().numpy(),
            "tp_hard": tp_hard,
            "fp_hard": fp_hard,
            "fn_hard": fn_hard,
        }


__all__ = ["nnUNetTrainerAHSRSRCBCC"]
