from __future__ import annotations

import torch

from atriacore.trainer import nnUNetTrainerAHSRSRCBCC


def _trainer(epoch: int) -> nnUNetTrainerAHSRSRCBCC:
    trainer = object.__new__(nnUNetTrainerAHSRSRCBCC)
    trainer.current_epoch = epoch
    return trainer


def test_surface_weight_schedule_boundaries() -> None:
    assert _trainer(40)._current_surface_loss_weight() == 0.0
    assert _trainer(60)._current_surface_loss_weight() == 0.015
    assert _trainer(80)._current_surface_loss_weight() == 0.03


def test_surface_loss_handles_empty_chambers() -> None:
    trainer = _trainer(80)
    output = torch.randn(1, 3, 5, 7, 9)
    target = torch.zeros(1, 1, 5, 7, 9, dtype=torch.long)
    assert trainer._surface_role_loss(output, target).item() == 0.0
