from __future__ import annotations

import torch

from atriacore.architecture import BottleneckChamberCoherence
from atriacore.modules import AHSRDynamicMSGDC


def test_bcc_zero_alpha_is_identity() -> None:
    module = BottleneckChamberCoherence()
    tensor = torch.randn(2, 4, 3, 5, 7)
    torch.testing.assert_close(module(tensor), tensor)


def test_zero_initialized_gate_matches_equal_branch_sum() -> None:
    module = AHSRDynamicMSGDC(4).eval()
    tensor = torch.randn(1, 4, 5, 7, 9)
    with torch.no_grad():
        actual = module(tensor)
        expected = module.reference_hce_sum(tensor)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
