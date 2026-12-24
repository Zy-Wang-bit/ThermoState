"""
Unified 243-Scaffold 5-Fold Architectural Ablation Suite for ThermoState.

All variants share identical 5-fold scaffold-ID splits (`default_rng(2027)` over 243 wild-type Mega-Scale scaffolds),
site-grouped mini-batches, optimizer schedule, and parameter-free Helmholtz-Hodge conservative
20-state Gibbs potential projection at inference (except non-conservative pairwise controls):
  - `full`: Complete ThermoState (Task-Adapted Hollow MPNN + Multi-Scale Strain + ESFD Gate + Hodge Projection)
  - `no_mpnn_ft`: Freezes ProteinMPNN `decoder_layers[2] + W_out` at pretrained `v_48_020.pt`
  - `no_multiscale`: Removes multi-scale conformational & steric strain branch
  - `no_esfd_gateonly` (`no_esfd`): Fixes ESFD gate `alpha == 1` within identical joint pairwise readout
  - `no_esfd_naive`: Naive bimodal fusion control removing ESFD calibration/gating and summing separate `M_3D + M_evol` pairwise heads
  - `struct_only`: Structure-conditioned branch without ESM-2 evolutionary representations
  - `mpnn_hollow_state`: Single-scale frozen hollow-diagonal ProteinMPNN (`v_48_020`) + Hodge projection
  - `seq_only`: Focal-masked ESM-2 3B sequence branch only (no 3D coordinates) + Hodge projection
  - `pairwise_antisym`: Unprojected 190-edge antisymmetric pairwise head (same weights as `full`, cycle closure violated)
  - `unconstrained_mlp`: Unprojected 380-edge unconstrained pairwise head (cycle closure & antisymmetry violated)
  - `direct_scalar_20`: Matched-width/depth direct 20-state scalar potential head (`G_b - G_a`, 47,985 readout params)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from thermostate_model import ThermoStateNet

ABLATION_VARIANTS = (
    "full",
    "no_mpnn_ft",
    "no_multiscale",
    "no_esfd_gateonly",
    "no_esfd",
    "no_esfd_naive",
    "struct_only",
    "mpnn_hollow_state",
    "seq_only",
    "pairwise_antisym",
    "unconstrained_mlp",
    "direct_scalar_20",
)


class ThermoStateAblation(ThermoStateNet):
    """Protocol-aligned wrapper around `ThermoStateNet(variant=...)`."""

    def __init__(
        self,
        variant: str = "full",
        mpnn_ckpt_path: Optional[Path] = None,
        d_struct_hid: int = 192,
        d_ms_hid: int = 48,
        d_evol_bn: int = 112,
        dropout: float = 0.18,
    ):
        if variant not in ABLATION_VARIANTS:
            raise ValueError(f"Unknown ablation variant '{variant}'. Expected one of {ABLATION_VARIANTS}.")
        super().__init__(
            mpnn_ckpt_path=mpnn_ckpt_path,
            variant=variant,
            d_struct_hid=d_struct_hid,
            d_ms_hid=d_ms_hid,
            d_evol_bn=d_evol_bn,
            dropout=dropout,
        )
