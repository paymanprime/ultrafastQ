# SPDX-License-Identifier: MIT
"""Hybrid-state backends beyond the dense reference: the Schmidt-truncated (low-rank) backend for many-channel matter."""

from .lowrank import LowRankHybridState, propagate_lowrank, rank_convergence

__all__ = ["LowRankHybridState", "propagate_lowrank", "rank_convergence"]
