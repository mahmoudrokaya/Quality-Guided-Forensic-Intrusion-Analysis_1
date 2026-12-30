"""Selected operations from 06_experiment_02_2_multiview_evidence_v2.py
Copyright (c) 2026 Mahmoud Rokaya. MIT, see LICENSE-archive.txt.
Source script SHA-256 fd92ed561afb18275d3ab03ebbb86a6ad576e729771a6622816bb85654cb90b6
Only the listed routines and constants are used. Top-level file operations omitted.
"""
from __future__ import annotations
import numpy as np


def allocate_rows(
    sizes: list[int],
    target: int,
) -> list[int]:
    total = sum(sizes)

    if target <= 0 or target >= total:
        return sizes.copy()

    exact = [
        target * size / total
        for size in sizes
    ]

    allocation = [
        min(
            size,
            int(np.floor(value)),
        )
        for size, value in zip(
            sizes,
            exact,
        )
    ]

    remainder = target - sum(allocation)

    order = np.argsort(
        [
            value - np.floor(value)
            for value in exact
        ]
    )[::-1]

    for index in order:
        if remainder <= 0:
            break

        if allocation[index] < sizes[index]:
            allocation[index] += 1
            remainder -= 1

    return allocation
