# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Select a single per-rank replica budget for all MoE layers during calibration."""

from collections.abc import Iterator
from typing import Any

import numpy as np

from vllm_ascend.distributed.eplb.placement import CROSS_LAYER_SNAPSHOT_VERSION


def _replica_budgets(load: np.ndarray, ep_size: int) -> Iterator[tuple[int, np.ndarray]]:
    """Sweep geometrically up to the cost of one replica per layer on each rank."""
    energy = np.square(load).mean(axis=0)
    layers, _ = energy.shape
    extras = np.zeros_like(energy, dtype=np.int64)
    yield 0, extras.copy()

    # With c copies sharing work w, squared work sums to w²/c. Give the
    # next slot to the largest marginal reduction over the whole model.
    gain = energy / 2
    for step in range(1, layers * ep_size + 1):
        idx = np.unravel_index(gain.argmax(), gain.shape)
        if gain[idx] <= 0:
            break
        extras[idx] += 1
        copies = extras[idx] + 1
        gain[idx] = energy[idx] / (copies * (copies + 1)) if copies < ep_size else 0
        budget, remainder = divmod(step, ep_size)
        if not remainder and (budget == layers or budget.bit_count() == 1):
            yield budget, extras.copy()


def _place(load: np.ndarray, ep_size: int, extras: np.ndarray) -> np.ndarray | None:
    """Pack copies first, then balance primaries without colocating replicas."""
    samples, layers, logical = load.shape
    base = logical // ep_size
    added = extras.sum(axis=1)
    width = base + (int(added.max()) + ep_size - 1) // ep_size
    table = np.full((layers, ep_size, width), -1, dtype=np.int64)
    blocked = np.zeros((layers, logical, ep_size), dtype=bool)
    work = (load / (1 + extras)).transpose(1, 2, 0)
    rank_load = np.zeros((layers, ep_size, samples))

    # A round of EP slots can span several layers. Consecutive copies of
    # one expert visit distinct ranks, and every rank gets the same total.
    offset = 0
    for layer, count in enumerate(added):
        experts: np.ndarray = np.repeat(np.arange(logical), extras[layer])
        positions = np.arange(count)
        ranks: np.ndarray = (positions + offset) % ep_size
        table[layer, ranks, base + positions // ep_size] = experts
        blocked[layer, experts, ranks] = True
        np.add.at(rank_load[layer], ranks, work[layer, experts])
        offset += count

    # Most constrained experts first, breaking ties by worst observed load.
    order = np.lexsort((-work.max(axis=-1), -extras), axis=1)
    filled = np.zeros((layers, ep_size), dtype=np.int64)
    rows = np.arange(layers)
    for experts in order.T:
        item = work[rows, experts]
        risk = (rank_load + item[:, None, :]).max(axis=-1)
        risk[(filled >= base) | blocked[rows, experts]] = np.inf
        ranks = risk.argmin(axis=1)
        if not np.isfinite(risk[rows, ranks]).all():
            return None
        table[rows, ranks, filled[rows, ranks]] = experts
        filled[rows, ranks] += 1
        rank_load[rows, ranks] += item
    return table


def _score(table: np.ndarray, load: np.ndarray) -> np.ndarray:
    """Estimate mean and worst layer peak-to-mean ratios for each sample."""
    rows = np.arange(table.shape[0])[:, None, None]
    # NumPy maps the -1 padding ID to a dedicated trailing zero-work column.
    counts = np.zeros((table.shape[0], load.shape[-1] + 1), dtype=np.int64)
    np.add.at(counts, (rows, table), 1)
    shares = np.pad(load / counts[None, :, :-1], ((0, 0), (0, 0), (0, 1)))
    peaks = shares[:, rows, table].sum(axis=-1).max(axis=-1)
    return np.stack((peaks.mean(axis=-1), peaks.max(axis=-1)), axis=-1)


def build_cross_layer_snapshot(load_bins: np.ndarray, ep_size: int) -> dict[str, Any]:
    """Choose a compact static layout from chronological logical expert counts."""
    bins = np.asarray(load_bins, dtype=np.float64)
    if bins.ndim != 3 or len(bins) < 3 or not np.isfinite(bins).all() or np.any(bins < 0):
        raise ValueError("Expected at least three finite non-negative [layers, experts] load samples")
    _, layers, logical = bins.shape
    if not layers or not logical or ep_size < 2 or logical % ep_size:
        raise ValueError("Cross-layer EPLB requires one equal primary partition per EP rank")

    # Bound the number of leave-one-out fits even for a long load window.
    windows = np.stack([chunk.sum(axis=0) for chunk in np.array_split(bins, min(len(bins), 4))])
    totals = windows.sum(axis=-1, keepdims=True)
    if np.any(totals <= 0):
        raise ValueError("Every calibration window needs nonzero traffic for each layer")
    load = windows / totals * ep_size
    initial = np.broadcast_to(np.arange(logical).reshape(ep_size, -1), (layers, ep_size, logical // ep_size))
    control = _score(initial, load)
    plans = {}
    scores: dict[int, list[np.ndarray]] = {}
    for holdout in range(-1, len(load)):
        train = load if holdout < 0 else np.delete(load, holdout, axis=0)
        test = load if holdout < 0 else load[holdout : holdout + 1]
        for budget, extras in _replica_budgets(train, ep_size):
            table = _place(train, ep_size, extras)
            if table is not None:
                if holdout < 0:
                    plans[budget] = table
                scores.setdefault(budget, []).append(_score(table, test))

    # Zero replicas still permits moving primaries. Fall back to that plan
    # only if it also dominates the original partition on held-out samples.
    valid = {k: np.concatenate(folds) for k, folds in scores.items() if len(folds) == len(load) + 1}
    baseline = np.tile(control, (2, 1))

    def improves(ratios: np.ndarray) -> bool:
        return bool(np.all(ratios <= baseline) and np.any(ratios < baseline))

    selected = plans[0] if improves(valid[0]) else initial
    best = np.minimum.reduce(list(valid.values()))
    for budget, ratios in valid.items():
        # Prefer the smallest footprint within 1% of both optima on every
        # window. Do not admit extra copies if a layer still exceeds 1.10.
        if improves(ratios) and np.all(ratios <= 1.01 * best) and ratios[:, 1].max() <= 1.10:
            selected = plans[budget]
            break

    mapping = selected.reshape(layers, -1)
    return {
        "version": CROSS_LAYER_SNAPSHOT_VERSION,
        "ep_size": ep_size,
        "target": {
            "num_logical_experts": logical,
            "num_redundant_experts": mapping.shape[1] - logical,
            "physical_to_logical_map": mapping.tolist(),
        },
    }
