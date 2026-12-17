# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import json

import numpy as np
import pytest

from vllm_ascend.distributed.eplb.cross_layer import build_cross_layer_snapshot
from vllm_ascend.distributed.eplb.placement import validate_placement_snapshot, write_placement_snapshot


def test_hot_layer_gets_the_shared_budget(tmp_path):
    bins = np.tile([[18, 9, 1, 1], [1, 1, 1, 1]], (4, 1, 1))
    snapshot = build_cross_layer_snapshot(bins, 2)
    path = tmp_path / "calibration.json"
    write_placement_snapshot(path, snapshot, cross_layer=True)
    assert json.loads(path.read_text()) == snapshot
    table = np.array(snapshot["target"]["physical_to_logical_map"]).reshape(2, 2, -1)
    assert (table[0] >= 0).sum() == 6
    assert (table[1] >= 0).sum() == 4
    assert np.all((table >= 0).sum(axis=(0, 2)) == 5)
    assert snapshot == build_cross_layer_snapshot(bins.copy(), 2)


def test_primary_reordering_can_win_without_replicas():
    bins = np.tile([[8, 8, 2, 2]], (4, 1, 1))
    snapshot = build_cross_layer_snapshot(bins, 2)
    validate_placement_snapshot(snapshot, cross_layer=True)
    target = snapshot["target"]
    assert target["num_redundant_experts"] == 0
    ids = np.array(target["physical_to_logical_map"]).reshape(2, 2)
    assert np.all(bins[0, 0, ids].sum(axis=1) == 10)


def test_uniform_load_keeps_checkpoint_order():
    snapshot = build_cross_layer_snapshot(np.ones((8, 2, 8)), 4)
    assert snapshot["target"]["physical_to_logical_map"] == [list(range(8))] * 2


@pytest.mark.parametrize(
    "invalid",
    [np.ones((2, 1, 4)), np.ones((3, 1, 3)), np.zeros((4, 1, 4)), np.full((3, 1, 4), np.nan), -np.ones((3, 1, 4))],
)
def test_reject_unusable_calibration(invalid):
    with pytest.raises(ValueError):
        build_cross_layer_snapshot(invalid, 2)


def test_unknown_snapshot_fields_are_rejected():
    snapshot = build_cross_layer_snapshot(np.ones((3, 2, 8)), 4)
    with pytest.raises(ValueError, match="version"):
        validate_placement_snapshot(snapshot)
    with pytest.raises(ValueError, match="must contain"):
        validate_placement_snapshot({**snapshot, "budget": 10}, cross_layer=True)
    snapshot["target"]["budget"] = 10
    with pytest.raises(ValueError, match="must contain exactly"):
        validate_placement_snapshot(snapshot, cross_layer=True)
