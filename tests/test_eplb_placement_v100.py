# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
import operator
import random
import sys
import unittest
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from hcu_sglang.eplb import minimax_m31

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


PLACEMENT = Path(__file__).resolve().parents[1] / "hcu_sglang/eplb/placement.py"
REPLICAS = [
    [[5, -1, 4, 0], [3, -1, 2, -1], [7, 1, -1, -1], [-1, 6, -1, -1]],
    [[7, 6, -1, -1], [-1, 3, -1, -1], [4, 0, 5, 1], [-1, 2, -1, -1]],
]


class CpuTensor:
    device = "cpu"

    def __init__(self, data, dtype):
        self.data = data
        self.dtype = dtype

    @property
    def shape(self):
        return len(self.data), len(self.data[0]), len(self.data[0][0])

    def cpu(self):
        return self

    def to(self, device):
        if device != self.device:
            raise ValueError(device)
        return self

    def tolist(self):
        return self.data

    def __getitem__(self, key):
        data = self.data
        for index in key:
            data = data[index]
        return CpuTensor(data, self.dtype)

    def __ne__(self, other):
        return (x != other for rank in self.data for layer in rank for x in layer)


def nearest(
    candidate_physical_expert_ids,
    num_local_gpu_physical_experts,
    moe_ep_rank,
    num_gpus_per_node,
    num_local_node_physical_experts,
):
    ids = candidate_physical_expert_ids
    if len(ids) == 1:
        return ids[0]
    for expert in ids:
        if expert // num_local_gpu_physical_experts == moe_ep_rank:
            return expert
    node = moe_ep_rank // num_gpus_per_node
    local = [x for x in ids if x // num_local_node_physical_experts == node]
    return local[0] if 0 < len(local) < len(ids) else -1


def fair_choices(arr, k, r):
    rounds, extra = divmod(k, len(arr))
    choices = arr * rounds + r.sample(arr, extra)
    r.shuffle(choices)
    return choices


class PlacementTests(unittest.TestCase):
    def test_expert_location_contract(self):
        tree = ast.parse(PLACEMENT.read_text())
        refs = {
            node.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "N"
        }
        available = {
            "get_exec",
            "get_parallel",
            "_prefer_same_node_experts",
            "_compute_gpu_id_of_physical_expert",
            "_compute_node_id_of_physical_expert",
            "_find_nearest_expert",
            "_fair_choices",
            "_pad_nested_array",
        }
        self.assertEqual(refs - available, set())
        signatures = {
            node.name: ast.unparse(node.args)
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
        }
        self.assertEqual(
            signatures["_compute_logical_to_all_physical_map"],
            "physical_to_logical_map: torch.Tensor, num_logical_experts: int, "
            "ep_size: int, moe_ep_rank: int",
        )
        self.assertEqual(
            signatures["compute_logical_to_rank_dispatch_physical_map"],
            "logical_to_all_physical_map: torch.Tensor, ep_size: int, "
            "num_physical_experts: int, ep_rank: int, seed: int=42",
        )

    def check_dispatch(self, policy, expected):
        api = torch or SimpleNamespace(tensor=CpuTensor, int32="int32", all=all)
        upstream = SimpleNamespace(
            get_exec=lambda: SimpleNamespace(moe=SimpleNamespace()),
            get_parallel=lambda: SimpleNamespace(ep_size=4, nnodes=2),
            _prefer_same_node_experts=lambda: True,
            _find_nearest_expert=nearest,
            _fair_choices=fair_choices,
            _compute_gpu_id_of_physical_expert=operator.floordiv,
            _compute_node_id_of_physical_expert=operator.floordiv,
        )
        tree = ast.parse(PLACEMENT.read_text())
        tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
        namespace = dict(
            N=upstream, torch=api, random=random, ep_static_dispatch_policy=lambda: policy
        )
        exec(compile(tree, str(PLACEMENT), "exec"), namespace)
        dispatch = namespace["compute_logical_to_rank_dispatch_physical_map"]
        replicas = api.tensor(REPLICAS, dtype=api.int32)
        for rank, rows in enumerate(expected):
            with self.subTest(rank=rank):
                actual = dispatch(
                    logical_to_all_physical_map=replicas,
                    ep_size=4,
                    num_physical_experts=8,
                    ep_rank=rank,
                )
                self.assertEqual(actual.tolist(), rows)
                self.assertEqual(actual.dtype, replicas.dtype)
                self.assertEqual(actual.device, replicas.device)

    def test_nearest(self):
        self.check_dispatch(
            "nearest",
            [
                [[0, 3, 1, 6], [6, 3, 0, 2]],
                [[0, 3, 1, 6], [7, 3, 0, 2]],
                [[5, 2, 7, 6], [7, 3, 4, 2]],
                [[5, 3, 7, 6], [7, 3, 4, 2]],
            ],
        )

    def test_locality_fair(self):
        self.check_dispatch(
            "locality_fair",
            [
                [[0, 2, 1, 6], [7, 3, 1, 2]],
                [[0, 3, 1, 6], [6, 3, 0, 2]],
                [[4, 3, 7, 6], [6, 3, 5, 2]],
                [[5, 2, 7, 6], [7, 3, 4, 2]],
            ],
        )

    def test_prefill_modes(self):
        for names in ("EXTEND DECODE", "EXTEND DECODE SPLIT_PREFILL"):
            modes = Enum("Mode", names)
            modules = {
                "sglang.srt.eplb.expert_distribution": SimpleNamespace(
                    _is_model_capture_mode=lambda: False
                ),
                "sglang.srt.model_executor.forward_batch_info": SimpleNamespace(
                    ForwardMode=modes
                ),
            }
            with patch.dict(sys.modules, modules):
                for mode in modes:
                    batch = SimpleNamespace(forward_mode=mode, extend_num_tokens=1)
                    self.assertEqual(
                        minimax_m31._record_prefill(None, batch), mode != modes.DECODE
                    )
