import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock


BACKEND = (
    Path(__file__).resolve().parents[2]
    / "hcu_sglang/models/deepseek/current_v4/hcu_backend/backend.py"
)


def load_graph_init():
    tree = ast.parse(BACKEND.read_text(encoding="utf-8"))
    cls = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "DeepseekV4AttnBackend"
    )
    method = next(
        node for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "init_cuda_graph_state"
    )
    namespace = {
        "_GraphBucket": ("decode", "verify"),
        "SWA_WINDOW": 128,
        "PAGE_INDEX_ALIGNED_SIZE": 64,
        "ceil_align": lambda value, alignment: (value + alignment - 1) // alignment * alignment,
        "maybe_create_verify_mask": Mock(),
        "torch": SimpleNamespace(zeros=Mock(), int32="int32"),
    }
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(BACKEND), "exec"), namespace)
    return namespace


class GraphInitTests(unittest.TestCase):
    def test_hisparse_and_workspace_gates_remain_independent(self):
        for hisparse in (None, False, True):
            for bf16 in (False, True):
                for fp8_gather in (False, True):
                    with self.subTest(hisparse=hisparse, bf16=bf16, fp8_gather=fp8_gather):
                        namespace = load_graph_init()
                        events = []
                        coordinator = None if hisparse is None else SimpleNamespace(
                            is_dsv41=hisparse,
                            init_cuda_graph_state=Mock(side_effect=lambda _: events.append("hisparse")),
                        )
                        allocate = Mock(side_effect=lambda *args: events.append("workspace"))
                        backend = SimpleNamespace(
                            hisparse_coordinator=coordinator,
                            _dsv4_bf16_flashmla_decode=bf16,
                            _dsv41_fp8_decode_gather=fp8_gather,
                            _allocate_dsv4_bf16_flashmla_workspace=allocate,
                            c4_topk=512, max_context_len=131072,
                            is_draft_runner=False, speculative_num_draft_tokens=5,
                            device="cpu",
                        )
                        namespace["init_cuda_graph_state"](backend, 8, 40)
                        if hisparse:
                            coordinator.init_cuda_graph_state.assert_called_once_with(8)
                            self.assertEqual(events[0], "hisparse")
                        elif coordinator is not None:
                            coordinator.init_cuda_graph_state.assert_not_called()
                        self.assertEqual(allocate.call_count, 3 if bf16 and not fp8_gather else 0)
                        self.assertEqual(backend.draft_extend_num_tokens_per_req, 5)
                        self.assertEqual(backend.cuda_graph_metadata_of_bucket_and_bs, {"decode": {}, "verify": {}})
                        namespace["maybe_create_verify_mask"].assert_called_once_with(
                            is_draft_runner=False, skip_prefill=False, max_bs=8,
                            max_context_len=131072, num_draft_tokens=5,
                            device="cpu", is_read=False,
                        )


if __name__ == "__main__":
    unittest.main()
