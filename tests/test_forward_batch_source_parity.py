# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""The ForwardBatch method copies must be the host's methods plus the HCU lines, nothing else.

hcu_sglang.forward_batch.py copies methods of the host's ForwardBatch and register_hooks() installs them on the
HCU subclass that replaces the class, so every request runs through them. The copies were cut from SGLang v0.5.22;
on a v1.0.0 host they rejected the scheduler's calls (init_new did not take input_ids_from_graph) and kept the
old token-count, iteration-plan and late-row code behind the host's new one. They are now rebuilt on the host's
text, so this test pins what each copy may add (HCU_LINES) and what it may leave out (HOST_LINES_DROPPED); a copy
that drifts from its host by any other line turns this red, as does a host parameter or a forward field the copy
no longer knows.
"""

import ast
import collections
import importlib
import inspect
import re
import textwrap
import unittest
from pathlib import Path

HCU_LINES = {
    "init_mlp_sync_metadata": [
        ')',
        'dtype=torch.int64,',
        'else:',
        'from sglang.srt.layers.cp.utils import cp_v2_dp_token_counts_for_strategy',
        # #312 reads the count through getattr: a host whose ScheduleBatch has none passes None
        'getattr(batch, "global_cp_num_tokens", None)',
        'global_num_tokens,',
        'if materialize_device_tensors:',
        'materialize_device_tensors: bool = True,',
        'pin_memory=_pin_host_metadata(device),',
        'pin_memory=_pin_host_metadata(device),',
        'self.global_cp_num_tokens_cpu = cp_v2_dp_token_counts_for_strategy(',
        'self.global_num_tokens_for_logprob_gpu = None',
        'self.global_num_tokens_gpu = None',
    ],
    "init_new": [
        ')',
        ')',
        ')',
        '),',
        '):',
        '):',
        'and extend_input_logprob_token_ids.device.type == "cpu"',
        'and get_parallel().attn_cp_size > 1',
        'and not extend_input_logprob_token_ids.is_pinned()',
        'batch,',
        'cache_consensus=_is_hcu,',
        'defer_device_metadata: bool = False,',
        'device,',
        'device, non_blocking=True',
        'dp_pure_prefill=getattr(batch, "dp_pure_prefill", False),',
        'else None',
        'extend_input_logprob_token_ids = (',
        'extend_input_logprob_token_ids = batch.extend_input_logprob_token_ids',
        'extend_input_logprob_token_ids.pin_memory()',
        'get_parallel().attn_cp_group.cpu_group,',
        'get_parallel().attn_cp_size,',
        'getattr(batch, "orig_seq_lens_cpu", None)',
        'if (',
        'if (',
        'if batch.forward_mode.is_extend_without_speculative()',
        'if defer_device_metadata:',
        'if pd_hidden_capture_layer_ids:',
        'is_draft_worker=model_runner.is_draft_worker,',
        'materialize_device_tensors=not defer_device_metadata,',
        'model_runner,',
        'model_runner.server_args.disaggregation_mode == "prefill"',
        'orig_seq_lens_cpu=(',
        'pd_hidden_capture_layer_ids = agree_pd_hidden_capture_layers(',
        'pd_hidden_capture_layer_ids = get_pd_hidden_capture_layer_ids(batch.reqs)',
        'pd_hidden_capture_layer_ids,',
        'pd_hidden_capture_layer_ids=pd_hidden_capture_layer_ids,',
        'pin_host_metadata',
        'pin_host_metadata = _pin_host_metadata(device)',
        'request_capture_hidden_mode = max(',
        'request_capture_hidden_mode, CaptureHiddenMode.FULL',
        'ret.extend_input_logprob_token_ids_gpu = extend_input_logprob_token_ids.to(',
        'ret.global_num_token_non_padded = None',
        'torch,',
    ],
    "moe_num_token_non_padded": [
        '(), local, dtype=torch.int32, device=self.input_ids.device',
        '(total + parallel.attn_cp_size - 1 - parallel.attn_cp_rank)',
        ')',
        ')',
        ')',
        '// parallel.attn_cp_size,',
        '0,',
        'dsa_use_prefill_cp,',
        'elif _is_hcu:',
        'from sglang.srt.layers.attention.dsa.utils import (',
        'from sglang.srt.layers.cp.utils import enable_cp_v2',
        'if dsa_use_prefill_cp(self) and is_dsa_prefill_cp_round_robin_split():',
        'if enable_cp_v2():',
        'if metadata.moe_local_token_count is None:',
        'if total is None:',
        'is_dsa_prefill_cp_round_robin_split,',
        'local = max(',
        'metadata = self.attn_cp_metadata',
        'metadata.moe_local_token_count = torch.full(',
        'parallel = get_parallel()',
        'return metadata.moe_local_token_count',
        'total = self.global_num_token_non_padded_cpu',
        'total = sum(self.extend_seq_lens_cpu)',
    ],
    "post_forward_mlp_sync_batch": [
        ')',
        ':num_tokens',
        ']',
        'if getattr(logits_output, "draft_top1_token_ids", None) is not None:',
        'logits_output.draft_top1_probs = logits_output.draft_top1_probs[',
        'logits_output.draft_top1_token_ids = (',
        'logits_output.draft_top1_token_ids[:num_tokens]',
    ],
    "prepare_attn_tp_scatter_input": [
        'if input_scattered:',
        'if model_sp and not self.forward_mode.is_extend():',
        'if not input_scattered and not model_sp:',
        'model_sp = get_parallel().minimax_opt or get_parallel().hy3_sp',
        'return',
    ],
    "prepare_mlp_sync_batch": [
        'and not self.qwen4_compact_prefill',
        'compact = compact_layout(self, model_runner, global_num_tokens)',
        'cp_align_size = get_cp_padding_align_size()',
        'dp_padding_mode = DpPaddingMode.SUM_LEN',
        'for i in range(sync_group_size):',
        'from hcu_sglang.models.qwen.qwen4_exp import compact_layout',
        'from sglang.srt.layers.cp.padding import get_cp_padding_align_size',
        'from sglang.srt.layers.cp.utils import enable_cp_v2',
        'global_num_tokens = compact',
        'global_num_tokens[i] = ceil_align(global_num_tokens[i], cp_align_size)',
        'if compact is not None:',
        'if not enable_cp_v2():',
        'self.is_extend_in_batch and (dp_padding_mode.is_max_len() or self.qwen4_compact_prefill)',
        'self.orig_seq_lens_cpu = None',
    ],
    "set_local_num_token_non_padded": [
        'if len(self.global_num_tokens_cpu) > 1:',
    ],
}
HOST_LINES_DROPPED = {
    "init_mlp_sync_metadata": [
        'global_num_tokens, dtype=torch.int64, pin_memory=pin_memory',
        'pin_memory = is_pin_memory_available(device)',
        'pin_memory=pin_memory,',
    ],
    "init_new": [
        'batch, device, is_draft_worker=model_runner.is_draft_worker',
        'batch.extend_input_logprob_token_ids.to(device, non_blocking=True)',
        'ret.extend_input_logprob_token_ids_gpu = (',
    ],
    "prepare_attn_tp_scatter_input": [
        'if not input_scattered:',
    ],
    "prepare_mlp_sync_batch": [
        'self.is_extend_in_batch and dp_padding_mode.is_max_len()',
    ],
    "set_local_num_token_non_padded": [
        'from sglang.srt.layers.dp_attention import require_mlp_tp_gather',
        'if require_mlp_tp_gather():',
    ],
}
# written by HCU alone; the host has no counterpart to compare against
HCU_ONLY = {"materialize_deferred_device_metadata"}
# HCU's property went upstream unchanged: the host's is used, the copy installs none
NOT_INSTALLED = {"logical_forward_mode"}
# host modules the plugin fills with names of its own before forward_batch.register_hooks() runs
# (hcu_sglang/__init__.py): a copy may import such a name from the host module
INJECTED = {
    "sglang.srt.layers.cp.utils": ("hcu_sglang.cp_runtime",),
    "sglang.srt.layers.attention.dsa.utils": ("hcu_sglang.dsa_utils",),
}
ALIAS = re.compile(r"(?<![A-Za-z0-9_.])N\.")


def registered_names(module):
    """Names a plugin module's register_hooks() installs into its host module, and that it defines itself."""
    tree = ast.parse(inspect.getsource(module))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "register_hooks")
    listed = {c.value for c in ast.walk(fn) if isinstance(c, ast.Constant) and isinstance(c.value, str)}
    return {name for name in listed if hasattr(module, name)}


def lines_of(text):
    """Non-blank, non-comment lines of a method, without the alias the copy reads the host module through."""
    return collections.Counter(
        s
        for s in (ALIAS.sub("", line).strip() for line in text.splitlines())
        if s and not s.startswith("#")
    )


def methods_of(path, class_name):
    """Dedented source of the methods a class declares in a file (inherited ones do not count)."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    out = {}
    for node in cls.body:
        if isinstance(node, ast.FunctionDef):
            start = min([d.lineno for d in node.decorator_list] + [node.lineno])
            out[node.name] = textwrap.dedent("\n".join(lines[start - 1 : node.end_lineno]))
    return out


def parameters_of(source):
    args = ast.parse(source).body[0].args
    names = {a.arg for a in args.posonlyargs + args.args + args.kwonlyargs}
    names.update(a.arg for a in (args.vararg, args.kwarg) if a)
    return names


def annotated_names(tree):
    """Names that appear in an annotation of the method."""
    nodes = [a.annotation for a in ast.walk(tree) if isinstance(a, ast.arg) and a.annotation]
    nodes += [n.annotation for n in ast.walk(tree) if isinstance(n, ast.AnnAssign)]
    nodes += [n.returns for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.returns]
    return {x.id for node in nodes for x in ast.walk(node) if isinstance(x, ast.Name)}


class ForwardBatchCopyParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from hcu_sglang import forward_batch
        except ImportError as exc:  # the host sglang or another dependency is not installed here
            raise unittest.SkipTest("hcu_sglang.forward_batch cannot be imported: %s" % exc)
        from sglang.srt.model_executor import forward_batch_info

        cls.module = forward_batch
        cls.copy_file = Path(forward_batch.__file__)
        cls.copy = methods_of(cls.copy_file, "ForwardBatchMethods")
        # read from the host's file: hooks already applied in this process would hand back the copy itself
        cls.host_methods = methods_of(forward_batch_info.__file__, "ForwardBatch")

    def installed(self):
        """The method names register_hooks() installs."""
        tree = ast.parse(self.copy_file.read_text(encoding="utf-8"))
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "register_hooks")
        for node in ast.walk(fn):
            if isinstance(node, ast.For) and isinstance(node.iter, (ast.Tuple, ast.List)):
                return {e.value for e in node.iter.elts}
        self.fail("register_hooks() no longer iterates a tuple of names")

    def test_the_copy_declares_the_methods_with_an_hcu_line_and_nothing_else(self):
        self.assertEqual(set(self.copy), set(HCU_LINES) | HCU_ONLY)

    def test_register_hooks_installs_exactly_what_the_copy_declares(self):
        self.assertEqual(self.installed(), set(self.copy))

    def test_the_property_the_host_carries_is_not_installed(self):
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch

        self.assertTrue(NOT_INSTALLED.isdisjoint(self.installed()))
        self.assertTrue(NOT_INSTALLED.isdisjoint(self.copy))
        for name in NOT_INSTALLED:
            self.assertIn("_original_forward_mode", inspect.getsource(getattr(ForwardBatch, name).fget))

    def test_every_copy_is_the_host_method_plus_its_hcu_lines(self):
        for name, hcu_lines in HCU_LINES.items():
            with self.subTest(method=name):
                copy, host = lines_of(self.copy[name]), lines_of(self.host_methods[name])
                self.assertEqual(copy - host, collections.Counter(hcu_lines))
                self.assertEqual(host - copy, collections.Counter(HOST_LINES_DROPPED.get(name, [])))

    def test_every_host_parameter_is_still_accepted(self):
        for name in HCU_LINES:
            with self.subTest(method=name):
                self.assertLessEqual(parameters_of(self.host_methods[name]), parameters_of(self.copy[name]))

    def test_every_keyword_init_new_passes_is_a_field_of_the_installed_class(self):
        import dataclasses

        from hcu_sglang.models.deepseek.current_v4.hcu_backend.forward_batch import ForwardBatch

        fields = {f.name for f in dataclasses.fields(ForwardBatch)}
        for node in ast.walk(ast.parse(self.copy["init_new"])):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "cls":
                passed = {kw.arg for kw in node.keywords}
        self.assertLessEqual(passed, fields)
        self.assertTrue({"pd_hidden_capture_layer_ids", "dp_pure_prefill"} <= passed)

    def test_every_name_the_copy_reads_through_the_alias_is_bound_by_the_host_module(self):
        from sglang.srt.model_executor import forward_batch_info

        names = set(re.findall(r"(?<![A-Za-z0-9_.])N\.([A-Za-z_][A-Za-z0-9_]*)", self.copy_file.read_text(encoding="utf-8")))
        self.assertTrue(names)
        self.assertEqual(sorted(n for n in names if not hasattr(forward_batch_info, n)), [])

    def test_every_bare_name_the_copies_read_resolves(self):
        """A name read without the alias must be bound by the copy itself, built in, or global in the plugin module.
        Annotations are not evaluated (`from __future__ import annotations`) and do not count."""
        import builtins

        for name, source in self.copy.items():
            tree = ast.parse(source)
            bound = parameters_of(source) | annotated_names(tree)
            for node in ast.walk(tree):
                if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                    bound.add(node.id)
                elif isinstance(node, ast.ImportFrom):
                    bound |= {a.asname or a.name for a in node.names}
                elif isinstance(node, ast.Import):
                    bound |= {(a.asname or a.name).split(".")[0] for a in node.names}
                elif isinstance(node, ast.ExceptHandler) and node.name:
                    bound.add(node.name)
                elif isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node is not tree.body[0]:
                    bound.add(node.name)
            loads = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
            unresolved = loads - bound - set(dir(builtins)) - set(dir(self.module))
            self.assertEqual(sorted(unresolved), [], name)

    def test_every_import_inside_the_copies_resolves_in_the_host(self):
        """A name the host module lacks must be one the plugin's own registration puts there first."""
        for name, source in self.copy.items():
            for node in ast.walk(ast.parse(source)):
                if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("sglang"):
                    with self.subTest(method=name, module=node.module):
                        module = importlib.import_module(node.module)
                        missing = {alias.name for alias in node.names if not hasattr(module, alias.name)}
                        injected = set()
                        for provider in INJECTED.get(node.module, ()):
                            injected |= registered_names(importlib.import_module(provider))
                        self.assertEqual(sorted(missing - injected), [])


if __name__ == "__main__":
    unittest.main()
