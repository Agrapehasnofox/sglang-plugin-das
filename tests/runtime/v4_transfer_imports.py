"""Check that PD uses the plugin-owned V4 transfer implementation."""

import ast
from pathlib import Path
import unittest

from hcu_sglang.mem_cache.cp_cache_layer_split.transfer import configure_v4_transfer


class TestV4TransferImports(unittest.TestCase):
    def test_pd_imports(self):
        root = Path(__file__).resolve().parents[2]
        for role in ("prefill", "decode"):
            with self.subTest(role=role):
                source = (root / "hcu_sglang" / "disagg" / f"{role}.py").read_text()
                imports = [
                    node for node in ast.walk(ast.parse(source))
                    if isinstance(node, ast.ImportFrom)
                    and any(a.name == "configure_v4_transfer" for a in node.names)
                ]
                self.assertTrue(imports)
                for node in imports:
                    self.assertEqual(
                        node.module,
                        "hcu_sglang.mem_cache.cp_cache_layer_split.transfer",
                    )
                    scope = {}
                    code = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
                    exec(compile(code, f"{role}.py", "exec"), scope)
                    self.assertIs(scope["configure_v4_transfer"], configure_v4_transfer)


if __name__ == "__main__":
    unittest.main()
