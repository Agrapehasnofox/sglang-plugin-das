import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


LAUNCH = Path(__file__).resolve().parents[1] / "examples/qwen38-w4a8/launch.sh"


class Qwen38LaunchTest(unittest.TestCase):
    def launch(self, mode, cards, nodes=""):
        with tempfile.TemporaryDirectory() as tmp:
            wrapper = Path(tmp) / "python"
            wrapper.write_text(
                '#!/bin/sh\nif [ "$1" = -S ]; then exec "$TEST_PYTHON" "$@"; fi\n'
                'printf "%s\\n" "$@"\n'
            )
            wrapper.chmod(0o755)
            smi = Path(tmp) / "hy-smi"
            topology = {
                f"card{i}": {"(Topology) Numa Node": n}
                for i, n in enumerate([3, 1, 1, 0, -1])
            }
            smi.write_text(f"#!/bin/sh\necho '{json.dumps(topology)}'\n")
            smi.chmod(0o755)
            return subprocess.run(
                ["bash", str(LAUNCH), mode],
                env={
                    "PATH": tmp + os.pathsep + os.environ["PATH"],
                    "PYTHON_BIN": str(wrapper),
                    "TEST_PYTHON": sys.executable,
                    "HIP_VISIBLE_DEVICES": cards,
                    "MODEL_PATH": tmp,
                    "NUMA_NODES": nodes,
                },
                text=True,
                capture_output=True,
            )

    def test_dpep_offload_and_card_order(self):
        for mode, cards, override, expected in [
            ("prefill", "3,2", "", ["0", "1"]),
            ("decode", "0,1,2,3", "", ["3", "1", "1", "0"]),
            ("prefill", "3,2", "2 4", ["2", "4"]),
        ]:
            with self.subTest(mode=mode, cards=cards, override=override):
                result = self.launch(mode, cards, override)
                self.assertEqual(result.returncode, 0, result.stderr)
                args = result.stdout.splitlines()
                self.assertIn("--ple-offload-embedding", args)
                for key in ("--tp-size", "--attn-dp-size", "--ep-size"):
                    self.assertEqual(args[args.index(key) + 1], str(len(expected)))
                start = args.index("--numa-node") + 1
                self.assertEqual(args[start : start + len(expected)], expected)

    def test_bad_topology_stops_before_launch(self):
        for cards, override in [("0,4", ""), ("0,5", ""), ("0,0", ""), ("0,1", "1")]:
            with self.subTest(cards=cards, override=override):
                result = self.launch("prefill", cards, override)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Cannot resolve NUMA", result.stderr)
                self.assertEqual(result.stdout, "")
