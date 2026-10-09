import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class NativeTests(unittest.TestCase):
    def test_standalone_sanitized_core_and_wide_arithmetic(self):
        sources = [str(path) for path in sorted((ROOT / "csrc").glob("*.c"))
                   if path.name != "python_module.c"]
        rng = random.Random(416)
        widths = (0, 1, 31, 32, 63, 64, 65, 127, 128, 129, 191, 256, 383, 384, 385, 415, 416)
        inputs, expected = [], []
        for a_bits in widths:
            for b_bits in widths:
                for a, b in ((rng.getrandbits(a_bits), rng.getrandbits(b_bits)),
                             ((1 << a_bits) - 1, (1 << b_bits) - 1)):
                    for op, result in (("+", a + b), ("-", a - b), ("*", a * b)):
                        inputs.append(f"{op} {a:x} {b:x}")
                        expected.append(f"{result:0104x}" if 0 <= result < 1 << 416 else "overflow")
        with tempfile.TemporaryDirectory() as directory:
            program = str(Path(directory) / "check_core")
            command = [
                "cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-g",
                "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                "-I", str(ROOT / "csrc"), *sources,
                str(ROOT / "tests/native/check_core.c"), "-o", program,
            ]
            compiled = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(compiled.returncode, 0, compiled.stderr)
            env = dict(os.environ)
            env["ASAN_OPTIONS"] = "halt_on_error=1:detect_leaks=" + ("0" if sys.platform == "darwin" else "1")
            result = subprocess.run(
                [program], input="\n".join(inputs) + "\n", text=True,
                capture_output=True, env=env,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.splitlines(), expected)
            self.assertEqual(result.stderr, "")


if __name__ == "__main__":
    unittest.main()
