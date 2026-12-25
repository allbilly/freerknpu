import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import ci_quality as quality


class Quality(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cpu, self.npu = Path(tmp.name, "cpu"), Path(tmp.name, "npu")

    def test_perplexity(self):
        line = "12.30.840.057 I Final estimate: PPL = {} +/- 0.34990\n"
        self.cpu.write_text(line.format(10))
        for value in ("9.9", "10.1", "9.8999", "10.1001"):
            self.npu.write_text(line.format(value))
            self.assertEqual(quality.perplexity("rocket", 100, self.cpu, self.npu),
                             value in ("9.9", "10.1"))
        for bad in ("", line.format(1) * 2, line.format("NaN"), line.format("inf"),
                    line.format(0), line.format("1.2.3"), line.format(1).replace("0.34990", "NaN")):
            self.npu.write_text(bad)
            with self.assertRaises(ValueError):
                quality.estimate(self.npu)

    def test_tokens(self):
        self.cpu.write_text("15\n" * 16)
        self.assertTrue(quality.parity(self.cpu, self.cpu))
        self.npu.write_text("15\n" * 15 + "16\n")
        self.assertFalse(quality.parity(self.cpu, self.npu))
        self.npu.write_text("15\n" * 15)
        with self.assertRaises(ValueError):
            quality.parity(self.cpu, self.npu)

    def test_rounds(self):
        self.cpu.write_text("100 10 2 3 4\n120 60 3 4 5\n110 11 4 5 6\n")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            quality.throughput(self.cpu, 3, "CPU")
        self.assertIn("110.00 (100.00–120.00)", out.getvalue())
        self.assertIn("10.00×", out.getvalue())
        self.assertNotIn("Vulkan", out.getvalue())
        for bad in ("", "1 2 3 4", "1 2 3 4 NaN", "1 2 3 4 0"):
            self.cpu.write_text(bad)
            with self.assertRaises(ValueError):
                quality.throughput(self.cpu, 1, "CPU")

    def test_vulkan_in_paired_table(self):
        self.cpu.write_text("100 10 2 3 4\n120 60 3 4 5\n110 11 4 5 6\n")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            quality.throughput(self.cpu, 3, "NPU", "22", "4")
        table = out.getvalue()
        self.assertEqual(table.count("| Test |"), 1)
        self.assertIn("|  | Vulkan (GPU) | 22.00 | 2.00× |", table)
        self.assertIn("| tg128 | CPU-only (baseline) | 5.00 (4.00–6.00) | 1.00× |", table)
        self.assertIn("|  | Vulkan (GPU) | 4.00 | 0.80× |", table)
        for invalid in ("0", "-1", "NaN", "Infinity"):
            with self.assertRaises(ValueError):
                quality.throughput(self.cpu, 3, "NPU", invalid, "4")

    def test_rocket_table_layout(self):
        self.cpu.write_text("1246.12 85.27 60.93 66.63 60.84\n")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            quality.throughput(self.cpu, 1, "NPU", "22.52", "13.40")
        self.assertEqual(out.getvalue().splitlines()[2:], [
            "| Test | Configuration | Tokens/s | vs. CPU-only |",
            "|:---|:---|---:|---:|",
            "| pp512 | FreeRKNPU (NPU) | 1,246.12 | 14.61× |",
            "|  | CPU-only (baseline) | 85.27 | 1.00× |",
            "|  | Vulkan (GPU) | 22.52 | 0.26× |",
            "| tg128 | FreeRKNPU (NPU) | 66.63 | 1.10× |",
            "|  | FreeRKNPU (CPU) | 60.93 | 1.00× |",
            "|  | CPU-only (baseline) | 60.84 | 1.00× |",
            "|  | Vulkan (GPU) | 13.40 | 0.22× |",
        ])


if __name__ == "__main__":
    unittest.main(buffer=True)
