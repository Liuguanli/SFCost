import contextlib
import hashlib
import io
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import pyarrow.parquet as pq

import demo


class ByteAccountingTests(unittest.TestCase):
    def test_intervals(self):
        self.assertEqual(demo.union_length([]), 0)
        self.assertEqual(demo.union_length([(5, 10), (0, 7), (10, 12), (3, 4)]), 12)
        self.assertEqual(demo.union_length([(1, 3), (8, 10)]), 4)
        with self.assertRaises(ValueError):
            demo.union_length([(2, 1)])

    def test_separate_files_and_repeats(self):
        events = [
            {"file": "a", "offset": 0, "returned": 10},
            {"file": "a", "offset": 5, "returned": 10},
            {"file": "b", "offset": 0, "returned": 10},
        ]
        self.assertEqual(demo.read_summary(events),
                         {"read_calls": 3, "returned_bytes": 30, "unique_bytes": 25})

    def test_range_boundaries_and_unknown_stats(self):
        stat = {"min": 1, "max": 3}
        self.assertFalse(demo.possible(stat, 0, 1))
        self.assertTrue(demo.possible(stat, 3, 4))
        self.assertFalse(demo.possible(stat, 4, 5))
        self.assertFalse(demo.possible(stat, 2, 2))
        self.assertTrue(demo.possible({"min": None, "max": None}, 0, 1))

    def test_traced_file_and_allowlist(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "allowed"
            path.write_bytes(b"abcdef")
            filesystem = demo.TraceFS({"allowed": path})
            with filesystem.open("trace://allowed", "rb") as stream:
                stream.seek(4)
                self.assertEqual(stream.read(10), b"ef")
                self.assertEqual(stream.read(1), b"")
                stream.seek(1)
                buffer = bytearray(3)
                self.assertEqual(stream.readinto(buffer), 3)
                self.assertEqual(buffer, b"bcd")
            self.assertEqual(filesystem.events[0]["requested"], 10)
            self.assertEqual(filesystem.events[0]["returned"], 2)
            self.assertEqual(filesystem.events[1]["returned"], 0)
            with self.assertRaises(FileNotFoundError):
                filesystem.info("trace://../allowed")
            with self.assertRaises(ValueError):
                filesystem._open("allowed", mode="wb")


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="parquet-demo-test-")
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.output = Path(cls.temporary.name)
        with contextlib.redirect_stdout(io.StringIO()):
            cls.report = demo.run(cls.output)
        cls.saved = json.loads((Path(__file__).parent / "evidence/report.json").read_text())

    def test_same_complete_records_in_all_layouts(self):
        for layout in demo.LAYOUTS:
            records = pq.read_table(self.output / "parquet" / (layout + ".parquet")).to_pylist()
            self.assertEqual(sorted(records, key=lambda row: row["id"]), demo.rows())

    def test_real_file_structure(self):
        for name, file in self.report["files"].items():
            content = (self.output / "parquet" / name).read_bytes()
            self.assertEqual(content[:4], b"PAR1")
            self.assertEqual(content[-4:], b"PAR1")
            self.assertEqual(hashlib.sha256(content).hexdigest(), file["sha256"])
            self.assertEqual(file["bytes"] - file["footer_start"], file["footer_with_trailer_bytes"])
            end = 4
            for group in file["row_groups"]:
                self.assertEqual(group["rows"], 8 if name == "x_major_rg8.parquet" else 4)
                for column in group["columns"]:
                    self.assertEqual(column["offset"], end)
                    self.assertEqual(column["end"] - column["offset"], column["bytes"])
                    self.assertEqual(column["compression"], "UNCOMPRESSED")
                    self.assertNotIn("RLE_DICTIONARY", column["encodings"])
                    end = column["end"]
            self.assertEqual(end, file["footer_start"])

    def test_no_false_negative_pruning_and_read_boundaries(self):
        for case in self.report["cases"].values():
            model = case["model"]
            self.assertLessEqual(set(model["matching_groups"]), set(model["candidate_groups"]))
            for phase in ("bind", "import", "first", "repeat"):
                events = case[phase]["events"]
                self.assertEqual(demo.read_summary(events)["returned_bytes"],
                                 case[phase]["returned_bytes"])
                self.assertLessEqual(case[phase]["unique_bytes"], case[phase]["returned_bytes"])
                for event in events:
                    self.assertGreaterEqual(event["offset"], 0)
                    self.assertLessEqual(event["offset"] + event["returned"],
                                         self.report["files"][event["file"]]["bytes"])

    def test_query_results_and_controls(self):
        cases = self.report["cases"]
        for case in cases.values():
            expected = [r["id"] for r in demo.rows() if demo.matches(r, case["bounds"])]
            self.assertEqual([r["id"] for r in case["result"]], expected)
        mixed = cases["mixed.corner.narrow"]["model"]
        self.assertEqual(len(mixed["candidate_groups"]), 3)
        self.assertEqual(len(mixed["matching_groups"]), 1)
        self.assertEqual(len(mixed["false_positive_groups"]), 2)
        self.assertEqual(len(cases["x_major_no_stats.strip.narrow"]["model"]["candidate_groups"]), 4)
        tiny = cases["x_major_tiny.strip.narrow"]["first"]
        self.assertGreater(tiny["returned_bytes"], tiny["unique_bytes"])
        imported = cases["imported.strip.narrow"]
        self.assertGreater(imported["import"]["returned_bytes"], 0)
        self.assertEqual(imported["first"]["returned_bytes"], 0)
        self.assertEqual(imported["repeat"]["returned_bytes"], 0)
        self.assertEqual(len(cases["x_major.outside.narrow"]["result"]), 0)

    def test_pinned_reader_profile_and_projection(self):
        for case in self.report["cases"].values():
            for phase in ("first", "repeat"):
                self.assertEqual(case[phase]["returned_bytes"],
                                 case[phase]["profile"]["total_bytes_read"])
        narrow = self.report["cases"]["x_major.strip.narrow"]["first"]
        wide = self.report["cases"]["x_major.strip.wide"]["first"]
        self.assertEqual(narrow["returned_bytes"], 16756)
        self.assertEqual(wide["returned_bytes"], 33179)
        self.assertEqual(narrow["profile"]["cumulative_rows_scanned"], 16)
        self.assertEqual(narrow["profile"]["rows_returned"], 2)

    def test_saved_evidence_reproduces(self):
        self.assertEqual(self.report["files"], self.saved["files"])
        self.assertEqual(set(self.report["cases"]), set(self.saved["cases"]))
        for name, fresh in self.report["cases"].items():
            saved = self.saved["cases"][name]
            for key in ("model", "model_scope", "result", "sql", "settings"):
                self.assertEqual(fresh[key], saved[key], (name, key))
            for phase in ("bind", "import", "first", "repeat"):
                for key in ("events", "returned_bytes", "unique_bytes", "read_calls"):
                    self.assertEqual(fresh[phase][key], saved[phase][key], (name, phase, key))
        for key in ("source_sha256", "hilbert_source_sha256"):
            self.assertEqual(self.report["provenance"][key], self.saved["provenance"][key])

    def test_document_numerical_table(self):
        document = (demo.ROOT / "docs/parquet-range-layout.md").read_text()
        actual = document.split("<!-- evidence: layout-projection -->")[1].split(
            "<!-- /evidence: layout-projection -->")[0]
        expected = [
            "| 查询 | Layout | min/max 候选组数 | 窄投影读取（B） | 宽投影读取（B） |",
            "|---|---|---:|---:|---:|",
        ]
        for query in ("strip", "tile"):
            for layout in demo.LAYOUTS[:4]:
                narrow = self.report["cases"][f"{layout}.{query}.narrow"]
                wide = self.report["cases"][f"{layout}.{query}.wide"]
                expected.append(
                    f'| Q_{query} | {layout} | {len(narrow["model"]["candidate_groups"])} | '
                    f'{narrow["first"]["returned_bytes"]} | {wide["first"]["returned_bytes"]} |')
        self.assertEqual(actual.strip(), "\n".join(expected))

    def test_generated_figures(self):
        for name in ("layouts.svg", "column-chunks.svg", "read-ranges.svg"):
            root = ET.parse(self.output / name).getroot()
            self.assertEqual(root.tag, "{http://www.w3.org/2000/svg}svg")
            self.assertIsNotNone(root.find("{http://www.w3.org/2000/svg}title"))
            self.assertEqual((self.output / name).read_bytes(),
                             (Path(__file__).parent / "evidence" / name).read_bytes())


if __name__ == "__main__":
    unittest.main()
