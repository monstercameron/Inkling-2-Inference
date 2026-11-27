import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from inkling_server.app import app
from inkling_server.filesystem import FS_TOOLS, call_fs_tool, fs_find_files, fs_list_dir, fs_read_file


class FilesystemToolsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "README.md").write_text("# Frame Warp Lab\nLine 2\nLine 3\nLine 4\n", encoding="utf-8")
        (self.root / "src").mkdir()
        (self.root / "src" / "warp.py").write_text("def homography():\n    return 'mesh-warp'\n", encoding="utf-8")
        (self.root / "node_modules").mkdir()
        (self.root / "node_modules" / "skip.js").write_text("ignored\n", encoding="utf-8")
        (self.root / "image.bin").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")

    def test_list_dir_flat_and_recursive(self):
        flat = fs_list_dir(str(self.root))
        names = [e["name"] for e in flat["entries"]]
        self.assertIn("README.md", names)
        self.assertIn("src", names)
        self.assertNotIn("src\\warp.py", names)
        self.assertNotIn("src/warp.py", names)

        rec = fs_list_dir(str(self.root), recursive=True, max_depth=3)
        rec_names = [e["name"].replace("\\", "/") for e in rec["entries"]]
        self.assertIn("src/warp.py", rec_names)
        self.assertNotIn("node_modules/skip.js", rec_names)

        # Helpful error when called on a file
        with self.assertRaises(ValueError) as ctx:
            fs_list_dir(str(self.root / "README.md"))
        self.assertIn("fs_read_file", str(ctx.exception))

    def test_read_file_slices_truncation_and_binary(self):
        full = fs_read_file(f'"{self.root / "README.md"}"')
        self.assertIn("# Frame Warp Lab", full["content"])
        self.assertFalse(full["truncated"])

        sliced = fs_read_file(str(self.root / "README.md"), start_line=2, end_line=3)
        self.assertEqual(sliced["content"], "Line 2\nLine 3\n")
        self.assertEqual(sliced["start_line"], 2)
        self.assertEqual(sliced["end_line"], 3)
        self.assertTrue(sliced["truncated"])

        binary = fs_read_file(str(self.root / "image.bin"))
        self.assertTrue(binary["binary"])

        with self.assertRaises(ValueError) as ctx:
            fs_read_file(str(self.root / "src"))
        self.assertIn("fs_list_dir", str(ctx.exception))

    def test_find_files_glob_and_query(self):
        py_files = fs_find_files(str(self.root), pattern="*.py")
        self.assertEqual(len(py_files["matches"]), 1)
        self.assertTrue(py_files["matches"][0]["name"].endswith("warp.py"))

        hits = fs_find_files(str(self.root), query="mesh-warp")
        self.assertEqual(len(hits["matches"]), 1)
        self.assertEqual(hits["matches"][0]["line"], 2)
        self.assertIn("mesh-warp", hits["matches"][0]["snippet"])

    def test_api_routes_and_origin_guard(self):
        client = TestClient(app)
        self.addCleanup(client.close)

        st = client.get("/api/status").json()
        self.assertTrue(st["fs"]["available"])
        self.assertEqual(st["fs"]["tool_count"], len(FS_TOOLS))

        tools_res = client.get("/api/fs/tools")
        self.assertEqual(tools_res.status_code, 200)
        tool_names = [t["function"]["name"] for t in tools_res.json()["tools"]]
        self.assertEqual(tool_names, ["fs_list_dir", "fs_read_file", "fs_find_files"])

        evil = client.post(
            "/api/fs/call",
            json={"name": "fs_list_dir", "arguments": {"path": str(self.root)}},
            headers={"Origin": "https://evil.example"},
        )
        self.assertEqual(evil.status_code, 403)

        ok = client.post(
            "/api/fs/call",
            json={"name": "fs_read_file", "arguments": {"path": str(self.root / "README.md")}},
            headers={"Origin": "http://127.0.0.1:8297"},
        )
        self.assertEqual(ok.status_code, 200)
        self.assertIn("Frame Warp Lab", ok.json()["content"])

        with self.assertRaises(ValueError):
            call_fs_tool("fs_delete_file", {"path": str(self.root / "README.md")})


if __name__ == "__main__":
    unittest.main()
