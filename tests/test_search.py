import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from inkling_server import app as app_module
from inkling_server.settings import SearchSettings
from inkling_server.web_search import SearchManager, extract_readable_html, validate_public_web_url


class WebSearchTests(unittest.TestCase):
    def test_extract_readable_html_strips_scripts_and_keeps_main_content(self):
        raw = """
        <html>
          <head><title>  Inkling Docs  </title><style>body{color:red}</style></head>
          <body>
            <nav>Menu link</nav>
            <main>
              <h1>Welcome</h1>
              <p>Inkling runs locally on RTX Spark.</p>
              <script>alert('xss')</script>
            </main>
            <footer>Copyright</footer>
          </body>
        </html>
        """
        title, text = extract_readable_html(raw)
        self.assertEqual(title, "Inkling Docs")
        self.assertIn("Welcome", text)
        self.assertIn("Inkling runs locally on RTX Spark.", text)
        self.assertNotIn("alert", text)
        self.assertNotIn("color:red", text)

    def test_validate_public_web_url_blocks_localhost_and_private_ips(self):
        for bad in (
            "http://127.0.0.1:8297/api/status",
            "http://localhost:8000/",
            "http://192.168.1.1/admin",
            "http://10.0.0.1/",
            "file:///etc/passwd",
            "javascript:alert(1)",
        ):
            with self.assertRaises(ValueError, msg=f"Should reject {bad}"):
                validate_public_web_url(bad)

    def test_search_routes_and_provider_dispatch(self):
        cfg = SearchSettings()
        mgr = SearchManager(lambda: cfg)
        st = mgr.status()
        self.assertTrue(st["available"])
        self.assertEqual(st["provider"], "duckduckgo")
        self.assertEqual(st["tool_count"], 2)

        fake_results = [
            {"title": "Example Result", "url": "https://example.com/page", "snippet": "Helpful answer snippet."},
        ]
        with (
            patch.object(app_module.search_manager, "_search_duckduckgo", return_value=fake_results),
            patch.object(app_module.search_manager, "fetch_sync", return_value={
                "ok": True,
                "url": "https://example.com/page",
                "final_url": "https://example.com/page",
                "status": 200,
                "content_type": "text/html",
                "title": "Example Page",
                "text": "Full extracted page text.",
                "truncated": False,
                "elapsed_seconds": 0.12,
            }),
        ):
            client = TestClient(app_module.app)

            st_resp = client.get("/api/search/status")
            self.assertEqual(st_resp.status_code, 200)
            self.assertEqual(st_resp.json()["provider"], "duckduckgo")

            tools_resp = client.get("/api/search/tools")
            self.assertEqual(tools_resp.status_code, 200)
            self.assertEqual([t["function"]["name"] for t in tools_resp.json()["tools"]], ["web_search", "web_fetch"])

            # Foreign origin blocked
            evil_resp = client.post(
                "/api/search/call",
                json={"name": "web_search", "arguments": {"query": "test"}},
                headers={"origin": "https://evil.example"},
            )
            self.assertEqual(evil_resp.status_code, 403)

            # web_search call
            search_resp = client.post(
                "/api/search/call",
                json={"name": "web_search", "arguments": {"query": "inkling studio", "max_results": 3}},
            )
            self.assertEqual(search_resp.status_code, 200)
            body = search_resp.json()
            self.assertTrue(body["ok"])
            self.assertEqual(body["provider"], "duckduckgo")
            self.assertEqual(body["count"], 1)
            self.assertEqual(body["results"][0]["title"], "Example Result")

            # web_fetch call
            fetch_resp = client.post(
                "/api/search/call",
                json={"name": "web_fetch", "arguments": {"url": "https://example.com/page"}},
            )
            self.assertEqual(fetch_resp.status_code, 200)
            self.assertEqual(fetch_resp.json()["title"], "Example Page")


if __name__ == "__main__":
    unittest.main()
