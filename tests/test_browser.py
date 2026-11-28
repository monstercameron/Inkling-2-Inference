import asyncio
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from fastapi.testclient import TestClient

from inkling_server.browser import BrowserSession
from inkling_server.app import app


class PageHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/redirect-self":
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{self.server.blocked_port}/")
            self.end_headers()
            return
        if self.path == "/redirect-safe":
            self.send_response(302)
            self.send_header("Location", "/target")
            self.end_headers()
            return
        if self.path == "/target":
            body = b'<!doctype html><title>Target page</title><h1 id="target-h">Arrived safely</h1>'
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        body = b'''<!doctype html><title>Browser test</title><h1 id="heading">Ready</h1>
        <form onsubmit="event.preventDefault();document.querySelector('#heading').textContent='Submitted:'+document.querySelector('#input').value">
          <input id="input" placeholder="Search">
          <select id="choice"><option value="a">Alpha</option><option value="b">Beta</option></select>
          <button id="go" type="button" onclick="document.querySelector('#heading').textContent='Clicked';console.log('button clicked')">Go</button>
        </form>
        <a id="blank-link" href="/target" target="_blank">Open tab</a>'''
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class BrowserTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.http = ThreadingHTTPServer(("127.0.0.1", 0), PageHandler)
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        self.browser = BrowserSession()

    async def asyncTearDown(self):
        await self.browser.shutdown()
        self.http.shutdown()
        self.http.server_close()

    async def test_browse_dom_console_and_interaction(self):
        url = f"http://127.0.0.1:{self.http.server_port}/"
        result = await self.browser.call("action", "browser_open", {"url": url})
        self.assertEqual(result["title"], "Browser test")
        self.assertEqual(result["status"], 200)
        self.assertIn("Ready", result["text_preview"])
        self.assertTrue(any(e.get("id") == "go" for e in result["elements"]))
        dom = await self.browser.call("action", "browser_dom", {})
        self.assertIn("Ready", dom["text"])
        self.assertIn('id="go"', dom["html"])
        # Interactive elements get numbered refs (e1, e2, ...)
        input_el = next(e for e in dom["elements"] if e.get("id") == "input")
        go_el = next(e for e in dom["elements"] if e.get("id") == "go")
        choice_el = next(e for e in dom["elements"] if e.get("id") == "choice")
        link_el = next(e for e in dom["elements"] if e.get("id") == "blank-link")

        # Fill by ref with submit=True
        await self.browser.call("action", "browser_fill", {"ref": input_el["ref"], "text": "hello", "submit": True})
        dom_sub = await self.browser.call("action", "browser_dom", {"selector": "#heading"})
        self.assertEqual(dom_sub["text"], "Submitted:hello")
        value = await self.browser.call("action", "browser_evaluate", {"expression": "document.querySelector('#input').value"})
        self.assertEqual(value["value"], "hello")

        # Select dropdown by ref and label
        await self.browser.call("action", "browser_select", {"ref": choice_el["ref"], "value": "Beta"})
        sel_val = await self.browser.call("action", "browser_evaluate", {"expression": "document.querySelector('#choice').value"})
        self.assertEqual(sel_val["value"], "b")

        # Click by ref returns post-action summary with updated text_preview
        clicked = await self.browser.call("action", "browser_click", {"ref": go_el["ref"]})
        self.assertIn("Clicked", clicked["text_preview"])
        dom = await self.browser.call("action", "browser_dom", {"selector": "#heading"})
        self.assertEqual(dom["text"], "Clicked")

        # Direct viewport pass-through: click_at + keyboard chords + browser_type
        box = await self.browser.call("action", "browser_evaluate", {
            "expression": "(() => { const r = document.querySelector('#input').getBoundingClientRect(); return {x: r.left + r.width/2, y: r.top + r.height/2}; })()"
        })
        pt = box["value"]
        await self.browser.call("action", "browser_click_at", {"x": pt["x"], "y": pt["y"], "button": "left", "click_count": 1})
        await self.browser.call("action", "browser_key", {"key": "Control+a"})
        await self.browser.call("action", "browser_key", {"key": "Backspace"})
        await self.browser.call("action", "browser_type", {"text": "typed-live", "submit": True})
        typed_heading = await self.browser.call("action", "browser_dom", {"selector": "#heading"})
        self.assertEqual(typed_heading["text"], "Submitted:typed-live")

        # Negative paths for pass-through validation
        with self.assertRaises(ValueError):
            await self.browser.call("action", "browser_click_at", {"x": 2000, "y": 10})
        with self.assertRaises(ValueError):
            await self.browser.call("action", "browser_click_at", {"x": 10, "y": 10, "button": "side"})
        with self.assertRaises(ValueError):
            await self.browser.call("action", "browser_click_at", {"x": 10, "y": 10, "click_count": 3})
        with self.assertRaises(ValueError):
            await self.browser.call("action", "browser_key", {"key": "Control+Shift+Alt+x"})
        with self.assertRaises(ValueError):
            await self.browser.call("action", "browser_key", {"key": "\x01"})
        with self.assertRaises(ValueError):
            await self.browser.call("action", "browser_type", {"text": 123})
        console = await self.browser.call("action", "browser_console", {})
        self.assertTrue(any("button clicked" in line["text"] for line in console["messages"]))

        # Safe 302 redirect works properly
        redir = await self.browser.call("action", "browser_open", {"url": f"http://127.0.0.1:{self.http.server_port}/redirect-safe"})
        self.assertEqual(redir["title"], "Target page")
        self.assertTrue(redir["url"].endswith("/target"))

        # Back navigation returns to previous page, then clicking target=_blank link adopts the new tab
        await self.browser.call("action", "browser_back", {})
        dom2 = await self.browser.call("action", "browser_dom", {})
        link_el2 = next(e for e in dom2["elements"] if e.get("id") == "blank-link")
        await self.browser.call("action", "browser_click", {"ref": link_el2["ref"]})
        await self.browser.call("action", "browser_wait", {"selector": "#target-h", "ms": 3000})
        self.assertEqual((await self.browser.call("status"))["title"], "Target page")

        screenshot = await self.browser.call("screenshot")
        self.assertTrue(screenshot.startswith(b"\xff\xd8"))
        await self.browser.call("close")
        self.assertFalse((await self.browser.call("status"))["open"])

    async def test_rejects_non_web_urls(self):
        with self.assertRaises(ValueError):
            await self.browser.call("action", "browser_open", {"url": "file:///C:/secret"})

    async def test_blocks_inkling_server_origin_and_redirects(self):
        for target in ("http://127.0.0.1:8297/", "http://localhost:8297/api/status", "http://[::1]:8297/"):
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, "Inkling Studio"):
                await self.browser.call("action", "browser_open", {"url": target})
        # Verify redirects and in-page fetch to the blocked Inkling port are aborted.
        self.http.blocked_port = 8297
        with self.assertRaisesRegex(ValueError, "Inkling Studio"):
            await self.browser.call("action", "browser_open", {"url": f"http://127.0.0.1:{self.http.server_port}/redirect-self"})
        await self.browser.call("action", "browser_open", {"url": f"http://127.0.0.1:{self.http.server_port}/"})
        with self.assertRaises(ValueError):
            await self.browser.call("action", "browser_evaluate", {"expression": "fetch('http://127.0.0.1:8297/api/status').then(r => r.status)"})


class BrowserAPITest(unittest.TestCase):
    def test_browser_endpoints(self):
        http = ThreadingHTTPServer(("127.0.0.1", 0), PageHandler)
        threading.Thread(target=http.serve_forever, daemon=True).start()
        session = BrowserSession()
        try:
            with patch("inkling_server.app.browser", session), TestClient(app) as client:
                self.assertEqual(client.get('/api/browser/screenshot').status_code, 204)
                body = {"name": "browser_open", "arguments": {"url": f"http://127.0.0.1:{http.server_port}/"}}
                self.assertEqual(client.post('/api/browser/action', json=body, headers={"Origin": "https://evil.example"}).status_code, 403)
                response = client.post('/api/browser/action', json=body)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()['title'], 'Browser test')
                self.assertTrue(client.get('/api/browser/status').json()['open'])
                self.assertEqual(client.get('/api/browser/screenshot').headers['content-type'], 'image/jpeg')
                self.assertIn('browser_dom', [item['function']['name'] for item in client.get('/api/browser/tools').json()['tools']])
                self.assertEqual(client.post('/api/browser/close').json(), {'open': False})
        finally:
            http.shutdown()
            http.server_close()


if __name__ == "__main__":
    unittest.main()
