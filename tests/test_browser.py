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
        body = b'''<!doctype html><title>Browser test</title><h1 id="heading">Ready</h1>
        <input id="input"><button id="go" onclick="document.querySelector('#heading').textContent='Clicked';console.log('button clicked')">Go</button>'''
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
        dom = await self.browser.call("action", "browser_dom", {})
        self.assertIn("Ready", dom["text"])
        self.assertIn('id="go"', dom["html"])
        await self.browser.call("action", "browser_fill", {"selector": "#input", "text": "hello"})
        value = await self.browser.call("action", "browser_evaluate", {"expression": "document.querySelector('#input').value"})
        self.assertEqual(value["value"], "hello")
        await self.browser.call("action", "browser_click", {"selector": "#go"})
        dom = await self.browser.call("action", "browser_dom", {"selector": "#heading"})
        self.assertEqual(dom["text"], "Clicked")
        console = await self.browser.call("action", "browser_console", {})
        self.assertTrue(any("button clicked" in line["text"] for line in console["messages"]))
        screenshot = await self.browser.call("screenshot")
        self.assertTrue(screenshot.startswith(b"\xff\xd8"))
        await self.browser.call("close")
        self.assertFalse((await self.browser.call("status"))["open"])

    async def test_rejects_non_web_urls(self):
        with self.assertRaises(ValueError):
            await self.browser.call("action", "browser_open", {"url": "file:///C:/secret"})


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
