"""A single isolated browser shared by the chat's panel and browser tools."""

import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

from playwright.sync_api import sync_playwright


def function(name, description, properties, required=()):
    return {"type": "function", "function": {"name": "browser_" + name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": list(required)}}}


STRING = {"type": "string"}
BROWSER_TOOLS = [
    function("open", "Open an HTTP or HTTPS webpage in the shared browser.", {"url": STRING}, ("url",)),
    function("dom", "Read the current page's visible text, interactive elements, and HTML. Optionally select one element with a CSS selector.", {"selector": STRING}),
    function("click", "Click a page element using a CSS selector.", {"selector": STRING}, ("selector",)),
    function("fill", "Fill a page input identified by a CSS selector.", {"selector": STRING, "text": STRING}, ("selector", "text")),
    function("scroll", "Scroll the page by a number of pixels.", {"pixels": {"type": "integer"}}, ("pixels",)),
    function("console", "Read recent browser console messages and page errors.", {}),
    function("evaluate", "Run JavaScript in the current webpage and return its result. This can change the page.", {"expression": STRING}, ("expression",)),
]


class BrowserSession:
    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inkling-browser")
        self.playwright = None
        self.browser = None
        self.context = None
        self.page = None
        self.logs = deque(maxlen=200)

    async def call(self, operation, *args):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self.executor, getattr(self, "_" + operation), *args)

    def _start(self):
        if self.page is not None and not self.page.is_closed():
            return
        self._close()
        self.playwright = sync_playwright().start()
        try:
            self.browser = self.playwright.chromium.launch(channel="msedge", headless=True)
            self.context = self.browser.new_context(viewport={"width": 1280, "height": 720}, accept_downloads=False)
            self.page = self.context.new_page()
            self.page.set_default_timeout(12000)
            self.page.on("console", lambda msg: self.logs.append({"type": msg.type, "text": msg.text[:4000]}))
            self.page.on("pageerror", lambda error: self.logs.append({"type": "error", "text": str(error)[:4000]}))
            self.page.on("dialog", lambda dialog: dialog.dismiss())
        except Exception:
            self._close()
            raise

    def _status(self):
        if self.page is None or self.page.is_closed():
            return {"open": False, "url": "", "title": "", "console": []}
        return {"open": True, "url": self.page.url, "title": self.page.title(), "console": list(self.logs)[-30:]}

    def _screenshot(self):
        if self.page is None or self.page.is_closed():
            return None
        return self.page.screenshot(type="jpeg", quality=65, animations="disabled", timeout=10000)

    def _action(self, name, arguments):
        if not isinstance(arguments, dict):
            raise ValueError("Browser tool arguments must be an object.")
        name = name.removeprefix("browser_")
        if name == "open":
            url = arguments.get("url", "")
            parts = urlsplit(url)
            if parts.scheme not in ("http", "https") or not parts.hostname:
                raise ValueError("Enter a complete http:// or https:// URL.")
            self._start()
            self.logs.clear()
            response = self.page.goto(url, wait_until="domcontentloaded", timeout=30000)
            return {"url": self.page.url, "title": self.page.title(), "status": response.status if response else None}
        if self.page is None or self.page.is_closed():
            raise ValueError("Open a webpage first.")
        if name == "dom":
            selector = arguments.get("selector")
            if selector:
                element = self.page.locator(selector).first
                return {"url": self.page.url, "html": (element.evaluate("e => e.outerHTML") or "")[:30000],
                        "text": (element.inner_text() or "")[:20000]}
            data = self.page.evaluate("""() => ({title: document.title, url: location.href,
              text: (document.body?.innerText || '').slice(0, 20000),
              elements: Array.from(document.querySelectorAll('a,button,input,select,textarea,[role=button]'))
                .filter(e => e.getClientRects().length).slice(0, 120).map(e => ({tag:e.tagName.toLowerCase(),
                  text:(e.innerText || e.getAttribute('aria-label') || '').trim().slice(0,200),
                  id:e.id, name:e.getAttribute('name'), href:e.getAttribute('href'), type:e.getAttribute('type')}))})""")
            data["html"] = self.page.content()[:30000]
            return data
        if name == "click":
            self.page.locator(arguments["selector"]).first.click(timeout=12000)
        elif name == "click_at":
            x, y = float(arguments["x"]), float(arguments["y"])
            if not (0 <= x <= 1280 and 0 <= y <= 720):
                raise ValueError("Click coordinates are outside the page.")
            self.page.mouse.click(x, y)
        elif name == "fill":
            self.page.locator(arguments["selector"]).first.fill(arguments["text"], timeout=12000)
        elif name == "key":
            key = arguments["key"]
            if not isinstance(key, str) or len(key) > 20:
                raise ValueError("Invalid browser key.")
            if len(key) == 1:
                self.page.keyboard.insert_text(key)
            elif key in ("Enter", "Backspace", "Delete", "Tab", "Escape", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"):
                self.page.keyboard.press(key)
            else:
                raise ValueError("Unsupported browser key.")
        elif name == "scroll":
            self.page.mouse.wheel(0, max(-4000, min(4000, int(arguments["pixels"]))))
        elif name == "back":
            self.page.go_back(wait_until="domcontentloaded", timeout=30000)
        elif name == "reload":
            self.page.reload(wait_until="domcontentloaded", timeout=30000)
        elif name == "console":
            return {"messages": list(self.logs)}
        elif name == "evaluate":
            expression = arguments.get("expression", "")
            if not isinstance(expression, str) or not expression or len(expression) > 20000:
                raise ValueError("Provide a JavaScript expression up to 20,000 characters.")
            client = self.context.new_cdp_session(self.page)
            try:
                result = client.send("Runtime.evaluate", {"expression": expression, "returnByValue": True,
                                     "awaitPromise": True, "timeout": 5000}, timeout=8000)
            finally:
                client.detach()
            if result.get("exceptionDetails"):
                details = result["exceptionDetails"]
                raise ValueError(details.get("exception", {}).get("description", details.get("text", "JavaScript failed")))
            value = result.get("result", {})
            return {"value": value.get("value", value.get("description"))}
        else:
            raise ValueError(f"Unknown browser action: {name}")
        return {"url": self.page.url, "title": self.page.title()}

    def _close(self):
        try:
            if self.context:
                self.context.close()
            if self.browser:
                self.browser.close()
        finally:
            if self.playwright:
                self.playwright.stop()
            self.context = self.browser = self.page = self.playwright = None
            self.logs.clear()
        return {"open": False}

    async def shutdown(self):
        await self.call("close")
        self.executor.shutdown(wait=True)
