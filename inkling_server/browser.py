"""A single isolated browser shared by the chat's panel and browser tools."""

import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import ipaddress
import re
from urllib.parse import urljoin, urlsplit

from playwright.sync_api import sync_playwright


DEFAULT_BLOCKED_SERVER_PORT = 8297


def _is_loopback_host(hostname: str | None) -> bool:
    if not hostname:
        return False
    host = hostname.strip("[]").rstrip(".").lower()
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    mapped = getattr(address, "ipv4_mapped", None)
    if mapped is not None:
        address = mapped
    return address.is_loopback or address.is_unspecified


def _is_inkling_server_url(url: str, server_port: int | None = DEFAULT_BLOCKED_SERVER_PORT) -> bool:
    if server_port is None:
        return False
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https"):
        return False
    try:
        port = parts.port
    except ValueError:
        return True
    effective_port = port if port is not None else (443 if parts.scheme == "https" else 80)
    return effective_port == server_port and _is_loopback_host(parts.hostname)


def _normalize_web_url(raw: str) -> str:
    url = (raw or "").strip()
    if not url:
        raise ValueError("Enter an http:// or https:// URL.")
    if "://" not in url and not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", url):
        url = "https://" + url
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("Enter a complete http:// or https:// URL.")
    return url


def _clean_html(html: str, limit: int = 10000) -> str:
    cleaned = re.sub(r"<(script|style|noscript|svg)\b[^>]*>[\s\S]*?</\1>", "", html, flags=re.IGNORECASE)
    cleaned = re.sub(r"<!--[\s\S]*?-->", "", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned[:limit]


def function(name, description, properties, required=()):
    return {"type": "function", "function": {"name": "browser_" + name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": list(required)}}}


STRING = {"type": "string"}
BROWSER_TOOLS = [
    function(
        "open",
        "Open a webpage URL in the shared browser and return its title, final URL, status, and a text preview.",
        {"url": STRING},
        ("url",),
    ),
    function(
        "dom",
        "Inspect the current page's visible text and numbered interactive elements (each with a `ref` like 'e1', 'e2' for clicking/filling). Optionally pass a CSS `selector` to inspect one element.",
        {"selector": STRING, "include_html": {"type": "boolean"}},
    ),
    function(
        "click",
        "Click an element on the current page. Prefer `ref` from `browser_dom` (e.g. 'e3'), or pass a CSS `selector` or visible `text`.",
        {"ref": STRING, "selector": STRING, "text": STRING},
    ),
    function(
        "fill",
        "Type text into an input or textarea. Prefer `ref` from `browser_dom` (e.g. 'e2'), or pass a CSS `selector`. Set `submit: true` to press Enter afterward.",
        {"ref": STRING, "selector": STRING, "text": STRING, "submit": {"type": "boolean"}},
        ("text",),
    ),
    function(
        "press",
        "Press a keyboard key on the current page (e.g. 'Enter', 'Escape', 'Tab', 'PageDown', 'ArrowDown', 'Backspace').",
        {"key": STRING},
        ("key",),
    ),
    function(
        "select",
        "Select an option in a <select> dropdown by value or visible label. Prefer `ref` from `browser_dom`, or pass a CSS `selector`.",
        {"ref": STRING, "selector": STRING, "value": STRING},
        ("value",),
    ),
    function(
        "scroll",
        "Scroll the page vertically by a number of pixels (positive scrolls down, negative scrolls up).",
        {"pixels": {"type": "integer"}},
        ("pixels",),
    ),
    function(
        "wait",
        "Wait briefly for page updates, dynamic content, or a CSS selector / text to appear (max 10 seconds).",
        {"ms": {"type": "integer"}, "selector": STRING, "text": STRING},
    ),
    function(
        "back",
        "Navigate back to the previous page in browser history.",
        {},
    ),
    function(
        "console",
        "Read recent browser console messages and page errors.",
        {},
    ),
    function(
        "evaluate",
        "Run JavaScript in the current webpage and return its result. This can read or modify page state.",
        {"expression": STRING},
        ("expression",),
    ),
]


class BrowserSession:
    def __init__(self, blocked_port: int | None = DEFAULT_BLOCKED_SERVER_PORT):
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inkling-browser")
        self.blocked_port = blocked_port
        self.playwright = None
        self.browser = None
        self.context = None
        self.page = None
        self._pending_page = None
        self._blocked_navigation = False
        self.logs = deque(maxlen=200)

    async def call(self, operation, *args):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self.executor, getattr(self, "_" + operation), *args)

    def _route_guard(self, route):
        url = route.request.url
        if _is_inkling_server_url(url, self.blocked_port):
            if route.request.is_navigation_request():
                self._blocked_navigation = True
                route.fulfill(status=403, content_type="text/plain", body="Blocked")
            else:
                route.abort("blockedbyclient")
            return
        if route.request.is_navigation_request() and route.request.method == "GET":
            try:
                response = route.fetch(max_redirects=0)
            except Exception:
                route.continue_()
                return
            location = response.headers.get("location")
            if 300 <= response.status < 400 and location:
                target = urljoin(url, location)
                if _is_inkling_server_url(target, self.blocked_port):
                    self._blocked_navigation = True
                    route.fulfill(status=403, content_type="text/plain", body="Blocked")
                    return
                # Let Chromium natively follow safe redirects so cookies, HSTS, and multi-hop redirects work properly.
                route.continue_()
                return
            route.fulfill(response=response)
            return
        route.continue_()

    def _attach_page_guards(self, page):
        if self.blocked_port is not None:
            cdp = self.context.new_cdp_session(page)
            cdp.send("Network.enable")
            p = self.blocked_port
            cdp.send("Network.setBlockedURLs", {"urls": [
                f"*://127.0.0.1:{p}", f"*://127.0.0.1:{p}/*",
                f"*://localhost:{p}", f"*://localhost:{p}/*",
                f"*://*.localhost:{p}", f"*://*.localhost:{p}/*",
                f"*://[::1]:{p}", f"*://[::1]:{p}/*",
                f"*://0.0.0.0:{p}", f"*://0.0.0.0:{p}/*",
            ]})
        page.set_default_timeout(12000)
        page.on("console", lambda msg: self.logs.append({"type": msg.type, "text": msg.text[:4000]}))
        page.on("pageerror", lambda error: self.logs.append({"type": "error", "text": str(error)[:4000]}))
        page.on("dialog", lambda dialog: dialog.dismiss())

    def _on_new_page(self, new_page):
        """Record target=_blank popups so we adopt them outside the sync event callback."""
        self._pending_page = new_page

    def _adopt_pending_page(self):
        new_page = self._pending_page
        self._pending_page = None
        if (new_page is None or new_page.is_closed()) and self.context is not None:
            pages = [p for p in self.context.pages if not p.is_closed() and p is not self.page]
            if pages:
                new_page = pages[-1]
        if new_page is None or new_page.is_closed():
            return
        self._attach_page_guards(new_page)
        try:
            new_page.wait_for_load_state("domcontentloaded", timeout=10000)
        except Exception:
            pass
        if self._blocked_navigation or _is_inkling_server_url(new_page.url, self.blocked_port):
            self._blocked_navigation = False
            try:
                new_page.close()
            except Exception:
                pass
            return
        old_page = self.page
        self.page = new_page
        if old_page is not None and old_page is not new_page and not old_page.is_closed():
            try:
                old_page.close()
            except Exception:
                pass

    def _start(self):
        if self.page is not None and not self.page.is_closed():
            return
        self._close()
        self.playwright = sync_playwright().start()
        try:
            self.browser = self.playwright.chromium.launch(
                channel="msedge",
                headless=True,
                args=["--disable-blink-features=AutomationControlled"],
            )
            self.context = self.browser.new_context(
                viewport={"width": 1280, "height": 720},
                accept_downloads=False,
                locale="en-US",
            )
            self.context.route("**/*", self._route_guard)
            self.context.on("page", self._on_new_page)
            self.page = self.context.new_page()
            self._attach_page_guards(self.page)
        except Exception:
            self._close()
            raise

    def _safe_title(self) -> str:
        try:
            return self.page.title() if self.page and not self.page.is_closed() else ""
        except Exception:
            return ""

    def _settle(self, timeout_ms: int = 1800):
        self._adopt_pending_page()
        if self.page is None or self.page.is_closed():
            return
        try:
            self.page.wait_for_load_state("domcontentloaded", timeout=timeout_ms)
        except Exception:
            pass
        try:
            # Cap networkidle wait so SPAs with persistent analytics/WebSockets do not stall every action for 1.8s.
            self.page.wait_for_load_state("networkidle", timeout=min(timeout_ms, 600))
        except Exception:
            pass
        self._adopt_pending_page()

    def _resolve_locator(self, arguments: dict):
        ref = (arguments.get("ref") or "").strip()
        selector = (arguments.get("selector") or "").strip()
        text = (arguments.get("text") or "").strip()
        if ref:
            safe_ref = re.sub(r"[^A-Za-z0-9_-]", "", ref)
            return self.page.locator(f'[data-inkling-ref="{safe_ref}"]').first
        if selector:
            return self.page.locator(selector).first
        if text:
            return self.page.get_by_text(text, exact=False).first
        raise ValueError("Provide a `ref` from browser_dom, a CSS `selector`, or visible `text`.")

    def _status(self):
        self._adopt_pending_page()
        if self.page is None or self.page.is_closed():
            return {"open": False, "url": "", "title": "", "console": []}
        return {"open": True, "url": self.page.url, "title": self._safe_title(), "console": list(self.logs)[-30:]}

    def _screenshot(self):
        self._adopt_pending_page()
        if self.page is None or self.page.is_closed():
            return None
        return self.page.screenshot(type="jpeg", quality=70, animations="disabled", timeout=10000)

    def _dom_snapshot(self, selector: str | None = None, include_html: bool = True):
        if selector:
            element = self.page.locator(selector).first
            return {
                "url": self.page.url,
                "title": self._safe_title(),
                "html": (element.evaluate("e => e.outerHTML") or "")[:30000],
                "text": (element.inner_text() or "")[:20000],
            }
        data = self.page.evaluate("""() => {
            document.querySelectorAll('[data-inkling-ref]').forEach(el => el.removeAttribute('data-inkling-ref'));
            const nodes = Array.from(document.querySelectorAll(
                'a[href], button, input, select, textarea, summary, [role="button"], [role="link"], [role="textbox"], [role="combobox"], [role="checkbox"], [role="tab"], [contenteditable="true"]'
            )).filter(el => {
                const rects = el.getClientRects();
                if (!rects.length) return false;
                const st = getComputedStyle(el);
                return st.visibility !== 'hidden' && st.display !== 'none' && st.opacity !== '0';
            }).slice(0, 150);
            const elements = nodes.map((el, i) => {
                const ref = 'e' + (i + 1);
                el.setAttribute('data-inkling-ref', ref);
                const item = { ref, tag: el.tagName.toLowerCase() };
                const label = (el.innerText || el.getAttribute('aria-label') || el.getAttribute('title') || el.getAttribute('alt') || '').replace(/\\s+/g, ' ').trim();
                if (label) item.text = label.slice(0, 160);
                if (el.id) item.id = el.id;
                const name = el.getAttribute('name');
                if (name) item.name = name;
                const type = el.getAttribute('type');
                if (type) item.type = type;
                const ph = el.getAttribute('placeholder');
                if (ph) item.placeholder = ph.slice(0, 120);
                const href = el.getAttribute('href');
                if (href) item.href = href.slice(0, 240);
                if ('value' in el && typeof el.value === 'string' && el.value && el.type !== 'password') {
                    item.value = el.value.slice(0, 120);
                }
                return item;
            });
            return {
                title: document.title,
                url: location.href,
                scroll: { y: Math.round(window.scrollY), height: Math.round(document.documentElement.scrollHeight), viewport: window.innerHeight },
                text: (document.body?.innerText || '').replace(/\\n{3,}/g, '\\n\\n').slice(0, 16000),
                elements
            };
        }""")
        if include_html:
            data["html"] = _clean_html(self.page.content(), limit=10000)
        return data

    def _action(self, name, arguments):
        if not isinstance(arguments, dict):
            raise ValueError("Browser tool arguments must be an object.")
        name = name.removeprefix("browser_")
        if name == "open":
            url = _normalize_web_url(arguments.get("url", ""))
            if _is_inkling_server_url(url, self.blocked_port):
                raise ValueError("The browser cannot open Inkling Studio itself.")
            self._start()
            self.logs.clear()
            self._blocked_navigation = False
            try:
                response = self.page.goto(url, wait_until="domcontentloaded", timeout=30000)
            except Exception as exc:
                if self._blocked_navigation or "ERR_BLOCKED_BY_CLIENT" in str(exc):
                    self._blocked_navigation = False
                    raise ValueError("The browser cannot open Inkling Studio itself.") from exc
                raise
            if self._blocked_navigation or _is_inkling_server_url(self.page.url, self.blocked_port):
                self._blocked_navigation = False
                raise ValueError("The browser cannot open Inkling Studio itself.")
            self._settle(1500)
            preview = ""
            try:
                preview = (self.page.evaluate("() => (document.body?.innerText || '').replace(/\\s+/g, ' ').trim().slice(0, 1200)") or "")
            except Exception:
                pass
            return {
                "url": self.page.url,
                "title": self._safe_title(),
                "status": response.status if response else None,
                "text_preview": preview,
            }
        if self.page is None or self.page.is_closed():
            raise ValueError("Open a webpage first using browser_open.")
        self._adopt_pending_page()
        if name == "dom":
            return self._dom_snapshot(arguments.get("selector"), include_html=bool(arguments.get("include_html", True)))
        if name == "click":
            locator = self._resolve_locator(arguments)
            locator.scroll_into_view_if_needed(timeout=5000)
            locator.click(timeout=12000)
            if self._pending_page is None:
                self.page.wait_for_timeout(150)
            self._settle(1200)
        elif name == "click_at":
            x, y = float(arguments["x"]), float(arguments["y"])
            if not (0 <= x <= 1280 and 0 <= y <= 720):
                raise ValueError("Click coordinates are outside the page.")
            self.page.mouse.click(x, y)
            self._settle(800)
        elif name == "fill":
            if "text" not in arguments:
                raise ValueError("Provide `text` to fill.")
            locator = self._resolve_locator({"ref": arguments.get("ref"), "selector": arguments.get("selector")})
            locator.scroll_into_view_if_needed(timeout=5000)
            locator.fill(str(arguments["text"]), timeout=12000)
            if arguments.get("submit"):
                locator.press("Enter", timeout=5000)
                self._settle(1500)
        elif name == "select":
            locator = self._resolve_locator({"ref": arguments.get("ref"), "selector": arguments.get("selector")})
            val = str(arguments.get("value", ""))
            try:
                locator.select_option(value=val, timeout=8000)
            except Exception:
                locator.select_option(label=val, timeout=8000)
            self._settle(800)
        elif name in ("key", "press"):
            key = arguments.get("key", "")
            allowed = {
                "Enter", "Backspace", "Delete", "Tab", "Escape", "Space",
                "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight",
                "PageUp", "PageDown", "Home", "End",
            }
            if not isinstance(key, str) or not key or len(key) > 20:
                raise ValueError("Invalid browser key.")
            if len(key) == 1:
                self.page.keyboard.insert_text(key)
            elif key in allowed:
                self.page.keyboard.press(key)
                if key == "Enter":
                    self._settle(1200)
            else:
                raise ValueError("Unsupported browser key.")
        elif name == "scroll":
            self.page.mouse.wheel(0, max(-4000, min(4000, int(arguments["pixels"]))))
            self.page.wait_for_timeout(150)
        elif name == "wait":
            selector = (arguments.get("selector") or "").strip()
            text = (arguments.get("text") or "").strip()
            ms = max(100, min(10000, int(arguments.get("ms", 1000))))
            if selector:
                self.page.locator(selector).first.wait_for(state="visible", timeout=ms)
            elif text:
                self.page.get_by_text(text, exact=False).first.wait_for(state="visible", timeout=ms)
            else:
                self.page.wait_for_timeout(ms)
        elif name == "back":
            self.page.go_back(wait_until="domcontentloaded", timeout=30000)
            self._settle(1000)
        elif name == "reload":
            self.page.reload(wait_until="domcontentloaded", timeout=30000)
            self._settle(1000)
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
        return {"url": self.page.url, "title": self._safe_title()}

    def _close(self):
        try:
            if self.context:
                self.context.close()
            if self.browser:
                self.browser.close()
        finally:
            if self.playwright:
                self.playwright.stop()
            self.context = self.browser = self.page = self.playwright = self._pending_page = None
            self.logs.clear()
        return {"open": False}

    async def shutdown(self):
        if getattr(self.executor, "_shutdown", False):
            return
        await self.call("close")
        self.executor.shutdown(wait=True)
