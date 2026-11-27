"""Exercise the install manifest and chat form in a phone-sized Chromium session."""

import json
import os
from pathlib import Path
import re
import sys
from playwright.sync_api import expect, sync_playwright


def main():
    with sync_playwright() as playwright:
        # Optional 48 kHz WAV with "Computer, what is two plus two?" surrounded
        # by silence. Both voice sockets use the running laptop recognizer.
        audio = os.environ.get("INKLING_REMOTE_TEST_AUDIO")
        args = ["--use-fake-device-for-media-stream",
                f"--use-file-for-fake-audio-capture={Path(audio).resolve()}"] if audio else []
        browser = playwright.chromium.launch(channel="msedge", headless=True, args=args)
        context = browser.new_context(**playwright.devices["Pixel 7"], ignore_https_errors=True,
                                      permissions=["microphone"] if audio else [])
        page = context.new_page()
        page.goto(sys.argv[1])
        assert page.evaluate("window.isSecureContext")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        cdp = context.new_cdp_session(page)
        manifest = cdp.send("Page.getAppManifest")
        assert not manifest["errors"], manifest["errors"]
        info = json.loads(manifest["data"])
        assert info["display"] == "standalone" and len(info["icons"]) == 2
        for icon in info["icons"]:
            assert context.request.get(sys.argv[1] + icon["src"]).ok
        field = page.get_by_label("Phone sign-in code")
        expect(field).to_have_attribute("inputmode", "numeric")
        field.fill("01234567")
        page.get_by_role("button", name="Sign in", exact=True).click()
        expect(page.get_by_role("button", name="Microphone")).to_be_enabled(timeout=20000)
        expect(page.get_by_role("button", name="Wake word")).to_be_enabled()
        page.get_by_label("Message Inkling").fill("Say hello.")
        page.get_by_role("button", name="Send", exact=True).click()
        expect(page.get_by_role("button", name="Stop")).to_be_visible()
        expect(page.get_by_role("button", name="Send", exact=True)).to_be_visible(timeout=16000)
        expect(page.get_by_text("Hello from Inkling.", exact=True)).to_be_visible()
        page.reload()
        expect(page.get_by_text("Say hello.", exact=True)).to_be_visible()
        page.get_by_role("button", name="New chat").click()
        expect(page.get_by_text("Ask Inkling.", exact=True)).to_be_visible()
        if audio:
            mic = page.get_by_role("button", name="Microphone")
            wake = page.get_by_role("button", name="Wake word")
            prompt = page.get_by_label("Message Inkling")
            mic.click()
            expect(prompt).to_have_value(re.compile(r"two plus two", re.I), timeout=20000)
            if mic.get_attribute("aria-pressed") == "true":
                mic.click()
            expect(mic).to_have_attribute("aria-pressed", "false")
            prompt.fill("")
            wake.click()
            expect(page.locator("article .user")).to_have_text(re.compile("two plus two", re.I), timeout=20000)
            expect(page.get_by_role("button", name="Send", exact=True)).to_be_visible(timeout=16000)
            expect(page.locator("article .reply")).to_have_text("Hello from Inkling.")
            expect(wake).to_have_attribute("aria-pressed", "true")
            wake.click()
            expect(wake).to_have_attribute("aria-pressed", "false")
        browser.close()


if __name__ == "__main__":
    main()
