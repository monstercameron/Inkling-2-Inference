# Security Policy

## Trust Model & Network Scope

Inkling Studio is designed for **local single-user machines and trusted private LANs**.

- By default, the backend binds `0.0.0.0:8297` and the GoWebComponents web/desktop host binds `0.0.0.0:8298` so devices on your local network can reach the interface.
- **Do not expose ports `8297` or `8298` directly to the public internet.** There is no multi-user authentication layer. If you want remote access outside your private network, place Inkling Studio behind an authenticated reverse proxy with TLS (such as Tailscale, WireGuard, or an authenticated HTTPS proxy), or restrict binding to localhost only:
  - Python backend: `python launch.py --host 127.0.0.1` (or set `INKLING_HOST=127.0.0.1`)
  - GWC Web host: `.\bin\inkling-web.exe -addr 127.0.0.1:8298`
  - Native Windows Desktop app: `.\bin\InklingStudio.exe -lan-addr ""`

## Built-in Protections

- **Origin / CSRF validation**: Mutating `/api/*` routes and voice WebSockets verify `Origin` headers against loopback and private RFC 1918 / link-local / `.local` origins matching ports `8297` or `8298`, rejecting cross-origin requests from public websites with HTTP `403`.
- **Web Fetch SSRF guard**: `web_fetch` resolves hostnames and rejects loopback, link-local, private RFC 1918, multicast, and non-HTTP(S) URLs to prevent server-side request forgery.
- **Sandboxed inline applets**: Model-generated interactive applets and charts execute inside `<iframe sandbox="allow-scripts">` with no direct parent DOM access.
- **Isolated browser panel**: The built-in Edge Playwright session runs in a separate isolated browser context with downloads disabled and does not share your personal browser profile.
- **Local secrets stay untracked**: Optional API keys (`tavily_api_key`, `brave_api_key`), MCP server headers/env vars, and user memories are stored locally in `settings.json` and `memory.json`, both of which are excluded by `.gitignore`. Never commit `settings.json`, `memory.json`, or `.env` files.

## Important Notes for LAN Usage

- **Local filesystem tools**: When enabled, the read-only local filesystem tools (`fs_list_dir`, `fs_read_file`, `fs_find_files`) can inspect readable files on the host machine. Only enable LAN access on networks you trust, or bind to `127.0.0.1`.
- **Browser microphone over LAN**: Modern browsers only allow `getUserMedia` (live microphone and wake word) in Secure Contexts (`localhost`/`127.0.0.1` or `https://`). Plain HTTP over LAN supports chat, vision, web search, TTS playback, Settings, OpenAI API, and MCP, while remote microphone capture requires HTTPS.

## Reporting a Vulnerability

If you discover a security issue, please open a private security advisory on the repository host rather than disclosing exploit details publicly.
