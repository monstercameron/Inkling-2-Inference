"""Serve the existing Studio backend over TLS on the Windows laptop's private LAN."""

import argparse
import asyncio
import csv
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import secrets
import socket
import ssl
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from inkling_server.diagnostics import RequestDiagnostics, record, run_cli

STORE = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Inkling Studio" / "LAN TLS"
CA = STORE / "ca.pem"
CA_KEY = STORE / "ca.key"
CERT = STORE / "server.pem"
KEY = STORE / "server.key"
PUBLIC_NAME = "inkling-lan-ca.cer"
CRL_NAME = "inkling-lan.crl"
PORT = 8443
MOBILE_PORT = 8444


def lan_interface():
    # UDP connect selects the default outbound interface without sending data.
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as route:
        route.connect(("192.0.2.1", 80))
        addr = ipaddress.IPv4Address(route.getsockname()[0])
    private_ranges = ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
    if not any(addr in ipaddress.ip_network(block) for block in private_ranges):
        raise RuntimeError("Connect to a private IPv4 LAN before starting LAN HTTPS.")
    prefix = subprocess.check_output([
        "powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
        f"(Get-NetIPAddress -AddressFamily IPv4 -IPAddress '{addr}').PrefixLength",
    ], text=True).strip()
    return ipaddress.IPv4Interface(f"{addr}/{int(prefix)}")


def provision(addr):
    STORE.mkdir(parents=True, exist_ok=True)
    account = subprocess.check_output(["whoami", "/user", "/fo", "csv", "/nh"], text=True)
    sid = next(csv.reader(account.splitlines()))[1]
    subprocess.run(["icacls", str(STORE), "/inheritance:r", "/grant:r",
                    f"*{sid}:(OI)(CI)F", "*S-1-5-18:(OI)(CI)F"], check=True, stdout=subprocess.DEVNULL)
    if CA.exists() != CA_KEY.exists():
        raise RuntimeError("Incomplete local CA. Restore the matching certificate and key before issuing.")
    with tempfile.TemporaryDirectory(dir=STORE) as tmp:
        temp = Path(tmp)
        config = temp / "openssl.cnf"
        config.write_text("[req]\ndistinguished_name=dn\n[dn]\n"
                          "[ca]\ndefault_ca=issuer\n[issuer]\ndatabase=index\ndefault_md=sha256\n",
                          encoding="ascii")

        def openssl(*args):
            subprocess.run(["openssl", *map(str, args)], cwd=temp, check=True,
                           env={**os.environ, "OPENSSL_CONF": str(config)})

        if not CA.exists():
            openssl("req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-256", "-noenc",
                    "-sha256", "-days", "1825", "-subj", "/CN=Inkling Studio LAN Development CA",
                    "-addext", "basicConstraints=critical,CA:TRUE,pathlen:0",
                    "-addext", "keyUsage=critical,keyCertSign,cRLSign",
                    "-keyout", "ca.key", "-out", "ca.pem")
            (temp / "ca.key").replace(CA_KEY)
            (temp / "ca.pem").replace(CA)
        crl_url = f"http://{addr}:8297/{CRL_NAME}"
        distribution = subprocess.run(["openssl", "x509", "-in", str(CERT), "-noout",
                                       "-ext", "crlDistributionPoints"], capture_output=True, text=True)
        if crl_url not in distribution.stdout or not KEY.exists() or subprocess.run(
            ["openssl", "verify", "-purpose", "sslserver", "-verify_ip", str(addr),
             "-attime", str(int(time.time()) + 30 * 86400), "-CAfile", str(CA), str(CERT)],
            capture_output=True,
        ).returncode:
            (temp / "extensions").write_text(
                "basicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature\n"
                f"extendedKeyUsage=serverAuth\nsubjectAltName=IP:{addr}\n"
                f"crlDistributionPoints=URI:{crl_url}\n", encoding="ascii")
            openssl("req", "-new", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-256", "-noenc",
                    "-subj", "/CN=Inkling Studio LAN", "-keyout", "server.key", "-out", "server.csr")
            openssl("x509", "-req", "-in", "server.csr", "-CA", CA, "-CAkey", CA_KEY,
                    "-set_serial", str(secrets.randbits(127) + 1), "-days", "90", "-sha256",
                    "-extfile", "extensions", "-out", "server.pem")
            (temp / "server.key").replace(KEY)
            (temp / "server.pem").replace(CERT)
        revoked = STORE / "revocations.txt"
        revoked.touch(exist_ok=True)
        (temp / "index").write_bytes(revoked.read_bytes())
        openssl("ca", "-gencrl", "-cert", CA, "-keyfile", CA_KEY, "-crldays", "120", "-out", "crl.pem")
        openssl("crl", "-in", "crl.pem", "-outform", "DER", "-out", "crl.der")
        public = ROOT / "gwc_assets" / "dist" / PUBLIC_NAME
        public.parent.mkdir(parents=True, exist_ok=True)
        public.with_name(CRL_NAME).write_bytes((temp / "crl.der").read_bytes())

    der = ssl.PEM_cert_to_DER_cert(CA.read_text(encoding="ascii"))
    public.write_bytes(der)
    print(f"Public CA: {public}\nSHA-256: {hashlib.sha256(der).hexdigest().upper()}")
    return public


def trust(public):
    thumbprint = hashlib.sha1(public.read_bytes(), usedforsecurity=False).hexdigest()
    if subprocess.run(["certutil", "-user", "-store", "Root", thumbprint], capture_output=True).returncode:
        subprocess.run(["certutil", "-user", "-addstore", "Root", str(public)], check=True)


def start(interface, mobile=False):
    trust(provision(interface.ip))
    # Both clients use Studio's HTTP listener for the public CA and its CRL.
    subprocess.run([sys.executable, str(ROOT / "launch.py"), "--no-browser"], cwd=ROOT, check=True)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}),
                                         urllib.request.HTTPSHandler(context=ssl.create_default_context()))
    if mobile:
        try:
            with opener.open("http://127.0.0.1:8299/", timeout=2) as setup:
                if setup.headers.get("X-Inkling-Remote") != "setup":
                    raise RuntimeError("Another application is using the Inkling Remote setup port.")
        except urllib.error.URLError:
            subprocess.run([sys.executable, str(ROOT / "remote" / "launch.py"), "--background"],
                           cwd=ROOT, check=True)
    url = f"https://{interface.ip}:{MOBILE_PORT if mobile else PORT}/"
    # The phone gateway answers its health check (signed in or not) with JSON.
    path, marker = ("gateway/health", b'"signed_in"') if mobile else ("v1/models", b"inkling-2-mini")

    def ready():
        try:
            with opener.open(url + path, timeout=2) as response:
                return marker in response.read(65536)
        except OSError:
            return False

    if not ready():
        logs = ROOT / "logs"
        logs.mkdir(exist_ok=True)
        with (logs / "lan-https.log").open("ab") as output:
            command = [sys.executable, "-u", str(Path(__file__).resolve()), "serve"]
            if mobile:
                command.append("--mobile")
            proc = subprocess.Popen(command,
                                    cwd=ROOT, stdin=subprocess.DEVNULL, stdout=output, stderr=output,
                                    creationflags=subprocess.CREATE_NO_WINDOW)
        for _ in range(30):
            if ready():
                break
            if proc.poll() is not None:
                raise RuntimeError(f"LAN HTTPS failed to start. See {logs / 'lan-https.log'}")
            time.sleep(0.3)
        else:
            raise RuntimeError(f"LAN HTTPS did not respond at {url}")
    print(f"Open {url} on your {'phone' if mobile else 'other laptop'}.")


async def copy_stream(reader, writer):
    while data := await reader.read(65536):
        writer.write(data)
        await writer.drain()


async def serve_mobile(interface, tls):
    import httpx
    import uvicorn
    from starlette.applications import Starlette
    from starlette.background import BackgroundTask
    from starlette.responses import Response, StreamingResponse
    from starlette.routing import Route, WebSocketRoute
    from websockets.asyncio.client import connect
    from websockets.exceptions import InvalidHandshake

    settings = Path(os.environ["APPDATA"]) / "Inkling Studio" / "remote-host.json"
    domain = json.loads(settings.read_text(encoding="utf-8"))["Domain"]
    lan_host = f"{interface.ip}:{MOBILE_PORT}"
    upstream = httpx.URL("http://127.0.0.1:8300")
    # One pooled client. Replies stream (no read timeout) so chat tokens reach
    # the phone as they are generated; bodies pass through still compressed.
    client = httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(10, read=None, write=60))
    request_limit = 32 * 1024 * 1024  # base64 image attachments
    forward_request = ("x-request-id", "cookie", "content-type", "accept", "accept-encoding", "range",
                       "if-none-match", "if-modified-since")
    keep = ("x-request-id", "content-type", "content-encoding", "content-length", "cache-control", "content-security-policy",
            "location", "set-cookie", "x-content-type-options", "referrer-policy", "x-frame-options",
            "etag", "last-modified", "vary", "retry-after", "accept-ranges", "content-range",
            "x-decoded-length")

    async def forward(request):
        if (ipaddress.ip_address(request.client.host) not in interface.network
                or request.headers.get("host") != lan_host):
            return Response(status_code=403)
        origin = request.headers.get("origin")
        if (request.method not in ("GET", "HEAD") or origin is not None) and origin != f"https://{lan_host}":
            return Response(status_code=403)
        headers = {"Host": domain}
        if origin:
            headers["Origin"] = f"https://{domain}"
        for key in forward_request:
            if key in request.headers:
                headers[key] = request.headers[key]
        # httpx would otherwise ask for gzip on the phone's behalf.
        headers.setdefault("accept-encoding", "identity")
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > request_limit:
                return Response(status_code=413)
            body.extend(chunk)
        url = upstream.copy_with(path=request.url.path, query=request.scope["query_string"])
        try:
            # Each phone supplies its own session cookie. The upstream address
            # is always the local gateway, even before the VPS is deployed.
            upstream_req = client.build_request(request.method, url, headers=headers, content=bytes(body))
            res = await client.send(upstream_req, stream=True)
        except httpx.RequestError:
            return Response('{"error":"gateway_offline"}', status_code=502, media_type="application/json")
        return StreamingResponse(res.aiter_raw(), status_code=res.status_code,
                                 headers={k: res.headers[k] for k in keep if k in res.headers},
                                 background=BackgroundTask(res.aclose))

    async def voice(socket):
        if (ipaddress.ip_address(socket.client.host) not in interface.network
                or socket.headers.get("host") != lan_host
                or socket.headers.get("origin") != f"https://{lan_host}"):
            await socket.close(code=1008)
            return
        try:
            # Send the configured virtual host, with transport pinned to loopback.
            async with connect(f"ws://{domain}{socket.url.path}", host="127.0.0.1", port=8300,
                               proxy=None, origin=f"https://{domain}",
                               additional_headers={"Cookie": socket.headers.get("cookie", "")},
                               max_size=4 * 1024 * 1024) as peer:
                await socket.accept()

                async def from_phone():
                    while True:
                        message = await socket.receive()
                        if message["type"] == "websocket.disconnect":
                            return
                        data = message.get("bytes")
                        await peer.send(data if data is not None else message["text"])

                async def to_phone():
                    async for data in peer:
                        if isinstance(data, bytes):
                            await socket.send_bytes(data)
                        else:
                            await socket.send_text(data)

                tasks = [asyncio.create_task(from_phone()), asyncio.create_task(to_phone())]
                try:
                    await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
                if socket.client_state.name != "DISCONNECTED":
                    await socket.close()
        except (InvalidHandshake, OSError):
            await socket.close(code=1008)

    routes = [WebSocketRoute(path, voice) for path in ("/api/voice/wake", "/api/voice/stt/realtime")]
    app = Starlette(routes=[*routes, Route("/{path:path}", forward, methods=["GET", "HEAD", "POST", "PUT", "DELETE"])])
    app.add_middleware(RequestDiagnostics, component="lan_https")
    config = uvicorn.Config(app, host=str(interface.ip), port=MOBILE_PORT, proxy_headers=False,
                            ws="websockets-sansio", ws_max_size=4 * 1024 * 1024,
                            access_log=False, ssl_certfile=str(CERT), ssl_keyfile=str(KEY),
                            ssl_context_factory=lambda _config, _default: tls)
    await uvicorn.Server(config).serve()


async def serve(interface, mobile=False):
    # Forward decrypted bytes unchanged so HTTP Origin/Host, SSE and WebSocket
    # upgrades reach the same backend and its existing security checks.
    def load_context():
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls.minimum_version = ssl.TLSVersion.TLSv1_2
        tls.set_alpn_protocols(["http/1.1"])
        tls.load_cert_chain(CERT, KEY)
        return tls

    context = active = load_context()
    last_update = CERT.stat().st_mtime_ns

    def select_cert(connection, _name, _context):
        nonlocal active, last_update
        stamp = CERT.stat().st_mtime_ns
        if stamp != last_update:
            active = load_context()
            last_update = stamp
        connection.context = active

    context.sni_callback = select_cert
    if mobile:
        await serve_mobile(interface, context)
        return

    async def connection(reader, writer):
        upstream = None
        tasks = []
        try:
            if ipaddress.ip_address(writer.get_extra_info("peername")[0]) not in interface.network:
                return
            remote, upstream = await asyncio.open_connection("127.0.0.1", 8297)
            tasks = [asyncio.create_task(copy_stream(reader, upstream)),
                     asyncio.create_task(copy_stream(remote, writer))]
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        except OSError as exc:
            record("WARNING", "lan_https", "upstream.failed", "TLS relay could not communicate with the backend.", error=exc)
        finally:
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            if upstream:
                upstream.close()
            writer.close()

    async with await asyncio.start_server(connection, str(interface.ip), PORT, ssl=context,
                                          ssl_handshake_timeout=10, ssl_shutdown_timeout=4) as server:
        print(f"Studio LAN HTTPS: https://{interface.ip}:{PORT}/", flush=True)
        await server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("setup", "serve", "start"))
    parser.add_argument("--mobile", action="store_true", help="serve the Inkling Remote Android client")
    args = parser.parse_args()
    interface = lan_interface()
    if args.action == "setup":
        trust(provision(interface.ip))
    elif args.action == "start":
        start(interface, args.mobile)
    else:
        asyncio.run(serve(interface, args.mobile))


if __name__ == "__main__":
    run_cli("lan_https", main)
