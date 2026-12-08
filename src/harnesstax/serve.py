"""The dashboard at a link, so that a terminal shows something to click.

A small server sends the dashboard at http://127.0.0.1:4829/, on this computer only; any other address on it leads
there, such as an older link with a secret in it. It runs in the background, sends the newest dashboard at every
visit, and stops after an hour without one; the next `harnesstax all` starts it again. It takes port 4829 whenever
that is free, so that the link stays the same from run to run; else the port it had last time, else any free one.

Web pages open in a browser cannot read the dashboard: the server answers only requests addressed to 127.0.0.1. A
page that points a name of its own at 127.0.0.1 ("DNS rebinding") sends that name instead. Nor is the name localhost
enough: a browser tries it at ::1 first, where another user's server can send a page, then stop, so that the page's
next request for localhost reaches this server. A request for localhost (or [::1]) gets the same address at 127.0.0.1
instead, which a page that came from elsewhere cannot read. Nor may a page show the dashboard in a frame. On Linux,
other people on the computer cannot read it either while it runs: the server answers only connections of the user it
runs as, which the kernel's table of sockets names (your browser, or the process of the SSH server that brings in your
tunnel). While no server runs, another user's program may answer at the address: every answer has the browser clear
what the address stored, so that a script such a page left behind reads one answer at most. On macOS and Windows,
anyone logged in to the computer at the same time could open the link.

One server runs at a time: it holds a lock for as long as it runs, so that two `harnesstax all` at once start one
server, not two. It marks its answers with a header, so that a run knows the server on the port is this one, not
another program that happens to answer there; on Linux, the server must also run as you."""

from __future__ import annotations

import getpass
import http.client
import http.server
import json
import os
import re
import shlex
import socket
import struct
import sys
import time
import urllib.parse
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, NamedTuple

from .prices import home, private_home

try:
    import fcntl
except ImportError:  # Windows: no flock
    fcntl = None

PORT = 4829  # tried first, so that the link stays the same: "HTAX" on a phone's keypad; another port when it is taken
IDLE = 3600.0  # seconds without a visit, after which the server stops
WAIT = 2.0  # seconds to wait for a server just started to answer
LOCK_WAIT = 1.0  # seconds a server just started waits for the lock of one that is stopping
MARK = "X-HarnessTax"  # the header that marks the server's answers
# A Host header naming this computer: 127.0.0.1, which the server answers, or another name for it, which it sends there.
# Through an SSH tunnel, the port is the one on your own computer, which may be another.
_HOST = re.compile(r"(127\.0\.0\.1|localhost|\[::1\])(:[0-9]+)?", re.IGNORECASE)


class Link(NamedTuple):
    """The dashboard's link, and the port the last link had when this one's differs (else None)."""
    url: str
    was: int | None = None


def page() -> Path:
    """The dashboard the link shows: the one `harnesstax all` writes unless told to write it elsewhere (--out)."""
    return home() / "dashboard.html"


def link(start: Callable[[], None]) -> Link | None:
    """The dashboard's link: the running server's or, when none answers, that of one `start` starts in the
    background. None when no server answers in time."""
    before = _load()
    if _answers(before):
        return Link(_url(before))
    start()
    deadline = time.monotonic() + WAIT
    while time.monotonic() < deadline:
        time.sleep(0.05)
        state = _load()
        if _answers(state):
            was = before.get("port")
            return Link(_url(state), was if was and was != state["port"] else None)
    return None


def describe(file: Path, url: str | None, was: int | None = None, again: str = "harnesstax all",
             remote: str = "") -> list[str]:
    """Where to open the dashboard, for the end of the overview, which prints these lines whole: its link, if any
    (with the port the last link had, when it changed, and `again`, the command that brings a stopped link back),
    and its file. On a computer reached over SSH, the command that brings the link to your own computer. When the
    session may be read on a phone (`remote` is "phone"), which can open neither, first the computer they open on;
    in the cloud ("cloud"), that no browser can reach the dashboard."""
    if remote == "cloud":
        return ["This session runs in the cloud, where no browser can reach the dashboard.", f"File: {file}"]
    lines = [f"These open on {socket.gethostname()}, where this session runs, not on a phone."] if remote else []
    if url:
        lines.append(f"Link: {url}")  # the link alone on its line, so that it can be clicked and copied
        if was:
            lines.append(f"The port changed: the last link used {was}.")
        lines.append(f"It stops an hour after the last visit; {again} brings it back.")
    lines.append(f"File: {file}")
    if url and os.environ.get("SSH_CONNECTION"):
        lines += _tunnel(urllib.parse.urlsplit(url).port)
    return lines


def _tunnel(port: int | None) -> list[str]:
    """The command that brings the link's port from your own computer to this one over SSH, to this computer's
    address as SSH_CONNECTION gives it ("client address, client port, server address, server port"). VS Code
    forwards ports by itself, but not one that was already listening when its window connected, as the port of a
    server that `harnesstax all` reuses is. ExitOnForwardFailure makes ssh stop and say so when the port is taken
    on your computer, rather than wait connected with no link to show."""
    fields = os.environ.get("SSH_CONNECTION", "").split()
    if port is None or len(fields) < 4:
        return []
    try:
        user = getpass.getuser() + "@"
    except Exception:  # no user name to be found: ssh then uses yours
        user = ""
    command = ["ssh", "-N", "-o", "ExitOnForwardFailure=yes", "-L", f"127.0.0.1:{port}:127.0.0.1:{port}"]
    command += ["-p", fields[3]] if fields[3] != "22" else []
    command.append(user + fields[2])
    return ["To open the link on your own computer, run this there:",
            "  " + " ".join(shlex.quote(word) for word in command),
            "(If that address doesn't reach this machine from yours,",
            "use the name you usually ssh to.)"]


def run(idle: float = IDLE) -> int:
    """`harnesstax serve`: send the dashboard until `idle` seconds pass without a visit."""
    with _alone() as alone:
        state = _load()
        if not alone or _answers(state):  # another server runs, or is starting
            return 0
        server = _bind([PORT, state.get("port"), 0])  # 0: any free port
        if server is None:
            return 1
        _save({"port": server.server_port, "pid": os.getpid()})
        server.timeout = min(idle, 60.0)
        try:
            while time.monotonic() - server.visited < idle:
                server.handle_request()
        finally:
            server.server_close()
    return 0


def _bind(ports: list) -> _Server | None:
    """A server on the first of `ports` that is free; None when none is."""
    for port in dict.fromkeys(p for p in ports if isinstance(p, int)):  # each port once, in order; None is no port
        try:
            return _Server(("127.0.0.1", port), _Page)
        except OSError:
            continue
    return None


@contextmanager
def _alone():
    """Hold the server's lock while the server runs; give False, at once, when another server holds it. A server
    that is stopping still holds it for a moment, so a server just started waits up to LOCK_WAIT seconds for it,
    unless the lock's holder answers. (Windows has no flock: there, only the check in `run` keeps a second server
    from starting.)"""
    if fcntl is None:
        yield True
        return
    path = private_home() / "server.lock"
    with open(path, "a") as f:
        deadline = time.monotonic() + LOCK_WAIT
        while True:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:  # held by another server
                if time.monotonic() > deadline or _answers(_load()):
                    yield False
                    return
                time.sleep(0.05)
        yield True  # the lock goes with the file, when the server stops


class _Server(http.server.ThreadingHTTPServer):
    """The server. It notes when the dashboard was last visited (`visited`: `run` stops it after IDLE seconds
    without a visit), and the user whose connections alone it answers (`owner`)."""

    daemon_threads = True
    allow_reuse_address = sys.platform != "win32"  # Windows would let a second server take the same port

    def __init__(self, *args) -> None:
        super().__init__(*args)
        self.visited = time.monotonic()
        self.owner = _owner(self.server_address)  # the user whose connections alone it answers; None: anyone's


def _html(*paragraphs: str) -> bytes:
    """A page of a few paragraphs, in the browser's own light or dark colors."""
    return ("<!doctype html><html lang=en><meta charset=utf-8>"
            "<meta name=viewport content='width=device-width, initial-scale=1'><title>HarnessTax</title>"
            "<style>:root{color-scheme:light dark}body{font:16px/1.5 system-ui,sans-serif;max-width:34em;"
            "margin:3em auto;padding:0 16px}</style><h1>HarnessTax</h1>"
            + "".join(f"<p>{p}</p>" for p in paragraphs)).encode()


# What a request the server refuses gets, and what the dashboard's address gets when there is no dashboard, instead
# of Python's bare "Error response" page.
ELSEWHERE = _html("This HarnessTax server shows its dashboard only at an address that starts with http://127.0.0.1.",
                  "Run <code>harnesstax all</code> (or <code>/ht all</code> in your agent) and open the link it "
                  "prints.")
NOT_YOURS = _html("This HarnessTax server shows its dashboard only to the user who started it, not to another user "
                  "of this host.",
                  "Run <code>harnesstax all</code> (or <code>/ht all</code> in your agent) for a link of your own.")
GONE = _html("This HarnessTax server has no dashboard to show: its file is gone.",
             "Run <code>harnesstax all</code> (or <code>/ht all</code> in your agent) to write it again.")


class _Page(http.server.BaseHTTPRequestHandler):
    """The dashboard at /, the way there from any other address, and an empty icon; the way to 127.0.0.1 from
    another name of this computer; a page that says no to a request addressed to another name, or (on Linux) from
    another user."""

    def version_string(self) -> str:  # the Server header, which by default also names Python's version
        return "HarnessTax"

    error_message_format = "<!doctype html><title>HarnessTax</title><p>HarnessTax: %(code)d %(message)s</p>"

    def do_GET(self) -> None:
        self._answer(body=True)

    def do_HEAD(self) -> None:
        self._answer(body=False)

    def _answer(self, body: bool) -> None:
        """Answer a request, with its content unless not `body` (a HEAD request asks only for the headers)."""
        refused = self._refused()
        if refused:
            self._send(403, refused, body)
            return
        name, port = _HOST.fullmatch(self.headers["Host"]).groups()
        path = urllib.parse.urlsplit(self.path).path
        if name != "127.0.0.1":  # localhost or [::1]: the same address at 127.0.0.1 (see the module's docstring)
            target = self.path if self.path.startswith("/") else "/"
            self._send(302, b"", body, location=f"http://127.0.0.1{port or ''}{target}")
        elif path == "/favicon.ico":  # every browser asks for it: no icon, and no error
            self._send(204, b"", body)
        elif path != "/":  # any other address, such as an older link, which had a secret in it (/<secret>/)
            self._send(302, b"", body, location="/")
        else:
            try:
                data = page().read_bytes()
            except OSError:
                self._send(404, GONE, body)
                return
            self.server.visited = time.monotonic()
            self._send(200, data, body)

    def _refused(self) -> bytes | None:
        """The page for a request the server doesn't answer: one that names another host than this computer, as a
        web page that points a name of its own at 127.0.0.1 does, or one from another user, where the server knows
        who its user is (`_owner`). None for any other request."""
        if not _HOST.fullmatch(self.headers.get("Host") or ""):
            return ELSEWHERE
        owner = self.server.owner
        if owner is not None and _uid(self.client_address, self.server.server_address) != owner:
            return NOT_YOURS
        return None

    def _send(self, status: int, data: bytes, body: bool, location: str | None = None) -> None:
        """Send an answer: its status, the headers every answer carries, and `data` if `body`."""
        self.send_response(status)
        self.send_header(MARK, "1")
        if location:
            self.send_header("Location", location)
        if data:
            self.send_header("Content-Type", "text/html; charset=utf-8")
        if status != 204:  # a response with no content says nothing of its length
            self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")  # the sites that links on the page open don't learn it
        self.send_header("X-Content-Type-Options", "nosniff")
        # No other page may show it in a frame: browsers of now read the second header, older ones the first.
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
        # While no server runs, another user's program may answer at this address, and a page it sends may leave a
        # script in the browser that reads what the address sends later (a service worker). The dashboard keeps
        # nothing in the browser, so every answer has the browser clear what the address stored: such a script then
        # reads one answer at most.
        self.send_header("Clear-Site-Data", '"storage"')
        self.end_headers()
        if body and data:
            self.wfile.write(data)

    def log_message(self, *args) -> None:  # nobody reads the server's output
        pass


def _owner(address: tuple) -> int | None:
    """The user whose connections alone the server at `address` answers: on Linux, the user it runs as, when the
    kernel's table of sockets shows the server's own socket as that user's. None (it answers every connection) on
    other systems, where the table can't be read or doesn't show the server's socket, and on WSL, where a browser on
    Windows connects through WSL's own relay rather than as you."""
    if sys.platform != "linux" or "microsoft" in os.uname().release.lower():
        return None
    uid = os.getuid()
    return uid if _uid(address, ("0.0.0.0", 0)) == uid else None


def _uid(local: tuple, remote: tuple) -> int | None:
    """The user of the TCP socket at `local` (an IPv4 address and port) connected to `remote`, in the kernel's table
    of sockets (Linux): /proc/net/tcp, or /proc/net/tcp6 for an IPv6 socket connected to an IPv4 address. None when
    the table doesn't show that socket."""
    for table, prefix in (("tcp", ""), ("tcp6", "::ffff:")):  # an IPv6 socket sees 127.0.0.1 as ::ffff:127.0.0.1
        try:
            want = [_hex(prefix + host, port) for host, port in (local[:2], remote[:2])]
            with open(f"/proc/net/{table}") as rows:
                for row in rows:
                    fields = row.split()  # number, local address, remote address, state, queues, timer, retries, uid
                    if fields[1:3] == want and len(fields) > 7:
                        return int(fields[7])
        except (OSError, ValueError):
            continue
    return None


def _hex(host: str, port: int) -> str:
    """An address as the kernel's table of sockets writes it: the host in hex, 32 bits at a time, each in this
    machine's byte order, then the port."""
    packed = socket.inet_pton(socket.AF_INET6 if ":" in host else socket.AF_INET, host)
    return "".join(f"{word:08X}" for word in struct.unpack(f"={len(packed) // 4}I", packed)) + f":{port:04X}"


def _url(state: dict) -> str:
    """The dashboard's address, on the port of the server `state` describes: at 127.0.0.1, which names one address
    only, where localhost names two (see the module's docstring)."""
    return f"http://127.0.0.1:{state['port']}/"


def _answers(state: dict) -> bool:
    """Whether the server `state` describes is running, and is yours: it sends the dashboard at its address, marked
    as this server's, and (`_yours`) runs as you. Another program on the port may answer anything, even there, and
    mark its answers too; a server of an older version, whose address had a secret in it, answers there that it
    doesn't know the address."""
    if not state.get("port"):
        return False
    connection = http.client.HTTPConnection("127.0.0.1", state["port"], timeout=0.5)  # straight there: no proxy
    try:
        connection.connect()
        if not _yours(connection.sock):  # before the request: once answered, the server's end names no user
            return False
        connection.request("HEAD", "/")
        response = connection.getresponse()
        return response.status == 200 and response.getheader(MARK) == "1"
    except (OSError, ValueError, http.client.HTTPException):
        return False
    finally:
        connection.close()


def _yours(connection: socket.socket) -> bool:
    """Whether the program at the other end of a connection runs as you. On Linux, the kernel's table of sockets
    names the user of each end; the program's end has the user of the socket it listens on. Elsewhere, and where the
    table doesn't show even your own end, nothing tells, and the answer is yes: there, the server does not check its
    users either (`_owner`)."""
    if sys.platform != "linux":
        return True
    mine, theirs = connection.getsockname()[:2], connection.getpeername()[:2]
    if _uid(mine, theirs) != os.getuid():
        return True
    return _uid(theirs, mine) == os.getuid()


def _path() -> Path:
    """Where the server keeps its state: its port and process."""
    return home() / "server.json"


def _load() -> dict:
    """The server's port and process. (An older version also kept a secret there, which nothing reads now.)"""
    try:
        state = json.loads(_path().read_text())
    except (OSError, ValueError):
        return {}
    return state if isinstance(state, dict) else {}


def _save(state: dict) -> None:
    """Save the state where only you can read it, in one step."""
    path = _path()
    private_home()
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    with os.fdopen(os.open(part, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
        json.dump(state, f)
    os.replace(part, path)
