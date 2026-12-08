"""The dashboard's link: a server on this computer only, at http://127.0.0.1:PORT/, that sends the newest dashboard,
and only to the user who started it."""

import http.client
import http.server
import os
import socket
import sys
import threading
import types
import urllib.error
import urllib.request

import pytest

from harnesstax import serve

OPEN = urllib.request.build_opener(urllib.request.ProxyHandler({})).open


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):  # let the test see the redirect itself
        return None


OPEN_ONCE = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect()).open

# Where the server knows whose each connection is (serve._owner): Linux, but not WSL
LINUX = sys.platform == "linux" and "microsoft" not in os.uname().release.lower()
OLD = "Xq3vB1kz9_mR2wPa"  # the secret in a link of an older version: http://localhost:4829/<secret>/


@pytest.fixture
def page(monkeypatch):
    monkeypatch.setattr(serve, "PORT", 0)  # any free port: the tests must not depend on one
    path = serve.page()
    path.parent.mkdir(parents=True)
    path.write_text("<p>first</p>")
    return path


@pytest.fixture
def servers():
    """Start servers in threads, as `harnesstax all` starts one in the background; wait for them to stop."""
    started = []

    def start(idle=1.0):
        started.append(threading.Thread(target=serve.run, kwargs={"idle": idle}, daemon=True))
        started[-1].start()

    yield start
    for thread in started:
        thread.join(5)


@pytest.fixture
def server(page):
    """A server in a thread, for the requests that neither a browser on this computer nor `link` makes."""
    server = serve._bind([0])
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()
    thread.join(5)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _get(url):
    """The status, headers and body of a GET, whatever the status."""
    try:
        with OPEN_ONCE(url) as response:
            return response.status, response.headers, response.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read()


def _ask(port, path="/", host="127.0.0.1"):
    """The status, headers and body of a GET to the server on `port`, with `host` as its Host header (None: none)."""
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.putrequest("GET", path, skip_host=True)
        if host is not None:
            connection.putheader("Host", host)
        connection.endheaders()
        response = connection.getresponse()
        return response.status, response.headers, response.read()
    finally:
        connection.close()


def _guarded(headers) -> bool:
    """Whether an answer carries the server's mark, and the headers that keep the dashboard to its user: not kept by
    the browser, not shown in a frame by another page, and not named to the sites its links open."""
    return (headers[serve.MARK] == "1" and headers["Cache-Control"] == "no-store"
            and headers["Referrer-Policy"] == "no-referrer" and headers["X-Content-Type-Options"] == "nosniff"
            and headers["X-Frame-Options"] == "DENY"
            and headers["Content-Security-Policy"] == "frame-ancestors 'none'"
            and headers["Clear-Site-Data"] == '"storage"')  # a script another user's page left behind goes


def test_the_link_is_the_server_itself_and_sends_the_newest_dashboard(page, servers):
    link = serve.link(servers)
    assert link == (f"http://127.0.0.1:{serve._load()['port']}/", None)
    with OPEN(link.url) as response:
        assert response.read() == b"<p>first</p>" and _guarded(response.headers)
    page.write_text("<p>again</p>")
    assert OPEN(link.url).read() == b"<p>again</p>"
    assert serve.link(servers) == link  # the next run finds the server running
    assert sorted(serve._load()) == ["pid", "port"]  # no secret
    assert serve._path().stat().st_mode & 0o777 == 0o600


def test_every_other_address_leads_to_the_dashboard(page, servers):
    url = serve.link(servers).url
    # an older link, with its secret (and without its last slash), or any other address
    for other in (f"{OLD}/", OLD, f"{OLD}/index.html", "index.html", "guess/", "a/b?c=d", "favicon.ico/"):
        status, headers, body = _get(url + other)
        assert (status, headers["Location"], body) == (302, "/", b"") and _guarded(headers), other
        assert OPEN(url + other).read() == b"<p>first</p>"  # where a browser goes on its own
    status, headers, _ = _get(url + "favicon.ico")  # browsers ask for it: no icon, and no error
    assert status == 204 and _guarded(headers)
    page.unlink()  # the right address, but the dashboard's file is gone
    status, headers, body = _get(url)
    assert status == 404 and b"its file is gone" in body and _guarded(headers)


# Through an SSH tunnel, the port in the Host header is the one on your own computer, which may be another
@pytest.mark.parametrize("host", ["127.0.0.1", "127.0.0.1:4829", "127.0.0.1:51234"])
def test_a_request_addressed_to_127_0_0_1_is_answered_whatever_its_port(server, host):
    status, headers, body = _ask(server.server_port, "/", host)
    assert status == 200 and body == b"<p>first</p>" and _guarded(headers)


# A browser tries localhost at ::1 first, where another user's server can send a page and stop: the page's next request
# for localhost then comes here. It gets the same address at 127.0.0.1, which that page cannot read; you get there.
@pytest.mark.parametrize("host, there", [("localhost", "http://127.0.0.1"), ("localhost:4829", "http://127.0.0.1:4829"),
                                         ("LOCALHOST:51234", "http://127.0.0.1:51234"),
                                         ("[::1]:4829", "http://127.0.0.1:4829")])
def test_a_request_for_localhost_is_sent_to_the_same_address_at_127_0_0_1(server, host, there):
    for path in ("/", f"/{OLD}/", "/favicon.ico", "/a?b=c"):
        status, headers, body = _ask(server.server_port, path, host)
        assert (status, headers["Location"], body) == (302, there + path, b"") and _guarded(headers), path


# A web page that points a name of its own at 127.0.0.1 (DNS rebinding) sends that name in the Host header
@pytest.mark.parametrize("host", ["evil.example", "evil.example:4829", "localhost.evil.example:4829",
                                  "127.0.0.1.nip.io:4829", "0.0.0.0:4829", "localhost:", "", None])
def test_a_request_addressed_to_another_name_is_refused(server, host):
    for path in ("/", f"/{OLD}/", "/favicon.ico"):
        status, headers, body = _ask(server.server_port, path, host)
        assert status == 403 and _guarded(headers), (host, path)
        assert b"only at an address that starts with http://127.0.0.1." in body and b"first" not in body


@pytest.mark.skipif(not LINUX, reason="the server knows whose each connection is on Linux only")
def test_on_linux_a_connection_from_another_user_is_refused(server):
    assert server.owner == os.getuid()  # the check applies
    server.owner = os.getuid() + 1  # as if the server, and the dashboard, were another user's
    for path in ("/", f"/{OLD}/", "/favicon.ico"):
        status, headers, body = _ask(server.server_port, path)
        assert status == 403 and _guarded(headers) and b"first" not in body, path
        assert b"only to the user who started it, not to another user" in body
    assert not serve._answers({"port": server.server_port})  # nor is it taken for a server of yours
    server.owner = os.getuid()
    assert _ask(server.server_port)[:1] == (200,)


@pytest.mark.skipif(not LINUX, reason="the kernel's table of sockets is Linux's")
def test_on_linux_the_kernel_names_the_user_of_each_connection():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        address = listener.getsockname()
        assert serve._uid(address, ("0.0.0.0", 0)) == os.getuid()  # the listening socket
        with socket.create_connection(address) as client:
            accepted, peer = listener.accept()
            with accepted:
                assert peer == client.getsockname() and serve._uid(peer, address) == os.getuid()
        assert serve._uid(("127.0.0.1", _free_port()), address) is None  # no such connection


@pytest.mark.skipif(not LINUX, reason="the kernel's table of sockets is Linux's")
def test_on_linux_a_program_that_reaches_the_server_over_ipv6_is_named_too():
    # through an IPv6 socket, 127.0.0.1 is ::ffff:127.0.0.1, and the socket is in /proc/net/tcp6, not /proc/net/tcp
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        address = listener.getsockname()
        try:
            client = socket.socket(socket.AF_INET6)
        except OSError:
            pytest.skip("no IPv6 on this computer")
        with client:
            try:
                client.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
                client.connect(("::ffff:127.0.0.1", address[1]))
            except OSError:
                pytest.skip("no IPv6 socket reaches IPv4 addresses on this computer")
            accepted, peer = listener.accept()
            with accepted:
                assert serve._uid(peer, address) == os.getuid()


@pytest.mark.skipif(sys.platform == "win32", reason="os.uname")
@pytest.mark.parametrize("platform, release, shown, applies", [
    ("linux", "6.8.0-1018-aws", True, True),
    ("linux", "6.8.0-1018-aws", False, False),  # the table can't be read, or doesn't show the server's own socket
    ("linux", "5.15.167.4-microsoft-standard-WSL2", True, False),  # a browser on Windows comes through WSL's relay
    ("linux", "4.4.0-19041-Microsoft", True, False),  # WSL 1
    ("darwin", "24.6.0", True, False),
])
def test_the_user_check_applies_on_linux_where_the_table_shows_the_servers_own_socket(
        monkeypatch, platform, release, shown, applies):
    monkeypatch.setattr(serve.sys, "platform", platform)
    monkeypatch.setattr(serve.os, "uname", lambda: types.SimpleNamespace(release=release))
    monkeypatch.setattr(serve, "_uid", lambda local, remote: os.getuid() if shown else None)
    assert serve._owner(("127.0.0.1", 4829)) == (os.getuid() if applies else None)


def test_no_link_when_no_server_answers(page, monkeypatch):
    monkeypatch.setattr(serve, "WAIT", 0.2)
    assert serve.link(lambda: None) is None


class _Anything(http.server.BaseHTTPRequestHandler):  # answers 200 at every address, like many a dev server
    def do_HEAD(self):
        self.send_response(200)
        self.end_headers()

    def log_message(self, *args):
        pass


class _Older(_Anything):  # this server as an older version was: the dashboard only at an address with a secret
    def do_HEAD(self):
        self.send_response(200 if self.path == f"/{OLD}/" else 404)
        self.send_header(serve.MARK, "1")
        self.end_headers()


@pytest.mark.parametrize("handler", [_Anything, _Older])
def test_another_program_on_the_port_is_not_taken_for_the_server(page, servers, handler):
    other = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=other.serve_forever, daemon=True).start()
    try:
        state = {"token": OLD, "port": other.server_port, "pid": 1}  # an older version's state, with its secret
        serve._save(state)
        assert not serve._answers(state)
        link = serve.link(servers)  # starts a server of its own, on another port
        assert link and link.url != f"http://127.0.0.1:{other.server_port}/"
        assert OPEN(link.url).read() == b"<p>first</p>"
        assert "token" not in serve._load()  # the older version's secret is gone
    finally:
        other.shutdown()
        other.server_close()


class _Marked(_Anything):  # marks its answers as this server's
    def do_HEAD(self):
        self.send_response(200)
        self.send_header(serve.MARK, "1")
        self.end_headers()


@pytest.mark.skipif(not LINUX, reason="the kernel's table of sockets is Linux's")
def test_another_users_program_on_the_port_is_not_taken_for_the_server_even_if_it_marks_its_answers(
        page, servers, monkeypatch):
    other = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Marked)
    threading.Thread(target=other.serve_forever, daemon=True).start()
    try:
        state = {"port": other.server_port, "pid": 1}
        assert serve._answers(state)  # a program of yours: nothing tells it from the server
        uid = serve._uid

        def theirs(local, remote):  # the kernel's table, as if another user ran that program
            found = uid(local, remote)
            return found + 1 if found is not None and local[1] == other.server_port else found
        monkeypatch.setattr(serve, "_uid", theirs)
        assert not serve._answers(state)
        serve._save(state)
        link = serve.link(servers)  # starts a server of its own, on another port
        assert link and link.url != f"http://127.0.0.1:{other.server_port}/"
        assert OPEN(link.url).read() == b"<p>first</p>"
    finally:
        other.shutdown()
        other.server_close()


@pytest.mark.skipif(sys.platform == "win32", reason="os.getuid")
@pytest.mark.parametrize("platform, mine, theirs, yours", [
    ("linux", "me", "me", True),
    ("linux", "me", "another", False),
    ("linux", "me", None, False),  # the table shows your end of the connection, not the other
    ("linux", None, None, True),  # it can't be read: nothing tells, as on WSL 1
    ("darwin", None, None, True),  # no such table
])
def test_the_server_on_the_port_is_yours_where_the_kernel_says_so(monkeypatch, platform, mine, theirs, yours):
    users = {"me": os.getuid(), "another": os.getuid() + 1, None: None}
    connection = types.SimpleNamespace(getsockname=lambda: ("127.0.0.1", 50000),
                                       getpeername=lambda: ("127.0.0.1", 4829))
    monkeypatch.setattr(serve.sys, "platform", platform)
    monkeypatch.setattr(serve, "_uid", lambda local, remote: users[mine if local[1] == 50000 else theirs])
    assert serve._yours(connection) == yours


def test_a_server_takes_4829_first_then_its_last_port_then_any(page, monkeypatch, servers):
    usual, last = _free_port(), _free_port()
    monkeypatch.setattr(serve, "PORT", usual)
    serve._save({"port": last})  # the last server's: it has stopped
    link = serve.link(servers)  # the usual port is free again: the link goes back to it, and says so
    assert link == (f"http://127.0.0.1:{usual}/", last)
    assert serve.link(servers).was is None  # the same port as the last run's
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", last))
        taken.listen()
        server = serve._bind([usual, last, 0])  # the usual port is the running server's, the last one taken too
        assert server.server_port not in (usual, last)
        server.server_close()


def test_two_runs_at_once_start_one_server(page, monkeypatch, servers):
    bound = []
    bind = serve._bind
    monkeypatch.setattr(serve, "_bind", lambda ports: bound.append(1) or bind(ports))
    links = []
    runs = [threading.Thread(target=lambda: links.append(serve.link(servers))) for _ in range(3)]
    for run in runs:
        run.start()
    for run in runs:
        run.join(10)
    assert len(links) == 3 and links[0] and len({link.url for link in links}) == 1
    assert len(bound) == 1


def test_the_link_says_when_it_stops_and_when_its_port_changed(monkeypatch, tmp_path):
    monkeypatch.delenv("SSH_CONNECTION", raising=False)
    file = tmp_path / "dashboard.html"
    assert serve.describe(file, "http://127.0.0.1:4829/", 40143, "/ht all") == [
        "Link: http://127.0.0.1:4829/",
        "The port changed: the last link used 40143.",
        "It stops an hour after the last visit; /ht all brings it back.",
        f"File: {file}",
    ]
    assert serve.describe(file, None) == [f"File: {file}"]  # no server: the file alone


@pytest.mark.parametrize("env, command", [
    ({}, None),
    ({"SSH_CONNECTION": "203.0.113.5 50000 192.0.2.10 22"},
     "ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:4829:127.0.0.1:4829 alice@192.0.2.10"),
    ({"SSH_CONNECTION": "203.0.113.5 50000 192.0.2.10 2222"},
     "ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:4829:127.0.0.1:4829 -p 2222 alice@192.0.2.10"),
    # VS Code forwards ports by itself, but not one that was listening before its window connected
    ({"SSH_CONNECTION": "203.0.113.5 50000 192.0.2.10 22", "TERM_PROGRAM": "vscode"},
     "ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:4829:127.0.0.1:4829 alice@192.0.2.10"),
])
def test_over_ssh_the_overview_says_how_to_reach_the_link(monkeypatch, tmp_path, env, command):
    for key in ("SSH_CONNECTION", "TERM_PROGRAM"):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(serve.getpass, "getuser", lambda: "alice")
    file = tmp_path / "dashboard.html"
    lines = serve.describe(file, "http://127.0.0.1:4829/")
    assert lines[0] == "Link: http://127.0.0.1:4829/" and f"File: {file}" in lines
    tunnel = lines[lines.index(f"File: {file}") + 1:]
    assert tunnel == ([] if command is None else [
        "To open the link on your own computer, run this there:",
        f"  {command}",
        "(If that address doesn't reach this machine from yours,",
        "use the name you usually ssh to.)",
    ])
    assert serve.describe(file, None) == [f"File: {file}"]  # no link, nothing to forward


def test_with_remote_control_it_names_the_computer_and_in_the_cloud_gives_no_link(monkeypatch, tmp_path):
    monkeypatch.setenv("SSH_CONNECTION", "203.0.113.5 50000 192.0.2.10 22")
    monkeypatch.setattr(serve.socket, "gethostname", lambda: "studio")
    file = tmp_path / "dashboard.html"
    monkeypatch.setattr(serve.getpass, "getuser", lambda: "alice")
    lines = serve.describe(file, "http://127.0.0.1:4829/", remote="phone")
    assert lines[:2] == ["These open on studio, where this session runs, not on a phone.",
                         "Link: http://127.0.0.1:4829/"]
    assert "  ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:4829:127.0.0.1:4829 alice@192.0.2.10" in lines
    assert serve.describe(file, None, remote="cloud") == [
        "This session runs in the cloud, where no browser can reach the dashboard.", f"File: {file}"]
