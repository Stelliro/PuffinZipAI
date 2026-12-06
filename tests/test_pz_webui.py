"""The page in the browser (``puffinzip web``): its server, tested the way a browser talks to it."""
from __future__ import annotations

import http.client
import json
import os
import threading
import time
from urllib.parse import quote

import pytest

import puffinzip
from puffinzip import codec, presets, recipe, webui

from pz_samples import noise, records, text

FAST = puffinzip.HAVE_NUMBA
SMALL = 20000 if FAST else 400              # (the plain-Python kernel codes about a kilobyte per second)


class Client:
    """A browser, more or less: one that knows the secret unless told otherwise."""

    def __init__(self, server, app):
        self.server = server
        self.app = app
        self.port = server.server_address[1]

    def request(self, method, path, body=None, headers=None, token=True, host=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        try:
            head = dict(headers or {})
            if token:
                head.setdefault("X-PuffinZip-Token", self.app.token)
            if host is not None:
                head["Host"] = host
            conn.request(method, path, body=body, headers=head)
            resp = conn.getresponse()
            return resp.status, dict((k.lower(), v) for k, v in resp.getheaders()), resp.read()
        finally:
            conn.close()

    def json(self, method, path, obj=None, expect=None, **kw):
        body = None if obj is None else json.dumps(obj).encode()
        status, _head, data = self.request(method, path, body=body, **kw)
        if expect is not None:
            assert status == expect, (status, data[:300])
        return status, json.loads(data.decode())

    def upload(self, name, data, expect=201):
        status, out = self._upload(name, data)
        assert status == expect, (status, out)
        return out

    def _upload(self, name, data):
        status, _head, body = self.request("POST", "/api/files?name=" + quote(name), body=data)
        return status, json.loads(body.decode())

    def download(self, fid):
        status, head, data = self.request("GET", "/api/files/%s/download" % fid)
        assert status == 200, (status, data[:200])
        return head, data

    def start(self, **job):
        status, out = self.json("POST", "/api/jobs", job)
        assert status == 201, (status, out)
        return out

    def job(self, jid):
        return self.json("GET", "/api/jobs/" + jid, expect=200)[1]

    def wait(self, jid, seconds=300, until=("done", "error", "cancelled")):
        deadline = time.time() + seconds
        while time.time() < deadline:
            job = self.job(jid)
            if job["state"] in until:
                return job
            time.sleep(0.02)
        raise AssertionError("the job did not finish: %r" % (self.job(jid),))

    def state(self):
        return self.json("GET", "/api/state", expect=200)[1]


def _site(tmp, **kw):
    app = webui.App(data_dir=str(tmp / "data"), **kw)
    server = webui.make_server(app, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    return Client(server, app)


def _close(client):
    client.server.shutdown()
    client.server.server_close()
    client.app.close()


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    client = _site(tmp_path_factory.mktemp("web"))
    yield client
    _close(client)


# ---------------------------------------------------------------------------
# who may use the page
# ---------------------------------------------------------------------------

def test_the_page_itself_holds_no_secret(site):
    # the page and its parts are given to anybody - with or without the link's secret, always the same bytes
    pages = set()
    for path in ("/", "/?token=" + site.app.token, "/?token=guess", "/?key=guess"):
        status, head, body = site.request("GET", path, token=False)
        assert status == 200 and b"<html" in body and b"{{" not in body, path
        pages.add(body)
    assert len(pages) == 1
    for path in ("/", "/app.js", "/style.css", "/favicon.svg"):
        status, head, body = site.request("GET", path, token=False)
        assert status == 200 and body, path
        assert site.app.token.encode() not in body
        assert "set-cookie" not in head                      # a cookie would go to every program on this computer
        assert head["x-content-type-options"] == "nosniff" and head["cache-control"] == "no-store"
        assert "default-src 'none'" in head["content-security-policy"]
        assert "frame-ancestors 'none'" in head["content-security-policy"]
    status, head, body = site.request("HEAD", "/", token=False)
    assert status == 200 and body == b"" and int(head["content-length"]) > 0


def test_the_data_answers_only_to_the_secret_in_the_header(site):
    fid = site.upload("mine.txt", b"my own words")["id"]
    token = site.app.token
    try:
        asked = [("GET", "/api/state"), ("GET", "/api/files/%s/download" % fid), ("GET", "/api/jobs/0123456789abcdef"),
                 ("GET", "/api/models/text-code"), ("GET", "/api/models/text-code/download"), ("GET", "/api/nothing"),
                 ("POST", "/api/jobs"), ("POST", "/api/files?name=x"), ("DELETE", "/api/files/" + fid),
                 ("POST", "/api/shutdown"), ("POST", "/api/models?name=x")]
        carried = [{}, {"X-PuffinZip-Token": "guess"}, {"X-PuffinZip-Token": token[:-1]},
                   {"Cookie": "pz%d=%s; token=%s; X-PuffinZip-Token=%s" % (site.port, token, token, token)},
                   {"Authorization": "Bearer " + token}]
        for method, path in asked:
            for headers in carried:
                status, head, body = site.request(method, path, body=b"{}" if method == "POST" else None,
                                                  headers=headers, token=False)
                assert status == 401, (method, path, headers, status)
                assert token.encode() not in body and b"my own words" not in body
                assert "set-cookie" not in head
        # the secret in the address is not the secret in the header
        for path in ("/api/state?token=" + token, "/api/state?k=" + token, "/api/state?X-PuffinZip-Token=" + token):
            assert site.request("GET", path, token=False)[0] == 401, path
        assert site.state()["files"][-1]["name"] == "mine.txt"           # nothing happened; with the header it works
        status, head, body = site.request("HEAD", "/api/state")
        assert status == 200 and body == b"" and int(head["content-length"]) > 0
    finally:
        site.json("DELETE", "/api/files/" + fid, expect=200)


def test_the_key_the_browser_is_started_with_works_once(tmp_path, capsys, monkeypatch):
    client = _site(tmp_path, warm=False)
    try:
        def redeem(key, **kw):
            return client.json("POST", "/api/session", {"key": key}, token=False, **kw)

        assert redeem("anything")[0] == 401                  # no key has been made yet
        key = client.app.one_time_key()
        assert key and key != client.app.token
        assert redeem(key[:-1])[0] == 401 and redeem("")[0] == 401 and redeem(None)[0] == 401 and redeem(7)[0] == 401
        assert redeem(key, headers={"Origin": "http://evil.example"})[0] == 403
        assert redeem(key, headers={"Sec-Fetch-Site": "cross-site"})[0] == 403
        assert client.request("GET", "/api/session?key=" + key, token=False)[0] == 405
        assert client.request("POST", "/api/session", body=b"not json", token=False)[0] == 400
        assert client.request("POST", "/api/session", body=b'["%s"]' % key.encode(), token=False)[0] == 401
        status, out = redeem(key, headers={"Origin": "http://127.0.0.1:%d" % client.port})
        assert status == 200 and out == {"token": client.app.token}
        assert capsys.readouterr().err == ""
        # a second time: refused, and the terminal says so - once
        status, out = redeem(key)
        assert status == 401 and client.app.token not in json.dumps(out)
        assert "a second time" in capsys.readouterr().err
        assert redeem(key)[0] == 401 and capsys.readouterr().err == ""
        # a new key replaces an older one that was never used
        old, new = client.app.one_time_key(), client.app.one_time_key()
        assert redeem(old)[0] == 401 and redeem(new)[0] == 200
        # a key is only good for a short time
        monkeypatch.setattr(webui, "SESSION_KEY_SECONDS", -1.0)
        late = client.app.one_time_key()
        assert redeem(late)[0] == 401 and redeem(late)[0] == 401
    finally:
        _close(client)


def test_a_download_link_opens_one_file_and_nothing_else(site):
    one = site.upload("one.txt", b"the first file")["id"]
    two = site.upload("two.txt", b"the second file")["id"]
    try:
        links = {f["id"]: f["download"] for f in site.state()["files"]}
        assert links[one].startswith("/api/files/%s/download?k=" % one) and site.app.token not in links[one]
        # a link is all a browser needs: no header
        status, head, body = site.request("GET", links[one], token=False)
        assert status == 200 and body == b"the first file" and "set-cookie" not in head
        status, head, body = site.request("HEAD", links[one], token=False)
        assert status == 200 and body == b"" and head["content-length"] == "14"
        key_one = links[one].split("?k=")[1]
        # ... but its key fits nothing else
        for method, path in (("GET", "/api/files/%s/download?k=%s" % (two, key_one)),
                             ("GET", "/api/files/%s/download?k=%s" % (one, key_one[:-1])),
                             ("GET", "/api/files/%s/download?k=" % one),
                             ("GET", "/api/files/%s?k=%s" % (one, key_one)),
                             ("GET", "/api/state?k=" + key_one),
                             ("GET", "/api/models/%s/download?k=%s" % (one, key_one)),
                             ("DELETE", "/api/files/%s/download?k=%s" % (one, key_one)),
                             ("DELETE", "/api/files/%s?k=%s" % (one, key_one)),
                             ("POST", "/api/files/%s/download?k=%s" % (one, key_one))):
            assert site.request(method, path, token=False)[0] == 401, (method, path)
        # another site cannot use the link through the browser
        for site_header in ("cross-site", "same-site"):
            assert site.request("GET", links[one], token=False, headers={"Sec-Fetch-Site": site_header})[0] == 403
        for site_header in ("same-origin", "none"):
            assert site.request("GET", links[one], token=False, headers={"Sec-Fetch-Site": site_header})[0] == 200
        # the models have links of the same kind
        models = {m["id"]: m for m in site.state()["models"]}
        assert "download" not in models["auto"]
        status, head, body = site.request("GET", models["text-code"]["download"], token=False)
        assert status == 200 and json.loads(body.decode())["name"] == "text-code"
        wrong = models["text-code"]["download"].replace("text-code", "text-large")
        assert site.request("GET", wrong, token=False)[0] == 401
        # a link to a file that has been removed leads nowhere
        site.json("DELETE", "/api/files/" + one, expect=200)
        assert site.request("GET", links[one], token=False)[0] == 404
    finally:
        site.json("DELETE", "/api/files/" + one)
        site.json("DELETE", "/api/files/" + two)


def test_a_request_for_another_host_is_refused(site):
    port = site.port
    for host in ("evil.example:%d" % port, "evil.example", "127.0.0.1", "127.0.0.1:%d" % (port + 1), ""):
        for path in ("/api/state", "/", "/app.js"):
            status, _head, body = site.request("GET", path, host=host)
            assert status == 403, (host, path)
    for host in ("127.0.0.1:%d" % port, "localhost:%d" % port, "LOCALHOST:%d" % port, "[::1]:%d" % port):
        assert site.request("GET", "/api/state", host=host)[0] == 200, host


def test_a_page_from_elsewhere_is_refused_even_with_the_secret(site):
    fid = site.upload("keep.txt", b"keep me")["id"]
    for headers in ({"Origin": "http://evil.example"}, {"Origin": "http://127.0.0.1:%d" % (site.port + 1)},
                    {"Origin": "http://localhost:%d" % site.port}, {"Sec-Fetch-Site": "cross-site"},
                    {"Sec-Fetch-Site": "same-site"}):
        status, out = site.json("DELETE", "/api/files/" + fid, headers=headers)
        assert status == 403, headers
        status, out = site.json("POST", "/api/jobs", {"kind": "compress", "file": fid}, headers=headers)
        assert status == 403, headers
    for headers in ({"Sec-Fetch-Site": "cross-site"}, {"Sec-Fetch-Site": "same-site"}):
        assert site.json("GET", "/api/state", headers=headers)[0] == 403
    assert [f["name"] for f in site.state()["files"] if f["id"] == fid] == ["keep.txt"]
    assert site.json("GET", "/api/state", headers={"Sec-Fetch-Site": "same-origin"})[0] == 200
    status, out = site.json("DELETE", "/api/files/" + fid,
                            headers={"Origin": "http://127.0.0.1:%d" % site.port, "Sec-Fetch-Site": "same-origin"})
    assert status == 200


def test_unknown_addresses_and_methods(site):
    for path in ("/nothing", "/api/nothing", "/api/files/../../etc/passwd", "/api/..%2f..%2fetc%2fpasswd",
                 "/app.js/../webui.py", "/api/files/%2e%2e/download", "/api/_route", "/api/state/extra",
                 "/api/files/0123456789abcdef/download", "/api/jobs/0123456789abcdef", "/api/models/nope",
                 "/api/models/saved:..%2f..%2fx"):
        status, _head, body = site.request("GET", path)
        assert status in (400, 404, 405), (path, status)
        assert b"root:" not in body and b"import " not in body
        if path.startswith("/api/"):
            assert site.request("GET", path, token=False)[0] == 401, path      # a stranger learns nothing
    assert site.request("PUT", "/api/state")[0] == 501
    assert site.request("OPTIONS", "/api/state")[0] == 501       # no cross-origin permissions are ever given
    assert site.request("POST", "/")[0] == 405
    assert site.request("DELETE", "/api/state")[0] == 405


# ---------------------------------------------------------------------------
# files
# ---------------------------------------------------------------------------

def test_a_file_goes_in_and_comes_out_unchanged(site):
    data = noise(70000, 1) + b"\x00" * 1000
    entry = site.upload("some data.bin", data)
    assert entry["name"] == "some data.bin" and entry["size"] == len(data) and entry["pz"] is None
    assert entry["kind"] == "upload"
    head, back = site.download(entry["id"])
    assert back == data
    assert head["content-type"] == "application/octet-stream"
    assert head["content-disposition"].startswith('attachment; filename="some data.bin"')
    stored = os.listdir(site.app.work_dir)
    assert entry["id"] in stored and "some data.bin" not in stored
    assert site.json("DELETE", "/api/files/" + entry["id"])[0] == 200
    assert entry["id"] not in os.listdir(site.app.work_dir)
    assert site.request("GET", "/api/files/%s/download" % entry["id"])[0] == 404
    assert site.json("DELETE", "/api/files/" + entry["id"])[0] == 404


@pytest.mark.parametrize("sent, shown", [
    ("../../etc/passwd", "passwd"), ("C:\\Users\\me\\notes.txt", "notes.txt"), ("", "file"), ("..", "file"),
    ("a\x00b\nc.txt", "abc.txt"), ("r\u00e9sum\u00e9 \u65e5\u672c.txt", "r\u00e9sum\u00e9 \u65e5\u672c.txt"),
    ("x" * 500, "x" * 200), ('we"ird;na%me.txt', 'we"ird;na%me.txt'),
])
def test_file_names_are_only_names(site, sent, shown):
    entry = site.upload(sent, b"content")
    try:
        assert entry["name"] == shown
        head, back = site.download(entry["id"])
        assert back == b"content"
        disposition = head["content-disposition"]
        assert "\n" not in disposition and "\r" not in disposition
        assert disposition.endswith("filename*=UTF-8''" + quote(shown, safe=""))
        plain = disposition.split('filename="')[1].split('"')[0]
        assert all(32 <= ord(ch) < 127 for ch in plain) and "\\" not in plain
        assert sorted(os.listdir(site.app.work_dir)) == sorted(f["id"] for f in site.state()["files"])
    finally:
        site.json("DELETE", "/api/files/" + entry["id"])


def test_an_upload_that_is_too_large_or_cut_off(tmp_path):
    client = _site(tmp_path, max_upload=1000, warm=False)
    try:
        assert client._upload("ok", b"x" * 1000)[0] == 201
        status, out = client._upload("big", b"x" * 1001)
        assert status == 413 and "larger than the limit" in out["error"]
        # a body that ends before the announced length: nothing is kept
        conn = http.client.HTTPConnection("127.0.0.1", client.port, timeout=10)
        conn.putrequest("POST", "/api/files?name=cut")
        conn.putheader("X-PuffinZip-Token", client.app.token)
        conn.putheader("Content-Length", "900")
        conn.endheaders()
        conn.send(b"y" * 100)
        conn.sock.shutdown(1)
        try:
            conn.getresponse().read()
        except (http.client.HTTPException, OSError):
            pass
        conn.close()
        deadline = time.time() + 5
        while len(os.listdir(client.app.work_dir)) != 1 and time.time() < deadline:
            time.sleep(0.02)
        assert [f["name"] for f in client.state()["files"]] == ["ok"]
        assert len(os.listdir(client.app.work_dir)) == 1
        # no length at all
        conn = http.client.HTTPConnection("127.0.0.1", client.port, timeout=10)
        conn.putrequest("POST", "/api/files?name=chunked")
        conn.putheader("X-PuffinZip-Token", client.app.token)
        conn.putheader("Transfer-Encoding", "chunked")
        conn.endheaders()
        conn.send(b"3\r\nabc\r\n0\r\n\r\n")
        assert conn.getresponse().status == 411
        conn.close()
    finally:
        _close(client)
    assert not os.path.exists(client.app.work_dir)             # closing removes the temporary folder


# ---------------------------------------------------------------------------
# compress and unpack
# ---------------------------------------------------------------------------

def test_compress_then_unpack_gives_the_file_back(site):
    data = text(SMALL, 51)
    entry = site.upload("story.txt", data)
    job = site.wait(site.start(kind="compress", file=entry["id"])["id"])
    assert job["state"] == "done", job
    res = job["result"]
    assert res["verified"] is True and res["compared"] is True
    assert res["output"]["name"] == "story.txt.pz" and res["output"]["size"] == res["size"]
    assert res["output"]["pz"]["original_size"] == len(data) and res["output"]["pz"]["check_bytes"] == 4
    assert res["size"] == len(puffinzip.compress(data))        # exactly what the library writes
    assert [b["key"] for b in res["baselines"]][:3] == ["gzip", "bzip2", "xz"]
    import bz2, lzma, zlib
    sizes = {b["key"]: b["size"] for b in res["baselines"]}
    assert sizes["gzip"] == len(zlib.compress(data, 9)) and sizes["bzip2"] == len(bz2.compress(data, 9))
    assert sizes["xz"] == len(lzma.compress(data, preset=9 | lzma.PRESET_EXTREME))
    assert res["size"] < min(sizes.values())                   # (text is what PuffinZip is good at)
    _head, blob = site.download(res["output"]["id"])
    assert puffinzip.decompress(blob) == data

    # ... and back, as a file somebody sends in
    packed = site.upload("story.txt.pz", blob)
    assert packed["pz"]["models"] == res["models"]
    job = site.wait(site.start(kind="unpack", file=packed["id"])["id"])
    assert job["state"] == "done", job
    assert job["result"]["output"]["name"] == "story.txt" and job["result"]["size"] == len(data)
    assert site.download(job["result"]["output"]["id"])[1] == data
    # nothing temporary is left behind
    assert sorted(os.listdir(site.app.work_dir)) == sorted(f["id"] for f in site.state()["files"])


@pytest.mark.parametrize("options", [
    {"model": "fast", "effort": 0, "verify": False, "compare": False},
    {"model": "binary", "effort": 2, "compare": False},
    {"model": "tiny", "verify": True, "compare": False},
])
def test_compress_options(site, options):
    data = records(SMALL, 16, 52)
    entry = site.upload("table.bin", data)
    job = site.wait(site.start(kind="compress", file=entry["id"], **options)["id"])
    assert job["state"] == "done", job
    res = job["result"]
    assert res["verified"] is options.get("verify", True) and res["compared"] is False
    assert "baselines" not in res
    blob = site.download(res["output"]["id"])[1]
    assert puffinzip.decompress(blob) == data
    if options["model"] in presets.PRESET_IDS:
        assert res["models"] == [options["model"]]


def test_an_empty_file(site):
    entry = site.upload("empty", b"")
    job = site.wait(site.start(kind="compress", file=entry["id"])["id"])
    assert job["state"] == "done", job
    blob = site.download(job["result"]["output"]["id"])[1]
    assert puffinzip.decompress(blob) == b"" and len(blob) == job["result"]["size"] <= 8
    back = site.wait(site.start(kind="unpack", file=job["result"]["output"]["id"])["id"])
    assert back["state"] == "done" and back["result"]["size"] == 0


def test_unpack_says_what_is_wrong(site):
    not_pz = site.upload("photo.jpg", b"\xff\xd8\xff\xe0" + noise(500, 2))
    job = site.wait(site.start(kind="unpack", file=not_pz["id"])["id"])
    assert job["state"] == "error" and "not a PuffinZip file" in job["error"]

    blob = bytearray(puffinzip.compress(text(SMALL, 53)))
    blob[len(blob) // 2] ^= 0x55
    damaged = site.upload("damaged.pz", bytes(blob))
    job = site.wait(site.start(kind="unpack", file=damaged["id"])["id"])
    assert job["state"] == "error" and "cannot be unpacked" in job["error"]

    weak = site.upload("weak.pz", puffinzip.compress(b"short check " * 30, checksum=2))
    assert weak["pz"]["check_bytes"] == 2
    job = site.wait(site.start(kind="unpack", file=weak["id"])["id"])
    assert job["state"] == "error" and "Accept a weaker check" in job["error"]
    job = site.wait(site.start(kind="unpack", file=weak["id"], min_check=2)["id"])
    assert job["state"] == "done" and site.download(job["result"]["output"]["id"])[1] == b"short check " * 30
    assert job["result"]["output"]["name"] == "weak"
    # a file that is not named *.pz keeps its name and gets an ending
    other = site.upload("archive", puffinzip.compress(b"abc" * 100))
    job = site.wait(site.start(kind="unpack", file=other["id"])["id"])
    assert job["result"]["output"]["name"] == "archive.unpacked"
    assert sorted(os.listdir(site.app.work_dir)) == sorted(f["id"] for f in site.state()["files"])


def test_a_file_that_claims_millions_of_parts_is_refused_quickly(site):
    # 8 MB of empty frames: reading them all would take seconds and hundreds of megabytes (see test_pz_format)
    t0 = time.time()
    bomb = site.upload("bomb.pz", bytes.fromhex("d7200000") * 2000000)
    assert bomb["pz"] is None and time.time() - t0 < 5
    job = site.wait(site.start(kind="unpack", file=bomb["id"], min_check=0)["id"])
    assert job["state"] == "error" and "more than 65536 frames" in job["error"]
    assert time.time() - t0 < 10
    site.json("DELETE", "/api/files/" + bomb["id"], expect=200)
    assert sorted(os.listdir(site.app.work_dir)) == sorted(f["id"] for f in site.state()["files"])


def test_what_a_job_may_ask_for(site):
    entry = site.upload("a.txt", b"some text")
    bad = [
        {}, {"kind": "format-disk"}, {"kind": "compress"}, {"kind": "compress", "file": 5},
        {"kind": "compress", "file": "0123456789abcdef"}, {"kind": "compress", "file": "../" + entry["id"]},
        {"kind": "compress", "file": entry["id"], "effort": 3}, {"kind": "compress", "file": entry["id"], "effort": True},
        {"kind": "compress", "file": entry["id"], "model": "nope"}, {"kind": "compress", "file": entry["id"], "model": 3},
        {"kind": "compress", "file": entry["id"], "model": "saved:../../x"},
        {"kind": "compress", "file": entry["id"], "model": "saved:missing"},
        {"kind": "compress", "file": entry["id"], "verify": "yes"},
        {"kind": "unpack", "file": entry["id"], "min_check": 3}, {"kind": "unpack", "file": entry["id"], "min_check": True},
        {"kind": "compare"}, {"kind": "compare", "files": []}, {"kind": "compare", "files": entry["id"]},
        {"kind": "compare", "files": [entry["id"]] * 1 + ["0123456789abcdef"]},
        {"kind": "compare", "files": ["%016x" % i for i in range(65)]},
    ]
    if FAST:
        bad += [{"kind": "evolve", "files": [entry["id"]], "name": "../x"},
                {"kind": "evolve", "files": [entry["id"]], "name": "text-code"},
                {"kind": "evolve", "files": [entry["id"]], "name": "ok", "minutes": 0},
                {"kind": "evolve", "files": [entry["id"]], "name": "ok", "start": ["auto"]},
                {"kind": "evolve", "files": [entry["id"]], "name": "ok", "population": 1}]
    before = len(site.state()["jobs"])
    for body in bad:
        status, out = site.json("POST", "/api/jobs", body)
        assert status in (400, 404) and out["error"], (body, status, out)
    for raw in (b"{not json", b"[1, 2]", b'"text"', b"\xff\xfe"):
        status, _head, _body = site.request("POST", "/api/jobs", body=raw)
        assert status == 400, raw
    status, _head, _body = site.request("POST", "/api/jobs", body=b" " * (webui.MAX_JSON + 1))
    assert status == 413
    assert len(site.state()["jobs"]) == before


# ---------------------------------------------------------------------------
# the queue: progress, stopping, waiting
# ---------------------------------------------------------------------------

def _long_file(site, name="long.txt", seed=61):
    # long enough to be caught in the act: several seconds of work
    return site.upload(name, text(6000000 if FAST else 12000, seed))


def test_a_running_job_shows_progress_and_can_be_stopped(site):
    entry = _long_file(site)
    job = site.start(kind="compress", file=entry["id"], model="text-code")
    seen = []
    deadline = time.time() + 120
    while time.time() < deadline:
        now = site.job(job["id"])
        if now["state"] == "running" and now["fraction"] is not None:
            seen.append(now["fraction"])
            if now["fraction"] > 0.02 and len(seen) > 3:
                break
        assert now["state"] in ("queued", "running"), now
        time.sleep(0.02)
    assert seen and seen[-1] > 0.02 and seen == sorted(seen)
    assert now["stage"] == "Compressing" and now["step"] == 1
    assert now["steps"] == 2 + len(site.state()["tools"])       # compress, check, and one step per other tool
    assert 0 < now["overall"] < now["fraction"] and now["elapsed"] > 0
    # the file is in use
    status, out = site.json("DELETE", "/api/files/" + entry["id"])
    assert status == 409 and "being used" in out["error"]
    assert [f["busy"] for f in site.state()["files"] if f["id"] == entry["id"]] == [True]
    status, out = site.json("DELETE", "/api/jobs/" + job["id"])
    assert status == 409

    t0 = time.time()
    stopping = site.json("POST", "/api/jobs/%s/cancel" % job["id"], expect=200)[1]
    assert stopping["state"] in ("running", "cancelled")
    done = site.wait(job["id"], 30)
    assert done["state"] == "cancelled" and time.time() - t0 < 10
    assert "output" not in done["result"]
    # nothing half-finished is left, and the next job is not disturbed by the stop
    assert sorted(os.listdir(site.app.work_dir)) == sorted(f["id"] for f in site.state()["files"])
    small = site.upload("after.txt", text(SMALL, 62))
    after = site.wait(site.start(kind="compress", file=small["id"], compare=False)["id"])
    assert after["state"] == "done", after
    assert site.json("DELETE", "/api/jobs/" + job["id"])[0] == 200
    assert site.json("GET", "/api/jobs/" + job["id"])[0] == 404
    assert site.json("DELETE", "/api/files/" + entry["id"])[0] == 200


def test_jobs_wait_their_turn(site):
    entry = _long_file(site, "first.txt", 63)
    small = site.upload("second.txt", text(SMALL, 64))
    first = site.start(kind="compress", file=entry["id"], model="text-code", compare=False)
    second = site.start(kind="compress", file=small["id"], compare=False)
    third = site.start(kind="compress", file=small["id"], compare=False, verify=False)
    site.wait(first["id"], 60, until=("running",))
    assert site.job(second["id"])["state"] == "queued" and site.job(third["id"])["state"] == "queued"
    # a waiting job is taken out of the queue at once
    gone = site.json("POST", "/api/jobs/%s/cancel" % second["id"], expect=200)[1]
    assert gone["state"] == "cancelled"
    assert site.job(first["id"])["state"] == "running"
    site.json("POST", "/api/jobs/%s/cancel" % first["id"], expect=200)
    assert site.wait(first["id"], 30)["state"] == "cancelled"
    assert site.wait(third["id"], 120)["state"] == "done"       # the stop did not reach the job behind it
    assert site.job(second["id"])["state"] == "cancelled"
    site.json("DELETE", "/api/files/" + entry["id"], expect=200)


def test_stopping_during_the_comparison_keeps_the_finished_file(site, monkeypatch):
    data = text(SMALL, 65)
    entry = site.upload("keep.txt", data)
    gate = threading.Event()
    real = webui.App._baseline

    def slow(self, job, tool, entry, stage):
        gate.wait(30)
        return real(self, job, tool, entry, stage)

    monkeypatch.setattr(webui.App, "_baseline", slow)
    job = site.start(kind="compress", file=entry["id"])
    deadline = time.time() + 120
    while "output" not in site.job(job["id"])["result"]:
        assert time.time() < deadline
        time.sleep(0.02)
    site.json("POST", "/api/jobs/%s/cancel" % job["id"], expect=200)
    gate.set()
    done = site.wait(job["id"], 30)
    assert done["state"] == "cancelled" and done["result"]["verified"] is True
    assert puffinzip.decompress(site.download(done["result"]["output"]["id"])[1]) == data


# ---------------------------------------------------------------------------
# compare and evolve
# ---------------------------------------------------------------------------

def test_compare_measures_every_file_with_every_tool(site):
    datas = {"a.txt": text(SMALL, 71), "b.bin": records(SMALL, 12, 72), "c.rnd": noise(max(300, SMALL // 8), 73)}
    ids = [site.upload(name, data)["id"] for name, data in datas.items()]
    job = site.wait(site.start(kind="compare", files=ids + ids[:1])["id"])       # (a file named twice counts once)
    assert job["state"] == "done", job
    res = job["result"]
    keys = [t["key"] for t in res["tools"]]
    assert keys[:3] == ["gzip", "bzip2", "xz"] and [r["name"] for r in res["rows"]] == list(datas)
    for row in res["rows"]:
        data = datas[row["name"]]
        assert row["size"] == len(data) and set(row["baselines"]) == set(keys)
        assert row["puffinzip"]["size"] == len(puffinzip.compress(data))
        assert row["puffinzip"]["size"] <= len(data) + 8
    totals = res["totals"]
    assert totals["size"] == sum(len(d) for d in datas.values())
    assert totals["puffinzip"] == sum(r["puffinzip"]["size"] for r in res["rows"])
    for key in keys:
        assert totals["baselines"][key]["size"] == sum(r["baselines"][key]["size"] for r in res["rows"])
        assert 0 <= totals["baselines"][key]["wins"] <= 3
    assert 0 <= totals["wins_all"] <= min(t["wins"] for t in totals["baselines"].values())
    # the compressed files of a comparison are not kept
    assert sorted(os.listdir(site.app.work_dir)) == sorted(f["id"] for f in site.state()["files"])


@pytest.mark.skipif(not FAST, reason="the search needs the compiled kernel")
def test_evolve_finds_and_saves_a_model_that_can_then_be_used(site):
    ids = [site.upload("notes-%d.txt" % i, text(30000, 80 + i))["id"] for i in range(2)]
    ids.append(site.upload("too-small", b"tiny")["id"])           # ignored: not enough to learn from
    job = site.start(kind="evolve", files=ids, name="notes", start=["tiny"], minutes=5, max_evaluations=40,
                     workers=1, seed=3, sample_kb=16, total_mb=0.05)
    done = site.wait(job["id"], 600)
    assert done["state"] == "done", done
    res = done["result"]
    assert [s["name"] for s in res["samples"]] == ["notes-0.txt", "notes-1.txt"]
    assert res["finished"] and res["evaluations"] == 40 and not res["stopped_early"]
    assert res["improved"] and res["bytes"] < res["seed_bytes"] and res["saved"] == "notes"
    assert res["history"][0]["bytes"] == res["seed_bytes"] and res["history"][-1]["bytes"] == res["bytes"]
    assert done["log"] and "model" in res["recipe_text"]
    listed = {m["id"]: m for m in site.state()["models"]}
    assert listed["saved:notes"]["kind"] == "saved" and "Evolved on 2 samples" in listed["saved:notes"]["description"]
    assert os.path.exists(os.path.join(site.app.models_dir, "notes.json"))

    details = site.json("GET", "/api/models/" + quote("saved:notes", safe=""), expect=200)[1]
    assert details["embedded_bytes"] > 0 and recipe.from_json(details["json"])
    status, head, body = site.request("GET", "/api/models/saved:notes/download")
    assert status == 200 and "notes.json" in head["content-disposition"] and recipe.from_json(body.decode())

    data = text(20000, 90)
    entry = site.upload("new.txt", data)
    packed = site.wait(site.start(kind="compress", file=entry["id"], model="saved:notes", compare=False)["id"])
    assert packed["state"] == "done", packed
    assert packed["result"]["models"] == ["custom recipe"]
    assert puffinzip.decompress(site.download(packed["result"]["output"]["id"])[1]) == data   # the recipe travels along

    # a second search under the same name does not overwrite the first
    again = site.wait(site.start(kind="evolve", files=ids, name="notes", start=["tiny"], minutes=5,
                                 max_evaluations=40, workers=1, seed=3, sample_kb=16, total_mb=0.05)["id"], 600)
    assert again["result"]["saved"] == "notes-2"
    for name in ("notes", "notes-2"):
        assert site.json("DELETE", "/api/models/" + name)[0] == 200
    assert site.json("DELETE", "/api/models/notes")[0] == 404
    assert not [m for m in site.state()["models"] if m["kind"] == "saved"]


@pytest.mark.skipif(not FAST, reason="the search needs the compiled kernel")
def test_stopping_a_search_keeps_the_best_so_far(site):
    ids = [site.upload("s-%d.txt" % i, text(60000, 95 + i))["id"] for i in range(3)]
    job = site.start(kind="evolve", files=ids, name="stopped", start=["tiny"], minutes=30, workers=2, seed=5,
                     sample_kb=64, total_mb=0.2)
    deadline = time.time() + 300
    while True:
        now = site.job(job["id"])
        assert now["state"] in ("queued", "running"), now
        if len(now["result"].get("history", [])) >= 3:
            break
        assert time.time() < deadline
        time.sleep(0.05)
    assert now["stage"].startswith("Searching") and 0 <= now["fraction"] < 0.5 and now["eta"] > 1000
    site.json("POST", "/api/jobs/%s/cancel" % job["id"], expect=200)
    done = site.wait(job["id"], 60)
    assert done["state"] == "done" and done["result"]["stopped_early"] and done["result"]["saved"] == "stopped"
    assert done["result"]["bytes"] == done["result"]["history"][-1]["bytes"] < done["result"]["seed_bytes"]
    site.json("DELETE", "/api/models/stopped", expect=200)
    # the engine is free again
    small = site.upload("after-search.txt", text(SMALL, 99))
    assert site.wait(site.start(kind="compress", file=small["id"], compare=False)["id"])["state"] == "done"


@pytest.mark.skipif(FAST, reason="only without the compiled kernel")
def test_evolve_is_refused_without_the_compiled_kernel(site):
    entry = site.upload("a.txt", text(600, 1))
    status, out = site.json("POST", "/api/jobs", {"kind": "evolve", "files": [entry["id"]], "name": "x"})
    assert status == 400 and "Numba" in out["error"]


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------

def test_the_built_in_models_are_listed_and_described(site):
    state = site.state()
    ids = [m["id"] for m in state["models"] if m["kind"] != "saved"]
    assert ids[0] == "auto" and set(ids[1:]) == set(presets.PRESET_IDS)
    assert state["version"] == puffinzip.__version__ and state["engine"]["jit"] is FAST
    assert [t["key"] for t in state["tools"]][:3] == ["gzip", "bzip2", "xz"]
    details = site.json("GET", "/api/models/text-code", expect=200)[1]
    assert details["embedded_bytes"] == 0 and details["models"] == 13 and "mixer 0" in details["text"]
    assert recipe.to_bytes(recipe.from_json(details["json"])) == recipe.to_bytes(presets.get("text-code"))
    assert site.json("GET", "/api/models/auto")[0] == 400
    assert site.json("GET", "/api/models/text")[0] == 400


def test_a_recipe_file_can_be_added_and_removed(site):
    rec = recipe.to_json(presets.get("fast")).encode()
    status, out = site.request("POST", "/api/models?name=mine", body=rec)[0::2]
    assert status == 201 and json.loads(out.decode()) == {"id": "saved:mine", "name": "mine"}
    status, out = site.request("POST", "/api/models?name=mine", body=rec)[0::2]
    assert status == 201 and json.loads(out.decode())["name"] == "mine-2"       # never overwritten
    assert {"saved:mine", "saved:mine-2"} <= {m["id"] for m in site.state()["models"]}
    for name in ("", "../x", "a/b", ".hidden", "auto", "text-code", "binary", "con", "x" * 41, "a b", "caf\u00e9"):
        status, _head, body = site.request("POST", "/api/models?name=" + quote(name), body=rec)
        assert status == 400, name
    for body in (b"{}", b"[]", b"not json", b'{"models": "x"}', b'{"models": [{"ctx": [["nope"]]}]}',
                 b'{"models": [], "extra": 1}'):
        status, _head, out = site.request("POST", "/api/models?name=other", body=body)
        assert status == 400 and b"not a PuffinZip recipe" in out, body
    assert sorted(os.listdir(site.app.models_dir)) == ["mine-2.json", "mine.json"]
    # a file in the folder that is not a recipe is neither listed nor touched
    stray = os.path.join(site.app.models_dir, "stray.json")
    with open(stray, "w") as fh:
        fh.write("{broken")
    assert "saved:stray" not in {m["id"] for m in site.state()["models"]}
    assert site.json("GET", "/api/models/saved:stray")[0] == 400
    os.remove(stray)
    for name in ("mine", "saved:mine-2"):
        assert site.json("DELETE", "/api/models/" + quote(name, safe=""))[0] == 200
    assert os.listdir(site.app.models_dir) == []


# ---------------------------------------------------------------------------
# starting and stopping
# ---------------------------------------------------------------------------

def test_the_quit_button_and_a_port_that_is_taken(tmp_path):
    client = _site(tmp_path, warm=False)
    try:
        called = threading.Event()
        client.app.on_shutdown = called.set
        assert client.json("POST", "/api/shutdown")[0] == 200
        assert called.wait(5)
        # the next free port is used when the wanted one is taken
        other = webui.make_server(client.app, "127.0.0.1", client.port)
        try:
            assert client.port < other.server_address[1] <= client.port + 20
        finally:
            other.server_close()
    finally:
        _close(client)


def test_closing_stops_a_running_job_and_removes_everything(tmp_path):
    client = _site(tmp_path)
    entry = _long_file(client)
    job = client.start(kind="compress", file=entry["id"], model="text-code")
    client.wait(job["id"], 120, until=("running",))
    work = client.app.work_dir
    t0 = time.time()
    _close(client)
    assert time.time() - t0 < 20 and not os.path.exists(work)
    assert client.app.job(job["id"]).state == "cancelled"
    # the stop flag of the kernel is not left set: the library works as before
    assert puffinzip.decompress(puffinzip.compress(b"still working " * 20)) == b"still working " * 20


def test_the_command_line_knows_the_page():
    from puffinzip import cli

    args = cli.build_parser().parse_args(["web", "--port", "0", "--no-browser"])
    assert args.func is cli.cmd_web and args.foreground and args.host == "127.0.0.1" and args.no_browser
    assert webui.default_data_dir().endswith("puffinzip")
    for name in ("index.html", "app.js", "style.css", "favicon.svg"):
        assert os.path.isfile(os.path.join(os.path.dirname(webui.__file__), "web", name)), name
