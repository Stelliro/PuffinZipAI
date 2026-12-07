"""The page in the browser (``puffinzip web``): its server, tested the way a browser talks to it."""
from __future__ import annotations

import http.client
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from urllib.parse import quote

import pytest

import puffinzip
from puffinzip import archivers, codec, presets, recipe, webui

from pz_samples import noise, records, text

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAST = puffinzip.HAVE_NUMBA
POSIX = os.name == "posix" and hasattr(signal, "SIGHUP")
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


def test_unpacking_keeps_to_a_memory_budget(site, monkeypatch):
    # a file from somebody else may ask for the full memory limit in every part: the page gives the
    # decoder a budget for everything it works on at once
    app = site.app
    assert app.unpack_memory == app.threads * (app.memory + 4 * codec.DEFAULT_BLOCK_SIZE)
    # ... which is enough to decode on all threads whatever this page writes, and wrote before: a part of the
    # usual size that hardly got smaller, with a model that uses all the memory a model may use here
    part = codec.FrameInfo()
    part.method, part.n, part.payload_len = codec.M_RECIPE, codec.DEFAULT_BLOCK_SIZE, codec.DEFAULT_BLOCK_SIZE
    part.primer, part.shrink, part.recipe = 0, 0, None
    with monkeypatch.context() as full:
        full.setattr(recipe, "memory_estimate", lambda *a, **k: app.memory)
        assert codec._frame_memory(part) * app.threads <= app.unpack_memory
    asked = []
    real = codec.decompress_file

    def watched(src, dst, **kw):
        asked.append(kw)
        return real(src, dst, **kw)

    monkeypatch.setattr(codec, "decompress_file", watched)
    data = text(SMALL, 21)
    entry = site.upload("budget.txt.pz", puffinzip.compress(data))
    done = site.wait(site.start(kind="unpack", file=entry["id"])["id"])
    assert done["state"] == "done", done
    assert site.download(done["result"]["output"]["id"])[1] == data
    assert len(asked) == 1 and asked[0]["memory_total"] == app.unpack_memory and asked[0]["threads"] == app.threads
    assert asked[0]["max_size"] == app.max_output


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
    # every result was unpacked again, and how long that took is known
    unpacked = [t.key for t in webui.baseline_tools() if t.unmake is not None]
    assert {"gzip", "bzip2", "xz"} <= set(unpacked)
    for key in unpacked:
        assert totals["baselines"][key]["unpack_seconds"] > 0
        assert all(r["baselines"][key]["unpack_seconds"] > 0 for r in res["rows"])
    assert totals["unpack_seconds"] == pytest.approx(sum(r["puffinzip"]["unpack_seconds"] for r in res["rows"]))
    assert res["threads"] == site.app.threads and not any(t["program"] for t in res["tools"])
    # the compressed files of a comparison are not kept
    assert sorted(os.listdir(site.app.work_dir)) == sorted(f["id"] for f in site.state()["files"])


def test_the_standard_compressors_unpack_a_bit_at_a_time():
    # (what a compressor unpacks is read in pieces of a limited size, also from a tiny archive of a large file)
    data = b"\0" * (8 << 20) + text(5000, 70)
    for tool in webui.baseline_tools():
        if tool.unmake is None:
            continue
        comp = tool.make(len(data))
        packed = comp.compress(data) + comp.flush()
        import io
        reader = tool.unmake(io.BytesIO(packed))
        pieces = []
        while True:
            piece = reader.read(webui.CHUNK)
            if not piece:
                break
            assert len(piece) <= 2 * webui.CHUNK, tool.key
            pieces.append(piece)
        assert b"".join(pieces) == data, tool.key
        try:                                           # a cut-off archive is noticed
            reader = tool.unmake(io.BytesIO(packed[:len(packed) // 2]))
            while reader.read(webui.CHUNK):
                pass
        except Exception:
            pass
        else:
            pytest.fail("%s did not notice that its data was cut off" % tool.key)


def _stand_in(key, pack=None, unpack=None, installed=True):
    """An archive program for the tests: a small Python program (by default it packs with zlib)."""
    pack = pack or ("import zlib; open('archive', 'wb').write(zlib.compress(open('data', 'rb').read(), 9))")
    unpack = unpack or ("import zlib, os; open(os.path.join('out', 'data'), 'wb').write("
                        "zlib.decompress(open('archive', 'rb').read()))")
    arch = archivers.Archiver(key, "program " + key, "dictionary (LZ)", "A program for the tests.", "test-" + key,
                              ["python3"], "archive", lambda n, t: ["-I", "-c", pack], False,
                              lambda t: ["-I", "-c", unpack], False, 0.1)
    arch.program = sys.executable if installed else None
    return arch


def test_compare_with_archive_programs(site, monkeypatch):
    # one that works, one that fails on one of the files, one that is not installed
    fine = _stand_in("fine")
    fussy = _stand_in("fussy", pack="import sys, zlib; d = open('data', 'rb').read(); sys.stderr.write('not this one'); "
                                   "sys.exit(5) if d[:1] == b'B' else open('archive', 'wb').write(zlib.compress(d))")
    absent = _stand_in("absent", installed=False)
    monkeypatch.setattr(archivers, "catalogue", lambda max_age=None: [fine, fussy, absent])
    st = site.state()
    assert [(a["key"], a["installed"]) for a in st["archivers"]] == [("fine", True), ("fussy", True), ("absent", False)]
    assert st["archivers_install"] == archivers.INSTALL_HINT
    datas = {"a.txt": text(SMALL, 74), "b.bin": b"B" + records(SMALL, 12, 75)}
    ids = [site.upload(name, data)["id"] for name, data in datas.items()]
    for bad, why in ((["absent"], "not installed"), (["nope"], "no archive program called"), ("fine", "must be a list"),
                     ([1], "must be a list"), (["fine"] * 65, "must be a list")):
        status, out = site.json("POST", "/api/jobs", {"kind": "compare", "files": ids, "archivers": bad})
        assert status == 400 and why in out["error"], (bad, out)
    job = site.start(kind="compare", files=ids, archivers=["fussy", "fine", "fussy"])
    assert job["params"]["archivers"] == ["fine", "fussy"]                  # each once, in the order of the list
    done = site.wait(job["id"])
    assert done["state"] == "done", done
    res = done["result"]
    assert [(t["key"], t["program"]) for t in res["tools"][-2:]] == [("fine", True), ("fussy", True)]
    for row in res["rows"]:
        data = datas[row["name"]]
        cell = row["baselines"]["fine"]
        assert cell["size"] == len(zlib.compress(data, 9)) and cell["seconds"] > 0 and cell["unpack_seconds"] > 0
    a, b = res["rows"]
    assert a["baselines"]["fussy"]["size"] == len(zlib.compress(datas["a.txt"]))
    assert "exit status 5" in b["baselines"]["fussy"]["error"] and "not this one" in b["baselines"]["fussy"]["error"]
    assert any("program fussy" in line or "exit status 5" in line for line in done["log"])
    totals = res["totals"]
    assert totals["baselines"]["fine"]["size"] == sum(r["baselines"]["fine"]["size"] for r in res["rows"])
    assert totals["baselines"]["fine"]["wins"] == 2
    assert totals["baselines"]["fussy"]["failed"] == 1 and "exit status 5" in totals["baselines"]["fussy"]["error"]
    assert "size" not in totals["baselines"]["fussy"]
    assert totals["wins_all"] == sum(1 for r in res["rows"] if all(
        r["puffinzip"]["size"] < c["size"] for c in r["baselines"].values() if "size" in c))
    # nothing is left behind by the programs
    assert sorted(os.listdir(site.app.work_dir)) == sorted(f["id"] for f in site.state()["files"])


def test_an_archive_program_is_stopped_with_the_comparison(site, monkeypatch):
    slow = _stand_in("slow", pack="import time; time.sleep(120)")
    monkeypatch.setattr(archivers, "catalogue", lambda max_age=None: [slow])
    fid = site.upload("c.txt", text(2000, 76))["id"]
    job = site.start(kind="compare", files=[fid], archivers=["slow"])
    deadline = time.time() + 120
    while time.time() < deadline and "program slow" not in site.job(job["id"])["stage"]:
        time.sleep(0.02)
    assert "program slow" in site.job(job["id"])["stage"]
    t0 = time.time()
    site.json("POST", "/api/jobs/%s/cancel" % job["id"], expect=200)
    done = site.wait(job["id"], 60)
    assert done["state"] == "cancelled" and time.time() - t0 < 20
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
    assert res["improved"] and res["saved"] == "notes"
    # the chart is the search's own measure; the recipe that is kept is one of the best by it, not always the best
    assert res["history"][0]["bytes"] == res["seed_bytes"] and res["history"][-1]["bytes"] <= res["bytes"]
    assert done["log"] and "model" in res["recipe_text"]
    # the yardstick is the model the search was told to start from, and it is named
    assert res["seed_name"] == "tiny" and res["seed_extra"] == 0
    # a model of its own travels in every file: that is counted (here two pieces of 16 KiB out of 30,000 bytes)
    assert res["files"] == round(2 * 16384 / 30000.0, 3) and res["carried"] > 0
    assert res["extra"] == int(round(2 * 16384 / 30000.0 * res["carried"]))
    assert res["bytes"] == res["sizes"][0] + res["sizes"][1] + res["extra"] and res["data_bytes"] <= res["bytes"] - res["extra"]
    # ... and what decided is the samples compressed as files
    real = res["as_files"]
    assert real["versus"] == "start" and real["seed_name"] == "tiny" and real["seed_models"] == ["tiny", "tiny"]
    assert 1 <= real["tested"] == res["found"] <= webui.CANDIDATES and real["alternatives"] == 1
    assert real["bytes"] == sum(real["sizes"]) < real["seed_bytes"] == sum(real["seed_sizes"])
    assert "as files" in "\n".join(done["log"])
    listed = {m["id"]: m for m in site.state()["models"]}
    said = listed["saved:notes"]["description"]
    assert listed["saved:notes"]["kind"] == "saved" and "Evolved on 2 samples" in said
    assert "Compressed as files, they take %s bytes with this model and %s bytes with tiny, the model the search started " \
           "from" % ("{:,}".format(real["bytes"]), "{:,}".format(real["seed_bytes"])) in said
    assert "The %d bytes that this model adds to every file" % res["carried"] in said
    assert os.path.exists(os.path.join(site.app.models_dir, "notes.json"))

    details = site.json("GET", "/api/models/" + quote("saved:notes", safe=""), expect=200)[1]
    assert details["embedded_bytes"] > 0 and recipe.from_json(details["json"])
    assert res["carried"] == details["embedded_bytes"] + len(codec._varint(details["embedded_bytes"])) - 1
    status, head, body = site.request("GET", "/api/models/saved:notes/download")
    assert status == 200 and "notes.json" in head["content-disposition"] and recipe.from_json(body.decode())

    data = text(20000, 90)
    entry = site.upload("new.txt", data)
    packed = site.wait(site.start(kind="compress", file=entry["id"], model="saved:notes", compare=False)["id"])
    assert packed["state"] == "done", packed
    assert packed["result"]["models"] == ["custom recipe"]
    assert puffinzip.decompress(site.download(packed["result"]["output"]["id"])[1]) == data   # the recipe travels along

    # the search is kept: a second one under the same name has to say that it replaces it ...
    assert [k["name"] for k in site.state()["searches"]] == ["notes"]
    second = dict(kind="evolve", files=ids, name="notes", start=["tiny"], minutes=5, max_evaluations=40, workers=1,
                  seed=3, sample_kb=16, total_mb=0.05)
    status, out = site.json("POST", "/api/jobs", second)
    assert status == 409 and "kept from before" in out["error"]
    # ... and does not overwrite the model of the first
    again = site.wait(site.start(new=True, **second)["id"], 600)
    assert again["result"]["saved"] == "notes-2"
    for name in ("notes", "notes-2"):
        assert site.json("DELETE", "/api/models/" + name)[0] == 200
    assert site.json("DELETE", "/api/models/notes")[0] == 404
    assert not [m for m in site.state()["models"] if m["kind"] == "saved"]
    _forget_searches(site)


@pytest.mark.skipif(not FAST, reason="the search needs the compiled kernel")
def test_stopping_a_search_keeps_the_best_so_far(site):
    ids = [site.upload("s-%d.txt" % i, text(60000, 95 + i))["id"] for i in range(3)]
    job = site.start(kind="evolve", files=ids, name="stopped", start=["tiny"], minutes=30, workers=2, seed=5,
                     sample_kb=64, total_mb=0.2)
    deadline = time.time() + 300
    share = -1.0
    while True:
        now = site.job(job["id"])
        assert now["state"] in ("queued", "running"), now
        if now["overall"] is not None:                   # one clock for the whole search: it never starts again
            assert now["overall"] >= share
            share = now["overall"]
        if len(now["result"].get("history", [])) >= 3:
            break
        assert time.time() < deadline
        time.sleep(0.05)
    assert now["stage"].startswith("Searching") and 0 <= now["fraction"] < 0.5 and now["eta"] > 1000
    site.json("POST", "/api/jobs/%s/cancel" % job["id"], expect=200)
    done = site.wait(job["id"], 60)
    assert done["state"] == "done" and done["result"]["stopped_early"] and done["result"]["saved"] == "stopped"
    assert done["result"]["history"][-1]["bytes"] < done["result"]["seed_bytes"]
    assert done["result"]["history"][-1]["bytes"] <= done["result"]["bytes"]
    # a search that is stopped still puts its result to the test before it keeps it
    assert done["stage"].startswith("Checking the result")
    real = done["result"]["as_files"]
    assert real["versus"] == "start" and real["bytes"] < real["seed_bytes"]
    site.json("DELETE", "/api/models/stopped", expect=200)
    _forget_searches(site)
    # the engine is free again
    small = site.upload("after-search.txt", text(SMALL, 99))
    assert site.wait(site.start(kind="compress", file=small["id"], compare=False)["id"])["state"] == "done"


def _forget_searches(site):
    """Delete the searches that the page keeps (every search keeps its state, to be continued)."""
    for kept in site.state()["searches"]:
        site.json("DELETE", "/api/searches/" + kept["name"], expect=200)
    assert site.state()["searches"] == []


def _carried(rec):
    """What a file holds more because it was compressed with a recipe of its own."""
    raw = recipe.to_bytes(rec)
    return len(raw) + len(codec._varint(len(raw))) - 1


def _custom(change=1):
    """A recipe that is nobody's built-in model, and what it adds to every file it compresses.  It codes like
    the built-in model "tiny"."""
    rec = recipe.clone(presets.get("tiny"))              # (a copy: the built-in model itself stays as it is)
    rec["verify"] = 400 + change
    rec = recipe.validate(rec)
    return rec, _carried(rec)


def _weak(change=0):
    """A recipe that knows next to nothing: it is smaller than the one above, and codes far worse."""
    rec = recipe.clone(presets.get("tiny"))
    rec["models"] = rec["models"][:1]
    rec["verify"] = 400 + change
    rec = recipe.validate(rec)
    return rec, _carried(rec)


def _add_model(site, name, rec):
    status, out = site.request("POST", "/api/models?name=" + name, body=recipe.to_json(rec).encode())[0::2]
    assert status == 201 and json.loads(out.decode())["name"] == name


def _scripted_search(monkeypatch, starts, finds, stopped=False):
    """Put a search in the place of the real one that reports what a test tells it to.  ``starts`` holds, for
    each model the search starts from in turn, the bytes it needs for each sample (``None``: the model does not
    fit); ``finds`` a recipe and the bytes it needs for each sample, for one recipe after the other.  Everything
    that the page does with the search - the bookkeeping, the last step, the verdict - is the real thing."""
    from puffinzip import evolve

    def search(samples, seeds, progress=None, **_more):
        if seeds is None:
            seeds = [presets.get(name) for name in evolve.DEFAULT_SEEDS]
        assert len(seeds) == len(starts)
        state = {"evaluations": 0, "seconds": 0.0, "input_bytes": sum(s.n for s in samples)}
        progress(dict(state, phase="seeds", done=0, total=len(seeds)))
        best = None
        for i, (rec, sizes) in enumerate(zip(seeds, starts)):
            state["evaluations"] += 1
            if sizes is None:
                progress(dict(state, phase="seeds", done=i + 1, total=len(seeds)))
                continue
            assert len(sizes) == len(samples)
            rec = recipe.validate(rec)
            progress(dict(state, phase="seeds", done=i + 1, total=len(seeds), recipe=rec, bytes=sum(sizes), sizes=sizes))
            if best is None or sum(sizes) < best[0]:
                best = (sum(sizes), rec, sizes)
        seed_bytes = best[0]
        progress(dict(state, phase="search", bytes=best[0], seed_bytes=seed_bytes, improved=True, note="the start",
                      recipe=best[1], sizes=best[2]))
        for rec, sizes in finds:
            state["evaluations"] += 1
            improved = sum(sizes) < best[0]
            if improved:
                best = (sum(sizes), rec, sizes)
            progress(dict(state, phase="search", bytes=best[0], seed_bytes=seed_bytes, improved=improved, note="a change",
                          recipe=best[1], sizes=best[2]))
        return {"recipe": best[1], "bytes": best[0], "seed_bytes": seed_bytes, "input_bytes": state["input_bytes"],
                "evaluations": state["evaluations"], "seconds": 0.5, "history": [], "interrupted": stopped,
                "sizes": list(best[2])}

    monkeypatch.setattr(evolve, "evolve", search)


def _two_files(site, name, seed):
    datas = [text(6000, seed + i) for i in range(2)]
    return datas, [site.upload("%s-%d.txt" % (name, i), data)["id"] for i, data in enumerate(datas)]


def _described(site, name):
    return [m for m in site.state()["models"] if m["id"] == "saved:" + name][0]["description"]


def _saved_recipe(site, name):
    details = site.json("GET", "/api/models/" + quote("saved:" + name, safe=""), expect=200)[1]
    return recipe.to_bytes(recipe.from_json(details["json"]))


@pytest.mark.skipif(not FAST, reason="compresses a few dozen times")
def test_what_a_search_found_is_measured_on_real_files(site, monkeypatch):
    from puffinzip import evolve

    datas = {"whole.txt": text(700, 1), "cut.txt": text(1000, 2), "large.txt": text((1 << 20) + 5000, 3)}
    entries = {}
    for name, data in datas.items():
        entry = site.app.file(site.upload(name, data)["id"])
        entries[os.path.basename(entry.path)] = entry
    samples = evolve.load_samples([e.path for e in entries.values()], sample_bytes=700, max_total=10000, seed=1)
    pairs = [(smp, entries[smp.name]) for smp in samples]
    assert sorted((e.name, smp.n) for smp, e in pairs) == [("cut.txt", 700), ("large.txt", 700), ("whole.txt", 700)]
    rec, per_file = _custom(1)
    other, other_per_file = _weak()
    job = webui.Job("evolve", {}, [], "a search")
    job.state = "running"

    def expected(smp, entry, per, **how):
        data = datas[entry.name][smp.start:smp.start + smp.n]
        if entry.size > codec.PRIMER_LIMIT:
            how["primer"] = False                        # a file of that size is compressed without the primer
        blob = puffinzip.compress(data, **how)
        frame = puffinzip.info(blob)[0]
        size = len(blob)
        if frame["method"] == "model+recipe":            # a piece carries its share of the model, not all of it
            size -= int(round(per * (1.0 - smp.n / float(entry.size))))
            return size, "custom recipe"
        return size, frame.get("preset", frame["method"])

    mine = [{"recipe": rec, "carried": per_file}, {"recipe": other, "carried": other_per_file}]
    tiny = {"name": "tiny", "how": {"preset": "tiny"}, "carried": 0}
    others = [{"name": "Automatic", "how": {"preset": "auto"}, "carried": 0},
              {"name": "another", "how": {"recipe": other}, "carried": other_per_file}, tiny]
    res = site.app._as_files(job, pairs, mine, others)
    assert job.public()["stage"].startswith("Checking the result") and job.public()["fraction"] == 1.0
    assert [m["name"] for m in res["mine"]] == ["recipe 1 of the search", "recipe 2 of the search"]
    assert [o["name"] for o in res["others"]] == ["Automatic", "another", "tiny"]
    for way, how, per in ((res["mine"][0], {"recipe": rec}, per_file), (res["mine"][1], {"recipe": other}, other_per_file),
                          (res["others"][0], {}, 0), (res["others"][1], {"recipe": other}, other_per_file),
                          (res["others"][2], {"preset": "tiny"}, 0)):
        for i, (smp, entry) in enumerate(pairs):
            size, model = expected(smp, entry, per, **how)
            assert way["sizes"][i] == size, (way["name"], entry.name)
            assert "models" not in way or way["models"][i] == model, (way["name"], entry.name)
        assert way["bytes"] == sum(way["sizes"])
    assert "models" not in res["mine"][0] and res["others"][1]["models"] == ["custom recipe"] * 3
    assert res["others"][2]["models"] == ["tiny"] * 3
    whole = [i for i, (_smp, e) in enumerate(pairs) if e.name == "whole.txt"][0]
    assert res["mine"][0]["sizes"][whole] == len(puffinzip.compress(datas["whole.txt"], recipe=rec))      # exactly the file
    assert res["others"][0]["sizes"][whole] == len(puffinzip.compress(datas["whole.txt"]))
    assert puffinzip.info(puffinzip.compress(datas["whole.txt"]))[0]["primer"]             # (small files get the primer)

    # the step also runs for a job that was asked to stop - but not while PuffinZip is being closed
    job.cancel = True
    assert [o["name"] for o in site.app._as_files(job, pairs, mine[:1], [tiny])["others"]] == ["tiny"]
    site.app._closing = True
    try:
        assert site.app._as_files(job, pairs, mine[:1], [tiny]) is None
    finally:
        site.app._closing = False

    # a model that does not fit into the memory there is for a model here is nothing to compare with ...
    big = {"name": "text-code", "how": {"preset": "text-code"}, "carried": 0}
    monkeypatch.setattr(site.app, "memory", 8 << 20)
    with pytest.raises(puffinzip.MemoryLimitError):
        puffinzip.compress(datas["whole.txt"], preset="text-code", memory=site.app.memory)
    assert [o["name"] for o in site.app._as_files(job, pairs, mine[:1], [big, tiny])["others"]] == ["tiny"]
    with pytest.raises(puffinzip.MemoryLimitError):          # ... but there must be something to compare with,
        site.app._as_files(job, pairs, mine[:1], [big])
    with pytest.raises(puffinzip.MemoryLimitError):          # and a recipe that cannot be used is no result
        site.app._as_files(job, pairs, [{"recipe": presets.get("text-code"), "carried": 0}], [tiny])


@pytest.mark.skipif(not FAST, reason="the search needs the compiled kernel")
def test_a_search_result_must_win_on_real_files_to_be_kept(site, monkeypatch):
    ids = [site.upload("n-%d.txt" % i, text(30000, 80 + i))["id"] for i in range(2)]
    search = dict(kind="evolve", files=ids, start=["tiny"], minutes=5, max_evaluations=40, workers=1, seed=3,
                  sample_kb=16, total_mb=0.05)

    def lost(job, pairs, mine, others):
        assert [(o["name"], o["how"], o["carried"]) for o in others] == [("tiny", {"preset": "tiny"}, 0)]
        assert 1 <= len(mine) <= webui.CANDIDATES and all(m["carried"] > 0 for m in mine) and len(pairs) == 2
        return {"mine": [{"name": "a recipe", "bytes": 1001, "sizes": [501, 500]} for _m in mine],
                "others": [{"name": "tiny", "bytes": 1000, "sizes": [500, 500], "models": ["tiny", "tiny"]}]}

    monkeypatch.setattr(site.app, "_as_files", lost)
    done = site.wait(site.start(name="loser", **search)["id"], 600)
    res = done["result"]
    assert done["state"] == "done" and res["finished"]
    assert res["bytes"] < res["seed_bytes"]                  # by the search's own measure it had looked better
    assert not res["improved"] and res["saved"] is None and res["model"] is None and "recipe_text" not in res
    assert res["as_files"]["bytes"] == 1001 and res["as_files"]["seed_bytes"] == 1000 and res["unchecked"] is None
    assert not [m for m in site.state()["models"] if m["kind"] == "saved"]

    # when that last step does not happen, the model is kept on the search's word - and says so
    def broken(*args):
        raise RuntimeError("no luck")

    for step, why, words in ((lambda *args: None, "stopped", "the search was stopped before that last step had finished"),
                             (broken, "failed", "that last step failed")):
        monkeypatch.setattr(site.app, "_as_files", step)
        done = site.wait(site.start(name="unchecked", new=True, **search)["id"], 600)
        res = done["result"]
        assert done["state"] == "done" and res["improved"] and res["saved"] == "unchecked" and res["as_files"] is None
        assert res["unchecked"] == why and ("no luck" in "".join(done["log"])) == (why == "failed")
        assert res["bytes"] == res["history"][-1]["bytes"] < res["seed_bytes"]       # the best by the search's measure
        said = _described(site, "unchecked")
        assert "By the search's own measure" in said and "not checked by compressing the samples as files: " + words in said
        assert "less than tiny, the model the search started from" in said
        site.json("DELETE", "/api/models/unchecked", expect=200)
    monkeypatch.undo()

    # without a starting model the result has to beat Automatic and every built-in model, on the files as they are
    datas = [text(12000, 60 + i) for i in range(2)]
    ids = [site.upload("w-%d.txt" % i, data)["id"] for i, data in enumerate(datas)]
    done = site.wait(site.start(name="general", **dict(search, files=ids, start=[], max_evaluations=24))["id"], 600)
    res = done["result"]
    from puffinzip import evolve
    assert done["state"] == "done" and res["seed_name"] in evolve.DEFAULT_SEEDS and res["files"] == 2.0
    real = res["as_files"]
    if real is None:                                         # the search came up with nothing: nothing to check
        assert not res["found"] and not res["improved"] and res["saved"] is None and res["bytes"] == res["seed_bytes"]
    else:
        assert real["alternatives"] == 1 + len(evolve.DEFAULT_SEEDS) and real["tested"] == res["found"] >= 1
        sizes = {name: [len(puffinzip.compress(data, preset=name)) for data in datas]
                 for name in ("auto",) + evolve.DEFAULT_SEEDS}
        least = min(sum(s) for s in sizes.values())
        assert real["seed_bytes"] == least
        if sum(sizes["auto"]) == least:
            assert (real["versus"], real["seed_name"], real["seed_sizes"]) == ("auto", "Automatic", sizes["auto"])
        else:
            assert real["versus"] == "builtin" and real["auto_bytes"] == sum(sizes["auto"])
            assert real["seed_sizes"] == sizes[real["seed_name"]]
        assert res["improved"] == (real["bytes"] < real["seed_bytes"]) == (res["saved"] is not None)
        if res["saved"]:
            assert ("with Automatic" if real["versus"] == "auto" else "with the built-in model") in _described(site, "general")
            site.json("DELETE", "/api/models/" + res["saved"], expect=200)
    _forget_searches(site)


@pytest.mark.skipif(not FAST, reason="the search needs the compiled kernel")
def test_a_search_must_beat_every_model_it_started_from(site, monkeypatch):
    datas, ids = _two_files(site, "every", 30)
    roomy, roomy_per_file = _custom(1)
    found, per_file = _custom(2)
    _add_model(site, "roomy", roomy)
    # By the content alone "roomy" is the best start, and the recipe found beats it.  With what a model of one's own
    # adds to each of the two files, the built-in model is ahead of both: it is the yardstick, and the one to beat.
    _scripted_search(monkeypatch, starts=[[2900, 2900], [2950, 2950]], finds=[(found, [2890, 2890])])
    done = site.wait(site.start(kind="evolve", files=ids, name="every", start=["saved:roomy", "tiny"])["id"], 120)
    res = done["result"]
    assert done["state"] == "done" and res["finished"] and res["files"] == 2.0
    assert 5900 < 5800 + 2 * roomy_per_file
    assert (res["seed_name"], res["seed_bytes"], res["seed_extra"]) == ("tiny", 5900, 0)
    assert res["found"] == 1 and len(res["history"]) == 1 and res["data_bytes"] == 5780
    assert (res["bytes"], res["extra"], res["carried"]) == (5780 + 2 * per_file, 2 * per_file, per_file)
    real = res["as_files"]
    assert (real["versus"], real["seed_name"], real["tested"], real["alternatives"]) == ("start", "tiny", 1, 2)
    assert real["seed_sizes"] == [len(puffinzip.compress(data, preset="tiny")) for data in datas]
    assert real["seed_models"] == ["tiny", "tiny"]
    assert real["sizes"] == [len(puffinzip.compress(data, recipe=found)) for data in datas]
    assert real["bytes"] == real["seed_bytes"] + 2 * per_file    # (it codes like "tiny", and travels in every file)
    assert not res["improved"] and res["saved"] is None and res["unchecked"] is None
    log = "\n".join(done["log"])
    assert "bytes with recipe 1 of the search" in log and "bytes with roomy" in log and "bytes with tiny" in log
    site.json("DELETE", "/api/models/roomy", expect=200)
    assert not [m for m in site.state()["models"] if m["kind"] == "saved"]


@pytest.mark.skipif(not FAST, reason="the search needs the compiled kernel")
def test_the_files_decide_and_not_what_the_search_thought(site, monkeypatch):
    datas, ids = _two_files(site, "decide", 40)
    weak, weak_per_file = _weak()
    good, per_file = _custom(1)
    _add_model(site, "weak", weak)
    assert per_file > weak_per_file + 1

    # the search's own measure says no: the recipe saves one byte of content and adds more than that to every file.
    # The files say yes, by far.
    _scripted_search(monkeypatch, starts=[[3000, 3000]], finds=[(good, [2999, 3000])])
    done = site.wait(site.start(kind="evolve", files=ids, name="yes", start=["saved:weak"])["id"], 120)
    res = done["result"]
    assert done["state"] == "done"
    assert res["seed_bytes"] == 6000 + 2 * weak_per_file < res["bytes"] == 5999 + 2 * per_file and len(res["history"]) == 1
    real = res["as_files"]
    assert real["sizes"] == [len(puffinzip.compress(data, recipe=good)) for data in datas]
    assert real["seed_sizes"] == [len(puffinzip.compress(data, recipe=weak)) for data in datas]
    assert real["bytes"] < real["seed_bytes"] and res["improved"] and res["saved"] == "yes" and res["model"] == "saved:yes"
    assert "Compressed as files, they take %s bytes with this model and %s bytes with weak, the model the search started " \
           "from" % ("{:,}".format(real["bytes"]), "{:,}".format(real["seed_bytes"])) in _described(site, "yes")
    assert _saved_recipe(site, "yes") == recipe.to_bytes(good)
    site.json("DELETE", "/api/models/yes", expect=200)

    # the search's own measure says yes, and by a lot.  The files say no: nothing is kept, and the page gets the facts.
    _scripted_search(monkeypatch, starts=[[3000, 3000]], finds=[(good, [100, 100])])
    done = site.wait(site.start(kind="evolve", files=ids, name="no", start=["tiny"])["id"], 120)
    res = done["result"]
    assert done["state"] == "done"
    assert res["bytes"] == 200 + 2 * per_file < res["seed_bytes"] == 6000 and len(res["history"]) == 2
    real = res["as_files"]
    assert real["seed_sizes"] == [len(puffinzip.compress(data, preset="tiny")) for data in datas]
    assert real["bytes"] == real["seed_bytes"] + 2 * per_file
    assert not res["improved"] and res["saved"] is None and res["unchecked"] is None

    # of the recipes a search came up with, the one that does best as files is kept - not the one the search liked best
    poor, poor_per_file = _weak(1)
    _scripted_search(monkeypatch, starts=[[3000, 3000]], finds=[(good, [2990, 2990]), (poor, [2980, 2980])])
    done = site.wait(site.start(kind="evolve", files=ids, name="pick", start=["saved:weak"])["id"], 120)
    res = done["result"]
    assert done["state"] == "done" and res["found"] == 2
    assert res["history"][-1]["bytes"] == 5960 + 2 * poor_per_file < res["seed_bytes"]       # the search's favourite
    real = res["as_files"]
    assert real["tested"] == 2 and real["sizes"] == [len(puffinzip.compress(data, recipe=good)) for data in datas]
    assert res["saved"] == "pick" and _saved_recipe(site, "pick") == recipe.to_bytes(good)
    assert (res["bytes"], res["carried"], res["sizes"]) == (5980 + 2 * per_file, per_file, [2990, 2990])
    assert res["cost"] > 1.0                                 # (it is the larger model of the two, and says so)
    site.json("DELETE", "/api/models/pick", expect=200)

    # without a starting model: Automatic and every built-in model the search started from are the ones to beat
    from puffinzip import evolve
    _scripted_search(monkeypatch, starts=[[3000, 3000]] * len(evolve.DEFAULT_SEEDS), finds=[(good, [100, 100])])
    done = site.wait(site.start(kind="evolve", files=ids, name="general")["id"], 120)
    res = done["result"]
    real = res["as_files"]
    assert done["state"] == "done" and real["alternatives"] == 1 + len(evolve.DEFAULT_SEEDS)
    sizes = {name: [len(puffinzip.compress(data, preset=name)) for data in datas] for name in ("auto",) + evolve.DEFAULT_SEEDS}
    assert real["seed_bytes"] == min(sum(s) for s in sizes.values()) < real["bytes"] and res["saved"] is None
    log = "\n".join(done["log"])
    assert all("bytes with " + name in log for name in ("Automatic",) + evolve.DEFAULT_SEEDS)

    # ... and when one built-in model does better for all files than Automatic, that one is the one to beat
    def one_model_is_best(job, pairs, mine, others):
        assert [o["name"] for o in others] == ["Automatic"] + list(evolve.DEFAULT_SEEDS)
        assert [o["how"] for o in others] == [{"preset": "auto"}] + [{"preset": name} for name in evolve.DEFAULT_SEEDS]
        return {"mine": [{"name": "a recipe", "bytes": 980, "sizes": [490, 490]}],
                "others": [{"name": o["name"], "bytes": 1000 - 10 * (i == 2), "sizes": [500, 500 - 10 * (i == 2)],
                            "models": [o["name"]] * 2} for i, o in enumerate(others)]}

    monkeypatch.setattr(site.app, "_as_files", one_model_is_best)
    done = site.wait(site.start(kind="evolve", files=ids, name="general")["id"], 120)
    res = done["result"]
    real = res["as_files"]
    assert (real["versus"], real["seed_name"], real["seed_bytes"], real["auto_bytes"]) == \
        ("builtin", evolve.DEFAULT_SEEDS[1], 990, 1000)
    assert res["saved"] == "general"
    assert "980 bytes with this model and 990 bytes with the built-in model %s: 1.01 %% less." % evolve.DEFAULT_SEEDS[1] \
        in _described(site, "general")
    site.json("DELETE", "/api/models/general", expect=200)
    site.json("DELETE", "/api/models/weak", expect=200)
    assert not [m for m in site.state()["models"] if m["kind"] == "saved"]


def test_a_text_that_must_be_short_ends_with_a_whole_sentence():
    parts = ["One.", "Two two.", "Three three three."]
    assert webui._sentences(parts, 400) == "One. Two two. Three three three."
    assert webui._sentences(parts, 13) == "One. Two two."
    assert webui._sentences(parts, 12) == "One."
    assert webui._sentences(parts, 3) == "One"               # (only a first sentence that is too long is ever cut)


@pytest.mark.skipif(not FAST, reason="the search needs the compiled kernel")
def test_what_a_model_says_about_itself_is_never_cut_in_the_middle(site, monkeypatch):
    datas, ids = _two_files(site, "said", 50)
    name = "a-model-with-a-name-of-forty-characters-"
    assert len(name) == 40
    good, per_file = _custom(1)
    _add_model(site, name, _weak()[0])
    monkeypatch.setattr(recipe, "MAX_DESCRIPTION", 330)
    monkeypatch.setattr(site.app, "_as_files", lambda *args: None)       # (the last step is cut short)
    _scripted_search(monkeypatch, starts=[[3000, 3000]], finds=[(good, [2000, 2000])])
    done = site.wait(site.start(kind="evolve", files=ids, name="said", start=["saved:" + name])["id"], 120)
    assert done["state"] == "done" and done["result"]["saved"] == "said" and done["result"]["unchecked"] == "stopped"
    said = _described(site, "said")
    assert len(said) <= 330 and said.endswith("the model the search started from.")
    # what must not be lost is that nobody checked; what the model adds to a file is the first thing to go
    assert "This was not checked by compressing the samples as files: the search was stopped before" in said
    assert "less than %s, the model the search started from." % name in said and "adds to every file" not in said
    monkeypatch.undo()
    for model in ("said", name):
        site.json("DELETE", "/api/models/" + model, expect=200)


@pytest.mark.skipif(not FAST, reason="the search needs the compiled kernel")
def test_a_model_of_its_own_must_earn_the_bytes_it_adds_to_every_file(site):
    ids = [site.upload("little-%d.txt" % i, text(400, 40 + i))["id"] for i in range(3)]
    done = site.wait(site.start(kind="evolve", files=ids, name="little", start=["tiny"], minutes=5, max_evaluations=60,
                                workers=1, seed=2)["id"], 600)
    res = done["result"]
    assert done["state"] == "done" and res["finished"] and res["files"] == 3.0 and res["seed_extra"] == 0
    # whatever the search found for the content: three files of 400 bytes cannot pay for a recipe of their own
    assert not res["improved"] and res["saved"] is None and len(res["history"]) == 1
    assert res["data_bytes"] <= res["seed_bytes"]
    real = res["as_files"]
    if res["found"]:                                         # ... which is not taken on trust: the files say so
        assert res["data_bytes"] < res["seed_bytes"] <= res["bytes"] and res["extra"] == 3 * res["carried"] > 0
        assert real["tested"] == res["found"] and real["bytes"] >= real["seed_bytes"]
        assert real["seed_sizes"] == [len(puffinzip.compress(text(400, 40 + i), preset="tiny")) for i in range(3)]
    else:
        assert real is None and res["bytes"] == res["seed_bytes"] and res["extra"] == 0
    assert not [m for m in site.state()["models"] if m["kind"] == "saved"]
    _forget_searches(site)


def test_the_stages_of_a_job_can_share_one_clock():
    job = webui.Job("evolve", {}, [], "a search")
    job.state, job.started = "running", time.time() - 30
    job.plan(0, 4)
    job.begin("measuring", clock=120.0)
    now = job.public()
    assert now["overall"] < 0.01 and 119 < now["eta"] <= 120 and now["step"] == 1
    job.begin("searching", clock=120.0, since=time.time() - 30)       # the time already spent counts
    now = job.public()
    assert 0.24 < now["overall"] < 0.27 and 89 < now["eta"] <= 90 and now["step"] == 2
    # the stage that finishes a job begins although the job was asked to stop
    job.cancel = True
    with pytest.raises(webui.Cancelled):
        job.begin("more of the same")
    job.begin("checking", closing=True)
    job.advance(0.5, closing=True)
    now = job.public()
    assert (now["stage"], now["step"], now["fraction"], now["overall"], now["eta"]) == ("checking", 3, 0.5, None, None)
    assert now["stopping"]
    with pytest.raises(webui.Cancelled):
        job.advance(0.6)


# ---------------------------------------------------------------------------
# searches that are kept, to be continued
# ---------------------------------------------------------------------------

def _verdict(tested, mine_wins):
    """In the place of the last step of a search (``_as_files``): the recipes the search found come out smaller
    as files than every alternative (``mine_wins``) or larger - and then the model the search saved before is
    the best.  ``tested`` gets what each search was compared with."""
    size = {"before": 950, "start": 1000, "auto": 1000, "builtin": 1000}

    def as_files(job, pairs, mine, others):
        tested.append([(o["name"], o["kind"]) for o in others])
        own = 900 if mine_wins else 1100
        return {"mine": [{"name": "recipe %d" % i, "bytes": own + i, "sizes": [own + i - 500, 500]} for i in range(len(mine))],
                "others": [{"name": o["name"], "kind": o["kind"], "bytes": size[o["kind"]],
                            "sizes": [size[o["kind"]] - 500, 500], "models": ["tiny", "tiny"]} for o in others]}
    return as_files


def _kept(site, name):
    return [k for k in site.state()["searches"] if k["name"] == name][0]


@pytest.mark.skipif(not FAST, reason="the search needs the compiled kernel")
def test_a_search_is_kept_and_goes_on_where_it_stopped(site, monkeypatch):
    from puffinzip import evolve
    ids = [site.upload("on-%d.txt" % i, text(30000, 80 + i))["id"] for i in range(2)]
    plain = dict(kind="evolve", files=ids, name="goes-on", minutes=5, workers=1)
    tested = []
    monkeypatch.setattr(site.app, "_as_files", _verdict(tested, True))
    first = site.wait(site.start(start=["tiny"], max_evaluations=30, population=4, seed=3, sample_kb=16, total_mb=0.05,
                                 **plain)["id"], 600)
    res = first["result"]
    assert first["state"] == "done" and res["finished"] and res["evaluations"] == 30 and not res["resumed"]
    assert res["found"] >= 1 and res["saved"] == "goes-on" and not res["replaced"] and tested == [[("tiny", "start")]]
    # generation 0 is the model the search started from; after it, every 4 new recipes are a generation.  Their sizes
    # are the search's own measure, the content alone: by it the best of the population never gets worse.
    gens = res["generations"]
    assert [g["generation"] for g in gens] == list(range(1 + 29 // 4))
    assert gens[0]["tried"] == gens[0]["members"] == 1 and gens[0]["best"] == gens[0]["worst"] == res["seed_bytes"]
    for one, two in zip(gens, gens[1:]):
        assert two["tried"] == 4 and 0 <= two["joined"] <= 4 and two["evaluations"] == one["evaluations"] + 4
        assert two["best"] <= two["mean"] <= two["worst"] and 1 <= two["members"] <= 4 and two["best"] <= one["best"]
    assert gens[-1]["best"] < gens[0]["best"] and gens[-1]["best"] >= res["data_bytes"]
    # the population at the end, best first, and the way from the starting model to the best recipe
    team = res["population"]
    assert 1 <= len(team) <= 4 and len({m["id"] for m in team}) == len(team)
    assert [m["bytes"] for m in team] == sorted(m["bytes"] for m in team) and team[0]["bytes"] == res["data_bytes"]
    assert all(m["born"] <= res["generation"] + 1 for m in team)
    way = res["lineage"]
    assert res["lineage_steps"] == len(way) >= 2 and way[0]["parents"] == [] and way[0]["note"] == "seed tiny"
    for one, two in zip(way, way[1:]):
        assert two["parents"][0] == one["id"] and two["born"] >= one["born"]
    # ... and the search is kept, to be continued
    assert res["kept"] == {"name": "goes-on", "generation": gens[-1]["generation"], "evaluations": 30}
    kept = _kept(site, "goes-on")
    assert (kept["generation"], kept["evaluations"], kept["population"], kept["samples"]) == (gens[-1]["generation"], 30, 4, 2)
    assert kept["files"] == ["on-0.txt", "on-1.txt"] and kept["start"] == ["tiny"] and kept["model"] == "goes-on"
    assert not kept["busy"] and not kept["broken"]

    # a search that is continued keeps its starting models and its settings
    go_on = dict(plain, **{"continue": True})
    for key, value in (("start", ["fast"]), ("slowdown", 2.0), ("seed", 9), ("sample_kb", 8), ("total_mb", 1.0), ("new", True)):
        status, out = site.json("POST", "/api/jobs", dict(go_on, **{key: value}))
        assert status == 400 and "'%s' cannot be given" % key in out["error"]
    for change, answer in ((dict(name="never-kept"), 404), (dict(population=1), 400), (dict(population=257), 400)):
        assert site.json("POST", "/api/jobs", dict(go_on, **change))[0] == answer

    # with the same files it goes on exactly where it stopped: the yardstick, the chart and the generations go on
    more = site.wait(site.start(max_evaluations=12, **go_on)["id"], 600)
    res2 = more["result"]
    assert more["state"] == "done" and res2["resumed"] and res2["same_samples"] is True and more["params"]["population"] == 4
    assert res2["evaluations"] == 42 and (res2["seed_name"], res2["seed_bytes"]) == ("tiny", res["seed_bytes"])
    assert res2["history"][:len(res["history"])] == res["history"]
    assert all(two["bytes"] <= one["bytes"] for one, two in zip(res2["history"], res2["history"][1:]))  # (never up)
    gens2 = res2["generations"]
    assert gens2[:len(gens)] == gens and [g["generation"] for g in gens2] == list(range(1 + 41 // 4))
    # what it found has to beat the model it saved before, too - and then takes its place
    assert tested[-1] == [("tiny", "start"), ("goes-on", "before")]
    assert res2["as_files"]["against"] == [{"name": "tiny", "kind": "start"}, {"name": "goes-on", "kind": "before"}]
    assert res2["as_files"]["alternatives"] == 1                          # (the one model it started from)
    assert res2["saved"] == "goes-on" and res2["replaced"] and res2["model"] == "saved:goes-on"
    assert res2["kept"] == {"name": "goes-on", "generation": gens2[-1]["generation"], "evaluations": 42}
    said = _described(site, "goes-on")
    assert "with goes-on, the model this search saved before" in said
    assert "The search behind it has tried 42 recipes in %d generations." % gens2[-1]["generation"] in said
    details = site.json("GET", "/api/models/" + quote("saved:goes-on", safe=""), expect=200)[1]
    state = evolve.load_state(os.path.join(site.app.searches_dir, "goes-on.json"))
    assert state["extra"]["web"]["model"] == {"name": "goes-on", "digest": webui._digest(recipe.from_json(details["json"]))}
    assert [m["name"] for m in site.state()["models"] if m["kind"] == "saved"] == ["goes-on"]

    # when the model it saved before does better, that one stays as it is
    monkeypatch.setattr(site.app, "_as_files", _verdict(tested, False))
    third = site.wait(site.start(max_evaluations=4, **go_on)["id"], 600)
    res3 = third["result"]
    assert res3["as_files"]["versus"] == "before" and res3["as_files"]["seed_name"] == "goes-on"
    assert res3["saved"] is None and not res3["replaced"] and _described(site, "goes-on") == said
    assert _kept(site, "goes-on")["model"] == "goes-on"

    # a model that is no longer the one the search saved - here another recipe under its name - is never replaced
    site.json("DELETE", "/api/models/goes-on", expect=200)
    other, _per_file = _custom(7)
    _add_model(site, "goes-on", other)
    monkeypatch.setattr(site.app, "_as_files", _verdict(tested, True))
    fourth = site.wait(site.start(max_evaluations=4, **go_on)["id"], 600)
    assert tested[-1] == [("tiny", "start")]
    assert fourth["result"]["saved"] == "goes-on-2" and not fourth["result"]["replaced"]
    assert _saved_recipe(site, "goes-on") == recipe.to_bytes(other) and _kept(site, "goes-on")["model"] == "goes-on-2"
    at = fourth["result"]["kept"]

    # with other files its recipes are measured on those first; the yardstick, chart and generations begin anew
    others = [site.upload("else-%d.txt" % i, text(20000, 140 + i))["id"] for i in range(2)]
    fifth = site.wait(site.start(max_evaluations=10, **dict(go_on, files=others))["id"], 600)
    res5 = fifth["result"]
    assert fifth["state"] == "done" and res5["resumed"] and res5["same_samples"] is False
    assert [s["name"] for s in res5["samples"]] == ["else-0.txt", "else-1.txt"] and res5["evaluations"] == at["evaluations"] + 10
    assert res5["history"][0]["note"] == "the best starting model, on these samples" and res5["seed_name"] == "tiny"
    assert all(two["bytes"] <= one["bytes"] for one, two in zip(res5["history"], res5["history"][1:]))
    gens5 = res5["generations"]
    assert gens5[0]["generation"] == at["generation"] and gens5[0]["tried"] == gens5[0]["members"]
    assert [g["generation"] for g in gens5] == list(range(at["generation"], gens5[-1]["generation"] + 1))
    assert _kept(site, "goes-on")["files"] == ["else-0.txt", "else-1.txt"]

    # while it runs it cannot be started, continued or deleted a second time
    monkeypatch.setattr(site.app, "_as_files", lambda *args: None)
    job = site.start(**dict(go_on, minutes=30))
    deadline = time.time() + 120
    while not site.job(job["id"])["stage"].startswith("Searching"):        # (stopped before that, it is not run)
        assert time.time() < deadline
        time.sleep(0.02)
    assert _kept(site, "goes-on")["busy"]
    for body in (go_on, dict(plain, start=["tiny"], new=True)):
        status, out = site.json("POST", "/api/jobs", body)
        assert status == 409 and "running or waiting to run" in out["error"]
    status, out = site.json("DELETE", "/api/searches/goes-on")
    assert status == 409 and "stop it first" in out["error"]
    site.json("POST", "/api/jobs/%s/cancel" % job["id"], expect=200)
    done = site.wait(job["id"], 120)
    assert done["state"] == "done" and done["result"]["stopped_early"] and done["result"]["saved"] is None
    assert not _kept(site, "goes-on")["busy"]
    for name in ("goes-on", "goes-on-2"):
        site.json("DELETE", "/api/models/" + name, expect=200)
    _forget_searches(site)


def _hand_made_state(**web):
    """A small saved search, as ``evolve`` writes one (``web``: what the page keeps with it)."""
    import random
    from puffinzip import evolve
    rec = recipe.validate(recipe.clone(presets.get("tiny")))
    rng = random.Random(1).getstate()
    state = {"format": evolve.STATE_FORMAT, "version": evolve.STATE_VERSION, "puffinzip": puffinzip.__version__,
             "settings": {"population": 2, "speed_weight": 0.0, "max_complexity": 1000.0, "balance": False, "seed": 1,
                          "memory": 64 << 20},
             "samples": [{"name": "a.txt", "bytes": 1000, "digest": "0" * 32}], "input_bytes": 1000,
             "starts": [{"id": 1, "recipe": rec, "sizes": [500]}], "weights": None, "seed_bytes": 500,
             "seed_score": 500.0, "seed_complexity": evolve.complexity(rec), "evaluations": 1, "seconds": 1.5,
             "generation": 0, "current": {"tried": 0, "joined": 0, "improved": False, "note": ""}, "next_id": 2,
             "rng": [3, list(rng[1]), rng[2]], "seen": [evolve._key(rec)],
             "population": [{"id": 1, "parents": [], "born": 0, "note": "seed tiny", "bytes": 500.0, "sizes": [500],
                             "recipe": rec}],
             "tree": {"1": {"parents": [], "born": 0, "note": "seed tiny", "bytes": 500}}, "flying": [],
             "history": [{"evals": 1, "seconds": 0.0, "bytes": 500, "note": "seed tiny"}],
             "generations": [], "extra": {"web": dict({"start": ["tiny"], "files": ["a.txt"]}, **web)}}
    assert evolve.check_state(state)
    return state


def _put_search(site, name, state=None, raw=None):
    os.makedirs(site.app.searches_dir, exist_ok=True)
    with open(os.path.join(site.app.searches_dir, name + ".json"), "w") as fh:
        fh.write(raw if raw is not None else json.dumps(state))


def test_the_kept_searches_can_be_listed_and_deleted(site, monkeypatch):
    folder = site.app.searches_dir
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "damaged.json"), "w") as fh:
        fh.write('{"format": "puffinzip-search", "version": 1}')
    with open(os.path.join(folder, "notes.txt"), "w") as fh:             # (not a search: not listed, not touched)
        fh.write("a note")
    listed = site.json("GET", "/api/searches", expect=200)[1]["searches"]
    assert [k["name"] for k in listed] == ["damaged"] and listed[0]["broken"] and not listed[0]["busy"]
    assert site.state()["searches"] == listed and site.state()["folders"]["searches"] == folder

    # Whatever a file holds - numbers of 400 digits, characters that count as digits, NaN - the page goes on working
    # and lists it as broken, so that it can be deleted.
    good = _hand_made_state()
    huge = json.loads(json.dumps(good))
    huge["seconds"] = 10 ** 400
    odd = json.loads(json.dumps(good))
    odd["tree"]["\u00b2"] = {"parents": [], "born": 0, "note": "", "bytes": 1}
    nan = json.loads(json.dumps(good))
    nan["extra"]["note"] = float("nan")                                  # (json writes it as NaN, and reads it)
    for name, state in (("huge", huge), ("odd", odd), ("nan", nan)):
        _put_search(site, name, state)
    _put_search(site, "settings", raw='{"format": "puffinzip-search", "version": 1, "settings": {"population": 8, '
                                      '"speed_weight": 1%s}}' % ("0" * 400))
    # ... and what the page keeps with a search is read with the same care: a size it cannot use is not used
    _put_search(site, "big-numbers", _hand_made_state(total_mb=10 ** 400, slowdown=10 ** 400, sample_kb=10 ** 400,
                                                      bytes=10 ** 400, history=[{"evaluations": 1, "bytes": 2,
                                                                                 "seconds": 10 ** 400, "note": "x"}]))
    status, listed = site.json("GET", "/api/searches")
    assert status == 200
    broken = {k["name"]: k["broken"] for k in listed["searches"]}
    assert set(broken) == {"damaged", "huge", "odd", "nan", "settings", "big-numbers"}
    assert broken["big-numbers"] is None and all(broken[n] for n in broken if n != "big-numbers")
    assert "what was kept with it" in broken["nan"] and "settings" in broken["settings"]
    assert site.request("GET", "/api/state")[0] == 200
    numbers = webui.App._web_part(evolve_state := site.app.load_search("big-numbers"))
    assert (numbers["total_mb"], numbers["slowdown"], numbers["sample_kb"], numbers["bytes"]) == (3.0, 1.15, 256, None)
    assert numbers["history"] == [] and evolve_state["seconds"] == 1.5
    # a file that cannot be used for a reason nobody thought of is listed as broken as well
    real = webui.App._web_part

    def surprise(state):
        if state["extra"]["web"].get("files") == ["surprise.txt"]:
            raise RuntimeError("something nobody thought of")
        return real(state)

    monkeypatch.setattr(webui.App, "_web_part", staticmethod(surprise))
    _put_search(site, "surprise", _hand_made_state(files=["surprise.txt"]))
    status, listed = site.json("GET", "/api/searches")
    assert status == 200 and [k["broken"] for k in listed["searches"] if k["name"] == "surprise"] == [
        "the saved search cannot be used (RuntimeError)"]
    assert site.request("GET", "/api/state")[0] == 200
    monkeypatch.setattr(webui.App, "_web_part", staticmethod(real))
    for name in ("huge", "odd", "nan", "settings", "big-numbers", "surprise"):
        site.json("DELETE", "/api/searches/" + name, expect=200)

    if FAST:
        entry = site.upload("some.txt", text(3000, 5))
        status, out = site.json("POST", "/api/jobs", dict(kind="evolve", files=[entry["id"]], name="damaged",
                                                          **{"continue": True}))
        assert status == 400 and "The search damaged cannot be continued" in out["error"]
        # a new search cannot take its name unasked; asked (new), it takes its place
        new = dict(kind="evolve", files=[entry["id"]], name="damaged", start=["tiny"], minutes=1, max_evaluations=1,
                   workers=1)
        status, out = site.json("POST", "/api/jobs", new)
        assert status == 409 and "is kept from before, but it cannot be continued (the saved search is damaged" in out["error"]
        assert "Start a new search in its place, or give this one another name." in out["error"]
        assert site.wait(site.start(new=True, **new)["id"], 300)["state"] == "done"
        assert _kept(site, "damaged")["broken"] is None
    for bad in ("..", "../models/x", "a b", "-x", "x" * 41, "con"):
        assert site.request("DELETE", "/api/searches/" + quote(bad, safe=""))[0] in (400, 404)
    assert site.request("POST", "/api/searches/damaged")[0] == 405 and site.request("GET", "/api/searches/damaged")[0] == 405
    site.json("DELETE", "/api/searches/damaged", expect=200)
    site.json("DELETE", "/api/searches/damaged", expect=404)
    assert site.state()["searches"] == [] and os.listdir(folder) == ["notes.txt"]
    os.remove(os.path.join(folder, "notes.txt"))


def _scripted_resume(monkeypatch, finds, keep=True):
    """Put a search in the place of the real one, for a search that is continued with the same samples: it reports the
    starting model as the state has it, then ``finds`` (a recipe and its content sizes) one after the other, each a
    new best by the search's own measure.  ``keep``: whether the state it returns can be written."""
    from puffinzip import evolve

    def search(samples, resume=None, progress=None, extra=None, **_more):
        assert resume is not None
        start = resume["starts"][0]
        yardstick = sum(start["sizes"])
        base = {"evaluations": resume["evaluations"], "seconds": resume["seconds"] + 1.0,
                "input_bytes": sum(s.n for s in samples), "generation": resume["generation"]}
        progress(dict(base, phase="resume", same_samples=True, done=0, total=0,
                      starts=[{"recipe": start["recipe"], "bytes": yardstick, "sizes": start["sizes"]}]))
        for i, (rec, sizes) in enumerate(finds):
            base["evaluations"] += 1
            progress(dict(base, phase="search", bytes=sum(sizes), seed_bytes=yardstick, improved=True,
                          note="change %d" % i, recipe=rec, sizes=sizes))
        rec, sizes = finds[-1]
        state = dict(resume, evaluations=base["evaluations"], extra=dict(resume["extra"], **(extra or {}))) if keep \
            else {"not": float("nan")}
        return {"recipe": rec, "bytes": sum(sizes), "seed_bytes": yardstick, "input_bytes": base["input_bytes"],
                "evaluations": base["evaluations"], "seconds": base["seconds"], "history": [], "interrupted": False,
                "sizes": list(sizes), "generation": resume["generation"], "state": state}

    monkeypatch.setattr(evolve, "evolve", search)


@pytest.mark.skipif(not FAST, reason="the search needs the compiled kernel")
def test_the_chart_of_a_continued_search_never_steps_up(site, monkeypatch):
    """The chart counts what a model adds to every file; the search ranks the content alone.  So a search that is
    continued may go on with a recipe whose total is larger than the best point of its chart: a later recipe that
    beats that one, but not the chart, adds no point."""
    from puffinzip import evolve
    ids = [site.upload("steps-%d.txt" % i, text(6000, 300 + i))["id"] for i in range(2)]
    plain = dict(kind="evolve", files=ids, name="steps", minutes=5, workers=1)
    monkeypatch.setattr(site.app, "_as_files", _verdict([], True))
    first = site.wait(site.start(start=["tiny"], max_evaluations=2, population=2, sample_kb=16, total_mb=0.05,
                                 **plain)["id"], 300)
    assert first["state"] == "done"
    # the chart as the search kept it: the start, then a recipe that was cheap to carry
    path = os.path.join(site.app.searches_dir, "steps.json")
    state = evolve.load_state(path)
    start = first["result"]["seed_bytes"]
    assert start == sum(state["starts"][0]["sizes"])                    # (a built-in model: a file carries nothing)
    low = start - 1000
    state["extra"]["web"]["history"] = [{"seconds": 0.0, "evaluations": 1, "bytes": start, "note": "the start"},
                                        {"seconds": 1.0, "evaluations": 2, "bytes": low, "note": "cheap to carry"}]
    evolve.save_state(state, path)
    # a recipe of its own, which every file carries: its total is above the chart's last point, below the start;
    # then one that beats it - but not the chart
    heavy, carry = _custom(11)
    charge = int(round(first["result"]["files"] * carry))
    content = low + 300 - charge
    _scripted_resume(monkeypatch, [(heavy, [content - 100, 100]), (heavy, [content - 105, 100])], keep=False)
    job = site.wait(site.start(max_evaluations=2, **dict(plain, **{"continue": True}))["id"], 300)
    res = job["result"]
    assert job["state"] == "done" and res["resumed"] and res["finished"]
    assert [p["bytes"] for p in res["history"]] == [start, low]          # (no point above the last one)
    assert res["bytes"] == low + 300                                    # (what this run kept, by its total)
    # the state could not be written: the job says so and ends as it should - the search is just not kept again
    assert res["kept"] is None and any("could not be kept" in line for line in job["log"])
    for name in [m["name"] for m in site.state()["models"] if m["kind"] == "saved"]:
        site.json("DELETE", "/api/models/" + name, expect=200)
    _forget_searches(site)


@pytest.mark.skipif(not FAST, reason="the search needs the compiled kernel")
def test_the_same_files_in_another_order_give_the_same_samples(site, monkeypatch):
    """A search cuts its samples from the files in an order of their own: the same files, chosen in another order or
    sent to the page once more, give the same samples - also two different files of the same name."""
    monkeypatch.setattr(site.app, "_as_files", lambda *args: None)
    datas = [text(17000, 400), text(17000, 401), records(17000, 12, 402)]
    a = site.upload("a.txt", datas[0])["id"]
    b = site.upload("b.txt", datas[1])["id"]
    c = site.upload("a.txt", datas[2])["id"]                             # (another file with the same name)
    plain = dict(kind="evolve", name="order", minutes=5, workers=1)
    first = site.wait(site.start(files=[a, b, c], start=["tiny"], max_evaluations=3, population=2, sample_kb=4,
                                 total_mb=0.05, **plain)["id"], 300)
    assert first["state"] == "done"
    again = [site.upload("b.txt", datas[1])["id"], site.upload("a.txt", datas[2])["id"],
             site.upload("a.txt", datas[0])["id"]]
    more = site.wait(site.start(files=again, max_evaluations=3, **dict(plain, **{"continue": True}))["id"], 300)
    assert more["state"] == "done" and more["result"]["same_samples"] is True
    assert more["result"]["samples"] == first["result"]["samples"]
    assert more["result"]["generations"][:len(first["result"]["generations"])] == first["result"]["generations"]
    _forget_searches(site)


def test_a_model_is_replaced_only_while_it_is_still_the_one_the_search_saved(site):
    """The model a search saved is replaced by a better one - but not when it was changed, or another model was put
    under its name, while the search ran: that one is the user's."""
    first, _c = _custom(21)
    second, _c = _custom(22)
    third, _c = _custom(23)
    assert site.app.save_model("kept", first) == "kept"
    assert site.app.save_model("kept", second, replace=True, expect=webui._digest(first)) == "kept"
    assert _saved_recipe(site, "kept") == recipe.to_bytes(second)
    # "kept" is no longer the model with that fingerprint: it stays, the new one gets a name of its own
    assert site.app.save_model("kept", third, replace=True, expect=webui._digest(first)) == "kept-2"
    assert _saved_recipe(site, "kept") == recipe.to_bytes(second) and _saved_recipe(site, "kept-2") == recipe.to_bytes(third)
    # a model that is gone leaves its place free
    site.json("DELETE", "/api/models/kept", expect=200)
    assert site.app.save_model("kept", third, replace=True, expect=webui._digest(first)) == "kept"
    for name in ("kept", "kept-2"):
        site.json("DELETE", "/api/models/" + name, expect=200)


@pytest.mark.skipif(not FAST, reason="the search needs the compiled kernel")
def test_a_model_changed_during_the_last_step_of_a_search_stays(site, monkeypatch):
    """The last step of a search - compressing the samples as files - takes a while.  If the model the search saved
    before is replaced by the user meanwhile, the search does not overwrite it: its new model gets a name of its own."""
    from puffinzip import evolve
    ids = [site.upload("last-%d.txt" % i, text(6000, 500 + i))["id"] for i in range(2)]
    plain = dict(kind="evolve", files=ids, name="last-step", minutes=5, workers=1)
    monkeypatch.setattr(site.app, "_as_files", lambda *args: None)
    assert site.wait(site.start(start=["tiny"], max_evaluations=2, population=2, sample_kb=16, total_mb=0.05,
                                **plain)["id"], 300)["state"] == "done"
    for name in [m["name"] for m in site.state()["models"] if m["kind"] == "saved"]:
        site.json("DELETE", "/api/models/" + name, expect=200)
    # the model this search saved before
    own, _c = _custom(30)
    _add_model(site, "last-step", own)
    path = os.path.join(site.app.searches_dir, "last-step.json")
    state = evolve.load_state(path)
    state["extra"]["web"]["model"] = {"name": "last-step", "digest": webui._digest(own)}
    evolve.save_state(state, path)

    mine, _c = _custom(31)
    winning = _verdict([], True)

    def meanwhile(job, pairs, found, others):
        assert [o["kind"] for o in others][-1] == "before"
        # while the samples are compressed as files, the user deletes the model and puts a recipe of their own there
        site.json("DELETE", "/api/models/last-step", expect=200)
        _add_model(site, "last-step", mine)
        return winning(job, pairs, found, others)

    monkeypatch.setattr(site.app, "_as_files", meanwhile)
    better, _c = _custom(32)
    _scripted_resume(monkeypatch, [(better, [1000, 100])])
    job = site.wait(site.start(max_evaluations=2, **dict(plain, **{"continue": True}))["id"], 300)
    res = job["result"]
    assert job["state"] == "done" and res["found"] == 1
    assert res["saved"] == "last-step-2" and not res["replaced"]
    assert _saved_recipe(site, "last-step") == recipe.to_bytes(mine)
    assert _saved_recipe(site, "last-step-2") == recipe.to_bytes(better)
    assert any("The model last-step was changed while the search ran" in line for line in job["log"])
    assert _kept(site, "last-step")["model"] == "last-step-2"
    for name in ("last-step", "last-step-2"):
        site.json("DELETE", "/api/models/" + name, expect=200)
    _forget_searches(site)


def test_a_model_is_compared_with_automatic_beside_it(site):
    datas = {"x.txt": text(SMALL, 31), "y.bin": records(SMALL, 12, 32)}
    ids = [site.upload(name, data)["id"] for name, data in datas.items()]
    job = site.wait(site.start(kind="compare", files=ids, model="tiny", also_auto=True)["id"])
    assert job["state"] == "done", job
    res = job["result"]
    assert res["model"] == "tiny" and res["also_auto"] is True
    for row in res["rows"]:
        data = datas[row["name"]]
        assert row["puffinzip"]["size"] == len(puffinzip.compress(data, preset="tiny"))
        assert row["auto"]["size"] == len(puffinzip.compress(data)) and row["auto"]["models"]
    tot = res["totals"]["auto"]
    assert tot["size"] == sum(r["auto"]["size"] for r in res["rows"])
    assert tot["wins"] == sum(r["puffinzip"]["size"] < r["auto"]["size"] for r in res["rows"])
    assert tot["losses"] == sum(r["puffinzip"]["size"] > r["auto"]["size"] for r in res["rows"])
    # a model of one's own is measured the same way
    rec, _per_file = _custom(3)
    _add_model(site, "mine", rec)
    mine = site.wait(site.start(kind="compare", files=ids[:1], model="saved:mine", also_auto=True)["id"])
    assert mine["state"] == "done" and mine["result"]["model"] == "saved:mine"
    assert mine["result"]["rows"][0]["puffinzip"]["size"] == len(puffinzip.compress(datas["x.txt"], recipe=rec))
    assert mine["result"]["rows"][0]["auto"]["size"] == res["rows"][0]["auto"]["size"]
    site.json("DELETE", "/api/models/mine", expect=200)
    # with Automatic as the model there is nothing to put beside it
    again = site.wait(site.start(kind="compare", files=ids[:1], also_auto=True)["id"])
    assert again["result"]["also_auto"] is False and "auto" not in again["result"]["rows"][0]
    assert "auto" not in again["result"]["totals"]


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
    assert not POSIX or os.path.isfile(work + ".lock")
    t0 = time.time()
    _close(client)
    assert time.time() - t0 < 20 and not os.path.exists(work) and not os.path.exists(work + ".lock")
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


@pytest.mark.skipif(not FAST, reason="the search needs the compiled kernel")
def test_closing_during_a_search_keeps_the_model_it_has_found(tmp_path):
    client = _site(tmp_path)
    try:
        ids = [client.upload("s-%d.txt" % i, text(60000, 70 + i))["id"] for i in range(3)]
        job = client.start(kind="evolve", files=ids, name="overnight", start=["tiny"], minutes=600, workers=2, seed=5,
                           sample_kb=64, total_mb=0.2)
        deadline = time.time() + 300
        while len(client.job(job["id"])["result"].get("history", [])) < 2:
            assert time.time() < deadline
            time.sleep(0.05)
    finally:
        _close(client)
    assert client.app.job(job["id"]).state == "done"
    path = os.path.join(client.app.models_dir, "overnight.json")
    with open(path, encoding="utf-8") as fh:
        rec = recipe.from_json(fh.read())
    assert "the search was stopped before that last step had finished" in rec["description"]
    assert not os.path.exists(client.app.work_dir)
    # ... and the search itself, to be continued at the next start - knowing which model it saved
    from puffinzip import evolve
    state = evolve.load_state(os.path.join(client.app.searches_dir, "overnight.json"))
    assert state["extra"]["web"]["model"]["name"] == "overnight" and state["evaluations"] >= 2


# ---------------------------------------------------------------------------
# the program is ended from outside
# ---------------------------------------------------------------------------

def _environment(temp, fast=False):
    """For a program of its own: a temporary directory of its own, no browser, and - unless ``fast`` - the
    plain-Python kernel, which needs no time to get ready."""
    env = dict(os.environ, TMPDIR=str(temp), PYTHONUNBUFFERED="",
               PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
    for name in ("DISPLAY", "WAYLAND_DISPLAY", "PUFFINZIP_NO_JIT"):
        env.pop(name, None)
    if not fast:
        env["PUFFINZIP_NO_JIT"] = "1"
    return env


def _program(tmp, quiet=False, through=None, fast=False):
    """``puffinzip web`` as a program of its own with a temporary directory of its own.
    Returns (process, its temporary directory, the folder it made there, what it printed at the start).
    ``through``: Python code that starts the program in place of ``python -m puffinzip``."""
    temp = tmp / "temp"
    temp.mkdir(exist_ok=True)
    before = set(os.listdir(str(temp)))
    env = _environment(temp, fast)
    proc = subprocess.Popen([sys.executable] + (["-c", through] if through else ["-m", "puffinzip"])
                            + ["web", "--no-browser", "--port", "0", "--data-dir", str(tmp / "data")],
                            cwd=ROOT, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL if quiet else subprocess.PIPE)
    said = b""
    while b"Press Ctrl-C" not in said:
        line = proc.stdout.readline()
        assert line, (said, proc.poll())
        said += line
    folders = [n for n in set(os.listdir(str(temp))) - before if not n.endswith(".lock")]
    assert len(folders) == 1 and folders[0].startswith("puffinzip-web-")
    folder = str(temp / folders[0])
    assert os.path.isdir(folder) and os.path.isfile(folder + ".lock") and folder.encode() in said
    return proc, temp, folder, said.decode()


def _ask(said, method, path, body=None, expect=200):
    """Ask a running program for something, as the page does (``said``: what it printed at the start)."""
    port, token = re.search(r"http://127\.0\.0\.1:(\d+)/\?token=(\S+)", said).groups()
    conn = http.client.HTTPConnection("127.0.0.1", int(port), timeout=60)
    try:
        if body is not None and not isinstance(body, bytes):
            body = json.dumps(body).encode()
        conn.request(method, path, body=body, headers={"X-PuffinZip-Token": token})
        resp = conn.getresponse()
        data = resp.read()
        assert resp.status == expect, (resp.status, data[:300])
        return json.loads(data.decode())
    finally:
        conn.close()


def _give(said, name, data):
    """Give a running program a file, as the page does."""
    return _ask(said, "POST", "/api/files?name=" + quote(name), data, expect=201)["id"]


@pytest.mark.skipif(not POSIX, reason="signals as Linux and macOS have them")
@pytest.mark.parametrize("how", ["kill", "the terminal window is closed"])
def test_ending_the_program_from_outside_removes_the_copies_of_the_files(tmp_path, how):
    proc, temp, folder, said = _program(tmp_path, quiet=True)
    try:
        fid = _give(said, "private.txt", b"my own words")
        assert os.path.isfile(os.path.join(folder, fid))
        if how == "kill":
            proc.send_signal(signal.SIGTERM)
            rest = proc.stdout.read()
            assert b"Stopping PuffinZip" in rest
        else:
            proc.stdout.close()                          # nobody reads what it writes any more ...
            proc.send_signal(signal.SIGHUP)              # ... and it is told that its terminal is gone
        assert proc.wait(60) == 0
        assert os.listdir(str(temp)) == []               # the folder and its lock
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


# Starts the program so that, while it handles one end signal, the next one arrives - at every call and
# every line of the handling, a few levels deep, and not only when the timing happens to be unlucky.
_SIGNALS_INSIDE_EACH_OTHER = r"""
import atexit, runpy, signal, sys

install = signal.signal
left = [200]                                     # how many more signals are sent (so that it comes to an end)
deep = [0]                                       # how many handlers are running inside each other

def another(frame, event, arg):                  # called at every call, line and return while a handler runs
    if 0 < deep[0] < 4 and left[0] > 0:
        left[0] -= 1
        signal.raise_signal(signal.SIGHUP)       # (handled at the next opportunity: a few instructions later)
    return another

def interrupted(sig, handler):
    if not callable(handler):                    # SIG_DFL, SIG_IGN
        return install(sig, handler)
    def handle(*args):
        deep[0] += 1
        sys.settrace(another)
        try:
            return handler(*args)
        finally:
            deep[0] -= 1
            if not deep[0]:
                sys.settrace(None)
    return install(sig, handle)

signal.signal = interrupted
atexit.register(lambda: sys.stdout.write("signals inside each other: %d\n" % (200 - left[0])))
runpy.run_module("puffinzip", run_name="__main__", alter_sys=True)
"""


@pytest.mark.skipif(not POSIX, reason="signals as Linux and macOS have them")
def test_end_signals_that_arrive_inside_each_other_still_end_the_program(tmp_path):
    # Closing a terminal window sends the signal twice in the same instant (the system tells the program,
    # and so does the shell that started it); the end of a login session sends two different ones.  The
    # second then arrives while the first is being handled.  A handler that takes a lock waits for itself
    # then, for ever: the program stays, keeps serving the page, and only "kill -9" ends it.
    proc, temp, folder, said = _program(tmp_path, quiet=True, through=_SIGNALS_INSIDE_EACH_OTHER)
    try:
        fid = _give(said, "private.txt", b"my own words")
        assert os.path.isfile(os.path.join(folder, fid))
        proc.send_signal(signal.SIGTERM)
        try:
            code = proc.wait(30)
        except subprocess.TimeoutExpired:
            pytest.fail("the program did not end: its end signals are waiting for each other")
        rest = proc.stdout.read()
        assert code == 0 and b"Stopping PuffinZip" in rest
        assert int(re.search(rb"signals inside each other: (\d+)", rest).group(1)) >= 3
        assert os.listdir(str(temp)) == []               # the folder and its lock
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        proc.stdout.close()


def test_asking_for_the_end_takes_no_lock():
    # (what the test above shows from outside, here at the source: nothing in it can wait for anything)
    end = webui._End()
    assert not end.asked
    end.ask(signal.SIGTERM, None)                        # as a signal handler is called ...
    end.ask()                                            # ... and as the page's "Quit" calls it
    assert end.asked
    t0 = time.time()
    end.wait()
    assert time.time() - t0 < 1
    late = webui._End()
    threading.Timer(0.2, late.ask).start()
    late.wait()
    assert late.asked and 0.1 < time.time() - t0 < 5


@pytest.mark.skipif(not POSIX, reason="signals as Linux and macOS have them")
def test_what_a_killed_run_leaves_behind_is_removed_by_the_next_start(tmp_path, monkeypatch):
    proc, temp, folder, said = _program(tmp_path, quiet=True)
    try:
        fid = _give(said, "private.txt", b"my own words")
    finally:
        proc.kill()                                      # no chance to clean up
        proc.wait()
        proc.stdout.close()
    assert os.path.isfile(os.path.join(folder, fid)) and os.path.isfile(folder + ".lock")
    # things that look similar but are not leftovers of a run that has ended
    nobody = temp / "puffinzip-web-nobody"               # a folder without a lock: not known to be ours
    nobody.mkdir()
    alive = temp / "puffinzip-web-alive"                 # a lock that names a running program (this one)
    alive.mkdir()
    (temp / "puffinzip-web-alive.lock").write_bytes(b"%d\n" % os.getpid())
    kept = ["puffinzip-web-alive", "puffinzip-web-alive.lock", "puffinzip-web-nobody"]

    second, _temp, folder2, said = _program(tmp_path, quiet=True)
    try:
        assert "ended without a chance to clean up" in said and folder in said
        assert not os.path.exists(folder) and not os.path.exists(folder + ".lock")
        assert nobody.is_dir() and alive.is_dir()
        # ... and a start never touches the folder of a program that is running
        monkeypatch.setattr(tempfile, "tempdir", str(temp))
        assert webui.sweep_leftovers() == []
        assert os.path.isdir(folder2) and os.path.isfile(folder2 + ".lock")
        second.send_signal(signal.SIGTERM)
        assert second.wait(60) == 0
        assert sorted(os.listdir(str(temp))) == kept
    finally:
        if second.poll() is None:
            second.kill()
            second.wait()
        second.stdout.close()
    # a lock whose program is gone, found by a later start in this very process
    stale = temp / "puffinzip-web-stale"
    stale.mkdir()
    (stale / "copy-of-a-file").write_bytes(b"left behind")
    (temp / "puffinzip-web-stale.lock").write_bytes(b"%d\n" % proc.pid)
    assert webui.sweep_leftovers() == [str(stale)]
    assert sorted(os.listdir(str(temp))) == kept


@pytest.mark.skipif(not POSIX, reason="signals as Linux and macOS have them")
def test_a_signal_that_is_being_ignored_stays_ignored():
    # "nohup puffinzip web" asks for exactly that: the program is to survive its terminal
    calls = []
    old = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        before = webui._on_end_signals(lambda: calls.append("end"))
        try:
            assert signal.SIGHUP not in before and signal.getsignal(signal.SIGHUP) is signal.SIG_IGN
            if signal.SIGTERM in before:                 # (taken over only where nothing else handles it)
                os.kill(os.getpid(), signal.SIGTERM)
                time.sleep(0.05)
                assert calls == ["end"]
        finally:
            webui._restore(before)
        for sig, handler in before.items():
            assert signal.getsignal(sig) is handler
    finally:
        signal.signal(signal.SIGHUP, old)


def test_writing_to_a_terminal_that_is_gone_does_not_stop_anything(tmp_path):
    class Gone:
        def write(self, text):
            raise BrokenPipeError(32, "Broken pipe")

        def flush(self):
            raise AssertionError("not reached")

        def fileno(self):
            raise ValueError("no file")

    webui._tell(Gone(), "anybody there?")                # must not raise
    with open(str(tmp_path / "out"), "w") as fh:
        webui._tell(fh, "written")
    assert (tmp_path / "out").read_text() == "written"


# ---------------------------------------------------------------------------
# the page itself, in a real browser
# ---------------------------------------------------------------------------

def _browser():
    """``node``, if this computer can run a script in a real browser: Node.js, Playwright and its browser."""
    node = shutil.which("node")
    if node is None:
        return None
    probe = "process.exit(require('fs').existsSync(require('playwright').chromium.executablePath()) ? 0 : 1)"
    try:
        found = subprocess.run([node, "-e", probe], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return node if found.returncode == 0 else None


@pytest.mark.skipif(not POSIX or not FAST, reason="starts the program the way the other tests of this part do, and searches")
def test_the_evolve_tab_in_a_browser(tmp_path):
    """A search with its generations, the search continued, and a model of one's own trained further and benchmarked -
    the way a person does it on the page."""
    node = _browser()
    if node is None:
        pytest.skip("needs Node.js with Playwright and its browser")
    proc, _temp, folder, said = _program(tmp_path, fast=True)
    try:
        link = re.search(r"http://127\.0\.0\.1:\d+/\?token=\S+", said).group(0)
        files = [os.path.join(ROOT, name) for name in ("README.md", os.path.join("docs", "HOW_IT_WORKS.md"),
                                                       os.path.join("docs", "PUFFINZIP_WEB.md"))]
        run = subprocess.run([node, os.path.join(ROOT, "tests", "pz_page_evolve.js"), link] + files,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=900,
                             env=dict(os.environ, PZ_SEARCHES=str(tmp_path / "data" / "searches")))
        out = run.stdout.decode("utf-8", "replace")
        assert run.returncode == 0 and "all checks passed" in out and "FAIL" not in out, out
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            assert proc.wait(60) == 0
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            proc.stdout.close()
            proc.stderr.close()
    assert not os.path.exists(folder)


@pytest.mark.skipif(not POSIX, reason="starts the program the way the other tests of this part do")
def test_the_keyboard_on_the_page(tmp_path):
    """A key that is held down presses a button once (holding Enter on "Remove" used to empty the list), a question
    is not answered by the key that asked it, and the keyboard stays with its item when a list is rebuilt."""
    node = _browser()
    if node is None:
        pytest.skip("needs Node.js with Playwright and its browser")
    proc, _temp, folder, said = _program(tmp_path)
    try:
        link = re.search(r"http://127\.0\.0\.1:\d+/\?token=\S+", said).group(0)
        files = [os.path.join(ROOT, name) for name in ("README.md", "LICENSE", "pyproject.toml")]
        run = subprocess.run([node, os.path.join(ROOT, "tests", "pz_page_keys.js"), link] + files,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
        out = run.stdout.decode("utf-8", "replace")
        assert run.returncode == 0 and "all checks passed" in out and "FAIL" not in out, out
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            assert proc.wait(60) == 0
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            proc.stdout.close()
            proc.stderr.close()
    assert not os.path.exists(folder)
