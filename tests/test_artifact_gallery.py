import http.client
import json
import threading

import pytest

from cardioforger.diagnostics import artifact_gallery as gallery


def entry(tmp_path, identifier="20261026T010000Z", created="2026-10-26T01:00:00Z"):
    media = tmp_path / "source.mp4"
    media.write_bytes(bytes(range(64)))
    return {
        "id": identifier,
        "title": 'Echo <script>alert("x")</script>',
        "created_at": created,
        "summary": "Actual simulation & measured cost",
        "status": "experimental",
        "media": [{"source": str(media), "type": "video", "caption": "<b>not markup</b>"}],
        "facts": [{"label": "Depth", "value": "20 cm"}],
        "limits": ["Not clinical validation"],
        "plan": [{"title": "Contrast", "detail": "Calibrate brightness", "cost": "Unmeasured"}],
    }


def publish(tmp_path, entries):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"schema": 1, "entries": entries}))
    root = tmp_path / "site"
    gallery.publish(manifest, root)
    return root


def test_publish_escaped_self_contained_history_and_latest(tmp_path):
    first = entry(tmp_path)
    root = publish(tmp_path, [first])
    folder = root / "snapshots" / first["id"]
    original = (folder / "index.html").read_bytes()
    assert (folder / "media-00.mp4").read_bytes() == bytes(range(64))
    page = original.decode()
    assert "<script>" not in page and "&lt;script&gt;" in page
    assert "&lt;b&gt;not markup&lt;/b&gt;" in page
    assert 'src="media-00.mp4"' in page and "20 cm" in page and "Unmeasured" in page
    assert str(tmp_path) not in page + (folder / "entry.json").read_text()
    later = entry(tmp_path, "20261026T020000Z", "2026-10-26T02:00:00+00:00")
    publish(tmp_path, [later])
    assert (folder / "index.html").read_bytes() == original
    index = (root / "index.html").read_text()
    assert index.index(later["id"]) < index.index(first["id"])
    assert later["id"] in (root / "latest/index.html").read_text()
    older = entry(tmp_path, "20261025T235900Z", "2026-10-25T23:59:00Z")
    publish(tmp_path, [older])
    assert later["id"] in (root / "latest/index.html").read_text()
    with pytest.raises(ValueError, match="already published"):
        publish(tmp_path, [first])
    assert (folder / "index.html").read_bytes() == original


@pytest.mark.parametrize("change", [{"id": "../escape"}, {"created_at": ""}])
def test_reject_bad_identity_and_unzoned_time(tmp_path, change):
    value = entry(tmp_path)
    value.update(change)
    with pytest.raises(ValueError):
        publish(tmp_path, [value])
    assert not (tmp_path / "site").exists()


def test_duplicate_batch_and_failed_copy_leave_no_snapshot(tmp_path, monkeypatch):
    value = entry(tmp_path)
    with pytest.raises(ValueError, match="Duplicate"):
        publish(tmp_path, [value, value])

    def failed_copy(*args):
        raise OSError("test disk failure")

    monkeypatch.setattr(gallery.shutil, "copyfile", failed_copy)
    with pytest.raises(OSError, match="disk failure"):
        publish(tmp_path, [value])
    assert list((tmp_path / "site/snapshots").iterdir()) == []
    assert not (tmp_path / "site/index.html").exists()
    assert list((tmp_path / "site").glob(".publish-*")) == []


@pytest.fixture
def server(tmp_path):
    value = entry(tmp_path)
    root = publish(tmp_path, [value])
    (root / "empty").mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("private")
    (root / "escape.txt").symlink_to(secret)
    (root / "escape-dir").symlink_to(tmp_path, target_is_directory=True)
    service = gallery.create_server(root, port=0)
    thread = threading.Thread(target=service.serve_forever, daemon=True)
    thread.start()
    try:
        yield service, f"/snapshots/{value['id']}/media-00.mp4"
    finally:
        service.shutdown()
        service.server_close()
        thread.join(timeout=2)


def request(server, path, method="GET", headers=None):
    service, _ = server
    connection = http.client.HTTPConnection("127.0.0.1", service.server_port, timeout=3)
    connection.request(method, path, headers=headers or {})
    response = connection.getresponse()
    result = response.status, dict(response.getheaders()), response.read()
    connection.close()
    return result


def test_server_index_latest_head_and_no_posts(server):
    assert request(server, "/")[0] == 200
    status, headers, body = request(server, "/latest/")
    assert status == 200 and b"snapshots/" in body
    assert headers["Cache-Control"] == "no-cache"
    status, headers, body = request(server, server[1], "HEAD")
    assert status == 200 and headers["Content-Length"] == "64" and body == b""
    assert headers["Content-Type"] == "video/mp4"
    assert request(server, "/", "POST")[0] == 501
    assert request(server, "/latest")[0] == 301


@pytest.mark.parametrize(
    "path",
    [
        "/empty/",
        "/../secret.txt",
        "/%2e%2e/secret.txt",
        "/escape.txt",
        "/escape-dir/secret.txt",
        "/.publish.lock",
    ],
)
def test_server_no_listing_traversal_or_symlink_escape(server, path):
    assert request(server, path)[0] == 404


@pytest.mark.parametrize(
    "requested,expected,content_range",
    [
        ("bytes=2-5", bytes(range(2, 6)), "bytes 2-5/64"),
        ("bytes=60-", bytes(range(60, 64)), "bytes 60-63/64"),
        ("bytes=-3", bytes(range(61, 64)), "bytes 61-63/64"),
        ("bytes=62-999", bytes(range(62, 64)), "bytes 62-63/64"),
    ],
)
def test_single_byte_ranges_and_head(server, requested, expected, content_range):
    status, headers, body = request(server, server[1], headers={"Range": requested})
    assert status == 206 and body == expected and headers["Content-Range"] == content_range
    assert headers["Content-Length"] == str(len(expected))
    status, headers, body = request(server, server[1], "HEAD", {"Range": requested})
    assert status == 206 and body == b"" and headers["Content-Range"] == content_range


@pytest.mark.parametrize(
    "requested", ["bytes=64-", "bytes=8-3", "bytes=-0", "bytes=0-1,4-5", "bytes=-", "nonsense"]
)
def test_bad_or_unsatisfiable_ranges(server, requested):
    status, headers, body = request(server, server[1], headers={"Range": requested})
    assert status == 416 and headers["Content-Range"] == "bytes */64" and body == b""


@pytest.mark.parametrize("bind", ["0.0.0.0", "8.8.8.8"])
def test_server_rejects_wildcard_and_public_binds(tmp_path, bind):
    with pytest.raises(ValueError, match="private"):
        gallery.create_server(tmp_path, bind=bind)


def test_publisher_rejects_output_symlink_and_relative_media(tmp_path):
    value = entry(tmp_path)
    value["media"][0]["source"] = "source.mp4"
    with pytest.raises(ValueError, match="absolute"):
        publish(tmp_path, [value])
    value = entry(tmp_path)
    root = tmp_path / "site"
    root.mkdir()
    (root / "snapshots").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="symlinks"):
        publish(tmp_path, [value])


def test_imaging_publication_rejects_images_without_a_scanner_run(tmp_path):
    value = entry(tmp_path)
    value["kind"] = "imaging"
    with pytest.raises(ValueError, match="canonical scanner references"):
        publish(tmp_path, [value])
    assert not (tmp_path / "site").exists()


def test_multiview_us_requires_shared_declared_and_effective_exposure(tmp_path):
    from cardioforger.core.hashing import file_sha256
    from cardioforger.imaging.materials import default_config_path
    from cardioforger.imaging.publication import scanner_receipt
    from cardioforger.imaging.us.protocol import load_protocol

    protocol = load_protocol(default_config_path("us_realism_default.json")).to_dict()
    protocol["display"]["exposure_reference"] = 1.0
    contract = tmp_path / "shared-protocol.json"
    contract.write_text(json.dumps(protocol))
    run = tmp_path / "run"
    run.mkdir()
    manifest = {"status": "complete", "jobs": [], "results": {}}
    for name in ["a2c", "plax"]:
        folder = run / name
        folder.mkdir()
        meta = {
            "renderer": "USRenderer",
            "protocol": protocol,
            "display_exposure": {"reference": 1.0},
            "config_hashes": {
                "acoustic_materials_effective_sha256": file_sha256(
                    default_config_path("acoustic_materials_realism.json")
                )
            },
        }
        (folder / "metadata.json").write_text(json.dumps(meta))
        (folder / "bmode.npz").write_bytes(b"fixture acquired signal")
        manifest["jobs"].append(
            {"id": name, "status": "complete", "scanner_process": scanner_receipt(folder, "us")}
        )
        manifest["results"][name] = {"directory": str(folder)}
    path = run / "imaging-run.json"
    path.write_text(json.dumps(manifest))
    item = {
        "scanner": [{"run_directory": str(run), "job_id": n} for n in ["a2c", "plax"]],
        "us_acquisition_contract": {"protocol": str(contract)},
    }
    assert len(gallery._scanner_receipts(item)) == 2
    meta["display_exposure"]["reference"] = 0.01
    (folder / "metadata.json").write_text(json.dumps(meta))
    manifest["jobs"][-1]["scanner_process"] = scanner_receipt(folder, "us")
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="one explicit shared exposure"):
        gallery._scanner_receipts(item)
