"""Publish immutable curated snapshots and serve them on an explicit private address."""

import argparse
import contextlib
import datetime as dt
import fcntl
import html
import ipaddress
import json
import mimetypes
import os
import re
import shutil
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from string import Template
from urllib.parse import unquote, urlsplit

ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}\Z")
EXTENSIONS = {"video": {".mp4", ".webm"}, "image": {".png", ".jpg", ".jpeg", ".webp", ".gif"}}


def _text(value):
    if not isinstance(value, str):
        raise ValueError("Gallery text fields must be strings")
    return value


def _escape(value):
    return html.escape(_text(value), quote=True)


def _created(value):
    time = dt.datetime.fromisoformat(_text(value).replace("Z", "+00:00"))
    if time.tzinfo is None:
        raise ValueError("created_at must include a timezone")
    return time


def _validate(entry):
    if not isinstance(entry, dict) or not ID.fullmatch(_text(entry.get("id"))):
        raise ValueError("Snapshot id must contain letters, numbers, underscores or hyphens")
    for name in ("title", "created_at", "summary", "status"):
        _text(entry[name])
    _created(entry["created_at"])
    if entry.get("kind") == "imaging":
        _scanner_receipts(entry)
    for media in entry.get("media", []):
        source = Path(_text(media["source"]))
        if not source.is_absolute() or not source.is_file():
            raise ValueError(f"Media source must be an existing absolute file: {source}")
        if source.suffix.lower() not in EXTENSIONS.get(media["type"], set()):
            raise ValueError("Unsupported gallery media type or extension")
        _text(media.get("caption", ""))
    for fact in entry.get("facts", []):
        _text(fact["label"])
        _text(fact["value"])
    for limit in entry.get("limits", []):
        _text(limit)
    for item in entry.get("plan", []):
        for name in ("title", "detail", "cost"):
            _text(item[name])


def _scanner_receipts(entry):
    """Typed imaging publications cannot substitute manually constructed images."""
    from cardioforger.imaging.publication import (
        require_scanner_result,
        require_us_acquisition,
    )

    references = entry.get("scanner")
    if not isinstance(references, list) or not references:
        raise ValueError("Imaging gallery entries require canonical scanner references")
    receipts = []
    us_exposures = []
    us_declared_exposures = []
    for reference in references:
        root, job_id = Path(reference["run_directory"]), reference["job_id"]
        folder = require_scanner_result(root, job_id)
        manifest = json.loads((root / "imaging-run.json").read_text())
        job = next(j for j in manifest["jobs"] if j["id"] == job_id)
        receipt = job["scanner_process"]
        if receipt["modality"] == "us" and receipt["renderer"] == "USRenderer":
            require_us_acquisition(folder, **entry.get("us_acquisition_contract", {}))
            metadata = json.loads((folder / "metadata.json").read_text())
            us_exposures.append(metadata.get("display_exposure", {}).get("reference"))
            us_declared_exposures.append(
                metadata.get("protocol", {}).get("display", {}).get("exposure_reference")
            )
        receipts.append({"job_id": job_id, **job["scanner_process"]})
    if len(us_exposures) > 1 and (
        None in us_exposures
        or len(set(us_exposures)) != 1
        or None in us_declared_exposures
        or len(set(us_declared_exposures)) != 1
    ):
        raise ValueError(
            "Multi-view US publication requires one explicit shared exposure reference; "
            "independent first-frame normalization changes gain between views"
        )
    return receipts


def _atomic(path, content):
    descriptor, temporary = tempfile.mkstemp(prefix=".publish-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w") as stream:
            stream.write(content)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _page(title, subtitle, content, navigation):
    return Template(Path(__file__).with_suffix(".html").read_text()).substitute(
        page_title=_escape(title),
        page_subtitle=_escape(subtitle),
        content=content,
        navigation=navigation,
        updated_at=_escape(dt.datetime.now(dt.UTC).isoformat(timespec="seconds")),
    )


def _snapshot(entry):
    media = []
    for item in entry["media"]:
        source = _escape(item["file"])
        caption = _escape(item["caption"])
        tag = (
            f'<video controls preload="metadata" playsinline src="{source}"></video>'
            if item["type"] == "video"
            else f'<a href="{source}"><img loading="lazy" src="{source}" alt="{caption}"></a>'
        )
        media.append(
            f'<figure class="media-item">{tag}'
            f"<figcaption>{_escape(item['caption'])}<br>"
            f'<a href="{source}" download>Download {item["type"]}</a></figcaption></figure>'
        )
    facts = "".join(
        f"<div><dt>{_escape(f['label'])}</dt><dd>{_escape(f['value'])}</dd></div>"
        for f in entry.get("facts", [])
    )
    limits = "".join(f"<li>{_escape(limit)}</li>" for limit in entry.get("limits", []))
    plan = "".join(
        f"<li><h3>{_escape(p['title'])}</h3><p>{_escape(p['detail'])}</p>"
        f'<p class="cost">Compute: {_escape(p["cost"])}</p></li>'
        for p in entry.get("plan", [])
    )
    content = (
        f'<span class="status">{_escape(entry["status"])}</span>'
        f'<p>{_escape(entry["summary"])}</p><dl class="facts">{facts}</dl>'
        f'<section class="media-grid">{"".join(media)}</section>'
    )
    if limits:
        content += (
            '<section class="card"><h2>Scope and limits</h2>'
            f'<ul class="limits">{limits}</ul></section>'
        )
    if plan:
        content += (
            '<section class="card"><h2>Next realism steps</h2>'
            f'<ol class="plan">{plan}</ol></section>'
        )
    return _page(
        entry["title"],
        entry["created_at"],
        content,
        '<a href="../../index.html">Archive</a><a href="../../latest/">Latest</a>',
    )


def _refresh(root):
    entries = [json.loads(p.read_text()) for p in (root / "snapshots").glob("*/entry.json")]
    entries.sort(key=lambda e: (_created(e["created_at"]), e["id"]), reverse=True)
    cards = "".join(
        f'<article class="card"><span class="status">{_escape(e["status"])}</span>'
        f'<h2><a href="snapshots/{e["id"]}/">{_escape(e["title"])}</a></h2>'
        f"<time>{_escape(e['created_at'])}</time><p>{_escape(e['summary'])}</p></article>"
        for e in entries
    )
    _atomic(
        root / "index.html",
        _page(
            "Simulation artifact archive",
            "Timestamped snapshots",
            cards,
            '<a href="latest/">Latest snapshot</a>',
        ),
    )
    latest = root / "latest"
    latest.mkdir(exist_ok=True)
    target = f"../snapshots/{entries[0]['id']}/"
    _atomic(
        latest / "index.html",
        '<!doctype html><meta charset="utf-8">'
        f'<meta http-equiv="refresh" content="0; url={target}">'
        f'<title>Latest snapshot</title><a href="{target}">Open latest snapshot</a>',
    )


def publish(manifest, root):
    """Add complete snapshots, then atomically replace archive/latest entry points."""
    document = json.loads(Path(manifest).read_text())
    if document.get("schema") != 1 or not isinstance(document.get("entries"), list):
        raise ValueError("Expected gallery manifest schema1 with entries")
    entries = document["entries"]
    if not entries:
        raise ValueError("At least one snapshot is required")
    for entry in entries:
        _validate(entry)
    identifiers = [e["id"] for e in entries]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Duplicate snapshot id in manifest")
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    snapshots = root / "snapshots"
    for name in ("snapshots", "latest", ".publish.lock"):
        if (root / name).is_symlink():
            raise ValueError("Gallery output directories/lock cannot be symlinks")
    snapshots.mkdir(exist_ok=True)
    with (root / ".publish.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if any((snapshots / identifier).exists() for identifier in identifiers):
            raise ValueError("Snapshot id already published; history is immutable")
        temporary = Path(tempfile.mkdtemp(prefix=".publish-", dir=root))
        try:
            for entry in entries:
                folder = temporary / entry["id"]
                folder.mkdir()
                saved = {k: v for k, v in entry.items() if k not in ("media", "scanner")}
                if entry.get("kind") == "imaging":
                    saved["scanner_process"] = _scanner_receipts(entry)
                saved["media"] = []
                for index, media in enumerate(entry.get("media", [])):
                    source = Path(media["source"])
                    name = f"media-{index:02d}{source.suffix.lower()}"
                    shutil.copyfile(source, folder / name)
                    saved["media"].append(
                        {"file": name, "type": media["type"], "caption": media.get("caption", "")}
                    )
                (folder / "entry.json").write_text(json.dumps(saved, indent=2) + "\n")
                (folder / "index.html").write_text(_snapshot(saved))
            for identifier in identifiers:
                os.replace(temporary / identifier, snapshots / identifier)
            _refresh(root)
        finally:
            shutil.rmtree(temporary)
    return [root / "snapshots" / identifier for identifier in identifiers]


class GalleryHandler(BaseHTTPRequestHandler):
    """GET/HEAD only, rooted files, no listing, bounded single-byte ranges."""

    def _respond(self, head=False):
        root = self.server.gallery_root
        path = unquote(urlsplit(self.path).path)
        if (
            "\x00" in path
            or ".." in Path(path).parts
            or any(p.startswith(".") for p in Path(path).parts if p != "/")
        ):
            self.send_error(404)
            return
        target = (root / path.lstrip("/")).resolve()
        if not target.is_relative_to(root):
            self.send_error(404)
            return
        if target.is_dir():
            if not path.endswith("/"):
                self.send_response(301)
                self.send_header("Location", urlsplit(self.path).path + "/")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            target = (target / "index.html").resolve()
        if not target.is_relative_to(root) or not target.is_file():
            self.send_error(404)
            return
        size = target.stat().st_size
        first, last, partial = 0, size - 1, False
        requested = self.headers.get("Range")
        if requested:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", requested.strip())
            try:
                if not match or not size or not any(match.groups()):
                    raise ValueError
                left, right = match.groups()
                if left:
                    first = int(left)
                    last = min(int(right), size - 1) if right else size - 1
                else:
                    count = int(right)
                    if count <= 0:
                        raise ValueError
                    first = max(0, size - count)
                if first > last or first >= size:
                    raise ValueError
                partial = True
            except ValueError:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
        self.send_response(206 if partial else 200)
        self.send_header(
            "Content-Type", mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        )
        self.send_header("Content-Length", str(max(0, last - first + 1)))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Cache-Control", "no-cache" if target.suffix == ".html" else "private, max-age=3600"
        )
        if partial:
            self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
        self.end_headers()
        if not head:
            with target.open("rb") as stream:
                stream.seek(first)
                remaining = last - first + 1
                while remaining > 0:
                    chunk = stream.read(min(65536, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)

    def do_GET(self):
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            self._respond()

    def do_HEAD(self):
        self._respond(head=True)


def create_server(root, bind="127.0.0.1", port=8765):
    address = ipaddress.IPv4Address(bind)
    networks = ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
    if not (address.is_loopback or any(address in ipaddress.IPv4Network(n) for n in networks)):
        raise ValueError("Bind must be a loopback or explicit private IPv4 address")
    root = Path(root).resolve(strict=True)
    if not root.is_dir() or not (root / "index.html").is_file():
        raise ValueError("Serve only a published gallery root")
    server = ThreadingHTTPServer((bind, port), GalleryHandler)
    server.gallery_root = root
    return server


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    writer = sub.add_parser("publish")
    writer.add_argument("--manifest", type=Path, required=True)
    writer.add_argument("--root", type=Path, required=True)
    reader = sub.add_parser("serve")
    reader.add_argument("--root", type=Path, required=True)
    reader.add_argument("--bind", default="127.0.0.1")
    reader.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    if args.command == "publish":
        for path in publish(args.manifest, args.root):
            print(path)
    else:
        with create_server(args.root, args.bind, args.port) as server:
            print(
                f"Serving curated gallery at http://{args.bind}:{server.server_port}/", flush=True
            )
            server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
