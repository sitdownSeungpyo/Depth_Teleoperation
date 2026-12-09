"""Download / verify the evaluation clips of clips.json (docs/EXTENSION_SPEC.md WP2 R2-1, R2-2).

    python tools/eval_video/fetch_clips.py --videos-root VIDEOS [--clip NAME ...] [--verify-only]

Downloads only from each entry's ``download_url`` to ``VIDEOS/<clip>/<file>``
and checks the file against the entry's ``sha256``; a mismatch deletes the
download and stops (exit 1). An entry without a pinned ``sha256`` is refused
(nothing to verify against). Existing files are verified, not re-downloaded.
Network waits have a timeout (``--timeout-s``, per connect / read), each
download an overall deadline (``--deadline-s``) and a size limit
(``--max-bytes``). Only https URLs are fetched (redirects included); the
destination must resolve inside ``--videos-root`` (a ``file`` such as
``../x`` is refused). Video files are never committed (R2-2): VIDEOS lies
outside the repository.

RGB-D entries (``rgbd_preset``, a .tgz archive in ``download_url``) are not
handled: their ``file`` is the extracted directory, not the download.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLIPS_FILE = HERE / "clips.json"
USER_AGENT = "clip-fetch/1.0 (python urllib)"
MAX_BYTES = 200 * 1024 * 1024
DEADLINE_S = 600.0


class _HttpsOnlyRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        if urllib.parse.urlsplit(newurl).scheme != "https":
            raise RuntimeError(f"redirect to a non-https URL refused: {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch_one(name: str, entry: dict, root: Path, *, timeout_s: float, verify_only: bool,
              deadline_s: float = DEADLINE_S, max_bytes: int = MAX_BYTES, _allow_file_url: bool = False) -> str:
    """'ok' (verified) or raises RuntimeError. ``_allow_file_url``: tests only
    (a file: URL instead of https)."""
    if entry.get("rgbd_preset"):
        raise RuntimeError(f"{name}: RGB-D archive entries are not handled by this tool")
    want = entry.get("sha256")
    if not want:
        raise RuntimeError(f"{name}: no sha256 pinned in clips.json; refusing")
    base = Path(root).resolve()
    dest = (base / name / entry["file"]).resolve()
    if not dest.is_relative_to(base) or dest == base:
        raise RuntimeError(f"{name}: destination {dest} is outside --videos-root {base}; refusing")
    if dest.is_file():
        got = sha256_of(dest)
        if got != want:
            raise RuntimeError(f"{name}: {dest} sha256 {got} != pinned {want}")
        return "ok"
    if verify_only:
        raise RuntimeError(f"{name}: {dest} missing")
    url = entry["download_url"]
    scheme = urllib.parse.urlsplit(url).scheme
    if scheme != "https" and not (_allow_file_url and scheme == "file"):
        raise RuntimeError(f"{name}: download_url scheme {scheme!r} refused (https only): {url}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    opener = urllib.request.build_opener(_HttpsOnlyRedirect)
    end = time.monotonic() + deadline_s
    try:
        with opener.open(req, timeout=timeout_s) as resp, tmp.open("wb") as fh:
            size = resp.headers.get("Content-Length")
            if size is not None and size.isdigit() and int(size) > max_bytes:
                raise RuntimeError(f"{name}: Content-Length {size} > --max-bytes {max_bytes}")
            total = 0
            for block in iter(lambda: resp.read(1 << 20), b""):
                total += len(block)
                if total > max_bytes:
                    raise RuntimeError(f"{name}: download exceeds --max-bytes {max_bytes}")
                if time.monotonic() > end:
                    raise RuntimeError(f"{name}: download exceeded the {deadline_s} s deadline")
                fh.write(block)
        got = sha256_of(tmp)
        if got != want:
            raise RuntimeError(f"{name}: downloaded sha256 {got} != pinned {want}")
        tmp.replace(dest)
    finally:
        if tmp.exists():
            tmp.unlink()
    return "ok"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Download and verify clips.json clips (sha256)")
    ap.add_argument("--videos-root", type=Path, required=True)
    ap.add_argument("--clip", action="append", help="clip name (repeatable; default: every pinned video clip)")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--timeout-s", type=float, default=30.0, help="per connect / read")
    ap.add_argument("--deadline-s", type=float, default=DEADLINE_S, help="overall per download")
    ap.add_argument("--max-bytes", type=int, default=MAX_BYTES)
    ap.add_argument("--clips-file", type=Path, default=CLIPS_FILE)
    args = ap.parse_args(argv)
    clips = json.loads(args.clips_file.read_text(encoding="utf-8"))
    names = args.clip or [n for n, e in clips.items() if e.get("sha256")]
    for n in names:
        if n not in clips:
            print(f"{n}: not in {args.clips_file}", file=sys.stderr)
            return 1
        try:
            fetch_one(n, clips[n], args.videos_root, timeout_s=args.timeout_s, verify_only=args.verify_only,
                      deadline_s=args.deadline_s, max_bytes=args.max_bytes)
        except (RuntimeError, OSError) as exc:
            print(f"FAIL {exc}", file=sys.stderr)
            return 1
        print(f"ok {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
