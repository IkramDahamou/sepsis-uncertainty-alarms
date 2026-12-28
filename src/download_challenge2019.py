"""Download PhysioNet Challenge 2019: Emory (hospital B) and Beth Israel Deaconess (hospital A).

Hospital B is the development site. Hospital A is used only as an external test
(protocol amendment 1, 28 December 2026).

Source: PhysioNet's public AWS mirror (s3://physionet-open), no account needed.
Every file is checked against the MD5 published by the mirror. The files are
stored as one zip per hospital in C:/SepsisNet_data/challenge2019 (outside OneDrive);
override with the SEPSIS_DATA environment variable. A finished zip is skipped.
"""
import hashlib
import http.client
import os
import threading
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HOST = "physionet-open.s3.amazonaws.com"
PREFIX = "challenge-2019/1.0.0/training/"
ROOT = Path(os.environ.get("SEPSIS_DATA", "C:/SepsisNet_data/challenge2019"))
EXPECTED = {"training_setB": 20000, "training_setA": 20336}
NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
_local = threading.local()


def list_files(folder: str) -> list[tuple[str, str]]:
    """(key, md5) of every patient file of one hospital."""
    out, token = [], None
    while True:
        q = {"list-type": "2", "prefix": f"{PREFIX}{folder}/"}
        if token:
            q["continuation-token"] = token
        with urllib.request.urlopen(f"https://{HOST}/?{urllib.parse.urlencode(q)}", timeout=60) as r:
            tree = ET.fromstring(r.read())
        for c in tree.findall("s:Contents", NS):
            key = c.findtext("s:Key", namespaces=NS)
            if key.endswith(".psv"):
                out.append((key, c.findtext("s:ETag", namespaces=NS).strip('"')))
        token = tree.findtext("s:NextContinuationToken", namespaces=NS)
        if not token:
            return out


def fetch(item: tuple[str, str]) -> tuple[str, bytes]:
    key, md5 = item
    error = None
    for _ in range(5):
        try:
            if getattr(_local, "conn", None) is None:
                _local.conn = http.client.HTTPSConnection(HOST, timeout=60)
            _local.conn.request("GET", "/" + key)
            resp = _local.conn.getresponse()
            body = resp.read()
            if resp.status == 200 and hashlib.md5(body).hexdigest() == md5:
                return key.rsplit("/", 1)[1], body
            error = f"status {resp.status} or MD5 mismatch"
        except (OSError, http.client.HTTPException) as e:
            error = repr(e)
        _local.conn = None
    raise RuntimeError(f"{key}: {error}")


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    for folder, n in EXPECTED.items():
        target = ROOT / f"{folder}.zip"
        if target.exists():
            print(f"{target} already present")
            continue
        items = list_files(folder)
        if len(items) != n:
            raise SystemExit(f"{folder}: {len(items)} files listed, expected {n}")
        part = target.with_suffix(".part")
        with ThreadPoolExecutor(32) as pool, zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED) as z:
            for name, body in pool.map(fetch, items):
                z.writestr(name, body)
        part.replace(target)
        print(f"{target}: {n} files, MD5 verified, {target.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
