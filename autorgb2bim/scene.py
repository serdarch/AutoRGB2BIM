"""Portable asset paths, local/HF/shared bundle loading and content-checked writes."""

import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path, PurePosixPath
from urllib.request import urlopen
from urllib.parse import urlsplit
from zipfile import ZipFile

import numpy as np
from PIL import Image


def digest(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def safe_relative(name):
    if not isinstance(name, str) or not name or "\\" in name or ":" in name:
        raise ValueError("Expected a relative POSIX asset path")
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or p.as_posix() != name:
        raise ValueError(f"Invalid relative asset path: {name}")
    return name


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", value
    ):
        raise ValueError("Invalid scene identifier")
    return value


def atomic(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, suffix=path.suffix, delete=False
    ) as temp:
        tmp = Path(temp.name)
    try:
        writer(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def put_json(path, data):
    return atomic(
        path,
        lambda p: p.write_text(
            json.dumps(data, indent=2, allow_nan=False), encoding="utf-8"
        ),
    )


def put_array(path, array):
    def save(p):
        with p.open("wb") as file:
            np.save(file, array, allow_pickle=False)

    return atomic(path, save)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def copy_file(src, dst):
    return atomic(dst, lambda p: shutil.copyfile(src, p))


def unpack_bundle(archive, destination):
    """Read a data-only archive. Resolve the manifest and extract only its checksum-listed assets."""
    with ZipFile(archive) as z:
        from collections import Counter

        names = z.namelist()
        counts = Counter(names)
        manifests = [n for n in names if PurePosixPath(n).name == "manifest.json"]
        if len(manifests) != 1:
            raise ValueError("Expected one manifest.json in the bundle")
        mname = safe_relative(manifests[0])
        manifest = json.loads(z.read(mname))
        prefix = mname[: -len("manifest.json")]
        root = Path(destination) / digest(archive)[:20]
        for rel, expected in manifest["sha256"].items():
            name = prefix + safe_relative(rel)
            if counts[name] != 1:
                raise ValueError(f"Missing or duplicate archive member: {name}")
            dst = root / rel
            if dst.is_file() and digest(dst) == expected:
                continue

            def extract(p):
                with z.open(name) as src, p.open("wb") as target:
                    shutil.copyfileobj(src, target)
                if digest(p) != expected:
                    raise ValueError(f"Checksum mismatch: {rel}")

            atomic(dst, extract)
        put_json(root / "manifest.json", manifest)
    return root


def from_shared_zip(url, cache, expected_sha=""):
    if urlsplit(url).scheme != "https":
        raise ValueError("Use a direct HTTPS link to a data ZIP")
    key = hashlib.sha256(url.encode()).hexdigest()[:20]
    dst = Path(cache) / (key + ".zip")
    if not dst.exists() or (expected_sha and digest(dst) != expected_sha):

        def download(p):
            with urlopen(url, timeout=60) as src, p.open("wb") as out:
                shutil.copyfileobj(src, out)
            if expected_sha and digest(p) != expected_sha:
                raise ValueError("Bundle digest differs from the supplied SHA-256")
            with ZipFile(p) as z:
                if not z.namelist():
                    raise ValueError("Empty ZIP")

        atomic(dst, download)
    return unpack_bundle(dst, Path(cache) / "bundles")


class Scene:
    def __init__(self, root, *, hf_repo="", hf_revision="", hf_prefix=""):
        self.root = Path(root).expanduser().resolve()
        self.hf_repo, self.hf_revision = hf_repo, hf_revision
        self.prefix = (
            safe_relative(hf_prefix.strip("/")) + "/" if hf_prefix.strip("/") else ""
        )
        if hf_repo and not hf_revision:
            raise ValueError("Set HF_REVISION to the version of the scene bundle")
        manifest_path = self.root / "manifest.json"
        if not manifest_path.is_file() and hf_repo:
            self.fetch("manifest.json", manifest_path)
        self.doc = read_json(manifest_path)
        self.id = identifier(self.doc["scene"])
        if self.doc.get("format") != "autorgb2bim.scene.v1":
            raise ValueError("Unsupported bundle format")
        ids = [f["id"] for f in self.doc["frames"]]
        if any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != len(ids):
            raise ValueError("Frame IDs must be unique non-negative integers")
        self.checked = set()
        self.notes = []

    def fetch(self, rel, dest):
        from huggingface_hub import hf_hub_download

        src = hf_hub_download(
            repo_type="dataset",
            repo_id=self.hf_repo,
            revision=self.hf_revision,
            filename=self.prefix + rel,
        )
        return copy_file(src, dest)

    def asset(self, rel):
        if not rel:
            return None
        rel = safe_relative(rel)
        path = (self.root / rel).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("A bundle path leaves its root")
        expected = self.doc["sha256"].get(rel)
        if not expected:
            self.notes.append(f"Unlisted asset: {rel}")
            return None
        if rel in self.checked:
            return path
        if not path.is_file() or digest(path) != expected:
            if self.hf_repo:
                self.fetch(rel, path)
                if digest(path) != expected:
                    raise ValueError(
                        f"Downloaded asset differs from its manifest: {rel}"
                    )
            if not path.is_file() or digest(path) != expected:
                self.notes.append(f"Missing or invalid asset: {rel}")
                return None
        self.checked.add(rel)
        return path


def seal(root, manifest):
    root = Path(root)
    paths = set()
    for entry in [
        *manifest["frames"],
        manifest.get("assets", {}),
        manifest.get("calibration", {}),
    ]:
        paths.update(
            v
            for k, v in entry.items()
            if isinstance(v, str) and k not in ("mask_encoding",)
        )
    for entry in manifest["frames"]:
        paths.update(c["file"] for c in entry.get("pose_corrections", []))
    manifest["sha256"] = {p: digest(root / safe_relative(p)) for p in sorted(paths)}
    return put_json(root / "manifest.json", manifest)


def make_bundle(root, target):
    manifest = read_json(Path(root) / "manifest.json")
    from zipfile import ZIP_DEFLATED

    def write(p):
        with ZipFile(p, "w", compression=ZIP_DEFLATED, compresslevel=4) as z:
            for rel in ["manifest.json", *sorted(manifest["sha256"])]:
                z.write(Path(root) / safe_relative(rel), rel)

    return atomic(target, write)
