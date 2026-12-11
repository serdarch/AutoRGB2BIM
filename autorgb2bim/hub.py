"""Open a pinned scene or a prepared result from the Hugging Face dataset hub."""

import hashlib
import json
import re
from pathlib import Path
from huggingface_hub import HfApi
from .scene import Scene, digest, safe_relative


def open_release(reference, work):
    repo = reference["repo_id"]
    revision = reference["revision"]
    if not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        revision = HfApi().repo_info(repo, repo_type="dataset", revision=revision).sha
    prefix = safe_relative(reference["prefix"])
    key = hashlib.sha256(json.dumps([repo, revision, prefix]).encode()).hexdigest()[:24]
    scene = Scene(
        Path(work) / "hub" / key, hf_repo=repo, hf_revision=revision, hf_prefix=prefix
    )
    if (
        reference.get("manifest_sha256")
        and digest(scene.root / "manifest.json") != reference["manifest_sha256"]
    ):
        raise ValueError("Downloaded scene manifest differs from the release receipt")
    return scene
