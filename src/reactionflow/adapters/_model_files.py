"""Small, explicit helpers for adapter options, optional model packages and cached weights."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
from collections.abc import Mapping
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from urllib.request import HTTPRedirectHandler, build_opener
from uuid import uuid4

from .._durable import ensure_directory, file_digest, publishing, sync_directory


class _HTTPSOnlyRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.lower().startswith("https://"):
            raise ValueError("pretrained model downloads cannot redirect to a non-HTTPS URL")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_HTTPS_OPENER = build_opener(_HTTPSOnlyRedirectHandler)


def urlopen(url: str, timeout: float = 60):
    if not url.lower().startswith("https://"):
        raise ValueError("pretrained model downloads require an HTTPS URL")
    return _HTTPS_OPENER.open(url, timeout=timeout)


def check_paths(options: Mapping[str, object], names: tuple[str, ...], message: str) -> None:
    """Refuse each named option that is present but not an absolute path string."""

    for name in names:
        if name in options:
            value = options[name]
            if not isinstance(value, str) or not value or not Path(value).is_absolute():
                raise ValueError(message.format(name))


def require_package(name: str, expected: str, extra: str) -> None:
    try:
        installed = version(name)
    except PackageNotFoundError:
        installed = "not installed"
    if installed != expected:
        raise RuntimeError(
            f"{name} {expected} is required (found {installed}); "
            f"install 'reactionflow[{extra}]' or use 'reactionflow prepare campaign.json --install'"
        )


def model_cache(options: Mapping[str, object], backend: str) -> Path:
    raw = options.get("cache_dir", os.environ.get("REACTIONFLOW_MODEL_CACHE"))
    if raw is None:
        return Path.home() / ".cache" / "reactionflow" / "models" / backend
    if not isinstance(raw, str) or not raw:
        raise ValueError("cache_dir must be an absolute path string")
    root = Path(raw).expanduser()
    if not root.is_absolute():
        raise ValueError("cache_dir must be an absolute path")
    return root / backend


def _cached_file(root: Path, url: str, expected_sha256: str | None = None) -> Path:
    try:
        manifest = json.loads((root / "source.json").read_text(encoding="utf-8"))
        path = root / "model"
        digest = file_digest(path)
        if manifest["url"] != url or digest != manifest["sha256"]:
            raise ValueError("model source or checksum differs")
        if expected_sha256 is not None and digest != expected_sha256:
            raise ValueError("cached model differs from the expected SHA-256")
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ValueError(f"cached model failed integrity verification: {root}") from error
    # A previous publish may have renamed the bundle before its parent sync failed.
    sync_directory(root.parent)
    return path


def cached_download(
    url: str,
    cache_dir: Path,
    *,
    download: bool,
    expected_sha256: str | None = None,
) -> Path:
    """Publish one complete URL/checksum/weight bundle, serializing concurrent setup."""

    if not url.startswith("https://"):
        raise ValueError("pretrained model downloads require an HTTPS URL")
    key = hashlib.sha256(url.encode()).hexdigest()
    final = cache_dir / key
    if final.exists():
        return _cached_file(final, url, expected_sha256)
    if not download:
        raise FileNotFoundError(
            "model is not cached; run 'reactionflow prepare campaign.json' "
            "or 'reactionflow run campaign.json --download' first"
        )
    ensure_directory(cache_dir)
    with (cache_dir / f".{key}.lock").open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if final.exists():
            return _cached_file(final, url, expected_sha256)
        temporary = cache_dir / f".{key}-{uuid4().hex}.tmp"
        with publishing(temporary, final):
            path = temporary / "model"
            with urlopen(url, timeout=60) as response, path.open("wb") as handle:
                try:
                    final_url = response.geturl()
                except AttributeError:
                    final_url = getattr(response, "url", url)
                if isinstance(final_url, str) and not final_url.lower().startswith("https://"):
                    raise ValueError(
                        "pretrained model downloads cannot redirect to a non-HTTPS URL"
                    )
                expected_size = response.headers.get("Content-Length")
                shutil.copyfileobj(response, handle)
                if expected_size is not None and handle.tell() != int(expected_size):
                    raise ValueError(
                        "model download size does not match the advertised Content-Length"
                    )
            if path.stat().st_size == 0:
                raise ValueError("model download returned an empty file")
            digest = file_digest(path)
            if expected_sha256 is not None and digest != expected_sha256:
                raise ValueError(
                    f"model download SHA-256 {digest} does not match expected {expected_sha256}"
                )
            (temporary / "source.json").write_text(
                json.dumps({"url": url, "sha256": digest}, sort_keys=True) + "\n",
                encoding="utf-8",
            )
    return final / "model"
