from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path

import pytest

from atriacore import download


def _manifest(payload: bytes) -> dict[str, object]:
    return {
        "release_tag": "v0.1.0",
        "asset_name": "atriacore-fold4-inference-v0.1.0.pth",
        "asset_url": (
            "https://github.com/LCZ0824/AtriaCore/releases/download/"
            "v0.1.0/atriacore-fold4-inference-v0.1.0.pth"
        ),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def test_valid_cache_hit_never_opens_network(tmp_path: Path) -> None:
    payload = b"verified model weights"
    manifest = _manifest(payload)
    cached = tmp_path / str(manifest["release_tag"]) / str(manifest["asset_name"])
    cached.parent.mkdir(parents=True)
    cached.write_bytes(payload)

    def fail_if_opened(*args, **kwargs):
        raise AssertionError("network must not be used for a valid cache hit")

    actual = download.download_weights(
        cache_dir=tmp_path,
        manifest=manifest,
        opener=fail_if_opened,
    )

    assert actual == cached


def test_corrupt_cache_is_replaced_only_after_verified_download(
    tmp_path: Path,
) -> None:
    payload = b"verified model weights"
    manifest = _manifest(payload)
    cached = tmp_path / str(manifest["release_tag"]) / str(manifest["asset_name"])
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"corrupt")
    observed_urls: list[str] = []

    def open_payload(url: str):
        observed_urls.append(url)
        return BytesIO(payload)

    actual = download.download_weights(
        cache_dir=tmp_path,
        manifest=manifest,
        opener=open_payload,
    )

    assert actual == cached
    assert cached.read_bytes() == payload
    assert observed_urls == [manifest["asset_url"]]
    assert not list(cached.parent.glob("*.part"))


def test_hash_mismatch_never_overwrites_existing_cache(tmp_path: Path) -> None:
    payload = b"expected model weights"
    manifest = _manifest(payload)
    cached = tmp_path / str(manifest["release_tag"]) / str(manifest["asset_name"])
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"existing corrupt cache")

    with pytest.raises(download.DownloadError, match="--weights") as error:
        download.download_weights(
            cache_dir=tmp_path,
            manifest=manifest,
            opener=lambda _: BytesIO(b"different payload"),
        )

    assert "SHA-256" in str(error.value)
    assert cached.read_bytes() == b"existing corrupt cache"
    assert not list(cached.parent.glob("*.part"))


def test_network_error_explains_offline_weights_option(tmp_path: Path) -> None:
    manifest = _manifest(b"expected")

    def fail_network(_):
        raise OSError("offline")

    with pytest.raises(download.DownloadError, match="--weights"):
        download.download_weights(
            cache_dir=tmp_path,
            manifest=manifest,
            opener=fail_network,
        )


def test_default_downloader_uses_finite_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _manifest(b"expected")
    observed: dict[str, object] = {}

    def time_out(url: str, *, timeout: float):
        observed["url"] = url
        observed["timeout"] = timeout
        raise TimeoutError("timed out")

    monkeypatch.setattr(download, "urlopen", time_out)

    with pytest.raises(download.DownloadError, match="--weights"):
        download.download_weights(cache_dir=tmp_path, manifest=manifest)

    assert observed["url"] == manifest["asset_url"]
    assert 0 < observed["timeout"] <= 300


def test_explicit_weights_path_never_downloads(tmp_path: Path) -> None:
    weights = tmp_path / "local.pth"
    weights.write_bytes(b"local")

    actual = download.resolve_weights_path(
        weights_path=weights,
        opener=lambda _: (_ for _ in ()).throw(AssertionError("network used")),
    )

    assert actual == weights


def test_release_manifest_must_not_use_latest_url(tmp_path: Path) -> None:
    manifest = _manifest(b"expected")
    manifest["asset_url"] = (
        "https://github.com/LCZ0824/AtriaCore/releases/latest/download/model.pth"
    )

    with pytest.raises(download.DownloadError, match="固定版本"):
        download.download_weights(
            cache_dir=tmp_path,
            manifest=manifest,
            opener=lambda _: BytesIO(b"expected"),
        )
