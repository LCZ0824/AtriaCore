"""下载并缓存经过固定 SHA-256 校验的 AtriaCore 权重。"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import os
from pathlib import Path
import tempfile
from typing import Any, BinaryIO
from urllib.request import urlopen

from atriacore.checkpoint import load_manifest, sha256_file


class DownloadError(RuntimeError):
    """表示权重定位、下载或完整性校验失败。"""


def _manifest_text(manifest: Mapping[str, Any], key: str) -> str:
    value = manifest.get(key)
    if not isinstance(value, str) or not value:
        raise DownloadError(f"模型 manifest 缺少有效字段：{key}")
    return value


def _validate_release_location(manifest: Mapping[str, Any]) -> tuple[str, str, str]:
    release_tag = _manifest_text(manifest, "release_tag")
    asset_name = _manifest_text(manifest, "asset_name")
    asset_url = _manifest_text(manifest, "asset_url")
    expected_fragment = f"/releases/download/{release_tag}/{asset_name}"
    if "releases/latest" in asset_url or expected_fragment not in asset_url:
        raise DownloadError("模型 manifest 必须使用固定版本 Release URL")
    return release_tag, asset_name, asset_url


def default_cache_dir() -> Path:
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    root = Path(xdg_cache).expanduser() if xdg_cache else Path.home() / ".cache"
    return root / "atriacore"


def download_weights(
    *,
    cache_dir: str | Path | None = None,
    manifest: Mapping[str, Any] | None = None,
    opener: Callable[[str], BinaryIO] | None = None,
) -> Path:
    """返回固定版本权重；有效缓存命中时不访问网络。"""

    manifest = load_manifest() if manifest is None else manifest
    release_tag, asset_name, asset_url = _validate_release_location(manifest)
    expected_sha256 = _manifest_text(manifest, "sha256")
    cache_root = default_cache_dir() if cache_dir is None else Path(cache_dir)
    target = cache_root.expanduser() / release_tag / asset_name
    if target.is_file() and sha256_file(target) == expected_sha256:
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{asset_name}.",
            suffix=".part",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            if opener is None:
                response = urlopen(asset_url, timeout=60)
            else:
                response = opener(asset_url)
            with response:
                while chunk := response.read(1024 * 1024):
                    temporary.write(chunk)
            temporary.flush()
            os.fsync(temporary.fileno())

        actual_sha256 = sha256_file(temporary_path)
        if actual_sha256 != expected_sha256:
            raise DownloadError(
                "下载权重 SHA-256 不匹配："
                f"expected={expected_sha256}, actual={actual_sha256}；"
                "请重新下载，或使用 --weights 指定本地正式权重"
            )
        os.replace(temporary_path, target)
        temporary_path = None
        return target
    except DownloadError:
        raise
    except Exception as error:
        raise DownloadError(
            "权重下载失败；离线环境请使用 --weights 指定本地正式权重"
        ) from error
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def resolve_weights_path(
    *,
    weights_path: str | Path | None = None,
    cache_dir: str | Path | None = None,
    opener: Callable[[str], BinaryIO] | None = None,
) -> Path:
    """优先使用显式本地权重，否则解析版本化缓存或下载。"""

    if weights_path is not None:
        path = Path(weights_path).expanduser()
        if not path.is_file():
            raise DownloadError(f"指定权重不存在：{path}")
        return path
    return download_weights(cache_dir=cache_dir, opener=opener)


__all__ = [
    "DownloadError",
    "default_cache_dir",
    "download_weights",
    "resolve_weights_path",
]
