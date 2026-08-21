from __future__ import annotations

from importlib import resources
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib
import zipfile


ROOT = Path(__file__).resolve().parents[1]


def _project_config() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def test_distribution_is_a_thin_nnunet_extension() -> None:
    config = _project_config()
    project = config["project"]

    assert project["name"] == "atriacore"
    assert "nnunetv2==2.6.2" in project["dependencies"]
    assert project["scripts"] == {"atriacore_predict": "atriacore.cli:main"}
    assert config["tool"]["setuptools"]["packages"]["find"] == {
        "where": ["src"],
        "include": ["atriacore*"],
    }
    assert not (ROOT / "nnunetv2").exists()


def test_runtime_configuration_is_packaged() -> None:
    resource_root = resources.files("atriacore.resources")

    assert (resource_root / "dataset.json").is_file()
    assert (resource_root / "plans.json").is_file()
    assert (resource_root / "model_manifest.json").is_file()
    assert (ROOT / "configs/splits_final.json").is_file()


def test_fresh_wheel_contains_only_the_atriacore_extension(tmp_path: Path) -> None:
    source = tmp_path / "source"
    shutil.copytree(
        ROOT,
        source,
        ignore=shutil.ignore_patterns(
            ".git",
            ".pytest_cache",
            ".ruff_cache",
            ".superpowers",
            "__pycache__",
            "*.egg-info",
            "artifacts",
            "build",
            "dist",
        ),
    )
    wheel_dir = tmp_path / "wheel"
    wheel_dir.mkdir()
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            str(source),
            "--no-deps",
            "--no-build-isolation",
            "--wheel-dir",
            str(wheel_dir),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    wheels = list(wheel_dir.glob("atriacore-*.whl"))
    assert len(wheels) == 1

    with zipfile.ZipFile(wheels[0]) as archive:
        names = set(archive.namelist())
        assert not any(name.startswith("nnunetv2/") for name in names)
        assert {
            "atriacore/resources/dataset.json",
            "atriacore/resources/plans.json",
            "atriacore/resources/model_manifest.json",
        } <= names
        metadata_name = next(
            name for name in names if name.endswith(".dist-info/METADATA")
        )
        entry_points_name = next(
            name for name in names if name.endswith(".dist-info/entry_points.txt")
        )
        top_level_name = next(
            name for name in names if name.endswith(".dist-info/top_level.txt")
        )
        metadata = archive.read(metadata_name).decode("utf-8")
        entry_points = archive.read(entry_points_name).decode("utf-8")
        top_level = archive.read(top_level_name).decode("utf-8")

    assert "Requires-Dist: nnunetv2==2.6.2" in metadata
    assert entry_points.strip() == (
        "[console_scripts]\natriacore_predict = atriacore.cli:main"
    )
    assert top_level.strip() == "atriacore"
