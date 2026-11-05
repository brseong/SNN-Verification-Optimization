#!/usr/bin/env python3
"""Audit external event-dataset archives without committing their payloads."""
from __future__ import annotations

from snnverify.paths import PROJECT_ROOT, ASSET_MANIFEST

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
from typing import Any
import zipfile
from urllib.request import Request, urlopen


def digest(path: Path, algorithm: str) -> str:
    value = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def audit(manifest_path: Path, workspace: Path) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text())
    result: dict[str, Any] = {"schema_version": 1, "datasets": {}}
    for dataset, config in manifest["datasets"].items():
        archives = []
        valid = True
        for item in config["archives"]:
            path = workspace / item["path"]
            row: dict[str, Any] = {"path": str(path), "exists": path.exists(),
                                   "expected_md5": item["md5"]}
            if path.exists():
                row["actual_md5"] = digest(path, "md5")
                row["sha256"] = digest(path, "sha256")
                row["checksum_matches"] = row["actual_md5"] == item["md5"]
                valid &= bool(row["checksum_matches"])
            else:
                valid = False
            archives.append(row)
        cache = workspace / config["cache"]
        cache_row: dict[str, Any] = {"path": str(cache), "exists": cache.exists()}
        if cache.exists():
            cache_row["sha256"] = digest(cache, "sha256")
        result["datasets"][dataset] = {
            "ready": valid, "license": config["license"],
            "official_page": config["official_page"], "archives": archives,
            "encoded_cache": cache_row,
        }
    return result


def _safe_destination(root: Path, name: str) -> Path:
    destination = (root / name).resolve()
    if root.resolve() not in destination.parents and destination != root.resolve():
        raise ValueError(f"archive member escapes extraction root: {name}")
    return destination


def _extract_zip(archive: Path, root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as handle:
        for member in handle.infolist():
            _safe_destination(root, member.filename)
        handle.extractall(root)


def _extract_tar(archive: Path, root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as handle:
        for member in handle.getmembers():
            _safe_destination(root, member.name)
            if member.issym() or member.islnk():
                raise ValueError("dataset tar archives may not contain links")
        handle.extractall(root, filter="data")


def prepare(dataset: str, config: dict[str, Any], workspace: Path) -> None:
    archives = [workspace / item["path"] for item in config["archives"]]
    for path, item in zip(archives, config["archives"]):
        if not path.exists() or digest(path, "md5") != item["md5"]:
            raise RuntimeError(f"missing or invalid archive: {path}")
    if dataset == "nmnist":
        root = workspace / "data/nmnist"
        for archive in archives:
            _extract_zip(archive, root)
    elif dataset == "dvs_gesture":
        _extract_tar(archives[0], workspace / "data/dvsgesture")
    elif dataset == "cifar10_dvs":
        root = workspace / "data/cifar10_dvs"
        class_root = root / "CIFAR10DVS"
        class_root.mkdir(parents=True, exist_ok=True)
        for class_archive in archives:
            target = class_root / class_archive.stem
            _extract_zip(class_archive, target)
            # Some class archives add one redundant directory. The loader
            # requires .aedat files directly under the class directory.
            for source in list(target.rglob("*.aedat")):
                destination = target / source.name
                if source == destination:
                    continue
                # The archives are large. A hard link gives the loader its
                # flat layout without duplicating the event payload. Replace
                # any partial file left by an interrupted preparation.
                if destination.exists():
                    destination.unlink()
                try:
                    os.link(source, destination)
                except OSError:
                    shutil.copy2(source, destination)
    else:
        raise ValueError(f"unsupported event dataset {dataset}")


def download(dataset: str, config: dict[str, Any], workspace: Path) -> None:
    if config.get("manual_download"):
        raise RuntimeError(
            f"{dataset} requires manual download from "
            f"{config.get('download_page', config['official_page'])}"
        )
    for item in config["archives"]:
        if "url" not in item:
            raise RuntimeError(f"{dataset} archive has no direct URL")
        destination = workspace / item["path"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists() and digest(destination, "md5") == item["md5"]:
            print(f"verified existing {destination}", flush=True)
            continue
        partial = destination.with_suffix(destination.suffix + ".part")
        offset = partial.stat().st_size if partial.exists() else 0
        request = Request(item["url"], headers={
            "Range": f"bytes={offset}-",
            "User-Agent": "SNN-Verification-Optimization/1.0 dataset audit",
        })
        with urlopen(request) as response:
            if offset and getattr(response, "status", 200) != 206:
                offset = 0
                partial.unlink(missing_ok=True)
            mode = "ab" if offset else "wb"
            with partial.open(mode) as handle:
                reported = offset
                while block := response.read(8 * 1024 * 1024):
                    handle.write(block)
                    offset += len(block)
                    if offset - reported >= 256 * 1024 * 1024:
                        print(f"{destination.name}: {offset / 2**30:.2f} GiB", flush=True)
                        reported = offset
                handle.flush()
                os.fsync(handle.fileno())
        if digest(partial, "md5") != item["md5"]:
            raise RuntimeError(f"checksum mismatch after download: {destination}")
        os.replace(partial, destination)
        print(f"downloaded and verified {destination}", flush=True)


def main() -> None:
    root = PROJECT_ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=ASSET_MANIFEST)
    parser.add_argument("--workspace", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--prepare", nargs="+", choices=(
        "nmnist", "dvs_gesture", "cifar10_dvs"
    ))
    parser.add_argument("--download", nargs="+", choices=(
        "nmnist", "dvs_gesture", "cifar10_dvs"
    ))
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    if args.download:
        for dataset in args.download:
            download(dataset, manifest["datasets"][dataset], args.workspace)
    if args.prepare:
        for dataset in args.prepare:
            prepare(dataset, manifest["datasets"][dataset], args.workspace)
    result = audit(args.manifest, args.workspace)
    rendered = json.dumps(result, indent=2) + "\n"
    if args.output:
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(rendered)
        temporary.replace(args.output)
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
