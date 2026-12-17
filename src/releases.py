"""Local trusted model staging, atomic activation and explicit rollback."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path

from src.inference import load_artifact


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        hasher = hashlib.sha256()
        for block in iter(lambda:handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def version_path(root: Path, version: str) -> Path:
    if not isinstance(version, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", version):
        raise ValueError("Invalid release version.")
    return root / "versions" / version


def write_atomic(path: Path, value: dict) -> None:
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        json.dump(value, file, indent=2)
        file.write("\n")
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def verified_artifact(root: Path, version: str) -> Path:
    directory = version_path(root, version)
    metadata = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    artifact = directory / "model.joblib"
    if metadata.get("version") != version or metadata.get("sha256") != digest(artifact):
        raise ValueError("Release artifact failed integrity verification.")
    return artifact


def stage(root: Path, version: str, source: Path, allow_test_only: bool = False) -> Path:
    destination = version_path(root, version)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise ValueError("Release version already exists; versions are immutable.")
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        folder = Path(tmp) / "release"
        folder.mkdir()
        artifact = folder / "model.joblib"
        shutil.copyfile(source, artifact)
        model = load_artifact(artifact, allow_test_only=allow_test_only)
        write_atomic(folder / "manifest.json", {"version":version, "sha256":digest(artifact),
                     "model":model["model_name"], "label_status":model["label_schema"]["approval"]["status"]})
        folder.rename(destination)
    return destination


def current(root: Path) -> dict:
    return json.loads((root / "current.json").read_text(encoding="utf-8"))


def activate(root: Path, version: str, allow_test_only: bool = False) -> dict:
    artifact = verified_artifact(root, version)
    load_artifact(artifact, allow_test_only=allow_test_only)
    previous = current(root).get("active") if (root / "current.json").exists() else None
    if previous == version:
        return current(root)
    pointer = {"active":version, "previous":previous}
    write_atomic(root / "current.json", pointer)
    return pointer


def rollback(root: Path, allow_test_only: bool = False) -> dict:
    previous = current(root).get("previous")
    if previous is None:
        raise ValueError("No previous release is available.")
    return activate(root, previous, allow_test_only=allow_test_only)


def active_artifact(root: Path) -> tuple[str, Path]:
    version = current(root)["active"]
    return version, verified_artifact(root, version)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--allow-test-only", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("stage")
    build.add_argument("version")
    build.add_argument("artifact", type=Path)
    release = sub.add_parser("activate")
    release.add_argument("version")
    sub.add_parser("rollback")
    sub.add_parser("status")
    args = parser.parse_args()
    if args.command == "stage":
        result = str(stage(args.root, args.version, args.artifact, args.allow_test_only))
    elif args.command == "activate":
        result = activate(args.root, args.version, args.allow_test_only)
    elif args.command == "rollback":
        result = rollback(args.root, args.allow_test_only)
    else:
        version, _ = active_artifact(args.root)
        result = {"active":version, "previous":current(args.root).get("previous")}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
