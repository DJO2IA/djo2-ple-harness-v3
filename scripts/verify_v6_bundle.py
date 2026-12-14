"""Offline bundle hygiene; not a substitute for official kit validation."""
import argparse
import json
import os
import stat
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("repo_root", nargs="?", default=".")
    parser.add_argument("--require-artifacts", action="store_true")
    args = parser.parse_args()
    root = Path(args.repo_root)
    errors = []
    count = size = 0
    if not root.is_dir() or root.is_symlink():
        print("INVALID_REPO_ROOT")
        return 1
    artifacts = root / "artifacts"
    def walk_error(exc):
        errors.append("WALK_ERROR:" + str(exc))
    for directory, dirs, files in os.walk(root, followlinks=False, onerror=walk_error):
        base = Path(directory)
        if base == root and ".git" in dirs:
            dirs.remove(".git")
        for name in dirs + files:
            p = base / name
            mode = p.lstat().st_mode
            if stat.S_ISLNK(mode):
                errors.append("SYMLINK_FORBIDDEN:" + str(p))
                continue
            if name == ".env" or name.startswith(".env."):
                errors.append("ENV_FILE_FORBIDDEN:" + str(p))
            if not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
                errors.append("SPECIAL_FILE_FORBIDDEN:" + str(p))
                continue
            if stat.S_ISREG(mode):
                if p.is_relative_to(artifacts):
                    count += 1
                    size += p.stat().st_size
                with p.open("rb") as f:
                    prefix = f.read(1024)
                if prefix.startswith(b"version https://git-lfs.github.com/spec/v1"):
                    errors.append("LFS_POINTER:" + str(p))
                if name == ".gitattributes" and b"filter=lfs" in p.read_bytes():
                    errors.append("LFS_ATTRIBUTE:" + str(p))
    if not artifacts.is_dir() or artifacts.is_symlink():
        if args.require_artifacts or artifacts.exists():
            errors.append("MISSING_OR_INVALID_ARTIFACTS_DIR")
    else:
        manifest = artifacts / "manifest.json"
        if not manifest.is_file() or manifest.is_symlink():
            errors.append("MISSING_OR_INVALID_MANIFEST")
        else:
            try:
                if not isinstance(json.loads(manifest.read_text()), dict):
                    errors.append("INVALID_MANIFEST_SCHEMA")
            except (ValueError, OSError):
                errors.append("INVALID_MANIFEST_JSON")
    if count > 10000:
        errors.append("ARTIFACT_COUNT_EXCEEDED")
    if size > 512 * 1024 * 1024:
        errors.append("ARTIFACT_SIZE_EXCEEDED")
    for error in errors:
        print(error)
    print(f"files={count} bytes={size} errors={len(errors)}")
    return int(bool(errors))

if __name__ == "__main__":
    raise SystemExit(main())
