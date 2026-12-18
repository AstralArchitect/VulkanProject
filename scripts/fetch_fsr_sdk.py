#!/usr/bin/env python3
"""Fetch the pinned AMD SDKs used by the optional FSR integration.

No SDK files are copied into the engine sources.  The two checkouts are
intentionally ignored by git; rerun this script after a fresh clone.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
URL = "https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK.git"
REPOSITORIES = {
    "third_party/FidelityFX-FSR3": (
        "v1.1.4",
        ["sdk"],
    ),
    "third_party/FidelityFX-SDK": (
        "v2.4.0",
        [
            "Kits/FidelityFX/api",
            "Kits/FidelityFX/backend/vk",
            "Kits/FidelityFX/docs",
            "Kits/FidelityFX/signedbin",
            "Kits/FidelityFX/upscalers",
        ],
    ),
}


def patch_fsr3_luma_history() -> None:
    """Match the GLSL UAV declaration to the SDK's FP16 luma-history images."""
    path = ROOT / "third_party/FidelityFX-FSR3/sdk/include/FidelityFX/gpu/fsr3upscaler/ffx_fsr3upscaler_callbacks_glsl.h"
    data = path.read_bytes()
    old = b"FSR3UPSCALER_BIND_UAV_LUMA_HISTORY, rgba8)"
    new = b"FSR3UPSCALER_BIND_UAV_LUMA_HISTORY, rgba16f)"
    if old in data:
        path.write_bytes(data.replace(old, new, 1))
        print("FSR 3: corrected the luma-history GLSL format to rgba16f")
    elif new not in data:
        raise RuntimeError(f"Unable to locate the FSR 3 luma-history declaration in {path}")


def git(repository: Path, *args: str) -> str:
    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    env.pop("LD_PRELOAD", None)
    result = subprocess.run(
        ["git", "-C", str(repository), *args],
        check=True,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return result.stdout.strip()


def fetch(relative: str, tag: str, sparse_paths: list[str]) -> None:
    repository = ROOT / relative
    if repository.exists() and not (repository / ".git").exists():
        raise RuntimeError(f"{repository} exists but is not a git checkout")
    if not repository.exists():
        repository.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env.pop("LD_LIBRARY_PATH", None)
        env.pop("LD_PRELOAD", None)
        subprocess.run(
            [
                "git",
                "clone",
                "--filter=blob:none",
                "--no-checkout",
                "--depth",
                "1",
                "--branch",
                tag,
                URL,
                str(repository),
            ],
            check=True,
            env=env,
        )
    else:
        # A partial clone may not have the requested tag locally yet.
        git(repository, "fetch", "--depth", "1", "origin", "tag", tag)

    git(repository, "sparse-checkout", "init", "--cone")
    git(repository, "sparse-checkout", "set", *sparse_paths)
    git(repository, "checkout", "--detach", tag)
    commit = git(repository, "rev-parse", "HEAD")
    print(f"{relative}: {tag} ({commit})")


def main() -> int:
    try:
        for relative, (tag, sparse_paths) in REPOSITORIES.items():
            fetch(relative, tag, sparse_paths)
            if relative == "third_party/FidelityFX-FSR3":
                patch_fsr3_luma_history()
    except (RuntimeError, subprocess.CalledProcessError) as error:
        print(f"Unable to fetch the AMD SDKs: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
