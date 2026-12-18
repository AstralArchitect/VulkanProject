#!/usr/bin/env python3
"""Generate the Vulkan FSR 3.1.4 shader permutation headers with AMD's driver.

The upstream FidelityFX_SC driver is Windows-only.  The small POSIX GLSL-only
port in tools/fsr3_shader_compiler keeps the upstream permutation/reflection
format, so the generated headers are consumed by the unmodified FSR backend.
All outputs stay in the selected build directory.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
SDK = ROOT / "third_party" / "FidelityFX-FSR3" / "sdk"
TOOL_SRC = ROOT / "tools" / "fsr3_shader_compiler" / "src"
VARIANTS = (("", 0), ("_wave64", 0), ("_16bit", 1), ("_wave64_16bit", 1))


def environment(extra_path: str | None = None) -> dict[str, str]:
    env = os.environ.copy()
    # Vibe may inject libraries which are incompatible with system tools.
    env.pop("LD_LIBRARY_PATH", None)
    env.pop("LD_PRELOAD", None)
    if extra_path:
        env["PATH"] = extra_path + os.pathsep + env.get("PATH", "")
    return env


def run(command: list[str], env: dict[str, str], *, stdout=None) -> None:
    subprocess.run(command, check=True, env=env, stdout=stdout, stderr=subprocess.STDOUT if stdout else None)


def newest(paths: list[Path]) -> float:
    return max((path.stat().st_mtime for path in paths if path.exists()), default=0.0)


def update_stamp(path_value: str | None, signature: str) -> None:
    if not path_value:
        return
    path = Path(path_value)
    content = f"// FSR 3 shader generation: {signature}\n"
    if path.exists() and path.read_text() == content:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def build_driver(build_dir: Path, cxx: str, env: dict[str, str]) -> Path:
    tool = build_dir / "FidelityFX_SC"
    libs = SDK / "tools" / "ffx_shader_compiler" / "libs"
    sources = [
        TOOL_SRC / "main.cpp",
        TOOL_SRC / "ffx_sc.cpp",
        TOOL_SRC / "glsl_compiler.cpp",
        TOOL_SRC / "utils.cpp",
        libs / "MD5" / "md5.cpp",
        libs / "tiny-process-library" / "process.cpp",
        libs / "tiny-process-library" / "process_unix.cpp",
        libs / "SPIRV-Reflect" / "spirv_reflect.cpp",
    ]
    includes = [
        TOOL_SRC,
        libs / "MD5",
        libs / "SPIRV-Reflect",
        libs / "tiny-process-library",
    ]
    dependencies = sources + list(TOOL_SRC.glob("*.h")) + list(TOOL_SRC.glob("*.hpp"))
    if tool.exists() and tool.stat().st_mtime >= newest(dependencies):
        return tool

    build_dir.mkdir(parents=True, exist_ok=True)
    temporary = tool.with_suffix(".tmp")
    command = [
        *shlex.split(cxx),
        "-std=c++17",
        "-O2",
        "-pthread",
        "-Wno-deprecated-declarations",
        "-Dwmain=ffx_sc_wmain",
        "-include",
        str(TOOL_SRC / "posix_compat.h"),
    ]
    command += [f"-I{path}" for path in includes]
    command += [str(path) for path in sources]
    command += ["-o", str(temporary)]
    print("Building the POSIX FidelityFX_SC GLSL driver...", flush=True)
    run(command, env)
    temporary.replace(tool)
    return tool


def tracked_files() -> list[Path]:
    files = [Path(__file__).resolve()]
    files += sorted((SDK / "src" / "backends" / "vk" / "shaders" / "fsr3upscaler").glob("*.glsl"))
    files += sorted((SDK / "include" / "FidelityFX" / "gpu" / "fsr3upscaler").glob("*.h"))
    files += sorted(TOOL_SRC.glob("*"))
    for library in ("MD5", "tiny-process-library", "SPIRV-Reflect"):
        files += sorted((SDK / "tools" / "ffx_shader_compiler" / "libs" / library).glob("*"))
    return [path for path in files if path.is_file()]


def generation_signature() -> str:
    digest = hashlib.sha256()
    for path in tracked_files():
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def generate(args: argparse.Namespace) -> Path:
    if not SDK.is_dir():
        raise RuntimeError(f"FSR 3 SDK not found at {SDK}; run scripts/fetch_fsr_sdk.py first")
    env = environment(args.tool_path)
    cxx = args.cxx or shutil.which("c++", path=env.get("PATH"))
    if not cxx:
        raise RuntimeError("A C++ compiler is required to build FidelityFX_SC")
    glslang = args.glslang or shutil.which("glslangValidator", path=env.get("PATH"))
    if not glslang:
        raise RuntimeError("glslangValidator was not found in PATH")

    build_dir = Path(args.build_dir).resolve()
    output = build_dir / "generated"
    logs = build_dir / "logs"
    output.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    tool = build_driver(build_dir, cxx, env)

    signature = generation_signature()
    stamp = build_dir / "generation.sha256"
    shader_dir = SDK / "src" / "backends" / "vk" / "shaders" / "fsr3upscaler"
    shaders = sorted(shader_dir.glob("*.glsl"))
    expected = [output / f"{shader.stem}{suffix}_permutations.h" for shader in shaders for suffix, _ in VARIANTS]
    if stamp.exists() and stamp.read_text().strip() == signature and all(path.exists() for path in expected):
        print(f"FSR 3 shader headers are up to date in {output}", flush=True)
        update_stamp(args.stamp, signature)
        return output

    base = [
        str(tool),
        "-reflection",
        "-deps=gcc",
        "-DFFX_GPU=1",
        "-DFFX_FSR3UPSCALER_OPTION_UPSAMPLE_SAMPLERS_USE_DATA_HALF=0",
        "-DFFX_FSR3UPSCALER_OPTION_ACCUMULATE_SAMPLERS_USE_DATA_HALF=0",
        "-DFFX_FSR3UPSCALER_OPTION_REPROJECT_SAMPLERS_USE_DATA_HALF=1",
        "-DFFX_FSR3UPSCALER_OPTION_POSTPROCESSLOCKSTATUS_SAMPLERS_USE_DATA_HALF=0",
        "-DFFX_FSR3UPSCALER_OPTION_UPSAMPLE_USE_LANCZOS_TYPE=2",
        "-compiler=glslang",
        "-e",
        "CS",
        "--target-env",
        "vulkan1.2",
        "-S",
        "comp",
        "-Os",
        "-DFFX_GLSL=1",
        "-DFFX_FSR3UPSCALER_OPTION_REPROJECT_USE_LANCZOS_TYPE={0,1}",
        "-DFFX_FSR3UPSCALER_OPTION_HDR_COLOR_INPUT={0,1}",
        "-DFFX_FSR3UPSCALER_OPTION_LOW_RESOLUTION_MOTION_VECTORS={0,1}",
        "-DFFX_FSR3UPSCALER_OPTION_JITTERED_MOTION_VECTORS={0,1}",
        "-DFFX_FSR3UPSCALER_OPTION_INVERTED_DEPTH={0,1}",
        "-DFFX_FSR3UPSCALER_OPTION_APPLY_SHARPENING={0,1}",
        f"-glslangexe={glslang}",
        f"-I{SDK / 'include' / 'FidelityFX' / 'gpu'}",
        f"-I{SDK / 'include' / 'FidelityFX' / 'gpu' / 'fsr3upscaler'}",
        "-num-threads=2",
        f"-output={output}",
    ]
    jobs = []
    for shader in shaders:
        for suffix, half in VARIANTS:
            name = shader.stem + suffix
            jobs.append((name, base + [f"-name={name}", f"-DFFX_HALF={half}", str(shader)]))

    def compile_one(job: tuple[str, list[str]]) -> tuple[str, int, float, str]:
        name, command = job
        started = time.monotonic()
        log_path = logs / f"{name}.log"
        with log_path.open("w") as log:
            result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        return name, result.returncode, time.monotonic() - started, str(log_path)

    print(f"Generating {len(jobs)} FSR 3 shader targets in {output}...", flush=True)
    failures = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for name, returncode, elapsed, log_path in pool.map(compile_one, jobs):
            print(f"  {name}: {'ok' if returncode == 0 else 'failed'} ({elapsed:.1f}s)", flush=True)
            if returncode:
                failures.append((name, log_path))
    if failures:
        for name, log_path in failures:
            print(f"--- {name} log ({log_path}) ---", file=sys.stderr)
            print(Path(log_path).read_text(errors="replace")[-6000:], file=sys.stderr)
        raise RuntimeError(f"{len(failures)} FSR 3 shader targets failed")

    missing = [str(path) for path in expected if not path.exists()]
    if missing:
        raise RuntimeError("Missing generated headers: " + ", ".join(missing))
    stamp.write_text(signature + "\n")
    update_stamp(args.stamp, signature)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", default=str(ROOT / "builddir" / "fsr3"))
    parser.add_argument("--cxx", help="C++ compiler used for the generator driver")
    parser.add_argument("--glslang", help="path to glslangValidator")
    parser.add_argument("--tool-path", help="optional directory prepended to PATH")
    parser.add_argument("--stamp", help="optional stamp file updated after generation")
    parser.add_argument("--list-dependencies", action="store_true", help="print files tracked by Meson")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.list_dependencies:
        for path in tracked_files():
            print(path)
        return 0
    try:
        output = generate(args)
    except (RuntimeError, subprocess.CalledProcessError) as error:
        print(f"FSR 3 shader generation failed: {error}", file=sys.stderr)
        return 1
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
