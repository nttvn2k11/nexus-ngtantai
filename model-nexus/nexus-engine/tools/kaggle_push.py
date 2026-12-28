#!/usr/bin/env python3
"""Build and push the one-shot Kaggle bundle that runs K2P on nexus-3b-repaired-v5.

Creates (or versions) the Kaggle dataset with the source GGUF, the AlphaEdit
facts, tools/k2p_gguf.py and a vendored `gguf` package, then pushes the GPU
script kernel that converts GGUF -> bf16, runs AlphaEditMapper and writes the
K2P-edited GGUF to /kaggle/working.

Run this from a normal shell with network access and working Kaggle credentials:
    python model-nexus/nexus-engine/tools/kaggle_push.py
    python model-nexus/nexus-engine/tools/kaggle_push.py --stage-only
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def _kaggle() -> list[str]:
    exe = shutil.which("kaggle")
    return [exe] if exe else [sys.executable, "-m", "kaggle"]


def _sh(cmd: list[str]) -> int:
    print("+ " + " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=False).returncode


def _reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)


def _place(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
        print(f"[stage] linked {dst.name} -> {src}")
    except OSError:
        shutil.copy2(src, dst)
        print(f"[stage] copied {dst.name} ({dst.stat().st_size / 2**30:.2f} GiB)")


def _vendor_framework(stage: Path, repo: Path) -> None:
    import zipfile

    dst = stage / "framework.zip"
    with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for part in ("model", "training", "scripts"):
            base = repo / part
            for file in sorted(base.rglob("*.py")):
                if "__pycache__" in file.parts:
                    continue
                zf.write(file, file.relative_to(repo))
    print(f"[stage] vendored framework -> {dst} ({dst.stat().st_size / 1024:.0f} KiB)")


def _vendor_gguf(stage: Path) -> None:
    import zipfile

    try:
        import gguf
    except ImportError as exc:
        raise SystemExit("gguf is not installed; pip install gguf (or llama-cpp-python)") from exc
    dst = stage / "gguf_vendor.zip"
    root = Path(gguf.__file__).parent
    with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file in sorted(root.rglob("*.py")):
            zf.write(file, Path("gguf") / file.relative_to(root))
    print(f"[stage] vendored gguf package -> {dst} ({dst.stat().st_size / 1024:.0f} KiB)")


def main(argv: list[str] | None = None) -> int:
    engine = Path(__file__).resolve().parent.parent
    repo = engine.parent.parent
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--user", default="qwqwwwwqw12", help="Kaggle username")
    parser.add_argument(
        "--model",
        type=Path,
        default=repo / "model-nexus" / "nexus-3b-repaired-v5-kvopt-q4_k_m.gguf",
    )
    parser.add_argument("--facts", type=Path, default=repo / "data" / "vn_alphaedit_facts.json")
    parser.add_argument("--framework-dataset", default="", help="optional extra framework dataset")
    parser.add_argument(
        "--dataset-slug", default=None, help="default: <user>/nexus-3b-repaired-v5-k2p-inputs"
    )
    parser.add_argument(
        "--kernel-slug", default=None, help="default: <user>/nexus-3b-repaired-v5-k2p"
    )
    parser.add_argument("--stage-only", action="store_true", help="build the bundle, do not upload")
    parser.add_argument(
        "--skip-dataset", action="store_true", help="reuse an existing dataset version"
    )
    args = parser.parse_args(argv)

    model = args.model.resolve()
    facts = args.facts.resolve()
    tool = engine / "tools" / "k2p_gguf.py"
    for path in (model, facts, tool):
        if not path.is_file():
            raise SystemExit(f"missing input file: {path}")
    if not model.name.endswith(".gguf"):
        raise SystemExit(f"model must be a .gguf file: {model}")

    dataset_slug = args.dataset_slug or f"{args.user}/nexus-3b-repaired-v5-k2p-inputs"
    kernel_slug = args.kernel_slug or f"{args.user}/nexus-3b-repaired-v5-k2p"
    dataset_slug = dataset_slug.lower()
    kernel_slug = kernel_slug.lower()

    stage = engine / ".kaggle-stage" / "inputs"
    kernel_dir = engine / ".kaggle-stage" / "kernel"
    _reset_dir(stage)
    _reset_dir(kernel_dir)

    _place(model, stage / model.name)
    shutil.copy2(facts, stage / facts.name)
    shutil.copy2(tool, stage / tool.name)
    _vendor_gguf(stage)
    _vendor_framework(stage, repo)

    (stage / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "id": dataset_slug,
                "title": "Nexus 3B Repaired V5 K2P Inputs",
                "licenses": [{"name": "CC0-1.0"}],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    shutil.copy2(engine / "tools" / "kaggle" / "kernel" / "k2p.py", kernel_dir / "k2p.py")
    (kernel_dir / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": kernel_slug,
                "title": "Nexus 3B Repaired V5 K2P AlphaEdit",
                "code_file": "k2p.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": True,
                "enable_gpu": True,
                "enable_tpu": False,
                "enable_internet": False,
                "dataset_sources": [dataset_slug]
                + ([args.framework_dataset] if args.framework_dataset else []),
                "competition_sources": [],
                "kernel_sources": [],
                "model_sources": [],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    total = sum(p.stat().st_size for p in stage.rglob("*") if p.is_file())
    print(f"[stage] {stage} ({total / 2**30:.2f} GiB) and {kernel_dir}")
    if args.stage_only:
        print("[stage] --stage-only: not uploading")
        return 0

    cli = _kaggle()
    if not args.skip_dataset:
        rc = _sh(cli + ["datasets", "create", "-p", str(stage)])
        if rc != 0:
            print("[push] dataset exists or create failed; versioning instead")
            _sh(cli + ["datasets", "version", "-p", str(stage), "-m", "K2P inputs refresh"])

    _sh(cli + ["kernels", "push", "-p", str(kernel_dir)])
    print(f"[push] kernel: {kernel_slug}")
    kcli = " ".join(cli)
    print(f"[push] status: {kcli} kernels status {kernel_slug}")
    out_dir = engine / ".kaggle-out"
    print(f"[push] download outputs: {kcli} kernels output {kernel_slug} -p {out_dir}")
    print(f"[push] result GGUF will be: {out_dir}/nexus-3b-repaired-v5-kvopt-k2p-q4_k_m.gguf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
