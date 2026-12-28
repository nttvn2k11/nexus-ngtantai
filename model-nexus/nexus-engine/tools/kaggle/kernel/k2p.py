import json
import os
import subprocess
import sys
from pathlib import Path

INPUTS = Path("/kaggle/input")


def one(pattern: str) -> Path:
    hits = sorted(INPUTS.rglob(pattern))
    if not hits:
        raise SystemExit(f"[k2p-v5] missing input matching {pattern!r} under {INPUTS}")
    return hits[0]


def main() -> int:
    fw_zip = one("framework.zip")
    fw_dir = Path("/kaggle/working/framework")
    if not (fw_dir / "training" / "knowledge_to_param.py").is_file():
        import zipfile

        with zipfile.ZipFile(fw_zip) as zf:
            zf.extractall(fw_dir)
    root = fw_dir
    vendor = one("gguf_vendor.zip")
    tool = one("k2p_gguf.py")
    src = next(p for p in INPUTS.rglob("nexus-3b-repaired-v5*.gguf"))
    facts = one("vn_alphaedit_facts.json")

    out = Path("/kaggle/working/nexus-3b-repaired-v5-kvopt-k2p-q4_k_m.gguf")
    work = Path("/kaggle/working/k2p-work")
    env = dict(
        os.environ,
        NEXUS_REPO_ROOT=str(root),
        PYTHONPATH=os.pathsep.join([str(vendor), str(root), os.environ.get("PYTHONPATH", "")]),
        OMP_NUM_THREADS=str(os.cpu_count() or 4),
    )
    print(f"[k2p-v5] framework={root}")
    print(f"[k2p-v5] model={src} ({src.stat().st_size / 2**30:.2f} GiB)")
    print(f"[k2p-v5] facts={facts}")
    cmd = [
        sys.executable,
        str(tool),
        "run",
        "--src",
        str(src),
        "--data",
        str(facts.parent),
        "--out",
        str(out),
        "--work",
        str(work),
        "--dtype",
        "bfloat16",
        "--edit-layers",
        "12,14,16,18",
        "--v-steps",
        "22",
    ]
    print("[k2p-v5] " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)

    report_path = work / "k2p_report.json"
    report = json.loads(report_path.read_text()) if report_path.is_file() else {}
    summary = {
        "output_gguf": str(out),
        "output_bytes": out.stat().st_size if out.is_file() else 0,
        "report": report,
    }
    print("[k2p-v5] RESULT " + json.dumps(summary, ensure_ascii=False))
    (Path("/kaggle/working/k2p_result.json")).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
