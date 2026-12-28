#!/usr/bin/env python3
"""Local Knowledge-to-Parameter (AlphaEdit) pipeline for Nexus GGUF models.

Runs the repo's exact closed-form K2P mapper (training/knowledge_to_param.py)
against facts exported from data/ and writes the resulting down_proj deltas back
into a new GGUF without ever materializing a second full-precision copy of the
model on disk.

Stages:
  plan      validate inputs and print a resource/feasibility report
  facts     validate/normalize data/vn_alphaedit_facts.json for this tokenizer
  convert   stream GGUF -> bf16/fp16/fp32 safetensors checkpoint (+tokenizer)
  apply     AlphaEditMapper over the checkpoint, save per-tensor Delta_W
  surgery   copy the source GGUF, adding Delta_W to each edited down_proj
  run       convert -> apply -> surgery -> optional cleanup
  selfcheck synthetic end-to-end check of the surgery/requantisation path

Example (full run on a machine with enough RAM/disk):
  python tools/k2p_gguf.py run \\
      --src ../nexus-3b-repaired-v5-kvopt-q4_k_m.gguf \\
      --data /home/thinkpad/Downloads/nexus-ngtantai/data \\
      --dtype bfloat16 --edit-layers 12,14,16,18 --v-steps 22
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

_REQUIRED = ("model", "training", "scripts")


def find_repo_root(start: Path | None = None) -> Path:
    env = os.environ.get("NEXUS_REPO_ROOT", "")
    if env and (Path(env) / "training" / "knowledge_to_param.py").is_file():
        return Path(env).resolve()
    here = (start or Path(__file__).resolve()).resolve()
    for parent in (here, *here.parents):
        if all((parent / part).is_dir() for part in _REQUIRED):
            if (parent / "training" / "knowledge_to_param.py").is_file():
                return parent
    raise FileNotFoundError(
        "Could not locate the Nexus framework root (model/, training/, scripts/) "
        "above tools/k2p_gguf.py"
    )


def _meminfo() -> dict[str, int]:
    out: dict[str, int] = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, _, rest = line.partition(":")
        parts = rest.split()
        if parts:
            out[key] = int(parts[0]) * 1024
    return out


def _gguf_info(src: Path) -> dict[str, Any]:
    import gguf

    reader = gguf.GGUFReader(str(src))
    fields = reader.fields

    def val(key: str, default: Any = None) -> Any:
        field = fields.get(key)
        return field.contents() if field is not None else default

    hidden = int(val("nexus.embedding_length", 0))
    layers = int(val("nexus.block_count", 0))
    heads = int(val("nexus.attention.head_count", 0))
    kv_heads = int(val("nexus.attention.head_count_kv", heads))
    head_dim = int(val("nexus.attention.head_dimension", hidden // max(heads, 1)))
    ffn = int(val("nexus.feed_forward_length", 0))
    experts = int(val("nexus.expert_count", 0))
    used = int(val("nexus.expert_used_count", experts))
    moe_ffn = int(val("nexus.expert_feed_forward_length", ffn))
    dense = {
        int(item) for item in str(val("nexus.moe.dense_layers", "")).split(",") if item.strip()
    }
    vocab = int(reader.tensors[0].data.shape[1]) if False else 0
    for tensor in reader.tensors:
        if tensor.name == "model.embed_tokens.weight":
            vocab = int(tensor.data.shape[0])
            break
    tied = bool(val("nexus.tie_embeddings", False))

    params = 0
    for layer in range(layers):
        params += hidden * (heads * head_dim) + hidden * (kv_heads * head_dim) * 2
        params += (heads * head_dim) * hidden
        if layer in dense or experts < 2:
            params += 3 * hidden * ffn
        else:
            params += used * 3 * hidden * moe_ffn
    params += vocab * hidden
    if not tied:
        params += vocab * hidden

    return {
        "hidden_size": hidden,
        "num_layers": layers,
        "num_heads": heads,
        "num_kv_heads": kv_heads,
        "head_dim": head_dim,
        "ffn": ffn,
        "num_experts": experts,
        "experts_per_tok": used,
        "moe_ffn": moe_ffn,
        "dense_layers": sorted(dense),
        "vocab_size": vocab,
        "tie_embeddings": tied,
        "params": params,
        "kv_compress_dim": int(val("nexus.attention.kv_compress_dim", 0) or 0),
        "file_bytes": src.stat().st_size,
        "tensor_count": len(reader.tensors),
    }


def _facts_payload(facts_path: Path) -> list[dict[str, str]]:
    raw = json.loads(facts_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"{facts_path} must contain a JSON list")
    facts: list[dict[str, str]] = []
    for idx, item in enumerate(raw):
        prompt = str(item.get("prompt", "")).strip()
        target = str(item.get("target", ""))
        if not prompt or not target.strip():
            continue
        facts.append(
            {
                "prompt": prompt,
                "target": target,
                "subject": str(item.get("subject", f"fact-{idx}")),
            }
        )
    if not facts:
        raise ValueError(f"No usable (prompt, target) pairs in {facts_path}")
    return facts


def _sample_even(items: Sequence[Any], limit: int) -> list[Any]:
    if limit <= 0 or limit >= len(items):
        return list(items)
    step = len(items) / float(limit)
    return [items[min(int(i * step), len(items) - 1)] for i in range(limit)]


PRESERVED_PROMPTS: list[str] = [
    "Viết hàm Python tính số Fibonacci và giải thích ngắn gọn.\n```python\ndef fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)\n```",  # noqa: E501
    "Write a Python function to sort a list using merge sort.\n```python\ndef merge_sort(arr):\n    if len(arr) <= 1:\n        return arr\n    mid = len(arr) // 2\n    left = merge_sort(arr[:mid])\n    right = merge_sort(arr[mid:])\n    return sorted(left + right)\n```",  # noqa: E501
    "Tính giá trị của 125 * 8 + 47 - 19.\nTa tính từng bước:\n1. 125 * 8 = 1000\n2. 1000 + 47 = 1047\n3. 1047 - 19 = 1028.\nKết quả là 1028.",  # noqa: E501
    "Giải phương trình bậc hai x^2 - 5x + 6 = 0.\nTa phân tích: (x - 2)(x - 3) = 0.\nSuy ra phương trình có hai nghiệm là x = 2 và x = 3.",  # noqa: E501
    "Giải thích ngắn gọn tại sao bầu trời có màu xanh.\nBầu trời có màu xanh do hiện tượng tán xạ Rayleigh: ánh sáng xanh lam có bước sóng ngắn nên bị các phân tử khí quyển tán xạ mạnh hơn các màu có bước sóng dài.",  # noqa: E501
    "What is the time complexity of binary search and hash map lookup?\nBinary search runs in O(log n) worst-case time on a sorted array, while hash map lookup runs in O(1) average time.",  # noqa: E501
    "Trình bày công thức thì hiện tại đơn trong tiếng Anh và cho ví dụ.\nCông thức thì hiện tại đơn:\n- Khẳng định: S + V(s/es) + O\n- Phủ định: S + do/does + not + V\n- Nghi vấn: Do/Does + S + V?\nVí dụ: She reads books every evening.",  # noqa: E501
    "Viết câu lệnh SQL đếm số đơn hàng theo từng khách hàng.\n```sql\nSELECT customer_id, COUNT(*) AS order_count\nFROM orders\nGROUP BY customer_id\nORDER BY order_count DESC;\n```",  # noqa: E501
    "Nêu định luật bảo toàn năng lượng trong Vật lí.\nNăng lượng không tự sinh ra và cũng không tự mất đi; nó chỉ chuyển hóa từ dạng này sang dạng khác hoặc truyền từ vật này sang vật khác.",  # noqa: E501
    "Giải thích sự khác nhau giữa RAM và SSD trong máy tính.\n- **RAM**: Bộ nhớ tạm tốc độ rất cao, mất dữ liệu khi tắt nguồn.\n- **SSD**: Bộ nhớ lưu trữ lâu dài giữ nguyên dữ liệu ngay cả khi tắt máy.",  # noqa: E501
    "Explain the difference between HTTP GET and POST requests.\n- **GET** retrieves data without side effects and passes parameters in the URL.\n- **POST** submits payloads in the request body to create or modify server resources.",  # noqa: E501
    "Trả lời ngắn gọn: Thủ đô của Việt Nam là Hà Nội, nằm bên bờ sông Hồng, có hơn 1.000 năm lịch sử với nhiều di tích nổi tiếng như Hồ Hoàn Kiếm và Văn Miếu - Quốc Tử Giám.",  # noqa: E501
]


def _resource_report(src: Path, data_dir: Path, dtype: str) -> dict[str, Any]:
    info = _gguf_info(src)
    elem = {"float32": 4, "float16": 2, "bfloat16": 2}[dtype]
    model_bytes = info["params"] * elem
    mem = _meminfo()
    avail = mem.get("MemAvailable", 0)
    disk = shutil.disk_usage(src.parent)
    facts_path = data_dir / "vn_alphaedit_facts.json"
    facts = _facts_payload(facts_path) if facts_path.is_file() else []
    return {
        "model": str(src),
        "model_info": info,
        "dtype": dtype,
        "est_checkpoint_bytes": model_bytes,
        "mem_available_bytes": avail,
        "mem_total_bytes": mem.get("MemTotal", 0),
        "swap_total_bytes": mem.get("SwapTotal", 0),
        "disk_free_bytes": disk.free,
        "disk_total_bytes": disk.total,
        "facts_file": str(facts_path),
        "facts_count": len(facts),
        "fits_ram": model_bytes <= max(0, avail + mem.get("SwapFree", 0)),
        "fits_disk": model_bytes + info["file_bytes"] <= max(0, disk.free),
    }


def cmd_plan(args: argparse.Namespace) -> int:
    dtype = _resolve_dtype(args.dtype, "cuda" if _cuda() else "cpu")
    report = _resource_report(args.src, args.data, dtype)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    verdict = []
    if not report["fits_disk"]:
        need = (report["est_checkpoint_bytes"] + report["model_info"]["file_bytes"]) / 2**30
        have = report["disk_free_bytes"] / 2**30
        verdict.append(f"DISK BLOCKED: need {need:.2f} GiB, free {have:.2f} GiB")
    if not report["fits_ram"]:
        need = report["est_checkpoint_bytes"] / 2**30
        have = (report["mem_available_bytes"] + 0) / 2**30
        verdict.append(f"RAM BLOCKED: need ~{need:.1f} GiB, available {have:.2f} GiB")
    if report["model_info"]["num_experts"] >= 2:
        verdict.append(
            "MoE model: AlphaEdit allocates ~105 MiB fp64 covariance + projector per "
            "edited expert down_proj; keep edit-layers small on CPU."
        )
    print("\n".join(verdict) if verdict else "READY: resource estimates pass")
    return 0 if report["fits_disk"] and report["fits_ram"] else 2


def cmd_facts(args: argparse.Namespace) -> int:
    facts = _facts_payload(args.data / "vn_alphaedit_facts.json")
    facts = _sample_even(facts, args.max_facts)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(facts, ensure_ascii=False, indent=2), encoding="utf-8")
    by_subject: dict[str, int] = {}
    for fact in facts:
        by_subject[fact["subject"]] = by_subject.get(fact["subject"], 0) + 1
    print(f"[facts] {len(facts)} triples -> {out}")
    print(f"[facts] {len(by_subject)} subjects, first={facts[0]['subject']!r}")
    return 0


def _resolve_dtype(name: str, device: str) -> str:
    if name != "auto":
        return name
    return "bfloat16" if device == "cuda" else "float32"


def cmd_convert(args: argparse.Namespace) -> int:
    repo = find_repo_root()
    sys.path.insert(0, str(repo / "scripts"))
    import gguf_to_safetensors as conv

    dtype = _resolve_dtype(args.dtype, "cuda" if _cuda() else "cpu")
    ckpt = Path(args.ckpt)
    ckpt.mkdir(parents=True, exist_ok=True)
    conv.convert_gguf_to_safetensors(
        Path(args.src),
        ckpt,
        dtype=dtype,
        chunk_rows=args.chunk_rows,
        overwrite=args.overwrite,
        verify=True,
    )
    print(f"[convert] checkpoint ready: {ckpt} (dtype={dtype})")
    return 0


def _cuda() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


def _tokenizer(ckpt: Path):
    from tokenizers import Tokenizer

    tok_path = ckpt / "tokenizer.json"
    if not tok_path.is_file():
        raise FileNotFoundError(
            f"{tok_path} missing; run the convert stage against a GGUF that embeds tokens/merges"
        )
    return Tokenizer.from_file(str(tok_path))


def cmd_apply(args: argparse.Namespace) -> int:
    repo = find_repo_root()
    sys.path.insert(0, str(repo))
    import torch

    from model.model import nexusForCausalLM
    from training.knowledge_to_param import (
        AlphaEditConfig,
        AlphaEditMapper,
        KnowledgeFact,
        get_decoder_layers,
        get_layer_down_projs,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype_name = _resolve_dtype(args.dtype, device)
    torch_dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[
        dtype_name
    ]
    if device == "cpu" and dtype_name != "float32":
        print("[apply] warning: this CPU lacks fast bf16/fp16 kernels; expect a large slowdown")

    ckpt = Path(args.ckpt)
    facts_path = Path(args.facts)
    facts = _sample_even(_facts_payload(facts_path), args.max_facts)
    tok = _tokenizer(ckpt)

    t0 = time.time()
    print(f"[apply] loading checkpoint {ckpt} (dtype={dtype_name}, device={device})")
    model = nexusForCausalLM.from_checkpoint(ckpt, map_location="cpu", dtype=torch_dtype)
    model.to(device)
    model.eval()
    n_layers = len(get_decoder_layers(model))
    print(f"[apply] model ready in {time.time() - t0:.1f}s, {n_layers} layers")

    edit_layers = tuple(
        sorted(
            {
                int(x)
                for x in str(args.edit_layers).split(",")
                if x.strip() and 0 <= int(x) < n_layers
            }
        )
    )
    if not edit_layers:
        raise ValueError(f"no valid edit layers in {args.edit_layers} for {n_layers} layers")

    encoded: list[KnowledgeFact] = []
    for item in facts:
        p_ids = tok.encode(item["prompt"]).ids
        t_ids = tok.encode(item["target"]).ids
        if p_ids and t_ids:
            encoded.append(KnowledgeFact(prompt_ids=p_ids, target_ids=t_ids, label=item["subject"]))
    if not encoded:
        raise ValueError("tokenizer produced empty prompt/target ids for every fact")

    preserved = [
        torch.tensor([tok.encode(prompt).ids[:256]], dtype=torch.long)
        for prompt in PRESERVED_PROMPTS
    ]

    snapshot_names: list[str] = []
    snapshot_before: dict[str, torch.Tensor] = {}
    for layer_idx in edit_layers:
        for sub, lin in get_layer_down_projs(get_decoder_layers(model)[layer_idx]):
            name = f"layers.{layer_idx}.{sub}"
            snapshot_names.append(name)
            snapshot_before[name] = lin.weight.detach().to("cpu", torch.float32).clone()

    cfg = AlphaEditConfig(
        edit_layers=edit_layers,
        v_steps=args.v_steps,
        v_lr=args.lr,
        v_weight_decay=1e-3,
        clamp_norm_factor=args.clamp_norm,
        ridge_lambda=args.ridge,
        null_threshold=args.null_thresh,
        min_null_ratio=args.min_null,
        max_null_ratio=args.max_null,
        progress_every=max(1, min(25, len(encoded))),
    )
    print(
        f"[apply] AlphaEdit: {len(encoded)} facts, layers={edit_layers}, "
        f"v_steps={cfg.v_steps}, projected modules={len(snapshot_names)}"
    )
    mapper = AlphaEditMapper(model, cfg)
    rep = mapper.apply(encoded, preserved)
    print(
        f"[apply] done: prob {rep.mean_prob_before:.4f} -> {rep.mean_prob_after:.4f} "
        f"(log gain {rep.mean_logprob_gain:+.3f}), drift={rep.max_preserved_drift:.6f}, "
        f"{rep.elapsed_s:.1f}s"
    )

    deltas: dict[str, torch.Tensor] = {}
    modules = {}
    for layer_idx in edit_layers:
        for sub, lin in get_layer_down_projs(get_decoder_layers(model)[layer_idx]):
            modules[f"layers.{layer_idx}.{sub}"] = lin
    for name in snapshot_names:
        weight = modules[name].weight.detach().to("cpu", torch.float32)
        delta = weight - snapshot_before[name]
        gguf_name = "model." + name + ".weight"
        deltas[gguf_name] = delta.contiguous()
        print(
            f"[apply] delta {gguf_name} shape={tuple(delta.shape)} |dW|max={delta.abs().max():.3e}"
        )
    snapshot_before.clear()
    gc.collect()

    out_deltas = Path(args.out)
    out_deltas.parent.mkdir(parents=True, exist_ok=True)
    from safetensors.torch import save_file

    save_file(deltas, str(out_deltas))
    report = {
        "mode": "alphaedit_k2p_gguf",
        "checkpoint": str(ckpt),
        "facts_file": str(facts_path),
        "num_facts": rep.num_facts,
        "dtype": dtype_name,
        "device": device,
        "edit_layers": list(rep.edit_layers),
        "mean_prob_before": round(rep.mean_prob_before, 6),
        "mean_prob_after": round(rep.mean_prob_after, 6),
        "mean_logprob_gain": round(rep.mean_logprob_gain, 6),
        "max_preserved_drift": round(rep.max_preserved_drift, 8),
        "null_ratios": {k: round(v, 4) for k, v in rep.null_ratios.items()},
        "elapsed_s": round(rep.elapsed_s, 1),
        "deltas_file": str(out_deltas),
        "delta_tensors": sorted(deltas),
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[apply] saved {len(deltas)} deltas -> {out_deltas}")
    print(f"[apply] report -> {report_path}")
    return 0


def _load_deltas(path: Path) -> dict[str, np.ndarray]:
    from safetensors import safe_open

    out: dict[str, np.ndarray] = {}
    with safe_open(str(path), framework="pt") as sf:
        for key in sf.keys():
            out[key] = sf.get_tensor(key).float().numpy()
    return out


def _add_delta_to_quantized(tensor: Any, delta: np.ndarray, *, rmerge: Any) -> Any:
    from gguf import GGMLQuantizationType
    from gguf.quants import dequantize

    qt = tensor.tensor_type
    if qt == GGMLQuantizationType.F32:
        arr = np.asarray(tensor.data, dtype=np.float32)
        if arr.shape != delta.shape:
            raise ValueError(f"{tensor.name}: F32 shape {arr.shape} != delta {delta.shape}")
        return (arr + delta).astype(np.float32)

    rows, cols = delta.shape

    arr = np.asarray(dequantize(tensor.data, qt), dtype=np.float32)
    if arr.shape[0] != rows or arr.shape[1] < cols:
        raise ValueError(
            f"{tensor.name}: dequant shape {arr.shape} incompatible with delta {(rows, cols)}"
        )
    arr[:, :cols] += delta
    if arr.shape[1] > cols:
        arr[:, cols:] = 0.0
    if qt == GGMLQuantizationType.Q4_K:
        quantized = rmerge.quantize_q4k_rows(arr)
    else:
        from gguf.quants import quantize

        quantized = quantize(arr, qt)
    if quantized.shape != tensor.data.shape:
        raise RuntimeError(
            f"{tensor.name}: requant shape {quantized.shape} != source {tensor.data.shape}"
        )
    return quantized.astype(np.uint8, copy=False)


def cmd_surgery(args: argparse.Namespace) -> int:
    import gguf

    repo = find_repo_root()
    sys.path.insert(0, str(repo / "scripts"))
    import repair_gguf_merge as rmerge

    src = Path(args.src)
    dst = Path(args.out)
    deltas = _load_deltas(Path(args.deltas))
    reader = gguf.GGUFReader(str(src))
    arch = str(reader.fields["general.architecture"].contents())
    dst.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(dst.parent).free
    if free < src.stat().st_size + 64 * 2**20:
        raise OSError(
            f"Not enough space for {dst}: need {src.stat().st_size / 2**30:.2f} GiB, "
            f"free {free / 2**30:.2f} GiB"
        )

    writer = gguf.GGUFWriter(str(dst), arch)
    rmerge._copy_metadata(
        reader,
        reader,
        writer,
        copy_kv_meta_from_ft=False,
        model_name=args.name or "Nexus-3B-Repaired-V5-K2P",
    )

    applied = 0
    missing = set(deltas)
    for tensor in reader.tensors:
        delta = deltas.get(tensor.name)
        if delta is None:
            writer.add_tensor(tensor.name, tensor.data, raw_dtype=tensor.tensor_type)
            continue
        payload = _add_delta_to_quantized(tensor, delta, rmerge=rmerge)
        writer.add_tensor(tensor.name, payload, raw_dtype=tensor.tensor_type)
        missing.discard(tensor.name)
        applied += 1
        print(f"[surgery] {tensor.name}: applied dW {delta.shape}")
    if missing:
        raise ValueError(f"deltas with no matching GGUF tensor: {sorted(missing)}")

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    verify = gguf.GGUFReader(str(dst))
    if len(verify.tensors) != len(reader.tensors):
        raise RuntimeError("tensor count changed during surgery")
    print(f"[surgery] wrote {dst} ({dst.stat().st_size / 2**30:.2f} GiB), applied={applied}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    work = Path(args.work)
    ckpt = work / "ckpt"
    deltas = work / "deltas.safetensors"
    report = work / "k2p_report.json"
    out_gguf = Path(args.out)

    ns = argparse.Namespace(
        src=args.src,
        ckpt=str(ckpt),
        dtype=args.dtype,
        chunk_rows=args.chunk_rows,
        overwrite=True,
    )
    cmd_convert(ns)

    ns = argparse.Namespace(
        ckpt=str(ckpt),
        facts=str(Path(args.data) / "vn_alphaedit_facts.json"),
        out=str(deltas),
        report=str(report),
        dtype=args.dtype,
        max_facts=args.max_facts,
        edit_layers=args.edit_layers,
        v_steps=args.v_steps,
        lr=args.lr,
        ridge=args.ridge,
        clamp_norm=args.clamp_norm,
        null_thresh=args.null_thresh,
        min_null=args.min_null,
        max_null=args.max_null,
    )
    cmd_apply(ns)

    ns = argparse.Namespace(src=args.src, deltas=str(deltas), out=str(out_gguf), name=args.name)
    cmd_surgery(ns)

    if not args.keep_ckpt:
        shutil.rmtree(ckpt, ignore_errors=True)
        print(f"[run] removed checkpoint {ckpt}")
    print(f"[run] done -> {out_gguf}")
    return 0


def cmd_selfcheck(args: argparse.Namespace) -> int:
    import gguf
    from gguf import GGMLQuantizationType
    from gguf.quants import dequantize, quantize
    from safetensors.torch import save_file

    repo = find_repo_root()
    sys.path.insert(0, str(repo / "scripts"))
    import repair_gguf_merge as rmerge

    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    src = work / "tiny-src.gguf"
    dst = work / "tiny-dst.gguf"
    dpath = work / "tiny-deltas.safetensors"

    rng = np.random.default_rng(0)
    q4k = rng.standard_normal((16, 256)).astype(np.float32)
    q40 = rng.standard_normal((16, 64)).astype(np.float32)
    f32 = rng.standard_normal((8,)).astype(np.float32)

    writer = gguf.GGUFWriter(str(src), "nexus")
    writer.add_uint32("nexus.block_count", 1)
    writer.add_tensor(
        "model.layers.0.mlp.experts.0.gate_proj.weight",
        rmerge.quantize_q4k_rows(q4k),
        raw_dtype=GGMLQuantizationType.Q4_K,
    )
    writer.add_tensor(
        "model.layers.0.mlp.experts.0.down_proj.weight",
        quantize(q40, GGMLQuantizationType.Q4_0),
        raw_dtype=GGMLQuantizationType.Q4_0,
    )
    writer.add_tensor("model.norm.weight", f32, raw_dtype=GGMLQuantizationType.F32)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    import torch

    deltas = {
        "model.layers.0.mlp.experts.0.gate_proj.weight": torch.full(
            (16, 256), 0.05, dtype=torch.float32
        ),
        "model.layers.0.mlp.experts.0.down_proj.weight": torch.full(
            (16, 64), -0.05, dtype=torch.float32
        ),
        "model.norm.weight": torch.full((8,), 0.25, dtype=torch.float32),
    }
    save_file(deltas, str(dpath))

    ns = argparse.Namespace(src=str(src), deltas=str(dpath), out=str(dst), name="selfcheck")
    cmd_surgery(ns)

    r = gguf.GGUFReader(str(dst))
    byname = {t.name: t for t in r.tensors}
    src_reader = gguf.GGUFReader(str(src))
    src_by = {t.name: t for t in src_reader.tensors}
    base_q4k = dequantize(
        src_by["model.layers.0.mlp.experts.0.gate_proj.weight"].data, GGMLQuantizationType.Q4_K
    )
    base_q40 = dequantize(
        src_by["model.layers.0.mlp.experts.0.down_proj.weight"].data, GGMLQuantizationType.Q4_0
    )
    expected_q4k = rmerge.quantize_q4k_rows(np.asarray(base_q4k, np.float32) + 0.05)
    expected_q40 = quantize(np.asarray(base_q40, np.float32) - 0.05, GGMLQuantizationType.Q4_0)
    expected_f32 = f32 + 0.25
    checks: list[tuple[str, bool, str]] = [
        (
            "model.layers.0.mlp.experts.0.gate_proj.weight",
            np.array_equal(
                np.asarray(byname["model.layers.0.mlp.experts.0.gate_proj.weight"].data),
                expected_q4k,
            ),
            "bytes != deterministic Q4_K requant",
        ),
        (
            "model.layers.0.mlp.experts.0.down_proj.weight",
            np.array_equal(
                np.asarray(byname["model.layers.0.mlp.experts.0.down_proj.weight"].data),
                expected_q40,
            ),
            "bytes != deterministic Q4_0 requant",
        ),
        (
            "model.norm.weight",
            np.allclose(
                np.asarray(byname["model.norm.weight"].data, dtype=np.float32),
                expected_f32,
                atol=1e-6,
            ),
            "F32 delta not exact",
        ),
    ]
    ok = True
    for name, passed, detail in checks:
        print(
            f"[selfcheck] {'PASS' if passed else 'FAIL'} {name}" + ("" if passed else f": {detail}")
        )
        ok = ok and passed
    if not ok:
        return 1
    print("[selfcheck] PASS: quantized delta surgery reproduces the deterministic requantisation")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("plan", help="validate inputs and print resource feasibility")
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--dtype", default="auto")
    p.set_defaults(func=cmd_plan)

    p = sub.add_parser("facts", help="validate/normalize the AlphaEdit fact set")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-facts", type=int, default=0)
    p.set_defaults(func=cmd_facts)

    p = sub.add_parser("convert", help="GGUF -> safetensors checkpoint")
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--dtype", default="auto")
    p.add_argument("--chunk-rows", type=int, default=2048)
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=cmd_convert)

    p = sub.add_parser("apply", help="run AlphaEditMapper and save Delta_W tensors")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--facts", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--dtype", default="auto")
    p.add_argument("--max-facts", type=int, default=0)
    p.add_argument("--edit-layers", default="12,14,16,18")
    p.add_argument("--v-steps", type=int, default=22)
    p.add_argument("--lr", type=float, default=0.12)
    p.add_argument("--ridge", type=float, default=0.05)
    p.add_argument("--clamp-norm", type=float, default=0.65)
    p.add_argument("--null-thresh", type=float, default=1e-2)
    p.add_argument("--min-null", type=float, default=0.10)
    p.add_argument("--max-null", type=float, default=0.80)
    p.set_defaults(func=cmd_apply)

    p = sub.add_parser("surgery", help="inject Delta_W into the source GGUF")
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--deltas", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--name", default=None)
    p.set_defaults(func=cmd_surgery)

    p = sub.add_parser("run", help="convert -> apply -> surgery")
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--work", type=Path, default=None)
    p.add_argument("--dtype", default="auto")
    p.add_argument("--chunk-rows", type=int, default=2048)
    p.add_argument("--max-facts", type=int, default=0)
    p.add_argument("--edit-layers", default="12,14,16,18")
    p.add_argument("--v-steps", type=int, default=22)
    p.add_argument("--lr", type=float, default=0.12)
    p.add_argument("--ridge", type=float, default=0.05)
    p.add_argument("--clamp-norm", type=float, default=0.65)
    p.add_argument("--null-thresh", type=float, default=1e-2)
    p.add_argument("--min-null", type=float, default=0.10)
    p.add_argument("--max-null", type=float, default=0.80)
    p.add_argument("--name", default=None)
    p.add_argument("--keep-ckpt", action="store_true")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("selfcheck", help="synthetic surgery/requantisation check")
    p.add_argument("--work", type=Path, default=Path(__file__).resolve().parent / ".selfcheck")
    p.set_defaults(func=cmd_selfcheck)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if getattr(args, "work", None) is None:
        args.work = Path(__file__).resolve().parent / ".k2p-work"
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
