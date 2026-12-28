#!/usr/bin/env python3
"""Zero-training layer-wise GGUF weight surgery / merge tool for Nexus models.

Repairs over-finetuned checkpoints (such as V5 early-EOS / lost-newline drift)
by blending `W = (1 - alpha(layer)) * W_base + alpha(layer) * W_ft` on changed
tensors in earlier/middle layers while restoring late output layers (and all
frozen tensors like embed_tokens / lm_head / k_proj / v_proj) directly from
`W_base` with zero re-quantization loss.

Also optionally preserves the DirectTurboKV (`nexus.attention.kv_compress_*`)
metadata from `--ft` so the repaired GGUF keeps low KV-cache RAM.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import gguf
import numpy as np
from gguf import GGMLQuantizationType
from gguf.quants import dequantize as gguf_dequantize
from gguf.quants import quantize as gguf_quantize

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_ROOT = _REPO_ROOT / "src"
for _path in (_REPO_ROOT, _SRC_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from scripts.safetensors_to_gguf_quantized import quantize_q4k_rows  # noqa: E402

_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.")
_KV_META_PREFIXES = (
    "nexus.attention.kv_compress_",
    "nexus.attention.kv_share_",
)


def _copy_metadata(
    base_reader: gguf.GGUFReader,
    ft_reader: gguf.GGUFReader,
    writer: gguf.GGUFWriter,
    *,
    copy_kv_meta_from_ft: bool,
    model_name: str | None,
) -> None:
    skip = {
        "GGUF.version",
        "GGUF.tensor_count",
        "GGUF.kv_count",
        "general.architecture",
    }

    def _emit_field(key: str, field: gguf.ReaderField) -> None:
        val = field.contents()
        ftype = field.types[0]
        if ftype == gguf.GGUFValueType.ARRAY:
            nested = len(field.types) > 2 and field.types[1] == gguf.GGUFValueType.ARRAY
            if key == "tokenizer.ggml.merges" and nested:
                val = [" ".join(val[i : i + 2]) for i in range(0, len(val), 2)]
            writer.add_array(key, val)
        elif ftype == gguf.GGUFValueType.STRING:
            writer.add_string(key, str(val))
        elif ftype == gguf.GGUFValueType.BOOL:
            writer.add_bool(key, bool(val))
        elif ftype == gguf.GGUFValueType.UINT8:
            writer.add_uint8(key, int(val))
        elif ftype == gguf.GGUFValueType.INT8:
            writer.add_int8(key, int(val))
        elif ftype == gguf.GGUFValueType.UINT16:
            writer.add_uint16(key, int(val))
        elif ftype == gguf.GGUFValueType.INT16:
            writer.add_int16(key, int(val))
        elif ftype == gguf.GGUFValueType.UINT32:
            writer.add_uint32(key, int(val))
        elif ftype == gguf.GGUFValueType.INT32:
            writer.add_int32(key, int(val))
        elif ftype == gguf.GGUFValueType.UINT64:
            writer.add_uint64(key, int(val))
        elif ftype == gguf.GGUFValueType.INT64:
            writer.add_int64(key, int(val))
        elif ftype == gguf.GGUFValueType.FLOAT32:
            writer.add_float32(key, float(val))
        elif ftype == gguf.GGUFValueType.FLOAT64:
            writer.add_float64(key, float(val))

    ft_kv_keys = (
        {k for k in ft_reader.fields if any(k.startswith(p) for p in _KV_META_PREFIXES)}
        if copy_kv_meta_from_ft
        else set()
    )

    for key, field in base_reader.fields.items():
        if key in skip or key in ft_kv_keys:
            continue
        if key == "general.name" and model_name:
            writer.add_string(key, model_name)
            continue
        _emit_field(key, field)

    for key in sorted(ft_kv_keys):
        _emit_field(key, ft_reader.fields[key])


def _layer_alpha(
    tensor_name: str,
    *,
    alpha: float,
    restore_from_layer: int,
    taper: bool,
    keep_lens: bool,
) -> float:
    m = _LAYER_RE.match(tensor_name)
    if not m:
        return 0.0
    layer_idx = int(m.group(1))
    if layer_idx >= restore_from_layer:
        return 0.0
    if not keep_lens and ("key_lens" in tensor_name or "lens_gate" in tensor_name):
        return 0.0
    if taper and restore_from_layer > 0:
        frac = layer_idx / float(restore_from_layer)
        return float(alpha * 0.5 * (1.0 + np.cos(np.pi * frac)))
    return float(alpha)


def _blend_tensor(
    t_base: gguf.ReaderTensor,
    t_ft: gguf.ReaderTensor,
    alpha: float,
) -> np.ndarray:
    qt = t_base.tensor_type
    if qt == GGMLQuantizationType.F32:
        wb = np.asarray(t_base.data, dtype=np.float32)
        wf = np.asarray(t_ft.data, dtype=np.float32)
        out = ((1.0 - alpha) * wb + alpha * wf).astype(np.float32)
        assert out.shape == t_base.data.shape, (t_base.name, out.shape, t_base.data.shape)
        return out

    wb = gguf_dequantize(t_base.data, qt).astype(np.float32, copy=False)
    wf = gguf_dequantize(t_ft.data, qt).astype(np.float32, copy=False)
    merged = (1.0 - alpha) * wb + alpha * wf
    del wb, wf

    if qt == GGMLQuantizationType.Q4_K:
        q = quantize_q4k_rows(merged)
    elif qt == GGMLQuantizationType.Q4_0:
        q = gguf_quantize(merged, GGMLQuantizationType.Q4_0)
    else:
        q = gguf_quantize(merged, qt)
    del merged
    assert q.shape == t_base.data.shape, (t_base.name, q.shape, t_base.data.shape)
    return q


def run_merge(
    base_path: Path,
    ft_path: Path,
    dst_path: Path,
    *,
    alpha: float = 0.35,
    restore_from_layer: int = 24,
    taper: bool = True,
    keep_lens: bool = False,
    copy_kv_meta_from_ft: bool = True,
    model_name: str | None = None,
) -> None:
    t0 = time.time()
    print(f"[merge] reading base={base_path.name} ft={ft_path.name} ...", flush=True)
    r_base = gguf.GGUFReader(str(base_path))
    if dst_path.resolve() in {base_path.resolve(), ft_path.resolve()}:
        raise ValueError("output --dst path must differ from --base and --ft")
    r_ft = gguf.GGUFReader(str(ft_path))
    ft_by_name = {t.name: t for t in r_ft.tensors}

    arch = str(r_base.fields["general.architecture"].contents())
    writer = gguf.GGUFWriter(str(dst_path), arch)
    _copy_metadata(
        r_base,
        r_ft,
        writer,
        copy_kv_meta_from_ft=copy_kv_meta_from_ft,
        model_name=model_name or f"Nexus-3B-Repaired-a{alpha:.2f}-L{restore_from_layer}",
    )

    n_base_raw = 0
    n_ft_raw = 0
    n_identical = 0
    n_blended = 0

    for tb in r_base.tensors:
        tf = ft_by_name.get(tb.name)
        a = _layer_alpha(
            tb.name,
            alpha=alpha,
            restore_from_layer=restore_from_layer,
            taper=taper,
            keep_lens=keep_lens,
        )
        if (
            tf is None
            or tf.tensor_type != tb.tensor_type
            or tf.data.shape != tb.data.shape
            or a <= 1e-6
        ):
            writer.add_tensor(tb.name, tb.data, raw_dtype=tb.tensor_type)
            n_base_raw += 1
            continue
        if a >= 1.0 - 1e-6:
            writer.add_tensor(tb.name, tf.data, raw_dtype=tf.tensor_type)
            n_ft_raw += 1
            continue
        if np.array_equal(tb.data, tf.data):
            writer.add_tensor(tb.name, tb.data, raw_dtype=tb.tensor_type)
            n_identical += 1
            continue
        blended = _blend_tensor(tb, tf, a)
        writer.add_tensor(tb.name, blended, raw_dtype=tb.tensor_type)
        n_blended += 1

    print(
        f"[merge] writing {dst_path} "
        f"(base_raw={n_base_raw}, ft_raw={n_ft_raw}, identical={n_identical}, blended={n_blended}) ...",
        flush=True,
    )
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"[merge] done in {time.time() - t0:.1f}s -> {dst_path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Layer-wise GGUF weight surgery / merge for Nexus models"
    )
    p.add_argument("--base", type=Path, required=True, help="Clean base GGUF path")
    p.add_argument("--ft", type=Path, required=True, help="Finetuned GGUF path")
    p.add_argument("--dst", type=Path, required=True, help="Output merged GGUF path")
    p.add_argument(
        "--alpha", type=float, default=0.35, help="Blend factor for ft weights (0=base, 1=ft)"
    )
    p.add_argument(
        "--restore-from-layer",
        type=int,
        default=24,
        help="Layer index from which weights are copied verbatim from --base (default 24 for 32-layer 3B)",
    )
    p.add_argument(
        "--no-taper", action="store_true", help="Disable cosine taper of alpha toward restore layer"
    )
    p.add_argument(
        "--keep-lens",
        action="store_true",
        help="Also blend key_lens/lens_gate (default: keep base)",
    )
    p.add_argument(
        "--no-kv-meta", action="store_true", help="Do not copy KV-compress metadata from --ft"
    )
    p.add_argument("--name", type=str, default=None, help="Override general.name metadata")
    args = p.parse_args()
    run_merge(
        args.base,
        args.ft,
        args.dst,
        alpha=args.alpha,
        restore_from_layer=args.restore_from_layer,
        taper=not args.no_taper,
        keep_lens=args.keep_lens,
        copy_kv_meta_from_ft=not args.no_kv_meta,
        model_name=args.name,
    )


if __name__ == "__main__":
    main()
