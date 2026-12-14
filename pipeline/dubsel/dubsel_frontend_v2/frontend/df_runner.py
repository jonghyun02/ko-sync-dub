"""Runs ONLY inside the DF environment (/opt/df_py311: Python 3.11, torch 2.1.2, numpy<2,
deepfilternet 0.5.6). Loads DeepFilterNet2 exactly once, enhances the whole file (chunked with
crossfade when long) and writes <out> plus a meta json.

NOT verified locally (no DF env on the dev PC) -- verify on Colab; see notebooks cell 2.
"""
import argparse
import configparser
import inspect
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # for frontend.df_chunks (numpy only)

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from df.enhance import enhance, init_df  # noqa: E402

from frontend.df_chunks import plan_chunks, stitch  # noqa: E402


def find_config_ini(model_dir: str):
    cands = [Path(model_dir) / "config.ini", Path.home() / ".cache" / "DeepFilterNet" / model_dir / "config.ini"]
    try:
        from df.utils import get_cache_dir  # signature not verified: best effort only
        cands.append(Path(get_cache_dir()) / model_dir / "config.ini")
    except Exception:  # noqa: BLE001
        pass
    for c in cands:
        if c.exists():
            return c
    return None


def model_name_from(ini: Path | None):
    if ini is None:
        return None
    cp = configparser.ConfigParser(interpolation=None)
    cp.read(ini, encoding="utf-8")
    for sec in cp.sections():
        if cp.has_option(sec, "model"):
            return cp.get(sec, "model").strip()
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--model-dir", default="DeepFilterNet2")
    ap.add_argument("--post-filter", action="store_true")
    ap.add_argument("--chunk-if-longer", type=float, default=60)
    ap.add_argument("--chunk-sec", type=float, default=30)
    ap.add_argument("--overlap-sec", type=float, default=1)
    a = ap.parse_args()

    x, sr = sf.read(a.in_, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != 48000:
        raise SystemExit(f"DeepFilterNet needs 48 kHz input, got {sr}")

    model, df_state, _ = init_df(model_base_dir=a.model_dir, post_filter=a.post_filter,
                                  log_file=None)  # ONE load; log_file=None: no stray enhance.log (signature verified on Colab)
    plan = plan_chunks(len(x), sr, a.chunk_if_longer, a.chunk_sec, a.overlap_sec)

    t0 = time.perf_counter()
    outs = []
    for s, e in plan:
        seg = torch.from_numpy(np.ascontiguousarray(x[s:e])).unsqueeze(0).float()
        y = enhance(model, df_state, seg).squeeze(0).cpu().numpy().astype(np.float32)
        y = y[: e - s] if len(y) >= e - s else np.pad(y, (0, e - s - len(y)))
        outs.append(y)
    y = outs[0] if len(plan) == 1 else stitch(outs, plan, len(x), int(a.overlap_sec * sr))
    seconds = time.perf_counter() - t0

    sf.write(a.out, np.clip(y, -1.0, 1.0), sr, subtype="PCM_16")
    ini = find_config_ini(a.model_dir)
    Path(a.meta).write_text(json.dumps({
        "df_model_name": model_name_from(ini),
        "config_ini": str(ini) if ini else None,
        "model_dir_requested": a.model_dir,
        "load_count": 1, "n_chunks": len(plan), "seconds": seconds,
        "init_df_signature": str(inspect.signature(init_df)),
        "enhance_signature": str(inspect.signature(enhance)),
        "torch": torch.__version__,
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
