"""Qwen3-ASR worker for bench/stt_fi.py (runs in the isolated bench/qwen uv environment).

Same contract as bench/nemo/worker.py: reads `audio_<i>` float32 16 kHz mono arrays from an .npz,
transcribes them one by one and writes {"hyps": [...], "times": [...], ...} as JSON.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

SR = 16_000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-ASR-1.7B")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import torch
    from huggingface_hub import snapshot_download
    from qwen_asr import Qwen3ASRModel

    t0 = time.perf_counter()
    path = snapshot_download(args.model, revision=args.revision)
    model = Qwen3ASRModel.from_pretrained(
        path, dtype=torch.bfloat16, device_map="cuda:0" if args.device == "cuda" else "cpu",
        max_inference_batch_size=1, max_new_tokens=256,
    )
    load_s = time.perf_counter() - t0

    data = np.load(args.clips)
    n = len([k for k in data.files if k.startswith("audio_")])
    hyps: list[str] = []
    times: list[float] = []
    for i in range(n):
        audio = data[f"audio_{i}"].astype(np.float32)
        t = time.perf_counter()
        res = model.transcribe(audio=(audio, SR), language="Finnish")
        if args.device == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
        hyps.append(res[0].text)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"hyps": hyps, "times": times, "revision": args.revision, "load_s": load_s,
                   "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9 if args.device == "cuda" else 0.0},
                  f, ensure_ascii=False)


if __name__ == "__main__":
    main()
