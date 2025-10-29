#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Batch generator: randomly pairs videos and audios, then invokes generate.py
to render N outputs into a `saved_outputs` directory.

Defaults:
 - videos directory: `videos/` (mp4)
 - audios directory: `audios/` (mp3)
 - outputs directory: `saved_outputs/`

Usage:
  python generate_batch.py --count 5

Optional flags:
  --videos-dir path   (default: videos)
  --audios-dir path   (default: audios)
  --outputs-dir path  (default: saved_outputs)
  --seed 123          (optional, to make pairing deterministic)
"""

from __future__ import annotations

import argparse
import os
import random
import time
from typing import List


def list_files_with_ext(root: str, exts: List[str]) -> List[str]:
    out: List[str] = []
    if not os.path.isdir(root):
        return out
    for name in os.listdir(root):
        p = os.path.join(root, name)
        if not os.path.isfile(p):
            continue
        low = name.lower()
        if any(low.endswith(e) for e in exts):
            out.append(p)
    return sorted(out)


def main() -> None:
    ap = argparse.ArgumentParser(description="Batch-generate videos by pairing random videos and audios")
    ap.add_argument("--count", type=int, required=True, help="Number of outputs to produce")
    ap.add_argument("--videos-dir", default="videos", help="Directory containing input MP4 files")
    ap.add_argument("--audios-dir", default="audios", help="Directory containing background MP3 files")
    ap.add_argument("--outputs-dir", default="saved_outputs", help="Directory to write outputs")
    ap.add_argument("--seed", type=int, default=None, help="Random seed (optional)")
    args = ap.parse_args()

    if args.seed is not None:
        random.seed(args.seed)

    videos = list_files_with_ext(args.videos_dir, [".mp4", ".mov", ".mkv"])  # allow a few common containers
    audios = list_files_with_ext(args.audios_dir, [".mp3", ".wav", ".m4a"])   # allow common audio types

    if not videos:
        raise SystemExit(f"No videos found in: {args.videos_dir}")
    if not audios:
        raise SystemExit(f"No audios found in: {args.audios_dir}")

    os.makedirs(args.outputs_dir, exist_ok=True)

    # Import here so constants are available to override before each run
    import generate  # type: ignore

    for i in range(args.count):
        vid = random.choice(videos)
        aud = random.choice(audios)

        # Unique run folder name
        ts = time.strftime("%Y%m%d-%H%M%S")
        run_name = f"run_{ts}_{i+1:02d}"
        run_dir = os.path.join(args.outputs_dir, run_name)
        os.makedirs(run_dir, exist_ok=True)

        # Derive output file name from pair
        vbase = os.path.splitext(os.path.basename(vid))[0]
        abase = os.path.splitext(os.path.basename(aud))[0]
        out_name = f"{vbase}__{abase}.mp4"
        out_path = os.path.join(args.outputs_dir, out_name)

        # Override generate.py globals for this run
        generate.INPUT_MP4 = vid
        # Keep the same outro as configured in generate.py
        generate.BACKGROUND_AUDIO = aud
        generate.WORK_AUDIO_WAV = os.path.join(run_dir, "work_audio.wav")
        generate.TSV_PATH = os.path.join(run_dir, "captions.tsv")
        generate.ASS_PATH = os.path.join(run_dir, "captions.ass")
        generate.MAIN_RENDER_MP4 = os.path.join(run_dir, "main_render.mp4")
        generate.FINAL_OUTPUT_MP4 = out_path

        print(f"\n=== [{i+1}/{args.count}] Video: {vid} | Audio: {aud} ===")
        print(f"Output -> {out_path}")
        generate.main()

    print(f"\nDone. Outputs in: {args.outputs_dir}")


if __name__ == "__main__":
    main()

