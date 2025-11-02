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
  python generate_batch.py --count 5 [--special-audio --special-audio-path FILE --special-audio-peaktime SECONDS]

Optional flags:
  --videos-dir path   (default: videos)
  --audios-dir path   (default: audios)
  --outputs-dir path  (default: saved_outputs)
  --seed 123          (optional, to make pairing deterministic)
  --special-audio             Use a single special audio for all runs and align peaktime at outro
  --special-audio-path FILE   Path to the special audio file (mp3/wav)
  --special-audio-peaktime S  Timestamp in seconds where the outro must start in the special audio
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

"""
python generate_batch.py --count 1 --special-audio --special-audio-path "TE CONOCÍ (Ultra Slowed).mp3" --special-audio-peaktime 23
"""

def main() -> None:
    ap = argparse.ArgumentParser(description="Batch-generate videos by pairing random videos and audios")
    ap.add_argument("--count", type=int, required=True, help="Number of outputs to produce")
    ap.add_argument("--videos-dir", default="videos", help="Directory containing input MP4 files")
    ap.add_argument("--audios-dir", default="audios", help="Directory containing background MP3 files")
    ap.add_argument("--outputs-dir", default="saved_outputs", help="Directory to write outputs")
    ap.add_argument("--seed", type=int, default=None, help="Random seed (optional)")
    ap.add_argument("--special-audio", action="store_true", help="Enable special audio alignment for all runs")
    ap.add_argument("--special-audio-path", type=str, default=None, help="Path to special audio (required if --special-audio)")
    ap.add_argument("--special-audio-peaktime", type=float, default=None, help="Peaktime in seconds (required if --special-audio)")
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

        # Derive a safe output file name from the pair and ensure uniqueness
        # Choose the audio used for naming: special audio path if enabled, else the random pick
        name_audio = args.special_audio_path if args.special_audio and args.special_audio_path else aud
        out_name = generate.safe_filename_from_pair(vid, name_audio)
        out_path = generate.ensure_unique_output_path(args.outputs_dir, out_name)

        # Override generate.py globals for this run
        generate.INPUT_MP4 = vid
        # Keep the same outro as configured in generate.py
        generate.BACKGROUND_AUDIO = aud
        # Special audio handling: set flags based on CLI
        if args.special_audio:
            if not args.special_audio_path or args.special_audio_peaktime is None:
                raise SystemExit("--special-audio requires --special-audio-path and --special-audio-peaktime")
            generate.SPECIAL_AUDIO = True
            generate.SPECIAL_AUDIO_PATH = args.special_audio_path
            generate.SPECIAL_AUDIO_PEAKTIME = float(args.special_audio_peaktime)
        else:
            generate.SPECIAL_AUDIO = False
            generate.SPECIAL_AUDIO_PATH = ""
            generate.SPECIAL_AUDIO_PEAKTIME = 0.0
        generate.WORK_AUDIO_WAV = os.path.join("work_audio.wav")
        generate.TSV_PATH = os.path.join("captions.tsv")
        generate.ASS_PATH = os.path.join("captions.ass")
        generate.MAIN_RENDER_MP4 = os.path.join("main_render.mp4")
        generate.FINAL_OUTPUT_MP4 = out_path

        shown_audio = name_audio
        print(f"\n=== [{i+1}/{args.count}] Video: {vid} | Audio: {shown_audio} ===")
        print(f"Output -> {out_path}")
        generate.main()

    print(f"\nDone. Outputs in: {args.outputs_dir}")


if __name__ == "__main__":
    main()
