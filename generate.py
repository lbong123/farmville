#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Pipeline v3.1:
1) Extract audio from main MP4 -> WAV
2) Transcribe with stable_whisper -> TSV
3) Build group-based karaoke ASS (Montserrat, \an5 center) with:
   - per-font normalized stroke/shadow controls (0–100 -> ~0–4)
   - adjustable font weight (100–900)
   - trailing punctuation cleanup for captions
4) Render MAIN to 1080x1920 with:
   - scaled & centered video,
   - burned ASS,
   - footer (Montserrat)
   - top-layer reveal bars using stubbed timing
5) Concat MAIN_RENDER + OUTRO (normalize SAR/DAR/resolution)
6) Background audio plays entire (main+outro) duration
7) Output final MP4
"""

import csv
import os
import re
import shlex
import subprocess
from typing import Tuple, List, Optional, Dict
import random
import json

from tsv_grouping import group_words_by_punctuation
from openai import OpenAI
try:
    from dotenv import load_dotenv  # optional
except Exception:
    load_dotenv = None

# -----------------------------
# ====== GLOBAL CONSTANTS =====
# -----------------------------

# --- Paths (stubs; all relative to project root) ---
INPUT_MP4              = "videos\\2 options fail until success david goggins.mp4"
OUTRO_MP4              = "outro.mp4"
BACKGROUND_AUDIO       = "audios\\jhené aiko - stay ready (instrumental).mp3"
WORK_AUDIO_WAV         = "work_audio.wav"
TSV_PATH               = "captions.tsv"
ASS_PATH               = "captions.ass"
MAIN_RENDER_MP4        = "main_render.mp4"
FINAL_OUTPUT_MP4       = "final_output.mp4"

# --- Fonts ---
CAPTION_FONT_NAME      = "Montserrat"
CAPTION_FONT_TTF       = "Montserrat-VariableFont_wght.ttf"

# --- Canvas (vertical) ---
CANVAS_W               = 1080
CANVAS_H               = 1920

# --- Transcription ---
STABLE_WHISPER_MODEL   = "base"
MAX_WORDS_PER_GROUP    = 6

# --- Caption styling (ASS) ---
# Base font size for standard captions (non-motivational)
CAPTION_FONT_SIZE      = 45
# Base font size for motivational words/groups (is_motiv)
MOTIVATION_FONT_SIZE   = 30
CAPTION_PRIMARY_COLOR  = "&H00FFFFFF"
CAPTION_SECONDARY_COLOR= "&H00000000"
CAPTION_OUTLINE_COLOR  = "&H00000000"
CAPTION_BACK_COLOR     = "&H00000000"
MARGIN_L               = 40
MARGIN_R               = 40
MARGIN_V_FALLBACK      = 80

# --- Footer text ---
FOOTER_TEXT            = "MINDSET MOTIVATIONS OFF @ 2025"
FOOTER_FONT_SIZE       = 20
FOOTER_PADDING_ABOVE_VISIBLE_BOTTOM = 5  # px

# --- Background audio mix ---
FADE_OUT_DURATION      = 1.0
LOOP_BACKGROUND        = True

# --- Special background audio alignment ---
# When enabled, use SPECIAL_AUDIO_PATH as the background audio and align its
# timeline so that at the exact moment the OUTRO starts, the background audio
# is at SPECIAL_AUDIO_PEAKTIME seconds.
# Example: if PEAKTIME=30s and the main clip is 10s, we start playing the
# background at 20s so that at 10s (outro start) the bg audio hits 30s.
SPECIAL_AUDIO          = False
SPECIAL_AUDIO_PATH     = ""
SPECIAL_AUDIO_PEAKTIME = 0.0  # seconds

# --- Loudness targets (integrated LUFS) ---
MP4_TARGET_LUFS        = -14.0
MP3_TARGET_LUFS        = -21.0

# --- Audio de-clicking ---
# Short fades to eliminate clicks/buzz at joins and final tail
AUDIO_BOUNDARY_FADE    = 0.030  # seconds (join between main and outro)
FINAL_END_FADE         = 0.030  # seconds (final tail of full mix)

"""
Removed older peak/mean helpers in favor of loudnorm two-pass only.
"""

def ffmpeg_loudnorm_measure(
    path: str,
    target_I: float,
    start: Optional[float] = None,
    end: Optional[float] = None,
) -> Optional[dict]:
    """Measure loudness parameters for two-pass loudnorm.

    Returns a dict with keys: measured_I, measured_LRA, measured_TP, measured_thresh, offset
    or None if measurement fails.
    """
    try:
        afilters = []
        if start is not None or end is not None:
            a = max(0.0, float(start) if start is not None else 0.0)
            if end is not None and end >= 0:
                afilters.append(f"atrim=start={a:.3f}:end={float(end):.3f}")
            else:
                afilters.append(f"atrim=start={a:.3f}")
            afilters.append("asetpts=PTS-STARTPTS")
        afilters.append(f"loudnorm=I={target_I}:TP=-1.5:LRA=11:print_format=json")
        af = ",".join(afilters)
        cmd = f'ffmpeg -hide_banner -nostats -i "{path}" -map a:0 -af "{af}" -f null -'
        proc = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        txt = (proc.stderr or "") + (proc.stdout or "")

        def _grab(key: str) -> Optional[float]:
            m = re.search(rf'"{key}"\s*:\s*([-\d\.]+)', txt)
            return float(m.group(1)) if m else None

        measured_I = _grab("input_i")
        measured_LRA = _grab("input_lra")
        measured_TP = _grab("input_tp")
        measured_thresh = _grab("input_thresh")
        offset = _grab("target_offset")

        if None in (measured_I, measured_LRA, measured_TP, measured_thresh, offset):
            return None
        return {
            "measured_I": measured_I,
            "measured_LRA": measured_LRA,
            "measured_TP": measured_TP,
            "measured_thresh": measured_thresh,
            "offset": offset,
        }
    except Exception:
        return None

def build_loudnorm_second_pass_args(target_I: float, meas: Optional[dict]) -> str:
    base = f"loudnorm=I={target_I}:TP=-1.5:LRA=11:"
    if not meas:
        return base + "print_format=summary"
    return (
        base
        + f"measured_I={meas['measured_I']}:"
        + f"measured_LRA={meas['measured_LRA']}:"
        + f"measured_TP={meas['measured_TP']}:"
        + f"measured_thresh={meas['measured_thresh']}:"
        + f"offset={meas['offset']}:"
        + "linear=true:print_format=summary"
    )

# -----------------------------
# ====== FILENAME HELPERS =====
# -----------------------------

def safe_filename_from_pair(video_path: str, audio_path: str, ext: str = ".mp4") -> str:
    vb = os.path.splitext(os.path.basename(video_path))[0]
    ab = os.path.splitext(os.path.basename(audio_path))[0]
    name = f"{vb}__{ab}"
    # Replace invalid filesystem characters with underscore
    name = re.sub(r"[^A-Za-z0-9 _\.-]", "_", name)
    # Collapse multiple underscores/spaces
    name = re.sub(r"[ _]+", " ", name).strip()
    name = name.replace(" ", "_")
    # Limit length
    if len(name) > 120:
        name = name[:120]
    return name + ext

def ensure_unique_output_path(dir_path: str, filename: str) -> str:
    base, ext = os.path.splitext(filename)
    candidate = os.path.join(dir_path, filename)
    idx = 1
    while os.path.exists(candidate):
        candidate = os.path.join(dir_path, f"{base}_{idx}{ext}")
        idx += 1
    return candidate

# --- Encoding settings ---
X264_CRF               = 20
X264_PRESET            = "veryfast"
AUDIO_BITRATE          = "128k"

# --- Reveal timing ---
REVEAL_START           = 0.0
REVEAL_DURATION        = 3.0

# --- Per-font stylings (0–100 normalized to ~0–4 internally) ---
MONTSERRAT_SHADOW      = 50
MONTSERRAT_STROKE      = 20
FOOTER_SHADOW          = 10
FOOTER_STROKE          = 5

MONTSERRAT_MAX_SHADOW  = 4.0
MONTSERRAT_MAX_STROKE  = 4.0

# --- Font thickness (weight: 100–900) ---
MONTSERRAT_WEIGHT      = 800   # Captions weight

# --- Group rendering hold ---
# Extra seconds to keep each word group on screen after its last word ends
GROUP_HOLD_EXTRA       = 0.200

# --- Video grading (0–100 controls) ---
# Amount of grayscale to apply (0=no change, 100=full grayscale)
VIDEO_GRAY_0_100       = 50
# Amount of darkening to apply (0=no change, 100=max darken)
VIDEO_DARKEN_0_100     = 0
# Tunable max ranges for mapping 0–100 → eq params
VIDEO_DARKEN_MAX_BRIGHTNESS = 0.35  # maps to brightness in [-max, 0]
VIDEO_DARKEN_MAX_GAMMA      = 0.40  # maps to gamma in [1, 1+max]

# -----------------------------
# ====== UTILITIES ============
# -----------------------------

def run(cmd: str) -> None:
    print(f"\n$ {cmd}\n")
    proc = subprocess.run(shlex.split(cmd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace")
    print(proc.stdout)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed: {cmd}")

def ffprobe_dims(path: str) -> Tuple[int, int]:
    cmd = f'ffprobe -v error -select_streams v:0 -show_entries stream=width,height -of csv=p=0:s=x "{path}"'
    proc = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {path}:\n{proc.stderr}")

    out = (proc.stdout or "").strip()
    # Try to find the first WxH pattern robustly (handles extra lines/text)
    m = re.search(r"(?m)(\d+)\s*[x,\s:]\s*(\d+)", out)
    if m:
        return int(m.group(1)), int(m.group(2))

    # Fallbacks: try first non-empty line, split by separators
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        # Accept common separators
        for sep in ("x", ",", ";", " "):
            parts = [p for p in line.split(sep) if p.strip()]
            if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                return int(parts[0]), int(parts[1])

    raise ValueError(f"Unable to parse dimensions from ffprobe output for {path}: {out}")

def ffprobe_duration(path: str) -> float:
    cmd = f'ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 "{path}"'
    proc = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {path}:\n{proc.stderr}")
    try:
        return float(proc.stdout.strip())
    except Exception:
        return 0.0

def fit_within(src_w: int, src_h: int, dst_w: int, dst_h: int) -> Tuple[int, int, int, int]:
    scale = min(dst_w / src_w, dst_h / src_h)
    sw = int(round(src_w * scale / 2) * 2)
    sh = int(round(src_h * scale / 2) * 2)
    pad_x = (dst_w - sw) // 2
    pad_y = (dst_h - sh) // 2
    return sw, sh, pad_x, pad_y

def normalize_0_100(value: int, max_units: float) -> float:
    v = max(0.0, min(100.0, float(value)))
    return (v / 100.0) * max_units

def extract_audio(input_mp4: str, out_wav: str) -> None:
    run(f'ffmpeg -y -i "{input_mp4}" -vn -ac 1 -ar 16000 "{out_wav}"')

def transcribe_to_tsv(wav_path: str, tsv_path: str) -> None:
    import stable_whisper
    model = stable_whisper.load_model(STABLE_WHISPER_MODEL)
    result = model.transcribe(wav_path, word_timestamps=True)

    rows = []
    for seg in result.segments:
        for w in getattr(seg, "words", []):
            rows.append((w.start, w.end, w.word))
    if not rows:
        for seg in result.segments:
            rows.append((seg.start, seg.end, seg.text))

    with open(tsv_path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f, delimiter="\t")
        wr.writerow(["start", "end", "text"])
        for s, e, t in rows:
            wr.writerow([f"{float(s):.3f}", f"{float(e):.3f}", t.strip()])

def srt_time_from_seconds(t: float) -> str:
    if t < 0:
        t = 0.0
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = int(t % 60)
    cs = int(round((t - int(t)) * 100))
    if cs == 100:
        s += 1
        cs = 0
    return f"{h:d}:{m:02d}:{s:02d}.{cs:02d}"

def ass_escape(s: str) -> str:
    return s.replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}")

# -----------------------------
# === LONG GROUP SPLITTING ====
# -----------------------------

def split_long_groups_via_ai(
    groups: List[List[Tuple[float, float, str]]],
    group_strings: List[str],
) -> Tuple[List[List[Tuple[float, float, str]]], List[str]]:
    """
    Split long groups into semantically meaningful subgroups via AI.

    For any group exceeding MAX_WORDS_PER_GROUP tokens, this function calls an
    AI model to segment the tokens into natural, meaningful subgroups, each
    containing at most MAX_WORDS_PER_GROUP tokens. The AI is instructed to split
    based on semantic or syntactic boundaries (e.g., clauses, pauses, topic shifts)
    rather than strict length. A deterministic fallback is used if AI output is
    invalid or unavailable.

    Args:
        groups: List of token groups, where each token is (start_time, end_time, text).
        group_strings: Precomputed string representations for each group.

    Returns:
        A tuple (new_groups, new_group_strings) where:
            - new_groups: flattened list of all resulting subgroups.
            - new_group_strings: natural string representation for each new subgroup.
    """
    def _fallback_chunk_indices(n_tokens: int, max_chunk: int) -> List[Tuple[int, int]]:
        """Fallback: evenly chunk by max_chunk size."""
        return [(i, min(i + max_chunk - 1, n_tokens - 1)) for i in range(0, n_tokens, max_chunk)]

    def _join_tokens_natural(tokens: List[str]) -> str:
        """Join tokens into a natural string (simple spacing heuristic)."""
        out = ""
        for t in tokens:
            if t in {".", ",", "!", "?", ":", ";"}:
                out += t
            elif out.endswith(("(", "“", "‘", "-")):
                out += t
            else:
                out += (" " if out else "") + t
        return out.strip()

    # Identify which groups need splitting
    tasks = [
        {"index": i, "tokens": [t for _, _, t in grp]}
        for i, grp in enumerate(groups)
        if len(grp) > MAX_WORDS_PER_GROUP
    ]

    if not tasks:
        return groups, group_strings

    ai_results: Dict[int, List[Tuple[int, int]]] = {}

    try:
        load_dotenv()
        client = OpenAI()

        prompt = (
            "You are an expert linguistic segmenter.\n"
            "Given a list of tokenized sequences, split each sequence into smaller, meaningful segments.\n"
            f"Each segment must have at most {MAX_WORDS_PER_GROUP} tokens.\n"
            "You must split based on meaning, phrasing, or pauses, not just word count.\n"
            "Preserve token order and ensure complete, non-overlapping coverage.\n\n"
            "Return valid JSON only, with this schema:\n"
            '{"results":[{"index":int,"ranges":[[start,end],...]}...]}\n\n'
            f"tasks = {json.dumps(tasks, ensure_ascii=False)}"
        )

        response = client.responses.create(
            model="gpt-4o",
            input=prompt,
            temperature=0.2
        )
        data = json.loads(response.output_text)

        for item in data.get("results", []):
            idx = int(item.get("index"))
            ranges = []
            for r in item.get("ranges", []):
                if isinstance(r, list) and len(r) == 2:
                    a, b = int(r[0]), int(r[1])
                    if 0 <= a <= b:
                        ranges.append((a, b))
            if ranges:
                ai_results[idx] = ranges

    except Exception as e:
        print(f"[WARN] AI segmentation failed, falling back to deterministic split. ({e})")
        ai_results = {}

    # Build final group list
    new_groups: List[List[Tuple[float, float, str]]] = []
    new_group_strings: List[str] = []

    for idx, grp in enumerate(groups):
        tokens = [t for _, _, t in grp]

        if len(tokens) <= MAX_WORDS_PER_GROUP:
            new_groups.append(grp)
            if idx < len(group_strings):
                new_group_strings.append(group_strings[idx])
            else:
                new_group_strings.append(_join_tokens_natural(tokens))
            continue

        ranges = ai_results.get(idx) or _fallback_chunk_indices(len(tokens), MAX_WORDS_PER_GROUP)

        # Validate coverage and contiguity
        covered = [i for a, b in ranges for i in range(a, b + 1)]
        ok = (
            len(covered) == len(tokens)
            and sorted(covered) == list(range(len(tokens)))
        )
        if not ok:
            ranges = _fallback_chunk_indices(len(tokens), MAX_WORDS_PER_GROUP)

        # Build new subgroups
        for a, b in ranges:
            sub = grp[a:b + 1]
            new_groups.append(sub)
            new_group_strings.append(_join_tokens_natural([t for _, _, t in sub]))

    return new_groups, new_group_strings

# -----------------------------
# ====== ASS GENERATION =======
# -----------------------------
import re, random
from typing import List, Tuple, Optional

def write_ass_groups_karaoke(
    groups: List[List[Tuple[float, float, str]]],
    motivational: List[bool],
    ass_path: str,
    play_res_x: int,
    play_res_y: int,
    footer_pos_y: Optional[float] = None,
) -> None:
    outline_width = normalize_0_100(MONTSERRAT_STROKE, MONTSERRAT_MAX_STROKE)
    shadow_depth  = normalize_0_100(MONTSERRAT_SHADOW, MONTSERRAT_MAX_SHADOW)
    bold_flag = -1 if MONTSERRAT_WEIGHT >= 600 else 0
    footer_outline = normalize_0_100(FOOTER_STROKE, MONTSERRAT_MAX_STROKE)
    footer_shadow  = normalize_0_100(FOOTER_SHADOW, MONTSERRAT_MAX_SHADOW)

    size_norm = CAPTION_FONT_SIZE
    size_big  = int(round(CAPTION_FONT_SIZE * 1.25))

    style_hdr = (
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
        "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding"
    )
    sub_style = (
        f"Style: Sub,{CAPTION_FONT_NAME},{size_norm},{CAPTION_PRIMARY_COLOR},"
        f"{CAPTION_SECONDARY_COLOR},{CAPTION_OUTLINE_COLOR},{CAPTION_BACK_COLOR},"
        f"{bold_flag},0,0,0,100,100,0,0,1,{outline_width:.2f},{shadow_depth:.2f},"
        f"5,{MARGIN_L},{MARGIN_R},{MARGIN_V_FALLBACK},0"
    )
    sub_big_style = (
        f"Style: SubBig,{CAPTION_FONT_NAME},{size_big},{CAPTION_PRIMARY_COLOR},"
        f"{CAPTION_SECONDARY_COLOR},{CAPTION_OUTLINE_COLOR},{CAPTION_BACK_COLOR},"
        f"{bold_flag},0,0,0,100,100,0,0,1,{outline_width:.2f},{shadow_depth:.2f},"
        f"5,{MARGIN_L},{MARGIN_R},{MARGIN_V_FALLBACK},0"
    )
    footer_style_vals = (
        f"Style: Footer,{CAPTION_FONT_NAME},{FOOTER_FONT_SIZE},{CAPTION_PRIMARY_COLOR},"
        f"{CAPTION_SECONDARY_COLOR},{CAPTION_OUTLINE_COLOR},{CAPTION_BACK_COLOR},"
        f"{bold_flag},0,0,0,100,100,0,0,1,{footer_outline:.2f},{footer_shadow:.2f},"
        f"2,{MARGIN_L},{MARGIN_R},{MARGIN_V_FALLBACK},0"
    )

    with open(ass_path, "w", encoding="utf-8") as f:
        f.write("[Script Info]\n")
        f.write("ScriptType: v4.00+\n")
        f.write(f"PlayResX: {play_res_x}\n")
        f.write(f"PlayResY: {play_res_y}\n")
        f.write("ScaledBorderAndShadow: yes\n\n")
        f.write("[V4+ Styles]\n")
        f.write(style_hdr + "\n")
        f.write(sub_style + "\n")
        f.write(sub_big_style + "\n")
        f.write(footer_style_vals + "\n\n")
        f.write("[Events]\n")
        f.write("Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n")

        from kinetic_presets import generate_layout

        for idx, grp in enumerate(groups):
            if not grp:
                continue

            is_motiv = (idx < len(motivational) and motivational[idx])

            # Determine next group start
            next_start: Optional[float] = None
            if idx + 1 < len(groups) and groups[idx + 1]:
                try:
                    next_start = float(groups[idx + 1][0][0])
                except Exception:
                    next_start = None

            # --------------------------
            # NON-MOTIVATIONAL (unchanged)
            # --------------------------
            if not is_motiv:
                g_start = grp[0][0]
                g_end   = grp[-1][1] + GROUP_HOLD_EXTRA
                if next_start is not None:
                    g_end = min(g_end, max(g_start, next_start - 0.001))
                if g_end <= g_start:
                    g_end = g_start + 0.01

                segments: List[str] = []
                for (s, _e, t) in grp:
                    rel_ms = max(0, int(round((s - g_start) * 1000)))
                    seg = f"{{\\alpha&HFF&\\t({rel_ms},{rel_ms+1},\\alpha&H00&)}}" + ass_escape(t)
                    if segments:
                        segments.append(" " + seg)
                    else:
                        segments.append(seg)

                line_text = "".join(segments)
                line_text = re.sub(r"\s+([,\.\!\?;:])", r"\1", line_text)
                start = srt_time_from_seconds(g_start)
                end   = srt_time_from_seconds(g_end)
                f.write(f"Dialogue: 0,{start},{end},Sub,,0000,0000,0000,,{{\\an5}}{line_text}\n")
                continue

            # --------------------------
            # MOTIVATIONAL (karaoke + layout using real TSV timings)
            # --------------------------
            merged: List[Tuple[float, float, str]] = []
            for s, e, t in grp:
                tok = (t or "").strip()
                if re.fullmatch(r"[\.,!?;:]+", tok) and merged:
                    ps, pe, pt = merged[-1]
                    merged[-1] = (ps, max(pe, e), pt + tok)
                else:
                    merged.append((s, e, tok))
            if not merged:
                continue

            g_start = merged[0][0]
            g_end   = merged[-1][1] + GROUP_HOLD_EXTRA
            if next_start is not None:
                g_end = min(g_end, max(g_start, next_start - 0.001))
            if g_end <= g_start:
                g_end = g_start + 0.01

            layout_lines = generate_layout([tok for (_s, _e, tok) in merged], play_res_x, play_res_y)
            anchor_side = layout_lines[0]["anchor"]
            align_tag = "\\an4" if anchor_side == "left" else "\\an6"

            # === Dynamic vertical layout ===
            # Start cluster roughly in middle of screen
            total_height = sum(int(round(MOTIVATION_FONT_SIZE * it["scale"])) * 1.1 for it in layout_lines)
            y_cursor = (play_res_y / 2.0) - (total_height / 2.0)

            # Preserve the actual token timings from the TSV (merged order)
            seq_times: List[Tuple[float, float, str]] = [(float(s), float(e), t) for (s, e, t) in merged]
            t_idx = 0
            for line in layout_lines:
                scale = line["scale"]
                weight = line["weight"]
                fonts = line["fonts"]
                words = line["texts"]
                fs = max(20, int(round(MOTIVATION_FONT_SIZE * scale)))
                bflag = 1 if weight >= 600 else 0

                # Horizontal inset: 2–10% inward from edge
                pad_frac = random.choice([0.12, 0.16, 0.2, 0.24])
                if anchor_side == "right":
                    x_pos = play_res_x * (1.0 - pad_frac)
                else:
                    x_pos = play_res_x * pad_frac

                # Build progressive reveal using real word timings
                seg_parts: List[str] = []
                for wi, tok in enumerate(words):
                    font = fonts[min(wi, len(fonts)-1)]
                    # Map next token timing from the merged sequence
                    if t_idx < len(seq_times):
                        s_f, e_f, _orig = seq_times[t_idx]
                    else:
                        # Safety fallback: no timing left; keep at group start
                        s_f, e_f = g_start, g_start
                    rel_ms = max(0, int(round((s_f - g_start) * 1000)))
                    seg_parts.append(
                        f"{{\\fn{ass_escape(font)}\\fs{fs}\\b{bflag}\\alpha&HFF&\\t({rel_ms},{rel_ms+1},\\alpha&H00&)}}{ass_escape(tok)}"
                    )
                    if wi < len(words) - 1:
                        seg_parts.append(" ")
                    t_idx += 1

                line_text = "".join(seg_parts)

                start = srt_time_from_seconds(g_start)
                end   = srt_time_from_seconds(g_end)
                f.write(
                    f"Dialogue: 0,{start},{end},SubBig,,0000,0000,0000,,"
                    f"{{{align_tag}\\pos({x_pos:.1f},{y_cursor:.1f})}}{line_text}\n"
                )

                # Advance vertical cursor based on font size (tight stack)
                y_cursor += fs


        # Footer unchanged
        if footer_pos_y is not None and FOOTER_TEXT:
            cx = play_res_x / 2.0
            start = srt_time_from_seconds(0.0)
            end   = srt_time_from_seconds(24 * 3600.0)
            footer_payload = f"{{\\an2\\pos({cx:.1f},{footer_pos_y:.1f})}}{ass_escape(FOOTER_TEXT)}"
            f.write(f"Dialogue: 0,{start},{end},Footer,,0000,0000,0000,,{footer_payload}\n")


# -----------------------------
# ====== MAIN RENDER BUILD ====
# -----------------------------

def build_main_with_subs_footer_reveal(input_mp4: str, ass_path: str, output_mp4: str,
                                       scaled_w: int, scaled_h: int, pad_x: int, pad_y: int) -> None:
    """
    Build the main render with subs + footer text (both using Montserrat).
    """
    # Footer rendered via ASS; no drawtext layer

    # Bars for top/bottom reveal
    bars_dur = max(0.1, REVEAL_START + REVEAL_DURATION + 0.25)
    top_bar  = f"color=s={CANVAS_W}x{CANVAS_H//2}:c=black@1:d={bars_dur}[top]"
    bot_bar  = f"color=s={CANVAS_W}x{CANVAS_H//2}:c=black@1:d={bars_dur}[bot]"

    # Pre-process INPUT_MP4 only (grayscale/darken) using eq filter
    # Randomize grayscale strength between 40-60
    gray_pct = random.uniform(60, 80)
    gray_amt = max(0.0, min(1.0, 1.0 - (gray_pct / 100.0)))  # saturation
    dark_b   = -normalize_0_100(VIDEO_DARKEN_0_100, VIDEO_DARKEN_MAX_BRIGHTNESS)       # brightness (<= 0)
    dark_g   = 1.0 + normalize_0_100(VIDEO_DARKEN_0_100, VIDEO_DARKEN_MAX_GAMMA)       # gamma (>= 1)

    pre_fx_parts = []
    if abs(gray_amt - 1.0) > 1e-6 or abs(dark_b) > 1e-6 or abs(dark_g - 1.0) > 1e-6:
        pre_fx_parts.append(f"eq=saturation={gray_amt:.3f}:brightness={dark_b:.3f}:gamma={dark_g:.3f}")
    pre_fx = ("" if not pre_fx_parts else ",".join(pre_fx_parts) + ",")

    # Base video processing (apply pre_fx only to [0:v])
    base = (
        f"[0:v]{pre_fx}scale={scaled_w}:{scaled_h},"
        f"pad={CANVAS_W}:{CANVAS_H}:{pad_x}:{pad_y}:color=black,"
        f"subtitles='{ass_path}':fontsdir='.'[base]"
    )

    # Overlay reveal animation
    RS = REVEAL_START
    RD = max(REVEAL_DURATION, 0.001)
    overlays = (
        f"[base][top]overlay=x=0:"
        f"y='if(lt(t,{RS}),0, if(lt(t,{RS + RD}), -overlay_h*((t-{RS})/{RD}), -overlay_h))'[v1];"
        f"[v1][bot]overlay=x=0:"
        f"y='if(lt(t,{RS}),main_h/2, if(lt(t,{RS + RD}), main_h/2 + overlay_h*((t-{RS})/{RD}), main_h))'[vout]"
    )

    vf = f"{base};{top_bar};{bot_bar};{overlays}"

    cmd = (
        f'ffmpeg -y -i "{input_mp4}" -vf "{vf}" '
        f'-c:v libx264 -crf {X264_CRF} -preset {X264_PRESET} -pix_fmt yuv420p '
        f'-c:a aac -b:a {AUDIO_BITRATE} -movflags +faststart "{output_mp4}"'
    )
    run(cmd)

# -----------------------------
# ====== CONCAT + MIX =========
# -----------------------------

def concat_and_mix_bgm(main_render_mp4: str, outro_mp4: str, bg_audio: str, out_mp4: str, total_duration: float) -> None:
    if total_duration <= 0:
        total_duration = 99999

    # Determine which background audio to use
    bg_path = SPECIAL_AUDIO_PATH if SPECIAL_AUDIO and SPECIAL_AUDIO_PATH else bg_audio

    # For alignment, find the actual time when outro starts in the concatenation
    # Use the main render duration for precise alignment
    try:
        main_len = ffprobe_duration(main_render_mp4)
    except Exception:
        main_len = max(0.0, total_duration - ffprobe_duration(outro_mp4))

    # Compute offset so that at t=main_len (outro start), bg audio is at SPECIAL_AUDIO_PEAKTIME
    # offset = PEAKTIME - main_len
    align = SPECIAL_AUDIO and SPECIAL_AUDIO_PEAKTIME is not None
    offset = (SPECIAL_AUDIO_PEAKTIME - main_len) if align else 0.0

    loop_flag = "-stream_loop -1" if LOOP_BACKGROUND else ""

    # We will loudness-normalize program audio (main+outro) to MP4_TARGET_LUFS
    # and the background audio to MP3_TARGET_LUFS using two-pass loudnorm where possible.
    try:
        outro_len = ffprobe_duration(outro_mp4)
    except Exception:
        outro_len = max(0.0, total_duration - main_len)

    # Background segment peak depending on alignment/offset
    bg_seg_start: Optional[float] = None
    bg_seg_end: Optional[float] = None
    if align and offset >= 0:
        bg_seg_start = offset
        bg_seg_end = offset + total_duration
    elif align and offset < 0:
        # Only a portion of bg audio is used after the delay
        bg_seg_start = 0.0
        bg_seg_end = max(0.0, total_duration + offset)
    else:
        bg_seg_start = 0.0
        bg_seg_end = total_duration

    # Precompute loudnorm measurements for two-pass normalization
    prog0_meas = ffmpeg_loudnorm_measure(main_render_mp4, MP4_TARGET_LUFS)
    prog1_meas = ffmpeg_loudnorm_measure(outro_mp4, MP4_TARGET_LUFS)

    # If there is leading silence due to negative offset, include it in the average
    used_duration = None
    if align and offset < 0:
        used_duration = max(0.0, total_duration + offset)
    else:
        used_duration = bg_seg_end - (bg_seg_start or 0.0)
    used_duration = max(0.0, used_duration)

    # Nothing to adjust here for gain; fade still uses total_duration.

    # Compute volume adjustment in dB
    # No debug or computed gain; normalization is done by loudnorm in graph.

    # Build background audio filter based on offset sign
    fade_start = max(0.0, total_duration - FADE_OUT_DURATION)
    if align and offset >= 0:
        # Start reading bg audio from 'offset' seconds
        bg_meas = ffmpeg_loudnorm_measure(bg_path, MP3_TARGET_LUFS, start=offset, end=offset + total_duration)
        bg_ln = build_loudnorm_second_pass_args(MP3_TARGET_LUFS, bg_meas)
        bg_chain = (
            f"[2:a]atrim=start={offset:.3f}:end={offset + total_duration:.3f},"
            "asetpts=PTS-STARTPTS,"
            f"{bg_ln},"
            "aformat=sample_fmts=s16:sample_rates=48000:channel_layouts=stereo,"
            f"afade=t=out:st={fade_start:.3f}:d={FADE_OUT_DURATION:.3f}[bg]"
        )
    elif align and offset < 0:
        # Need leading silence so that at t=main_len, bg reaches PEAKTIME
        delay_ms = int(round((-offset) * 1000))
        used = max(0.0, total_duration + offset)
        bg_meas = ffmpeg_loudnorm_measure(bg_path, MP3_TARGET_LUFS, start=0.0, end=used)
        bg_ln = build_loudnorm_second_pass_args(MP3_TARGET_LUFS, bg_meas)
        bg_chain = (
            f"[2:a]atrim=0:{used:.3f},asetpts=PTS-STARTPTS,{bg_ln},aformat=sample_fmts=s16:sample_rates=48000:channel_layouts=stereo,adelay={delay_ms}:all=1,"
            f"afade=t=out:st={fade_start:.3f}:d={FADE_OUT_DURATION:.3f}[bg]"
        )
    else:
        # Default behavior (no special alignment)
        bg_meas = ffmpeg_loudnorm_measure(bg_path, MP3_TARGET_LUFS, start=0.0, end=total_duration)
        bg_ln = build_loudnorm_second_pass_args(MP3_TARGET_LUFS, bg_meas)
        bg_chain = (
            f"[2:a]atrim=0:{total_duration:.3f},asetpts=PTS-STARTPTS,{bg_ln},aformat=sample_fmts=s16:sample_rates=48000:channel_layouts=stereo,"
            f"afade=t=out:st={fade_start:.3f}:d={FADE_OUT_DURATION:.3f}[bg]"
        )

    # Build program loudnorm with two-pass params when available
    ln0 = build_loudnorm_second_pass_args(MP4_TARGET_LUFS, prog0_meas)
    ln1 = build_loudnorm_second_pass_args(MP4_TARGET_LUFS, prog1_meas)
    filter_complex = (
        "[0:v]setsar=1:1,setdar=9/16,format=yuv420p[v0];"
        "[1:v]scale=1080:1920:force_original_aspect_ratio=decrease,setsar=1:1,setdar=9/16,format=yuv420p[v1];"
        f"[0:a]{ln0},aformat=sample_fmts=s16:sample_rates=48000:channel_layouts=stereo,aresample=48000:async=1:first_pts=0,"
        f"afade=t=out:st={max(0.0, main_len - AUDIO_BOUNDARY_FADE):.3f}:d={AUDIO_BOUNDARY_FADE:.3f}[a0n];"
        f"[1:a]{ln1},aformat=sample_fmts=s16:sample_rates=48000:channel_layouts=stereo,aresample=48000:async=1:first_pts=0,"
        f"afade=t=in:st=0:d={AUDIO_BOUNDARY_FADE:.3f}[a1n];"
        "[v0][a0n][v1][a1n]concat=n=2:v=1:a=1[vcat][acat];"
        f"{bg_chain};"
        "[acat][bg]amix=inputs=2:duration=first:normalize=1:dropout_transition=0,aresample=async=1[aout];"
        f"[aout]afade=t=out:st={max(0.0, (main_len + outro_len) - FINAL_END_FADE):.3f}:d={FINAL_END_FADE:.3f}[aoutf]"
    )

    cmd = (
        f'ffmpeg -y -i "{main_render_mp4}" -i "{outro_mp4}" {loop_flag} -i "{bg_path}" '
        f'-filter_complex "{filter_complex}" '
        f'-map "[vcat]" -map "[aoutf]" '
        f'-c:v libx264 -crf {X264_CRF} -preset {X264_PRESET} -pix_fmt yuv420p '
        f'-c:a aac -b:a {AUDIO_BITRATE} -movflags +faststart "{out_mp4}"'
    )
    run(cmd)

# -----------------------------
# ====== MAIN PIPELINE ========
# -----------------------------

def main():
    in_w, in_h = ffprobe_dims(INPUT_MP4)
    sw, sh, pad_x, pad_y = fit_within(in_w, in_h, CANVAS_W, CANVAS_H)
    print(f"Main source: {in_w}x{in_h} -> Scaled: {sw}x{sh} at ({pad_x},{pad_y}) within {CANVAS_W}x{CANVAS_H}")

    extract_audio(INPUT_MP4, WORK_AUDIO_WAV)
    transcribe_to_tsv(WORK_AUDIO_WAV, TSV_PATH)

    # Group words
    groups, group_strings = group_words_by_punctuation(TSV_PATH)
    # Split long groups (>10 words) into subgroups before classification
    groups, group_strings = split_long_groups_via_ai(groups, group_strings)
    # Now classify motivational lines via OpenAI
    if load_dotenv is not None:
        load_dotenv()
    client = OpenAI()
    prompt = (
        "You will receive a JSON array named group_strings. "
        "For each element, return true if the text is motivational (inspiring, encouraging, "
        "promoting positive action or mindset), otherwise false. "
        "Output only a JSON array of booleans with the same length. No extra text.\n\n"
        f"group_strings = {json.dumps(group_strings, ensure_ascii=False)}"
    )
    response = client.responses.create(
        model="gpt-5",
        input=prompt,
    )
    motivational_flags = json.loads(response.output_text)

    # Place footer just above visible bottom of the scaled video area
    visible_bottom_y = pad_y + sh
    footer_y = visible_bottom_y - FOOTER_PADDING_ABOVE_VISIBLE_BOTTOM
    write_ass_groups_karaoke(groups, motivational_flags, ASS_PATH, CANVAS_W, CANVAS_H, footer_pos_y=footer_y)

    build_main_with_subs_footer_reveal(INPUT_MP4, ASS_PATH, MAIN_RENDER_MP4, sw, sh, pad_x, pad_y)

    dur_main  = ffprobe_duration(INPUT_MP4)
    dur_outro = ffprobe_duration(OUTRO_MP4)
    total_dur = dur_main + dur_outro
    print(f"Durations — main: {dur_main:.3f}s, outro: {dur_outro:.3f}s, total: {total_dur:.3f}s")

    concat_and_mix_bgm(MAIN_RENDER_MP4, OUTRO_MP4, BACKGROUND_AUDIO, FINAL_OUTPUT_MP4, total_dur)


if __name__ == "__main__":
    main()
