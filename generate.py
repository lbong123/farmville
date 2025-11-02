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
import re
import shlex
import subprocess
from typing import Tuple, List, Optional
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
INPUT_MP4              = "You_re going to go through this pain.mp4"
OUTRO_MP4              = "outro.mp4"
BACKGROUND_AUDIO       = "jhené aiko - stay ready (instrumental).mp3"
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

# --- Caption styling (ASS) ---
# Base font size for standard captions (non-motivational)
CAPTION_FONT_SIZE      = 50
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
BACKGROUND_VOLUME      = 0.70
FADE_OUT_DURATION      = 1.0
LOOP_BACKGROUND        = True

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
VIDEO_DARKEN_0_100     = 50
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

def _join_tokens_natural(tokens: List[str]) -> str:
    raw = " ".join(t.strip() for t in tokens if t and t.strip())
    # Remove a single space before common punctuation
    raw = re.sub(r"\s+([\.,!?;:\)\]\}\"])", r"\1", raw)
    return raw.strip()

def _fallback_chunk_indices(n: int, max_chunk: int = 10) -> List[Tuple[int, int]]:
    """Split n items into contiguous chunks where each chunk has size <= max_chunk."""
    idxs: List[Tuple[int, int]] = []
    start = 0
    while start < n:
        end = min(n, start + max_chunk)
        idxs.append((start, end - 1))
        start = end
    return idxs

def split_long_groups_via_ai(groups: List[List[Tuple[float, float, str]]], group_strings: List[str]) -> Tuple[List[List[Tuple[float, float, str]]], List[str]]:
    """Split any group with more than 10 words into subgroups via OpenAI, with a safe fallback.

    Returns updated (groups, group_strings) with long groups replaced by their subgroups.
    """
    # Build payload for groups needing split
    tasks = []
    for idx, grp in enumerate(groups):
        if len(grp) > 10:
            tokens = [t for (_s, _e, t) in grp]
            tasks.append({"index": idx, "tokens": tokens})

    if not tasks:
        return groups, group_strings

    # Attempt OpenAI-assisted segmentation, else fallback to deterministic chunks
    ai_results: dict[int, List[Tuple[int, int]]] = {}
    try:
        if load_dotenv is not None:
            load_dotenv()
        client = OpenAI()
        prompt = (
            "You will receive a JSON array named tasks. Each task has: index, tokens.\n"
            "For each task, split the tokens into ordered, contiguous subgroups.\n"
            "Rules: subgroups must cover all tokens in order, no overlaps, no omissions;\n"
            "prefer natural phrase boundaries; each subgroup should be 6-10 tokens if possible,\n"
            "and must be at most 10 tokens.\n"
            "Return ONLY valid JSON of the form {\"results\":[{\"index\":int,\"ranges\":[[start,end],...]}...]},\n"
            "using 0-based inclusive indices. No extra commentary.\n\n"
            f"tasks = {json.dumps(tasks, ensure_ascii=False)}"
        )
        resp = client.responses.create(model="gpt-5", input=prompt)
        data = json.loads(resp.output_text)
        for item in data.get("results", []):
            gi = int(item.get("index"))
            ranges = []
            for pair in (item.get("ranges") or []):
                if isinstance(pair, list) and len(pair) == 2:
                    a, b = int(pair[0]), int(pair[1])
                    if a <= b:
                        ranges.append((a, b))
            if ranges:
                ai_results[gi] = ranges
    except Exception:
        ai_results = {}

    # Rebuild groups with replacements
    new_groups: List[List[Tuple[float, float, str]]] = []
    new_group_strings: List[str] = []
    for idx, grp in enumerate(groups):
        if len(grp) <= 10:
            new_groups.append(grp)
            # keep original string if available, else rejoin
            if idx < len(group_strings):
                new_group_strings.append(group_strings[idx])
            else:
                new_group_strings.append(_join_tokens_natural([t for (_s, _e, t) in grp]))
            continue

        # Long group: use AI ranges or fallback
        tokens = [t for (_s, _e, t) in grp]
        ranges = ai_results.get(idx) or _fallback_chunk_indices(len(tokens), max_chunk=10)

        # Validate ranges cover all tokens contiguously and in order; else fallback
        ok = True
        covered = []
        last = -1
        for a, b in ranges:
            if a != last + 1 or b < a or b >= len(tokens):
                ok = False
                break
            covered.extend(range(a, b + 1))
            last = b
        if not ok or len(covered) != len(tokens):
            ranges = _fallback_chunk_indices(len(tokens), max_chunk=10)

        # Slice and append subgroups
        for a, b in ranges:
            sub = grp[a:b+1]
            new_groups.append(sub)
            new_group_strings.append(_join_tokens_natural([t for (_s, _e, t) in sub]))

    return new_groups, new_group_strings

# -----------------------------
# ====== ASS GENERATION =======
# -----------------------------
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

    def is_punct_token(tok: str) -> bool:
        return re.match(r'^[\.,!?;:]+[\"\')\]”’]*$', tok or '') is not None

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

        from kinetic_presets import generate_layout, _measure_word_width

        for idx, grp in enumerate(groups):
            if not grp:
                continue

            is_motiv = (idx < len(motivational) and motivational[idx])

            # Determine the next group's earliest start to prevent overlap
            next_start: Optional[float] = None
            if idx + 1 < len(groups) and groups[idx + 1]:
                try:
                    next_start = float(groups[idx + 1][0][0])
                except Exception:
                    next_start = None

            if is_motiv:
                # Merge punctuation tokens into previous word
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
                # Cap end so it doesn't overlap the next group
                if next_start is not None:
                    g_end = min(g_end, max(g_start, next_start - 0.001))
                if g_end <= g_start:
                    g_end = g_start + 0.01

                layout_list = generate_layout([tok for (_s, _e, tok) in merged], play_res_x, play_res_y)
                group_scale = 1.25

                for wi, (s, _e, tok) in enumerate(merged):
                    layout = layout_list[min(wi, len(layout_list)-1)]
                    rel_x = float(layout.get("x", 0.0))
                    rel_y = float(layout.get("y", 0.0))
                    font  = str(layout.get("font", CAPTION_FONT_NAME))
                    weight = int(layout.get("weight", MONTSERRAT_WEIGHT))
                    split_mode = str(layout.get("split_mode", "")).lower()
                    scale = float(layout.get("scale", 1.0)) * group_scale

                    cx = play_res_x / 2.0 + rel_x * (play_res_x / 2.0)
                    cy = play_res_y / 2.0 + rel_y * (play_res_y / 2.0)
                    # Motivational text uses its own base size
                    fs = max(6, int(round(MOTIVATION_FONT_SIZE * scale)))
                    bflag = 1 if weight >= 600 else 0
                    bord = outline_width * (0.5 if split_mode == "half_outline" else 1.0)
                    shad = shadow_depth

                    start = srt_time_from_seconds(s)
                    end   = srt_time_from_seconds(g_end)
                    text = (
                        f"{{\\an5\\pos({cx:.1f},{cy:.1f})\\fn{ass_escape(font)}\\fs{fs}\\b{bflag}\\bord{bord:.2f}\\shad{shad:.2f}}}"
                        f"{ass_escape(tok)}"
                    )
                    f.write(f"Dialogue: 0,{start},{end},Sub,,0000,0000,0000,,{text}\n")

            else:
                # Centered karaoke-style
                g_start = grp[0][0]
                g_end   = grp[-1][1] + GROUP_HOLD_EXTRA
                # Cap end so it doesn't overlap the next group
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

        # Footer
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
    gray_pct = random.uniform(60.0, 80.0)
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

    loop_flag = "-stream_loop -1" if LOOP_BACKGROUND else ""
    filter_complex = (
        "[0:v]setsar=1:1,setdar=9/16,format=yuv420p[v0];"
        "[1:v]scale=1080:1920:force_original_aspect_ratio=decrease,setsar=1:1,setdar=9/16,format=yuv420p[v1];"
        "[v0][0:a][v1][1:a]concat=n=2:v=1:a=1[vcat][acat];"
        f"[2:a]volume={BACKGROUND_VOLUME},asetpts=PTS-STARTPTS,atrim=0:{total_duration:.3f},"
        f"afade=t=out:st={max(0.0, total_duration - FADE_OUT_DURATION):.3f}:d={FADE_OUT_DURATION:.3f}[bg];"
        "[acat][bg]amix=inputs=2:duration=first:dropout_transition=0,aresample=async=1[aout]"
    )

    cmd = (
        f'ffmpeg -y -i "{main_render_mp4}" -i "{outro_mp4}" {loop_flag} -i "{bg_audio}" '
        f'-filter_complex "{filter_complex}" '
        f'-map "[vcat]" -map "[aout]" '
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
