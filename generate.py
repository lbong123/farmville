#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Pipeline v3.1:
1) Extract audio from main MP4 -> WAV
2) Transcribe with stable_whisper -> TSV
3) Build word-by-word ASS (Montserrat, \an5 center) with:
   - per-font normalized stroke/shadow controls (0–100 -> ~0–4)
   - adjustable font weight (100–900)
   - trailing punctuation cleanup for captions
4) Render MAIN to 1080x1920 with:
   - scaled & centered video,
   - burned ASS,
   - footer (Raleway) with adjustable weight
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
from typing import Tuple, List

# -----------------------------
# ====== GLOBAL CONSTANTS =====
# -----------------------------

# --- Paths (stubs; all relative to project root) ---
INPUT_MP4              = "Commit, put your heart into it.mp4"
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
FOOTER_FONT_TTF        = "Raleway-VariableFont_wght.ttf"

# --- Canvas (vertical) ---
CANVAS_W               = 1080
CANVAS_H               = 1920

# --- Transcription ---
STABLE_WHISPER_MODEL   = "base"

# --- Caption styling (ASS) ---
CAPTION_FONT_SIZE      = 56
CAPTION_PRIMARY_COLOR  = "&H00FFFFFF"
CAPTION_SECONDARY_COLOR= "&H00000000"
CAPTION_OUTLINE_COLOR  = "&H00000000"
CAPTION_BACK_COLOR     = "&H00000000"
MARGIN_L               = 40
MARGIN_R               = 40
MARGIN_V_FALLBACK      = 80

# --- Footer text ---
FOOTER_TEXT            = "MINDSET MOTIVATIONS OFF @ 2025"
FOOTER_FONT_SIZE       = 30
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
RALEWAY_SHADOW         = 5
RALEWAY_STROKE         = 5

MONTSERRAT_MAX_SHADOW  = 4.0
MONTSERRAT_MAX_STROKE  = 4.0
RALEWAY_MAX_SHADOW     = 4.0
RALEWAY_MAX_STROKE     = 4.0

# --- Font thickness (weight: 100–900) ---
MONTSERRAT_WEIGHT      = 800   # Medium
RALEWAY_WEIGHT         = 800   # Medium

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
    w, h = proc.stdout.strip().split("x")
    return int(w), int(h)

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

def clean_trailing_punct(word: str) -> str:
    return re.sub(r'[\u002C\uFF0C\u002E\uFF0E\u0021\uFF01]+$', '', word or '')

def read_tsv(tsv_path: str) -> List[Tuple[float, float, str]]:
    with open(tsv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        out = []
        for row in reader:
            try:
                start = float(row.get("start") or row.get("from") or 0)
                end   = float(row.get("end") or row.get("to") or start)
                text  = (row.get("word") or row.get("token") or row.get("text") or "").strip()
            except Exception:
                continue
            if not text:
                continue
            out.append((start, end, text))
        return out

# -----------------------------
# === TIMING ADJUSTMENTS ======
# -----------------------------

def extend_sentence_ends(words: List[Tuple[float, float, str]], extra: float = 0.300) -> List[Tuple[float, float, str]]:
    """
    Extend end times for words that appear to end a sentence by up to `extra` seconds,
    without overlapping the start of the next word.

    A word is considered a sentence end if its raw token ends with typical
    sentence-terminating punctuation (., !, ?, …), optionally followed by quotes.
    """
    if not words:
        return words

    out: List[Tuple[float, float, str]] = []
    n = len(words)
    for i, (s, e, t) in enumerate(words):
        new_e = e
        tok = (t or "").strip()
        # Detect sentence-ending punctuation, allow trailing quotes
        if re.search(r"[\.!?…,]+[\"'”’)]*$", tok):
            if i + 1 < n:
                next_start = words[i + 1][0]
                # Do not overlap next word; leave tiny safety margin
                cap = max(s, next_start - 0.001)
                if cap > e:
                    new_e = min(e + extra, cap)
            else:
                new_e = e + extra

        # Ensure non-zero positive duration when possible
        if new_e <= s:
            new_e = s + 0.01

        out.append((s, new_e, t))
    return out
# -----------------------------
# ====== ASS GENERATION =======
# -----------------------------

def write_ass_word_by_word(words: List[Tuple[float, float, str]], ass_path: str, play_res_x: int, play_res_y: int) -> None:
    outline_width = normalize_0_100(MONTSERRAT_STROKE, MONTSERRAT_MAX_STROKE)
    shadow_depth  = normalize_0_100(MONTSERRAT_SHADOW, MONTSERRAT_MAX_SHADOW)
    bold_flag = -1 if MONTSERRAT_WEIGHT >= 600 else 0

    style_hdr = (
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
        "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding"
    )
    style_vals = (
        f"Style: Sub,{CAPTION_FONT_NAME},{CAPTION_FONT_SIZE},{CAPTION_PRIMARY_COLOR},"
        f"{CAPTION_SECONDARY_COLOR},{CAPTION_OUTLINE_COLOR},{CAPTION_BACK_COLOR},"
        f"{bold_flag},0,0,0,100,100,0,0,1,{outline_width:.2f},{shadow_depth:.2f},"
        f"5,{MARGIN_L},{MARGIN_R},{MARGIN_V_FALLBACK},0"
    )

    with open(ass_path, "w", encoding="utf-8") as f:
        f.write("[Script Info]\n")
        f.write("ScriptType: v4.00+\n")
        f.write(f"PlayResX: {play_res_x}\n")
        f.write(f"PlayResY: {play_res_y}\n")
        f.write("ScaledBorderAndShadow: yes\n\n")
        f.write("[V4+ Styles]\n")
        f.write(style_hdr + "\n")
        f.write(style_vals + "\n\n")
        f.write("[Events]\n")
        f.write("Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n")

        for s, e, raw in words:
            if e <= s:
                e = s + 0.01
            txt = clean_trailing_punct(raw).strip()
            if not txt:
                continue
            start = srt_time_from_seconds(s)
            end   = srt_time_from_seconds(e)
            f.write(f"Dialogue: 0,{start},{end},Sub,,0000,0000,0000,,{{\\an5}}{ass_escape(txt)}\n")

# -----------------------------
# ====== MAIN RENDER BUILD ====
# -----------------------------

def build_main_with_subs_footer_reveal(input_mp4: str, ass_path: str, output_mp4: str,
                                       scaled_w: int, scaled_h: int, pad_x: int, pad_y: int) -> None:
    """
    Build the main render with subs + footer text.
    Uses font weight fallback (variable fontweight if supported, otherwise bold TTF switch).
    """
    visible_bottom_y = pad_y + scaled_h
    footer_borderw = normalize_0_100(RALEWAY_STROKE, RALEWAY_MAX_STROKE)
    footer_shadow  = normalize_0_100(RALEWAY_SHADOW, RALEWAY_MAX_SHADOW)

    # --- Determine font path and weight behavior ---
    # Windows builds don't support :fontweight= in drawtext.
    # We simulate by switching to a bold TTF if available.
    footer_font = FOOTER_FONT_TTF
    footer_weight = RALEWAY_WEIGHT

    # Try to use bold font if weight >= 600 and alternate file exists
    bold_variant = "Raleway-Bold.ttf"
    if footer_weight >= 600 and os.path.exists(bold_variant):
        footer_font = bold_variant

    # Build drawtext filter (no fontweight=, so it’s portable)
    drawtext = (
        f"drawtext=fontfile='{footer_font}':"
        f"text='{FOOTER_TEXT}':"
        f"x=(w-text_w)/2:"
        f"y={visible_bottom_y - FOOTER_PADDING_ABOVE_VISIBLE_BOTTOM}-text_h-{max(footer_borderw, footer_shadow):.2f}:"
        f"fontsize={FOOTER_FONT_SIZE}:fontcolor=white:"
        f"bordercolor=black:borderw={footer_borderw:.2f}:"
        f"shadowcolor=black:shadowx={footer_shadow:.2f}:shadowy={footer_shadow:.2f}"
    )

    # Bars for top/bottom reveal
    bars_dur = max(0.1, REVEAL_START + REVEAL_DURATION + 0.25)
    top_bar  = f"color=s={CANVAS_W}x{CANVAS_H//2}:c=black@1:d={bars_dur}[top]"
    bot_bar  = f"color=s={CANVAS_W}x{CANVAS_H//2}:c=black@1:d={bars_dur}[bot]"

    # Pre-process INPUT_MP4 only (grayscale/darken) using eq filter
    gray_amt = max(0.0, min(1.0, 1.0 - (float(VIDEO_GRAY_0_100) / 100.0)))  # saturation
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
        f"subtitles='{ass_path}':fontsdir='.',"
        f"{drawtext}[base]"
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

    words = read_tsv(TSV_PATH)
    # Extend sentence-ending words slightly to bridge small inter-sentence gaps
    words = extend_sentence_ends(words, 0.600)
    if not words:
        raise RuntimeError("No words found in TSV.")
    write_ass_word_by_word(words, ASS_PATH, CANVAS_W, CANVAS_H)

    build_main_with_subs_footer_reveal(INPUT_MP4, ASS_PATH, MAIN_RENDER_MP4, sw, sh, pad_x, pad_y)

    dur_main  = ffprobe_duration(INPUT_MP4)
    dur_outro = ffprobe_duration(OUTRO_MP4)
    total_dur = dur_main + dur_outro
    print(f"Durations — main: {dur_main:.3f}s, outro: {dur_outro:.3f}s, total: {total_dur:.3f}s")

    concat_and_mix_bgm(MAIN_RENDER_MP4, OUTRO_MP4, BACKGROUND_AUDIO, FINAL_OUTPUT_MP4, total_dur)


main()
