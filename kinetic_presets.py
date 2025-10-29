# kinetic_presets_v10.py
# Center-based horizontal spacing for paired words (fixes overlap in ASS center anchoring)

import random
import math
from typing import List, Dict
from PIL import ImageFont

# === CONFIGURATION ===

FONT_PATHS = {
    "Montserrat": "Montserrat-VariableFont_wght.ttf",
    "Petit Formal Script": "PetitFormalScript-Regular.ttf",
}

CANVAS_W = 1080
CANVAS_H = 1920

SCALE_MIN = 1.8
SCALE_MAX = 3.6
BASE_VERTICAL_STEP = 0.05

SCRIPT_FONT_PROB = 0.4
SPLIT_MODE_PROB = 0.5
MULTI_COLUMN_PROB = 0.6
DOUBLE_WORD_LINE_BASE = 0.7

WIDTH_PADDING_PX = 25   # base padding between words
WIDTH_MULTIPLIER = 1.1  # slight safety multiplier
ANCHOR_CHOICES = ["left", "center", "right"]

FONT_WEIGHTS = [400, 500, 600, 700, 800, 900]
TAIL_LETTERS = set("fgjkpqy")  # letters that often hang past the bbox


# === FONT HELPERS ===

def _load_font(font_name: str, size: float) -> ImageFont.FreeTypeFont:
    path = FONT_PATHS.get(font_name, FONT_PATHS["Montserrat"])
    try:
        return ImageFont.truetype(path, int(size))
    except Exception:
        return ImageFont.load_default()


def _measure_word_width(word: str, font_name: str, scale: float) -> float:
    """Return accurate text width in pixels with safety padding."""
    font_size = 30 * scale
    font = _load_font(font_name, font_size)

    try:
        width = font.getlength(word)
    except Exception:
        bbox = font.getbbox(word)
        width = bbox[2] - bbox[0]

    # Apply safe margins
    font_pad_factor = 0.08 if "Montserrat" in font_name else 0.15
    tail_pad = 20 if word and word[-1].lower() in TAIL_LETTERS else 0

    width_corrected = (width * (1 + font_pad_factor) + WIDTH_PADDING_PX + tail_pad) * 1.25
    return width_corrected

# === RANDOM HELPERS ===

def _rand_weight():
    return random.choice(FONT_WEIGHTS)

def _rand_scale(n_words: int) -> float:
    base = random.uniform(SCALE_MIN, SCALE_MAX)
    adjust = 1.0 - (n_words / 24.0)
    return round(base * adjust, 2)

def _rand_font():
    return "Petit Formal Script" if random.random() < SCRIPT_FONT_PROB else "Montserrat"


# === MAIN LAYOUT GENERATOR ===

def generate_layout(words: List[str], play_res_x: int, play_res_y: int) -> List[Dict]:
    """
    Generate kinetic typography layout for a list of words.
    Spacing is now resolution-aware and overlap-safe.
    """
    n_words = len(words)
    if n_words < 1:
        return []

    n_words = min(n_words, 12)
    anchor = random.choice(ANCHOR_CHOICES)
    anchor_shift = {"left": -0.25, "center": 0.0, "right": 0.25}[anchor]
    layout = []

    y_cursor = -(n_words - 1) * (BASE_VERTICAL_STEP / 2)
    pair_prob = min(DOUBLE_WORD_LINE_BASE + ((n_words - 6) / 20.0), 0.85)

    # --- NEW: accumulate horizontal offset to avoid overlap ---
    x_offset_accum = 0.0

    i = 0
    while i < n_words:
        avg_sep = BASE_VERTICAL_STEP * 1.4

        if i + 1 < n_words and random.random() < pair_prob:
            shared_scale = _rand_scale(n_words)
            left_text, right_text = words[i], words[i + 1]
            left_font, right_font = _rand_font(), _rand_font()

            left_width_px = _measure_word_width(left_text, left_font, shared_scale)
            right_width_px = _measure_word_width(right_text, right_font, shared_scale)
            inter_padding_px = 40 if "Petit" in right_font else 25

            total_span_px = left_width_px + inter_padding_px + right_width_px
            offset_norm = total_span_px / play_res_x

            # center-based placement relative to accumulated offset
            x_left_center = anchor_shift + x_offset_accum - (offset_norm / 2.0) + (left_width_px / (2 * play_res_x))
            x_right_center = anchor_shift + x_offset_accum + (offset_norm / 2.0) - (right_width_px / (2 * play_res_x))

            layout.append({
                "text": left_text,
                "x": round(x_left_center, 3),
                "y": round(y_cursor, 3),
                "font": left_font,
                "scale": shared_scale,
                "weight": _rand_weight(),
                "split_mode": None,
            })
            layout.append({
                "text": right_text,
                "x": round(x_right_center, 3),
                "y": round(y_cursor, 3),
                "font": right_font,
                "scale": shared_scale,
                "weight": _rand_weight(),
                "split_mode": None,
            })

            # advance accumulated offset (safe spacing)
            x_offset_accum += offset_norm + 0.05
            i += 2
        else:
            single_scale = _rand_scale(n_words)
            layout.append({
                "text": words[i],
                "x": round(anchor_shift + x_offset_accum + random.uniform(-0.03, 0.03), 3),
                "y": round(y_cursor, 3),
                "font": _rand_font(),
                "scale": single_scale,
                "weight": _rand_weight(),
                "split_mode": None,
            })
            x_offset_accum += 0.1  # small nudge between single words
            i += 1

        y_cursor += avg_sep

    return layout