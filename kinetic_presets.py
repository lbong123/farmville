import random
from typing import List, Dict
from PIL import ImageFont

# === CONFIGURATION ===
FONT_PATHS = {
    "Montserrat": "Montserrat-VariableFont_wght.ttf",
    "Petit Formal Script": "Lobster-Regular.ttf",
}

SCALE_MIN = 1.8
SCALE_MAX = 3.3
BASE_VERTICAL_STEP = 0.05

SCRIPT_FONT_PROB = 0.4
SPLIT_MODE_PROB = 0.5
MULTI_COLUMN_PROB = 0.6
DOUBLE_WORD_LINE_BASE = 0.7

WIDTH_PADDING_PX = 11
WIDTH_MULTIPLIER = 2.15
ANCHOR_CHOICES = ["left", "center", "right"]

FONT_WEIGHTS = [800, 900]
TAIL_LETTERS = set("fgjkpqy")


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

    font_pad_factor = 0.08 if "Montserrat" in font_name else 0.15
    tail_pad = 20 if word and word[-1].lower() in TAIL_LETTERS else 0
    width_corrected = (width * (1 + font_pad_factor) + WIDTH_PADDING_PX + tail_pad) * WIDTH_MULTIPLIER
    return width_corrected


# === RANDOM HELPERS ===

def _rand_weight():
    return random.choice(FONT_WEIGHTS)

def _scale_from_ratio(r: float, n_words: int) -> float:
    """Deterministically map a 0–1 ratio to a scale within [SCALE_MIN, SCALE_MAX].

    Applies the same global reduction factor used elsewhere so clusters and
    singles remain visually consistent across long groups.
    """
    r = max(0.0, min(1.0, r))
    base = SCALE_MIN + (SCALE_MAX - SCALE_MIN) * r
    adjust = 1.0 - (n_words / 24.0)
    return round(base * adjust, 2)

def _rand_scale(n_words: int) -> float:
    """Return a random scale, biased toward the extremes (for singles)."""
    r = random.random()
    shape = 2.2  # >1 => bias toward edges
    if r < 0.5:
        r = (2 * r) ** shape / 2
    else:
        r = 1 - ((2 * (1 - r)) ** shape) / 2
    return _scale_from_ratio(r, n_words)

def _rand_font():
    return "Petit Formal Script" if random.random() < SCRIPT_FONT_PROB else "Montserrat"


# === MAIN LAYOUT GENERATOR ===
def generate_layout(words: List[str], play_res_x: int, play_res_y: int) -> List[Dict]:
    """
    Generate kinetic typography layout for a list of words.
    Resolution-aware, overlap-safe, and horizontally spread out.
    """
    n_words = len(words)
    if n_words < 1:
        return []

    n_words = min(n_words, 12)

    # Slightly favor left/right anchors (less center bias)
    anchor = random.choices(ANCHOR_CHOICES, weights=[0.4, 0.2, 0.4])[0]
    base_anchor_shift = {"left": -0.25, "center": 0.0, "right": 0.25}[anchor]

    # Push clusters farther out
    CLUSTER_PUSH_FACTOR = 0.8
    anchor_shift = base_anchor_shift * (1.0 + CLUSTER_PUSH_FACTOR)

    layout = []
    y_cursor = -(n_words - 1) * (BASE_VERTICAL_STEP / 2)
    pair_prob = min(DOUBLE_WORD_LINE_BASE + ((n_words - 6) / 20.0), 0.85)

    x_offset_accum = 0.0
    i = 0

    while i < n_words:
        avg_sep = BASE_VERTICAL_STEP * 1.4

        if i + 1 < n_words and random.random() < pair_prob:
            # Enforce a strict ~60-30 big-to-small ratio within each cluster.
            # One word is "big" (~0.60 of scale range), the other "small" (~0.30).
            big_ratio = 0.60
            small_ratio = 0.30
            big_first = random.choice([True, False])

            left_scale = _scale_from_ratio(big_ratio if big_first else small_ratio, n_words)
            right_scale = _scale_from_ratio(small_ratio if big_first else big_ratio, n_words)
            left_text, right_text = words[i], words[i + 1]
            left_font, right_font = _rand_font(), _rand_font()

            left_width_px = _measure_word_width(left_text, left_font, left_scale)
            right_width_px = _measure_word_width(right_text, right_font, right_scale)
            inter_padding_px = 30

            # Total span and half-span in normalized coordinates
            total_span_px = left_width_px + inter_padding_px + right_width_px
            half_span_norm = (total_span_px / play_res_x) / 2.0

            # Spread cluster out horizontally (anchor already pushed)
            x_left_center  = anchor_shift - half_span_norm + (left_width_px / (2 * play_res_x))
            x_right_center = anchor_shift + half_span_norm - (right_width_px / (2 * play_res_x))

            # Add slight jitter (subtle organic feel)
            if random.random() < 0.4:
                jitter = random.uniform(-0.02, 0.02)
                x_left_center += jitter
                x_right_center += jitter

            # Clamp as a pair — move both together if out of bounds
            margin_norm = 0.05
            min_x = -1.0 + margin_norm
            max_x = 1.0 - margin_norm

            # Compute extreme edges (approx, since x is center)
            left_edge  = x_left_center  - (left_width_px  / (2 * play_res_x))
            right_edge = x_right_center + (right_width_px / (2 * play_res_x))

            # If out of bounds, shift the entire pair inward equally
            if left_edge < min_x:
                shift = min_x - left_edge
                x_left_center  += shift
                x_right_center += shift
            elif right_edge > max_x:
                shift = max_x - right_edge
                x_left_center  += shift
                x_right_center += shift

            layout.append({
                "text": left_text,
                "x": round(x_left_center, 3),
                "y": round(y_cursor, 3),
                "font": left_font,
                "scale": left_scale,
                "weight": _rand_weight(),
                "split_mode": None,
            })
            layout.append({
                "text": right_text,
                "x": round(x_right_center, 3),
                "y": round(y_cursor, 3),
                "font": right_font,
                "scale": right_scale,
                "weight": _rand_weight(),
                "split_mode": None,
            })

            i += 2

        else:
            # Single word line
            single_scale = _rand_scale(n_words)
            rel_x = anchor_shift + x_offset_accum + random.uniform(-0.05, 0.05)

            # Clamp single-word position
            margin_norm = 0.05
            rel_x = max(-1.0 + margin_norm, min(1.0 - margin_norm, rel_x))

            layout.append({
                "text": words[i],
                "x": round(rel_x, 3),
                "y": round(y_cursor, 3),
                "font": _rand_font(),
                "scale": single_scale,
                "weight": _rand_weight(),
                "split_mode": None,
            })

            x_offset_accum += 0.1
            i += 1

        y_cursor += avg_sep

    VERTICAL_PUSH_BASE = 0.10
    VERTICAL_PUSH_MAX  = 0.15
    vertical_push = VERTICAL_PUSH_BASE + (VERTICAL_PUSH_MAX - VERTICAL_PUSH_BASE) * (n_words / 12.0)

    for item in layout:
        item["y"] = round(item["y"] - vertical_push, 3)

    return layout
