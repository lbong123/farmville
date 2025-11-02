import random
from typing import List, Dict
from PIL import ImageFont

# =========================
# CONFIGURATION
# =========================

FONT_ONE = "Montserrat"
FONT_TWO = "Momo Trust Display"
FONT_PATHS = {
    FONT_ONE: "Montserrat-VariableFont_wght.ttf",
    FONT_TWO: "MomoTrustDisplay-Regular.ttf",
}

SCALE_MIN = 2.5
SCALE_MAX = 3.3
BASE_VERTICAL_STEP = 0.05

SCRIPT_FONT_PROB = 0.5
DOUBLE_WORD_LINE_BASE = 0.7

ANCHOR_CHOICES = ["left", "right"]  # center removed; we now only anchor left/right
FONT_WEIGHTS = [800, 900]

MARGIN_NORM = 0.05
MAX_WORDS = 12

# =========================
# RANDOM HELPERS
# =========================

def _rand_weight() -> int:
    return random.choice(FONT_WEIGHTS)


def _scale_from_ratio(r: float, n_words: int) -> float:
    r = max(0.0, min(1.0, r))
    base = SCALE_MIN + (SCALE_MAX - SCALE_MIN) * r
    adjust = 1.0 - (n_words / 24.0)
    return round(base * adjust, 2)


def _rand_scale(n_words: int) -> float:
    r = random.random()
    shape = 2.2
    if r < 0.5:
        r = (2 * r) ** shape / 2
    else:
        r = 1 - ((2 * (1 - r)) ** shape) / 2
    return _scale_from_ratio(r, n_words)


def _rand_font() -> str:
    return FONT_TWO if random.random() < SCRIPT_FONT_PROB else FONT_ONE


# =========================
# MAIN LAYOUT GENERATOR
# =========================

def generate_layout(words: List[str], play_res_x: int, play_res_y: int) -> List[Dict]:
    """
    Generate a layout for motivational text groups.

    Returns a list of dicts — one per *line* (pair or single word) — 
    with font, scale, weight, anchor side, and all words for that line.
    """

    words = [w.upper() for w in words]

    n_words = min(len(words), MAX_WORDS)
    if n_words == 0:
        return []

    anchor = random.choice(["left", "right"])
    pair_prob = min(DOUBLE_WORD_LINE_BASE + ((n_words - 6) / 20.0), 0.85)

    layout: List[Dict] = []
    i = 0
    while i < n_words:
        if i + 1 < n_words and random.random() < pair_prob:
            shared_scale = _rand_scale(n_words)
            shared_weight = _rand_weight()
            shared_font = _rand_font()
            layout.append({
                "texts": [words[i], words[i + 1]],
                "fonts": [shared_font, shared_font],
                "scale": shared_scale,
                "weight": shared_weight,
                "anchor": anchor,
            })
            i += 2
        else:
            layout.append({
                "texts": [words[i]],
                "fonts": [_rand_font()],
                "scale": _rand_scale(n_words),
                "weight": _rand_weight(),
                "anchor": anchor,
            })
            i += 1

    return layout
