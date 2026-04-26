"""
Buyer recommendation engine for ProDiamond.
Attempts data-driven matching first; falls back to rule-based profiles.
"""
import pandas as pd

PURPOSES = ["Best Value", "Gift", "Investment", "Luxury"]

# Rule-based profiles for each (purpose, budget_tier) combination
# Format: cut, color, clarity, price_range_label, explanation
_RULES = {
    "Best Value": {
        "low":  ("Good",      "I", "SI1", "$800–$1,500",   "Maximum quality per dollar at this budget."),
        "mid":  ("Very Good", "H", "VS2", "$2,500–$5,000", "Best quality-to-price ratio in the mid range."),
        "high": ("Premium",   "G", "VS1", "$7,000–$15,000","Excellent value — near-premium specs at a fair price."),
    },
    "Gift": {
        "low":  ("Very Good", "H", "SI1", "$1,000–$1,800",  "Visually impressive — eye-clean at this budget."),
        "mid":  ("Premium",   "G", "VS1", "$3,000–$5,500",  "An elegant, memorable gift with great sparkle."),
        "high": ("Ideal",     "F", "VVS2","$8,000–$20,000", "Exceptional gift — a piece that will be treasured."),
    },
    "Investment": {
        "low":  ("Good",      "G", "VS2", "$1,200–$1,900",  "Clarity-first approach for stronger resale floor."),
        "mid":  ("Very Good", "F", "VVS2","$3,500–$5,800",  "Strong resale fundamentals — high clarity and color."),
        "high": ("Ideal",     "D", "IF",  "$15,000+",       "Investment-grade: maximum clarity and color grade."),
    },
    "Luxury": {
        "low":  ("Premium",   "F", "VS1", "$1,500–$2,000",  "Premium feel without the premium price tag."),
        "mid":  ("Ideal",     "E", "VVS2","$4,000–$6,000",  "Near-flawless luxury at a sensible price."),
        "high": ("Ideal",     "D", "IF",  "$20,000+",       "Uncompromising luxury — the finest available."),
    },
}

# How each purpose weights the four quality dimensions (must sum to 1.0)
_WEIGHTS = {
    "Investment": {"carat": 0.40, "clarity": 0.30, "color": 0.20, "cut": 0.10},
    "Gift":       {"cut":   0.40, "color":   0.30, "clarity": 0.20, "carat": 0.10},
    "Luxury":     {"clarity": 0.35, "color": 0.30, "cut": 0.25, "carat": 0.10},
    "Best Value": {"carat": 0.30, "cut": 0.25, "color": 0.25, "clarity": 0.20},
}

_CUT_RANK     = {"Fair": 1, "Good": 2, "Very Good": 3, "Premium": 4, "Ideal": 5}
_COLOR_RANK   = {"J": 1, "I": 2, "H": 3, "G": 4, "F": 5, "E": 6, "D": 7}
_CLARITY_RANK = {"I1": 1, "SI2": 2, "SI1": 3, "VS2": 4, "VS1": 5, "VVS2": 6, "VVS1": 7, "IF": 8}


def _tier(budget: float) -> str:
    if budget <= 2000:
        return "low"
    if budget <= 6000:
        return "mid"
    return "high"


def _rule_rec(budget: float, purpose: str) -> dict:
    profile = _RULES.get(purpose, _RULES["Best Value"]).get(_tier(budget))
    if not profile:
        return {}
    cut, color, clarity, price_range, note = profile
    return dict(cut=cut, color=color, clarity=clarity,
                price_range=price_range, note=note, source="rule-based")


def _data_rec(df: pd.DataFrame, budget: float, purpose: str) -> dict | None:
    lo, hi = budget * 0.5, budget * 1.3
    subset = df[(df["price"] >= lo) & (df["price"] <= hi)]
    if len(subset) < 10:
        subset = df[df["price"] <= hi]
    if subset.empty:
        return None

    w = _WEIGHTS.get(purpose, _WEIGHTS["Best Value"])
    s = subset.copy()
    s["_cut_r"]     = s["cut"].map(_CUT_RANK).fillna(3)     / 5
    s["_color_r"]   = s["color"].map(_COLOR_RANK).fillna(4) / 7
    s["_clarity_r"] = s["clarity"].map(_CLARITY_RANK).fillna(4) / 8
    s["_carat_r"]   = s["carat"] / df["carat"].max()
    s["_score"]     = (
        s["_carat_r"]   * w["carat"]
        + s["_cut_r"]   * w["cut"]
        + s["_color_r"] * w["color"]
        + s["_clarity_r"] * w["clarity"]
    )

    top = s.nlargest(20, "_score")
    cut     = top["cut"].mode()[0]
    color   = top["color"].mode()[0]
    clarity = top["clarity"].mode()[0]
    p_lo    = int(top["price"].quantile(0.25))
    p_hi    = int(top["price"].quantile(0.75))

    _notes = {
        "Investment": f"{cut} cut with {clarity} clarity — strong resale fundamentals found in the dataset.",
        "Gift":       f"{cut} cut and {color} color — visually striking for gifting, based on real market data.",
        "Luxury":     f"Premium {clarity} clarity and {color} color — top of the luxury spectrum at your budget.",
        "Best Value": f"{cut} cut with {clarity} clarity — best quality-to-price ratio from {len(top)} matching diamonds.",
    }
    return dict(cut=cut, color=color, clarity=clarity,
                price_range=f"${p_lo:,}–${p_hi:,}",
                note=_notes.get(purpose, "A well-matched diamond for your needs."),
                source="data-driven")


def get_buyer_recommendation(budget: float, purpose: str, df: pd.DataFrame | None = None) -> dict:
    """
    Returns recommendation dict with keys: cut, color, clarity, price_range, note, source.
    Tries data-driven matching first; falls back to rule-based profiles.
    """
    if df is not None:
        result = _data_rec(df, budget, purpose)
        if result:
            return result
    return _rule_rec(budget, purpose)
