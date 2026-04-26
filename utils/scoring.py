"""
Investment scoring for ProDiamond.
All component weights are commented so the formula is fully transparent.
"""

# Ordinal quality mappings
_CUT_SCORE    = {"Fair": 2, "Good": 4, "Very Good": 6, "Premium": 8, "Ideal": 10}
_COLOR_SCORE  = {"J": 1, "I": 2, "H": 4, "G": 6, "F": 7, "E": 9, "D": 10}
_CLARITY_SCORE = {
    "I1": 1, "SI2": 3, "SI1": 5, "VS2": 7,
    "VS1": 9, "VVS2": 11, "VVS1": 13, "IF": 15,
}


def calculate_investment_score(carat, cut, color, clarity, probabilities):
    """
    Returns (total_score: int, breakdown: dict).

    Score components — max total = 100:
      Price tier confidence : 0–50  (P(Expensive)×50 + P(Medium)×25 + P(Cheap)×5)
      Carat weight          : 0–15  (normalised over 0.2–5.0 kg range)
      Cut quality           : 0–10  (Fair=2 … Ideal=10)
      Color grade           : 0–10  (J=1 … D=10)
      Clarity grade         : 0–15  (I1=1 … IF=15)
    """
    # 1. Confidence in a high price tier drives the base score
    tier_score = (
        probabilities.get("Expensive", 0) * 50
        + probabilities.get("Medium",   0) * 25
        + probabilities.get("Cheap",    0) * 5
    )

    # 2. Heavier diamonds have a higher resale floor
    carat_score = min((carat - 0.2) / 4.8, 1.0) * 15

    # 3–5. Graded quality attributes
    cut_score     = _CUT_SCORE.get(cut, 5)
    color_score   = _COLOR_SCORE.get(color, 5)
    clarity_score = _CLARITY_SCORE.get(clarity, 7)

    total = tier_score + carat_score + cut_score + color_score + clarity_score

    breakdown = {
        "Price Tier Confidence": round(tier_score, 1),
        "Carat Weight":          round(carat_score, 1),
        "Cut Quality":           round(cut_score, 1),
        "Color Grade":           round(color_score, 1),
        "Clarity Grade":         round(clarity_score, 1),
    }
    return round(min(total, 100)), breakdown


def get_risk_level(score: int):
    """Returns (label, hex_color, icon)."""
    if score >= 65:
        return "Low Risk",    "#00b894", "✅"
    if score >= 40:
        return "Medium Risk", "#fdcb6e", "⚠️"
    return "High Risk",       "#d63031", "🔴"


def get_recommendation(score: int):
    """Returns (label, hex_color, explanation)."""
    if score >= 75:
        return "Strong Buy",  "#C9A84C", "This diamond shows excellent investment potential with strong fundamentals across all graded dimensions."
    if score >= 60:
        return "Good Option", "#00b894", "A solid choice with good return prospects. Minor improvements in clarity or color could lift the score further."
    if score >= 40:
        return "Fair",        "#fdcb6e", "Reasonable quality with a moderate investment outlook. Consider whether the price reflects the grade combination."
    return "Risky",           "#d63031", "High-risk profile. Low scores across multiple dimensions suggest limited resale potential."
