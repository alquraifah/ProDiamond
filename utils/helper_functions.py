from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "model" / "diamond_model.pkl"
DATA_PATH = ROOT / "data" / "diamonds.csv"

NUMERIC_FEATURES = ["carat", "depth", "table", "x", "y", "z"]
CATEGORICAL_FEATURES = ["cut", "color", "clarity"]

CUT_ORDER = ["Fair", "Good", "Very Good", "Premium", "Ideal"]
COLOR_ORDER = ["J", "I", "H", "G", "F", "E", "D"]
CLARITY_ORDER = ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]

CATEGORY_COLORS = {
    "Cheap": "#FFD700",
    "Medium": "#4169E1",
    "Expensive": "#C9A84C",
}

# Representative price midpoints per category (derived from dataset statistics)
PRICE_MIDPOINTS = {"Cheap": 1200, "Medium": 3800, "Expensive": 15000}


def load_model():
    if not MODEL_PATH.exists():
        return None, (
            f"Model not found. Run `python train_model.py` first.\n"
            f"Expected: `{MODEL_PATH}`"
        )
    try:
        return joblib.load(MODEL_PATH), None
    except Exception as e:
        return None, f"Failed to load model: {e}"


def load_data():
    if not DATA_PATH.exists():
        return None, (
            f"Dataset not found. Place `diamonds.csv` in the `data/` folder.\n"
            f"Expected: `{DATA_PATH}`"
        )
    try:
        return pd.read_csv(DATA_PATH), None
    except Exception as e:
        return None, f"Failed to load dataset: {e}"


def build_input_df(carat, depth, table, x, y, z, cut, color, clarity):
    return pd.DataFrame(
        [[carat, depth, table, x, y, z, cut, color, clarity]],
        columns=NUMERIC_FEATURES + CATEGORICAL_FEATURES,
    )


def predict(model, input_df):
    prediction = model.predict(input_df)[0]
    probabilities = {}
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(input_df)[0]
        probabilities = dict(zip(model.classes_, proba))
    return prediction, probabilities


def get_price_estimate(probabilities):
    """Probability-weighted average of category price midpoints."""
    return int(sum(PRICE_MIDPOINTS.get(c, 0) * p for c, p in probabilities.items()))


def get_feature_importances(model):
    """
    Extract and aggregate feature importances from the sklearn Pipeline.
    OneHot-expanded columns are summed back to their original feature name.
    Returns a dict {feature: importance} sorted descending.
    """
    try:
        preprocessor = model.named_steps["preprocess"]
        ohe = preprocessor.named_transformers_["cat"]
        ohe_names = list(ohe.get_feature_names_out(CATEGORICAL_FEATURES))
        all_names = NUMERIC_FEATURES + ohe_names

        importances = model.named_steps["model"].feature_importances_

        agg: dict = {}
        for fname, imp in zip(all_names, importances):
            matched = False
            for orig in CATEGORICAL_FEATURES:
                if fname.startswith(orig + "_"):
                    agg[orig] = agg.get(orig, 0.0) + imp
                    matched = True
                    break
            if not matched:
                agg[fname] = imp

        return dict(sorted(agg.items(), key=lambda kv: -kv[1]))
    except Exception:
        return {}


def build_explanation(input_df, importances, df_stats):
    """
    Generate beginner-friendly natural language bullets explaining
    which features drove the prediction and why.
    """
    lines = []
    if not importances or df_stats is None:
        return lines

    top3 = list(importances.items())[:3]
    for feat, imp in top3:
        if feat in NUMERIC_FEATURES and feat in df_stats.columns:
            val = input_df[feat].iloc[0]
            mean = df_stats[feat]["mean"]
            pct = round(imp * 100, 1)
            direction = "above" if val > mean else "below"
            lines.append(
                f"**{feat.capitalize()}** is your {ordinal(top3.index((feat, imp)) + 1)} "
                f"most important factor ({pct}% influence). "
                f"Your value ({val}) is {direction} the dataset average ({mean:.2f})."
            )
        elif feat in CATEGORICAL_FEATURES:
            val = input_df[feat].iloc[0]
            pct = round(imp * 100, 1)
            lines.append(
                f"**{feat.capitalize()}** contributes {pct}% to the prediction. "
                f"Your selection: **{val}**."
            )
    return lines


def ordinal(n):
    return {1: "1st", 2: "2nd", 3: "3rd"}.get(n, f"{n}th")
