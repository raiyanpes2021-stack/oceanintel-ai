from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.inspection import permutation_importance


FEATURES = ["temperature", "salinity", "dissolved_oxygen", "ph", "chlorophyll", "depth", "latitude", "longitude", "month"]


def _training_frame(data: pd.DataFrame) -> pd.DataFrame:
    frame = data.copy()
    frame["month"] = pd.to_datetime(frame["date"]).dt.month
    for feature in FEATURES:
        frame[feature] = pd.to_numeric(frame[feature], errors="coerce").fillna(frame[feature].median())
    frame["fish_abundance"] = pd.to_numeric(frame["fish_abundance"], errors="coerce").fillna(0)
    return frame


def predict_abundance(data: pd.DataFrame, inputs: dict) -> dict:
    frame = _training_frame(data)
    model = RandomForestRegressor(n_estimators=120, random_state=42, min_samples_leaf=1)
    model.fit(frame[FEATURES], frame["fish_abundance"])
    values = {feature: float(inputs.get(feature, frame[feature].median())) for feature in FEATURES if feature != "month"}
    values["month"] = int(inputs.get("month", 6))
    row = pd.DataFrame([values], columns=FEATURES)
    prediction = max(0, float(model.predict(row)[0]))
    importances = permutation_importance(model, frame[FEATURES], frame["fish_abundance"], n_repeats=5, random_state=42)
    factors = sorted(zip(FEATURES, importances.importances_mean), key=lambda item: item[1], reverse=True)[:3]
    return {
        "predicted_abundance": round(prediction),
        "important_factors": [{"feature": name.replace("_", " ").title(), "importance": round(max(0, float(value)), 3)} for name, value in factors],
        "model": "Random Forest Regressor",
        "disclaimer": "Prototype estimate trained on simulated demo data; not for management decisions.",
    }


def risk_analysis(data: pd.DataFrame) -> dict:
    frame = data.copy()
    unique_species = frame["edna_species"].nunique()
    oxygen = float(frame["dissolved_oxygen"].mean())
    temperature = float(frame["temperature"].mean())
    diversity_factor = max(0, 1 - unique_species / max(len(frame), 1))
    score = np.clip((diversity_factor * 45) + max(0, (6 - oxygen) * 12) + max(0, (temperature - 27) * 5), 0, 100)
    level = "LOW RISK" if score < 34 else "MEDIUM RISK" if score < 62 else "HIGH RISK"
    reasons = []
    if oxygen < 6:
        reasons.append("mean dissolved oxygen is below the prototype reference range")
    if temperature > 27:
        reasons.append("warmer observations are associated with the risk score")
    if diversity_factor > 0.5:
        reasons.append("detected species diversity is relatively concentrated")
    if not reasons:
        reasons.append("environmental indicators remain close to the prototype reference range")
    return {"score": round(float(score)), "level": level, "reasons": reasons, "disclaimer": "Prototype/demo risk heuristic, not a scientifically validated ecological model."}


def anomalies(data: pd.DataFrame) -> list[dict]:
    frame = data.copy()
    cols = ["temperature", "dissolved_oxygen", "fish_abundance"]
    clean = frame[cols].fillna(frame[cols].median())
    detector = IsolationForest(contamination=0.2, random_state=42)
    labels = detector.fit_predict(clean)
    output = []
    for index, label in enumerate(labels):
        if label == -1:
            row = frame.iloc[index]
            reasons = []
            if row.temperature > frame.temperature.mean() + frame.temperature.std():
                reasons.append("unusually high temperature")
            if row.dissolved_oxygen < frame.dissolved_oxygen.mean() - frame.dissolved_oxygen.std():
                reasons.append("unusually low oxygen")
            if row.fish_abundance > frame.fish_abundance.mean() + frame.fish_abundance.std():
                reasons.append("unusual fish abundance")
            output.append({"region": row.region, "date": pd.to_datetime(row.date).strftime("%Y-%m-%d"), "reason": ", ".join(reasons) or "combined environmental pattern"})
    return output


def correlations(data: pd.DataFrame) -> list[dict]:
    pairs = [("temperature", "fish_abundance"), ("dissolved_oxygen", "fish_abundance"), ("temperature", "edna_abundance"), ("dissolved_oxygen", "edna_abundance"), ("chlorophyll", "fish_abundance")]
    results = []
    for left, right in pairs:
        value = data[left].corr(data[right])
        results.append({"x": left.replace("_", " ").title(), "y": right.replace("_", " ").title(), "correlation": round(float(value) if pd.notna(value) else 0, 2)})
    return results


def insights(data: pd.DataFrame) -> list[str]:
    insights_list = []
    temp_fish = data["temperature"].corr(data["fish_abundance"])
    oxygen_fish = data["dissolved_oxygen"].corr(data["fish_abundance"])
    if temp_fish < -0.2:
        insights_list.append("Temperature is negatively associated with fish abundance in this prototype dataset.")
    if oxygen_fish > 0.2:
        insights_list.append("Higher dissolved oxygen is associated with higher fish abundance across the linked observations.")
    low_oxygen = data[data["dissolved_oxygen"] < 5.5]
    if len(low_oxygen) > 0:
        insights_list.append(f"{len(low_oxygen)} linked observations combine lower oxygen with a potential biodiversity review signal.")
    if not insights_list:
        insights_list.append("No strong relationship crossed the prototype review threshold in the current data.")
    return insights_list
