"""symptom_logic
Rule-based symptom analysis for medical reasoning (no ML).

This module implements a small set of medically-meaningful rules
to convert free-text symptom descriptions into a concise, interpretable
diagnostic suggestion. The design goals are:
- Simple keyword matching with clinically-informed weights.
- Produce: condition (str), confidence (float 0..1), explanation (str), red_flag (bool).
- Prioritize safety: chest pain and severe breathlessness raise `red_flag`.

Notes on medical reasoning (brief, IEEE-friendly):
- Fever + cough + breathlessness -> suspicious for pneumonia.
- Fever + cough +/- anosmia -> possible COVID-19 (in differential).
- Isolated cough with mild/no fever -> more consistent with common cold/flu.
- Chest pain, especially with shortness of breath, raises concern for cardiac
  etiologies and requires urgent evaluation (red-flag).

This is a pedagogical, rule-based component intended for explainability
and triage-style reasoning; it is NOT a diagnostic system.
"""

from typing import Dict


def analyze_symptoms(symptoms: str) -> Dict[str, object]:
    """Analyze `symptoms` text and return a rule-based assessment.

    Args:
        symptoms: Free-text symptom description (e.g., "fever and cough for 3 days").

    Returns:
        A dictionary with keys: `condition`, `confidence`, `explanation`, `red_flag`.
    """

    text = (symptoms or "").lower()

    # Keyword groups with clinically-informed weights (higher = stronger evidence)
    keywords = {
        "fever": ("fever", "febrile", "temperature", "pyrexia"),
        "cough": ("cough", "coughing", "sputum", "productive"),
        "breathlessness": ("dyspnea", "shortness of breath", "breathless", "sob", "difficulty breathing"),
        "chest_pain": ("chest pain", "pressure in chest", "tightness", "angina"),
        "anosmia": ("loss of smell", "loss of taste", "anosmia", "ageusia"),
        "fatigue": ("fatigue", "tired", "malaise"),
    }

    weights = {
        "fever": 0.7,
        "cough": 0.6,
        "breathlessness": 0.95,
        "chest_pain": 1.0,
        "anosmia": 0.8,
        "fatigue": 0.3,
    }

    matches = {k: any(tok in text for tok in toks) for k, toks in keywords.items()}

    # Aggregate a simple confidence score from matched symptoms
    score = 0.0
    total_weight = 0.0
    matched_items = []
    for k, matched in matches.items():
        w = weights.get(k, 0.0)
        total_weight += w
        if matched:
            score += w
            matched_items.append(k)

    confidence = (score / total_weight) if total_weight > 0 else 0.0

    # Rule-based condition selection (simple, interpretable)
    condition = "Unknown"
    red_flag = False
    explanation_parts = []

    if matches["chest_pain"]:
        condition = "Cardiac Event (suspected)"
        explanation_parts.append("Chest pain present — cardiac causes must be considered urgently.")
        red_flag = True

    # Pneumonia: fever + cough + breathlessness is classical triad
    elif matches["fever"] and matches["cough"] and matches["breathlessness"]:
        condition = "Pneumonia (suspected)"
        explanation_parts.append("Fever with cough and breathlessness — pattern suggestive of lower respiratory infection (pneumonia).")
        # mark red if breathlessness is present (possible respiratory compromise)
        red_flag = True

    # COVID-19 suspect when fever + cough and anosmia (or epidemiologic context)
    elif matches["fever"] and matches["cough"] and matches["anosmia"]:
        condition = "COVID-19 suspect"
        explanation_parts.append("Fever, cough and anosmia — COVID-19 is an important differential diagnosis.")
        # breathlessness absent here, not automatically red but still cautionary
        red_flag = False

    # Respiratory viral illness (flu/common cold) — cough with or without mild fever
    elif matches["cough"] and (matches["fever"] or not matches["breathlessness"]):
        condition = "Upper respiratory infection / Influenza-like illness"
        explanation_parts.append("Predominant cough with limited features of lower respiratory compromise — compatible with upper respiratory infection or influenza-like illness.")

    # Isolated breathlessness without chest pain — concerning, treat as respiratory risk
    elif matches["breathlessness"]:
        condition = "Breathlessness (unspecified)"
        explanation_parts.append("Isolated breathlessness requires clinical assessment to exclude pneumonia, pulmonary embolism, or cardiac causes.")
        red_flag = True

    # Less specific fatigues or other mild symptoms
    elif matches["fatigue"]:
        condition = "Nonspecific viral/constitutional symptoms"
        explanation_parts.append("Fatigue/malaise without focal respiratory findings — non-specific but monitor for progression.")

    else:
        condition = "No clear syndrome from symptoms"
        explanation_parts.append("Symptom text did not match rule set; consider more detailed history/exam.")

    # Compose explanation including matched keywords and computed confidence
    explanation = (
        f"Matched: {', '.join(matched_items) if matched_items else 'none'}. "
        + " ".join(explanation_parts)
        + f" Computed symptom confidence={confidence:.2f}."
    )

    return {
        "condition": condition,
        "confidence": float(round(confidence, 3)),
        "explanation": explanation,
        "red_flag": bool(red_flag),
    }


if __name__ == "__main__":
    # Tiny interactive demo for quick manual testing
    s = input("Enter symptom text (e.g. 'fever and cough'): ")
    print(analyze_symptoms(s))
