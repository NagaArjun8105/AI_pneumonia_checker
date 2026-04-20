"""nlp_symptoms
NLP-based symptom understanding module.

Responsibilities:
- Load spaCy (`en_core_web_sm`) when available.
- Extract symptom phrases using a PhraseMatcher and simple NLP preprocessing.
- Map extracted symptoms to disease profiles (Pneumonia, Flu, Cardiac Event).
- Return a dictionary with keys: `condition`, `confidence`, `explanation`, `extracted_symptoms`, `red_flag`.

This module is intentionally lightweight and deterministic to preserve
explainability for academic/IEEE use. It runs on CPU-only environments.
"""
from typing import Dict, List
import re

try:
    import spacy
    from spacy.matcher import PhraseMatcher
except Exception:
    spacy = None
    PhraseMatcher = None


_SYMPTOM_PATTERNS = {
    "fever": ["fever", "febrile", "high temperature", "pyrexia"],
    "cough": ["cough", "coughing", "sputum", "productive cough", "dry cough"],
    "breathlessness": ["shortness of breath", "breathless", "dyspnea", "difficulty breathing", "sob"],
    "chest_pain": ["chest pain", "pressure in chest", "tightness in chest", "angina"],
    "anosmia": ["loss of smell", "loss of taste", "anosmia", "ageusia"],
    "fatigue": ["fatigue", "tired", "malaise", "weakness"],
    "syncope": ["blackout", "fainting", "syncope"],
}

# Profiles map symptom keys to importance weights for a given condition
_DISEASE_PROFILES = {
    "Pneumonia (suspected)": {"fever": 1.0, "cough": 1.0, "breathlessness": 1.2, "fatigue": 0.3},
    "Upper respiratory infection / Influenza-like illness": {"cough": 1.0, "fever": 0.7, "fatigue": 0.4, "anosmia": 0.2},
    "Cardiac Event (suspected)": {"chest_pain": 1.0, "breathlessness": 0.9, "syncope": 0.8, "fatigue": 0.5},
}


def _load_nlp():
    if spacy is None:
        return None
    try:
        return spacy.load("en_core_web_sm")
    except Exception:
        try:
            # fallback to small blank model (less accurate but still usable)
            nlp = spacy.blank("en")
            return nlp
        except Exception:
            return None


_NLP = _load_nlp()


def _match_symptoms(text: str) -> List[str]:
    """Return a list of normalized symptom keys found in `text`."""
    found = set()
    lowered = text.lower()

    # simple phrase matching first (longer phrases preferred)
    for key, patterns in _SYMPTOM_PATTERNS.items():
        for p in patterns:
            if p in lowered:
                found.add(key)
                break

    # fallback token-based checks using spaCy if available
    if _NLP is not None and PhraseMatcher is not None and len(found) == 0:
        matcher = PhraseMatcher(_NLP.vocab, attr="LOWER")
        for key, patterns in _SYMPTOM_PATTERNS.items():
            matcher.add(key, [ _NLP.make_doc(p) for p in patterns ])

        doc = _NLP(text)
        matches = matcher(doc)
        for _, start, end in matches:
            span = doc[start:end]
            # find which pattern matched by checking span lower_
            for key, patterns in _SYMPTOM_PATTERNS.items():
                if span.text.lower() in [p.lower() for p in patterns]:
                    found.add(key)
                    break

    return sorted(list(found))


def _detect_red_flag(text: str, extracted: List[str]) -> bool:
    t = text.lower()
    # Immediate red flags: chest pain, severe breathlessness, syncope
    if "chest_pain" in extracted or "syncope" in extracted:
        return True

    # Look for severity indicators near breathlessness
    if "breathlessness" in extracted:
        if re.search(r"severe|very severe|can't breathe|cannot breathe|unable to breathe|at rest|struggling to breathe", t):
            return True

    return False


def analyze_symptoms(symptoms: str) -> Dict[str, object]:
    """Analyze free-text `symptoms` and return an interpretable result.

    Returns a dict with keys:
      - condition (str)
      - confidence (float 0..1)
      - explanation (str)
      - extracted_symptoms (List[str])
      - red_flag (bool)
    """
    text = (symptoms or "").strip()
    if not text:
        return {
            "condition": "No symptom input",
            "confidence": 0.0,
            "explanation": "No symptom text provided.",
            "extracted_symptoms": [],
            "red_flag": False,
        }

    extracted = _match_symptoms(text)

    # Score each disease profile: ratio of matched weights to total profile weights
    profile_scores = {}
    for disease, profile in _DISEASE_PROFILES.items():
        total = sum(profile.values())
        matched = sum(w for k, w in profile.items() if k in extracted)
        profile_scores[disease] = (matched / total) if total > 0 else 0.0

    # Choose best-scoring profile
    best_disease = max(profile_scores.items(), key=lambda x: x[1])
    condition, score = best_disease[0], best_disease[1]

    # Apply a minimum threshold for assigning a condition
    if score < 0.20:
        condition = "No clear syndrome from symptoms"

    # red-flag detection
    red_flag = _detect_red_flag(text, extracted)

    # Build explanation (IEEE-friendly): list matched symptoms and why
    if extracted:
        expl = f"Extracted symptoms: {', '.join(extracted)}. "
    else:
        expl = "No clear symptom phrases extracted. "

    if condition != "No clear syndrome from symptoms":
        expl += (
            f"Symptom pattern most consistent with '{condition}' (symptom-match score={score:.2f}). "
            f"This score is computed as matched-weight/expected-weight for the syndrome profile."
        )
    else:
        expl += "Insufficient pattern match for a specific syndrome; clinical history/exam advised."

    if red_flag:
        expl += " Red-flag features detected (e.g., chest pain or severe breathlessness) — urgent evaluation recommended."

    return {
        "condition": condition,
        "confidence": float(round(score, 3)),
        "explanation": expl,
        "extracted_symptoms": extracted,
        "red_flag": bool(red_flag),
    }


if __name__ == "__main__":
    s = input("Enter symptom text: ")
    print(analyze_symptoms(s))
