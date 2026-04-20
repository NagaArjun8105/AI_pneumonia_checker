"""fusion
Simple, interpretable fusion of image model prediction and symptom-rule output.

This module implements deterministic logic (no learned parameters) to combine
the CNN image prediction and the symptom-based rule engine into a single
final decision and explanation. The fusion is designed to be conservative
and prioritise patient safety: symptom red-flags can override an image-only
prediction to surface urgent concerns.

Fusion logic (summary):
- If both modalities agree: combine confidences using complementary fusion.
- If they disagree and symptoms raise a red flag: prioritise symptom reasoning.
- Otherwise, prefer the modality with higher confidence but include both
  explanations to keep the decision interpretable.
"""

from typing import Dict


def _combine_complementary(a: float, b: float) -> float:
    """Combine two independent confidences conservatively.

    Using the formula: combined = 1 - (1-a)*(1-b) which gives higher value
    when both inputs are confident, and is interpretable as probability
    of at least one source being correct under independence assumption.
    """
    a = max(0.0, min(1.0, float(a)))
    b = max(0.0, min(1.0, float(b)))
    return 1.0 - (1.0 - a) * (1.0 - b)


def fuse(image_result: Dict[str, object], symptom_result: Dict[str, object]) -> Dict[str, object]:
    """Fuse `image_result` and `symptom_result` into a final decision.

    Args:
        image_result: {"condition": str, "confidence": float, "explanation": str}
        symptom_result: {"condition": str, "confidence": float, "explanation": str, "red_flag": bool}

    Returns:
        fused_result: {"condition", "confidence", "explanation", "red_flag"}
    """

    img_cond = image_result.get("condition", "Unknown")
    img_conf = float(image_result.get("confidence", 0.0))
    img_expl = image_result.get("explanation", "Image-based prediction.")

    sym_cond = symptom_result.get("condition", "Unknown")
    sym_conf = float(symptom_result.get("confidence", 0.0))
    sym_expl = symptom_result.get("explanation", "Symptom-based reasoning.")
    sym_red = bool(symptom_result.get("red_flag", False))

    # If both modalities predict the same condition, combine confidences
    if img_cond == sym_cond:
        fused_conf = _combine_complementary(img_conf, sym_conf)
        fused_cond = img_cond
        explanation = (
            f"Both image and symptoms support '{fused_cond}'. "
            f"Image confidence={img_conf:.2f}, symptom confidence={sym_conf:.2f}. "
            f"Combined confidence={fused_conf:.2f}. Explanations: [image] {img_expl} [symptoms] {sym_expl}"
        )
        fused_red = sym_red

    else:
        # Conflict resolution: prioritise red-flag symptoms (safety-first)
        if sym_red:
            fused_cond = sym_cond
            # give symptom a priority boost while still incorporating image
            fused_conf = max(sym_conf, img_conf * 0.6)
            explanation = (
                f"Conflict: image predicted '{img_cond}' (conf={img_conf:.2f}) but symptoms indicate '{sym_cond}' and flagged as urgent. "
                f"Prioritising symptom reasoning. Explanations: [image] {img_expl} [symptoms] {sym_expl}"
            )
            fused_red = True
        else:
            # No red flag: choose the modality with higher confidence but keep both explanations
            if sym_conf > img_conf:
                fused_cond = sym_cond
            else:
                fused_cond = img_cond

            # combine confidences in a conservative manner
            fused_conf = _combine_complementary(img_conf, sym_conf)
            explanation = (
                f"Conflict resolved by confidence: selected '{fused_cond}'. "
                f"Image (cond={img_cond}, conf={img_conf:.2f}); Symptoms (cond={sym_cond}, conf={sym_conf:.2f}). "
                f"Combined confidence={fused_conf:.2f}. Explanations: [image] {img_expl} [symptoms] {sym_expl}"
            )
            fused_red = False

    return {
        "condition": fused_cond,
        "confidence": float(round(fused_conf, 3)),
        "explanation": explanation,
        "red_flag": bool(fused_red),
    }


if __name__ == "__main__":
    # Quick sanity demo
    img = {"condition": "Pneumonia (suspected)", "confidence": 0.8, "explanation": "Image shows consolidation"}
    sym = {"condition": "Pneumonia (suspected)", "confidence": 0.7, "explanation": "Fever+cough+breathlessness", "red_flag": True}
    print(fuse(img, sym))
