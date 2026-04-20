from fastapi import FastAPI, UploadFile, Form, File, HTTPException
from fastapi.responses import JSONResponse, FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from typing import Optional
import asyncio
import base64
from pathlib import Path

from src.nlp_symptoms import analyze_symptoms
from src.fusion import fuse
from src.visualize_gradcam import diagnose  # programmatic diagnosis helper

app = FastAPI(title="Explainable Multimodal Medical AI")

# Mount static and frontend folders so the UI is available at /frontend
app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/frontend", StaticFiles(directory="frontend"), name="frontend")


@app.get("/")
def root():
    return RedirectResponse(url="/frontend/index.html")

@app.post("/analyze")
async def analyze(
    symptoms: str = Form(...),
    image: Optional[UploadFile] = File(None)
):
    # NLP analysis
    symptom_result = analyze_symptoms(symptoms)

    # Image analysis (optional)
    try:
        if image:
            image_bytes = await image.read()
            # diagnose is synchronous and heavy; run in a thread
            result = await asyncio.to_thread(
                diagnose,
                image_path=None,
                image_bytes=image_bytes,
                symptoms_text=symptoms,
                device="cpu",
            )

            image_result = result.get("image_result", {})
            symptom_result = result.get("symptom_result", symptom_result)
            fused = result.get("fused", fuse(image_result, symptom_result))

            # Grad-CAM path saved by diagnose()
            gradcam_path = result.get("gradcam_path")
            gradcam_b64 = None
            gradcam_url = None
            if gradcam_path and Path(gradcam_path).exists():
                with open(gradcam_path, "rb") as f:
                    gradcam_b64 = base64.b64encode(f.read()).decode("ascii")
                # Static URL the frontend can fetch or use as data URI
                gradcam_url = f"/static/{Path(gradcam_path).name}"

        else:
            image_result = {
                "condition": "N/A",
                "confidence": 0.0,
                "explanation": "No image provided",
            }
            fused = fuse(image_result, symptom_result)
            gradcam_b64 = None
            gradcam_url = None

    except FileNotFoundError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Server error: {e}")

    # Safety warning (if fusion produces red_flag)
    safety_warning = None
    if isinstance(fused, dict) and fused.get("red_flag"):
        safety_warning = "SAFETY WARNING: Red-flag triggered — urgent clinical assessment recommended."

    # Compose response with clear academic keys
    resp = {
        "image_prediction": image_result,
        "symptom_analysis": symptom_result,
        "fused_decision": fused,
        "safety_warning": safety_warning,
        # include both a static URL (if saved) and an inline data URI for convenience
        "gradcam_path": gradcam_url,
        "gradcam_image": (f"data:image/png;base64,{gradcam_b64}" if gradcam_b64 else None),
    }

    return JSONResponse(resp)
