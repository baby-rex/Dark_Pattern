import os
import uuid
from pathlib import Path
from typing import Any, Dict, List

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from NLP_.predict import explain_text, split_to_sentences
from Vision_.prediction import load_model, predict_image


BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"
OUTPUTS_DIR = BASE_DIR / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Dark Pattern Detector")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")

# Load the vision model once at startup for faster predictions.
VISION_MODEL = load_model()


def run_nlp(text: str) -> List[Dict[str, Any]]:
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    # Segment robustly:
    # - keep explicit user lines
    # - also split each line into sentences so paragraph input can return multiple labels
    pieces: List[str] = []
    for line in cleaned.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        segments = split_to_sentences(stripped)
        if segments:
            pieces.extend(segments)
        else:
            pieces.append(stripped)

    # If user provided a single paragraph without newlines, still split into sentences.
    if not pieces:
        pieces = split_to_sentences(cleaned)

    results: List[Dict[str, Any]] = []
    for piece in pieces:
        xai = explain_text(piece, top_k=5)
        if xai.get("label") == "None":
            continue
        results.append(xai)

    return results


def run_vision(uploaded_image: UploadFile) -> Dict[str, Any]:
    suffix = Path(uploaded_image.filename or "image.jpg").suffix or ".jpg"
    token = uuid.uuid4().hex
    input_path = OUTPUTS_DIR / f"{token}_input{suffix}"
    pred_path = OUTPUTS_DIR / f"{token}_pred.jpg"

    with input_path.open("wb") as f:
        f.write(uploaded_image.file.read())

    out_path, detections, xai_path = predict_image(
        VISION_MODEL,
        image_path=str(input_path),
        out_path=str(pred_path),
        conf_thresh=0.25,
        show=False,
        xai=False,
    )

    vision_payload: Dict[str, Any] = {
        "detections": detections,
        "input_image_url": f"/outputs/{input_path.name}",
        "pred_image_url": f"/outputs/{Path(out_path).name}",
    }
    if xai_path:
        vision_payload["xai_image_url"] = f"/outputs/{Path(xai_path).name}"
    return vision_payload


@app.get("/", response_class=HTMLResponse)
async def home(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(request, "index.html", {"request": request})


@app.post("/api/predict")
async def predict(
    text: str = Form(default=""),
    image: UploadFile | None = File(default=None),
) -> JSONResponse:
    text_present = bool((text or "").strip())
    image_present = image is not None and bool(image.filename)

    if not text_present and not image_present:
        return JSONResponse(
            status_code=400,
            content={"ok": False, "error": "Please provide text, image, or both."},
        )

    response: Dict[str, Any] = {"ok": True, "nlp": None, "vision": None}

    if text_present:
        nlp_results = run_nlp(text)
        response["nlp"] = {
            "input_text": text,
            "detected": nlp_results,
            "count": len(nlp_results),
        }

    if image_present and image is not None:
        vision_results = run_vision(image)
        response["vision"] = vision_results

    return JSONResponse(content=response)


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("app:app", host=host, port=port, reload=True)
