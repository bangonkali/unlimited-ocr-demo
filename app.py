import ast
import base64
import io
import re
import subprocess, sys, os, tempfile
import time
from threading import Thread
from typing import Iterator
import queue
import threading

from PIL import Image, ImageDraw, ImageFont

# ──────────────────────────────────────────────────────────────────────────────
# Runtime install of exact model-required versions.
# ──────────────────────────────────────────────────────────────────────────────
_RUNTIME_PKGS = [
    "torch==2.10.0",
    "torchvision==0.25.0",
    "transformers==4.57.1",
]

print("Installing pinned runtime dependencies...")
subprocess.run(
    [sys.executable, "-m", "pip", "install", "--quiet", "--no-cache-dir"] + _RUNTIME_PKGS,
    check=True,
)
print("Runtime deps installed.")

import torch
from transformers import AutoModel, AutoTokenizer
from gradio import Server
from gradio.data_classes import FileData
from fastapi.responses import HTMLResponse
import spaces

MODEL_NAME = "baidu/Unlimited-OCR"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
print("Loading model...")
model = AutoModel.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True,
    use_safetensors=True,
    torch_dtype=torch.bfloat16,
).eval().cuda()
print("Model ready.")

app = Server()

def pdf_to_images(pdf_path: str, dpi: int = 200) -> list[str]:
    import fitz
    doc = fitz.open(pdf_path)
    tmp_dir = tempfile.mkdtemp(prefix="pdf_ocr_")
    mat = fitz.Matrix(dpi / 72, dpi / 72)
    paths = []
    for i, page in enumerate(doc):
        out = os.path.join(tmp_dir, f"page_{i + 1:04d}.png")
        page.get_pixmap(matrix=mat).save(out)
        paths.append(out)
    doc.close()
    return paths

def _collect_output(out_dir: str) -> str:
    result = ""
    for fname in sorted(os.listdir(out_dir)):
        if fname.endswith((".txt", ".md")):
            with open(os.path.join(out_dir, fname), "r", encoding="utf-8") as f:
                result += f.read() + "\n"
    if not result:
        for fname in sorted(os.listdir(out_dir)):
            fpath = os.path.join(out_dir, fname)
            if os.path.isfile(fpath):
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        result += f.read() + "\n"
                except Exception:
                    pass
    return result.strip()

def _coerce_box_list(value) -> list[list[float]]:
    def is_number(item) -> bool:
        return isinstance(item, (int, float)) and not isinstance(item, bool)

    if isinstance(value, (list, tuple)) and len(value) == 4 and all(is_number(item) for item in value):
        return [[float(item) for item in value]]

    boxes: list[list[float]] = []
    if isinstance(value, (list, tuple)):
        for item in value:
            if isinstance(item, (list, tuple)) and len(item) == 4 and all(is_number(point) for point in item):
                boxes.append([float(point) for point in item])
    return boxes

def _parse_box_literal(raw: str) -> list[list[float]]:
    try:
        return _coerce_box_list(ast.literal_eval(raw))
    except Exception:
        return []

def _serialize_boxes(boxes: list[tuple[str, list[list[float]]]]) -> list[dict]:
    serialized = []
    for label, points_list in boxes:
        for points in points_list:
            if len(points) != 4:
                continue
            x1, y1, x2, y2 = points
            serialized.append({
                "label": label,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
            })
    return serialized

def _make_payload(text: str, done: bool, boxes: list[tuple[str, list[list[float]]]] | None = None, preview: str | None = None) -> dict:
    payload = {"text": text, "done": done}
    if boxes is not None:
        payload["boxes"] = _serialize_boxes(boxes)
    if preview:
        payload["preview"] = preview
    return payload

def _extract_boxes_from_text(text: str) -> list[tuple[str, list[list[float]]]]:
    matches: list[tuple[str, list[list[float]]]] = []

    # 1. Match <|ref|> label <|/ref|> <|det|> [coords] <|/det|>.
    consumed_spans: list[tuple[int, int]] = []
    ref_pattern = re.compile(r'<\|ref\|>(.*?)<\|/ref\|>\s*<\|det\|>\s*(.*?)\s*<\|/det\|>', re.DOTALL)
    for match in ref_pattern.finditer(text):
        label = match.group(1).strip()
        box_content = match.group(2).strip()
        points = _parse_box_literal(box_content)
        if not points:
            nested = re.match(r'^[A-Za-z_][\w-]*\s*(\[.*\])\s*$', box_content, re.DOTALL)
            if nested:
                points = _parse_box_literal(nested.group(1))
        if points:
            matches.append((label, points))
            consumed_spans.append(match.span())

    # 2. Match standalone <|det|> label [coords] <|/det|>.
    det_pattern = re.compile(r'<\|det\|>\s*(.*?)\s*<\|/det\|>', re.DOTALL)
    for match in det_pattern.finditer(text):
        if any(match.start() >= start and match.end() <= end for start, end in consumed_spans):
            continue
        content = match.group(1).strip()
        parsed = re.match(r'^([A-Za-z_][\w-]*)\s*(\[.*\])\s*$', content, re.DOTALL)
        if not parsed:
            continue
        label, box_content = parsed.groups()
        points = _parse_box_literal(box_content)
        if points:
            matches.append((label.strip(), points))

    return matches

def _build_preview_image(image_path: str, text: str, max_size: int = 640) -> str | None:
    try:
        image = Image.open(image_path).convert("RGB")
    except Exception:
        return None

    boxes = _extract_boxes_from_text(text)
    if not boxes:
        return None

    if max(image.size) > max_size:
        resample = getattr(Image, "Resampling", Image).LANCZOS
        image.thumbnail((max_size, max_size), resample)

    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    font = ImageFont.load_default()
    width, height = annotated.size

    for label, points_list in boxes:
        try:
            for points in points_list:
                if not isinstance(points, (list, tuple)) or len(points) != 4:
                    continue
                x1, y1, x2, y2 = [float(p) for p in points]
                x1 = max(0, min(width, int(x1 / 999 * width)))
                y1 = max(0, min(height, int(y1 / 999 * height)))
                x2 = max(0, min(width, int(x2 / 999 * width)))
                y2 = max(0, min(height, int(y2 / 999 * height)))
                if x2 < x1:
                    x1, x2 = x2, x1
                if y2 < y1:
                    y1, y2 = y2, y1
                draw.rectangle([x1, y1, x2, y2], outline=(255, 107, 53), width=3)
                text_bbox = draw.textbbox((0, 0), label, font=font)
                text_width = text_bbox[2] - text_bbox[0]
                text_height = text_bbox[3] - text_bbox[1]
                tx, ty = max(0, x1), max(0, y1 - text_height - 3)
                draw.rectangle([tx, ty, tx + text_width, ty + text_height], fill=(255, 107, 53))
                draw.text((tx, ty), label, font=font, fill=(255, 255, 255))
        except Exception:
            continue

    preview_bytes = io.BytesIO()
    annotated.save(preview_bytes, format="PNG")
    return "data:image/png;base64," + base64.b64encode(preview_bytes.getvalue()).decode("utf-8")

class ThreadTargetedStdout:
    def __init__(self, target_thread, q, original_stdout, cancelled_event):
        self.target_thread = target_thread
        self.q = q
        self.original_stdout = original_stdout
        self.cancelled_event = cancelled_event

    def write(self, data):
        if self.cancelled_event.is_set():
            raise InterruptedError("Inference cancelled by user.")
            
        self.original_stdout.write(data)
        self.original_stdout.flush()
        
        if threading.current_thread() == self.target_thread:
            if data:
                # Suppress progress bars and model backend logs from the frontend stream
                skip_markers = ["tps:", "tokens/s", "save results:", "it/s]", "██", "100%|"]
                if any(marker in data for marker in skip_markers):
                    return len(data)
                self.q.put(data)
        return len(data)

    def flush(self):
        self.original_stdout.flush()

    def __getattr__(self, name):
        return getattr(self.original_stdout, name)

@app.api(stream_every=0.25)
@spaces.GPU(duration=60)
def run_ocr(
    image_path: FileData,
    mode: str = "gundam",
    prompt: str = "document parsing.",
    use_ngram: bool = True,
) -> Iterator[dict]:
    path    = image_path["path"]
    out_dir = tempfile.mkdtemp(prefix="ocr_out_")

    if mode == "gundam":
        base_size, image_size, crop_mode, ngram_window = 1024, 640,  True,  128
    else:
        base_size, image_size, crop_mode, ngram_window = 1024, 1024, False, 128

    _infer_kwargs = dict(
        prompt=f"<image>{prompt}",
        image_file=path,
        output_path=out_dir,
        base_size=base_size,
        image_size=image_size,
        crop_mode=crop_mode,
        max_length=8192,
        save_results=True,
    )
    
    if use_ngram:
        _infer_kwargs["no_repeat_ngram_size"] = 35
        _infer_kwargs["ngram_window"] = ngram_window

    cancelled_event = threading.Event()
    q = queue.Queue()
    errors = []

    def _infer_thread():
        try:
            model.infer(tokenizer, **_infer_kwargs)
        except Exception as e:
            if not cancelled_event.is_set():
                errors.append(str(e))

    thread = Thread(target=_infer_thread, daemon=True)

    original_stdout = sys.stdout
    targeted_stdout = ThreadTargetedStdout(thread, q, original_stdout, cancelled_event)
    sys.stdout = targeted_stdout

    accumulated = ""
    last_emit = time.monotonic()
    last_text_len = 0
    last_preview = None
    last_preview_boxes = 0
    last_preview_time = 0.0

    try:
        thread.start()
        while thread.is_alive() or not q.empty():
            try:
                chunk = q.get(timeout=0.02)
                accumulated += chunk

                now = time.monotonic()
                boxes = _extract_boxes_from_text(accumulated)
                preview = None
                if boxes and (len(boxes) != last_preview_boxes or now - last_preview_time >= 0.3):
                    preview = _build_preview_image(path, accumulated)
                    if preview:
                        last_preview = preview
                        last_preview_boxes = len(boxes)
                        last_preview_time = now

                should_emit = (now - last_emit) >= 0.15 or len(accumulated) - last_text_len >= 120
                if should_emit:
                    last_emit = now
                    last_text_len = len(accumulated)
                    yield _make_payload(accumulated, False, boxes if boxes else None, preview)
            except queue.Empty:
                continue
                
    except BaseException:
        cancelled_event.set()
        raise
    finally:
        sys.stdout = original_stdout
        thread.join(timeout=0.5)

    if cancelled_event.is_set():
        return

    full_text = _collect_output(out_dir)

    final_text = full_text if full_text else accumulated
    raw_boxes = _extract_boxes_from_text(accumulated)
    final_boxes = raw_boxes or _extract_boxes_from_text(final_text)
    final_preview = None
    if final_boxes:
        final_preview = _build_preview_image(path, accumulated if raw_boxes else final_text)

    if accumulated:
        if full_text:
            yield _make_payload(full_text, True, final_boxes, final_preview)
        else:
            yield _make_payload(accumulated, True, final_boxes, final_preview)
    else:
        if full_text:
            words = full_text.split()
            acc = ""
            for i, word in enumerate(words):
                acc += ("" if i == 0 else " ") + word
                if i % 5 == 0:
                    yield _make_payload(acc, False, final_boxes, final_preview)
            yield _make_payload(full_text, True, final_boxes, final_preview)
        else:
            if errors:
                raise RuntimeError(f"Inference failed: {', '.join(errors)}")
            yield _make_payload("", True, [])

@app.api()
def explode_pdf(pdf_file: FileData) -> dict:
    pages = pdf_to_images(pdf_file["path"], dpi=200)
    return {"pages": [{"path": p, "orig_name": os.path.basename(p)} for p in pages]}

@app.get("/")
async def homepage():
    html_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")
    with open(html_path, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())

app.launch(show_error=True)
