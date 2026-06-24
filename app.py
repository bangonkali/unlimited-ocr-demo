import base64
import io
import re
import subprocess, sys, os, tempfile
import time
from threading import Thread
from typing import Iterator
import queue
import threading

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

class ThreadTargetedStdout:
    def __init__(self, target_thread, q, original_stdout, cancelled_event):
        self.target_thread = target_thread
        self.q = q
        self.original_stdout = original_stdout
        self.cancelled_event = cancelled_event

    def write(self, data):
        # Force kill the inference thread if the client cancels
        if self.cancelled_event.is_set():
            raise InterruptedError("Inference cancelled by user.")
            
        self.original_stdout.write(data)
        self.original_stdout.flush()
        
        if threading.current_thread() == self.target_thread:
            if data:
                # Strip out progress bars and model logging artifacts so they don't pollute the UI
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
        no_repeat_ngram_size=35,
        ngram_window=ngram_window,
        save_results=True,
    )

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

    try:
        thread.start()
        while thread.is_alive() or not q.empty():
            try:
                chunk = q.get(timeout=0.02)
                accumulated += chunk

                now = time.monotonic()
                should_emit = (now - last_emit) >= 0.15 or len(accumulated) - last_text_len >= 120
                if should_emit:
                    last_emit = now
                    last_text_len = len(accumulated)
                    yield {"text": accumulated, "done": False}
            except queue.Empty:
                continue
                
    except BaseException:
        # Detect client disconnect or cancellation (GeneratorExit)
        cancelled_event.set()
        raise
    finally:
        # Clean up: Do NOT set cancelled_event here, otherwise it triggers false cancellations on success
        sys.stdout = original_stdout
        thread.join(timeout=0.5)

    if cancelled_event.is_set():
        return

    # Read the clean file generated natively by the model
    full_text = _collect_output(out_dir)

    # Deliver the final, clean, complete payload
    if accumulated:
        if full_text:
            yield {"text": full_text, "done": True}
        else:
            yield {"text": accumulated, "done": True}
    else:
        if full_text:
            words = full_text.split()
            acc = ""
            for i, word in enumerate(words):
                acc += ("" if i == 0 else " ") + word
                if i % 5 == 0:
                    yield {"text": acc, "done": False}
            yield {"text": full_text, "done": True}
        else:
            if errors:
                raise RuntimeError(f"Inference failed: {', '.join(errors)}")
            yield {"text": "", "done": True}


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