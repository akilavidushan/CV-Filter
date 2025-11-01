import os, io, time, tempfile, zipfile, requests, pathlib
from datetime import datetime, timedelta
from typing import List
from fastapi import FastAPI, UploadFile, Form, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from azure.storage.blob import BlobServiceClient, generate_blob_sas, BlobSasPermissions
import fitz
from docx import Document
import openai

app = FastAPI()

# ---------- Settings ----------
ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "*").split(",")


app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS if ALLOWED_ORIGINS != ["*"] else ["*"],
    allow_credentials=True,
    allow_methods=["POST", "OPTIONS", "GET"],
    allow_headers=["Content-Type", "Authorization"],
)


app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/", include_in_schema=False)
def index():
    return FileResponse("static/index.html")

@app.get("/healthz")
def healthz():
    return {"ok": True}


AZURE_STORAGE_CONN = os.getenv("AZURE_STORAGE_CONNECTION_STRING")
AZURE_CONTAINER = os.getenv("AZURE_CONTAINER", "filtered")

AZURE_OPENAI_KEY = os.getenv("AZURE_OPENAI_KEY")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4.1")

AZURE_OCR_ENDPOINT = os.getenv("AZURE_OCR_ENDPOINT")
AZURE_OCR_KEY = os.getenv("AZURE_OCR_KEY")

if not AZURE_STORAGE_CONN:
    raise RuntimeError("Missing AZURE_STORAGE_CONNECTION_STRING")
if not AZURE_OPENAI_KEY or not AZURE_OPENAI_ENDPOINT:
    raise RuntimeError("Missing OpenAI envs: AZURE_OPENAI_KEY / AZURE_OPENAI_ENDPOINT")

blob_service = BlobServiceClient.from_connection_string(AZURE_STORAGE_CONN)

try:
    blob_service.create_container(AZURE_CONTAINER)
except Exception:
    pass

openai.api_key = AZURE_OPENAI_KEY
openai.api_base = AZURE_OPENAI_ENDPOINT
openai.api_type = "azure"
openai.api_version = "2024-02-15-preview"

MAX_TEXT_CHARS = 20000
MAX_TOTAL_FILES = int(os.getenv("MAX_TOTAL_FILES", "400"))
MAX_ZIP_BYTES = int(os.getenv("MAX_ZIP_BYTES", str(150 * 1024 * 1024)))  # 150 MB

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
CONTENT_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".bmp": "image/bmp",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
    ".pdf": "application/pdf",
}

# ---------- OCR helpers ----------
def ocr_read_from_bytes(b: bytes, content_type: str, poll_timeout: int = 60) -> str:
    if not (AZURE_OCR_ENDPOINT and AZURE_OCR_KEY):
        return ""  
    analyze_url = f"{AZURE_OCR_ENDPOINT.rstrip('/')}/vision/v3.2/read/analyze"
    headers = {"Ocp-Apim-Subscription-Key": AZURE_OCR_KEY, "Content-Type": content_type}
    try:
        resp = requests.post(analyze_url, headers=headers, data=b, timeout=30)
        resp.raise_for_status()
    except Exception as e:
        print(f"OCR analyze POST failed: {e}")
        return ""

    op_location = resp.headers.get("Operation-Location")
    if not op_location:
        print("OCR: No Operation-Location header")
        return ""

    deadline = time.time() + poll_timeout
    result_json = None
    while time.time() < deadline:
        time.sleep(1.2)
        try:
            r = requests.get(op_location, headers={"Ocp-Apim-Subscription-Key": AZURE_OCR_KEY}, timeout=15)
            r.raise_for_status()
            result_json = r.json()
            status = (result_json.get("status") or "").lower()
            if status in ("succeeded", "failed"):
                break
        except Exception as e:
            print(f"OCR poll error: {e}")
            break

    if not result_json or (result_json.get("status") or "").lower() != "succeeded":
        print(f"OCR did not succeed. Final status: {result_json.get('status') if result_json else 'none'}")
        return ""

    lines_out = []
    try:
        for pg in result_json.get("analyzeResult", {}).get("readResults", []):
            for line in pg.get("lines", []):
                txt = (line.get("text") or "").strip()
                if txt:
                    lines_out.append(txt)
    except Exception as e:
        print(f"OCR parse error: {e}")
    return "\n".join(lines_out).strip()

# ---------- Extractors ----------
def extract_text_from_pdf(path: str) -> str:
    text = ""
    try:
        doc = fitz.open(path)
        text = "\n".join((page.get_text("text") or "") for page in doc).strip()
    except Exception as e:
        print(f"PDF extract error: {e}")

    if len(text) < 200:
        try:
            with open(path, "rb") as f:
                pdf_bytes = f.read()
            ocr_text = ocr_read_from_bytes(pdf_bytes, CONTENT_TYPES[".pdf"])
            if len(ocr_text) > len(text):
                text = ocr_text
        except Exception as e:
            print(f"OCR fallback failed: {e}")
    return text or ""

def extract_text_from_docx(path: str) -> str:
    text = ""
    try:
        doc = Document(path)
        text = "\n".join(p.text for p in doc.paragraphs).strip()
    except Exception as e:
        print(f"DOCX extract error: {e}")

    if len(text) >= 50:
        return text

    ocr_lines = []
    try:
        with zipfile.ZipFile(path, "r") as zf:
            for info in zf.infolist():
                if not info.filename.lower().startswith("word/media/"):
                    continue
                ext = os.path.splitext(info.filename)[1].lower()
                if ext in IMAGE_EXTS:
                    with zf.open(info, "r") as imgf:
                        img_bytes = imgf.read()
                    ct = CONTENT_TYPES.get(ext, "application/octet-stream")
                    txt = ocr_read_from_bytes(img_bytes, ct)
                    if txt:
                        ocr_lines.append(txt)
    except Exception as e:
        print(f"DOCX image OCR fallback error: {e}")

    combined = (text + ("\n" if text and ocr_lines else "") + "\n".join(ocr_lines)).strip()
    return combined

def extract_text_from_image(path: str) -> str:
    try:
        ext = os.path.splitext(path)[1].lower()
        ct = CONTENT_TYPES.get(ext, "application/octet-stream")
        with open(path, "rb") as f:
            img_bytes = f.read()
        return ocr_read_from_bytes(img_bytes, ct)
    except Exception as e:
        print(f"Image OCR error: {e}")
        return ""

# ---------- LLM filter ----------
def ask_filter(prompt: str, cv_text: str) -> bool:
    snippet = cv_text[:MAX_TEXT_CHARS]
    try:
        resp = openai.ChatCompletion.create(
            engine=AZURE_OPENAI_DEPLOYMENT,
            messages=[
                {"role": "system", "content": "You are a strict recruitment assistant. Answer only 'yes' or 'no' based solely on the filter criteria."},
                {"role": "user", "content": f"Filter criteria:\n{prompt}"},
                {"role": "user", "content": f"CV text:\n{snippet}"}
            ],
            temperature=0,
        )
        reply = resp.choices[0].message["content"].strip().lower()
        reply = reply.replace(".", "").replace("!", "").strip()
        return reply.startswith("yes") or reply == "yes"
    except Exception as e:
        print(f"OpenAI error: {e}")
        return False

# ---------- ZIP hardening ----------
def _safe_extract_zip(zf: zipfile.ZipFile, dest_dir: str, *, max_bytes: int) -> int:
    """Extract with Zip Slip protection and a rough total-bytes guard."""
    total = 0
    written = 0
    dest_path = pathlib.Path(dest_dir).resolve()

    for member in zf.infolist():
        if member.is_dir():
            continue

        if member.file_size and (written + member.file_size) > max_bytes:
            raise HTTPException(status_code=413, detail="ZIP too large.")

        # Prevent Zip Slip
        target = dest_path / member.filename
        target_parent = target.parent.resolve()
        if not str(target_parent).startswith(str(dest_path)):
            raise HTTPException(status_code=400, detail="Unsafe ZIP entry detected.")

        os.makedirs(target_parent, exist_ok=True)
        with zf.open(member) as src, open(target, "wb") as dst:
            dst.write(src.read())

        written += member.file_size or 0
        total += 1

    return total

# ---------- Public endpoint  ----------
@app.post("/filter")
async def filter_cvs(
    cvZip: UploadFile = File(...),
    prompt: str = Form(...)
):
    if cvZip.content_type not in ("application/zip", "application/x-zip-compressed", "multipart/x-zip"):
        raise HTTPException(status_code=400, detail="Please upload a .zip file")


    raw = await cvZip.read()
    if len(raw) > MAX_ZIP_BYTES:
        raise HTTPException(status_code=413, detail="ZIP too large.")

    with tempfile.TemporaryDirectory() as tmp:
        zip_path = os.path.join(tmp, cvZip.filename or "upload.zip")
        with open(zip_path, "wb") as f:
            f.write(raw)

        extract_path = os.path.join(tmp, "extracted")
        os.makedirs(extract_path, exist_ok=True)

        try:
            with zipfile.ZipFile(zip_path, "r") as z:
                _safe_extract_zip(z, extract_path, max_bytes=MAX_ZIP_BYTES)
        except zipfile.BadZipFile:
            raise HTTPException(status_code=400, detail="Invalid ZIP file")

        selected_files: List[str] = []
        total = 0

        for file_name in os.listdir(extract_path):
            if total >= MAX_TOTAL_FILES:
                break

            file_path = os.path.join(extract_path, file_name)
            if not os.path.isfile(file_path):
                continue

            ext = os.path.splitext(file_name)[1].lower()
            text = ""

            if ext == ".pdf":
                text = extract_text_from_pdf(file_path)
            elif ext == ".docx":
                text = extract_text_from_docx(file_path)
            elif ext in IMAGE_EXTS:
                text = extract_text_from_image(file_path)
            else:
                continue 

            total += 1
            if not text:
                print(f"No text extracted: {file_name}")
                continue

            if ask_filter(prompt, text):
                selected_files.append(file_path)

        # Build result zip
        filtered_name = f"filtered_{datetime.utcnow().strftime('%Y%m%d%H%M%S')}.zip"
        filtered_path = os.path.join(tmp, filtered_name)
        with zipfile.ZipFile(filtered_path, "w", compression=zipfile.ZIP_DEFLATED) as zipf:
            for fpath in selected_files:
                zipf.write(fpath, arcname=os.path.basename(fpath))

        # Upload to blob
        blob = blob_service.get_blob_client(container=AZURE_CONTAINER, blob=filtered_name)
        with open(filtered_path, "rb") as data:
            blob.upload_blob(data, overwrite=True)

        # SAS (2h)
        sas_token = generate_blob_sas(
            account_name=blob.account_name,
            container_name=AZURE_CONTAINER,
            blob_name=filtered_name,
            account_key=getattr(blob_service.credential, "account_key", None),
            permission=BlobSasPermissions(read=True),
            expiry=datetime.utcnow() + timedelta(hours=2)
        )
        download_url = f"https://{blob.account_name}.blob.core.windows.net/{AZURE_CONTAINER}/{filtered_name}?{sas_token}"

        return JSONResponse({"download_url": download_url, "passed": len(selected_files), "total": total})
