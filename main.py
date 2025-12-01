from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
import uvicorn
import os, re, tempfile, webbrowser, uuid, asyncio
import subprocess
import threading
import json
from fastapi import File, UploadFile, Form


from email_agent import send_ai_email
from speech_to_text import transcribe_audio_file
from model_text import process_question
from model_image import analyze_medical_image
from wamup import preload


app = FastAPI(title="Medical Assistant API", version="1.3")

# FOLDERS
os.makedirs("static", exist_ok=True)
os.makedirs("static/audio", exist_ok=True)
os.makedirs("static/tts", exist_ok=True)
os.makedirs("/tmp/uploads", exist_ok=True)

PIPER_MODEL = "static/tts/ar.onnx"


# TTS
async def generate_speech_file(text: str) -> str:
    fname = f"audio_{uuid.uuid4().hex}.wav"
    out_path = os.path.join("static", "audio", fname)

    cmd = ["piper", "--model", PIPER_MODEL, "--output_file", out_path]

    try:
        process = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        await process.communicate(input=text.encode("utf-8"))
    except Exception as e:
        print("PIPER ERROR:", e)
        return None

    return fname


# MEMORY
memory_buffer = []
MAX_MEMORY = 5

def add_memory(role, content, mtype="text"):
    memory_buffer.append({
        "role": role,
        "type": mtype,
        "content": content
    })
    if len(memory_buffer) > MAX_MEMORY:
        memory_buffer.pop(0)


def format_memory():
    text = ""
    for m in memory_buffer:
        if m["type"] == "image":
            text += f"(صورة): {m['content']}\n"
        else:
            text += f"{'المستخدم' if m['role']=='user' else 'المساعد'}: {m['content']}\n"
    return text.strip()


# REQUEST MODEL
class AssistantRequest(BaseModel):
    message: str
    to_email: str | None = None


# MAIN API — STREAMING SSE
@app.post("/api/assistant")
async def assistant_api(req: AssistantRequest):

    user_message = (req.message or "").strip()
    if not user_message:
        raise HTTPException(status_code=400, detail="Message is empty")

    # -------------------------------------------------
    # 1) EMAIL MODE
    # -------------------------------------------------
    if re.search(r"(email|ايميل|ارسل|إرسال)", user_message, re.IGNORECASE):
        if not req.to_email:
            raise HTTPException(
                status_code=400,
                detail="يرجى إدخال البريد المرسل إليه (to_email)"
            )

        ok = send_ai_email(user_message, req.to_email)

        return {
            "mode": "email",
            "to": req.to_email,
            "status": "sent" if ok else "failed"
        }

    # -------------------------------------------------
    # 2) STREAMING MODE — LINE BY LINE
    # -------------------------------------------------
    async def stream():

        
        q: asyncio.Queue = asyncio.Queue()
        producer_exc = {"exc": None}

        # PRODUCER THREAD
        def producer():
            try:
                chat_history = format_memory()
                gen = process_question(user_message, chat_history)

                for token in gen:
                    q.put_nowait(token)
            except Exception as e:
                producer_exc["exc"] = e
            finally:
                q.put_nowait(None)

        threading.Thread(target=producer, daemon=True).start()

        # Open stream
        yield "data: [STREAM_OPEN]\n\n"

        buffer = ""
        full_answer = ""

        splitter = re.compile(r"(.*?[\.!\?؟\n])")

        # ------------------------------------
        # CONSUMER: READ TOKENS → SEND LINES
        # ------------------------------------
        while True:
            token = await q.get()
            if token is None:
                break

            if producer_exc["exc"]:
                yield f"data: ERROR: {str(producer_exc['exc'])}\n\n"
                break

            buffer += token
            full_answer += token

            lines = splitter.findall(buffer)
            for line in lines:
                clean = line.strip()
                if clean:
                    yield f"data: {clean}\n\n"
                buffer = buffer[len(line):]

        # Send leftover
        if buffer.strip():
            yield f"data: {buffer.strip()}\n\n"

        # -------------------------------------------------
        # SAVE MEMORY
        # -------------------------------------------------
        add_memory("user", user_message, "text")
        add_memory("assistant", full_answer, "text")

        # -------------------------------------------------
        # GENERATE TTS AUDIO
        # -------------------------------------------------
        try:
            wav = await generate_speech_file(full_answer)
            audio_url = f"/audio/{wav}" if wav else None
        except:
            audio_url = None

        # Send audio event
        if audio_url:
            yield f"data: [AUDIO]{audio_url}\n\n"

        # End stream
        yield "data: [END]\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")




# IMAGE ANALYSIS
UPLOAD_DIR = "/tmp/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@app.post("/api/analyze_image")
async def image_api(
        file: UploadFile = File(...),
        question: str = Form(...)
    ):
    if not question.strip():
        raise HTTPException(400, "يرجى كتابة السؤال")

    # SAVE FILE
    path = os.path.join(UPLOAD_DIR, file.filename)
    with open(path, "wb") as f:
        f.write(await file.read())

    # PROCESS
    analysis = analyze_medical_image(path, question)
    os.remove(path)
    


    add_memory("user", f"(صورة) {question}", "image")
    add_memory("assistant", analysis, "image")

    # AUDIO
    try:
        wav = await generate_speech_file(analysis)
        audio_url = f"/audio/{wav}" if wav else None
    except:
        audio_url = None

    return {"analysis": analysis, "audio_url": audio_url}


# AUDIO SERVE
@app.get("/audio/{f}")
async def audio_file(f: str):
    path = os.path.join("static", "audio", f)
    if not os.path.exists(path):
        raise HTTPException(404)
    return FileResponse(path, media_type="audio/wav")


# SYSTEM
@app.get("/health")
def health():
    return {"ok": True}


@app.get("/reset_memory")
def reset_memory():
    global memory_buffer
    memory_buffer = []
    return {"status": "memory_cleared"}


@app.on_event("startup")
def warm():
    threading.Thread(target=preload, daemon=True).start()


# FRONTEND
app.mount("/", StaticFiles(directory="static", html=True), name="static")


# RUN LOCAL
if __name__ == "__main__":
    port = 1111
    try:
        webbrowser.open(f"http://localhost:{port}")
    except:
        pass

    uvicorn.run("main:app", host="0.0.0.0", port=port)
