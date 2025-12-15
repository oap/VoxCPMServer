import io
import os
import time
import soundfile as sf
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

# --- IMPORT YOUR CUSTOM ENGINE ---
from vox_engine import VoxEngine

# Global Instance
tts = VoxEngine()

# --- 1. LIFESPAN (Startup/Shutdown) ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("\n🚀 Starting TTS Server (Clean Architecture)...")
    
    # Measure boot time
    start = time.perf_counter()
    
    # Load the model via the engine
    # (This handles GPU detection and optimizations automatically)
    tts.load_model()
    
    boot_time = time.perf_counter() - start
    print(f"📊 Server Boot Time: {boot_time:.2f}s")
    print("--------------------------------------------------\n")
    
    yield
    print("🛑 Shutting down server...")

# --- 2. FASTAPI SETUP ---
app = FastAPI(title="VoxCPM Studio", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- 3. API ENDPOINT ---
@app.post("/generate")
async def generate_voice(
    text: str = Form(...),
    prompt_text: Optional[str] = Form(None),
    reference_audio: Optional[UploadFile] = File(None)
):
    req_start = time.perf_counter()
    
    # A. Handle File Logic
    if reference_audio:
        ref_path = f"temp_ref_{reference_audio.filename}"
        with open(ref_path, "wb") as buffer:
            buffer.write(await reference_audio.read())
        source_msg = "Uploaded file"
    else:
        ref_path = "reference.wav"
        source_msg = "Default file"

    # B. Handle Text Logic
    final_prompt = prompt_text if prompt_text else "Hello! Hello! This is Nico Speaking. 我是加拿大大厨师。"

    print(f"📨 Request: '{text[:20]}...' (Source: {source_msg})")

    try:
        # C. Generate Audio using the Engine
        # We don't pass an output_file because we want the raw data in memory
        wav_data = tts.generate(
            text=text,
            ref_wav=ref_path,
            ref_text=final_prompt,
            output_file=None, # Don't save to disk, just return data
            cfg=1.5,          # Speed optimization
            seed=42            # New seed parameter for variability
        )

        # D. Process Output for Web Streaming
        memory_file = io.BytesIO()
        sf.write(memory_file, wav_data, 44100, format='WAV')
        memory_file.seek(0)
        
        total_time = time.perf_counter() - req_start
        print(f"   ⏱️ Total Request Time: {total_time:.3f}s")
        print("--------------------------------------------------")

        return StreamingResponse(
            memory_file, 
            media_type="audio/wav",
            headers={
                "Content-Disposition": "attachment; filename=generated.wav",
                "X-Total-Time": f"{total_time:.3f}s"
            }
        )

    except Exception as e:
        print(f"❌ API Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# --- 4. STATIC FILES (Frontend) ---
static_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
if not os.path.exists(static_dir):
    os.makedirs(static_dir)

app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)