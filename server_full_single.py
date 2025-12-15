import io
import time
import os
import torch
import soundfile as sf
import torchaudio
import uvicorn
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager
from typing import Optional

# --- 0. DIAGNOSTICS START ---
script_start_time = time.perf_counter()
print(f"⏱️ Script initiated at {time.strftime('%H:%M:%S')}")

# --- 1. NUCLEAR PATCH SETUP ---
def patched_audio_loader(audio_path):
    try:
        wav, sr = torchaudio.load(audio_path)
        if sr != 16000:
            resampler = torchaudio.transforms.Resample(sr, 16000)
            wav = resampler(wav)
        return wav[0]
    except Exception as e:
        print(f"Error loading audio: {e}")
        raise e

import voxcpm.utils
if hasattr(voxcpm.utils, "load_with_torchcodec"):
    setattr(voxcpm.utils, "load_with_torchcodec", patched_audio_loader)

from voxcpm import VoxCPM

tts_model = None

# --- 2. LIFESPAN MANAGER ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    global tts_model
    print("\n🚀 Starting TTS Server on Mac Mini M4...")
    
    load_start = time.perf_counter()
    
    if torch.backends.mps.is_available():
        device = "mps"
        print("✅ Accelerator: Metal Performance Shaders (MPS)")
    else:
        device = "cpu"
        print("⚠️ Accelerator: CPU (Slower)")

    print("⏳ Loading VoxCPM Model...")
    try:
        # FIX: Load NORMALLY first (don't pass enable_denoiser here to avoid collision)
        model = VoxCPM.from_pretrained("openbmb/VoxCPM1.5")
        
        # --- OPTIMIZATION: DISABLE DENOISER MANUALLY ---
        print("⚙️  Applying Speed Optimization: Disabling CPU Denoiser...")
        if hasattr(model, 'enable_denoiser'):
            model.enable_denoiser = False
        
        # Double check config just in case
        if hasattr(model, 'config') and hasattr(model.config, 'enable_denoiser'):
            model.config.enable_denoiser = False
        # -----------------------------------------------

        if hasattr(model, 'model'):
            model.model.to(device)
        elif hasattr(model, 'llm'):
            model.llm.to(device)
            
        tts_model = model
        
        load_end = time.perf_counter()
        print(f"✅ Model Ready!")
        print(f"📊 Boot Time: {(load_end - script_start_time):.2f}s (Load: {(load_end - load_start):.2f}s)")
        print("--------------------------------------------------\n")
        
    except Exception as e:
        print(f"❌ Critical Error loading model: {e}")
    
    yield
    print("🛑 Shutting down server...")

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
    
    global tts_model
    if not tts_model:
        raise HTTPException(status_code=500, detail="Model not loaded")

    # 1. Handle Reference
    if reference_audio:
        ref_path = f"temp_ref_{reference_audio.filename}"
        with open(ref_path, "wb") as buffer:
            buffer.write(await reference_audio.read())
        source_msg = "Uploaded file"
    else:
        ref_path = "reference.wav"
        source_msg = "Default file"

    print(f"📨 Request: '{text[:20]}...' (Source: {source_msg})")

    # 2. Handle Text
    if prompt_text:
        final_prompt_text = prompt_text
    else:
        final_prompt_text = "Hello! Hello! This is Nico Speaking. 我是加拿大大厨师。"

    try:
        inference_start = time.perf_counter()
        
        wav = tts_model.generate(
            text=text,
            prompt_wav_path=ref_path,
            prompt_text=final_prompt_text,
            cfg_value=2.0
        )
        
        inference_time = time.perf_counter() - inference_start

        if isinstance(wav, torch.Tensor):
            wav = wav.cpu().numpy()

        memory_file = io.BytesIO()
        sf.write(memory_file, wav, 44100, format='WAV')
        memory_file.seek(0)
        
        total_time = time.perf_counter() - req_start
        
        # Log success and timings
        print(f"   ⚡ Inference: {inference_time:.3f}s | Total: {total_time:.3f}s")
        print("--------------------------------------------------")

        return StreamingResponse(
            memory_file, 
            media_type="audio/wav",
            headers={
                "Content-Disposition": "attachment; filename=generated.wav",
                "X-Inference-Time": f"{inference_time:.3f}s",
                "X-Total-Time": f"{total_time:.3f}s"
            }
        )

    except Exception as e:
        print(f"❌ Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# --- 4. STATIC MOUNT ---
static_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
if not os.path.exists(static_dir):
    os.makedirs(static_dir)
app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)