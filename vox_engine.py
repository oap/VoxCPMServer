import time
import torch
import torchaudio
import soundfile as sf
import voxcpm.utils
from voxcpm import VoxCPM

# --- 1. THE NUCLEAR PATCH (Runs automatically on import) ---
print("🔧 Initializing VoxEngine: Applying audio loader patch...")

def patched_audio_loader(audio_path):
    """Forces usage of soundfile/torchaudio instead of torchcodec"""
    try:
        wav, sr = torchaudio.load(audio_path)
        if sr != 16000:
            resampler = torchaudio.transforms.Resample(sr, 16000)
            wav = resampler(wav)
        return wav[0]
    except Exception as e:
        print(f"❌ Error loading audio file {audio_path}: {e}")
        raise e

# Apply patch immediately
if hasattr(voxcpm.utils, "load_with_torchcodec"):
    setattr(voxcpm.utils, "load_with_torchcodec", patched_audio_loader)

# --- 2. THE ENGINE CLASS ---
class VoxEngine:
    def __init__(self, use_gpu=True):
        self.model = None
        self.device = "cpu"
        
        # Detect Apple Silicon
        if use_gpu and torch.backends.mps.is_available():
            self.device = "mps"
            print("🚀 Device: Apple Silicon (MPS)")
        else:
            print("⚠️ Device: CPU (Slower)")

    def load_model(self):
        """Loads model and applies speed optimizations"""
        if self.model:
            return # Already loaded

        print("⏳ Loading VoxCPM Model...")
        start_time = time.perf_counter()
        
        try:
            # Load basic model
            self.model = VoxCPM.from_pretrained("openbmb/VoxCPM1.5")
            
            # OPTIMIZATION: Disable CPU Denoiser
            if hasattr(self.model, 'enable_denoiser'):
                self.model.enable_denoiser = False
            if hasattr(self.model, 'config'):
                self.model.config.enable_denoiser = False
            
            # Move to GPU
            if hasattr(self.model, 'model'):
                self.model.model.to(self.device)
            elif hasattr(self.model, 'llm'):
                self.model.llm.to(self.device)

            duration = time.perf_counter() - start_time
            print(f"✅ Model Loaded in {duration:.2f}s")
            
        except Exception as e:
            print(f"❌ Critical Error loading model: {e}")
            raise e

    def generate(self, text, ref_wav, ref_text, output_file=None, cfg=1.5, seed=None):
        """
        Generates audio and optionally saves it.
        Returns: Numpy array of audio data.
        """
        if not self.model:
            self.load_model()
            
        print(f"🎙️ Generating: '{text[:20]}...'")
        start = time.perf_counter()
        
        wav = self.model.generate(
            text=text,
            prompt_wav_path=ref_wav,
            prompt_text=ref_text,
            cfg_value=cfg
        )
        
        # Convert to Numpy
        if isinstance(wav, torch.Tensor):
            wav = wav.cpu().numpy()
            
        # Optional: Save to disk
        if output_file:
            sf.write(output_file, wav, 44100)
            duration = time.perf_counter() - start
            print(f"   💾 Saved to {output_file} ({duration:.2f}s)")
            
        return wav