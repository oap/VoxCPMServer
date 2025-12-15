# VoxCPM Local Studio (Mac M4 Optimized)

A high-performance, self-hosted Text-to-Speech (TTS) engine running locally on Apple Silicon. This project wraps the **VoxCPM-1.5B** model in a FastAPI server with a modern web interface, offering unlimited, private, and latency-free voice cloning.

## ⚡️ Key Features

* **Apple Silicon Native:** Runs fully accelerated on the M4 Neural Engine (MPS/Metal).
* **Real-time Streaming:** Audio starts playing immediately via chunked responses.
* **Voice Cloning:** Zero-shot cloning from any 5-second reference WAV file.
* **Robust Engine:** Includes a custom "Nuclear Patch" to bypass broken dependencies (`torchcodec`) common on macOS 15+.
* **Web Interface:** Sleek, dark-mode GUI for easy testing and generation.
* **REST API:** Fully documented endpoints for integration with Chrome Extensions or Home Lab tools.

## 🛠 Prerequisites

* **Hardware:** Mac with Apple Silicon (M1/M2/M3/M4). M4 Pro/Max recommended for fastest inference.
* **OS:** macOS 14 (Sonoma) or newer.
* **System Tools:**
    * Python 3.10+ (Tested on 3.13)
    * FFmpeg (Required for audio processing)

```bash
# Install FFmpeg via Homebrew if you haven't already
brew install ffmpeg
````

## 🚀 Installation

1.  **Clone/Copy the project files.**

2.  **Run the automated installer:**
    This script sets up the Python virtual environment and pulls the nightly PyTorch builds required for M4 support.

    ```bash
    sh install.sh
    ```

    *Alternatively, install manually:*

    ```bash
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    ```

## 🖥️ Usage

### 1\. Start the Server

Run the startup script. This launches the FastAPI server on port 8000.

```bash
sh start.sh
```

*Wait for the log: `✅ Model Ready!`*

### 2\. Web Interface

Open your browser and navigate to:
**http://localhost:8000**

  * **Text:** Type what you want the voice to say.
  * **Reference:** Drag and drop a `.wav` file to clone a voice, or leave empty to use the default server voice.

### 3\. Batch Processing (Command Line)

To generate multiple files at once (e.g., for sticker packs), edit and run the batch script:

```bash
python batch_stickers.py
```

## 🔌 API Documentation

You can trigger voice generation from any device on your network or your Chrome Extension.

**Endpoint:** `POST /generate`

| Parameter | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `text` | String | Yes | The text to speak. |
| `prompt_text` | String | No | The transcript of the reference audio (improves cloning accuracy). |
| `reference_audio`| File | No | A `.wav` file to clone. If omitted, uses server default. |

**Example CURL Request:**

```bash
curl -X POST "http://localhost:8000/generate" \
  -F "text=Hello from the API" \
  -F "prompt_text=This is the reference text" \
  -F "reference_audio=@my_voice.wav" \
  --output result.wav
```

## 📂 Project Structure

```text
VoxCPM-Local/
├── server.py           # Main FastAPI server (Web & API)
├── vox_engine.py       # Core logic + Dependency Patching + GPU handling
├── batch_stickers.py   # Script for bulk audio generation
├── requirements.txt    # Python dependencies (includes Nightly Torch)
├── install.sh          # One-click setup script
├── start.sh            # Server launch script
├── reference.wav       # Default fallback voice
└── static/
    └── index.html      # Frontend Web UI
```

## 🔧 Troubleshooting

**Issue: "Could not load libtorchcodec"**

  * **Fix:** The project uses `vox_engine.py` to automatically monkey-patch the library to use `soundfile` instead. Ensure you are importing `VoxEngine` and not using the raw model directly in new scripts.

**Issue: Generation is slow (CPU mode)**

  * **Fix:** Check the logs for `⚠️ Accelerator: CPU`. Ensure you installed dependencies via `install.sh` or `requirements.txt` which forces `--pre` (nightly) PyTorch builds. Stable PyTorch versions often lack full M4 support.

**Issue: 404 Not Found on Web Page**

  * **Fix:** Ensure the `static/` folder exists and contains `index.html`.

## 📜 License

This is a local wrapper for the open-source VoxCPM model. Ensure you comply with the VoxCPM usage policy regarding voice cloning ethics.

