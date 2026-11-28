# AutoAnnotate AI

> **Physics Wallah Internship Screening Assignment**  
> Transform static question images and spoken teacher explanations into synchronized, whiteboard-style annotated video lessons.

---

## 📌 Project Overview & Roadmap

AutoAnnotate AI is an educational technology tool engineered to convert teacher whiteboard recordings and educational question images into synchronized, interactive video lessons.

- **Phase 1: Input Interface & Validation Dashboard** (Completed)
- **Phase 2: Local Audio Processing & Speech-to-Text with Faster-Whisper** (Completed)
- **Phase 3: Synchronized Annotation Generation & Video Synthesis** (Upcoming)

---

## 🎯 Phase 2 Implementation Highlights

Phase 2 adds local, zero-budget, high-performance speech-to-text transcription to the existing dashboard:

1. **Faster-Whisper Engine:** Runs speech recognition completely offline on your local machine using the `tiny` model (~75MB).
2. **CPU `int8` Quantization:** Maximizes speed and minimizes RAM consumption on Apple Silicon Mac without requiring paid APIs or GPU hardware.
3. **Safe Audio Ingestion:** Automatically validates incoming files, rejects corrupted or 0-byte files, sanitizes names to prevent path traversal, and safely saves recordings to `uploads/`.
4. **Structured Timestamping:** Breaks speech down into segments with high-precision start and end timestamps (`[start -> end]`) for downstream annotation synchronization.
5. **JSON Export & Dashboard Display:** Presents detected language, audio duration, inference speed, verbatim transcript, timestamped timeline, and a one-click button to download the structured JSON from `outputs/`.
6. **Graceful Error Handling:** PyAV compatibility layer and robust error traps ensure graceful UI feedback if audio is unreadable or malformed.

---

## 📂 Project Architecture

```
AutoAnnotate-AI/
├── .env.example              # Environment variables template for future phases
├── .gitignore                # Git exclusions (virtualenvs, cache, uploads, outputs)
├── README.md                 # Complete project documentation and run instructions
├── requirements.txt          # Python dependencies (Streamlit, Pillow, Faster-Whisper)
├── app.py                    # Main Streamlit dashboard application entrypoint
├── test_audio.wav            # Sample educational explanation audio for instant testing
├── assets/
│   └── style.css             # Modern custom CSS styling
├── modules/
│   ├── __init__.py           # Package marker
│   ├── constants.py          # App branding, paths, and allowed file formats
│   ├── file_handler.py       # Input validation logic and image/audio metadata extractors
│   ├── audio_processor.py    # Safe audio validation and uploads storage
│   ├── transcription.py      # Faster-Whisper STT model loader and JSON serializer
│   └── ui_components.py      # Reusable Streamlit UI components and layout helpers
├── uploads/
│   └── .gitkeep              # Safe storage for uploaded recordings
└── outputs/
    └── .gitkeep              # Storage for generated transcript JSON and future videos
```

### Module Breakdown

| Module | Phase | Responsibility |
| :--- | :--- | :--- |
| `app.py` | 1 & 2 | Main application orchestrator. Coordinates uploaders, previews, transcription execution, and session state. |
| `modules/constants.py` | 1 & 2 | Application constants, Whisper parameters (`tiny`, `int8`, `cpu`), and paths. |
| `modules/file_handler.py` | 1 | Image/audio upload inspection, Pillow dimension extraction, and format checks. |
| `modules/audio_processor.py` | 2 | Sanitization, empty file detection, format validation, and safe chunk-based file writing to `uploads/`. |
| `modules/transcription.py` | 2 | Faster-Whisper loading, PyAV compatibility layer, transcription inference, and JSON serialization to `outputs/`. |
| `modules/ui_components.py` | 1 & 2 | Hero banner, sidebar progress tracker, image/audio preview cards, transcription results card, and timeline view. |
| `assets/style.css` | 1 & 2 | Custom CSS styling for cards, timestamp badges, metrics, and responsive columns. |

---

## 📊 Structured Transcript Output Schema

Transcripts are automatically generated and saved to `outputs/<audio_name>_transcript.json` with the following schema:

```json
{
  "audio_file": "test_audio.wav",
  "language": "en",
  "language_probability": 0.9922,
  "duration_seconds": 4.64,
  "processing_time_seconds": 0.85,
  "model": "tiny",
  "compute_type": "int8",
  "full_text": "Hello, today we are going to solve a mathematics question step by step.",
  "segment_count": 1,
  "segments": [
    {
      "id": 0,
      "start": 0.0,
      "end": 4.64,
      "text": "Hello, today we are going to solve a mathematics question step by step."
    }
  ]
}
```

---

## 🚀 How to Run Locally (macOS / Linux / Windows)

### Step 1: Navigate to the Project

```bash
cd /Users/hemantmahawar/Desktop/AutoAnnotate-AI
```

### Step 2: Activate the Virtual Environment

```bash
source .venv/bin/activate
```

### Step 3: Install Required Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Launch the Streamlit App

```bash
streamlit run app.py
```

Open your browser at **[http://localhost:8501](http://localhost:8501)**.

---

## 🧪 Testing Phase 2 Functionality

1. **Upload Audio File:** Upload an `.mp3`, `.wav`, or `.m4a` file, or check the box to use the included `test_audio.wav`.
2. **Click Transcribe:** Click the **"🚀 Transcribe Speech with Faster-Whisper"** button.
3. **Inspect Output:**
   - Review metrics: Detected Language, Confidence, Audio Duration, and Inference Time.
   - Read the verbatim text in the **Full Transcript** box.
   - Inspect timestamped segments under **Detailed Timestamped Segments**.
   - Click **"📥 Download Transcript JSON"** to inspect or export the structured JSON.
   - Verify that the JSON file is saved inside `outputs/`.

---

## 🔮 Upcoming Phase 3 Roadmap

- Dynamic visual element detection from the question image (text bounding boxes, equations, diagrams).
- Keyword-to-coordinate mapping linking teacher timestamps to visual regions.
- Whiteboard stroke drawing synthesis.
- Audio-video synchronization and final MP4 export.
