# AutoAnnotate AI

> **Physics Wallah Internship Screening Assignment**  
> Transform static question images and spoken teacher explanations into synchronized, whiteboard-style annotated video lessons.

---

## 📌 Phase 1 Overview

This repository currently implements **Phase 1: Input Interface & Validation Dashboard**.

Phase 1 establishes a modular, beginner-friendly Streamlit web application that accepts question images and audio recordings, validates inputs, and presents rich previews with audio playback and metadata inspection.

### Key Phase 1 Features

- **Modern Dashboard UI:** Clean, responsive, and intuitive interface with a custom educational theme.
- **Image Uploader:** Accepts static educational content in `PNG`, `JPG`, and `JPEG` formats with instant preview and resolution/format metadata.
- **Audio Uploader:** Accepts spoken teacher explanations in `MP3`, `WAV`, and `M4A` formats with native in-browser audio playback controls, filename, MIME type, and file size inspection.
- **Input Validation:** Real-time validation badges clearly informing the user if either or both files are missing.
- **Upcoming Pipeline Indicator:** Clearly marked, disabled "Generate Annotated Video" button setting the foundation for Phase 2 (AI synchronization) and Phase 3 (video rendering).

---

## 📂 Project Architecture

```
AutoAnnotate-AI/
├── .env.example              # Environment variables template for future phases
├── .gitignore                # Git exclusions (virtualenvs, cache, uploads, outputs)
├── README.md                 # Complete project documentation and run instructions
├── requirements.txt          # Python dependencies (Streamlit, Pillow, python-dotenv)
├── app.py                    # Main Streamlit dashboard application entrypoint
├── assets/
│   └── style.css             # Modern custom CSS styling
├── modules/
│   ├── __init__.py           # Package marker
│   ├── constants.py          # App branding, paths, and allowed file formats
│   ├── file_handler.py       # Validation logic and image/audio metadata extractors
│   └── ui_components.py      # Reusable Streamlit UI components and layout helpers
├── uploads/
│   └── .gitkeep              # Directory for incoming uploads (ignored by git)
└── outputs/
    └── .gitkeep              # Directory for generated videos (ignored by git)
```

### Module Descriptions

| File / Folder | Purpose |
| :--- | :--- |
| `app.py` | Main application script. Sets up page configuration, arranges upload columns, displays previews, and triggers validation. |
| `modules/constants.py` | Holds project constants, allowed file types (`PNG`, `JPG`, `JPEG`, `MP3`, `WAV`, `M4A`), MIME types, and default directories. |
| `modules/file_handler.py` | Validates file presence, extracts image dimensions and formats via `Pillow`, and parses audio metadata. |
| `modules/ui_components.py` | Renders the hero header, sidebar pipeline progress, preview cards, audio player, validation banners, and upcoming phase card. |
| `assets/style.css` | Custom styles for badges, dark-mode friendly hero banner, metadata pills, and responsive layout. |
| `uploads/` | Working directory where uploaded questions and audio are stored during processing. |
| `outputs/` | Working directory where exported videos will be saved in Phase 3. |

---

## 🚀 How to Run Locally (macOS / Linux / Windows)

### Prerequisites

- **Python 3.9+** (Tested on Python 3.10 – 3.14 on macOS)
- Standard terminal / command prompt

### Step 1: Clone or Navigate to the Project

```bash
cd /Users/hemantmahawar/Desktop/AutoAnnotate-AI
```

### Step 2: Create and Activate a Virtual Environment

```bash
# Create a virtual environment
python3 -m venv .venv

# Activate the virtual environment on macOS/Linux:
source .venv/bin/activate

# (On Windows PowerShell, use: .venv\Scripts\Activate.ps1)
```

### Step 3: Install Required Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Launch the Streamlit App

```bash
streamlit run app.py
```

Streamlit will start a local development server and automatically open the application in your default browser at:
```
http://localhost:8501
```

---

## 🧪 Testing Phase 1 Functionality

To verify Phase 1:
1. **Empty State:** Open the app; notice the status banner shows an informative message stating both files are required, and the sidebar shows `Pending` for both inputs.
2. **Upload Question Image:** Drag and drop or browse for a `.png`, `.jpg`, or `.jpeg` file. The image preview and metadata (format, dimensions, size) render immediately, and the status updates to request audio.
3. **Upload Teacher Audio:** Upload an `.mp3`, `.wav`, or `.m4a` file. The audio player appears with play/pause/scrub controls, format, filename, and file size.
4. **Validation Success:** With both files uploaded, the status banner switches to a green success badge indicating readiness for Phase 2.
5. **Phase 2 Preview:** Notice the disabled "Generate Annotated Video (Phase 2 & 3)" button with explanatory tooltip and roadmap description.

---

## 🔮 Upcoming Phases (Roadmap)

- **Phase 2 (AI Speech & Annotation Sync):**
  - Audio transcription with Whisper.
  - LLM-powered pedagogical step extraction (formulas, keywords, arrows).
  - Timestamp synchronization between spoken words and visual coordinates.
- **Phase 3 (Whiteboard Animation & Video Export):**
  - Dynamic teacher handwriting stroke generation.
  - Video composition and rendering with OpenCV / MoviePy.
  - MP4 video download and preview.

---

## 🛡️ Best Practices & Architecture Highlights

- **Zero Paid Dependencies:** No paid API keys or external services are needed for Phase 1.
- **Secure File Handling:** Files are inspected in memory with safe metadata extraction and input sanitization.
- **Clean Separation of Concerns:** Business logic (`file_handler.py`), presentation logic (`ui_components.py`), and constants (`constants.py`) are strictly decoupled.
