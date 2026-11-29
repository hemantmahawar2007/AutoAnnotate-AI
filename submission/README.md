# AutoAnnotate AI – Mathematics Edition

> **Physics Wallah (PW) Internship Screening Assignment**  
> **⚠️ ONLY FOR MATHEMATICS**  
> *An Audio-Synchronized Automatic Annotation System for Mathematics.*  
> 
> Upload a mathematics question image and teacher explanation audio to automatically generate a synchronized teaching video with equations, mathematical steps, highlights, diagrams and annotations.

---

## 📌 1. Project Overview & Objective

In digital education, teachers frequently explain textbook or assignment questions using spoken explanations. Converting these explanations into engaging, animated whiteboard video lessons typically requires manual video editing, motion graphics, or expensive commercial screen-recording tools.

**AutoAnnotate AI** solves this problem by providing an automated, intelligent, and zero-budget pipeline that:
1. Ingests a static image containing an educational problem or diagram (e.g., a geometry problem).
2. Ingests an audio recording of a teacher speaking the step-by-step solution.
3. Transcribes the speech locally with millisecond-accurate timestamps using **Faster-Whisper**.
4. Analyzes the question image using **OpenCV** geometric vision and **Tesseract OCR**.
5. Performs mathematical cross-modal reasoning to verify consistency between spoken explanation, visual diagram, and algebraic calculations.
6. Synthesizes a high-definition (1600 × 900 @ 24 FPS) video where whiteboard annotations (pulsating highlights, side badges, step-by-step equation reveals, and live subtitles) appear in exact synchronization with the teacher's voiceover.
7. Guarantees **zero visual obstruction** of the original question statement and diagram elements.

---

## 🎯 2. Problem Statement

Educators and students need a system capable of bridging the gap between static print/digital media and dynamic video instruction:
- **Challenge 1 (Multimodal Alignment):** Spoken explanations refer to visual elements ("perpendicular sides are three and four", "hypotenuse is x"). The system must detect visual elements in the image and pair them with exact speech segments.
- **Challenge 2 (Zero Cloud / Zero Budget Constraint):** No paid third-party APIs (OpenAI Whisper API, GPT-4V, cloud speech engines) may be used. Everything must run 100% locally on standard consumer hardware (Apple Silicon Mac / CPU).
- **Challenge 3 (Spatial Layout & Legibility):** Automated visual overlays must never obscure or clutter the original question text, question instructions, or existing diagram numbers.
- **Challenge 4 (Audio-Visual Synchronization):** Annotations, mathematical equations, and subtitle callouts must appear progressively and remain strictly in sync with the spoken audio timeline.

---

## 🏛️ 3. System Architecture & Data Flow

AutoAnnotate AI follows a decoupled, 5-phase modular pipeline:

```mermaid
flowchart TD
    subgraph Inputs["1. Multimodal Inputs"]
        IMG["Static Question Image\n(sample_question.png)"]
        AUD["Teacher Voiceover\n(explanation.wav)"]
    end

    subgraph Phase2["2. Speech Processing (STT)"]
        WHP["Faster-Whisper Engine\n(tiny model, int8 CPU)"]
        TRANS["Timestamped Segments JSON\n(explanation_transcript.json)"]
    end

    subgraph Phase3["3. Computer Vision & Pedagogical Reasoning"]
        OCR["Tesseract 5.5 OCR\n(Bilateral + Otsu + Upscaling)"]
        CV["OpenCV Geometric Vision\n(Polygon Approximation & Corner ROI)"]
        REASON["Cross-Modal Mathematical Reasoner\n(Theorem Derivation & Consistency Scoring)"]
        ANALYSIS["Structured Analysis JSON\n(question_analysis.json)"]
    end

    subgraph Phase4["4. Whiteboard Synthesis & Video Encoding"]
        TIMELINE["Speech-Action Timeline\n(10 Synchronized Events)"]
        RENDER["Frame Compositor\n(Zero-Overlap Spatial Engine @ 24 FPS)"]
        FFMPEG["FFmpeg High-Performance Subprocess\n(In-Memory BGR24 Pipe -> H.264 / AAC)"]
        MP4["Annotated Video Lesson\n(outputs/annotated_video.mp4)"]
    end

    subgraph Phase5["5. Interactive UI & QA"]
        DASH["Streamlit Dashboard\n(Previews, Validation, Players & Exports)"]
        TESTS["Automated QA Test Suite\n(8/8 Component Verification)"]
    end

    IMG --> OCR
    IMG --> CV
    AUD --> WHP
    WHP --> TRANS
    OCR --> REASON
    CV --> REASON
    TRANS --> REASON
    REASON --> ANALYSIS
    TRANS --> TIMELINE
    ANALYSIS --> TIMELINE
    TIMELINE --> RENDER
    IMG --> RENDER
    RENDER -->|Raw BGR24 Frames via stdin| FFMPEG
    AUD -->|Synchronized Audio Stream| FFMPEG
    FFMPEG --> MP4
    MP4 --> DASH
    DASH -.-> TESTS
```

For the complete technical breakdown and collision map, see [PROJECT_ARCHITECTURE.md](file:///Users/hemantmahawar/Desktop/AutoAnnotate-AI/PROJECT_ARCHITECTURE.md).

---

## 💻 4. Technology Stack

| Layer | Technology | Version | Purpose & Rationale |
|:---|:---|:---|:---|
| **Frontend UI** | Streamlit | `>= 1.30.0` | Modern, responsive reactive web dashboard for file uploads, video playback, and metrics. |
| **Speech-to-Text** | Faster-Whisper | `>= 1.0.0` | CTranslate2-accelerated local Whisper (`tiny` int8). Transcribes 37.7s audio in ~1.5s on CPU. |
| **Audio Processing** | PyAV / Wave | Standard / PyAV | High-fidelity audio metadata inspection, duration calculation, and chunked validation. |
| **Image Processing** | Pillow (PIL) | `>= 10.0.0` | TrueType font rendering, anti-aliased drawing, and high-resolution composite canvas operations. |
| **Computer Vision** | OpenCV Headless | `>= 4.8.0` | Contour detection, polygon approximation, right-angle marker ROI detection, and BGR matrix operations. |
| **Local OCR** | Tesseract OCR | `>= 5.5.0` | Zero-cost optical character recognition for question statements, numerical values, and labels. |
| **Video Encoding** | FFmpeg CLI | `>= 6.0` (v9.0.2 tested) | High-performance sub-second raw video pipe encoding H.264 video with AAC audio muxing. |
| **Numerical Computing**| NumPy | `>= 1.24.0` | Fast vector operations, pixel grid transformations, and polygon bounding calculations. |
| **Environment Config** | Python-Dotenv | `>= 1.0.0` | Isolated application configuration and path management. |

---

## 🛠️ 5. Installation Instructions for macOS (Apple Silicon / Intel)

### Step 1: Install System Dependencies
AutoAnnotate AI requires `ffmpeg` for video encoding and `tesseract` for local OCR. Install them via [Homebrew](https://brew.sh/):

```bash
brew update
brew install ffmpeg tesseract
```

Verify installations:
```bash
ffmpeg -version
tesseract --version
```

### Step 2: Clone or Navigate to the Repository
```bash
cd /Users/hemantmahawar/Desktop/AutoAnnotate-AI
```

### Step 3: Create and Activate Python Virtual Environment
Python 3.10 to 3.14 is supported.
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 4: Install Python Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 🚀 6. Commands to Run the Application & Tests

### Launch the Streamlit Dashboard
```bash
streamlit run app.py
```
Open your web browser at **[http://localhost:8501](http://localhost:8501)**.

### Run the Complete Automated QA Test Suite
The project includes an exhaustive, automated regression and quality assurance suite covering all 8 pipeline components:
```bash
python tests/test_qa_pipeline.py
```
Expected output:
```
======================================================================
  ALL 8/8 QA TESTS EXECUTED AND PASSED SUCCESSFULLY!
======================================================================
```

---

## 🔄 7. Complete End-to-End Workflow

```
[Question Image] + [Teacher Audio]
               │
               ▼
┌────────────────────────────────────────┐
│  Phase 1: Input Ingestion & Validation  │
│  - Filename sanitization               │
│  - Image resolution & mode check       │
│  - Audio format & header verification  │
└──────────────────┬─────────────────────┘
                   │
                   ▼
┌────────────────────────────────────────┐
│  Phase 2: Faster-Whisper Transcription │
│  - Quantized int8 CPU execution        │
│  - Millisecond segment timestamps      │
│  - Export: explanation_transcript.json │
└──────────────────┬─────────────────────┘
                   │
                   ▼
┌────────────────────────────────────────┐
│  Phase 3: Vision, OCR & Math Reasoning │
│  - Grayscale + Bilateral + Otsu OCR    │
│  - Contour polygon approximation       │
│  - Right-angle marker detection        │
│  - Explicit 3-way value separation     │
│  - Export: question_analysis.json      │
└──────────────────┬─────────────────────┘
                   │
                   ▼
┌────────────────────────────────────────┐
│  Phase 4: Whiteboard Video Synthesis   │
│  - Dynamic speech-action timeline      │
│  - Zero-overlap spatial quadrant layout│
│  - Real-time in-memory FFmpeg pipe     │
│  - Export: outputs/annotated_video.mp4 │
└──────────────────┬─────────────────────┘
                   │
                   ▼
┌────────────────────────────────────────┐
│  Phase 5: Interactive Video Review     │
│  - In-browser playback & timeline      │
│  - Technical specs (FPS, CRF, bitrate) │
│  - One-click MP4 & JSON downloads      │
└────────────────────────────────────────┘
```

---

## 📦 8. Module-Wise Code Explanation

| File Path | Core Responsibilities & Technical Implementation |
|:---|:---|
| [app.py](file:///Users/hemantmahawar/Desktop/AutoAnnotate-AI/app.py) | **Main Dashboard Orchestrator:** Manages Streamlit session state, file upload widgets, sample loaders, reactive pipeline progression, phase buttons, video playback, and download handlers. |
| [modules/constants.py](file:///Users/hemantmahawar/Desktop/AutoAnnotate-AI/modules/constants.py) | **Configuration & Constants:** Central repository of allowed image/audio MIME types, default dimensions (`1600 × 900`), video parameters (`24 FPS`, `CRF 18`), directory paths, and color palettes. |
| [modules/file_handler.py](file:///Users/hemantmahawar/Desktop/AutoAnnotate-AI/modules/file_handler.py) | **File Validation & Metadata:** Inspects uploaded image dimensions, verifies byte integrity, and ensures inputs comply with system boundaries. |
| [modules/audio_processor.py](file:///Users/hemantmahawar/Desktop/AutoAnnotate-AI/modules/audio_processor.py) | **Audio Storage & Sanitization:** Implements regex-based filename sanitization (`sanitize_filename()`), safe chunk-based disk writes, format checking (`WAV`, `MP3`, `M4A`), and audio duration extraction. |
| [modules/transcription.py](file:///Users/hemantmahawar/Desktop/AutoAnnotate-AI/modules/transcription.py) | **Speech-to-Text Engine:** Wraps `faster-whisper.WhisperModel` with `int8` quantization. Includes a compatibility monkey-patch for `av.open` to handle modern PyAV keyword differences, returning structured segment JSON. |
| [modules/image_analysis.py](file:///Users/hemantmahawar/Desktop/AutoAnnotate-AI/modules/image_analysis.py) | **Vision & OCR Pipeline:** Uses OpenCV contour approximation (`safe_find_contours()`) to detect right-angled triangles, calculates Euclidean pixel side lengths, detects right-angle markers in corner ROIs, and applies Otsu-thresholded Tesseract OCR. |
| [modules/transcript_understanding.py](file:///Users/hemantmahawar/Desktop/AutoAnnotate-AI/modules/transcript_understanding.py) | **Pedagogical Reasoning:** Implements explicit 3-way value separation (`image_detected`, `transcript_derived`, `mathematically_calculated`), verifies the Pythagorean theorem, and computes a penalty-adjusted cross-modal consistency score. |
| [modules/video_generator.py](file:///Users/hemantmahawar/Desktop/AutoAnnotate-AI/modules/video_generator.py) | **Whiteboard Compositor & Video Pipe:** Constructs a 10-stage speech-action timeline. Implements a dedicated Upper-Right Solution Card with 0% overlap on question text, draws pulsating triangle glows and side badges, renders live subtitles, and pipes raw BGR24 frames directly into an FFmpeg subprocess. |
| [modules/ui_components.py](file:///Users/hemantmahawar/Desktop/AutoAnnotate-AI/modules/ui_components.py) | **Presentation Helpers:** Renders modern Streamlit UI elements, including styled metric cards, step-by-step progress steppers, warnings, and error callouts. |
| [tests/test_qa_pipeline.py](file:///Users/hemantmahawar/Desktop/AutoAnnotate-AI/tests/test_qa_pipeline.py) | **Automated QA Test Suite:** Executes 8 automated regression tests verifying image validation, audio handling, Whisper STT, OCR, mathematical reasoning, timeline events, frame layout collision prevention, and FFmpeg decode playability. |

---

## 📐 9. Visual Layout & Spatial Collision Prevention

In earlier iterations, visual overlays occasionally overlapped the original problem statement text. Phase 4 and Phase 5 resolved this by establishing a **Zero-Overlap Calibrated Spatial Architecture**:

```
+----------------------------------------------------------------------------------+
|  AutoAnnotate AI Canvas (1600 x 900)                                             |
|                                                                                  |
|  [ZONE 1: QUESTION STATEMENT]                 [ZONE 4: TEACHER SOLUTION CARD]    |
|  "In the right-angled triangle shown below,    ┌───────────────────────────────┐  |
|   the two perpendicular sides are 3 cm and 4c. │ Step 1: x² = 3² + 4²          │  |
|   Find the length of the hypotenuse x."        │ Step 2: 3² = 9, 4² = 16       │  |
|                                               │ Step 3: x² = 9 + 16 = 25      │  |
|  [ZONE 2: PROMPT INSTRUCTIONS]                │ Step 4: x = √25 = 5 cm        │  |
|  "Show all steps clearly.                     │ ★ FINAL ANSWER: x = 5 cm ★    │  |
|   Use Pythagoras Theorem: a² + b² = c²"       └───────────────────────────────┘  |
|                                                                                  |
|                                               [ZONE 3: GEOMETRIC DIAGRAM]        |
|                                                        |\                        |
|                                                        | \  Hypotenuse = x       |
|                                               a = 3 cm |  \                      |
|                                                        |   \                     |
|                                                        |____\                    |
|                                                        b = 4 cm                  |
|                                                                                  |
|  [ZONE 5: EDUCATOR SUBTITLE & PROGRESS BAR]                                      |
|  "Today we are going to solve a question using the Pythagoras theorem..."        |
+----------------------------------------------------------------------------------+
```

### Calibrated Spatial Coordinate Bounds:
- **Zone 1 (Question Statement):** `x: 120..880, y: 270..510` (100% unobstructed)
- **Zone 2 (Working Instructions):** `x: 120..600, y: 580..690` (100% unobstructed)
- **Zone 3 (Geometric Diagram):** `x: 850..1350, y: 410..780` (Triangle glow + badges)
- **Zone 4 (Teacher Solution Card):** `x: 905..1515, y: 242..404` (Upper-right quadrant, above triangle)
- **Zone 5 (Teacher Subtitles & Progress):** `x: 0..1600, y: 835..900` (Bottom margin)

**Result:** Verified **0% bounding box collision** between teacher solution steps, question statements, and diagram numbers.

---

## 🔬 10. Quality Assurance & Test Verification Summary

The automated QA suite (`tests/test_qa_pipeline.py`) validates the entire pipeline on every build:

```
[TEST 1/8] Image Handling & Metadata Extraction:
  ✓ Validated 1600x900 PNG, verified safe persistence in uploads/
[TEST 2/8] Audio Validation & Chunked Persistence:
  ✓ Sanitized filename, validated 37.7s WAV audio, verified safe persistence
[TEST 3/8] Faster-Whisper Speech-to-Text:
  ✓ Transcribed duration 37.71s across 10 segments with timestamps
[TEST 4/8] Tesseract OCR & OpenCV Vision:
  ✓ Detected right-angled triangle (95.0% confidence, marker = True)
[TEST 5/8] Mathematical Reasoning:
  ✓ Exact solution: x = 5 cm, consistency score: 96%
[TEST 6/8] Timeline Event Synchronization:
  ✓ Generated 10 chronological synchronized speech-action events
[TEST 7/8] Frame Compositor & Collision Detection:
  ✓ Checked 9 timepoints (0.0s to 36.0s); verified 0 collisions across all text zones
[TEST 8/8] FFmpeg MP4 Encoding & Decode Playability:
  ✓ H.264 1600x900 @ 24 FPS, AAC audio, duration 37.67s, size 0.83 MB
  ✓ Full decode test passed with 0 corruptions or dropped frames
```

---

## ⚠️ 11. Limitations & Assumptions

1. **Geometry Diagram Assumptions:**
   - The current geometric detection logic is tuned for 2D polygonal shapes (specifically right-angled triangles with perpendicular legs parallel to image axes). Complex non-polygonal curves, 3D projections, or hand-sketched freeform shapes may require higher-order convolutional feature extractors.
2. **OCR Engine Limitations:**
   - Tesseract OCR relies on contrast and font clarity. In low-resolution or handwritten images, characters such as `4 cm` may be partially parsed as `4c`. AutoAnnotate AI includes an automated contextual regex post-processor to recover units from context, reporting uncertain detections transparently rather than silently failing.
3. **Single Speaker Audio:**
   - The STT pipeline assumes a single primary educator's voice. Multi-speaker crosstalk or high background noise environments may require diarization preprocessing.
4. **Resolution Target:**
   - The video synthesis canvas is standardized at `1600 × 900` (16:9 HD) to balance high legibility on desktop/mobile screens with fast CPU rendering throughput.

---

## 📁 12. Deliverables & Submission Contents

The submission bundle (`submission/`) contains:
- `app.py`: Streamlit frontend dashboard application.
- `requirements.txt`: Python package specifications.
- `README.md`: This comprehensive documentation guide.
- `PROJECT_ARCHITECTURE.md`: Complete architectural specification and Mermaid diagrams.
- `sample_question.png`: Input question image (Pythagoras 3-4-x problem).
- `explanation.wav`: Input teacher voiceover recording (37.7 seconds).
- `explanation.txt`: Ground truth teacher transcript reference.
- `modules/`: All 8 modular Python subsystems.
- `tests/`: Automated QA pipeline test suite (`test_qa_pipeline.py`).
- `outputs/annotated_video.mp4`: Final synthesized 24 FPS H.264/AAC video lesson.
- `outputs/explanation_transcript.json`: Faster-Whisper timestamped transcript.
- `outputs/question_analysis.json`: Multimodal vision, OCR, and reasoning output.
