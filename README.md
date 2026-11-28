# AutoAnnotate AI

> **Physics Wallah Internship Screening Assignment**  
> Transform static question images and spoken teacher explanations into synchronized, whiteboard-style annotated video lessons.

---

## 📌 Project Overview & Roadmap

AutoAnnotate AI is an educational technology tool engineered to convert teacher whiteboard recordings and educational question images into synchronized, interactive video lessons.

- **Phase 1: Input Interface & Validation Dashboard** (Completed)
- **Phase 2: Local Audio Processing & Speech-to-Text with Faster-Whisper** (Completed)
- **Phase 3: Question Image Analysis & Transcript Understanding** (Completed)
- **Phase 4: Synchronized Whiteboard Annotation & Video Synthesis** (Upcoming)

---

## 🎯 Phase 3 Implementation Highlights

Phase 3 introduces zero-budget, local computer vision, OCR, and pedagogical transcript reasoning:

1. **Local Optical Character Recognition (OCR):**
   - Uses **Tesseract 5.5** (via `pytesseract`) to extract visible text directly from the question image.
   - Parses question statements, numerical values (`3 cm`, `4 cm`), units, and algebraic symbols (`x`).
2. **Geometric Diagram Understanding:**
   - Uses **OpenCV** contour approximation and geometry checks to detect right-angled triangles.
   - Calculates Euclidean pixel dimensions, confirms the Pythagorean ratio (~$0.75 : 1.0 : 1.25$ corresponding to a 3-4-5 triangle), and detects right-angle corner markers.
   - Maps OCR text bounding boxes to perpendicular sides and the hypotenuse.
3. **Cross-Modal Transcript Integration & Reasoning:**
   - Ingests the Phase 2 transcript JSON (`outputs/explanation_transcript.json`).
   - Extracts mathematical concepts (*Pythagoras Theorem*, *Right-angled Triangle*, *Hypotenuse*), formulas ($x^2 = 3^2 + 4^2$, $x = \sqrt{25} = 5\text{ cm}$), and expected answers.
   - Performs automated cross-verification between image elements and teacher speech, reporting consistency and warnings without silent mutations.
4. **Structured JSON Output:**
   - Automatically compiles and saves the complete analysis to `outputs/question_analysis.json`.
5. **Interactive Streamlit Dashboard:**
   - One-click **"🔍 Analyze Question Image & Understand Transcript"** button.
   - Tabbed viewer displaying Extracted Question OCR, Geometric Diagram Geometry, Transcript Comparison & Verification, and Structured JSON.
   - One-click **"📥 Download question_analysis.json"** button.

---

## 📂 Project Architecture

```
AutoAnnotate-AI/
├── .env.example              # Environment variables template for future phases
├── .gitignore                # Git exclusions (virtualenvs, cache, uploads, outputs)
├── README.md                 # Complete project documentation and run instructions
├── requirements.txt          # Python dependencies (Streamlit, Pillow, Faster-Whisper, OpenCV, PyTesseract)
├── app.py                    # Main Streamlit dashboard orchestrator
├── sample_question.png       # Sample Pythagoras 3-4-x question image
├── explanation.wav           # Sample teacher explanation audio recording
├── explanation.txt           # Reference transcript text
├── test_audio.wav            # Secondary sample audio
├── assets/
│   └── style.css             # Modern custom CSS styling
├── modules/
│   ├── __init__.py           # Package marker
│   ├── constants.py          # App branding, paths, and allowed file formats
│   ├── file_handler.py       # Input validation logic and image/audio metadata extractors
│   ├── audio_processor.py    # Safe audio validation and chunk-based uploads storage
│   ├── transcription.py      # Faster-Whisper STT model loader and JSON serializer
│   ├── image_analysis.py     # OpenCV contour analysis and Tesseract OCR engine
│   ├── transcript_understanding.py # Math reasoning and cross-modal consistency analyzer
│   └── ui_components.py      # Reusable Streamlit UI components and layout helpers
├── uploads/
│   └── .gitkeep              # Safe storage for uploaded recordings
└── outputs/
    ├── explanation_transcript.json # Phase 2 generated transcript
    ├── question_analysis.json      # Phase 3 generated analysis JSON
    └── .gitkeep              # Storage for generated outputs
```

---

## 📊 Structured Analysis Output Schema (`outputs/question_analysis.json`)

```json
{
  "source_image": "sample_question.png",
  "extracted_question_text": "In the right-angled triangle shown below, the two perpendicular sides are 3 cm and 4cm. Find the length of the hypotenuse x.",
  "detected_diagram": {
    "shape": "Right-angled triangle",
    "confidence": 0.95,
    "vertices": [[935, 422], [936, 685], [1285, 684]],
    "has_right_angle_marker": true,
    "side_lengths_pixel": [263.0, 349.0, 437.0],
    "pixel_ratio_approximation": "0.75 : 1.0 : 1.25"
  },
  "detected_labels": {
    "perpendicular_sides": ["3 cm", "4 cm"],
    "hypotenuse": "x cm",
    "right_angle_marker_detected": true
  },
  "numerical_values": {
    "image_detected": [
      {"value": 3.0, "unit": "cm", "role": "perpendicular side (vertical height)", "source": "image_diagram", "confidence": 0.95},
      {"value": 4.0, "unit": "cm", "role": "perpendicular side (horizontal base)", "source": "image_diagram", "confidence": 0.85, "uncertainty_note": "Token '4c' in problem line, '4 cm' on diagram base."}
    ],
    "transcript_derived": [
      {"value": 3.0, "unit": "cm", "role": "perpendicular side (spoken)", "context": "perpendicular sides are three centimeters"},
      {"value": 4.0, "unit": "cm", "role": "perpendicular side (spoken)", "context": "and four centimeters"},
      {"value": 9.0, "unit": "none", "role": "square of side 3 (spoken)", "context": "three square is nine"},
      {"value": 16.0, "unit": "none", "role": "square of side 4 (spoken)", "context": "four square is 16"},
      {"value": 25.0, "unit": "none", "role": "sum of squares (spoken)", "context": "nine plus 16, which is 25"},
      {"value": 5.0, "unit": "cm", "role": "final answer (spoken)", "context": "final answer is five centimeters"}
    ],
    "mathematically_calculated": [
      {
        "target": "hypotenuse (x)",
        "formula": "x = √(3² + 4²) = √(9 + 16) = √25",
        "value": 5.0,
        "unit": "cm",
        "matches_transcript_answer": true
      }
    ]
  },
  "mathematical_concepts": [
    "Pythagoras Theorem",
    "Right-angled Triangle",
    "Hypotenuse",
    "Perpendicular Sides",
    "Square Root Extraction",
    "Quadratic Powers (x²)"
  ],
  "formulas_mentioned": [
    "x² = 3² + 4²",
    "x² = 9 + 16 = 25",
    "x = √25 = 5 cm"
  ],
  "transcript_summary": "The teacher explains the Pythagoras theorem for a right-angled triangle with perpendicular sides 3 cm and 4 cm. Using x² = 3² + 4² = 9 + 16 = 25, the hypotenuse x is calculated to be 5 cm.",
  "expected_answer": "5 cm",
  "image_transcript_consistency": {
    "status": "consistent_with_ocr_uncertainty",
    "score": 0.88,
    "score_explanation": "Mathematical and geometric logic are fully aligned, but consistency is penalized from 100% to 88% due to minor OCR character truncation ('4c' instead of complete '4 cm') and diagram text noise.",
    "matched_elements": [
      "Geometric Shape: Right-angled triangle confirmed in both image and speech.",
      "Side A: 3 cm confirmed in both visual labels and audio explanation.",
      "Side B: 4 cm confirmed in both visual labels and audio explanation.",
      "Target Variable: Hypotenuse labeled as 'x' in both diagram and teacher audio."
    ],
    "mismatches": [],
    "uncertainties": [
      "OCR extracted truncated unit token '4c' (confidence: 26.0%). Inferred as '4cm' from context.",
      "OCR extracted truncated unit token '3c' (confidence: 86.0%). Inferred as '3cm' from context."
    ],
    "mathematical_verification": "Mathematical validation: √(3² + 4²) = √(9 + 16) = √25 = 5.0 cm. This mathematically confirms the teacher's stated final answer of 5 cm."
  },
  "warnings": [
    "Low confidence OCR token 'and' detected (confidence: 26.0%).",
    "OCR extracted truncated unit token '4c' (confidence: 26.0%). Inferred as '4cm' from context.",
    "OCR extracted truncated unit token '3c' (confidence: 86.0%). Inferred as '3cm' from context.",
    "Problem statement text contains partial unit token '4c'; contextually resolved to '4 cm'."
  ]
}
```

---

## 🚀 How to Run Locally (macOS / Linux / Windows)

### Prerequisites

1. **Python 3.9+** (Tested on Python 3.10 – 3.14 on macOS)
2. **Tesseract OCR**:
   - On macOS via Homebrew:
     ```bash
     brew install tesseract
     ```
   - On Linux (Ubuntu/Debian):
     ```bash
     sudo apt-get install tesseract-ocr
     ```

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

Open your browser at: **[http://localhost:8501](http://localhost:8501)**.

---

## 🧪 Testing Phase 3 Functionality

1. **Input Selection:**
   - Use the sample question checkbox (`sample_question.png`) or upload your own image.
   - Use the sample audio checkbox (`explanation.wav`) or upload an audio file.
2. **Phase 2 Speech-to-Text:**
   - Click **"🚀 Transcribe Speech with Faster-Whisper"** (or view the existing transcript).
3. **Phase 3 Image & Transcript Analysis:**
   - Click **"🔍 Analyze Question Image & Understand Transcript"**.
   - Review extracted OCR question text, numerical values, and detected diagram geometry.
   - Review cross-modal consistency (confirming 3 cm, 4 cm, and 5 cm).
   - Click **"📥 Download question_analysis.json"**.
   - Verify `outputs/question_analysis.json` is generated.
