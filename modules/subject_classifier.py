"""
Automatic Subject Detection Module for AutoAnnotate AI (Phase 6).
Provides deterministic, multi-feature academic subject classification using OCR text
and speech transcript inputs. Supports Mathematics, Physics, Chemistry, Biology,
Computer Science, History, Geography, and General Academic categories.

NOTE ON CONFIDENCE SCORES:
Confidence scores returned by this module are rule-based heuristic metrics (0.0 to 0.95),
calibrated from indicator density and cross-modal corroboration. They are NOT statistically
calibrated Bayesian or frequentist probabilities and should not be interpreted as guaranteed accuracy.
"""
import re
from typing import Dict, Any, List, Optional, Tuple, Set, Union
from modules.annotation_schema import VALID_SUBJECTS


# =====================================================================
# Subject Indicator Taxonomies (Keywords, Units, Notations)
# =====================================================================

SUBJECT_KEYWORDS: Dict[str, Dict[str, float]] = {
    "Mathematics": {
        # High-weight terms (weight 2.0)
        "pythagoras": 2.5, "hypotenuse": 2.5, "quadratic": 2.0, "calculus": 2.0,
        "derivative": 2.0, "integral": 2.0, "integration": 2.2, "integrate": 2.0,
        "indefinite": 1.8, "definite": 1.8, "differentiation": 2.2, "differentiate": 2.0,
        "polynomial": 2.0, "trigonometry": 2.0, "matrix": 2.0, "determinant": 2.0,
        "logarithm": 2.2, "logarithmic": 2.2, "log": 1.8, "exponential": 1.8,
        "permutation": 2.0, "probability": 1.8, "theorem": 1.5,
        "algebra": 1.8, "geometry": 1.8, "coordinate": 1.8, "linear": 1.5,
        # Standard terms (weight 1.0)
        "triangle": 1.2, "perimeter": 1.2, "radius": 1.2, "diameter": 1.2,
        "circle": 1.0, "vertex": 1.0, "vertices": 1.0, "angle": 1.0,
        "equation": 1.0, "function": 0.8, "fraction": 1.0, "ratio": 1.0,
        "square root": 1.5, "exponent": 1.2, "slope": 1.2, "tangent": 1.2,
        "cosine": 1.5, "sine": 1.5, "perpendicular": 1.2, "arithmetic": 1.2,
        "distance": 1.2, "solve": 1.0,
        # Fundamental Math, Arithmetic, & Logic Puzzles
        "math": 2.2, "mathematics": 2.5, "puzzle": 1.8, "pattern": 1.8,
        "plus": 1.5, "minus": 1.5, "times": 1.5, "equals": 1.5, "sum": 1.5,
        "add": 1.2, "subtract": 1.2, "multiply": 1.2, "divide": 1.2,
        "calculate": 1.5, "evaluate": 1.5, "sequence": 1.5,
    },
    "Physics": {
        # High-weight terms
        "kinematics": 2.5, "thermodynamics": 2.5, "electromagnetism": 2.5,
        "acceleration": 2.0, "velocity": 2.0, "momentum": 2.0, "friction": 2.0,
        "torque": 2.0, "refraction": 2.0, "diffraction": 2.0, "gravitational": 2.0,
        "capacitance": 2.0, "resistance": 1.8, "voltage": 1.8, "current": 1.5,
        # Standard terms
        "force": 1.5, "gravity": 1.5, "kinetic": 1.5, "potential energy": 1.8,
        "work": 1.0, "energy": 1.0, "power": 1.0, "pressure": 1.2,
        "wavelength": 1.5, "frequency": 1.5, "amplitude": 1.2, "optics": 1.5,
        "circuit": 1.5, "magnetic": 1.5, "photon": 1.8, "quantum": 1.8,
        "relativity": 1.8, "projectile": 1.8, "newton": 1.5, "joule": 1.2,
    },
    "Chemistry": {
        # High-weight terms
        "stoichiometry": 2.5, "molarity": 2.5, "titration": 2.5, "electronegativity": 2.5,
        "oxidation": 2.0, "reduction": 2.0, "redox": 2.0, "enthalpy": 2.0,
        "endothermic": 2.0, "exothermic": 2.0, "catalyst": 1.8, "equilibrium": 1.8,
        "covalent": 2.0, "ionic": 1.8, "isomer": 2.0, "precipitate": 1.8,
        # Standard terms
        "reaction": 1.5, "reactant": 1.8, "product": 1.2, "acid": 1.5,
        "base": 1.2, "alkali": 1.5, "mole": 1.5, "molar": 1.5,
        "solution": 1.0, "solvent": 1.2, "solute": 1.2, "compound": 1.2,
        "element": 1.0, "atom": 1.0, "molecule": 1.2, "periodic table": 2.0,
        "electron configuration": 2.0, "valency": 1.5, "combustion": 1.5,
    },
    "Biology": {
        # High-weight terms
        "photosynthesis": 2.5, "respiration": 2.0, "mitosis": 2.5, "meiosis": 2.5,
        "chloroplast": 2.5, "mitochondria": 2.5, "ribosome": 2.0, "chromosome": 2.0,
        "allele": 2.0, "genotype": 2.0, "phenotype": 2.0, "homeostasis": 2.0,
        "phylogenetic": 2.5, "speciation": 2.0, "ecosystem": 1.8, "biodiversity": 1.8,
        # Standard terms
        "cell": 1.2, "membrane": 1.5, "nucleus": 1.5, "dna": 1.8, "rna": 1.8,
        "gene": 1.5, "mutation": 1.5, "enzyme": 1.5, "protein": 1.0,
        "organelle": 1.8, "tissue": 1.2, "organ": 1.0, "circulatory": 1.5,
        "nervous system": 1.8, "evolution": 1.5, "natural selection": 2.0,
        "organism": 1.2, "species": 1.2, "bacteria": 1.2, "pathogen": 1.5,
    },
    "Computer Science": {
        # High-weight terms
        "algorithm": 2.5, "asymptotic": 2.5, "big-o": 2.5, "recursion": 2.2,
        "binary search": 2.5, "linked list": 2.2, "hash table": 2.2, "polymorphism": 2.5,
        "inheritance": 1.8, "compiler": 2.0, "concurrency": 2.0, "multithreading": 2.0,
        "database": 1.8, "sql": 2.0, "index": 1.0, "byte": 1.5,
        # Standard terms
        "array": 1.5, "stack": 1.5, "queue": 1.5, "tree": 1.2, "graph": 1.0,
        "function": 0.8, "variable": 0.8, "loop": 1.2, "iteration": 1.2,
        "pointer": 1.5, "memory": 1.0, "cache": 1.2, "cpu": 1.5,
        "programming": 1.5, "code": 1.0, "python": 1.5, "boolean": 1.5,
        "time complexity": 2.2, "space complexity": 2.2, "data structure": 2.0,
    },
    "History": {
        # High-weight terms
        "dynasty": 2.5, "monarchy": 2.0, "treaty": 2.5, "colonialism": 2.2,
        "imperialism": 2.2, "civilization": 2.0, "renaissance": 2.5, "reformation": 2.5,
        "archaeology": 2.0, "excavation": 2.0, "feudalism": 2.2, "constitution": 1.8,
        "independence": 1.8, "republic": 1.5, "sovereignty": 1.8, "parliament": 1.8,
        # Standard terms
        "war": 1.5, "revolution": 1.8, "battle": 1.5, "empire": 1.8,
        "century": 1.2, "decade": 1.0, "ancient": 1.5, "medieval": 1.8,
        "reign": 1.5, "ruler": 1.2, "king": 1.0, "emperor": 1.5,
        "president": 1.2, "treaty of": 2.5, "world war": 2.2, "movement": 1.0,
    },
    "Geography": {
        # High-weight terms
        "latitude": 2.5, "longitude": 2.5, "equator": 2.5, "plate tectonics": 2.5,
        "tectonic": 2.2, "tectonics": 2.2, "subduction": 2.2, "lithosphere": 2.5, "troposphere": 2.5, "stratosphere": 2.5,
        "archipelago": 2.5, "peninsula": 2.2, "demographic": 2.0, "cartography": 2.5,
        "topography": 2.2, "drainage basin": 2.2, "erosion": 1.8, "monsoon": 2.0,
        # Standard terms
        "continent": 1.8, "ocean": 1.2, "oceanic": 1.5, "mountain": 1.2, "volcano": 1.8, "volcanic": 1.8,
        "earthquake": 1.8, "climate": 1.5, "weather": 1.0, "precipitation": 1.8,
        "river": 1.2, "glacier": 1.8, "desert": 1.5, "delta": 1.5, "trench": 1.8,
        "hemisphere": 1.8, "tropic of cancer": 2.5, "tropic of capricorn": 2.5,
        "population density": 2.0, "urbanization": 1.5, "landform": 1.8,
    },
}

# Scientific & Domain Unit Patterns (Regex with word boundaries)
SUBJECT_UNITS: Dict[str, List[Tuple[str, float]]] = {
    "Physics": [
        (r"\b(m/s\^2|m/s²|m\s*s\^-2)\b", 2.5),
        (r"\b(m/s|km/h|m\s*s\^-1)\b", 2.2),
        (r"\b\d+\s*(N|newtons?)\b", 2.5),
        (r"\b\d+\s*(J|joules?|kJ)\b", 2.2),
        (r"\b\d+\s*(W|watts?|kW|MW)\b", 2.2),
        (r"\b\d+\s*(Pa|pascals?|kPa)\b", 2.2),
        (r"\b\d+\s*(V|volts?|mV|kV)\b", 2.2),
        (r"\b\d+\s*(A|amps?|amperes?|mA)\b", 2.0),
        (r"\b\d+\s*(Ω|ohms?|kΩ)\b", 2.5),
        (r"\b\d+\s*(Hz|hertz|kHz|MHz)\b", 2.2),
        (r"\b\d+\s*(kg|kilograms?)\b", 1.5),
        (r"\b\d+\s*(rad/s)\b", 2.2),
    ],
    "Chemistry": [
        (r"\b(mol/L|mol\s*L\^-1|M)\b", 2.5),
        (r"\b\d+\s*(mol|moles?)\b", 2.2),
        (r"\b\d+\s*(g/mol)\b", 2.5),
        (r"\b\d+\s*(kJ/mol)\b", 2.5),
        (r"\bpH\s*(=|is|\:)?\s*\d+(\.\d+)?\b", 2.5),
        (r"\b\d+\s*(ppm|ppb)\b", 2.0),
        (r"\b\d+\s*(atm|torr|mmHg)\b", 2.0),
    ],
    "Mathematics": [
        (r"\b\d+\s*(cm²|cm\^2|m²|m\^2)\b", 1.8),
        (r"\b\d+\s*(cm³|cm\^3|m³|m\^3)\b", 1.8),
        (r"\b\d+\s*(rad|radians?)\b", 1.8),
        (r"\b\d+\s*(deg|degrees?|°)\b", 1.5),
        (r"\b\d+\s*(cm|mm|m|km)\b", 0.8),  # common across math/physics
    ],
    "Geography": [
        (r"\b\d+(\.\d+)?\s*°\s*[NSEW]\b", 2.5),
        (r"\b\d+\s*(km²|sq\s*km|sq\s*mi)\b", 2.0),
        (r"\b\d+\s*(m\s*ASL|ft\s*ASL|m\s*elevation)\b", 2.5),
    ],
}

# Mathematical, Chemical, and Code Notation Patterns
SUBJECT_NOTATIONS: Dict[str, List[Tuple[str, float]]] = {
    "Mathematics": [
        (r"\b\d+\s*[\+\-\*\/×÷·]\s*\d+\s*=\s*(?:\d+|\?)", 2.5),  # Arithmetic equations: 1 + 4 = 5, 2 + 5 = 12, 3 + 6 = 21, 8 + 11 = ?
        (r"\b\d+\s*[\+\-\*\/×÷·]\s*\d+\b", 1.5),                 # Arithmetic expressions: 1 + 4
        (r"\b[a-zA-Z0-9]+\s*[\+\-\*\/×÷·]\s*[a-zA-Z0-9]+\s*=\s*[a-zA-Z0-9]+", 2.2), # General algebra: a + b = c, 2x + 6 = 16
        (r"[a-zA-Z]\s*\^2|[a-zA-Z]²", 1.8),
        (r"√\s*\d+|\\sqrt\{", 2.2),
        (r"\\int|∫", 2.5),
        (r"\\sum|∑", 2.2),
        (r"\\lim_\{|\\lim\b", 2.2),
        (r"d[a-zA-Z]/d[a-zA-Z]", 2.2),
        (r"[a-zA-Z]²\s*=\s*[a-zA-Z0-9]²\s*\+\s*[a-zA-Z0-9]²", 2.8),  # Pythagorean formula pattern
        (r"\b\d+\s*x\s*[\+\-]\s*\d+\s*=\s*\d+", 2.0),
        (r"\bf\([a-zA-Z]\)\s*=", 1.8),
        (r"\bwith respect to\s+[a-zA-Z]\b", 2.0),
        (r"\b\d*\s*x\s*dx\b", 2.2),
        (r"\b[a-zA-Z]\s*dx\b", 1.8),
        (r"\bsin\s*\(\s*\d+|cos\s*\(\s*\d+", 2.2),
        (r"\bArea\s*=\s*", 2.0),
        (r"\b[a-zA-Z]\s*=\s*√", 2.2),
    ],
    "Chemistry": [
        (r"\b(H2O|CO2|NaCl|HCl|NaOH|CH4|C6H12O6|CaCO3|H2SO4|NH3|O2|H2|N2)\b", 2.5),
        (r"(\->|-->|\\to|⇌|⇄)", 2.2),
        (r"\b\d*[A-Z][a-z]?\d*\s*\+\s*\d*[A-Z][a-z]?\d*\s*(\->|-->|\\to)", 2.8),  # A + B -> C
        (r"\((aq|s|l|g)\)", 2.2),
        (r"\b(Fe|Cu|Ag|Au|Pb|Zn|Mg|Ca|Na|K|Cl|Br|I)\b", 1.2),
    ],
    "Computer Science": [
        (r"\bO\((1|n|log\s*n|n\s*log\s*n|n\^2|2\^n)\)\b", 2.8),
        (r"\bdef\s+[a-zA-Z_]\w*\s*\(", 2.5),
        (r"\b(public\s+static\s+void|int\s+main\s*\()", 2.5),
        (r"\bfor\s*\([a-zA-Z_]\w*\s*=\s*0;", 2.2),
        (r"\bwhile\s*\(.+\)\s*\{", 2.0),
        (r"(\+\+|\-\-|===|!==|&&|\|\|)", 1.5),
        (r"\bprint\s*\(.+\)|\bconsole\.log\(", 1.8),
    ],
    "History": [
        (r"\b\d{1,2}(st|nd|rd|th)\s+century\b", 2.2),
        (r"\b(BCE|BC|CE|AD)\b", 2.2),
        (r"\b(1[4-9]\d{2}|20[0-2]\d)\b", 0.8),  # 4-digit years 1400-2029
        (r"\bTreaty\s+of\s+[A-Z][a-z]+", 2.8),
    ],
    "Geography": [
        (r"\b\d+°\s*\d+'\s*([NSEW])\b", 2.8),  # Degrees and minutes
        (r"\b(Northern|Southern|Eastern|Western)\s+Hemisphere\b", 2.2),
    ],
}


# =====================================================================
# Commercial Document & Billing Receipt Indicators
# =====================================================================

COMMERCIAL_RECEIPT_INDICATORS: Dict[str, float] = {
    # 1. Invoice & Billing terms (weight 2.5 - 3.5)
    "invoice": 3.0, "tax invoice": 3.5, "bill": 2.5, "cash bill": 3.0, "retail bill": 3.0,
    "cash memo": 3.0, "credit memo": 3.0, "bill of supply": 3.5, "receipt": 2.5,
    "subtotal": 2.5, "sub-total": 2.5, "total amount": 3.0, "amount paid": 2.5,
    "balance due": 2.5, "amount due": 2.5, "net amount": 2.5, "grand total": 3.0,
    "net payable": 2.5, "round off": 2.0, "particulars": 2.5, "order id": 2.5,
    "order no": 2.5, "order #": 2.5, "bill to": 2.5, "billed to": 2.5,
    "ship to": 2.0, "shipped to": 2.0, "gstin": 3.5, "cgst": 2.5, "sgst": 2.5,
    "igst": 2.5, "vat": 2.0, "mrp": 2.0, "m.r.p": 2.5, "m.r.p.": 2.5,
    "discount": 1.5, "disc": 1.5, "p.t.o": 2.0, "pto": 1.8, "pos": 2.0,

    # 2. Store, Merchant, and Transaction Parties (weight 1.5 - 2.5)
    "merchant": 2.0, "cashier": 2.0, "counter": 1.5, "store": 1.5, "shop": 1.5,
    "retail": 2.0, "customer": 1.8, "cust": 1.5, "customer care": 2.0,
    "authorized signatory": 2.5, "signatory": 2.0, "for :": 2.5, "for:": 2.5,
    "radio co": 2.5, "co.": 1.2, "pvt ltd": 2.0, "ltd": 1.2, "enterprises": 1.5,
    "agency": 1.5, "traders": 1.5, "jewellers": 2.0,

    # 3. Product Categories & Retail Merchandising (Watches, Clocks, Electronics, etc.) (weight 2.0 - 2.8)
    "watch": 2.5, "watches": 2.5, "smart watch": 2.8, "wall-clock": 2.8,
    "wall-clocks": 2.8, "time piece": 2.5, "timepiece": 2.5, "strap": 2.0,
    "sonata": 2.5, "fastrack": 2.5, "titan": 2.5, "casio": 2.5, "timex": 2.5,
    "ajanta": 2.5, "rikon": 2.5, "sonam": 2.5, "rolex": 2.5, "citizen": 2.5,
    "fossil": 2.5, "seiko": 2.5, "maxima": 2.5,

    # 4. Warranty, Policy, and Commercial Footer (weight 2.0 - 3.0)
    "warranty": 2.5, "guarantee": 2.5, "free service": 2.5,
    "once sold will not be taken back": 3.0, "goods once sold": 3.0,
    "not be taken back": 2.5, "orexchang": 2.5, "or exchanged": 2.5,
    "exchange": 2.0, "thank you for shopping": 2.5, "thank you for your business": 2.5,
    "visit again": 2.0, "terms and conditions": 2.0, "customer copy": 2.0,
    "warranty/guarantee": 3.0,

    # 5. Payment Methods (weight 1.5 - 2.5)
    "payment method": 2.0, "credit card": 2.0, "debit card": 2.0,
    "net banking": 2.0, "upi": 2.0, "amazon pay": 2.5, "google pay": 2.0,
    "phonepe": 2.0, "paytm": 2.0, "cash": 1.5, "change due": 2.0,

    # 6. Standard Table / Column labels (weight 1.0 - 2.0)
    "qty": 1.5, "quantity": 1.5, "rate": 1.2, "price": 1.2, "amount": 1.2,
    "tax": 1.5, "hsn": 2.0, "sac": 2.0, "sku": 2.0, "item": 1.0, "description": 1.0,
    "mob": 1.5, "mobile": 1.5, "phone": 1.5, "tel": 1.5,
}

COMMERCIAL_PATTERNS: List[Tuple[str, float]] = [
    (r"(\$|₹|Rs\.?|INR|€|£)\s*\d+(\.\d{2})?", 2.0),
    (r"\b\d+\.\d{2}\b", 1.0),
    (r"\b(?:mob|mobile|phone|ph|tel)?\.?\s*[:\-]?\s*[6-9]\d{9}\b", 2.5),
    (r"\b\d{2}[A-Z]{5}\d{4}[A-Z]{1}[A-Z\d]{1}[Z]{1}[A-Z\d]{1}\b", 3.0),
    (r"\b(?:bill|inv|invoice|order|receipt|memo|cash)\s*(?:no|num|#)?\.?\s*[:\-]?\s*[A-Za-z0-9\-\/]+\b", 2.5),
    (r"\b(particulars|qty|rate|amount|price|subtotal|total)\b", 1.5),
    (r"\b(visa|mastercard|amex|rupay)\b", 2.0),
]


def classify_document_type(ocr_text: Optional[str]) -> Dict[str, Any]:
    """
    Classify document type based on OCR text to distinguish academic curriculum questions
    from commercial transactions, retail receipts, watch/apparel bills, and tax invoices.

    Args:
        ocr_text: Raw or normalized OCR text extracted from the image.

    Returns:
        Structured document classification dictionary.
    """
    clean_text = _normalize_text(ocr_text)
    if not clean_text:
        return {
            "document_type": "unknown",
            "is_educational": True,
            "commercial_score": 0.0,
            "matched_commercial_indicators": [],
        }

    matched_indicators: List[str] = []
    commercial_score = 0.0

    # Token & keyword scanning with boundary and substring resilience
    for term, weight in COMMERCIAL_RECEIPT_INDICATORS.items():
        if " " in term or "/" in term or "-" in term or ":" in term:
            pattern = rf"(?:^|\b|\s){re.escape(term)}(?:$|\b|\s)"
        else:
            pattern = rf"\b{re.escape(term)}s?\b"

        if re.search(pattern, clean_text):
            matched_indicators.append(term)
            commercial_score += weight

    for pat, weight in COMMERCIAL_PATTERNS:
        if re.search(pat, ocr_text or "", re.IGNORECASE):
            commercial_score += weight
            matched_indicators.append(f"pattern:{pat[:15]}")

    deduped_indicators = list(dict.fromkeys(matched_indicators))
    is_commercial = commercial_score >= 2.5 or (
        commercial_score >= 1.8 and len(deduped_indicators) >= 2
    )

    doc_type = "commercial_receipt_or_invoice" if is_commercial else "educational_question"
    return {
        "document_type": doc_type,
        "is_educational": not is_commercial,
        "commercial_score": round(commercial_score, 2),
        "matched_commercial_indicators": deduped_indicators,
    }


# =====================================================================
# Subject Classifier Core Logic
# =====================================================================

def _normalize_text(text: Optional[str]) -> str:
    """Normalize text to lowercase with standard whitespace."""
    if not text or not isinstance(text, str):
        return ""
    return re.sub(r"\s+", " ", text).strip().lower()


def detect_subject(
    ocr_text: Optional[str] = None,
    transcript_text: Optional[Union[str, Dict[str, Any]]] = None,
    transcript: Optional[Union[str, Dict[str, Any]]] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """
    Classify academic subject using multimodal evidence from OCR text and speech transcript.

    Rules applied:
    1. Multi-feature requirement: No single keyword alone can trigger a subject classification.
    2. Minimum threshold: A subject must accumulate a score >= 3.0 and at least 2 distinct indicators.
    3. Handles missing or empty inputs gracefully (returns General Academic / uncertain).
    4. Detects secondary subjects for interdisciplinary questions (e.g. Physics + Math, Physical Chemistry).
    5. Flags modal divergence when OCR and transcript point to conflicting domains.
    6. Produces heuristic confidence scores capped at 0.95 (never claims 100%).

    Args:
        ocr_text: Visible text extracted from question image (via OCR).
        transcript_text: Spoken explanation transcript text or transcript dictionary (from Faster-Whisper).
        transcript: Alias for transcript_text to support transcript dict or string callers.

    Returns:
        Structured classification result dictionary conforming to Phase 6 requirements.
    """
    raw_transcript = transcript_text if transcript_text is not None else transcript
    extracted_transcript_text = ""
    if isinstance(raw_transcript, dict):
        extracted_transcript_text = raw_transcript.get("full_text", "")
        if not extracted_transcript_text and "segments" in raw_transcript:
            extracted_transcript_text = " ".join(s.get("text", "") for s in raw_transcript["segments"] if s.get("text"))
    elif isinstance(raw_transcript, str):
        extracted_transcript_text = raw_transcript
    elif raw_transcript is not None:
        extracted_transcript_text = str(raw_transcript)

    transcript_text = extracted_transcript_text
    clean_ocr = _normalize_text(ocr_text)
    clean_trans = _normalize_text(transcript_text)
    raw_combined = f"{ocr_text or ''} {transcript_text or ''}"
    clean_combined = f"{clean_ocr} {clean_trans}".strip()


    modalities: List[str] = []
    if clean_ocr:
        modalities.append("ocr_text")
    if clean_trans:
        modalities.append("speech_transcript")


    # If completely empty input or minimal characters, return General Academic explicitly
    if not clean_combined or len(clean_combined) < 10:
        return {
            "primary_subject": "General Academic",
            "confidence": 0.30,
            "secondary_subject": None,
            "matched_indicators": {
                "keywords": [],
                "units": [],
                "notations": [],
                "subject_scores": {s: 0.0 for s in VALID_SUBJECTS},
            },
            "classification_reason": "Insufficient text content provided across OCR and transcript inputs to make an informed subject determination.",
            "needs_manual_review": True,
            "modalities_evaluated": modalities,
        }

    # Tracking indicators and scores per subject
    subject_scores: Dict[str, float] = {s: 0.0 for s in VALID_SUBJECTS}
    subject_matched_keywords: Dict[str, Set[str]] = {s: set() for s in VALID_SUBJECTS}
    subject_matched_units: Dict[str, Set[str]] = {s: set() for s in VALID_SUBJECTS}
    subject_matched_notations: Dict[str, Set[str]] = {s: set() for s in VALID_SUBJECTS}
    ocr_scores: Dict[str, float] = {s: 0.0 for s in VALID_SUBJECTS}
    trans_scores: Dict[str, float] = {s: 0.0 for s in VALID_SUBJECTS}

    # 1. Match Subject Keywords
    for subj, kw_dict in SUBJECT_KEYWORDS.items():
        for kw, weight in kw_dict.items():
            if kw.endswith("s") or kw.endswith("x") or " " in kw:
                pattern = rf"\b{re.escape(kw)}\b"
            else:
                pattern = rf"\b{re.escape(kw)}s?\b"
            in_ocr = bool(clean_ocr and re.search(pattern, clean_ocr))
            in_trans = bool(clean_trans and re.search(pattern, clean_trans))

            if in_ocr or in_trans:
                subject_matched_keywords[subj].add(kw)
                base_score = weight
                # Cross-modal boost if term is corroborated in BOTH image and speech
                if in_ocr and in_trans:
                    base_score += 1.2
                subject_scores[subj] += base_score

                if in_ocr:
                    ocr_scores[subj] += weight
                if in_trans:
                    trans_scores[subj] += weight

    # 2. Match Scientific Units
    for subj, unit_list in SUBJECT_UNITS.items():
        for pattern, weight in unit_list:
            in_ocr = bool(ocr_text and re.search(pattern, ocr_text, re.IGNORECASE))
            in_trans = bool(transcript_text and re.search(pattern, transcript_text, re.IGNORECASE))

            if in_ocr or in_trans:
                match_obj = (re.search(pattern, ocr_text, re.IGNORECASE) if in_ocr
                             else re.search(pattern, transcript_text, re.IGNORECASE))
                matched_str = match_obj.group(0).strip() if match_obj else pattern
                subject_matched_units[subj].add(matched_str)

                score = weight
                if in_ocr and in_trans:
                    score += 1.0
                subject_scores[subj] += score

                if in_ocr:
                    ocr_scores[subj] += weight
                if in_trans:
                    trans_scores[subj] += weight

    # 3. Match Mathematical / Chemical / Code Notations
    for subj, notation_list in SUBJECT_NOTATIONS.items():
        for pattern, weight in notation_list:
            ocr_matches = [m.group(0).strip() for m in re.finditer(pattern, ocr_text or "")] if ocr_text else []
            trans_matches = [m.group(0).strip() for m in re.finditer(pattern, transcript_text or "")] if transcript_text else []

            distinct_matches = set(ocr_matches) | set(trans_matches)
            if distinct_matches:
                for match_str in distinct_matches:
                    subject_matched_notations[subj].add(match_str)

                # Score matches (credited up to 3 distinct matches per pattern)
                effective_count = min(len(distinct_matches), 3)
                score = weight * effective_count
                if ocr_matches and trans_matches:
                    score += 1.0
                subject_scores[subj] += score

                if ocr_matches:
                    ocr_scores[subj] += weight * min(len(set(ocr_matches)), 3)
                if trans_matches:
                    trans_scores[subj] += weight * min(len(set(trans_matches)), 3)

    # Count distinct indicator signals per subject
    indicator_counts: Dict[str, int] = {}
    for s in VALID_SUBJECTS:
        k_count = len(subject_matched_keywords[s])
        u_count = len(subject_matched_units[s])
        n_count = len(subject_matched_notations[s])
        indicator_counts[s] = k_count + u_count + n_count

    # Filter subjects by multi-feature rule:
    # A subject qualifies ONLY if it has >= 2 distinct indicators and score >= 3.0
    qualifying_subjects = [
        s for s in VALID_SUBJECTS
        if s != "Non-Educational Document" and indicator_counts[s] >= 2 and subject_scores[s] >= 3.0
    ]

    # Rank qualifying subjects by score
    sorted_qualifying = sorted(qualifying_subjects, key=lambda s: subject_scores[s], reverse=True)

    # 3.5 Check Document Type: Non-Educational Document (Commercial Receipt / Invoice)
    doc_info = classify_document_type(ocr_text)
    if not doc_info["is_educational"]:
        # Find if transcript has strong academic signals
        academic_trans_subjects = [
            s for s in VALID_SUBJECTS
            if s != "Non-Educational Document" and trans_scores[s] >= 3.0
        ]
        top_trans_subj = sorted(academic_trans_subjects, key=lambda s: trans_scores[s], reverse=True)[0] if academic_trans_subjects else None

        if top_trans_subj:
            # Cross-modal conflict: image is a receipt, but audio is academic
            return {
                "primary_subject": "Non-Educational Document",
                "confidence": 0.20,
                "secondary_subject": top_trans_subj,
                "matched_indicators": {
                    "keywords": doc_info["matched_commercial_indicators"],
                    "units": [],
                    "notations": [],
                    "subject_scores": {s: round(subject_scores[s], 2) for s in VALID_SUBJECTS},
                },
                "classification_reason": (
                    f"Critical Modal Conflict: The uploaded image is a commercial document/receipt "
                    f"({', '.join(doc_info['matched_commercial_indicators'][:3])}), but the speech transcript "
                    f"discusses {top_trans_subj}. Inputs are incompatible for educational video generation."
                ),
                "needs_manual_review": True,
                "modalities_evaluated": modalities,
                "is_educational_document": False,
                "document_type": doc_info["document_type"],
                "modal_divergence": True,
            }
        else:
            # Pure non-educational document (e.g. receipt with no audio or non-academic audio)
            return {
                "primary_subject": "Non-Educational Document",
                "confidence": 0.15,
                "secondary_subject": None,
                "matched_indicators": {
                    "keywords": doc_info["matched_commercial_indicators"],
                    "units": [],
                    "notations": [],
                    "subject_scores": {s: round(subject_scores[s], 2) for s in VALID_SUBJECTS},
                },
                "classification_reason": (
                    f"Non-educational document detected ({doc_info['document_type']}: "
                    f"{', '.join(doc_info['matched_commercial_indicators'][:4])}). "
                    "The document contains transactional, billing, or commercial information rather than an academic curriculum question."
                ),
                "needs_manual_review": True,
                "modalities_evaluated": modalities,
                "is_educational_document": False,
                "document_type": doc_info["document_type"],
            }

    # 4. Handle Cases with Insufficient Domain Evidence (Fallback to General Academic)
    if not sorted_qualifying:
        any_found = any(c > 0 for c in indicator_counts.values())
        return {
            "primary_subject": "General Academic",
            "confidence": 0.40 if any_found else 0.30,
            "secondary_subject": None,
            "matched_indicators": {
                "keywords": [kw for kws in subject_matched_keywords.values() for kw in kws],
                "units": [u for us in subject_matched_units.values() for u in us],
                "notations": [n for ns in subject_matched_notations.values() for n in ns],
                "subject_scores": {s: round(subject_scores[s], 2) for s in VALID_SUBJECTS},
            },
            "classification_reason": (
                "Insufficient domain-specific indicators detected to qualify for a specialized STEM/Humanities subject. "
                "Defaulting to General Academic with manual review flag."
            ),
            "needs_manual_review": True,
            "modalities_evaluated": modalities,
        }

    # 5. Determine Primary and Secondary Subjects
    primary_subject = sorted_qualifying[0]
    top_score = subject_scores[primary_subject]
    secondary_subject: Optional[str] = None

    if len(sorted_qualifying) > 1:
        runner_up = sorted_qualifying[1]
        runner_up_score = subject_scores[runner_up]
        # Secondary subject recognized if it has substantial evidence (score >= 4.0 and >= 50% of top score)
        if runner_up_score >= 4.0 and runner_up_score >= 0.5 * top_score:
            secondary_subject = runner_up

    # 6. Calculate Heuristic Confidence Score
    # Base confidence scaled by top indicator score
    base_conf = 0.50 + min(0.35, top_score * 0.035)

    # Margin boost if primary is clearly differentiated from runner-up
    margin_boost = 0.0
    if len(sorted_qualifying) > 1:
        runner_up_score = subject_scores[sorted_qualifying[1]]
        diff = top_score - runner_up_score
        if diff >= 3.0:
            margin_boost = 0.08
    else:
        margin_boost = 0.08

    # Corroboration boost if evidence is found in BOTH OCR and transcript
    multimodal_corroboration = (
        len(modalities) == 2 and ocr_scores[primary_subject] > 0 and trans_scores[primary_subject] > 0
    )
    corroboration_boost = 0.08 if multimodal_corroboration else 0.0

    # Single modality penalty (cannot achieve high confidence without both modalities)
    single_modality_penalty = -0.08 if len(modalities) == 1 else 0.0

    raw_conf = base_conf + margin_boost + corroboration_boost + single_modality_penalty
    # Bound confidence strictly between 0.40 and 0.95 (never 1.0)
    final_confidence = round(max(0.40, min(0.95, raw_conf)), 2)

    # 7. Check for Cross-Modal Conflict / Divergence
    # (e.g. OCR is strongly Physics/Chemistry but Transcript is strongly Mathematics/History)
    conflicting_modalities = False
    ocr_top = max(ocr_scores, key=ocr_scores.get) if any(ocr_scores.values()) else None
    trans_top = max(trans_scores, key=trans_scores.get) if any(trans_scores.values()) else None

    # Only consider top subject if it achieved meaningful threshold
    if ocr_top and ocr_scores[ocr_top] < 2.5:
        ocr_top = None
    if trans_top and trans_scores[trans_top] < 2.5:
        trans_top = None

    ocr_qualifying = [s for s in VALID_SUBJECTS if s != "Non-Educational Document" and ocr_scores[s] >= 2.5]
    trans_qualifying = [s for s in VALID_SUBJECTS if s != "Non-Educational Document" and trans_scores[s] >= 2.5]

    # Modal conflict occurs when both modalities have strong distinct domains but zero mutual corroboration,
    # or when the visual image's primary subject diverges completely from the spoken audio's content
    if ocr_qualifying and trans_qualifying:
        if ocr_top and trans_top and ocr_top != trans_top and trans_scores.get(ocr_top, 0.0) < 1.5:
            conflicting_modalities = True
            final_confidence = min(final_confidence, 0.60)
            primary_subject = ocr_top
            secondary_subject = trans_top
        else:
            common_subjects = set(ocr_qualifying) & set(trans_qualifying)
            if not common_subjects:
                conflicting_modalities = True
                final_confidence = min(final_confidence, 0.60)
                # The core problem presented visually is the question image.
                # Divergent spoken audio must not override the visual question subject.
                if ocr_top:
                    primary_subject = ocr_top
                    secondary_subject = trans_top

    # 8. Needs Manual Review Determination
    needs_review = (
        final_confidence < 0.75
        or secondary_subject is not None
        or conflicting_modalities
        or len(modalities) < 2
    )

    # 9. Formulate Transparent Classification Reason
    # Sort indicators by pedagogical weight descending so most significant terms appear first
    kw_weights = SUBJECT_KEYWORDS.get(primary_subject, {})
    p_kws = sorted(
        list(subject_matched_keywords[primary_subject]),
        key=lambda k: kw_weights.get(k, 1.0),
        reverse=True,
    )
    p_units = sorted(list(subject_matched_units[primary_subject]))
    p_notes = sorted(list(subject_matched_notations[primary_subject]))

    reason_parts = [
        f"Classified as {primary_subject} (score: {top_score:.1f}, indicators: {indicator_counts[primary_subject]})."
    ]
    if p_kws:
        reason_parts.append(f"Keywords: {', '.join(p_kws[:5])}.")
    if p_units:
        reason_parts.append(f"Units: {', '.join(p_units[:4])}.")
    if p_notes:
        reason_parts.append(f"Notations: {', '.join(p_notes[:3])}.")

    if secondary_subject:
        s_score = subject_scores[secondary_subject]
        reason_parts.append(f"Substantial secondary {secondary_subject} indicators detected (score: {s_score:.1f}).")

    if conflicting_modalities:
        reason_parts.append(
            f"Note: Potential modal discrepancy detected (OCR leaned {ocr_top}, Speech leaned {trans_top})."
        )

    classification_reason = " ".join(reason_parts)

    return {
        "primary_subject": primary_subject,
        "confidence": final_confidence,
        "secondary_subject": secondary_subject,
        "image_subject": ocr_top,
        "audio_subject": trans_top,
        "modal_divergence": conflicting_modalities,
        "matched_indicators": {
            "keywords": sorted(list({kw for kws in subject_matched_keywords.values() for kw in kws})),
            "units": sorted(list({u for us in subject_matched_units.values() for u in us})),
            "notations": sorted(list({n for ns in subject_matched_notations.values() for n in ns})),
            "subject_scores": {s: round(subject_scores[s], 2) for s in VALID_SUBJECTS},
            "ocr_scores": {s: round(ocr_scores[s], 2) for s in VALID_SUBJECTS},
            "trans_scores": {s: round(trans_scores[s], 2) for s in VALID_SUBJECTS},
        },
        "classification_reason": classification_reason,
        "needs_manual_review": needs_review,
        "modalities_evaluated": modalities,
    }
