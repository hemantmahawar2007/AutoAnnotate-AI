"""
Unit tests for AutoAnnotate AI Phase 6 Automatic Subject Detection Module.
Tests all 8 subjects, multi-indicator requirements, mixed subjects, empty inputs,
conflicting modalities, single-modality inputs, and confidence bounds.
Uses Python standard library unittest.
"""
import unittest

from modules.subject_classifier import detect_subject
from modules.annotation_schema import VALID_SUBJECTS


class TestSubjectClassifier(unittest.TestCase):
    """Test suite for subject detection across academic domains."""

    def test_mathematics_detection(self):
        ocr = "In the right-angled triangle, perpendicular sides are 3 cm and 4 cm. Find hypotenuse x² = 3² + 4²."
        trans = "Today we solve a question on the Pythagoras theorem. Taking square root of 25 gives 5 cm."
        res = detect_subject(ocr_text=ocr, transcript_text=trans)

        self.assertEqual(res["primary_subject"], "Mathematics")
        self.assertGreaterEqual(res["confidence"], 0.80)
        self.assertIn("pythagoras", res["classification_reason"].lower())
        self.assertIn("ocr_text", res["modalities_evaluated"])
        self.assertIn("speech_transcript", res["modalities_evaluated"])

    def test_physics_detection(self):
        ocr = "A 5 kg block experiences acceleration of 2.5 m/s² due to applied force F = 50 N. Calculate kinetic energy."
        trans = "Using kinematics and Newton's laws, velocity increases over time and work done is measured in joules."
        res = detect_subject(ocr_text=ocr, transcript_text=trans)

        self.assertEqual(res["primary_subject"], "Physics")
        self.assertGreaterEqual(res["confidence"], 0.80)
        self.assertIn("m/s²", str(res["matched_indicators"]["units"]))

    def test_chemistry_detection(self):
        ocr = "Calculate the molarity of a solution when 10 g of NaOH is dissolved in 250 mL of H2O. The pH is 12."
        trans = "This is an acid base titration reaction where the solute dissociates into hydroxide ions."
        res = detect_subject(ocr_text=ocr, transcript_text=trans)

        self.assertEqual(res["primary_subject"], "Chemistry")
        self.assertGreaterEqual(res["confidence"], 0.80)
        self.assertTrue(any("NaOH" in str(n) or "H2O" in str(n) for n in res["matched_indicators"]["notations"]))

    def test_biology_detection(self):
        ocr = "Explain how photosynthesis occurs in the chloroplast organelle and compare with cellular respiration in mitochondria."
        trans = "The plant cell membrane regulates transport during mitosis while DNA replication takes place."
        res = detect_subject(ocr_text=ocr, transcript_text=trans)

        self.assertEqual(res["primary_subject"], "Biology")
        self.assertGreaterEqual(res["confidence"], 0.80)
        self.assertIn("chloroplast", res["classification_reason"].lower())

    def test_computer_science_detection(self):
        ocr = "What is the time complexity of binary search? def binary_search(arr): return O(log n) with array partitioning."
        trans = "In computer science, this recursive algorithm achieves logarithmic efficiency over a linear search loop."
        res = detect_subject(ocr_text=ocr, transcript_text=trans)

        self.assertEqual(res["primary_subject"], "Computer Science")
        self.assertGreaterEqual(res["confidence"], 0.80)
        self.assertIn("binary search", res["classification_reason"].lower())

    def test_history_detection(self):
        ocr = "Analyze the causes of the French Revolution in 1789 and the signing of the Treaty of Versailles in the 20th century."
        trans = "The monarchy was overthrown, leading to the collapse of feudalism and the establishment of the republic."
        res = detect_subject(ocr_text=ocr, transcript_text=trans)

        self.assertEqual(res["primary_subject"], "History")
        self.assertGreaterEqual(res["confidence"], 0.80)
        self.assertIn("revolution", res["classification_reason"].lower())

    def test_geography_detection(self):
        ocr = "How do plate tectonics along the equator at 15° N latitude cause volcanic eruptions and earthquakes?"
        trans = "Continental drift shapes mountain landforms, ocean basins, and monsoon climate patterns in the hemisphere."
        res = detect_subject(ocr_text=ocr, transcript_text=trans)

        self.assertEqual(res["primary_subject"], "Geography")
        self.assertGreaterEqual(res["confidence"], 0.80)
        self.assertIn("plate tectonics", res["matched_indicators"]["keywords"])
        self.assertIn("plate tectonics", res["classification_reason"].lower())

    def test_general_academic_fallback_on_vague_input(self):
        ocr = "Question 4: Answer the following questions clearly in your notebook."
        trans = "Please write down your answers for the test."
        res = detect_subject(ocr_text=ocr, transcript_text=trans)

        self.assertEqual(res["primary_subject"], "General Academic")
        self.assertTrue(res["needs_manual_review"])
        self.assertLessEqual(res["confidence"], 0.50)

    def test_empty_or_whitespace_input(self):
        res1 = detect_subject(ocr_text="", transcript_text="")
        res2 = detect_subject(ocr_text=None, transcript_text=None)

        self.assertEqual(res1["primary_subject"], "General Academic")
        self.assertEqual(res2["primary_subject"], "General Academic")
        self.assertTrue(res1["needs_manual_review"])
        self.assertLessEqual(res1["confidence"], 0.40)

    def test_single_keyword_alone_rejected(self):
        """Rule: Do not classify using a single keyword alone."""
        ocr = "The word triangle is written here."
        trans = ""
        res = detect_subject(ocr_text=ocr, transcript_text=trans)

        # A single isolated word without formulas, units, or corroboration must NOT trigger classification
        self.assertEqual(res["primary_subject"], "General Academic")
        self.assertTrue(res["needs_manual_review"])

    def test_mixed_subject_question(self):
        """Test interdisciplinary questions recognizing primary and secondary subjects."""
        ocr = "Find velocity v = ds/dt by differentiation of position s(t) = 3t² + 5. Force F = 10 N produces acceleration."
        trans = "We use mathematical calculus derivatives to solve this physics kinematics equation."
        res = detect_subject(ocr_text=ocr, transcript_text=trans)

        self.assertIn(res["primary_subject"], ("Physics", "Mathematics"))
        self.assertIsNotNone(res["secondary_subject"])
        self.assertIn(res["secondary_subject"], ("Physics", "Mathematics"))

    def test_conflicting_modalities_detected(self):
        """Test OCR and Transcript pointing to conflicting domains."""
        ocr = "Titration of 0.1 M HCl and NaOH solution with pH = 7. Reactants form NaCl and H2O."
        trans = "The Roman Empire invaded Britannia during the first century under emperor Claudius."
        res = detect_subject(ocr_text=ocr, transcript_text=trans)

        self.assertTrue(res["needs_manual_review"])
        self.assertIn("modal discrepancy", res["classification_reason"].lower())

    def test_single_modality_ocr_only(self):
        ocr = "Kinematics: An object accelerates at 9.8 m/s² with mass 12 kg under gravity."
        res = detect_subject(ocr_text=ocr, transcript_text=None)

        self.assertEqual(res["primary_subject"], "Physics")
        self.assertEqual(res["modalities_evaluated"], ["ocr_text"])
        # Single modality lacks speech corroboration so confidence is penalized
        self.assertLessEqual(res["confidence"], 0.85)

    def test_single_modality_transcript_only(self):
        trans = "In computer science, recursion and stack frames allow us to traverse a binary tree."
        res = detect_subject(ocr_text=None, transcript_text=trans)

        self.assertEqual(res["primary_subject"], "Computer Science")
        self.assertEqual(res["modalities_evaluated"], ["speech_transcript"])
        self.assertLessEqual(res["confidence"], 0.85)

    def test_confidence_strictly_capped_below_one(self):
        """Rule: Heuristic confidence must be capped at 0.95 (never claim 1.0)."""
        ocr = "Pythagoras theorem right-angled triangle hypotenuse perpendicular sides algebra geometry equation matrix calculus derivative integral."
        trans = "Pythagoras theorem right-angled triangle hypotenuse perpendicular sides algebra geometry equation matrix calculus derivative integral."
        res = detect_subject(ocr_text=ocr, transcript_text=trans)

        self.assertLessEqual(res["confidence"], 0.95)
        self.assertGreater(res["confidence"], 0.80)

    def test_transcript_keyword_argument_compatibility(self):
        """Ensure callers passing 'transcript' keyword argument succeed identically to 'transcript_text'."""
        ocr = "Calculate the hypotenuse of a right triangle with sides 3 cm and 4 cm."
        trans = "We use the Pythagoras theorem where a square plus b square equals c square."

        # Calling with 'transcript'
        res_kw = detect_subject(ocr_text=ocr, transcript=trans)
        # Calling with 'transcript_text'
        res_canon = detect_subject(ocr_text=ocr, transcript_text=trans)

        self.assertEqual(res_kw["primary_subject"], "Mathematics")
        self.assertEqual(res_kw["primary_subject"], res_canon["primary_subject"])
        self.assertEqual(res_kw["confidence"], res_canon["confidence"])

    def test_transcript_dictionary_input_with_full_text_and_segments(self):
        """Ensure callers passing a transcript dict (Faster-Whisper STT output) succeed directly."""
        ocr = "Calculate the molar mass of methane CH4 and volume of CO2 gas."
        trans_dict_full = {
            "full_text": "We are given a stoichiometry chemical reaction where methane reacts with oxygen.",
            "segments": [{"id": 0, "start": 0.0, "end": 5.0, "text": "Stoichiometry chemical reaction."}],
        }
        res_dict = detect_subject(ocr_text=ocr, transcript=trans_dict_full)
        self.assertEqual(res_dict["primary_subject"], "Chemistry")

        # Test dictionary with only segments
        trans_dict_segs = {
            "segments": [
                {"id": 0, "start": 0.0, "end": 4.0, "text": "In computer science we analyze sorting algorithms."},
                {"id": 1, "start": 4.0, "end": 8.0, "text": "The binary search tree operations run in O(log n) time."},
            ]
        }
        res_segs = detect_subject(ocr_text=None, transcript_text=trans_dict_segs)
        self.assertEqual(res_segs["primary_subject"], "Computer Science")



if __name__ == "__main__":
    unittest.main()
