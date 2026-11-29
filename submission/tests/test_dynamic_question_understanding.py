"""
Unit tests for AutoAnnotate AI Phase 6 Dynamic Question Understanding Module.
Tests question statement extraction, interrogative directives, given/asked separation,
entity/quantity parsing, topic inference across all 8 academic subjects,
noisy/incomplete OCR handling, and spatial layout analysis.
Uses Python standard library unittest.
"""
import unittest
import numpy as np

from modules.dynamic_question_understanding import (
    analyze_question_dynamic,
    clean_ocr_formatting,
    extract_question_and_instructions,
    extract_quantities_and_units,
    extract_equations_and_formulas,
    identify_given_and_asked,
    infer_topic_and_concepts,
    analyze_image_layout_regions,
)


class TestDynamicQuestionUnderstanding(unittest.TestCase):
    """Test suite for subject-independent question understanding."""

    def test_math_pythagoras_question_understanding(self):
        ocr = (
            "In the right-angled triangle shown below, the two perpendicular sides are 3 cm and 4 cm. "
            "Find the length of the hypotenuse x. Show all working."
        )
        trans = {
            "full_text": "Today we solve a question on the Pythagoras theorem. x² = 3² + 4² = 25, so x = 5 cm."
        }
        res = analyze_question_dynamic(ocr_text=ocr, transcript_data=trans)

        self.assertEqual(res["detected_subject"]["primary_subject"], "Mathematics")
        self.assertIn("Pythagoras", res["detected_topic"])
        self.assertEqual(res["interrogative_directive"], "find")
        self.assertTrue(any("3" in str(g["value"]) for g in res["given_information"]))
        self.assertTrue(any("4" in str(g["value"]) for g in res["given_information"]))
        self.assertTrue(any(a.get("target_variable") == "x" for a in res["asked_information"]))
        self.assertTrue(any("x² = 3² + 4²" in eq for eq in res["equations"]))
        self.assertIn("Show all working.", res["instructions"])

    def test_physics_kinematics_understanding(self):
        ocr = "A projectile is launched with initial velocity u = 20 m/s. Calculate the maximum height h."
        trans = "Using kinematics under gravitational acceleration 9.8 m/s², we calculate peak altitude."
        res = analyze_question_dynamic(ocr_text=ocr, transcript_data=trans)

        self.assertEqual(res["detected_subject"]["primary_subject"], "Physics")
        self.assertIn("Kinematics", res["detected_topic"])
        self.assertEqual(res["interrogative_directive"], "calculate")
        # Check quantities
        img_q = res["extracted_quantities"]["image_derived"]
        self.assertTrue(any(q["value"] == 20.0 and q["unit"] == "m/s" for q in img_q))

    def test_chemistry_stoichiometry_understanding(self):
        ocr = "Calculate the mass of CO2 produced when 16 g of CH4 undergoes combustion: CH4 + 2O2 -> CO2 + 2H2O."
        trans = "We determine the molar mass and stoichiometric ratio of reactants and products."
        res = analyze_question_dynamic(ocr_text=ocr, transcript_data=trans)

        self.assertEqual(res["detected_subject"]["primary_subject"], "Chemistry")
        self.assertEqual(res["interrogative_directive"], "calculate")
        self.assertTrue(any("->" in eq for eq in res["equations"]))
        self.assertTrue(any(q["value"] == 16.0 and q["unit"] == "g" for q in res["extracted_quantities"]["image_derived"]))

    def test_biology_photosynthesis_understanding(self):
        ocr = "Explain how light-dependent reactions in chloroplast thylakoid membranes synthesize ATP during photosynthesis."
        trans = "Chlorophyll pigments absorb photons, initiating electron transport across the organelle."
        res = analyze_question_dynamic(ocr_text=ocr, transcript_data=trans)

        self.assertEqual(res["detected_subject"]["primary_subject"], "Biology")
        self.assertEqual(res["interrogative_directive"], "explain")
        self.assertIn("Photosynthesis", res["detected_topic"])

    def test_computer_science_algorithm_understanding(self):
        ocr = "Determine the time complexity of binary search on a sorted array: def binary_search(arr): return O(log n)."
        trans = "In computer science, this divide and conquer search algorithm runs in logarithmic time."
        res = analyze_question_dynamic(ocr_text=ocr, transcript_data=trans)

        self.assertEqual(res["detected_subject"]["primary_subject"], "Computer Science")
        self.assertEqual(res["interrogative_directive"], "determine")
        self.assertIn("Searching", res["detected_topic"])

    def test_history_treaty_understanding(self):
        ocr = "Describe the geopolitical consequences of the Treaty of Versailles signed in 1919 after World War I."
        trans = "The armistice and peace treaty redrew national boundaries across Europe."
        res = analyze_question_dynamic(ocr_text=ocr, transcript_data=trans)

        self.assertEqual(res["detected_subject"]["primary_subject"], "History")
        self.assertEqual(res["interrogative_directive"], "describe")
        self.assertIn("Treaties", res["detected_topic"])

    def test_geography_tectonics_understanding(self):
        ocr = "Compare divergent and convergent plate boundaries. Identify which boundary produces deep oceanic trenches."
        trans = "Tectonic plates move along subduction zones causing earthquakes and volcanic island arcs."
        res = analyze_question_dynamic(ocr_text=ocr, transcript_data=trans)

        self.assertEqual(res["detected_subject"]["primary_subject"], "Geography")
        self.assertIn(res["interrogative_directive"], ("compare", "identify"))
        self.assertIn("Tectonics", res["detected_topic"])

    def test_general_academic_fallback(self):
        ocr = "Review the experimental records collected in Table 1 and write a summary paragraph."
        res = analyze_question_dynamic(ocr_text=ocr, transcript_data=None)

        self.assertEqual(res["detected_subject"]["primary_subject"], "General Academic")
        self.assertTrue(res["needs_manual_review"])

    def test_noisy_ocr_cleaning_and_hyphenation(self):
        """Test recovering broken words from imperfect OCR scans."""
        raw_noisy = "Explain pho- \n tosynthesis and cell- \n ular respiration with 50 g of glucose."
        cleaned = clean_ocr_formatting(raw_noisy)

        self.assertIn("photosynthesis", cleaned)
        self.assertIn("cellular", cleaned)

        res = analyze_question_dynamic(ocr_text=raw_noisy)
        self.assertEqual(res["detected_subject"]["primary_subject"], "Biology")
        self.assertTrue(any(q["value"] == 50.0 and q["unit"] == "g" for q in res["extracted_quantities"]["image_derived"]))

    def test_empty_input_handling(self):
        """Test graceful degradation when input text is completely missing."""
        res = analyze_question_dynamic(ocr_text="", transcript_data=None)

        self.assertEqual(res["detected_subject"]["primary_subject"], "General Academic")
        self.assertTrue(res["needs_manual_review"])
        self.assertTrue(len(res["uncertainty_warnings"]) > 0)
        self.assertEqual(res["given_information"], [])
        self.assertEqual(res["asked_information"], [])

    def test_image_layout_analysis(self):
        """Test spatial layout, quadrant segmentation, and layout notes."""
        # Create a blank 1600x900 image with a simulated diagram box in the right half
        dummy_img = np.zeros((900, 1600, 3), dtype=np.uint8)
        # Draw a white rectangle simulating a diagram in top-right
        dummy_img[100:400, 1000:1400] = 255

        regions = analyze_image_layout_regions(image_input=dummy_img, canvas_w=1600, canvas_h=900)

        self.assertEqual(regions["canvas_size"], [1600, 900])
        self.assertIsNotNone(regions["diagram_bounds"])
        self.assertGreater(len(regions["candidate_free_areas"]), 0)
        self.assertIn("Collision-free placement is not guaranteed", regions["layout_notes"])


if __name__ == "__main__":
    unittest.main()
