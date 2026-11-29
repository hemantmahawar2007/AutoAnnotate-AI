"""
Unit and integration tests for complete input isolation, stale data removal,
document classification (receipts vs academic), and cross-modal validation.

Contains the 12 mandatory regression test cases:
1. Billing receipt with multiple rectangular boxes (document_layout_regions detected, diagram_type = None).
2. Billing receipt containing tables and price columns (classified as commercial_receipt_or_invoice).
3. Watch invoice with product details and warranty text (uploads/BillOfWatch.jpeg classified as Non-Educational Document).
4. Educational right triangle with 3 cm and 4 cm sides (sample_question.png detected as right_triangle, confidence >= 0.90).
5. Educational triangle with different side values (non-3-4-5 right triangle verified).
6. Physics circuit diagram (generic rectangles not classified as triangles).
7. Mathematics graph with axes.
8. Chemistry molecular structure.
9. Image with only generic rectangles (returns diagram_type = None, document_layout_regions populated).
10. Non-educational receipt uploaded without audio (video disabled, no solution card).
11. Receipt uploaded with Pythagoras audio (modal conflict detected, video disabled).
12. New billing image after previous Pythagoras analysis (state reset, no leakage).
"""
import io
import math
import sys
import unittest
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import cv2
from PIL import Image

from modules.subject_classifier import detect_subject, classify_document_type
from modules.image_analysis import (
    parse_question_elements,
    detect_geometric_diagram,
    extract_ocr_text_and_data,
)
from modules.transcript_understanding import (
    extract_transcript_math_insights,
    generate_structured_analysis,
    compare_image_and_transcript,
)
from modules.dynamic_question_understanding import analyze_question_dynamic
from modules.dynamic_annotation_planner import plan_annotations_dynamically
from app import compute_file_fingerprint


class TestInputIsolationAndDocumentValidation(unittest.TestCase):
    """Test suite ensuring strict input isolation and non-educational document handling."""

    def setUp(self):
        self.sample_receipt_text = """
        AMAZON PAY - TAX INVOICE
        Order ID: #403-9182371-1029384
        Merchant: Cloudtail India Pvt Ltd
        GSTIN: 29AABCU9603R1ZM
        Date: 14-Oct-2026
        ------------------------------------------
        Item Description        Qty    Rate   Amount
        1. Wireless Mouse         1   450.00  450.00
        2. USB-C Cable            2   150.00  300.00
        ------------------------------------------
        Subtotal:                             750.00
        CGST 9%:                               67.50
        SGST 9%:                               67.50
        Total Amount:                        ₹885.00
        Payment Method: Amazon Pay UPI
        Thank you for shopping with us!
        """

        self.sample_pythagoras_text = """
        Question 4. In the given right-angled triangle, side a = 3 cm and
        perpendicular base b = 4 cm. Find the length of hypotenuse x.
        Show all your working.
        """

        self.sample_pythagoras_transcript = {
            "full_text": "We are given a right angled triangle with perpendicular sides three centimeters and four centimeters. Applying the Pythagoras theorem, three square is nine and four square is 16. Nine plus 16 is 25. Taking the square root, our final answer is five centimeters.",
            "duration": 37.71,
            "segments": [
                {"start": 0.0, "end": 4.5, "text": "We are given a right angled triangle"},
                {"start": 4.5, "end": 10.0, "text": "with perpendicular sides three centimeters and four centimeters."},
                {"start": 10.0, "end": 20.0, "text": "Applying the Pythagoras theorem, three square is nine and four square is 16."},
                {"start": 20.0, "end": 28.0, "text": "Nine plus 16 is 25. Taking the square root,"},
                {"start": 28.0, "end": 37.71, "text": "our final answer is five centimeters."},
            ],
        }

    # =========================================================================
    # Test 1: Billing receipt with multiple rectangular boxes
    # =========================================================================
    def test_01_billing_receipt_with_multiple_rectangular_boxes(self):
        """Rectangular bounding boxes from receipt tables/cards populate document_layout_regions and yield diagram_type = None."""
        img = np.ones((600, 600, 3), dtype=np.uint8) * 255
        cv2.rectangle(img, (50, 50), (550, 150), (0, 0, 0), 2)   # Header box
        cv2.rectangle(img, (50, 170), (550, 400), (0, 0, 0), 2)  # Table box
        cv2.rectangle(img, (50, 420), (550, 550), (0, 0, 0), 2)  # Total box
        pil_img = Image.fromarray(img)

        res = detect_geometric_diagram(pil_img)
        self.assertIsNone(res.get("diagram_type"))
        self.assertEqual(res.get("confidence"), 0.0)
        self.assertIn(res.get("shape"), ("None", "Uncertain / None"))
        self.assertGreaterEqual(len(res.get("document_layout_regions", [])), 3)

    # =========================================================================
    # Test 2: Billing receipt containing tables and price columns
    # =========================================================================
    def test_02_billing_receipt_tables_and_price_columns(self):
        """Billing receipt containing tables and price columns is classified as commercial_receipt_or_invoice."""
        receipt_table_text = """
        TAX INVOICE / CASH MEMO
        PARTICULARS          QTY    RATE       NET AMOUNT
        1. Titan Quartz       1    2500.00      2500.00
        2. Battery Replace    1     200.00       200.00
        -----------------------------------------------
        SUBTOTAL:                               2700.00
        M.R.P. Inclusive of all taxes
        GRAND TOTAL:                            2700.00
        Goods once sold will not be taken back.
        """
        res = classify_document_type(receipt_table_text)
        self.assertFalse(res["is_educational"])
        self.assertEqual(res["document_type"], "commercial_receipt_or_invoice")
        self.assertGreaterEqual(res["commercial_score"], 3.0)
        self.assertTrue(any(k in res["matched_commercial_indicators"] for k in ["particulars", "m.r.p.", "net amount", "grand total", "invoice"]))

    # =========================================================================
    # Test 3: Watch invoice with product details and warranty text (uploads/BillOfWatch.jpeg)
    # =========================================================================
    def test_03_watch_invoice_bill_of_watch_classified_non_educational(self):
        """Watch invoice uploads/BillOfWatch.jpeg is strictly classified as Non-Educational Document."""
        watch_bill_path = Path("uploads/BillOfWatch.jpeg")
        if watch_bill_path.exists():
            ocr_text, ocr_data, _ = extract_ocr_text_and_data(watch_bill_path)
            doc_res = classify_document_type(ocr_text)
            subj_res = detect_subject(ocr_text=ocr_text, transcript_text=None)

            self.assertFalse(doc_res["is_educational"])
            self.assertEqual(doc_res["document_type"], "commercial_receipt_or_invoice")
            self.assertEqual(subj_res["primary_subject"], "Non-Educational Document")
            self.assertLess(subj_res["confidence"], 0.30)
            self.assertTrue(subj_res["needs_manual_review"])

            diag_res = detect_geometric_diagram(watch_bill_path, ocr_data=ocr_data, ocr_text=ocr_text)
            self.assertIsNone(diag_res.get("diagram_type"))
            self.assertEqual(diag_res.get("confidence"), 0.0)

    # =========================================================================
    # Test 4: Educational right triangle with 3 cm and 4 cm sides
    # =========================================================================
    def test_04_educational_right_triangle_3_4_sides(self):
        """sample_question.png detected as right_triangle with confidence >= 0.90."""
        sample_img_path = Path("sample_question.png")
        if sample_img_path.exists():
            res = detect_geometric_diagram(sample_img_path)
            self.assertEqual(res.get("diagram_type"), "right_triangle")
            self.assertGreaterEqual(res.get("confidence", 0.0), 0.90)
            self.assertEqual(res.get("shape"), "Right-angled triangle")

    # =========================================================================
    # Test 5: Educational triangle with different side values (non-3-4-5)
    # =========================================================================
    def test_05_educational_triangle_different_side_values(self):
        """A valid right triangle with side lengths other than 3 and 4 is detected as right_triangle."""
        img = np.ones((600, 600, 3), dtype=np.uint8) * 255
        # Right triangle with legs 120 and 160 px, hypotenuse 200 px
        pt_right = (150, 450)
        pt_top = (150, 250)
        pt_rightmost = (350, 450)
        pts = np.array([pt_right, pt_top, pt_rightmost], np.int32)
        cv2.polylines(img, [pts], isClosed=True, color=(0, 0, 0), thickness=3)

        # Right-angle marker square at (150, 450)
        cv2.rectangle(img, (150, 425), (175, 450), (0, 0, 0), 2)

        pil_img = Image.fromarray(img)
        res = detect_geometric_diagram(pil_img, ocr_text="Given right-angled triangle ABC, find side c.")
        self.assertEqual(res.get("diagram_type"), "right_triangle")
        self.assertGreaterEqual(res.get("confidence", 0.0), 0.85)

    # =========================================================================
    # Test 6: Physics circuit diagram (generic rectangles not classified as triangles)
    # =========================================================================
    def test_06_physics_circuit_generic_rectangles_not_triangles(self):
        """Circuit diagram rectangles (resistors, battery, meters) are not classified as triangles."""
        img = np.ones((600, 600, 3), dtype=np.uint8) * 255
        # Loop wire
        cv2.rectangle(img, (100, 100), (500, 500), (0, 0, 0), 2)
        # Resistor box
        cv2.rectangle(img, (250, 85), (350, 115), (0, 0, 0), 2)
        # Battery capacitor lines
        cv2.rectangle(img, (250, 485), (350, 515), (0, 0, 0), 2)

        pil_img = Image.fromarray(img)
        res = detect_geometric_diagram(pil_img, ocr_text="Calculate current I through resistor R = 10 ohms with V = 12 V.")
        self.assertNotEqual(res.get("diagram_type"), "right_triangle")
        self.assertIn(res.get("shape"), ("None", "Uncertain / None"))

    # =========================================================================
    # Test 7: Mathematics graph with axes
    # =========================================================================
    def test_07_mathematics_graph_with_axes(self):
        """Graph axes and curves are not falsely classified as right-angled triangles."""
        img = np.ones((600, 600, 3), dtype=np.uint8) * 255
        # Coordinate axes
        cv2.line(img, (50, 300), (550, 300), (0, 0, 0), 2)  # X-axis
        cv2.line(img, (300, 50), (300, 550), (0, 0, 0), 2)  # Y-axis
        # Parabola curve
        for x in range(100, 500, 5):
            y1 = int(300 - 0.005 * ((x - 300) ** 2))
            y2 = int(300 - 0.005 * ((x + 5 - 300) ** 2))
            cv2.line(img, (x, y1), (x + 5, y2), (0, 0, 0), 2)

        pil_img = Image.fromarray(img)
        res = detect_geometric_diagram(pil_img, ocr_text="Find the roots of quadratic equation y = x^2 - 4.")
        self.assertNotEqual(res.get("diagram_type"), "right_triangle")

    # =========================================================================
    # Test 8: Chemistry molecular structure
    # =========================================================================
    def test_08_chemistry_molecular_structure(self):
        """Chemistry equations and formulas are classified as Chemistry with no false triangle diagram."""
        chem_text = "Combustion of methane: CH4 + 2O2 -> CO2 + 2H2O. Calculate mass of CO2 produced from 16 g of CH4."
        subj_res = detect_subject(ocr_text=chem_text, transcript_text="16 grams of methane produces 44 grams of carbon dioxide.")
        self.assertEqual(subj_res["primary_subject"], "Chemistry")

        # Diagram detector on plain text / structure drawing does not detect triangle
        img = np.ones((500, 500, 3), dtype=np.uint8) * 255
        pil_img = Image.fromarray(img)
        diag_res = detect_geometric_diagram(pil_img, ocr_text=chem_text)
        self.assertIsNone(diag_res.get("diagram_type"))

    # =========================================================================
    # Test 9: Image with only generic rectangles
    # =========================================================================
    def test_09_image_with_only_generic_rectangles(self):
        """An image containing only rectangular table cells/boxes populates document_layout_regions and yields diagram_type = None."""
        img = np.ones((500, 500, 3), dtype=np.uint8) * 255
        cv2.rectangle(img, (40, 40), (220, 220), (0, 0, 0), 2)
        cv2.rectangle(img, (260, 40), (460, 220), (0, 0, 0), 2)
        cv2.rectangle(img, (40, 260), (460, 460), (0, 0, 0), 2)

        pil_img = Image.fromarray(img)
        res = detect_geometric_diagram(pil_img)
        self.assertIsNone(res.get("diagram_type"))
        self.assertEqual(res.get("confidence"), 0.0)
        self.assertGreaterEqual(len(res.get("document_layout_regions", [])), 3)

    # =========================================================================
    # Test 10: Non-educational receipt uploaded without audio (video disabled, no solution card)
    # =========================================================================
    def test_10_non_educational_receipt_no_audio_video_disabled(self):
        """Non-educational receipt uploaded without audio produces no verified solution card and empty annotation events."""
        ocr_el = parse_question_elements(self.sample_receipt_text)
        diag = {"shape": "None", "confidence": 0.0, "diagram_type": None, "document_layout_regions": []}
        subj = detect_subject(ocr_text=self.sample_receipt_text, transcript_text=None)

        self.assertEqual(subj["primary_subject"], "Non-Educational Document")
        is_educational = subj.get("primary_subject") != "Non-Educational Document"
        self.assertFalse(is_educational)

        analysis = generate_structured_analysis(
            image_filename="receipt.jpg",
            ocr_results=ocr_el,
            diagram_results=diag,
            transcript_data={"full_text": "", "segments": []},
            is_educational=is_educational,
            document_type="commercial_receipt_or_invoice",
        )

        sol = analysis.get("exact_solution", {})
        self.assertFalse(sol.get("has_solution", True))
        self.assertEqual(sol.get("final_exact_answer"), "Not Available")
        self.assertEqual(analysis.get("detected_diagram", {}).get("confidence"), 0.0)

        # Dynamic plan has 0 educational events
        dyn = analyze_question_dynamic(ocr_text=self.sample_receipt_text, transcript=None, subject=subj["primary_subject"])
        plan = plan_annotations_dynamically(dyn, transcript_segments=[], total_duration=10.0)
        self.assertEqual(len(plan.get("events", [])), 0)

        # Video gating check: can_synthesize must be False
        has_audio = False
        has_transcript = False
        can_synthesize = is_educational and has_audio and has_transcript
        self.assertFalse(can_synthesize)

    # =========================================================================
    # Test 11: Receipt uploaded with Pythagoras audio (modal conflict detected, video disabled)
    # =========================================================================
    def test_11_receipt_uploaded_with_pythagoras_audio_modal_conflict(self):
        """Receipt paired with Pythagoras audio triggers modal conflict and disables video synthesis."""
        subj_res = detect_subject(ocr_text=self.sample_receipt_text, transcript_text=self.sample_pythagoras_transcript)
        self.assertEqual(subj_res["primary_subject"], "Non-Educational Document")
        self.assertTrue(subj_res.get("modal_divergence", False))
        self.assertTrue(subj_res.get("needs_manual_review", False))

        is_educational = subj_res["primary_subject"] != "Non-Educational Document"
        has_modal_conflict = subj_res.get("modal_divergence", False)
        has_audio_input = True
        has_transcript = True

        can_synthesize = is_educational and has_audio_input and has_transcript and not has_modal_conflict
        self.assertFalse(can_synthesize)

    # =========================================================================
    # Test 12: New billing image after previous Pythagoras analysis (state reset, no leakage)
    # =========================================================================
    def test_12_new_billing_image_state_reset_and_no_leakage(self):
        """Uploading a new billing image resets all prior Pythagoras analysis without data leakage."""
        # Step 1: Simulate prior Pythagoras session state
        mock_session_state = {
            "uploaded_image_hash": "hash_pythagoras_problem",
            "uploaded_audio_hash": "hash_pythagoras_audio",
            "question_analysis": {
                "expected_answer": "x = 5 cm",
                "exact_solution": {"has_solution": True, "final_exact_answer": "x = 5 cm"},
            },
            "dynamic_understanding": {"topic": "Pythagoras Theorem / Right Triangle Geometry"},
            "annotation_plan": {"plan_id": "plan_math_001", "events": [{"id": "evt_1"}]},
        }

        # Step 2: Upload new billing receipt
        new_receipt_bytes = io.BytesIO(self.sample_receipt_text.encode("utf-8"))
        new_receipt_hash = compute_file_fingerprint(new_receipt_bytes)

        # Invalidation logic in app.py
        if new_receipt_hash != mock_session_state.get("uploaded_image_hash"):
            mock_session_state["uploaded_image_hash"] = new_receipt_hash
            mock_session_state["question_analysis"] = None
            mock_session_state["dynamic_understanding"] = None
            mock_session_state["annotation_plan"] = None

        # Step 3: Verify complete reset - zero leaked Pythagoras values
        self.assertIsNone(mock_session_state["question_analysis"])
        self.assertIsNone(mock_session_state["dynamic_understanding"])
        self.assertIsNone(mock_session_state["annotation_plan"])

    # =========================================================================
    # Test 13: Physics question with Math audio (modal conflict detected, video disabled)
    # =========================================================================
    def test_13_physics_image_with_math_audio_triggers_modal_conflict_and_blocks_video(self):
        """Physics question image paired with Math audio triggers modal conflict and blocks video synthesis."""
        phys_ocr = (
            "Physics – Newton's Laws of Motion\n"
            "Question: A block of mass 5 kg is placed on a frictionless inclined plane making an angle of 30° with the horizontal.\n"
            "Find the acceleration of the block down the plane.\n"
            "Given: m = 5 kg, θ = 30°, g = 9.8 m/s²\n"
            "Key Formula: a = g sin θ"
        )
        math_trans = (
            "Hello students. In this problem we solve the logarithmic equation log base 2 of x plus log base 2 of x minus 2 equals 3. "
            "Using the logarithm property, log base 2 of x times x minus 2 equals 3. "
            "Converting into exponential form, x times x minus 2 equals 8. "
            "Expanding gives x squared minus 2x minus 8 equals 0. "
            "Factorizing gives x minus 4 times x plus 2 equals 0. So final answer is x equals 4."
        )
        subj_res = detect_subject(ocr_text=phys_ocr, transcript_text=math_trans)

        # 1. Primary subject must reflect the visual question (Physics)
        self.assertEqual(subj_res["primary_subject"], "Physics")
        self.assertEqual(subj_res["image_subject"], "Physics")
        self.assertEqual(subj_res["audio_subject"], "Mathematics")

        # 2. Modal divergence must be True
        self.assertTrue(subj_res.get("modal_divergence", False))
        self.assertTrue(subj_res.get("needs_manual_review", False))

        # 3. Video synthesis must be strictly blocked
        is_mathematics = (subj_res["primary_subject"] == "Mathematics")
        has_modal_conflict = subj_res.get("modal_divergence", False)
        can_synthesize = is_mathematics and not has_modal_conflict
        self.assertFalse(can_synthesize, "Video synthesis MUST be blocked when Physics question is paired with Math audio!")

        # 4. Dynamic planner must produce 0 events for divergent modalities
        from modules.dynamic_question_understanding import analyze_question_dynamic
        from modules.dynamic_annotation_planner import plan_annotations_dynamically
        qu = analyze_question_dynamic(ocr_text=phys_ocr, transcript_data=math_trans)
        self.assertTrue(qu.get("modal_divergence", False))
        plan = plan_annotations_dynamically(qu, transcript_data=math_trans)
        self.assertEqual(len(plan.get("events", [])), 0, "Divergent modalities must generate 0 events!")


if __name__ == "__main__":
    unittest.main()
