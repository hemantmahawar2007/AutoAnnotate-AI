"""
Tests for benchmark preset loading, VirtualUploadedFile duck-typing,
and safe metadata extraction across all file representation types.
"""
import io
import unittest
from pathlib import Path
from modules.file_handler import (
    VirtualUploadedFile,
    get_image_info,
    get_audio_info,
    validate_inputs,
    save_image_safely,
)
from modules.audio_processor import save_audio_safely, validate_audio_file
from app import compute_file_fingerprint


class TestBenchmarkPresetsAndFileHandling(unittest.TestCase):
    def setUp(self):
        self.sample_img = Path("sample_data/sample_question.png")
        if not self.sample_img.exists():
            self.sample_img = Path("sample_question.png")

        self.sample_aud = Path("sample_data/explanation.wav")
        if not self.sample_aud.exists():
            self.sample_aud = Path("explanation.wav")

        self.phys_img = Path("sample_data/physics_inclined_plane.png")
        if not self.phys_img.exists():
            self.phys_img = Path("uploads/Newton’s_Laws__Inclined_Plane_Problem.png")

        self.phys_aud = Path("sample_data/physics_inclined_plane.wav")
        if not self.phys_aud.exists():
            self.phys_aud = Path("physics_explanation.wav")

    def test_virtual_uploaded_file_interface(self):
        """VirtualUploadedFile must satisfy Streamlit UploadedFile and Path protocol."""
        v = VirtualUploadedFile(self.sample_img, "image/png")
        self.assertEqual(v.name, self.sample_img.name)
        self.assertGreater(v.size, 0)
        self.assertEqual(v.type, "image/png")
        self.assertEqual(Path(v), self.sample_img.resolve())

        content = v.read()
        self.assertEqual(len(content), v.size)
        v.seek(0)
        self.assertEqual(v.tell(), 0)
        self.assertEqual(v.getvalue(), content)
        v.close()

    def test_get_image_info_with_all_types(self):
        """get_image_info must handle VirtualUploadedFile, BufferedReader, Path, and str."""
        v = VirtualUploadedFile(self.sample_img, "image/png")
        info_v = get_image_info(v)
        self.assertIsNotNone(info_v)
        self.assertEqual(info_v["width"], 1600)
        self.assertGreater(info_v["size_bytes"], 0)

        # Raw BufferedReader
        with open(self.sample_img, "rb") as f:
            info_f = get_image_info(f)
            self.assertIsNotNone(info_f)
            self.assertEqual(info_f["width"], 1600)
            self.assertGreater(info_f["size_bytes"], 0)

        # Path object
        info_p = get_image_info(self.sample_img)
        self.assertIsNotNone(info_p)
        self.assertEqual(info_p["width"], 1600)

        # str path
        info_s = get_image_info(str(self.sample_img))
        self.assertIsNotNone(info_s)
        self.assertEqual(info_s["width"], 1600)

    def test_get_audio_info_with_all_types(self):
        """get_audio_info must handle VirtualUploadedFile, BufferedReader, Path, and str."""
        v = VirtualUploadedFile(self.sample_aud, "audio/wav")
        info_v = get_audio_info(v)
        self.assertIsNotNone(info_v)
        self.assertEqual(info_v["format"], "WAV")
        self.assertGreater(info_v["size_bytes"], 0)

        # Raw BufferedReader
        with open(self.sample_aud, "rb") as f:
            info_f = get_audio_info(f)
            self.assertIsNotNone(info_f)
            self.assertEqual(info_f["format"], "WAV")
            self.assertGreater(info_f["size_bytes"], 0)

        # Path object
        info_p = get_audio_info(self.sample_aud)
        self.assertIsNotNone(info_p)
        self.assertEqual(info_p["format"], "WAV")

        # str path
        info_s = get_audio_info(str(self.sample_aud))
        self.assertIsNotNone(info_s)
        self.assertEqual(info_s["format"], "WAV")

    def test_save_audio_safely_with_all_types(self):
        """save_audio_safely must not reject valid files due to size checking."""
        v = VirtualUploadedFile(self.sample_aud, "audio/wav")
        saved_v, err_v = save_audio_safely(v)
        self.assertIsNone(err_v)
        self.assertTrue(Path(saved_v).exists())

        with open(self.sample_aud, "rb") as f:
            saved_f, err_f = save_audio_safely(f)
            self.assertIsNone(err_f)
            self.assertTrue(Path(saved_f).exists())

    def test_save_image_safely_with_all_types(self):
        """save_image_safely must handle both VirtualUploadedFile and BufferedReader."""
        v = VirtualUploadedFile(self.sample_img, "image/png")
        saved_v, err_v = save_image_safely(v)
        self.assertIsNone(err_v)
        self.assertTrue(Path(saved_v).exists())

        with open(self.sample_img, "rb") as f:
            saved_f, err_f = save_image_safely(f)
            self.assertIsNone(err_f)
            self.assertTrue(Path(saved_f).exists())

    def test_compute_fingerprint_all_types(self):
        """Fingerprints must be identical for identical file content across types."""
        v = VirtualUploadedFile(self.sample_img, "image/png")
        fp_v = compute_file_fingerprint(v)

        with open(self.sample_img, "rb") as f:
            fp_f = compute_file_fingerprint(f)

        fp_p = compute_file_fingerprint(self.sample_img)
        fp_s = compute_file_fingerprint(str(self.sample_img))

        self.assertEqual(fp_v, fp_f)
        self.assertEqual(fp_v, fp_p)
        self.assertEqual(fp_v, fp_s)

    def test_physics_benchmark_assets(self):
        """Physics benchmark assets must exist and be valid."""
        self.assertTrue(self.phys_img.exists(), f"Physics image not found at {self.phys_img}")
        self.assertTrue(self.phys_aud.exists(), f"Physics audio not found at {self.phys_aud}")

        v_img = VirtualUploadedFile(self.phys_img, "image/png")
        v_aud = VirtualUploadedFile(self.phys_aud, "audio/wav")

        is_ready, msg, flags = validate_inputs(v_img, v_aud)
        self.assertTrue(is_ready)
        self.assertTrue(flags["is_ready"])


if __name__ == "__main__":
    unittest.main()
