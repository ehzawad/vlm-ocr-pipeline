"""Checks that need no model: python -m unittest discover tests"""
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import convert_adapter
import ocr
import routing

BENGALI = "<doclang><text>বাংলাদেশের রাজধানী ঢাকা একটি প্রাচীন শহর</text></doclang>"
ENGLISH = "<doclang><text>Delivery note for the central store</text></doclang>"
ROMANIZED = "<doclang><text>আমার সোনার বাংলা আমি তোমায় ভালোবাসি চিরদিন তোমার আকাশ তোমার বাতাস আমার প্রাণে বাজায় বাঁশি ami tumi amar</text></doclang>"


def router():
    r = routing.Router.__new__(routing.Router)
    r.limits = {"bengali_min_share": 0.326, "banglish_min_hits": 3, "banglish_min_ratio": 0.2}
    r.lexicon = {hashlib.sha1(w.encode()).hexdigest() for w in ("ami", "tumi", "amar")}
    r.repair = lambda s: s
    return r


class Routing(unittest.TestCase):
    def test_bengali_page_keeps_the_adapter(self):
        self.assertIsNone(router().base_reason(BENGALI, True))

    def test_english_page_goes_to_the_base_model(self):
        self.assertEqual(router().base_reason(ENGLISH, True), "not mostly Bengali script")

    def test_unfinished_or_broken_output_goes_to_the_base_model(self):
        self.assertEqual(router().base_reason(BENGALI, False), "invalid or unfinished output")
        self.assertEqual(router().base_reason("<doclang><text>বাংলা", True), "invalid or unfinished output")

    def test_romanized_bengali_goes_to_the_base_model(self):
        self.assertEqual(router().base_reason(ROMANIZED, True), "romanized Bengali")

    def test_unreadable_doclang_still_gives_its_text(self):
        markdown, quality = router().to_markdown("<doclang><text>Total 159")
        self.assertEqual((markdown, quality), ("Total 159", "plain text"))


class Loops(unittest.TestCase):
    def test_repeats_are_found(self):
        self.assertTrue(ocr.is_loop(["a", "b", "c"] * 200))

    def test_normal_text_is_not_a_loop(self):
        self.assertFalse(ocr.is_loop([str(n) for n in range(600)]))


class Names(unittest.TestCase):
    def test_same_name_with_other_extension_does_not_collide(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in ("a.png", "a.jpg", "b.pdf", "notes.txt"):
                (Path(folder) / name).touch()
            self.assertEqual(sorted(ocr.find_inputs([folder])), ["a_jpg", "a_png", "b"])


class Adapter(unittest.TestCase):
    def test_permute_matches_the_order_used_by_llama_cpp(self):
        # one head of size 4: llama.cpp wants rows 0,2,1,3 because Transformers splits the rotary pairs into halves
        self.assertEqual(convert_adapter.permute(np.arange(4).reshape(4, 1), 1).ravel().tolist(), [0, 2, 1, 3])


if __name__ == "__main__":
    unittest.main()
