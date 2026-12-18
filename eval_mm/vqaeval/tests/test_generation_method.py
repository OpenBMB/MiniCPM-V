import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from eval_mm.vqaeval.eval_utils.getargs import parse_args
from eval_mm.vqaeval.eval_utils.vqa_evaluate import evaluate_VQA


class GenerationMethodTest(TestCase):
    def test_text_vqa_defaults_to_interleaved_generation(self):
        with patch.object(sys, "argv", ["eval.py", "--eval_textVQA"]):
            args = parse_args()

        model = Mock()
        model.generate_with_interleaved.return_value = ["red"]
        dataset = [{"image_path": "sample.jpg", "question": "What color?", "gt_answers": ["red"] * 10}]
        with TemporaryDirectory() as answer_path:
            score = evaluate_VQA(
                model, dataset, "test", "textVQA", "run",
                generate_method=args.generate_method, answer_path=answer_path,
            )

        model.generate_with_interleaved.assert_called_once()
        self.assertEqual(score, 1.0)

    def test_explicit_old_method(self):
        with patch.object(sys, "argv", ["eval.py", "--generate_method", "old"]):
            self.assertEqual(parse_args().generate_method, "old")
