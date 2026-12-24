import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

import src.evaluate_transfer as evaluate_transfer


class EvaluateTransferCliTests(unittest.TestCase):
    def test_main_routes_each_generated_direction_to_its_target_reference(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model_dir = root / "export"
            model_dir.mkdir()
            (model_dir / "model_pretrained.ts").touch()
            config_path = model_dir / "model_config.yaml"
            config_path.write_text(
                yaml.safe_dump(
                    {
                        "preprocess": {"sampling_rate": 16000},
                        "data": {"instrument_classes": {"flute": 0, "violin": 1}},
                        "model": {"n_instruments": 2},
                        "eval": {"window_len": 1.0, "hop_len": 0.5},
                    }
                ),
                encoding="utf-8",
            )

            input_a = root / "input_a"
            input_b = root / "input_b"
            reference_a = root / "reference_a"
            reference_b = root / "reference_b"
            for directory in (input_a, input_b, reference_a, reference_b):
                directory.mkdir()
                (directory / "clip.wav").touch()

            output_a_to_b = root / "generated_a_to_b"
            output_b_to_a = root / "generated_b_to_a"
            generated_calls = []
            evaluated_references = []

            def fake_generate(
                source_dir,
                source_files,
                output_dir,
                model,
                config,
                device,
                instrument_id,
                overwrite,
            ):
                generated_calls.append((source_dir, instrument_id))
                return [output_dir / f"{source_dir.name}.wav"]

            def fake_evaluate(
                generated_files,
                reference_dir,
                extractor,
                sampling_rate,
                window_len,
                hop_len,
                batch_size,
            ):
                evaluated_references.append(reference_dir)
                return {"FAD": 1.0, "KID": 0.1}

            fake_generator_module = types.ModuleType("generate")
            fake_generator_module.load_model = lambda model_path, device: object()
            argv = [
                "evaluate_transfer.py",
                "--model-dir", str(model_dir),
                "--input-a-dir", str(input_a),
                "--input-b-dir", str(input_b),
                "--reference-a-dir", str(reference_a),
                "--reference-b-dir", str(reference_b),
                "--class-a", "flute",
                "--class-b", "violin",
                "--output-a-to-b", str(output_a_to_b),
                "--output-b-to-a", str(output_b_to_a),
                "--device", "cpu",
            ]

            with (
                patch.object(sys, "argv", argv),
                patch.dict(sys.modules, {"generate": fake_generator_module}),
                patch.object(evaluate_transfer, "generate_direction", side_effect=fake_generate),
                patch.object(evaluate_transfer, "EmbeddingExtractor", return_value=object()),
                patch.object(evaluate_transfer, "evaluate_unpaired", side_effect=fake_evaluate),
            ):
                evaluate_transfer.main()

            self.assertEqual(generated_calls, [(input_a, 1), (input_b, 0)])
            self.assertEqual(evaluated_references, [reference_b, reference_a])
            with (output_a_to_b / "metrics.json").open(encoding="utf-8") as report_file:
                report_a_to_b = json.load(report_file)
            with (output_b_to_a / "metrics.json").open(encoding="utf-8") as report_file:
                report_b_to_a = json.load(report_file)
            self.assertEqual(report_a_to_b["direction"], "flute->violin")
            self.assertEqual(report_a_to_b["reference_directory"], str(reference_b))
            self.assertEqual(report_b_to_a["direction"], "violin->flute")
            self.assertEqual(report_b_to_a["reference_directory"], str(reference_a))


if __name__ == "__main__":
    unittest.main()
