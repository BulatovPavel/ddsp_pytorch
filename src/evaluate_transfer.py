#!/usr/bin/env python3
"""Generate and evaluate DDSP timbre transfer in both directions."""

import argparse
import json
import logging
import os
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for import_path in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

from data_utils import AUDIO_EXTENSIONS, setup_logging
from embeddings import EmbeddingExtractor
from evaluate import extract_embeddings_for_files
from metrics.distribution_metrics import compute_fad, compute_kid


def collect_audio_files(path: Path, allow_file: bool = False) -> List[Path]:
    if path.is_file():
        if allow_file and path.suffix.lower() in AUDIO_EXTENSIONS:
            return [path]
        raise ValueError(f"Expected an audio directory, got file: {path}")
    if not path.is_dir():
        raise NotADirectoryError(f"Audio path does not exist: {path}")
    files = sorted(
        file_path for file_path in path.rglob("*")
        if file_path.is_file() and file_path.suffix.lower() in AUDIO_EXTENSIONS
    )
    if not files:
        raise ValueError(f"No supported audio files found in {path}")
    return files


def find_export_files(
    export_dir: Path,
    config_override: Optional[Path] = None,
) -> Tuple[Path, Path]:
    if not export_dir.is_dir():
        raise NotADirectoryError(f"Export directory does not exist: {export_dir}")

    models = sorted(export_dir.glob("*_pretrained.ts"))
    if len(models) != 1:
        raise ValueError(
            f"Expected exactly one *_pretrained.ts in {export_dir}; "
            f"found {len(models)} model(s)."
        )
    if config_override is not None:
        if not config_override.is_file():
            raise FileNotFoundError(f"Config file does not exist: {config_override}")
        return models[0], config_override

    configs = sorted(export_dir.glob("*_config.yaml"))
    if len(configs) != 1:
        raise ValueError(
            f"Expected exactly one *_config.yaml in {export_dir}; "
            f"found {len(configs)} config(s). Pass --config to select one."
        )
    return models[0], configs[0]


def paths_overlap(first: Path, second: Path) -> bool:
    first = first.resolve()
    second = second.resolve()
    return first == second or first in second.parents or second in first.parents


def output_paths_for(
    output_dir: Path,
    source_dir: Path,
    source_files: Sequence[Path],
) -> List[Path]:
    destinations = [
        output_dir / file_path.relative_to(source_dir).with_suffix(".wav")
        for file_path in source_files
    ]
    if len(set(destinations)) != len(destinations):
        raise ValueError(
            f"Input files in {source_dir} map to duplicate WAV output names."
        )
    normalized = [os.path.normcase(str(path.resolve())) for path in destinations]
    if len(set(normalized)) != len(normalized):
        raise ValueError(
            f"Input files in {source_dir} map to colliding WAV output names."
        )
    return destinations


def generate_direction(
    source_dir: Path,
    source_files: Sequence[Path],
    output_dir: Path,
    model: torch.jit.ScriptModule,
    config: dict,
    device: torch.device,
    instrument_id: int,
    overwrite: bool,
) -> List[Path]:
    from generate import process_file

    output_dir.mkdir(parents=True, exist_ok=True)
    final_paths = output_paths_for(output_dir, source_dir, source_files)
    existing_paths = [path for path in final_paths if path.exists()]
    if existing_paths and not overwrite:
        raise FileExistsError(
            f"Output already exists: {existing_paths[0]}. "
            "Choose empty output folders or pass --overwrite."
        )

    with tempfile.TemporaryDirectory(prefix=".ddsp_transfer_", dir=str(output_dir)) as temp:
        temp_dir = Path(temp)
        for input_path, final_path in zip(source_files, final_paths):
            relative_path = input_path.relative_to(source_dir).with_suffix(".wav")
            pending_path = temp_dir / relative_path
            pending_path.parent.mkdir(parents=True, exist_ok=True)
            process_file(
                input_audio_path=input_path,
                output_dir=pending_path.parent,
                model=model,
                config=config,
                device=device,
                instrument_id=instrument_id,
            )
            if not pending_path.is_file():
                raise RuntimeError(f"Generation failed for {input_path}")
            final_path.parent.mkdir(parents=True, exist_ok=True)
            pending_path.replace(final_path)
            logging.info("Renamed generated audio to its original name: %s", final_path)

    return final_paths


def evaluate_unpaired(
    generated_files: Sequence[Path],
    reference_dir: Path,
    extractor: EmbeddingExtractor,
    sampling_rate: int,
    window_len: float,
    hop_len: float,
    batch_size: int,
) -> Dict[str, object]:
    reference_files = collect_audio_files(reference_dir, allow_file=True)
    reference_embeddings = extract_embeddings_for_files(
        reference_files,
        extractor,
        sampling_rate,
        window_len,
        hop_len,
        batch_size,
    )
    generated_embeddings = extract_embeddings_for_files(
        list(generated_files),
        extractor,
        sampling_rate,
        window_len,
        hop_len,
        batch_size,
    )

    if reference_embeddings.ndim != 2 or generated_embeddings.ndim != 2:
        raise ValueError("Embedding extraction returned an invalid array shape.")
    if reference_embeddings.shape[0] < 2 or generated_embeddings.shape[0] < 2:
        raise ValueError(
            "FAD/KID require at least two embedding windows in both sets; "
            f"got {reference_embeddings.shape[0]} reference and "
            f"{generated_embeddings.shape[0]} generated."
        )

    return {
        "FAD": compute_fad(reference_embeddings, generated_embeddings),
        "KID": compute_kid(reference_embeddings, generated_embeddings),
        "reference_embedding_count": int(reference_embeddings.shape[0]),
        "generated_embedding_count": int(generated_embeddings.shape[0]),
        "reference_file_count": len(reference_files),
        "generated_file_count": len(generated_files),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate A-to-B and B-to-A from one exported multi-instrument DDSP model, "
            "then compute unpaired FAD/KID against each target domain."
        )
    )
    parser.add_argument("--model-dir", type=Path, required=True, help="Export folder.")
    parser.add_argument("--config", type=Path, default=None, help="Optional model YAML.")
    parser.add_argument("--input-a-dir", type=Path, required=True)
    parser.add_argument("--input-b-dir", type=Path, required=True)
    parser.add_argument(
        "--reference-a-dir",
        type=Path,
        required=True,
        help="Real A audio used to evaluate B-to-A.",
    )
    parser.add_argument(
        "--reference-b-dir",
        type=Path,
        required=True,
        help="Real B audio used to evaluate A-to-B.",
    )
    parser.add_argument("--class-a", required=True, help="Class name for domain A.")
    parser.add_argument("--class-b", required=True, help="Class name for domain B.")
    parser.add_argument("--output-a-to-b", type=Path, required=True)
    parser.add_argument("--output-b-to-a", type=Path, required=True)
    parser.add_argument(
        "--emb-model",
        choices=("panns", "vggish"),
        default=None,
        help="Embedding model; defaults to eval.emb_model in the export config.",
    )
    parser.add_argument("--device", default=None, help="cpu, cuda, or cuda:0.")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--window-len", type=float, default=None)
    parser.add_argument("--hop-len", type=float, default=None)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace generated files with the same output names.",
    )
    parser.add_argument("--log-file", type=Path, default=None)
    args = parser.parse_args()

    setup_logging(log_file=args.log_file)
    model_path, config_path = find_export_files(args.model_dir, args.config)
    with config_path.open("r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    preprocess_config = config.get("preprocess", {})
    sampling_rate = preprocess_config.get("sampling_rate")
    classes = config.get("data", {}).get("instrument_classes", {})
    if not isinstance(sampling_rate, int) or sampling_rate <= 0:
        raise ValueError(f"Invalid preprocess.sampling_rate in {config_path}")
    if args.class_a not in classes or args.class_b not in classes:
        raise ValueError(
            f"Class labels must exist in data.instrument_classes: {list(classes)}"
        )
    if args.class_a == args.class_b:
        raise ValueError("--class-a and --class-b must name different classes.")
    class_a_id = classes[args.class_a]
    class_b_id = classes[args.class_b]
    if class_a_id == class_b_id:
        raise ValueError("The two class labels must map to different instrument IDs.")
    instrument_count = config.get("model", {}).get("n_instruments")
    for label, class_id in ((args.class_a, class_a_id), (args.class_b, class_b_id)):
        if not isinstance(class_id, int) or class_id < 0:
            raise ValueError(f"Invalid class ID for {label!r}: {class_id!r}")
        if instrument_count is not None and class_id >= instrument_count:
            raise ValueError(
                f"Class ID for {label!r} is {class_id}, but the model has "
                f"n_instruments={instrument_count}."
            )

    input_a_files = collect_audio_files(args.input_a_dir)
    input_b_files = collect_audio_files(args.input_b_dir)
    outputs = (args.output_a_to_b, args.output_b_to_a)
    protected_dirs = (
        args.input_a_dir,
        args.input_b_dir,
        args.reference_a_dir,
        args.reference_b_dir,
        args.model_dir,
    )
    collect_audio_files(args.reference_a_dir, allow_file=True)
    collect_audio_files(args.reference_b_dir, allow_file=True)
    for index, output_dir in enumerate(outputs):
        if (output_dir / "metrics.json").exists() and not args.overwrite:
            raise FileExistsError(
                f"Metrics report already exists: {output_dir / 'metrics.json'}. "
                "Choose empty output folders or pass --overwrite."
            )
        if any(paths_overlap(output_dir, path) for path in protected_dirs):
            raise ValueError(
                f"Output directory overlaps an input, reference, or model directory: "
                f"{output_dir}"
            )
        if any(paths_overlap(output_dir, other) for other in outputs[index + 1:]):
            raise ValueError("The two output directories must not overlap.")
        input_dir, input_files = (
            (args.input_a_dir, input_a_files)
            if index == 0
            else (args.input_b_dir, input_b_files)
        )
        existing_outputs = [
            path
            for path in output_paths_for(output_dir, input_dir, input_files)
            if path.exists()
        ]
        if existing_outputs and not args.overwrite:
            raise FileExistsError(
                f"Output already exists: {existing_outputs[0]}. "
                "Choose empty output folders or pass --overwrite."
            )

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    from generate import load_model

    model = load_model(model_path, device)
    generated_a_to_b = generate_direction(
        args.input_a_dir,
        input_a_files,
        args.output_a_to_b,
        model,
        config,
        device,
        class_b_id,
        args.overwrite,
    )
    generated_b_to_a = generate_direction(
        args.input_b_dir,
        input_b_files,
        args.output_b_to_a,
        model,
        config,
        device,
        class_a_id,
        args.overwrite,
    )

    eval_config = config.get("eval", {})
    embedding_model = args.emb_model or eval_config.get("emb_model", "vggish")
    if embedding_model not in ("panns", "vggish"):
        raise ValueError(
            f"Unsupported eval embedding model {embedding_model!r}; use panns or vggish."
        )
    batch_size = (
        args.batch_size
        if args.batch_size is not None
        else eval_config.get("batch_size", 32)
    )
    if batch_size <= 0:
        raise ValueError("--batch-size must be positive.")
    window_len = (
        args.window_len
        if args.window_len is not None
        else eval_config.get("window_len", 1.0)
    )
    hop_len = (
        args.hop_len
        if args.hop_len is not None
        else eval_config.get("hop_len", 0.5)
    )
    if window_len <= 0 or hop_len <= 0:
        raise ValueError("eval.window_len and eval.hop_len must be positive.")
    extractor = EmbeddingExtractor(embedding_model, device)

    results = (
        (
            args.output_a_to_b,
            args.class_a,
            args.class_b,
            args.input_a_dir,
            args.reference_b_dir,
            generated_a_to_b,
        ),
        (
            args.output_b_to_a,
            args.class_b,
            args.class_a,
            args.input_b_dir,
            args.reference_a_dir,
            generated_b_to_a,
        ),
    )
    for (
        output_dir,
        source_class,
        target_class,
        input_dir,
        reference_dir,
        generated_files,
    ) in results:
        metrics = evaluate_unpaired(
            generated_files,
            reference_dir,
            extractor,
            sampling_rate,
            window_len,
            hop_len,
            batch_size,
        )
        report = {
            "direction": f"{source_class}->{target_class}",
            "input_directory": str(input_dir),
            "reference_directory": str(reference_dir),
            "metrics": metrics,
        }
        report_path = output_dir / "metrics.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open("w", encoding="utf-8") as report_file:
            json.dump(report, report_file, indent=2, ensure_ascii=False, allow_nan=False)
        logging.info("%s metrics: %s", target_class, report_path)


if __name__ == "__main__":
    main()
