"""Verified CPU inference for one local Rock, Paper, or Scissors image."""

import argparse
from contextlib import contextmanager
import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter_ns
from zipfile import BadZipFile

from PIL import Image, ImageOps
import tensorflow as tf

from .artifacts import (
    BASELINE_EXPORT_SHA256, BASELINE_MODEL_SHA256, COMPARISON, CPU, FINAL_RESULTS, REPOSITORY,
    _load_cpu_model, _object, _require_fields, _verified_local_runtime, _verified_records,
    digest, extract_verified, filesystem_path, json_bytes, load_pretest_approval, model_export,
)
from .model import checked_scores
from .preprocessing import preprocess


DEFAULT_BUNDLE = model_export(REPOSITORY, "baseline-001")
DEFAULT_APPROVAL = REPOSITORY / COMPARISON / "pretest_approval.json"
DEFAULT_SELECTION = REPOSITORY / COMPARISON / "selection.json"
DEFAULT_COMPLETION = REPOSITORY / FINAL_RESULTS / "baseline_001_epoch_12/completed.json"
APPROVAL_SHA256 = "2cd6e87ba666e16ee6ce41c0f4de179111ffca429e36ed8a2e269e94d58bff29"
COMPLETION_SHA256 = "bbbac3bd7d8e6e2f76e23806a6733c31f1351f138b6febc593b80f8c02a0b7f2"
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 24_000_000
IMAGE_FORMATS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG"}
LIMITATIONS = (
    "The model was trained on hand gestures in limited lighting and framing with green backgrounds. "
    "Softmax scores are uncalibrated and can be high for unfamiliar images."
)


class BundleError(ValueError):
    """The frozen model or its approval evidence could not be verified or loaded."""


class ImageInputError(ValueError):
    """The input file does not meet the still-image contract."""


class PredictionError(RuntimeError):
    """A verified model could not return a valid score vector."""


def _read_image(path):
    if path is None:
        raise ImageInputError("Choose one PNG, JPG, or JPEG image.")
    path = filesystem_path(path)
    try:
        if not path.is_file():
            raise FileNotFoundError
        expected = IMAGE_FORMATS.get(path.suffix.lower())
        if expected is None:
            raise ImageInputError("Unsupported file extension. Choose a PNG, JPG, or JPEG image.")
        with path.open("rb") as stream:
            payload = stream.read(MAX_IMAGE_BYTES + 1)
    except FileNotFoundError as error:
        raise ImageInputError("Image file not found. Choose an existing image file.") from error
    except OSError as error:
        raise ImageInputError("Cannot read the image file. Check the file permissions.") from error
    if len(payload) > MAX_IMAGE_BYTES:
        raise ImageInputError("Image exceeds the 10 MiB file size limit. Choose a smaller file.")
    return payload, expected


@contextmanager
def _validated_image(payload, expected):
    """Check format and image size before either consumer decodes the pixels."""
    try:
        with Image.open(BytesIO(payload), formats=("PNG", "JPEG")) as image:
            if image.format != expected:
                raise ImageInputError("The image format does not match its file extension.")
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise ImageInputError("Image exceeds the 24 megapixel limit. Resize it and try again.")
            if getattr(image, "is_animated", False):
                raise ImageInputError("Choose a single still image. Animated PNGs are unsupported.")
            yield image
    except ImageInputError:
        raise
    except Image.DecompressionBombError as error:
        raise ImageInputError("Image exceeds the pixel limit. Resize it and try again.") from error
    except (OSError, SyntaxError, ValueError) as error:
        raise ImageInputError("The image is corrupt or is not a supported PNG or JPEG file.") from error


class Predictor:
    """Own the loaded model and serialize access to its inference call."""

    def __init__(self, model, contract, checkpoint_sha256):
        self._model = model
        self._contract = contract
        self.checkpoint_sha256 = checkpoint_sha256
        self._labels = tuple(sorted(contract["class_mapping"], key=contract["class_mapping"].get))
        self._prediction_lock = Lock()

    def predict_path(self, path):
        start = perf_counter_ns()
        payload, expected = _read_image(path)
        with _validated_image(payload, expected), tf.device(CPU):
            batch = preprocess(BytesIO(payload), self._contract)[None]
        try:
            with self._prediction_lock, tf.device(CPU):
                vector = checked_scores(self._model, batch)[0]
        except (ValueError, RuntimeError, tf.errors.OpError) as error:
            raise PredictionError("The model could not score this image. Restart and try again.") from error
        predicted = self._labels[int(vector.argmax())]
        scores = dict(zip(self._labels, map(float, vector), strict=True))
        return {
            "predicted_class": predicted, "scores": scores,
            "elapsed_ms": (perf_counter_ns() - start) / 1_000_000,
            "image_sha256": digest(payload), "checkpoint_sha256": self.checkpoint_sha256,
        }

    def preview_path(self, path):
        """Render a bounded, oriented preview separately from inference."""
        payload, expected = _read_image(path)
        with _validated_image(payload, expected) as image:
            preview = ImageOps.exif_transpose(image).convert("RGB")
        preview.thumbnail((900, 640), Image.Resampling.BILINEAR)
        preview.info.clear()
        return preview


def _verified_completion(path):
    payload = filesystem_path(path).read_bytes()
    if digest(payload) != COMPLETION_SHA256:
        raise ValueError("Phase 9 completion record checksum mismatch")
    record = _object(payload, "Phase 9 completion record")
    _require_fields(record, {
        "schema_version": 1, "run_id": "baseline-001", "best_epoch": 12, "test_count": 328,
        "checkpoint_sha256": BASELINE_MODEL_SHA256, "verification_status": "passed",
        "targets_passed": False,
    }, "Phase 9 completion record")
    return record


def load_predictor(bundle=DEFAULT_BUNDLE, *, approval_path=DEFAULT_APPROVAL, selection_path=DEFAULT_SELECTION,
                   completion_path=DEFAULT_COMPLETION):
    """Verify the approved export and load only its evaluated checkpoint."""
    bundle = filesystem_path(bundle)
    if not bundle.is_file():
        raise BundleError("The frozen model export bundle is missing. Restore the verified baseline ZIP.")
    try:
        completion = _verified_completion(completion_path)
        with TemporaryDirectory() as temp:
            directory = Path(temp) / "baseline"
            manifest = extract_verified(bundle, BASELINE_EXPORT_SHA256, directory, "manifest.json")
            config, contract, run, _ = _verified_records(directory, manifest)
            identities = {
                "export_sha256": BASELINE_EXPORT_SHA256,
                "checkpoint_sha256": manifest["files"]["best.keras"],
                "split_sha256": run["split_sha256"],
                "contract_sha256": digest(json_bytes(contract)),
                "class_mapping": contract["class_mapping"],
            }
            _require_fields(run, {
                "run_id": completion["run_id"], "best_epoch": completion["best_epoch"],
                "best_model_sha256": completion["checkpoint_sha256"],
            }, "Evaluated checkpoint")
            load_pretest_approval(approval_path, selection_path, identities, expected_sha256=APPROVAL_SHA256)
            _verified_local_runtime()
            model, _ = _load_cpu_model(directory / "best.keras", config)
        return Predictor(model, contract, identities["checkpoint_sha256"])
    except (OSError, ValueError, KeyError, RuntimeError, BadZipFile, tf.errors.OpError) as error:
        raise BundleError(f"Cannot start with the frozen export. Check the model, approval files and pinned runtime. {error}") from error


def main():
    parser = argparse.ArgumentParser(description="Predict a gesture from one local PNG or JPEG file.", epilog=LIMITATIONS)
    parser.add_argument("image", type=Path, help="Path to a PNG, JPG, or JPEG image")
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE, help="Path to the verified baseline export ZIP")
    parser.add_argument("--json", action="store_true", help="Output unrounded scores and artifact identities as JSON")
    args = parser.parse_args()
    try:
        result = load_predictor(args.bundle).predict_path(args.image)
    except (BundleError, ImageInputError, PredictionError) as error:
        parser.exit(1, f"Error: {error}\n")
    if args.json:
        print(json.dumps(result, allow_nan=False))
        return
    print(f"Prediction  {result['predicted_class'].capitalize()}")
    for name, score in result["scores"].items():
        print(f"{name.capitalize():9} {score:.2%}")
    print(f"Prediction time  {result['elapsed_ms']:.2f} ms")
    print(LIMITATIONS)


if __name__ == "__main__":
    main()
