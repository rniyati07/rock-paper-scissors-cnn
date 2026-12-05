"""TP-21 and TP-22 tests with temporary image and artifact fixtures."""

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image, PngImagePlugin
import pytest

from src.rps import inference
from src.rps.app import _Session, _uploaded_file, launch_local, local_app
from src.rps.artifacts import BASELINE_MODEL_SHA256, REPOSITORY, digest, json_bytes, sha256_file
from src.rps.inference import DEFAULT_BUNDLE, load_predictor

def save_image(path, *, size=(12, 8), orientation=None):
    image = Image.new("RGB", size, color=(40, 100, 180))
    if orientation is None:
        image.save(path)
    else:
        exif = image.getexif()
        exif[274] = orientation
        image.save(path, exif=exif)
    return path


@pytest.fixture
def predictor(monkeypatch):
    contract = {
        "schema_version": 1, "height": 96, "width": 144, "pad_value": 128, "color_mode": "RGB",
        "exif_transpose": True, "resize": "bilinear", "padding": "center_constant", "scale_divisor": 255,
        "class_mapping": {"rock": 0, "paper": 1, "scissors": 2},
    }

    def score(model, tensor):
        assert tensor.shape == (1, 96, 144, 3)
        assert tensor.dtype.as_numpy_dtype == np.float32
        assert 0 <= tensor.numpy().min() <= tensor.numpy().max() <= 1
        return np.array([[0.2499999, 0.5000001, 0.25]], dtype=np.float32)

    monkeypatch.setattr(inference, "checked_scores", score)
    return inference.Predictor(object(), contract, "a" * 64)


@pytest.mark.parametrize("suffix", [".png", ".jpg", ".jpeg", ".PNG"])
def test_shared_predictor_returns_unrounded_scores(predictor, tmp_path, suffix):
    path = save_image(tmp_path / f"gesture{suffix}")
    result = predictor.predict_path(path)
    assert result["predicted_class"] == "paper"
    assert list(result["scores"]) == ["rock", "paper", "scissors"]
    assert result["scores"]["paper"] == float(np.float32(0.5000001))
    assert result["elapsed_ms"] >= 0
    assert result["image_sha256"] == digest(path.read_bytes())


def test_preview_transposes_exif_without_changing_source_bytes(predictor, tmp_path):
    path = save_image(tmp_path / "oriented.jpg", size=(12, 8), orientation=6)
    original = path.read_bytes()
    with predictor.preview_path(path) as preview:
        assert preview.size == (8, 12)
        assert preview.mode == "RGB"
    assert path.read_bytes() == original
    assert predictor.predict_path(path)["image_sha256"] == digest(original)


@pytest.mark.parametrize(("name", "body", "message"), [
    ("absent.png", None, "not found"),
    ("invalid.png", b"not an image", "corrupt"),
    ("wrong.gif", b"GIF", "PNG"),
])
def test_rejects_missing_corrupt_and_unsupported(predictor, tmp_path, name, body, message):
    path = tmp_path / name
    if body is not None:
        path.write_bytes(body)
    with pytest.raises(inference.ImageInputError, match=message):
        predictor.predict_path(path)


def test_rejects_mislabeled_and_animated(predictor, tmp_path):
    mislabeled = tmp_path / "mislabeled.jpg"
    Image.new("RGB", (2, 2)).save(mislabeled, format="PNG")
    with pytest.raises(inference.ImageInputError, match="does not match"):
        predictor.predict_path(mislabeled)
    animated = tmp_path / "animated.png"
    Image.new("RGB", (2, 2), "red").save(animated, save_all=True,
                                        append_images=[Image.new("RGB", (2, 2), "blue")])
    with pytest.raises(inference.ImageInputError, match="still image"):
        predictor.predict_path(animated)


def test_byte_limit_inclusive_and_overflow(predictor, tmp_path, monkeypatch):
    path = save_image(tmp_path / "boundary.png")
    size = path.stat().st_size
    monkeypatch.setattr(inference, "MAX_IMAGE_BYTES", size)
    assert predictor.predict_path(path)["predicted_class"] == "paper"
    monkeypatch.setattr(inference, "MAX_IMAGE_BYTES", size - 1)
    with pytest.raises(inference.ImageInputError, match="file size"):
        predictor.predict_path(path)


def test_pixel_limit_inclusive_and_overflow(predictor, tmp_path, monkeypatch):
    path = save_image(tmp_path / "boundary.png", size=(10, 12))
    monkeypatch.setattr(inference, "MAX_IMAGE_PIXELS", 120)
    assert predictor.predict_path(path)["predicted_class"] == "paper"
    monkeypatch.setattr(inference, "MAX_IMAGE_PIXELS", 119)
    with pytest.raises(inference.ImageInputError, match="pixel limit"):
        predictor.predict_path(path)


def test_approved_maximum_size_image(predictor, tmp_path):
    path = tmp_path / "maximum.png"
    image = Image.new("RGB", (6000, 4000), "green")
    image.save(path)
    info = PngImagePlugin.PngInfo()
    info.add(b"rpSc", bytes(inference.MAX_IMAGE_BYTES - path.stat().st_size - 12))
    image.save(path, pnginfo=info)
    assert path.stat().st_size == inference.MAX_IMAGE_BYTES
    assert predictor.predict_path(path)["predicted_class"] == "paper"
    with path.open("ab") as stream:
        stream.write(b"\x00")
    with pytest.raises(inference.ImageInputError, match="file size"):
        predictor.predict_path(path)


def test_upload_paths_are_scoped_and_session_revisions_are_independent(tmp_path):
    upload_root = (tmp_path / "uploads").resolve()
    upload_root.mkdir()
    selected = save_image(upload_root / "a.png")
    assert _uploaded_file(str(selected), upload_root) == selected
    for bad in (tmp_path / "other.png", upload_root / ".." / "other.png"):
        with pytest.raises(inference.ImageInputError, match="file picker"):
            _uploaded_file(str(bad), upload_root)
    first = _Session()
    second = _Session()
    token = first.select("first")
    first.select("replacement")
    assert token != first.revision
    assert first.allows("replacement") and not first.allows("first")
    first.select(None)
    assert not first.allows("replacement")
    assert second.revision == 0 and second.allows("first")


def test_header_only_truncation_fails_preview_and_prediction(predictor, tmp_path):
    stream = BytesIO()
    Image.new("RGB", (12, 8)).save(stream, format="PNG")
    path = tmp_path / "truncated.png"
    raw = stream.getvalue()
    path.write_bytes(raw[:raw.index(b"IDAT") + 5])
    for action in (predictor.preview_path, predictor.predict_path):
        with pytest.raises(inference.ImageInputError, match="corrupt"):
            action(path)


def test_completion_requires_pinned_technical_pass(tmp_path, monkeypatch):
    record = tmp_path / "completed.json"
    value = {"schema_version": 1, "run_id": "baseline-001", "best_epoch": 12, "test_count": 328,
             "checkpoint_sha256": inference.BASELINE_MODEL_SHA256, "verification_status": "passed",
             "targets_passed": False}
    raw = json_bytes(value)
    record.write_bytes(raw)
    monkeypatch.setattr(inference, "COMPLETION_SHA256", digest(raw))
    assert inference._verified_completion(record) == value
    record.write_bytes(raw + b"\n")
    with pytest.raises(ValueError, match="checksum"):
        inference._verified_completion(record)


def test_missing_bundle_is_reported_before_startup(tmp_path):
    with pytest.raises(inference.BundleError, match="export bundle"):
        inference.load_predictor(tmp_path / "missing.zip")


def _write_fixtures(directory):
    directory.mkdir()
    png = directory / "reference.png"
    with ZipFile(DEFAULT_BUNDLE) as bundle:
        png.write_bytes(bundle.read("reference.png"))
        reference = json.loads(bundle.read("reference.json"))
    assert reference["split"] == "validation"
    assert reference["image_sha256"] == sha256_file(png)
    with Image.open(png) as image:
        rgb = image.convert("RGB")
    jpeg = directory / "reference.jpg"
    rgb.save(jpeg, quality=92)
    jpeg_alias = directory / "reference.jpeg"
    jpeg_alias.write_bytes(jpeg.read_bytes())
    rotated = rgb.transpose(Image.Transpose.ROTATE_90)
    orientation = Image.Exif()
    orientation[274] = 6
    exif = directory / "reference-exif.jpeg"
    rotated.save(exif, quality=92, exif=orientation)
    return png, jpeg, jpeg_alias, exif


def _cli(path, *args):
    return subprocess.run(
        [sys.executable, "-B", "-m", "src.rps.inference", str(path), "--json", *args],
        capture_output=True, text=True, cwd=REPOSITORY, timeout=90,
    )


def _web_prediction(client, handle_file, path):
    return client.predict(handle_file(str(path)), api_name="/predict")[-1]


def _parity(reference, other, image_hash):
    assert reference["predicted_class"] == other["predicted_class"]
    assert reference["checkpoint_sha256"] == other["checkpoint_sha256"] == BASELINE_MODEL_SHA256
    assert reference["image_sha256"] == other["image_sha256"] == image_hash
    assert set(other["scores"]) == {"rock", "paper", "scissors"}
    assert all(0 <= score <= 1 for score in other["scores"].values())
    delta = max(abs(score - other["scores"][label]) for label, score in reference["scores"].items())
    assert delta <= 1e-6
    return delta


def test_owner_cli_and_gradio_endpoint_parity(tmp_path):
    location = os.environ.get("RPS_INFERENCE_EVIDENCE_DIR")
    if not location:
        pytest.skip("Set RPS_INFERENCE_EVIDENCE_DIR to a fresh local Phase 10 evidence directory")
    from gradio_client import Client, handle_file

    output = Path(location).resolve()
    allowed = REPOSITORY / "artifacts/verification/inference"
    assert output.parent == allowed, "Use a fresh direct subdirectory under artifacts/verification/inference"
    output.mkdir(parents=True, exist_ok=False)
    predictor = load_predictor()
    fixtures = _write_fixtures(output / "fixtures")
    rows = []
    with local_app(predictor) as demo:
        _, url, _ = launch_local(demo, background=True)
        assert url.startswith("http://127.0.0.1:")
        client_options = {
            "verbose": False, "download_files": False, "analytics_enabled": False,
            "headers": {"Authorization": ""}, "httpx_kwargs": {"trust_env": False},
        }
        client = Client(url, **client_options)
        for path in fixtures:
            direct = predictor.predict_path(path)
            cli = _cli(path)
            assert cli.returncode == 0, cli.stderr
            via_cli = json.loads(cli.stdout)
            via_app = _web_prediction(client, handle_file, path)
            image_hash = sha256_file(path)
            rows.append({
                "file": path.name, "image_sha256": image_hash, "predicted_class": direct["predicted_class"],
                "scores": {"engine": direct["scores"], "cli": via_cli["scores"], "gradio": via_app["scores"]},
                "max_abs_cli_delta": _parity(direct, via_cli, image_hash),
                "max_abs_gradio_delta": _parity(direct, via_app, image_hash),
                "max_abs_cli_gradio_delta": _parity(via_cli, via_app, image_hash),
            })
        with predictor.preview_path(fixtures[-1]) as preview, Image.open(fixtures[0]) as original:
            assert preview.size == original.size

        second = Client(url, **client_options)
        with ThreadPoolExecutor(max_workers=2) as pool:
            first_call = pool.submit(_web_prediction, client, handle_file, fixtures[0])
            second_call = pool.submit(_web_prediction, second, handle_file, fixtures[-1])
            assert first_call.result(timeout=60)["image_sha256"] == rows[0]["image_sha256"]
            assert second_call.result(timeout=60)["image_sha256"] == rows[-1]["image_sha256"]

        corrupt = tmp_path / "corrupt.png"
        corrupt.write_bytes(b"not an image")
        cli_failure = _cli(corrupt)
        assert cli_failure.returncode != 0 and "corrupt" in cli_failure.stderr.lower()
        assert not cli_failure.stdout.strip()
        label, elapsed, message, raw_result = client.predict(handle_file(str(corrupt)), api_name="/predict")
        assert label == {}  # Gradio serializes a cleared Label as an empty object.
        assert elapsed is None
        assert raw_result is None
        assert "corrupt" in message.lower()

    wrong_bundle = tmp_path / "wrong.zip"
    wrong_bundle.write_bytes(b"invalid bundle")
    bundle_failure = _cli(fixtures[0], "--bundle", str(wrong_bundle))
    assert bundle_failure.returncode != 0 and "frozen export" in bundle_failure.stderr.lower()
    assert not bundle_failure.stdout.strip()
    (output / "parity.json").write_bytes(json_bytes({
        "status": "passed", "checkpoint_sha256": predictor.checkpoint_sha256, "tolerance": 1e-6,
        "fixtures": rows, "concurrent_sessions_verified": 2,
        "failures_verified": ["CLI corrupt image", "Gradio corrupt image", "CLI incompatible bundle"],
    }))
