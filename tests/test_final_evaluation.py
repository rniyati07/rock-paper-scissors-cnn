"""TP-20 checks using temporary manifests, images, approvals, and reports."""

from contextlib import contextmanager, nullcontext
from io import BytesIO

import numpy as np
from PIL import Image
import pytest

from src.rps import final_evaluation as final
from src.rps.data_staging import SPLIT_COLUMNS
from src.rps.dataset import write_csv
from src.rps.data_staging import digest, json_bytes
from src.rps.artifacts import PROVISIONAL_TARGETS
from src.rps.preprocessing import make_dataset


MAPPING = {"rock": 0, "paper": 1, "scissors": 2}


@pytest.fixture
def signed_gate(tmp_path, monkeypatch):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    approval, selection = (artifacts / name for name in ("approval.json", "selection.json"))
    identities = {
        "export_sha256": "a" * 64, "checkpoint_sha256": "b" * 64, "split_sha256": "c" * 64,
        "contract_sha256": "d" * 64, "class_mapping": MAPPING,
    }
    raw = json_bytes({"schema_version": 1, "status": "provisional", "winner": identities,
                      "provisional_targets": PROVISIONAL_TARGETS})
    selection.write_bytes(raw)
    record = {
        "schema_version": 1, "status": "approved", "selection_sha256": digest(raw),
        "approval_ref": "Fixture approval", "approved_at": "2026-12-04T00:00:00+00:00",
        "identities": identities, "targets": PROVISIONAL_TARGETS,
    }
    approval.write_bytes(json_bytes(record))
    monkeypatch.setattr(final, "APPROVAL_SHA256", digest(json_bytes(record)))
    return approval, selection, identities


@pytest.mark.parametrize("case", ["missing approval", "changed approval", "changed selection", "changed checkpoint"])
def test_invalid_gate_does_not_open_reserve(tmp_path, monkeypatch, signed_gate, case):
    approval, selection, identities = signed_gate
    if case == "missing approval":
        approval.unlink()
    elif case == "changed approval":
        with approval.open("ab") as stream:
            stream.write(b"\n")
    elif case == "changed selection":
        selection.write_bytes(b"{}")
    else:
        identities = identities | {"checkpoint_sha256": "e" * 64}

    @contextmanager
    def verified_development(*args):
        yield identities, None, None, None, None, None, None, None

    def unexpected(*args):
        pytest.fail("A failed gate must block all reserve access")

    monkeypatch.setattr(final, "_verified_development", verified_development)
    monkeypatch.setattr(final, "_load_reserve", unexpected)
    output = tmp_path / "artifacts/evaluation/final/attempt"
    with pytest.raises(ValueError):
        final.run_evaluation(approval, selection, approval.with_name("bundle"), approval.with_name("stage"),
                             output, "Fixture reserve authorization", repository=tmp_path)
    assert not (output / "reserve_start.json").exists()
    assert (output / "failure.json").is_file()


def test_artifact_inputs_cannot_point_to_reserve_paths(tmp_path, signed_gate):
    approval, selection, _ = signed_gate
    output = tmp_path / "artifacts/evaluation/final/attempt"
    with pytest.raises(ValueError, match="local artifacts directory"):
        final.run_evaluation(approval, selection, tmp_path / "data" / "reserved.png",
                             approval.with_name("stage"), output,
                             "Fixture reserve authorization", repository=tmp_path)
    assert not (output / "reserve_start.json").exists()


@pytest.fixture
def reserve(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    archive = tmp_path / "archive.zip"
    archive.write_bytes(b"Frozen archive identity fixture")
    split = {"dataset_id": digest(archive.read_bytes()), "inventory_version": "d" * 64,
             "split_version": "e" * 64, "counts": {"train": 0, "validation": 0, "test": 3},
             "per_class": {"test": dict.fromkeys(MAPPING, 1)}}
    rows = []
    for index, label in enumerate(MAPPING):
        path = raw / f"{label}.png"
        Image.new("RGB", (3, 2), (index * 10, 150, 20)).save(path)
        rows.append({key: split[key] for key in ("dataset_id", "inventory_version", "split_version")} | {
            "image_id": str(index + 1) * 64, "relative_path": path.name, "label": label,
            "group_id": str(index), "file_sha256": digest(path.read_bytes()), "pixel_sha256": "f" * 64,
            "split": "test",
        })
    return archive, tmp_path / "assignments.csv", raw, split, rows


def write_manifest(reserve):
    archive, manifest, raw, split, rows = reserve
    write_csv(manifest, rows, SPLIT_COLUMNS)
    return archive, manifest, raw, split | {"sha256": digest(manifest.read_bytes())}


def test_verified_reserve_and_partial_batch(reserve):
    rows, images = final._load_reserve(*write_manifest(reserve))
    contract = {
        "schema_version": 1, "height": 96, "width": 144, "pad_value": 128, "color_mode": "RGB",
        "exif_transpose": True, "resize": "bilinear", "padding": "center_constant", "scale_divisor": 255,
        "class_mapping": MAPPING,
        "augmentation": {"rotation_degrees": 5, "translation_fraction": 0.04, "zoom_fraction": 0.05,
                         "brightness_delta": 0.04, "horizontal_flip": False},
    }
    batches = list(final._reserve_batches(rows, images, contract, batch_size=2))
    assert [labels.tolist() for _, labels in batches] == [[0, 1], [2]]
    assert batches[-1][0].shape == (1, 96, 144, 3)
    assert batches[0][0].dtype.as_numpy_dtype == np.float32
    assert all(0 <= batch.numpy().min() <= batch.numpy().max() <= 1 for batch, _ in batches)
    with pytest.raises(ValueError, match="filtered"):
        make_dataset(rows, reserve[2], contract, "validation")


@pytest.mark.parametrize("case,message", [
    ("archive", "archive SHA-256"), ("manifest", "manifest SHA-256"), ("image", "image SHA-256"),
    ("escape", "relative path"), ("duplicate", "duplicate"), ("support", "class support"),
])
def test_reserve_rejects_mismatches(reserve, case, message):
    archive, manifest, raw, split, rows = reserve
    if case == "escape":
        rows[0]["relative_path"] = "../outside.png"
    elif case == "duplicate":
        rows[1]["image_id"] = rows[0]["image_id"]
    elif case == "support":
        rows[1]["label"] = "rock"
    args = write_manifest(reserve)
    if case == "archive":
        archive.write_bytes(b"changed archive")
    elif case == "manifest":
        manifest.write_bytes(b"changed manifest")
    elif case == "image":
        (raw / rows[0]["relative_path"]).write_bytes(b"changed image")
    with pytest.raises(ValueError, match=message):
        final._load_reserve(*args)


def test_saved_predictions_reconcile_in_manifest_order(tmp_path):
    rows = [{"image_id": str(i), "label": label} for i, label in enumerate(MAPPING)]
    scores = np.array([[0.8, 0.1, 0.1], [0.5, 0.4, 0.1], [0.1, 0.1, 0.8]])
    records = final.prediction_rows(rows, scores)
    path = tmp_path / "predictions.csv"
    write_csv(path, records, final.PREDICTION_COLUMNS)
    metrics = final._saved_metrics(path, rows)
    assert metrics["count"] == 3
    assert metrics["confusion_matrix"] == [[1, 0, 0], [1, 0, 0], [0, 0, 1]]
    assert metrics["macro_f1"] == pytest.approx(5 / 9)
    write_csv(path, records[::-1], final.PREDICTION_COLUMNS)
    with pytest.raises(ValueError, match="manifest order"):
        final._saved_metrics(path, rows)


def test_verified_results_can_miss_a_performance_target():
    metrics = {"accuracy": 0.969, "macro_f1": 0.98,
               "per_class": {name: {"recall": 0.94} for name in MAPPING}}
    timing = {"median_ms": 50, "p95_ms": 100}
    checks = final._target_checks(metrics, timing, PROVISIONAL_TARGETS)
    assert checks["accuracy"] is False
    assert all(value for key, value in checks.items() if key != "accuracy")


def test_benchmark_verification_accepts_windows_branding_and_requires_all_calls():
    latency = PROVISIONAL_TARGETS["latency"]
    timing = {"protocol": latency, "processor": "13th Gen Intel(R) Core(TM) i5-1335U",
              "panel": list(range(30)), "timings": list(range(90))}
    assert final._benchmark_verified(timing, latency)
    assert not final._benchmark_verified(timing | {"timings": list(range(89))}, latency)
    assert not final._benchmark_verified(timing | {"processor": "12th Gen Intel(R) Core(TM) i5-1235U"}, latency)


@pytest.mark.parametrize("marker", ["completed.json", "reserve_start.json"])
def test_existing_complete_or_interrupted_output_is_preserved(tmp_path, marker):
    output = tmp_path / "artifacts/evaluation/final/attempt"
    output.mkdir(parents=True)
    record = output / marker
    record.write_bytes(b"prior evidence")
    with pytest.raises(FileExistsError):
        final.run_evaluation(None, None, None, None, output, "Fixture authorization", repository=tmp_path)
    assert record.read_bytes() == b"prior evidence"


def test_error_gallery_uses_verified_bytes(tmp_path, reserve):
    rows, images = final._load_reserve(*write_manifest(reserve))
    scores = np.asarray([[0.1, 0.8, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])
    predictions = final.prediction_rows(rows, scores)
    path = reserve[2] / rows[0]["relative_path"]
    stream = BytesIO()
    Image.new("RGB", (2, 2), color="red").save(stream, format="PNG")
    path.write_bytes(stream.getvalue())
    assert images[rows[0]["image_id"]] != path.read_bytes()
    contract = {
        "schema_version": 1, "height": 96, "width": 144, "pad_value": 128, "color_mode": "RGB",
        "exif_transpose": True, "resize": "bilinear", "padding": "center_constant", "scale_divisor": 255,
    }
    galleries = final._save_errors(tmp_path, predictions, images, contract, split_label="held-out test")
    assert galleries == ["misclassifications.png"]
    with Image.open(tmp_path / galleries[0]) as gallery:
        assert gallery.format == "PNG"


def test_interrupted_reserve_access_is_recorded_without_completion(tmp_path, monkeypatch, signed_gate):
    approval, selection, identities = signed_gate
    output = tmp_path / "artifacts/evaluation/final/attempt"
    monkeypatch.setattr(final, "_verified_development",
                        lambda *args: nullcontext((identities,) + (tmp_path / "fixture",) * 7))
    monkeypatch.setattr(final, "_frozen_inputs", lambda *args: ({}, ""))
    monkeypatch.setattr(final, "_identity", lambda *args: identities)
    monkeypatch.setattr(final, "_development_checks", lambda *args: {})

    def interrupted(*args):
        assert (output / "reserve_start.json").is_file()
        raise KeyboardInterrupt

    monkeypatch.setattr(final, "_load_reserve", interrupted)
    with pytest.raises(KeyboardInterrupt):
        final.run_evaluation(approval, selection, approval.with_name("bundle"), approval.with_name("stage"),
                             output, "Fixture reserve authorization", repository=tmp_path)
    failure = final.load_json(output / "failure.json")
    assert failure["status"] == "interrupted"
    assert failure["reserve_access_started"] is True
    assert not (output / "completed.json").exists()
