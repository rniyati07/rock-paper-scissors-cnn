"""Phase 6 integrity, checkpoint history and CPU parity checks."""

import hashlib
import json
from zipfile import ZipFile

import pytest

from src.rps import artifacts
from src.rps.artifacts import comparison_member, record_name
from src.rps.evaluate import validate_export_history

def checksum(content):
    return hashlib.sha256(content).hexdigest()


def write_zip(path, files, checksums):
    with ZipFile(path, "w") as archive:
        archive.writestr("stage.json", json.dumps({"files": checksums}))
        for name, content in files.items():
            archive.writestr(name, content)
    return checksum(path.read_bytes())


def test_extract_verified_preserves_bytes_and_refuses_existing_directory(tmp_path):
    archive = tmp_path / "data.zip"
    files = {"images/example.png": b"original bytes", "contract.json": b"{}"}
    checksums = {name: checksum(content) for name, content in files.items()}
    expected = write_zip(archive, files, checksums)
    destination = tmp_path / "data"

    record = artifacts.extract_verified(archive, expected, destination, "stage.json")

    assert record["files"] == checksums
    for name, content in files.items():
        assert (destination / name).read_bytes() == content
    with pytest.raises(FileExistsError):
        artifacts.extract_verified(archive, expected, destination, "stage.json")
    assert (destination / "images/example.png").read_bytes() == b"original bytes"


def test_extract_verified_rejects_wrong_archive_checksum(tmp_path):
    archive = tmp_path / "data.zip"
    write_zip(archive, {"content": b"ok"}, {"content": checksum(b"ok")})
    destination = tmp_path / "data"

    with pytest.raises(ValueError, match="ZIP checksum mismatch"):
        artifacts.extract_verified(archive, "0" * 64, destination, "stage.json")

    assert not destination.exists()


@pytest.mark.parametrize(
    ("files", "checksums", "message"),
    [
        ({"../escape.png": b"data"}, {"../escape.png": checksum(b"data")}, "Unsafe ZIP member"),
        ({"content": b"altered"}, {"content": checksum(b"original")}, "Content checksum mismatch"),
        ({"content": b"ok", "unexpected": b"extra"}, {"content": checksum(b"ok")}, "membership"),
        ({}, {"content": checksum(b"missing")}, "membership"),
        ({"content": b"ok"}, {"content": "invalid"}, "Invalid SHA-256"),
    ],
)
def test_extract_verified_rejects_invalid_bundles(tmp_path, files, checksums, message):
    archive = tmp_path / "data.zip"
    expected = write_zip(archive, files, checksums)
    destination = tmp_path / "data"

    with pytest.raises(ValueError, match=message):
        artifacts.extract_verified(archive, expected, destination, "stage.json")

    assert not destination.exists()
    assert not (tmp_path / "escape.png").exists()


def test_write_bundle_hashes_every_payload_and_does_not_overwrite(tmp_path):
    folder = tmp_path / "results"
    folder.mkdir()
    names = {
        "best.keras", "final.keras", "history.csv", "learning-curves.png", "baseline.json",
        "class-mapping.json", "contract.json", "run.json", "epochs.json", "recovery.json", "reference.png",
        "reference.json",
    }
    files = {name: folder / name for name in names}
    for name, path in files.items():
        path.write_bytes(name.encode())
    archive = tmp_path / "export.zip"

    expected = artifacts.write_bundle(archive, files)

    assert expected == checksum(archive.read_bytes())
    destination = tmp_path / "verified"
    manifest = artifacts.extract_verified(archive, expected, destination, "manifest.json")
    assert manifest["files"] == {name: checksum(name.encode()) for name in names}
    with pytest.raises(FileExistsError):
        artifacts.write_bundle(archive, files)
    assert checksum(archive.read_bytes()) == expected


def test_write_bundle_rejects_incomplete_export(tmp_path):
    archive = tmp_path / "export.zip"

    with pytest.raises(ValueError, match="export membership"):
        artifacts.write_bundle(archive, {})

    assert not archive.exists()


def test_cpu_verification_rejects_manifest_without_required_export_members(tmp_path):
    archive = tmp_path / "export.zip"
    with ZipFile(archive, "w") as output:
        output.writestr("history.csv", b"history")
        output.writestr("manifest.json", json.dumps({"files": {"history.csv": checksum(b"history")}}))

    with pytest.raises(ValueError, match="export membership"):
        artifacts.verify_cpu(archive, checksum(archive.read_bytes()))

    assert not (tmp_path / "local-verification.json").exists()


def test_score_parity_uses_unrounded_scores_and_exact_top_class():
    assert artifacts.compare_reference([0.399999, 0.3, 0.300001], [0.4, 0.3, 0.3], 0) < 1e-5
    with pytest.raises(ValueError, match="score difference"):
        artifacts.compare_reference([0.39997, 0.3, 0.30003], [0.4, 0.3, 0.3], 0)
    with pytest.raises(ValueError, match="top class"):
        artifacts.compare_reference([0.449999, 0.450001, 0.10], [0.450001, 0.449999, 0.10], 0)


def test_durable_epoch_history_links_best_and_final_checkpoints(tmp_path):
    history = (
        "epoch,train_loss,train_accuracy,val_loss,val_accuracy,val_macro_f1,train_count,validation_count,"
        "optimizer_iterations\n"
        "1,0.1,1.0,0.1,1.0,1.0,1531,329,48\n"
        "2,0.1,1.0,0.1,1.0,1.0,1531,329,96\n"
    )
    (tmp_path / "history.csv").write_text(history, encoding="utf-8")
    validation = {"count": 329, "macro_f1": 1.0, "accuracy": 1.0, "loss": 0.1,
                  "confusion_matrix": [[109, 0, 0], [0, 107, 0], [0, 0, 113]]}
    records = [
        {"epoch": epoch, "validation": validation, "checkpoint_sha256": checksum(f"epoch {epoch}".encode()),
         "weights_sha256": checksum(b"weights"), "optimizer_sha256": checksum(b"optimizer"),
         "optimizer_iterations": epoch * 48, "train_loss": 0.1, "train_accuracy": 1.0, "train_count": 1531}
        for epoch in (1, 2)
    ]
    (tmp_path / "epochs.json").write_text(json.dumps(records), encoding="utf-8")
    run = {"completed_epochs": 2, "final_epoch": 2, "best_epoch": 1, "best_macro_f1": 1.0,
           "best_validation": validation}
    training = {"batch_size": 32, "epochs": 2}
    files = {"best.keras": checksum(b"epoch 1"), "final.keras": checksum(b"epoch 2")}
    validate_export_history(tmp_path, run, training, files)

    with pytest.raises(ValueError, match="best_epoch"):
        validate_export_history(tmp_path, run | {"best_epoch": 2}, training, files)
    with pytest.raises(ValueError, match="best.keras"):
        validate_export_history(tmp_path, run, training, files | {"best.keras": checksum(b"epoch 2")})


def test_relocated_comparison_member_preserves_record_key(tmp_path):
    directory = tmp_path / "comparison"
    path = directory / "baseline_001" / "learning_curves.png"
    path.parent.mkdir(parents=True)
    path.touch()
    assert comparison_member(directory, "baseline-001/learning-curves.png") == path


@pytest.mark.parametrize("name", ["../metrics.json", "C:/metrics.json", "run\\metrics.json", "/metrics.json"])
def test_relocated_comparison_member_rejects_unsafe_names(tmp_path, name):
    with pytest.raises(ValueError):
        comparison_member(tmp_path, name)


def test_preview_record_resolves_original_hashed_filename():
    assert record_name(f"augmentation-{'f' * 64}.png") == "augmentation.png"
    assert record_name("preview-summary.json") == "preview_summary.json"
