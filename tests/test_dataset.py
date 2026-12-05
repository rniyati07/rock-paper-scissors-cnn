import csv
import io
import json
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
import warnings
from zipfile import ZipFile, ZipInfo

import numpy as np
from PIL import Image
import pytest

from src.rps import data_staging, eda
from src.rps.artifacts import CLASSES, CURATION, PREPROCESSING, digest, filesystem_path, sha256_file
from src.rps.dataset import ImageRow, prepare_dataset, write_csv


def png(color, *, compression=6, mode="RGB", size=(300, 200)):
    stream = io.BytesIO()
    Image.new(mode, size, color).save(stream, format="PNG", compress_level=compression)
    return stream.getvalue()


def archive_at(tmp_path, entries, name="source.zip"):
    archive = tmp_path / name
    with ZipFile(archive, "w") as handle:
        for member, content in entries:
            handle.writestr(member, content)
    return archive


def read_inventory(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return {row["relative_path"]: row for row in csv.DictReader(handle)}


def test_inventory_preserves_labels_and_duplicate_lineage(tmp_path):
    red = png("red")
    blue = png("blue")
    archive = archive_at(tmp_path, [
        ("rps-cv-images/rock/z.png", red),
        ("rock/b.png", red),
        ("rock/a.png", png("red", compression=0)),
        ("scissors/z.png", png("green")),
        ("paper/a.png", blue),
        ("rock/c.png", blue),
        ("README.txt", b"acquisition notice"),
    ])
    assert red != png("red", compression=0)
    root = tmp_path / "workspace"
    run = prepare_dataset(archive, root)
    rows = read_inventory(run.inventory)
    assert len(rows) == 6
    assert len({r["image_id"] for r in rows.values()}) == 6
    representative = rows["rock/a.png"]
    assert representative["disposition"] == "eligible"
    for path in ("rock/b.png", "rps-cv-images/rock/z.png"):
        duplicate = rows[path]
        assert duplicate["disposition"] == "excluded"
        assert duplicate["reason_code"] == "exact_duplicate"
        assert duplicate["representative_id"] == representative["image_id"]
        assert duplicate["pixel_sha256"] == representative["pixel_sha256"]
        assert duplicate["group_id"] == representative["group_id"]
    assert rows["rock/b.png"]["file_sha256"] == rows["rps-cv-images/rock/z.png"]["file_sha256"]
    assert rows["rock/b.png"]["file_sha256"] != representative["file_sha256"]
    conflict = [rows["paper/a.png"], rows["rock/c.png"]]
    assert {r["source_label"] for r in conflict} == {"paper", "rock"}
    assert {r["group_id"] for r in conflict} == {conflict[0]["group_id"]}
    assert all(r["disposition"] == "pending" and r["reason_code"] == "conflicting_duplicate_labels" for r in conflict)
    assert run.summary["dispositions"] == {"eligible": 2, "excluded": 2, "pending": 2}
    assert run.summary["non_image_files"] == ["README.txt"]
    assert run.archive_copy.read_bytes() == archive.read_bytes()
    assert json.loads(run.provenance.read_text(encoding="utf-8"))["sha256"] == run.dataset_id
    first = [p.read_bytes() for p in (run.provenance, run.inventory, run.report)]
    rerun = prepare_dataset(archive, root)
    assert first == [p.read_bytes() for p in (rerun.provenance, rerun.inventory, rerun.report)]


def test_decode_and_label_anomalies_are_accounted_for(tmp_path):
    jpeg = io.BytesIO()
    Image.new("RGB", (300, 200), "orange").save(jpeg, format="JPEG")
    archive = archive_at(tmp_path, [
        ("rock/corrupt.png", b"invalid PNG"),
        ("paper/mode.png", png(128, mode="L")),
        ("scissors/size.png", png("black", size=(20, 30))),
        ("unknown/valid.png", png("yellow")),
        ("rock/mislabeled.png", jpeg.getvalue()),
        ("rock/unexpected.jpg", jpeg.getvalue()),
    ])
    run = prepare_dataset(archive, tmp_path / "workspace")
    rows = read_inventory(run.inventory)
    corrupt = rows["rock/corrupt.png"]
    assert corrupt["disposition"] == "excluded"
    assert corrupt["decode_status"] == "failed"
    assert corrupt["file_sha256"] and not corrupt["pixel_sha256"]
    assert rows["paper/mode.png"]["mode"] == "L"
    assert rows["scissors/size.png"]["width"] == "20"
    assert rows["unknown/valid.png"]["source_label"] == "unknown"
    assert not rows["unknown/valid.png"]["label"]
    assert rows["rock/mislabeled.png"]["format"] == "JPEG"
    assert rows["rock/unexpected.jpg"]["disposition"] == "pending"
    assert run.summary["dispositions"] == {"eligible": 0, "excluded": 1, "pending": 5}


def test_malformed_path_still_preserves_conflicting_source_claim(tmp_path):
    image = png("red")
    archive = archive_at(tmp_path, [("rock/a.png", image), ("paper/sub/a.png", image)])
    run = prepare_dataset(archive, tmp_path / "workspace")
    rows = read_inventory(run.inventory)
    assert rows["paper/sub/a.png"]["source_label"] == "paper"
    assert rows["paper/sub/a.png"]["label"] == ""
    assert {row["reason_code"] for row in rows.values()} == {"conflicting_duplicate_labels"}
    assert run.summary["dispositions"] == {"eligible": 0, "excluded": 0, "pending": 2}


def test_incomplete_extraction_can_resume_from_verified_members(tmp_path):
    archive = archive_at(tmp_path, [("rock/a.png", png("red")), ("paper/b.png", png("blue"))])
    root = tmp_path / "workspace"
    run = prepare_dataset(archive, root)
    expected = run.inventory.read_bytes()
    (run.extracted.parent / ".complete").unlink()
    (run.extracted / "paper/b.png").unlink()
    rerun = prepare_dataset(archive, root)
    assert rerun.inventory.read_bytes() == expected
    assert (rerun.extracted.parent / ".complete").is_file()


@pytest.mark.parametrize("name", ["../outside.png", "/absolute.png", "C:/drive.png", "rock\\escape.png", "rock/CON.png", "rock/x.png:stream", "rock/trim. /x.png"])
def test_unsafe_member_is_rejected_before_publication(tmp_path, name):
    member = ZipInfo("placeholder")
    member.filename = name  # Preserve the exact spelling on Windows.
    archive = archive_at(tmp_path, [("rock/valid.png", png("red")), (member, b"unsafe")])
    root = tmp_path / "workspace"
    with pytest.raises(ValueError, match="Unsafe ZIP"):
        prepare_dataset(archive, root)
    assert not (root / "data" / "manifests").exists()
    assert not (tmp_path / "outside.png").exists()


@pytest.mark.parametrize("paths", [("rock/a.png", "rock/a.png"), ("rock/a.png", "Rock/b.png"), ("rock", "rock/a.png")])
def test_duplicate_case_alias_and_parent_collision_fail(tmp_path, paths):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Duplicate name:.*", category=UserWarning)
        archive = archive_at(tmp_path, [(path, b"content") for path in paths])
    with pytest.raises(ValueError, match="ZIP path collision"):
        prepare_dataset(archive, tmp_path / "workspace")


def test_symlink_member_is_rejected(tmp_path):
    member = ZipInfo("rock/link.png")
    member.create_system = 3
    member.external_attr = (stat.S_IFLNK | 0o777) << 16
    archive = archive_at(tmp_path, [(member, b"../../outside.png")])
    with pytest.raises(ValueError, match="Unsafe ZIP"):
        prepare_dataset(archive, tmp_path / "workspace")


@pytest.mark.parametrize("target", ["archive", "extracted"])
def test_tampered_raw_data_fails_on_rerun(tmp_path, target):
    archive = archive_at(tmp_path, [("rock/a.png", png("red"))])
    root = tmp_path / "workspace"
    run = prepare_dataset(archive, root)
    original = run.inventory.read_bytes()
    path = run.archive_copy if target == "archive" else run.extracted / "rock/a.png"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="integrity"):
        prepare_dataset(archive, root)
    assert run.inventory.read_bytes() == original


def test_missing_source_produces_no_outputs(tmp_path):
    root = tmp_path / "workspace"
    with pytest.raises(FileNotFoundError):
        prepare_dataset(tmp_path / "missing.zip", root)
    assert not root.exists()


def test_seeded_gallery_ignores_inventory_order():
    rows = [ImageRow("release", str(i), f"rock/{i}.png", 0, label="rock") for i in range(8)]
    first = eda.sample_class_rows(rows, 3, 42)
    assert first == eda.sample_class_rows(list(reversed(rows)), 3, 42)
    assert len({row.image_id for row in first["rock"]}) == 3


def test_dhash_and_pair_distances_include_cross_label_candidates():
    gradient = np.tile(np.arange(9, dtype=np.uint8), (8, 1))
    assert eda.difference_hash(Image.fromarray(gradient)) == 2**64 - 1
    assert eda.difference_hash(Image.fromarray(gradient[:, ::-1])) == 0
    counts, pairs = eda.screen_hashes({"c": 7, "a": 0, "b": 1}, 2)
    assert counts[1:4] == [1, 1, 1]
    assert pairs == [("a", "b", 1), ("b", "c", 2)]


def test_image_stats_use_unique_border_pixels_and_rgb(tmp_path):
    pixels = np.zeros((4, 6, 3), dtype=np.uint8)
    pixels[:, :, 1] = 80
    pixels[1:-1, 1:-1, 1] = 0
    path = tmp_path / "image.png"
    Image.fromarray(pixels).save(path)
    result = eda.measure_image(path, 1)
    assert result["rgb_histograms"][1, 80] == 16
    assert result["rgb_histograms"][1, 0] == 8
    assert result["border_mean_rgb"] == [0, 80, 0]
    assert result["border_green_share"] == 1
    assert result["brightness"] == pytest.approx(80 * 0.7152 * 16 / 24)


def test_relationships_through_excluded_copy_and_quarantine_are_transitive():
    rows = [
        ImageRow("release", "a", "rock/a.png", 0, source_label="rock", disposition="eligible"),
        ImageRow("release", "copy", "nested/a.png", 0, representative_id="a", disposition="excluded"),
        ImageRow("release", "b", "paper/b.png", 0, source_label="paper", disposition="eligible"),
        ImageRow("release", "c", "rock/c.png", 0, source_label="rock", disposition="eligible"),
    ]
    groups = eda.connected_groups(rows, [("copy", "b")])
    assert groups["a"] == groups["copy"] == groups["b"]
    assert groups["c"] != groups["a"]
    assert groups == eda.connected_groups(rows[::-1], [("b", "copy")])
    with pytest.raises(ValueError, match="Unknown image"):
        eda.connected_groups(rows, [("copy", "missing")])


def test_review_records_preserve_decisions_and_require_attribution(tmp_path):
    path = tmp_path / "reviews.csv"
    cases = [{"case_id": "a-b", "distance": "2"}]
    records = eda.sync_reviews(path, cases, {"distinct", "confirmed"})
    assert not records[0]["decision"]
    records[0].update(decision="distinct", reviewer="Reviewer", rationale="Different fingers")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    assert eda.sync_reviews(path, cases, {"distinct", "confirmed"}) == records
    with pytest.raises(ValueError, match="changed"):
        eda.sync_reviews(path, [{"case_id": "a-b", "distance": "3"}], {"distinct", "confirmed"})
    path.write_text(path.read_text().replace("Reviewer,", ","), encoding="utf-8")
    with pytest.raises(ValueError, match="reviewer"):
        eda.sync_reviews(path, cases, {"distinct", "confirmed"})


def test_confirmed_component_with_corrected_conflict_is_quarantined(tmp_path):
    rows = [
        ImageRow("release", key, f"rock/{key}.png", 0, source_label="rock", label="rock",
                         representative_id=representative, disposition=state)
        for key, representative, state in [("a", "a", "eligible"), ("copy", "a", "excluded"),
                                           ("b", "b", "eligible"), ("c", "c", "eligible")]
    ]
    pairs = [
        {"left": left, "right": right, "left_label": "rock", "right_label": "rock", "decision": "confirmed"}
        for left, right in [("copy", "b"), ("b", "c")]
    ]
    correction = {"case_id": "I001", "image_id": "c", "decision": "correct_paper"}
    result = eda.build_group_evidence(rows, [correction], pairs, tmp_path)
    assert result["by_disposition"] == {"pending": 3, "excluded": 1}
    assert result["components"] == 1
    assert not result["review_complete"]
    assert (tmp_path / result["review_snapshot"]).is_file()


def test_trusted_session_can_include_distinct_gestures(tmp_path):
    rows = [ImageRow("release", label, f"{label}/a.png", 0, source_label=label, label=label,
                             disposition="eligible") for label in ("paper", "rock")]
    result = eda.build_group_evidence(rows, [], [], tmp_path, [("paper", "rock")])
    assert result["review_complete"]
    assert result["by_disposition"] == {"eligible": 2}
    assert result["eligible_component_sizes"] == {2: 1}


def test_conservative_policy_preserves_unreviewed_evidence_and_restores_distinct_pair(tmp_path):
    rows = [
        ImageRow("release", key, f"{label}/{key}.png", 0, source_label=label, label=label,
                         representative_id=key, disposition="eligible", file_sha256=key)
        for key, label in (("a", "rock"), ("b", "rock"), ("c", "paper"))
    ]
    images = [{"case_id": "I001", "image_id": "a", "decision": ""}]
    pairs = [
        {"case_id": "P001", "left": "a", "right": "b", "left_label": "rock", "right_label": "rock", "decision": ""},
        {"case_id": "P002", "left": "a", "right": "c", "left_label": "rock", "right_label": "paper", "decision": ""},
    ]
    policy = {"mode": "conservative", "approved_by": "Project owner"}
    pending = eda.build_group_evidence(rows, images, pairs, tmp_path, review_policy=policy)
    assert not pending["review_complete"]
    assert pending["by_disposition"]["pending"] == 3  # Quarantine propagates through the conservative link.
    assert "inventory_file" not in pending
    pairs[1]["decision"] = "distinct"
    final = eda.build_group_evidence(rows, images, pairs, tmp_path, review_policy=policy)
    assert final["review_complete"]
    assert final["eligible_component_sizes"] == {1: 1, 2: 1}
    snapshot = json.loads((tmp_path / final["review_snapshot"]).read_text(encoding="utf-8"))
    assert snapshot["pair_reviews"][0]["decision"] == ""
    assert snapshot["policy_links"] == [{"case_id": "P001", "left": "a", "right": "b"}]
    assert snapshot["retained_by_policy_case_ids"] == ["I001"]
    with (tmp_path / final["inventory_file"]).open(newline="", encoding="utf-8") as handle:
        inventory = {row["image_id"]: row for row in csv.DictReader(handle)}
    assert inventory["a"]["file_sha256"] == "a"
    assert inventory["a"]["group_id"] == inventory["b"]["group_id"]
    assert inventory["c"]["label"] == "paper"


@pytest.fixture
def release(tmp_path):
    config = {"dataset_id": digest("release".encode()), "inventory_version": digest("review".encode()), "seed": 42}
    version = config["inventory_version"]
    source = tmp_path / CURATION / "approved_v1"
    inventory, groups = [], []
    for label in CLASSES:
        for i in range(21):
            image_id = f"{label}-{i}"
            excluded = i == 20
            row = dict(image_id=image_id, label=label, group_id=f"group-{i}",
                       disposition="excluded" if excluded else "eligible")
            groups.append(row)
            inventory.append(row | dict(
                dataset_id=config["dataset_id"], inventory_version=version,
                reason_code="reviewed_copy" if excluded else "", relative_path=f"{label}/{i}.png",
                file_sha256=digest(image_id.encode()), pixel_sha256=digest(f"pixels-{image_id}".encode()),
            ))
    for name, records in (("inventory", inventory), ("groups", groups)):
        path = source / f"{name}.csv"
        write_csv(path, list(reversed(records)), list(records[0]))
        config[f"{name}_sha256"] = sha256_file(path)
    return tmp_path, config


def test_regenerate_review_and_freeze(release):
    root, config = release
    candidate = data_staging.grouped_split(root, config, "split")
    path = filesystem_path(candidate["manifest"])
    original = path.read_bytes()
    repeated = data_staging.grouped_split(root, config, "split", regenerate=True)
    assert candidate == repeated
    assert original == path.read_bytes()
    assert candidate["counts"] == {"train": 42, "validation": 9, "test": 9}
    assert all(min(classes.values()) > 0 for classes in candidate["per_class"].values())
    assert all(n == 0 for n in candidate["cross_split_overlap"].values())
    with pytest.raises(ValueError, match="audit evidence"):
        data_staging.grouped_split(root, config, "freeze", candidate["sha256"])
    data_staging.grouped_split(root, config, "audit")
    with pytest.raises(ValueError, match="frozen identity"):
        data_staging.grouped_split(root, config, "frozen")
    with pytest.raises(ValueError, match="Reviewed manifest"):
        data_staging.grouped_split(root, config, "freeze", "unreviewed")
    for _ in range(2):
        assert data_staging.grouped_split(root, config, "freeze", candidate["sha256"]) == candidate
    assert data_staging.grouped_split(root, config, "frozen") == candidate
    evidence = root / PREPROCESSING
    filesystem_path(evidence / "frozen_split.json").write_text("{}")
    with pytest.raises(ValueError, match="frozen identity"):
        data_staging.grouped_split(root, config, "frozen")


@pytest.mark.parametrize("edit, message", [
    ("group", "Cross-split overlap in group_id"),
    ("source", "approved source"),
    ("duplicate", "Duplicate"),
    ("missing", "Missing eligible images"),
])
def test_audit_rejects_injected_conflict(release, edit, message):
    root, config = release
    candidate = data_staging.grouped_split(root, config, "split")
    path = filesystem_path(candidate["manifest"])
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if edit == "group":
        rows[0]["split"] = next(name for name in data_staging.SPLIT_PERCENT if name != rows[0]["split"])
    elif edit == "source":
        rows[0]["label"] = "unreviewed"
    elif edit == "duplicate":
        rows.append(rows[0])
    else:
        rows.pop()
    write_csv(path, rows, data_staging.SPLIT_COLUMNS)
    with pytest.raises(ValueError, match=message):
        data_staging.grouped_split(root, config, "audit")
    with pytest.raises(ValueError, match="Existing assignments.csv differs"):
        data_staging.grouped_split(root, config, "split")


@pytest.mark.parametrize("field", ["file_sha256", "pixel_sha256"])
def test_audit_rejects_hash_crossing_group_boundary(release, field):
    root, config = release
    candidate = data_staging.grouped_split(root, config, "split")
    with filesystem_path(candidate["manifest"]).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    foreign = next(row for row in rows if row["split"] != rows[0]["split"])
    foreign[field] = rows[0][field]
    sources = {row["image_id"]: {key: value for key, value in row.items()
                                 if key not in ("split", "split_version")} for row in rows}
    with pytest.raises(ValueError, match=f"Cross-split overlap in {field}"):
        data_staging._audit_split(rows, sources, candidate["split_version"])


def test_frozen_use_rechecks_source_identity(release):
    root, config = release
    result = data_staging.grouped_split(root, config, "split")
    data_staging.grouped_split(root, config, "audit")
    data_staging.grouped_split(root, config, "freeze", result["sha256"])
    source = root / CURATION / "approved_v1"
    filesystem_path(source / "groups.csv").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Source SHA-256 mismatch"):
        data_staging.grouped_split(root, config, "frozen")


def test_whole_groups_take_priority_over_ratio():
    eligible = {
        str((label, i)): {"label": label, "group_id": str(i)} for label in CLASSES for i in range(3)
    }
    assignments, _ = data_staging._allocate_groups(eligible, 7)
    assert set(assignments.values()) == set(data_staging.SPLIT_PERCENT)
    eligible.pop(str(("rock", 0)))
    with pytest.raises(ValueError, match="Too few independent groups"):
        data_staging._allocate_groups(eligible, 7)


def test_atomic_csv_preserves_original_in_deep_directory(tmp_path):
    with TemporaryDirectory(dir=filesystem_path(tmp_path)) as temporary:
        folder = Path(temporary).name
        deep = tmp_path / folder / ("nested-" * 20) / ("release-" + digest("release".encode()))
        path = deep / ("inventory-" + digest("review".encode()) + ".csv")
        assert len(str(path)) >= 260
        write_csv(path, [{"label": "rock"}], ["label"])
        assert sha256_file(path) == digest("label\nrock\n".encode())

        with pytest.raises(ValueError, match="fields not in fieldnames"):
            write_csv(path, [{"label": "paper", "extra": "invalid"}], ["label"])

        assert sha256_file(path) == digest("label\nrock\n".encode())
        assert list(filesystem_path(deep).iterdir()) == [filesystem_path(path)]
