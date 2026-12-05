"""Allocate whole groups, review preprocessing, and verify development-only Colab bundles."""

import argparse
from collections import Counter, defaultdict
import csv
from io import BytesIO, StringIO
import json
import ntpath
from pathlib import Path
from random import Random
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

from .artifacts import (
    BASELINE_CONFIG, CLASSES, DATA_CONFIG, DEVELOPMENT_STAGE, LEGACY_DEVELOPMENT_STAGE,
    FROZEN_COUNTS, VALIDATION_STAGE_SHA256, VALIDATION_SUPPORT, LEGACY_STAGE_SOURCES, PACKAGES, PREPROCESSING, RELEASE, REPOSITORY, SPLIT_NAME, STAGE_FIELDS,
    _check_archive_sha, _check_hashes, _copy_checked_member, _object, _require_fields, _publish_immutable,
    development_stage_rows, digest, filesystem_path, is_sha256, json_bytes,
    load_json, record_name, runtime, safe_members, sha256_file,
)
from .dataset import csv_bytes


SOURCES = ("src/rps/dataset.py", "src/rps/preprocessing.py", "src/rps/data_staging.py", "src/rps/artifacts.py")
SPLIT_PERCENT = {"train": 70, "validation": 15, "test": 15}
SPLIT_COLUMNS = ("dataset_id", "inventory_version", "split_version", "image_id", "relative_path",
                 "label", "group_id", "file_sha256", "pixel_sha256", "split")
SPLIT_ALGORITHM = "group-count-squared-deviation-v1"
SPLIT_ATTEMPTS = 16


def _identity_csv(path, expected_sha256):
    """Hash and parse the same snapshot even if a file is replaced concurrently."""
    content = filesystem_path(path).read_bytes()
    if digest(content) != expected_sha256:
        raise ValueError(f"Source SHA-256 mismatch: {path.name}")
    rows = list(csv.DictReader(StringIO(content.decode("utf-8"), newline="")))
    indexed = {row["image_id"]: row for row in rows}
    if not rows or len(indexed) != len(rows) or "" in indexed:
        raise ValueError(f"Missing or duplicate source image IDs: {path.name}")
    return indexed


def _eligible_split_rows(source, identity):
    version = identity["inventory_version"]
    inventory = _identity_csv(source / "inventory.csv", identity["inventory_sha256"])
    groups = _identity_csv(source / "groups.csv", identity["groups_sha256"])
    if inventory.keys() != groups.keys():
        raise ValueError("Inventory and group image IDs differ")
    eligible = {}
    paths = set()
    for image_id, row in sorted(inventory.items()):
        if row["dataset_id"] != identity["dataset_id"] or row["inventory_version"] != version:
            raise ValueError("Source release or inventory version mismatch")
        if any(row[key] != groups[image_id][key] for key in ("group_id", "label", "disposition")):
            raise ValueError("Reviewed group records disagree with inventory")
        if row["disposition"] == "excluded" and row["reason_code"]:
            continue
        if row["disposition"] != "eligible" or row["label"] not in CLASSES or not row["group_id"]:
            raise ValueError("Unresolved disposition, class or group")
        relative = row["relative_path"]
        if ("\\" in relative or ntpath.splitdrive(relative)[0] or
                any(part in ("", ".", "..") for part in relative.split("/")) or relative.casefold() in paths):
            raise ValueError("Unsafe or duplicate source path")
        paths.add(relative.casefold())
        if not all(is_sha256(row[key]) for key in ("pixel_sha256", "file_sha256")):
            raise ValueError("Missing or invalid content hash")
        eligible[image_id] = {key: row[key] for key in SPLIT_COLUMNS if key not in ("split", "split_version")}
    return eligible


def _allocate_groups(eligible, seed):
    by_group = defaultdict(Counter)
    totals = Counter()
    for row in eligible.values():
        by_group[row["group_id"]][row["label"]] += 1
        totals[row["label"]] += 1
    if any(sum(label in counts for counts in by_group.values()) < len(SPLIT_PERCENT) for label in CLASSES):
        raise ValueError("Too few independent groups to cover each class in every split")

    for attempt in range(SPLIT_ATTEMPTS):
        rng = Random(seed + attempt)
        ordered = sorted(by_group)
        rng.shuffle(ordered)
        ordered.sort(key=lambda group: -by_group[group].total())
        counts = {split: Counter() for split in SPLIT_PERCENT}
        assigned = {}
        remaining_groups = Counter(label for group in ordered for label in by_group[group])
        for group in ordered:
            members = by_group[group]
            remaining_groups.subtract(members.keys())
            # The change in squared error is (error + group size)^2 - error^2.
            # Normalize each term by its population to balance total and class counts.
            def cost(split):
                fraction = SPLIT_PERCENT[split] / 100
                current = counts[split]
                size = members.total()
                delta = size * (2 * (current.total() - fraction * len(eligible)) + size) / len(eligible)
                for label, n in members.items():
                    delta += n * (2 * (current[label] - fraction * totals[label]) + n) / totals[label]
                return delta

            # Leave enough groups to cover the partitions still missing each class.
            candidates = [
                split for split in SPLIT_PERCENT
                if all(sum(counts[other][label] == 0 for other in SPLIT_PERCENT if other != split)
                       <= remaining_groups[label] for label in members)
            ]
            if not candidates:
                break
            rng.shuffle(candidates)
            split = min(candidates, key=cost)
            assigned[group] = split
            counts[split].update(members)
        if len(assigned) == len(by_group) and all(set(counts[split]) == set(CLASSES) for split in counts):
            return assigned, seed + attempt
    raise ValueError(f"Class coverage failed after {SPLIT_ATTEMPTS} seeded attempts; review group constraints")


def _audit_split(records, eligible, version):
    seen = set()
    by_class = {split: dict.fromkeys(CLASSES, 0) for split in SPLIT_PERCENT}
    owners = {key: {} for key in ("group_id", "file_sha256", "pixel_sha256")}
    for row in records:
        image_id, split = row["image_id"], row["split"]
        if image_id in seen or image_id not in eligible or split not in by_class:
            raise ValueError("Duplicate, unknown or invalid split assignment")
        source = eligible[image_id]
        if row["split_version"] != version or any(row[key] != value for key, value in source.items()):
            raise ValueError("Split row differs from its approved source")
        seen.add(image_id)
        for key, values in owners.items():
            if values.setdefault(row[key], split) != split:
                raise ValueError(f"Cross-split overlap in {key}")
        by_class[split][row["label"]] += 1
    if seen != eligible.keys() or any(0 in counts.values() for counts in by_class.values()):
        raise ValueError("Missing eligible images or incomplete class coverage")
    return by_class


def grouped_split(root, config, action, expected_sha256=None, regenerate=False):
    """Generate, audit, explicitly freeze, or verify the reviewed local split."""
    if action not in ("split", "audit", "freeze", "frozen"):
        raise ValueError("Unknown split action")
    root = Path(root).resolve()
    identity = {key: config[key] for key in ("dataset_id", "inventory_version", "inventory_sha256", "groups_sha256")}
    if not all(is_sha256(value) for value in identity.values()) or type(config["seed"]) is not int:
        raise ValueError("Expected approved SHA-256 identities and an integer seed")
    identity.update(seed=config["seed"], algorithm=SPLIT_ALGORITHM, target_percent=SPLIT_PERCENT,
                    max_attempts=SPLIT_ATTEMPTS)
    version = digest(json.dumps(identity, sort_keys=True).encode())
    base = root / RELEASE
    eligible = _eligible_split_rows(base / "curation/approved_v1", identity)
    assigned, used_seed = _allocate_groups(eligible, identity["seed"])
    assignments = (row | {"split_version": version, "split": assigned[row["group_id"]]}
                   for row in eligible.values())
    canonical = csv_bytes(assignments, SPLIT_COLUMNS)
    manifest = base / "splits" / SPLIT_NAME / "assignments.csv"
    if action == "split" and not regenerate:
        _publish_immutable(manifest, canonical)
    content = filesystem_path(manifest).read_bytes()
    reader = csv.DictReader(StringIO(content.decode("utf-8"), newline=""))
    if tuple(reader.fieldnames or ()) != SPLIT_COLUMNS:
        raise ValueError("Split manifest schema differs")
    per_class = _audit_split(reader, eligible, version)
    if content != canonical:
        raise ValueError("Manifest differs from canonical regeneration")
    checksum = digest(content)
    counts = {split: sum(classes.values()) for split, classes in per_class.items()}
    fractions = {split: count / len(eligible) for split, count in counts.items()}
    report = dict(identity, split_version=version, sha256=checksum, selected_seed=used_seed,
                  counts=counts, per_class=per_class, actual_ratio=fractions,
                  deviation={split: fractions[split] - percent / 100 for split, percent in SPLIT_PERCENT.items()},
                  eligible_count=len(eligible), cross_split_overlap=dict.fromkeys(
                      ("image_id", "group_id", "file_sha256", "pixel_sha256"), 0))
    report_bytes = (json.dumps(report, sort_keys=True, indent=2) + "\n").encode()
    evidence = root / PREPROCESSING
    audit, marker = (filesystem_path(evidence / name) for name in ("split_audit.json", "frozen_split.json"))
    if action == "audit":
        _publish_immutable(audit, report_bytes)
    if action in ("freeze", "frozen"):
        if not audit.is_file() or audit.read_bytes() != report_bytes:
            raise ValueError("Matching audit evidence required before freeze or downstream use")
        if action == "freeze":
            if checksum != expected_sha256:
                raise ValueError("Reviewed manifest SHA-256 required for freeze")
            _publish_immutable(marker, report_bytes)
        if not marker.is_file() or marker.read_bytes() != report_bytes:
            raise ValueError("Matching frozen identity required before downstream use")
    return report | {"manifest": str(manifest), "raw_root": str(base / "source/extracted")}


def contract_record(root, config, split, expected=None):
    from .preprocessing import validate_contract

    contract = config["contract"]
    validate_contract(contract)
    identity = digest(json_bytes(contract))
    directory = root / PREPROCESSING
    source_hash = sha256_file(root / "src/rps/preprocessing.py")
    version_id = digest(json_bytes([split["sha256"], identity, source_hash]))
    path = directory / "contracts/rgb_96x144_v1/frozen_contract.json"
    if expected is not None:
        preview_dir = directory / "previews/approved"
        preview = load_json(filesystem_path(preview_dir / "preview_summary.json"))
        if (identity != expected or preview["contract_sha256"] != identity or preview["contract"] != contract
                or preview["split_sha256"] != split["sha256"] or preview["preprocessing_sha256"] != source_hash):
            raise ValueError("Reviewed preview, configuration and frozen split must match")
        files = preview["preview_files"]
        if not files:
            raise ValueError("Missing preview evidence")
        for name, checksum in files.items():
            if sha256_file(preview_dir / record_name(name)) != checksum:
                raise ValueError("Preview figure identity mismatch")
        _publish_immutable(path.parent / "approved_preview.json", json_bytes(preview))
        _publish_immutable(path, json_bytes({"contract": contract, "contract_sha256": identity, "version": version_id,
                                             "split_sha256": split["sha256"], "preprocessing_sha256": source_hash,
                                             "preview_sha256": digest(json_bytes(preview)), "preview_files": files}))
    record = load_json(filesystem_path(path))
    if (record["version"] != version_id or record["contract"] != contract or record["contract_sha256"] != identity
            or record["split_sha256"] != split["sha256"] or record["preprocessing_sha256"] != source_hash
            or record["preview_sha256"] != sha256_file(path.parent / "approved_preview.json")):
        raise ValueError("Frozen preprocessing contract mismatch")
    return path, record


def reference_tensor(path, contract):
    import tensorflow as tf
    from .preprocessing import preprocess

    with tf.device("/CPU:0"):
        return preprocess(path, contract).numpy()


def stage(root, config, split):
    _, frozen = contract_record(root, config, split)
    staged = root / PREPROCESSING / "staging/train_validation_v1"
    saved_audit = staged / "staging_audit.json"
    audit = load_json(saved_audit) if saved_audit.is_file() else {}
    if audit.get("archive") == LEGACY_DEVELOPMENT_STAGE:
        baseline = load_json(root / BASELINE_CONFIG)
        archive = staged / DEVELOPMENT_STAGE
        counts = {name: split["counts"][name] for name in ("train", "validation")}
        if (audit["split_sha256"] != split["sha256"] or audit["split_sha256"] != baseline["split_sha256"]
                or audit["contract_sha256"] != frozen["contract_sha256"]
                or audit["contract_sha256"] != baseline["contract_sha256"] or audit["counts"] != counts
                or audit["source_sha256"].get("src/rps/preprocessing.py") != frozen["preprocessing_sha256"]
                or audit["archive_sha256"] != baseline["stage_archive_sha256"]
                or sha256_file(archive) != baseline["stage_archive_sha256"]):
            raise ValueError("Existing development stage differs from the frozen contract")
        return audit | {"archive": str(archive)}

    import numpy as np

    pins = dict(line.split("==") for line in (root / "requirements.txt").read_text().splitlines()
                if "==" in line and not line.lstrip().startswith("#"))
    versions = runtime({name: pins[name] for name in PACKAGES})
    manifest = filesystem_path(split["manifest"]).read_bytes()
    if digest(manifest) != split["sha256"]:
        raise ValueError("Frozen manifest checksum mismatch")
    reader = csv.DictReader(StringIO(manifest.decode("utf-8"), newline=""))
    allowed = [row for row in reader if row["split"] in {"train", "validation"}]
    counts = Counter(row["split"] for row in allowed)
    if counts != {name: split["counts"][name] for name in ("train", "validation")}:
        raise ValueError("Staging counts differ from the frozen split audit")
    reference = min((row for row in allowed if row["split"] == "train"), key=lambda row: row["image_id"])
    raw = (root / RELEASE / "source/extracted").resolve()
    output = root / PREPROCESSING
    rows = []
    checksums = {}
    with TemporaryDirectory(dir=filesystem_path(output)) as temp:
        archive = Path(temp) / DEVELOPMENT_STAGE
        with ZipFile(archive, "w") as bundle:
            def add(name, content, expected=None):
                if name in checksums:
                    raise ValueError("Duplicate bundle member")
                checksum = digest(content)
                if expected is not None and checksum != expected:
                    raise ValueError(f"Staged image checksum mismatch for {name}")
                bundle.writestr(ZipInfo(name), content)
                checksums[name] = checksum

            for row in allowed:
                source = (raw / row["relative_path"]).resolve()
                if not source.is_relative_to(raw) or not is_sha256(row["image_id"]):
                    raise ValueError("Invalid source identity")
                name = f"images/{row['image_id']}.png"
                content = filesystem_path(source).read_bytes()
                add(name, content, row["file_sha256"])
                if row is reference:
                    reference_bytes = content
                rows.append({key: row[key] for key in STAGE_FIELDS} | {"relative_path": name})
            array = reference_tensor(BytesIO(reference_bytes), frozen["contract"])
            stream = BytesIO()
            np.save(stream, array, allow_pickle=False)
            add("reference.npy", stream.getvalue())
            add("development.csv", csv_bytes(rows, STAGE_FIELDS))
            add("contract.json", json_bytes(frozen))
            for name in SOURCES:
                add(name, (root / name).read_bytes())
            if checksums["src/rps/preprocessing.py"] != frozen["preprocessing_sha256"]:
                raise ValueError("Preprocessing source changed during staging")
            index = {
                "dataset_id": config["dataset_id"], "split_sha256": split["sha256"],
                "contract_sha256": frozen["contract_sha256"], "runtime": versions,
                "git_revision": subprocess.check_output(
                    ["git", "-c", f"safe.directory={root.resolve().as_posix()}", "rev-parse", "HEAD"],
                    cwd=root, text=True).strip(),
                "reference_id": reference["image_id"], "counts": dict(counts),
                "files": checksums,
            }
            index_bytes = json_bytes(index)
            bundle.writestr(ZipInfo("stage.json"), index_bytes)
        with ZipFile(archive) as bundle:
            if set(bundle.namelist()) != set(checksums) | {"stage.json"} or bundle.testzip() is not None:
                raise ValueError("Staging archive integrity check failed")
        directory = output / "staging/train_validation_v1"
        target = directory / archive.name
        _publish_immutable(target, archive.read_bytes())
    audit = {"archive": target.name, "archive_sha256": sha256_file(target), "counts": index["counts"],
             "split_sha256": split["sha256"], "contract_sha256": frozen["contract_sha256"],
             "manifest_sha256": checksums["development.csv"], "source_sha256": {s: checksums[s] for s in SOURCES}}
    _publish_immutable(directory / "staging_audit.json", json_bytes(audit))
    return audit | {"archive": str(target)}


def verify_stage(root, archive, expected):
    if sha256_file(archive) != expected:
        raise ValueError("Uploaded ZIP differs from local staging audit")
    index = load_json(root / "stage.json")
    observed_runtime = runtime(index["runtime"]["packages"])
    expected_names = set(index["files"]) | {"stage.json"}
    with ZipFile(archive) as bundle:
        names = bundle.namelist()
        if len(names) != len(set(names)) or set(names) != expected_names:
            raise ValueError("Unexpected archive membership")
        if bundle.read("stage.json") != (root / "stage.json").read_bytes():
            raise ValueError("Extracted index differs from archive")
    local_files = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if local_files - {"colab_verification.json", "colab-verification.json"} != expected_names:
        raise ValueError("Unexpected extracted file membership. Use a fresh directory and python -B.")
    for name, checksum in index["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or digest(path.read_bytes()) != checksum:
            raise ValueError(f"Content mismatch for {name}")
    frozen = load_json(root / "contract.json")
    contract = frozen["contract"]
    if (digest(json_bytes(contract)) != index["contract_sha256"] or frozen["split_sha256"] != index["split_sha256"]
            or frozen["contract_sha256"] != index["contract_sha256"]
            or frozen["preprocessing_sha256"] != index["files"]["src/rps/preprocessing.py"]):
        raise ValueError("Split or contract identity mismatch")
    source_members = LEGACY_STAGE_SOURCES if "src/rps/phase4.py" in expected_names else SOURCES
    rows = development_stage_rows((root / "development.csv").read_bytes(), index["files"],
                                  contract["class_mapping"], index["counts"], source_members)
    reference = next((row for row in rows["train"] if row["image_id"] == index["reference_id"]), None)
    if reference is None:
        raise ValueError("Reference image must be a training assignment")

    import numpy as np

    actual = reference_tensor(root / reference["relative_path"], contract)
    local = np.load(root / "reference.npy", allow_pickle=False)
    shape = (contract["height"], contract["width"], 3)
    if actual.shape != shape or local.shape != shape or actual.dtype != np.float32 or local.dtype != np.float32:
        raise ValueError("Reference tensor shape or dtype mismatch")
    if not all(np.isfinite(t).all() and t.min() >= 0 and t.max() <= 1 for t in (actual, local)):
        raise ValueError("Reference tensor outside normalized range")
    delta = float(np.max(np.abs(actual - local)))
    if not np.isfinite(delta) or delta > 1e-5:
        raise ValueError(f"Preprocessing parity failed with maximum absolute difference {delta}")
    report = {"status": "passed", "runtime": observed_runtime, "counts": index["counts"], "archive_sha256": expected,
              "split_sha256": index["split_sha256"], "contract_sha256": index["contract_sha256"],
              "reference_id": index["reference_id"], "shape": list(actual.shape), "dtype": actual.dtype.name,
              "max_abs_difference": delta, "tolerance": 1e-5}
    (root / "colab_verification.json").write_bytes(json_bytes(report))
    return report


def extract_development(archive, destination, split, identities, class_mapping, file_hashes, reference=None):
    with filesystem_path(archive).open("rb") as stream:
        _check_archive_sha(stream, VALIDATION_STAGE_SHA256)
        with ZipFile(stream) as bundle:
            members = safe_members(bundle)
            if "stage.json" not in members:
                raise ValueError("Staged ZIP is missing stage.json")
            index = _object(bundle.read(members["stage.json"]), "stage.json")
            _require_fields(index, {"split_sha256": identities["split_sha256"],
                                    "contract_sha256": identities["contract_sha256"],
                                    "counts": FROZEN_COUNTS}, "Staging record")
            files = index.get("files")
            _check_hashes(files)
            if ("stage.json" in files or members.keys() != files.keys() | {"stage.json"}
                    or len(bundle.infolist()) != len(members)):
                raise ValueError("Staged ZIP membership differs from stage.json")
            _require_fields(files, file_hashes, "Staging checksums")
            content = bundle.read(members["development.csv"])
            if digest(content) != files["development.csv"]:
                raise ValueError("Filtered development manifest checksum mismatch")
            rows = development_stage_rows(content, files, class_mapping, FROZEN_COUNTS, LEGACY_STAGE_SOURCES,
                                          validation_support=VALIDATION_SUPPORT)[split]
            if reference is not None and not any(
                row["image_id"] == reference["image_id"] and row["file_sha256"] == reference["image_sha256"]
                for row in rows
            ):
                raise ValueError("Export validation reference differs from the staged assignment")
            for row in rows:
                name = row["relative_path"]
                _copy_checked_member(bundle, members[name], destination / name, row["file_sha256"])
        _check_archive_sha(stream, VALIDATION_STAGE_SHA256)
    return rows


def development_images(stage_zip, destination, split):
    """Extract only one partition of the approved development stage in manifest order."""
    if split not in ("train", "validation"):
        raise ValueError("Choose the train or validation partition of the development stage")
    approved = load_json(REPOSITORY / BASELINE_CONFIG)
    return extract_development(
        stage_zip, filesystem_path(destination), split, approved, approved["class_mapping"], {},
    )


def _examples(manifest, mapping, seed):
    by_label = defaultdict(list)
    with filesystem_path(manifest).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["split"] == "train":
                by_label[row["label"]].append(row)
    rng = Random(seed)
    selected = []
    for label in sorted(mapping, key=mapping.get):
        members = sorted(by_label[label], key=lambda row: row["image_id"])
        if not members:
            raise ValueError(f"Training split has no examples for {label}")
        selected.extend(rng.sample(members, min(2, len(members))))
    return selected


def _panel(axis, pixels, title):
    axis.imshow(pixels, interpolation="nearest")
    axis.set_title(title, fontsize=9)
    axis.set_axis_off()


def _isolated(image, key, value, seed, step):
    import numpy as np
    from .preprocessing import augment_image

    # For the optional flip panel, show the applied branch of the 50% draw.
    expected_flip = image.numpy()[:, ::-1, :] if key == "horizontal_flip" else None
    for preview_step in range(step, step + 64):
        pair = [seed, preview_step]
        output = augment_image(image, {key: value}, pair).numpy()
        if expected_flip is None or np.array_equal(output, expected_flip):
            return output, pair
    raise ValueError("Could not reproduce the horizontal flip for this preview seed")


def run_preview(root, config_path):
    """Save training grids and their review record, then return the record."""
    from matplotlib.figure import Figure
    import numpy as np
    from PIL import Image, ImageOps
    from .preprocessing import preprocess

    root = Path(root).resolve()
    preprocessing_sha256 = sha256_file(root / "src" / "rps" / "preprocessing.py")
    config = load_json(root / config_path)

    split = grouped_split(root, config, "frozen")
    contract = config["contract"]
    contract_sha256 = digest(json_bytes(contract))
    seed = config["seed"]
    examples = _examples(split["manifest"], contract["class_mapping"], seed)
    alternative = {**contract, "height": 128, "width": 128}
    settings = contract["augmentation"]
    transforms = [
        ("rotation_degrees", "Rotation"), ("translation_fraction", "Translation"),
        ("zoom_fraction", "Zoom"), ("brightness_delta", "Brightness"),
        ("horizontal_flip", "Flip trial"),
    ]
    size_grid = Figure(figsize=(9, 2.25 * len(examples)), layout="constrained")
    aug_grid = Figure(figsize=(16, 2.25 * len(examples)), layout="constrained")
    sizes = size_grid.subplots(len(examples), 3, squeeze=False)
    aug = aug_grid.subplots(len(examples), len(transforms) + 1, squeeze=False)
    records = []
    raw_root = Path(split["raw_root"]).resolve()
    for i, row in enumerate(examples):
        path = (raw_root / row["relative_path"]).resolve()
        if not path.is_relative_to(raw_root) or sha256_file(path) != row["file_sha256"]:
            raise ValueError(f"Training source verification failed for {row['image_id']}")
        with Image.open(filesystem_path(path)) as source:
            original = ImageOps.exif_transpose(source).convert("RGB")
        image = preprocess(path, contract)
        label = f"{row['label']} · {row['image_id'][:8]}"
        _panel(sizes[i, 0], original, label + " · source")
        _panel(sizes[i, 1], image, f"Candidate {contract['width']} × {contract['height']}")
        _panel(sizes[i, 2], preprocess(path, alternative), "Comparison 128 × 128")
        _panel(aug[i, 0], image, label + " · baseline")
        seeds = {}
        for j, (key, title) in enumerate(transforms, start=1):
            value = True if key == "horizontal_flip" else settings[key]
            pixels, pair = _isolated(image, key, value, seed, (i * len(transforms) + j) * 64)
            _panel(aug[i, j], pixels, title + f" ({value})")
            seeds[key] = pair
        records.append({
            "image_id": row["image_id"], "label": row["label"],
            "file_sha256": row["file_sha256"], "transform_seeds": seeds,
            "output_shape": image.shape.as_list(), "output_dtype": image.dtype.name,
            "output_range": [float(np.min(image)), float(np.max(image))],
        })

    previews = root / PREPROCESSING / "previews"
    directory = previews / ("replay" if (previews / "approved/preview_summary.json").exists() else "approved")
    output = filesystem_path(directory)
    output.mkdir(parents=True, exist_ok=True)
    files = {}
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)
        for name, figure in [("preprocessing", size_grid), ("augmentation", aug_grid)]:
            path = stage / f"{name}.png"
            figure.savefig(path, dpi=110)
            checksum = sha256_file(path)
            filename = f"{name}.png"
            files[filename] = checksum
            path.replace(output / filename)
        summary = {
            "dataset_id": config["dataset_id"], "split_version": split["split_version"],
            "split_sha256": split["sha256"], "contract_sha256": contract_sha256, "contract": contract,
            "preprocessing_sha256": preprocessing_sha256,
            "seed": seed, "comparison_size": [128, 128], "preview_files": files,
            "selection": "Up to two training images per class, sampled from sorted IDs.",
            "examples": records,
        }
        record = stage / "preview_summary.json"
        record.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        record.replace(output / record.name)
    print(f"Training previews: {directory}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("split", "audit", "freeze", "approve-contract", "stage"):
        subparser = commands.add_parser(name)
        subparser.add_argument("--config", type=Path, default=DATA_CONFIG)
        if name in {"freeze", "approve-contract"}:
            subparser.add_argument("--expected-sha256", required=True)
        if name == "audit":
            subparser.add_argument("--regenerate", action="store_true")
    hosted = commands.add_parser("verify-stage")
    hosted.add_argument("--root", type=Path, default=Path.cwd())
    hosted.add_argument("--archive", required=True, type=Path)
    hosted.add_argument("--expected-sha256", required=True)
    args = parser.parse_args()
    if args.command == "verify-stage":
        result = verify_stage(args.root.resolve(), args.archive, args.expected_sha256)
    else:
        root = Path.cwd()
        config = load_json(args.config)
        action = args.command if args.command in {"split", "audit", "freeze"} else "frozen"
        result = grouped_split(root, config, action, expected_sha256=getattr(args, "expected_sha256", None)
                              if action == "freeze" else None, regenerate=getattr(args, "regenerate", False))
        if args.command == "approve-contract":
            path, record = contract_record(root, config, result, args.expected_sha256)
            result = {"frozen_contract": str(path), "contract_sha256": record["contract_sha256"]}
        if args.command == "stage":
            result = stage(root, config, result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
