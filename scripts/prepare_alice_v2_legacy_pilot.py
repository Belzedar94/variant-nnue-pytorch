"""Create sealed, non-overlapping role files for the Alice V2 legacy pilot.

The source run2rl checkpoint was already trained on the recovered corpus, so
the dev/audit roles are monitoring roles for new recovery updates rather than
unseen-generalization claims.  Roles are complete PackedSfenValue records.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import BinaryIO, Sequence


SCHEMA = "ALICE_V2_LEGACY_PILOT_ROLES_V1"
RECORD_BYTES = 72
DEFAULT_TRAIN_RECORDS = 16_777_216
DEFAULT_MONITOR_RECORDS = 262_144
DEFAULT_GUARD_RECORDS = 262_144
DEFAULT_RESERVE_RECORDS = 4_096


class RoleError(RuntimeError):
    """Raised when role construction cannot preserve the sealed contract."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RoleError(message)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _canonical_json(value: object) -> bytes:
    return (
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def _atomic_bytes(path: Path, payload: bytes) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as target:
        target.write(payload)
        target.flush()
        os.fsync(target.fileno())
    os.replace(temporary, path)


def role_layout(
    usable_records: int,
    train_records: int,
    monitor_records: int,
    guard_records: int,
    reserve_records: int = DEFAULT_RESERVE_RECORDS,
) -> dict[str, tuple[int, int]]:
    """Return half-open record intervals for pilot, dev, audit and guards."""

    _require(train_records > 0, "train role must not be empty")
    _require(monitor_records > 0, "monitor roles must not be empty")
    _require(guard_records >= 0, "guard size must not be negative")
    _require(reserve_records >= 0, "monitor reserve must not be negative")
    candidates = monitor_records + reserve_records
    audit_end = usable_records
    audit_start = audit_end - candidates
    guard_2_start = audit_start - guard_records
    dev_end = guard_2_start
    dev_start = dev_end - candidates
    guard_1_start = dev_start - guard_records
    _require(
        train_records <= guard_1_start,
        "source corpus is too small for the requested roles and guards",
    )
    return {
        "train_role": (0, train_records),
        "guard_before_dev": (guard_1_start, dev_start),
        "dev_role": (dev_start, dev_end),
        "guard_before_audit": (guard_2_start, audit_start),
        "audit_role": (audit_start, audit_end),
    }


def _copy_records(
    source: BinaryIO, target: Path, start_record: int, records: int
) -> dict[str, object]:
    _require(not target.exists(), f"refusing to overwrite existing role: {target}")
    source.seek(start_record * RECORD_BYTES)
    remaining = records * RECORD_BYTES
    digest = hashlib.sha256()
    with target.open("xb") as output:
        while remaining:
            chunk = source.read(min(8 * 1024 * 1024, remaining))
            _require(bool(chunk), "source ended while copying a role")
            output.write(chunk)
            digest.update(chunk)
            remaining -= len(chunk)
        output.flush()
        os.fsync(output.fileno())
    return {
        "path": target.name,
        "source_start_record": start_record,
        "records": records,
        "bytes": records * RECORD_BYTES,
        "sha256": digest.hexdigest().upper(),
    }


def _record_digest(record: bytes) -> bytes:
    return hashlib.blake2b(record, digest_size=16).digest()


def _read_records(source: BinaryIO, start_record: int, records: int) -> list[bytes]:
    source.seek(start_record * RECORD_BYTES)
    result: list[bytes] = []
    for _ in range(records):
        record = source.read(RECORD_BYTES)
        _require(len(record) == RECORD_BYTES, "source ended while reading monitor candidates")
        result.append(record)
    return result


def _filter_monitor_candidates(
    train_path: Path,
    candidates: dict[str, list[bytes]],
    target_records: int,
) -> tuple[dict[str, list[bytes]], dict[str, object]]:
    candidate_lookup: dict[bytes, list[tuple[str, int, bytes]]] = {}
    for role, records in candidates.items():
        for index, record in enumerate(records):
            candidate_lookup.setdefault(_record_digest(record), []).append((role, index, record))

    train_matches: set[tuple[str, int]] = set()
    with train_path.open("rb") as source:
        while record := source.read(RECORD_BYTES):
            _require(len(record) == RECORD_BYTES, "partial record in train_role")
            for role, index, candidate in candidate_lookup.get(_record_digest(record), []):
                if candidate == record:
                    train_matches.add((role, index))

    selected: dict[str, list[bytes]] = {"dev_role": [], "audit_role": []}
    selected_exact: dict[bytes, list[bytes]] = {}
    excluded_train = {"dev_role": 0, "audit_role": 0}
    excluded_monitor_duplicate = {"dev_role": 0, "audit_role": 0}
    selection_indices: dict[str, list[int]] = {"dev_role": [], "audit_role": []}
    for role in ("dev_role", "audit_role"):
        for index, record in enumerate(candidates[role]):
            if (role, index) in train_matches:
                excluded_train[role] += 1
                continue
            digest = _record_digest(record)
            if any(previous == record for previous in selected_exact.get(digest, [])):
                excluded_monitor_duplicate[role] += 1
                continue
            selected[role].append(record)
            selected_exact.setdefault(digest, []).append(record)
            selection_indices[role].append(index)
            if len(selected[role]) == target_records:
                break
        _require(
            len(selected[role]) == target_records,
            f"monitor reserve was exhausted while filtering {role}",
        )
    audit = {
        "train_matches_excluded": excluded_train,
        "monitor_duplicates_excluded": excluded_monitor_duplicate,
        "selection_index_sha256": {
            role: hashlib.sha256(
                b"".join(index.to_bytes(8, "little") for index in selection_indices[role])
            ).hexdigest().upper()
            for role in selection_indices
        },
    }
    return selected, audit


def _write_selected_records(
    target: Path,
    records: list[bytes],
    candidate_start: int,
    candidate_count: int,
    selection_sha256: str,
) -> dict[str, object]:
    _require(not target.exists(), f"refusing to overwrite existing role: {target}")
    digest = hashlib.sha256()
    with target.open("xb") as output:
        for record in records:
            output.write(record)
            digest.update(record)
        output.flush()
        os.fsync(output.fileno())
    return {
        "path": target.name,
        "source_start_record": candidate_start,
        "source_candidate_records": candidate_count,
        "selection_index_sha256": selection_sha256,
        "records": len(records),
        "bytes": len(records) * RECORD_BYTES,
        "sha256": digest.hexdigest().upper(),
    }


def _exact_overlap_audit(paths: dict[str, Path]) -> dict[str, object]:
    """Find exact 72-byte record duplication between the three roles."""

    monitors: dict[bytes, tuple[str, bytes]] = {}
    within = {"dev_role": 0, "audit_role": 0}
    cross_dev_audit = 0
    for role in ("dev_role", "audit_role"):
        with paths[role].open("rb") as source:
            while record := source.read(RECORD_BYTES):
                _require(len(record) == RECORD_BYTES, f"partial record in {role}")
                digest = _record_digest(record)
                previous = monitors.get(digest)
                if previous is not None and previous[1] == record:
                    if previous[0] == role:
                        within[role] += 1
                    else:
                        cross_dev_audit += 1
                else:
                    monitors[digest] = (role, record)

    train_monitor = {"dev_role": 0, "audit_role": 0}
    with paths["train_role"].open("rb") as source:
        while record := source.read(RECORD_BYTES):
            _require(len(record) == RECORD_BYTES, "partial record in train_role")
            previous = monitors.get(_record_digest(record))
            if previous is not None and previous[1] == record:
                train_monitor[previous[0]] += 1
    return {
        "algorithm": "BLAKE2b-128 candidate plus exact 72-byte confirmation",
        "within_monitor_duplicates": within,
        "dev_audit_exact_overlap": cross_dev_audit,
        "train_monitor_exact_overlap": train_monitor,
        "passed": cross_dev_audit == 0 and not any(train_monitor.values()),
    }


def prepare(args: argparse.Namespace) -> dict[str, object]:
    _require(args.source.is_file(), "source dataset is missing")
    custody = json.loads(args.custody_manifest.read_text(encoding="utf-8"))
    dataset = custody.get("dataset")
    _require(isinstance(dataset, dict), "custody manifest has no dataset object")
    expected_bytes = int(dataset["bytes"])
    expected_sha = str(dataset["sha256"]).upper()
    physical_records = int(dataset["physicalRecords"])
    usable_records = int(dataset["apparentNonzeroRecords"])
    zero_tail = int(dataset["trailingAllZeroRecords"])
    _require(args.source.stat().st_size == expected_bytes, "source dataset byte size mismatch")
    _require(expected_bytes == physical_records * RECORD_BYTES, "physical record count mismatch")
    _require(physical_records == usable_records + zero_tail, "usable/zero-tail count mismatch")
    if not args.skip_source_hash:
        _require(_sha256_file(args.source) == expected_sha, "source dataset SHA-256 mismatch")

    layout = role_layout(
        usable_records,
        args.train_records,
        args.monitor_records,
        args.guard_records,
        args.reserve_records,
    )
    _require(not args.output.exists(), "output directory already exists")
    args.output.mkdir(parents=True)
    roles: dict[str, dict[str, object]] = {}
    role_paths: dict[str, Path] = {}
    with args.source.open("rb") as source:
        train_begin, train_end = layout["train_role"]
        train_path = args.output / "train_role.bin"
        roles["train_role"] = _copy_records(
            source, train_path, train_begin, train_end - train_begin
        )
        role_paths["train_role"] = train_path
        candidates = {
            role: _read_records(source, layout[role][0], layout[role][1] - layout[role][0])
            for role in ("dev_role", "audit_role")
        }

    selected, filtering = _filter_monitor_candidates(
        train_path, candidates, args.monitor_records
    )
    for role in ("dev_role", "audit_role"):
        begin, end = layout[role]
        path = args.output / f"{role}.bin"
        roles[role] = _write_selected_records(
            path,
            selected[role],
            begin,
            end - begin,
            str(filtering["selection_index_sha256"][role]),
        )
        role_paths[role] = path

    overlap = _exact_overlap_audit(role_paths)
    _require(bool(overlap["passed"]), "exact record overlap was found between roles")
    manifest = {
        "schema": SCHEMA,
        "source": {
            "path": str(args.source.resolve()),
            "bytes": expected_bytes,
            "sha256": expected_sha,
            "sha256_reverified": not args.skip_source_hash,
            "physical_records": physical_records,
            "usable_records": usable_records,
            "excluded_trailing_zero_records": zero_tail,
            "record_bytes": RECORD_BYTES,
            "custody_manifest": str(args.custody_manifest.resolve()),
            "custody_manifest_sha256": _sha256_file(args.custody_manifest),
        },
        "roles": roles,
        "guards": {
            name: {"source_start_record": begin, "records": end - begin}
            for name, (begin, end) in layout.items()
            if name.startswith("guard_")
        },
        "overlap_audit": overlap,
        "monitor_filtering": filtering,
        "claims": {
            "monitoring_only": True,
            "unseen_from_run2rl_claimed": False,
            "game_grouped_split_claimed": False,
            "native_alice_labels_present": False,
        },
    }
    _atomic_bytes(args.output / "roles-manifest.json", _canonical_json(manifest))
    return manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--custody-manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--train-records", type=int, default=DEFAULT_TRAIN_RECORDS)
    parser.add_argument("--monitor-records", type=int, default=DEFAULT_MONITOR_RECORDS)
    parser.add_argument("--guard-records", type=int, default=DEFAULT_GUARD_RECORDS)
    parser.add_argument("--reserve-records", type=int, default=DEFAULT_RESERVE_RECORDS)
    parser.add_argument(
        "--skip-source-hash",
        action="store_true",
        help="Development-only; launch receipts must reverify the full custody hash.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = prepare(args)
    print(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RoleError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1) from error
