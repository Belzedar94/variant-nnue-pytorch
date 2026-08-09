"""Recover exact board-aware chains from a decoded legacy Alice sample.

Only rows whose layer assignment is uniquely proven from an authenticated EPD
root and legal move replay are emitted.  Ambiguous/unmatched rows are counted
and quarantined; the tool never guesses board tags.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY))

from alice_v2_record import AliceV2Record, write_record_file  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(4 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest().upper()


def canonical_json(value: dict) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def load_reference(path: Path):
    spec = importlib.util.spec_from_file_location("alice_recovery_reference", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load Alice reference from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def signature(position) -> tuple[str, str]:
    return (
        "".join("." if piece is None else piece.symbol for piece in position.board),
        position.side_to_move,
    )


def roots(epd: Path):
    with epd.open("r", encoding="ascii") as stream:
        for line in stream:
            fields = line.strip().split()
            if fields:
                yield " ".join(fields[:6])


def normalize_legacy_move(position, move: str) -> str:
    if len(move) not in (4, 5):
        return move
    source = position.board[(ord(move[0]) - ord("a")) + 8 * (int(move[1]) - 1)]
    if source is None or source.kind != "K":
        return move
    target_file = ord(move[2]) - ord("a")
    target_rank = int(move[3]) - 1
    target = position.board[target_file + 8 * target_rank]
    if target is None or target.kind != "R" or target.color != source.color:
        return move
    destination_file = "g" if target_file == 7 else "c"
    return move[:2] + destination_file + move[3] + move[4:]


def replay_gap(position, teacher_move: str, plies: int, target, max_nodes: int):
    move = normalize_legacy_move(position, teacher_move)
    if plies < 1 or not position.is_uci_legal(move):
        return [], 0, "illegal-teacher-move"
    first = position.push_uci(move)
    frontier = {first.fen(): first}
    nodes = 1
    for _ in range(plies - 1):
        next_frontier = {}
        for candidate in frontier.values():
            for legal in candidate.legal_moves():
                successor = candidate.after(legal)
                next_frontier.setdefault(successor.fen(), successor)
                nodes += 1
                if nodes > max_nodes:
                    return [], nodes, "gap-node-limit"
        frontier = next_frontier
        if not frontier:
            break
    matches = [candidate for candidate in frontier.values() if signature(candidate) == target]
    unique = {candidate.fen(): candidate for candidate in matches}
    return list(unique.values()), nodes, "ok"


def seed_candidates(reference, epd: Path, targets: set[tuple[str, str]], root_limit: int) -> tuple[dict, int]:
    candidates: dict[tuple[str, str], set[str]] = defaultdict(set)
    scanned = 0
    for scanned, fen in enumerate(roots(epd), 1):
        if root_limit and scanned > root_limit:
            break
        position = reference.Position.from_fen(fen)
        direct = signature(position)
        if direct in targets:
            candidates[direct].add(position.fen())
        plausible = {
            target
            for target in targets
            if target[1] != direct[1]
            and abs(target[0].count(".") - direct[0].count(".")) <= 1
            and sum(left != right for left, right in zip(target[0], direct[0])) <= 4
        }
        if plausible:
            for move in position.legal_moves():
                successor = position.after(move)
                key = signature(successor)
                if key in plausible:
                    candidates[key].add(successor.fen())
        if targets and all(key in candidates for key in targets):
            break
    return candidates, scanned


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", required=True, type=Path)
    parser.add_argument("--epd", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--root-limit", type=int, default=0)
    parser.add_argument("--max-gap", type=int, default=4)
    parser.add_argument("--max-search-nodes", type=int, default=100_000)
    args = parser.parse_args()
    reference = load_reference(args.reference)
    with args.probe.open("r", encoding="ascii") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows:
        raise ValueError("Legacy probe contains no rows")

    boundaries: list[int] = []
    for index, row in enumerate(rows):
        if index == 0 or row["gamePly"] <= rows[index - 1]["gamePly"]:
            boundaries.append(index)
    targets = {(rows[index]["flat"], rows[index]["stm"]) for index in boundaries}
    candidates, roots_scanned = seed_candidates(reference, args.epd, targets, args.root_limit)

    recovered: list[dict] = []
    quarantine = Counter()
    prior_position = None
    prior_row = None
    for index, row in enumerate(rows):
        delta = None if prior_row is None else row["gamePly"] - prior_row["gamePly"]
        replayable = bool(
            prior_position is not None
            and prior_row is not None
            and delta is not None
            and 1 <= delta <= args.max_gap
        )
        position = None
        proof = None
        if replayable:
            matches, _nodes, status = replay_gap(
                prior_position,
                prior_row["move"],
                delta,
                (row["flat"], row["stm"]),
                args.max_search_nodes,
            )
            if len(matches) == 1:
                position = matches[0]
                proof = "legal-chain" if delta == 1 else f"unique-gap-{delta}"
            elif len(matches) > 1:
                quarantine["ambiguous-gap"] += 1
            elif status != "ok":
                quarantine[status] += 1
            else:
                quarantine["gap-flat-mismatch"] += 1
        if position is None:
            options = candidates.get((row["flat"], row["stm"]), set())
            if len(options) == 1:
                position = reference.Position.from_fen(next(iter(options)))
                proof = "unique-epd-seed"
            elif len(options) > 1:
                quarantine["ambiguous-seed"] += 1
            else:
                quarantine["unmatched-seed"] += 1

        if position is not None:
            move = normalize_legacy_move(position, row["move"])
            if not position.is_uci_legal(move):
                quarantine["recovered-position-illegal-teacher-move"] += 1
                prior_position = None
                prior_row = row
                continue
            recovered.append(
                {
                    "legacyIndex": row["index"],
                    "fen": position.fen(),
                    "move": move,
                    "score": row["score"],
                    "gamePly": row["gamePly"],
                    "result": row["result"],
                    "proof": proof,
                }
            )
            prior_position = position
        else:
            prior_position = None
        prior_row = row

    args.output.mkdir(parents=True, exist_ok=True)
    recovered_path = args.output / "alice-legacy-recovered.jsonl"
    record_path = args.output / "alice-legacy-recovered.alv2"
    receipt_path = args.output / "alice-legacy-recovery-receipt.json"
    recovered_path.write_bytes(
        b"".join(canonical_json(row) + b"\n" for row in recovered)
    )
    write_record_file(
        record_path,
        [
            AliceV2Record(
                row["fen"], row["move"], row["score"], row["gamePly"], row["result"]
            )
            for row in recovered
        ],
    )
    receipt = {
        "schema": "alice-legacy-board-recovery-v1",
        "probeRows": len(rows),
        "boundaryRows": len(boundaries),
        "uniqueBoundarySignatures": len(targets),
        "rootsScanned": roots_scanned,
        "recoveredRows": len(recovered),
        "recoveryRate": len(recovered) / len(rows),
        "proofHistogram": dict(Counter(row["proof"] for row in recovered)),
        "quarantine": dict(sorted(quarantine.items())),
        "boardTagsGuessed": False,
        "ambiguousRowsEmitted": False,
        "trainingPerformed": False,
        "source": {
            "probe": str(args.probe.resolve()),
            "probeSha256": sha256(args.probe),
            "epd": str(args.epd.resolve()),
            "epdSha256": sha256(args.epd),
            "reference": str(args.reference.resolve()),
            "referenceSha256": sha256(args.reference),
        },
        "outputs": {
            recovered_path.name: {"bytes": recovered_path.stat().st_size, "sha256": sha256(recovered_path)},
            record_path.name: {"bytes": record_path.stat().st_size, "sha256": sha256(record_path)},
        },
    }
    receipt_path.write_bytes(canonical_json(receipt) + b"\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
