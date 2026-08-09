"""Build a deterministic legal Alice v2 evaluation/transition corpus."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import sys


REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY))

from alice_native_v1 import trace_fen  # noqa: E402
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
    spec = importlib.util.spec_from_file_location("alice_rules_reference", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load Alice reference from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def root_fens(epd: Path):
    with epd.open("r", encoding="ascii") as stream:
        for line_number, line in enumerate(stream, 1):
            fields = line.strip().split()
            if not fields:
                continue
            if len(fields) < 6:
                raise ValueError(f"EPD line {line_number} has fewer than six FEN fields")
            yield line_number, " ".join(fields[:6])


def choose_move(position, moves, rng: random.Random, walk_index: int):
    def is_capture(move) -> bool:
        mover = position.board[move.from_square]
        victim = position.board[move.to_square]
        return bool(mover and victim and mover.layer == victim.layer and mover.color != victim.color)

    captures = [move for move in moves if is_capture(move)]
    promotions = [move for move in moves if move.promotion]
    castles = [move for move in moves if move.castling]
    # One third of walks aggressively traverses all material/phase stacks;
    # the rest retain broader positional diversity.
    if walk_index % 3 == 0 and captures:
        pool = captures
    elif promotions:
        pool = promotions
    elif castles and walk_index % 5 == 0:
        pool = castles
    else:
        pool = moves
    return sorted(pool, key=lambda move: move.uci())[rng.randrange(len(pool))]


def feature_lists(fen: str) -> tuple[list[int], list[int], Counter]:
    trace = trace_fen(fen)
    white = [item["index"] for item in trace[0]["pieceFeatures"]]
    black = [item["index"] for item in trace[1]["pieceFeatures"]]
    relations = Counter(
        item["relation"]
        for perspective in trace
        for item in perspective["pieceFeatures"]
    )
    return white, black, relations


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epd", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--positions", type=int, default=1_200)
    parser.add_argument("--roots", type=int, default=96)
    parser.add_argument("--max-plies", type=int, default=192)
    parser.add_argument("--seed", type=int, default=0xA11CE202)
    args = parser.parse_args()
    if args.positions < 1_000:
        raise ValueError("The sealed v2 corpus must contain at least 1,000 positions")

    reference = load_reference(args.reference)
    rng = random.Random(args.seed)
    entries: dict[str, dict] = {}
    transitions: list[dict] = []
    phase_histogram: Counter[int] = Counter()
    relation_histogram: Counter[str] = Counter()
    root_lines = list(root_fens(args.epd))[: args.roots]
    if not root_lines:
        raise ValueError("No Alice EPD roots were found")

    for walk_index, (line_number, root_fen) in enumerate(root_lines):
        position = reference.Position.from_fen(root_fen)
        seen_in_walk: set[tuple[object, ...]] = set()
        for walk_ply in range(args.max_plies):
            identity = position.identity()
            if identity in seen_in_walk:
                break
            seen_in_walk.add(identity)
            fen = position.fen()
            legal = position.legal_moves()
            move = choose_move(position, legal, rng, walk_index) if legal else None
            white, black, relations = feature_lists(fen)
            pieces = sum(piece is not None for piece in position.board)
            phase = (pieces - 1) * 8 // 32
            if fen not in entries:
                entry_id = f"p{len(entries):06d}"
                entries[fen] = {
                    "id": entry_id,
                    "fen": fen,
                    "move": None if move is None else move.uci(),
                    "pieceCount": pieces,
                    "phaseStack": phase,
                    "rootLine": line_number,
                    "walkPly": walk_ply,
                    "whiteFeatures": white,
                    "blackFeatures": black,
                }
                phase_histogram[phase] += 1
                relation_histogram.update(relations)
            if move is None:
                break
            next_position = position.after(move)
            transitions.append(
                {
                    "from": entries[fen]["id"],
                    "move": move.uci(),
                    "toFen": next_position.fen(),
                }
            )
            position = next_position
            if len(entries) >= args.positions and len(phase_histogram) == 8:
                break
        if len(entries) >= args.positions and len(phase_histogram) == 8:
            break

    if len(entries) < args.positions:
        raise RuntimeError(f"Only generated {len(entries)} unique legal positions")
    if len(phase_histogram) != 8:
        raise RuntimeError(f"Corpus did not cover all eight phase stacks: {dict(phase_histogram)}")

    args.output.mkdir(parents=True, exist_ok=True)
    corpus_path = args.output / "alice-v2-corpus.jsonl"
    transition_path = args.output / "alice-v2-transitions.jsonl"
    binary_path = args.output / "alice-v2-corpus.alv2"
    roots_path = args.output / "alice-v2-search-roots.epd"
    manifest_path = args.output / "alice-v2-corpus-manifest.json"

    ordered = list(entries.values())
    corpus_path.write_bytes(b"".join(canonical_json(entry) + b"\n" for entry in ordered))
    transition_path.write_bytes(
        b"".join(canonical_json(edge) + b"\n" for edge in transitions)
    )
    roots_path.write_text("\n".join(entry["fen"] for entry in ordered) + "\n", encoding="ascii")
    records = [
        AliceV2Record(
            entry["fen"],
            entry["move"],
            score=0,
            game_ply=2 * (int(entry["fen"].split()[5]) - 1)
            + int(entry["fen"].split()[1] == "b"),
            result=0,
        )
        for entry in ordered
    ]
    write_record_file(binary_path, records)

    active_rows = [len(entry["whiteFeatures"]) for entry in ordered]
    manifest = {
        "schema": "alice-v2-benchmark-corpus-v1",
        "rules": "alice-rules-v1",
        "feature": "AliceHalfKAv2_hm_Rel-v1",
        "seed": args.seed,
        "positionCount": len(ordered),
        "transitionCount": len(transitions),
        "sourceRootCount": len(root_lines),
        "sourceEpd": str(args.epd.resolve()),
        "sourceEpdBytes": args.epd.stat().st_size,
        "sourceEpdSha256": sha256(args.epd),
        "reference": str(args.reference.resolve()),
        "referenceSha256": sha256(args.reference),
        "phaseHistogram": {str(key): phase_histogram[key] for key in range(8)},
        "relationHistogram": dict(sorted(relation_histogram.items())),
        "activeRows": {
            "minimum": min(active_rows),
            "maximum": max(active_rows),
            "mean": sum(active_rows) / len(active_rows),
        },
        "files": {},
    }
    for path in (corpus_path, transition_path, binary_path, roots_path):
        manifest["files"][path.name] = {
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
    manifest_path.write_bytes(canonical_json(manifest) + b"\n")
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
