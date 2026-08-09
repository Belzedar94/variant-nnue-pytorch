"""Versioned, board-aware binary records for Alice NNUE v2.

The legacy PackedSfenValue path intentionally remains untouched.  This format
stores the Alice layer bit next to every occupied coordinate and rejects
en-passant state, unknown rules/features, corrupt checksums, and trailing bytes.
It is the input contract for ``AliceHalfKAv2_hm_Rel-v1`` only.
"""

from __future__ import annotations

from dataclasses import dataclass
import struct
from pathlib import Path
from typing import Iterable, Iterator
import zlib

from alice_native_v1 import PIECE_CODE, PIECE_SQUARE_HASH, Position


MAGIC = b"ALICEV2\0"
SCHEMA_VERSION = 1
HEADER_BYTES = 64
RECORD_BYTES = 84
ENDIAN_LITTLE = 1
HEADER_FLAG_EP_FORBIDDEN = 1
RECORD_FLAG_HAS_MOVE = 1
RULES_ID = "alice-rules-v1"
FEATURE_ID = "AliceHalfKAv2_hm_Rel-v1"
RULES_ID_HASH = zlib.crc32(RULES_ID.encode("ascii")) & 0xFFFFFFFF

HEADER_STRUCT = struct.Struct("<8sHHHBBIIQ28sI")
RECORD_STRUCT = struct.Struct("<64sIhHbBBBHHI")

if HEADER_STRUCT.size != HEADER_BYTES:
    raise AssertionError(f"Alice v2 header size drifted to {HEADER_STRUCT.size}")
if RECORD_STRUCT.size != RECORD_BYTES:
    raise AssertionError(f"Alice v2 record size drifted to {RECORD_STRUCT.size}")

PROMOTION_TO_CODE = {None: 0, "q": 1, "r": 2, "b": 3, "n": 4}
CODE_TO_PROMOTION = {value: key for key, value in PROMOTION_TO_CODE.items()}
VALID_PIECE_CODES = frozenset(PIECE_CODE.values())
CASTLING_BITS = {"K": 1, "Q": 2, "k": 4, "q": 8}


class AliceV2RecordError(ValueError):
    """Raised when an Alice v2 record violates the sealed binary contract."""


@dataclass(frozen=True)
class AliceV2Record:
    fen: str
    move: str | None = None
    score: int = 0
    game_ply: int = 0
    result: int = 0


def _crc32(payload: bytes) -> int:
    return zlib.crc32(payload) & 0xFFFFFFFF


def _square(name: str) -> int:
    if len(name) != 2 or name[0] not in "abcdefgh" or name[1] not in "12345678":
        raise AliceV2RecordError(f"Invalid square: {name}")
    return ord(name[0]) - ord("a") + 8 * (ord(name[1]) - ord("1"))


def _square_name(square: int) -> str:
    return "abcdefgh"[square % 8] + str(square // 8 + 1)


def _position_to_fen(position: Position) -> str:
    ranks: list[str] = []
    for rank in range(7, -1, -1):
        fields: list[str] = []
        empty = 0
        for file_index in range(8):
            piece = position.board[file_index + 8 * rank]
            if piece is None:
                empty += 1
                continue
            if empty:
                fields.append(str(empty))
                empty = 0
            fields.append(("|" if piece.board == "B" else "") + piece.symbol)
        if empty:
            fields.append(str(empty))
        ranks.append("".join(fields))
    return (
        "/".join(ranks)
        + f" {position.side_to_move} {position.castling or '-'} -"
        + f" {position.halfmove_clock} {position.fullmove_number}"
    )


def _encode_cells(position: Position) -> bytes:
    cells = bytearray(64)
    pieces = 0
    white_kings = 0
    black_kings = 0
    for square, piece in enumerate(position.board):
        if piece is None:
            continue
        pieces += 1
        code = PIECE_CODE[piece.symbol]
        cells[square] = code | (0x10 if piece.board == "B" else 0)
        white_kings += piece.symbol == "K"
        black_kings += piece.symbol == "k"
    if not 2 <= pieces <= 32:
        raise AliceV2RecordError(f"Alice positions require 2..32 pieces, got {pieces}")
    if white_kings != 1 or black_kings != 1:
        raise AliceV2RecordError("Exactly one king of each color is required")
    return bytes(cells)


def _decode_cells(cells: bytes, side: int, castling_bits: int, halfmove: int, fullmove: int) -> Position:
    if len(cells) != 64:
        raise AliceV2RecordError("Cell payload must contain exactly 64 bytes")
    symbols_by_code = {value: key for key, value in PIECE_CODE.items()}
    board = [None] * 64
    from alice_native_v1 import Piece

    for square, encoded in enumerate(cells):
        if encoded == 0:
            continue
        if encoded & 0xE0:
            raise AliceV2RecordError(f"Reserved cell bits are set at square {square}")
        code = encoded & 0x0F
        if code not in VALID_PIECE_CODES:
            raise AliceV2RecordError(f"Unknown piece code {code} at square {square}")
        board[square] = Piece(symbols_by_code[code], "B" if encoded & 0x10 else "A")

    castling = "".join(token for token in "KQkq" if castling_bits & CASTLING_BITS[token])
    position = Position(tuple(board), "b" if side else "w", castling, halfmove, fullmove)
    # Reparse the canonical FEN to apply the same semantic validation as all
    # trainer-side Alice feature traces.
    return Position.from_fen(_position_to_fen(position))


def _encode_move(position: Position, move: str | None) -> tuple[int, int]:
    if move is None:
        return 0, 0
    if len(move) not in (4, 5):
        raise AliceV2RecordError(f"Invalid UCI move: {move}")
    source = _square(move[:2])
    target = _square(move[2:4])
    promotion = move[4] if len(move) == 5 else None
    if promotion not in PROMOTION_TO_CODE:
        raise AliceV2RecordError(f"Invalid promotion suffix: {move}")
    piece = position.board[source]
    if piece is None:
        raise AliceV2RecordError(f"Move source is empty: {move}")
    castling = int(piece.symbol.upper() == "K" and abs(source - target) == 2)
    packed = (
        source
        | (target << 6)
        | (PROMOTION_TO_CODE[promotion] << 12)
        | (int(piece.board == "B") << 15)
        | (castling << 16)
    )
    return packed, RECORD_FLAG_HAS_MOVE


def _decode_move(position: Position, packed: int, flags: int) -> str | None:
    if not flags & RECORD_FLAG_HAS_MOVE:
        if packed:
            raise AliceV2RecordError("A record without HAS_MOVE must store a zero move")
        return None
    if flags & ~RECORD_FLAG_HAS_MOVE:
        raise AliceV2RecordError(f"Unknown record flags: 0x{flags:02X}")
    source = packed & 0x3F
    target = (packed >> 6) & 0x3F
    promotion_code = (packed >> 12) & 0x07
    from_board = (packed >> 15) & 1
    castling = (packed >> 16) & 1
    if packed >> 17:
        raise AliceV2RecordError("Reserved move bits are set")
    if promotion_code not in CODE_TO_PROMOTION:
        raise AliceV2RecordError(f"Unknown promotion code: {promotion_code}")
    piece = position.board[source]
    if piece is None or int(piece.board == "B") != from_board:
        raise AliceV2RecordError("Move source layer does not match the stored position")
    expected_castling = int(piece.symbol.upper() == "K" and abs(source - target) == 2)
    if castling != expected_castling:
        raise AliceV2RecordError("Stored castling bit disagrees with the move")
    return _square_name(source) + _square_name(target) + (CODE_TO_PROMOTION[promotion_code] or "")


def pack_record(record: AliceV2Record) -> bytes:
    position = Position.from_fen(record.fen)
    if not -32768 <= record.score <= 32767:
        raise AliceV2RecordError("Score does not fit int16")
    if not 0 <= record.game_ply <= 65535:
        raise AliceV2RecordError("game_ply does not fit uint16")
    if record.result not in (-1, 0, 1):
        raise AliceV2RecordError("Result must be -1, 0, or 1")
    if not 0 <= position.halfmove_clock <= 65535 or not 1 <= position.fullmove_number <= 65535:
        raise AliceV2RecordError("Move counters do not fit uint16")

    cells = _encode_cells(position)
    move, flags = _encode_move(position, record.move)
    castling_bits = 0 if position.castling == "-" else sum(
        CASTLING_BITS[token] for token in position.castling
    )
    prefix = RECORD_STRUCT.pack(
        cells,
        move,
        record.score,
        record.game_ply,
        record.result,
        int(position.side_to_move == "b"),
        castling_bits,
        flags,
        position.halfmove_clock,
        position.fullmove_number,
        0,
    )
    return prefix[:-4] + struct.pack("<I", _crc32(prefix[:-4]))


def unpack_record(payload: bytes) -> AliceV2Record:
    if len(payload) != RECORD_BYTES:
        raise AliceV2RecordError(f"Record must be {RECORD_BYTES} bytes")
    if _crc32(payload[:-4]) != struct.unpack_from("<I", payload, RECORD_BYTES - 4)[0]:
        raise AliceV2RecordError("Record CRC32 mismatch")
    cells, packed_move, score, game_ply, result, side, castling, flags, halfmove, fullmove, _crc = RECORD_STRUCT.unpack(payload)
    if side not in (0, 1) or castling & ~0x0F:
        raise AliceV2RecordError("Invalid side-to-move or castling bits")
    if result not in (-1, 0, 1):
        raise AliceV2RecordError("Invalid game result")
    position = _decode_cells(cells, side, castling, halfmove, fullmove)
    move = _decode_move(position, packed_move, flags)
    return AliceV2Record(_position_to_fen(position), move, score, game_ply, result)


def pack_header(record_count: int) -> bytes:
    if not 0 <= record_count <= 0xFFFFFFFFFFFFFFFF:
        raise AliceV2RecordError("record_count does not fit uint64")
    prefix = HEADER_STRUCT.pack(
        MAGIC,
        SCHEMA_VERSION,
        HEADER_BYTES,
        RECORD_BYTES,
        ENDIAN_LITTLE,
        HEADER_FLAG_EP_FORBIDDEN,
        RULES_ID_HASH,
        PIECE_SQUARE_HASH,
        record_count,
        bytes(28),
        0,
    )
    return prefix[:-4] + struct.pack("<I", _crc32(prefix[:-4]))


def unpack_header(payload: bytes) -> int:
    if len(payload) != HEADER_BYTES:
        raise AliceV2RecordError(f"Header must be {HEADER_BYTES} bytes")
    if _crc32(payload[:-4]) != struct.unpack_from("<I", payload, HEADER_BYTES - 4)[0]:
        raise AliceV2RecordError("Header CRC32 mismatch")
    magic, version, header_bytes, record_bytes, endian, flags, rules_hash, feature_hash, count, reserved, _crc = HEADER_STRUCT.unpack(payload)
    expected = (MAGIC, SCHEMA_VERSION, HEADER_BYTES, RECORD_BYTES, ENDIAN_LITTLE, HEADER_FLAG_EP_FORBIDDEN, RULES_ID_HASH, PIECE_SQUARE_HASH)
    actual = (magic, version, header_bytes, record_bytes, endian, flags, rules_hash, feature_hash)
    if actual != expected:
        raise AliceV2RecordError(f"Unsupported Alice v2 header: {actual!r}")
    if any(reserved):
        raise AliceV2RecordError("Reserved header bytes must be zero")
    return count


def write_record_file(path: str | Path, records: Iterable[AliceV2Record]) -> None:
    materialized = list(records)
    target = Path(path)
    with target.open("wb") as stream:
        stream.write(pack_header(len(materialized)))
        for record in materialized:
            stream.write(pack_record(record))


def iter_record_file(path: str | Path) -> Iterator[AliceV2Record]:
    source = Path(path)
    with source.open("rb") as stream:
        count = unpack_header(stream.read(HEADER_BYTES))
        expected_size = HEADER_BYTES + count * RECORD_BYTES
        actual_size = source.stat().st_size
        if actual_size != expected_size:
            raise AliceV2RecordError(
                f"File size mismatch: expected {expected_size}, got {actual_size}"
            )
        for _ in range(count):
            yield unpack_record(stream.read(RECORD_BYTES))
        if stream.read(1):
            raise AliceV2RecordError("Trailing bytes are forbidden")


def read_record_file(path: str | Path) -> list[AliceV2Record]:
    return list(iter_record_file(path))
