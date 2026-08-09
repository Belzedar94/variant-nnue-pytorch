"""Qualification tests for the board-aware Alice v2 training record."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from alice_v2_record import (
    AliceV2Record,
    AliceV2RecordError,
    HEADER_BYTES,
    RECORD_BYTES,
    pack_header,
    pack_record,
    read_record_file,
    unpack_header,
    unpack_record,
    write_record_file,
)


START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
LAYERED_FEN = "4|k3/8/8/8/4|P3/8/8/4K3 b - - 17 42"


class AliceV2RecordTests(unittest.TestCase):
    def test_frozen_sizes_and_header_round_trip(self) -> None:
        self.assertEqual(HEADER_BYTES, 64)
        self.assertEqual(RECORD_BYTES, 84)
        payload = pack_header(438_255_000)
        self.assertEqual(len(payload), HEADER_BYTES)
        self.assertEqual(unpack_header(payload), 438_255_000)

    def test_record_round_trip_preserves_layer_and_metadata(self) -> None:
        record = AliceV2Record(LAYERED_FEN, None, -123, 81, -1)
        payload = pack_record(record)
        self.assertEqual(len(payload), RECORD_BYTES)
        self.assertEqual(unpack_record(payload), record)

        moved = AliceV2Record(START_FEN, "e2e4", 37, 0, 1)
        self.assertEqual(unpack_record(pack_record(moved)), moved)

    def test_file_contract_forbids_corruption_and_trailing_bytes(self) -> None:
        records = [
            AliceV2Record(START_FEN, "e2e4", 12, 0, 1),
            AliceV2Record(LAYERED_FEN, None, -9, 81, -1),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records.alv2"
            write_record_file(path, records)
            self.assertEqual(path.stat().st_size, HEADER_BYTES + 2 * RECORD_BYTES)
            self.assertEqual(read_record_file(path), records)

            payload = bytearray(path.read_bytes())
            payload[HEADER_BYTES + 4] ^= 0x01
            corrupt = Path(directory) / "corrupt.alv2"
            corrupt.write_bytes(payload)
            with self.assertRaises(AliceV2RecordError):
                read_record_file(corrupt)

            trailing = Path(directory) / "trailing.alv2"
            trailing.write_bytes(path.read_bytes() + b"x")
            with self.assertRaises(AliceV2RecordError):
                read_record_file(trailing)

    def test_en_passant_is_rejected(self) -> None:
        ep = "4k3/8/8/8/8/8/4P3/4K3 w - e3 0 1"
        with self.assertRaises(Exception):
            pack_record(AliceV2Record(ep))


if __name__ == "__main__":
    unittest.main(verbosity=2)
