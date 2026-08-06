# AliceNative-v1 trainer trace contract

`alice_native_v1.py` is the trainer-side scalar definition of the frozen
Alice-native sparse features:

- `AliceHalfKAv2_hm_Rel-v1`: 45,056 inputs, hash `5280C41E`;
- `AliceFullThreats_Rel-v1`: 119,616 inputs, hash `6EE7B82C`; and
- pair feature: `None`.

The module accepts canonical Alice FEN and preserves the physical board of
every piece. It rejects en-passant state and malformed or ambiguous layer
markers before feature extraction. Its sealed trace corpus was produced by the
engine inspection path and covers both relations, global board renaming, a
local layer mutation, board-local threats, and a cross-board pseudoattack
negative control.

Run the trace qualification with:

```text
python -m unittest tests.test_alice_native_v1
```

This module is deliberately not registered as a selectable training feature.
The current binary record loader cannot preserve Alice board identity. A
versioned Alice record with lossless layers, rules identity, and provenance
must land and pass record round-trip qualification before training can use
these features.

## N7 checkpoint and quantization contracts

The `contracts/alice` directory freezes the canonical
`alice-native-checkpoint-v1` and `alice-native-quant-v1` identities. The export
checkpoint is float32-only and has exact tensor names, shapes, and C-order axes.
Quantization uses the exact binary32 value, round-to-nearest with ties to even,
symmetric integer ranges, and no saturation.

`alice_native_export_v1.py` contains the canonical chunk quantizer.
`alice_native_verify_v1.py` deliberately duplicates the tensor scales and
derives rounding from IEEE-754 fields using integer rational arithmetic. It
does not import the exporter. Qualify both paths with:

```text
python -m unittest tests.test_alice_native_quant_v1
```

The historical model and serializer are not compatible with these contracts.
Native checkpoint export, parameter loading, and inference remain unavailable
until their later exact-parity gates are implemented.
