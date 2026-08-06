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
