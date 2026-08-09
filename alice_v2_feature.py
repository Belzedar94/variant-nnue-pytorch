"""Python feature-registry entry for the board-aware Alice v2 piece feature."""

from collections import OrderedDict

from feature_block import FeatureBlock
from alice_native_v1 import PIECE_SQUARE_DIMENSIONS, PIECE_SQUARE_HASH, PIECE_SQUARE_NAME


class AliceHalfKAv2HmRelV1Block(FeatureBlock):
    def __init__(self):
        super().__init__(
            PIECE_SQUARE_NAME,
            PIECE_SQUARE_HASH,
            OrderedDict(((PIECE_SQUARE_NAME, PIECE_SQUARE_DIMENSIONS),)),
        )


def get_feature_block_clss():
    return [AliceHalfKAv2HmRelV1Block]
