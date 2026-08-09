"""Trainer registry qualification for AliceHalfKAv2_hm_Rel-v1."""

from __future__ import annotations

import unittest

import features


class AliceV2FeatureTests(unittest.TestCase):
    def test_exact_registry_identity(self) -> None:
        block = features.get_feature_block_from_name("AliceHalfKAv2_hm_Rel-v1")
        feature_set = features.get_feature_set_from_name("AliceHalfKAv2_hm_Rel-v1")
        self.assertEqual(block.hash, 0x5280C41E)
        self.assertEqual(block.num_real_features, 45_056)
        self.assertEqual(block.num_virtual_features, 0)
        self.assertEqual(feature_set.name, "AliceHalfKAv2_hm_Rel-v1")
        self.assertEqual(feature_set.hash, 0x5280C41E)
        self.assertEqual(feature_set.num_features, 45_056)


if __name__ == "__main__":
    unittest.main(verbosity=2)
