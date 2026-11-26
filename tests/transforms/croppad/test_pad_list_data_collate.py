# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import unittest

import numpy as np
import torch
from parameterized import parameterized

from monai.data import ArrayDataset, DataLoader, MetaTensor
from monai.data.utils import pad_list_data_collate
from monai.transforms import PadListDataCollate

TESTS = [
    [np.ones((1, 3, 4)), np.ones((1, 5, 2))],
    [torch.ones(1, 3, 4), torch.ones(1, 5, 2)],
    [MetaTensor(torch.ones(1, 3, 4)), MetaTensor(torch.ones(1, 5, 2))],
]


class TestPadListDataCollateArrays(unittest.TestCase):
    @parameterized.expand(TESTS)
    def test_batch_of_arrays(self, first, second):
        for collate in (pad_list_data_collate, PadListDataCollate()):
            out = collate([first, second])
            self.assertTupleEqual(tuple(out.shape), (2, 1, 5, 4))
            # padding adds zeros only, so each element keeps its own sum
            self.assertEqual(out[0].sum().item(), 12)
            self.assertEqual(out[1].sum().item(), 10)

    def test_array_dataset_without_labels(self):
        images = [np.ones((1, 3, 4), dtype=np.float32), np.ones((1, 5, 2), dtype=np.float32)]
        loader = DataLoader(ArrayDataset(images), batch_size=2, collate_fn=pad_list_data_collate)
        self.assertTupleEqual(tuple(next(iter(loader)).shape), (2, 1, 5, 4))


if __name__ == "__main__":
    unittest.main()
