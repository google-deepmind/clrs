# Copyright 2022 DeepMind Technologies Limited. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Unit tests for `evaluation.py`."""

from absl.testing import absltest
from clrs._src import evaluation
from clrs._src import probing
from clrs._src import specs

import jax
import jax.numpy as jnp
import numpy as np


class EvaluationTest(absltest.TestCase):

  def test_reduce_permutations(self):
    b = 8
    n = 16
    pred = jnp.stack([jax.random.permutation(jax.random.PRNGKey(i), n)
                      for i in range(b)])
    heads = jax.random.randint(jax.random.PRNGKey(42), (b,), 0, n)

    perm = probing.DataPoint(name='test',  # pyrefly: ignore[unexpected-keyword]
                             type_=specs.Type.PERMUTATION_POINTER,  # pyrefly: ignore[unexpected-keyword]
                             location=specs.Location.NODE,  # pyrefly: ignore[unexpected-keyword]
                             data=np.asarray(jax.nn.one_hot(pred, n)))  # pyrefly: ignore[unexpected-keyword]
    mask = probing.DataPoint(name='test_mask',  # pyrefly: ignore[unexpected-keyword]
                             type_=specs.Type.MASK_ONE,  # pyrefly: ignore[unexpected-keyword]
                             location=specs.Location.NODE,  # pyrefly: ignore[unexpected-keyword]
                             data=np.asarray(jax.nn.one_hot(heads, n)))  # pyrefly: ignore[unexpected-keyword]
    output = evaluation.fuse_perm_and_mask(perm=perm, mask=mask)
    expected_output = np.array(pred)
    expected_output[np.arange(b), heads] = heads
    self.assertEqual(output.name, 'test')
    self.assertEqual(output.type_, specs.Type.POINTER)
    self.assertEqual(output.location, specs.Location.NODE)
    np.testing.assert_allclose(output.data, expected_output)

  def test_mask_f1_boundary_predictions(self):
    def _eval_mask(pred_data, truth_data):
      truth = probing.DataPoint(
          name='m',
          type_=specs.Type.MASK,
          location=specs.Location.NODE,
          data=np.asarray(truth_data, dtype=np.float32),
      )
      pred = probing.DataPoint(
          name='m',
          type_=specs.Type.MASK,
          location=specs.Location.NODE,
          data=np.asarray(pred_data, dtype=np.float32),
      )
      return evaluation.evaluate((truth,), {'m': pred})['m']

    # Constant 0.5 (sigmoid(0.0)) predicts negative for every element, so
    # positive ground-truth entries must be counted as false negatives (F1=0).
    np.testing.assert_allclose(
        _eval_mask([0.5, 0.5, 0.5, 0.5], [1.0, 1.0, 0.0, 0.0]), 0.0
    )

    # Partial boundary case: tp=1, fp=0, fn=1 -> precision=1, recall=0.5,
    # F1 = 2/3.
    np.testing.assert_allclose(
        _eval_mask([0.9, 0.5, 0.1, 0.0], [1.0, 1.0, 0.0, 0.0]), 2.0 / 3.0
    )

    # All-negative truth with all-0.5 predictions has tp=fp=fn=0 -> F1=1.
    np.testing.assert_allclose(
        _eval_mask([0.5, 0.5, 0.5], [0.0, 0.0, 0.0]), 1.0
    )

    # Masked entries remain ignored even when predicted at 0.5.
    np.testing.assert_allclose(
        _eval_mask([0.9, 0.5], [1.0, specs.OutputClass.MASKED]), 1.0
    )


if __name__ == '__main__':
  absltest.main()
