# coding=utf-8
# Copyright 2022 The Google Research Authors.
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

"""Tests for flow_utils."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from scipy import ndimage
from sofima import flow_utils


def _reference_reconcile_flows(
    flows,
    max_gradient: float,
    max_deviation: float,
    min_patch_size: int,
    min_delta_z: int = 0,
) -> np.ndarray:
  """Pure NumPy/SciPy reference implementation of reconcile_flows."""
  ret = flows[0].copy()
  for f in flows[1:]:
    m = np.isnan(ret[0, ...])
    if ret.shape[0] == 3:
      m &= np.abs(f[2, ...]) >= min_delta_z
    if np.any(m):
      ret[:, m] = f[:, m]

  if max_gradient > 0:
    m = np.abs(np.diff(ret[0, ...], axis=-1, prepend=0)) > max_gradient
    m |= np.abs(np.diff(ret[0, ...], axis=-1, append=0)) > max_gradient
    m |= np.abs(np.diff(ret[1, ...], axis=-2, prepend=0)) > max_gradient
    m |= np.abs(np.diff(ret[1, ...], axis=-2, append=0)) > max_gradient
    flow_utils.apply_mask(ret, m)

  if max_deviation > 0:
    med = ndimage.median_filter(np.nan_to_num(ret), size=(1, 1, 3, 3))
    bad = np.max(np.abs(med - ret)[:2, ...], axis=0) > max_deviation
    flow_utils.apply_mask(ret, bad)

  if min_patch_size > 0:
    bad = np.zeros(ret[0, ...].shape, dtype=bool)
    valid = ~np.any(np.isnan(ret), axis=0)
    for z in range(valid.shape[0]):
      labeled, _ = ndimage.label(valid[z, ...])
      ids, sizes = np.unique(labeled, return_counts=True)
      small = ids[sizes < min_patch_size]
      bad[z, ...][
          np.isin(labeled.ravel(), small).ravel().reshape(labeled.shape)
      ] = True
    flow_utils.apply_mask(ret, bad)

  return ret


class FlowUtilsTest(parameterized.TestCase):

  def test_apply_mask(self):
    flow = np.zeros((3, 1, 50, 50))
    mask = np.zeros((1, 50, 50), dtype=bool)
    mask[0, 10, 15] = True
    mask[0, 3, 4] = True
    flow_utils.apply_mask(flow, mask)

    expected = np.zeros((3, 1, 50, 50))
    expected[:, 0, 10, 15] = np.nan
    expected[:, 0, 3, 4] = np.nan

    np.testing.assert_array_equal(flow, expected)

  def test_clean_flow(self):
    flow = np.zeros((4, 1, 50, 40))
    flow[2, ...] = 2.0
    flow[2, 0, 10, 20] = 1.2
    flow[3, 0, 10, 22] = 1.2
    flow[3, 0, 10, 24] = 1.6
    flow[0, 0, 5, 4] = 12
    flow[1, 0, 5, 6] = -14
    flow[:, 0, 5, 10] = 2
    flow[:, 0, 15, 10] = 7

    cleaned = flow_utils.clean_flow(
        flow,
        min_peak_ratio=1.4,
        min_peak_sharpness=1.6,
        max_magnitude=10,
        max_deviation=5)

    expected = np.zeros((2, 1, 50, 40))
    expected[:, 0, 5, 10] = 2
    expected[:, 0, 15, 10] = np.nan  # median filter
    expected[:, 0, 10, 20] = np.nan  # peak sharpness
    expected[:, 0, 10, 22] = np.nan  # peak ratio
    expected[:, 0, 5, 4] = np.nan  # magnitude
    expected[:, 0, 5, 6] = np.nan  # magnitude

    np.testing.assert_array_equal(cleaned, expected)

  def test_reconcile_flows(self):
    flow1 = np.full((3, 1, 50, 40), np.nan)
    flow2 = np.full((3, 1, 50, 40), np.nan)
    flow3 = np.full((3, 1, 50, 40), np.nan)

    flow1[:, 0, 10, 10] = 2.
    flow2[:, 0, 10, 10] = 3.  # ignored, flow1 preferred.

    flow3[:, 0, 20, 20] = 4.
    flow2[:, 0, 20, 20] = 1.  # ignored, min_delta_z.

    flow2[:, 0, 30:35, 30:35] = 5
    flow2[0, 0, 32, 32] = 15  # ignored, max_deviation.

    reconciled = flow_utils.reconcile_flows([flow1, flow2, flow3],
                                            max_gradient=0,
                                            max_deviation=8,
                                            min_patch_size=0,
                                            min_delta_z=2)

    expected = np.full((3, 1, 50, 40), np.nan)
    expected[:, 0, 10, 10] = 2.
    expected[:, 0, 20, 20] = 4.
    expected[:, 0, 30:35, 30:35] = 5
    expected[:, 0, 32, 32] = np.nan

    np.testing.assert_array_equal(reconciled, expected)

  @parameterized.named_parameters(
      dict(testcase_name='mag_and_dev', max_mag=10.0, max_dev=3.5),
      dict(testcase_name='dev_only', max_mag=0.0, max_dev=3.5),
      dict(testcase_name='mag_only', max_mag=10.0, max_dev=0.0),
  )
  def test_clean_flow_jax_matches_clean_flow_2d(self, max_mag, max_dev):
    rng = np.random.default_rng(17)
    # 2D 4-channel (with stats), NaNs, border spikes, peak_ratio==0, and ties.
    flow_2d = rng.normal(0.0, 4.0, size=(4, 3, 24, 28)).astype(np.float32)
    flow_2d[:2, 0, 8:14, 8:14] = rng.integers(
        -2, 3, size=(2, 6, 6)
    ).astype(np.float32)
    flow_2d[2:, ...] = rng.uniform(0.8, 3.0, size=(2, 3, 24, 28)).astype(
        np.float32
    )
    flow_2d[3, 0, 4:8, 4:8] = 0.0  # peak_ratio == 0.0 must stay valid
    flow_2d[2, 1, 2:6, 2:6] = -flow_2d[2, 1, 2:6, 2:6]  # negative sharpness
    flow_2d[3, 1, 6:10, 6:10] = -flow_2d[3, 1, 6:10, 6:10]  # negative ratio
    flow_2d[:, 0, 0, 0] = [14.0, -3.0, 2.5, 2.5]  # corner spike
    flow_2d[:, 1, -1, -1] = [-2.0, 13.0, 2.5, 2.5]  # opposite corner spike
    flow_2d[:2, 2, 5:8, 6:9] = np.nan

    ref_4ch = flow_utils.clean_flow(
        flow_2d,
        min_peak_ratio=1.3,
        min_peak_sharpness=1.4,
        max_magnitude=max_mag,
        max_deviation=max_dev,
        dim=2,
    )
    got_4ch = np.asarray(
        flow_utils.clean_flow_jax(
            flow_2d,
            min_peak_ratio=1.3,
            min_peak_sharpness=1.4,
            max_magnitude=max_mag,
            max_deviation=max_dev,
            dim=2,
        )
    )
    np.testing.assert_allclose(
        got_4ch, ref_4ch, rtol=1e-5, atol=1e-5, equal_nan=True
    )

    ref_3ch = flow_utils.clean_flow(
        flow_2d[:3], 1.3, 1.4, max_mag, max_dev, dim=2
    )
    got_3ch = np.asarray(
        flow_utils.clean_flow_jax(
            flow_2d[:3], 1.3, 1.4, max_mag, max_dev, dim=2
        )
    )
    np.testing.assert_allclose(
        got_3ch, ref_3ch, rtol=1e-5, atol=1e-5, equal_nan=True
    )

    ref_2ch = flow_utils.clean_flow(
        flow_2d[:2], 1.3, 1.4, max_mag, max_dev, dim=2
    )
    got_2ch = np.asarray(
        flow_utils.clean_flow_jax(
            flow_2d[:2], 1.3, 1.4, max_mag, max_dev, dim=2
        )
    )
    np.testing.assert_allclose(
        got_2ch, ref_2ch, rtol=1e-5, atol=1e-5, equal_nan=True
    )

  def test_clean_flow_jax_matches_clean_flow_3d(self):
    rng = np.random.default_rng(17)
    flow_3d = rng.normal(0.0, 3.5, size=(5, 6, 8, 9)).astype(np.float32)
    flow_3d[3:, ...] = rng.uniform(0.9, 2.8, size=(2, 6, 8, 9)).astype(
        np.float32
    )
    flow_3d[:3, 0, 0, 0] = [11.0, -1.0, 2.0]
    flow_3d[:3, 2, 3, 4] = np.nan

    ref_5ch = flow_utils.clean_flow(
        flow_3d,
        min_peak_ratio=1.2,
        min_peak_sharpness=1.3,
        max_magnitude=9.0,
        max_deviation=3.0,
        dim=3,
    )
    got_5ch = np.asarray(
        flow_utils.clean_flow_jax(
            flow_3d,
            min_peak_ratio=1.2,
            min_peak_sharpness=1.3,
            max_magnitude=9.0,
            max_deviation=3.0,
            dim=3,
        )
    )
    np.testing.assert_allclose(
        got_5ch, ref_5ch, rtol=1e-5, atol=1e-5, equal_nan=True
    )

    ref_3ch = flow_utils.clean_flow(
        flow_3d[:3], 1.2, 1.3, 9.0, 3.0, dim=3
    )
    got_3ch = np.asarray(
        flow_utils.clean_flow_jax(
            flow_3d[:3], 1.2, 1.3, 9.0, 3.0, dim=3
        )
    )
    np.testing.assert_allclose(
        got_3ch, ref_3ch, rtol=1e-5, atol=1e-5, equal_nan=True
    )

  def test_clean_flow_batch_jax(self):
    self.assertEqual(
        flow_utils.clean_flow_batch_jax({}, 1.2, 1.3, 10.0, 4.0), {}
    )

    rng = np.random.default_rng(99)
    f_a = rng.normal(0.0, 2.0, size=(4, 12, 16)).astype(np.float32)
    f_a[2:, ...] = 2.5
    f_b = rng.normal(0.0, 2.0, size=(4, 12, 16)).astype(np.float32)
    f_b[2:, ...] = 2.5
    f_c = rng.normal(0.0, 2.0, size=(4, 10, 14)).astype(np.float32)
    f_c[2:, ...] = 2.5
    f_b[0, 3, 4] = 25.0  # outlier

    batch_in = {'a': f_a, 'b': f_b, 'c': f_c}
    for inputs in (
        batch_in,
        {k: jnp.asarray(v) for k, v in batch_in.items()},
    ):
      got_batch = flow_utils.clean_flow_batch_jax(
          inputs,
          min_peak_ratio=1.2,
          min_peak_sharpness=1.3,
          max_magnitude=10.0,
          max_deviation=4.0,
      )
      for k, arr in batch_in.items():
        self.assertTrue(got_batch[k].flags.writeable)
        self.assertTrue(got_batch[k].flags.c_contiguous)
        ref = flow_utils.clean_flow(
            arr[:, np.newaxis, ...], 1.2, 1.3, 10.0, 4.0
        )[:, 0, ...]
        np.testing.assert_allclose(
            got_batch[k], ref, rtol=1e-5, atol=1e-5, equal_nan=True
        )
        # Verify returned arrays can be mutated in place (e.g., apply_mask).
        mask = np.zeros(got_batch[k].shape[1:], dtype=bool)
        mask[0, 0] = True
        flow_utils.apply_mask(got_batch[k], mask)
        self.assertTrue(np.all(np.isnan(got_batch[k][:, 0, 0])))

  @parameterized.named_parameters(
      dict(
          testcase_name='grad_only',
          max_gradient=5.0,
          max_deviation=0.0,
          min_patch_size=0,
      ),
      dict(
          testcase_name='dev_only',
          max_gradient=0.0,
          max_deviation=4.0,
          min_patch_size=0,
      ),
      dict(
          testcase_name='grad_into_median',
          max_gradient=5.0,
          max_deviation=2.0,
          min_patch_size=0,
      ),
      dict(
          testcase_name='all_filters',
          max_gradient=5.0,
          max_deviation=4.0,
          min_patch_size=6,
      ),
  )
  def test_reconcile_flows_matches_reference(
      self, max_gradient, max_deviation, min_patch_size
  ):
    rng = np.random.default_rng(123)
    # Slice 0: constant field with X/Y step jumps and high border values to
    # exercise prepend=0/append=0, X/Y neighbor masking, and gradient->median
    # interaction.
    f0 = np.full((3, 3, 16, 18), 2.0, dtype=np.float32)
    f0[2, ...] = 1.0
    f0[0, 0, :, 0] = 7.0  # left border (> max_gradient against prepend=0)
    f0[0, 0, :, -1] = -8.0  # right border (> max_gradient against append=0)
    f0[1, 0, 0, :] = 6.5  # top border (> max_gradient against prepend=0)
    f0[1, 0, -1, :] = -7.5  # bottom border (> max_gradient against append=0)
    f0[0, 0, 6:10, 8:] = 9.0  # interior X step jump (masks both sides of edge)
    f0[1, 0, 9:, 4:10] = -6.0  # interior Y step jump (masks both sides of edge)

    # Slice 1: random smooth + noisy field with NaN holes filled from f1.
    f0[:2, 1, ...] = rng.normal(0.0, 2.5, size=(2, 16, 18)).astype(np.float32)
    f0[:, 1, 3:8, 4:9] = np.nan

    # Slice 2: small island + valid patch + isolated spike.
    f0[:, 2, :, :] = np.nan
    f0[:, 2, 1:3, 1:3] = 1.0  # 4-px island (< min_patch_size=6)
    f0[:, 2, 6:12, 6:12] = 3.0
    f0[0, 2, 8, 8] = 25.0

    f1 = np.full_like(f0, 1.5)
    f1[2, ...] = 2.0
    f1[2, 1, 3:6, 4:9] = 0.5  # rejected by min_delta_z=1

    ref = _reference_reconcile_flows(
        [f0, f1],
        max_gradient=max_gradient,
        max_deviation=max_deviation,
        min_patch_size=min_patch_size,
        min_delta_z=1,
    )
    got = flow_utils.reconcile_flows(
        [f0, f1],
        max_gradient=max_gradient,
        max_deviation=max_deviation,
        min_patch_size=min_patch_size,
        min_delta_z=1,
    )
    self.assertEqual(got.dtype, np.float32)
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5, equal_nan=True)

    if max_gradient > 0:
      # Border prepend/append and both sides of X/Y steps must be masked.
      self.assertTrue(np.all(np.isnan(got[:, 0, 5, 0])))
      self.assertTrue(np.all(np.isnan(got[:, 0, 5, -1])))
      self.assertTrue(np.all(np.isnan(got[:, 0, 0, 5])))
      self.assertTrue(np.all(np.isnan(got[:, 0, -1, 5])))
      self.assertTrue(np.isnan(got[0, 0, 7, 7]))
      self.assertTrue(np.isnan(got[0, 0, 7, 8]))
      self.assertTrue(np.isnan(got[1, 0, 8, 6]))
      self.assertTrue(np.isnan(got[1, 0, 9, 6]))

  def test_reconcile_flows_gradient_masks_before_median(self):
    # Construct a 2D slice where 5 of the 9 neighbors around (5, 5) are masked
    # by max_gradient (becoming 0 after nan_to_num), pulling the 3x3 median at
    # (5, 5) from 4.0 down to 0.0 so max_deviation=2.5 masks (5, 5). Without
    # gradient-before-median masking, (5, 5) would stay valid.
    f = np.full((2, 1, 12, 12), 4.0, dtype=np.float32)
    f[0, 0, 4:7, 6:8] = 12.0  # step of 8.0 > max_gradient=5.0 at col 5->6
    # Pixels at (4..6, 5) and (4..6, 6) are masked by gradient; at (5, 4), only
    # 3 of 9 neighbors are masked (median stays 4.0), whereas adding a row jump
    # at row 3->4 masks (3..4, 4..5) too so (5, 4) has 5 masked neighbors.
    f[1, 0, 2:4, 3:7] = 12.0

    ref = _reference_reconcile_flows(
        [f], max_gradient=5.0, max_deviation=2.5, min_patch_size=0
    )
    dev_only = _reference_reconcile_flows(
        [f], max_gradient=0.0, max_deviation=2.5, min_patch_size=0
    )
    grad_only = _reference_reconcile_flows(
        [f], max_gradient=5.0, max_deviation=0.0, min_patch_size=0
    )
    # Confirm (5, 4) is masked ONLY when gradient runs before median.
    self.assertFalse(np.isnan(dev_only[0, 0, 5, 4]))
    self.assertFalse(np.isnan(grad_only[0, 0, 5, 4]))
    self.assertTrue(np.isnan(ref[0, 0, 5, 4]))

    got = flow_utils.reconcile_flows(
        [f], max_gradient=5.0, max_deviation=2.5, min_patch_size=0
    )
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5, equal_nan=True)

  def test_reconcile_flows_preserves_float64_under_x64(self):
    # At 1e8, float32 ULP is 8.0 so 1e8 + 3.0 rounds to 1e8 (zero gradient).
    # Under jax_enable_x64=True, float64 precision must be preserved.
    base = 1e8
    f = np.full((2, 1, 8, 8), base, dtype=np.float64)
    f[0, 0, 4, 4:] = base + 3.0
    with jax.enable_x64():
      got = flow_utils.reconcile_flows(
          [f], max_gradient=2.0, max_deviation=0.0, min_patch_size=0
      )
    self.assertEqual(got.dtype, np.float64)
    self.assertTrue(np.isnan(got[0, 0, 4, 3]))
    self.assertTrue(np.isnan(got[0, 0, 4, 4]))

  def test_reconcile_flows_batch(self):
    self.assertEqual(
        flow_utils.reconcile_flows_batch({}, 5.0, 4.0, 6), {}
    )

    r1 = np.full((2, 2, 20, 20), 2.0, dtype=np.float32)
    r1[:, 0, :5, :5] = np.nan
    r1[0, 0, 10, 10] = 30.0
    r1[:, 1, :, :] = np.nan
    r1[:, 1, 2:4, 2:4] = 1.0
    r1[:, 1, 8:14, 8:14] = 3.0
    r2 = r1[:, 0].copy()
    r2[0, 12, 12] = -25.0
    # Heterogeneous spatial shape and 3-channel entry.
    r_small = np.full((2, 10, 12), 2.0, dtype=np.float32)
    r_small[0, 5, 5] = 25.0
    r_3ch = np.full((3, 10, 12), 2.0, dtype=np.float32)
    r_3ch[2, ...] = 1.0
    r_3ch[1, 4, 4] = -20.0

    batch_in = {
        's0': r1[:, 0],
        's0b': r2,
        's1': r1[:, 1],
        'small': r_small,
        'three_ch': r_3ch,
    }
    rec_map = flow_utils.reconcile_flows_batch(
        batch_in,
        max_gradient=5.0,
        max_deviation=4.0,
        min_patch_size=6,
    )
    self.assertEqual(list(rec_map.keys()), list(batch_in.keys()))
    for k, arr in batch_in.items():
      self.assertTrue(rec_map[k].flags.writeable)
      self.assertTrue(rec_map[k].flags.c_contiguous)
      ref = flow_utils.reconcile_flows(
          [arr[:, np.newaxis, ...]],
          max_gradient=5.0,
          max_deviation=4.0,
          min_patch_size=6,
      )[:, 0]
      np.testing.assert_allclose(
          rec_map[k], ref, rtol=1e-5, atol=1e-5, equal_nan=True
      )

  def test_empty_spatial_axes(self):
    empty_2d = np.zeros((4, 2, 0, 5), dtype=np.float32)
    self.assertEqual(
        flow_utils.clean_flow_jax(empty_2d, 1.2, 1.3, 10.0, 3.0, dim=2).shape,
        (2, 2, 0, 5),
    )
    empty_3d = np.zeros((5, 0, 4, 4), dtype=np.float32)
    self.assertEqual(
        flow_utils.clean_flow_jax(empty_3d, 1.2, 1.3, 10.0, 3.0, dim=3).shape,
        (3, 0, 4, 4),
    )
    for min_patch_size in (0, 6):
      empty_rec = flow_utils.reconcile_flows(
          [np.zeros((2, 1, 0, 4), dtype=np.float32)],
          max_gradient=5.0,
          max_deviation=4.0,
          min_patch_size=min_patch_size,
      )
      self.assertEqual(empty_rec.shape, (2, 1, 0, 4))

  def test_invalid_arguments_raise_value_error(self):
    with self.assertRaises(ValueError):
      flow_utils.clean_flow_jax(
          np.zeros((2, 1, 4, 4), dtype=np.float32), 1.0, 1.0, 1.0, 1.0, dim=4
      )
    with self.assertRaises(ValueError):
      flow_utils.clean_flow_jax(
          np.zeros((5, 1, 4, 4), dtype=np.float32), 1.0, 1.0, 1.0, 1.0, dim=2
      )
    with self.assertRaises(ValueError):
      flow_utils.clean_flow_batch_jax(
          {'a': np.zeros((2, 4, 4), dtype=np.float32)},
          1.0,
          1.0,
          1.0,
          1.0,
          dim=3,
      )
    with self.assertRaises(ValueError):
      flow_utils.clean_flow_batch_jax(
          {'a': np.zeros((2, 1, 4, 4), dtype=np.float32)}, 1.0, 1.0, 1.0, 1.0
      )
    with self.assertRaises(ValueError):
      flow_utils.reconcile_flows_batch(
          {'a': np.zeros((4, 4, 4), dtype=np.float32)}, 1.0, 1.0, 0
      )


if __name__ == '__main__':
  absltest.main()
