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
"""Tests for flow_field."""

import os

os.environ.setdefault('XLA_FLAGS', '--xla_force_host_platform_device_count=2')

from absl.testing import absltest  # pylint: disable=g-import-not-at-top
from absl.testing import parameterized  # pylint: disable=g-import-not-at-top
import numpy as np  # pylint: disable=g-import-not-at-top
from sofima import flow_field  # pylint: disable=g-import-not-at-top


class FlowFieldTest(parameterized.TestCase):

  def test_jax_masked_xcorr_calculator(self):
    pre_image = np.zeros((120, 120), dtype=np.uint8)
    post_image = np.zeros((120, 120), dtype=np.uint8)

    pre_image[60, 60] = 255
    post_image[70, 53] = 255

    calculator = flow_field.JAXMaskedXCorrWithStatsCalculator()
    field = calculator.flow_field(
        pre_image, post_image, patch_size=80, step=40, batch_size=4
    )

    np.testing.assert_array_equal([4, 2, 2], field.shape)
    np.testing.assert_array_equal(7 * np.ones((2, 2)), field[0, ...])
    np.testing.assert_array_equal(-10 * np.ones((2, 2)), field[1, ...])
    np.testing.assert_array_equal(np.zeros((2, 2)), field[3, ...])

    post_image[54, 68] = 255
    post_image_mask = np.zeros((128, 128), dtype=bool)
    post_image_mask[:55, :70] = 1
    field = calculator.flow_field(
        pre_image,
        post_image,
        patch_size=80,
        step=40,
        post_mask=post_image_mask,
        batch_size=4,
    )

    np.testing.assert_array_equal([4, 2, 2], field.shape)
    np.testing.assert_array_equal(7 * np.ones((2, 2)), field[0, ...])
    np.testing.assert_array_equal(-10 * np.ones((2, 2)), field[1, ...])
    np.testing.assert_array_equal(np.zeros((2, 2)), field[3, ...])

  def test_jax_xcorr_3d(self):
    pre_image = np.zeros((50, 100, 100), dtype=np.uint8)
    post_image = np.zeros((50, 100, 100), dtype=np.uint8)

    pre_image[25, 50, 50] = 255
    post_image[22, 45, 54] = 255

    calculator = flow_field.JAXMaskedXCorrWithStatsCalculator()
    flow = calculator.flow_field(
        pre_image, post_image, patch_size=(40, 80, 80), step=10, batch_size=1
    )

    np.testing.assert_array_equal([5, 2, 3, 3], flow.shape)
    np.testing.assert_array_equal(np.full([2, 3, 3], -4), flow[0, ...])
    np.testing.assert_array_equal(np.full([2, 3, 3], 5), flow[1, ...])
    np.testing.assert_array_equal(np.full([2, 3, 3], 3), flow[2, ...])

  def test_jax_peak(self):
    hy, hx = np.mgrid[:50, :50]
    cy, cx = 20, 28
    hy = cy - hy
    hx = cx - hx
    r = np.sqrt(2 * hx**2 + hy**2)
    peak_max = 10
    xcorr = peak_max * np.exp(-r / 4)

    peaks = flow_field._batched_peaks(
        xcorr[np.newaxis, ...],
        (25, 25),
        min_distance=2,
        threshold_rel=0.5,
        peak_radius=(2, 3),
    )
    np.testing.assert_array_equal([1, 4], peaks.shape)

    peak_support = np.min(xcorr[cy - 2 : cy + 3, cx - 3 : cx + 4])
    self.assertEqual(peaks[0, 0], 3)  # x
    self.assertEqual(peaks[0, 1], -5)  # y
    self.assertEqual(peaks[0, 2], peak_max / peak_support)  # sharpness
    self.assertEqual(peaks[0, 3], 0)  # peak ratio

  def test_post_targeting(self):
    pre_image = np.zeros((120, 120), dtype=np.uint8)
    post_image = np.zeros((120, 120), dtype=np.uint8)

    pre_image[50, 55] = 255
    post_image[100, 100] = 255

    calculator = flow_field.JAXMaskedXCorrWithStatsCalculator()
    field = calculator.flow_field(
        pre_image, post_image, patch_size=80, step=40, batch_size=4
    )
    np.testing.assert_array_equal(np.isnan(field[:, 0, 0]), True)

    post_targeting_field = np.full((2, 2, 2), 40.0, dtype=np.float32)
    field = calculator.flow_field(
        pre_image,
        post_image,
        patch_size=80,
        step=40,
        batch_size=4,
        post_targeting_field=post_targeting_field,
        post_targeting_step=40,
    )
    np.testing.assert_array_equal([4, 2, 2], field.shape)
    np.testing.assert_array_equal(-45 * np.ones((2, 2)), field[0, ...])
    np.testing.assert_array_equal(-50 * np.ones((2, 2)), field[1, ...])

    field_os = calculator.flow_field(
        pre_image,
        post_image,
        patch_size=80,
        step=40,
        batch_size=4,
        post_targeting_field=post_targeting_field,
        post_targeting_step=40,
        max_shift=15,
    )
    np.testing.assert_array_equal([4, 2, 2], field_os.shape)
    np.testing.assert_array_equal(-45 * np.ones((2, 2)), field_os[0, ...])
    np.testing.assert_array_equal(-50 * np.ones((2, 2)), field_os[1, ...])

  @parameterized.named_parameters(
      dict(testcase_name='auto_mean_unmasked', mean_val=None, use_masks=False),
      dict(testcase_name='auto_mean_masked', mean_val=None, use_masks=True),
      dict(
          testcase_name='fixed_mean_unmasked', mean_val=128.0, use_masks=False
      ),
      dict(testcase_name='fixed_mean_masked', mean_val=128.0, use_masks=True),
  )
  def test_overlap_save_2d_dense_and_sparse_match(self, mean_val, use_masks):
    rng = np.random.default_rng(42)
    base = rng.integers(35, 220, size=(280, 320), dtype=np.uint8)
    dx, dy = -5, 6
    pre_img = base[20:220, 20:260]  # (200, 240) -> 17x21 grid at p=40, s=10
    post_img = base[20 + dy : 220 + dy, 20 + dx : 260 + dx]
    pm = cm = None
    if use_masks:
      pm = np.zeros_like(pre_img, dtype=bool)
      cm = np.zeros_like(post_img, dtype=bool)
      pm[:35, :45] = True
      cm[-35:, -45:] = True

    sparse_sel = np.zeros((17, 21), dtype=bool)
    check_pts = [(0, 1), (8, 10), (16, 20)]
    for py, px in check_pts:
      sparse_sel[py, px] = True

    calc = flow_field.JAXMaskedXCorrWithStatsCalculator(
        mean=mean_val, max_shift=8, tile_size=6, use_multi_device=True
    )
    dense = np.asarray(
        calc.flow_field(
            flow_field.jnp.asarray(pre_img),
            flow_field.jnp.asarray(post_img),
            patch_size=40,
            step=10,
            pre_mask=None if pm is None else flow_field.jnp.asarray(pm),
            post_mask=None if cm is None else flow_field.jnp.asarray(cm),
            batch_size=32,
            return_jax_array=True,
        )
    )
    sparse = calc.flow_field(
        pre_img,
        post_img,
        patch_size=40,
        step=10,
        pre_mask=pm,
        post_mask=cm,
        selection_mask=sparse_sel,
        batch_size=4,
    )

    valid = ~np.isnan(dense[0])
    self.assertTrue(np.any(valid))
    self.assertTrue(np.all(np.isfinite(dense[:, 8, 10])))
    if not use_masks:
      self.assertTrue(np.all(valid))
    np.testing.assert_array_equal(dense[0, valid], dx)
    np.testing.assert_array_equal(dense[1, valid], dy)
    for py, px in check_pts:
      np.testing.assert_allclose(
          dense[:, py, px],
          sparse[:, py, px],
          rtol=1e-4,
          atol=1e-4,
          equal_nan=True,
      )

  def test_overlap_save_uint8_selection_mask_matches_bool(self):
    rng = np.random.default_rng(42)
    base = rng.integers(35, 220, size=(280, 320), dtype=np.uint8)
    dx, dy = -5, 6
    pre_img = base[20:220, 20:260]
    post_img = base[20 + dy : 220 + dy, 20 + dx : 260 + dx]
    sel_bool = np.zeros((9, 11), dtype=bool)
    sel_bool[4, 5] = True
    sel_uint8 = sel_bool.astype(np.uint8) * 255

    calc = flow_field.JAXMaskedXCorrWithStatsCalculator(max_shift=8)
    got_bool = calc.flow_field(
        pre_img, post_img, patch_size=40, step=20, selection_mask=sel_bool
    )
    got_uint8 = calc.flow_field(
        pre_img, post_img, patch_size=40, step=20, selection_mask=sel_uint8
    )

    np.testing.assert_allclose(got_uint8, got_bool, atol=1e-5, equal_nan=True)
    np.testing.assert_allclose(got_uint8[:2, 4, 5], [dx, dy], atol=0.0)

  def test_overlap_save_progress_fn_invoked(self):
    rng = np.random.default_rng(42)
    base = rng.integers(35, 220, size=(280, 320), dtype=np.uint8)
    dx, dy = -5, 6
    pre_img = base[20:220, 20:260]
    post_img = base[20 + dy : 220 + dy, 20 + dx : 260 + dx]
    batch_counts = []

    def _track_progress(items):
      batch_counts.append(len(items))
      return iter(items)

    out_prog = flow_field.JAXMaskedXCorrWithStatsCalculator(
        max_shift=8, tile_size=6
    ).flow_field(
        pre_img,
        post_img,
        patch_size=40,
        step=10,
        batch_size=32,
        progress_fn=_track_progress,
    )
    self.assertNotEmpty(batch_counts)
    np.testing.assert_array_equal(out_prog[0], dx)
    np.testing.assert_array_equal(out_prog[1], dy)

  def test_overlap_save_non_divisible_patch_step_svt_fallback(self):
    rng = np.random.default_rng(42)
    base = rng.integers(35, 220, size=(200, 200), dtype=np.uint8)
    dx, dy = -5, 6
    pre_img = base[20:160, 20:160]
    post_img = base[20 + dy : 160 + dy, 20 + dx : 160 + dx]
    pre_mask = np.zeros_like(pre_img, dtype=bool)
    pre_mask[:35, :45] = True

    nd_fast = flow_field.JAXMaskedXCorrWithStatsCalculator(
        max_shift=8
    ).flow_field(pre_img, post_img, patch_size=50, step=20, pre_mask=pre_mask)
    np.testing.assert_array_equal(nd_fast[0], dx)
    np.testing.assert_array_equal(nd_fast[1], dy)

  def test_overlap_save_oversized_mask_coverage_clamping(self):
    rng = np.random.default_rng(42)
    small_pre = rng.integers(35, 220, size=(100, 100), dtype=np.uint8)
    big_post = np.zeros((140, 140), dtype=np.uint8)
    big_post[:100, :100] = small_pre
    oversized_mask = np.zeros((200, 200), dtype=bool)

    got_cov = flow_field.JAXMaskedXCorrWithStatsCalculator(
        max_shift=8, tile_size=4
    ).flow_field(
        small_pre,
        big_post,
        patch_size=40,
        step=10,
        pre_mask=oversized_mask,
        post_mask=oversized_mask,
    )
    ref_cov = flow_field.JAXMaskedXCorrWithStatsCalculator(
        max_shift=8, tile_size=1
    ).flow_field(
        small_pre,
        big_post,
        patch_size=40,
        step=10,
        pre_mask=oversized_mask,
        post_mask=oversized_mask,
    )
    np.testing.assert_allclose(
        got_cov[:2], ref_cov[:2], atol=0.0, equal_nan=True
    )
    # Patches strictly inside the valid [:100, :100] region (indices 0..6).
    np.testing.assert_allclose(got_cov[:2, :7, :7], 0.0, atol=0.0)

  def test_overlap_save_pre_targeting_two_regions(self):
    rng = np.random.default_rng(7)
    base = rng.integers(30, 230, size=(500, 560), dtype=np.uint8)
    pre_two = base[80:440, 80:520].copy()
    post_two = np.zeros_like(pre_two)
    post_two[:200, :] = base[80 - 28 : 80 + 200 - 28, 80 + 34 : 520 + 34]
    post_two[200:, :] = base[80 + 200 - 28 : 440 - 28, 80 - 22 : 520 - 22]

    pre_tg_two = np.zeros((2, 18, 22), dtype=np.float32)
    pre_tg_two[0, :4, :] = 28.0
    pre_tg_two[0, 4:9, :] = 34.0
    pre_tg_two[0, 9:13, :] = -24.0
    pre_tg_two[0, 13:, :] = -18.0
    pre_tg_two[1, :, :] = -25.0

    calc_os = flow_field.JAXMaskedXCorrWithStatsCalculator(
        max_shift=10, tile_size=4
    )
    calc_ref = flow_field.JAXMaskedXCorrWithStatsCalculator()
    got_flow = calc_os.flow_field(
        pre_two,
        post_two,
        patch_size=80,
        step=20,
        pre_targeting_field=flow_field.jnp.asarray(pre_tg_two),
        pre_targeting_step=20,
    )
    ref_flow = calc_ref.flow_field(
        pre_two,
        post_two,
        patch_size=80,
        step=20,
        pre_targeting_field=pre_tg_two,
        pre_targeting_step=20,
    )
    # Rows [:6] and [10:] lie strictly within a single shift region (rows 6..9
    # straddle the y=200 seam, where max_shift=10 locks onto the targeted half).
    np.testing.assert_allclose(
        got_flow[:2, :6, :], ref_flow[:2, :6, :], atol=0.0
    )
    np.testing.assert_allclose(
        got_flow[:2, 10:, :], ref_flow[:2, 10:, :], atol=0.0
    )
    np.testing.assert_array_equal(got_flow[0, :6, :], 34.0)
    np.testing.assert_array_equal(got_flow[0, 10:, :], -22.0)
    np.testing.assert_array_equal(got_flow[1, :6, :], -28.0)

  @parameterized.named_parameters(
      dict(
          testcase_name='negative_shift',
          sign=-60.0,
          pre_slc=(slice(138, 298), slice(136, 296)),
          expected_dx=-56.0,
          expected_dy=-58.0,
      ),
      dict(
          testcase_name='positive_shift',
          sign=60.0,
          pre_slc=(slice(22, 182), slice(24, 184)),
          expected_dx=56.0,
          expected_dy=58.0,
      ),
  )
  def test_overlap_save_border_large_pre_targeting(
      self, sign, pre_slc, expected_dx, expected_dy
  ):
    rng = np.random.default_rng(7)
    base = rng.integers(30, 230, size=(500, 560), dtype=np.uint8)
    post_img = base[80:240, 80:240]
    pre_img = base[pre_slc]
    pre_tg = np.full((2, 5, 5), sign, dtype=np.float32)

    calc_os = flow_field.JAXMaskedXCorrWithStatsCalculator(
        max_shift=10, tile_size=4
    )
    calc_ref = flow_field.JAXMaskedXCorrWithStatsCalculator()
    ref = calc_ref.flow_field(
        pre_img,
        post_img,
        patch_size=80,
        step=20,
        pre_targeting_field=pre_tg,
        pre_targeting_step=20,
    )
    got = calc_os.flow_field(
        pre_img,
        post_img,
        patch_size=80,
        step=20,
        pre_targeting_field=pre_tg,
        pre_targeting_step=20,
    )
    np.testing.assert_allclose(got[:2, 2, 2], ref[:2, 2, 2], atol=0.0)
    np.testing.assert_allclose(
        got[:2, 2, 2], [expected_dx, expected_dy], atol=0.0
    )

  def test_overlap_save_sparse_post_targeting_with_nan_entry(self):
    rng = np.random.default_rng(7)
    base = rng.integers(30, 230, size=(500, 560), dtype=np.uint8)
    post_img = base[80:240, 80:240]
    sel = np.zeros((5, 5), dtype=bool)
    sel[3, 3] = True
    post_tg = np.full((2, 5, 5), -60.0, dtype=np.float32)
    post_tg[:, 0, 0] = np.nan

    got_sp = flow_field.JAXMaskedXCorrWithStatsCalculator(
        max_shift=10, tile_size=4
    ).flow_field(
        base[22:182, 24:184],
        post_img,
        patch_size=80,
        step=20,
        selection_mask=sel,
        post_targeting_field=flow_field.jnp.asarray(post_tg),
        post_targeting_step=20,
    )
    np.testing.assert_allclose(got_sp[:2, 3, 3], [56.0, 58.0], atol=0.0)

  @parameterized.named_parameters(
      dict(testcase_name='pre_larger', p_pre=48, p_post=16),
      dict(testcase_name='post_larger', p_pre=16, p_post=48),
  )
  def test_overlap_save_asymmetric_patch_sizes_fall_back(self, p_pre, p_post):
    rng = np.random.default_rng(7)
    base = rng.integers(30, 230, size=(200, 200), dtype=np.uint8)
    pre_asym = base[20:164, 20:164]
    post_asym = base[23:167, 16:160]

    ref_asym = flow_field.JAXMaskedXCorrWithStatsCalculator().flow_field(
        pre_asym, post_asym, patch_size=p_pre, step=16, post_patch_size=p_post
    )
    got_asym = flow_field.JAXMaskedXCorrWithStatsCalculator(
        max_shift=10, tile_size=4
    ).flow_field(
        pre_asym, post_asym, patch_size=p_pre, step=16, post_patch_size=p_post
    )
    np.testing.assert_allclose(got_asym, ref_asym, rtol=1e-4, atol=1e-4)

  def test_overlap_save_3d_dense_and_sparse(self):
    rng = np.random.default_rng(123)
    base = rng.integers(20, 235, size=(48, 64, 64), dtype=np.uint8)
    dz, dy, dx = 1, -2, 2
    v_pre = base[4:40, 8:56, 8:56]  # (36, 48, 48) -> (3, 5, 5) grid
    v_post = base[4 + dz : 40 + dz, 8 + dy : 56 + dy, 8 + dx : 56 + dx]
    v_mask = np.zeros_like(v_post, dtype=bool)
    v_mask[:8, :12, :12] = True

    calc = flow_field.JAXMaskedXCorrWithStatsCalculator(max_shift=4)
    flow_masked = calc.flow_field(
        v_pre, v_post, patch_size=(16, 16, 16), step=(8, 8, 8), post_mask=v_mask
    )
    np.testing.assert_array_equal(flow_masked[0], dx)
    np.testing.assert_array_equal(flow_masked[1], dy)
    np.testing.assert_array_equal(flow_masked[2], dz)

    sel_3d = np.zeros((3, 5, 5), dtype=bool)
    sel_3d[0, 0, 0] = True
    sel_3d[2, 3, 3] = True
    flow_sparse = calc.flow_field(
        v_pre,
        v_post,
        patch_size=(16, 16, 16),
        step=(8, 8, 8),
        post_mask=v_mask,
        selection_mask=sel_3d,
    )
    np.testing.assert_allclose(
        flow_sparse[:, sel_3d], flow_masked[:, sel_3d], rtol=1e-4, atol=1e-4
    )

    # Exercise 3D macro-tiled interior_zncc (g0=(4, 4, 4) fits strictly inside
    # the 48^3 volume with r_ext=4 and tile_fft_elems < patch_fft_elems).
    base_int = rng.integers(20, 235, size=(56, 56, 56), dtype=np.uint8)
    v_pre_int = base_int[4:52, 4:52, 4:52]
    v_post_int = base_int[4 + dz : 52 + dz, 4 + dy : 52 + dy, 4 + dx : 52 + dx]
    sel_int_3d = np.zeros((9, 9, 9), dtype=bool)
    sel_int_3d[4:8, 4:8, 4:8] = True
    flow_int_3d = flow_field.JAXMaskedXCorrWithStatsCalculator(
        max_shift=2, peak_radius=2, tile_size=4
    ).flow_field(
        v_pre_int,
        v_post_int,
        patch_size=(16, 16, 16),
        step=(4, 4, 4),
        selection_mask=sel_int_3d,
    )
    np.testing.assert_array_equal(flow_int_3d[0, sel_int_3d], dx)
    np.testing.assert_array_equal(flow_int_3d[1, sel_int_3d], dy)
    np.testing.assert_array_equal(flow_int_3d[2, sel_int_3d], dz)

  def test_overlap_save_3d_flow_field_batch(self):
    rng = np.random.default_rng(123)
    base = rng.integers(20, 235, size=(48, 64, 64), dtype=np.uint8)
    dz, dy, dx = 1, -2, 2
    v_pre = base[4:40, 8:56, 8:56]
    v_post = base[4 + dz : 40 + dz, 8 + dy : 56 + dy, 8 + dx : 56 + dx]

    calc = flow_field.JAXMaskedXCorrWithStatsCalculator(max_shift=4)
    got_batch_3d = calc.flow_field_batch(
        [v_pre], [v_post], patch_size=(16, 16, 16), step=(8, 8, 8)
    )[0]
    np.testing.assert_array_equal(got_batch_3d[0], dx)
    np.testing.assert_array_equal(got_batch_3d[1], dy)
    np.testing.assert_array_equal(got_batch_3d[2], dz)

  def test_batched_xcorr_peaks_batch_isolation(self):
    # Patch 0 has a primary peak at (0, 0) and a secondary peak at (+6, 0).
    # Patch 1's primary peak sits at (+6, 0); batching must not suppress patch
    # 0's secondary peak.
    rng = np.random.default_rng(51)
    tex = rng.normal(0.0, 1.0, size=(64, 80)).astype(np.float32)
    pre_img = np.zeros((64, 160), dtype=np.float32)
    post_img = np.zeros((64, 160), dtype=np.float32)
    pre_img[:, :64] = tex[:, 8:72]
    post_img[:, :64] = tex[:, 8:72] + 0.8 * tex[:, 14:78]
    pre_img[:, 80:144] = tex[:, 8:72]
    post_img[:, 80:144] = tex[:, 14:78]

    starts_both = flow_field.jnp.asarray([[12, 12], [12, 92]], dtype=np.int32)
    starts_one = flow_field.jnp.asarray([[12, 12]], dtype=np.int32)
    peaks_both = np.asarray(
        flow_field.batched_xcorr_peaks(
            flow_field.jnp.asarray(pre_img),
            flow_field.jnp.asarray(post_img),
            None,
            None,
            (40, 40),
            starts_both,
            mean=None,
            min_distance=(2, 3),
            peak_radius=2,
        )
    )
    peaks_one = np.asarray(
        flow_field.batched_xcorr_peaks(
            flow_field.jnp.asarray(pre_img),
            flow_field.jnp.asarray(post_img),
            None,
            None,
            (40, 40),
            starts_one,
            mean=None,
            min_distance=(2, 3),
            peak_radius=2,
        )
    )
    np.testing.assert_allclose(peaks_both[0], peaks_one[0], atol=1e-5)
    self.assertGreater(float(peaks_both[0, 3]), 1.0)

  def test_max_shift_clamps_stronger_outer_peak(self):
    rng = np.random.default_rng(52)
    tex = rng.normal(0.0, 1.0, size=(120, 120)).astype(np.float32)
    pre_img = tex[20:100, 20:100]
    # Stronger copy at dx=+8 (outside max_shift=5), weaker copy at dx=+3.
    post_img = 1.0 * tex[20:100, 28:108] + 0.75 * tex[20:100, 23:103]

    got_clamped = flow_field.JAXMaskedXCorrWithStatsCalculator(
        max_shift=5, peak_min_distance=1, peak_radius=2
    ).flow_field(pre_img, post_img, patch_size=40, step=40)
    got_wide = flow_field.JAXMaskedXCorrWithStatsCalculator(
        max_shift=10, peak_min_distance=1, peak_radius=2
    ).flow_field(pre_img, post_img, patch_size=40, step=40)

    np.testing.assert_allclose(got_clamped[0], 3.0, atol=0.0)
    np.testing.assert_allclose(got_clamped[1], 0.0, atol=0.0)
    np.testing.assert_allclose(got_wide[0], 8.0, atol=0.0)
    np.testing.assert_allclose(got_wide[1], 0.0, atol=0.0)

  @parameterized.named_parameters(
      dict(testcase_name='float_params', min_d=2.0, p_rad=3.0),
      dict(testcase_name='list_params', min_d=[2, 2], p_rad=[3, 3]),
  )
  def test_peak_param_coercion_on_unbounded_path(self, min_d, p_rad):
    rng = np.random.default_rng(99)
    base = rng.integers(30, 225, size=(120, 120), dtype=np.uint8)
    pre_s, post_s = base[10:90, 10:90], base[14:94, 7:87]

    got = flow_field.JAXMaskedXCorrWithStatsCalculator(
        peak_min_distance=min_d, peak_radius=p_rad
    ).flow_field(pre_s, post_s, patch_size=40, step=20)
    np.testing.assert_array_equal(got[0], -3.0)
    np.testing.assert_array_equal(got[1], 4.0)

  def test_unmasked_zncc_2d_matches_padfield_with_unequal_patches(self):
    rng = np.random.default_rng(123)
    pre_img = rng.uniform(0, 255, size=(96, 104)).astype(np.float32)
    post_img = rng.uniform(0, 255, size=(96, 104)).astype(np.float32)
    starts = flow_field.jnp.asarray(
        [[4, 4], [12, 20], [32, 16], [40, 40]], dtype=np.int32
    )
    zero_mask = flow_field.jnp.zeros_like(pre_img, dtype=bool)

    ref = np.asarray(
        flow_field.batched_xcorr_peaks(
            flow_field.jnp.asarray(pre_img),
            flow_field.jnp.asarray(post_img),
            zero_mask,
            zero_mask,
            (48, 56),
            starts,
            mean=None,
            post_patch_size=(40, 44),
        )
    )
    got = np.asarray(
        flow_field.batched_xcorr_peaks_unmasked_zncc(
            flow_field.jnp.asarray(pre_img),
            flow_field.jnp.asarray(post_img),
            (48, 56),
            starts,
            mean=None,
            post_patch_size=(40, 44),
        )
    )
    np.testing.assert_allclose(got, ref, atol=1e-4, rtol=1e-4, equal_nan=True)

  def test_unmasked_zncc_3d_matches_padfield(self):
    rng = np.random.default_rng(123)
    base = rng.uniform(0, 255, size=(36, 48, 48)).astype(np.float32)
    pre_3d = base[2:30, 4:40, 4:40]
    post_3d = base[3:31, 2:38, 6:42]
    starts = flow_field.jnp.asarray([[0, 0, 0], [8, 8, 8]], dtype=np.int32)
    zero_mask = flow_field.jnp.zeros_like(pre_3d, dtype=bool)

    ref = np.asarray(
        flow_field.batched_xcorr_peaks(
            flow_field.jnp.asarray(pre_3d),
            flow_field.jnp.asarray(post_3d),
            zero_mask,
            zero_mask,
            (16, 24, 24),
            starts,
            mean=None,
        )
    )
    got = np.asarray(
        flow_field.batched_xcorr_peaks_unmasked_zncc(
            flow_field.jnp.asarray(pre_3d),
            flow_field.jnp.asarray(post_3d),
            (16, 24, 24),
            starts,
            mean=None,
        )
    )
    np.testing.assert_allclose(got, ref, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(got[:, :3], [[2.0, -2.0, 1.0]] * 2, atol=0.0)

  def test_mixed_mask_unbounded_flow_field_matches_padfield(self):
    rng = np.random.default_rng(123)
    base = rng.integers(20, 230, size=(260, 260), dtype=np.uint8)
    pre_image = base[10:250, 14:254].copy()
    post_image = base[6:246, 19:259].copy()
    pre_mask = np.zeros_like(pre_image, dtype=bool)
    post_mask = np.zeros_like(post_image, dtype=bool)
    post_mask[:30, :30] = True

    got = flow_field.JAXMaskedXCorrWithStatsCalculator().flow_field(
        pre_image,
        post_image,
        patch_size=80,
        step=40,
        pre_mask=pre_mask,
        post_mask=post_mask,
        batch_size=4,
    )
    gy, gx = np.meshgrid(
        np.arange(0, 161, 40), np.arange(0, 161, 40), indexing='ij'
    )
    grid_starts = np.stack([gy.ravel(), gx.ravel()], axis=-1)
    ref = np.asarray(
        flow_field.batched_xcorr_peaks(
            pre_image,
            post_image,
            pre_mask,
            post_mask,
            (80, 80),
            grid_starts,
            None,
        )
    ).T.reshape(got.shape)
    np.testing.assert_allclose(got[:2], ref[:2], atol=0.0)
    np.testing.assert_allclose(got[2:], ref[2:], atol=1e-4, rtol=1e-4)

  def test_unmasked_zncc_per_patch_tolerance_isolation(self):
    rng = np.random.default_rng(123)
    base_f = rng.normal(0.0, 1.0, size=(80, 80)).astype(np.float32)
    pre_iso = np.zeros((80, 160), dtype=np.float32)
    post_iso = np.zeros((80, 160), dtype=np.float32)
    pre_iso[:, :80] = base_f * 1e4
    post_iso[:76, :76] = base_f[4:, 4:] * 1e4
    pre_iso[:, 80:] = base_f * 1e-2
    post_iso[:76, 80:156] = base_f[4:, 4:] * 1e-2

    peaks_both = np.asarray(
        flow_field.batched_xcorr_peaks_unmasked_zncc(
            flow_field.jnp.asarray(pre_iso),
            flow_field.jnp.asarray(post_iso),
            (40, 40),
            flow_field.jnp.asarray([[10, 10], [10, 90]], dtype=np.int32),
            mean=None,
        )
    )
    peaks_low = np.asarray(
        flow_field.batched_xcorr_peaks_unmasked_zncc(
            flow_field.jnp.asarray(pre_iso),
            flow_field.jnp.asarray(post_iso),
            (40, 40),
            flow_field.jnp.asarray([[10, 90]], dtype=np.int32),
            mean=None,
        )
    )
    np.testing.assert_allclose(
        peaks_both[1], peaks_low[0], rtol=1e-4, atol=1e-4
    )
    np.testing.assert_allclose(peaks_both[1, :2], [4.0, 4.0], atol=0.0)

  @parameterized.named_parameters(
      dict(testcase_name='uint16_unmasked', mode='uint16', use_mask=False),
      dict(testcase_name='uint16_masked', mode='uint16', use_mask=True),
      dict(testcase_name='small_f32_unmasked', mode='small', use_mask=False),
      dict(testcase_name='small_f32_masked', mode='small', use_mask=True),
  )
  def test_overlap_save_scale_invariance(self, mode, use_mask):
    rng = np.random.default_rng(2028)
    raw = rng.uniform(0.0, 1.0, size=(150, 170)).astype(np.float32)
    pre_base = raw[10:130, 12:152]
    post_base = raw[6:126, 17:157]  # dx=+5, dy=-4
    if mode == 'uint16':
      pre_img = (5000.0 + 40000.0 * pre_base).astype(np.uint16)
      post_img = (5000.0 + 40000.0 * post_base).astype(np.uint16)
    else:
      pre_img = 1e-2 * pre_base
      post_img = 1e-2 * post_base
    mask = None
    if use_mask:
      mask = np.zeros_like(pre_base, dtype=bool)
      mask[:10, :10] = True

    got = flow_field.JAXMaskedXCorrWithStatsCalculator(
        max_shift=8, tile_size=6
    ).flow_field(
        pre_img, post_img, patch_size=40, step=10, pre_mask=mask, post_mask=mask
    )
    np.testing.assert_allclose(got[0], 5.0, atol=0.0)
    np.testing.assert_allclose(got[1], -4.0, atol=0.0)

  def test_overlap_save_constant_image_returns_nan(self):
    const_f32 = np.full((80, 80), 0.3, dtype=np.float32)
    const_mask = np.zeros((80, 80), dtype=bool)
    const_mask[:10, :10] = True
    got = flow_field.JAXMaskedXCorrWithStatsCalculator(
        max_shift=8, tile_size=2
    ).flow_field(
        const_f32,
        const_f32,
        patch_size=40,
        step=20,
        pre_mask=const_mask,
        post_mask=const_mask,
    )
    self.assertTrue(np.all(np.isnan(got)))

  def test_overlap_save_low_contrast_patch_and_step_edge_stability(self):
    rng = np.random.default_rng(2028)
    tex = rng.normal(0.0, 1.2, size=(200, 200)).astype(np.float32)
    pre_lc = np.full((180, 180), 40.0, dtype=np.float32)
    post_lc = np.full((180, 180), 40.0, dtype=np.float32)
    pre_lc[:40, :40] = post_lc[:40, :40] = 255.0
    pre_lc[60:160, 60:160] = 210.0 + tex[20:120, 20:120]
    post_lc[60:160, 60:160] = 210.0 + tex[17:117, 24:124]

    got_lc = flow_field.JAXMaskedXCorrWithStatsCalculator(
        max_shift=8, tile_size=8
    ).flow_field(pre_lc, post_lc, patch_size=40, step=20)
    np.testing.assert_allclose(got_lc[:2, 4, 4], [4.0, -3.0], atol=0.0)

    ident = 120.0 + rng.normal(0.0, 1.5, size=(160, 160)).astype(np.float32)
    ident[:, 76:84] = 255.0 + rng.normal(0.0, 20.0, size=(160, 8)).astype(
        np.float32
    )
    got_ident = flow_field.JAXMaskedXCorrWithStatsCalculator(
        max_shift=8, tile_size=7
    ).flow_field(ident, ident, patch_size=40, step=10)
    np.testing.assert_allclose(got_ident[:2], 0.0, atol=0.0)

  def test_overlap_save_large_patch_to_step_ratio(self):
    # Exercises separable_grid_box_sum reduce_window path (patch // step > 8).
    rng = np.random.default_rng(2028)
    base_k = rng.integers(20, 235, size=(140, 140), dtype=np.uint8)
    pre_k, post_k = base_k[10:122, 10:122], base_k[12:124, 7:119]
    mask_k = np.zeros_like(pre_k, dtype=bool)
    mask_k[:8, :8] = True

    got_k = flow_field.JAXMaskedXCorrWithStatsCalculator(
        max_shift=6
    ).flow_field(pre_k, post_k, patch_size=80, step=8, pre_mask=mask_k)
    np.testing.assert_allclose(got_k[0], -3.0, atol=0.0)
    np.testing.assert_allclose(got_k[1], 2.0, atol=0.0)

  def test_overlap_save_multi_device_matches_single_device(self):
    self.assertGreaterEqual(flow_field.jax.local_device_count('cpu'), 2)
    rng = np.random.default_rng(2028)
    big_base = rng.integers(20, 235, size=(540, 540), dtype=np.uint8)
    pre_big, post_big = big_base[10:520, 10:520], big_base[12:522, 7:517]
    tiny_mask = np.zeros_like(pre_big, dtype=bool)
    tiny_mask[210:215, 210:215] = True
    inner_sel = np.zeros((48, 48), dtype=bool)
    inner_sel[6:42, 6:42] = True

    got_md = np.asarray(
        flow_field.JAXMaskedXCorrWithStatsCalculator(
            max_shift=6, tile_size=6, use_multi_device=True
        ).flow_field(
            pre_big,
            post_big,
            patch_size=40,
            step=10,
            pre_mask=tiny_mask,
            selection_mask=inner_sel,
            return_jax_array=True,
        )
    )
    got_sd = flow_field.JAXMaskedXCorrWithStatsCalculator(
        max_shift=6, tile_size=6, use_multi_device=False
    ).flow_field(
        pre_big,
        post_big,
        patch_size=40,
        step=10,
        pre_mask=tiny_mask,
        selection_mask=inner_sel,
    )
    np.testing.assert_allclose(
        got_md, got_sd, rtol=1e-5, atol=1e-5, equal_nan=True
    )
    np.testing.assert_allclose(got_md[0, inner_sel], -3.0, atol=0.0)
    np.testing.assert_allclose(got_md[1, inner_sel], 2.0, atol=0.0)

  @parameterized.named_parameters(
      dict(testcase_name='unmasked', use_masks=False),
      dict(testcase_name='masked', use_masks=True),
  )
  def test_flow_field_z_stack_matches_reference_and_planted_shifts(
      self, use_masks
  ):
    rng = np.random.default_rng(2030)
    base = rng.integers(30, 225, size=(240, 260), dtype=np.uint8)
    shifts = [(0, 0), (-3, 4), (-5, 2), (-1, -3), (2, -4)]
    img_stack = np.stack(
        [base[15 + dy : 195 + dy, 15 + dx : 215 + dx] for dx, dy in shifts],
        axis=0,
    )  # (5, 180, 200) -> out_shape = (8, 9) at p=40, s=20
    mask_stack = None
    if use_masks:
      mask_stack = np.zeros_like(img_stack, dtype=bool)
      mask_stack[1, :30, :30] = True
      mask_stack[3, -30:, -30:] = True

    sel_sparse = np.zeros((8, 9), dtype=bool)
    sel_sparse[0, 1] = sel_sparse[4, 5] = sel_sparse[7, 8] = True
    sel_list = [
        sel_sparse,
        np.ones((8, 9), dtype=bool),
        np.zeros((8, 9), dtype=bool),
        None,
    ]
    z_pairs = [(0, 1), (1, 2), (2, 3), (0, 4)]

    calc_ref = flow_field.JAXMaskedXCorrWithStatsCalculator()
    calc_os = flow_field.JAXMaskedXCorrWithStatsCalculator(
        max_shift=8, use_multi_device=True
    )
    zs_ref = calc_ref.flow_field_z_stack(
        img_stack,
        z_pairs,
        patch_size=40,
        step=20,
        mask_stack=mask_stack,
        selection_masks=sel_list,
        batch_size=32,
    )
    zs_os = calc_os.flow_field_z_stack(
        img_stack,
        z_pairs,
        patch_size=40,
        step=20,
        mask_stack=mask_stack,
        selection_masks=sel_list,
        batch_size=32,
        z_chunk_size=3,
        return_jax_array=True,
    )

    self.assertIsInstance(zs_os, flow_field.jax.Array)
    zs_os_np = np.asarray(zs_os)
    np.testing.assert_allclose(
        zs_os_np[:2], zs_ref[:2], rtol=1e-3, atol=1e-3, equal_nan=True
    )
    # Pair 2 has an all-False selection mask and must be all-NaN.
    self.assertTrue(np.all(np.isnan(zs_os_np[:, 2, :, :])))
    # Unmasked interior patch (4, 5) on active pairs must match planted shifts.
    for pair_i in (0, 1, 3):
      zp, zc = z_pairs[pair_i]
      exp_dx = shifts[zc][0] - shifts[zp][0]
      exp_dy = shifts[zc][1] - shifts[zp][1]
      np.testing.assert_allclose(
          zs_os_np[:2, pair_i, 4, 5], [exp_dx, exp_dy], atol=0.0
      )
      self.assertTrue(np.all(np.isfinite(zs_os_np[2:, pair_i, 4, 5])))

  def test_flow_field_z_stack_negative_indices_and_empty_output(self):
    rng = np.random.default_rng(2030)
    base = rng.integers(30, 225, size=(240, 260), dtype=np.uint8)
    shifts = [(0, 0), (-3, 4), (-5, 2)]
    img_stack = np.stack(
        [base[15 + dy : 195 + dy, 15 + dx : 215 + dx] for dx, dy in shifts],
        axis=0,
    )
    calc_os = flow_field.JAXMaskedXCorrWithStatsCalculator(max_shift=8)

    got_neg = calc_os.flow_field_z_stack(
        img_stack, [(-2, -1)], patch_size=40, step=20
    )
    got_pos = calc_os.flow_field_z_stack(
        img_stack, [(1, 2)], patch_size=40, step=20
    )
    np.testing.assert_allclose(got_neg, got_pos, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(got_neg[:2, 0, 4, 4], [-2.0, -2.0], atol=0.0)

    tiny = np.zeros((3, 30, 30), dtype=np.uint8)
    self.assertEqual(
        calc_os.flow_field_z_stack(
            tiny, [(0, 1), (1, 2)], patch_size=80, step=20
        ).shape,
        (4, 2, 0, 0),
    )

  def test_flow_field_batch_orthogonal_seams_and_undersized_strip(self):
    rng = np.random.default_rng(2030)
    base = rng.integers(30, 225, size=(240, 260), dtype=np.uint8)
    tiny = np.zeros((2, 30, 30), dtype=np.uint8)
    h_base = base[:220, :100]
    v_base = base[:100, :220]
    pre_list = [tiny[0], h_base[:200, :80], v_base[:80, :200]]
    post_list = [tiny[1], h_base[3:203, 2:82], v_base[4:84, 1:201]]
    calc_os = flow_field.JAXMaskedXCorrWithStatsCalculator(
        max_shift=8, use_multi_device=True
    )

    cpu_dev = flow_field.jax.devices('cpu')[0]
    with flow_field.jax.default_device(cpu_dev):
      got_batch = calc_os.flow_field_batch(
          pre_list, post_list, patch_size=40, step=20
      )

    self.assertEqual(got_batch[0].shape, (4, 0, 0))
    np.testing.assert_allclose(got_batch[1][0], 2.0, atol=0.0)
    np.testing.assert_allclose(got_batch[1][1], 3.0, atol=0.0)
    np.testing.assert_allclose(got_batch[2][0], 1.0, atol=0.0)
    np.testing.assert_allclose(got_batch[2][1], 4.0, atol=0.0)

  def test_overlap_save_constant_region_in_textured_tile_returns_nan(self):
    pre = np.full((160, 160), 200.0, dtype=np.float32)
    post = np.full((160, 160), 200.0, dtype=np.float32)
    pre[:40, :40] = 0.0
    post[:40, :40] = 0.0

    got = flow_field.JAXMaskedXCorrWithStatsCalculator(
        max_shift=8, tile_size=8
    ).flow_field(pre, post, patch_size=40, step=20)
    # Patches strictly inside the constant 200.0 region (start >= 80) must be
    # NaN rather than spurious finite peaks from FFT roundoff.
    self.assertTrue(np.all(np.isnan(got[:, 4:, 4:])))

    const_img = np.full((80, 80), 200.0, dtype=np.float32)
    const_mask = np.zeros((80, 80), dtype=bool)
    const_mask[:10, :10] = True
    got_fixed = flow_field.JAXMaskedXCorrWithStatsCalculator(
        mean=128.0, max_shift=8, tile_size=2
    ).flow_field(
        const_img,
        const_img,
        patch_size=40,
        step=20,
        pre_mask=const_mask,
        post_mask=const_mask,
    )
    self.assertTrue(np.all(np.isnan(got_fixed)))

  def test_overlap_save_high_dc_uint16_with_fixed_mean(self):
    rng = np.random.default_rng(2031)
    base = np.round(30000.0 + rng.normal(0.0, 5.0, size=(160, 160))).astype(
        np.uint16
    )
    pre_img = base[10:130, 10:130]
    post_img = base[13:133, 6:126]  # dx=-4, dy=3
    got = flow_field.JAXMaskedXCorrWithStatsCalculator(
        mean=128.0, max_shift=8, tile_size=6
    ).flow_field(pre_img, post_img, patch_size=40, step=10)
    np.testing.assert_allclose(got[0], -4.0, atol=0.0)
    np.testing.assert_allclose(got[1], 3.0, atol=0.0)

  def test_int_mean_does_not_wrap_uint8(self):
    rng = np.random.default_rng(2032)
    base = rng.integers(80, 180, size=(120, 120), dtype=np.uint8)
    pre_img = base[10:90, 10:90]
    post_img = base[14:94, 7:87]  # dx=-3, dy=4
    starts = flow_field.jnp.asarray([[10, 10], [20, 20]], dtype=np.int32)

    got_unm_int = np.asarray(
        flow_field.batched_xcorr_peaks_unmasked_zncc(
            flow_field.jnp.asarray(pre_img),
            flow_field.jnp.asarray(post_img),
            (40, 40),
            starts,
            mean=128,
        )
    )
    got_unm_flt = np.asarray(
        flow_field.batched_xcorr_peaks_unmasked_zncc(
            flow_field.jnp.asarray(pre_img),
            flow_field.jnp.asarray(post_img),
            (40, 40),
            starts,
            mean=128.0,
        )
    )
    np.testing.assert_allclose(got_unm_int, got_unm_flt, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(got_unm_int[:, :2], [[-3.0, 4.0]] * 2, atol=0.0)

    got_xcorr_int = np.asarray(
        flow_field.batched_xcorr_peaks(
            flow_field.jnp.asarray(pre_img),
            flow_field.jnp.asarray(post_img),
            None,
            None,
            (40, 40),
            starts,
            mean=128,
        )
    )
    got_xcorr_flt = np.asarray(
        flow_field.batched_xcorr_peaks(
            flow_field.jnp.asarray(pre_img),
            flow_field.jnp.asarray(post_img),
            None,
            None,
            (40, 40),
            starts,
            mean=128.0,
        )
    )
    np.testing.assert_allclose(
        got_xcorr_int, got_xcorr_flt, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        got_xcorr_int[:, :2], [[-3.0, 4.0]] * 2, atol=0.0
    )

  def test_uint8_0_255_masks_and_smaller_pre_mask(self):
    rng = np.random.default_rng(2033)
    base = rng.integers(30, 225, size=(180, 180), dtype=np.uint8)
    pre_img = base[10:150, 10:150]
    post_img = base[13:153, 8:148]  # dx=-2, dy=3
    mask_bool = np.zeros_like(pre_img, dtype=bool)
    mask_bool[:10, :10] = True
    mask_u8 = mask_bool.astype(np.uint8) * 255

    calc = flow_field.JAXMaskedXCorrWithStatsCalculator(max_shift=8)
    for step in (20, 15):  # divisible cell path and SVT fallback path
      got_bool = calc.flow_field(
          pre_img, post_img, patch_size=40, step=step, pre_mask=mask_bool
      )
      got_u8 = calc.flow_field(
          pre_img, post_img, patch_size=40, step=step, pre_mask=mask_u8
      )
      np.testing.assert_allclose(got_u8, got_bool, atol=1e-5, equal_nan=True)
      self.assertTrue(np.all(np.isfinite(got_u8[:2])))

    # pre_mask matching a smaller pre_image must not raise IndexError on SVT.
    small_pre = base[10:110, 10:110]
    big_post = np.zeros((140, 140), dtype=np.uint8)
    big_post[:100, :100] = small_pre
    small_pre_mask = np.zeros_like(small_pre, dtype=bool)
    got_small = calc.flow_field(
        small_pre, big_post, patch_size=40, step=20, pre_mask=small_pre_mask
    )
    np.testing.assert_allclose(got_small[:2, :4, :4], 0.0, atol=0.0)

  def test_non_default_device_input_placement(self):
    devs = flow_field.jax.devices('cpu')
    self.assertGreaterEqual(len(devs), 2)
    dev1 = devs[1]
    rng = np.random.default_rng(2034)
    base = rng.integers(30, 225, size=(160, 160), dtype=np.uint8)
    pre_d1 = flow_field.jax.device_put(base[10:130, 10:130], dev1)
    post_d1 = flow_field.jax.device_put(
        base[13:133, 8:128], dev1
    )  # dx=-2, dy=3
    post_mask_d1 = flow_field.jax.device_put(
        np.zeros((120, 120), dtype=bool), dev1
    )

    calc_os = flow_field.JAXMaskedXCorrWithStatsCalculator(
        max_shift=6, tile_size=6, use_multi_device=False
    )
    out_os = calc_os.flow_field(
        pre_d1,
        post_d1,
        patch_size=40,
        step=10,
        post_mask=post_mask_d1,
        progress_fn=iter,
    )
    np.testing.assert_allclose(out_os[0], -2.0, atol=0.0)
    np.testing.assert_allclose(out_os[1], 3.0, atol=0.0)

    out_unb = flow_field.JAXMaskedXCorrWithStatsCalculator().flow_field(
        pre_d1, post_d1, patch_size=40, step=20, post_mask=post_mask_d1
    )
    np.testing.assert_allclose(out_unb[0], -2.0, atol=0.0)
    np.testing.assert_allclose(out_unb[1], 3.0, atol=0.0)

    stack_d1 = flow_field.jax.device_put(
        np.stack([
            base[10:130, 10:130],
            base[10:130, 10:130],
            base[13:133, 8:128],
        ]),
        dev1,
    )
    mask_stack_np = np.zeros((3, 120, 120), dtype=bool)
    mask_stack_np[0, :10, :10] = True
    out_zs = calc_os.flow_field_z_stack(
        stack_d1, [(0, 2)], patch_size=40, step=20, mask_stack=mask_stack_np
    )
    np.testing.assert_allclose(out_zs[0, 0], -2.0, atol=0.0)
    np.testing.assert_allclose(out_zs[1, 0], 3.0, atol=0.0)

    out_batch = calc_os.flow_field_batch(
        [pre_d1], [post_d1], patch_size=40, step=20
    )
    np.testing.assert_allclose(out_batch[0][0], -2.0, atol=0.0)
    np.testing.assert_allclose(out_batch[0][1], 3.0, atol=0.0)

    # NumPy pre_image with non-default-device post_image / masks must align.
    pre_np = base[10:130, 10:130]
    out_mixed_os = calc_os.flow_field(
        pre_np, post_d1, patch_size=40, step=10, post_mask=post_mask_d1
    )
    np.testing.assert_allclose(out_mixed_os[0], -2.0, atol=0.0)
    np.testing.assert_allclose(out_mixed_os[1], 3.0, atol=0.0)

    out_mixed_unb = flow_field.JAXMaskedXCorrWithStatsCalculator().flow_field(
        pre_np, post_d1, patch_size=40, step=20, post_mask=post_mask_d1
    )
    np.testing.assert_allclose(out_mixed_unb[0], -2.0, atol=0.0)
    np.testing.assert_allclose(out_mixed_unb[1], 3.0, atol=0.0)

    out_mixed_batch = calc_os.flow_field_batch(
        [pre_np], [post_d1], patch_size=40, step=20
    )
    np.testing.assert_allclose(out_mixed_batch[0][0], -2.0, atol=0.0)
    np.testing.assert_allclose(out_mixed_batch[0][1], 3.0, atol=0.0)

  def test_batched_peaks_traced_center_offset(self):
    hy, hx = np.mgrid[:32, :32]
    xcorr = np.exp(-((hx - 19) ** 2 + (hy - 13) ** 2) / 16.0).astype(
        np.float32
    )
    jit_peaks = flow_field.jax.jit(
        lambda img, center: flow_field._batched_peaks(
            img, center, min_distance=2, threshold_rel=0.5, peak_radius=2
        )
    )
    peaks = np.asarray(
        jit_peaks(
            flow_field.jnp.asarray(xcorr[np.newaxis, ...]),
            flow_field.jnp.asarray([16, 16], dtype=np.int32),
        )
    )
    np.testing.assert_allclose(peaks[0, :2], [3.0, -3.0], atol=0.0)

  def test_flow_field_z_stack_fast_jax_matches_overlap_save(self):
    rng = np.random.default_rng(101)
    base = rng.normal(128.0, 30.0, size=(280, 280)).astype(np.float32)
    # 3 sections with known rigid shifts: (0, 0), (-3, +4), (-6, +8).
    stack = np.stack(
        [
            base[24:248, 24:248],
            base[28:252, 21:245],
            base[32:256, 18:242],
        ],
        axis=0,
    )
    for step in (32, 64):
      with self.subTest(step=step):
        fast_out = np.asarray(
            flow_field.flow_field_z_stack_fast_jax(
                stack,
                patch_size=(64, 64),
                step=(step, step),
                max_shift=16,
                z_stride=1,
            )
        )
        mfc = flow_field.JAXMaskedXCorrWithStatsCalculator(max_shift=16)
        ref_out = np.asarray(
            mfc.flow_field_z_stack(
                stack, [(0, 1), (1, 2)], patch_size=(64, 64), step=(step, step)
            )
        )
        self.assertEqual(fast_out.shape, ref_out.shape)
        # Strictly interior patches match all 4 channels (dx, dy, sharpness,
        # ratio) against reference Overlap-Save.
        np.testing.assert_allclose(fast_out[0], -3.0, atol=1e-4)
        np.testing.assert_allclose(fast_out[1], 4.0, atol=1e-4)
        np.testing.assert_allclose(
            fast_out[:, :, 1:-1, 1:-1],
            ref_out[:, :, 1:-1, 1:-1],
            rtol=1e-4,
            atol=1e-4,
        )

  def test_flow_field_z_stack_fast_jax_halo_near_and_beyond_max_shift(self):
    rng = np.random.default_rng(202)
    raw = rng.normal(0.0, 1.0, size=(320, 320)).astype(np.float32)
    # Smooth texture so truncated shoulders near ±max_shift would create fake
    # local maxima without the extended r_ext halo.
    kernel = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float32) / 16.0
    smooth = np.apply_along_axis(
        lambda x: np.convolve(x, kernel, mode='same'), 0, raw
    )
    smooth = np.apply_along_axis(
        lambda x: np.convolve(x, kernel, mode='same'), 1, smooth
    )

    # 1. Valid shift near max_shift (dx=+15, max_shift=16, peak_radius=5):
    # sharpness on interior patches must match reference Overlap-Save.
    stack_near = np.stack(
        [smooth[40:264, 40:264], smooth[40:264, 55:279]], axis=0
    )
    fast_near = np.asarray(
        flow_field.flow_field_z_stack_fast_jax(
            stack_near, patch_size=64, step=32, max_shift=16
        )
    )
    ref_near = np.asarray(
        flow_field.JAXMaskedXCorrWithStatsCalculator(
            max_shift=16
        ).flow_field_z_stack(stack_near, [(0, 1)], patch_size=64, step=32)
    )
    np.testing.assert_allclose(
        fast_near[:, :, 1:-1, 1:-1],
        ref_near[:, :, 1:-1, 1:-1],
        rtol=1e-4,
        atol=1e-4,
    )

    # 2. Out-of-range shift (dx=+18 > max_shift=16): interior patches must be
    # suppressed to NaN rather than pinned to +16.
    stack_beyond = np.stack(
        [smooth[40:264, 40:264], smooth[40:264, 58:282]], axis=0
    )
    fast_beyond = np.asarray(
        flow_field.flow_field_z_stack_fast_jax(
            stack_beyond, patch_size=64, step=32, max_shift=16
        )
    )
    self.assertTrue(np.all(np.isnan(fast_beyond[:2, :, 1:-1, 1:-1])))

    # 3. Degenerate max_shift=0 matches reference sharpness on interior patches.
    stack_zero = np.stack(
        [smooth[40:264, 40:264], smooth[40:264, 40:264]], axis=0
    )
    fast_zero = np.asarray(
        flow_field.flow_field_z_stack_fast_jax(
            stack_zero, patch_size=64, step=32, max_shift=0
        )
    )
    ref_zero = np.asarray(
        flow_field.JAXMaskedXCorrWithStatsCalculator(
            max_shift=0
        ).flow_field_z_stack(stack_zero, [(0, 1)], patch_size=64, step=32)
    )
    np.testing.assert_allclose(
        fast_zero[:, :, 1:-1, 1:-1],
        ref_zero[:, :, 1:-1, 1:-1],
        rtol=1e-4,
        atol=1e-4,
    )

  def test_flow_field_z_stack_fast_jax_trailing_pixels_and_outer_jit(self):
    rng = np.random.default_rng(303)
    base = rng.normal(128.0, 30.0, size=(280, 280)).astype(np.float32)
    # 220x220 is non-multiple of step=32 (use_h=use_w=192); shift (+22, +22)
    # requires real trailing pixels [192:220] for bottom/right border patches.
    stack = np.stack(
        [base[0:220, 0:220], base[22:242, 22:242]],
        axis=0,
    )
    jitted = flow_field.jax.jit(
        lambda s: flow_field.flow_field_z_stack_fast_jax(
            s, patch_size=64, step=32, max_shift=24
        )
    )
    out = np.asarray(jitted(flow_field.jnp.asarray(stack)))
    np.testing.assert_allclose(out[0, 0, -1, -1], 22.0, atol=1e-4)
    np.testing.assert_allclose(out[1, 0, -1, -1], 22.0, atol=1e-4)

    # Extreme-scale float32 inputs do not overflow/underflow to NaN.
    for scale in (1e20, 1e-22):
      with self.subTest(scale=scale):
        scaled = (stack * np.float32(scale)).astype(np.float32)
        out_scaled = flow_field.flow_field_z_stack_fast_jax(
            scaled,
            patch_size=64,
            step=32,
            max_shift=24,
            return_jax_array=False,
        )
        self.assertIsInstance(out_scaled, np.ndarray)
        np.testing.assert_allclose(out_scaled[0, 0, 2, 2], 22.0, atol=1e-4)
        np.testing.assert_allclose(out_scaled[1, 0, 2, 2], 22.0, atol=1e-4)

  def test_flow_field_z_stack_fast_jax_edges_and_validation(self):
    rng = np.random.default_rng(404)
    stack = rng.normal(0.0, 1.0, size=(3, 128, 128)).astype(np.float32)

    # z_stride > 1, n_z == z_stride, and n_z < z_stride.
    out_s2 = np.asarray(
        flow_field.flow_field_z_stack_fast_jax(
            stack, patch_size=64, step=32, max_shift=8, z_stride=2
        )
    )
    self.assertEqual(out_s2.shape, (4, 1, 3, 3))
    out_eq = np.asarray(
        flow_field.flow_field_z_stack_fast_jax(
            stack, patch_size=64, step=32, max_shift=8, z_stride=3
        )
    )
    self.assertEqual(out_eq.shape, (4, 0, 3, 3))
    out_lt = np.asarray(
        flow_field.flow_field_z_stack_fast_jax(
            stack, patch_size=64, step=32, max_shift=8, z_stride=4
        )
    )
    self.assertEqual(out_lt.shape, (4, 0, 3, 3))

    # Undersized spatial dimensions (h < py or w < px).
    small = np.zeros((3, 50, 128), dtype=np.float32)
    out_small = np.asarray(
        flow_field.flow_field_z_stack_fast_jax(
            small, patch_size=64, step=32, max_shift=8
        )
    )
    self.assertEqual(out_small.shape, (4, 2, 0, 3))
    tiny = np.zeros((3, 10, 10), dtype=np.float32)
    out_tiny = np.asarray(
        flow_field.flow_field_z_stack_fast_jax(
            tiny, patch_size=64, step=32, max_shift=8
        )
    )
    self.assertEqual(out_tiny.shape, (4, 2, 0, 0))

    # Invalid arguments raise ValueError.
    with self.assertRaises(ValueError):
      flow_field.flow_field_z_stack_fast_jax(stack, patch_size=0, step=32)
    with self.assertRaises(ValueError):
      flow_field.flow_field_z_stack_fast_jax(stack, patch_size=64, step=0)
    with self.assertRaises(ValueError):
      flow_field.flow_field_z_stack_fast_jax(stack, max_shift=-1)
    with self.assertRaises(ValueError):
      flow_field.flow_field_z_stack_fast_jax(stack, min_distance=-1)
    with self.assertRaises(ValueError):
      flow_field.flow_field_z_stack_fast_jax(stack, peak_radius=-1)
    with self.assertRaises(ValueError):
      flow_field.flow_field_z_stack_fast_jax(stack, z_stride=0)


if __name__ == '__main__':
  absltest.main()
