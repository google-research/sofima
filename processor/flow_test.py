# coding=utf-8
# Copyright 2026 The Google Research Authors.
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

import dataclasses
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from connectomics.common import bounding_box
from connectomics.common import tuples
from connectomics.volume import mask as mask_lib
from connectomics.volume import metadata
from connectomics.volume import subvolume
import numpy as np
from scipy import interpolate
from sofima.processor import flow


class MockVolume:

  def __init__(self, data):
    self._data = data  # CZYX

  def clip_box_to_volume(self, box):
    vol_box = bounding_box.BoundingBox(start=(0, 0, 0), size=self.volume_size)
    return box.intersection(vol_box)

  @property
  def asarray(self):
    return self._data

  @property
  def volume_size(self):
    # XYZ
    return (self._data.shape[3], self._data.shape[2], self._data.shape[1])

  def __getitem__(self, key):
    return self._data[key]


class TestEstimateMissingFlow(flow.EstimateMissingFlow):

  def __init__(
      self, config, image_vol, mask_data=None, selection_mask_data=None
  ):
    super().__init__(config)
    self.image_vol = image_vol
    self.mask_data = mask_data
    self.selection_mask_data = selection_mask_data

  def _open_volume(self, path):
    return self.image_vol

  def _get_mask_configs(self, mask_configs):
    return mask_configs

  def _build_mask(self, mask_configs, box):
    if (
        mask_configs == self._config.selection_mask_configs
        and self.selection_mask_data is not None
    ):
      return self.selection_mask_data[box.to_slice3d()]
    assert self.mask_data is not None
    return self.mask_data[box.to_slice3d()]


class TestEstimateFlow(flow.EstimateFlow):

  def __init__(self, config, mask_data=None, selection_mask_data=None):
    super().__init__(config)
    self.mask_data = mask_data
    self.selection_mask_data = selection_mask_data

  def _get_mask_configs(self, mask_configs):
    return mask_configs

  def _build_mask(self, mask_configs, box):
    if (
        mask_configs == self._config.selection_mask_configs
        and self.selection_mask_data is not None
    ):
      return self.selection_mask_data[box.to_slice3d()]
    assert self.mask_data is not None
    return self.mask_data[box.to_slice3d()]


class TestReconcileAndFilterFlows(flow.ReconcileAndFilterFlows):

  def __init__(self, config, meta_map, vol_map, mask_data=None):
    self._meta_map = meta_map
    self._vol_map = vol_map
    self.mask_data = mask_data
    super().__init__(config, meta_map["1x"])

  def _get_metadata(self, path):
    return self._meta_map[str(path)]

  def _open_volume(self, path):
    return self._vol_map[str(path)]

  def _get_mask_configs(self, mask_configs):
    return mask_configs

  def _build_mask(self, mask_configs, box):
    del mask_configs
    assert self.mask_data is not None
    return self.mask_data[box.to_slice3d()]


def _make_shifted_stack(
    seed: int, shifts: list[tuple[int, int]], size: int = 128, pad: int = 16
) -> np.ndarray:
  rng = np.random.default_rng(seed)
  base = rng.uniform(0.1, 0.9, size=(size + 2 * pad, size + 2 * pad)).astype(
      np.float32
  )
  return np.stack(
      [
          base[pad + dy : pad + size + dy, pad + dx : pad + size + dx]
          for dx, dy in shifts
      ],
      axis=0,
  )[np.newaxis, ...]


class EstimateFlowTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="forward_unmasked",
          z_stride=1,
          fixed_current=False,
          mask_configs=None,
          expected_shifts=[(-2, 3), (-2, -2), (3, -3), (3, -1)],
      ),
      dict(
          testcase_name="backward_masked",
          z_stride=-1,
          fixed_current=False,
          mask_configs="dummy_mask",
          expected_shifts=[(2, -3), (2, 2), (-3, 3), (-3, 1)],
      ),
      dict(
          testcase_name="fixed_current_unmasked",
          z_stride=1,
          fixed_current=True,
          mask_configs=None,
          expected_shifts=[(2, -3), (4, -6), (6, -4), (3, -1)],
      ),
  )
  def test_overlap_save_matches_reference_and_planted_shifts(
      self, z_stride, fixed_current, mask_configs, expected_shifts
  ):
    shifts = [(0, 0), (-2, 3), (-4, 1), (-1, -2), (2, -3)]
    vol = _make_shifted_stack(seed=42, shifts=shifts)
    mask_data = np.zeros(vol.shape[1:], dtype=bool)
    mask_data[2, :24, :24] = True
    box = bounding_box.BoundingBox(start=(0, 0, 0), size=(128, 128, 5))
    subvol = subvolume.Subvolume(vol, box)

    cfg_ref = flow.EstimateFlow.Config(
        patch_size=32,
        stride=16,
        z_stride=z_stride,
        fixed_current=fixed_current,
        mask_configs=mask_configs,
        mask_only_for_patch_selection=False,
        selection_mask_configs=None,
        batch_size=32,
        max_shift=None,
    )
    cfg_os = flow.EstimateFlow.Config(
        patch_size=32,
        stride=16,
        z_stride=z_stride,
        fixed_current=fixed_current,
        mask_configs=mask_configs,
        mask_only_for_patch_selection=False,
        selection_mask_configs=None,
        batch_size=32,
        max_shift=8,
        use_multi_device=True,
    )
    proc_ref = TestEstimateFlow(cfg_ref, mask_data=mask_data)
    proc_ref.set_effective_subvol_and_overlap(box.size, proc_ref.overlap())
    proc_os = TestEstimateFlow(cfg_os, mask_data=mask_data)
    proc_os.set_effective_subvol_and_overlap(box.size, proc_os.overlap())

    out_ref = proc_ref.process(subvol)
    out_os = proc_os.process(subvol)

    self.assertEqual(out_os.bbox, out_ref.bbox)
    np.testing.assert_allclose(
        out_os.data[:2],
        out_ref.data[:2],
        rtol=1e-3,
        atol=1e-3,
        equal_nan=True,
    )
    # Overlap-Save uses full unclipped patch support so sharpness/ratio values
    # can be stronger than clipped full-patch correlation; verify they are
    # finite and well-conditioned alongside exact planted shifts.
    self.assertTrue(np.all(np.isfinite(out_os.data[:, :, 2:, 2:])))
    self.assertTrue(np.all(np.abs(out_os.data[2, :, 2:, 2:]) > 1.6))
    self.assertTrue(np.all(out_os.data[3, :, 2:, 2:] >= 0.0))
    exp_dx = np.asarray([s[0] for s in expected_shifts], dtype=np.float32)[
        :, np.newaxis, np.newaxis
    ]
    exp_dy = np.asarray([s[1] for s in expected_shifts], dtype=np.float32)[
        :, np.newaxis, np.newaxis
    ]
    np.testing.assert_allclose(
        out_os.data[0, :, 2:, 2:],
        np.broadcast_to(exp_dx, out_os.data[0, :, 2:, 2:].shape),
        atol=0.0,
    )
    np.testing.assert_allclose(
        out_os.data[1, :, 2:, 2:],
        np.broadcast_to(exp_dy, out_os.data[1, :, 2:, 2:].shape),
        atol=0.0,
    )

  def test_selection_mask_and_batch_size(self):
    shifts = [(0, 0), (-2, 3), (-4, 1)]
    vol = _make_shifted_stack(seed=42, shifts=shifts)
    # box size (128, 128, 3) scaled by 1/16 -> selection mask grid (8, 8, 3).
    sel_mask_vol = np.zeros((3, 8, 8), dtype=bool)
    sel_mask_vol[1, 2, 3] = True
    sel_mask_vol[2, 4, 1] = True
    box = bounding_box.BoundingBox(start=(0, 0, 0), size=(128, 128, 3))
    subvol = subvolume.Subvolume(vol, box)

    cfg = flow.EstimateFlow.Config(
        patch_size=32,
        stride=16,
        z_stride=1,
        fixed_current=False,
        mask_configs=None,
        mask_only_for_patch_selection=False,
        selection_mask_configs="dummy_sel",
        batch_size=12,
        max_shift=8,
    )
    proc = TestEstimateFlow(cfg, selection_mask_data=sel_mask_vol)
    proc.set_effective_subvol_and_overlap(box.size, proc.overlap())

    seen_batch_sizes: list[int] = []
    calc_cls = flow.flow_field.JAXMaskedXCorrWithStatsCalculator
    orig_z_stack = calc_cls.flow_field_z_stack

    def _spy_z_stack(calc_self, *args, **kwargs):
      seen_batch_sizes.append(kwargs["batch_size"])
      return orig_z_stack(calc_self, *args, **kwargs)

    with mock.patch.object(
        calc_cls,
        "flow_field_z_stack",
        autospec=True,
        side_effect=_spy_z_stack,
    ):
      out = proc.process(subvol)

    self.assertEqual(seen_batch_sizes, [12])
    # Pair 0 is (z=0, z=1) with shift (-2, 3), selected at (y=2, x=3).
    # Pair 1 is (z=1, z=2) with shift (-2, -2), selected at (y=4, x=1).
    np.testing.assert_allclose(out.data[:2, 0, 2, 3], [-2.0, 3.0], atol=0.0)
    np.testing.assert_allclose(out.data[:2, 1, 4, 1], [-2.0, -2.0], atol=0.0)
    finite_mask = np.isfinite(out.data[0])
    expected_mask = np.zeros_like(finite_mask)
    expected_mask[0, 2, 3] = True
    expected_mask[1, 4, 1] = True
    np.testing.assert_array_equal(finite_mask, expected_mask)


class EstimateMissingFlowTest(parameterized.TestCase):

  def test_process(self):
    config = flow.EstimateMissingFlow.Config(
        patch_size=16,
        stride=16,
        delta_z=1,
        max_delta_z=2,
        max_attempts=1,
        mask_configs=None,
        mask_only_for_patch_selection=False,
        selection_mask_configs=None,
        min_peak_sharpness=0.0,
        min_peak_ratio=0.0,
        max_magnitude=0,
        batch_size=10,  # Must be > 0 for batch processing
        image_volinfo="dummy_path",
        image_cache_bytes=0,
        mask_cache_bytes=0,
        search_radius=16,
    )

    # Larger volume to avoid boundary clipping with required context size
    vol_shape = (1, 10, 128, 128)
    vol_data = np.random.rand(*vol_shape).astype(np.float32)

    # Create a synthetic shift between z=3 and z=5.
    dx, dy = 2, 3
    prev_slice = vol_data[0, 3, :, :]
    shifted_slice = np.zeros_like(prev_slice)
    shifted_slice[dy:, dx:] = prev_slice[:-dy, :-dx]
    shifted_slice[:dy, :] = np.random.rand(dy, 128)
    shifted_slice[:, :dx] = np.random.rand(128, dx)

    vol_data[0, 5, :, :] = shifted_slice

    mock_vol = MockVolume(vol_data)
    processor = TestEstimateMissingFlow(config, mock_vol)

    # Start at 2,2,5 (flow coords) corresponds to 32,32,5 (image coords).
    box = bounding_box.BoundingBox((2, 2, 5), (2, 2, 1))

    # No pre-existing flow data.
    input_data = np.full((2, 1, 2, 2), np.nan, dtype=np.float32)
    subvol = subvolume.Subvolume(input_data, box)

    result_subvol = processor.process(subvol)

    self.assertEqual(result_subvol.data.shape, (3, 1, 2, 2))
    self.assertFalse(
        np.any(np.isnan(result_subvol.data)), "Result contains NaNs"
    )

    np.testing.assert_allclose(
        result_subvol.data[2, ...], 2, err_msg="delta_z incorrect"
    )
    np.testing.assert_allclose(
        result_subvol.data[0, 0, 0, 0],
        -dx,
        atol=0.5,
        err_msg="Flow X incorrect",
    )
    np.testing.assert_allclose(
        result_subvol.data[1, 0, 0, 0],
        -dy,
        atol=0.5,
        err_msg="Flow Y incorrect",
    )

  def test_process_clipped_context(self):
    config = flow.EstimateMissingFlow.Config(
        patch_size=16,
        stride=16,
        delta_z=1,
        max_delta_z=5,  # Large lookback
        max_attempts=1,
        mask_configs=None,
        mask_only_for_patch_selection=False,
        selection_mask_configs=None,
        min_peak_sharpness=0.0,
        min_peak_ratio=0.0,
        max_magnitude=0,
        batch_size=10,
        image_volinfo="dummy_path",
        image_cache_bytes=0,
        mask_cache_bytes=0,
        search_radius=16,
    )

    vol_shape = (1, 10, 128, 128)
    vol_data = np.random.rand(*vol_shape).astype(np.float32)

    mock_vol = MockVolume(vol_data)
    processor = TestEstimateMissingFlow(config, mock_vol)

    box = bounding_box.BoundingBox(start=(2, 2, 1), size=(2, 2, 1))

    # No pre-existing flow data.
    input_data = np.full((2, 1, 2, 2), np.nan, dtype=np.float32)
    subvol = subvolume.Subvolume(input_data, box)

    result_subvol = processor.process(subvol)

    self.assertEqual(result_subvol.data.shape, (3, 1, 2, 2))

    # Result should be NaNs because z=1 only has z=0 as valid prev.
    # delta_z=1 (matching z=0) was not calculated (assumed missing).
    # delta_z=2,3,4,5 look at z < 0, which is out of bounds.
    self.assertTrue(
        np.all(np.isnan(result_subvol.data[0, ...])), "Result X should be NaN"
    )
    self.assertTrue(
        np.all(np.isnan(result_subvol.data[1, ...])), "Result Y should be NaN"
    )
    # Channel 2 is initialized to delta_z (1).
    self.assertEqual(result_subvol.data[2, 0, 0, 0], 1)

  def test_xy_border_shrinks_bbox_and_disables_direct_chunks(self):
    self.assertFalse(flow.EstimateMissingFlow.allows_direct_chunks)
    config = flow.EstimateMissingFlow.Config(
        patch_size=16,
        stride=16,
        delta_z=1,
        max_delta_z=2,
        max_attempts=1,
        mask_configs=None,
        mask_only_for_patch_selection=False,
        selection_mask_configs=None,
        min_peak_sharpness=0.0,
        min_peak_ratio=0.0,
        max_magnitude=0,
        batch_size=10,
        image_volinfo="dummy_path",
        image_cache_bytes=0,
        mask_cache_bytes=0,
        search_radius=16,
    )
    vol_data = np.zeros((1, 6, 128, 128), dtype=np.float32)
    processor = TestEstimateMissingFlow(config, MockVolume(vol_data))
    self.assertFalse(processor.allows_direct_chunks)

    border_box = bounding_box.BoundingBox(start=(0, 0, 5), size=(4, 4, 1))
    input_data = np.zeros((2, 1, 4, 4), dtype=np.float32)
    result_subvol = processor.process(
        subvolume.Subvolume(input_data, border_box)
    )
    self.assertEqual(
        result_subvol.bbox,
        bounding_box.BoundingBox(start=(1, 1, 5), size=(3, 3, 1)),
    )
    self.assertEqual(result_subvol.data.shape, (3, 1, 3, 3))

  @parameterized.named_parameters(
      dict(
          testcase_name="overlap_save_unmasked",
          mask_configs=None,
      ),
      dict(
          testcase_name="overlap_save_masked",
          mask_configs="dummy_mask",
      ),
  )
  def test_overlap_save_matches_reference_and_planted_shift(self, mask_configs):
    shifts = [(0, 0), (-2, 3), (-4, 1), (-1, -2), (2, -3)]
    vol = _make_shifted_stack(seed=42, shifts=shifts)
    mask_data = np.zeros(vol.shape[1:], dtype=bool)
    # Place partial mask on correlated slice z=1 inside load_box XY [16:80].
    mask_data[1, 16:36, 16:36] = True
    mock_vol = MockVolume(vol)
    flow_box = bounding_box.BoundingBox(start=(2, 2, 3), size=(3, 3, 1))
    in_subvol = subvolume.Subvolume(
        np.full((2, 1, 3, 3), np.nan, dtype=np.float32), flow_box
    )

    emf_ref = flow.EstimateMissingFlow.Config(
        patch_size=32,
        stride=16,
        delta_z=1,
        max_delta_z=2,
        max_attempts=2,
        mask_configs=mask_configs,
        mask_only_for_patch_selection=False,
        selection_mask_configs=None,
        min_peak_sharpness=0.0,
        min_peak_ratio=0.0,
        max_magnitude=10,
        batch_size=16,
        image_volinfo="dummy",
        image_cache_bytes=0,
        mask_cache_bytes=0,
        search_radius=0,
        max_shift=None,
    )
    emf_os = flow.EstimateMissingFlow.Config(
        patch_size=32,
        stride=16,
        delta_z=1,
        max_delta_z=2,
        max_attempts=2,
        mask_configs=mask_configs,
        mask_only_for_patch_selection=False,
        selection_mask_configs=None,
        min_peak_sharpness=0.0,
        min_peak_ratio=0.0,
        max_magnitude=10,
        batch_size=16,
        image_volinfo="dummy",
        image_cache_bytes=0,
        mask_cache_bytes=0,
        search_radius=0,
        max_shift=8,
    )
    res_ref = TestEstimateMissingFlow(
        emf_ref, mock_vol, mask_data=mask_data
    ).process(in_subvol)
    res_os = TestEstimateMissingFlow(
        emf_os, mock_vol, mask_data=mask_data
    ).process(in_subvol)

    np.testing.assert_allclose(
        res_os.data, res_ref.data, rtol=1e-3, atol=1e-3, equal_nan=True
    )
    # z=3 against z=1: shifts[3] - shifts[1] = (1, -5).
    np.testing.assert_allclose(res_os.data[0, 0], 1.0, atol=0.0)
    np.testing.assert_allclose(res_os.data[1, 0], -5.0, atol=0.0)
    np.testing.assert_allclose(res_os.data[2, 0], 2.0, atol=0.0)

  def test_asymmetric_search_radius_with_max_shift_matches_reference(self):
    shifts = [(0, 0), (-2, 3), (-4, 1), (-1, -2), (2, -3)]
    vol = _make_shifted_stack(seed=42, shifts=shifts)
    mock_vol = MockVolume(vol)
    flow_box = bounding_box.BoundingBox(start=(2, 2, 3), size=(3, 3, 1))
    in_subvol = subvolume.Subvolume(
        np.full((2, 1, 3, 3), np.nan, dtype=np.float32), flow_box
    )

    emf_ref = flow.EstimateMissingFlow.Config(
        patch_size=16,
        stride=16,
        delta_z=1,
        max_delta_z=2,
        max_attempts=2,
        mask_configs=None,
        mask_only_for_patch_selection=False,
        selection_mask_configs=None,
        min_peak_sharpness=0.0,
        min_peak_ratio=0.0,
        max_magnitude=10,
        batch_size=16,
        image_volinfo="dummy",
        image_cache_bytes=0,
        mask_cache_bytes=0,
        search_radius=16,
        max_shift=None,
    )
    emf_os = flow.EstimateMissingFlow.Config(
        patch_size=16,
        stride=16,
        delta_z=1,
        max_delta_z=2,
        max_attempts=2,
        mask_configs=None,
        mask_only_for_patch_selection=False,
        selection_mask_configs=None,
        min_peak_sharpness=0.0,
        min_peak_ratio=0.0,
        max_magnitude=10,
        batch_size=16,
        image_volinfo="dummy",
        image_cache_bytes=0,
        mask_cache_bytes=0,
        search_radius=16,
        max_shift=8,
    )
    res_ref = TestEstimateMissingFlow(emf_ref, mock_vol).process(in_subvol)
    res_os = TestEstimateMissingFlow(emf_os, mock_vol).process(in_subvol)

    np.testing.assert_allclose(
        res_os.data, res_ref.data, rtol=1e-3, atol=1e-3, equal_nan=True
    )
    np.testing.assert_allclose(
        res_os.data[:, 0, 0, 0], [1.0, -5.0, 2.0], atol=0.0
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="forward",
          delta_z=1,
          max_delta_z=3,
          exp_z3=(-1.0, 1.0, 2.0),
          exp_z5=(2.0, -4.0, 2.0),
          fallthrough_z_rel=5,  # z=6 probes prev=4 (masked), falls through to 3
          exp_fallthrough=(6.0, -1.0, 3.0),
      ),
      dict(
          testcase_name="backward",
          delta_z=-1,
          max_delta_z=-3,
          exp_z3=(-2.0, 4.0, -2.0),
          exp_z5=(-1.0, 0.0, -2.0),
          fallthrough_z_rel=1,  # z=2 probes prev=4 (masked), falls through to 5
          exp_fallthrough=(2.0, -1.0, -3.0),
      ),
  )
  def test_multi_z_batches_overlap_save(
      self,
      delta_z,
      max_delta_z,
      exp_z3,
      exp_z5,
      fallthrough_z_rel,
      exp_fallthrough,
  ):
    shifts = [
        (0, 0),
        (-2, 1),
        (1, -3),
        (-3, 2),
        (2, -1),
        (-1, -2),
        (3, 1),
        (0, -2),
        (-2, 3),
        (1, 2),
    ]
    vol = _make_shifted_stack(seed=77, shifts=shifts)
    mask_data = np.zeros(vol.shape[1:], dtype=bool)
    mask_data[4, :, :] = True  # completely masked section
    mask_data[3, :20, :20] = True

    mock_vol = MockVolume(vol)
    # Multi-Z flow subvolume (Z=6 sections at z=1..7, grid 5x5).
    flow_box = bounding_box.BoundingBox(start=(1, 1, 1), size=(5, 5, 6))
    in_flow = np.zeros((2, 6, 5, 5), dtype=np.float32)
    # z_rel=0 (z=1) valid; z_rel=1,2,4,5 sparse holes; z_rel=3 (z=4) masked.
    in_flow[:, 1, 2, 2] = np.nan
    in_flow[:, 2, 1:3, 2:4] = np.nan
    in_flow[:, 3, :, :] = np.nan
    in_flow[:, 4, 0, 0] = np.nan
    in_flow[:, 4, 4, 4] = np.nan
    in_flow[:, 5, 2, 2] = np.nan
    in_subvol = subvolume.Subvolume(in_flow, flow_box)

    cfg_ref = flow.EstimateMissingFlow.Config(
        patch_size=32,
        stride=16,
        delta_z=delta_z,
        max_delta_z=max_delta_z,
        max_attempts=1,
        mask_configs="dummy_mask",
        mask_only_for_patch_selection=False,
        selection_mask_configs=None,
        min_peak_sharpness=0.0,
        min_peak_ratio=0.0,
        max_magnitude=10,
        batch_size=32,
        image_volinfo="dummy",
        image_cache_bytes=0,
        mask_cache_bytes=0,
        search_radius=0,
        max_shift=None,
    )
    cfg_os = flow.EstimateMissingFlow.Config(
        patch_size=32,
        stride=16,
        delta_z=delta_z,
        max_delta_z=max_delta_z,
        max_attempts=1,
        mask_configs="dummy_mask",
        mask_only_for_patch_selection=False,
        selection_mask_configs=None,
        min_peak_sharpness=0.0,
        min_peak_ratio=0.0,
        max_magnitude=10,
        batch_size=32,
        image_volinfo="dummy",
        image_cache_bytes=0,
        mask_cache_bytes=0,
        search_radius=0,
        max_shift=8,
        use_multi_device=True,
    )
    out_ref = TestEstimateMissingFlow(
        cfg_ref, mock_vol, mask_data=mask_data
    ).process(in_subvol)
    out_os = TestEstimateMissingFlow(
        cfg_os, mock_vol, mask_data=mask_data
    ).process(in_subvol)

    np.testing.assert_allclose(
        out_os.data, out_ref.data, rtol=1e-3, atol=1e-3, equal_nan=True
    )
    np.testing.assert_allclose(out_os.data[0, 2, 1:3, 2:4], exp_z3[0], atol=0.0)
    np.testing.assert_allclose(out_os.data[1, 2, 1:3, 2:4], exp_z3[1], atol=0.0)
    np.testing.assert_allclose(out_os.data[2, 2, 1:3, 2:4], exp_z3[2], atol=0.0)
    self.assertTrue(np.all(np.isnan(out_os.data[:2, 3, :, :])))
    np.testing.assert_allclose(out_os.data[:, 4, 4, 4], exp_z5, atol=0.0)
    # Section whose first delta_z lands on masked prev_z=4 must fall through to
    # |delta_z|=3 via the prev_mask_all skip-and-retain branch.
    np.testing.assert_allclose(
        out_os.data[:, fallthrough_z_rel, 2, 2], exp_fallthrough, atol=0.0
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="overlap_save_z_stack",
          search_radius=0,
      ),
      dict(
          testcase_name="asymmetric_search_radius",
          search_radius=16,
      ),
  )
  def test_honors_configured_batch_size(self, search_radius):
    rng = np.random.default_rng(101)
    vol_data = rng.uniform(0.1, 0.9, size=(1, 6, 128, 128)).astype(np.float32)
    config = flow.EstimateMissingFlow.Config(
        patch_size=16,
        stride=16,
        delta_z=1,
        max_delta_z=2,
        max_attempts=1,
        mask_configs=None,
        mask_only_for_patch_selection=False,
        selection_mask_configs=None,
        min_peak_sharpness=0.0,
        min_peak_ratio=0.0,
        max_magnitude=10,
        batch_size=12,
        image_volinfo="dummy",
        image_cache_bytes=0,
        mask_cache_bytes=0,
        search_radius=search_radius,
        max_shift=6,
    )
    processor = TestEstimateMissingFlow(config, MockVolume(vol_data))
    box = bounding_box.BoundingBox((2, 2, 4), (2, 2, 1))
    subvol = subvolume.Subvolume(
        np.full((2, 1, 2, 2), np.nan, dtype=np.float32), box
    )
    seen_batch_sizes: list[int] = []
    calc_cls = flow.flow_field.JAXMaskedXCorrWithStatsCalculator
    if search_radius == 0:
      method_name = "flow_field_z_stack"
      orig_fn = calc_cls.flow_field_z_stack
    else:
      method_name = "flow_field"
      orig_fn = calc_cls.flow_field

    def _spy(calc_self, *args, **kwargs):
      seen_batch_sizes.append(kwargs["batch_size"])
      return orig_fn(calc_self, *args, **kwargs)

    with mock.patch.object(
        calc_cls,
        method_name,
        autospec=True,
        side_effect=_spy,
    ):
      processor.process(subvol)
    self.assertEqual(seen_batch_sizes, [12])

  def test_preparsed_mask_configs_are_not_reparsed(self):
    preparsed_mask = mask_lib.MaskConfigs(masks=[], invert=False)
    preparsed_sel = mask_lib.MaskConfigs(masks=[], invert=False)
    config = flow.EstimateMissingFlow.Config(
        patch_size=16,
        stride=16,
        delta_z=1,
        max_delta_z=2,
        max_attempts=1,
        mask_configs=preparsed_mask,
        mask_only_for_patch_selection=False,
        selection_mask_configs=preparsed_sel,
        min_peak_sharpness=0.0,
        min_peak_ratio=0.0,
        max_magnitude=10,
        batch_size=12,
        image_volinfo="dummy",
        image_cache_bytes=0,
        mask_cache_bytes=0,
        search_radius=0,
    )
    with mock.patch.object(
        TestEstimateMissingFlow,
        "_get_mask_configs",
        side_effect=AssertionError("should not re-parse MaskConfigs"),
    ):
      processor = TestEstimateMissingFlow(
          config, MockVolume(np.zeros((1, 1, 1, 1)))
      )
    self.assertIs(processor._config.mask_configs, preparsed_mask)
    self.assertIs(processor._config.selection_mask_configs, preparsed_sel)

  def test_selection_mask_restricts_filled_locations(self):
    shifts = [(0, 0), (-2, 3), (-4, 1), (-1, -2), (2, -3)]
    vol = _make_shifted_stack(seed=42, shifts=shifts)
    sel_mask_vol = np.zeros((5, 8, 8), dtype=bool)
    sel_mask_vol[3, 2, 3] = True
    sel_cfg = flow.EstimateMissingFlow.Config(
        patch_size=32,
        stride=16,
        delta_z=1,
        max_delta_z=2,
        max_attempts=1,
        mask_configs=None,
        mask_only_for_patch_selection=False,
        selection_mask_configs="dummy_sel",
        min_peak_sharpness=0.0,
        min_peak_ratio=0.0,
        max_magnitude=10,
        batch_size=12,
        image_volinfo="dummy",
        image_cache_bytes=0,
        mask_cache_bytes=0,
        search_radius=0,
        max_shift=8,
    )
    sel_proc = TestEstimateMissingFlow(
        sel_cfg, MockVolume(vol), selection_mask_data=sel_mask_vol
    )
    box = bounding_box.BoundingBox((2, 2, 3), (2, 2, 1))
    subvol = subvolume.Subvolume(
        np.full((2, 1, 2, 2), np.nan, dtype=np.float32), box
    )

    out = sel_proc.process(subvol)

    # Only (y=0, x=1) inside box (volume coord z=3, y=2, x=3) is selected.
    np.testing.assert_allclose(out.data[:, 0, 0, 1], [1.0, -5.0, 2.0], atol=0.0)
    self.assertTrue(np.isnan(out.data[0, 0, 0, 0]))
    self.assertTrue(np.isnan(out.data[0, 0, 1, 0]))
    self.assertTrue(np.isnan(out.data[0, 0, 1, 1]))

  def test_skip_image_load_when_valid_or_masked_and_trim_z(self):
    class CountingVolume(MockVolume):

      def __init__(self, data):
        super().__init__(data)
        self.read_slices = []

      @property
      def asarray(self):
        return self

      def __getitem__(self, key):
        self.read_slices.append(key)
        return super().__getitem__(key)

    class TrackingEstimateMissingFlow(TestEstimateMissingFlow):

      def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mask_boxes = []

      def _build_mask(self, mask_configs, box):
        if mask_configs == self._config.mask_configs:
          self.mask_boxes.append(box)
        return super()._build_mask(mask_configs, box)

    rng = np.random.default_rng(123)
    vol_data = rng.uniform(0.1, 0.9, size=(1, 16, 128, 128)).astype(np.float32)
    dx, dy = 2, -3
    base = rng.uniform(0.1, 0.9, size=(160, 160)).astype(np.float32)
    vol_data[0, 7] = base[16:144, 16:144]
    vol_data[0, 8] = base[16:144, 16:144]
    vol_data[0, 10] = base[16 - dy : 144 - dy, 16 - dx : 144 - dx]

    cfg = flow.EstimateMissingFlow.Config(
        patch_size=16,
        stride=16,
        delta_z=1,
        max_delta_z=3,
        max_attempts=2,
        mask_configs="dummy_mask",
        mask_only_for_patch_selection=False,
        selection_mask_configs=None,
        min_peak_sharpness=0.0,
        min_peak_ratio=0.0,
        max_magnitude=0,
        batch_size=16,
        image_volinfo="dummy_path",
        image_cache_bytes=0,
        mask_cache_bytes=0,
        search_radius=0,
    )
    box = bounding_box.BoundingBox((2, 2, 4), (2, 2, 10))
    mask_none = np.zeros(vol_data.shape[1:], dtype=bool)

    # 1. All-valid input: zero image and mask reads.
    cvol = CountingVolume(vol_data)
    proc = TrackingEstimateMissingFlow(cfg, cvol, mask_data=mask_none)
    valid_in = np.ones((2, 10, 2, 2), dtype=np.float32)
    out_valid = proc.process(subvolume.Subvolume(valid_in, box))
    self.assertEmpty(cvol.read_slices)
    self.assertEmpty(proc.mask_boxes)
    np.testing.assert_array_equal(out_valid.data[:2], valid_in)

    # 2. Exterior masked subvolume (all NaN, mask=True): zero image reads.
    cvol = CountingVolume(vol_data)
    mask_all = np.ones(vol_data.shape[1:], dtype=bool)
    proc_ext = TrackingEstimateMissingFlow(cfg, cvol, mask_data=mask_all)
    nan_in = np.full((2, 10, 2, 2), np.nan, dtype=np.float32)
    out_ext = proc_ext.process(subvolume.Subvolume(nan_in, box))
    self.assertEmpty(cvol.read_slices)
    self.assertTrue(np.all(np.isnan(out_ext.data[:2])))

    # 3. Single unmasked invalid section at abs z=10 (rel z=6), with abs z=4
    # (rel z=0) masked: mask load is pre-trimmed to [1, 11) (excluding valid
    # sections 11..13) and image load is trimmed to [7, 11) (z=10 and
    # delta_z=2,3 -> z=8,7) instead of [1, 14).
    cvol = CountingVolume(vol_data)
    mixed_in = np.zeros((2, 10, 2, 2), dtype=np.float32)
    mixed_in[:, 0, :, :] = np.nan  # abs z=4, masked out below
    mixed_in[:, 6, :, :] = np.nan  # abs z=10, unmasked
    mask_partial = np.zeros(vol_data.shape[1:], dtype=bool)
    mask_partial[4] = True  # mask abs z=4 completely
    proc_trim = TrackingEstimateMissingFlow(cfg, cvol, mask_data=mask_partial)
    out_trim = proc_trim.process(subvolume.Subvolume(mixed_in, box))
    self.assertLen(proc_trim.mask_boxes, 1)
    self.assertEqual(
        (proc_trim.mask_boxes[0].start[2], proc_trim.mask_boxes[0].end[2]),
        (1, 11),
    )
    self.assertLen(cvol.read_slices, 1)
    z_slice = cvol.read_slices[0][1]
    self.assertEqual((z_slice.start, z_slice.stop), (7, 11))
    self.assertTrue(np.all(np.isnan(out_trim.data[:2, 0])))
    np.testing.assert_allclose(out_trim.data[0, 6], -dx, atol=0.5)
    np.testing.assert_allclose(out_trim.data[1, 6], -dy, atol=0.5)
    np.testing.assert_allclose(out_trim.data[2, 6], 2.0)

    # 4. selection_mask_configs excluding all NaNs: zero image and mask reads.
    cvol = CountingVolume(vol_data)
    sel_cfg = dataclasses.replace(cfg, selection_mask_configs="dummy_sel")
    sel_mask_data = np.zeros((16, 4, 4), dtype=bool)
    sel_mask_data[5, :, :] = True  # only valid abs z=5 is selected
    proc_sel = TrackingEstimateMissingFlow(
        sel_cfg, cvol, mask_data=mask_none, selection_mask_data=sel_mask_data
    )
    out_sel = proc_sel.process(subvolume.Subvolume(mixed_in, box))
    self.assertEmpty(cvol.read_slices)
    self.assertEmpty(proc_sel.mask_boxes)
    np.testing.assert_array_equal(out_sel.data[:2], mixed_in)

    # 5. Overlap-Save (max_shift=8) with z_trim_start > 0 and masked delta_z=2
    # lookback (abs z=8 masked): prev_mask_all slicing skips delta_z=2 and
    # falls through to delta_z=3 (abs z=7).
    cvol = CountingVolume(vol_data)
    mask_skip_d2 = mask_partial.copy()
    mask_skip_d2[8] = True  # mask abs z=8 so delta_z=2 is skipped
    os_cfg = dataclasses.replace(cfg, max_shift=8)
    proc_os = TrackingEstimateMissingFlow(
        os_cfg, cvol, mask_data=mask_skip_d2
    )
    out_os = proc_os.process(subvolume.Subvolume(mixed_in, box))
    self.assertLen(cvol.read_slices, 1)
    z_slice_os = cvol.read_slices[0][1]
    self.assertEqual((z_slice_os.start, z_slice_os.stop), (7, 11))
    np.testing.assert_allclose(out_os.data[0, 6], -dx, atol=0.5)
    np.testing.assert_allclose(out_os.data[1, 6], -dy, atol=0.5)
    np.testing.assert_allclose(out_os.data[2, 6], 3.0)


class ReconcileAndFilterFlowsTest(absltest.TestCase):

  def test_multiscale_upsampling_half_point_rounding_and_nan_propagation(self):
    f1x = np.full((3, 3, 24, 24), 2.0, dtype=np.float32)
    f1x[2, ...] = 1.0
    f1x[:, 0, 6:14, 6:14] = np.nan  # hole filled from 4x
    f1x[:, 1, 4:14, 4:14] = np.nan  # overlaps coarse NaN at f4x[:, 1, 2, 2]
    f1x[:, 2, 17:22, 17:22] = np.nan  # overlaps 4x OOB region (> 16)
    f4x = np.full((3, 3, 8, 8), 0.5, dtype=np.float32)  # 0.5 / 0.25 = 2.0 at 1x
    # Distinct per-cell delta_z values so half-point nearest rounding is tested.
    gy4, gx4 = np.mgrid[:8, :8]
    f4x[2, ...] = (1.0 + gx4 + 10.0 * gy4).astype(np.float32)[np.newaxis, ...]
    f4x[:, 1, 2, 2] = np.nan  # coarse NaN -> nearest invalid mask at 1x

    meta_map = {
        "1x": metadata.VolumeMetadata(
            path="1x",
            volume_size=tuples.XYZ(24, 24, 3),
            pixel_size=tuples.XYZ(40.0, 40.0, 30.0),
            bounding_boxes=[
                bounding_box.BoundingBox(start=(0, 0, 0), size=(24, 24, 3))
            ],
            num_channels=3,
            dtype=np.float32,
        ),
        "4x": metadata.VolumeMetadata(
            path="4x",
            volume_size=tuples.XYZ(8, 8, 3),
            pixel_size=tuples.XYZ(160.0, 160.0, 30.0),
            bounding_boxes=[
                bounding_box.BoundingBox(start=(0, 0, 0), size=(8, 8, 3))
            ],
            num_channels=3,
            dtype=np.float32,
        ),
    }
    vol_map = {"1x": MockVolume(f1x), "4x": MockVolume(f4x)}
    rec_cfg = flow.ReconcileAndFilterFlows.Config(
        flow_volinfos=["4x"],
        mask_configs=None,
        min_peak_ratio=0.0,
        min_peak_sharpness=0.0,
        max_magnitude=20.0,
        max_deviation=5.0,
        max_gradient=5.0,
        min_patch_size=4,
        multi_section=True,
        base_delta_z=1,
    )
    proc_rec = TestReconcileAndFilterFlows(rec_cfg, meta_map, vol_map)
    r_box = bounding_box.BoundingBox(start=(2, 2, 0), size=(20, 20, 3))
    proc_rec.set_effective_subvol_and_overlap(r_box.size, proc_rec.overlap())

    rec_out = proc_rec.process(
        subvolume.Subvolume(np.zeros((1, 3, 20, 20), dtype=np.float32), r_box)
    )

    # Hole at 6:14 in volume coords -> 4:12 in cropped output coords should be
    # filled from 4x with (2.0, 2.0) and nearest-neighbor delta_z.
    np.testing.assert_allclose(rec_out.data[:2, 0, 5:11, 5:11], 2.0, atol=1e-4)
    ox = np.arange(8, dtype=np.float64) / 0.25
    oy = np.arange(8, dtype=np.float64) / 0.25
    qy, qx = np.mgrid[: r_box.size[1], : r_box.size[0]]
    rgi_c2 = interpolate.RegularGridInterpolator(
        (oy, ox), f4x[2, 0], method="nearest", bounds_error=False
    )
    expected_c2_hole = rgi_c2((qy + r_box.start[1], qx + r_box.start[0]))
    self.assertGreater(np.unique(expected_c2_hole[4:12, 4:12]).size, 1)
    np.testing.assert_array_equal(
        rec_out.data[2, 0, 4:12, 4:12], expected_c2_hole[4:12, 4:12]
    )
    # Coarse NaN at f4x[:, 1, 2, 2] (1x coords 8 -> cropped coords 6) must
    # propagate as NaN across all 3 channels into the overlapping 1x hole.
    self.assertTrue(np.all(np.isnan(rec_out.data[:, 1, 5:8, 5:8])))
    # Hole overlapping 4x OOB coords [17:22] (-> output [15:20]) must remain
    # NaN across all 3 channels.
    self.assertTrue(np.all(np.isnan(rec_out.data[:, 2, 15:20, 15:20])))


if __name__ == "__main__":
  absltest.main()
