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
"""Flow field estimation from SOFIMA."""

import dataclasses
import gc
import time
from typing import Any, Sequence

from absl import logging
from connectomics.common import beam_utils
from connectomics.common import bounding_box
from connectomics.common import file
from connectomics.common import utils
from connectomics.volume import mask as mask_lib
from connectomics.volume import metadata
from connectomics.volume import subvolume
from connectomics.volume import subvolume_processor
import dataclasses_json
import jax
import jax.numpy as jnp
import numpy as np
from sofima import flow_field
from sofima import flow_utils
from sofima import map_utils


Subvolume = subvolume.Subvolume


def _nearest_1d_indices(
    src: np.ndarray, dst: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
  """Returns nearest-neighbor indices in `src` and OOB mask for 1D `dst`."""
  if src.size >= 2:
    idx = np.clip(np.searchsorted(src, dst, side='right') - 1, 0, src.size - 2)
    frac = (dst - src[idx]) / (src[idx + 1] - src[idx])
    nn = np.where(frac <= 0.5, idx, idx + 1)
  else:
    nn = np.zeros(dst.shape, dtype=np.intp)
  oob = (dst < src[0]) | (dst > src[-1])
  return nn, oob


class EstimateFlow(subvolume_processor.SubvolumeProcessor):
  """Estimates section-to-section optical flow.

  The flow f(z) for the 'current section' at 'z' always defines how the points
  at 'z' should be moved in order to match points in the 'reference section'
  at 'z - Δz', i.e.:

       p(z) + f(z) <-> p(z - Δz)

       z - Δz   -----.---   reference
                     ^
                    / f(z)  flow vector
                  /
            z   -.-------   current

  Δz > 0 indicates an earlier reference section (forward flow), whereas
  Δz < 0 indicates a later reference section (backward flow).

  The output data is organized so that the flow value estimated for the patch
  centered at 'x' is stored at 'x' // patch_size.
  """

  @dataclasses.dataclass(eq=True)
  class Config(utils.NPDataClassJsonMixin):
    """Configuration for EstimateFlow.

    Attributes:
      patch_size: Patch size in pixels, divisible by 'stride'
      stride: XY stride size in pixels
      z_stride: Z stride size in pixels (Δz)
      fixed_current: Whether to compute flow against a fixed current section
        (first/last section of the subvolume for negative/positive z_stride
        respectively); this is useful for coming-in regions.
      mask_configs: mask.MaskConfigs specifying a mask to exclude some voxels
        from the flow calculation; this mask should have the same resolution and
        geometry as the input data volume.
      mask_only_for_patch_selection: Whether to only use mask to decide for
        which patch pairs to compute flow.
      selection_mask_configs: MaskConfigs in text format specifying a mask the
        positive entries of which indicate locations for which flow should be
        computed; this mask should have the same resolution and geometry as the
        output flow volume.
      batch_size: Max number of patches to process in parallel.
      max_shift: Optional max shift magnitude in pixels along each axis; enables
        Overlap-Save cross-correlation and multi-Z tile batching.
      use_multi_device: Whether to shard macro-tiles across all local JAX
        devices when max_shift is set.
    """

    patch_size: int
    stride: int
    z_stride: int
    fixed_current: bool
    mask_configs: str | mask_lib.MaskConfigs | None
    mask_only_for_patch_selection: bool
    selection_mask_configs: str | mask_lib.MaskConfigs | None
    batch_size: int
    max_shift: int | None = None
    use_multi_device: bool = False

  _config: Config

  def __init__(self, config: Config, input_volinfo_or_ts_spec=None):
    """Constructor.

    Args:
      config: Parameters for EstimateFlow
      input_volinfo_or_ts_spec: unused
    """

    del input_volinfo_or_ts_spec
    self._config = config
    assert config.patch_size % config.stride == 0

    if config.mask_configs:
      if isinstance(config.mask_configs, str):
        config.mask_configs = self._get_mask_configs(config.mask_configs)

    if config.selection_mask_configs:
      if isinstance(config.selection_mask_configs, str):
        config.selection_mask_configs = self._get_mask_configs(
            config.selection_mask_configs
        )

  def _build_mask(
      self,
      mask_configs: mask_lib.MaskConfigs,
      box: bounding_box.BoundingBoxBase,
  ) -> Any:
    raise NotImplementedError(
        'This function needs to be defined in a subclass.'
    )

  def output_type(self, input_type):
    return np.float32

  def subvolume_size(self):
    size = self._config.patch_size * 8
    return subvolume_processor.SuggestedXyz(size, size, 16)

  def context(self):
    pre = self._config.patch_size // 2
    post = self._config.patch_size - pre
    if self._config.fixed_current:
      if self._config.z_stride > 0:
        return (pre, pre, 0), (post, post, self._config.z_stride)
      else:
        return (pre, pre, -self._config.z_stride), (post, post, 0)
    else:
      if self._config.z_stride > 0:
        return (pre, pre, self._config.z_stride), (post, post, 0)
      else:
        return (pre, pre, 0), (post, post, -self._config.z_stride)

  def num_channels(self, input_channels):
    del input_channels
    return (
        flow_field.JAXMaskedXCorrWithStatsCalculator.non_spatial_flow_channels
        + 2
    )

  def pixelsize(self, psize):
    psize = psize.copy().astype(np.float32)
    psize[:2] *= self._config.stride
    return psize

  def process(self, subvol: Subvolume) -> Subvolume:
    box = subvol.bbox
    input_ndarray = subvol.data
    beam_utils.counter(self.namespace, 'subvolumes-started').inc()

    assert input_ndarray.shape[0], 'Input volume should have 1 channel.'
    image = input_ndarray[0, ...]
    sel_mask = mask = None

    with beam_utils.timer_counter(self.namespace, 'build-mask'):
      if self._config.mask_configs:
        mask = self._build_mask(self._config.mask_configs, box)

      if self._config.selection_mask_configs:
        sel_box = box.scale(
            [1.0 / self._config.stride, 1.0 / self._config.stride, 1]
        )
        sel_mask = self._build_mask(
            self._config.selection_mask_configs, sel_box
        )

    with beam_utils.timer_counter(self.namespace, 'flow'):
      mfc = flow_field.JAXMaskedXCorrWithStatsCalculator(
          max_shift=self._config.max_shift,
          use_multi_device=self._config.use_multi_device,
      )
      if self._config.fixed_current:
        if self._config.z_stride > 0:
          z_curr = image.shape[0] - 1
          z_pairs = [
              (z_prev, z_curr) for z_prev in range(0, image.shape[0] - 1)
          ]
        else:
          z_curr = 0
          z_pairs = [(z_prev, z_curr) for z_prev in range(1, image.shape[0])]
      else:
        if self._config.z_stride > 0:
          rng = range(0, image.shape[0] - self._config.z_stride)
        else:
          rng = range(-self._config.z_stride, image.shape[0])
        z_pairs = [(z, z + self._config.z_stride) for z in rng]

      sel_masks = (
          [sel_mask[zc, ...] for _, zc in z_pairs]
          if sel_mask is not None
          else None
      )
      ret_czyx = np.asarray(
          mfc.flow_field_z_stack(
              image,
              z_pairs,
              self._config.patch_size,
              self._config.stride,
              mask_stack=mask,
              mask_only_for_patch_selection=(
                  self._config.mask_only_for_patch_selection
              ),
              selection_masks=sel_masks,
              batch_size=self._config.batch_size,
          )
      )

    # Output starts at:
    #   Δz > 0: box.start.z + Δz
    #   Δz < 0: box.start.z
    out_box = self.crop_box(box)
    out_box = bounding_box.BoundingBox(
        start=out_box.start // [self._config.stride, self._config.stride, 1],  # pyrefly: ignore[bad-argument-type]
        size=[ret_czyx.shape[-1], ret_czyx.shape[-2], out_box.size[2]],
    )
    if ret_czyx.shape[1] != out_box.size[2]:
      raise ValueError(f'ret:{ret_czyx.shape} vs out:{out_box.size}')

    beam_utils.counter(self.namespace, 'subvolumes-done').inc()
    return Subvolume(ret_czyx, out_box)

  # Because mfc.flow_field does not take into account the standard subvolume
  # processor overlap schemes - the latter knows nothing about the internal
  # stride count, so cannot take it into account when calculating overlap - we
  # need to adjust the calculations manually to avoid duplicating output data
  # which can potentially cause write contention. We must modify `overlap` and
  # `expected_output_box` to take this into account.
  def overlap(self) -> subvolume_processor.TupleOrSuggestedXyz:
    overlap = super(EstimateFlow, self).overlap()
    return (
        overlap[0] - self._config.stride,
        overlap[1] - self._config.stride,
        overlap[2],
    )

  def expected_output_box(
      self, box: bounding_box.BoundingBoxBase
  ) -> bounding_box.BoundingBoxBase:

    scale_factor = 1 / self.pixelsize(np.repeat(1, len(box.size)))
    cropped_box = self.crop_box(box)
    scaled_box = cropped_box.scale(list(scale_factor))
    start = scaled_box.start
    size = scaled_box.size
    size[:2] = (
        np.array(self.subvolume_size()[:2])
        - self._config.patch_size
        + self._config.stride
    ) // self._config.stride
    return bounding_box.BoundingBox(start, size)  # pyrefly: ignore[bad-argument-type]


# TODO(blakely): Remove references to volinfos in favor of metadata
class ReconcileAndFilterFlows(subvolume_processor.SubvolumeProcessor):
  """Filters 4-channel or 3-channel flow volumes.

  The input flow volume(s) (generated by EstimateFlow) are filtered to
  only retain 'valid' entries fulfilling local consistency and estimation
  confidence criteria. If additional (lower-resolution) flow estimates
  are provided via 'flow_volinfos', they are used to fill any flow
  entries considered 'invalid' after filtering the higher resolution
  results.
  """

  crop_at_borders = False

  @dataclasses.dataclass(eq=True)
  class Config(utils.NPDataClassJsonMixin):
    """Configuration for ReconcileAndFilterFlows.

    Attributes:
      flow_volinfos: List or comma-separated string of volinfo paths, sorted in
        ascending order of voxel size; a path can optionally be followed by
        ':scale', which defines a divisor to apply to the corresponding flow
        field. If the divisor is not specified, its value is inferred from the
        pixel size ratio between the given flow field and the first flow field
        on the list.
      mask_configs: MaskConfigs proto in text format; masked voxels will be set
        to nan (in both channels)
      min_peak_ratio: See flow_utils.clean_flow.
      min_peak_sharpness: See flow_utils.clean_flow.
      max_magnitude: See flow_utils.clean_flow.
      max_deviation: See flow_utils.clean_flow.
      max_gradient: See flow_utils.clean_flow.
      min_patch_size: See flow_utils.clean_flow.
      multi_section: If generating a multi-section volume, the value of the 3rd
        channel to initialize the output flow with
      base_delta_z: If generating a multi-section volume, the value of the 3rd
        channel to initialize the output flow with
    """

    flow_volinfos: Sequence[str] | str | None
    mask_configs: str | mask_lib.MaskConfigs | None
    min_peak_ratio: float
    min_peak_sharpness: float
    max_magnitude: float
    max_deviation: float
    max_gradient: float
    min_patch_size: int
    multi_section: bool
    base_delta_z: int

  _config: Config
  _metadata: list[metadata.VolumeMetadata]
  _scales: list[float | None]

  def __init__(
      self,
      config: Config,
      input_path_or_metadata: (
          file.PathLike | metadata.VolumeMetadata | None
      ) = None,
  ):
    """Constructor.

    Args:
      config: Parameters for ReconcileAndFilterFlows
      input_path_or_metadata: input volume with a voxel size equal or smaller
        than the first volume in the flow_volinfos list
    """
    self._config = config
    self._metadata: list[metadata.VolumeMetadata] = []
    self._scales: list[float | None] = []

    if input_path_or_metadata is not None:
      meta = input_path_or_metadata
      if not isinstance(meta, metadata.VolumeMetadata):
        meta = self._get_metadata(meta)
      self._scales.append(None)
      self._metadata.append(meta)
    if isinstance(config.flow_volinfos, str):
      config.flow_volinfos = config.flow_volinfos.split(',')

    if config.flow_volinfos is None:
      config.flow_volinfos = []
    for path in config.flow_volinfos:
      path, _, scale = path.partition(':')
      if scale:
        scale = float(scale)
      else:
        scale = None

      self._scales.append(scale)
      self._metadata.append(self._get_metadata(path))

    # Ensure that the volumes are correctly sorted.
    for a, b in zip(self._metadata, self._metadata[1:]):
      assert a.pixel_size.x <= b.pixel_size.x
      assert a.pixel_size.y <= b.pixel_size.y
      assert a.pixel_size.x / b.pixel_size.x == a.pixel_size.y / b.pixel_size.y
      assert a.pixel_size.z == b.pixel_size.z

    if config.mask_configs:
      if isinstance(config.mask_configs, str):
        config.mask_configs = self._get_mask_configs(config.mask_configs)

  def num_channels(self, input_channels=0):
    del input_channels
    return 2 if not self._config.multi_section else 3

  def process(self, subvol: Subvolume) -> Subvolume:
    box = subvol.bbox
    if self._config.mask_configs:
      mask = self._build_mask(self._config.mask_configs, box)
    else:
      mask = None

    # Points in image space at which the base (highest resolution) flow
    # is defined. Pixel values are assumed to correspond to the middle
    # point of the pixel.
    qx_1d = np.arange(box.size[0], dtype=np.float64) + box.start[0]
    qy_1d = np.arange(box.size[1], dtype=np.float64) + box.start[1]

    flows = []
    volumes = [self._open_volume(v.path) for v in self._metadata]

    for i, (vol, mag_scale) in enumerate(zip(volumes, self._scales)):
      if i > 0:
        scale = self._metadata[0].pixel_size.x / self._metadata[i].pixel_size.x
        assert scale <= 1.0
        read_box = box.scale((scale, scale, 1))
        if scale < 1:
          read_box = read_box.adjusted_by(
              start=-self._context[0], end=self._context[1]  # pyrefly: ignore[bad-argument-type]
          )
        read_box = vol.clip_box_to_volume(read_box)
        assert read_box is not None
      else:
        scale = 1
        read_box = box

      with beam_utils.timer_counter(
          'reconcile-flows', 'time-volstore-load-%d' % i
      ):
        flow = vol[read_box.to_slice4d()]

      with beam_utils.timer_counter('reconcile-flows', 'time-clean-%d' % i):
        flow = np.asarray(
            flow_utils.clean_flow_jax(
                flow,
                self._config.min_peak_ratio,
                self._config.min_peak_sharpness,
                self._config.max_magnitude,
                self._config.max_deviation,
            )
        )

      if i == 0 or scale == 1:
        if self._config.multi_section and flow.shape[0] != 3:
          shape = np.array(flow.shape)
          shape[0] = 3
          nflow = np.full(shape, np.nan, dtype=flow.dtype)
          nflow[:2, ...] = flow[:2, ...]
          nflow[2, ...][np.isfinite(nflow[0, ...])] = self._config.base_delta_z
          flow = nflow

        flows.append(flow)
        continue

      # Upsample flow to the base resolution.
      hires_flow = np.zeros_like(flows[0])

      ox = (
          np.arange(read_box.size[0], dtype=np.float64) + read_box.start[0]
      ) / scale
      oy = (
          np.arange(read_box.size[1], dtype=np.float64) + read_box.start[1]
      ) / scale

      if mag_scale is None:
        mag_scale = scale

      with beam_utils.timer_counter('reconcile-flows', 'time-upsample-%d' % i):
        kx_nn, oob_x = _nearest_1d_indices(ox, qx_1d)
        ky_nn, oob_y = _nearest_1d_indices(oy, qy_1d)
        oob = oob_y[:, np.newaxis] | oob_x[np.newaxis, :]
        has_oob = bool(np.any(oob))

        # We want to upsample the spatial components of the flow with
        # at least linear interpolation. Doing so with RegularGridInterpolator
        # in the presence of invalid entries (NaN) will cause the invalid
        # regions to grow beyond what 'nearest' upsampling would generate.
        # To avoid this, we use a resampling scheme with interpolation and
        # mask out invalid entries as if the field was resampled in
        # the 'nearest' interpolation mode.
        invalid_mask = np.isnan(flow[0, :, ...][:, ky_nn, :][:, :, kx_nn])
        if has_oob:
          invalid_mask |= oob[np.newaxis, ...]

        resampled = map_utils.resample_map(
            flow[:2, ...], read_box, box, 1 / scale, 1
        )
        hires_flow[:2, ...] = resampled / mag_scale
        hires_flow[0, ...][invalid_mask] = np.nan
        hires_flow[1, ...][invalid_mask] = np.nan

        for c in range(2, self.num_channels()):
          vals_c = flow[c, :, ...][:, ky_nn, :][:, :, kx_nn].astype(
              np.float32, copy=True
          )
          if has_oob:
            vals_c[:, oob] = np.nan
          hires_flow[c, ...] = vals_c

      if mask is not None:
        flow_utils.apply_mask(hires_flow, mask)
      flows.append(hires_flow)

    ret = flow_utils.reconcile_flows(
        flows,
        self._config.max_gradient,
        self._config.max_deviation,
        self._config.min_patch_size,
    )
    return self.crop_box_and_data(box, ret)


class EstimateMissingFlow(subvolume_processor.SubvolumeProcessor):
  """Estimates a multi-section flow field.

  Takes an existing single-section (2-channel) flow volume as input,
  and tries to compute flow vectors which are invalid in the input (NaNs).
  """

  allows_direct_chunks = False

  @dataclasses.dataclass(frozen=True)
  class Config(dataclasses_json.DataClassJsonMixin):
    """Configuration for EstimateMissingFlow.

    Attributes:
      patch_size: Patch size in pixels, divisible by 'stride'
      stride: XY stride size in pixels
      delta_z: Z stride size in pixels (Δz) for the input volume
      max_delta_z: Maximum Z stride with which try to estimate missing flow
        vectors
      max_attempts: Maximum number of attempts to estimate a flow vector for an
        unmasked location
      mask_configs: MaskConfigs proto in text format specifying a mask to
        exclude some voxels from the flow calculation
      mask_only_for_patch_selection: Whether to only use mask to decide for
        which patch pairs to compute flow
      selection_mask_configs: MaskConfigs in text format specifying a mask the
        positive entries of which indicate locations for which flow should be
        computed; this mask should have the same resolution and geometry as the
        output flow volume
      min_peak_ratio: Quality threshold for acceptance of newly estimated flow
        vectors; see flow_utils.clean_flow
      min_peak_sharpness: Quality threshold for acceptance of newly estimated
        flow vectors; see flow_utils.clean_flow
      max_magnitude: Maximum magnitude of a flow vector; see
        flow_utils.clean_flow
      batch_size: Max number of patches to process in parallel
      image_volinfo: Path to the VolumeInfo descriptor of the image volume
      image_cache_bytes: Number of bytes to use for the in-memory image cache;
        this should ideally be large enough so that no chunks are loaded more
        than once when processing a subvolume
      mask_cache_bytes: Number of bytes to use for the in-memory mask cache
      search_radius: Additional radius to extend patch_size by in every
        direction when extracting data for the 'previous' section
      max_shift: Optional max shift magnitude in pixels along each axis; enables
        Overlap-Save cross-correlation (ignored when search_radius > 0)
      use_multi_device: Whether to shard macro-tiles across all local JAX
        devices when max_shift is set (ignored when search_radius > 0)
    """

    patch_size: int
    stride: int
    delta_z: int
    max_delta_z: int
    max_attempts: int
    mask_configs: str | mask_lib.MaskConfigs | None
    mask_only_for_patch_selection: bool
    selection_mask_configs: str | mask_lib.MaskConfigs | None
    min_peak_ratio: float
    min_peak_sharpness: float
    max_magnitude: int
    batch_size: int
    image_volinfo: str | None
    image_cache_bytes: int
    mask_cache_bytes: int
    search_radius: int
    max_shift: int | None = None
    use_multi_device: bool = False

  _config: Config

  def __init__(
      self,
      config: Config,
      input_volinfo_or_ts_spec=None,
  ):
    """Constructor.

    Args:
      config: Parameters for EstimateMissingFlow
      input_volinfo_or_ts_spec: unused
    """
    del input_volinfo_or_ts_spec

    if config.patch_size % config.stride != 0:
      raise ValueError(
          f'patch_size {config.patch_size} not a multiple of stride'
          f' {config.stride}'
      )

    self._search_patch_size = config.patch_size + config.search_radius * 2
    if self._search_patch_size % config.stride != 0:
      raise ValueError(
          f'search_patch_size {self._search_patch_size} not a multiple of'
          f' stride {config.stride}'
      )

    if config.mask_configs and isinstance(config.mask_configs, str):
      config = dataclasses.replace(
          config, mask_configs=self._get_mask_configs(config.mask_configs)
      )

    if config.selection_mask_configs and isinstance(
        config.selection_mask_configs, str
    ):
      config = dataclasses.replace(
          config,
          selection_mask_configs=self._get_mask_configs(
              config.selection_mask_configs
          ),
      )

    self._config = config
    logging.info('EstimateMissingFlow running with config: %r', config)

  def _build_mask(
      self,
      mask_configs: mask_lib.MaskConfigs,
      # TODO(blakely): Switch to BoundingBox after move to 3p.
      box: bounding_box.BoundingBoxBase,
  ) -> Any:
    """Returns a CZYX-shaped ndarray-like object."""
    raise NotImplementedError(
        'This function needs to be defined in a subclass.'
    )

  def num_channels(self, input_channels):
    """Returns the number of channels in the output volume.

    Args:
      input_channels: The number of channels in the input volume.

    Returned channels are `flow_x, flow_y, lookback_z`. The latter represents
    how far back in the stack the processor had to look to find a valid flow
    calculation.
    """
    del input_channels
    return 3

  def _estimate_batch_flows(
      self,
      mfc: flow_field.JAXMaskedXCorrWithStatsCalculator,
      img_src: np.ndarray | jax.Array,
      mask_src: np.ndarray | jax.Array | None,
      z_pairs: list[tuple[int, int]],
      pair_sel_masks: list[np.ndarray],
      curr_slice: tuple[slice, slice],
      same_xy: bool,
  ) -> jax.Array:
    """Computes a `[C, len(z_pairs), sy, sx]` device flow tensor for a batch."""
    if same_xy:
      return jnp.asarray(
          mfc.flow_field_z_stack(
              img_src,
              z_pairs,
              self._config.patch_size,
              self._config.stride,
              mask_stack=mask_src,
              mask_only_for_patch_selection=(
                  self._config.mask_only_for_patch_selection
              ),
              selection_masks=pair_sel_masks,
              batch_size=self._config.batch_size,
              return_jax_array=True,
          )
      )
    pair_flows = []
    for (zp, zc), p_mask in zip(z_pairs, pair_sel_masks):
      prev_m = None if mask_src is None else mask_src[zp]
      curr_m = (
          None
          if mask_src is None
          else mask_src[zc, curr_slice[0], curr_slice[1]]
      )
      pair_flows.append(
          jnp.asarray(
              mfc.flow_field(
                  img_src[zp],
                  img_src[zc, curr_slice[0], curr_slice[1]],
                  self._search_patch_size,
                  self._config.stride,
                  prev_m,
                  curr_m,
                  mask_only_for_patch_selection=(
                      self._config.mask_only_for_patch_selection
                  ),
                  selection_mask=p_mask,
                  batch_size=self._config.batch_size,
                  post_patch_size=self._config.patch_size,
                  return_jax_array=True,
              )
          )
      )
    sharding = pair_flows[0].sharding
    return jnp.stack(
        [jax.device_put(f, sharding) for f in pair_flows], axis=1
    )

  _COUNTER_NAMESPACE = 'estimate-missing-flow'
  _MAX_DEV_BYTES = 2 * 1024**3

  def _clip_to_valid_context(
      self,
      subvol: Subvolume,
      image_volume: Any,
  ) -> tuple[
      bounding_box.BoundingBox,
      np.ndarray,
      bounding_box.BoundingBox,
  ] | None:
    """Clips flow subvolume to entries with full XY image context."""
    box = subvol.bbox
    input_ndarray = subvol.data
    stride = self._config.stride
    # Bounding box identifying the region of the image for which the input
    # flow was computed.
    full_image_box = bounding_box.BoundingBox(
        start=(
            box.start[0] * stride - self._search_patch_size // 2,
            box.start[1] * stride - self._search_patch_size // 2,
            box.start[2],
        ),
        size=(
            (box.size[0] - 1) * stride + self._search_patch_size,
            (box.size[1] - 1) * stride + self._search_patch_size,
            1,
        ),
    )
    prev_image_box = image_volume.clip_box_to_volume(full_image_box)
    assert prev_image_box is not None

    # Nothing to do if we don't have sufficient image context for any
    # flow field entries.
    if np.any(prev_image_box.size[:2] <= self._search_patch_size):
      return None

    # Do not process flow field entries for which we do not have sufficient
    # image context.
    offset = prev_image_box.translate(-full_image_box.start).start // stride
    out_box = box.adjusted_by(start=offset)
    input_ndarray = input_ndarray[:, :, offset[1] :, offset[0] :]

    # ceil_div
    offset = -((prev_image_box.end - full_image_box.end) // stride)
    out_box = out_box.adjusted_by(end=-offset)
    input_ndarray = input_ndarray[:, :, : out_box.size[1], : out_box.size[0]]
    return out_box, input_ndarray, prev_image_box

  def _compute_load_geometry(
      self,
      image_volume: Any,
      out_box: bounding_box.BoundingBox,
      prev_image_box: bounding_box.BoundingBox,
      has_invalid: np.ndarray,
  ) -> tuple[range, bounding_box.BoundingBox, tuple[slice, slice]]:
    """Computes search deltas, Z-pretrimmed load box, and curr XY slice."""
    stride = self._config.stride
    patch_size = self._config.patch_size
    curr_image_box = bounding_box.BoundingBox(
        start=(
            out_box.start[0] * stride - patch_size // 2,
            out_box.start[1] * stride - patch_size // 2,
            out_box.start[2],
        ),
        size=(
            (out_box.size[0] - 1) * stride + patch_size,
            (out_box.size[1] - 1) * stride + patch_size,
            has_invalid.shape[0],
        ),
    )
    curr_image_box = image_volume.clip_box_to_volume(curr_image_box)
    assert curr_image_box is not None

    invalid_z = np.flatnonzero(has_invalid)
    min_inv_z = out_box.start[2] + int(invalid_z[0])
    max_inv_end_z = out_box.start[2] + int(invalid_z[-1]) + 1
    if self._config.delta_z > 0:
      search_deltas = range(
          self._config.delta_z + 1, self._config.max_delta_z + 1
      )
      load_start_z = min_inv_z - self._config.max_delta_z
      load_end_z = max_inv_end_z
    else:
      search_deltas = range(
          self._config.delta_z - 1, self._config.max_delta_z - 1, -1
      )
      load_start_z = min_inv_z
      # max_delta_z is negative.
      load_end_z = max_inv_end_z - self._config.max_delta_z

    load_box = bounding_box.BoundingBox(
        start=(
            prev_image_box.start[0],
            prev_image_box.start[1],
            load_start_z,
        ),
        size=(
            prev_image_box.size[0],
            prev_image_box.size[1],
            load_end_z - load_start_z,
        ),
    )
    load_box = image_volume.clip_box_to_volume(load_box)
    assert load_box is not None

    # The 'curr' image is a subset of the loaded stack, centered within the
    # 'prev' image (which includes the search radius).
    curr_rel_start = curr_image_box.start - load_box.start
    curr_slice = (
        slice(curr_rel_start[1], curr_rel_start[1] + curr_image_box.size[1]),
        slice(curr_rel_start[0], curr_rel_start[0] + curr_image_box.size[0]),
    )
    return search_deltas, load_box, curr_slice

  def _select_active_sections(
      self,
      ret: np.ndarray,
      out_box: bounding_box.BoundingBox,
      load_box: bounding_box.BoundingBox,
      curr_slice: tuple[slice, slice],
      has_invalid: np.ndarray,
      sel_mask: np.ndarray | None,
      search_deltas: range,
  ) -> tuple[
      list[tuple[int, int, np.ndarray, np.ndarray]],
      bounding_box.BoundingBox,
      np.ndarray | None,
      np.ndarray | None,
  ]:
    """Loads masks, selects active sections, and trims load_box along Z."""
    full_mask = None
    curr_mask_all = None
    prev_mask_all = None
    if self._config.mask_configs:
      full_mask = self._build_mask(self._config.mask_configs, load_box)
      logging.info('Loaded mask: %r', full_mask.shape)
      curr_mask_all = np.all(
          full_mask[:, curr_slice[0], curr_slice[1]], axis=(1, 2)
      )
      prev_mask_all = np.all(full_mask, axis=(1, 2))

    # Per-section mutable state: (z, curr_z_idx, attempts, mask).
    active_sections: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    needed_mask_z: list[int] = []
    for z in range(has_invalid.shape[0]):
      if not has_invalid[z]:
        beam_utils.counter(
            self._COUNTER_NAMESPACE, 'sections-already-valid'
        ).inc()
        continue
      curr_z_idx = (out_box.start[2] + z) - load_box.start[2]
      assert 0 <= curr_z_idx < load_box.size[2]
      if curr_mask_all is not None and curr_mask_all[curr_z_idx]:
        beam_utils.counter(self._COUNTER_NAMESPACE, 'sections-masked').inc()
        continue
      mask_z = ~np.isfinite(ret[0, z, ...])
      if sel_mask is not None:
        mask_z &= sel_mask[z, ...]
      if not np.any(mask_z):
        continue
      z_needed = [
          curr_z_idx - dz
          for dz in search_deltas
          if 0 <= curr_z_idx - dz < load_box.size[2]
          and (prev_mask_all is None or not prev_mask_all[curr_z_idx - dz])
      ]
      if not z_needed:
        continue
      active_sections.append(
          (z, curr_z_idx, np.zeros(ret.shape[2:], dtype=int), mask_z)
      )
      needed_mask_z.append(curr_z_idx)
      needed_mask_z.extend(z_needed)

    if not active_sections:
      return [], load_box, None, None

    z_trim_start = min(needed_mask_z)
    z_trim_end = max(needed_mask_z) + 1
    if z_trim_start > 0 or z_trim_end < load_box.size[2]:
      load_box = load_box.adjusted_by(
          start=(0, 0, z_trim_start),
          end=(0, 0, z_trim_end - load_box.size[2]),
      )
      if full_mask is not None:
        full_mask = full_mask[z_trim_start:z_trim_end]
      if prev_mask_all is not None:
        prev_mask_all = prev_mask_all[z_trim_start:z_trim_end]
      if z_trim_start > 0:
        active_sections = [
            (z, curr_z_idx - z_trim_start, attempts_z, mask_z)
            for z, curr_z_idx, attempts_z, mask_z in active_sections
        ]
    return active_sections, load_box, full_mask, prev_mask_all

  def _fill_delta_z(
      self,
      mfc: flow_field.JAXMaskedXCorrWithStatsCalculator,
      img_src: np.ndarray | jax.Array,
      mask_src: np.ndarray | jax.Array | None,
      prev_mask_all: np.ndarray | None,
      active_sections: list[tuple[int, int, np.ndarray, np.ndarray]],
      delta_z: int,
      curr_slice: tuple[slice, slice],
      same_xy: bool,
      ret: np.ndarray,
  ) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
    """Estimates and applies missing flows for one lookback delta_z."""
    num_z = img_src.shape[0]
    next_active = []
    batch_sections = []
    z_pairs: list[tuple[int, int]] = []
    pair_sel_masks: list[np.ndarray] = []

    for sec in active_sections:
      z, curr_z_idx, attempts_z, mask_z = sec
      prev_z_idx = curr_z_idx - delta_z
      if prev_z_idx < 0 or prev_z_idx >= num_z:
        continue
      if prev_mask_all is not None and prev_mask_all[prev_z_idx]:
        next_active.append(sec)
        continue
      # Limit estimation attempts per voxel (counted when both sides valid).
      mask_z &= attempts_z <= self._config.max_attempts
      if not np.any(mask_z):
        continue
      next_active.append(sec)
      batch_sections.append(sec)
      z_pairs.append((prev_z_idx, curr_z_idx))
      pair_sel_masks.append(mask_z)

    if not z_pairs:
      return next_active

    t_start = time.time()
    logging.info(
        'Trying delta_z=%d across %d active sections (%d points)',
        delta_z,
        len(z_pairs),
        sum(int(np.sum(m)) for m in pair_sel_masks),
    )
    flows_dev = self._estimate_batch_flows(
        mfc,
        img_src,
        mask_src,
        z_pairs,
        pair_sel_masks,
        curr_slice,
        same_xy,
    )
    t3 = time.time()
    valid_dev = jnp.isfinite(flows_dev[0, ...])
    cleaned_dev = flow_utils.clean_flow_jax(
        flows_dev,
        self._config.min_peak_ratio,
        self._config.min_peak_sharpness,
        float(self._config.max_magnitude),
        max_deviation=0.0,
    )
    valid_batch, cleaned_batch = jax.device_get((valid_dev, cleaned_dev))
    t4 = time.time()

    sy, sx = cleaned_batch.shape[2:]
    total_updated = 0
    for pair_i, (z, _, attempts_z, mask_z) in enumerate(batch_sections):
      valid_i = valid_batch[pair_i]
      attempts_z[: valid_i.shape[0], : valid_i.shape[1]][valid_i] += 1
      to_update = mask_z[:sy, :sx] & np.isfinite(
          cleaned_batch[0, pair_i, ...]
      )
      mask_z[:sy, :sx][to_update] = False
      total_updated += int(np.sum(to_update))
      ret[:2, z, :sy, :sx][:, to_update] = cleaned_batch[:2, pair_i, :][
          :, to_update
      ]
      ret[2, z, :sy, :sx][to_update] = delta_z
    beam_utils.counter(
        self._COUNTER_NAMESPACE, f'sections-filled-delta{delta_z}'
    ).inc(total_updated)
    t5 = time.time()
    logging.info(
        'delta_z=%d timings: flow:%.2f  clean:%.2f  update:%.2f'
        ' (updated=%d)',
        delta_z,
        t3 - t_start,
        t4 - t3,
        t5 - t4,
        total_updated,
    )
    return next_active

  def _maybe_to_device(self, arr: np.ndarray) -> np.ndarray | jax.Array:
    if arr.nbytes <= self._MAX_DEV_BYTES:
      return jnp.asarray(arr)
    return arr

  def process(self, subvol: Subvolume) -> Subvolume:
    beam_utils.counter(self._COUNTER_NAMESPACE, 'subvolumes-started').inc()
    image_volume = self._open_volume(self._config.image_volinfo)

    clipped = self._clip_to_valid_context(subvol, image_volume)
    if clipped is None:
      return subvol
    out_box, input_ndarray, prev_image_box = clipped

    # The input flow forms the initial state of the output. We will try
    # to fill-in any invalid (NaN) pixels by computing flow against
    # earlier sections.
    ret = np.zeros([3] + list(out_box.size[::-1]))
    ret[:2, ...] = input_ndarray
    ret[2, ...] = self._config.delta_z

    invalid = np.isnan(input_ndarray[0, ...])
    has_invalid = np.any(invalid, axis=(1, 2))
    if not np.any(has_invalid):
      beam_utils.counter(
          self._COUNTER_NAMESPACE, 'sections-already-valid'
      ).inc(invalid.shape[0])
      return Subvolume(ret, out_box)

    sel_mask = None
    if self._config.selection_mask_configs:
      sel_mask = self._build_mask(self._config.selection_mask_configs, out_box)
      if not np.any(sel_mask & invalid):
        beam_utils.counter(
            self._COUNTER_NAMESPACE, 'sections-already-valid'
        ).inc(int(np.sum(~has_invalid)))
        return Subvolume(ret, out_box)

    search_deltas, load_box, curr_slice = self._compute_load_geometry(
        image_volume, out_box, prev_image_box, has_invalid
    )
    active_sections, load_box, full_mask, prev_mask_all = (
        self._select_active_sections(
            ret,
            out_box,
            load_box,
            curr_slice,
            has_invalid,
            sel_mask,
            search_deltas,
        )
    )
    if not active_sections:
      return Subvolume(ret, out_box)

    mfc = flow_field.JAXMaskedXCorrWithStatsCalculator(
        max_shift=self._config.max_shift,
        use_multi_device=self._config.use_multi_device,
    )
    logging.info('Loading image data: %r', load_box)
    full_image_stack = image_volume.asarray[load_box.to_slice4d()][0, ...]
    img_src = self._maybe_to_device(full_image_stack)
    mask_src = None if full_mask is None else self._maybe_to_device(full_mask)
    same_xy = self._config.search_radius == 0 and curr_slice == (
        slice(0, load_box.size[1]),
        slice(0, load_box.size[0]),
    )

    for delta_z in search_deltas:
      active_sections = self._fill_delta_z(
          mfc,
          img_src,
          mask_src,
          prev_mask_all,
          active_sections,
          delta_z,
          curr_slice,
          same_xy,
          ret,
      )
      if not active_sections:
        break

    del img_src
    del mask_src
    del full_image_stack
    del full_mask
    gc.collect()

    return Subvolume(ret, out_box)
