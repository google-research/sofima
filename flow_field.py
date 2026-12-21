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
"""Utilities for calculating flow-fields over images.

The flow fields have single pixel precision (i.e. the calculated
flow vectors have integer components).
"""

import collections
from collections.abc import Callable, Iterator, Sequence
import dataclasses
import functools
import itertools
from typing import Any, TypeVar

from absl import logging
from connectomics.common import geom_utils
import jax
import jax.numpy as jnp
import numpy as np
import scipy.fftpack
from sofima import _overlap_save

Array = np.ndarray | jnp.ndarray
T = TypeVar('T')

_batched_peaks = _overlap_save.batched_peaks
_infer_backend = _overlap_save.infer_backend


def masked_xcorr(
    prev: Array,
    curr: Array,
    prev_mask: Array | None = None,
    curr_mask: Array | None = None,
    use_jax: bool = False,
    dim: int = 2,
) -> Array:
  """Computes cross-correlation between two masked images.

  Correlation is computed over the last 'dim' dimensions. The remaining
  dimensions, if any, are treated as batch.

  Args:
    prev: 1st image to cross-correlate
    curr: 2nd image to cross-correlate
    prev_mask: optional mask indicating invalid pixels in the 1st image
    curr_mask: optional mask indicating invalid pixels in the 2nd image
    use_jax: whether to use JAX for the computations
    dim: number of spatial dimensions in the images and masks (last N axes)

  Returns:
    cross-correlation data between the two inputs (same spatial dimensionality
    as the inputs)

  The implementation follows the method described in:
    D. Padfield, Masked Object Registration in the Fourier Domain,
    http://dx.doi.org/10.1109/TIP.2011.2181402
  """
  xnp = jnp if use_jax else np
  shape = np.array(prev.shape[-dim:]) + np.array(curr.shape[-dim:]) - 1
  fast_shape = [scipy.fftpack.next_fast_len(int(x)) for x in shape]
  out_slice = tuple(
      [slice(None)] * (len(prev.shape) - dim)
      + [slice(0, int(x)) for x in shape]
  )

  if prev_mask is not None:
    prev = xnp.where(prev_mask, 0.0, prev)
  if curr_mask is not None:
    curr = xnp.where(curr_mask, 0.0, curr)

  slc = np.index_exp[...] + np.index_exp[::-1] * dim
  curr = curr[slc]

  fft = functools.partial(xnp.fft.rfftn, s=fast_shape)
  ifft = functools.partial(xnp.fft.irfftn, s=fast_shape)
  p_f = fft(prev)
  c_f = fft(curr)
  xcorr = ifft(p_f * c_f)

  # Save unnecessary computation if no mask is provided.
  if prev_mask is None and curr_mask is None:
    return xcorr[out_slice]

  if prev_mask is None:
    prev_mask = xnp.ones(prev.shape, dtype=bool)
  else:
    prev_mask = xnp.logical_not(prev_mask)  # pyrefly: ignore[no-matching-overload]

  if curr_mask is None:
    curr_mask = xnp.ones(curr.shape, dtype=bool)
  else:
    curr_mask = xnp.logical_not(curr_mask)  # pyrefly: ignore[no-matching-overload]

  curr_mask = curr_mask[slc]

  pm_f = fft(prev_mask)
  cm_f = fft(curr_mask)

  def fmax(x, v=0.0):
    if use_jax:
      return jnp.fmax(x, v)
    else:
      np.fmax(x, v, out=x)
      return x

  eps = xnp.finfo(xnp.float32).eps
  overlap_masked_px = xnp.round(ifft(cm_f * pm_f))
  overlap_masked_px = fmax(overlap_masked_px, eps)
  overlap_inv = 1.0 / overlap_masked_px

  mc_p_f = ifft(cm_f * p_f)
  mc_c_f = ifft(pm_f * c_f)

  xcorr -= mc_p_f * mc_c_f * overlap_inv

  p_sq_f = fft(xnp.square(prev))
  p_denom = ifft(cm_f * p_sq_f) - xnp.square(mc_p_f) * overlap_inv
  p_denom = fmax(p_denom)

  c_sq_f = fft(xnp.square(curr))
  c_denom = ifft(pm_f * c_sq_f) - xnp.square(mc_c_f) * overlap_inv
  c_denom = fmax(c_denom)

  denom = xnp.sqrt(p_denom * c_denom)

  xcorr = xcorr[out_slice]
  denom = denom[out_slice]
  overlap_masked_px = overlap_masked_px[out_slice]

  tol = 1e3 * eps * xnp.max(xnp.abs(denom), keepdims=True)
  nonzero_indices = denom > tol

  if use_jax:
    out = jnp.where(nonzero_indices, xcorr / denom, 0.0)
  else:
    out = np.zeros_like(denom)
    out[nonzero_indices] = xcorr[nonzero_indices] / denom[nonzero_indices]

  if use_jax:
    out = jnp.clip(out, min=-1, max=1)
  else:
    np.clip(out, min=-1, max=1, out=out)  # pyrefly: ignore[no-matching-overload]

  px_threshold = 0.3 * xnp.max(overlap_masked_px, keepdims=True)
  if use_jax:
    out = jnp.where(overlap_masked_px < px_threshold, 0.0, out)
  else:
    out[overlap_masked_px < px_threshold] = 0.0
  return out


@jax.jit
def _integral_image(mask: jax.Array | None) -> np.ndarray | jax.Array | None:
  """Computes a summed volume table of 'val'."""
  if mask is None:
    return mask
  if mask.size >= 2**32:
    return geom_utils.integral_image((np.array(mask) != 0).astype(np.int64))
  return _overlap_save.integral_image_u32(jnp.asarray(mask))


def _batched_xcorr(
    pre_image: jnp.ndarray,
    post_image: jnp.ndarray,
    pre_mask: jnp.ndarray | None,
    post_mask: jnp.ndarray | None,
    patch_size: Sequence[int],
    starts: jnp.ndarray,
    mean: float | None,
    post_patch_size: Sequence[int] | None = None,
    post_starts: jax.Array | None = None,
) -> tuple[np.ndarray, jnp.ndarray]:
  """Extracts a batch of patch pairs and cross-correlates them.

  Patches are extracted from matching locations in the pre/post images.

  Args:
    pre_image: [[z,] y, x] 1st image array from which to extract patches
    post_image: [[z,] y, x] 2nd image array from which to extract patches
    pre_mask: [[z,] y, x] mask for the 1st image
    post_mask: [[z,] y, x] mask for the 2nd image
    patch_size: ([z,] y, x) size of the patches to extract
    starts: [b, 2 or 3] array of top-left ([z]yx) coordinates of the patches to
      extract
    mean: value to subtract from patches; if None, per-patch arithmetic mean
      will be used
    post_patch_size: ([z,] y, x) size of patches to extract from 'post_image';
      if not specified, 'patch_size' is used
    post_starts: [b, 2 or 3] array of top-left ([z]yx) coordinates of the
      patches to extract from the 'post' image

  Returns:
    tuple of:
      location of the peak in the cross-correlation image corresponding to
        null shift
      [b, [z',] y', x'] array of cross-correlation images
  """
  if post_patch_size is None:
    post_patch_size = patch_size

  if post_starts is None:
    post_starts = starts

  pre_batch = jax.vmap(
      lambda x: jax.lax.dynamic_slice(pre_image, x, patch_size)
  )(starts).astype(jnp.float32)
  post_batch = jax.vmap(
      lambda x: jax.lax.dynamic_slice(post_image, x, post_patch_size)
  )(post_starts).astype(jnp.float32)
  if pre_mask is None:
    pre_mask_batch = None
  else:
    pre_mask_batch = jax.vmap(
        lambda x: jax.lax.dynamic_slice(pre_mask, x, patch_size)
    )(starts)

  if post_mask is None:
    post_mask_batch = None
  else:
    post_mask_batch = jax.vmap(
        lambda x: jax.lax.dynamic_slice(post_mask, x, post_patch_size)
    )(post_starts)

  def _masked_mean(source, mask):
    axes = tuple(range(-1, -(len(patch_size) + 1), -1))
    if mask is None:
      return jnp.mean(source, axis=axes, keepdims=True)
    else:
      return jnp.nanmean(
          jnp.where(mask, jnp.nan, source), axis=axes, keepdims=True
      )

  if mean is None:
    pre_mean = _masked_mean(pre_batch, pre_mask_batch)
    post_mean = _masked_mean(post_batch, post_mask_batch)
  else:
    pre_mean = post_mean = mean

  # Where the peak should be in the output xcorr array if there is no
  # section-to-section shift.
  center_offset = (
      np.array(pre_batch.shape[-len(patch_size) :])
      + post_batch.shape[-len(patch_size) :]
  ) // 2 - 1
  return (  # pyrefly: ignore[bad-return]
      center_offset,
      masked_xcorr(
          pre_batch - pre_mean,
          post_batch - post_mean,
          pre_mask_batch,
          post_mask_batch,
          use_jax=True,
          dim=len(patch_size),
      ),
  )


@functools.partial(
    jax.jit,
    static_argnames=[
        'patch_size',
        'mean',
        'min_distance',
        'threshold_rel',
        'peak_radius',
        'post_patch_size',
    ],
)
def batched_xcorr_peaks(
    pre_image: jnp.ndarray,
    post_image: jnp.ndarray,
    pre_mask: jnp.ndarray | None,
    post_mask: jnp.ndarray | None,
    patch_size: Sequence[int],
    starts: jnp.ndarray,
    mean: float | None,
    min_distance: int | Sequence[int] = 2,
    threshold_rel: float = 0.5,
    peak_radius: int | Sequence[int] = 5,
    post_patch_size: Sequence[int] | None = None,
    post_starts: jax.Array | None = None,
) -> jnp.ndarray:
  """Computes cross-correlations and identifies their peaks.

  Args:
    pre_image: [[z,] y, x] 1st image array from which to extract patches
    post_image: [[z, ]y, x] 2nd image array from which to extract patches
    pre_mask: [[z,] y, x] mask for the 1st image
    post_mask: [[z,] y, x] mask for the 2nd image
    patch_size: ([z,] y, x) size of the patches to extract
    starts: [b, 2 or 3] array of top-left ([z]yx) coordinates of the patches to
      extract
    mean: value to subtract from patches; if None, per-patch arithmetic mean
      will be used
    min_distance: min. distance in pixels between peaks
    threshold_rel: min. fraction of the max value in the input image that the
      intensity at a prospective peak needs to exceed
    peak_radius: radius to use for peak shaprness calculation
    post_patch_size: ([z,] y, x) size of patches to extract from 'post_image';
      if not specified, 'patch_size' is used
    post_starts: [b, 2 or 3] array of top-left ([z]yx) coordinates of the
      patches to extract from the 'post' image

  Returns:
    [b, 4 or 5] array of peak information; see _batched_peaks for details
  """
  center_offset, xcorr = _batched_xcorr(
      pre_image,
      post_image,
      pre_mask,
      post_mask,
      patch_size,
      starts,
      mean,
      post_patch_size,
      post_starts,
  )
  return _batched_peaks(
      xcorr,
      center_offset,
      min_distance,
      threshold_rel,
      peak_radius,
  )


def _padded_sat(arr: jnp.ndarray, dim: int) -> jnp.ndarray:
  """Computes a zero-padded cumulative sum over the last `dim` axes."""
  sat = arr
  pads = [(0, 0)] * (arr.ndim - dim)
  for ax in range(arr.ndim - dim, arr.ndim):
    sat = jnp.cumsum(sat, axis=ax, dtype=jnp.float32)
    pads.append((1, 0))
  return jnp.pad(sat, pads, mode='constant')


def _sat_box_sums(
    sat: jnp.ndarray,
    bounds: Sequence[tuple[jnp.ndarray, jnp.ndarray]],
) -> jnp.ndarray:
  """Evaluates N-D box sums from a padded SAT for Cartesian shift bounds."""
  dim = len(bounds)
  n_batch_dims = sat.ndim - dim
  batch_slc = (slice(None),) * n_batch_dims
  reshaped = []
  for ax, (lo, hi) in enumerate(bounds):
    shp = [1] * dim
    shp[ax] = lo.shape[0]
    reshaped.append((lo.reshape(shp), hi.reshape(shp)))

  total = None
  for bits in itertools.product((0, 1), repeat=dim):
    idx = batch_slc + tuple(reshaped[a][b] for a, b in enumerate(bits))
    term = sat[idx]
    if (dim - sum(bits)) % 2 == 1:
      total = -term if total is None else total - term
    else:
      total = term if total is None else total + term
  assert total is not None
  return total


def _compute_sat_stats(
    arr: jnp.ndarray, dim: int
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
  """Computes padded SAT, zero-mean squared SAT, and squared patch mean."""
  spatial_axes = tuple(range(-dim, 0))
  sat = _padded_sat(arr, dim)
  arr_sq = jnp.square(arr)
  sq_mean = jnp.mean(arr_sq, axis=spatial_axes, keepdims=True)
  sq_sat = _padded_sat(arr_sq - sq_mean, dim)
  return sat, sq_sat, sq_mean


def _extract_centered_patches(
    image: jnp.ndarray,
    patch_size: Sequence[int],
    starts: jnp.ndarray,
) -> jnp.ndarray:
  """Extracts float32 patches at `starts` and centers each by its mean."""
  batch = jax.vmap(lambda x: jax.lax.dynamic_slice(image, x, patch_size))(
      starts
  ).astype(jnp.float32)
  spatial_axes = tuple(range(-len(patch_size), 0))
  return batch - jnp.mean(batch, axis=spatial_axes, keepdims=True)


def _unmasked_zncc(
    prev: jnp.ndarray,
    curr: jnp.ndarray,
    dim: int = 2,
) -> jnp.ndarray:
  """Computes exact Padfield ZNCC for mask-free patches using 3 FFTs + SAT."""
  prev = jnp.asarray(prev, dtype=jnp.float32)
  curr = jnp.asarray(curr, dtype=jnp.float32)
  p_shape = prev.shape[-dim:]
  c_shape = curr.shape[-dim:]
  shape = [p + q - 1 for p, q in zip(p_shape, c_shape)]
  fast_shape = [scipy.fftpack.next_fast_len(int(x)) for x in shape]
  fft_axes = tuple(range(-dim, 0))
  out_slice = (slice(None),) * (prev.ndim - dim) + tuple(
      slice(0, int(x)) for x in shape
  )

  slc = np.index_exp[...] + np.index_exp[::-1] * dim
  curr_rev = curr[slc]

  p_f = jnp.fft.rfftn(prev, s=fast_shape, axes=fft_axes)
  c_f = jnp.fft.rfftn(curr_rev, s=fast_shape, axes=fft_axes)
  xcorr = jnp.fft.irfftn(p_f * c_f, s=fast_shape, axes=fft_axes)[out_slice]

  p_bounds = []
  c_bounds = []
  overlap_1d = []
  for ax, (p_len, c_len, s_len) in enumerate(zip(p_shape, c_shape, shape)):
    k = np.arange(s_len, dtype=np.int32)
    p_lo = np.maximum(0, k - c_len + 1)
    p_hi = np.minimum(p_len, k + 1)
    c_lo = np.maximum(0, c_len - 1 - k)
    c_hi = np.minimum(c_len, p_len + c_len - 1 - k)
    p_bounds.append((jnp.asarray(p_lo), jnp.asarray(p_hi)))
    c_bounds.append((jnp.asarray(c_lo), jnp.asarray(c_hi)))
    ov_shp = [1] * (prev.ndim - dim) + [1] * dim
    ov_shp[prev.ndim - dim + ax] = s_len
    overlap_1d.append(
        jnp.asarray((p_hi - p_lo).astype(np.float32)).reshape(ov_shp)
    )

  overlap_px = overlap_1d[0]
  for ov in overlap_1d[1:]:
    overlap_px = overlap_px * ov

  prev_sat, prev_sq_sat, prev_sq_mean = _compute_sat_stats(prev, dim)
  curr_sat, curr_sq_sat, curr_sq_mean = _compute_sat_stats(curr, dim)

  mc_p = _sat_box_sums(prev_sat, p_bounds)
  mc_c = _sat_box_sums(curr_sat, c_bounds)
  p_sq_sum = overlap_px * prev_sq_mean + _sat_box_sums(prev_sq_sat, p_bounds)
  c_sq_sum = overlap_px * curr_sq_mean + _sat_box_sums(curr_sq_sat, c_bounds)
  return _overlap_save.zncc_from_moments(
      overlap_px, xcorr, mc_p, mc_c, p_sq_sum, c_sq_sum, dim=dim
  )


@functools.partial(
    jax.jit,
    static_argnames=[
        'patch_size',
        'mean',
        'min_distance',
        'threshold_rel',
        'peak_radius',
        'post_patch_size',
    ],
)
def batched_xcorr_peaks_unmasked_zncc(
    pre_image: jnp.ndarray,
    post_image: jnp.ndarray,
    patch_size: Sequence[int],
    starts: jnp.ndarray,
    mean: float | None,
    min_distance: int | Sequence[int] = 2,
    threshold_rel: float = 0.5,
    peak_radius: int | Sequence[int] = 5,
    post_patch_size: Sequence[int] | None = None,
    post_starts: jax.Array | None = None,
) -> jnp.ndarray:
  """Computes exact ZNCC peaks for mask-free patch pairs via 3 FFTs + SAT.

  Args:
    pre_image: [[z,] y, x] 1st image array from which to extract patches
    post_image: [[z,] y, x] 2nd image array from which to extract patches
    patch_size: ([z,] y, x) size of the patches to extract
    starts: [b, 2 or 3] array of top-left ([z]yx) coordinates of the patches to
      extract
    mean: kept for signature compatibility with `batched_xcorr_peaks`; ignored
      because ZNCC is shift-invariant and per-patch empirical mean centering is
      always used for float32 numerical conditioning
    min_distance: min. distance in pixels between peaks
    threshold_rel: min. fraction of the max value in the correlation surface
      that a prospective peak needs to exceed
    peak_radius: radius to use for peak sharpness calculation
    post_patch_size: ([z,] y, x) size of patches to extract from 'post_image';
      if None, `patch_size` is used
    post_starts: [b, 2 or 3] array of top-left ([z]yx) coordinates of the
      patches to extract from 'post_image'; if None, `starts` is used

  Returns:
    [b, 4 or 5] array of peak information; see `_batched_peaks` for details.
  """
  del mean
  if post_patch_size is None:
    post_patch_size = patch_size
  if post_starts is None:
    post_starts = starts

  prev = _extract_centered_patches(pre_image, patch_size, starts)
  curr = _extract_centered_patches(post_image, post_patch_size, post_starts)

  center_offset = (np.array(patch_size) + np.array(post_patch_size)) // 2 - 1
  xcorr = _unmasked_zncc(prev, curr, dim=len(patch_size))
  return _batched_peaks(
      xcorr,
      center_offset,
      min_distance,
      threshold_rel,
      peak_radius,
  )


def _query_integral_image_boxes(
    ii: np.ndarray, starts: np.ndarray, patch_size: Sequence[int]
) -> np.ndarray:
  """Queries a padded N-D integral image at arbitrary box starts `[M, D]`."""
  dim = len(patch_size)
  psize = np.asarray(patch_size, dtype=np.int64)
  mask_shape = np.asarray(ii.shape, dtype=np.int64) - 1
  lo = np.clip(starts, 0, np.maximum(0, mask_shape - psize))
  hi = lo + psize
  total = np.zeros(starts.shape[0], dtype=ii.dtype)
  for bits in itertools.product((0, 1), repeat=dim):
    idx = tuple(hi[:, a] if b else lo[:, a] for a, b in enumerate(bits))
    if (dim - sum(bits)) % 2 == 1:
      total = total - ii[idx]
    else:
      total = total + ii[idx]
  return total


def _query_targeting_field(
    starts: np.ndarray,
    patch_size: Sequence[int],
    targeting_field: np.ndarray,
    targeting_step: int | Sequence[int],
) -> np.ndarray:
  """Samples integer [z]yx offsets from an xy[z] targeting field at centers."""
  center = (np.asarray(patch_size) // 2).reshape((1, -1))
  tg_step = np.asarray(targeting_step).reshape((1, -1))
  query = np.round((starts + center) / tg_step).astype(int)
  q = [
      np.clip(query[:, i], 0, targeting_field.shape[i + 1] - 1)
      for i in range(query.shape[-1])
  ]
  offsets = np.nan_to_num(targeting_field[(slice(None), *q)].T)
  return offsets.astype(int)[:, ::-1]  # [b, xy[z]] -> [b, [z]yx]


def _compute_targeted_starts(
    starts: np.ndarray,
    patch_size: Sequence[int],
    img_shape: Sequence[int],
    targeting_field: np.ndarray | None,
    targeting_step: int | Sequence[int] | None,
) -> tuple[np.ndarray, np.ndarray | None]:
  """Computes bounds-clamped targeted patch starts and applied offsets."""
  if targeting_field is None or targeting_step is None:
    return starts, None
  offsets = _query_targeting_field(
      starts, patch_size, targeting_field, targeting_step
  )
  new_starts = starts + offsets
  offsets = offsets - np.minimum(new_starts, 0)
  img_shp = np.asarray(img_shape)[np.newaxis, :]
  new_ends = new_starts + np.asarray(patch_size)[np.newaxis, :]
  overshoot = np.maximum(new_ends, img_shp) - img_shp
  offsets = offsets - overshoot
  return starts + offsets, offsets


def _as_int_tuple(
    val: int | float | Sequence[int], dim: int
) -> tuple[int, ...]:
  """Normalizes a scalar or length-`dim` sequence into an integer tuple."""
  if isinstance(val, collections.abc.Sequence):
    res = tuple(int(x) for x in val)
    assert len(res) == dim
    return res
  return (int(val),) * dim


def _mask_coverage(
    shape_arr: np.ndarray,
    cell_masked: np.ndarray | None,
    step_arr: np.ndarray,
    spatial_slice: slice = slice(None),
) -> np.ndarray:
  """Returns the pixel extent covered by `cell_masked` (clamped to shape)."""
  if cell_masked is None:
    return shape_arr
  return np.minimum(
      shape_arr,
      np.asarray(cell_masked.shape[spatial_slice], dtype=np.int32) * step_arr,
  )


def _compute_targeting_offsets(
    coords_zyx: np.ndarray,
    step_t: tuple[int, ...],
    patch_size_t: tuple[int, ...],
    pre_shape_t: tuple[int, ...],
    post_shape_t: tuple[int, ...],
    pre_targeting_field: np.ndarray | None,
    pre_targeting_step: Sequence[int] | None,
    post_targeting_field: np.ndarray | None,
    post_targeting_step: Sequence[int] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Computes clamped pre/post starts and offsets for Overlap-Save targeting."""
  p_arr = np.asarray(patch_size_t, dtype=np.int32)
  base = (coords_zyx * np.asarray(step_t, dtype=np.int32)[None, :]).astype(
      np.int32
  )

  has_pre_tg = (
      pre_targeting_field is not None and pre_targeting_step is not None
  )
  has_post_tg = (
      post_targeting_field is not None and post_targeting_step is not None
  )

  tg_off = np.zeros_like(base)
  if has_pre_tg:
    assert pre_targeting_field is not None and pre_targeting_step is not None
    tg_off = _query_targeting_field(
        base, patch_size_t, pre_targeting_field, pre_targeting_step
    )

  post_off = np.zeros_like(base)
  if has_post_tg:
    assert post_targeting_field is not None and post_targeting_step is not None
    raw_post_off = _query_targeting_field(
        base, patch_size_t, post_targeting_field, post_targeting_step
    )
    post_shape_arr = np.asarray(post_shape_t, dtype=np.int32)
    new_post = base + raw_post_off
    over_post = (
        np.maximum(new_post + p_arr[None, :], post_shape_arr[None, :])
        - post_shape_arr[None, :]
    )
    post_off = (raw_post_off - np.minimum(new_post, 0) - over_post).astype(
        np.int32
    )
    tg_off = tg_off - (raw_post_off - post_off)

  if has_pre_tg or has_post_tg:
    pre_shape_arr = np.asarray(pre_shape_t, dtype=np.int32)
    min_pre = -(p_arr // 2)[None, :]
    max_pre = np.maximum(min_pre, (pre_shape_arr - p_arr + p_arr // 2)[None, :])
    tg_off = (np.clip(base + tg_off, min_pre, max_pre) - base).astype(np.int32)

  return (
      (base + tg_off).astype(np.int32),
      (base + post_off).astype(np.int32),
      tg_off.astype(np.int32),
      post_off.astype(np.int32),
  )


def _silent_fn(x: list[T]) -> Iterator[T]:
  for item in x:
    yield item


def _gather_z_slices(stack_arr: Array, unique_z: list[int]) -> jnp.ndarray:
  """Gathers selected Z slices from a NumPy or JAX stack onto device."""
  if unique_z[0] >= 0 and unique_z[-1] - unique_z[0] + 1 == len(unique_z):
    return jnp.asarray(stack_arr[unique_z[0] : unique_z[-1] + 1])
  z_idx_np = np.asarray(unique_z, dtype=np.int32)
  if isinstance(stack_arr, jax.Array):
    return stack_arr[jax.device_put(z_idx_np, stack_arr.sharding)]
  return jnp.asarray(np.asarray(stack_arr)[z_idx_np])


def _append_dense_pair_tiles(
    int_bucket: _overlap_save.TileBucket,
    bnd_bucket: _overlap_save.TileBucket,
    spec: _overlap_save.TileSpec,
    *,
    pre_idx: int,
    post_idx: int,
    out_shape: tuple[int, ...],
    out_offset: int,
    n_out_sentinel: int,
    pair_shapes_3d: np.ndarray,
    sel_mask: np.ndarray,
    pre_cov_arr: np.ndarray,
    post_cov_arr: np.ndarray,
    pre_cell_masked: np.ndarray | None = None,
    post_cell_masked: np.ndarray | None = None,
    can_classify_interior: bool = True,
) -> None:
  """Populates interior/boundary macro-tile buckets for one untargeted pair."""
  flat_grid = out_offset + np.arange(
      int(np.prod(out_shape)), dtype=np.int32
  ).reshape(out_shape)
  step_arr = np.asarray(spec.step_t, dtype=np.int32)
  re_arr = np.asarray(spec.r_ext_t, dtype=np.int32)
  pad_lo_arr = np.asarray(spec.pad_pre_lo_t, dtype=np.int32)
  pre_win_arr = np.asarray(spec.pre_win_shape, dtype=np.int32)
  post_win_arr = np.asarray(spec.post_win_shape, dtype=np.int32)
  idx_pre = np.asarray([pre_idx], dtype=np.int32)
  idx_post = np.asarray([post_idx], dtype=np.int32)
  for tile_spec in itertools.product(
      *_overlap_save.build_tile_axis_ranges(out_shape, spec.b_t)
  ):
    g0 = np.asarray([ts[0] for ts in tile_spec], dtype=np.int32)
    own_slc = tuple(slice(ts[1], ts[2]) for ts in tile_spec)
    out_slc = tuple(slice(ts[3], ts[4]) for ts in tile_spec)
    owned_sel = sel_mask[out_slc]
    if not np.any(owned_sel):
      continue
    orig_pre_st = g0 * step_arr - re_arr
    post_tile_st = g0 * step_arr
    is_int = can_classify_interior and _overlap_save.is_window_interior(
        orig_pre_st,
        orig_pre_st + pre_win_arr,
        post_tile_st,
        post_tile_st + post_win_arr,
        pre_cov_arr,
        post_cov_arr,
        pre_cell_masked,
        post_cell_masked,
        spec.step_t,
    )
    dst_tile = np.full((1,) + spec.b_t, n_out_sentinel, dtype=np.int32)
    dst_tile[(0,) + own_slc] = np.where(
        owned_sel, flat_grid[out_slc], n_out_sentinel
    )
    (int_bucket if is_int else bnd_bucket).append(
        idx_pre,
        idx_post,
        (orig_pre_st + pad_lo_arr)[None, :],
        post_tile_st[None, :],
        pair_shapes_3d,
        dst_tile,
    )


def _append_sparse_patches(
    sp_int_bucket: _overlap_save.TileBucket,
    sp_bnd_bucket: _overlap_save.TileBucket,
    patch_spec: _overlap_save.TileSpec,
    grid_step_t: tuple[int, ...],
    *,
    pre_idx: np.ndarray,
    post_idx: np.ndarray,
    orig_pre_st: np.ndarray,
    post_st: np.ndarray,
    dst_flat: np.ndarray,
    net_xy: np.ndarray | None,
    pair_shapes_2d: np.ndarray,
    pre_cov_arr: np.ndarray,
    post_cov_arr: np.ndarray,
    can_classify_interior: bool,
    pre_cell_masked: np.ndarray | None = None,
    post_cell_masked: np.ndarray | None = None,
    per_slice_cells: bool = False,
    known_interior: np.ndarray | None = None,
) -> None:
  """Classifies sparse patches into interior/boundary 1x1 buckets."""
  m = int(pre_idx.shape[0])
  if m == 0:
    return
  dim = len(grid_step_t)
  re_np = np.asarray(patch_spec.r_ext_t, dtype=np.int32)
  p_np = np.asarray(patch_spec.step_t, dtype=np.int32)
  pad_lo_np = np.asarray(patch_spec.pad_pre_lo_t, dtype=np.int32)
  op_end = orig_pre_st + (p_np + 2 * re_np)[None, :]
  po_end = post_st + p_np[None, :]
  if not can_classify_interior:
    is_int = np.zeros(m, dtype=bool)
  else:
    in_cov = (
        np.all(orig_pre_st >= 0, axis=1)
        & np.all(op_end <= pre_cov_arr[None, :], axis=1)
        & np.all(post_st >= 0, axis=1)
        & np.all(po_end <= post_cov_arr[None, :], axis=1)
    )
    if pre_cell_masked is None and post_cell_masked is None:
      is_int = in_cov
    else:
      is_int = (
          np.zeros(m, dtype=bool)
          if known_interior is None
          else (known_interior & in_cov).copy()
      )
      for i_pt in np.flatnonzero(in_cov & ~is_int):
        pcm = (
            pre_cell_masked[int(pre_idx[i_pt])]
            if (per_slice_cells and pre_cell_masked is not None)
            else pre_cell_masked
        )
        qcm = (
            post_cell_masked[int(post_idx[i_pt])]
            if (per_slice_cells and post_cell_masked is not None)
            else post_cell_masked
        )
        is_int[i_pt] = _overlap_save.is_window_interior(
            orig_pre_st[i_pt],
            op_end[i_pt],
            post_st[i_pt],
            po_end[i_pt],
            pre_cov_arr,
            post_cov_arr,
            pcm,
            qcm,
            grid_step_t,
        )

  pre_win_st = orig_pre_st + pad_lo_np[None, :]
  dst_shaped = dst_flat.reshape((m,) + (1,) * dim)
  net_shaped = (
      None if net_xy is None else net_xy.reshape((m,) + (1,) * dim + (dim,))
  )
  for sel, bkt in ((is_int, sp_int_bucket), (~is_int, sp_bnd_bucket)):
    cnt = int(np.sum(sel))
    if cnt > 0:
      bkt.append(
          pre_idx[sel],
          post_idx[sel],
          pre_win_st[sel],
          post_st[sel],
          np.broadcast_to(pair_shapes_2d, (cnt, 2, dim)),
          dst_shaped[sel],
          net_xy=None if net_shaped is None else net_shaped[sel],
      )


class JAXMaskedXCorrWithStatsCalculator:
  """Estimates optical flow using masked cross-correlation.

  Computes the flow field entries in batches for improved performance.
  """

  non_spatial_flow_channels = 2  # peak sharpness, peak ratio

  def __init__(
      self,
      mean: float | None = None,
      peak_min_distance: float | Sequence[int] = 2,
      peak_radius: float | Sequence[int] = 5,
      max_shift: int | Sequence[int] | None = None,
      *,
      tile_size: int | None = None,
      use_multi_device: bool = False,
  ):
    """Constructor.

    Args:
      mean: optional mean value to subtract from the patches
      peak_min_distance: min. distance in pixels between peaks
      peak_radius: radius to use for peak shaprness calculation
      max_shift: optional max allowed shift magnitude in pixels along each axis;
        when specified, uses Overlap-Save cross-correlation with stride-cell
        decomposition to reuse work across overlapping patches
      tile_size: optional per-axis macro-tile grid cap (defaults to 16 in 2D, 8
        in 3D for L2/VMEM cache residency)
      use_multi_device: whether to shard macro-tile batches across local devices
    """
    self._mean = mean
    self._min_distance = peak_min_distance
    self._peak_radius = peak_radius
    self._max_shift = max_shift
    self._tile_size = tile_size
    self._use_multi_device = use_multi_device

  def _resolve_params(
      self,
      dim: int,
      patch_size: int | Sequence[int],
      step: int | Sequence[int],
      max_shift: int | Sequence[int] | None,
  ) -> tuple[
      tuple[int, ...],
      tuple[int, ...],
      tuple[int, ...] | None,
      tuple[int, ...],
      tuple[int, ...],
      tuple[int, ...] | None,
  ]:
    """Normalizes spatial params and returns r_ext_t when max_shift is set."""
    patch_size_t = _as_int_tuple(patch_size, dim)
    step_t = _as_int_tuple(step, dim)
    min_dist_t = _as_int_tuple(self._min_distance, dim)
    peak_rad_t = _as_int_tuple(self._peak_radius, dim)
    eff_ms = self._max_shift if max_shift is None else max_shift
    if eff_ms is not None:
      max_shift_t = _as_int_tuple(eff_ms, dim)
      assert all(x >= 0 for x in max_shift_t)
      r_ext_t = tuple(
          ms + max(md, pr)
          for ms, md, pr in zip(max_shift_t, min_dist_t, peak_rad_t)
      )
    else:
      max_shift_t = None
      r_ext_t = None
    return patch_size_t, step_t, max_shift_t, min_dist_t, peak_rad_t, r_ext_t

  def _make_tile_spec(
      self,
      *,
      step_t: tuple[int, ...],
      r_ext_t: tuple[int, ...],
      min_dist_t: tuple[int, ...],
      peak_rad_t: tuple[int, ...],
      max_shift_t: tuple[int, ...],
      backend: str,
      k_t: tuple[int, ...] | None = None,
      b_t: tuple[int, ...] | None = None,
      pad_pre_lo_t: tuple[int, ...] | None = None,
  ) -> _overlap_save.TileSpec:
    """Constructs a base TileSpec populated with calculator defaults."""
    dim = len(step_t)
    return _overlap_save.TileSpec(
        step_t=step_t,
        k_t=(1,) * dim if k_t is None else k_t,
        b_t=(1,) * dim if b_t is None else b_t,
        r_ext_t=r_ext_t,
        pad_pre_lo_t=r_ext_t if pad_pre_lo_t is None else pad_pre_lo_t,
        min_distance=min_dist_t,
        threshold_rel=0.5,
        peak_radius=peak_rad_t,
        max_shift_t=max_shift_t,
        backend=backend,
    )

  def _execute_tile_bucket(
      self,
      pre_stack_padded: jnp.ndarray,
      post_stack: jnp.ndarray,
      v_pre_stack: jnp.ndarray | None,
      v_post_stack: jnp.ndarray | None,
      bucket: _overlap_save.TileBucket,
      out_flat_dev: jnp.ndarray | None,
      *,
      n_out_total: int,
      num_channels: int,
      batch_size: int,
      spec: _overlap_save.TileSpec,
      progress_fn: Callable[[list[Any]], Iterator[Any]] = _silent_fn,
  ) -> jnp.ndarray | None:
    """Executes one macro-tile bucket on device and scatters into output."""
    if not bucket:
      return out_flat_dev

    raw_batch, dst_idx_tile_np, net_xy_np = bucket.to_arrays()
    n_records = int(raw_batch.pre_idx.shape[0])
    dim = len(spec.step_t)
    n_ch = 1 if spec.tile_mode == 'interior_zncc' else 6
    tile_bytes = max(1, spec.tile_fft_elems * n_ch * 4)
    b_prod = max(1, int(np.prod(spec.b_t)))
    max_cap = min(
        max(1, (256 * 1024 * 1024) // tile_bytes),
        max(1, batch_size // b_prod),
    )

    is_silent = progress_fn is _silent_fn
    num_devs = (
        jax.local_device_count(backend=spec.backend)
        if (self._use_multi_device and is_silent)
        else 1
    )
    if (
        num_devs > 1
        and n_records >= 2 * num_devs
        and n_records * b_prod >= 512 * num_devs
    ):
      per_dev_records = (n_records + num_devs - 1) // num_devs
    else:
      num_devs = 1
      per_dev_records = n_records

    if is_silent:
      n_batches, batch_tiles = _overlap_save.quantize_batch_shape(
          per_dev_records, max_cap, b_prod=b_prod
      )
    else:
      n_batches = max(1, (per_dev_records + max_cap - 1) // max_cap)
      batch_tiles = max(1, (per_dev_records + n_batches - 1) // n_batches)

    n_padded = n_batches * num_devs * batch_tiles
    batch_p, dst_idx_p, net_xy_p = _overlap_save.pad_tile_batch(
        raw_batch, dst_idx_tile_np, net_xy_np, n_padded - n_records, n_out_total
    )
    stacks = _overlap_save.TileStacks(
        pre=pre_stack_padded,
        post=post_stack,
        valid_pre=v_pre_stack,
        valid_post=v_post_stack,
    )

    stack_sharding = pre_stack_padded.sharding
    if not is_silent:
      batches_np = jax.tree.map(
          lambda a: a.reshape((n_batches, batch_tiles) + a.shape[1:]), batch_p
      )
      dst_2d = dst_idx_p.reshape(n_batches, batch_tiles * b_prod)
      net_3d = (
          None
          if net_xy_p is None
          else net_xy_p.reshape(n_batches, batch_tiles * b_prod, dim)
      )
      for b_idx in progress_fn(list(range(n_batches))):
        batch_dev = jax.tree.map(
            lambda a, idx=b_idx: jax.device_put(
                np.asarray(a[idx : idx + 1], dtype=np.int32), stack_sharding
            ),
            batches_np,
        )
        peaks_b = _overlap_save.scan_tiled_xcorr_peaks_jit(
            stacks, batch_dev, spec=spec
        ).reshape((batch_tiles * b_prod, dim + 2))
        out_flat_dev = _overlap_save.scatter_into_flat_output(
            out_flat_dev,
            peaks_b,
            dst_2d[b_idx],
            None if net_3d is None else net_3d[b_idx],
            num_channels=num_channels,
            n_out_total=n_out_total,
            dim=dim,
            sharding=peaks_b.sharding,
        )
      return out_flat_dev

    if num_devs > 1:
      mesh = _overlap_save.get_local_mesh(spec.backend)
      rep_sharding = jax.sharding.NamedSharding(
          mesh, jax.sharding.PartitionSpec()
      )
      dev_sharding = jax.sharding.NamedSharding(
          mesh, jax.sharding.PartitionSpec('d')
      )
      stacks_rep = jax.tree.map(
          lambda a: jax.device_put(a, rep_sharding), stacks
      )
      batches_sharded = jax.tree.map(
          lambda a: jax.device_put(
              a.reshape((num_devs, n_batches, batch_tiles) + a.shape[1:]),
              dev_sharding,
          ),
          batch_p,
      )
      peaks_sharded = _overlap_save.sharded_scan_tiled_xcorr_peaks_jit(
          stacks_rep, batches_sharded, spec=spec
      )
      peaks_flat_dev = jax.device_put(peaks_sharded, rep_sharding).reshape(
          (n_padded * b_prod, dim + 2)
      )
      target_sharding = rep_sharding
    else:
      batches_dev = jax.tree.map(
          lambda a: jax.device_put(
              np.asarray(
                  a.reshape((n_batches, batch_tiles) + a.shape[1:]),
                  dtype=np.int32,
              ),
              stack_sharding,
          ),
          batch_p,
      )
      peaks_flat_dev = _overlap_save.scan_tiled_xcorr_peaks_jit(
          stacks, batches_dev, spec=spec
      ).reshape((n_padded * b_prod, dim + 2))
      target_sharding = peaks_flat_dev.sharding

    return _overlap_save.scatter_into_flat_output(
        out_flat_dev,
        peaks_flat_dev,
        dst_idx_p.reshape(-1),
        None if net_xy_p is None else net_xy_p.reshape(-1, dim),
        num_channels=num_channels,
        n_out_total=n_out_total,
        dim=dim,
        sharding=target_sharding,
    )

  def _dispatch_tile_buckets(
      self,
      pre_stack_padded: jnp.ndarray,
      post_stack: jnp.ndarray,
      bucket_plan: Sequence[
          tuple[
              _overlap_save.TileBucket,
              _overlap_save.TileSpec,
              str,
              Callable[[list[Any]], Iterator[Any]],
          ]
      ],
      *,
      n_out_total: int,
      num_channels: int,
      batch_size: int,
      mask_stacks_fn: (
          Callable[[], tuple[jnp.ndarray, jnp.ndarray]] | None
      ) = None,
  ) -> jnp.ndarray:
    """Executes non-empty buckets in `bucket_plan` and slices valid columns."""
    out_flat_dev: jnp.ndarray | None = None
    valid_masks: tuple[jnp.ndarray, jnp.ndarray] | None = None
    for bkt, base_spec, mode, prog_fn in bucket_plan:
      if not bkt:
        continue
      if mode == 'masked_padfield':
        assert mask_stacks_fn is not None
        if valid_masks is None:
          valid_masks = mask_stacks_fn()
        v_pre, v_post = valid_masks
      else:
        v_pre = v_post = None
      out_flat_dev = self._execute_tile_bucket(
          pre_stack_padded,
          post_stack,
          v_pre,
          v_post,
          bkt,
          out_flat_dev,
          n_out_total=n_out_total,
          num_channels=num_channels,
          batch_size=batch_size,
          spec=dataclasses.replace(base_spec, tile_mode=mode),
          progress_fn=prog_fn,
      )
    assert out_flat_dev is not None
    return out_flat_dev[:, :n_out_total]

  def _flow_field_overlap_save(
      self,
      pre_dev: jnp.ndarray,
      post_dev: jnp.ndarray,
      patch_size_t: tuple[int, ...],
      step_t: tuple[int, ...],
      max_shift_t: tuple[int, ...],
      min_dist_t: tuple[int, ...],
      peak_rad_t: tuple[int, ...],
      r_ext_t: tuple[int, ...],
      pre_mask_dev: jnp.ndarray | None,
      post_mask_dev: jnp.ndarray | None,
      pre_cell_masked_np: np.ndarray | None,
      post_cell_masked_np: np.ndarray | None,
      selection_mask: np.ndarray,
      batch_size: int,
      pre_targeting_field: Array | None,
      pre_targeting_step: Sequence[int] | None,
      post_targeting_field: Array | None,
      post_targeting_step: Sequence[int] | None,
      progress_fn: Callable[[list[Any]], Iterator[Any]],
      output: np.ndarray,
      return_jax_array: bool = False,
  ) -> Array:
    """Computes flow field via stride-tile (or per-patch) Overlap-Save."""
    dim = pre_dev.ndim
    pre_shape_t = tuple(int(x) for x in pre_dev.shape)
    post_shape_t = tuple(int(x) for x in post_dev.shape)
    backend = _infer_backend(pre_dev)
    out_shape = tuple(int(x) for x in selection_mask.shape)
    num_active = int(np.sum(selection_mask))
    logging.info('Starting flow estimation for %d patches.', num_active)
    if num_active == 0:
      logging.info('Flow field estimation complete.')
      return jnp.asarray(output) if return_jax_array else output

    has_mask = (pre_mask_dev is not None) or (post_mask_dev is not None)
    pre_tg_np = (
        np.asarray(pre_targeting_field)
        if pre_targeting_field is not None and pre_targeting_step is not None
        else None
    )
    post_tg_np = (
        np.asarray(post_targeting_field)
        if post_targeting_field is not None and post_targeting_step is not None
        else None
    )
    has_tg = pre_tg_np is not None or post_tg_np is not None

    can_stride_tile = not has_tg and all(
        p % s == 0 for p, s in zip(patch_size_t, step_t)
    )
    tg_pad_extra = tuple(p // 2 if has_tg else 0 for p in patch_size_t)
    pad_pre_lo_t = tuple(ex + re for ex, re in zip(tg_pad_extra, r_ext_t))
    pad_pre_hi_t = tuple(
        max(0, post_shape_t[d] - pre_shape_t[d]) + tg_pad_extra[d] + r_ext_t[d]
        for d in range(dim)
    )
    pad_widths = tuple((lo, hi) for lo, hi in zip(pad_pre_lo_t, pad_pre_hi_t))
    pre_stack_padded = jnp.pad(
        pre_dev, pad_widths, mode='constant', constant_values=0
    )[jnp.newaxis, ...]
    post_stack = post_dev[jnp.newaxis, ...]

    def _make_valid_masks() -> tuple[jnp.ndarray, jnp.ndarray]:
      return (
          _overlap_save.build_valid_mask_stack(
              None if pre_mask_dev is None else pre_mask_dev[jnp.newaxis, ...],
              1,
              pre_shape_t,
              pad_widths,
              sharding=pre_stack_padded.sharding,
          ),
          _overlap_save.build_valid_mask_stack(
              None
              if post_mask_dev is None
              else post_mask_dev[jnp.newaxis, ...],
              1,
              post_shape_t,
              sharding=post_stack.sharding,
          ),
      )

    pre_shape_arr = np.asarray(pre_shape_t, dtype=np.int32)
    post_shape_arr = np.asarray(post_shape_t, dtype=np.int32)
    pair_shapes = np.stack([pre_shape_arr, post_shape_arr], axis=0)[None, ...]
    step_arr = np.asarray(step_t, dtype=np.int32)
    pre_cov_arr = _mask_coverage(pre_shape_arr, pre_cell_masked_np, step_arr)
    post_cov_arr = _mask_coverage(post_shape_arr, post_cell_masked_np, step_arr)
    can_classify_interior = (
        pre_mask_dev is None or pre_cell_masked_np is not None
    ) and (post_mask_dev is None or post_cell_masked_np is not None)

    n_out_total = int(np.prod(out_shape))
    flat_out_grid = np.arange(n_out_total, dtype=np.int32).reshape(out_shape)

    use_stride_tiles = False
    int_bucket = _overlap_save.TileBucket()
    bnd_bucket = _overlap_save.TileBucket()
    base_patch_spec = self._make_tile_spec(
        step_t=patch_size_t,
        r_ext_t=r_ext_t,
        pad_pre_lo_t=pad_pre_lo_t,
        min_dist_t=min_dist_t,
        peak_rad_t=peak_rad_t,
        max_shift_t=max_shift_t,
        backend=backend,
    )
    base_tile_spec = base_patch_spec

    if can_stride_tile:
      k_t = tuple(p // s for p, s in zip(patch_size_t, step_t))
      b_t = _overlap_save.select_tile_shape(
          out_shape,
          k_t,
          step_t,
          r_ext_t,
          backend=backend,
          tile_size=self._tile_size,
      )
      base_tile_spec = self._make_tile_spec(
          step_t=step_t,
          k_t=k_t,
          b_t=b_t,
          r_ext_t=r_ext_t,
          pad_pre_lo_t=pad_pre_lo_t,
          min_dist_t=min_dist_t,
          peak_rad_t=peak_rad_t,
          max_shift_t=max_shift_t,
          backend=backend,
      )
      _append_dense_pair_tiles(
          int_bucket,
          bnd_bucket,
          base_tile_spec,
          pre_idx=0,
          post_idx=0,
          out_shape=out_shape,
          out_offset=0,
          n_out_sentinel=n_out_total,
          pair_shapes_3d=pair_shapes,
          sel_mask=selection_mask,
          pre_cov_arr=pre_cov_arr,
          post_cov_arr=post_cov_arr,
          pre_cell_masked=pre_cell_masked_np,
          post_cell_masked=post_cell_masked_np,
          can_classify_interior=can_classify_interior,
      )
      total_tiles = len(int_bucket.pre_idxs) + len(bnd_bucket.pre_idxs)
      use_stride_tiles = (
          total_tiles > 0
          and total_tiles * base_tile_spec.tile_fft_elems
          < num_active * base_patch_spec.tile_fft_elems
      )

    sp_int_bucket = _overlap_save.TileBucket()
    sp_bnd_bucket = _overlap_save.TileBucket()
    if not use_stride_tiles:
      remaining_coords = np.argwhere(selection_mask).astype(np.int32)
      re_np = np.asarray(r_ext_t, dtype=np.int32)
      if has_tg:
        al_pre, post_st, tg_off, post_off = _compute_targeting_offsets(
            remaining_coords,
            step_t,
            patch_size_t,
            pre_shape_t,
            post_shape_t,
            pre_tg_np,
            pre_targeting_step,
            post_tg_np,
            post_targeting_step,
        )
      else:
        al_pre = post_st = (remaining_coords * step_arr[None, :]).astype(
            np.int32
        )
        tg_off = post_off = np.zeros_like(post_st)

      n_rem = remaining_coords.shape[0]
      _append_sparse_patches(
          sp_int_bucket,
          sp_bnd_bucket,
          base_patch_spec,
          step_t,
          pre_idx=np.zeros((n_rem,), dtype=np.int32),
          post_idx=np.zeros((n_rem,), dtype=np.int32),
          orig_pre_st=al_pre - re_np[None, :],
          post_st=post_st,
          dst_flat=flat_out_grid[
              tuple(remaining_coords[:, d] for d in range(dim))
          ],
          net_xy=(
              (tg_off - post_off)[:, ::-1].astype(np.float32)
              if has_tg
              else None
          ),
          pair_shapes_2d=pair_shapes[0],
          pre_cov_arr=pre_cov_arr,
          post_cov_arr=post_cov_arr,
          can_classify_interior=can_classify_interior,
          pre_cell_masked=pre_cell_masked_np,
          post_cell_masked=post_cell_masked_np,
      )

    bnd_mode = 'masked_padfield' if has_mask else 'unmasked'
    if use_stride_tiles:
      bucket_plan = [
          (int_bucket, base_tile_spec, 'interior_zncc', progress_fn),
          (bnd_bucket, base_tile_spec, bnd_mode, progress_fn),
      ]
    else:
      bucket_plan = [
          (sp_int_bucket, base_patch_spec, 'interior_zncc', progress_fn),
          (sp_bnd_bucket, base_patch_spec, bnd_mode, progress_fn),
      ]

    out_dev = self._dispatch_tile_buckets(
        pre_stack_padded,
        post_stack,
        bucket_plan,
        n_out_total=n_out_total,
        num_channels=output.shape[0],
        batch_size=batch_size,
        mask_stacks_fn=_make_valid_masks,
    ).reshape(output.shape)
    logging.info('Flow field estimation complete.')
    return out_dev if return_jax_array else np.asarray(out_dev)

  def flow_field(
      self,
      pre_image: Array,
      post_image: Array,
      patch_size: int | Sequence[int],
      step: int | Sequence[int],
      pre_mask=None,
      post_mask=None,
      mask_only_for_patch_selection=False,
      selection_mask=None,
      max_masked=0.75,
      batch_size=4096,
      post_patch_size: int | Sequence[int] | None = None,
      pre_targeting_field: Array | None = None,
      pre_targeting_step: int | Sequence[int] | None = None,
      post_targeting_field: Array | None = None,
      post_targeting_step: int | Sequence[int] | None = None,
      progress_fn: Callable[[list[T]], Iterator[T]] = _silent_fn,
      max_shift: int | Sequence[int] | None = None,
      return_jax_array: bool = False,
  ):
    """Computes the flow field from post to pre.

    The flow is computed using masked cross-correlation.

    Args:
      pre_image: 1st n-dim image input to cross-correlation (yx)
      post_image: 2nd n-dim image input for cross-correlation (yx)
      patch_size: size of patches to correlate (yx)
      step: step at which to sample patches to correlate (yx)
      pre_mask: optional mask for the 1st image (yx)
      post_mask: optional mask for the 2nd image (yx)
      mask_only_for_patch_selection: whether to only use mask to decide for
        which patch pairs to compute flow
      selection_mask: optional mask of the same shape as the output flow field,
        in which positive entries indicate flow entries that need to be
        computed; locations corresponding to negative values in the mask will be
        filled with nans.
      max_masked: max. fraction of image pixels to be masked within a patch for
        the patch to be considered for flow computation
      batch_size: number of patches to process at the same time; larger values
        are generally more efficient
      post_patch_size: patch size to use for 'post_image'; if not specified,
        'patch_size' is used for both pre and post images
      pre_targeting_field: dense xy[z] vector field with precomputed flows used
        to target the location of 'pre' patches; typically from a prior run of
        'flow_field'
      pre_targeting_step: step size at which 'pre_targeting_field' values were
        sampled (same units as 'step', yx order)
      post_targeting_field: like 'pre_targeting_field', but for shifting the
        'post_image' patches
      post_targeting_step: step size at which 'post_targeting_field' values were
        sampled (same units as 'step', yx order)
      progress_fn: function taking a list of batches of 'post' z[yx] start
        positions to process; can be used with tqdm to track progress
      max_shift: optional max allowed shift magnitude in pixels along each axis
        (yx); when specified and post_patch_size == patch_size, uses
        Overlap-Save cross-correlation with stride-cell decomposition instead of
        full-patch clipped correlation (ignored when post_patch_size !=
        patch_size, where the asymmetric patch sizes define the search window)
      return_jax_array: whether to return a device-backed jax.Array

    Returns:
      Flow field calculated from 'post' to 'pre' at reduced resolution grid
      locations indicated by '(post_)patch_size' and 'step'. The order of the
      flow vector components is *opposite* of the image dimension order.
    """
    dim = pre_image.ndim
    assert dim == post_image.ndim
    patch_size_t, step_t, max_shift_t, min_dist_t, peak_rad_t, r_ext_t = (
        self._resolve_params(dim, patch_size, step, max_shift)
    )
    post_patch_size_t = (
        patch_size_t
        if post_patch_size is None
        else _as_int_tuple(post_patch_size, dim)
    )
    if pre_targeting_step is not None:
      pre_targeting_step = _as_int_tuple(pre_targeting_step, dim)
    if post_targeting_step is not None:
      post_targeting_step = _as_int_tuple(post_targeting_step, dim)

    out_shape_t = tuple(
        max(0, int((s - (p - st)) // st))
        for s, p, st in zip(post_image.shape, post_patch_size_t, step_t)
    )
    out_sel = tuple(slice(0, s) for s in out_shape_t)
    output = np.full(
        [self.non_spatial_flow_channels + dim] + list(out_shape_t),
        np.nan,
        dtype=np.float32,
    )
    if any(o <= 0 for o in out_shape_t):
      return jnp.asarray(output) if return_jax_array else output

    if selection_mask is None:
      selection_mask = np.ones(out_shape_t, dtype=bool)
    else:
      selection_mask = np.asarray(selection_mask, dtype=bool)[out_sel].copy()

    input_sharding = next(
        (
            a.sharding
            for a in (pre_image, post_image, pre_mask, post_mask)
            if isinstance(a, jax.Array)
        ),
        None,
    )

    def _to_input_dev(arr: Array) -> jnp.ndarray:
      if input_sharding is not None:
        return jax.device_put(arr, input_sharding)
      return jnp.asarray(arr)

    def _apply_mask_selection(
        mask_arr: Array | None, psize_t: tuple[int, ...]
    ) -> tuple[jnp.ndarray | None, np.ndarray | None, np.ndarray | None]:
      if mask_arr is None:
        return None, None, None
      if mask_arr.size < 2**32 and dim in (2, 3):
        m_dev = _to_input_dev(mask_arr)
        inv, unm, cell = _overlap_save.mask_patch_selection_jit(
            m_dev,
            patch_size_t=psize_t,
            step_t=step_t,
            out_shape=out_shape_t,
            max_masked=float(max_masked),
        )
        inv_np = np.asarray(inv)
        inv_sel = tuple(slice(0, d) for d in inv_np.shape)
        selection_mask[inv_sel][inv_np] = False
        if mask_only_for_patch_selection:
          return None, None, None
        return (
            m_dev,
            np.asarray(unm),
            None if cell is None else np.asarray(cell > 0),
        )
      s = geom_utils.query_integral_image(
          _integral_image(mask_arr), psize_t, step_t  # pyrefly: ignore[bad-argument-type]
      )
      inv_np = (s / np.prod(psize_t) >= max_masked)[out_sel]
      inv_sel = tuple(slice(0, d) for d in inv_np.shape)
      selection_mask[inv_sel][inv_np] = False
      if mask_only_for_patch_selection:
        return None, None, None
      return _to_input_dev(mask_arr), np.asarray(s[out_sel] == 0), None

    pre_mask_dev, pre_unmasked_np, pre_cell_masked_np = _apply_mask_selection(
        pre_mask, patch_size_t
    )
    post_mask_dev, post_unmasked_np, post_cell_masked_np = (
        _apply_mask_selection(post_mask, post_patch_size_t)
    )

    if max_shift_t is not None and patch_size_t == post_patch_size_t:
      assert r_ext_t is not None
      return self._flow_field_overlap_save(
          pre_dev=_to_input_dev(pre_image),
          post_dev=_to_input_dev(post_image),
          patch_size_t=patch_size_t,
          step_t=step_t,
          max_shift_t=max_shift_t,
          min_dist_t=min_dist_t,
          peak_rad_t=peak_rad_t,
          r_ext_t=r_ext_t,
          pre_mask_dev=pre_mask_dev,
          post_mask_dev=post_mask_dev,
          pre_cell_masked_np=pre_cell_masked_np,
          post_cell_masked_np=post_cell_masked_np,
          selection_mask=selection_mask,
          batch_size=batch_size,
          pre_targeting_field=pre_targeting_field,
          pre_targeting_step=pre_targeting_step,
          post_targeting_field=post_targeting_field,
          post_targeting_step=post_targeting_step,
          progress_fn=progress_fn,
          output=output,
          return_jax_array=return_jax_array,
      )

    if pre_targeting_field is not None:
      pre_targeting_field = np.asarray(pre_targeting_field)
    if post_targeting_field is not None:
      post_targeting_field = np.asarray(post_targeting_field)

    oyx = np.argwhere(selection_mask)
    logging.info('Starting flow estimation for %d patches.', oyx.shape[0])
    if oyx.shape[0] == 0:
      logging.info('Flow field estimation complete.')
      return jnp.asarray(output) if return_jax_array else output

    pre_image_dev = _to_input_dev(pre_image)
    post_image_dev = _to_input_dev(post_image)

    patch_offset = (
        (np.asarray(patch_size_t) - np.asarray(post_patch_size_t)) // 2
    )[np.newaxis, :].astype(int)
    all_post_starts = oyx * np.asarray(step_t).reshape((1, -1))
    all_pre_starts = np.maximum(all_post_starts - patch_offset, 0).astype(int)

    all_pre_starts, all_tg_offsets = _compute_targeted_starts(
        all_pre_starts,
        patch_size_t,
        pre_image.shape,
        pre_targeting_field,
        pre_targeting_step,
    )
    all_post_starts, all_post_offsets = _compute_targeted_starts(
        all_post_starts,
        post_patch_size_t,
        post_image.shape,
        post_targeting_field,
        post_targeting_step,
    )
    all_pre_starts = np.maximum(all_pre_starts, 0).astype(int)
    all_post_starts = np.maximum(all_post_starts, 0).astype(int)

    def _patches_unmasked(
        m_dev: jnp.ndarray | None,
        unm_grid: np.ndarray | None,
        starts: np.ndarray,
        psize_t: tuple[int, ...],
        grid_aligned: bool,
    ) -> np.ndarray:
      if m_dev is None:
        return np.ones(oyx.shape[0], dtype=bool)
      max_end = (np.asarray(out_shape_t, dtype=np.int64) - 1) * np.asarray(
          step_t, dtype=np.int64
      ) + np.asarray(psize_t, dtype=np.int64)
      if (
          grid_aligned
          and unm_grid is not None
          and unm_grid.shape == out_shape_t
          and np.all(max_end <= np.asarray(m_dev.shape, dtype=np.int64))
      ):
        return unm_grid[tuple(oyx.T)]
      ii = np.asarray(_integral_image(m_dev))
      return _query_integral_image_boxes(ii, starts, psize_t) == 0

    has_masks = pre_mask_dev is not None or post_mask_dev is not None
    batch_specs: list[tuple[np.ndarray, bool]] = []
    if has_masks:
      is_unmasked = _patches_unmasked(
          pre_mask_dev,
          pre_unmasked_np,
          all_pre_starts,
          patch_size_t,
          grid_aligned=(
              all_tg_offsets is None and patch_size_t == post_patch_size_t
          ),
      ) & _patches_unmasked(
          post_mask_dev,
          post_unmasked_np,
          all_post_starts,
          post_patch_size_t,
          grid_aligned=(all_post_offsets is None),
      )
      unmasked_idx = np.flatnonzero(is_unmasked)
      masked_idx = np.flatnonzero(~is_unmasked)
      for start_i in range(0, len(unmasked_idx), batch_size):
        batch_specs.append((unmasked_idx[start_i : start_i + batch_size], True))
      for start_i in range(0, len(masked_idx), batch_size):
        batch_specs.append((masked_idx[start_i : start_i + batch_size], False))
    else:
      all_idx = np.arange(oyx.shape[0])
      for start_i in range(0, len(all_idx), batch_size):
        batch_specs.append((all_idx[start_i : start_i + batch_size], False))

    pos_batches: list[Any] = [oyx[idx] for idx, _ in batch_specs]
    for batch_i, pos_zyx in enumerate(progress_fn(pos_batches)):
      idx, use_unmasked_zncc = batch_specs[batch_i]
      pos_zyx = np.asarray(pos_zyx)
      real_batch_size = len(idx)
      pad_idx = (
          np.pad(idx, (0, batch_size - real_batch_size), mode='edge')
          if real_batch_size < batch_size
          else idx
      )
      pre_starts = all_pre_starts[pad_idx]
      post_starts = all_post_starts[pad_idx]

      starts_sharding = pre_image_dev.sharding
      pre_starts_dev = jax.device_put(pre_starts, starts_sharding)
      post_starts_dev = jax.device_put(post_starts, starts_sharding)

      logging.info('.. estimating %d patches.', real_batch_size)
      if use_unmasked_zncc:
        peaks = np.asarray(
            batched_xcorr_peaks_unmasked_zncc(
                pre_image_dev,
                post_image_dev,
                patch_size_t,
                pre_starts_dev,
                self._mean,
                post_patch_size=post_patch_size_t,
                min_distance=min_dist_t,
                peak_radius=peak_rad_t,
                post_starts=post_starts_dev,
            )
        )
      else:
        peaks = np.asarray(
            batched_xcorr_peaks(
                pre_image_dev,
                post_image_dev,
                pre_mask_dev,
                post_mask_dev,
                patch_size_t,
                pre_starts_dev,
                self._mean,
                post_patch_size=post_patch_size_t,
                min_distance=min_dist_t,
                peak_radius=peak_rad_t,
                post_starts=post_starts_dev,
            )
        )
      logging.info('.. done.')

      peaks = peaks[:real_batch_size].copy()
      if all_tg_offsets is not None:
        peaks[:, :dim] += all_tg_offsets[idx, ::-1]
      if all_post_offsets is not None:
        peaks[:, :dim] -= all_post_offsets[idx, ::-1]
      output[(slice(None), *pos_zyx.T)] = peaks.T

    logging.info('Flow field estimation complete.')
    return jnp.asarray(output) if return_jax_array else output

  def flow_field_z_stack(
      self,
      image_stack: Array,
      z_pairs: Sequence[tuple[int, int]],
      patch_size: int | Sequence[int],
      step: int | Sequence[int],
      mask_stack: Array | None = None,
      mask_only_for_patch_selection: bool = False,
      selection_masks: Sequence[Array | None] | None = None,
      max_masked: float = 0.75,
      batch_size: int = 4096,
      max_shift: int | Sequence[int] | None = None,
      return_jax_array: bool = False,
      z_chunk_size: int | None = None,
  ) -> Array:
    """Computes flow fields across Z-section pairs in fused multi-tile batches.

    Args:
      image_stack: [Z, y, x] (or [Z, z, y, x]) stack of section images
      z_pairs: sequence of (z_prev, z_curr) indices into axis 0 of image_stack
      patch_size: size of patches to correlate (yx)
      step: step at which to sample patches to correlate (yx)
      mask_stack: optional [Z, ...] boolean mask stack matching image_stack
      mask_only_for_patch_selection: whether to only use mask for patch
        selection
      selection_masks: optional per-pair sequence of selection masks
      max_masked: max fraction of masked pixels allowed in an active patch
      batch_size: max patches per batch per device
      max_shift: optional max allowed shift magnitude along each spatial axis
      return_jax_array: whether to return a device-backed jax.Array
      z_chunk_size: optional max Z span per device chunk

    Returns:
      [2 + dim, len(z_pairs), *out_shape] flow field array
    """
    dim = image_stack.ndim - 1
    assert dim in (2, 3)
    patch_size_t, step_t, max_shift_t, min_dist_t, peak_rad_t, r_ext_t = (
        self._resolve_params(dim, patch_size, step, max_shift)
    )
    img_shape_t = tuple(int(x) for x in image_stack.shape[1:])
    out_shape_t = tuple(
        max(0, int((s - (p - st)) // st))
        for s, p, st in zip(img_shape_t, patch_size_t, step_t)
    )
    num_channels = self.non_spatial_flow_channels + dim
    pairs_list = [(int(zp), int(zc)) for zp, zc in z_pairs]
    n_pairs_total = len(pairs_list)
    if n_pairs_total == 0 or any(o <= 0 for o in out_shape_t):
      empty = np.full(
          (num_channels, n_pairs_total) + out_shape_t, np.nan, dtype=np.float32
      )
      return jnp.asarray(empty) if return_jax_array else empty

    can_tile = max_shift_t is not None and all(
        p % s == 0 for p, s in zip(patch_size_t, step_t)
    )
    if not can_tile:
      flows = [
          self.flow_field(
              image_stack[zp],
              image_stack[zc],
              patch_size=patch_size_t,
              step=step_t,
              pre_mask=None if mask_stack is None else mask_stack[zp],
              post_mask=None if mask_stack is None else mask_stack[zc],
              mask_only_for_patch_selection=mask_only_for_patch_selection,
              selection_mask=None
              if selection_masks is None
              else selection_masks[i],
              max_masked=max_masked,
              batch_size=batch_size,
              max_shift=max_shift_t,
              return_jax_array=return_jax_array,
          )
          for i, (zp, zc) in enumerate(pairs_list)
      ]
      if return_jax_array:
        sharding = jnp.asarray(flows[0]).sharding
        return jnp.stack(
            [jax.device_put(jnp.asarray(f), sharding) for f in flows], axis=1
        )
      return np.stack([np.asarray(f) for f in flows], axis=1)

    slice_bytes = max(1, int(np.prod(img_shape_t)) * image_stack.dtype.itemsize)
    auto_z_span = max(2, (256 * 1024 * 1024) // slice_bytes)
    max_z_span = (
        max(2, min(int(z_chunk_size), auto_z_span))
        if z_chunk_size is not None
        else auto_z_span
    )

    chunks: list[list[int]] = []
    cur_indices: list[int] = []
    cur_z_set: set[int] = set()
    for p_idx, (zp, zc) in enumerate(pairs_list):
      if not cur_indices or len(cur_z_set | {zp, zc}) <= max_z_span:
        cur_indices.append(p_idx)
        cur_z_set |= {zp, zc}
      else:
        chunks.append(cur_indices)
        cur_indices = [p_idx]
        cur_z_set = {zp, zc}
    if cur_indices:
      chunks.append(cur_indices)

    assert max_shift_t is not None and r_ext_t is not None
    backend = _infer_backend(image_stack)
    k_t = tuple(p // s for p, s in zip(patch_size_t, step_t))
    has_mask = mask_stack is not None and not mask_only_for_patch_selection
    b_t = _overlap_save.select_tile_shape(
        out_shape_t,
        k_t,
        step_t,
        r_ext_t,
        backend=backend,
        tile_size=self._tile_size,
    )
    pad_widths = tuple((re, re) for re in r_ext_t)
    base_tile_spec = self._make_tile_spec(
        step_t=step_t,
        k_t=k_t,
        b_t=b_t,
        r_ext_t=r_ext_t,
        min_dist_t=min_dist_t,
        peak_rad_t=peak_rad_t,
        max_shift_t=max_shift_t,
        backend=backend,
    )
    base_sparse_spec = self._make_tile_spec(
        step_t=patch_size_t,
        r_ext_t=r_ext_t,
        min_dist_t=min_dist_t,
        peak_rad_t=peak_rad_t,
        max_shift_t=max_shift_t,
        backend=backend,
    )
    pre_win_arr = np.asarray(base_tile_spec.pre_win_shape, dtype=np.int32)
    post_win_arr = np.asarray(base_tile_spec.post_win_shape, dtype=np.int32)
    step_arr = np.asarray(step_t, dtype=np.int32)
    re_arr = np.asarray(r_ext_t, dtype=np.int32)
    img_shape_arr = np.asarray(img_shape_t, dtype=np.int32)
    n_out_slice = int(np.prod(out_shape_t))
    flat_slice_grid = np.arange(n_out_slice, dtype=np.int32).reshape(
        out_shape_t
    )
    out_sel = tuple(slice(0, o) for o in out_shape_t)
    sparse_tile_thresh = max(
        1,
        base_tile_spec.tile_fft_elems
        // (2 * max(1, base_sparse_spec.tile_fft_elems)),
    )
    spatial_tiles = list(
        itertools.product(
            *_overlap_save.build_tile_axis_ranges(out_shape_t, b_t)
        )
    )
    pair_img_shapes = np.stack([img_shape_arr, img_shape_arr], axis=0)
    spatial_axes = tuple(range(1, dim + 1))
    bnd_tile_mode = 'masked_padfield' if has_mask else 'unmasked'

    chunk_outputs = []
    for p_indices in chunks:
      n_p = len(p_indices)
      unique_z = sorted(
          {pairs_list[i][0] for i in p_indices}
          | {pairs_list[i][1] for i in p_indices}
      )
      n_z = len(unique_z)
      z_to_local = {z: loc for loc, z in enumerate(unique_z)}
      zp_arr = np.asarray(
          [z_to_local[pairs_list[i][0]] for i in p_indices], dtype=np.int32
      )
      zc_arr = np.asarray(
          [z_to_local[pairs_list[i][1]] for i in p_indices], dtype=np.int32
      )

      img_chunk_dev = _gather_z_slices(image_stack, unique_z)
      pre_stack_padded = jnp.pad(
          img_chunk_dev,
          ((0, 0),) + pad_widths,
          mode='constant',
          constant_values=0,
      )

      sel_np = np.ones((n_p,) + out_shape_t, dtype=bool)
      if selection_masks is not None:
        for loc_i, orig_i in enumerate(p_indices):
          sm = selection_masks[orig_i]
          if sm is not None:
            sel_np[loc_i] = np.asarray(sm)[out_sel]

      cell_masked_np: np.ndarray | None = None
      mask_chunk_dev: jnp.ndarray | None = None
      if mask_stack is not None:
        mask_chunk_dev = _gather_z_slices(mask_stack, unique_z)
        inv_dev, _, cell_dev = _overlap_save.vmap_mask_patch_selection_jit(
            mask_chunk_dev,
            patch_size_t=patch_size_t,
            step_t=step_t,
            out_shape=out_shape_t,
            max_masked=float(max_masked),
        )
        inv_np = np.asarray(inv_dev)
        sel_np &= (~inv_np[zp_arr]) & (~inv_np[zc_arr])
        if cell_dev is not None and has_mask:
          cell_masked_np = np.asarray(cell_dev > 0)

      n_out_chunk = n_p * n_out_slice
      if not np.any(sel_np):
        empty_shape = (num_channels, n_p) + out_shape_t
        chunk_outputs.append(
            jnp.full(empty_shape, jnp.nan, dtype=jnp.float32)
            if return_jax_array
            else np.full(empty_shape, np.nan, dtype=np.float32)
        )
        continue

      cov_arr = _mask_coverage(
          img_shape_arr, cell_masked_np, step_arr, spatial_slice=slice(1, None)
      )
      can_classify = (not has_mask) or (cell_masked_np is not None)
      int_bucket = _overlap_save.TileBucket()
      bnd_bucket = _overlap_save.TileBucket()
      sp_int_bucket = _overlap_save.TileBucket()
      sp_bnd_bucket = _overlap_save.TileBucket()

      for tile_spec in spatial_tiles:
        g0 = np.asarray([ts[0] for ts in tile_spec], dtype=np.int32)
        own_slc = tuple(slice(ts[1], ts[2]) for ts in tile_spec)
        out_slc = tuple(slice(ts[3], ts[4]) for ts in tile_spec)
        out_start = np.asarray([ts[3] for ts in tile_spec], dtype=np.int32)
        tile_cap_patches = int(np.prod([ts[2] - ts[1] for ts in tile_spec]))
        owned_sel_p = sel_np[(slice(None),) + out_slc]
        patch_counts_p = np.sum(owned_sel_p, axis=spatial_axes)
        active_p = patch_counts_p > 0
        if not np.any(active_p):
          continue

        orig_pre_st = g0 * step_arr - re_arr
        pre_tile_st = orig_pre_st + re_arr
        post_tile_st = g0 * step_arr
        orig_pre_end = orig_pre_st + pre_win_arr
        post_end = post_tile_st + post_win_arr
        geom_ok = bool(
            np.all(orig_pre_st >= 0)
            and np.all(orig_pre_end <= cov_arr)
            and np.all(post_tile_st >= 0)
            and np.all(post_end <= cov_arr)
        )

        if not has_mask:
          tile_int_p = active_p if geom_ok else np.zeros(n_p, dtype=bool)
        elif cell_masked_np is not None and geom_ok:
          pre_c_slc = tuple(
              slice(
                  int(orig_pre_st[d] // step_t[d]),
                  int((orig_pre_end[d] - 1) // step_t[d]) + 1,
              )
              for d in range(dim)
          )
          post_c_slc = tuple(
              slice(
                  int(post_tile_st[d] // step_t[d]),
                  int((post_end[d] - 1) // step_t[d]) + 1,
              )
              for d in range(dim)
          )
          z_pre_bad = np.any(
              cell_masked_np[(slice(None),) + pre_c_slc], axis=spatial_axes
          )
          z_post_bad = np.any(
              cell_masked_np[(slice(None),) + post_c_slc], axis=spatial_axes
          )
          tile_int_p = active_p & (~z_pre_bad[zp_arr]) & (~z_post_bad[zc_arr])
        else:
          tile_int_p = np.zeros(n_p, dtype=bool)

        allow_sparse = (selection_masks is not None) or (
            patch_counts_p < tile_cap_patches
        )
        sparse_p = (
            active_p & allow_sparse & (patch_counts_p <= sparse_tile_thresh)
        )
        dense_p = active_p & (~sparse_p)

        for mask_p, bkt in (
            (dense_p & tile_int_p, int_bucket),
            (dense_p & (~tile_int_p), bnd_bucket),
        ):
          pids = np.flatnonzero(mask_p).astype(np.int32)
          cnt = int(pids.shape[0])
          if cnt == 0:
            continue
          dst_blk = np.full((cnt,) + b_t, n_out_chunk, dtype=np.int32)
          base_off = pids.reshape((cnt,) + (1,) * dim) * n_out_slice
          dst_blk[(slice(None),) + own_slc] = np.where(
              owned_sel_p[pids],
              base_off + flat_slice_grid[out_slc][np.newaxis, ...],
              n_out_chunk,
          )
          bkt.append(
              zp_arr[pids],
              zc_arr[pids],
              np.broadcast_to(pre_tile_st, (cnt, dim)),
              np.broadcast_to(post_tile_st, (cnt, dim)),
              np.broadcast_to(pair_img_shapes, (cnt, 2, dim)),
              dst_blk,
          )

        sp_pids = np.flatnonzero(sparse_p).astype(np.int32)
        if sp_pids.shape[0] > 0:
          sp_local = np.argwhere(owned_sel_p[sp_pids]).astype(np.int32)
          pids_m = sp_pids[sp_local[:, 0]]
          global_coord = sp_local[:, 1:] + out_start[np.newaxis, :]
          post_st_m = (global_coord * step_arr[np.newaxis, :]).astype(np.int32)
          flat_coord_m = flat_slice_grid[
              tuple(global_coord[:, d] for d in range(dim))
          ]
          _append_sparse_patches(
              sp_int_bucket,
              sp_bnd_bucket,
              base_sparse_spec,
              step_t,
              pre_idx=zp_arr[pids_m],
              post_idx=zc_arr[pids_m],
              orig_pre_st=post_st_m - re_arr[np.newaxis, :],
              post_st=post_st_m,
              dst_flat=(pids_m * n_out_slice + flat_coord_m).astype(np.int32),
              net_xy=None,
              pair_shapes_2d=pair_img_shapes,
              pre_cov_arr=cov_arr,
              post_cov_arr=cov_arr,
              can_classify_interior=can_classify,
              pre_cell_masked=cell_masked_np,
              post_cell_masked=cell_masked_np,
              per_slice_cells=True,
              known_interior=tile_int_p[pids_m],
          )

      def _make_chunk_masks(
          m_dev: jnp.ndarray | None = mask_chunk_dev,
          nz: int = n_z,
          pre_sharding: jax.sharding.Sharding = pre_stack_padded.sharding,
          post_sharding: jax.sharding.Sharding = img_chunk_dev.sharding,
      ) -> tuple[jnp.ndarray, jnp.ndarray]:
        assert m_dev is not None
        return (
            _overlap_save.build_valid_mask_stack(
                m_dev, nz, img_shape_t, pad_widths, sharding=pre_sharding
            ),
            _overlap_save.build_valid_mask_stack(
                m_dev, nz, img_shape_t, sharding=post_sharding
            ),
        )

      chunk_dev = self._dispatch_tile_buckets(
          pre_stack_padded,
          img_chunk_dev,
          [
              (int_bucket, base_tile_spec, 'interior_zncc', _silent_fn),
              (sp_int_bucket, base_sparse_spec, 'interior_zncc', _silent_fn),
              (bnd_bucket, base_tile_spec, bnd_tile_mode, _silent_fn),
              (sp_bnd_bucket, base_sparse_spec, bnd_tile_mode, _silent_fn),
          ],
          n_out_total=n_out_chunk,
          num_channels=num_channels,
          batch_size=batch_size,
          mask_stacks_fn=_make_chunk_masks if has_mask else None,
      ).reshape((num_channels, n_p) + out_shape_t)
      chunk_outputs.append(
          chunk_dev if return_jax_array else np.asarray(chunk_dev)
      )

    if len(chunk_outputs) == 1:
      return chunk_outputs[0]
    if return_jax_array:
      target_sharding = jnp.asarray(chunk_outputs[0]).sharding
      return jnp.concatenate(
          [
              jax.device_put(jnp.asarray(c), target_sharding)
              for c in chunk_outputs
          ],
          axis=1,
      )
    return np.concatenate([np.asarray(c) for c in chunk_outputs], axis=1)

  def flow_field_batch(
      self,
      pre_images: Sequence[Array],
      post_images: Sequence[Array],
      patch_size: int | Sequence[int],
      step: int | Sequence[int],
      batch_size: int = 4096,
      max_shift: int | Sequence[int] | None = None,
  ) -> list[np.ndarray]:
    """Computes flow fields across heterogeneous 2D/3D image pairs in batch.

    Packs macro-tiles from all (pre_i, post_i) pairs (such as tile-overlap seam
    strips in elastic stitching) into fused Overlap-Save device batches.

    Args:
      pre_images: sequence of 1st n-dim images
      post_images: sequence of 2nd n-dim images
      patch_size: size of patches to correlate
      step: step at which to sample patches
      batch_size: max patches per batch per device
      max_shift: optional max allowed shift magnitude along each axis

    Returns:
      list of [2 + dim, *out_shape_i] float32 NumPy flow arrays
    """
    n_pairs = len(pre_images)
    assert len(post_images) == n_pairs
    if n_pairs == 0:
      return []
    dim = pre_images[0].ndim
    patch_size_t, step_t, max_shift_t, min_dist_t, peak_rad_t, r_ext_t = (
        self._resolve_params(dim, patch_size, step, max_shift)
    )
    can_tile = (
        dim in (2, 3)
        and max_shift_t is not None
        and all(p % s == 0 for p, s in zip(patch_size_t, step_t))
    )
    if not can_tile:
      return [
          np.asarray(
              self.flow_field(
                  pre_images[i],
                  post_images[i],
                  patch_size=patch_size_t,
                  step=step_t,
                  batch_size=batch_size,
                  max_shift=max_shift_t,
              )
          )
          for i in range(n_pairs)
      ]

    assert max_shift_t is not None and r_ext_t is not None
    first_jax = next(
        (
            a
            for a in itertools.chain(pre_images, post_images)
            if isinstance(a, jax.Array)
        ),
        None,
    )
    backend = _infer_backend(pre_images[0] if first_jax is None else first_jax)
    k_t = tuple(p // s for p, s in zip(patch_size_t, step_t))
    num_channels = self.non_spatial_flow_channels + dim

    chunks: list[list[int]] = []
    cur_chunk: list[int] = []
    cur_max_sh = [0] * dim
    for i in range(n_pairs):
      pair_sh = [
          max(int(pre_images[i].shape[d]), int(post_images[i].shape[d]))
          for d in range(dim)
      ]
      cand_sh = [max(cur_max_sh[d], pair_sh[d]) for d in range(dim)]
      if cur_chunk and (len(cur_chunk) + 1) * int(np.prod(cand_sh)) * 4 > (
          256 * 1024 * 1024
      ):
        chunks.append(cur_chunk)
        cur_chunk = [i]
        cur_max_sh = pair_sh
      else:
        cur_chunk.append(i)
        cur_max_sh = cand_sh
    if cur_chunk:
      chunks.append(cur_chunk)

    all_results: list[np.ndarray] = [np.empty(0)] * n_pairs
    for c_indices in chunks:
      valid_indices: list[int] = []
      v_out_shapes: list[tuple[int, ...]] = []
      for idx in c_indices:
        osh = tuple(
            max(0, int((s - (p - st)) // st))
            for s, p, st in zip(post_images[idx].shape, patch_size_t, step_t)
        )
        if all(o > 0 for o in osh):
          valid_indices.append(idx)
          v_out_shapes.append(osh)
        else:
          all_results[idx] = np.full(
              (num_channels,) + osh, np.nan, dtype=np.float32
          )
      if not valid_indices:
        continue

      n_v = len(valid_indices)
      max_out_shape = tuple(
          max(osh[d] for osh in v_out_shapes) for d in range(dim)
      )
      b_t = _overlap_save.select_tile_shape(
          max_out_shape,
          k_t,
          step_t,
          r_ext_t,
          backend=backend,
          tile_size=self._tile_size,
      )
      base_spec = self._make_tile_spec(
          step_t=step_t,
          k_t=k_t,
          b_t=b_t,
          r_ext_t=r_ext_t,
          min_dist_t=min_dist_t,
          peak_rad_t=peak_rad_t,
          max_shift_t=max_shift_t,
          backend=backend,
      )
      post_win_t = base_spec.post_win_shape
      max_pre_sh = tuple(
          max(
              max(int(pre_images[idx].shape[d]) for idx in valid_indices),
              max(int(post_images[idx].shape[d]) for idx in valid_indices),
              post_win_t[d],
          )
          for d in range(dim)
      )
      max_post_sh = tuple(
          max(
              max(int(post_images[idx].shape[d]) for idx in valid_indices),
              post_win_t[d],
          )
          for d in range(dim)
      )
      stack_dtype = np.result_type(
          *[pre_images[idx].dtype for idx in valid_indices],
          *[post_images[idx].dtype for idx in valid_indices],
      )
      if stack_dtype not in (np.uint8, np.uint16, np.float32):
        stack_dtype = np.float32

      pre_stack_np = np.zeros((n_v,) + max_pre_sh, dtype=stack_dtype)
      post_stack_np = np.zeros((n_v,) + max_post_sh, dtype=stack_dtype)
      pair_offsets = np.zeros((n_v + 1,), dtype=np.int32)
      for loc_i, orig_i in enumerate(valid_indices):
        pre_arr = np.asarray(pre_images[orig_i])
        post_arr = np.asarray(post_images[orig_i])
        pre_stack_np[(loc_i,) + tuple(slice(0, s) for s in pre_arr.shape)] = (
            pre_arr
        )
        post_stack_np[
            (loc_i,) + tuple(slice(0, s) for s in post_arr.shape)
        ] = post_arr
        pair_offsets[loc_i + 1] = pair_offsets[loc_i] + int(
            np.prod(v_out_shapes[loc_i])
        )

      n_out_chunk = int(pair_offsets[-1])
      input_sharding = None if first_jax is None else first_jax.sharding
      pre_stack_dev = (
          jax.device_put(pre_stack_np, input_sharding)
          if input_sharding is not None
          else jnp.asarray(pre_stack_np)
      )
      post_stack_dev = (
          jax.device_put(post_stack_np, input_sharding)
          if input_sharding is not None
          else jnp.asarray(post_stack_np)
      )
      pre_stack_padded = jnp.pad(
          pre_stack_dev,
          ((0, 0),) + tuple((re, re) for re in r_ext_t),
          mode='constant',
          constant_values=0,
      )
      int_bucket = _overlap_save.TileBucket()
      bnd_bucket = _overlap_save.TileBucket()
      for loc_i, orig_i in enumerate(valid_indices):
        osh = v_out_shapes[loc_i]
        pre_sh_vec = np.asarray(pre_images[orig_i].shape, dtype=np.int32)
        post_sh_vec = np.asarray(post_images[orig_i].shape, dtype=np.int32)
        _append_dense_pair_tiles(
            int_bucket,
            bnd_bucket,
            base_spec,
            pre_idx=loc_i,
            post_idx=loc_i,
            out_shape=osh,
            out_offset=int(pair_offsets[loc_i]),
            n_out_sentinel=n_out_chunk,
            pair_shapes_3d=np.stack([pre_sh_vec, post_sh_vec], axis=0)[
                None, ...
            ],
            sel_mask=np.ones(osh, dtype=bool),
            pre_cov_arr=pre_sh_vec,
            post_cov_arr=post_sh_vec,
        )

      out_chunk_np = np.asarray(
          self._dispatch_tile_buckets(
              pre_stack_padded,
              post_stack_dev,
              [
                  (int_bucket, base_spec, 'interior_zncc', _silent_fn),
                  (bnd_bucket, base_spec, 'unmasked', _silent_fn),
              ],
              n_out_total=n_out_chunk,
              num_channels=num_channels,
              batch_size=batch_size,
          )
      )
      for loc_i, orig_i in enumerate(valid_indices):
        st_off = int(pair_offsets[loc_i])
        en_off = int(pair_offsets[loc_i + 1])
        all_results[orig_i] = out_chunk_np[:, st_off:en_off].reshape(
            (num_channels,) + v_out_shapes[loc_i]
        )

    return all_results


@functools.partial(
    jax.jit,
    static_argnames=(
        'patch_hw',
        'step_hw',
        'max_shift_hw',
        'z_stride',
        'backend',
        'min_distance',
        'threshold_rel',
        'peak_radius',
    ),
)
def _z_stack_grid_zncc_jit(
    image_stack: jax.Array,
    *,
    patch_hw: tuple[int, int],
    step_hw: tuple[int, int],
    max_shift_hw: tuple[int, int],
    z_stride: int,
    backend: str,
    min_distance: int,
    threshold_rel: float,
    peak_radius: int,
) -> jax.Array:
  """Zero-host-overhead pure-JAX 1-FFT Overlap-Save ZNCC across a Z-stack."""
  n_z, h, w = image_stack.shape
  py, px = patch_hw
  sy, sx = step_hw
  ry, rx = max_shift_hw
  halo = max(min_distance, peak_radius)
  ey, ex = ry + halo, rx + halo
  ky, kx = py // sy, px // sx
  ny = (h - py) // sy + 1
  nx = (w - px) // sx + 1
  my, mx = ny + ky - 1, nx + kx - 1
  use_h, use_w = my * sy, mx * sx
  cell_pre_shape = (sy + 2 * ey, sx + 2 * ex)
  fast_shape = (
      _overlap_save.aligned_fft_len(cell_pre_shape[0], backend=backend),
      _overlap_save.aligned_fft_len(cell_pre_shape[1], backend=backend),
  )
  valid_fft_slice = (
      Ellipsis,
      slice(sy - 1, sy + 2 * ey),
      slice(sx - 1, sx + 2 * ex),
  )
  lag_shape = (2 * ey + 1, 2 * ex + 1)
  n_patches = ny * nx
  n_const = jnp.float32(float(py * px))

  # Retain real trailing image pixels up to (use_h + ey, use_w + ex) before
  # edge-replicating only the truly out-of-bounds halo inside _pair_step.
  pre_end_h = min(h, use_h + ey)
  pre_end_w = min(w, use_w + ex)
  pad_hi_y = max(0, use_h + ey - h)
  pad_hi_x = max(0, use_w + ex - w)
  pre_slices = image_stack[: n_z - z_stride, :pre_end_h, :pre_end_w]
  post_all = image_stack[z_stride:, :use_h, :use_w]

  def _pair_step(_, pair_imgs):
    pre_u, post_u = pair_imgs
    pre_padded = jnp.pad(
        pre_u,
        ((ey, pad_hi_y), (ex, pad_hi_x)),
        mode='edge',
    )
    a_macro = _overlap_save._normalize_macro_window(pre_padded, None)  # pylint: disable=protected-access
    b_macro = _overlap_save._normalize_macro_window(post_u, None)  # pylint: disable=protected-access

    a_cells = _overlap_save._extract_pre_cells(  # pylint: disable=protected-access
        a_macro, (my, mx), step_hw, cell_pre_shape, start_axis=0
    )
    b_cells = _overlap_save._split_post_cells(  # pylint: disable=protected-access
        b_macro, (my, mx), step_hw, start_axis=0
    )
    a_f = jnp.fft.rfftn(a_cells, s=fast_shape, axes=(-2, -1))
    b_f = jnp.fft.rfftn(b_cells[..., ::-1, ::-1], s=fast_shape, axes=(-2, -1))
    sab_cells = jnp.fft.irfftn(a_f * b_f, s=fast_shape, axes=(-2, -1))[
        valid_fft_slice
    ]
    sab_patches = _overlap_save.separable_grid_box_sum(
        sab_cells, (ky, kx), grid_start_axis=0
    ).reshape((n_patches,) + lag_shape)

    sb_scalar = _overlap_save.separable_grid_box_sum(
        jnp.sum(b_cells, axis=(-2, -1)), (ky, kx), grid_start_axis=0
    ).reshape((n_patches, 1, 1))
    sb2_scalar = _overlap_save.separable_grid_box_sum(
        jnp.sum(jnp.square(b_cells), axis=(-2, -1)), (ky, kx), grid_start_axis=0
    ).reshape((n_patches, 1, 1))

    a_and_a2 = jnp.stack([a_macro, jnp.square(a_macro)], axis=0)
    sa_both_full = _overlap_save.van_herk_box_sum_nd(
        a_and_a2, step_hw, (ky, kx), start_axis=1
    )
    sa_both_patches = _overlap_save.strided_windows_nd(
        sa_both_full, (ny, nx), step_hw, lag_shape, start_axis=1
    ).reshape((2, n_patches) + lag_shape)

    xcorr_flat = _overlap_save.zncc_from_moments(
        n_const,
        sab_patches,
        sa_both_patches[0],
        sb_scalar,
        sa_both_patches[1],
        sb2_scalar,
        dim=2,
    )
    peaks = _batched_peaks(
        xcorr_flat,
        (ey, ex),
        min_distance=min_distance,
        threshold_rel=threshold_rel,
        peak_radius=peak_radius,
        max_shift=max_shift_hw,
    )
    # [n_patches, 4] -> [4, ny, nx]
    return None, jnp.transpose(peaks.reshape(ny, nx, 4), (2, 0, 1))

  _, flows_z = jax.lax.scan(_pair_step, None, (pre_slices, post_all))
  # [Z - z_stride, 4, ny, nx] -> [4, Z - z_stride, ny, nx]
  return jnp.transpose(flows_z, (1, 0, 2, 3))


def flow_field_z_stack_fast_jax(
    image_stack: Array,
    patch_size: int | Sequence[int] = (64, 64),
    step: int | Sequence[int] = (32, 32),
    max_shift: int | Sequence[int] = 24,
    z_stride: int = 1,
    *,
    min_distance: int = 2,
    threshold_rel: float = 0.5,
    peak_radius: int = 5,
    return_jax_array: bool = True,
) -> Array:
  """Device-resident zero-host-overhead Overlap-Save Z-stack 2D flow.

  Executes 1-FFT ZNCC across all `(z, z + z_stride)` pairs in a single fused
  `jax.lax.scan` kernel with zero Python tile-bucketing overhead and zero host
  synchronization, keeping inputs and outputs resident in device memory.

  Interior patches whose extended search halo (`max_shift + max(min_distance,
  peak_radius)`) lies within image bounds match
  `JAXMaskedXCorrWithStatsCalculator.flow_field_z_stack`. Border patches whose
  search halo extends outside image bounds use edge-replicated 1-FFT ZNCC
  rather than Padfield masked boundary ZNCC.

  Args:
    image_stack: `[Z, H, W]` image stack (NumPy array or device `jax.Array`)
    patch_size: `(py, px)` or scalar patch size (must be divisible by `step`)
    step: `(sy, sx)` or scalar grid stride
    max_shift: `(ry, rx)` or scalar maximum search shift in pixels
    z_stride: positive integer Z offset between correlated sections
    min_distance: minimum distance between correlation peaks
    threshold_rel: relative peak height threshold
    peak_radius: radius for peak sharpness estimation
    return_jax_array: when True (default), returns a device `jax.Array`

  Returns:
    `[4, max(0, Z - z_stride), ny, nx]` float32 flow array `[dx, dy, sharpness,
    ratio]`.
  """
  p_t = _as_int_tuple(patch_size, 2)
  s_t = _as_int_tuple(step, 2)
  ms_t = _as_int_tuple(max_shift, 2)
  if any(p <= 0 for p in p_t) or any(s <= 0 for s in s_t):
    raise ValueError(
        f'patch_size {p_t} and step {s_t} must be strictly positive.'
    )
  if any(m < 0 for m in ms_t) or min_distance < 0 or peak_radius < 0:
    raise ValueError(
        'max_shift, min_distance, and peak_radius must be non-negative.'
    )
  if p_t[0] % s_t[0] != 0 or p_t[1] % s_t[1] != 0:
    raise ValueError(
        f'patch_size {p_t} must be divisible by step {s_t} for fast grid ZNCC.'
    )
  if z_stride <= 0:
    raise ValueError(f'z_stride must be positive, got {z_stride}.')
  stack_dev = jnp.asarray(image_stack)
  if stack_dev.ndim != 3:
    raise ValueError(
        f'Expected [Z, H, W] image_stack, got shape {stack_dev.shape}.'
    )
  n_z, h, w = stack_dev.shape
  n_pairs = max(0, n_z - int(z_stride))
  ny = max(0, (h - p_t[0]) // s_t[0] + 1)
  nx = max(0, (w - p_t[1]) // s_t[1] + 1)
  if n_pairs == 0 or ny == 0 or nx == 0:
    empty = jnp.empty((4, n_pairs, ny, nx), dtype=jnp.float32)
    return empty if return_jax_array else np.asarray(empty)
  backend = (
      jax.default_backend()
      if isinstance(stack_dev, jax.core.Tracer)
      else _infer_backend(stack_dev)
  )
  out_dev = _z_stack_grid_zncc_jit(
      stack_dev,
      patch_hw=(p_t[0], p_t[1]),
      step_hw=(s_t[0], s_t[1]),
      max_shift_hw=(ms_t[0], ms_t[1]),
      z_stride=int(z_stride),
      backend=backend,
      min_distance=int(min_distance),
      threshold_rel=float(threshold_rel),
      peak_radius=int(peak_radius),
  )
  return out_dev if return_jax_array else np.asarray(out_dev)
