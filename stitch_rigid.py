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
"""Rigid image tile stitching.

Stitching is done in two stages. First, a rough XY offset is estimated between
every pair of nearest neighbor (NN) image tiles. A spring-mass mesh of tiles is
then formed by representing every tile with a unit mass and connecting it
with a Hookean spring to each NN, with the rest spring length determined
by the estimated offset. This system is relaxed to establish an initial position
for every tile based on cross-correlation between tile overlaps.
"""

import collections
from typing import Any, Mapping

import jax
import jax.numpy as jnp
import numpy as np
from scipy import fftpack
from scipy import ndimage
from sofima import flow_field
from sofima import mesh

TileXY = tuple[int, int]
MaskMap = Mapping[TileXY, np.ndarray]
Vector = tuple[int, int] | tuple[int, int, int] | tuple[int] | tuple[Any, ...]


def _estimate_offset(
    a: np.ndarray,
    b: np.ndarray,
    range_limit: float,
    filter_size: int = 10,
    masks: tuple[np.ndarray] | None = None,
) -> tuple[list[float], float]:
  """Estimates the global offset vector between images 'a' and 'b'."""
  # Mask areas with insufficient dynamic range.
  a_mask = (
      ndimage.maximum_filter(a, filter_size)
      - ndimage.minimum_filter(a, filter_size)
  ) < range_limit
  b_mask = (
      ndimage.maximum_filter(b, filter_size)
      - ndimage.minimum_filter(b, filter_size)
  ) < range_limit

  # Apply custom overlap masks
  if masks is not None:
    a_mask |= masks[0]
    b_mask |= masks[1]  # pyrefly: ignore[bad-index]

  mfc = flow_field.JAXMaskedXCorrWithStatsCalculator()
  xo, yo, _, pr = mfc.flow_field(
      a, b, pre_mask=a_mask, post_mask=b_mask, patch_size=a.shape, step=(1, 1),
      batch_size=1
  ).squeeze()
  return [xo, yo], abs(pr)


def _estimate_offset_horiz(
    overlap: int,
    left: np.ndarray,
    right: np.ndarray,
    range_limit: float,
    filter_size: int,
    masks: tuple[np.ndarray] | None = None,
) -> tuple[list[float], float]:
  return _estimate_offset(
      a=left[:, -overlap:],
      b=right[:, :overlap],
      range_limit=range_limit,
      filter_size=filter_size,
      masks=masks
  )


def _estimate_offset_vert(
    overlap: int,
    top: np.ndarray,
    bot: np.ndarray,
    range_limit: float,
    filter_size: int,
    masks: tuple[np.ndarray] | None,
) -> tuple[list[float], float]:
  return _estimate_offset(
      a=top[-overlap:, :],
      b=bot[:overlap, :],
      range_limit=range_limit,
      masks=masks,
      filter_size=filter_size
  )


def _dyn_range_2d(img: jax.Array, filter_size: int) -> jax.Array:
  """Computes 2D max-min dynamic range matching scipy.ndimage reflect mode."""
  img_f32 = img.astype(jnp.float32)
  if filter_size <= 1:
    return jnp.zeros_like(img_f32)
  pad_lo = filter_size // 2
  pad_hi = filter_size - 1 - pad_lo
  padded = jnp.pad(
      img_f32, ((pad_lo, pad_hi), (pad_lo, pad_hi)), mode='symmetric'
  )
  mx = jax.lax.reduce_window(
      padded, -jnp.inf, jax.lax.max, (filter_size, 1), (1, 1), 'VALID'
  )
  mx = jax.lax.reduce_window(
      mx, -jnp.inf, jax.lax.max, (1, filter_size), (1, 1), 'VALID'
  )
  mn = jax.lax.reduce_window(
      padded, jnp.inf, jax.lax.min, (filter_size, 1), (1, 1), 'VALID'
  )
  mn = jax.lax.reduce_window(
      mn, jnp.inf, jax.lax.min, (1, filter_size), (1, 1), 'VALID'
  )
  return mx - mn


_batched_dyn_range_jit = jax.jit(
    jax.vmap(_dyn_range_2d, in_axes=(0, None)),
    static_argnames=('filter_size',),
)


@jax.jit
def _batched_coarse_offset_peaks_jit(
    a_b: jax.Array,
    b_b: jax.Array,
    a_dr_b: jax.Array,
    b_dr_b: jax.Array,
    ma_in: jax.Array | None,
    mb_in: jax.Array | None,
    range_limit: jax.Array,
) -> jax.Array:
  """Computes full-overlap masked ZNCC peaks for a batch of tile seams."""
  a_b = a_b.astype(jnp.float32)
  b_b = b_b.astype(jnp.float32)
  ma_b = a_dr_b < range_limit
  mb_b = b_dr_b < range_limit
  if ma_in is not None and mb_in is not None:
    ma_b = ma_b | ma_in
    mb_b = mb_b | mb_in

  too_masked = (jnp.mean(ma_b, axis=(-2, -1)) >= 0.75) | (
      jnp.mean(mb_b, axis=(-2, -1)) >= 0.75
  )

  def _single_xcorr(a_i, b_i, ma_i, mb_i):
    pm = jnp.nanmean(jnp.where(ma_i, jnp.nan, a_i))
    cm = jnp.nanmean(jnp.where(mb_i, jnp.nan, b_i))
    return flow_field.masked_xcorr(
        a_i - pm, b_i - cm, ma_i, mb_i, use_jax=True, dim=2
    )

  xc = jax.vmap(_single_xcorr)(a_b, b_b, ma_b, mb_b)
  h, w = a_b.shape[1], a_b.shape[2]
  peaks = flow_field._batched_peaks(  # pylint: disable=protected-access
      xc,
      np.array([h - 1, w - 1]),  # pyrefly: ignore[bad-argument-type]
      min_distance=2,
      threshold_rel=0.5,
      peak_radius=5,
  )
  return jnp.where(too_masked[:, jnp.newaxis], jnp.nan, peaks)


_BATCH_BUCKETS = (1, 4, 16, 64, 256)
_MAX_WORKING_SET_BYTES = 1024 * 1024 * 1024  # 1 GiB
_XCORR_BYTES_PER_FFT_ELEM = 8 * 4  # ~8 live float32/complex64 FFT surfaces
_DYN_RANGE_BYTES_PER_ELEM = 4 * 4  # img_f32, padded, mx, mn in _dyn_range_2d


def _max_batch_for_seam_bytes(seam_bytes: int) -> int:
  """Returns the largest bucket in _BATCH_BUCKETS within the memory budget."""
  cap = max(1, _MAX_WORKING_SET_BYTES // max(1, seam_bytes))
  return max((b for b in _BATCH_BUCKETS if b <= cap), default=1)


def _max_xcorr_batch(h: int, w: int) -> int:
  """Estimates the max seam batch size for masked_xcorr on (h, w) overlaps."""
  fast_h = fftpack.next_fast_len(2 * h - 1)
  fast_w = fftpack.next_fast_len(2 * w - 1)
  return _max_batch_for_seam_bytes(fast_h * fast_w * _XCORR_BYTES_PER_FFT_ELEM)


def _max_seam_chunk_size(
    h: int,
    overlaps: tuple[int, ...],
    img_itemsize: int,
    has_masks: bool,
) -> int:
  """Returns the max outer seam chunk keeping resident buffers within budget."""
  max_ov = max(overlaps)
  sum_ov = sum(overlaps)
  img_ov = max_ov + sum(ov for ov in overlaps if ov != max_ov)
  # Resident per seam across a_max_dev/b_max_dev, per-ov slices, float32
  # a_dr/b_dr, and optional bool masks (ma_max_dev/mb_max_dev + per-ov masks).
  bytes_per_seam = 2 * h * (
      img_ov * img_itemsize
      + sum_ov * 4
      + ((max_ov + sum_ov) if has_masks else 0)
  )
  return max(1, _MAX_WORKING_SET_BYTES // max(1, bytes_per_seam))


def _bucket_pad_chunks(
    indices: np.ndarray, max_batch: int = _BATCH_BUCKETS[-1]
) -> list[tuple[jax.Array, int]]:
  """Splits seam indices into <=max_batch chunks padded to _BATCH_BUCKETS."""
  max_bucket = max((b for b in _BATCH_BUCKETS if b <= max_batch), default=1)
  chunks = []
  for st in range(0, indices.size, max_bucket):
    chunk = indices[st : st + max_bucket]
    c_len = int(chunk.size)
    b_pad = next(b for b in _BATCH_BUCKETS if b >= c_len)
    if c_len < b_pad:
      chunk = np.pad(chunk, (0, b_pad - c_len), mode='edge')
    chunks.append((jnp.asarray(chunk, dtype=jnp.int32), c_len))
  return chunks


def _chunked_dyn_range(x_dev: jax.Array, filter_size: int) -> jax.Array:
  """Computes batched dynamic range using memory-capped bucket-padded chunks."""
  h, w = int(x_dev.shape[1]), int(x_dev.shape[2])
  max_batch = _max_batch_for_seam_bytes(h * w * _DYN_RANGE_BYTES_PER_ELEM)
  chunks = [
      _batched_dyn_range_jit(x_dev[ids_dev], filter_size)[:c_len]
      for ids_dev, c_len in _bucket_pad_chunks(
          np.arange(x_dev.shape[0], dtype=np.int32), max_batch=max_batch
      )
  ]
  return chunks[0] if len(chunks) == 1 else jnp.concatenate(chunks, axis=0)


def _clear_all_true_masks(mask: jax.Array | None) -> jax.Array | None:
  """Disables per-seam masking where the overlap region is completely masked."""
  if mask is None:
    return None
  return jnp.where(jnp.all(mask, axis=(-2, -1), keepdims=True), False, mask)


def _select_offset_for_range(
    peaks_by_ov: np.ndarray,
    overlaps: tuple[int, ...],
    axis: int,
    min_overlap: float,
    max_ortho_shift: float,
) -> list[float] | None:
  """Selects the best offset across overlap candidates for one min_range pass."""
  max_idx = -1
  max_pr = 0.0
  estimates: list[list[float]] = []
  for ov_idx, overlap in enumerate(overlaps):
    px, py, _, pr_raw = peaks_by_ov[ov_idx]
    off = [float(px), float(py)] if axis == 0 else [float(py), float(px)]
    off[axis] -= overlap
    pr = abs(float(pr_raw))
    # If a single peak is found, terminate search.
    if pr == 0.0:
      return off
    estimates.append(off)
    # Record the valid offset with maximum peak ratio.
    if (
        pr > max_pr
        and abs(off[1 - axis]) < max_ortho_shift
        and abs(off[axis]) >= min_overlap
    ):
      max_pr = pr
      max_idx = len(estimates) - 1

  min_diff = np.inf
  min_idx = 0
  for i, (off0, off1) in enumerate(zip(estimates, estimates[1:])):
    diff = abs(off1[axis] - off0[axis])
    if (
        diff < min_diff
        and abs(off1[1 - axis]) < max_ortho_shift
        and abs(off1[axis]) >= min_overlap
    ):
      min_diff = diff
      min_idx = i

  # If we found an offset with good consistency between two consecutive
  # estimates, prefer that; otherwise prefer the offset with maximum peak ratio.
  if min_diff < 20:
    return estimates[min_idx + 1]
  if max_idx >= 0:
    return estimates[max_idx]
  return None


def _find_offset(
    estimate_fn: Any,
    pre: np.ndarray,
    post: np.ndarray,
    overlaps: tuple[int, ...],
    min_range: tuple[Any, ...],
    min_overlap: float,
    filter_size: int,
    max_ortho_shift: float,
    axis: int,
    masks: tuple[np.ndarray, np.ndarray] | None = None,
):
  """Serial fallback offset search for a single tile seam."""

  def _is_valid(offset):
    return (
        abs(offset[1 - axis]) < max_ortho_shift
        and abs(offset[axis]) >= min_overlap
    )

  done = False
  offset: Any = (np.inf, np.inf)

  for range_limit in min_range:
    if done:
      break
    max_idx = -1
    max_pr = 0
    estimates = []
    for overlap in overlaps:
      # Mask overlaps if needed
      ov_masks = None
      if masks is not None:
        ma = masks[0][:, -overlap:] if axis == 0 else masks[0][-overlap:, :]
        mb = masks[1][:, :overlap] if axis == 0 else masks[1][:overlap, :]
        # Disable ov masking if overlap region would be completely masked
        ma = np.full_like(ma, fill_value=False) if np.all(ma) else ma
        mb = np.full_like(mb, fill_value=False) if np.all(mb) else mb
        ov_masks = (ma, mb)

      offset, pr = estimate_fn(
          overlap, pre, post, range_limit, filter_size, ov_masks
      )
      offset[axis] -= overlap

      # If a single peak is found, terminate search.
      if pr == 0.0:
        done = True
        break

      estimates.append(offset)

      # Record the valid offset with maximum peak ratio.
      if pr > max_pr and _is_valid(offset):
        max_pr = pr
        max_idx = len(estimates) - 1

    if done:
      break

    min_diff = np.inf
    min_idx = 0
    for i, (off0, off1) in enumerate(zip(estimates, estimates[1:])):
      diff = np.abs(off1[axis] - off0[axis])
      if diff < min_diff and _is_valid(off1):
        min_diff = diff
        min_idx = i

    # If we found an offset with good consistency between two consecutive
    # estimates, prefer that.
    if min_diff < 20:
      offset = estimates[min_idx + 1]
      done = True
    # Otherwise prefer the offset with maximum peak ratio.
    elif max_idx >= 0:
      offset = estimates[max_idx]
      done = True

  if not done or abs(offset[axis]) < min_overlap:
    offset = np.inf, np.inf

  return offset


def _crop_overlap(
    arr: np.ndarray, max_ov: int, axis: int, is_post: bool
) -> np.ndarray:
  if axis == 0:
    return arr[:, :max_ov] if is_post else arr[:, -max_ov:]
  return arr[:max_ov, :].T if is_post else arr[-max_ov:, :].T


def _solve_seam_chunk(
    chunk_seams: list[tuple[int, int, np.ndarray, np.ndarray, Any]],
    overlaps: tuple[int, ...],
    min_range: tuple[Any, ...],
    min_overlap: float,
    filter_size: int,
    max_ortho_shift: float,
    axis: int,
    conn_out: np.ndarray,
) -> None:
  """Solves one memory-bounded chunk of homogeneous-shape seams on device."""
  max_ov = max(overlaps)
  a_max_dev = jnp.asarray(
      np.stack([
          _crop_overlap(pre, max_ov, axis, is_post=False)
          for _, _, pre, _, _ in chunk_seams
      ])
  )
  b_max_dev = jnp.asarray(
      np.stack([
          _crop_overlap(post, max_ov, axis, is_post=True)
          for _, _, _, post, _ in chunk_seams
      ])
  )
  if chunk_seams[0][4] is not None:
    ma_max_dev = jnp.asarray(
        np.stack([
            _crop_overlap(m[0], max_ov, axis, is_post=False)
            for _, _, _, _, m in chunk_seams
        ]),
        dtype=jnp.bool_,
    )
    mb_max_dev = jnp.asarray(
        np.stack([
            _crop_overlap(m[1], max_ov, axis, is_post=True)
            for _, _, _, _, m in chunk_seams
        ]),
        dtype=jnp.bool_,
    )
  else:
    ma_max_dev = None
    mb_max_dev = None

  ov_tensors = []
  for ov in overlaps:
    a_dev = a_max_dev if ov == max_ov else a_max_dev[:, :, -ov:]
    b_dev = b_max_dev if ov == max_ov else b_max_dev[:, :, :ov]
    ma_sub = (
        None
        if ma_max_dev is None
        else (ma_max_dev if ov == max_ov else ma_max_dev[:, :, -ov:])
    )
    mb_sub = (
        None
        if mb_max_dev is None
        else (mb_max_dev if ov == max_ov else mb_max_dev[:, :, :ov])
    )
    ov_tensors.append((
        a_dev,
        b_dev,
        _chunked_dyn_range(a_dev, int(filter_size)),
        _chunked_dyn_range(b_dev, int(filter_size)),
        _clear_all_true_masks(ma_sub),
        _clear_all_true_masks(mb_sub),
        _max_xcorr_batch(int(a_dev.shape[1]), int(a_dev.shape[2])),
    ))
  del ma_max_dev, mb_max_dev

  n_grp = len(chunk_seams)
  done_grp = np.zeros(n_grp, dtype=bool)
  chosen_offsets = np.full((n_grp, 2), np.inf, dtype=np.float64)

  for range_limit in min_range:
    act_local = np.flatnonzero(~done_grp)
    if act_local.size == 0:
      break
    rl_dev = jnp.asarray(float(range_limit), dtype=jnp.float32)
    act_i32 = act_local.astype(np.int32)
    chunks_by_max: dict[int, list[tuple[jax.Array, int]]] = {}

    peaks_dev_per_ov = []
    for a_dev, b_dev, a_dr, b_dr, ma_dev, mb_dev, max_batch in ov_tensors:
      id_chunks = chunks_by_max.get(max_batch)
      if id_chunks is None:
        id_chunks = _bucket_pad_chunks(act_i32, max_batch=max_batch)
        chunks_by_max[max_batch] = id_chunks
      ov_chunks = [
          _batched_coarse_offset_peaks_jit(
              a_dev[ids_dev],
              b_dev[ids_dev],
              a_dr[ids_dev],
              b_dr[ids_dev],
              None if ma_dev is None else ma_dev[ids_dev],
              None if mb_dev is None else mb_dev[ids_dev],
              rl_dev,
          )[:c_len]
          for ids_dev, c_len in id_chunks
      ]
      peaks_dev_per_ov.append(
          ov_chunks[0]
          if len(ov_chunks) == 1
          else jnp.concatenate(ov_chunks, axis=0)
      )
    all_peaks_np = np.asarray(
        jax.device_get(jnp.stack(peaks_dev_per_ov, axis=0))
    )

    for a_pos, g_i in enumerate(act_local):
      off = _select_offset_for_range(
          all_peaks_np[:, a_pos], overlaps, axis, min_overlap, max_ortho_shift
      )
      if off is not None:
        chosen_offsets[g_i] = off
        done_grp[g_i] = True

  for g_i, (x, y, _, _, _) in enumerate(chunk_seams):
    off_xy = chosen_offsets[g_i]
    if (not done_grp[g_i]) or abs(off_xy[axis]) < min_overlap:
      conn_out[:, 0, y, x] = (np.inf, np.inf)
    else:
      conn_out[:, 0, y, x] = off_xy


def _solve_seam_group(
    group_seams: list[tuple[int, int, np.ndarray, np.ndarray, Any]],
    overlaps: tuple[int, ...],
    min_range: tuple[Any, ...],
    min_overlap: float,
    filter_size: int,
    max_ortho_shift: float,
    axis: int,
    conn_out: np.ndarray,
) -> None:
  """Solves a homogeneous-shape group of seams in batched JAX calls."""
  if not group_seams:
    return
  if not min_range:
    for x, y, _, _, _ in group_seams:
      conn_out[:, 0, y, x] = (np.inf, np.inf)
    return

  h = int(group_seams[0][2].shape[axis])
  img_itemsize = max(
      max(pre.dtype.itemsize, post.dtype.itemsize)
      for _, _, pre, post, _ in group_seams
  )
  has_masks = group_seams[0][4] is not None
  chunk_size = _max_seam_chunk_size(h, overlaps, img_itemsize, has_masks)
  for st in range(0, len(group_seams), chunk_size):
    _solve_seam_chunk(
        group_seams[st : st + chunk_size],
        overlaps,
        min_range,
        min_overlap,
        filter_size,
        max_ortho_shift,
        axis,
        conn_out,
    )


def _solve_direction_batched(
    seams: list[tuple[int, int, np.ndarray, np.ndarray, Any]],
    overlaps: Any,
    min_range: tuple[Any, ...],
    min_overlap: float,
    filter_size: int,
    max_ortho_shift: float,
    axis: int,
    conn_out: np.ndarray,
) -> None:
  """Groups compatible seams for batched JAX solving, with serial fallback."""
  overlaps_t = tuple(int(o) for o in overlaps)
  est_fn = _estimate_offset_horiz if axis == 0 else _estimate_offset_vert
  min_dim_req = max(1, int(filter_size))
  can_batch = bool(overlaps_t) and filter_size >= 1
  max_ov = max(overlaps_t) if can_batch else 0
  min_ov = min(overlaps_t) if can_batch else 0

  groups: dict[tuple[int, int], list[Any]] = collections.defaultdict(list)
  for seam in seams:
    x, y, pre, post, masks = seam
    if (
        can_batch
        and pre.shape[axis] == post.shape[axis] >= min_dim_req
        and min_ov >= min_dim_req
        and pre.shape[1 - axis] >= max_ov
        and post.shape[1 - axis] >= max_ov
    ):
      groups[(pre.shape[axis], max_ov)].append(seam)
    else:
      conn_out[:, 0, y, x] = _find_offset(
          est_fn,
          pre,
          post,
          overlaps_t,
          min_range,
          min_overlap,
          filter_size,
          max_ortho_shift,
          axis,
          masks,
      )

  for group_seams in groups.values():
    _solve_seam_group(
        group_seams,
        overlaps_t,
        min_range,
        min_overlap,
        filter_size,
        max_ortho_shift,
        axis,
        conn_out,
    )


def compute_coarse_offsets(
    yx_shape: tuple[int, int],
    tile_map: Mapping[tuple[int, int], np.ndarray],
    overlaps_xy=((200, 300), (200, 300)),
    min_range=(10, 100, 0),
    min_overlap=160,
    filter_size=10,
    mask_map: MaskMap | None = None
) -> tuple[np.ndarray, np.ndarray]:
  """Computes a coarse offset between every neighboring tile pair.

  Args:
    yx_shape: vertical and horizontal number of tiles
    tile_map: maps (x, y) tile coordinate to the tile image
    overlaps_xy: pair of two overlap sequences to try, for NN tiles in the X and
      Y direction, respectively; these overlaps define the number of pixels in
      the given dimension used to compute the offset vector
    min_range: regions with dynamic range smaller than this value will be masked
      in flow estimation; dynamic range is computed within 'filter_size'^2
      patches centered at every pixel; this is useful to improve estimated
      offsets in areas with very low contrast (e.g. due to charging)
    min_overlap: minimum overlap required for the estimate to be considered
      valid
    filter_size: size of the filter to use when evaluating dynamic range
    mask_map: map from (x, y) tile coordinates to boolean arrays (same shape as
      tile images); If present, the elements of the mask evaluating to True
      define the pixels that should be masked during coarse offsets estimation.

  Returns:
    two arrays of shape [2, 1] + yx_shape, where the dimensions are:
      0: computed XY offset (in pixels)
      1: ignored (z dim for compatibility with the mesh solver)
      2: Y position in the tile grid
      3: X position in the tile grid

    The arrays represent the computed offsets between:
      - tiles at (x, y) and (x + 1, y)
      - tiles at (x, y) and (x, y + 1)

    The offsets are computed with the 'post' ((x+1, y) or (x, y+1)) tile
    as the 'moving' image and the 'pre' (x,y) tile as the fixed one. Estimated
    offsets are set to inf if a value compatible with the specified criteria
    could not be obtained. Values that cannot be computed because of missing
    tiles are set to nan.
  """
  min_range_t = tuple(min_range)
  overlaps_x = tuple(int(o) for o in overlaps_xy[0])
  overlaps_y = tuple(int(o) for o in overlaps_xy[1])
  max_ortho_shifts = (
      max(overlaps_y) if overlaps_y else 0,
      max(overlaps_x) if overlaps_x else 0,
  )

  conn_x = np.full((2, 1, yx_shape[0], yx_shape[1]), np.nan)
  seams_x = []
  for x in range(0, yx_shape[1] - 1):
    for y in range(0, yx_shape[0]):
      if not ((x, y) in tile_map and (x + 1, y) in tile_map):
        continue

      left = tile_map[(x, y)]
      right = tile_map[(x + 1, y)]

      # Load and crop overlap masks
      masks_x = None
      if mask_map is not None and overlaps_x:
        ov_width = max(overlaps_x)
        ov_ma = mask_map[(x, y)][:, -ov_width:]
        ov_mb = mask_map[(x + 1, y)][:, :ov_width]
        masks_x = (ov_ma, ov_mb)

      seams_x.append((x, y, left, right, masks_x))
  _solve_direction_batched(
      seams_x,
      overlaps_x,
      min_range_t,
      min_overlap,
      filter_size,
      max_ortho_shifts[0],
      0,
      conn_x,
  )

  conn_y = np.full((2, 1, yx_shape[0], yx_shape[1]), np.nan)
  seams_y = []
  for y in range(0, yx_shape[0] - 1):
    for x in range(0, yx_shape[1]):
      if not ((x, y) in tile_map and (x, y + 1) in tile_map):
        continue

      top = tile_map[(x, y)]
      bot = tile_map[(x, y + 1)]

      # Load and crop overlap masks
      masks_y = None
      if mask_map is not None and overlaps_y:
        ov_width = max(overlaps_y)
        ov_ma = mask_map[(x, y)][-ov_width:]
        ov_mb = mask_map[(x, y + 1)][:ov_width]
        masks_y = (ov_ma, ov_mb)

      seams_y.append((x, y, top, bot, masks_y))
  _solve_direction_batched(
      seams_y,
      overlaps_y,
      min_range_t,
      min_overlap,
      filter_size,
      max_ortho_shifts[1],
      1,
      conn_y,
  )

  return conn_x, conn_y


# TODO(mjanusz): add type aliases for ndarrays
def interpolate_missing_offsets(
    conn: np.ndarray, axis: int, max_r: int = 4
) -> np.ndarray:
  """Estimates missing coarsse offsets.

  Missing offsets are indicated by the value 'inf'. This function
  attempts to replace them with finite values from nearest valid
  horizontal or vertical neighbors.

  Args:
    conn: [2, 1, y, x] coarse offset array; modified in place; see return value
      of compute_coarse_offsets for details
    axis: axis in the 'conn' array along to search for valid nearest neighbors
      (-1 for x, -2 for y)
    max_r: maximum distance along the search axis to search for a valid neighbor

  Returns:
    conn array; might still contain inf if these could not be replaced with
    valid values from neighbors within the search radius
  """

  if conn.ndim != 4:
    raise ValueError('conn array must have rank 4')

  missing = np.isinf(conn[0, 0, ...])
  if not np.any(missing):
    return conn

  for y, x in zip(*np.where(missing)):
    found = []
    point = np.array([0, 0, y, x])
    off = np.array([0, 0, 0, 0])
    for r in range(1, max_r):
      off[axis] = r
      lo = point - off
      hi = point + off

      if lo[axis] >= 0 and np.isfinite(conn[tuple(lo)]):
        lo = lo.tolist()
        lo[0] = slice(None)
        found.append(conn[tuple(lo)])
      if hi[axis] < conn.shape[axis] and np.isfinite(conn[tuple(hi)]):
        hi = hi.tolist()
        hi[0] = slice(None)
        found.append(conn[tuple(hi)])
      if found:
        break

    if found:
      conn[:, 0, y, x] = np.mean(found, axis=0)
  return conn


def elastic_tile_mesh(
    x: jnp.ndarray,
    cx: jnp.ndarray,
    cy: jnp.ndarray,
    k=None,
    stride=None,
    prefer_orig_order=False,
    links=None,
) -> jnp.ndarray:
  """Computes force on nodes of a 2d tile mesh.

  Unused arguments are defined for compatibility with the mesh solver.
  Nonfinite offset components denote unavailable constraints and exert no force.

  Args:
    x: [2, z, y, x] mesh where every node represents a tile
    cx: desired XY offsets between (x, y) and (x+1, y) tiles
    cy: desired XY offsets between (x, y) and (x, y+1) tiles
    k: unused
    stride: unused
    prefer_orig_order: unused
    links: unused

  Returns:
    force field acting on the mesh, same shape as 'x'
  """
  del k, stride, prefer_orig_order, links

  f_tot = jnp.zeros_like(x)
  dx = x[0, :, :, 1:] - x[0, :, :, :-1]
  dy = x[1, :, 1:, :] - x[1, :, :-1, :]
  zeros = jnp.zeros_like(x[0:1, :, :, :-1])

  fx = dx - cx[0, :, :, :-1]  # applies to (0,0)
  f = jnp.concatenate([fx[None, ...], zeros], axis=0)
  f = jnp.nan_to_num(f, posinf=0.0, neginf=0.0)
  f_tot += jnp.pad(f, [[0, 0], [0, 0], [0, 0], [0, 1]])
  f_tot -= jnp.pad(f, [[0, 0], [0, 0], [0, 0], [1, 0]])

  zeros = jnp.zeros_like(x[0:1, :, :-1, :])
  fy = dy - cy[1, :, :-1, :]
  f = jnp.concatenate([zeros, fy[None, ...]], axis=0)
  f = jnp.nan_to_num(f, posinf=0.0, neginf=0.0)
  f_tot += jnp.pad(f, [[0, 0], [0, 0], [0, 1], [0, 0]])
  f_tot -= jnp.pad(f, [[0, 0], [0, 0], [1, 0], [0, 0]])

  zeros = jnp.zeros_like(x[0:1, :, :-1, :])
  dx = x[0, :, 1:, :] - x[0, :, :-1]
  fx = dx - cy[0, :, :-1, :]
  f = jnp.concatenate([fx[None, ...], zeros], axis=0)
  f = jnp.nan_to_num(f, posinf=0.0, neginf=0.0)
  f_tot += jnp.pad(f, [[0, 0], [0, 0], [0, 1], [0, 0]])
  f_tot -= jnp.pad(f, [[0, 0], [0, 0], [1, 0], [0, 0]])

  zeros = jnp.zeros_like(x[0:1, :, :, :-1])
  dy = x[1, :, :, 1:] - x[1, :, :, :-1]
  fy = dy - cx[1, :, :, :-1]
  f = jnp.concatenate([zeros, fy[None, ...]], axis=0)
  f = jnp.nan_to_num(f, posinf=0.0, neginf=0.0)
  f_tot += jnp.pad(f, [[0, 0], [0, 0], [0, 0], [0, 1]])
  f_tot -= jnp.pad(f, [[0, 0], [0, 0], [0, 0], [1, 0]])

  return f_tot


def elastic_tile_mesh_3d(
    x: jnp.ndarray,
    cx: jnp.ndarray,
    cy: jnp.ndarray,
    k=None,
    stride=None,
    prefer_orig_order=False,
    links=None,
) -> jnp.ndarray:
  """Computes force on nodes of a 3d tile mesh.

  Unused arguments are defined for compatibility with the mesh solver.
  Nonfinite offset components denote unavailable constraints and exert no force.

  Args:
    x: [3, z, y, x] mesh where every node represents a tile
    cx: desired XYZ offsets between (x, y, z) and (x+1, y, z) tiles
    cy: desired XYZ offsets between (x, y, z) and (x, y+1, z) tiles
    k: unused
    stride: unused
    prefer_orig_order: unused
    links: unused

  Returns:
    force field acting on the mesh, same shape as 'x'
  """
  del k, stride, prefer_orig_order, links

  f_tot = jnp.zeros_like(x)

  zeros = jnp.zeros_like(x[0:1, :, :, :-1])
  dx = x[0, :, :, 1:] - x[0, :, :, :-1]
  fx = dx - cx[0, :, :, :-1]  # applies to (0,0)
  f = jnp.concatenate([fx[None, ...], zeros, zeros], axis=0)
  f = jnp.nan_to_num(f, posinf=0.0, neginf=0.0)
  f_tot += jnp.pad(f, [[0, 0], [0, 0], [0, 0], [0, 1]])
  f_tot -= jnp.pad(f, [[0, 0], [0, 0], [0, 0], [1, 0]])

  zeros = jnp.zeros_like(x[0:1, :, :-1, :])
  dy = x[1, :, 1:, :] - x[1, :, :-1, :]
  fy = dy - cy[1, :, :-1, :]
  f = jnp.concatenate([zeros, fy[None, ...], zeros], axis=0)
  f = jnp.nan_to_num(f, posinf=0.0, neginf=0.0)
  f_tot += jnp.pad(f, [[0, 0], [0, 0], [0, 1], [0, 0]])
  f_tot -= jnp.pad(f, [[0, 0], [0, 0], [1, 0], [0, 0]])

  # x offset from cy/cz
  zeros = jnp.zeros_like(x[0:1, :, :-1, :])
  dx = x[0, :, 1:, :] - x[0, :, :-1, :]
  fx = dx - cy[0, :, :-1, :]
  f = jnp.concatenate([fx[None, ...], zeros, zeros], axis=0)
  f = jnp.nan_to_num(f, posinf=0.0, neginf=0.0)
  f_tot += jnp.pad(f, [[0, 0], [0, 0], [0, 1], [0, 0]])
  f_tot -= jnp.pad(f, [[0, 0], [0, 0], [1, 0], [0, 0]])

  # y offset from cx/cz
  zeros = jnp.zeros_like(x[0:1, :, :, :-1])
  dy = x[1, :, :, 1:] - x[1, :, :, :-1]
  fy = dy - cx[1, :, :, :-1]
  f = jnp.concatenate([zeros, fy[None, ...], zeros], axis=0)
  f = jnp.nan_to_num(f, posinf=0.0, neginf=0.0)
  f_tot += jnp.pad(f, [[0, 0], [0, 0], [0, 0], [0, 1]])
  f_tot -= jnp.pad(f, [[0, 0], [0, 0], [0, 0], [1, 0]])

  # z offset from cx/cy
  zeros = jnp.zeros_like(x[0:1, :, :, :-1])
  dz = x[2, :, :, 1:] - x[2, :, :, :-1]
  fz = dz - cx[2, :, :, :-1]
  f = jnp.concatenate([zeros, zeros, fz[None, ...]], axis=0)
  f = jnp.nan_to_num(f, posinf=0.0, neginf=0.0)
  f_tot += jnp.pad(f, [[0, 0], [0, 0], [0, 0], [0, 1]])
  f_tot -= jnp.pad(f, [[0, 0], [0, 0], [0, 0], [1, 0]])

  zeros = jnp.zeros_like(x[0:1, :, :-1, :])
  dz = x[2, :, 1:, :] - x[2, :, :-1, :]
  fz = dz - cy[2, :, :-1, :]
  f = jnp.concatenate([zeros, zeros, fz[None, ...]], axis=0)
  f = jnp.nan_to_num(f, posinf=0.0, neginf=0.0)
  f_tot += jnp.pad(f, [[0, 0], [0, 0], [0, 1], [0, 0]])
  f_tot -= jnp.pad(f, [[0, 0], [0, 0], [1, 0], [0, 0]])
  return f_tot


def optimize_coarse_mesh(
    cx,
    cy,
    cfg: mesh.IntegrationConfig | None = None,
    mesh_fn=elastic_tile_mesh,
) -> np.ndarray:
  """Computes rough initial positions of the tiles.

  Args:
    cx: desired XY offsets between (x, y) and (x+1, y) tiles
    cy: desired XY offsets between (x, y) and (x, y+1) tiles
    cfg: integration config to use; if not specified, falls back to reasonable
      default settings
    mesh_fn: function to use to for computing the forces acting
      on mesh nodes

  Returns:
    optimized tile positions as an array of the same shape as cx/cy
  """
  if cfg is None:
    # Default settings expected to be sufficient for usual situations.
    cfg = mesh.IntegrationConfig(
        dt=0.001,
        gamma=0.0,
        k0=0.0,  # unused
        k=0.1,
        stride=(1, 1),  # unused
        num_iters=1000,
        max_iters=100000,
        stop_v_max=0.001,
        dt_max=100,
    )

  def _mesh_force(x, *args, **kwargs):
    return mesh_fn(x, cx, cy, *args, **kwargs)

  res = mesh.relax_mesh(
      # Initial state (all zeros) corresponds to the regular grid
      # layout with no overlap. Significant deviations from it are
      # expected as the overlap is accounted for in the solution.
      np.zeros_like(cx),
      None,
      cfg,
      mesh_force=_mesh_force,
  )

  # Relative offsets from the baseline position as defined above.
  return np.array(res[0])
