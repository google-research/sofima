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
"""Overlap-Save cross-correlation JAX kernels and tiling utilities."""

import collections
from collections.abc import Sequence
import dataclasses
import functools
import itertools
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import scipy.fftpack

Array = np.ndarray | jnp.ndarray


@dataclasses.dataclass(frozen=True)
class TileSpec:
  """Static configuration shared across Overlap-Save macro-tile kernels."""

  step_t: tuple[int, ...]
  k_t: tuple[int, ...]
  b_t: tuple[int, ...]
  r_ext_t: tuple[int, ...]
  pad_pre_lo_t: tuple[int, ...]
  min_distance: tuple[int, ...]
  threshold_rel: float
  peak_radius: tuple[int, ...]
  max_shift_t: tuple[int, ...]
  tile_mode: str = 'unmasked'
  backend: str = 'cpu'

  @property
  def m_t(self) -> tuple[int, ...]:
    return tuple(b + kd - 1 for b, kd in zip(self.b_t, self.k_t))

  @property
  def pre_win_shape(self) -> tuple[int, ...]:
    return tuple(
        m * s + 2 * re
        for m, s, re in zip(self.m_t, self.step_t, self.r_ext_t)
    )

  @property
  def post_win_shape(self) -> tuple[int, ...]:
    return tuple(m * s for m, s in zip(self.m_t, self.step_t))

  @property
  def cell_fft_shape(self) -> tuple[int, ...]:
    return tuple(
        aligned_fft_len(int(s + 2 * re), backend=self.backend)
        for s, re in zip(self.step_t, self.r_ext_t)
    )

  @property
  def tile_fft_elems(self) -> int:
    return int(np.prod(self.m_t)) * int(np.prod(self.cell_fft_shape))


class TileStacks(NamedTuple):
  """Image and optional validity-mask stacks replicated across devices."""

  pre: jnp.ndarray
  post: jnp.ndarray
  valid_pre: jnp.ndarray | None = None
  valid_post: jnp.ndarray | None = None


class TileBatch(NamedTuple):
  """Per-tile index and window metadata sharded/scanned across batches."""

  pre_idx: Any
  post_idx: Any
  pre_start: Any
  post_start: Any
  orig_shape: Any


def _pad_first_axis(
    arr: np.ndarray, pad_n: int, constant_values: int | None = None
) -> np.ndarray:
  """Pads axis 0 of `arr` by `pad_n` entries using edge or constant padding."""
  if pad_n <= 0:
    return arr
  pad_width = [(0, pad_n)] + [(0, 0)] * (arr.ndim - 1)
  if constant_values is not None:
    return np.pad(
        arr, pad_width, mode='constant', constant_values=constant_values
    )
  return np.pad(arr, pad_width, mode='edge')


@dataclasses.dataclass
class TileBucket:
  """Accumulates macro-tile descriptors for a single batched device dispatch."""

  pre_idxs: list[np.ndarray] = dataclasses.field(default_factory=list)
  post_idxs: list[np.ndarray] = dataclasses.field(default_factory=list)
  pre_starts: list[np.ndarray] = dataclasses.field(default_factory=list)
  post_starts: list[np.ndarray] = dataclasses.field(default_factory=list)
  orig_shapes: list[np.ndarray] = dataclasses.field(default_factory=list)
  dst_idxs: list[np.ndarray] = dataclasses.field(default_factory=list)
  net_xys: list[np.ndarray] = dataclasses.field(default_factory=list)

  def append(
      self,
      pre_idx: np.ndarray,
      post_idx: np.ndarray,
      pre_start: np.ndarray,
      post_start: np.ndarray,
      orig_shape: np.ndarray,
      dst_idx: np.ndarray,
      net_xy: np.ndarray | None = None,
  ) -> None:
    """Appends one block of tile descriptors to the bucket."""
    self.pre_idxs.append(pre_idx)
    self.post_idxs.append(post_idx)
    self.pre_starts.append(pre_start)
    self.post_starts.append(post_start)
    self.orig_shapes.append(orig_shape)
    self.dst_idxs.append(dst_idx)
    if net_xy is not None:
      self.net_xys.append(net_xy)

  def __bool__(self) -> bool:
    return bool(self.pre_idxs)

  def to_arrays(
      self,
  ) -> tuple[TileBatch, np.ndarray, np.ndarray | None]:
    """Concatenates accumulated blocks into a TileBatch, dst_idx, and net_xy."""
    batch = TileBatch(
        pre_idx=np.concatenate(self.pre_idxs, axis=0),
        post_idx=np.concatenate(self.post_idxs, axis=0),
        pre_start=np.concatenate(self.pre_starts, axis=0),
        post_start=np.concatenate(self.post_starts, axis=0),
        orig_shape=np.concatenate(self.orig_shapes, axis=0),
    )
    dst_idx = np.concatenate(self.dst_idxs, axis=0)
    net_xy = np.concatenate(self.net_xys, axis=0) if self.net_xys else None
    return batch, dst_idx, net_xy


def pad_tile_batch(
    batch: TileBatch,
    dst_idx: np.ndarray,
    net_xy: np.ndarray | None,
    pad_n: int,
    n_out_total: int,
) -> tuple[TileBatch, np.ndarray, np.ndarray | None]:
  """Pads a TileBatch and its scatter targets along axis 0."""
  batch_p = jax.tree.map(lambda a: _pad_first_axis(a, pad_n), batch)
  dst_p = _pad_first_axis(dst_idx, pad_n, constant_values=n_out_total)
  net_p = (
      None
      if net_xy is None
      else _pad_first_axis(net_xy, pad_n, constant_values=0)
  )
  return batch_p, dst_p, net_p


def batched_peaks(
    img: jnp.ndarray,
    center_offset: Sequence[int | float] | Array,
    min_distance: int | float | Sequence[int],
    threshold_rel: float,
    peak_radius: int | float | Sequence[int] = 5,
    max_shift: int | Sequence[int] | None = None,
) -> jnp.ndarray:
  """Computes peak statistics from a batch of correlation images.

  Args:
    img: [b, [z,] y, x] correlation images
    center_offset: ([z,] y, x) peak location within a correlation image computed
      for two aligned patches (with no relative shift)
    min_distance: min. distance in pixels between peaks
    threshold_rel: min. fraction of the max of the input image that the
      intensity at a prospective peak needs to exceed
    peak_radius: radius to use for peak sharpness calculation
    max_shift: optional ([z,] y, x) max allowed shift magnitude from
      center_offset along each spatial axis

  Returns:
    [b, 4 or 5] array of peak locations and statistics; the values in the
    last dim. are as follows:
      x, y [, z] peak offset from center,
      peak sharpness indicator (higher absolute value is more sharp)
      peak height ratio between two largest peaks, if more than 1
        peak is identified; 0 otherwise (nan if no peak found)
  """
  dim = img.ndim - 1
  if isinstance(min_distance, collections.abc.Sequence):
    assert len(min_distance) == dim
    size = [2 * int(x) + 1 for x in min_distance]
  else:
    size = [2 * int(min_distance) + 1] * dim

  # Apply the maximum filter as a sequence of 1D float32 reduce_window passes.
  img = jnp.asarray(img, dtype=jnp.float32)
  init_val = jnp.asarray(-jnp.inf, dtype=jnp.float32)
  img_max = img
  strides = (1,) * (dim + 1)
  for i, s in enumerate(size):
    window = [1] * (dim + 1)
    window[i + 1] = s
    img_max = jax.lax.reduce_window(
        img_max, init_val, jax.lax.max, window, strides, 'SAME'
    )

  spatial_axes = tuple(range(-dim, 0))
  if max_shift is not None:
    if isinstance(max_shift, collections.abc.Sequence):
      assert len(max_shift) == dim
      ms_seq = max_shift
    else:
      ms_seq = (int(max_shift),) * dim
    in_range_slice = (slice(None),) + tuple(
        slice(max(0, int(c - ms)), min(img.shape[d + 1], int(c + ms) + 1))
        for d, (c, ms) in enumerate(zip(center_offset, ms_seq))
    )
    thresholds = threshold_rel * img[in_range_slice].max(
        axis=spatial_axes, keepdims=True
    )
    in_range_mask = np.zeros(img.shape[1:], dtype=bool)
    in_range_mask[in_range_slice[1:]] = True
    peak_mask = (
        (img == img_max) & (img > thresholds) & jnp.asarray(in_range_mask)
    )
  else:
    thresholds = threshold_rel * img.max(axis=spatial_axes, keepdims=True)
    peak_mask = (img == img_max) & (img > thresholds)

  masked_flat_img = jnp.where(peak_mask, img, -jnp.inf).reshape(
      peak_mask.shape[0], -1
  )

  # Find the location and value of the top two peaks.
  max_peaks_1st = jnp.argmax(masked_flat_img, axis=-1)
  peak_vals_1st = jnp.take_along_axis(
      masked_flat_img, max_peaks_1st[:, np.newaxis], axis=-1
  )[:, 0]
  col_idx = jnp.arange(masked_flat_img.shape[1])[np.newaxis, :]
  peak_vals_2nd = jnp.max(
      jnp.where(
          col_idx == max_peaks_1st[:, np.newaxis], -jnp.inf, masked_flat_img
      ),
      axis=-1,
  )

  if isinstance(peak_radius, collections.abc.Sequence):
    pr_t = tuple(int(x) for x in peak_radius)
  else:
    pr_t = (int(peak_radius),) * dim

  img_min = img
  for i, pr in enumerate(pr_t):
    win_sz = min(2 * pr + 1, img.shape[i + 1])
    if win_sz > 1:
      window = [1] * (dim + 1)
      window[i + 1] = win_sz
      img_min = jax.lax.reduce_window(
          img_min, jnp.inf, jax.lax.min, tuple(window), strides, 'VALID'
      )
  inds = jnp.unravel_index(max_peaks_1st, img.shape[1:])
  clamped_starts = tuple(
      jnp.clip(inds[d] - pr_t[d], 0, img_min.shape[d + 1] - 1)
      for d in range(dim)
  )
  flat_min_idx = jnp.ravel_multi_index(
      clamped_starts, img_min.shape[1:], mode='clip'
  )
  support_min = jnp.take_along_axis(
      img_min.reshape(img.shape[0], -1), flat_min_idx[:, np.newaxis], axis=-1
  )[:, 0]
  sharpness = peak_vals_1st / support_min
  center_inds = [
      inds[d].astype(jnp.float32)
      - jnp.asarray(center_offset[d], dtype=jnp.float32)
      for d in range(dim)
  ]
  ratio = jnp.where(
      jnp.isinf(peak_vals_2nd), 0.0, peak_vals_1st / peak_vals_2nd
  )
  valid_out = jnp.stack(center_inds[::-1] + [sharpness, ratio], axis=-1)
  return jnp.where(jnp.isinf(peak_vals_1st)[:, np.newaxis], jnp.nan, valid_out)


def separable_grid_box_sum(
    x: jnp.ndarray,
    k_t: tuple[int, ...],
    grid_start_axis: int,
) -> jnp.ndarray:
  """Sums k_t[d] consecutive cells along each grid axis from grid_start_axis."""
  for d, kd in enumerate(k_t):
    if kd == 1:
      continue
    axis = grid_start_axis + d
    b_d = x.shape[axis] - kd + 1
    if kd <= 8:
      acc = jax.lax.slice_in_dim(x, 0, b_d, axis=axis)
      for p in range(1, kd):
        acc = acc + jax.lax.slice_in_dim(x, p, p + b_d, axis=axis)
      x = acc
    else:
      win_dims = [1] * x.ndim
      win_dims[axis] = kd
      win_strides = [1] * x.ndim
      x = jax.lax.reduce_window(
          x,
          jnp.zeros((), dtype=x.dtype),
          jax.lax.add,
          tuple(win_dims),
          tuple(win_strides),
          'VALID',
      )
  return x


def zncc_from_moments(
    n: jnp.ndarray,
    sab: jnp.ndarray,
    sa: jnp.ndarray,
    sb: jnp.ndarray,
    sa2: jnp.ndarray,
    sb2: jnp.ndarray,
    dim: int,
) -> jnp.ndarray:
  """Computes Padfield masked ZNCC surfaces from accumulated moment surfaces."""
  eps = jnp.finfo(jnp.float32).eps
  overlap_px = jnp.fmax(jnp.round(n), eps)
  overlap_inv = 1.0 / overlap_px
  xcorr = sab - sa * sb * overlap_inv
  p_raw = sa2 - jnp.square(sa) * overlap_inv
  c_raw = sb2 - jnp.square(sb) * overlap_inv
  var_rel_tol = jnp.float32(64.0) * eps
  p_denom = jnp.where(p_raw > var_rel_tol * jnp.fmax(sa2, 0.0), p_raw, 0.0)
  c_denom = jnp.where(c_raw > var_rel_tol * jnp.fmax(sb2, 0.0), c_raw, 0.0)
  denom = jnp.sqrt(p_denom) * jnp.sqrt(c_denom)

  spatial_axes = tuple(range(-dim, 0))
  tol = 1e3 * eps * jnp.max(jnp.abs(denom), axis=spatial_axes, keepdims=True)
  nonzero = denom > tol
  safe_denom = jnp.where(nonzero, denom, 1.0)
  out = jnp.where(nonzero, xcorr / safe_denom, 0.0)
  out = jnp.clip(out, min=-1.0, max=1.0)
  if overlap_px.ndim == 0:
    return out
  px_threshold = 0.3 * jnp.max(overlap_px, axis=spatial_axes, keepdims=True)
  return jnp.where(overlap_px < px_threshold, 0.0, out)


def strided_windows_nd(
    x: jnp.ndarray,
    grid_shape: tuple[int, ...],
    step_t: tuple[int, ...],
    win_t: tuple[int, ...],
    start_axis: int = 0,
) -> jnp.ndarray:
  """Extracts regular strided windows via static slice/reshape/concat."""
  dim = len(grid_shape)
  cur = x
  for d in range(dim):
    ax = start_axis + 2 * d
    g_d, s_d, w_d = grid_shape[d], step_t[d], win_t[d]
    q, rem = divmod(w_d, s_d)
    parts = []
    for j in range(q):
      chunk = jax.lax.slice_in_dim(cur, j * s_d, (j + g_d) * s_d, axis=ax)
      new_sh = chunk.shape[:ax] + (g_d, s_d) + chunk.shape[ax + 1 :]
      parts.append(chunk.reshape(new_sh))
    if rem > 0:
      need_end = (q + g_d) * s_d
      pad_amt = max(0, need_end - cur.shape[ax])
      if pad_amt > 0:
        pads = [(0, 0)] * cur.ndim
        pads[ax] = (0, pad_amt)
        cur_p = jnp.pad(cur, pads)
      else:
        cur_p = cur
      chunk = jax.lax.slice_in_dim(cur_p, q * s_d, need_end, axis=ax)
      new_sh = chunk.shape[:ax] + (g_d, s_d) + chunk.shape[ax + 1 :]
      chunk = chunk.reshape(new_sh)
      parts.append(jax.lax.slice_in_dim(chunk, 0, rem, axis=ax + 1))
    cur = parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=ax + 1)
  prefix_axes = list(range(start_axis))
  g_axes = [start_axis + 2 * d for d in range(dim)]
  w_axes = [start_axis + 2 * d + 1 for d in range(dim)]
  return cur.transpose(prefix_axes + g_axes + w_axes)


def van_herk_box_sum_nd(
    x: jnp.ndarray,
    step_t: tuple[int, ...],
    k_t: tuple[int, ...],
    start_axis: int = 0,
) -> jnp.ndarray:
  """Computes sliding box sums of size k_t * step_t without subtractions."""
  cur = x
  for d, (s_d, k_d) in enumerate(zip(step_t, k_t)):
    ax = start_axis + d
    p_d = k_d * s_d
    n_in = cur.shape[ax]
    n_out_p = n_in - p_d + 1
    if s_d == 1:
      win_s = cur
    else:
      n_out_s = n_in - s_d + 1
      n_blocks = n_in // s_d + 1
      pads = [(0, 0)] * cur.ndim
      pads[ax] = (0, n_blocks * s_d - n_in)
      cur_p = jnp.pad(cur, pads)
      blk = cur_p.reshape(
          cur_p.shape[:ax] + (n_blocks, s_d) + cur_p.shape[ax + 1 :]
      )
      pref = jnp.cumsum(blk, axis=ax + 1)
      rev_slc = [slice(None)] * blk.ndim
      rev_slc[ax + 1] = slice(None, None, -1)
      suff = jnp.cumsum(blk[tuple(rev_slc)], axis=ax + 1)[tuple(rev_slc)]
      zero_sh = list(pref.shape)
      zero_sh[ax + 1] = 1
      prev_pref = jnp.concatenate(
          [
              jnp.zeros(zero_sh, dtype=pref.dtype),
              jax.lax.slice_in_dim(pref, 0, s_d - 1, axis=ax + 1),
          ],
          axis=ax + 1,
      )
      win_blk = jax.lax.slice_in_dim(
          suff, 0, n_blocks - 1, axis=ax
      ) + jax.lax.slice_in_dim(prev_pref, 1, n_blocks, axis=ax)
      flat_sh = cur.shape[:ax] + ((n_blocks - 1) * s_d,) + cur.shape[ax + 1 :]
      win_s = jax.lax.slice_in_dim(
          win_blk.reshape(flat_sh), 0, n_out_s, axis=ax
      )
    if k_d == 1:
      cur = win_s
    else:
      acc = jax.lax.slice_in_dim(win_s, 0, n_out_p, axis=ax)
      for j in range(1, k_d):
        acc = acc + jax.lax.slice_in_dim(
            win_s, j * s_d, j * s_d + n_out_p, axis=ax
        )
      cur = acc
  return cur


def aligned_fft_len(n: int, backend: str) -> int:
  """Selects hardware-efficient FFT length >= n."""
  if backend == 'tpu':
    return next((m for m in (32, 64, 128) if n <= m), ((n + 63) // 64) * 64)
  return int(scipy.fftpack.next_fast_len(int(n)))


def infer_backend(arr: Array | None = None) -> str:
  """Infers target JAX backend platform from `arr` or default device."""
  probe = arr if isinstance(arr, jax.Array) else jnp.asarray(0)
  devs = probe.devices()
  return next(iter(devs)).platform if devs else jax.default_backend()


def _power_of_two_inv_scale(diff: jnp.ndarray, raw: jnp.ndarray) -> jnp.ndarray:
  """Returns an exact power-of-two scale mapping `diff` into `[-0.5, 0.5]`."""
  scale = jnp.maximum(
      jnp.max(jnp.abs(diff)),
      jnp.maximum(
          jnp.float32(1e-3) * jnp.max(jnp.abs(raw)),
          jnp.float32(1e-30),
      ),
  )
  _, exp = jnp.frexp(scale)
  return jnp.ldexp(jnp.float32(0.5), -exp)


def _normalize_macro_window(
    window: jnp.ndarray,
    valid_mask: jnp.ndarray | None,
) -> jnp.ndarray:
  """Centers and power-of-two scales a macro-tile window for ZNCC stability."""
  raw = window.astype(jnp.float32)
  if valid_mask is not None:
    raw = jnp.where(valid_mask, raw, 0.0)
    mu = jnp.sum(raw) / jnp.maximum(
        jnp.sum(valid_mask.astype(jnp.float32)), 1.0
    )
    diff = jnp.where(valid_mask, raw - mu, 0.0)
  else:
    diff = raw - jnp.mean(raw)
  return diff * _power_of_two_inv_scale(diff, raw)


def _extract_pre_cells(
    arr: jnp.ndarray,
    m_t: tuple[int, ...],
    step_t: tuple[int, ...],
    cell_pre_shape: tuple[int, ...],
    start_axis: int,
) -> jnp.ndarray:
  """Extracts strided `pre` cells from a macro-tile (with optional ch axis)."""
  if m_t == (1,) * len(m_t):
    return arr.reshape(arr.shape[:start_axis] + m_t + cell_pre_shape)
  return strided_windows_nd(
      arr, m_t, step_t, cell_pre_shape, start_axis=start_axis
  )


def _split_post_cells(
    arr: jnp.ndarray,
    m_t: tuple[int, ...],
    step_t: tuple[int, ...],
    start_axis: int,
) -> jnp.ndarray:
  """Reshapes a `post` macro-tile into non-overlapping stride cells."""
  dim = len(m_t)
  interleaved = list(arr.shape[:start_axis])
  for m, s in zip(m_t, step_t):
    interleaved.extend([m, s])
  perm = (
      tuple(range(start_axis))
      + tuple(range(start_axis, start_axis + 2 * dim, 2))
      + tuple(range(start_axis + 1, start_axis + 2 * dim, 2))
  )
  return arr.reshape(interleaved).transpose(perm)


def _in_bounds_mask(
    start: jnp.ndarray,
    win_shape: tuple[int, ...],
    lo_t: tuple[int, ...],
    orig_shape_vec: jnp.ndarray,
) -> jnp.ndarray:
  """Builds a separable boolean in-bounds mask for a tile window."""
  dim = len(win_shape)
  mask = jnp.ones((), dtype=bool)
  for d in range(dim):
    coord_d = start[d] + jnp.arange(win_shape[d], dtype=jnp.int32)
    in_d = (coord_d >= lo_t[d]) & (coord_d < lo_t[d] + orig_shape_vec[d])
    bcast = [1] * dim
    bcast[d] = win_shape[d]
    mask = mask & in_d.reshape(bcast)
  return mask


def integral_image_u32(mask_dev: jnp.ndarray) -> jnp.ndarray:
  """Computes a zero-padded uint32 summed-volume table on device."""
  ii = (mask_dev != 0).astype(jnp.uint32)
  for axis in range(mask_dev.ndim):
    ii = ii.cumsum(axis=axis)
  return jnp.pad(ii, [(1, 0)] * mask_dev.ndim, mode='constant')


@functools.partial(
    jax.jit,
    static_argnames=['patch_size_t', 'step_t', 'out_shape', 'max_masked'],
)
def mask_patch_selection_jit(
    mask_dev: jnp.ndarray,
    *,
    patch_size_t: tuple[int, ...],
    step_t: tuple[int, ...],
    out_shape: tuple[int, ...],
    max_masked: float,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray | None]:
  """Computes invalid/unmasked patch grids and optional cell counts."""
  dim = len(patch_size_t)
  if all(p % s == 0 for p, s in zip(patch_size_t, step_t)):
    k_t = tuple(p // s for p, s in zip(patch_size_t, step_t))
    n_cells = tuple(o + kd - 1 for o, kd in zip(out_shape, k_t))
    needed = tuple(nc * s for nc, s in zip(n_cells, step_t))
    if all(mask_dev.shape[d] >= needed[d] for d in range(dim)):
      slc = tuple(slice(0, needed[d]) for d in range(dim))
      interleaved = []
      for nc, s in zip(n_cells, step_t):
        interleaved.extend([nc, s])
      sum_axes = tuple(range(1, 2 * dim, 2))
      cell_counts = jnp.sum(
          (mask_dev[slc] != 0).reshape(interleaved),
          axis=sum_axes,
          dtype=jnp.int32,
      )
      patch_counts = separable_grid_box_sum(
          cell_counts, k_t, grid_start_axis=0
      )
      invalid_grid = (
          patch_counts.astype(jnp.float32) / float(np.prod(patch_size_t))
          >= max_masked
      )
      return invalid_grid, patch_counts == 0, cell_counts

  if dim not in (2, 3):
    raise NotImplementedError('Only 2D and 3D masks are supported.')
  svt = integral_image_u32(mask_dev)
  hi_slc = [slice(p, None, st) for p, st in zip(patch_size_t, step_t)]
  lo_slc = [slice(None, -p, st) for p, st in zip(patch_size_t, step_t)]
  s = svt[tuple(hi_slc)]
  for bits in itertools.product((1, 0), repeat=dim):
    if all(bits):
      continue
    term = svt[tuple(hi_slc[a] if b else lo_slc[a] for a, b in enumerate(bits))]
    s = s - term if (dim - sum(bits)) % 2 == 1 else s + term
  s_out = s[tuple(slice(0, o) for o in out_shape)]
  invalid_grid = (
      s_out.astype(jnp.float32) / float(np.prod(patch_size_t)) >= max_masked
  )
  return invalid_grid, s_out == 0, None


@functools.partial(
    jax.jit,
    static_argnames=['patch_size_t', 'step_t', 'out_shape', 'max_masked'],
)
def vmap_mask_patch_selection_jit(
    mask_stack_dev: jnp.ndarray,
    *,
    patch_size_t: tuple[int, ...],
    step_t: tuple[int, ...],
    out_shape: tuple[int, ...],
    max_masked: float,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray | None]:
  """Computes invalid/unmasked patch grids and cell counts across a stack."""
  fn = functools.partial(
      mask_patch_selection_jit,
      patch_size_t=patch_size_t,
      step_t=step_t,
      out_shape=out_shape,
      max_masked=max_masked,
  )
  return jax.vmap(fn)(mask_stack_dev)


def _macro_tile_peaks_from_windows(
    pre_macro: jnp.ndarray,
    post_macro: jnp.ndarray,
    m1_bool: jnp.ndarray | None,
    m2_bool: jnp.ndarray | None,
    pre_tile_start: jnp.ndarray,
    post_tile_start: jnp.ndarray,
    pre_orig_shape_vec: jnp.ndarray,
    post_orig_shape_vec: jnp.ndarray,
    spec: TileSpec,
) -> jnp.ndarray:
  """Computes Overlap-Save peaks from extracted macro-tile windows."""
  dim = len(spec.step_t)
  m_t = spec.m_t
  r_ext_t = spec.r_ext_t
  pre_win_shape = spec.pre_win_shape
  cell_pre_shape = tuple(s + 2 * re for s, re in zip(spec.step_t, r_ext_t))
  fast_shape = spec.cell_fft_shape
  fft_axes = tuple(range(-dim, 0))
  valid_fft_slice = (Ellipsis,) + tuple(
      slice(s - 1, s + 2 * re) for s, re in zip(spec.step_t, r_ext_t)
  )
  lag_shape = tuple(2 * re + 1 for re in r_ext_t)
  num_patches = int(np.prod(spec.b_t))
  rev_slc = (Ellipsis,) + (slice(None, None, -1),) * dim

  if spec.tile_mode == 'interior_zncc':
    # Exact ZNCC on fully valid interior tiles (1 correlation pair vs 6).
    a_macro = _normalize_macro_window(pre_macro, None)
    b_macro = _normalize_macro_window(post_macro, None)
    a_cells = _extract_pre_cells(
        a_macro, m_t, spec.step_t, cell_pre_shape, start_axis=0
    )
    b_cells = _split_post_cells(b_macro, m_t, spec.step_t, start_axis=0)

    a_f = jnp.fft.rfftn(a_cells, s=fast_shape, axes=fft_axes)
    b_f = jnp.fft.rfftn(b_cells[rev_slc], s=fast_shape, axes=fft_axes)
    sab_cells = jnp.fft.irfftn(a_f * b_f, s=fast_shape, axes=fft_axes)[
        valid_fft_slice
    ]
    sab_patches = separable_grid_box_sum(
        sab_cells, spec.k_t, grid_start_axis=0
    ).reshape((num_patches,) + lag_shape)

    sb_scalar = separable_grid_box_sum(
        jnp.sum(b_cells, axis=fft_axes), spec.k_t, grid_start_axis=0
    ).reshape((num_patches,) + (1,) * dim)
    sb2_scalar = separable_grid_box_sum(
        jnp.sum(jnp.square(b_cells), axis=fft_axes), spec.k_t, grid_start_axis=0
    ).reshape((num_patches,) + (1,) * dim)

    a_and_a2 = jnp.stack([a_macro, jnp.square(a_macro)], axis=0)
    sa_both_full = van_herk_box_sum_nd(
        a_and_a2, spec.step_t, spec.k_t, start_axis=1
    )
    if spec.b_t == (1,) * dim:
      sa_both_patches = sa_both_full.reshape((2, num_patches) + lag_shape)
    else:
      sa_both_patches = strided_windows_nd(
          sa_both_full, spec.b_t, spec.step_t, lag_shape, start_axis=1
      ).reshape((2, num_patches) + lag_shape)
    sa_patches, sa2_patches = sa_both_patches[0], sa_both_patches[1]

    n_const = jnp.float32(float(np.prod(spec.k_t) * np.prod(spec.step_t)))
    xcorr_flat = zncc_from_moments(
        n_const,
        sab_patches,
        sa_patches,
        sb_scalar,
        sa2_patches,
        sb2_scalar,
        dim=dim,
    )
  else:
    # Masked Padfield Overlap-Save ZNCC (6 moment surfaces).
    if spec.tile_mode == 'unmasked':
      m1_bool = _in_bounds_mask(
          pre_tile_start, pre_win_shape, spec.pad_pre_lo_t, pre_orig_shape_vec
      )
      m2_bool = _in_bounds_mask(
          post_tile_start,
          tuple(post_macro.shape),
          (0,) * dim,
          post_orig_shape_vec,
      )
    else:
      assert m1_bool is not None and m2_bool is not None

    a_macro = _normalize_macro_window(pre_macro, m1_bool)
    b_macro = _normalize_macro_window(post_macro, m2_bool)
    am_macro = jnp.stack(
        [a_macro, m1_bool.astype(jnp.float32), jnp.square(a_macro)], axis=0
    )
    bm_macro = jnp.stack(
        [b_macro, m2_bool.astype(jnp.float32), jnp.square(b_macro)], axis=0
    )
    am_cells = _extract_pre_cells(
        am_macro, m_t, spec.step_t, cell_pre_shape, start_axis=1
    )
    bm_cells = _split_post_cells(bm_macro, m_t, spec.step_t, start_axis=1)

    am_f = jnp.fft.rfftn(am_cells, s=fast_shape, axes=fft_axes)
    bm_f = jnp.fft.rfftn(bm_cells[rev_slc], s=fast_shape, axes=fft_axes)
    a_f, m1_f, a2_f = am_f[0], am_f[1], am_f[2]
    b_f, m2_f, b2_f = bm_f[0], bm_f[1], bm_f[2]
    prod_f = jnp.stack(
        [
            m1_f * m2_f,
            a_f * b_f,
            a_f * m2_f,
            m1_f * b_f,
            a2_f * m2_f,
            m1_f * b2_f,
        ],
        axis=0,
    )
    moments_cells = jnp.fft.irfftn(prod_f, s=fast_shape, axes=fft_axes)[
        valid_fft_slice
    ]
    moments_patches = separable_grid_box_sum(
        moments_cells, spec.k_t, grid_start_axis=1
    ).reshape((6, num_patches) + lag_shape)

    xcorr_flat = zncc_from_moments(
        moments_patches[0],
        moments_patches[1],
        moments_patches[2],
        moments_patches[3],
        moments_patches[4],
        moments_patches[5],
        dim=dim,
    )

  return batched_peaks(
      xcorr_flat,
      spec.r_ext_t,
      min_distance=spec.min_distance,
      threshold_rel=spec.threshold_rel,
      peak_radius=spec.peak_radius,
      max_shift=spec.max_shift_t,
  )


def _single_macro_tile_peaks(
    stacks: TileStacks, tile: TileBatch, spec: TileSpec
) -> jnp.ndarray:
  """Computes Overlap-Save peaks for one macro-tile in a stacked volume."""
  pre_win_shape = spec.pre_win_shape
  post_win_shape = spec.post_win_shape
  pre_full = jnp.concatenate([tile.pre_idx[jnp.newaxis], tile.pre_start])
  post_full = jnp.concatenate([tile.post_idx[jnp.newaxis], tile.post_start])
  pre_macro = jax.lax.dynamic_slice(
      stacks.pre, pre_full, (1,) + pre_win_shape
  )[0]
  post_macro = jax.lax.dynamic_slice(
      stacks.post, post_full, (1,) + post_win_shape
  )[0]
  if spec.tile_mode == 'masked_padfield':
    assert stacks.valid_pre is not None and stacks.valid_post is not None
    m1_bool = jax.lax.dynamic_slice(
        stacks.valid_pre, pre_full, (1,) + pre_win_shape
    )[0]
    m2_bool = jax.lax.dynamic_slice(
        stacks.valid_post, post_full, (1,) + post_win_shape
    )[0]
  else:
    m1_bool = m2_bool = None
  return _macro_tile_peaks_from_windows(
      pre_macro,
      post_macro,
      m1_bool,
      m2_bool,
      tile.pre_start,
      tile.post_start,
      tile.orig_shape[0],
      tile.orig_shape[1],
      spec,
  )


def _vmap_macro_tile_batch(
    stacks: TileStacks, batch: TileBatch, spec: TileSpec
) -> jnp.ndarray:
  """Runs a single vmap batch of macro-tiles."""
  tile_fn = functools.partial(_single_macro_tile_peaks, spec=spec)
  return jax.vmap(tile_fn, in_axes=(None, 0))(stacks, batch)


@functools.partial(jax.jit, static_argnames=['spec'])
def scan_tiled_xcorr_peaks_jit(
    stacks: TileStacks, batches: TileBatch, *, spec: TileSpec
) -> jnp.ndarray:
  """Executes all macro-tile batches in a single on-device scan."""

  def _body(carry, batch):
    return carry, _vmap_macro_tile_batch(stacks, batch, spec)

  _, outs = jax.lax.scan(_body, None, batches)
  return outs


@functools.lru_cache(maxsize=8)
def get_local_mesh(backend: str | None = None) -> jax.sharding.Mesh:
  return jax.sharding.Mesh(np.array(jax.local_devices(backend=backend)), ('d',))


@functools.partial(jax.jit, static_argnames=['spec'])
def sharded_scan_tiled_xcorr_peaks_jit(
    stacks: TileStacks, sharded_batches: TileBatch, *, spec: TileSpec
) -> jnp.ndarray:
  """Shards macro-tile scan across all local devices via jax.shard_map."""
  mesh = get_local_mesh(spec.backend)
  pspec = jax.sharding.PartitionSpec

  def _per_device(s_local, b_local):
    local_batches = jax.tree.map(lambda a: a[0], b_local)
    return scan_tiled_xcorr_peaks_jit(s_local, local_batches, spec=spec)[
        jnp.newaxis, ...
    ]

  return jax.shard_map(
      _per_device,
      mesh=mesh,
      in_specs=(pspec(), pspec('d')),
      out_specs=pspec('d'),
  )(stacks, sharded_batches)


@functools.partial(jax.jit, static_argnames=['dim'])
def _scatter_tile_peaks_jit(
    out_flat: jnp.ndarray,
    peaks_flat: jnp.ndarray,
    dst_idx: jnp.ndarray,
    net_xy: jnp.ndarray | None,
    *,
    dim: int,
) -> jnp.ndarray:
  """Scatters tile peak vectors into a flattened (C, N_out + 1) buffer."""
  vals = peaks_flat
  if net_xy is not None:
    vals = vals.at[:, :dim].add(net_xy)
  return out_flat.at[:, dst_idx].set(vals.T)


def scatter_into_flat_output(
    out_flat_dev: jnp.ndarray | None,
    peaks_flat_dev: jnp.ndarray,
    dst_idx_1d: np.ndarray,
    net_xy_2d: np.ndarray | None,
    *,
    num_channels: int,
    n_out_total: int,
    dim: int,
    sharding: jax.sharding.Sharding,
) -> jnp.ndarray:
  """Aligns sharding and scatters flat peak vectors into out_flat_dev."""
  if out_flat_dev is None:
    out_flat_dev = jax.device_put(
        jnp.full((num_channels, n_out_total + 1), jnp.nan, dtype=jnp.float32),
        sharding,
    )
  else:
    out_flat_dev = jax.device_put(out_flat_dev, sharding)
  dst_dev = jax.device_put(np.asarray(dst_idx_1d, dtype=np.int32), sharding)
  net_dev = (
      None
      if net_xy_2d is None
      else jax.device_put(np.asarray(net_xy_2d, dtype=np.float32), sharding)
  )
  return _scatter_tile_peaks_jit(
      out_flat_dev, peaks_flat_dev, dst_dev, net_dev, dim=dim
  )


def build_tile_axis_ranges(
    out_shape: tuple[int, ...], b_t: tuple[int, ...]
) -> list[list[tuple[int, int, int, int, int]]]:
  """Builds clamped macro-tile (g0, own_s, own_e, out_s, out_e) ranges."""
  axis_ranges = []
  for o_d, b_d in zip(out_shape, b_t):
    if o_d <= b_d:
      axis_ranges.append([(0, 0, o_d, 0, o_d)])
    else:
      ranges_d = []
      for orig_s in range(0, o_d, b_d):
        orig_e = min(orig_s + b_d, o_d)
        g0_d = min(orig_s, o_d - b_d)
        ranges_d.append((g0_d, orig_s - g0_d, orig_e - g0_d, orig_s, orig_e))
      axis_ranges.append(ranges_d)
  return axis_ranges


def select_tile_shape(
    max_out_shape: tuple[int, ...],
    k_t: tuple[int, ...],
    step_t: tuple[int, ...],
    r_cell_t: tuple[int, ...],
    backend: str,
    tile_size: int | None = None,
) -> tuple[int, ...]:
  """Chooses cache-resident macro-tile grid dimensions b_t."""
  dim = len(max_out_shape)
  cell_fast_shape = tuple(
      aligned_fft_len(int(s + 2 * rc), backend=backend)
      for s, rc in zip(step_t, r_cell_t)
  )
  default_tile_cap = (
      int(tile_size) if tile_size is not None else (16 if dim == 2 else 8)
  )
  n_fft_ch = 6
  b_list = [max(1, min(int(o), default_tile_cap)) for o in max_out_shape]
  if (
      tile_size is None
      and dim == 2
      and min(b_list) < default_tile_cap
      and max(max_out_shape) > default_tile_cap
  ):
    narrow_ax = int(np.argmin(b_list))
    long_ax = 1 - narrow_ax
    long_cap = min(
        32,
        (default_tile_cap * default_tile_cap) // max(1, b_list[narrow_ax]),
    )
    b_list[long_ax] = max(1, min(int(max_out_shape[long_ax]), long_cap))
  max_tile_bytes = 600 * 1024 * 1024
  while max(b_list) > 1:
    m_est = [b + kd - 1 for b, kd in zip(b_list, k_t)]
    est_bytes = (
        int(np.prod(m_est)) * int(np.prod(cell_fast_shape)) * n_fft_ch * 4
    )
    if est_bytes <= max_tile_bytes:
      break
    largest_axis = int(np.argmax(b_list))
    b_list[largest_axis] = max(1, b_list[largest_axis] // 2)
  return tuple(b_list)


def quantize_batch_shape(
    per_dev_records: int, max_cap: int, b_prod: int = 1
) -> tuple[int, int]:
  """Quantizes (n_batches, batch_tiles) to compilation-friendly buckets."""
  max_cap_q = 1 << (max(1, int(max_cap)).bit_length() - 1)
  if per_dev_records <= max_cap_q:
    buckets = (16, 64, 256, 1024, 4096) if b_prod == 1 else (4, 16, 64, 256)
    for b in buckets:
      if b >= per_dev_records:
        return 1, min(max_cap_q, b)
    batch_tiles = 1 << max(0, (per_dev_records - 1).bit_length())
    return 1, min(max_cap_q, batch_tiles)
  batch_tiles = max_cap_q
  raw_batches = (per_dev_records + batch_tiles - 1) // batch_tiles
  if raw_batches <= 16:
    n_batches = 1 << (raw_batches - 1).bit_length()
  elif raw_batches <= 64:
    n_batches = ((raw_batches + 7) // 8) * 8
  else:
    n_batches = ((raw_batches + 15) // 16) * 16
  return n_batches, batch_tiles


def is_window_interior(
    orig_pre_st: np.ndarray,
    orig_pre_end: np.ndarray,
    post_st: np.ndarray,
    post_end: np.ndarray,
    pre_cov: np.ndarray,
    post_cov: np.ndarray,
    pre_cell_masked: np.ndarray | None,
    post_cell_masked: np.ndarray | None,
    step_t: tuple[int, ...],
) -> bool:
  """Returns whether a tile or patch window is fully in-bounds and unmasked."""
  if not (
      np.all(orig_pre_st >= 0)
      and np.all(orig_pre_end <= pre_cov)
      and np.all(post_st >= 0)
      and np.all(post_end <= post_cov)
  ):
    return False
  dim = len(step_t)
  for st, end, cell_masked in (
      (orig_pre_st, orig_pre_end, pre_cell_masked),
      (post_st, post_end, post_cell_masked),
  ):
    if cell_masked is not None:
      slc = tuple(
          slice(int(st[d] // step_t[d]), int((end[d] - 1) // step_t[d]) + 1)
          for d in range(dim)
      )
      if np.any(cell_masked[slc]):
        return False
  return True


def build_valid_mask_stack(
    mask_stack: jnp.ndarray | None,
    n_slices: int,
    img_shape_t: tuple[int, ...],
    pad_widths: tuple[tuple[int, int], ...] | None = None,
    sharding: jax.sharding.Sharding | None = None,
) -> jnp.ndarray:
  """Builds a boolean valid-pixel stack cropped/padded to img_shape_t (+pad)."""
  dim = len(img_shape_t)
  if mask_stack is None:
    v_base = jnp.ones((n_slices,) + img_shape_t, dtype=bool)
  else:
    slc = (slice(0, n_slices),) + tuple(slice(0, s) for s in img_shape_t)
    v_base = jnp.logical_not(mask_stack[slc])
    if v_base.shape[1:] != img_shape_t:
      rem_pad = [(0, 0)] + [
          (0, img_shape_t[d] - v_base.shape[d + 1]) for d in range(dim)
      ]
      v_base = jnp.pad(v_base, rem_pad, constant_values=False)
  if sharding is not None:
    v_base = jax.device_put(v_base, sharding)
  if pad_widths is not None and any(lo > 0 or hi > 0 for lo, hi in pad_widths):
    return jnp.pad(
        v_base, ((0, 0),) + pad_widths, mode='constant', constant_values=False
    )
  return v_base
