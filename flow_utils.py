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

"""Utilities for manipulating flow arrays.

A flow field has the same physical representation as a relative coordinate map
(see map_utils.py). Flow vectors can have additional statistics associated
with them. When present, these are stored in channels 2+ of the array.

Flow entries can be invalid (i.e., unknown for a given point), in which
case they are marked by nan stored in both X and Y channels.
"""

import collections
from collections.abc import Mapping, Sequence
import functools
import itertools
from typing import TypeVar

import jax
import jax.numpy as jnp
import numpy as np
from scipy import ndimage

_K = TypeVar('_K')


def apply_mask(flow, mask):
  for i in range(flow.shape[0]):
    flow[i, ...][mask] = np.nan


def _sort3(
    u: jax.Array, v: jax.Array, w: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Sorts three arrays elementwise into (lo, mid, hi)."""
  lo1 = jnp.minimum(u, v)
  hi1 = jnp.maximum(u, v)
  lo2 = jnp.minimum(hi1, w)
  hi = jnp.maximum(hi1, w)
  return jnp.minimum(lo1, lo2), jnp.maximum(lo1, lo2), hi


def _med3(u: jax.Array, v: jax.Array, w: jax.Array) -> jax.Array:
  """Computes the exact elementwise median of three arrays."""
  lo1 = jnp.minimum(u, v)
  hi1 = jnp.maximum(u, v)
  return jnp.maximum(lo1, jnp.minimum(hi1, w))


def _median_3x3_jax(flow_zero: jax.Array) -> jax.Array:
  """Exact 3x3 spatial median matching scipy.ndimage.median_filter."""
  if flow_zero.size == 0:
    return flow_zero
  padded = jnp.pad(
      flow_zero, ((0, 0), (0, 0), (1, 1), (1, 1)), mode='symmetric'
  )
  lo0, mid0, hi0 = _sort3(
      padded[..., :-2, :-2], padded[..., 1:-1, :-2], padded[..., 2:, :-2]
  )
  lo1, mid1, hi1 = _sort3(
      padded[..., :-2, 1:-1], padded[..., 1:-1, 1:-1], padded[..., 2:, 1:-1]
  )
  lo2, mid2, hi2 = _sort3(
      padded[..., :-2, 2:], padded[..., 1:-1, 2:], padded[..., 2:, 2:]
  )
  cand_lo = jnp.maximum(lo0, jnp.maximum(lo1, lo2))
  cand_mid = _med3(mid0, mid1, mid2)
  cand_hi = jnp.minimum(hi0, jnp.minimum(hi1, hi2))
  return _med3(cand_lo, cand_mid, cand_hi)


def _median_3x3x3_jax(flow_zero: jax.Array) -> jax.Array:
  """Exact 3x3x3 spatial median matching scipy.ndimage.median_filter."""
  if flow_zero.size == 0:
    return flow_zero
  padded = jnp.pad(
      flow_zero, ((0, 0), (1, 1), (1, 1), (1, 1)), mode='symmetric'
  )
  sz, sy, sx = flow_zero.shape[1], flow_zero.shape[2], flow_zero.shape[3]
  views = [
      padded[:, dz : dz + sz, dy : dy + sy, dx : dx + sx]
      for dz, dy, dx in itertools.product(range(3), repeat=3)
  ]
  return jnp.sort(jnp.stack(views, axis=0), axis=0)[13]


@functools.partial(
    jax.jit,
    static_argnames=('dim', 'has_stats', 'check_mag', 'check_dev'),
)
def _clean_flow_jax_jit(
    flow: jax.Array,
    min_peak_ratio: float,
    min_peak_sharpness: float,
    max_magnitude: float,
    max_deviation: float,
    *,
    dim: int,
    has_stats: bool,
    check_mag: bool,
    check_dev: bool,
) -> jax.Array:
  """JIT-compiled device implementation of clean_flow."""
  if has_stats:
    ret = flow[:dim, ...]
    bad = jnp.abs(flow[dim, ...]) < min_peak_sharpness
    pr = jnp.abs(flow[dim + 1, ...])
    bad = bad | ((pr > 0.0) & (pr < min_peak_ratio))
  else:
    ret = flow
    bad = jnp.zeros(flow.shape[1:], dtype=bool)

  if check_mag:
    bad = bad | (jnp.max(jnp.abs(flow[:dim, ...]), axis=0) > max_magnitude)

  if check_dev:
    flow_zero = jnp.nan_to_num(flow[:dim, ...])
    med = (
        _median_3x3_jax(flow_zero) if dim == 2 else _median_3x3x3_jax(flow_zero)
    )
    bad = bad | (
        jnp.max(jnp.abs(med - flow[:dim, ...]), axis=0) > max_deviation
    )

  out_dtype = jnp.promote_types(ret.dtype, jnp.float32)
  nan_val = jnp.array(jnp.nan, dtype=out_dtype)
  return jnp.where(bad[jnp.newaxis, ...], nan_val, ret.astype(out_dtype))


def clean_flow_jax(
    flow: np.ndarray | jax.Array,
    min_peak_ratio: float,
    min_peak_sharpness: float,
    max_magnitude: float,
    max_deviation: float,
    dim: int = 2,
) -> jax.Array:
  """Device-resident JAX equivalent of clean_flow.

  Args:
    flow: [c, z, y, x] flow field on host or device
    min_peak_ratio: min. value of peak intensity ratio (chan dim + 1)
    min_peak_sharpness: min. value of peak sharpness (chan dim)
    max_magnitude: maximum magnitude of a flow component; disabled when <= 0
    max_deviation: maximum absolute deviation from 3x3 (or 3x3x3) median;
      disabled when <= 0
    dim: number of spatial dimensions of the flow field (2 or 3)

  Returns:
    filtered flow field as a [2 or 3, z, y, x] jax.Array on device
  """
  if dim not in (2, 3):
    raise ValueError(f'dim must be 2 or 3, got {dim}')
  if not (dim <= flow.shape[0] <= dim + 2):
    raise ValueError(
        f'Expected {dim}..{dim + 2} channels for dim={dim}, got {flow.shape[0]}'
    )
  flow_dev = jnp.asarray(flow)
  return _clean_flow_jax_jit(
      flow_dev,
      float(min_peak_ratio),
      float(min_peak_sharpness),
      float(max_magnitude),
      float(max_deviation),
      dim=dim,
      has_stats=(flow.shape[0] == dim + 2),
      check_mag=(max_magnitude > 0),
      check_dev=(max_deviation > 0),
  )


def _group_by_shape(
    flow_map: Mapping[_K, np.ndarray | jax.Array],
) -> dict[tuple[int, ...], list[_K]]:
  """Groups mapping keys by their array shape."""
  groups: dict[tuple[int, ...], list[_K]] = collections.defaultdict(list)
  for k, v in flow_map.items():
    groups[tuple(int(s) for s in v.shape)].append(k)
  return groups


def clean_flow_batch_jax(
    flow_map: Mapping[_K, np.ndarray | jax.Array],
    min_peak_ratio: float,
    min_peak_sharpness: float,
    max_magnitude: float,
    max_deviation: float,
    dim: int = 2,
) -> dict[_K, np.ndarray]:
  """Cleans a dictionary of 2D `[c, y, x]` seam flow fields in shape batches.

  Args:
    flow_map: mapping from arbitrary keys to 3D `[c, y, x]` flow arrays on host
      or device, with `2 <= c <= 4`. Arrays sharing the same shape are stacked
      along a batch axis and cleaned together on device.
    min_peak_ratio: min. value of peak intensity ratio (chan 3); only applies
      to 4-channel input flows.
    min_peak_sharpness: min. value of peak sharpness (chan 2); only applies to
      4-channel input flows.
    max_magnitude: maximum magnitude of a flow component; disabled when <= 0.
    max_deviation: maximum absolute deviation from 3x3 median; disabled when
      <= 0.
    dim: number of spatial dimensions; must be 2.

  Returns:
    Dictionary mapping the same keys to writeable, C-contiguous `[2 or 3, y, x]`
    NumPy flow arrays.
  """
  if dim != 2:
    raise ValueError(f'clean_flow_batch_jax only supports dim=2, got {dim}')
  if not flow_map:
    return {}

  dev_tasks = []
  for shape, grp_keys in _group_by_shape(flow_map).items():
    if len(shape) != 3 or not (2 <= shape[0] <= 4):
      raise ValueError(
          f'Expected [c, y, x] array with 2 <= c <= 4, got shape {shape}'
      )
    if all(isinstance(flow_map[k], jax.Array) for k in grp_keys):
      packed = jnp.stack([flow_map[k] for k in grp_keys], axis=1)
    else:
      packed = np.stack([np.asarray(flow_map[k]) for k in grp_keys], axis=1)
    out_dev = clean_flow_jax(
        packed,
        min_peak_ratio=min_peak_ratio,
        min_peak_sharpness=min_peak_sharpness,
        max_magnitude=max_magnitude,
        max_deviation=max_deviation,
        dim=2,
    )
    dev_tasks.append((grp_keys, out_dev))

  host_outs = jax.device_get([t[1] for t in dev_tasks])
  unpacked: dict[_K, np.ndarray] = {}
  for (grp_keys, _), out_np in zip(dev_tasks, host_outs, strict=True):
    out_arr = np.asarray(out_np)
    for i, k in enumerate(grp_keys):
      unpacked[k] = out_arr[:, i, :, :].copy()
  return {k: unpacked[k] for k in flow_map}


def clean_flow(flow: np.ndarray, min_peak_ratio: float,
               min_peak_sharpness: float, max_magnitude: float,
               max_deviation: float, dim: int = 2) -> np.ndarray:
  """Removes flow vectors that do not fulfill quality requirements.

  Args:
    flow: [c, z, y, x] flow field
    min_peak_ratio: min. value of peak intensity ratio (chan 3); only
      applies to 4-channel input flows
    min_peak_sharpness: min. value of the peak sharpness (chan 2); only
      applies to 4-channel input flows
    max_magnitude: maximum magnitude of a flow component; when <= 0,
      the constraint is not applied
    max_deviation: maximum absolute deviation from the 3x3-window median of a
      flow component; when <= 0, the constraint is not applied
    dim: number of spatial dimensions of the flow field

  Returns:
    filtered flow field in a [2 or 3, z, y, x] array; 3 output channels
    are used only when the input array also has c=3
  """
  assert dim in (2, 3)
  assert dim <= flow.shape[0] <= dim + 2
  if flow.shape[0] == dim + 2:
    ret = flow[:dim, ...].copy()
    bad = np.abs(flow[dim, ...]) < min_peak_sharpness
    pr = np.abs(flow[dim + 1, ...])
    bad |= (pr > 0.0) & (pr < min_peak_ratio)
  else:
    ret = flow.copy()
    bad = np.zeros(flow[0, ...].shape, dtype=bool)

  if max_magnitude > 0:
    bad |= np.max(np.abs(flow[:dim, ...]), axis=0) > max_magnitude

  if max_deviation > 0:
    size = (1, 1, 3, 3) if dim == 2 else (1, 3, 3, 3)
    med = ndimage.median_filter(np.nan_to_num(flow[:dim, ...]), size=size)
    bad |= (np.max(np.abs(med - flow[:dim, ...]), axis=0) > max_deviation)

  apply_mask(ret, bad)
  return ret


@functools.partial(
    jax.jit,
    static_argnames=('check_grad', 'check_dev'),
)
def _reconciled_flow_bad_mask_jit(
    ret_dev: jax.Array,
    max_gradient: float,
    max_deviation: float,
    *,
    check_grad: bool,
    check_dev: bool,
) -> jax.Array:
  """Computes the invalid mask from gradient and 3x3 median filters."""
  work_dtype = jnp.promote_types(ret_dev.dtype, jnp.float32)
  cur = ret_dev.astype(work_dtype)
  bad = jnp.zeros(cur.shape[1:], dtype=bool)
  if check_grad:
    m = jnp.abs(jnp.diff(cur[0, ...], axis=-1, prepend=0.0)) > max_gradient
    m = m | (jnp.abs(jnp.diff(cur[0, ...], axis=-1, append=0.0)) > max_gradient)
    m = m | (
        jnp.abs(jnp.diff(cur[1, ...], axis=-2, prepend=0.0)) > max_gradient
    )
    m = m | (jnp.abs(jnp.diff(cur[1, ...], axis=-2, append=0.0)) > max_gradient)
    bad = bad | m
    if check_dev:
      nan_val = jnp.array(jnp.nan, dtype=work_dtype)
      cur = jnp.where(m[jnp.newaxis, ...], nan_val, cur)

  if check_dev:
    med = _median_3x3_jax(jnp.nan_to_num(cur))
    bad = bad | (jnp.max(jnp.abs(med - cur), axis=0) > max_deviation)

  return bad


def reconcile_flows(flows: Sequence[np.ndarray], max_gradient: float,
                    max_deviation: float, min_patch_size: int,
                    min_delta_z: int = 0) -> np.ndarray:
  """Reconciles multiple flows.

  Args:
    flows: sequence of [c, z, y, x] flow arrays, sorted in order of decreasing
      preference; 'c' can be 2 or 3
    max_gradient: maximum absolute value of the gradient of a flow component;
      when <= 0, the constraint is not applied
    max_deviation: maximum absolute deviation from the 3x3-window median of a
      flow component; when <= 0, the constraint is not applied
    min_patch_size: minimum size of a connected component of the flow field
      in pixels; when <= 0, the constraint is not applied
    min_delta_z: for 3-channel flows, the minimum absolute value of the z
      offset at which flow data is considered valid

  Returns:
    reconciled flow field in a [c, z, y, x] array
  """
  ret = flows[0].copy()
  assert ret.shape[0] in (2, 3)
  for f in flows[1:]:
    # Try to fill any invalid values.
    m = np.isnan(ret[0, ...])
    if ret.shape[0] == 3:
      m = m & (np.abs(f[2, ...]) >= min_delta_z)
    if np.any(m):
      ret[:, m] = f[:, m]

  if max_gradient > 0 or max_deviation > 0:
    bad_dev = _reconciled_flow_bad_mask_jit(
        jnp.asarray(ret[:2, ...]),
        float(max_gradient),
        float(max_deviation),
        check_grad=(max_gradient > 0),
        check_dev=(max_deviation > 0),
    )
    apply_mask(ret, np.asarray(bad_dev))

  if min_patch_size > 0:
    bad = np.zeros(ret[0, ...].shape, dtype=bool)
    valid = ~np.any(np.isnan(ret), axis=0)
    for z in range(valid.shape[0]):
      labeled, _ = ndimage.label(valid[z, ...])
      sizes = np.bincount(labeled.ravel())
      bad[z, ...] = (sizes < min_patch_size)[labeled]
    apply_mask(ret, bad)

  return ret


def reconcile_flows_batch(
    flow_map: Mapping[_K, np.ndarray],
    max_gradient: float,
    max_deviation: float,
    min_patch_size: int,
    min_delta_z: int = 0,
) -> dict[_K, np.ndarray]:
  """Applies reconcile_flows to a dictionary of 2D `[c, y, x]` seam flows.

  Args:
    flow_map: mapping from arbitrary keys to 3D `[c, y, x]` flow arrays with
      `c` in `(2, 3)`. Arrays sharing the same shape are stacked along the Z
      axis and filtered in a single `reconcile_flows` call.
    max_gradient: maximum absolute value of the gradient of a flow component;
      disabled when <= 0.
    max_deviation: maximum absolute deviation from the 3x3-window median of a
      flow component; disabled when <= 0.
    min_patch_size: minimum size of a connected component of the flow field in
      pixels; disabled when <= 0.
    min_delta_z: ignored; retained only for signature compatibility with
      `reconcile_flows` since each entry is passed as a single-element flow
      sequence.

  Returns:
    Dictionary mapping the same keys to writeable, C-contiguous `[c, y, x]`
    NumPy flow arrays.
  """
  if not flow_map:
    return {}

  unpacked: dict[_K, np.ndarray] = {}
  for shape, grp_keys in _group_by_shape(flow_map).items():
    if len(shape) != 3 or shape[0] not in (2, 3):
      raise ValueError(
          f'Expected [c, y, x] array with c in (2, 3), got shape {shape}'
      )
    packed = np.stack([np.asarray(flow_map[k]) for k in grp_keys], axis=1)
    out = reconcile_flows(
        [packed],
        max_gradient=max_gradient,
        max_deviation=max_deviation,
        min_patch_size=min_patch_size,
        min_delta_z=min_delta_z,
    )
    for i, k in enumerate(grp_keys):
      unpacked[k] = out[:, i, :, :].copy()
  return {k: unpacked[k] for k in flow_map}
