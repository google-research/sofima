# coding=utf-8
# Copyright 2022-2023 The Google Research Authors.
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
"""Elastic image tile stitching.

For elastic stitching, every tile is modeled as a spring-mass mesh (similarly
to a complete section during alignment), and the meshes are packed into a
single array of shape [2, N, y, x] where N is the number of tiles and the 1st
dimension represents the XY position of the mesh node at (x, y).
"""

import collections.abc
import enum
import functools as ft
from typing import Any, Mapping, Sequence, Union

from connectomics.common import bounding_box
import jax
import jax.numpy as jnp
import numpy as np
from sofima import flow_field
from sofima import map_utils

Vector = Union[tuple[int, int], tuple[int, int, int]]  # [z]yx order

TileXY = tuple[int, int]
ShapeXYZ = tuple[int, int, int]
TileFlow = dict[TileXY, np.ndarray]
TileOffset = dict[TileXY, Vector]
TileFlowData = tuple[np.ndarray, TileFlow, TileOffset]


class NeighborInfo(enum.IntEnum):
  """Semantic aliases for indices in the neighbor info array.

  The values here define metadata for a connection between two NN tiles.
  """

  # Neighboring tile index.
  nbor_idx = 0
  # Index within the flow array.
  flow_idx = 1
  # Offset between the two tiles in the dimension orthogonal to the overlap dim,
  # as estimated in stitch_rigid.compute_coarse_offsets (in pixels).
  coarse_offset_ortho = 2
  # Size of the flow array along the dimension orthogonal to the overlap dim.
  flow_size_ortho = 3
  # Size of the flow array along the overlap dimension.
  flow_size_overlap = 4
  # Components of the offset vector (as returned by compute_flow_map) used
  # to define the relative position of the two tiles when computing the flow
  # field.
  fine_off_x = 5
  fine_off_y = 6
  # Dimension along which the neighboring tile was found (0:x, 1:y).
  dim = 7

  # Like the corresponding _ortho fields, but for the 'z' dimension.
  # Only used for 3d meshes.
  coarse_offset_z = 8
  flow_size_z = 9
  fine_off_z = 10


def _relative_intersection(
    box1: bounding_box.BoundingBox, box2: bounding_box.BoundingBox
) -> tuple[bounding_box.BoundingBox, bounding_box.BoundingBox]:
  ibox = box1.intersection(box2)
  return (
      bounding_box.BoundingBox(start=ibox.start - box1.start, size=ibox.size),  # pyrefly: ignore[missing-attribute]
      bounding_box.BoundingBox(start=ibox.start - box2.start, size=ibox.size),  # pyrefly: ignore[missing-attribute]
  )


def compute_flow_map3d(
    tile_map: Mapping[TileXY, Any],
    tile_shape: ShapeXYZ,
    offset_map: np.ndarray,
    axis: int,
    patch_size: Vector = (120, 120, 120),
    stride: Vector = (40, 40, 40),
    batch_size: int = 16,
    max_shift: int | Sequence[int] | None = None,
    use_multi_device: bool = False,
) -> tuple[TileFlow, TileOffset]:
  """Computes fine flow between two horizontally or vertically adjacent 3d tiles.

  Args:
    tile_map: maps (x, y) tile coordinates to ndarray-like objects storing
      individual tile data; even object should have shape [1, z, y, x] and allow
      standard indexing
    tile_shape: XYZ shape of an individual 3d tile
    offset_map: [3, 1, y, x]-shaped array where the vector spanning the first
      dimension is a coarse XYZ offset between the tiles (x,y) and (x+1,y) or
      (x,y+1)
    axis: axis along which to look for the neighboring tile (0:x, 1:y)
    patch_size: ZYX patch size in pixels
    stride: ZYX stride for the flow map in pixels
    batch_size: number of flow vectors to estimate simultaneously
    max_shift: optional max allowed shift magnitude along each axis (should be
      at least stride + max elastic shift to cover stride-aligned overlap
      rounding); enables Overlap-Save cross-correlation and multi-seam batching
    use_multi_device: whether to shard macro-tiles across all local JAX devices
      when max_shift is set

  Returns:
    tuple of dictionaries:
      (x, y) -> flow array
      (x, y) -> xyz offset at which the following tile was positioned (relative
        to its native position on the grid) before the flow was computed
  """
  mfc = flow_field.JAXMaskedXCorrWithStatsCalculator(
      max_shift=max_shift, use_multi_device=use_multi_device
  )
  eff_batch_size = max(batch_size, 512) if max_shift is not None else batch_size
  if max_shift is None or any(p % s != 0 for p, s in zip(patch_size, stride)):
    max_buffer_bytes = 0
  else:
    max_buffer_bytes = 256 * 1024 * 1024
  ret, offsets = {}, {}
  keys: list[TileXY] = []
  pres: list[np.ndarray] = []
  posts: list[np.ndarray] = []
  buffered_bytes = 0
  grid_yx_shape = offset_map.shape[-2:]
  pad_width = [[0, 0]] + [
      [p, p - 1] for p in np.array(patch_size) // 2 // stride
  ]

  def _flush() -> None:
    nonlocal buffered_bytes
    if not keys:
      return
    flows = mfc.flow_field_batch(
        pres,
        posts,
        patch_size=patch_size,
        step=stride,
        batch_size=eff_batch_size,
    )
    for key, f in zip(keys, flows):
      ret[key] = np.pad(f, pad_width, constant_values=np.nan)
    keys.clear()
    pres.clear()
    posts.clear()
    buffered_bytes = 0

  for y in range(0, grid_yx_shape[0] - axis):
    for x in range(0, grid_yx_shape[1] - (1 - axis)):
      # Neighbor tile coordinates.
      ny = y + axis
      nx = x + (1 - axis)

      tile_pre = tile_map[(x, y)]
      tile_post = tile_map[(nx, ny)]

      # Offset here comes from a prior process that established the actual
      # overlap between nearby tiles. These offsets are relative to the default
      # grid layout of the tiles with (dx, dy)-stepping.
      offset = offset_map[:, 0, y, x]  # off_[xyz]

      curr_box = bounding_box.BoundingBox(start=(0, 0, 0), size=tile_shape)
      nbor_box = bounding_box.BoundingBox(
          start=(
              tile_shape[0] * (1 - axis) + offset[0],
              tile_shape[1] * axis + offset[1],
              offset[2],
          ),
          size=tile_shape,
      )
      isec_curr, isec_nbor = _relative_intersection(curr_box, nbor_box)

      # The start coordinate within the preceding tile, in the direction of the
      # tile-tile connection, be aligned to a multiple of stride size.
      overlap = isec_curr.size[axis]  # xyz, scalar

      offset_within_tile = tile_shape[axis] - overlap
      rounded_offset = offset_within_tile // stride[2 - axis] * stride[2 - axis]
      new_overlap = tile_shape[axis] - rounded_offset  # xyz, scalar
      diff = new_overlap - overlap  # xyz, scalar

      off = np.zeros([3])
      off[axis] = -diff

      # The starting coordinates in the orthogonal directions should also be
      # at a multiple of stride size.
      for ax in 0, 1, 2:
        if ax == axis:
          continue

        s = stride[2 - axis]

        if isec_curr.start[ax] > 0:
          diff = s * np.round(isec_curr.start[ax] / s) - isec_curr.start[ax]
          off[ax] = diff
        elif isec_nbor.start[ax] > 0:
          diff = s * np.round(isec_nbor.start[ax] / s) - isec_nbor.start[ax]
          off[ax] = -diff

      nbor_box = nbor_box.translate(off)  # pyrefly: ignore[bad-argument-type]
      isec_curr, isec_nbor = _relative_intersection(curr_box, nbor_box)

      assert np.all(isec_curr.start % s == 0)  # pyrefly: ignore[unbound-name]
      assert np.all(isec_nbor.start % s == 0)

      offset = np.array(nbor_box.start - curr_box.start)
      offset[axis] = -isec_curr.size[axis]
      offsets[(x, y)] = tuple(offset.tolist())

      pre = tile_pre[isec_curr.to_slice4d()].squeeze(axis=0)
      post = tile_post[isec_nbor.to_slice4d()].squeeze(axis=0)

      assert pre.shape == post.shape
      pair_bytes = pre.nbytes + post.nbytes
      if keys and buffered_bytes + pair_bytes > max_buffer_bytes:
        _flush()
      keys.append((x, y))
      pres.append(pre)
      posts.append(post)
      buffered_bytes += pair_bytes
      del pre, post
      if buffered_bytes >= max_buffer_bytes:
        _flush()

  _flush()

  return ret, offsets


def _extract_2d_seam_pairs(
    tile_map: Mapping[TileXY, np.ndarray],
    offset_map: np.ndarray,
    axis: int,
    stride: tuple[int, int],
) -> tuple[list[TileXY], list[np.ndarray], list[np.ndarray], TileOffset]:
  """Extracts stride-aligned 2D overlap strips for horizontal or vertical NNs."""
  yx_shape = offset_map.shape[-2:]
  keys: list[TileXY] = []
  pres: list[np.ndarray] = []
  posts: list[np.ndarray] = []
  offsets: TileOffset = {}

  for y in range(0, yx_shape[0] - axis):
    for x in range(0, yx_shape[1] - (1 - axis)):
      if np.isnan(offset_map[0, y, x]):
        continue

      pre = tile_map[x, y]
      post = tile_map[x + (1 - axis), y + axis]

      offset = offset_map[:, y, x]  # off_x, off_y

      # The start coordinate should be aligned to a multiple of stride size.
      rounded_offset = stride[::-1] * np.round(offset / stride[::-1])

      overlap = -int(offset[axis])
      overlap = pre.shape[1 - axis] - (
          (pre.shape[1 - axis] - overlap) // stride[1 - axis] * stride[1 - axis]
      )

      # Offset in the direction orthogonal to the overlap.
      ortho_offset = int(rounded_offset[1 - axis])

      pre_sel = list(np.index_exp[:, :])
      post_sel = list(np.index_exp[:, :])
      pre_sel[1 - axis] = np.s_[-overlap:]
      post_sel[1 - axis] = np.s_[:overlap]

      if ortho_offset > 0:  # post is shifted down relative to pre
        pre_sel[axis] = np.s_[ortho_offset:]  # pyrefly: ignore[unsupported-operation]
        post_sel[axis] = np.s_[:-ortho_offset]  # pyrefly: ignore[unsupported-operation]
      elif ortho_offset < 0:  # post is shifted up relative to pre
        pre_sel[axis] = np.s_[:ortho_offset]  # pyrefly: ignore[unsupported-operation]
        post_sel[axis] = np.s_[-ortho_offset:]  # pyrefly: ignore[unsupported-operation]

      pre = pre[tuple(pre_sel)]
      post = post[tuple(post_sel)]

      keys.append((x, y))
      pres.append(pre)
      posts.append(post)
      if axis == 0:
        offsets[x, y] = (-overlap, ortho_offset)
      else:
        offsets[x, y] = (ortho_offset, -overlap)

  return keys, pres, posts, offsets


def compute_flow_map(
    tile_map: Mapping[TileXY, np.ndarray],
    offset_map: np.ndarray,
    axis: int,
    patch_size: Vector = (120, 120),
    stride: Vector = (20, 20),
    batch_size: int = 256,
    max_shift: int | Sequence[int] | None = None,
    use_multi_device: bool = False,
) -> tuple[TileFlow, TileOffset]:
  """Computes fine flow between two horizontally or vertically adjacent 2d tiles.

  Args:
    tile_map: maps (x, y) tile coordinates to the tile image content
    offset_map: [2, y, x]-shaped array where the vector spanning the first
      dimension is a coarse XY offset between the tiles (x,y) and (x+1,y) or
      (x,y+1)
    axis: axis along which to look for the neighboring tile (0:x, 1:y)
    patch_size: YX patch size in pixels
    stride: YX stride for the flow map in pixels
    batch_size: number of flow vectors to estimate simultaneously
    max_shift: optional max allowed shift magnitude along each axis (should be
      at least stride + max elastic shift to cover stride-aligned overlap
      rounding); enables Overlap-Save cross-correlation and multi-seam batching
    use_multi_device: whether to shard macro-tiles across all local JAX devices
      when max_shift is set

  Returns:
    tuple of dictionaries:
      (x, y) -> flow array
      (x, y) -> xy offset with which the flow was computed
  """
  mfc = flow_field.JAXMaskedXCorrWithStatsCalculator(
      max_shift=max_shift, use_multi_device=use_multi_device
  )
  eff_batch_size = (
      max(batch_size, 4096) if max_shift is not None else batch_size
  )
  stride_2d = (int(stride[0]), int(stride[1]))
  pad_y = patch_size[0] // 2 // stride_2d[0]
  pad_x = patch_size[1] // 2 // stride_2d[1]

  keys, pres, posts, offsets = _extract_2d_seam_pairs(
      tile_map, offset_map, axis, stride_2d
  )
  ret: TileFlow = {}
  if keys:
    flows = mfc.flow_field_batch(
        pres,
        posts,
        patch_size=patch_size,
        step=stride_2d,
        batch_size=eff_batch_size,
    )
    # The inverse flow (post, pre) is just -f, so it does not need to be
    # computed separately.
    for key, f in zip(keys, flows):
      ret[key] = np.pad(
          f,
          [[0, 0], [pad_y, pad_y - 1], [pad_x, pad_x - 1]],
          constant_values=np.nan,
      )

  return ret, offsets


def compute_flow_maps_xy(
    tile_map: Mapping[TileXY, np.ndarray],
    cx: np.ndarray,
    cy: np.ndarray,
    patch_size: Vector = (120, 120),
    stride: Vector = (20, 20),
    batch_size: int = 256,
    max_shift: int | Sequence[int] | None = None,
    use_multi_device: bool = False,
) -> tuple[tuple[TileFlow, TileOffset], tuple[TileFlow, TileOffset]]:
  """Computes horizontal and vertical 2D seam flows in a single fused wave.

  When patch_size, stride, and max_shift are isotropic, vertical (axis=1) strips
  are transposed into the same (ortho, overlap) layout as horizontal (axis=0)
  strips and packed into one `flow_field_batch` call, halving XLA compilations
  and doubling single-wave device occupancy.

  Args:
    tile_map: maps (x, y) tile coordinates to the tile image content
    cx: [2, y, x] coarse XY offsets between (x, y) and (x + 1, y)
    cy: [2, y, x] coarse XY offsets between (x, y) and (x, y + 1)
    patch_size: YX patch size in pixels
    stride: YX stride for the flow map in pixels
    batch_size: number of flow vectors to estimate simultaneously
    max_shift: optional max allowed shift magnitude along each axis
    use_multi_device: whether to shard macro-tiles across all local JAX devices
      when max_shift is set

  Returns:
    ((fine_x, offsets_x), (fine_y, offsets_y)) matching two `compute_flow_map`
    calls on axis=0 and axis=1.
  """
  stride_2d = (int(stride[0]), int(stride[1]))
  patch_2d = (int(patch_size[0]), int(patch_size[1]))
  can_fuse_xy = (
      max_shift is not None
      and patch_2d[0] == patch_2d[1]
      and stride_2d[0] == stride_2d[1]
      and (
          not isinstance(max_shift, collections.abc.Sequence)
          or (len(max_shift) == 2 and int(max_shift[0]) == int(max_shift[1]))
      )
  )
  if not can_fuse_xy:
    return (
        compute_flow_map(
            tile_map,
            cx,
            0,
            patch_size=patch_size,
            stride=stride,
            batch_size=batch_size,
            max_shift=max_shift,
            use_multi_device=use_multi_device,
        ),
        compute_flow_map(
            tile_map,
            cy,
            1,
            patch_size=patch_size,
            stride=stride,
            batch_size=batch_size,
            max_shift=max_shift,
            use_multi_device=use_multi_device,
        ),
    )

  keys_x, pres_x, posts_x, offsets_x = _extract_2d_seam_pairs(
      tile_map, cx, 0, stride_2d
  )
  keys_y, pres_y, posts_y, offsets_y = _extract_2d_seam_pairs(
      tile_map, cy, 1, stride_2d
  )
  fine_x: TileFlow = {}
  fine_y: TileFlow = {}
  pres_all = pres_x + [a.T for a in pres_y]
  posts_all = posts_x + [a.T for a in posts_y]
  if pres_all:
    mfc = flow_field.JAXMaskedXCorrWithStatsCalculator(
        max_shift=max_shift, use_multi_device=use_multi_device
    )
    flows_all = mfc.flow_field_batch(
        pres_all,
        posts_all,
        patch_size=patch_2d,
        step=stride_2d,
        batch_size=max(batch_size, 4096),
    )
    pad = patch_2d[0] // 2 // stride_2d[0]
    pad_width = [[0, 0], [pad, pad - 1], [pad, pad - 1]]
    nx = len(keys_x)
    for key, f in zip(keys_x, flows_all[:nx]):
      fine_x[key] = np.pad(f, pad_width, constant_values=np.nan)
    for key, f_t in zip(keys_y, flows_all[nx:]):
      f_orig = np.transpose(f_t[[1, 0, 2, 3]], (0, 2, 1))
      fine_y[key] = np.pad(f_orig, pad_width, constant_values=np.nan)
  return (fine_x, offsets_x), (fine_y, offsets_y)


def aggregate_arrays(
    x_data: TileFlowData,
    y_data: TileFlowData,
    tile_coords: Sequence[TileXY],
    coarse_mesh: np.ndarray,
    stride: Vector,
    tile_shape: Vector,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[TileXY, int]]:
  """Aggregates data for all tiles into single arrays.

  Args:
    x_data: tuple of: array of offsets computed between (x, y) and (x + 1, y)
      tiles; dictionary mapping tile coordinates (x, y) to a flow field between
      tiles (x, y) and (x + 1, y); dictionary mapping tile coordinates to an XY
      offset vector used to determine the relative position of the tiles when
      the flow was computed
    y_data: same as x_data, but for (x, y) and (x, y + 1) tiles
    tile_coords: sequence of (x, y) tile coordinates
    coarse_mesh: solution of rigid stitching (see
      stitch_rigid.optimize_coarse_mesh)
    stride: YX stride for the mesh coordinate and flow maps in pixels
    tile_shape: YX shape of the tile image

  Returns:
    tuple of:
      [2 or 3, N, [z,] y, x] array of flows between horizontal NN tiles
      [2 or 3, M, [z,] y, x] array of flows between vertical NN tiles
      [2 or 3, n, [z,] y, x] array of meshes for all tiles
      [n, 4, 8 or 11] array of tile neigbbor metadata; the index in the last
      dimension
        of this array can be interpreted as described in NeighborInfo
      dictionary mapping tile coordinates to a scalar index within the 1st
        dimension of the returned arrays
  """
  cx, fine_x, offsets_x = x_data
  cy, fine_y, offsets_y = y_data

  assert cx.ndim == 3
  assert cy.ndim == 3

  # Map tile coordinate to a linear scalar index. Note that tiles might have
  # their own external IDs, which we do *not* use here. For this function,
  # we need a dense linear index.
  key_to_idx = {(tx, ty): i for i, (tx, ty) in enumerate(tile_coords)}

  dim = len(stride)

  # Single arrays for all mesh and flow data. Dims are:
  #  xy[z], tile index, [z_size,] y_size, x_size
  fx_shape = np.max(
      [v.shape for v in fine_x.values()] + [(dim,) + (1,) * dim], axis=0
  )
  fy_shape = np.max(
      [v.shape for v in fine_y.values()] + [(dim,) + (1,) * dim], axis=0
  )
  fx_all = np.full([dim, len(key_to_idx)] + fx_shape[1:].tolist(), np.nan)
  fy_all = np.full([dim, len(key_to_idx)] + fy_shape[1:].tolist(), np.nan)

  # Populate flow tables. The individual flow fields can be smaller than the
  # XY size of the array entry. The flow fields always start at (0,0) and
  # are padded with nan's as necessary.
  for k, i in key_to_idx.items():
    # TODO(mjanusz): Consider using the clean_flow function here instead of
    # just dropping the flow metadata channels and using the offset vector
    # (first 2 dimensions) only.
    if k in fine_x:
      f = fine_x[k]
      sel = tuple(
          [np.s_[:]]
          + [np.s_[: f.shape[-d]] for d in reversed(range(1, dim + 1))]
      )
      fx_all[:, i][sel] = f[:dim]

    if k in fine_y:
      f = fine_y[k]
      sel = tuple(
          [np.s_[:]]
          + [np.s_[: f.shape[-d]] for d in reversed(range(1, dim + 1))]
      )
      fy_all[:, i][sel] = f[:dim]

  def _nbor_info_2d(key, flow_key, coarse, fine, offsets, axis):
    xo, yo = coarse
    ortho, overlap = fine[flow_key].shape[-2:]
    if axis == 1:
      overlap, ortho = ortho, overlap

    off = offsets[flow_key]
    return (
        key_to_idx[key],
        key_to_idx[flow_key],
        yo if axis == 0 else xo,
        ortho,
        overlap,
        off[0],
        off[1],
        axis,
    )

  def _nbor_info_3d(key, flow_key, coarse, fine, offsets, axis):
    xo, yo, zo = coarse
    size_z, ortho, overlap = fine[flow_key].shape[-3:]
    if axis == 1:
      overlap, ortho = ortho, overlap
    off = offsets[flow_key]

    return (
        key_to_idx[key],
        key_to_idx[flow_key],
        yo if axis == 0 else xo,
        ortho,
        overlap,
        off[0],
        off[1],
        axis,
        zo,
        size_z,
        off[2],
    )

  def _nbor_info(key, flow_key, coarse, fine, offsets, axis):
    if dim == 2:
      return _nbor_info_2d(key, flow_key, coarse, fine, offsets, axis)
    else:
      return _nbor_info_3d(key, flow_key, coarse, fine, offsets, axis)

  # Build a neighbor info table. Dimensions are:
  #   tile_idx, edge_idx, data
  # where the meaning of the position along the last dim is described
  # by NeighborInfo.
  nbors = np.full((len(key_to_idx), 4, 8 if dim == 2 else 11), -1, dtype=int)
  for tx, ty in tile_coords:
    i = key_to_idx[tx, ty]
    if (tx - 1, ty) in fine_x:
      key = flow_key = tx - 1, ty
      nbors[i, 0, :] = _nbor_info(
          key, flow_key, cx[:, ty, tx - 1], fine_x, offsets_x, 0
      )

    if (tx, ty) in fine_x:
      key = tx + 1, ty
      flow_key = tx, ty
      nbors[i, 1, :] = _nbor_info(
          key, flow_key, cx[:, ty, tx], fine_x, offsets_x, 0
      )

    if (tx, ty - 1) in fine_y:
      key = flow_key = tx, ty - 1
      nbors[i, 2, :] = _nbor_info(
          key, flow_key, cy[:, ty - 1, tx], fine_y, offsets_y, 1
      )

    if (tx, ty) in fine_y:
      key = tx, ty + 1
      flow_key = tx, ty
      nbors[i, 3, :] = _nbor_info(
          key, flow_key, cy[:, ty, tx], fine_y, offsets_y, 1
      )

  mesh_shape = (np.array(tile_shape) // stride).tolist()
  x_all = np.zeros([dim, len(key_to_idx)] + mesh_shape, dtype=np.float32)

  # The coarse solution forms the initial conditions for fine mesh optimization.
  for tx, ty in tile_coords:
    x_all[:, key_to_idx[tx, ty], ...] = coarse_mesh[:, ty, tx].reshape(
        (dim,) + (1,) * dim
    )

  return fx_all, fy_all, x_all, nbors, key_to_idx


_CANONICAL_SLOT_DIMS = np.array([0, 0, 1, 1], dtype=np.int32)


def _has_canonical_slots(nbors_np: np.ndarray) -> bool:
  """Returns True if nbors has 4 slots with valid rows matching [0, 0, 1, 1]."""
  if nbors_np.ndim < 2 or nbors_np.shape[-2] != 4:
    return False
  valid = nbors_np[..., NeighborInfo.nbor_idx] >= 0
  dims = nbors_np[..., NeighborInfo.dim]
  return bool(np.all((~valid) | (dims == _CANONICAL_SLOT_DIMS)))


def _slot_starts(
    row: jnp.ndarray,
    mult: int | jnp.ndarray,
    mesh_spatial: tuple[int, ...],
    axis_dim: int,
) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
  """Computes flow-to-neighbor start and target-mesh paste offsets ([z,] y, x)."""
  flow_overlap = row[NeighborInfo.flow_size_overlap]
  flow_ortho = row[NeighborInfo.flow_size_ortho]
  offset_ortho = row[NeighborInfo.coarse_offset_ortho]

  start_par = jnp.where(
      mult == 1, mesh_spatial[-axis_dim - 1] - flow_overlap, 0
  )
  start_ortho = jnp.where(
      mult * offset_ortho > 0, mesh_spatial[axis_dim - 2] - flow_ortho, 0
  )
  start_yx = (
      start_ortho * (1 - axis_dim) + axis_dim * start_par,
      start_ortho * axis_dim + (1 - axis_dim) * start_par,
  )

  tg_start_par = jnp.where(
      mult == 1, 0, mesh_spatial[-axis_dim - 1] - flow_overlap
  )
  tg_start_ortho = jnp.where(
      mult * offset_ortho < 0, mesh_spatial[axis_dim - 2] - flow_ortho, 0
  )
  tg_start_yx = (
      tg_start_par * axis_dim + (1 - axis_dim) * tg_start_ortho,
      tg_start_par * (1 - axis_dim) + axis_dim * tg_start_ortho,
  )

  if len(mesh_spatial) == 3:
    offset_z = row[NeighborInfo.coarse_offset_z]
    flow_z = row[NeighborInfo.flow_size_z]
    start_z = jnp.where(mult * offset_z > 0, mesh_spatial[0] - flow_z, 0)
    tg_start_z = jnp.where(mult * offset_z < 0, mesh_spatial[0] - flow_z, 0)
    return (start_z, *start_yx), (tg_start_z, *tg_start_yx)
  return start_yx, tg_start_yx


_FINE_OFF_COLS = (
    NeighborInfo.fine_off_x,
    NeighborInfo.fine_off_y,
    NeighborInfo.fine_off_z,
)


def _fine_offset(row: jnp.ndarray, dim: int) -> jnp.ndarray:
  """Extracts [x, y(, z)] fine offset reshaped for broadcasting over a strip."""
  return jnp.array([row[c] for c in _FINE_OFF_COLS[:dim]]).reshape(
      (dim,) + (1,) * dim
  )


def _strip_gather_indices(
    tg_start: Sequence[jax.Array],
    mesh_spatial: tuple[int, ...],
    flow_spatial: tuple[int, ...],
) -> tuple[list[jax.Array], jax.Array]:
  """Computes clipped 1D gather indices and spatial in-bounds mask."""
  dim = len(mesh_spatial)
  clipped = []
  in_bounds: jax.Array | bool = True
  for axis, (m_sz, f_sz, tg_s) in enumerate(
      zip(mesh_spatial, flow_spatial, tg_start)
  ):
    rel = jnp.arange(m_sz) - tg_s
    clipped.append(jnp.clip(rel, 0, f_sz - 1))
    bcast_shape = (1,) * axis + (m_sz,) + (1,) * (dim - 1 - axis)
    in_bounds = in_bounds & ((rel >= 0) & (rel < f_sz)).reshape(bcast_shape)
  return clipped, jnp.asarray(in_bounds)


def _gather_separable(
    arr: jax.Array, indices: Sequence[jax.Array], leading_axes: int
) -> jax.Array:
  """Gathers along trailing spatial axes using separable 1D takes."""
  out = arr
  for axis, idx in enumerate(indices):
    out = jnp.take(out, idx, axis=leading_axes + axis)
  return out


def _compose_strip(
    nbor_flow: jnp.ndarray,
    start: Sequence[jax.Array],
    nbor_mesh: jnp.ndarray,
    stride: map_utils.StrideZYX,
) -> jnp.ndarray:
  """Composes a neighbor strip flow with nbor_mesh without 3D promotion."""
  spatial_dim = nbor_mesh.shape[0]
  stride_vec = map_utils._as_vec(stride, spatial_dim)  # pylint: disable=protected-access
  query_coords = []
  for a in range(spatial_dim):
    f_sz = nbor_flow.shape[1 + a]
    bcast_shape = (1,) * a + (f_sz,) + (1,) * (spatial_dim - 1 - a)
    q_a = (
        jnp.arange(f_sz).reshape(bcast_shape)
        + start[a]
        + nbor_flow[spatial_dim - 1 - a] / float(stride_vec[a])
    )
    query_coords.append(q_a)

  # Linear interpolation of the neighbor reference grid at query_coords cancels
  # the flow reference grid identically, leaving only nbor_flow[c].
  return jnp.stack(
      [
          jax.scipy.ndimage.map_coordinates(
              nbor_mesh[c],
              query_coords,
              order=1,
              mode='constant',
              cval=np.nan,
          )
          + nbor_flow[c]
          for c in range(spatial_dim)
      ],
      axis=0,
  )


@ft.partial(jax.jit, static_argnames=['stride', 'dim'])
def _apply_flow(
    base_mesh: jnp.ndarray,
    nbor_mesh: jnp.ndarray,
    nbor_flow: jnp.ndarray,
    mult: int | jnp.ndarray,
    stride: float | tuple[float, ...],
    nbor_data: jnp.ndarray,
    dim: int,
    valid_nbor: bool | jnp.ndarray = True,
) -> jnp.ndarray:
  """Updates mesh with data for a neighboring tile.

  Args:
    base_mesh: [2 or 3, [z, ] y, x] mesh of the current tile
    nbor_mesh: [2 or 3, [z, ] y, x] mesh of the other tile
    nbor_flow: [2 or 3, n, [z, ] y, x] flow array for all tile pairs
    mult: multiplier for the flow
    stride: [z]yx stride for the flow and mesh data
    nbor_data: [8 or 11] array of neighbor info
    dim: 0 if processing a horizontal (x) NN, 1 if vertical (y)
    valid_nbor: boolean scalar indicating whether this neighbor slot is active

  Returns:
    base_mesh, with part corresponding to neighboring tile updated
  """
  if nbor_flow.size == 0:
    return base_mesh

  spatial_dim = base_mesh.shape[0]
  mesh_spatial = tuple(base_mesh.shape[1:])
  start, tg_start = _slot_starts(nbor_data, mult, mesh_spatial, dim)

  # Compute the updated mesh part by composing the neighbor mesh with
  # the corresponding flow data.
  safe_flow_idx = jnp.maximum(nbor_data[NeighborInfo.flow_idx], 0)
  nbor_flow_slice = mult * jax.lax.dynamic_index_in_dim(
      nbor_flow, safe_flow_idx, axis=1, keepdims=False
  )
  update = _compose_strip(nbor_flow_slice, start, nbor_mesh, stride)
  update = update + mult * _fine_offset(nbor_data, spatial_dim)

  # Paste the updated mesh part into the current mesh using 1D separable gather
  # instead of unaligned dynamic_update_slice (avoids scalar VPU loops on TPU).
  gather_idx, spatial_in_bounds = _strip_gather_indices(
      tg_start, mesh_spatial, tuple(update.shape[1:])
  )
  in_bounds = valid_nbor & spatial_in_bounds
  sampled = _gather_separable(update, gather_idx, leading_axes=1)
  return jnp.where(
      in_bounds[None, ...] & ~jnp.isnan(sampled), sampled, base_mesh
  )


@ft.partial(jax.jit, static_argnames=['stride'])
def _update_mesh(
    mesh: jnp.ndarray,
    nbor_data: jnp.ndarray,
    x: jnp.ndarray,
    fx: jnp.ndarray,
    fy: jnp.ndarray,
    stride: float | tuple[float, ...] = (20, 20),
) -> jnp.ndarray:
  """Updates mesh with data for a neighboring tile.

  Args:
    mesh: [2 or 3, [z,] y, x] mesh to update
    nbor_data: [max(NeighborInfo)] array of neighbor info
    x: [2 or 3, n, [z,] y, x] array of mesh node positions for all tiles
    fx: [2 or 3, n, [z,] y, x] array of flow data for horizontal tile NNs
    fy: [2 or 3, n, [z,] y, x] array of flow data for vertical tile NNs
    stride: [z]yx stride for the flow and mesh data

  Returns:
    [2 or 3, [z,] y, x] updated mesh
  """
  nbor_idx = nbor_data[NeighborInfo.nbor_idx]
  flow_idx = nbor_data[NeighborInfo.flow_idx]

  # -1 -> flow tells us how to move neighbor to match us (prev=us, post=nbor)
  # +1 -> flow tells us how to move us to match neighbor (prev=nbor, post=us)
  mult = jnp.where(nbor_idx == flow_idx, 1, -1)
  safe_nbor_idx = jnp.maximum(nbor_idx, 0)
  nbor_mesh = jax.lax.dynamic_index_in_dim(
      x, safe_nbor_idx, axis=1, keepdims=False
  )
  unused = 1
  # pylint: disable=g-long-lambda
  return (  # pyrefly: ignore[bad-return]
      jax.lax.cond(
          nbor_idx == -1,  # invalid index?
          lambda _: mesh,  # nothing to update
          lambda _: jax.lax.cond(
              nbor_data[NeighborInfo.dim] == 0,  # horizontal neighbor?
              lambda _: _apply_flow(
                  mesh, nbor_mesh, fx, mult, stride, nbor_data, 0
              ),
              lambda _: _apply_flow(
                  mesh, nbor_mesh, fy, mult, stride, nbor_data, 1
              ),
              None,
          ),
          None,
      )
  ), unused
  # pylint: enable=g-long-lambda


def _compute_target_mesh_scan(
    nbor_data: jnp.ndarray,
    x: jnp.ndarray,
    fx: jnp.ndarray,
    fy: jnp.ndarray,
    stride: float | tuple[float, ...],
) -> jnp.ndarray:
  """Computes a tile target mesh via lax.scan over arbitrary neighbor rows."""
  dim = x.shape[0]
  mesh = jnp.full((dim,) + tuple(x.shape[-dim:]), np.nan, dtype=x.dtype)
  return jax.lax.scan(
      ft.partial(_update_mesh, x=x, fx=fx, fy=fy, stride=stride),
      mesh,
      nbor_data,
  )[0]


def compute_target_mesh(
    nbor_data: jnp.ndarray,
    x: jnp.ndarray,
    fx: jnp.ndarray,
    fy: jnp.ndarray,
    stride: Vector = (20, 20),
) -> jnp.ndarray:
  """Computes the target mesh for a tile mesh.

  Given a tile mesh, flow fields can be used to define virtual springs which
  connect some nodes in this mesh to points in the meshes of neighboring tiles.
  This function computes the locations of these points and assembles them into
  an array ("target mesh"). This target mesh can be used to compute forces
  acting on the current tile mesh and pulling it to match the neighboring
  tiles.

  A typical application is to vmap this function over the nbor array, e.g.:
    vmap(partial(compute_target_mesh, x=x, fx=fx, fy=fy))(nbors)

  Args:
    nbor_data: [4, 8 or 11] array of neighbor info as produced by
      `aggregate_arrays`, with slots (0, 1) horizontal (`dim=0`) and slots
      (2, 3) vertical (`dim=1`); -1 in nbor and flow indices indicates invalid
      (missing) entries. Non-4-row tables (and concrete 4-row tables with
      non-canonical `NeighborInfo.dim` layouts) are dispatched via `lax.scan` on
      each row's `NeighborInfo.dim`; under `jax.jit`/`jax.vmap`, 4-row tables
      assume canonical `(0, 0, 1, 1)` slot dims and ignore rows with a
      mismatched `dim`.
    x: [2 or 3, n, [z, ]y, x] array with node positions
    fx: [2 or 3, n, [z, ]y, x] array with flow data for horizontal neighbors
    fy: [2 or 3, n, [z, ]y, x] array with flow data for vertical neighbors
    stride: [z]yx stride for the flow and mesh data

  Returns:
    [2 or 3, [z, ]y, x] array of target positions
  """
  use_unrolled = nbor_data.shape[0] == 4 and (
      isinstance(nbor_data, jax.core.Tracer)
      or _has_canonical_slots(np.asarray(nbor_data))
  )
  if use_unrolled:
    dim = x.shape[0]
    mesh = jnp.full((dim,) + tuple(x.shape[-dim:]), np.nan, dtype=x.dtype)
    # aggregate_arrays always populates slots (0, 1) as horizontal (dim=0)
    # neighbors and slots (2, 3) as vertical (dim=1) neighbors. Unrolling
    # directly avoids lax.cond branch duplication under jax.vmap.
    for slot_idx, flow_arr, axis_dim in (
        (0, fx, 0),
        (1, fx, 0),
        (2, fy, 1),
        (3, fy, 1),
    ):
      row = nbor_data[slot_idx]
      nbor_idx = row[NeighborInfo.nbor_idx]
      flow_idx = row[NeighborInfo.flow_idx]
      valid_nbor = (nbor_idx >= 0) & (row[NeighborInfo.dim] == axis_dim)
      mult = jnp.where(nbor_idx == flow_idx, 1, -1)
      safe_nbor_idx = jnp.maximum(nbor_idx, 0)
      nbor_mesh = jax.lax.dynamic_index_in_dim(
          x, safe_nbor_idx, axis=1, keepdims=False
      )
      mesh = _apply_flow(
          mesh,
          nbor_mesh,
          flow_arr,
          mult,
          stride,
          row,
          axis_dim,
          valid_nbor=valid_nbor,
      )
    return mesh

  return _compute_target_mesh_scan(nbor_data, x, fx, fy, stride)


def _eval_compiled_target_mesh(
    base_idx: jax.Array,
    frac: jax.Array,
    bias: jax.Array,
    x: jax.Array,
) -> jax.Array:
  """Evaluates precompiled bilinear/trilinear target mesh operator."""
  dim = x.shape[0]
  x_flat = x.reshape(dim, -1)
  frac = frac.astype(x.dtype)
  axis_strides = [1]
  for sz in reversed(x.shape[-dim + 1 :]):
    axis_strides.append(axis_strides[-1] * sz)
  axis_strides.reverse()

  def _interp(axis: int, idx: jax.Array) -> jax.Array:
    if axis == dim:
      return x_flat[:, idx]
    w1 = frac[axis : axis + 1]
    return (1.0 - w1) * _interp(axis + 1, idx) + w1 * _interp(
        axis + 1, idx + axis_strides[axis]
    )

  return _interp(0, base_idx) + bias


def _fallback_target_mesh_eval(
    nbors: jax.Array,
    fx: jax.Array,
    fy: jax.Array,
    x: jax.Array,
    *,
    stride: float | tuple[float, ...],
) -> jax.Array:
  """Fallback target mesh evaluator for degenerate or custom neighbor tables."""
  dim = x.shape[0]
  if x.shape[1] == 0 or nbors.shape[0] == 0:
    return jnp.full(
        (dim, nbors.shape[0]) + tuple(x.shape[-dim:]),
        np.nan,
        dtype=x.dtype,
    )
  out = jax.vmap(
      ft.partial(_compute_target_mesh_scan, x=x, fx=fx, fy=fy, stride=stride)
  )(nbors)
  perm = (1, 0) + tuple(range(2, out.ndim))
  return jnp.transpose(out, perm)


@ft.partial(jax.jit, static_argnames=('stride', 'spatial'))
def _compile_target_mesh_jit(
    nbors: jax.Array,
    fx: jax.Array,
    fy: jax.Array,
    stride: tuple[float, ...],
    spatial: tuple[int, ...],
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Precomputes 2D/3D multilinear gather indices, weights, and affine biases."""
  dim = len(spatial)

  def _compile_tile(nbor_data: jax.Array):
    base_idx = jnp.zeros(spatial, dtype=jnp.int32)
    frac = jnp.zeros((dim,) + spatial, dtype=jnp.float32)
    bias = jnp.full((dim,) + spatial, jnp.nan, dtype=jnp.float32)

    for slot_idx, flow_arr, axis_dim in (
        (0, fx, 0),
        (1, fx, 0),
        (2, fy, 1),
        (3, fy, 1),
    ):
      if flow_arr.size == 0:
        continue
      row = nbor_data[slot_idx]
      nbor_idx = row[NeighborInfo.nbor_idx]
      flow_idx = row[NeighborInfo.flow_idx]
      valid_nbor = (nbor_idx >= 0) & (row[NeighborInfo.dim] == axis_dim)
      mult = jnp.where(nbor_idx == flow_idx, 1, -1)
      safe_nbor_idx = jnp.maximum(nbor_idx, 0)
      safe_flow_idx = jnp.maximum(flow_idx, 0)

      start, tg_start = _slot_starts(row, mult, spatial, axis_dim)
      nbor_flow_slice = mult * jax.lax.dynamic_index_in_dim(
          flow_arr, safe_flow_idx, axis=1, keepdims=False
      )
      flow_spatial = tuple(nbor_flow_slice.shape[1:])

      valid_f: jax.Array | bool = True
      q_axes = []
      qf_axes = []
      for a in range(dim):
        bcast_shape = (1,) * a + (flow_spatial[a],) + (1,) * (dim - 1 - a)
        q_a = (
            jnp.arange(flow_spatial[a], dtype=jnp.float32).reshape(bcast_shape)
            + start[a]
            + nbor_flow_slice[dim - 1 - a] / stride[a]
        )
        qf_a = jnp.floor(q_a)
        valid_f = (
            valid_f
            & jnp.isfinite(q_a)
            & (qf_a >= 0.0)
            & (qf_a + 1.0 < float(spatial[a]))
        )
        q_axes.append(q_a)
        qf_axes.append(qf_a)
      valid_f = jnp.asarray(valid_f)

      b_idx_f = safe_nbor_idx
      w1_axes = []
      for a in range(dim):
        i0_a = jnp.clip(
            jnp.where(valid_f, qf_axes[a], 0.0).astype(jnp.int32),
            0,
            spatial[a] - 2,
        )
        b_idx_f = b_idx_f * spatial[a] + i0_a
        w1_axes.append(
            jnp.where(valid_f, q_axes[a] - qf_axes[a], 0.0).astype(jnp.float32)
        )

      # Linear interpolation of the neighbor reference grid at q cancels the
      # flow reference grid identically, leaving only flow + fine_offset.
      bias_f = (nbor_flow_slice + mult * _fine_offset(row, dim)).astype(
          jnp.float32
      )

      gather_idx, spatial_in_bounds = _strip_gather_indices(
          tg_start, spatial, flow_spatial
      )
      in_bounds = (
          valid_nbor
          & spatial_in_bounds
          & _gather_separable(valid_f, gather_idx, leading_axes=0)
      )
      base_idx = jnp.where(
          in_bounds,
          _gather_separable(b_idx_f, gather_idx, leading_axes=0),
          base_idx,
      )
      frac_s = _gather_separable(
          jnp.stack(w1_axes, axis=0), gather_idx, leading_axes=1
      )
      frac = jnp.where(in_bounds[None, ...], frac_s, frac)
      bias_s = _gather_separable(bias_f, gather_idx, leading_axes=1)
      bias = jnp.where(in_bounds[None, ...], bias_s, bias)

    return base_idx, frac, bias

  base_all, frac_all, bias_all = jax.vmap(_compile_tile)(nbors)
  perm = (1, 0) + tuple(range(2, dim + 2))
  return (
      base_all,
      jnp.transpose(frac_all, perm),
      jnp.transpose(bias_all, perm),
  )


def build_target_mesh_fn(
    nbors: np.ndarray | jax.Array,
    fx: np.ndarray | jax.Array,
    fy: np.ndarray | jax.Array,
    stride: map_utils.StrideZYX,
    mesh_shape: Sequence[int],
) -> jax.tree_util.Partial:
  """Precompiles target-mesh evaluation into a flat bilinear/trilinear gather.

  Eliminates per-FIRE-step `vmap(compute_target_mesh)` coordinate composition,
  dynamic neighbor slicing, and `fx`/`fy` arrays from the relaxation loop carry.
  Assumes tile mesh node positions `x` are finite; if a winning neighbor slot
  gathers `NaN` from `x`, it will not fall back to an earlier overlapping slot.

  Args:
    nbors: [n_tiles, 4, 8 or 11] neighbor metadata table from `aggregate_arrays`
      (slots (0, 1) horizontal `dim=0`, slots (2, 3) vertical `dim=1`;
      non-canonical slot layouts automatically fall back to `lax.scan`)
    fx: [dim, n_tiles, *flow_x_shape] horizontal seam flow array
    fy: [dim, n_tiles, *flow_y_shape] vertical seam flow array
    stride: [z]yx stride for the flow and mesh data
    mesh_shape: shape of the mesh array `x` ([2, n, y, x] or [3, n, z, y, x])

  Returns:
    PyTree-compatible `jax.tree_util.Partial` callable `prev_fn(x)` suitable for
    passing directly to `mesh.relax_mesh(..., prev_fn=prev_fn)`.
  """
  dim = int(mesh_shape[0]) if mesh_shape else -1
  if dim not in (2, 3):
    raise ValueError(
        f'Unsupported mesh dimensionality: {dim}. Expected 2 or 3.'
    )
  if len(mesh_shape) != dim + 2:
    raise ValueError(
        f'Expected {dim + 2}D mesh_shape for dim={dim}, got {mesh_shape}.'
    )
  n_tiles = int(mesh_shape[1])
  spatial = tuple(int(s) for s in mesh_shape[2:])
  nbors_np = np.asarray(nbors, dtype=np.int32)
  min_nbor_cols = 8 if dim == 2 else 11
  if nbors_np.ndim != 3 or nbors_np.shape[2] < min_nbor_cols:
    raise ValueError(
        f'Expected 3D nbors with at least {min_nbor_cols} columns for'
        f' dim={dim}, got shape {nbors_np.shape}.'
    )
  nbors_dev = jnp.asarray(nbors_np, dtype=jnp.int32)
  fx_dev = jnp.asarray(fx, dtype=jnp.float32)
  fy_dev = jnp.asarray(fy, dtype=jnp.float32)
  stride_vec = tuple(
      float(v) for v in map_utils._as_vec(stride, dim)  # pylint: disable=protected-access
  )

  if (
      n_tiles == 0
      or not _has_canonical_slots(nbors_np)
      or any(s < 2 for s in spatial)
  ):
    return jax.tree_util.Partial(
        ft.partial(_fallback_target_mesh_eval, stride=stride_vec),
        nbors_dev,
        fx_dev,
        fy_dev,
    )

  base_idx, frac, bias = _compile_target_mesh_jit(
      nbors_dev, fx_dev, fy_dev, stride_vec, spatial
  )
  return jax.tree_util.Partial(_eval_compiled_target_mesh, base_idx, frac, bias)
