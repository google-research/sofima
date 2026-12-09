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

"""Tests for mesh."""

import dataclasses
import functools
from typing import Any
from unittest import mock
import weakref

from absl.testing import absltest
import jax
import jax.numpy as jnp
import numpy as np
from sofima import flow_utils
from sofima import mesh
from sofima import stitch_elastic
from sofima import stitch_rigid


def _stitch_prev_fn_for_test(x_cur, *, fx_arr, fy_arr, nbors_arr):
  out = jax.vmap(
      lambda nb: stitch_elastic.compute_target_mesh(
          nb, x_cur, fx_arr, fy_arr, stride=(20, 20)
      )
  )(nbors_arr)
  return jnp.transpose(out, [1, 0, 2, 3])


def _scan_target_mesh_for_test(nbors, meshes, fx_arr, fy_arr, stride):
  dim = meshes.shape[0]
  init = jnp.full((dim,) + meshes.shape[-dim:], np.nan, dtype=meshes.dtype)
  out = jax.vmap(
      lambda nb: jax.lax.scan(
          lambda m, row: stitch_elastic._update_mesh(  # pylint: disable=protected-access
              m, row, meshes, fx_arr, fy_arr, stride=stride
          ),
          init,
          nb,
      )[0]
  )(jnp.asarray(nbors))
  perm = (1, 0) + tuple(range(2, out.ndim))
  return np.transpose(np.asarray(out), perm)


class MeshTest(absltest.TestCase):

  def test_relaxation_fire(self):
    x = np.zeros((2, 1, 50, 50))
    x[0, 0, 20:30, 10] = 3
    x[0, 0, 20:30, 40] = -4
    x[1, 0, 30, 10:20] = 2
    config = mesh.IntegrationConfig(
        dt=0.01,
        gamma=0.0,
        k0=0.1,
        k=0.1,
        stride=(10, 10),
        num_iters=100,
        max_iters=10000,
        stop_v_max=0.001,
        fire=True,
    )
    new_x, _, _ = mesh.relax_mesh(x, np.zeros_like(x), config)
    new_x = np.array(new_x)

    np.testing.assert_array_almost_equal(new_x, np.zeros_like(x), decimal=3)

  def test_relaxation_damped(self):
    x = np.zeros((2, 1, 50, 50))
    x[0, 0, 20:30, 10] = 3
    x[0, 0, 20:30, 40] = -4
    x[1, 0, 30, 10:20] = 2
    config = mesh.IntegrationConfig(
        dt=0.01,
        gamma=0.9 * np.sqrt(4 * 0.1),  # 90% of critical damping
        k0=0.1,
        k=0.1,
        stride=(10, 10),
        num_iters=100,
        max_iters=10000,
        stop_v_max=0.001,
        fire=False,
    )
    new_x, _, _ = mesh.relax_mesh(x, np.zeros_like(x), config)
    new_x = np.array(new_x)

    np.testing.assert_array_almost_equal(new_x, np.zeros_like(x), decimal=3)

  def test_inplane_equilibrium(self):
    x = np.zeros((2, 1, 10, 10))
    f = np.array(mesh.inplane_force(x, k=1.0, stride=(40.0, 40.0)))
    np.testing.assert_array_equal(x, f)

  def test_3d_equilibrium(self):
    x = np.zeros((3, 10, 10, 10))
    f = np.array(mesh.elastic_mesh_3d(x, k=1.0, stride=40.0))
    np.testing.assert_array_equal(x, f)

    # Add a batch dimension.
    x = np.zeros((3, 5, 10, 10, 10))
    f = np.array(mesh.elastic_mesh_3d(x, k=1.0, stride=40.0))
    np.testing.assert_array_equal(x, f)

  def test_force(self):
    x = np.zeros((2, 1, 10, 10))
    dx = 4
    dy = -3
    x[0, 0, 5, 5] = dx
    x[1, 0, 5, 5] = dy

    k = 0.1
    l0 = 10.0
    f = np.array(mesh.inplane_force(x, k=k, stride=(l0, 10)))

    expected = np.zeros((2, 1, 10, 10))

    # Force on the left neighbor of the perturbed node.
    l = np.sqrt((l0 + dx) ** 2 + dy**2)
    expected[0, 0, 5, 4] = k * (l - l0) * (l0 + dx) / l
    expected[1, 0, 5, 4] = k * (l - l0) * dy / l
    np.testing.assert_allclose(expected[:, 0, 5, 4], f[:, 0, 5, 4], rtol=1e-6)

    # Force on the top neighbor of the perturbed node.
    l = np.sqrt(dx**2 + (l0 + dy) ** 2)
    expected[0, 0, 4, 5] = k * (l - l0) * dx / l
    expected[1, 0, 4, 5] = k * (l - l0) * (l0 + dy) / l
    np.testing.assert_allclose(expected[:, 0, 4, 5], f[:, 0, 4, 5], rtol=1e-6)

    # Force on the bottom-right neighbor of the perturbed node.
    l = np.sqrt((l0 - dx) ** 2 + (l0 - dy) ** 2)
    l2 = l0 * np.sqrt(2.0)
    k2 = k / np.sqrt(2.0)
    expected[0, 0, 6, 6] = -k2 * (l - l2) * (l0 - dx) / l
    expected[1, 0, 6, 6] = -k2 * (l - l2) * (l0 - dy) / l
    np.testing.assert_allclose(expected[:, 0, 6, 6], f[:, 0, 6, 6], rtol=1e-5)

    # Force on the bottom-left neighbor of the perturbed node.
    l = np.sqrt((l0 + dx) ** 2 + (l0 - dy) ** 2)
    l2 = l0 * np.sqrt(2.0)
    expected[0, 0, 6, 4] = k2 * (l - l2) * (l0 + dx) / l
    expected[1, 0, 6, 4] = -k2 * (l - l2) * (l0 - dy) / l
    np.testing.assert_allclose(expected[:, 0, 6, 4], f[:, 0, 6, 4], rtol=1e-5)

  def test_2d_3d_consistency(self):
    planar_directions = (  # xyz
        (1, 0, 0),
        (0, 1, 0),
        (1, 1, 0),
        (-1, 1, 0),
    )

    rng = np.random.default_rng(42)
    x = rng.random((3, 1, 50, 50))
    x[2, ...] = 0.0  # ensure nodes are planar

    f_2d = mesh.inplane_force(x[:2], 0.01, (40.0, 40.0), False)
    f_3d = mesh.elastic_mesh_3d(
        x, 0.01, (40.0, 40.0, 14.0), False, links=planar_directions
    )
    np.testing.assert_allclose(f_2d[:2], f_3d[:2], atol=1e-5)

    f_2d = mesh.inplane_force(x[:2], 0.01, (40.0, 40.0), True)
    f_3d = mesh.elastic_mesh_3d(
        x, 0.01, (40.0, 40.0, 14.0), True, links=planar_directions
    )
    np.testing.assert_allclose(f_2d[:2], f_3d[:2], atol=1e-5)

  def test_relax_mesh_remove_drift_nan_masked_exterior(self):
    yy, xx = np.mgrid[0:16, 0:16]
    interior = ((yy - 7.5) ** 2 + (xx - 7.5) ** 2) <= 5.5**2
    exterior = ~interior

    x0 = np.zeros((2, 1, 16, 16), dtype=np.float32)
    x0[0, 0] = 3.5 + 0.05 * xx
    x0[1, 0] = -2.0 + 0.04 * yy
    x0[:, 0, exterior] = np.nan

    cfg = mesh.IntegrationConfig(
        dt=0.01,
        gamma=0.0,
        k0=0.0,
        k=0.1,
        stride=(40.0, 40.0),
        num_iters=100,
        max_iters=10000,
        stop_v_max=0.005,
        prefer_orig_order=True,
        remove_drift=True,
    )
    rel, e_kin, steps = mesh.relax_mesh(x0, None, cfg)
    rel_np = np.asarray(rel)
    self.assertLess(steps, cfg.max_iters)
    self.assertTrue(np.all(np.isfinite(e_kin)))
    self.assertTrue(np.all(np.isnan(rel_np[:, 0, exterior])))
    self.assertTrue(np.all(np.isfinite(rel_np[:, 0, interior])))
    self.assertAlmostEqual(
        float(np.mean(rel_np[0, 0, interior])), 0.0, places=4
    )
    self.assertAlmostEqual(
        float(np.mean(rel_np[1, 0, interior])), 0.0, places=4
    )

  def test_prefer_orig_order_equilibrium_and_fold_sign(self):
    x2 = np.zeros((2, 1, 10, 10), dtype=np.float32)
    f2 = np.asarray(
        mesh.inplane_force(
            x2, k=1.0, stride=(40.0, 40.0), prefer_orig_order=True
        )
    )
    np.testing.assert_array_equal(x2, f2)

    x3 = np.zeros((3, 8, 8, 8), dtype=np.float32)
    f3 = np.asarray(
        mesh.elastic_mesh_3d(x3, k=1.0, stride=40.0, prefer_orig_order=True)
    )
    np.testing.assert_array_equal(x3, f3)

    # Flip two adjacent horizontal nodes past each other (dx0 < 0).
    x_flip = np.zeros((2, 1, 6, 6), dtype=np.float32)
    x_flip[0, 0, 3, 2] = 60.0
    f_flip = np.asarray(
        mesh.inplane_force(
            x_flip, k=0.1, stride=(40.0, 40.0), prefer_orig_order=True
        )
    )
    # Restoring force must strongly push node (3, 2) left (negative x).
    self.assertLess(float(f_flip[0, 0, 3, 2]), -5.0)

  def test_chunked_fire_n_pos_persistence_and_stepback(self):
    x = np.zeros((2, 1, 24, 24), dtype=np.float32)
    prev = np.zeros_like(x)
    prev[0, 0, 8:16, 8:16] = 4.0

    # With num_iters=2 < n_min=5, resetting n_pos at chunk boundaries previously
    # prevented dt from ever growing; persisting fire_n_pos matches unchunked.
    cfg_chunked = mesh.IntegrationConfig(
        dt=0.01,
        gamma=0.0,
        k0=0.1,
        k=0.1,
        stride=(10.0, 10.0),
        num_iters=2,
        max_iters=200,
        stop_v_max=1e-6,
        fire=True,
    )
    cfg_single = mesh.IntegrationConfig(
        dt=0.01,
        gamma=0.0,
        k0=0.1,
        k=0.1,
        stride=(10.0, 10.0),
        num_iters=200,
        max_iters=200,
        stop_v_max=1e-6,
        fire=True,
    )
    x_chunked, _, _ = mesh.relax_mesh(x, prev, cfg_chunked)
    x_single, _, _ = mesh.relax_mesh(x, prev, cfg_single)
    np.testing.assert_allclose(x_chunked, x_single, atol=1e-5)

    cfg_stepback = mesh.IntegrationConfig(
        dt=0.01,
        gamma=0.0,
        k0=0.1,
        k=0.1,
        stride=(10.0, 10.0),
        num_iters=100,
        max_iters=4000,
        stop_v_max=0.001,
        fire=True,
        fire_stepback=True,
    )
    x_sb, _, _ = mesh.relax_mesh(x, prev, cfg_stepback)
    np.testing.assert_allclose(x_sb, x_single, atol=0.05)

  def test_relax_mesh_multiscale(self):
    yy, xx = np.mgrid[:48, :48]
    prev = np.zeros((2, 1, 48, 48), dtype=np.float32)
    prev[0, 0] = 6.0 * np.sin(yy / 15.0) * np.cos(xx / 15.0)
    prev[1, 0] = -4.0 * np.cos(yy / 15.0)
    prev[:, 0, :4, :4] = np.nan

    cfg = mesh.IntegrationConfig(
        dt=0.01,
        gamma=0.0,
        k0=0.05,
        k=0.1,
        stride=(20.0, 20.0),
        num_iters=50,
        max_iters=5000,
        stop_v_max=5e-4,
        fire=True,
        prefer_orig_order=True,
    )
    x0 = np.zeros_like(prev)
    ref_x, _, _ = mesh.relax_mesh(x0, prev, cfg)
    # Default coarse_max_iters=None exercises coarsest & intermediate budgets.
    ms_x, _, _ = mesh.relax_mesh_multiscale(x0, prev, cfg, scales=(4, 2, 1))
    np.testing.assert_allclose(ms_x, ref_x, atol=2e-2)

    # Non-divisible scale transitions (3 -> 2 -> 1) use float upsampling ratios.
    ms_nondiv, _, _ = mesh.relax_mesh_multiscale(
        x0, prev, cfg, scales=(3, 2, 1), coarse_max_iters=200
    )
    np.testing.assert_allclose(ms_nondiv, ref_x, atol=2e-2)

    # Invalid scale schedules are rejected.
    for bad_scales in (
        (),
        (4, 2),
        (2, 2, 1),
        (2, 4, 1),
        (0, 1),
        (-2, 1),
        (2.5, 1),
        (True,),
    ):
      with self.assertRaises(ValueError):
        mesh.relax_mesh_multiscale(x0, prev, cfg, scales=bad_scales)

    # NaN-masked x inputs preserve the exact NaN mask without bleeding NaNs.
    x0_masked = x0.copy()
    x0_masked[:, 0, :6, :6] = np.nan
    ref_masked, _, _ = mesh.relax_mesh(x0_masked, prev, cfg)
    ms_masked, _, _ = mesh.relax_mesh_multiscale(
        x0_masked, prev, cfg, scales=(4, 2, 1), coarse_max_iters=200
    )
    np.testing.assert_array_equal(np.isnan(ms_masked), np.isnan(x0_masked))
    np.testing.assert_allclose(
        ms_masked, ref_masked, atol=2e-2, equal_nan=True
    )

    # 3D elastic_mesh_3d multiscale relaxation matches single-scale relax_mesh.
    zz, yy3, xx3 = np.mgrid[:8, :8, :8]
    prev3 = np.stack(
        [
            2.0 * np.sin(yy3 / 3.0),
            -1.5 * np.cos(xx3 / 3.0),
            1.0 * np.sin(zz / 3.0),
        ],
        axis=0,
    ).astype(np.float32)
    x0_3d = np.zeros_like(prev3)
    cfg3 = dataclasses.replace(
        cfg, stride=(20.0, 20.0, 20.0), stop_v_max=1e-3, max_iters=2000
    )
    ref_3d, _, _ = mesh.relax_mesh(
        x0_3d, prev3, cfg3, mesh_force=mesh.elastic_mesh_3d
    )
    ms_3d, _, _ = mesh.relax_mesh_multiscale(
        x0_3d, prev3, cfg3, scales=(2, 1), mesh_force=mesh.elastic_mesh_3d
    )
    np.testing.assert_allclose(ms_3d, ref_3d, atol=2e-2)

  def test_relax_mesh_multiscale_edge_cases_and_adaptive_cap(self):
    yy, xx = np.mgrid[:32, :32]
    prev = np.zeros((2, 1, 32, 32), dtype=np.float32)
    prev[0, 0] = 6.0 * np.sin(yy / 10.0) * np.cos(xx / 10.0)
    prev[1, 0] = -4.0 * np.cos(yy / 10.0)
    x0 = np.zeros_like(prev)
    x0[:, 0, 1, 1] = 10.0  # Off-coarse fine displacement.

    cfg = mesh.IntegrationConfig(
        dt=0.01,
        gamma=0.0,
        k0=0.05,
        k=0.1,
        stride=(20.0, 20.0),
        num_iters=50,
        max_iters=0,
        stop_v_max=5e-4,
        fire=True,
    )
    # max_iters <= 0 is a strict no-op matching relax_mesh.
    for max_iters in (0, -10):
      zero_cfg = dataclasses.replace(cfg, max_iters=max_iters)
      out_x, e_kin, steps = mesh.relax_mesh_multiscale(
          x0, prev, zero_cfg, scales=(4, 2, 1)
      )
      self.assertEqual(steps, 0)
      self.assertEqual(e_kin, [])
      np.testing.assert_array_equal(out_x, x0)

    # Negative coarse_max_iters is rejected.
    with self.assertRaises(ValueError):
      mesh.relax_mesh_multiscale(
          x0, prev, dataclasses.replace(cfg, max_iters=100), coarse_max_iters=-1
      )

    # coarse_max_iters == 0 skips coarse levels and preserves fine initial x.
    fine_cfg = dataclasses.replace(cfg, max_iters=50)
    ref_x, ref_e, ref_steps = mesh.relax_mesh(x0, prev, fine_cfg)
    ms_x, ms_e, ms_steps = mesh.relax_mesh_multiscale(
        x0, prev, fine_cfg, scales=(4, 2, 1), coarse_max_iters=0
    )
    self.assertEqual(ms_steps, ref_steps)
    self.assertEqual(ms_e, ref_e)
    np.testing.assert_array_equal(ms_x, ref_x)

    # Adaptive force cap stays at start_cap until a coarse level converges.
    cap_cfg = dataclasses.replace(
        cfg,
        num_iters=25,
        max_iters=4000,
        stop_v_max=1e-3,
        start_cap=0.01,
        final_cap=10.0,
        cap_scale=2.0,
    )
    seen_start_caps: list[float] = []
    orig_relax = mesh.relax_mesh

    def _record_relax(*args, **kwargs):
      seen_start_caps.append(args[2].start_cap)
      return orig_relax(*args, **kwargs)

    # Tiny coarse_max_iters=25 prevents coarse convergence -> keep start_cap.
    with mock.patch.object(mesh, 'relax_mesh', side_effect=_record_relax):
      mesh.relax_mesh_multiscale(
          x0, prev, cap_cfg, scales=(4, 2, 1), coarse_max_iters=25
      )
    self.assertEqual(seen_start_caps, [0.01, 0.01, 0.01])

    # Sufficient coarse budget lets s=4 converge -> finer levels use final_cap.
    seen_start_caps.clear()
    with mock.patch.object(mesh, 'relax_mesh', side_effect=_record_relax):
      mesh.relax_mesh_multiscale(
          x0, prev, cap_cfg, scales=(4, 2, 1), coarse_max_iters=4000
      )
    self.assertEqual(seen_start_caps[0], 0.01)
    self.assertEqual(seen_start_caps[1:], [10.0, 10.0])

    # All-NaN coarse subgrid (sparse anchors between ::4 points) is skipped
    # without prematurely ramping start_cap to final_cap.
    sparse_prev = np.full_like(prev, np.nan)
    sparse_prev[:, 0, 1:4, 1:4] = 5.0
    seen_start_caps.clear()
    with mock.patch.object(mesh, 'relax_mesh', side_effect=_record_relax):
      mesh.relax_mesh_multiscale(
          x0, sparse_prev, cap_cfg, scales=(4, 2, 1), coarse_max_iters=4000
      )
    # s=4 has no finite prev anchors -> skipped; s=2 hits (2, 2) at start_cap.
    self.assertEqual(seen_start_caps, [0.01, 10.0])

    # prev=None (free relaxation) is supported consistently with relax_mesh.
    # A curl-free (zero-torque) displacement relaxes uniquely to zero.
    free_cfg = dataclasses.replace(
        cfg,
        k0=0.0,
        max_iters=4000,
        stop_v_max=1e-4,
        remove_drift=True,
    )
    x0_free = np.zeros_like(prev)
    x0_free[0, 0] = 3.0 * np.sin(xx / 10.0)
    x0_free[1, 0] = -3.0 * np.sin(yy / 10.0)
    ms_free, _, _ = mesh.relax_mesh_multiscale(
        x0_free, None, free_cfg, scales=(4, 2, 1)
    )
    np.testing.assert_allclose(ms_free, 0.0, atol=2e-2)

  def test_stitch_elastic_compute_target_mesh_unrolled(self):
    # 2 horizontally adjacent tiles of shape [2, 8, 10] with 3-column overlap.
    x = np.zeros((2, 2, 8, 10), dtype=np.float32)
    fx = np.zeros((2, 2, 8, 3), dtype=np.float32)
    fy = np.zeros((2, 2, 3, 10), dtype=np.float32)
    fx[0, 0, :, :] = -2.5

    nbor_data = np.full((4, 8), -1, dtype=np.int32)
    # Tile 0 looks right to neighbor tile 1 using flow index 0 (mult = -1).
    nbor_data[0] = [1, 0, 0, 8, 3, 0, 0, 0]
    target = np.asarray(
        stitch_elastic.compute_target_mesh(
            nbor_data, x, fx, fy, stride=(20, 20)
        )
    )
    self.assertEqual(target.shape, (2, 8, 10))
    self.assertTrue(np.all(np.isnan(target[:, :, :7])))
    self.assertTrue(np.all(np.isnan(target[:, 7, 7:])))
    np.testing.assert_allclose(target[0, :7, 7:], 2.5, atol=1e-5)
    np.testing.assert_allclose(target[1, :7, 7:], 0.0, atol=1e-5)

  def test_relax_mesh_fused_matches_stepwise_verlet(self):
    rng = np.random.default_rng(7)
    x0 = rng.normal(0.0, 2.0, size=(2, 1, 16, 16)).astype(np.float32)
    prev0 = rng.normal(0.0, 0.5, size=(2, 1, 16, 16)).astype(np.float32)
    config = mesh.IntegrationConfig(
        dt=0.01,
        gamma=0.0,
        k0=0.05,
        k=0.1,
        stride=(10, 10),
        num_iters=25,
        max_iters=200,
        stop_v_max=1e-3,
        dt_max=0.1,
        start_cap=0.05,
        final_cap=1.0,
        fire=True,
    )

    # Reference block-by-block loop matching host stepwise velocity_verlet.
    def _ref_relax(x_init, prev_init, cfg):
      x = jnp.asarray(x_init)
      prev = jnp.asarray(prev_init)
      v = jnp.zeros_like(x)
      t = 0
      e_kin = []
      dt = cfg.dt
      alpha = cfg.alpha
      n_pos = 0
      cap = cfg.start_cap
      while t < cfg.max_iters:
        state = mesh.velocity_verlet(
            x,
            v,
            prev,
            cfg,
            force_cap=cap,
            fire_dt=dt,
            fire_alpha=alpha,
            fire_n_pos=n_pos,
        )
        t += cfg.num_iters
        x, v, _ = state[:3]
        v_mag = jnp.linalg.norm(v, axis=0)
        e_kin.append(float(jnp.sum(v_mag**2)))
        if cfg.fire:
          dt, alpha, n_pos, cap = state[-4:]
        uphill_reset = cfg.fire and int(n_pos) == 0
        if jnp.max(v_mag) < cfg.stop_v_max and not uphill_reset:
          if cap >= cfg.final_cap:
            break
          cap = min(cap * cfg.cap_scale, cfg.final_cap)
      return np.asarray(x), e_kin, t

    got_x, got_e, got_iters = mesh.relax_mesh(x0, prev0, config)
    ref_x, ref_e, ref_iters = _ref_relax(x0, prev0, config)
    self.assertEqual(got_iters, ref_iters)
    np.testing.assert_allclose(got_e, ref_e, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(got_x, ref_x, rtol=1e-5, atol=1e-5)

    cfg_damped = mesh.IntegrationConfig(
        dt=0.01,
        gamma=0.5,
        k0=0.05,
        k=0.1,
        stride=(10, 10),
        num_iters=20,
        max_iters=120,
        stop_v_max=1e-2,
        fire=False,
    )
    got_xd, got_ed, got_id = mesh.relax_mesh(x0, prev0, cfg_damped)
    ref_xd, ref_ed, ref_id = _ref_relax(x0, prev0, cfg_damped)
    self.assertEqual(got_id, ref_id)
    np.testing.assert_allclose(got_ed, ref_ed, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(got_xd, ref_xd, rtol=1e-5, atol=1e-5)

  def test_relax_mesh_pytree_prev_fn_cache_reuse(self):
    x0 = np.zeros((2, 1, 16, 16), dtype=np.float32)
    cfg = mesh.IntegrationConfig(
        dt=0.01,
        gamma=0.0,
        k0=0.05,
        k=0.1,
        stride=(10, 10),
        num_iters=20,
        max_iters=60,
        stop_v_max=1e-3,
    )
    target_1 = jnp.ones_like(x0) * 0.5
    target_2 = jnp.ones_like(x0) * 1.25

    def _shift_prev(x_cur, *, target):
      return x_cur * 0.0 + target

    rel_1, _, _ = mesh.relax_mesh(
        x0,
        None,
        cfg,
        prev_fn=jax.tree_util.Partial(_shift_prev, target=target_1),
    )
    cache_after_first = mesh._relax_mesh_jit._cache_size()  # pylint: disable=protected-access
    rel_2, _, _ = mesh.relax_mesh(
        x0,
        None,
        cfg,
        prev_fn=jax.tree_util.Partial(_shift_prev, target=target_2),
    )
    self.assertTrue(np.all(np.isfinite(rel_1)))
    self.assertTrue(np.all(np.isfinite(rel_2)))
    self.assertEqual(
        mesh._relax_mesh_jit._cache_size(),  # pylint: disable=protected-access
        cache_after_first,
    )

    # Plain (non-PyTree) callables remain supported via 0-leaf Partial wrapping.
    rel_plain, _, _ = mesh.relax_mesh(
        x0, None, cfg, prev_fn=lambda x_cur: x_cur * 0.0 + target_1
    )
    np.testing.assert_allclose(rel_plain, rel_1, atol=1e-6)

    @jax.tree_util.register_pytree_node_class
    class _ShiftPrevCallable:

      def __init__(self, target):
        self.target = target

      def __call__(self, x_cur):
        return x_cur * 0.0 + self.target

      def tree_flatten(self):
        return ((self.target,), None)

      @classmethod
      def tree_unflatten(cls, aux_data, children):
        del aux_data
        return cls(*children)

    rel_pt_1, _, _ = mesh.relax_mesh(
        x0, None, cfg, prev_fn=_ShiftPrevCallable(target_1)
    )
    cache_after_pt_1 = mesh._relax_mesh_jit._cache_size()  # pylint: disable=protected-access
    rel_pt_2, _, _ = mesh.relax_mesh(
        x0, None, cfg, prev_fn=_ShiftPrevCallable(target_2)
    )
    np.testing.assert_allclose(rel_pt_1, rel_1, atol=1e-6)
    np.testing.assert_allclose(rel_pt_2, rel_2, atol=1e-6)
    self.assertEqual(
        mesh._relax_mesh_jit._cache_size(),  # pylint: disable=protected-access
        cache_after_pt_1,
    )

  def test_fire_uphill_reset_does_not_stop_prematurely_large_dt(self):
    # With dt > 1, a step can overshoot (power < 0, v reset to 0, n_pos == 0)
    # while a_max < stop_v_max even though dt_next * a_max >> stop_v_max.
    x0 = np.full((2, 1, 4, 4), 0.1, dtype=np.float32)
    prev = np.zeros_like(x0)
    cfg = mesh.IntegrationConfig(
        dt=10.0,
        gamma=0.0,
        k0=0.025,
        k=0.0,
        stride=(10.0, 10.0),
        num_iters=1,
        max_iters=50,
        stop_v_max=0.001,
        fire=True,
    )
    x_rel, _, steps = mesh.relax_mesh(x0, prev, cfg)
    self.assertGreater(steps, 1)
    self.assertLess(float(np.max(np.abs(np.asarray(x_rel)))), 0.01)

  def test_relax_mesh_invalid_num_iters(self):
    x0 = np.zeros((2, 1, 4, 4), dtype=np.float32)
    prev = np.zeros_like(x0)
    for num_iters in (0, -5, -20):
      cfg = mesh.IntegrationConfig(
          dt=0.01,
          gamma=0.0,
          k0=0.05,
          k=0.1,
          stride=(10, 10),
          num_iters=num_iters,
          max_iters=10,
          stop_v_max=1e-3,
      )
      with self.assertRaisesRegex(ValueError, 'num_iters must be positive'):
        mesh.relax_mesh(x0, prev, cfg)

  def test_traced_spring_constant_k(self):
    rng = np.random.default_rng(13)
    x2 = jnp.asarray(rng.normal(0.0, 1.0, size=(2, 1, 6, 6)), dtype=jnp.float32)
    f2_jit = jax.jit(
        mesh.inplane_force, static_argnames=('stride', 'prefer_orig_order')
    )
    f2 = f2_jit(x2, jnp.asarray(0.2, dtype=jnp.float32), (10.0, 10.0), True)
    np.testing.assert_allclose(
        f2, mesh.inplane_force(x2, 0.2, (10.0, 10.0), True), atol=1e-6
    )

    x3 = jnp.asarray(rng.normal(0.0, 1.0, size=(3, 4, 4, 4)), dtype=jnp.float32)
    f3_jit = jax.jit(
        mesh.elastic_mesh_3d,
        static_argnames=('stride', 'prefer_orig_order', 'links'),
    )
    f3 = f3_jit(
        x3,
        jnp.asarray(0.2, dtype=jnp.float32),
        (10.0, 10.0, 14.0),
        True,
        mesh.MESH_LINK_DIRECTIONS,
    )
    np.testing.assert_allclose(
        f3,
        mesh.elastic_mesh_3d(x3, 0.2, (10.0, 10.0, 14.0), True),
        atol=1e-6,
    )

  def test_stitch_rigid_compute_coarse_offsets(self):
    rng = np.random.default_rng(123)
    canvas = rng.integers(20, 235, size=(260, 340), dtype=np.uint8)
    tile_map = {
        (0, 0): canvas[0:160, 0:160],
        (1, 0): canvas[2:162, 80:240],
        (2, 0): canvas[4:164, 160:320],
        (0, 1): canvas[78:238, 3:163],
        (1, 1): canvas[80:240, 83:243],
        (2, 1): canvas[82:242, 163:323],
    }
    mask_map = {k: np.zeros_like(v, dtype=bool) for k, v in tile_map.items()}
    # Mask a block inside both X and Y overlap strips of (0, 0) and mark all of
    # (1, 1) masked to exercise custom masking and the all-True mask fallback.
    mask_map[(0, 0)][-20:, -20:] = True
    mask_map[(1, 1)][:, :] = True

    cx, cy = stitch_rigid.compute_coarse_offsets(
        (2, 3),
        tile_map,
        overlaps_xy=((75, 85), (75, 85)),
        min_range=(250, 10, 0),
        min_overlap=50,
        filter_size=6,
        mask_map=mask_map,
    )
    for x, y in ((0, 0), (1, 0), (0, 1), (1, 1)):
      self.assertTrue(np.all(np.isfinite(cx[:, 0, y, x])))
      np.testing.assert_allclose(cx[0, 0, y, x], -80.0, atol=2.0)
      np.testing.assert_allclose(cx[1, 0, y, x], 2.0, atol=2.0)
    for x, y in ((0, 0), (1, 0), (2, 0)):
      self.assertTrue(np.all(np.isfinite(cy[:, 0, y, x])))
      np.testing.assert_allclose(cy[0, 0, y, x], 3.0, atol=2.0)
      np.testing.assert_allclose(cy[1, 0, y, x], -82.0, atol=2.0)

    # Verify JIT cache reuse across different seam counts in the same bucket
    # (4/3 seams vs 3/2 seams, all in bucket 4).
    peaks_cache_after_full = (
        stitch_rigid._batched_coarse_offset_peaks_jit._cache_size()  # pylint: disable=protected-access
    )
    dr_cache_after_full = (
        stitch_rigid._batched_dyn_range_jit._cache_size()  # pylint: disable=protected-access
    )
    sub_tiles = {k: v for k, v in tile_map.items() if k != (2, 1)}
    sub_masks = {k: v for k, v in mask_map.items() if k != (2, 1)}
    cx_sub, cy_sub = stitch_rigid.compute_coarse_offsets(
        (2, 3),
        sub_tiles,
        overlaps_xy=((75, 85), (75, 85)),
        min_range=(10, 0),
        min_overlap=50,
        filter_size=6,
        mask_map=sub_masks,
    )
    for x, y in ((0, 0), (1, 0), (0, 1)):
      np.testing.assert_allclose(cx_sub[:, 0, y, x], cx[:, 0, y, x], atol=1e-5)
    for x, y in ((0, 0), (1, 0)):
      np.testing.assert_allclose(cy_sub[:, 0, y, x], cy[:, 0, y, x], atol=1e-5)
    self.assertTrue(np.all(np.isnan(cx_sub[:, 0, 1, 1])))
    self.assertTrue(np.all(np.isnan(cy_sub[:, 0, 0, 2])))
    self.assertEqual(
        stitch_rigid._batched_coarse_offset_peaks_jit._cache_size(),  # pylint: disable=protected-access
        peaks_cache_after_full,
    )
    self.assertEqual(
        stitch_rigid._batched_dyn_range_jit._cache_size(),  # pylint: disable=protected-access
        dr_cache_after_full,
    )

    # Verify non-boolean integer masks (e.g. uint8 0/255) coerce cleanly to bool
    # and multi-element NumPy arrays for overlaps_xy are accepted.
    uint8_masks = {
        k: (v.astype(np.uint8) * 255) for k, v in sub_masks.items()
    }
    cx_u8, cy_u8 = stitch_rigid.compute_coarse_offsets(
        (2, 3),
        sub_tiles,
        overlaps_xy=(np.array([75, 85]), np.array([75, 85])),
        min_range=(10, 0),
        min_overlap=50,
        filter_size=6,
        mask_map=uint8_masks,
    )
    np.testing.assert_allclose(cx_u8, cx_sub, atol=1e-5, equal_nan=True)
    np.testing.assert_allclose(cy_u8, cy_sub, atol=1e-5, equal_nan=True)

    # Verify memory-capped chunking produces identical offsets when forced to
    # outer seam chunk size 2 and batch size 1.
    with (
        mock.patch.object(stitch_rigid, '_max_seam_chunk_size', return_value=2),
        mock.patch.object(
            stitch_rigid,
            '_solve_seam_chunk',
            wraps=stitch_rigid._solve_seam_chunk,  # pylint: disable=protected-access
        ) as mock_chunk,
    ):
      cx_chunk2, cy_chunk2 = stitch_rigid.compute_coarse_offsets(
          (2, 3),
          tile_map,
          overlaps_xy=((75, 85), (75, 85)),
          min_range=(250, 10, 0),
          min_overlap=50,
          filter_size=6,
          mask_map=mask_map,
      )
    # 4 X-seams -> 2 chunks of 2; 3 Y-seams -> chunks of 2 and 1.
    self.assertEqual(mock_chunk.call_count, 4)
    np.testing.assert_allclose(cx_chunk2, cx, atol=1e-5, equal_nan=True)
    np.testing.assert_allclose(cy_chunk2, cy, atol=1e-5, equal_nan=True)

    with mock.patch.object(stitch_rigid, '_MAX_WORKING_SET_BYTES', 1):
      cx_cap, cy_cap = stitch_rigid.compute_coarse_offsets(
          (2, 3),
          sub_tiles,
          overlaps_xy=(np.array([75, 85]), np.array([75, 85])),
          min_range=(10, 0),
          min_overlap=50,
          filter_size=6,
          mask_map=sub_masks,
      )
    np.testing.assert_allclose(cx_cap, cx_sub, atol=1e-5, equal_nan=True)
    np.testing.assert_allclose(cy_cap, cy_sub, atol=1e-5, equal_nan=True)

  def test_stitch_rigid_memory_capped_buckets(self):
    self.assertEqual(stitch_rigid._max_xcorr_batch(2048, 300), 4)  # pylint: disable=protected-access
    self.assertEqual(stitch_rigid._max_xcorr_batch(4096, 300), 4)  # pylint: disable=protected-access
    self.assertEqual(stitch_rigid._max_xcorr_batch(8192, 300), 1)  # pylint: disable=protected-access

    # Outer seam chunk sizing keeps resident device buffers within 1 GiB.
    self.assertEqual(
        stitch_rigid._max_seam_chunk_size(2048, (200, 300), 1, False), 104  # pylint: disable=protected-access
    )
    self.assertEqual(
        stitch_rigid._max_seam_chunk_size(4096, (200, 300), 1, False), 52  # pylint: disable=protected-access
    )
    self.assertEqual(
        stitch_rigid._max_seam_chunk_size(8192, (200, 300), 1, False), 26  # pylint: disable=protected-access
    )
    self.assertEqual(
        stitch_rigid._max_seam_chunk_size(8192, (200, 300), 4, False), 16  # pylint: disable=protected-access
    )
    self.assertEqual(
        stitch_rigid._max_seam_chunk_size(8192, (200, 300), 4, True), 13  # pylint: disable=protected-access
    )

    idx = np.arange(7, dtype=np.int32)
    chunks_4 = stitch_rigid._bucket_pad_chunks(idx, max_batch=4)  # pylint: disable=protected-access
    self.assertEqual(
        [(int(ids.shape[0]), c_len) for ids, c_len in chunks_4],
        [(4, 4), (4, 3)],
    )
    chunks_1 = stitch_rigid._bucket_pad_chunks(idx, max_batch=1)  # pylint: disable=protected-access
    self.assertEqual(
        [(int(ids.shape[0]), c_len) for ids, c_len in chunks_1],
        [(1, 1)] * 7,
    )

  def test_stitch_elastic_target_mesh_and_compiled_prev_fn(self):
    rng = np.random.default_rng(123)
    canvas = rng.integers(20, 235, size=(260, 260), dtype=np.uint8)
    tile_map = {
        (0, 0): canvas[0:160, 0:160],
        (1, 0): canvas[2:162, 80:240],
        (0, 1): canvas[78:238, 3:163],
        (1, 1): canvas[80:240, 83:243],
    }
    mask_map = {k: np.zeros_like(v, dtype=bool) for k, v in tile_map.items()}
    mask_map[(0, 0)][:12, :12] = True

    cx, cy = stitch_rigid.compute_coarse_offsets(
        (2, 2),
        tile_map,
        overlaps_xy=((75, 85), (75, 85)),
        min_range=(10, 0),
        min_overlap=50,
        filter_size=6,
        mask_map=mask_map,
    )
    coarse_mesh = stitch_rigid.optimize_coarse_mesh(cx, cy)[:, 0, ...]
    cx_2d = np.squeeze(cx)
    cy_2d = np.squeeze(cy)
    fx, off_x = stitch_elastic.compute_flow_map(
        tile_map, cx_2d, 0, patch_size=(40, 40), stride=(20, 20), max_shift=16
    )
    fy, off_y = stitch_elastic.compute_flow_map(
        tile_map, cy_2d, 1, patch_size=(40, 40), stride=(20, 20), max_shift=16
    )
    fx_clean = flow_utils.clean_flow_batch_jax(fx, 1.1, 1.1, 20.0, 10.0)
    fy_clean = flow_utils.clean_flow_batch_jax(fy, 1.1, 1.1, 20.0, 10.0)
    data_x = (cx_2d, fx_clean, off_x)
    data_y = (cy_2d, fy_clean, off_y)
    fx_arr, fy_arr, meshes, nbors, key_to_idx = stitch_elastic.aggregate_arrays(
        data_x, data_y, list(tile_map.keys()), coarse_mesh, (20, 20), (160, 160)
    )
    del key_to_idx
    fn = jax.jit(
        jax.vmap(
            lambda nb: stitch_elastic.compute_target_mesh(
                nb, meshes, fx_arr, fy_arr, stride=(20, 20)
            )
        )
    )
    target = np.transpose(np.asarray(fn(jnp.asarray(nbors))), [1, 0, 2, 3])
    ref_target = _scan_target_mesh_for_test(
        nbors, meshes, fx_arr, fy_arr, stride=(20, 20)
    )
    self.assertEqual(target.shape, meshes.shape)
    self.assertTrue(np.any(np.isfinite(target)))
    np.testing.assert_allclose(
        target, ref_target, rtol=1e-5, atol=1e-5, equal_nan=True
    )
    cfg_stitch = mesh.IntegrationConfig(
        dt=0.001,
        gamma=0.0,
        k0=0.01,
        k=0.1,
        stride=(20, 20),
        num_iters=20,
        max_iters=60,
        stop_v_max=1e-3,
    )
    prev_fn = jax.jit(
        lambda x_cur: jnp.transpose(
            jax.vmap(
                lambda nb: stitch_elastic.compute_target_mesh(
                    nb, x_cur, fx_arr, fy_arr, stride=(20, 20)
                )
            )(jnp.asarray(nbors)),
            [1, 0, 2, 3],
        )
    )
    relaxed, _, _ = mesh.relax_mesh(meshes, None, cfg_stitch, prev_fn=prev_fn)
    self.assertTrue(np.all(np.isfinite(relaxed)))

    p_fn_1 = jax.tree_util.Partial(
        _stitch_prev_fn_for_test,
        fx_arr=jnp.asarray(fx_arr),
        fy_arr=jnp.asarray(fy_arr),
        nbors_arr=jnp.asarray(nbors),
    )
    rel_1, _, _ = mesh.relax_mesh(meshes, None, cfg_stitch, prev_fn=p_fn_1)
    np.testing.assert_allclose(rel_1, relaxed, rtol=1e-5, atol=1e-5)
    cache_after_first = mesh._relax_mesh_jit._cache_size()  # pylint: disable=protected-access
    p_fn_2 = jax.tree_util.Partial(
        _stitch_prev_fn_for_test,
        fx_arr=jnp.asarray(fx_arr) * 1.01,
        fy_arr=jnp.asarray(fy_arr) * 1.01,
        nbors_arr=jnp.asarray(nbors),
    )
    rel_2, _, _ = mesh.relax_mesh(meshes, None, cfg_stitch, prev_fn=p_fn_2)
    self.assertTrue(np.all(np.isfinite(rel_2)))
    self.assertEqual(
        mesh._relax_mesh_jit._cache_size(),  # pylint: disable=protected-access
        cache_after_first,
    )

    # Verify compiled target mesh operator + cache reuse.
    compiled_prev = stitch_elastic.build_target_mesh_fn(
        nbors, fx_arr, fy_arr, stride=(20, 20), mesh_shape=meshes.shape
    )
    compiled_target = np.asarray(compiled_prev(jnp.asarray(meshes)))
    np.testing.assert_allclose(
        compiled_target, target, rtol=1e-5, atol=1e-5, equal_nan=True
    )
    rel_comp_1, _, _ = mesh.relax_mesh(
        meshes, None, cfg_stitch, prev_fn=compiled_prev
    )
    np.testing.assert_allclose(rel_comp_1, relaxed, rtol=1e-5, atol=1e-5)
    cache_comp = mesh._relax_mesh_jit._cache_size()  # pylint: disable=protected-access
    compiled_prev_2 = stitch_elastic.build_target_mesh_fn(
        nbors,
        fx_arr * 1.02,
        fy_arr * 0.98,
        stride=(20, 20),
        mesh_shape=meshes.shape,
    )
    rel_comp_2, _, _ = mesh.relax_mesh(
        meshes, None, cfg_stitch, prev_fn=compiled_prev_2
    )
    self.assertTrue(np.all(np.isfinite(rel_comp_2)))
    self.assertEqual(
        mesh._relax_mesh_jit._cache_size(),  # pylint: disable=protected-access
        cache_comp,
    )

    # Non-canonical slot layout (dim=1 row placed in slot 0) falls back cleanly
    # for non-tuple sequence strides and concrete compute_target_mesh calls.
    nbors_swapped = nbors[:, [2, 3, 0, 1], :]
    swapped_fn = stitch_elastic.build_target_mesh_fn(
        nbors_swapped, fx_arr, fy_arr, stride=[20, 20], mesh_shape=meshes.shape
    )
    swapped_got = np.asarray(swapped_fn(jnp.asarray(meshes)))
    swapped_ref = _scan_target_mesh_for_test(
        nbors_swapped, meshes, fx_arr, fy_arr, stride=(20, 20)
    )
    np.testing.assert_allclose(
        swapped_got, swapped_ref, rtol=1e-5, atol=1e-5, equal_nan=True
    )
    concrete_swapped = np.asarray(
        stitch_elastic.compute_target_mesh(
            nbors_swapped[0], meshes, fx_arr, fy_arr, stride=(20, 20)
        )
    )
    np.testing.assert_allclose(
        concrete_swapped,
        swapped_ref[:, 0],
        rtol=1e-5,
        atol=1e-5,
        equal_nan=True,
    )

    # float64 meshes under jax.enable_x64() preserve partition-of-unity weight
    # precision without float32 (1 - frac) drift at large coordinates.
    with jax.enable_x64():
      x_f64 = jnp.asarray(meshes, dtype=jnp.float64) + 1e7
      got_f64 = np.asarray(compiled_prev(x_f64))
      self.assertEqual(got_f64.dtype, np.float64)
      finite_mask = np.isfinite(compiled_target)
      np.testing.assert_allclose(
          got_f64[finite_mask] - 1e7,
          compiled_target[finite_mask],
          rtol=1e-5,
          atol=1e-4,
      )

    # Empty tile batch (n_tiles == 0) evaluates cleanly directly and under jit.
    empty_x = jnp.zeros((2, 0, 6, 8), dtype=jnp.float32)
    empty_nbors = np.zeros((0, 4, 8), dtype=np.int32)
    empty_fx = np.zeros((2, 0, 6, 4), dtype=np.float32)
    empty_fy = np.zeros((2, 0, 4, 8), dtype=np.float32)
    empty_fn = stitch_elastic.build_target_mesh_fn(
        empty_nbors,
        empty_fx,
        empty_fy,
        stride=[20, 20],
        mesh_shape=empty_x.shape,
    )
    empty_out = jax.jit(empty_fn)(empty_x)
    self.assertEqual(empty_out.shape, empty_x.shape)
    self.assertEqual(empty_out.dtype, empty_x.dtype)

    # Unsupported mesh dimensionality, mismatched mesh_shape rank, and
    # malformed/too-narrow nbors arrays raise ValueError.
    with self.assertRaisesRegex(ValueError, 'Unsupported mesh dimensionality'):
      stitch_elastic.build_target_mesh_fn(
          empty_nbors,
          empty_fx,
          empty_fy,
          stride=(20, 20),
          mesh_shape=(4, 1, 6, 8),
      )
    for bad_shape in ((2,), (2, 1, 4, 6, 8), (3, 1, 6, 8)):
      with self.assertRaises(ValueError):
        stitch_elastic.build_target_mesh_fn(
            empty_nbors,
            empty_fx,
            empty_fy,
            stride=(20, 20),
            mesh_shape=bad_shape,
        )
    for bad_nbors, bad_mesh_shape, bad_stride in (
        (np.zeros((1, 4, 8), dtype=np.int32), (3, 1, 4, 6, 8), (10, 20, 20)),
        (np.zeros((1, 4, 7), dtype=np.int32), (2, 1, 6, 8), (20, 20)),
        (np.zeros((4, 8), dtype=np.int32), (2, 1, 6, 8), (20, 20)),
    ):
      with self.assertRaisesRegex(ValueError, 'Expected 3D nbors'):
        stitch_elastic.build_target_mesh_fn(
            bad_nbors,
            empty_fx,
            empty_fy,
            stride=bad_stride,
            mesh_shape=bad_mesh_shape,
        )

  def test_build_target_mesh_fn_3d_matches_compute_target_mesh(self):
    rng = np.random.default_rng(99)
    n_tiles, zm, hm, wm = 4, 5, 6, 7
    meshes_3d = rng.normal(0.0, 0.5, size=(3, n_tiles, zm, hm, wm)).astype(
        np.float32
    )
    fx_3d = rng.normal(0.0, 1.5, size=(3, 2, zm - 1, hm - 1, 3)).astype(
        np.float32
    )
    fy_3d = rng.normal(0.0, 1.5, size=(3, 2, zm - 1, 3, wm - 1)).astype(
        np.float32
    )
    fx_3d[:, 0, 0, 0, 0] = np.nan
    fy_3d[:, 1, 1, 1, 1] = np.nan
    nbors = np.full((n_tiles, 4, 11), -1, dtype=np.int32)
    # NeighborInfo order:
    # [nbor_idx, flow_idx, coarse_offset_ortho, flow_size_ortho,
    #  flow_size_overlap, fine_off_x, fine_off_y, dim,
    #  coarse_offset_z, flow_size_z, fine_off_z]
    # Horizontal seams (dim=0): (0, 1) with +ortho/+z, (2, 3) with -ortho/-z.
    nbors[1, 0] = [0, 0, 1, hm - 1, 3, -40, 20, 0, 1, zm - 1, 10]
    nbors[0, 1] = [1, 0, 1, hm - 1, 3, -40, 20, 0, 1, zm - 1, 10]
    nbors[3, 0] = [2, 1, -1, hm - 1, 3, -40, -20, 0, -1, zm - 1, -10]
    nbors[2, 1] = [3, 1, -1, hm - 1, 3, -40, -20, 0, -1, zm - 1, -10]
    # Vertical seams (dim=1): (0, 2) with +ortho/-z, (1, 3) with -ortho/+z.
    nbors[2, 2] = [0, 0, 1, wm - 1, 3, 20, -60, 1, -1, zm - 1, -10]
    nbors[0, 3] = [2, 0, 1, wm - 1, 3, 20, -60, 1, -1, zm - 1, -10]
    nbors[3, 2] = [1, 1, -1, wm - 1, 3, -20, -60, 1, 1, zm - 1, 10]
    nbors[1, 3] = [3, 1, -1, wm - 1, 3, -20, -60, 1, 1, zm - 1, 10]

    stride_3d = (10.0, 20.0, 20.0)
    compiled_fn = stitch_elastic.build_target_mesh_fn(
        nbors, fx_3d, fy_3d, stride=stride_3d, mesh_shape=meshes_3d.shape
    )
    got = np.asarray(compiled_fn(jnp.asarray(meshes_3d)))
    ref = np.transpose(
        np.asarray(
            jax.vmap(
                lambda nb: stitch_elastic.compute_target_mesh(
                    nb,
                    jnp.asarray(meshes_3d),
                    jnp.asarray(fx_3d),
                    jnp.asarray(fy_3d),
                    stride=stride_3d,
                )
            )(jnp.asarray(nbors))
        ),
        (1, 0, 2, 3, 4),
    )
    scan_ref = _scan_target_mesh_for_test(
        nbors,
        jnp.asarray(meshes_3d),
        jnp.asarray(fx_3d),
        jnp.asarray(fy_3d),
        stride=stride_3d,
    )
    self.assertTrue(np.all(np.any(np.isfinite(got), axis=(0, 2, 3, 4))))
    np.testing.assert_allclose(got, ref, rtol=5e-5, atol=5e-5, equal_nan=True)
    np.testing.assert_allclose(
        got, scan_ref, rtol=5e-5, atol=5e-5, equal_nan=True
    )
    with jax.enable_x64():
      got_3d_f64 = np.asarray(
          compiled_fn(jnp.asarray(meshes_3d, dtype=jnp.float64) + 1e7)
      )
      self.assertEqual(got_3d_f64.dtype, np.float64)
      finite_3d = np.isfinite(got)
      np.testing.assert_allclose(
          got_3d_f64[finite_3d] - 1e7, got[finite_3d], rtol=1e-5, atol=1e-4
      )

  def test_compute_flow_map_2d_and_3d_max_shift(self):
    rng = np.random.default_rng(101)
    canvas = rng.integers(30, 225, size=(240, 280), dtype=np.uint8)
    tile_map_2d = {
        (0, 0): canvas[0:160, 0:160],
        (1, 0): canvas[2:162, 78:238],
        (0, 1): canvas[77:237, 3:163],
        (1, 1): canvas[79:239, 81:241],
    }
    off_xy = {
        0: np.array([[[-82.0, 0.0], [-82.0, 0.0]], [[2.0, 0.0], [2.0, 0.0]]]),
        1: np.array([[[3.0, 3.0], [0.0, 0.0]], [[-83.0, -83.0], [0.0, 0.0]]]),
    }
    for axis in (0, 1):
      ref_map, ref_off = stitch_elastic.compute_flow_map(
          tile_map_2d,
          off_xy[axis],
          axis=axis,
          patch_size=(40, 40),
          stride=(20, 20),
      )
      got_map, got_off = stitch_elastic.compute_flow_map(
          tile_map_2d,
          off_xy[axis],
          axis=axis,
          patch_size=(40, 40),
          stride=(20, 20),
          max_shift=24,
          use_multi_device=True,
      )
      self.assertEqual(got_off, ref_off)
      for k in ref_map:
        np.testing.assert_allclose(
            got_map[k][:2], ref_map[k][:2], rtol=1e-3, atol=1e-3, equal_nan=True
        )

    vol3d = rng.integers(30, 225, size=(1, 48, 80, 140), dtype=np.uint8)

    class _TrackableArray(np.ndarray):
      pass

    live_refs: list[weakref.ref] = []
    max_live_slabs = 0

    class _LazyTile3D:

      def __init__(self, data: np.ndarray):
        self._data = data

      def __getitem__(self, key):
        nonlocal max_live_slabs
        live_refs[:] = [r for r in live_refs if r() is not None]
        slab = self._data[key].copy().view(_TrackableArray)
        live_refs.append(weakref.ref(slab))
        max_live_slabs = max(max_live_slabs, len(live_refs))
        return slab

    tile_map_3d = {
        (0, 0): _LazyTile3D(vol3d[:, :, :, :64]),
        (1, 0): _LazyTile3D(vol3d[:, :, :, 30:94]),
        (2, 0): _LazyTile3D(vol3d[:, :, :, 60:124]),
    }
    off_3d = np.zeros((3, 1, 1, 3), dtype=np.float32)
    off_3d[0, 0, 0, 0] = -34.0
    off_3d[0, 0, 0, 1] = -34.0
    ref_3d_m, ref_3d_o = stitch_elastic.compute_flow_map3d(
        tile_map_3d,
        tile_shape=(64, 80, 48),
        offset_map=off_3d,
        axis=0,
        patch_size=(16, 16, 16),
        stride=(8, 8, 8),
    )
    # Without max_shift, compute_flow_map3d should stream one seam pair at a
    # time instead of retaining slabs from earlier seams in host RAM.
    self.assertLessEqual(max_live_slabs, 2)
    got_3d_m, got_3d_o = stitch_elastic.compute_flow_map3d(
        tile_map_3d,
        tile_shape=(64, 80, 48),
        offset_map=off_3d,
        axis=0,
        patch_size=(16, 16, 16),
        stride=(8, 8, 8),
        max_shift=12,
    )
    self.assertEqual(got_3d_o, ref_3d_o)
    for k in ref_3d_m:
      np.testing.assert_allclose(
          got_3d_m[k][:3],
          ref_3d_m[k][:3],
          rtol=1e-3,
          atol=1e-3,
          equal_nan=True,
      )

  def test_compute_flow_maps_xy(self):
    rng = np.random.default_rng(123)
    canvas = rng.integers(20, 235, size=(260, 260), dtype=np.uint8)
    tile_map = {
        (0, 0): canvas[0:160, 0:160],
        (1, 0): canvas[2:162, 80:240],
        (0, 1): canvas[78:238, 3:163],
        (1, 1): canvas[80:240, 83:243],
    }
    cx, cy = stitch_rigid.compute_coarse_offsets(
        (2, 2),
        tile_map,
        overlaps_xy=((75, 85), (75, 85)),
        min_range=(10, 0),
        min_overlap=50,
        filter_size=6,
    )
    cx_2d = np.squeeze(cx)
    cy_2d = np.squeeze(cy)

    # Exercise fused XY (including NumPy scalar max_shift) and unfused fallbacks
    # (anisotropic max_shift and anisotropic patch_size).
    for patch_size, max_shift in (
        ((40, 40), np.int64(16)),
        ((40, 40), (16, 8)),
        ((60, 40), 16),
    ):
      fx, off_x = stitch_elastic.compute_flow_map(
          tile_map,
          cx_2d,
          0,
          patch_size=patch_size,
          stride=(20, 20),
          max_shift=max_shift,
      )
      fy, off_y = stitch_elastic.compute_flow_map(
          tile_map,
          cy_2d,
          1,
          patch_size=patch_size,
          stride=(20, 20),
          max_shift=max_shift,
      )
      (fx_xy, off_x_xy), (fy_xy, off_y_xy) = (
          stitch_elastic.compute_flow_maps_xy(
              tile_map,
              cx_2d,
              cy_2d,
              patch_size=patch_size,
              stride=(20, 20),
              max_shift=max_shift,
          )
      )
      self.assertEqual(off_x_xy, off_x)
      self.assertEqual(off_y_xy, off_y)
      self.assertEqual(set(fx_xy.keys()), set(fx.keys()))
      self.assertEqual(set(fy_xy.keys()), set(fy.keys()))
      for k in fx:
        np.testing.assert_allclose(
            fx_xy[k], fx[k], rtol=1e-5, atol=1e-5, equal_nan=True
        )
      for k in fy:
        np.testing.assert_allclose(
            fy_xy[k], fy[k], rtol=1e-5, atol=1e-5, equal_nan=True
        )

    # Exercise fused single-axis (horizontal-only) non-square tiles.
    tile_map_1x2 = {
        (0, 0): canvas[0:140, 0:160],
        (1, 0): canvas[2:142, 80:240],
    }
    cx_1x2 = np.array([[[-80.0, 0.0]], [[2.0, 0.0]]])
    cy_1x2 = np.zeros((2, 1, 2), dtype=np.float32)
    fx_1, off_x_1 = stitch_elastic.compute_flow_map(
        tile_map_1x2,
        cx_1x2,
        0,
        patch_size=(40, 40),
        stride=(20, 20),
        max_shift=16,
    )
    (fx_1_xy, off_x_1_xy), (fy_1_xy, off_y_1_xy) = (
        stitch_elastic.compute_flow_maps_xy(
            tile_map_1x2,
            cx_1x2,
            cy_1x2,
            patch_size=(40, 40),
            stride=(20, 20),
            max_shift=16,
        )
    )
    self.assertEqual(off_x_1_xy, off_x_1)
    self.assertEmpty(fy_1_xy)
    self.assertEmpty(off_y_1_xy)
    self.assertEqual(set(fx_1_xy.keys()), set(fx_1.keys()))
    for k in fx_1:
      np.testing.assert_allclose(
          fx_1_xy[k], fx_1[k], rtol=1e-5, atol=1e-5, equal_nan=True
      )

    # Malformed max_shift length should delegate to flow_field validation
    # rather than raising IndexError in ms_iso.
    with self.assertRaises(AssertionError):
      stitch_elastic.compute_flow_maps_xy(
          tile_map_1x2,
          cx_1x2,
          cy_1x2,
          patch_size=(40, 40),
          stride=(20, 20),
          max_shift=(16,),
      )

  def test_solve_mesh_linear_and_z_block_alignment(self):
    hm, wm = 24, 28
    yy, xx = np.mgrid[:hm, :wm].astype(np.float32)
    prev = np.zeros((2, 1, hm, wm), dtype=np.float32)
    prev[0, 0] = 3.0 * np.sin(xx / 6.0) + 1.5
    prev[1, 0] = -2.5 * np.cos(yy / 5.0) - 1.0
    prev[:, 0, 10:13, 12:15] = np.nan  # missing flow hole

    x0 = np.zeros((2, 1, hm, wm), dtype=np.float32)
    x0[:, 0, 0:2, 0:2] = np.nan  # masked tissue corner

    cfg = mesh.IntegrationConfig(
        dt=0.001,
        gamma=0.0,
        k0=0.05,
        k=0.1,
        stride=(40, 40),
        num_iters=200,
        max_iters=4000,
        stop_v_max=1e-3,
        fire=True,
    )
    x_lin, stats_lin = mesh.solve_mesh_linear(x0, prev, cfg, tol=1e-5)
    x_fire, _, _ = mesh.relax_mesh(x0, prev, cfg)
    x_lin_np = np.asarray(x_lin)
    x_fire_np = np.asarray(x_fire)

    # Masked corner remains NaN; missing-flow hole is smoothly interpolated.
    self.assertTrue(np.all(np.isnan(x_lin_np[:, 0, 0:2, 0:2])))
    self.assertTrue(np.all(np.isfinite(x_lin_np[:, 0, 10:13, 12:15])))
    self.assertLess(stats_lin['rel_res'], 1e-4)
    valid = np.isfinite(x_lin_np) & np.isfinite(x_fire_np)
    np.testing.assert_allclose(x_lin_np[valid], x_fire_np[valid], atol=0.15)

    # Z-block alignment accumulates smooth section-to-section drift accurately.
    n_z = 5
    flows = np.zeros((2, n_z, hm, wm), dtype=np.float32)
    flows[0, 1:] = 2.0
    flows[1, 1:] = -1.5
    meshes_lin, z_stats = mesh.relax_mesh_z_block(
        flows, cfg, solver='linear', tol=1e-5
    )
    self.assertEqual(meshes_lin.shape, (2, n_z, hm, wm))
    self.assertEqual(z_stats['num_sections'], float(n_z))
    for z in range(n_z):
      np.testing.assert_allclose(meshes_lin[0, z], 2.0 * z, atol=0.05)
      np.testing.assert_allclose(meshes_lin[1, z], -1.5 * z, atol=0.05)

    # Multi-Z flow (channel 2 = delta_z) aligns across mixed delta_z within one
    # section (left half delta_z=1, right half delta_z=2).
    flows_mz = np.zeros((3, n_z, hm, wm), dtype=np.float32)
    flows_mz[0, 1:] = 2.0
    flows_mz[1, 1:] = -1.5
    flows_mz[2, 1:] = 1.0
    # Section z=3: left half references z=2 (dz=1), right half references z=1
    # (dz=2).
    flows_mz[0, 3, :, wm // 2 :] = 4.0
    flows_mz[1, 3, :, wm // 2 :] = -3.0
    flows_mz[2, 3, :, wm // 2 :] = 2.0
    meshes_mz, _ = mesh.relax_mesh_z_block(
        flows_mz, cfg, solver='linear', tol=1e-5
    )
    np.testing.assert_allclose(meshes_mz[0, 3], 6.0, atol=0.1)
    np.testing.assert_allclose(meshes_mz[1, 3], -4.5, atol=0.1)

  def test_solve_mesh_linear_polish_anisotropic_and_validation(self):
    # 1. Adaptive-cap FIRE polish (start_cap < final_cap) refines rather than
    #    degrading the converged PCG equilibrium.
    hm, wm = 12, 12
    yy, xx = np.mgrid[:hm, :wm].astype(np.float32)
    prev = np.zeros((2, 1, hm, wm), dtype=np.float32)
    prev[0, 0] = 20.0 * np.sin(xx / 3.0)
    prev[1, 0] = -15.0 * np.cos(yy / 3.0)
    x0 = np.zeros_like(prev)

    adaptive_cfg = mesh.IntegrationConfig(
        dt=0.001,
        gamma=0.0,
        k0=0.01,
        k=0.1,
        stride=(40, 40),
        num_iters=100,
        max_iters=4000,
        stop_v_max=1e-4,
        start_cap=0.01,
        final_cap=10.0,
        cap_scale=1.1,
        cap_upscale_every=100,
        fire=True,
    )
    # Reference nonlinear equilibrium (uncapped from step 0 so it converges).
    ref_cfg = dataclasses.replace(
        adaptive_cfg, dt=0.01, start_cap=10.0, max_iters=4000
    )
    x_ref, _, _ = mesh.relax_mesh(x0, prev, ref_cfg)
    x_pcg, _ = mesh.solve_mesh_linear(x0, prev, adaptive_cfg, tol=1e-5)
    x_pol, st_pol = mesh.solve_mesh_linear(
        x0, prev, adaptive_cfg, tol=1e-5, polish_fire_iters=200
    )
    err_pcg = float(np.max(np.abs(np.asarray(x_pcg) - np.asarray(x_ref))))
    err_pol = float(np.max(np.abs(np.asarray(x_pol) - np.asarray(x_ref))))
    self.assertGreater(st_pol['fire_steps'], 0.0)
    self.assertLess(err_pol, err_pcg)
    self.assertLess(err_pol, 0.2)

    # 2. Anisotropic stride matches nonlinear FIRE relaxation.
    aniso_cfg = dataclasses.replace(ref_cfg, stride=(40, 20))
    prev_small = 0.2 * prev
    x_aniso_lin, _ = mesh.solve_mesh_linear(x0, prev_small, aniso_cfg, tol=1e-5)
    x_aniso_fire, _, _ = mesh.relax_mesh(x0, prev_small, aniso_cfg)
    np.testing.assert_allclose(
        np.asarray(x_aniso_lin), np.asarray(x_aniso_fire), atol=0.1
    )

    # 3. Shape mismatch raises ValueError; empty spatial dims return cleanly.
    with self.assertRaises(ValueError):
      mesh.solve_mesh_linear(
          x0, np.zeros((2, 1, 1, 1), dtype=np.float32), adaptive_cfg
      )
    empty_x = np.zeros((2, 1, 0, 8), dtype=np.float32)
    out_empty, st_empty = mesh.solve_mesh_linear(empty_x, empty_x, adaptive_cfg)
    self.assertEqual(out_empty.shape, (2, 1, 0, 8))
    self.assertEqual(st_empty['cg_iters'], 0.0)

  def test_relax_mesh_z_block_jax_return_border_and_edge_cases(self):
    cfg = mesh.IntegrationConfig(
        dt=0.001,
        gamma=0.0,
        k0=0.05,
        k=0.1,
        stride=(40, 40),
        num_iters=50,
        max_iters=200,
        stop_v_max=1e-3,
        fire=True,
    )
    hm, wm = 8, 10
    flows_1z = np.zeros((2, 3, hm, wm), dtype=np.float32)
    flows_1z[0, 1:] = 2.0
    flows_mz = np.zeros((3, 3, hm, wm), dtype=np.float32)
    flows_mz[0, 1:] = 2.0
    flows_mz[2, 1:] = 1.0

    # return_jax_array=True is honored on every code path, and mean_cg_iters is
    # omitted only on the fused single-Z linear fast path (n_z >= 2, no polish).
    for flows_in, kwargs, expect_cg_key in (
        (flows_1z, dict(solver='linear'), False),
        (flows_mz, dict(solver='linear'), True),
        (flows_1z, dict(solver='linear', polish_fire_iters=20), True),
        (flows_1z, dict(solver='multiscale'), True),
        (flows_1z, dict(solver='fire'), True),
        (flows_1z[:, :1], dict(solver='linear'), True),
        (flows_1z[:, :0], dict(solver='linear'), True),
    ):
      out_dev, stats_dev = mesh.relax_mesh_z_block(
          flows_in, cfg, return_jax_array=True, **kwargs
      )
      self.assertIsInstance(out_dev, jax.Array)
      self.assertEqual(out_dev.shape, (2, flows_in.shape[1], hm, wm))
      self.assertIn('num_sections', stats_dev)
      self.assertIn('mean_fire_steps', stats_dev)
      if expect_cg_key:
        self.assertIn('mean_cg_iters', stats_dev)
      else:
        self.assertNotIn('mean_cg_iters', stats_dev)

    # Irregular node masking propagates without NaN corruption and actually
    # changes z=2 relaxation compared to unmasked propagation.
    flows_irreg = np.zeros((2, 3, hm, wm), dtype=np.float32)
    flows_irreg[0, 1, :, 5:] = 80.0  # strong stretch along seam
    out_irreg, _ = mesh.relax_mesh_z_block(
        flows_irreg, cfg, solver='linear', mesh_min_frac=0.5
    )
    out_unmasked, _ = mesh.relax_mesh_z_block(
        flows_irreg, cfg, solver='linear', mesh_min_frac=None
    )
    self.assertTrue(np.all(np.isfinite(out_irreg)))
    self.assertGreater(
        float(np.max(np.abs(out_irreg[:, 2] - out_unmasked[:, 2]))), 1e-2
    )

    # Zero-flow right/bottom borders, 1xN grids, and 3D init_mesh [2, H, W].
    flows_1d = np.zeros((2, 3, 1, 5), dtype=np.float32)
    flows_1d[1, 1:] = 0.0
    flows_1d[0, 1:] = 0.0
    init_1d = np.full((2, 1, 1, 5), 10.0, dtype=np.float32)
    out_1d, _ = mesh.relax_mesh_z_block(
        flows_1d, cfg, init_mesh=init_1d, solver='linear', tol=1e-5
    )
    out_1d_3d_init, _ = mesh.relax_mesh_z_block(
        flows_1d, cfg, init_mesh=init_1d[:, 0], solver='linear', tol=1e-5
    )
    np.testing.assert_allclose(out_1d[:, 2], 10.0, atol=1e-3)
    np.testing.assert_allclose(out_1d_3d_init, out_1d, atol=1e-5)

    # All-NaN flow / out-of-range delta_z sections skip relaxation and preserve
    # accumulated elastic deformation on both fused and fallback paths.
    xx = np.broadcast_to(
        np.arange(wm, dtype=np.float32)[None, :], (hm, wm)
    )
    flows_gap = np.zeros((2, 4, hm, wm), dtype=np.float32)
    flows_gap[0, 1] = 15.0 * np.sin(xx / 2.0)
    flows_gap[:, 2] = np.nan
    flows_gap[0, 3] = 2.0
    out_gap, _ = mesh.relax_mesh_z_block(
        flows_gap, cfg, solver='linear', tol=1e-5
    )
    out_no_gap, _ = mesh.relax_mesh_z_block(
        flows_gap[:, [0, 1, 3]], cfg, solver='linear', tol=1e-5
    )
    np.testing.assert_array_equal(out_gap[:, 2], out_gap[:, 1])
    self.assertGreater(float(np.ptp(out_gap[0, 2])), 1.0)
    np.testing.assert_allclose(out_gap[:, 3], out_no_gap[:, 2], atol=1e-5)

    flows_mz_gap = np.zeros((3, 3, hm, wm), dtype=np.float32)
    flows_mz_gap[0, 1] = 15.0 * np.sin(xx / 2.0)
    flows_mz_gap[2, 1] = 1.0
    flows_mz_gap[2, 2] = 99.0  # out-of-range delta_z -> all-NaN ref_z
    out_mz_gap, _ = mesh.relax_mesh_z_block(
        flows_mz_gap, cfg, solver='linear', tol=1e-5
    )
    np.testing.assert_array_equal(out_mz_gap[:, 2], out_mz_gap[:, 1])

    out_fire_gap, _ = mesh.relax_mesh_z_block(
        flows_gap[:, :3], cfg, solver='fire'
    )
    np.testing.assert_array_equal(out_fire_gap[:, 2], out_fire_gap[:, 1])

    # Invalid solver raises ValueError even when n_z <= 1.
    for nz_bad in (0, 1, 2):
      with self.assertRaises(ValueError):
        mesh.relax_mesh_z_block(flows_1z[:, :nz_bad], cfg, solver='linera')

  def test_solve_mesh_linear_3d_jacobian_and_relaxation(self):
    # 1. Exact Jacobian & diagonal parity with elastic_mesh_3d at x = 0 on
    #    anisotropic 3D stride.
    rng = np.random.default_rng(7)
    stride_xyz = (40.0, 25.0, 14.0)
    k = 0.15
    u = jnp.asarray(rng.normal(0.0, 1.0, size=(3, 4, 5, 6)), dtype=jnp.float32)
    zeros = jnp.zeros_like(u)
    _, jvp_f = jax.jvp(
        lambda x_in: mesh.elastic_mesh_3d(x_in, k, stride_xyz), (zeros,), (u,)
    )
    node_valid = jnp.ones((4, 5, 6), dtype=jnp.bool_)
    ku = mesh._linear_elastic_3d_matvec(  # pylint: disable=protected-access
        u,
        node_valid,
        jnp.float32(k),
        jnp.asarray(stride_xyz, dtype=jnp.float32),
        mesh.MESH_LINK_DIRECTIONS,
    )
    np.testing.assert_allclose(np.asarray(ku), -np.asarray(jvp_f), atol=1e-5)

    diag = mesh._linear_elastic_3d_diag(  # pylint: disable=protected-access
        node_valid,
        jnp.float32(k),
        jnp.asarray(stride_xyz, dtype=jnp.float32),
        mesh.MESH_LINK_DIRECTIONS,
    )
    for ch, z, y, x in ((0, 0, 0, 0), (1, 2, 2, 3), (2, 3, 4, 5)):
      e_basis = jnp.zeros_like(u).at[ch, z, y, x].set(1.0)
      col = mesh._linear_elastic_3d_matvec(  # pylint: disable=protected-access
          e_basis,
          node_valid,
          jnp.float32(k),
          jnp.asarray(stride_xyz, dtype=jnp.float32),
          mesh.MESH_LINK_DIRECTIONS,
      )
      self.assertAlmostEqual(
          float(diag[ch, z, y, x]), float(col[ch, z, y, x]), places=5
      )

    # 2. 3D solve_mesh_linear matches nonlinear 3D relax_mesh with NaN mask and
    #    missing-flow hole, plus adaptive-cap FIRE polish.
    sz, sy, sx = 6, 8, 8
    zz, yy, xx = np.mgrid[:sz, :sy, :sx].astype(np.float32)
    prev = np.zeros((3, sz, sy, sx), dtype=np.float32)
    prev[0] = 2.5 * np.sin(xx / 3.0) + 1.0 * np.cos(zz / 2.0)
    prev[1] = -2.0 * np.cos(yy / 3.0) + 0.5 * np.sin(zz / 2.0)
    prev[2] = 1.5 * np.sin((xx + yy) / 4.0) - 0.8
    prev[:, 2:4, 3:5, 3:5] = np.nan  # missing flow hole

    x0 = np.zeros((3, sz, sy, sx), dtype=np.float32)
    x0[:, 0:2, 0:2, 0:2] = np.nan  # masked tissue corner

    cfg_3d = mesh.IntegrationConfig(
        dt=0.01,
        gamma=0.0,
        k0=0.05,
        k=0.1,
        stride=(40.0, 30.0, 16.0),
        num_iters=100,
        max_iters=3000,
        stop_v_max=1e-4,
        start_cap=0.01,
        final_cap=10.0,
        cap_scale=1.1,
        cap_upscale_every=100,
        fire=True,
    )
    ref_cfg_3d = dataclasses.replace(cfg_3d, start_cap=10.0)
    x_fire_3d, _, _ = mesh.relax_mesh(
        x0, prev, ref_cfg_3d, mesh_force=mesh.elastic_mesh_3d
    )
    x_lin_3d, st_lin = mesh.solve_mesh_linear(x0, prev, cfg_3d, tol=1e-5)
    x_pol_3d, st_pol = mesh.solve_mesh_linear(
        x0, prev, cfg_3d, tol=1e-5, polish_fire_iters=200
    )

    x_lin_np = np.asarray(x_lin_3d)
    x_pol_np = np.asarray(x_pol_3d)
    x_fire_np = np.asarray(x_fire_3d)
    self.assertTrue(np.all(np.isnan(x_lin_np[:, 0:2, 0:2, 0:2])))
    self.assertTrue(np.all(np.isfinite(x_lin_np[:, 2:4, 3:5, 3:5])))
    self.assertLess(st_lin['rel_res'], 1e-4)
    self.assertGreater(st_pol['fire_steps'], 0.0)

    valid = np.isfinite(x_lin_np) & np.isfinite(x_fire_np)
    np.testing.assert_allclose(x_lin_np[valid], x_fire_np[valid], atol=0.15)
    np.testing.assert_allclose(x_pol_np[valid], x_fire_np[valid], atol=0.05)

  def test_solve_mesh_linear_3d_batched_planar_and_validation(self):
    # 1. Planar 3D (Z=1, default 26-neighbor links skipping dz!=0) matches 2D.
    rng = np.random.default_rng(11)
    prev_2d = rng.normal(0.0, 2.0, size=(2, 1, 8, 8)).astype(np.float32)
    x0_2d = np.zeros_like(prev_2d)
    cfg_2d = mesh.IntegrationConfig(
        dt=0.01,
        gamma=0.0,
        k0=0.05,
        k=0.1,
        stride=(40.0, 40.0),
        num_iters=100,
        max_iters=500,
        stop_v_max=1e-4,
    )
    x_2d, _ = mesh.solve_mesh_linear(x0_2d, prev_2d, cfg_2d, tol=1e-6)

    prev_3d = np.concatenate(
        [prev_2d, np.zeros((1, 1, 8, 8), dtype=np.float32)], axis=0
    )
    x0_3d = np.zeros_like(prev_3d)
    cfg_3d = dataclasses.replace(cfg_2d, stride=(40.0, 40.0, 14.0))
    x_3d, _ = mesh.solve_mesh_linear(x0_3d, prev_3d, cfg_3d, tol=1e-6)
    np.testing.assert_allclose(
        np.asarray(x_3d[:2]), np.asarray(x_2d), atol=1e-4
    )
    np.testing.assert_allclose(np.asarray(x_3d[2]), 0.0, atol=1e-6)

    # 2. Batched 5D [3, B, Z, Y, X] matches per-item unbatched solve.
    prev_b = rng.normal(0.0, 1.5, size=(3, 2, 4, 5, 5)).astype(np.float32)
    x0_b = np.zeros_like(prev_b)
    x_b, _ = mesh.solve_mesh_linear(x0_b, prev_b, cfg_3d, tol=1e-5)
    for b in range(2):
      x_single, _ = mesh.solve_mesh_linear(
          x0_b[:, b], prev_b[:, b], cfg_3d, tol=1e-5
      )
      np.testing.assert_allclose(
          np.asarray(x_b[:, b]), np.asarray(x_single), atol=1e-4
      )

    # 3. Custom links + FIRE polish matches relax_mesh and reuses JIT cache.
    custom_links = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    prev_c = rng.normal(0.0, 1.5, size=(3, 4, 5, 5)).astype(np.float32)
    x0_c = np.zeros_like(prev_c)
    cfg_3d_fire = dataclasses.replace(cfg_3d, fire=True, max_iters=2000)
    x_ref_c, _, _ = mesh.relax_mesh(
        x0_c,
        prev_c,
        cfg_3d_fire,
        mesh_force=functools.partial(mesh.elastic_mesh_3d, links=custom_links),
    )
    x_pol_c1, st_c1 = mesh.solve_mesh_linear(
        x0_c,
        prev_c,
        cfg_3d_fire,
        tol=1e-5,
        polish_fire_iters=200,
        links=custom_links,
    )
    cache_after_first = mesh._relax_mesh_jit._cache_size()  # pylint: disable=protected-access
    x_pol_c2, _ = mesh.solve_mesh_linear(
        x0_c,
        prev_c * 0.5,
        cfg_3d_fire,
        tol=1e-5,
        polish_fire_iters=200,
        links=list(custom_links),
    )
    self.assertEqual(
        mesh._relax_mesh_jit._cache_size(),  # pylint: disable=protected-access
        cache_after_first,
    )
    self.assertGreater(st_c1['fire_steps'], 0.0)
    np.testing.assert_allclose(
        np.asarray(x_pol_c1), np.asarray(x_ref_c), atol=0.05
    )
    self.assertTrue(np.all(np.isfinite(np.asarray(x_pol_c2))))

    # 4. Empty dim and validation errors.
    empty_3d = np.zeros((3, 0, 4, 4), dtype=np.float32)
    out_empty, st_empty = mesh.solve_mesh_linear(empty_3d, empty_3d, cfg_3d)
    self.assertEqual(out_empty.shape, (3, 0, 4, 4))
    self.assertEqual(st_empty['cg_iters'], 0.0)

    with self.assertRaises(ValueError):
      mesh.solve_mesh_linear(x0_2d, prev_2d, cfg_3d)  # 3D stride on 2D mesh
    with self.assertRaises(ValueError):
      mesh.solve_mesh_linear(
          x0_2d,
          prev_2d,
          dataclasses.replace(cfg_2d, stride=(40.0, float('nan'))),
      )
    with self.assertRaises(ValueError):
      mesh.solve_mesh_linear(
          x0_2d,
          prev_2d,
          dataclasses.replace(cfg_2d, stride=(float('inf'), 40.0)),
      )
    with self.assertRaises(ValueError):
      mesh.solve_mesh_linear(x0_3d, prev_3d, cfg_2d)  # 2D stride on 3D mesh
    with self.assertRaises(ValueError):
      mesh.solve_mesh_linear(
          x0_3d, prev_3d, dataclasses.replace(cfg_3d, stride=(40.0, 0.0, 14.0))
      )
    with self.assertRaises(ValueError):
      mesh.solve_mesh_linear(
          x0_3d,
          prev_3d,
          dataclasses.replace(cfg_3d, stride=(40.0, float('nan'), 14.0)),
      )
    with self.assertRaises(ValueError):
      mesh.solve_mesh_linear(
          x0_3d,
          prev_3d,
          dataclasses.replace(cfg_3d, stride=(40.0, 40.0, float('inf'))),
      )
    bad_links_cases: tuple[Any, ...] = (
        (),
        ((0, 0, 0),),
        ((2, 0, 0),),
        ((1, 0),),
        ((1, 0, 0, 1),),
        ((0.5, 1.0, 0.0),),
        ((True, 0, 0),),
    )
    for bad_links in bad_links_cases:
      with self.assertRaises(ValueError):
        mesh.solve_mesh_linear(x0_3d, prev_3d, cfg_3d, links=bad_links)


if __name__ == '__main__':
  absltest.main()
