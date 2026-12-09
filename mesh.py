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

"""Code for simulating spring mesh systems.

Minimizes the energy of a rectangular grid of Hookean springs with nearest-
and next-nearest neighbor connections using numerical integration of the
corresponding ODE system. Energy minimization is achieved by physically
simulating dissipation with damping, or indirectly in the integrator when
the FIRE method is used.

Positions are always stored in relative format, i.e. the (i, j)-th node
of the grid with stride Δ having value (Δx, Δy) represents the physical
position of (i * Δ + Δx, j * Δ + Δy).
"""
import collections
import dataclasses
import functools
import math
from typing import Any, NamedTuple, Sequence

from absl import logging
import dataclasses_json
import jax
import jax.numpy as jnp
import numpy as np


def _spring_force(
    dx_comps: Sequence[jax.Array],
    k_eff: jax.Array,
    rest_len: np.ndarray | np.floating | float,
    signs: Sequence[int],
    prefer_orig_order: bool,
    eps: np.ndarray,
) -> jax.Array:
  """Computes Hookean spring forces for a single link direction."""
  l_sq = jnp.square(dx_comps[0])
  for d in dx_comps[1:]:
    l_sq = l_sq + jnp.square(d)
  l = jnp.sqrt(l_sq)
  valid = jnp.isfinite(l) & (l > 0.0)
  r = jnp.where(valid, rest_len / jnp.maximum(l, eps), 0.0)
  if prefer_orig_order:
    comps = []
    for d, s in zip(dx_comps, signs, strict=True):
      if s == 1:
        c = -k_eff * (d - r * jnp.abs(d))
      elif s == -1:
        c = -k_eff * (d + r * jnp.abs(d))
      else:
        c = -k_eff * (1.0 - r) * d
      comps.append(c)
    f = jnp.stack(comps, axis=0)
  else:
    scale = -k_eff * (1.0 - r)
    f = jnp.stack([scale * d for d in dx_comps], axis=0)
  return jnp.where(valid[jnp.newaxis, ...], f, 0.0)


# NOTE: This is likely a good candidate for acceleration with a custom CUDA
# kernel on GPUs.
def inplane_force(
    x: jnp.ndarray,
    k: float,
    stride: Sequence[float],
    prefer_orig_order: bool = False,
) -> jnp.ndarray:
  """Computes in-plane forces on the nodes of a spring mesh.

  Args:
    x: [2, z, y, x] array of mesh node positions, in relative format
    k: spring constant
    stride: XY stride of the spring mesh grid
    prefer_orig_order: whether to change the force formulation so that the
      original relative spatial ordering of the nodes is energetically preferred

  Returns:
    [2, z, y, x] array of forces
  """
  if len(stride) != 2:
    raise ValueError('stride must be 2D.')
  x = jnp.asarray(x)
  dtype = jnp.result_type(x, jnp.float32)
  x = x.astype(dtype)
  l0 = np.asarray(stride, dtype=dtype)
  l0_diag = np.asarray(np.linalg.norm(l0), dtype=dtype)
  eps = np.asarray(1e-30, dtype=dtype)
  k_val = jnp.asarray(k, dtype=dtype)

  # Normal Hookean springs have a force discontinuity at length = 0. When the
  # springs are arranged in a mesh, and the order of neighboring nodes flips
  # during mesh simulation, the new configuration (m2) is energetically
  # preferred:
  #
  #  force
  #   ^        \        \
  #   |          \     .  \
  #   +-----------m2---*---m1-----> x
  #   |             \  .     \
  #   |               \        \
  #
  # (the diagram illustrates the force on a mesh node adjacent to a reference
  #  node indicated by *)
  #
  # This is undesirable as it favors the formation of mesh folds in the presence
  # of external forces strong enough to overcome the spring resistance.
  #
  # To avoid this, we introduce a vector field factor for l0 in the formulas
  # below, which causes the original mesh node order to be favored, and
  # modifies the force so that only a single minimum at m1 exists:
  #
  #  force
  #   ^               \
  #   |                 \
  #   |                   \
  #   +----------------*---m1-----> x
  #   |                      \
  #   |                        \
  #
  # In changing the formulation in this way we sacrifice the ability of the mesh
  # to rotate (which would flip the node order), which is fine since this code
  # is expected to be used on data with prealigned sections with no significant
  # relative rotation.
  #
  # As of Sep 2021, using the fold-preventing force formulation can cause up to
  # a 50% performance penalty on a P100/V100 GPU.
  #
  # - springs
  f1 = _spring_force(
      (x[0, ..., 1:] - x[0, ..., :-1] + l0[0], x[1, ..., 1:] - x[1, ..., :-1]),
      k_val,
      l0[0],
      (1, 0),
      prefer_orig_order,
      eps,
  )
  f1p = jnp.pad(f1, ((0, 0), (0, 0), (0, 0), (1, 0)))
  f1n = jnp.pad(f1, ((0, 0), (0, 0), (0, 0), (0, 1)))

  # | springs
  f2 = _spring_force(
      (
          x[0, ..., 1:, :] - x[0, ..., :-1, :],
          x[1, ..., 1:, :] - x[1, ..., :-1, :] + l0[1],
      ),
      k_val,
      l0[1],
      (0, 1),
      prefer_orig_order,
      eps,
  )
  f2p = jnp.pad(f2, ((0, 0), (0, 0), (1, 0), (0, 0)))
  f2n = jnp.pad(f2, ((0, 0), (0, 0), (0, 1), (0, 0)))

  # We want to keep elasticity E constant, and k ~ E/l.
  k2 = k_val / np.asarray(np.sqrt(2.0), dtype=dtype)

  # \ springs
  f3 = _spring_force(
      (
          x[0, :, 1:, 1:] - x[0, :, :-1, :-1] + l0[0],
          x[1, :, 1:, 1:] - x[1, :, :-1, :-1] + l0[1],
      ),
      k2,
      l0_diag,
      (1, 1),
      prefer_orig_order,
      eps,
  )
  f3p = jnp.pad(f3, ((0, 0), (0, 0), (1, 0), (1, 0)))
  f3n = jnp.pad(f3, ((0, 0), (0, 0), (0, 1), (0, 1)))

  # / springs
  f4 = _spring_force(
      (
          x[0, :, 1:, :-1] - x[0, :, :-1, 1:] - l0[0],
          x[1, :, 1:, :-1] - x[1, :, :-1, 1:] + l0[1],
      ),
      k2,
      l0_diag,
      (-1, 1),
      prefer_orig_order,
      eps,
  )
  f4p = jnp.pad(f4, ((0, 0), (0, 0), (1, 0), (0, 1)))
  f4n = jnp.pad(f4, ((0, 0), (0, 0), (0, 1), (1, 0)))

  return f1p + f2p + f3p + f4p - f1n - f2n - f3n - f4n


MESH_LINK_DIRECTIONS = (  # xyz
    # 6 nearest neighbors
    (1, 0, 0),
    (0, 1, 0),
    (0, 0, 1),
    # 12 next-nearest neighbors
    (1, 1, 0),
    (-1, 1, 0),
    (1, 0, 1),
    (-1, 0, 1),
    (0, 1, 1),
    (0, -1, 1),
    # 8 next-next-nearest neighors
    (1, 1, 1),
    (1, 1, -1),
    (1, -1, 1),
    (-1, 1, 1),
)


def elastic_mesh_3d(
    x: jnp.ndarray,
    k: float,
    stride: float | Sequence[float],
    prefer_orig_order: bool = False,
    links=MESH_LINK_DIRECTIONS,
) -> jnp.ndarray:
  """Computes internal forces on the nodes of a 3d spring mesh.

  Args:
    x: [3, [batch..], z, y, x] array of mesh node positions, in relative format
    k: spring constant for springs along the x direction; will be scaled
      according to `stride` for all other springs to maintain constant
      elasticity
    stride: XYZ stride of the spring mesh grid
    prefer_orig_order: whether to change the force formulation so that the
      original relative spatial ordering of the nodes is energetically preferred
    links: sequence of XYZ tuples indcating node links to consider, relative to
      the node at (0, 0, 0); valid component values are {-1, 0, 1}

  Returns:
    [3, z, y, x] array of forces
  """
  assert x.shape[0] == 3
  x = jnp.asarray(x)
  dtype = jnp.result_type(x, jnp.float32)
  x = x.astype(dtype)
  eps = np.asarray(1e-30, dtype=dtype)
  k_val = jnp.asarray(k, dtype=dtype)

  if not isinstance(stride, collections.abc.Sequence):
    stride = (stride,) * 3

  stride = np.array(stride)  # pyrefly: ignore[bad-assignment]
  f_tot = None
  num_non_spatial = x.ndim - 3
  for direction in links:
    # Select everything in non-spatial dimensions.
    sel1 = [np.s_[:]] * num_non_spatial
    sel2 = list(sel1)
    # No padding for non-spatial dimensions.
    pad_neg = [(0, 0)] * num_non_spatial
    pad_pos = list(pad_neg)
    for dim in direction[::-1]:  # zyx
      if dim == -1:
        sel1.append(np.s_[:-1])  # pyrefly: ignore[bad-argument-type]
        sel2.append(np.s_[1:])  # pyrefly: ignore[bad-argument-type]
        pad_pos.append((0, 1))
        pad_neg.append((1, 0))
      elif dim == 1:
        sel1.append(np.s_[1:])  # pyrefly: ignore[bad-argument-type]
        sel2.append(np.s_[:-1])  # pyrefly: ignore[bad-argument-type]
        pad_pos.append((1, 0))
        pad_neg.append((0, 1))
      elif dim == 0:
        sel1.append(np.s_[:])
        sel2.append(np.s_[:])
        pad_pos.append((0, 0))
        pad_neg.append((0, 0))
      else:
        raise ValueError('Only |v| <= 1 values supported within links.')

    l0_vec = np.asarray(stride * direction, dtype=dtype).reshape(  # pyrefly: ignore[unsupported-operation]
        [3] + [1] * (x.ndim - 1)
    )
    dx = x[tuple(sel1)] - x[tuple(sel2)] + l0_vec
    l0 = np.asarray(np.linalg.norm(l0_vec), dtype=dtype)

    # We want to maintain constant elasticity E and E ~ k⋅l0.
    # k is specified for the horizontal direction, and so l0 for it is
    # stride_x.
    k_eff = k_val * np.asarray(stride[0] / l0, dtype=dtype)  # pyrefly: ignore[bad-index]
    f = _spring_force(
        (dx[0], dx[1], dx[2]),
        k_eff,
        l0,
        direction,
        prefer_orig_order,
        eps,
    )
    fp = jnp.pad(f, pad_pos)
    if f_tot is None:
      f_tot = fp
    else:
      f_tot += fp
    fn = jnp.pad(f, pad_neg)
    f_tot -= fn

  return f_tot  # pyrefly: ignore[bad-return]


@dataclasses.dataclass(frozen=True)
class IntegrationConfig(dataclasses_json.DataClassJsonMixin):
  """Parameters for numerical integration of the mesh state."""

  dt: float  # time step size
  gamma: float  # damping constant
  k0: float  # spring constant for inter-section springs
  k: float  # spring constant for intra-section springs
  # distance between nearest neighbors of the point grid
  stride: tuple[float, float] | tuple[float, float, float]
  num_iters: int  # number of time steps to execute at once
  max_iters: int  # upper bound for simulation time

  # The simulation terminates when the velocity of all nodes is below this
  # value. If FIRE is used, the force cap also has to have reached 'final_cap'
  # as specified below in order for the simulation to stop.
  stop_v_max: float

  # Whether to use the Fast Inertial Relaxation Engine (FIRE).
  fire: bool = True

  # FIRE parameters.
  f_alpha: float = 0.99
  f_inc: float = 1.1
  f_dec: float = 0.5
  alpha: float = 0.1
  n_min: int = 5  # Min. number of steps after which to increase step size.
  dt_max: float = 10.0  # Max time step size, in units of 'dt'.

  # Initial and final values of the inter-section force component magnitude cap.
  # start_cap != final_cap is only supported when using FIRE.
  start_cap: float = 1e6
  final_cap: float = 1e6

  # Upscaling factor for the force cap (should be >1).
  cap_scale: float = 1.1

  # Number of steps between force cap upscalings. The cap is only updated
  # when power has remained positive for this number of steps. The cap will
  # also be increased once the velocity of all nodes is below 'stop_v_max',
  # regardless of the power history.
  cap_upscale_every: int = 100

  # Whether to modify the in-plane spring force formulation to energetically
  # favor the original relative spatial node ordering. This helps prevent
  # mesh folds, but adds some computational overhead.
  prefer_orig_order: bool = False

  # If true, removes global drift after every step -- subtracts global mean
  # speed from every node, and translates all nodes so that their mean global
  # position is at 0.
  remove_drift: bool = False

  # If true, steps positions back by half a step when FIRE detects uphill
  # motion (power < 0), following FIRE 2.0 (Guenole et al., 2020).
  fire_stepback: bool = False

  # Required to ensure that stride is a tuple, which is required to be able to
  # hash the config before passing to JAX.
  def __post_init__(self):
    object.__setattr__(self, 'stride', tuple(self.stride))


# Workaround for b/357594003
jax.tree_util.register_dataclass(
    IntegrationConfig,
    data_fields=[
        'alpha',
        'cap_scale',
        'cap_upscale_every',
        'dt_max',
        'dt',
        'f_alpha',
        'f_dec',
        'f_inc',
        'final_cap',
        'fire',
        'fire_stepback',
        'gamma',
        'k',
        'k0',
        'max_iters',
        'n_min',
        'num_iters',
        'prefer_orig_order',
        'remove_drift',
        'start_cap',
        'stop_v_max',
        'stride',
    ],
    meta_fields=[],
)


def _as_pytree_callable(fn):
  """Wraps plain callables as 0-leaf PyTrees so JAX JIT accepts `prev_fn`."""
  # `prev_fn` is passed as a dynamic PyTree arg rather than a static arg so
  # PyTree callables can swap captured arrays without triggering XLA
  # recompilation. Callers wanting cache reuse across varying arrays should pass
  # a `jax.tree_util.Partial` or a registered PyTree callable; plain functions
  # and lambdas are wrapped as 0-leaf PyTrees and remain supported.
  if fn is None or not jax.tree_util.treedef_is_leaf(
      jax.tree_util.tree_structure(fn)
  ):
    return fn
  return jax.tree_util.Partial(fn)


def _velocity_verlet_impl(
    x: jnp.ndarray,
    v: jnp.ndarray,
    prev: jnp.ndarray | None,
    config: IntegrationConfig,
    force_cap: float | jax.Array,
    fire_dt: float | jax.Array | None = None,
    fire_alpha: float | jax.Array | None = None,
    mesh_force=inplane_force,
    prev_fn=None,
    fire_n_pos: int | jax.Array = 0,
):
  """Core (un-jitted) implementation of `velocity_verlet`."""
  scalar_dtype = jnp.result_type(x, jnp.float32)
  x = jnp.asarray(x, dtype=scalar_dtype)
  v = jnp.asarray(v, dtype=scalar_dtype)
  if prev is not None:
    prev = jnp.asarray(prev, dtype=scalar_dtype)

  # The code assumes uniform masses set to unity, so force=acceleration.
  def _force(x, prev, cap):
    a = mesh_force(x, config.k, config.stride, config.prefer_orig_order)
    if prev_fn is not None:
      prev = prev_fn(x)

    if prev is not None:
      a += jnp.clip(-config.k0 * jnp.nan_to_num(x - prev), -cap, cap)
    return a

  def vv_step(t, state, dt, force_cap):
    del t
    x, v, a = state
    x += dt * v + 0.5 * dt**2 * a
    a_prev = a
    a = _force(x, prev, force_cap)

    fact0 = 1.0 / (1.0 + 0.5 * dt * config.gamma)
    fact1 = 1.0 - 0.5 * dt * config.gamma
    v = fact0 * (v * fact1 + 0.5 * dt * (a_prev + a))
    return x, v, a

  def fire_step(t, state):
    x, v, a, dt, alpha, n_pos, cap = state
    x_prev = x
    x, v, a = vv_step(t, (x, v, a), dt, cap)

    a_norm = jnp.sqrt(jnp.sum(jnp.square(a), axis=0, keepdims=True)) + 1e-6
    v_norm = jnp.sqrt(jnp.sum(jnp.square(v), axis=0, keepdims=True))

    power = jnp.sum(a * v)
    if config.fire_stepback:

      def _stepback(_):
        x_mid = 0.5 * (x + x_prev)
        return x_mid, _force(x_mid, prev, cap)

      x, a = jax.lax.cond(power >= 0, lambda _: (x, a), _stepback, None)
    v += alpha * (a / a_norm * v_norm - v)

    # Number of steps since power was negative.
    n_pos = jnp.where(power >= 0, n_pos + 1, 0)

    # FIRE adaptive time stepping scheme:
    # - when power < 0, reduce dt, reset alpha and set v = 0.
    # - when power > 0 for n_min steps, increase dt and alpha.
    dt = jnp.where(
        power >= 0,
        jnp.where(
            n_pos > config.n_min,
            jnp.minimum(dt * config.f_inc, config.dt_max * config.dt),
            dt,
        ),
        dt * config.f_dec,
    )
    alpha = jnp.where(
        power >= 0,
        jnp.where(n_pos > config.n_min, alpha * config.f_alpha, alpha),
        config.alpha,
    )

    cap = jnp.minimum(
        jnp.where(
            power >= 0,
            jnp.where(
                (n_pos > 0) & ((n_pos % config.cap_upscale_every) == 0),
                config.cap_scale * cap,
                cap,
            ),
            cap,
        ),
        config.final_cap,
    )

    v *= power >= 0

    if config.remove_drift:
      # Remove any global drift and recenter the nodes.
      reduce_axes = tuple(range(1, x.ndim))
      finite = jnp.isfinite(x)
      x -= jnp.mean(x, axis=reduce_axes, keepdims=True, where=finite)
      v_mean = jnp.mean(v, axis=reduce_axes, keepdims=True, where=finite)
      v = jnp.where(finite, v - v_mean, 0.0)

    return x, v, a, dt, alpha, n_pos, cap

  cap_init = jnp.asarray(force_cap, dtype=scalar_dtype)
  a = _force(x, prev, cap_init)

  if config.fire:
    if fire_alpha is None:
      fire_alpha = config.alpha
    if fire_dt is None:
      fire_dt = config.dt

    return jax.lax.fori_loop(
        0,
        config.num_iters,
        fire_step,
        (
            x,
            v,
            a,
            jnp.asarray(fire_dt, dtype=scalar_dtype),
            jnp.asarray(fire_alpha, dtype=scalar_dtype),
            jnp.asarray(fire_n_pos, dtype=jnp.int32),
            cap_init,
        ),
    )
  else:
    return jax.lax.fori_loop(
        0,
        config.num_iters,
        functools.partial(
            vv_step,
            dt=jnp.asarray(config.dt, dtype=scalar_dtype),
            force_cap=cap_init,
        ),
        (x, v, a),
    )


_velocity_verlet_jit = jax.jit(
    _velocity_verlet_impl, static_argnames=['config', 'mesh_force']
)


def velocity_verlet(
    x: jnp.ndarray,
    v: jnp.ndarray,
    prev: jnp.ndarray | None,
    config: IntegrationConfig,
    force_cap: float | jax.Array,
    fire_dt: float | jax.Array | None = None,
    fire_alpha: float | jax.Array | None = None,
    mesh_force=inplane_force,
    prev_fn=None,
    fire_n_pos: int | jax.Array = 0,
):
  """Executes a sequence of (damped) velocity Verlet steps.

  Optionally uses the FIRE integrator. Disabling or reducing
  damping ('gamma') is recommended when using FIRE.

  As of Apr 2021, this runs at 1.3 GLUPS - 2.3 GLUPS. The latter value
  is attained for specific sizes of the arrays (e.g. 1024^2, 2048^2).

  LUPS = Lattice (site) Updates Per Second

  References:
   * derivation of velocity Verlet for damped systems:
     http://physics.bu.edu/py502/lectures3/cmotion.pdf
   * FIRE:
     https://doi.org/10.1103/PhysRevLett.97.170201
     https://doi.org/10.1016/j.commatsci.2018.09.049

  N below indicates the number of degrees of freedom of every node. Valid values
  are 2 (in-plane) or 3 (full 3d). The order of vector components indexed by the
  first dimension is XY[Z].

  Args:
    x: [N, z, y, x] positions
    v: [N, z, y, x] velocities
    prev: [N, z, y, x] positions against which to compute 0-length spring forces
    config: integration parameters
    force_cap: max. magnitude of an inter-section force component
    fire_dt: initial step size when using the FIRE solver; config.dt is used
      when None
    fire_alpha: initial value of alpha when using the FIRE solver; config.alpha
      is used when None
    mesh_force: callable with the signature of `inplane_force` returning a field
      representing internal mesh forces
    prev_fn: callable taking the 'x' mesh array and returning the 'prev' array;
      pass a `jax.tree_util.Partial` or registered PyTree callable to avoid XLA
      recompilation when captured arrays change
    fire_n_pos: initial number of consecutive positive-power FIRE steps

  Returns:
    updated mesh state; this is a tuple of:
      position, velocity, acceleration, (dt, alpha, steps since power < 0,
      inter-section force cap)

    The latter 4 entries are only present when using FIRE.
  """
  return _velocity_verlet_jit(
      x,
      v,
      prev,
      config,
      force_cap=force_cap,
      fire_dt=fire_dt,
      fire_alpha=fire_alpha,
      mesh_force=mesh_force,
      prev_fn=_as_pytree_callable(prev_fn),
      fire_n_pos=fire_n_pos,
  )


class _RelaxCarry(NamedTuple):
  x: jax.Array
  v: jax.Array
  dt: jax.Array
  alpha: jax.Array
  n_pos: jax.Array
  cap: jax.Array
  e_kin_buf: jax.Array
  b_idx: jax.Array
  done: jax.Array


@functools.partial(
    jax.jit, static_argnames=['config', 'mesh_force', 'max_blocks']
)
def _relax_mesh_jit(
    x: jnp.ndarray,
    prev: jnp.ndarray | None,
    config: IntegrationConfig,
    mesh_force,
    prev_fn,
    max_blocks: int,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
  """Executes all velocity_verlet blocks in a single device while_loop."""
  scalar_dtype = jnp.result_type(x, jnp.float32)
  x = jnp.asarray(x, dtype=scalar_dtype)
  if prev is not None:
    prev = jnp.asarray(prev, dtype=scalar_dtype)
  final_cap = jnp.asarray(config.final_cap, dtype=scalar_dtype)
  cap_scale = jnp.asarray(config.cap_scale, dtype=scalar_dtype)
  stop_v_max = jnp.asarray(config.stop_v_max, dtype=scalar_dtype)

  def _cond_fn(carry: _RelaxCarry):
    return (carry.b_idx < max_blocks) & (~carry.done)

  def _body_fn(carry: _RelaxCarry):
    state = _velocity_verlet_impl(
        carry.x,
        carry.v,
        prev,
        config,
        force_cap=carry.cap,
        fire_dt=carry.dt,
        fire_alpha=carry.alpha,
        mesh_force=mesh_force,
        prev_fn=prev_fn,
        fire_n_pos=carry.n_pos,
    )
    x_next, v_next, _ = state[:3]
    v_sq = jnp.sum(jnp.square(v_next), axis=0)
    e_kin_buf = carry.e_kin_buf.at[carry.b_idx].set(jnp.sum(v_sq))
    v_max = jnp.sqrt(jnp.max(v_sq))
    if config.fire:
      dt_next, alpha_next, n_pos_next, cap_after = state[-4:]
      below_stop = (v_max < stop_v_max) & (n_pos_next != 0)
    else:
      dt_next, alpha_next, n_pos_next, cap_after = (
          carry.dt,
          carry.alpha,
          carry.n_pos,
          carry.cap,
      )
      below_stop = v_max < stop_v_max
    done_next = below_stop & (cap_after >= final_cap)
    # Increase cap to ensure progress towards the termination condition.
    cap_next = jnp.where(
        below_stop & (cap_after < final_cap),
        jnp.minimum(cap_after * cap_scale, final_cap),
        cap_after,
    )
    return _RelaxCarry(
        x=x_next,
        v=v_next,
        dt=dt_next,
        alpha=alpha_next,
        n_pos=n_pos_next,
        cap=cap_next,
        e_kin_buf=e_kin_buf,
        b_idx=carry.b_idx + jnp.int32(1),
        done=done_next,
    )

  init_carry = _RelaxCarry(
      x=x,
      v=jnp.zeros_like(x),
      dt=jnp.asarray(config.dt, dtype=scalar_dtype),
      alpha=jnp.asarray(config.alpha, dtype=scalar_dtype),
      n_pos=jnp.int32(0),
      cap=jnp.asarray(config.start_cap, dtype=scalar_dtype),
      e_kin_buf=jnp.zeros((max_blocks,), dtype=scalar_dtype),
      b_idx=jnp.int32(0),
      done=jnp.bool_(False),
  )
  final = jax.lax.while_loop(_cond_fn, _body_fn, init_carry)
  return final.x, final.e_kin_buf, final.b_idx


def relax_mesh(
    x: jax.Array | np.ndarray,
    prev: jax.Array | np.ndarray | None,
    config: IntegrationConfig,
    mesh_force=inplane_force,
    prev_fn=None,
) -> tuple[jnp.ndarray, list[float], int]:
  """Simulates mesh relaxation.

  Args:
    x: [2, z, y, x] array of mesh node positions
    prev: optional [2, z, y, x] array against which to compute the force due to
      0-length springs
    config: simulation parameters
    mesh_force: callable with the signature of `inplane_force` returning a field
      representing internal mesh forces
    prev_fn: callable taking the 'x' mesh array and returning the 'prev' array;
      pass a `jax.tree_util.Partial` or registered PyTree callable to avoid XLA
      recompilation when captured arrays change

  Returns:
    tuple of:
      [2, z, x, y] array of updated mesh positions
      list of kinetic energy history
      number of simulation steps executed
  """
  if config.start_cap != config.final_cap:
    if not config.fire:
      raise NotImplementedError(
          'Adaptive force capping is only supported with FIRE.'
      )
    if config.cap_scale <= 1:
      raise ValueError(
          'The scaling factor for the force cap has to be larger '
          'than 1 when the initial and final cap are different.'
      )

  if prev is not None and prev_fn is not None:
    raise ValueError('Only one of: "prev" and "prev_fn" can be specified.')

  x_arr = jnp.asarray(x)
  if config.max_iters <= 0:
    return x_arr, [], 0
  if config.num_iters <= 0:
    raise ValueError('num_iters must be positive.')

  prev_arr = None if prev is None else jnp.asarray(prev)
  max_blocks = (config.max_iters + config.num_iters - 1) // config.num_iters
  x_final, e_kin_dev, n_blocks_dev = _relax_mesh_jit(
      x_arr,
      prev_arr,
      config,
      mesh_force=mesh_force,
      prev_fn=_as_pytree_callable(prev_fn),
      max_blocks=max_blocks,
  )
  e_kin_np, n_blocks = jax.device_get((e_kin_dev, n_blocks_dev))
  n_blocks_int = int(n_blocks)
  t = n_blocks_int * config.num_iters
  e_kin = e_kin_np[:n_blocks_int].tolist()
  logging.info(
      'relax_mesh completed in t=%d steps (%d blocks), final e_kin=%f',
      t,
      n_blocks_int,
      e_kin[-1] if e_kin else 0.0,
  )
  return x_final, e_kin, t


@functools.partial(jax.jit, static_argnames=['n_spatial', 'scale'])
def _upsample_mesh_nodes(
    coarse: jnp.ndarray,
    target_orig: jnp.ndarray,
    n_spatial: int,
    scale: float,
) -> jnp.ndarray:
  """Linearly upsamples `coarse` onto `target_orig`, preserving `NaN` masks."""
  cur = coarse
  dtype = cur.dtype
  for ax in range(cur.ndim - n_spatial, cur.ndim):
    target_len = target_orig.shape[ax]
    max_idx = cur.shape[ax] - 1
    coords = jnp.clip(
        jnp.arange(target_len, dtype=dtype) / scale, 0.0, float(max_idx)
    )
    i0 = jnp.floor(coords).astype(jnp.int32)
    i1 = jnp.minimum(i0 + 1, max_idx)
    w1_shp = [1] * cur.ndim
    w1_shp[ax] = target_len
    w1 = (coords - i0.astype(dtype)).reshape(w1_shp)
    v0 = jnp.take(cur, i0, axis=ax)
    v1 = jnp.take(cur, i1, axis=ax)
    v0_fin = jnp.isfinite(v0)
    v1_fin = jnp.isfinite(v1)
    # Keep exact coarse nodes (w1 == 0) intact so a masked NaN node does not
    # pick up its finite neighbor before subsequent spatial axis passes.
    cur = jnp.where(
        w1 == 0.0,
        v0,
        jnp.where(
            v0_fin & v1_fin,
            v0 * (1.0 - w1) + v1 * w1,
            jnp.where(v0_fin, v0, v1),
        ),
    )
  return jnp.where(
      jnp.isnan(target_orig),
      jnp.nan,
      jnp.where(jnp.isfinite(cur), cur, target_orig),
  )


def relax_mesh_multiscale(
    x: jax.Array | np.ndarray,
    prev: jax.Array | np.ndarray | None,
    config: IntegrationConfig,
    scales: Sequence[int] = (4, 2, 1),
    coarse_max_iters: int | None = None,
    mesh_force=inplane_force,
) -> tuple[jnp.ndarray, list[float], int]:
  """Relaxes a spring mesh using coarse-to-fine multigrid warm-starting.

  Args:
    x: [N, z, y, x] initial mesh node positions (`NaN` entries are preserved as
      masked nodes across scales)
    prev: optional [N, z, y, x] target node positions for 0-length inter-section
      springs
    config: fine-grid integration parameters
    scales: strictly decreasing sequence of positive integer spatial
      subsampling factors ending in 1 (for 2D `inplane_force`, applied to YX;
      for 3D, applied to ZYX)
    coarse_max_iters: optional iteration cap for coarse levels (`s > 1`);
      defaults to `config.max_iters` for the coarsest level and
      `min(config.max_iters, max(config.num_iters, config.max_iters // 4))`
      for intermediate levels; passing 0 skips all coarse levels
    mesh_force: internal spring force function (`inplane_force` or
      `elastic_mesh_3d`)

  Returns:
    tuple of (relaxed fine mesh, cumulative kinetic energy history, total steps)
  """
  if (
      not scales
      or any(isinstance(s, bool) or not isinstance(s, int) for s in scales)
      or scales[-1] != 1
      or any(a <= b for a, b in zip(scales, scales[1:]))
  ):
    raise ValueError(
        'scales must be a strictly decreasing sequence of positive integers '
        f'ending in 1, got {scales!r}.'
    )
  if coarse_max_iters is not None and coarse_max_iters < 0:
    raise ValueError(
        f'coarse_max_iters must be non-negative, got {coarse_max_iters!r}.'
    )

  if config.max_iters <= 0:
    return relax_mesh(x, prev, config, mesh_force=mesh_force)

  dtype = jnp.result_type(x, jnp.float32)
  x_arr = jnp.asarray(x, dtype=dtype)
  prev_arr = None if prev is None else jnp.asarray(prev, dtype=dtype)
  n_spatial = len(config.stride)
  fine_spatial = x_arr.shape[-n_spatial:]

  cur_x: jnp.ndarray | None = None
  prev_scale: int | None = None
  cap_ramped = False
  all_e_kin: list[float] = []
  total_steps = 0

  for s in scales:
    if s > 1 and (
        coarse_max_iters == 0 or any(n < 2 * s for n in fine_spatial)
    ):
      continue

    lvl_cap = config.final_cap if cap_ramped else config.start_cap
    if s == 1:
      lvl_prev = prev_arr
      lvl_x_orig = x_arr
      lvl_cfg = (
          dataclasses.replace(config, start_cap=lvl_cap)
          if lvl_cap != config.start_cap
          else config
      )
    else:
      slc = (...,) + (slice(None, None, s),) * n_spatial
      lvl_prev = None if prev_arr is None else prev_arr[slc]
      lvl_x_orig = x_arr[slc]
      has_valid = jnp.any(jnp.isfinite(lvl_x_orig))
      if lvl_prev is not None and config.k0 != 0.0:
        has_valid = has_valid & jnp.any(jnp.isfinite(lvl_prev))
      if not bool(has_valid):
        continue
      scaled_stride = tuple(float(st) * s for st in config.stride)
      if coarse_max_iters is not None:
        c_max = coarse_max_iters
      elif cur_x is None:
        c_max = config.max_iters
      else:
        c_max = min(
            config.max_iters, max(config.num_iters, config.max_iters // 4)
        )
      lvl_cfg = dataclasses.replace(
          config,
          stride=scaled_stride,  # pyrefly: ignore[bad-argument-type]
          max_iters=c_max,
          stop_v_max=config.stop_v_max * s,
          start_cap=lvl_cap,
      )

    if cur_x is None:
      lvl_x = lvl_x_orig
    else:
      assert prev_scale is not None
      lvl_x = _upsample_mesh_nodes(
          cur_x, lvl_x_orig, n_spatial, prev_scale / s
      )

    cur_x, e_kin, steps = relax_mesh(
        lvl_x, lvl_prev, lvl_cfg, mesh_force=mesh_force
    )
    if steps < lvl_cfg.max_iters:
      cap_ramped = True
    prev_scale = s
    all_e_kin.extend(e_kin)
    total_steps += steps

  assert cur_x is not None
  return cur_x, all_e_kin, total_steps


def _linear_inplane_matvec(
    u: jax.Array,
    node_valid: jax.Array,
    k: float,
    stride_xy: tuple[float, float],
) -> jax.Array:
  """Applies linearized Hookean 2D in-plane stiffness `K @ u` on `[2, B, H, W]`."""
  sx, sy = float(stride_xy[0]), float(stride_xy[1])
  ld = math.hypot(sx, sy)
  ex = sx / max(ld, 1e-8)
  ey = sy / max(ld, 1e-8)
  k_val = jnp.asarray(k, dtype=jnp.float32)
  kd = jnp.asarray(k / math.sqrt(2.0), dtype=jnp.float32)

  # Horizontal (-) springs: e = (1, 0)
  v_h = (node_valid[:, :, 1:] & node_valid[:, :, :-1]).astype(jnp.float32)
  fh_x = k_val * v_h * (u[0, :, :, 1:] - u[0, :, :, :-1])

  # Vertical (|) springs: e = (0, 1)
  v_v = (node_valid[:, 1:, :] & node_valid[:, :-1, :]).astype(jnp.float32)
  fv_y = k_val * v_v * (u[1, :, 1:, :] - u[1, :, :-1, :])

  # Main diagonal (\) springs: e = (ex, ey)
  v_d1 = (node_valid[:, 1:, 1:] & node_valid[:, :-1, :-1]).astype(jnp.float32)
  du1_x = u[0, :, 1:, 1:] - u[0, :, :-1, :-1]
  du1_y = u[1, :, 1:, 1:] - u[1, :, :-1, :-1]
  p1 = kd * v_d1 * (ex * du1_x + ey * du1_y)
  fd1_x = ex * p1
  fd1_y = ey * p1

  # Anti-diagonal (/) springs: e = (-ex, ey)
  v_d2 = (node_valid[:, 1:, :-1] & node_valid[:, :-1, 1:]).astype(jnp.float32)
  du2_x = u[0, :, 1:, :-1] - u[0, :, :-1, 1:]
  du2_y = u[1, :, 1:, :-1] - u[1, :, :-1, 1:]
  p2 = kd * v_d2 * (-ex * du2_x + ey * du2_y)
  fd2_x = -ex * p2
  fd2_y = ey * p2

  out_x = (
      jnp.pad(fh_x, ((0, 0), (0, 0), (1, 0)))
      - jnp.pad(fh_x, ((0, 0), (0, 0), (0, 1)))
      + jnp.pad(fd1_x, ((0, 0), (1, 0), (1, 0)))
      - jnp.pad(fd1_x, ((0, 0), (0, 1), (0, 1)))
      + jnp.pad(fd2_x, ((0, 0), (1, 0), (0, 1)))
      - jnp.pad(fd2_x, ((0, 0), (0, 1), (1, 0)))
  )
  out_y = (
      jnp.pad(fv_y, ((0, 0), (1, 0), (0, 0)))
      - jnp.pad(fv_y, ((0, 0), (0, 1), (0, 0)))
      + jnp.pad(fd1_y, ((0, 0), (1, 0), (1, 0)))
      - jnp.pad(fd1_y, ((0, 0), (0, 1), (0, 1)))
      + jnp.pad(fd2_y, ((0, 0), (1, 0), (0, 1)))
      - jnp.pad(fd2_y, ((0, 0), (0, 1), (1, 0)))
  )
  return jnp.stack([out_x, out_y], axis=0)


def _linear_inplane_diag(
    node_valid: jax.Array,
    k: float,
    stride_xy: tuple[float, float],
) -> jax.Array:
  """Computes exact diagonal of `_linear_inplane_matvec` `[2, B, H, W]`."""
  sx, sy = float(stride_xy[0]), float(stride_xy[1])
  ld = math.hypot(sx, sy)
  ex2 = (sx / max(ld, 1e-8)) ** 2
  ey2 = (sy / max(ld, 1e-8)) ** 2
  k_val = jnp.asarray(k, dtype=jnp.float32)
  kd = jnp.asarray(k / math.sqrt(2.0), dtype=jnp.float32)

  v_h = (node_valid[:, :, 1:] & node_valid[:, :, :-1]).astype(jnp.float32)
  v_v = (node_valid[:, 1:, :] & node_valid[:, :-1, :]).astype(jnp.float32)
  v_d1 = (node_valid[:, 1:, 1:] & node_valid[:, :-1, :-1]).astype(jnp.float32)
  v_d2 = (node_valid[:, 1:, :-1] & node_valid[:, :-1, 1:]).astype(jnp.float32)

  deg_h = jnp.pad(v_h, ((0, 0), (0, 0), (1, 0))) + jnp.pad(
      v_h, ((0, 0), (0, 0), (0, 1))
  )
  deg_v = jnp.pad(v_v, ((0, 0), (1, 0), (0, 0))) + jnp.pad(
      v_v, ((0, 0), (0, 1), (0, 0))
  )
  deg_d = (
      jnp.pad(v_d1, ((0, 0), (1, 0), (1, 0)))
      + jnp.pad(v_d1, ((0, 0), (0, 1), (0, 1)))
      + jnp.pad(v_d2, ((0, 0), (1, 0), (0, 1)))
      + jnp.pad(v_d2, ((0, 0), (0, 1), (1, 0)))
  )
  diag_x = k_val * deg_h + (kd * ex2) * deg_d
  diag_y = k_val * deg_v + (kd * ey2) * deg_d
  return jnp.stack([diag_x, diag_y], axis=0)


def _link_slices_and_pads(
    direction: tuple[int, int, int],
    n_batch: int,
) -> tuple[
    tuple[slice, ...],
    tuple[slice, ...],
    list[tuple[int, int]],
    list[tuple[int, int]],
]:
  """Builds spatial slices and pad specs for a 3D XYZ link direction."""
  sel1: list[slice] = [slice(None)] * n_batch
  sel2: list[slice] = [slice(None)] * n_batch
  pad_pos: list[tuple[int, int]] = [(0, 0)] * n_batch
  pad_neg: list[tuple[int, int]] = [(0, 0)] * n_batch
  for d in direction[::-1]:  # zyx
    if d == -1:
      sel1.append(slice(None, -1))
      sel2.append(slice(1, None))
      pad_pos.append((0, 1))
      pad_neg.append((1, 0))
    elif d == 1:
      sel1.append(slice(1, None))
      sel2.append(slice(None, -1))
      pad_pos.append((1, 0))
      pad_neg.append((0, 1))
    else:
      sel1.append(slice(None))
      sel2.append(slice(None))
      pad_pos.append((0, 0))
      pad_neg.append((0, 0))
  return tuple(sel1), tuple(sel2), pad_pos, pad_neg


def _linear_elastic_3d_matvec(
    u: jax.Array,
    node_valid: jax.Array,
    k: jax.Array,
    stride_xyz: jax.Array,
    links: tuple[tuple[int, int, int], ...],
) -> jax.Array:
  """Applies linearized Hookean 3D stiffness `K @ u` on `[3, ..., Z, Y, X]`."""
  n_batch = node_valid.ndim - 3
  out_x = jnp.zeros_like(u[0])
  out_y = jnp.zeros_like(u[1])
  out_z = jnp.zeros_like(u[2])
  sx = stride_xyz[0]

  for direction in links:
    if any(
        d != 0 and node_valid.shape[n_batch + ax] <= 1
        for ax, d in enumerate(direction[::-1])
    ):
      continue
    s1, s2, pad_pos, pad_neg = _link_slices_and_pads(direction, n_batch)
    l0_vec = stride_xyz * jnp.asarray(direction, dtype=jnp.float32)
    l0 = jnp.linalg.norm(l0_vec)
    e = l0_vec / jnp.maximum(l0, 1e-8)
    k_eff = k * (sx / jnp.maximum(l0, 1e-8))
    v_link = (node_valid[s1] & node_valid[s2]).astype(jnp.float32)

    proj = jnp.zeros_like(v_link)
    if direction[0] != 0:
      proj = proj + e[0] * (u[0][s1] - u[0][s2])
    if direction[1] != 0:
      proj = proj + e[1] * (u[1][s1] - u[1][s2])
    if direction[2] != 0:
      proj = proj + e[2] * (u[2][s1] - u[2][s2])
    scale = k_eff * v_link * proj

    if direction[0] != 0:
      fx = e[0] * scale
      out_x = out_x + jnp.pad(fx, pad_pos) - jnp.pad(fx, pad_neg)
    if direction[1] != 0:
      fy = e[1] * scale
      out_y = out_y + jnp.pad(fy, pad_pos) - jnp.pad(fy, pad_neg)
    if direction[2] != 0:
      fz = e[2] * scale
      out_z = out_z + jnp.pad(fz, pad_pos) - jnp.pad(fz, pad_neg)

  return jnp.stack([out_x, out_y, out_z], axis=0)


def _linear_elastic_3d_diag(
    node_valid: jax.Array,
    k: jax.Array,
    stride_xyz: jax.Array,
    links: tuple[tuple[int, int, int], ...],
) -> jax.Array:
  """Computes exact diagonal of `_linear_elastic_3d_matvec` `[3, ..., Z, Y, X]`."""
  n_batch = node_valid.ndim - 3
  diag_x = jnp.zeros(node_valid.shape, dtype=jnp.float32)
  diag_y = jnp.zeros(node_valid.shape, dtype=jnp.float32)
  diag_z = jnp.zeros(node_valid.shape, dtype=jnp.float32)
  sx = stride_xyz[0]

  for direction in links:
    if any(
        d != 0 and node_valid.shape[n_batch + ax] <= 1
        for ax, d in enumerate(direction[::-1])
    ):
      continue
    s1, s2, pad_pos, pad_neg = _link_slices_and_pads(direction, n_batch)
    l0_vec = stride_xyz * jnp.asarray(direction, dtype=jnp.float32)
    l0 = jnp.linalg.norm(l0_vec)
    e = l0_vec / jnp.maximum(l0, 1e-8)
    k_eff = k * (sx / jnp.maximum(l0, 1e-8))
    v_link = (node_valid[s1] & node_valid[s2]).astype(jnp.float32)
    deg = jnp.pad(v_link, pad_pos) + jnp.pad(v_link, pad_neg)

    if direction[0] != 0:
      diag_x = diag_x + (k_eff * e[0] * e[0]) * deg
    if direction[1] != 0:
      diag_y = diag_y + (k_eff * e[1] * e[1]) * deg
    if direction[2] != 0:
      diag_z = diag_z + (k_eff * e[2] * e[2]) * deg

  return jnp.stack([diag_x, diag_y, diag_z], axis=0)


def _run_jacobi_pcg(
    x0: jax.Array,
    prev: jax.Array,
    k0: jax.Array,
    anchor_weight: jax.Array,
    tol: jax.Array,
    max_iters: int,
    k_matvec_fn: Any,
    k_diag: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Runs matrix-free Jacobi-PCG in delta form for 2D or 3D spring meshes."""
  node_valid = jnp.all(jnp.isfinite(x0), axis=0)
  data_valid = node_valid & jnp.all(jnp.isfinite(prev), axis=0)
  nv_f = node_valid[None, ...].astype(jnp.float32)
  dv_f = data_valid[None, ...].astype(jnp.float32)

  x0_clean = jnp.where(nv_f > 0.0, x0, 0.0)
  prev_clean = jnp.where(dv_f > 0.0, prev, 0.0)

  # Solve in delta form A @ du = b - A @ x0 for numerical precision.
  def _matvec(u: jax.Array) -> jax.Array:
    u_m = u * nv_f
    ku = k_matvec_fn(u_m, node_valid)
    return (ku + (k0 * dv_f + anchor_weight * nv_f) * u_m) * nv_f

  diag = k_diag + k0 * dv_f + anchor_weight * nv_f
  diag_inv = jnp.where(nv_f > 0.0, 1.0 / jnp.maximum(diag, 1e-8), 0.0)

  rhs = (k0 * dv_f * prev_clean + anchor_weight * nv_f * x0_clean) * nv_f
  r0 = rhs - _matvec(x0_clean)
  r0_norm = jnp.sqrt(jnp.sum(r0 * r0))
  tol_sq = (tol * jnp.maximum(r0_norm, 1e-12)) ** 2

  z0 = diag_inv * r0
  rz0 = jnp.sum(r0 * z0)
  du0 = jnp.zeros_like(x0_clean)

  def _cond(state):
    _, r, _, rz, it = state
    return (
        (it < max_iters)
        & (jnp.sum(r * r) > tol_sq)
        & (rz > 1e-30)
        & (r0_norm > 1e-12)
    )

  def _body(state):
    du, r, p, rz, it = state
    ap = _matvec(p)
    pap = jnp.sum(p * ap)
    alpha = jnp.where(pap > 1e-30, rz / jnp.maximum(pap, 1e-30), 0.0)
    du_new = du + alpha * p
    r_new = r - alpha * ap
    z_new = diag_inv * r_new
    rz_new = jnp.sum(r_new * z_new)
    beta = jnp.where(rz > 1e-30, rz_new / jnp.maximum(rz, 1e-30), 0.0)
    p_new = z_new + beta * p
    return (du_new, r_new, p_new, rz_new, it + 1)

  du_f, r_f, _, _, n_it = jax.lax.while_loop(
      _cond, _body, (du0, r0, z0, rz0, jnp.asarray(0, dtype=jnp.int32))
  )
  x_sol = jnp.where(nv_f > 0.0, x0_clean + du_f, jnp.nan)
  rel_res = jnp.where(
      r0_norm > 1e-12,
      jnp.sqrt(jnp.sum(r_f * r_f)) / jnp.maximum(r0_norm, 1e-12),
      0.0,
  )
  return x_sol, n_it, rel_res


@functools.partial(
    jax.jit,
    static_argnames=('stride_xy', 'max_iters'),
)
def _solve_mesh_linear_2d_jit(
    x0: jax.Array,
    prev: jax.Array,
    k: jax.Array,
    k0: jax.Array,
    anchor_weight: jax.Array,
    tol: jax.Array,
    *,
    stride_xy: tuple[float, float],
    max_iters: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Matrix-free Jacobi-PCG solver for 2D regular-grid elastic alignment."""
  node_valid = jnp.all(jnp.isfinite(x0), axis=0)
  k_diag = _linear_inplane_diag(node_valid, k, stride_xy)  # pyrefly: ignore[bad-argument-type]
  return _run_jacobi_pcg(
      x0,
      prev,
      k0,
      anchor_weight,
      tol,
      max_iters,
      lambda u_m, nv: _linear_inplane_matvec(u_m, nv, k, stride_xy),  # pyrefly: ignore[bad-argument-type]
      k_diag,
  )


@functools.partial(
    jax.jit,
    static_argnames=('max_iters', 'links'),
)
def _solve_mesh_linear_3d_jit(
    x0: jax.Array,
    prev: jax.Array,
    k: jax.Array,
    k0: jax.Array,
    anchor_weight: jax.Array,
    tol: jax.Array,
    stride_xyz: jax.Array,
    *,
    max_iters: int,
    links: tuple[tuple[int, int, int], ...],
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Matrix-free Jacobi-PCG solver for 3D regular-grid elastic alignment."""
  node_valid = jnp.all(jnp.isfinite(x0), axis=0)
  k_diag = _linear_elastic_3d_diag(node_valid, k, stride_xyz, links)
  return _run_jacobi_pcg(
      x0,
      prev,
      k0,
      anchor_weight,
      tol,
      max_iters,
      lambda u_m, nv: _linear_elastic_3d_matvec(u_m, nv, k, stride_xyz, links),
      k_diag,
  )


@functools.lru_cache(maxsize=64)
def _elastic_mesh_3d_for_links(
    links: tuple[tuple[int, int, int], ...],
) -> Any:
  """Returns a stable mesh_force callable for `links` (avoids JIT misses)."""
  if links == MESH_LINK_DIRECTIONS:
    return elastic_mesh_3d
  return functools.partial(elastic_mesh_3d, links=links)


def solve_mesh_linear(
    x: jax.Array | np.ndarray,
    prev: jax.Array | np.ndarray,
    config: IntegrationConfig,
    *,
    tol: float = 1e-4,
    max_iters: int = 500,
    anchor_weight: float | None = None,
    polish_fire_iters: int = 0,
    links: Sequence[tuple[int, int, int]] = MESH_LINK_DIRECTIONS,
) -> tuple[jnp.ndarray, dict[str, float]]:
  """Solves 2D or 3D regular-grid elastic alignment via stencil Jacobi-PCG.

  Uses pure dense stencil shifts (no unstructured scatter-add), running at full
  memory bandwidth on both GPU and TPU while preserving `NaN`-masked nodes.
  Supports 2D `[2, z, y, x]` in-plane meshes (matching `inplane_force`) and 3D
  `[3, [batch...], z, y, x]` volumetric meshes (matching `elastic_mesh_3d`).
  Optionally runs short nonlinear FIRE polish steps (`polish_fire_iters > 0`).

  Args:
    x: `[2, z, y, x]` (2D) or `[3, [batch...], z, y, x]` (3D) initial mesh
      positions (`NaN` marks masked nodes)
    prev: target mesh with the same shape as `x` (`NaN` marks missing flow)
    config: `IntegrationConfig` providing `k`, `k0`, and 2D/3D `stride`
    tol: relative residual stopping tolerance
    max_iters: maximum PCG iterations
    anchor_weight: weak tether toward `x` for unconstrained islands; defaults to
      `1e-5 * min(k, k0)`
    polish_fire_iters: optional nonlinear FIRE polish iterations
    links: sequence of XYZ link directions in `{-1, 0, 1}^3` for 3D meshes
      (defaults to `MESH_LINK_DIRECTIONS`; ignored for 2D meshes)

  Returns:
    `(x_solved, stats)` where `x_solved` is a float32 JAX array matching `x`.
  """
  x_arr = jnp.asarray(x, dtype=jnp.float32)
  prev_arr = jnp.asarray(prev, dtype=jnp.float32)
  if x_arr.ndim < 4 or x_arr.shape[0] not in (2, 3):
    raise ValueError(
        'solve_mesh_linear expects [2, z, y, x] (2D) or '
        f'[3, ..., z, y, x] (3D) array, got {x_arr.shape}.'
    )
  dim = x_arr.shape[0]
  if dim == 2 and x_arr.ndim != 4:
    raise ValueError(
        f'2D solve_mesh_linear expects [2, z, y, x] array, got {x_arr.shape}.'
    )
  if prev_arr.shape != x_arr.shape:
    raise ValueError(
        f'prev shape {prev_arr.shape} must match x shape {x_arr.shape}.'
    )
  if x_arr.size == 0:
    return x_arr, {'cg_iters': 0.0, 'rel_res': 0.0, 'fire_steps': 0.0}

  if anchor_weight is None:
    anchor_weight = max(1e-5 * min(float(config.k), float(config.k0)), 1e-8)

  if dim == 2:
    if len(config.stride) != 2:
      raise ValueError(
          f'2D stride must have 2 entries, got {config.stride}.'
      )
    stride_xy = (float(config.stride[0]), float(config.stride[1]))
    if any(not math.isfinite(s) or s <= 0.0 for s in stride_xy):
      raise ValueError(
          f'stride must be finite and positive, got {stride_xy}.'
      )
    x_sol, n_it, rel_res = _solve_mesh_linear_2d_jit(
        x_arr,
        prev_arr,
        jnp.asarray(float(config.k), dtype=jnp.float32),
        jnp.asarray(float(config.k0), dtype=jnp.float32),
        jnp.asarray(float(anchor_weight), dtype=jnp.float32),
        jnp.asarray(float(tol), dtype=jnp.float32),
        stride_xy=stride_xy,
        max_iters=int(max_iters),
    )
    polish_mesh_force = inplane_force
  else:
    if len(config.stride) != 3:
      raise ValueError(f'3D stride must have 3 entries, got {config.stride}.')
    stride_xyz = (
        float(config.stride[0]),
        float(config.stride[1]),
        float(config.stride[2]),
    )
    if any(not math.isfinite(s) or s <= 0.0 for s in stride_xyz):
      raise ValueError(
          f'stride must be finite and positive, got {stride_xyz}.'
      )
    links_list: list[tuple[int, int, int]] = []
    for d in links:
      if len(d) != 3 or any(
          isinstance(v, bool) or not isinstance(v, (int, np.integer))
          for v in d
      ):
        raise ValueError(
            f'Invalid 3D link direction {d}; expected 3 ints in {{-1, 0, 1}}.'
        )
      d_t = (int(d[0]), int(d[1]), int(d[2]))
      if any(abs(v) > 1 for v in d_t) or d_t == (0, 0, 0):
        raise ValueError(
            f'Invalid 3D link direction {d_t}; expected non-zero values in'
            ' {-1, 0, 1}.'
        )
      links_list.append(d_t)
    if not links_list:
      raise ValueError('links must be non-empty.')
    links_t = tuple(links_list)
    x_sol, n_it, rel_res = _solve_mesh_linear_3d_jit(
        x_arr,
        prev_arr,
        jnp.asarray(float(config.k), dtype=jnp.float32),
        jnp.asarray(float(config.k0), dtype=jnp.float32),
        jnp.asarray(float(anchor_weight), dtype=jnp.float32),
        jnp.asarray(float(tol), dtype=jnp.float32),
        jnp.asarray(stride_xyz, dtype=jnp.float32),
        max_iters=int(max_iters),
        links=links_t,
    )
    polish_mesh_force = _elastic_mesh_3d_for_links(links_t)

  fire_steps = 0
  if polish_fire_iters > 0:
    p_cfg = dataclasses.replace(
        config,
        start_cap=config.final_cap,
        num_iters=min(int(config.num_iters), int(polish_fire_iters)),
        max_iters=int(polish_fire_iters),
    )
    x_sol, _, fire_steps = relax_mesh(
        x_sol, prev_arr, p_cfg, mesh_force=polish_mesh_force
    )
  stats = {
      'cg_iters': float(int(n_it)),
      'rel_res': float(rel_res),
      'fire_steps': float(fire_steps),
  }
  return x_sol, stats


def _compose_flow_2d_jax(
    flow_2d: jax.Array,
    ref_2d: jax.Array,
    stride_xy: tuple[float, float],
) -> jax.Array:
  """Composes `[2, 1, H, W]` flow with `[2, 1, H, W]` reference mesh on device.

  Preserves exact right/bottom border queries (`qx == W - 1`, `qy == H - 1`)
  and `1 x N` / `N x 1` grids without `0.0 * NaN` border drops while setting
  out-of-bounds queries to `NaN`.

  Args:
    flow_2d: `[2, 1, H, W]` relative flow field from section `z` to `z - dz`.
    ref_2d: `[2, 1, H, W]` solved reference mesh at section `z - dz`.
    stride_xy: `(sx, sy)` mesh node spacing in pixels.

  Returns:
    `[2, 1, H, W]` float32 composed target mesh positions (`NaN` out-of-bounds).
  """
  _, _, hm, wm = flow_2d.shape
  sx, sy = float(stride_xy[0]), float(stride_xy[1])
  gy = jnp.arange(hm, dtype=jnp.float32)[None, :, None]
  gx = jnp.arange(wm, dtype=jnp.float32)[None, None, :]
  qx = gx + flow_2d[0] / sx
  qy = gy + flow_2d[1] / sy
  in_bounds = (
      jnp.isfinite(qx)
      & jnp.isfinite(qy)
      & (qx >= 0.0)
      & (qx <= float(wm - 1))
      & (qy >= 0.0)
      & (qy <= float(hm - 1))
  )
  xc = jnp.clip(jnp.where(in_bounds, qx, 0.0), 0.0, float(max(wm - 1, 0)))
  yc = jnp.clip(jnp.where(in_bounds, qy, 0.0), 0.0, float(max(hm - 1, 0)))
  x0 = jnp.clip(jnp.floor(xc).astype(jnp.int32), 0, max(wm - 2, 0))
  y0 = jnp.clip(jnp.floor(yc).astype(jnp.int32), 0, max(hm - 2, 0))
  x1 = jnp.minimum(x0 + 1, max(wm - 1, 0))
  y1 = jnp.minimum(y0 + 1, max(hm - 1, 0))
  fx = xc - x0.astype(jnp.float32)
  fy = yc - y0.astype(jnp.float32)
  w00 = (1.0 - fy) * (1.0 - fx)
  w01 = (1.0 - fy) * fx
  w10 = fy * (1.0 - fx)
  w11 = fy * fx

  def _interp_ch(ch: jax.Array) -> jax.Array:
    v00 = ch[:, y0[0], x0[0]]
    v01 = ch[:, y0[0], x1[0]]
    v10 = ch[:, y1[0], x0[0]]
    v11 = ch[:, y1[0], x1[0]]
    t00 = jnp.where(w00 == 0.0, 0.0, w00 * v00)
    t01 = jnp.where(w01 == 0.0, 0.0, w01 * v01)
    t10 = jnp.where(w10 == 0.0, 0.0, w10 * v10)
    t11 = jnp.where(w11 == 0.0, 0.0, w11 * v11)
    return t00 + t01 + t10 + t11

  ref_x = _interp_ch(ref_2d[0])
  ref_y = _interp_ch(ref_2d[1])
  comp = jnp.stack([flow_2d[0] + ref_x, flow_2d[1] + ref_y], axis=0)
  return jnp.where(in_bounds[None, ...], comp, jnp.nan)


def _mask_irregular_2d_jax(
    mesh_2d: jax.Array,
    stride_xy: tuple[float, float],
    min_frac: float,
    max_frac: float,
) -> jax.Array:
  """Masks stretched/folded nodes on device (`[2, 1, H, W]` -> `[2, 1, H, W]`)."""
  sx, sy = float(stride_xy[0]), float(stride_xy[1])
  dx = (
      jnp.pad(
          mesh_2d[0, :, :, 1:] - mesh_2d[0, :, :, :-1],
          ((0, 0), (0, 0), (0, 1)),
      )
      + sx
  )
  dy = (
      jnp.pad(
          mesh_2d[1, :, 1:, :] - mesh_2d[1, :, :-1, :],
          ((0, 0), (0, 1), (0, 0)),
      )
      + sy
  )
  bad = (
      (dx < min_frac * sx)
      | (dx > max_frac * sx)
      | (dy < min_frac * sy)
      | (dy > max_frac * sy)
  )
  # 3x3 binary dilation matching map_utils.mask_irregular_batch(dilation=1).
  bad_f = bad.astype(jnp.float32)
  bad_dil = (
      jax.lax.reduce_window(
          bad_f,
          0.0,
          jax.lax.max,
          (1, 3, 3),
          (1, 1, 1),
          'SAME',
      )
      > 0.5
  )
  return jnp.where(bad_dil[None, ...], jnp.nan, mesh_2d)


@functools.partial(
    jax.jit,
    static_argnames=('stride_xy', 'max_iters', 'mask_irreg'),
)
def _relax_mesh_z_block_linear_jit(
    flows_2: jax.Array,
    m0: jax.Array,
    k: jax.Array,
    k0: jax.Array,
    anchor_weight: jax.Array,
    tol: jax.Array,
    min_frac: jax.Array,
    max_frac: jax.Array,
    *,
    stride_xy: tuple[float, float],
    max_iters: int,
    mask_irreg: bool,
) -> tuple[jax.Array, jax.Array]:
  """Fused `jax.lax.scan` Z-block linear PCG alignment (zero host syncs)."""
  # Transpose flows [2, Z-1, H, W] -> [Z-1, 2, 1, H, W] for lax.scan.
  flows_seq = jnp.transpose(flows_2[:, 1:, :, :], (1, 0, 2, 3))[
      :, :, None, :, :
  ]

  def _step(carry, f_z):
    prev_sol, prev_ref = carry
    ref_z = _compose_flow_2d_jax(f_z, prev_ref, stride_xy)
    has_ref = jnp.any(jnp.isfinite(ref_z))

    def _solve_fn(_):
      x_init = jnp.where(jnp.isfinite(prev_sol), prev_sol, 0.0)
      m_z, n_it, _ = _solve_mesh_linear_2d_jit(
          x_init,
          ref_z,
          k,
          k0,
          anchor_weight,
          tol,
          stride_xy=stride_xy,
          max_iters=max_iters,
      )
      if mask_irreg:
        next_ref = _mask_irregular_2d_jax(m_z, stride_xy, min_frac, max_frac)  # pyrefly: ignore[bad-argument-type]
      else:
        next_ref = m_z
      return m_z, next_ref, n_it

    def _skip_fn(_):
      return prev_sol, prev_ref, jnp.asarray(0, dtype=jnp.int32)

    m_z, next_ref, n_it = jax.lax.cond(has_ref, _solve_fn, _skip_fn, None)
    return (m_z, next_ref), (m_z[:, 0, :, :], n_it)

  _, (solved_rest, iters_seq) = jax.lax.scan(_step, (m0, m0), flows_seq)
  # solved_rest: [Z-1, 2, H, W] -> [2, Z-1, H, W].
  solved_all = jnp.concatenate(
      [m0, jnp.transpose(solved_rest, (1, 0, 2, 3))], axis=1
  )
  return solved_all, jnp.mean(iters_seq.astype(jnp.float32))


def relax_mesh_z_block(
    flows: np.ndarray | jax.Array,
    config: IntegrationConfig,
    *,
    init_mesh: np.ndarray | jax.Array | None = None,
    solver: str = 'linear',
    tol: float = 1e-4,
    max_iters: int = 500,
    polish_fire_iters: int = 0,
    mesh_min_frac: float | None = None,
    mesh_max_frac: float | None = None,
    return_jax_array: bool = False,
) -> tuple[Any, dict[str, float]]:
  """Aligns an entire Z-block `[2, Z, H, W]` sequentially in device memory.

  Composes each section's flow field with the previous solved section mesh on
  device via `_compose_flow_2d_jax` (setting out-of-bounds queries to `NaN`)
  and relaxes via `solve_mesh_linear`, `relax_mesh_multiscale`, or
  `relax_mesh`. Single-Z `solver='linear'` blocks with `polish_fire_iters=0`
  run inside a single `jax.lax.scan` kernel with zero per-section host
  round-trips; multi-Z (`flows.shape[0] == 3`), FIRE-polish, `'multiscale'`,
  and `'fire'` paths iterate per section in Python while keeping meshes on
  device. Sections whose composed reference mesh has no finite entries skip
  relaxation and carry forward the previous section's mesh and reference.

  Args:
    flows: `[2, Z, H, W]` (single-Z `delta_z=1`) or `[3, Z, H, W]` (multi-Z with
      channel 2 storing integer `delta_z >= 1`) relative flow fields from
      section `z` to `z - delta_z`
    config: `IntegrationConfig` for section relaxation
    init_mesh: optional `[2, 1, H, W]` or `[2, H, W]` initial mesh for section
      `z=0`; defaults to zeros
    solver: `'linear'` (stencil Jacobi-PCG), `'multiscale'` (multigrid FIRE), or
      `'fire'` (single-scale FIRE)
    tol: relative residual tolerance for `solver='linear'`
    max_iters: max PCG iterations for `solver='linear'`
    polish_fire_iters: optional FIRE polish steps after linear solve
    mesh_min_frac: optional lower distortion ratio for irregular node masking
    mesh_max_frac: optional upper distortion ratio (defaults to `2 - min_frac`)
    return_jax_array: when True, returns a device `jax.Array` without
      transferring the final solved mesh to host (avoiding all D2H syncs on the
      fused single-Z `solver='linear'` path; fallback paths still perform
      per-section scalar/metadata syncs)

  Returns:
    `(meshes, stats)` where `meshes` has shape `[2, Z, H, W]` float32 and
    `stats` contains `'num_sections'`, `'mean_fire_steps'`, and (except on the
    fused single-Z linear `return_jax_array=True` fast path, where it is
    omitted to avoid a device-to-host sync) `'mean_cg_iters'`.
  """
  if solver not in ('linear', 'multiscale', 'fire'):
    raise ValueError(
        f'Unknown solver {solver!r}. Expected "linear", "multiscale", or'
        ' "fire".'
    )
  flows_dev = jnp.asarray(flows, dtype=jnp.float32)
  if flows_dev.ndim != 4 or flows_dev.shape[0] not in (2, 3):
    raise ValueError(
        f'Expected [2 or 3, Z, H, W] flows, got shape {flows_dev.shape}.'
    )
  n_z, hm, wm = flows_dev.shape[1], flows_dev.shape[2], flows_dev.shape[3]
  if n_z == 0 or hm == 0 or wm == 0:
    empty_out = (
        jnp.zeros((2, n_z, hm, wm), dtype=jnp.float32)
        if return_jax_array
        else np.zeros((2, n_z, hm, wm), dtype=np.float32)
    )
    return empty_out, {
        'num_sections': float(n_z),
        'mean_cg_iters': 0.0,
        'mean_fire_steps': 0.0,
    }
  stride_xy = (float(config.stride[0]), float(config.stride[1]))

  if init_mesh is None:
    m0 = jnp.zeros((2, 1, hm, wm), dtype=jnp.float32)
  else:
    m0 = jnp.asarray(init_mesh, dtype=jnp.float32)
    if m0.ndim == 3:
      m0 = m0[:, None, :, :]

  has_dz = flows_dev.shape[0] == 3
  eff_max_frac = (
      (2.0 - mesh_min_frac)
      if (mesh_min_frac is not None and mesh_max_frac is None)
      else mesh_max_frac
  )

  # Fused single-kernel lax.scan fast path for single-Z linear PCG blocks.
  if solver == 'linear' and not has_dz and polish_fire_iters <= 0 and n_z >= 2:
    anchor_w = max(1e-5 * min(float(config.k), float(config.k0)), 1e-8)
    mask_irreg = mesh_min_frac is not None and eff_max_frac is not None
    out_dev, mean_it_dev = _relax_mesh_z_block_linear_jit(
        flows_dev,
        m0,
        jnp.asarray(float(config.k), dtype=jnp.float32),
        jnp.asarray(float(config.k0), dtype=jnp.float32),
        jnp.asarray(float(anchor_w), dtype=jnp.float32),
        jnp.asarray(float(tol), dtype=jnp.float32),
        jnp.asarray(float(mesh_min_frac or 0.0), dtype=jnp.float32),
        jnp.asarray(float(eff_max_frac or 2.0), dtype=jnp.float32),
        stride_xy=stride_xy,
        max_iters=int(max_iters),
        mask_irreg=mask_irreg,
    )
    if return_jax_array:
      return out_dev, {
          'num_sections': float(n_z),
          'mean_fire_steps': 0.0,
      }
    out_np, mean_it = jax.device_get((out_dev, mean_it_dev))
    return np.asarray(out_np, dtype=np.float32), {
        'num_sections': float(n_z),
        'mean_cg_iters': float(mean_it),
        'mean_fire_steps': 0.0,
    }

  solved_sections: list[jax.Array] = [m0]
  ref_sections: list[jax.Array] = [m0]

  total_cg_iters = 0.0
  total_fire_steps = 0.0
  for z in range(1, n_z):
    f_z = flows_dev[:2, z : z + 1, :, :]
    if not has_dz:
      ref_z = _compose_flow_2d_jax(f_z, ref_sections[z - 1], stride_xy)
    else:
      dz_map = flows_dev[2, z : z + 1, :, :]
      # Compose across distinct integer delta_z values present in this section.
      dz_vals = np.unique(np.asarray(dz_map))
      dz_ints = sorted(
          {int(d) for d in dz_vals if np.isfinite(d) and 1 <= int(d) <= z}
      )
      ref_z = jnp.full((2, 1, hm, wm), jnp.nan, dtype=jnp.float32)
      for dz in dz_ints:
        mask_dz = dz_map == float(dz)
        f_sub = jnp.where(mask_dz[None, ...], f_z, jnp.nan)
        comp = _compose_flow_2d_jax(f_sub, ref_sections[z - dz], stride_xy)
        ref_z = jnp.where(mask_dz[None, ...], comp, ref_z)

    if not bool(jnp.any(jnp.isfinite(ref_z))):
      solved_sections.append(solved_sections[z - 1])
      ref_sections.append(ref_sections[z - 1])
      continue

    # Warm-start from previous section's solved mesh.
    prev_m = solved_sections[z - 1]
    x_init = jnp.where(jnp.isfinite(prev_m), prev_m, 0.0)
    if solver == 'linear':
      m_z, st_z = solve_mesh_linear(
          x_init,
          ref_z,
          config,
          tol=tol,
          max_iters=max_iters,
          polish_fire_iters=polish_fire_iters,
      )
      total_cg_iters += st_z['cg_iters']
      total_fire_steps += st_z['fire_steps']
    elif solver == 'multiscale':
      m_z, _, steps_z = relax_mesh_multiscale(x_init, ref_z, config)
      total_fire_steps += float(steps_z)
    else:
      m_z, _, steps_z = relax_mesh(x_init, ref_z, config)
      total_fire_steps += float(steps_z)

    solved_sections.append(m_z)
    if mesh_min_frac is not None and eff_max_frac is not None:
      ref_sections.append(
          _mask_irregular_2d_jax(m_z, stride_xy, mesh_min_frac, eff_max_frac)
      )
    else:
      ref_sections.append(m_z)

  out_dev = jnp.concatenate(solved_sections, axis=1)
  stats = {
      'num_sections': float(n_z),
      'mean_cg_iters': total_cg_iters / max(n_z - 1, 1),
      'mean_fire_steps': total_fire_steps / max(n_z - 1, 1),
  }
  if return_jax_array:
    return out_dev, stats
  out_np = np.asarray(jax.device_get(out_dev), dtype=np.float32)
  return out_np, stats
