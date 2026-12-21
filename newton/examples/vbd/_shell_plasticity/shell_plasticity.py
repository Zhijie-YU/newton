# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Manage state-local shell history and supply elastic references to VBD."""

from collections.abc import Sequence
from typing import Any

import numpy as np
import warp as wp

import newton
from newton.solvers.experimental.coupled import ModelView

from . import bending, membrane


def _threshold(name: str, value: float | Sequence[float] | np.ndarray) -> float | np.ndarray:
    values = np.asarray(value, dtype=np.float32)
    if values.ndim == 0:
        return float(values)
    if values.ndim != 1:
        raise ValueError(f"{name} must be a scalar or a one-dimensional array.")
    return values


def _worlds(indices, particle_world, active):
    # Ignore missing opposite vertices and let global anchors defer to local vertices.
    corners = indices.numpy()
    worlds = particle_world.numpy()[np.maximum(corners, 0)]
    worlds[corners < 0] = -1
    owner = worlds.max(axis=1)
    mixed = ((worlds >= 0) & (worlds != owner[:, None])).any(axis=1)
    if np.any(mixed & active):
        raise ValueError("A plastic shell element spans multiple local worlds.")
    return wp.array(owner, dtype=int, device=indices.device)


@wp.kernel(enable_backward=False)
def _reset_history(worlds: wp.array[int], mask: wp.array[wp.bool], history: wp.array[Any], initial: Any):
    i = wp.tid()
    world = worlds[i]
    if not mask or mask[world if world >= 0 else mask.shape[0] - 1]:
        history[i] = initial


class ShellPlasticity:
    """Apply plasticity around each accepted VBD substep on a complete shell mesh.

    Register before building geometry. Configure a ModelView before constructing VBD.
    Call prepare(state_in) before step and update(state_in, state_out) before swapping.
    Pair solver.reset with reset on the same state, mask and flags.

    Thresholds are fixed at construction. All-infinite thresholds disable a mode,
    passing its history through without applying it. Rebuild after material edits.
    Use a separate instance and view for each concurrent solve. The projection
    kernels do not support automatic differentiation. Keep dihedral motion away
    from the +/- pi cut since the stock VBD bending force uses an unwrapped error.
    """

    @staticmethod
    def register_custom_attributes(builder: newton.ModelBuilder):
        """Register shell material parameters and their per-state histories.

        Supply vbd:tri_membrane_yield_strain (norm of the principal log strains)
        and optional vbd:tri_membrane_plastic_stretch_bounds (cumulative principal
        stretches) on triangles. Supply vbd:edge_bending_yield_angle [rad] on edges.
        Use **ShellPlasticity.material(...) to supply these attributes to add_cloth_mesh.
        """
        freq = newton.Model.AttributeFrequency
        dest = newton.Model.AttributeAssignment
        for name, frequency, assignment, dtype, default in (
            ("tri_membrane_yield_strain", freq.TRIANGLE, dest.MODEL, wp.float32, np.inf),
            ("tri_membrane_plastic_stretch_bounds", freq.TRIANGLE, dest.MODEL, wp.vec2, wp.vec2(0.0, np.inf)),
            ("edge_bending_yield_angle", freq.EDGE, dest.MODEL, wp.float32, np.inf),
            ("tri_membrane_plastic_metric", freq.TRIANGLE, dest.STATE, wp.vec3, membrane.METRIC_IDENTITY),
            ("edge_plastic_angle", freq.EDGE, dest.STATE, wp.float32, 0.0),
        ):
            builder.add_custom_attribute(
                newton.ModelBuilder.CustomAttribute(
                    name=name, namespace="vbd", frequency=frequency, assignment=assignment, dtype=dtype, default=default
                )
            )

    @staticmethod
    def material(
        *,
        membrane_yield_strain: float | Sequence[float] | np.ndarray | None = None,
        bending_yield_angle: float | Sequence[float] | np.ndarray | None = None,
        membrane_plastic_stretch_bounds: Sequence[float] | Sequence[Sequence[float]] | np.ndarray | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Build keyword arguments for a cloth mesh or grid after registering the builder.

        Omitted thresholds use the registered default (+inf), disabling that mode.
        Zero is a valid yield threshold. ModelBuilder checks element counts for each
        mesh independently. ShellPlasticity(model) validates the material values.

        Args:
            membrane_yield_strain: Yield threshold for the norm of principal log strains.
                Supply a scalar or one value per triangle in mesh order.
            bending_yield_angle: Yield angle in radians. Supply a scalar or one value per
                edge in builder order, including boundary edges whose values are ignored.
            membrane_plastic_stretch_bounds: Cumulative plastic stretch limits containing 1.
                Supply a single (lower, upper) pair or an array of shape (num_triangles, 2).
                Defaults to (0, +inf).

        Returns:
            Custom attribute dictionaries to unpack with ** in add_cloth_mesh or add_cloth_grid.
        """
        triangles = {}
        if membrane_yield_strain is not None:
            triangles["vbd:tri_membrane_yield_strain"] = _threshold("membrane_yield_strain", membrane_yield_strain)
        if membrane_plastic_stretch_bounds is not None:
            bounds = np.asarray(membrane_plastic_stretch_bounds, dtype=np.float32)
            # ModelBuilder broadcasts a Warp vector and assigns array rows element by element.
            if bounds.shape == (2,):
                bounds = wp.vec2(*bounds)
            elif bounds.ndim != 2 or bounds.shape[1] != 2:
                raise ValueError("membrane_plastic_stretch_bounds must have shape (2,) or (num_triangles, 2).")
            triangles["vbd:tri_membrane_plastic_stretch_bounds"] = bounds

        kwargs = {}
        if triangles:
            kwargs["custom_attributes_triangles"] = triangles
        if bending_yield_angle is not None:
            kwargs["custom_attributes_edges"] = {
                "vbd:edge_bending_yield_angle": _threshold("bending_yield_angle", bending_yield_angle)
            }
        return kwargs

    def __init__(self, model: newton.Model):
        self.model = model
        attrs = getattr(model, "vbd", None)
        if not hasattr(attrs, "tri_membrane_yield_strain"):
            raise ValueError("Call ShellPlasticity.register_custom_attributes(builder) before building the shell.")

        # The presence of each reference buffer is the corresponding mode switch.
        self._poses = None
        self._angles = None
        strain = attrs.tri_membrane_yield_strain.numpy()
        angle = attrs.edge_bending_yield_angle.numpy() if model.edge_count else np.empty(0)
        if not np.all(strain >= 0.0) or not np.all(angle >= 0.0):
            raise ValueError("Yield strains and angles must be nonnegative or +inf.")
        bounds = attrs.tri_membrane_plastic_stretch_bounds
        lo, hi = bounds.numpy().T
        if not np.all((lo >= 0.0) & (lo <= 1.0) & (hi >= 1.0)):
            raise ValueError("Plastic stretch bounds must be nonnegative and contain unit stretch.")
        active = np.isfinite(strain)
        if active.any():
            stiffness = model.tri_materials.numpy()[active, :2]
            bulk = stiffness.sum(axis=1)
            if not np.all(np.isfinite(stiffness) & (stiffness >= 0)) or not np.all(np.isfinite(bulk) & (bulk > 0)):
                raise ValueError(
                    "Membrane plasticity requires finite nonnegative stiffnesses and positive bulk stiffness."
                )
            self._triangle_world = _worlds(model.tri_indices, model.particle_world, active)
            self._strain = wp.clone(attrs.tri_membrane_yield_strain)
            self._bounds = wp.clone(bounds)
            self._poses = wp.clone(model.tri_poses)
            self._status = wp.empty(model.tri_count, dtype=int, device=model.device)
        if np.isfinite(angle).any():
            interior = (model.edge_indices.numpy()[:, :2] >= 0).all(axis=1)
            self._edge_world = _worlds(model.edge_indices, model.particle_world, interior)
            self._yield_angle = wp.clone(attrs.edge_bending_yield_angle)
            self._angles = wp.clone(model.edge_rest_angle)

    def configure_view(self, view: ModelView):
        """Bind private reference arrays to a full view with the parent mesh ordering."""
        m = self.model
        if view.parent is not m or view.particle_count != m.particle_count:
            raise ValueError("Shell plasticity requires the original model and all its particles.")
        for name in ("tri_indices", "edge_indices"):
            local, original = getattr(view, name), getattr(m, name)
            if local is not original and (
                local is None or original is None or not np.array_equal(local.numpy(), original.numpy())
            ):
                raise ValueError(f"Shell plasticity requires unchanged {name}.")
        if self._poses is not None:
            view.tri_poses = self._poses
        if self._angles is not None:
            view.edge_rest_angle = self._angles

    def prepare(self, state_in: newton.State):
        """Freeze both references for all iterations of the next elastic solve."""
        m = self.model
        history = state_in.vbd
        if self._poses is not None:
            wp.launch(
                membrane.prepare_reference,
                dim=m.tri_count,
                inputs=[m.tri_poses, self._strain, history.tri_membrane_plastic_metric],
                outputs=[self._poses, self._status],
                device=m.device,
            )
        if self._angles is not None:
            wp.launch(
                bending.prepare_bending_rest_angles,
                dim=m.edge_count,
                inputs=[m.edge_rest_angle, history.edge_plastic_angle],
                outputs=[self._angles],
                device=m.device,
            )

    def update(self, state_in: newton.State, state_out: newton.State):
        """Commit each history once using the same solved positions, allowing aliasing."""
        m = self.model
        src, dst = state_in.vbd, state_out.vbd
        if self._poses is not None:
            wp.launch(
                membrane.update_metric,
                dim=m.tri_count,
                inputs=[
                    state_out.particle_q,
                    m.tri_indices,
                    m.tri_materials,
                    m.tri_poses,
                    self._poses,
                    self._strain,
                    self._bounds,
                    src.tri_membrane_plastic_metric,
                ],
                outputs=[dst.tri_membrane_plastic_metric, self._status],
                device=m.device,
            )
        elif m.tri_count and state_in is not state_out:
            wp.copy(dst.tri_membrane_plastic_metric, src.tri_membrane_plastic_metric)
        if self._angles is not None:
            wp.launch(
                bending.update_bending_plasticity,
                dim=m.edge_count,
                inputs=[
                    state_out.particle_q,
                    m.edge_indices,
                    m.edge_bending_properties,
                    self._yield_angle,
                    self._angles,
                    src.edge_plastic_angle,
                ],
                outputs=[dst.edge_plastic_angle],
                device=m.device,
            )
        elif m.edge_count and state_in is not state_out:
            wp.copy(dst.edge_plastic_angle, src.edge_plastic_angle)

    def reset(
        self, state: newton.State, *, world_mask: wp.array | None = None, flags: newton.StateFlags | int | None = None
    ):
        """Clear active histories on position reset. The last mask entry selects global elements."""
        if flags is not None and not flags & newton.StateFlags.PARTICLE_Q:
            return
        m = self.model
        if world_mask is not None and (
            world_mask.shape != (m.world_count + 1,) or world_mask.dtype != wp.bool or world_mask.device != m.device
        ):
            raise ValueError("Expected a boolean world mask on the model device with world_count + 1 entries.")
        if self._poses is not None:
            wp.launch(
                _reset_history,
                dim=m.tri_count,
                inputs=[
                    self._triangle_world,
                    world_mask,
                    state.vbd.tri_membrane_plastic_metric,
                    membrane.METRIC_IDENTITY,
                ],
                device=m.device,
            )
        if self._angles is not None:
            wp.launch(
                _reset_history,
                dim=m.edge_count,
                inputs=[self._edge_world, world_mask, state.vbd.edge_plastic_angle, 0.0],
                device=m.device,
            )
