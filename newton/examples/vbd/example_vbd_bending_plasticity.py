# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Compare elastic springback and bending plasticity after folding two sheets.

The top half of each 8 x 12 grid is clamped. The lower half rotates through
1.35 rad, holds, then moves freely. The blue sheet is elastic. The orange
sheet yields at a hinge angle of 0.28 rad. Dashed lines mark the initial
positions of the free edges.

Success criteria:
- Both lower panels reach and hold the prescribed fold angle.
- The blue panel unfolds and the orange panel retains a 1.07 rad fold.

Runs:
- `python -m newton.examples vbd_bending_plasticity`
"""

import math

import numpy as np
import warp as wp

import newton
import newton.examples
from newton.examples.vbd._shell_plasticity import ShellPlasticity
from newton.solvers.experimental.coupled import ModelView


@wp.kernel
def _fold(
    rest: wp.array[wp.vec3],
    flags: wp.array[int],
    angle_range: wp.array[wp.vec2],
    fraction: float,
    pivot: float,
    normal: wp.vec3,
    damping: float,
    targets: wp.array[wp.vec3],
    velocities: wp.array[wp.vec3],
):
    i = wp.tid()
    velocities[i] *= damping
    if flags[i] & int(newton.ParticleFlags.KINEMATIC):
        # Interpolate the command between frames to avoid velocity jumps.
        angle = wp.lerp(angle_range[0][0], angle_range[0][1], fraction)
        p = rest[i]
        radius = pivot - p[2]
        targets[i] = p + normal * (radius * wp.sin(angle)) + wp.vec3(0.0, 0.0, radius * (1.0 - wp.cos(angle)))


class Example:
    COLORS = ((0.08, 0.47, 0.96), (1.0, 0.34, 0.055))
    CENTERS = (-0.65, 0.65)
    RAMP = 60
    RELEASE = 84
    END = RELEASE + 120
    COLS = 8
    ROWS = 12
    LENGTH = 1.5
    BOTTOM = 0.95
    YAW = math.radians(40.0)
    FIXED_ROW = ROWS // 2
    YIELD = 0.28  # Hinge angle [rad].
    PEAK = 1.35  # Fold angle [rad].
    DT = 1.0 / 90.0
    SUBSTEPS = 4
    DRAG = 14.0  # Mass-proportional damping rate [1/s].

    def __init__(self, viewer, args):
        self.viewer = viewer
        self.stride = self.COLS + 1
        self.pivot = self.BOTTOM + 0.5 * self.LENGTH
        self.normal = wp.vec3(math.sin(self.YAW), -math.cos(self.YAW), 0.0)
        self.model = self._build_model()
        # Only VBD sees the updated reference geometry through this view.
        self.plasticity = ShellPlasticity(self.model)
        view = ModelView(self.model, "vbd")
        self.plasticity.configure_view(view)
        self.solver = newton.solvers.SolverVBD(view, iterations=16)
        self.state_0, self.state_1 = self.model.state(), self.model.state()
        self.control = self.model.control()
        self.angle_range = wp.zeros(1, dtype=wp.vec2, device=self.model.device)
        # An even substep count lets the graph reuse the original input buffer.
        self.graph = None
        if self.model.device.is_cuda:
            with wp.ScopedCapture(device=self.model.device) as capture:
                self.simulate()
            self.graph = capture.graph
        self.viewer.set_model(self.model)
        # Look slightly down across the crease so both faces stay visible.
        self.viewer.set_camera(pos=wp.vec3(0.23, -9.66, 4.29), pitch=-15.0, yaw=90.0)
        if hasattr(self.viewer, "camera"):
            camera = self.viewer.camera
            camera.fov = max(12.0, 17.5 * camera.height / camera.width)
        self._init_guides()
        self.frame = 0
        self.angle = 0.0

    def _build_model(self):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        ShellPlasticity.register_custom_attributes(builder)
        self.grips = []
        self.hems = []
        vertices = [
            (x, 0.0, z) for z in np.linspace(0, self.LENGTH, self.ROWS + 1) for x in np.linspace(-0.5, 0.5, self.stride)
        ]
        indices = []
        # Alternate diagonals to preserve reflection symmetry about the centerline.
        for row in range(self.ROWS):
            for col in range(self.COLS):
                a = row * self.stride + col
                b, c, d = a + 1, a + self.stride + 1, a + self.stride
                if (row + col) % 2:
                    indices.extend((a, b, c, a, c, d))
                else:
                    indices.extend((a, b, d, b, c, d))
        checker = np.repeat(np.indices((self.ROWS, self.COLS)).sum(axis=0).ravel() % 2, 2)
        for center, color, threshold in zip(self.CENTERS, self.COLORS, (math.inf, self.YIELD), strict=True):
            start = builder.particle_count
            palette = np.array((0.68, 1.0), dtype=np.float32)[:, None] * np.asarray(color, dtype=np.float32)
            builder.add_cloth_mesh(
                pos=(center, 0.0, self.BOTTOM),
                rot=wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), self.YAW),
                scale=1.0,
                vel=(0.0, 0.0, 0.0),
                vertices=vertices,
                indices=indices,
                density=0.6,
                color=palette[checker],
                tri_ke=2000.0,
                tri_ka=2000.0,
                tri_kd=0.03,
                edge_ke=40.0,
                edge_kd=0.08,
                **ShellPlasticity.material(bending_yield_angle=threshold),
            )
            # Clamp the upper half, including the crease. Drive the lower half until release.
            fixed = start + self.FIXED_ROW * self.stride
            for i in range(fixed, builder.particle_count):
                builder.particle_mass[i] = 0.0
                builder.particle_flags[i] &= ~int(newton.ParticleFlags.ACTIVE)
            grip = slice(start, start + self.FIXED_ROW * self.stride)
            self.grips.append(grip)
            self.hems.append(slice(start, start + self.stride))
            for i in range(grip.start, grip.stop):
                builder.particle_flags[i] |= int(newton.ParticleFlags.KINEMATIC)

        builder.color(include_bending=True)
        return builder.finalize()

    def _init_guides(self):
        # Mark the initial free edge and the last fixed row of both sheets.
        rest = self.model.particle_q.numpy().reshape(2, self.ROWS + 1, self.stride, 3)
        fixed = rest[:, self.FIXED_ROW].copy()
        fixed[:, :, 1] -= 0.005
        self.fixed_lines = [wp.array(fixed[:, i], dtype=wp.vec3, device=self.model.device) for i in (0, -1)]
        ticks = np.linspace(0, 1, 41)[:, None, None]
        edge = (1.0 - ticks) * rest[:, 0, 0] + ticks * rest[:, 0, -1]
        edge[:, :, 1] -= 0.005
        self.rest_lines = [
            wp.array(edge[start:-1:2].reshape(-1, 3), dtype=wp.vec3, device=self.model.device) for start in (0, 1)
        ]

    @classmethod
    def create_parser(cls):
        parser = newton.examples.create_parser()
        parser.set_defaults(num_frames=cls.END, render_fps=30)
        return parser

    def simulate(self):
        dt = self.DT / self.SUBSTEPS
        for substep in range(self.SUBSTEPS):
            wp.launch(
                _fold,
                dim=self.model.particle_count,
                inputs=[
                    self.model.particle_q,
                    self.model.particle_flags,
                    self.angle_range,
                    (substep + 1) / self.SUBSTEPS,
                    self.pivot,
                    self.normal,
                    math.exp(-self.DRAG * dt),
                ],
                outputs=[self.control.particle_target_q, self.state_0.particle_qd],
                device=self.model.device,
            )
            self.plasticity.prepare(self.state_0)
            self.solver.step(self.state_0, self.state_1, self.control, None, dt)
            self.plasticity.update(self.state_0, self.state_1)
            self.state_0, self.state_1 = self.state_1, self.state_0

    def step(self):
        if self.frame >= self.END:
            return
        self.frame += 1
        if self.frame <= self.RAMP:
            t = self.frame / self.RAMP
            angle = self.PEAK * t * t * (3.0 - 2.0 * t)
            self.angle_range.fill_(wp.vec2(self.angle, angle))
            self.angle = angle
        elif self.frame == self.RAMP + 1:
            self.angle_range.fill_(wp.vec2(self.PEAK, self.PEAK))
        elif self.frame == self.RELEASE + 1:
            for grip in self.grips:
                self.model.particle_flags[grip].fill_(int(newton.ParticleFlags.ACTIVE))
        if self.graph is not None:
            wp.capture_launch(self.graph)
        else:
            self.simulate()

    def replay(self):
        self.solver.reset(self.state_0)
        self.plasticity.reset(self.state_0)
        for grip in self.grips:
            self.model.particle_flags[grip].fill_(int(newton.ParticleFlags.ACTIVE | newton.ParticleFlags.KINEMATIC))
        self.frame = 0
        self.angle = 0.0

    def render(self):
        self.viewer.begin_frame(self.frame * self.DT)
        self.viewer.log_state(self.state_0)
        self.viewer.log_lines("Original edge", *self.rest_lines, (0.82, 0.87, 0.95))
        self.viewer.log_lines("Clamp", *self.fixed_lines, (0.94, 0.94, 0.94))
        for i, hem in enumerate(self.hems):
            edge = self.state_0.particle_q[hem]
            self.viewer.log_lines(f"Free edge {i}", edge[:-1], edge[1:], (1.0, 0.9, 0.47))
        self.viewer.end_frame()

    def fold_angles(self):
        q = self.state_0.particle_q.numpy().reshape(2, self.ROWS + 1, self.stride, 3)
        arm = (q[:, 0] - q[:, self.FIXED_ROW]).mean(axis=1)
        return np.arctan2(arm @ np.asarray(self.normal), -arm[:, 2])

    def gui(self, ui):
        if self.frame <= self.RAMP:
            phase = "Loading"
        elif self.frame <= self.RELEASE:
            phase = "Holding"
        elif self.frame < self.END:
            phase = "Unloading"
        else:
            phase = "After release"
        values = self.fold_angles()
        ui.text(f"{phase}   |   Fold angle")
        ui.text(f"Left   Elastic      {values[0]:.4f} rad")
        ui.text(f"Right  Plastic      {values[1]:.4f} rad")
        ui.text("Dashed line shows the original free edge")
        if ui.button("Replay loading cycle"):
            self.replay()

    def test_post_step(self):
        """Verify both specimens reach and hold the common target."""
        if self.frame in (self.RAMP, self.RELEASE):
            np.testing.assert_allclose(self.fold_angles(), self.PEAK, rtol=1e-5, atol=2e-6)

    def test_final(self):
        """Check free springback and the permanent change in hinge angles."""
        q = self.state_0.particle_q.numpy().reshape(2, self.ROWS + 1, self.stride, 3)
        rest = self.model.particle_q.numpy().reshape(q.shape)
        np.testing.assert_allclose(q[:, self.FIXED_ROW :], rest[:, self.FIXED_ROW :], atol=1e-6)
        flags = self.model.particle_flags.numpy()
        for grip in self.grips:
            np.testing.assert_array_equal(flags[grip], int(newton.ParticleFlags.ACTIVE))
        if not np.all(np.linalg.norm(self.state_0.particle_qd.numpy(), axis=1) < 0.005):
            raise ValueError("The free panels must settle after release.")
        values = self.fold_angles()
        np.testing.assert_allclose(values, (0.0, self.PEAK - self.YIELD), atol=0.03)
        angles = self.state_0.vbd.edge_plastic_angle.numpy().reshape(2, -1)
        np.testing.assert_array_equal(angles[0], 0)
        np.testing.assert_allclose(np.max(np.abs(angles[1])), self.PEAK - self.YIELD, atol=1e-4)


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    newton.examples.run(Example(viewer, args), args)
