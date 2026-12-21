# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Compare permanent dents in four VBD sheets with identical clamped rims.

Each world presses the center of a 300 mm square down by 100 mm, holds it,
then releases it without gravity. The back row shows elastic (blue) and
membrane-only (orange) sheets. The front row shows bending-only (green)
and combined (purple) sheets. The dark lines trace the center cross sections.
Replay any sheet independently.

Success criteria:
- All centers reach the same depth while the rims stay fixed.
- The blue sheet recovers and each plastic sheet retains a dent after springback.
- The combined sheet retains at least 30 mm more depth than the membrane-only sheet.
- Only the enabled modes accumulate plastic history.

Runs:
- `python -m newton.examples vbd_shell_plasticity`
"""

import math

import numpy as np
import warp as wp

import newton
import newton.examples
from newton.examples.vbd._shell_plasticity import ShellPlasticity
from newton.solvers.experimental.coupled import ModelView


# Each world has its own clock so resetting one sheet leaves the other three running.
@wp.kernel
def _drive_centers(
    centers: wp.array[int],
    rest: wp.array[wp.vec3],
    ramp: int,
    hold: int,
    depth: float,
    steps: wp.array[int],
    flags: wp.array[int],
    targets: wp.array[wp.vec3],
):
    world = wp.tid()
    i = centers[world]
    step = steps[world] + 1
    steps[world] = step
    if step <= ramp + hold:
        t = wp.min(float(step) / float(ramp), 1.0)
        targets[i] = rest[i] - wp.vec3(0.0, 0.0, depth * t * t * (3.0 - 2.0 * t))
        flags[i] = int(newton.ParticleFlags.ACTIVE) | int(newton.ParticleFlags.KINEMATIC)
    elif step == ramp + hold + 1:
        flags[i] = int(newton.ParticleFlags.ACTIVE)


@wp.kernel
def _profiles(
    centers: wp.array[int],
    positions: wp.array[wp.vec3],
    offsets: wp.array[wp.vec3],
    cells: int,
    starts: wp.array[wp.vec3],
    ends: wp.array[wp.vec3],
):
    world, cell = wp.tid()
    i = centers[world] - cells // 2 + cell
    line = world * cells + cell
    # Lift the profile just above the surface to avoid z-fighting.
    offset = offsets[world] + wp.vec3(0.0, 0.0, 0.002)
    starts[line] = positions[i] + offset
    ends[line] = positions[i + 1] + offset


def _sheet(size):
    axis = np.linspace(-0.15, 0.15, size)
    vertices = [(x, y, 0.0) for y in axis for x in axis]
    indices, rim = [], []
    for j in range(size):
        for i in range(size):
            a = j * size + i
            if i in (0, size - 1) or j in (0, size - 1):
                rim.append(a)
            if i == size - 1 or j == size - 1:
                continue
            # Alternating diagonals preserve mirror symmetry across both centerlines.
            b, c, d = a + 1, a + size + 1, a + size
            if (i + j) % 2:
                indices.extend((a, b, d, b, c, d))
            else:
                indices.extend((a, b, c, a, c, d))
    return vertices, indices, rim


class Example:
    SIZE = 9
    DEPTH = 0.10
    SUBSTEPS = 4
    RAMP = 30 * SUBSTEPS
    HOLD = 10 * SUBSTEPS
    MATERIALS = (
        ("Elastic", (0.12, 0.48, 0.92), math.inf, math.inf),
        ("Membrane", (0.98, 0.38, 0.08), 0.025, math.inf),
        ("Bending", (0.08, 0.68, 0.43), math.inf, 0.15),
        ("Combined", (0.59, 0.25, 0.86), 0.025, 0.15),
    )

    def __init__(self, viewer, args):
        self.viewer = viewer
        self.frame_dt = 1.0 / 60.0
        self.sim_time = 0.0
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        ShellPlasticity.register_custom_attributes(builder)
        vertices, indices, self.rim = _sheet(self.SIZE)
        cells = self.SIZE - 1
        checker = np.repeat(np.indices((cells, cells)).sum(axis=0).ravel() % 2, 2)
        centers = []
        for name, color, strain, angle in self.MATERIALS:
            builder.begin_world(label=name)
            start = builder.particle_count
            palette = np.array([0.76, 1.0], dtype=np.float32)[:, None] * np.asarray(color, dtype=np.float32)
            builder.add_cloth_mesh(
                pos=(0.0, 0.0, 0.2),
                rot=wp.quat_identity(),
                scale=1.0,
                vel=(0.0, 0.0, 0.0),
                vertices=vertices,
                indices=indices,
                density=0.30,
                tri_ke=300.0,
                tri_ka=300.0,
                tri_kd=0.10,
                # Elastic bending helps the membrane-only sheet spring back after release.
                edge_ke=1.25,
                edge_kd=0.02,
                color=palette[checker],
                **ShellPlasticity.material(membrane_yield_strain=strain, bending_yield_angle=angle),
            )
            for i in self.rim:
                builder.particle_mass[start + i] = 0.0
            center = start + len(vertices) // 2
            centers.append(center)
            builder.particle_flags[center] |= int(newton.ParticleFlags.KINEMATIC)
            builder.end_world()
        builder.color(include_bending=True)
        self.model = builder.finalize()
        self.plasticity = ShellPlasticity(self.model)
        view = ModelView(self.model, "vbd")
        self.plasticity.configure_view(view)
        self.solver = newton.solvers.SolverVBD(view, iterations=16)
        self.state_0, self.state_1 = self.model.state(), self.model.state()
        self.control = self.model.control()
        self.centers = wp.array(centers, dtype=int, device=self.model.device)
        self.steps = wp.zeros(len(centers), dtype=int, device=self.model.device)
        self.graph = None
        if self.model.device.is_cuda:
            with wp.ScopedCapture(device=self.model.device) as capture:
                self.simulate()
            self.graph = capture.graph

        self.viewer.set_model(self.model)
        self.viewer.set_world_offsets((0.35, -0.39, 0.0))
        self.profile_starts = wp.empty(len(centers) * cells, dtype=wp.vec3, device=self.model.device)
        self.profile_ends = wp.empty_like(self.profile_starts)
        # A longer viewing distance keeps the two rows at similar apparent sizes.
        self.viewer.set_camera(pos=wp.vec3(0.31, -2.01, 2.41), pitch=-48.0, yaw=98.8)
        if hasattr(self.viewer, "camera"):
            camera = self.viewer.camera
            camera.fov = max(12.6, 16.5 * camera.height / camera.width)

    def simulate(self):
        for _ in range(self.SUBSTEPS):
            wp.launch(
                _drive_centers,
                dim=self.model.world_count,
                inputs=[
                    self.centers,
                    self.model.particle_q,
                    self.RAMP,
                    self.HOLD,
                    self.DEPTH,
                    self.steps,
                    self.model.particle_flags,
                    self.control.particle_target_q,
                ],
                device=self.model.device,
            )
            self.plasticity.prepare(self.state_0)
            self.solver.step(self.state_0, self.state_1, self.control, None, self.frame_dt / self.SUBSTEPS)
            self.plasticity.update(self.state_0, self.state_1)
            self.state_0, self.state_1 = self.state_1, self.state_0

    def step(self):
        if self.graph is None:
            self.simulate()
        else:
            wp.capture_launch(self.graph)
        self.sim_time += self.frame_dt

    def replay(self, world):
        """Restart a single loading cycle from its original flat sheet."""
        mask = wp.array(np.arange(self.model.world_count + 1) == world, dtype=wp.bool, device=self.model.device)
        self.solver.reset(self.state_0, world_mask=mask)
        self.plasticity.reset(self.state_0, world_mask=mask)
        self.steps[world : world + 1].zero_()

    def gui(self, ui):
        ui.text(f"Center depth during a {1000 * self.DEPTH:.0f} mm press and release")
        depths = self.depths()
        for world, (name, *_) in enumerate(self.MATERIALS):
            if ui.button(f"Replay {name}"):
                self.replay(world)
            ui.same_line()
            ui.text(f"{1000 * depths[world]:.1f} mm")

    def depths(self):
        return 0.2 - self.state_0.particle_q.numpy().reshape(4, -1, 3)[:, self.SIZE**2 // 2, 2]

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        cells = self.SIZE - 1
        wp.launch(
            _profiles,
            dim=(self.model.world_count, cells),
            inputs=[self.centers, self.state_0.particle_q, self.viewer.world_offsets, cells],
            outputs=[self.profile_starts, self.profile_ends],
            device=self.model.device,
        )
        self.viewer.log_lines("Sheet profile", self.profile_starts, self.profile_ends, (0.04, 0.05, 0.08))
        self.viewer.end_frame()

    def test_post_step(self):
        """Check the commanded depth before the centers are released."""
        if self.steps.numpy()[0] == self.RAMP + self.HOLD:
            np.testing.assert_allclose(self.depths(), self.DEPTH, atol=1e-6)

    def test_final(self):
        """Check recovery, residual dents, and independent histories in the four worlds."""
        state = self.state_0
        q = state.particle_q.numpy().reshape(4, -1, 3)
        rest = self.model.particle_q.numpy().reshape(q.shape)
        np.testing.assert_allclose(q[:, self.rim], rest[:, self.rim], atol=1e-7)
        metrics = state.vbd.tri_membrane_plastic_metric.numpy().reshape(4, -1, 3)
        angles = state.vbd.edge_plastic_angle.numpy().reshape(4, -1)
        np.testing.assert_array_equal(
            np.max(np.abs(metrics - (1, 0, 1)), axis=(1, 2)) > 1e-5, [False, True, False, True]
        )
        np.testing.assert_array_equal(np.max(np.abs(angles), axis=1) > 1e-5, [False, False, True, True])
        if not np.all(np.linalg.norm(state.particle_qd.numpy(), axis=1) < 0.002):
            raise ValueError("The sheets must settle after release.")
        depths = self.depths()
        if not (abs(depths[0]) < 0.001 < depths[2] < depths[1] < depths[3] < self.DEPTH):
            raise ValueError(f"Expected elastic recovery and three residual dents, got {depths} m.")
        if depths[3] - depths[1] < 0.03:
            raise ValueError(f"Expected a visible difference between combined and membrane-only dents, got {depths} m.")


if __name__ == "__main__":
    parser = newton.examples.create_parser()
    parser.set_defaults(render_fps=20)
    viewer, args = newton.examples.init(parser)
    example = Example(viewer, args)
    newton.examples.run(example, args)
