# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Press four clamped sheets with spherical MuJoCo punches and compare recovery.

Each sliding punch descends, holds and retracts. VBD receives the punch motion
through a rigid proxy and returns contact forces to MuJoCo. The blue sheet is
elastic, orange yields in plane, green yields in bending and purple yields in
both modes. Reset any world independently to repeat its cycle.

Success criteria:
- All four sheets deflect under contact and their rims stay fixed.
- After retraction the elastic sheet recovers and the plastic sheets retain dents.
- Only the enabled modes accumulate plastic history.

Runs:
- `python -m newton.examples mujoco_vbd_shell_plasticity`
"""

import math

import numpy as np
import warp as wp
from newton.solvers.experimental.coupled import SolverCoupledProxy

import newton
import newton.examples
from newton.examples.vbd._shell_plasticity import ShellPlasticity


@wp.kernel
def _drive_punches(
    steps: wp.array[int],
    targets: wp.array[float],
    ramp: int,
    hold: int,
    stroke: float,
):
    world = wp.tid()
    step = wp.min(steps[world] + 1, 2 * ramp + hold)
    steps[world] = step
    t = float(wp.min(wp.min(step, ramp), 2 * ramp + hold - step)) / float(ramp)
    targets[world] = -stroke * t * t * (3.0 - 2.0 * t)


@wp.kernel
def _profiles(
    positions: wp.array[wp.vec3],
    offsets: wp.array[wp.vec3],
    cells: int,
    starts: wp.array[wp.vec3],
    ends: wp.array[wp.vec3],
):
    world, col = wp.tid()
    row_size = cells + 1
    i = (world * row_size + cells // 2) * row_size + col
    offset = offsets[world] + wp.vec3(0.0, 0.0, 0.001)
    starts[world * cells + col] = positions[i] + offset
    ends[world * cells + col] = positions[i + 1] + offset


class Example:
    MATERIALS = (
        ("Elastic", (0.12, 0.48, 0.92), math.inf, math.inf),
        ("Membrane", (0.98, 0.38, 0.08), 0.025, math.inf),
        ("Bending", (0.08, 0.68, 0.43), math.inf, 0.15),
        ("Combined", (0.59, 0.25, 0.86), 0.025, 0.15),
    )
    CELLS = 12
    HEIGHT = 0.20
    HOME = 0.33
    RADIUS = 0.042
    STROKE = 0.18
    DT = 1.0 / 600.0
    SUBSTEPS = 6
    RAMP = 180
    HOLD = 90
    FRAMES = 150

    def __init__(self, viewer, args):
        self.viewer = viewer
        self.frame = 0
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        ShellPlasticity.register_custom_attributes(builder)
        bodies, joints = [], []
        for name, color, strain, angle in self.MATERIALS:
            builder.begin_world(label=name)
            self._add_sheet(builder, color, strain, angle)
            body, joint = self._add_punch(builder)
            bodies.append(body)
            joints.append(joint)
            builder.end_world()
        builder.color(include_bending=True)
        self.model = builder.finalize()
        self.model.soft_contact_ke = 1.0e5
        self.model.soft_contact_kd = 1.0e-4
        self.plasticity = ShellPlasticity(self.model)
        self.solver = SolverCoupledProxy(
            model=self.model,
            entries=[
                SolverCoupledProxy.Entry(
                    name="press",
                    solver=lambda view: newton.solvers.SolverMuJoCo(view, use_mujoco_contacts=False, njmax=64),
                    bodies=bodies,
                    joints=joints,
                ),
                SolverCoupledProxy.Entry(
                    name="sheets",
                    solver=self._make_vbd,
                    particles=list(range(self.model.particle_count)),
                ),
            ],
            coupling=SolverCoupledProxy.Config(
                proxies=[
                    SolverCoupledProxy.Proxy(
                        source="press",
                        destination="sheets",
                        bodies=bodies,
                        collision_pipeline=newton.CollisionPipeline,
                        collide_interval=1,
                    )
                ],
                iterations=1,
            ),
        )
        self.state_0, self.state_1 = self.model.state(), self.model.state()
        self.control = self.model.control()
        self.collision_pipeline = newton.CollisionPipeline(self.model)
        self.contacts = self.collision_pipeline.contacts()
        self.steps = wp.zeros(self.model.world_count, dtype=int, device=self.model.device)
        self.viewer.set_model(self.model)
        self.viewer.set_world_offsets((0.36, -0.53, 0.0))
        self.profile_starts = wp.empty(self.model.world_count * self.CELLS, dtype=wp.vec3, device=self.model.device)
        self.profile_ends = wp.empty_like(self.profile_starts)
        self.viewer.set_camera(pos=wp.vec3(0.27, -2.35, 2.105), pitch=-38.0, yaw=96.55)
        if hasattr(self.viewer, "camera"):
            camera = self.viewer.camera
            camera.fov = max(15.8, 17.0 * camera.height / camera.width)
        self.graph = None
        if self.model.device.is_cuda:
            with wp.ScopedCapture(device=self.model.device) as capture:
                self.simulate()
            self.graph = capture.graph

    def _add_sheet(self, builder, color, strain, angle):
        n = self.CELLS
        checker = np.repeat(np.indices((n, n)).sum(axis=0).ravel() % 2, 2)
        palette = np.array([0.72, 1.0], dtype=np.float32)[:, None] * np.asarray(color, dtype=np.float32)
        builder.add_cloth_grid(
            pos=(-0.15, -0.15, self.HEIGHT),
            rot=wp.quat_identity(),
            vel=(0.0, 0.0, 0.0),
            dim_x=n,
            dim_y=n,
            cell_x=0.30 / n,
            cell_y=0.30 / n,
            mass=0.027 / (n + 1) ** 2,
            fix_left=True,
            fix_right=True,
            fix_top=True,
            fix_bottom=True,
            particle_radius=0.004,
            tri_ke=300.0,
            tri_ka=300.0,
            tri_kd=0.1,
            edge_ke=1.25,
            edge_kd=0.02,
            color=palette[checker],
            **ShellPlasticity.material(membrane_yield_strain=strain, bending_yield_angle=angle),
        )

    def _add_punch(self, builder):
        home = wp.transform(wp.vec3(0.0, 0.0, self.HOME), wp.quat_identity())
        body = builder.add_link(xform=home)
        joint = builder.add_joint_prismatic(
            parent=-1, child=body, parent_xform=home, axis=newton.Axis.Z, target_ke=12000.0, target_kd=80.0
        )
        builder.add_articulation([joint])
        builder.add_shape_sphere(body, radius=self.RADIUS, color=(0.85, 0.88, 0.94))
        # The stem is visual only. Contact and inertia come from the spherical tip.
        builder.add_shape_cylinder(
            body,
            xform=wp.transform(wp.vec3(0.0, 0.0, 0.08), wp.quat_identity()),
            radius=0.018,
            half_height=0.05,
            cfg=builder.ShapeConfig(density=0.0, has_shape_collision=False, has_particle_collision=False),
            color=(0.34, 0.42, 0.55),
        )
        return body, joint

    def _make_vbd(self, view):
        self.plasticity.configure_view(view)
        return newton.solvers.SolverVBD(
            view,
            iterations=10,
            particle_enable_self_contact=False,
            particle_enable_tile_solve=False,
            rigid_body_particle_contact_buffer_size=512,
        )

    def simulate(self):
        for _ in range(self.SUBSTEPS):
            self.state_0.clear_forces()
            wp.launch(
                _drive_punches,
                dim=self.model.world_count,
                inputs=[self.steps, self.control.joint_target_q, self.RAMP, self.HOLD, self.STROKE],
                device=self.model.device,
            )
            self.collision_pipeline.collide(self.state_0, self.contacts)
            # Commit triangle and edge history once on the reconciled parent state.
            self.plasticity.prepare(self.state_0)
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.DT)
            self.plasticity.update(self.state_0, self.state_1)
            self.state_0, self.state_1 = self.state_1, self.state_0

    def step(self):
        if self.graph is not None:
            wp.capture_launch(self.graph)
        else:
            self.simulate()
        self.frame += 1

    def reset_world(self, world):
        """Restart one punch and its sheet without rewinding the other worlds."""
        if not 0 <= world < self.model.world_count:
            raise IndexError(world)
        mask = wp.array(np.arange(self.model.world_count + 1) == world, dtype=wp.bool, device=self.model.device)
        state = self.state_0
        self.solver.reset(state, world_mask=mask)
        # The coupled solver does not reconcile triangle or edge state during reset.
        self.plasticity.reset(state, world_mask=mask)
        # One articulation per world. Rebuild just its body pose from the reset joint.
        newton.eval_fk(self.model, state.joint_q, state.joint_qd, state, mask=mask[:-1])
        self.steps[world : world + 1].zero_()
        self.control.joint_target_q[world : world + 1].zero_()

    def depths(self):
        q = self.state_0.particle_q.numpy().reshape(self.model.world_count, -1, 3)
        return self.HEIGHT - q[:, q.shape[1] // 2, 2]

    def gui(self, ui):
        depths = self.depths()
        for world, ((name, *_), step) in enumerate(zip(self.MATERIALS, self.steps.numpy(), strict=True)):
            if step < self.RAMP:
                phase = "Loading"
            elif step < self.RAMP + self.HOLD:
                phase = "Holding"
            elif step < 2 * self.RAMP + self.HOLD:
                phase = "Retracting"
            else:
                phase = "Released"
            if ui.button(f"Reset {name}"):
                self.reset_world(world)
            ui.same_line()
            ui.text(f"{phase}  {1000 * depths[world]:.1f} mm")

    def render(self):
        self.viewer.begin_frame(self.frame * self.SUBSTEPS * self.DT)
        self.viewer.log_state(self.state_0)
        wp.launch(
            _profiles,
            dim=(self.model.world_count, self.CELLS),
            inputs=[self.state_0.particle_q, self.viewer.world_offsets, self.CELLS],
            outputs=[self.profile_starts, self.profile_ends],
            device=self.model.device,
        )
        self.viewer.log_lines("Sheet profile", self.profile_starts, self.profile_ends, (0.04, 0.05, 0.08))
        self.viewer.end_frame()

    def test_post_step(self):
        """Verify contact and spring feedback at both ends of the hold."""
        step = self.frame * self.SUBSTEPS
        if step in (self.RAMP, self.RAMP + self.HOLD):
            depths = self.depths()
            if not np.all((depths > 0.080) & (depths < 0.110)):
                raise ValueError(f"Expected four contact dents during the hold, got {depths} m.")
            z = self.state_0.body_q.numpy()[:, 2]
            # The finite-stiffness drive deflects under the reaction from the sheet.
            if not np.all((z > self.HOME - self.STROKE) & (z < self.HOME - self.STROKE + 0.01)):
                raise ValueError(f"Unexpected punch heights under load: {z} m.")

    def test_final(self):
        """Check retraction, fixed boundaries, springback and mode-specific history."""
        state = self.state_0
        np.testing.assert_allclose(state.body_q.numpy()[:, 2], self.HOME, atol=1.0e-4)
        fixed = self.model.particle_inv_mass.numpy() == 0.0
        np.testing.assert_allclose(state.particle_q.numpy()[fixed], self.model.particle_q.numpy()[fixed], atol=1.0e-6)
        metrics = state.vbd.tri_membrane_plastic_metric.numpy().reshape(4, -1, 3)
        angles = state.vbd.edge_plastic_angle.numpy().reshape(4, -1)
        np.testing.assert_array_equal(
            np.max(np.abs(metrics - (1, 0, 1)), axis=(1, 2)) > 1.0e-5, [False, True, False, True]
        )
        np.testing.assert_array_equal(np.max(np.abs(angles), axis=1) > 1.0e-5, [False, False, True, True])
        elastic, membrane, bending, combined = self.depths()
        if not (abs(elastic) < 0.001 and 0.005 < bending < membrane < combined < 0.11):
            raise ValueError(f"Unexpected residual depths: {self.depths()} m.")
        if not np.all(np.linalg.norm(state.particle_qd.numpy(), axis=1) < 0.01):
            raise ValueError("Sheets should settle after retraction.")

    @classmethod
    def create_parser(cls):
        parser = newton.examples.create_parser()
        parser.set_defaults(num_frames=cls.FRAMES, render_fps=20)
        return parser


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    newton.examples.run(Example(viewer, args), args)
