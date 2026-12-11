# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Push an elastic and an elastoplastic sheet through identical rigid tubes.

Each flat sheet falls onto the rim of a thin-walled tube under gravity.
A translucent kinematic punch then drives it through the bore.
The punches stop once both sheets clear the tools, and the cloth falls to
the ground under gravity. The tubes are also translucent. One SolverVBD
advances both sheets, with membrane plasticity on the right. Both sheets
receive stronger velocity damping once they land clear of the tools.
In this tight-clearance setup, cumulative principal plastic stretches range
from 0.80 to 1.25.

Success criteria:
- Both sheets reach the rims before contacting the punches.
- Both punches contact the cloth and stop clear of the floor.
- All vertices pass through the bores, then land clear of the tools.
- After release, both sheets settle and the elastic sheet recovers its flat shape.
- Only the orange sheet accumulates membrane plastic history.

Runs:
- `python -m newton.examples vbd_cloth_through_tube`
"""

import math

import numpy as np
import warp as wp

import newton
import newton.examples
from newton.examples.vbd._viewer import set_viewer_camera


def _tube_mesh(inner: float, outer: float, length: float, bevel: float) -> newton.Mesh:
    profile = (
        (outer - bevel, -length),
        (outer, -length + bevel),
        (outer, -bevel),
        (outer - bevel, 0.0),
        (inner + bevel, 0.0),
        (inner, -bevel),
        (inner, -length + bevel),
        (inner + bevel, -length),
    )
    angles = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False)
    stride = len(angles)
    vertices = [(r * math.cos(t), r * math.sin(t), z) for r, z in profile for t in angles]
    indices = []
    for row in range(len(profile)):
        next_row = (row + 1) % len(profile)
        for column in range(stride):
            next_column = (column + 1) % stride
            a, b = row * stride + column, row * stride + next_column
            c, d = next_row * stride + next_column, next_row * stride + column
            indices.extend((a, b, c, a, c, d))
    return newton.Mesh(
        np.asarray(vertices, dtype=np.float32), np.asarray(indices, dtype=np.int32), compute_inertia=False
    )


@wp.kernel
def _drive_punches(
    heights: wp.array[wp.vec2],
    tick: wp.array[int],
    substeps: int,
    frame_dt: float,
    pose_in: wp.array[wp.transform],
    pose_out: wp.array[wp.transform],
    velocity_out: wp.array[wp.spatial_vector],
):
    start, end = heights[0][0], heights[0][1]
    fraction = float(tick[0]) / float(substeps)
    tick[0] = tick[0] + 1
    next_fraction = float(tick[0]) / float(substeps)
    for body in range(pose_in.shape[0]):
        p = wp.transform_get_translation(pose_in[body])
        p[2] = wp.lerp(start, end, fraction)
        pose_in[body] = wp.transform(p, wp.quat_identity())
        p[2] = wp.lerp(start, end, next_fraction)
        pose_out[body] = wp.transform(p, wp.quat_identity())
        velocity_out[body] = wp.spatial_vector(wp.vec3(0.0, 0.0, (end - start) / frame_dt), wp.vec3(0.0))


@wp.kernel
def _damp_cloth(scale: wp.array[float], velocity: wp.array[wp.vec3]):
    particle = wp.tid()
    velocity[particle] = scale[0] * velocity[particle]


@wp.kernel
def _measure_crossings(
    positions: wp.array[wp.vec3],
    sheet_size: int,
    centers: wp.vec2,
    tube_length: float,
    previous: wp.array[wp.vec3],
    crossing_radius: wp.array2d[float],
):
    particle = wp.tid()
    q0 = previous[particle]
    q1 = positions[particle]
    sheet = particle // sheet_size
    # The free corners may hang outside the midpoint before entering the tube.
    for plane in range(2):
        z = -0.5 * tube_length * float(plane + 1)
        if q0[2] >= z and q1[2] < z:
            crossing = wp.lerp(q0, q1, (z - q0[2]) / (q1[2] - q0[2]))
            radius = wp.length(wp.vec2(crossing[0] - centers[sheet], crossing[1]))
            if plane == 0:
                crossing_radius[plane, particle] = radius
            else:
                # Retain every outlet excursion to detect passage outside the tube.
                crossing_radius[plane, particle] = wp.max(crossing_radius[plane, particle], radius)
    previous[particle] = q1


class Example:
    CELLS = 28
    CLOTH_WIDTH = 0.62
    PARTICLE_RADIUS = 0.0015
    YIELD_STRAIN = 0.035
    PLASTIC_STRETCH_BOUNDS = (0.80, 1.25)
    TUBE_INNER = 0.130
    TUBE_OUTER = 0.137
    TUBE_LENGTH = 0.400
    BEVEL = 0.0025
    PUNCH_RADIUS = 0.113
    PUNCH_HALF_HEIGHT = 0.250
    CLOTH_DROP_HEIGHT = 0.025
    PUNCH_START = PUNCH_HALF_HEIGHT + CLOTH_DROP_HEIGHT + 0.025
    PUNCH_END = -TUBE_LENGTH - PUNCH_HALF_HEIGHT - 2.0 * PARTICLE_RADIUS
    GROUND_HEIGHT = -1.050
    OFFSETS = (-0.36, 0.36)
    REST_FRAMES = 40
    STROKE_FRAMES = 96
    MAX_FRAMES = 640
    SETTLE_FRAMES = 12
    SETTLE_SPEED = 0.015
    ELASTIC_RECOVERY_TOL = 0.01 * CLOTH_WIDTH
    ITERATIONS = 24
    SUBSTEPS = 48
    DRAG_RATE = 2.5
    RELAXATION_DRAG_RATE = 24.0
    BENDING_STIFFNESS = 0.006
    CONTACT_FRICTION = 0.07

    def __init__(self, viewer, args=None):
        self.viewer = viewer
        self.frame_dt = 1.0 / 40.0
        self.dt = self.frame_dt / self.SUBSTEPS
        self.loading_drag = math.exp(-self.DRAG_RATE * self.dt)
        self.relaxation_drag = math.exp(-self.RELAXATION_DRAG_RATE * self.dt)
        self.relaxing = False
        self.frame = 0
        self.done = False
        self.stroke = 0.0
        self.punch_height = self.PUNCH_START
        self.punch_stopped = False
        self.sheet_size = (self.CELLS + 1) ** 2
        self.cleared = np.zeros(2, dtype=bool)
        self.exit_fraction = np.zeros(2)
        self.punch_contacted = np.zeros(2, dtype=bool)
        self.tube_contacted = np.zeros(2, dtype=bool)
        self.on_ground = np.zeros(2, dtype=bool)
        self.min_ground_clearance = math.inf
        self.plastic_strain = np.zeros(2)
        self.initial_plastic_strain = np.zeros(2)
        self.supported_before_pushing = False
        self.yielded_triangles = np.zeros(2, dtype=int)
        self.tool_contact_count = 0
        self.settled_frames = 0
        self.previous_positions = None
        self.speed = math.inf
        self.elastic_recovery_error = math.inf

        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        newton.solvers.SolverVBD.register_custom_attributes(builder)
        tube = _tube_mesh(self.TUBE_INNER, self.TUBE_OUTER, self.TUBE_LENGTH, self.BEVEL)
        # VBD uses the geometric mean of the tool and cloth friction coefficients.
        tool_config = newton.ModelBuilder.ShapeConfig(has_shape_collision=False, mu=self.CONTACT_FRICTION)
        self.ground_shape = builder.add_ground_plane(
            height=self.GROUND_HEIGHT,
            cfg=newton.ModelBuilder.ShapeConfig(has_shape_collision=False, friction_mode=newton.ShapeFrictionMode.NONE),
        )
        self.tube_shapes = []
        self.punch_shapes = []

        axis = np.linspace(-0.5 * self.CLOTH_WIDTH, 0.5 * self.CLOTH_WIDTH, self.CELLS + 1)
        vertices = [(x, y, 0.0) for y in axis for x in axis]
        indices = []
        stride = self.CELLS + 1
        for row in range(self.CELLS):
            for column in range(self.CELLS):
                a = row * stride + column
                b, c, d = a + 1, a + stride + 1, a + stride
                indices.extend((a, b, c, a, c, d) if (row + column) % 2 else (a, b, d, b, c, d))
        checker = np.repeat(np.indices((self.CELLS, self.CELLS)).sum(axis=0).ravel() % 2, 2)
        for x, name, color, yield_strain in zip(
            self.OFFSETS,
            ("Elastic", "Elastoplastic"),
            ((0.16, 0.61, 0.87), (0.95, 0.47, 0.16)),
            (math.inf, self.YIELD_STRAIN),
            strict=True,
        ):
            pose = wp.transform(wp.vec3(x, 0.0, 0.0), wp.quat_identity())
            self.tube_shapes.append(
                builder.add_shape_mesh(
                    -1,
                    xform=pose,
                    mesh=tube,
                    cfg=tool_config,
                    color=(0.54, 0.67, 0.80),
                    opacity=0.25,
                    label=f"{name} tube",
                )
            )
            punch = builder.add_body(
                xform=wp.transform(wp.vec3(x, 0.0, self.PUNCH_START), wp.quat_identity()), is_kinematic=True
            )
            self.punch_shapes.append(
                builder.add_shape_cylinder(
                    punch,
                    radius=self.PUNCH_RADIUS,
                    half_height=self.PUNCH_HALF_HEIGHT,
                    cfg=tool_config,
                    color=(0.76, 0.80, 0.86),
                    opacity=0.42,
                    label=f"{name} punch",
                )
            )
            palette = np.asarray(color, dtype=np.float32) * np.array((0.74, 1.0), dtype=np.float32)[:, None]
            builder.add_cloth_mesh(
                pos=(x, 0.0, self.CLOTH_DROP_HEIGHT + self.PARTICLE_RADIUS),
                rot=wp.quat_identity(),
                scale=1.0,
                vel=(0.0, 0.0, 0.0),
                vertices=vertices,
                indices=indices,
                density=0.24,
                tri_ke=220.0,
                tri_ka=220.0,
                tri_kd=0.035,
                edge_ke=self.BENDING_STIFFNESS,
                edge_kd=0.002,
                particle_radius=self.PARTICLE_RADIUS,
                color=palette[checker],
                custom_attributes_triangles={
                    "vbd:tri_membrane_yield_strain": yield_strain,
                    "vbd:tri_membrane_plastic_stretch_bounds": wp.vec2(*self.PLASTIC_STRETCH_BOUNDS),
                },
            )

        builder.color(include_bending=True)
        self.model = builder.finalize()
        self.elastic_rest = self.model.particle_q.numpy()[: self.sheet_size].astype(np.float64)
        self.elastic_rest -= self.elastic_rest.mean(axis=0)
        self.model.soft_contact_ke = 3.0e4
        self.model.soft_contact_kd = 10.0
        self.model.soft_contact_mu = self.CONTACT_FRICTION
        # The thin rim can fit between cloth vertices. Include edge and face contacts.
        self.collision_pipeline = newton.CollisionPipeline(
            self.model, soft_contact_gap=0.003, enable_rigid_soft_full_surface_contact=True
        )
        self.contacts = self.collision_pipeline.contacts()
        # Both rigid poses are prescribed for each substep. VBD advances only the cloth.
        self.solver = newton.solvers.SolverVBD(
            self.model,
            iterations=self.ITERATIONS,
            integrate_with_external_rigid_solver=True,
            particle_enable_self_contact=True,
            # Closely spaced folds can form even across neighboring grid rings.
            particle_self_contact_margin=2.0 * self.PARTICLE_RADIUS,
            particle_self_contact_gap=0.005,
            particle_topological_contact_filter_threshold=1,
            particle_vertex_contact_buffer_size=64,
            particle_edge_contact_buffer_size=128,
        )
        self.state_0, self.state_1 = self.model.state(), self.model.state()
        self.control = self.model.control()
        self.crossing_previous = wp.clone(self.model.particle_q)
        self.crossing_radius = wp.zeros((2, self.model.particle_count), dtype=float, device=self.model.device)
        self.heights = wp.full(1, wp.vec2(self.PUNCH_START, self.PUNCH_START), dtype=wp.vec2, device=self.model.device)
        self.drag = wp.full(1, self.loading_drag, dtype=float, device=self.model.device)
        self.tick = wp.zeros(1, dtype=int, device=self.model.device)
        self.graph = None
        if self.model.device.is_cuda:
            with wp.ScopedCapture(device=self.model.device) as capture:
                self._advance_pair()
            self.graph = capture.graph

        self.viewer.set_model(self.model)
        set_viewer_camera(viewer, pos=wp.vec3(0.0, -2.65, 0.53), target=wp.vec3(0.0, 0.0, -0.31), fov=55.0)

    def _advance_pair(self):
        for _ in range(2):
            wp.launch(
                _drive_punches,
                dim=1,
                inputs=[self.heights, self.tick, self.SUBSTEPS, self.frame_dt],
                outputs=[self.state_0.body_q, self.state_1.body_q, self.state_1.body_qd],
                device=self.model.device,
            )
            wp.launch(
                _damp_cloth,
                dim=self.model.particle_count,
                inputs=[self.drag],
                outputs=[self.state_0.particle_qd],
                device=self.model.device,
            )
            self.collision_pipeline.collide(self.state_0, self.contacts)
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.dt)
            wp.launch(
                _measure_crossings,
                dim=self.model.particle_count,
                inputs=[self.state_1.particle_q, self.sheet_size, wp.vec2(*self.OFFSETS), self.TUBE_LENGTH],
                outputs=[self.crossing_previous, self.crossing_radius],
                device=self.model.device,
            )
            self.state_0, self.state_1 = self.state_1, self.state_0

    def step(self):
        if self.done:
            return
        self.frame += 1
        stroke_end = self.REST_FRAMES + self.STROKE_FRAMES
        height = self.punch_height
        if not self.punch_stopped:
            u = max(0.0, min(1.0, (self.frame - self.REST_FRAMES) / self.STROKE_FRAMES))
            # Feed the loose cloth promptly and slow to a stop as the punch exits.
            progress = 0.5 * u * (3.0 - u * u)
            height = self.PUNCH_START + (self.PUNCH_END - self.PUNCH_START) * progress
        self.heights.fill_(wp.vec2(self.punch_height, height))
        self.punch_height = height
        self.tick.zero_()
        for _ in range(self.SUBSTEPS // 2):
            if self.graph is None:
                self._advance_pair()
            else:
                wp.capture_launch(self.graph)

        self.stroke = max(self.stroke, self.PUNCH_START - height)
        positions = self.state_0.particle_q.numpy().reshape(2, self.sheet_size, 3)
        z = positions[:, :, 2]
        outside = z < -self.TUBE_LENGTH - self.PARTICLE_RADIUS
        self.exit_fraction = outside.mean(axis=1)
        self.cleared = outside.all(axis=1)
        contact_count = int(self.contacts.soft_contact_count.numpy()[0])
        shapes = self.contacts.soft_contact_shape.numpy()[:contact_count]
        self.tool_contact_count = int(np.count_nonzero(shapes != self.ground_shape))
        self.tube_contacted |= np.isin(self.tube_shapes, shapes)
        self.punch_contacted |= np.isin(self.punch_shapes, shapes)
        if self.frame >= stroke_end or (self.cleared.all() and self.tool_contact_count == 0):
            self.punch_stopped = True
        ground_clearance = z.min(axis=1) - self.GROUND_HEIGHT
        self.min_ground_clearance = min(self.min_ground_clearance, float(ground_clearance.min()))
        self.on_ground = ground_clearance <= self.PARTICLE_RADIUS

        metric = self.state_0.vbd.tri_membrane_plastic_metric.numpy().reshape(2, -1, 3)
        xx, xy, yy = np.moveaxis(metric, -1, 0)
        # The plastic metric eigenvalues are squared principal plastic stretches.
        center = 0.5 * (xx + yy)
        spread = np.hypot(0.5 * (xx - yy), xy)
        strain = 0.5 * np.hypot(np.log(center - spread), np.log(center + spread))
        self.plastic_strain = strain.max(axis=1)
        self.yielded_triangles = np.count_nonzero(strain > 1.0e-4, axis=1)
        if self.frame == self.REST_FRAMES:
            self.initial_plastic_strain = self.plastic_strain.copy()
            self.supported_before_pushing = bool(
                np.isin(self.tube_shapes, shapes).all() and not self.punch_contacted.any() and not self.on_ground.any()
            )
        relaxing = bool(
            self.punch_stopped and self.cleared.all() and self.on_ground.all() and self.tool_contact_count == 0
        )
        if relaxing != self.relaxing:
            # Damp the residual motion before recording the comparison.
            self.drag.fill_(self.relaxation_drag if relaxing else self.loading_drag)
            self.relaxing = relaxing
        if relaxing:
            self._measure_recovery(positions)
        else:
            self.previous_positions = None
            self.settled_frames = 0
        self.done = self.settled_frames >= self.SETTLE_FRAMES or self.frame >= self.MAX_FRAMES

    def _measure_recovery(self, positions):
        # Compare shape after removing rigid translation and rotation.
        elastic = positions[0]
        centered = elastic - elastic.mean(axis=0, dtype=np.float64)
        u, _, vh = np.linalg.svd(self.elastic_rest.T @ centered)
        if np.linalg.det(u @ vh) < 0.0:
            u[:, -1] *= -1.0
        self.elastic_recovery_error = float(np.linalg.norm(self.elastic_rest @ u @ vh - centered)) / math.sqrt(
            self.sheet_size
        )
        # Assess settling from frame-to-frame motion while the folds rest on the ground.
        if self.previous_positions is not None:
            displacement = np.linalg.norm(positions - self.previous_positions, axis=2)
            self.speed = float(displacement.max()) / self.frame_dt
        else:
            self.speed = math.inf
        self.previous_positions = positions.copy()
        if self.elastic_recovery_error <= self.ELASTIC_RECOVERY_TOL and self.speed <= self.SETTLE_SPEED:
            self.settled_frames += 1
        else:
            self.settled_frames = 0

    def render(self):
        self.viewer.begin_frame(self.frame * self.frame_dt)
        self.viewer.log_state(self.state_0)
        self.viewer.end_frame()

    def gui(self, ui):
        if self.settled_frames >= self.SETTLE_FRAMES:
            ui.text("Sheets settled on the ground")
        elif self.done:
            ui.text("Recovery check failed")
        elif math.isfinite(self.elastic_recovery_error):
            ui.text("Settling on the ground")
        elif self.punch_stopped:
            ui.text("Waiting for both sheets to land clear of the tools")
        elif self.frame <= self.REST_FRAMES:
            ui.text("Dropping the sheets onto the tube rims")
        else:
            ui.text("Pushing through the tube")
        ui.text(f"Punch travel {1000.0 * self.stroke:.0f} mm")
        if math.isfinite(self.elastic_recovery_error):
            ui.text(f"Elastic shape error {1000.0 * self.elastic_recovery_error:.1f} mm RMS")
        for i, name in enumerate(("Elastic (left)", "Elastoplastic (right)")):
            ui.text(f"{name}   {100 * self.exit_fraction[i]:.0f}% of vertices through")
            ui.text(f"  Max plastic log strain {100.0 * self.plastic_strain[i]:.1f}%")
            ui.text(f"  Triangles with plastic strain {self.yielded_triangles[i]}")

    def test_final(self):
        """Verify passage through the bores and settling on the ground."""
        if not self.supported_before_pushing:
            raise ValueError("Both sheets must reach the tube rims before contacting the punches.")
        if not self.done or not self.cleared.all():
            raise ValueError(f"Both sheets must pass through the outlets, got fractions {self.exit_fraction}.")
        if not self.tube_contacted.all() or not self.punch_contacted.all():
            raise ValueError("Each sheet must contact its tube and its punch.")
        if not self.punch_stopped or self.punch_height - self.PUNCH_HALF_HEIGHT <= self.GROUND_HEIGHT:
            raise ValueError("The punches must stop above the floor.")
        if not self.on_ground.all():
            raise ValueError(f"Both sheets must land on the ground, got {self.on_ground}.")
        if self.min_ground_clearance < 0.0:
            raise ValueError(
                f"A cloth vertex crossed below the ground by {-1000.0 * self.min_ground_clearance:.2f} mm."
            )
        crossing_radius = self.crossing_radius.numpy().reshape(2, 2, self.sheet_size).max(axis=2)
        opening = self.TUBE_INNER + np.asarray((0.0, self.BEVEL))
        if np.any(crossing_radius > opening[:, None] + self.PARTICLE_RADIUS):
            raise ValueError(f"Expected clean bore crossings, got radii {crossing_radius}.")
        if self.tool_contact_count:
            raise ValueError(f"Expected separation after unloading, got {self.tool_contact_count} tool contacts.")
        if self.plastic_strain[0] != 0.0 or self.plastic_strain[1] < self.initial_plastic_strain[1] + 0.01:
            raise ValueError(
                f"Only the right sheet should retain plastic strain after loading, got {self.plastic_strain}."
            )
        if self.settled_frames < self.SETTLE_FRAMES:
            raise ValueError(
                f"Expected elastic recovery and low speed after release, got "
                f"{1000.0 * self.elastic_recovery_error:.2f} mm RMS and {self.speed:.4f} m/s between frames."
            )

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        parser.set_defaults(num_frames=Example.MAX_FRAMES, render_fps=40)
        return parser


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    example = Example(viewer, args)
    newton.examples.run(example, args)
