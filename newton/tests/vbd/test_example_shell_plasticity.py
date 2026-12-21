# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check example-level VBD shell plasticity against analytic unloading paths."""

import math
import unittest

import numpy as np
import warp as wp

import newton
from newton.examples.vbd._shell_plasticity import ShellPlasticity
from newton.solvers.experimental.coupled import ModelView
from newton.tests.unittest_utils import add_function_test, get_test_devices


def _setup(builder, device):
    builder.color(include_bending=True)
    model = builder.finalize(device=device)
    plasticity = ShellPlasticity(model)
    view = ModelView(model, "shell")
    plasticity.configure_view(view)
    return model, plasticity, newton.solvers.SolverVBD(view, iterations=4)


def _step(plasticity, solver, a, b, dt):
    plasticity.prepare(a)
    solver.step(a, b, None, None, dt)
    plasticity.update(a, b)


def test_cloth_material(test, device):
    """Check defaults, zero thresholds and uniform stretch bounds across four meshes."""
    builder = newton.ModelBuilder()
    ShellPlasticity.register_custom_attributes(builder)
    for material in (
        ShellPlasticity.material(),
        ShellPlasticity.material(membrane_yield_strain=0.0),
        ShellPlasticity.material(bending_yield_angle=0.0),
        ShellPlasticity.material(
            membrane_yield_strain=0.025, bending_yield_angle=0.15, membrane_plastic_stretch_bounds=(0.8, 1.2)
        ),
    ):
        builder.begin_world()
        builder.add_cloth_mesh(
            pos=(0.0, 0.0, 0.0),
            rot=wp.quat_identity(),
            scale=1.0,
            vel=(0.0, 0.0, 0.0),
            vertices=_hinge(0.0),
            indices=[0, 2, 3, 1, 3, 2],
            density=1.0,
            **material,
        )
        builder.end_world()
    model = builder.finalize(device=device)
    ShellPlasticity(model)
    attrs = model.vbd
    np.testing.assert_allclose(attrs.tri_membrane_yield_strain.numpy(), np.repeat([np.inf, 0.0, np.inf, 0.025], 2))
    np.testing.assert_allclose(attrs.edge_bending_yield_angle.numpy(), np.repeat([np.inf, np.inf, 0.0, 0.15], 5))
    bounds = attrs.tri_membrane_plastic_stretch_bounds.numpy()
    np.testing.assert_allclose(bounds, [(0.0, np.inf)] * 6 + [(0.8, 1.2)] * 2)
    state = model.state()
    np.testing.assert_array_equal(state.vbd.tri_membrane_plastic_metric.numpy() - (1, 0, 1), 0)
    np.testing.assert_array_equal(state.vbd.edge_plastic_angle.numpy(), 0)


def _material_grid(**parameters):
    builder = newton.ModelBuilder()
    ShellPlasticity.register_custom_attributes(builder)
    builder.add_cloth_grid(
        pos=(0.0, 0.0, 0.0),
        rot=wp.quat_identity(),
        vel=(0.0, 0.0, 0.0),
        dim_x=1,
        dim_y=1,
        cell_x=1.0,
        cell_y=1.0,
        mass=1.0,
        **ShellPlasticity.material(**parameters),
    )
    return builder


def test_element_material(test, device):
    """Two triangles must use their own thresholds and clamp to different stretch limits."""
    bounds = [(0.9, 1.1), (0.8, 1.2)]
    angles = np.array([0.0, 0.1, 0.2, 0.3, np.inf])
    builder = _material_grid(
        membrane_yield_strain=(0.0, 0.02),
        bending_yield_angle=angles,
        membrane_plastic_stretch_bounds=bounds,
    )
    model = builder.finalize(device=device)
    plasticity = ShellPlasticity(model)
    np.testing.assert_allclose(model.vbd.tri_membrane_yield_strain.numpy(), [0.0, 0.02])
    np.testing.assert_allclose(model.vbd.edge_bending_yield_angle.numpy(), angles)
    np.testing.assert_allclose(model.vbd.tri_membrane_plastic_stretch_bounds.numpy(), bounds)

    # Isotropic scaling makes the metric diagonal in either triangle's material basis.
    for scale, expected in ((1.4, (1.1, 1.2)), (0.6, (0.9, 0.8)), (1.01, (1.01, 1.0))):
        state = model.state()
        state.particle_q.assign(model.particle_q.numpy() * scale)
        plasticity.prepare(state)
        plasticity.update(state, state)
        metric = state.vbd.tri_membrane_plastic_metric.numpy()
        np.testing.assert_allclose(metric, [(s**2, 0.0, s**2) for s in expected], atol=1e-6)


def test_uniaxial_unload(test, device):
    """Recover elastic length and retain the predicted plastic log stretch."""
    for threshold in (math.inf, 0.02):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        ShellPlasticity.register_custom_attributes(builder)
        for pos, mass in (((0, 0, 0), 0.0), ((1, 0, 0), 0.1), ((0, 1, 0), 0.0)):
            builder.add_particle(pos, wp.vec3(0.0), mass)
        area = builder.add_triangle(
            0,
            1,
            2,
            tri_ke=500.0,
            tri_ka=1000.0,
            tri_kd=0.0,
            custom_attributes={"vbd:tri_membrane_yield_strain": threshold},
        )
        model, plasticity, solver = _setup(builder, device)
        a, b = model.state(), model.state()
        poses = model.tri_poses.numpy().copy()
        # Balance NH force and implicit Euler inertia at each target length.
        dt = 0.1
        inertia = 0.1 / dt**2
        stiffness = area * (2 * 500.0 + 1000.0)
        previous = 1.0
        for strain in (0.01, 0.06):
            length = math.exp(strain)
            force = stiffness * (length - 1.0) + inertia * (length - previous)
            a.particle_qd.zero_()
            a.particle_f[1:2].fill_(wp.vec3(force, 0.0, 0.0))
            _step(plasticity, solver, a, b, dt)
            np.testing.assert_array_equal(a.vbd.tri_membrane_plastic_metric.numpy()[0], [1, 0, 1])
            a, b = b, a
            test.assertAlmostEqual(float(a.particle_q.numpy()[1, 0]), length, delta=2e-6)
            rest = math.exp(max(0.0, strain - threshold))
            np.testing.assert_allclose(a.vbd.tri_membrane_plastic_metric.numpy()[0], (rest**2, 0, 1), atol=2e-6)
            previous = length

        a.particle_qd.zero_()
        for i in range(5):
            a.clear_forces()
            _step(plasticity, solver, a, b, dt)
            a, b = b, a
            if i == 0:
                k = stiffness / rest**2
                expected = (inertia * length + k * rest) / (inertia + k)
                test.assertAlmostEqual(float(a.particle_q.numpy()[1, 0]), expected, delta=2e-6)
        np.testing.assert_allclose(a.particle_q.numpy()[1], (rest, 0, 0), atol=2e-6)
        np.testing.assert_array_equal(model.tri_poses.numpy(), poses)


def _hinge(angle):
    return np.array([[0, 1, 0], [0, -math.cos(angle), -math.sin(angle)], [0, 0, 0], [1, 0, 0]], dtype=np.float32)


def test_element_bending(test, device):
    """Fold two hinges in one mesh equally and retain different plastic angles."""

    def hinges(angle):
        points = _hinge(angle)
        return np.concatenate((points, points + np.array([2, 0, 0], dtype=np.float32)))

    builder = newton.ModelBuilder()
    ShellPlasticity.register_custom_attributes(builder)
    thresholds = np.linspace(0.05, 0.5, 10)
    builder.add_cloth_mesh(
        pos=(0.0, 0.0, 0.0),
        rot=wp.quat_identity(),
        scale=1.0,
        vel=(0.0, 0.0, 0.0),
        vertices=hinges(0.0),
        indices=[0, 2, 3, 1, 3, 2, 4, 6, 7, 5, 7, 6],
        density=1.0,
        edge_ke=1.0,
        **ShellPlasticity.material(bending_yield_angle=thresholds.tolist()),
    )
    model = builder.finalize(device=device)
    plasticity = ShellPlasticity(model)
    state = model.state()
    state.particle_q.assign(hinges(1.0))
    plasticity.prepare(state)
    plasticity.update(state, state)
    interior = (model.edge_indices.numpy()[:, :2] >= 0).all(axis=1)
    test.assertEqual(interior.sum(), 2)
    expected = np.where(interior, 1.0 - thresholds, 0.0)
    np.testing.assert_allclose(np.abs(state.vbd.edge_plastic_angle.numpy()), expected, atol=1e-6)


def test_hinge_springback(test, device):
    """Unload a hinge through its elastic range and retain only the excess fold."""
    for threshold, expected in ((math.inf, 0.0), (0.2, 0.8)):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        ShellPlasticity.register_custom_attributes(builder)
        for i, point in enumerate(_hinge(0.0)):
            builder.add_particle(wp.vec3(point), wp.vec3(0.0), float(i == 1))
        for face in ((0, 2, 3), (1, 3, 2)):
            builder.add_triangle(*face, tri_ke=0.0, tri_ka=0.0, tri_kd=0.0)
        builder.add_edge(
            0,
            1,
            2,
            3,
            rest=0.0,
            edge_ke=100.0,
            edge_kd=20.0,
            custom_attributes={"vbd:edge_bending_yield_angle": threshold},
        )
        model, plasticity, solver = _setup(builder, device)
        a, b = model.state(), model.state()
        model.particle_flags.zero_()
        # Both hinge variants have a disabled membrane mode. Its stored metric
        # must survive the double-buffered solve without changing the reference.
        a.vbd.tri_membrane_plastic_metric.fill_(wp.vec3(1.25, 0.0, 1.0))
        a.particle_q.assign(_hinge(1.0))
        _step(plasticity, solver, a, b, 1 / 240)
        np.testing.assert_array_equal(a.vbd.edge_plastic_angle.numpy(), [0.0])
        np.testing.assert_allclose(b.vbd.edge_plastic_angle.numpy(), [expected], atol=1e-6)
        np.testing.assert_array_equal(
            b.vbd.tri_membrane_plastic_metric.numpy(), a.vbd.tri_membrane_plastic_metric.numpy()
        )
        a.assign(b)
        model.particle_flags.fill_(int(newton.ParticleFlags.ACTIVE))
        for _ in range(120):
            _step(plasticity, solver, a, a, 1 / 60)
        _, y, z = a.particle_q.numpy()[1]
        _, vy, vz = a.particle_qd.numpy()[1]
        test.assertAlmostEqual(math.atan2(-z, -y), expected, delta=0.01)
        test.assertLess(abs((y * vz - z * vy) / (y * y + z * z)), 0.02)
        np.testing.assert_allclose(a.vbd.edge_plastic_angle.numpy(), [expected], atol=1e-5)
        np.testing.assert_array_equal(model.edge_rest_angle.numpy(), [0.0])


def test_selective_reset(test, device):
    """Preserve other worlds and velocity-only histories during a masked reset."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    ShellPlasticity.register_custom_attributes(builder)
    for _ in range(2):
        builder.begin_world()
        start = builder.particle_count
        for point in _hinge(0.0):
            builder.add_particle(wp.vec3(point), wp.vec3(0.0), 1.0)
        for i, j, k in ((0, 2, 3), (1, 3, 2)):
            builder.add_triangle(
                start + i,
                start + j,
                start + k,
                tri_ke=1.0,
                tri_ka=1.0,
                tri_kd=0.0,
                custom_attributes={
                    "vbd:tri_membrane_yield_strain": 0.02,
                    "vbd:tri_membrane_plastic_stretch_bounds": wp.vec2(0.9, 1.1),
                },
            )
        builder.add_edge(
            start,
            start + 1,
            start + 2,
            start + 3,
            rest=0.0,
            edge_ke=1.0,
            edge_kd=0.0,
            custom_attributes={"vbd:edge_bending_yield_angle": 0.2},
        )
        builder.end_world()
    model, plasticity, solver = _setup(builder, device)
    model.particle_flags.zero_()
    state = model.state()
    loaded = np.concatenate((_hinge(1.0), _hinge(-0.6)))
    loaded[:, 0] *= 1.3
    state.particle_q.assign(loaded)
    _step(plasticity, solver, state, state, 1 / 240)
    metric = state.vbd.tri_membrane_plastic_metric.numpy().copy()
    # The original material basis differs between faces. Check the trace of the bounded metric.
    np.testing.assert_allclose(metric[:, 0] + metric[:, 2], 1.0 + 1.1**2, atol=1e-6)
    angles = state.vbd.edge_plastic_angle.numpy().copy()
    np.testing.assert_allclose(angles, [0.8, -0.4], atol=1e-6)
    mask = wp.array([True, False, False], dtype=wp.bool, device=device)
    for flags in (newton.StateFlags.PARTICLE_QD, newton.StateFlags.PARTICLE_Q):
        solver.reset(state, world_mask=mask, flags=flags)
        plasticity.reset(state, world_mask=mask, flags=flags)
        if flags == newton.StateFlags.PARTICLE_Q:
            metric[:2] = (1.0, 0.0, 1.0)
            angles[0] = 0.0
            loaded[:4] = _hinge(0.0)
        np.testing.assert_array_equal(state.vbd.tri_membrane_plastic_metric.numpy(), metric)
        np.testing.assert_array_equal(state.vbd.edge_plastic_angle.numpy(), angles)
        np.testing.assert_array_equal(state.particle_q.numpy(), loaded)
    plasticity.reset(state)
    np.testing.assert_array_equal(state.vbd.tri_membrane_plastic_metric.numpy() - (1, 0, 1), 0)
    np.testing.assert_array_equal(state.vbd.edge_plastic_angle.numpy(), 0)


class TestExampleShellPlasticity(unittest.TestCase):
    def test_material_shapes(self):
        """Reject ambiguous shapes and incorrect local element counts."""
        for name, value in (
            ("membrane_yield_strain", [[0.1], [0.2]]),
            ("bending_yield_angle", [[0.1] * 5]),
            ("membrane_plastic_stretch_bounds", [0.8, 1.0, 1.2]),
            ("membrane_plastic_stretch_bounds", [[0.9], [1.1]]),
        ):
            with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, name):
                ShellPlasticity.material(**{name: value})

        for name, value in (
            ("membrane_yield_strain", [0.1]),
            ("bending_yield_angle", [0.1]),
            ("membrane_plastic_stretch_bounds", [(0.8, 1.2)]),
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                _material_grid(**{name: value})


devices = get_test_devices()
add_function_test(TestExampleShellPlasticity, "test_element_bending", test_element_bending, devices=devices)
add_function_test(TestExampleShellPlasticity, "test_element_material", test_element_material, devices=devices)
add_function_test(TestExampleShellPlasticity, "test_cloth_material", test_cloth_material, devices=devices)
add_function_test(TestExampleShellPlasticity, "test_selective_reset", test_selective_reset, devices=devices)
add_function_test(TestExampleShellPlasticity, "test_uniaxial_unload", test_uniaxial_unload, devices=devices)
add_function_test(TestExampleShellPlasticity, "test_hinge_springback", test_hinge_springback, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
