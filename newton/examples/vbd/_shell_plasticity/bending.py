# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Project the elastic dihedral error onto the per-edge yield interval."""

import warp as wp


@wp.func(inline=True)
def _bending_hinge_is_degenerate(normal0_length: float, normal1_length: float, edge_length: float) -> bool:
    # Each raw normal has magnitude edge length times triangle height.
    min_normal_length = 1.0e-2 * edge_length * edge_length
    return edge_length < 1.0e-6 or normal0_length < min_normal_length or normal1_length < min_normal_length


@wp.func
def _wrap_bending_angle(angle: float) -> float:
    return wp.atan2(wp.sin(angle), wp.cos(angle))


@wp.kernel(enable_backward=False)
def prepare_bending_rest_angles(
    rest_angle: wp.array[float],
    plastic_angle: wp.array[float],
    effective_rest_angle: wp.array[float],
):
    edge = wp.tid()
    effective_rest_angle[edge] = rest_angle[edge] + plastic_angle[edge]


@wp.kernel(enable_backward=False)
def update_bending_plasticity(
    positions: wp.array[wp.vec3],
    edges: wp.array2d[int],
    bending_properties: wp.array2d[float],
    yield_angle: wp.array[float],
    effective_rest_angle: wp.array[float],
    plastic_angle_in: wp.array[float],
    plastic_angle_out: wp.array[float],
):
    edge = wp.tid()
    plastic_angle = plastic_angle_in[edge]
    plastic_angle_out[edge] = plastic_angle
    i, j = edges[edge, 0], edges[edge, 1]
    if i < 0 or j < 0 or bending_properties[edge, 0] <= 0.0:
        return
    threshold = yield_angle[edge]
    if not wp.isfinite(threshold) or threshold < 0.0:
        return

    k, l = edges[edge, 2], edges[edge, 3]
    x0, x1, x2, x3 = positions[i], positions[j], positions[k], positions[l]
    n0 = wp.cross(x2 - x0, x3 - x0)
    n1 = wp.cross(x3 - x1, x2 - x1)
    e = x3 - x2
    n0_length, n1_length, edge_length = wp.length(n0), wp.length(n1), wp.length(e)
    if _bending_hinge_is_degenerate(n0_length, n1_length, edge_length):
        return
    n0, n1, e = n0 / n0_length, n1 / n1_length, e / edge_length
    theta = wp.atan2(wp.dot(wp.cross(n0, n1), e), wp.dot(n0, n1))
    elastic_angle = _wrap_bending_angle(theta - effective_rest_angle[edge])
    # Keep the yield-sized elastic curvature, which provides unloading springback.
    increment = elastic_angle - wp.clamp(elastic_angle, -threshold, threshold)
    if wp.abs(increment) > 1.0e-7:
        plastic_angle_out[edge] = plastic_angle + increment
