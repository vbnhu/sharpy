"""Induced drag from the wake

Far downstream of a steady lifting system, the wake is a set of straight vortices along the flow. The induced drag and
the forces normal to the flow follow from their circulation and from the shape of the wake in a plane normal to the flow
(the Trefftz plane), without the forces on the lattice.
"""
import numpy as np


def wind_axes(flow):
    """
    Wind axes for a given flow direction

    Args:
        flow (np.array): Flow velocity or direction in the inertial frame ``G``

    Returns:
        np.array: Matrix with the unit vectors of drag, side force and lift in its rows, i.e. the rotation from ``G``
        to wind axes. Drag is along the flow. Lift is normal to the flow, in the plane that contains the vertical, and
        positive upwards. The side force completes the right-handed set and is positive along ``y`` when the flow is
        along ``x``.
    """
    speed = np.linalg.norm(flow)
    if not speed > 0.:
        raise ValueError('The wind axes are not defined without flow')
    drag = np.asarray(flow, dtype=float) / speed
    lift = np.array([0., 0., 1.]) - drag[2] * drag
    if np.linalg.norm(lift) < 1e-6:
        raise ValueError('The wind axes are not defined for a vertical flow')
    lift /= np.linalg.norm(lift)
    return np.array([drag, np.cross(lift, drag), lift])


def drag_influence(edges):
    r"""
    Matrix :math:`Q` that gives the induced drag :math:`D = \rho \Gamma^T Q \Gamma`

    The velocity induced by the trailing vortices is evaluated at the middle of each wake strip, as in the lattice. For
    smooth wakes and a given circulation, the error in the drag is of the order of the width of the strips. It can be
    much larger, and the drag negative, if the vortices of one surface pass close to the strips of another one (see
    :func:`interaction_error`).

    Args:
        edges (list(np.array)): Edges of the wake strips of each surface in the Trefftz plane, as arrays
            ``(2 x n_strips + 1)`` with the coordinates along the side force and the lift

    Returns:
        np.array: Square matrix with the size of the total number of strips. The circulation has the sign used in the
        UVLM: the trailing vortex at the first edge of a strip has circulation :math:`\Gamma` along the flow, and the
        one at the second edge :math:`-\Gamma`.
    """
    first = np.hstack([edge[:, :-1] for edge in edges])
    second = np.hstack([edge[:, 1:] for edge in edges])
    width = second - first
    middle = 0.5 * (first + second)

    influence = np.zeros((width.shape[1], width.shape[1]))
    for corner, sign in ((first, 1.), (second, -1.)):
        distance = middle[:, :, np.newaxis] - corner[:, np.newaxis, :]
        influence += sign * np.einsum('ij,ijk->jk', width, distance) / np.sum(distance ** 2, axis=0)
    return influence / (4. * np.pi)


def interaction_error(trailing_edges, circulation, rho):
    """
    Error of the midpoint rule in the drag due to the influence of the surfaces on each other

    The flow of a vortex through a straight strip has an exact solution: it depends on the logarithm of the distances
    from the vortex to the two ends of the strip. Surfaces that are connected, such as the two halves of a wing, are
    left out: the vortices at their common edge cancel each other, at least in part, and must be treated in the same
    way. A gap between the ends of two surfaces of less than 5% of the width of the strip is ignored.

    Args:
        trailing_edges (list(np.array)): Trailing edge of each surface in wind axes (drag, side, lift), as arrays
            ``(3 x n_strips + 1)``
        circulation (list(np.array)): Circulation of the strips of each surface at the trailing edge
        rho (float): Density

    Returns:
        float: Absolute value of the error
    """
    def ends_touch(surface, other):
        width = np.linalg.norm(surface[:, [0, -1]] - surface[:, [1, -2]], axis=0)
        gap = np.linalg.norm(surface[:, [0, -1], np.newaxis] - other[:, np.newaxis, :], axis=0) / width[:, np.newaxis]
        return np.any(gap[:, [0, -1]] < 0.05) or np.any(gap < 1e-6)

    error = 0.
    for i, target in enumerate(trailing_edges):
        for j, source in enumerate(trailing_edges):
            if i == j or ends_touch(target, source) or ends_touch(source, target):
                continue
            distance = np.linalg.norm(target[1:, :, np.newaxis] - source[1:, np.newaxis, :], axis=0)
            # vortices that coincide in the projection may cancel each other
            distance = np.maximum(distance, 1e-12)
            flow = np.log(distance[1:] / distance[:-1]) / (4. * np.pi)
            exact = flow[:, :-1] - flow[:, 1:]
            midpoint = drag_influence([target[1:], source[1:]])[:len(circulation[i]), len(circulation[i]):]
            error += rho * circulation[i].dot(midpoint - exact).dot(circulation[j])
    return abs(error)


def wake_forces(edges, circulation, rho, speed):
    """
    Induced drag, side force and lift from the wake of a steady solution

    Args:
        edges (list(np.array)): See :func:`drag_influence`
        circulation (list(np.array)): Circulation of the wake strips of each surface
        rho (float): Flow density
        speed (float): Flow speed

    Returns:
        list(np.array): One array ``(3 x n_strips)`` per surface with the drag, side force and lift of each strip. The
        drag of a single strip is not the drag of the corresponding section of the wing: only the sum over all surfaces
        has a physical meaning. The side force and the lift neglect the small force on the straight wake.
    """
    gamma = np.hstack(circulation)
    width = np.hstack([np.diff(edge, axis=1) for edge in edges])
    forces = np.vstack((rho * gamma * drag_influence(edges).dot(gamma),
                        rho * speed * gamma * width[1],
                        -rho * speed * gamma * width[0]))
    return np.split(forces, np.cumsum([edge.shape[1] - 1 for edge in edges])[:-1], axis=1)
