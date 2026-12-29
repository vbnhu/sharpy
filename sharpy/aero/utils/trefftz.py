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
    much larger, and the drag negative, if the vortices of one surface pass close to the strips of another one:
    :func:`wake_influence` avoids this.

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


def wake_influence(trailing_edges, min_distance=np.exp(-2.)):
    """
    Same matrix as :func:`drag_influence`, but with the exact influence of the surfaces on each other

    The flow of a vortex through a straight strip has an exact solution: it depends on the logarithm of the distances
    from the vortex to the two ends of the strip. It is also good for strips that are wider than the distance between two
    surfaces, unless a vortex almost coincides with the end of a strip. A minimum distance limits the influence there.
    With the default value, a strip has the same influence on an identical strip at the same place as on itself, where
    the midpoint rule is used. Surfaces that are connected, such as the two halves of a wing, are treated as one surface,
    with the midpoint rule: the vortices at their common edge cancel each other, at least in part. A gap between the ends
    of two surfaces of less than 5% of the width of the strip is ignored.

    Args:
        trailing_edges (list(np.array)): Trailing edge of each surface in wind axes (drag, side, lift), as arrays
            ``(3 x n_strips + 1)``
        min_distance (float): Lower limit for the distance between a vortex and the end of a strip, as a fraction of the
            mean width of the strips next to them

    Returns:
        np.array: Square matrix with the size of the total number of strips
    """
    def ends_touch(surface, other):
        width = np.linalg.norm(surface[:, [0, -1]] - surface[:, [1, -2]], axis=0)
        gap = np.linalg.norm(surface[:, [0, -1], np.newaxis] - other[:, np.newaxis, :], axis=0) / width[:, np.newaxis]
        return np.any(gap[:, [0, -1]] < 0.05) or np.any(gap < 1e-6)

    def edge_widths(edge):
        strips = np.linalg.norm(np.diff(edge[1:], axis=1), axis=0)
        return 0.5 * (np.append(strips, strips[-1]) + np.append(strips[0], strips))

    influence = drag_influence([edge[1:] for edge in trailing_edges])
    widths = [edge_widths(edge) for edge in trailing_edges]
    first = np.cumsum([0] + [edge.shape[1] - 1 for edge in trailing_edges])
    for i, target in enumerate(trailing_edges):
        for j, source in enumerate(trailing_edges):
            if i == j or ends_touch(target, source) or ends_touch(source, target):
                continue
            distance = np.linalg.norm(target[1:, :, np.newaxis] - source[1:, np.newaxis, :], axis=0)
            limit = 0.5 * min_distance * (widths[i][:, np.newaxis] + widths[j])
            flow = np.log(np.maximum(distance, limit))
            flow = (flow[1:] - flow[:-1]) / (4. * np.pi)
            influence[first[i]:first[i + 1], first[j]:first[j + 1]] = flow[:, :-1] - flow[:, 1:]
    return influence


def interaction_error(trailing_edges, circulation, rho):
    """
    Estimate of the error in the drag from :func:`wake_influence` if the vortices of two surfaces are close to each other

    It is the sum of two parts. The first one is the change without the minimum distance, if vortices almost coincide with
    the ends of strips. The second one is the drag of the parts of the circulation for which the matrix gives a negative
    drag. This is not physical, but it is possible if the strips are wider than the distance between the surfaces.

    Args:
        trailing_edges (list(np.array)): See :func:`wake_influence`
        circulation (list(np.array)): Circulation of the strips of each surface at the trailing edge
        rho (float): Density

    Returns:
        float: Absolute value of the error. Infinite if a vortex is in the middle of a strip
    """
    gamma = np.hstack(circulation)
    influence = wake_influence(trailing_edges)
    if not np.all(np.isfinite(influence)):
        return np.inf
    change = abs(gamma.dot(influence - wake_influence(trailing_edges, 1e-9)).dot(gamma))
    values, vectors = np.linalg.eigh(0.5 * (influence + influence.T))
    return rho * (change - np.minimum(values, 0.).dot(vectors.T.dot(gamma) ** 2))


def wake_forces(edges, circulation, rho, speed, influence=None):
    """
    Induced drag, side force and lift from the wake of a steady solution

    Args:
        edges (list(np.array)): See :func:`drag_influence`
        circulation (list(np.array)): Circulation of the wake strips of each surface
        rho (float): Flow density
        speed (float): Flow speed
        influence (np.array): Matrix from :func:`wake_influence`. By default, the one from :func:`drag_influence`

    Returns:
        list(np.array): One array ``(3 x n_strips)`` per surface with the drag, side force and lift of each strip. The
        drag of a single strip is not the drag of the corresponding section of the wing: only the sum over all surfaces
        has a physical meaning. The side force and the lift neglect the small force on the straight wake.
    """
    gamma = np.hstack(circulation)
    width = np.hstack([np.diff(edge, axis=1) for edge in edges])
    if influence is None:
        influence = drag_influence(edges)
    forces = np.vstack((rho * gamma * influence.dot(gamma),
                        rho * speed * gamma * width[1],
                        -rho * speed * gamma * width[0]))
    return np.split(forces, np.cumsum([edge.shape[1] - 1 for edge in edges])[:-1], axis=1)
