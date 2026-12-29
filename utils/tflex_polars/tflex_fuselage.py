"""
Fuselage of the public T-Flex (FLEXOP) model for ``SlenderBodyForces``. See README.md
"""
import csv

import h5py as h5
import numpy as np

half_width_at_wing = 0.144


def load_geometry(geometry_file):
    """
    Cross-sections from ``aeroelastic_properties/fuselage_geometry.csv`` of the public FLEXOP model

    Returns:
        tuple: Distance from the nose, half width and half height
    """
    with open(geometry_file, encoding='utf-8-sig') as file:
        rows = [row for row in csv.reader(file, delimiter=';')][1:]
    top_view, side_view = (np.array([[float(row[i]), float(row[i + 1])] for row in rows if len(row) > i + 1 and row[i]])
                           for i in (0, 2))
    top_view = top_view[np.argsort(top_view[:, 0])]
    # both contours start at the nose and end at the tail
    ends = np.isin(side_view[:, 0], (side_view[:, 0].min(), side_view[:, 0].max()))
    upper, lower = side_view[(side_view[:, 1] >= 0.) | ends], side_view[(side_view[:, 1] <= 0.) | ends]
    upper, lower = upper[np.argsort(upper[:, 0])], lower[np.argsort(lower[:, 0])]
    position = np.linspace(0., top_view[-1, 0], 101)
    half_width = np.interp(position, top_view[:, 0], np.abs(top_view[:, 1]))
    half_height = 0.5 * (np.interp(position, *upper.T) - np.interp(position, *lower.T))
    for contour in (half_width, half_height):
        contour[[0, -1]] = 0.
    return position, half_width, half_height


def fuselage_settings(geometry_file, fem_file, rho, kinematic_viscosity, velocity_field_input, **settings):
    """
    Settings for the generators

    Args:
        geometry_file (str): Cross-sections of the fuselage, see ``load_geometry``
        fem_file (str): ``fem.h5`` file of the model, with the tail and the fuselage beam
        rho (float): Air density
        kinematic_viscosity (float): Kinematic viscosity of the air
        velocity_field_input (dict): Settings of the ``SteadyVelocityField``
        settings: Other settings of ``SlenderBodyForces``

    Returns:
        tuple: Settings of ``SlenderBodyForces``, and settings of ``PolarCorrection`` that remove the wing and the tail
        inside the fuselage
    """
    with h5.File(fem_file, 'r') as h5file:
        coordinates, connectivities = h5file['coordinates'][:], h5file['connectivities'][:]
        beam_number = h5file['beam_number'][:]
    nodes = np.unique(connectivities[beam_number == 2])
    nodes = nodes[np.argsort(coordinates[nodes, 0])]
    position, half_width, half_height = load_geometry(geometry_file)
    hidden = {}
    for beam in (0, 1, 3, 4):
        surface = np.unique(connectivities[beam_number == beam])
        surface = surface[np.argsort(np.abs(coordinates[surface, 1]))]
        if beam < 2:
            distance = np.abs(coordinates[surface, 1])
            radius = half_width_at_wing
        else:
            # elliptic cross-section at the root of the tail, which is on the axis. The sweep of the tail is neglected
            distance = np.hypot(*coordinates[surface, 1:].T)
            x_root = coordinates[surface[0], 0] - coordinates[nodes[0], 0]
            y, z = np.abs(coordinates[surface[-1], 1:]) / distance[-1]
            radius = 1. / np.hypot(y / np.interp(x_root, position, half_width),
                                   z / np.interp(x_root, position, half_height))
        # the strip of a node reaches halfway to its neighbours
        limits = np.hstack((distance[0], 0.5 * (distance[1:] + distance[:-1]), distance[-1]))
        fraction = np.clip((radius - limits[:-1]) / np.diff(limits), 0., 1.)
        hidden.update({int(node): float(value) for node, value in zip(surface, fraction) if value > 1e-6})
    return {'nodes': nodes.tolist(), 'position': position.tolist(), 'half_width': half_width.tolist(),
            'half_height': half_height.tolist(), 'rho': rho, 'kinematic_viscosity': kinematic_viscosity,
            'velocity_field_input': dict(velocity_field_input), **settings}, \
        {'skip_nodes': list(hidden), 'skip_fraction': list(hidden.values())}
