"""
Flap polars of the T-Flex (FLEXOP) wing and V-tail for ``PolarCorrection``. See README.md
"""
import os

import h5py as h5
import numpy as np

polar_file = os.path.join(os.path.abspath(os.path.dirname(os.path.realpath(__file__))), 'tflex_polars.h5')
semispan = 3.535
settings = {'cd_from_cl': 'on', 'subtract_inviscid_moment': 'on', 'kinematic_viscosity': 1.46e-5}


def load_section(section, case, source):
    """Arrays of one section: ``w10``, ``w09`` or ``w08`` (wing, 10% to 8% thick) or ``tail``"""
    with h5.File(polar_file, 'r') as h5file:
        polar = {name: h5file[name][:] for name in ('aoa', 'deflection', 'reynolds')}
        polar.update({name: h5file['/'.join((source, case, section, name))][:].astype(float)
                      for name in ('cl', 'cd', 'cm')})
    return polar


def wing_polar(thickness, case='clean', source='nfoil'):
    """Polars of a wing section, linear in the thickness, which is limited to 0.08 to 0.10"""
    thickness = min(max(thickness, 0.08), 0.10)
    sections = [load_section(section, case, source) for section in ('w08', 'w09', 'w10')]
    polar = dict(sections[0])
    for name in ('cl', 'cd', 'cm'):
        lower, upper = (0, 1) if thickness < 0.09 else (1, 2)
        weight = (thickness - 0.08 - 0.01 * lower) / 0.01
        polar[name] = (1. - weight) * sections[lower][name] + weight * sections[upper][name]
    return polar


def add_polars(aero_file, fem_file, case='clean', source='nfoil', wing_airfoil=0, tail_airfoil=1, n_sections=9):
    """
    Adds the polars to the ``aero.h5`` file of a T-Flex model with one airfoil for the wing and one for the tail

    The airfoil of the wing is replaced by ``n_sections`` airfoils with the same camber line, for the change of the
    thickness along the span.

    Args:
        aero_file (str): ``aero.h5`` file. It is changed
        fem_file (str): ``fem.h5`` file of the same case, for the position of the nodes
        case (str): ``clean``, ``ncrit5`` or ``tripped``
        source (str): ``neuralfoil`` or ``nfoil``
        wing_airfoil (int): Index of the wing airfoil
        tail_airfoil (int): Index of the tail airfoil
        n_sections (int): Number of airfoils along the span of the wing, at least 2
    """
    with h5.File(fem_file, 'r') as h5file:
        y = np.abs(h5file['coordinates'][:, 1])[h5file['connectivities'][:]]

    with h5.File(aero_file, 'r+') as h5file:
        airfoils = h5file['airfoil_distribution'][:]
        wing, tail = airfoils == wing_airfoil, airfoils == tail_airfoil
        if not np.all(wing | tail):
            raise ValueError('The model has other airfoils than the wing and the tail, or it already has these polars. '
                             'Write the aero.h5 file again before a new call')
        camber_wing, camber_tail = (h5file['airfoils/{}'.format(i)][:] for i in (wing_airfoil, tail_airfoil))
        new_airfoils = np.zeros_like(airfoils)
        new_airfoils[wing] = np.rint(np.clip(y[wing] / semispan, 0., 1.) * (n_sections - 1))
        new_airfoils[tail] = n_sections
        h5file['airfoil_distribution'][...] = new_airfoils

        for group in ('airfoils', 'polars'):
            if group in h5file:
                del h5file[group]
        for i in range(n_sections + 1):
            h5file['airfoils/{}'.format(i)] = camber_wing if i < n_sections else camber_tail
            polar = (wing_polar(0.10 - 0.02 * i / (n_sections - 1), case, source) if i < n_sections else
                     load_section('tail', case, source))
            for name, values in polar.items():
                h5file['polars/{}/{}'.format(i, name)] = values
