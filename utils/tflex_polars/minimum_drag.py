"""
Trim of T-Flex with the least drag: 4 pairs of flaps, 2 pairs of elevons and the thrust

Needs the public FLEXOP model (https://github.com/ngoiz/flexop_model or a fork). Example:

    python minimum_drag.py ../flexop_model output --speeds 35 55 --case clean --source nfoil

The left and the right surfaces of a pair have the same deflection, positive with the trailing edge down. The reference
has the flaps at zero and is trimmed with both pairs of elevons together. See ``MinimumDragTrim`` and README.md
"""
import argparse
import os
import sys

import configobj
import numpy as np

import sharpy.sharpy_main
import sharpy.utils.algebra as algebra

sys.path.insert(0, os.path.abspath(os.path.dirname(os.path.realpath(__file__))))
import tflex_fuselage
import tflex_polars

# the first index is on the right wing, the second one on the left wing
control_surfaces = {'flap_1': [0, 6], 'flap_2': [1, 7], 'flap_3': [2, 8], 'flap_4': [3, 9],
                    'elevon_1': [4, 10], 'elevon_2': [5, 11]}


def atmosphere(altitude):
    """
    Density and kinematic viscosity of the standard atmosphere below 11 km
    """
    temperature = 288.15 - 0.0065 * altitude
    density = 1.225 * (temperature / 288.15) ** 4.2559
    viscosity = 1.458e-6 * temperature ** 1.5 / (temperature + 110.4)
    return density, viscosity / density


def run(flexop_model, output, speed, altitude=1000., case='clean', source='nfoil', m=8, refinement=1, stiffness=1.,
        fuselage=True, max_flap=8., max_elevon=8., cores=2, name=None, initial=(0., 30.), **settings):
    """
    Args:
        flexop_model (str): Folder of the FLEXOP model
        output (str): Folder for the cases and the results
        speed (float): Airspeed in m/s
        altitude (float): Altitude in m
        case (str): Transition, see README.md. Without viscous drag if empty
        source (str): Source of the polars, see README.md
        m (int): Number of chordwise panels, a multiple of 4
        refinement (int): Multiplier of the number of elements of the wing and the tail
        stiffness (float): Multiplier of the stiffness of the wing
        fuselage (bool): Include the forces of the fuselage
        max_flap (float): Limit of the flaps in degrees
        max_elevon (float): Limit of the elevons in degrees
        cores (int): Number of threads of the UVLM
        name (str): Name of the case
        initial (tuple): Initial angle of attack in degrees and thrust in N
        settings: Other settings of ``MinimumDragTrim``

    Returns:
        tuple: Data of SHARPy at the optimum, and the reference and the optimum (dict)
    """
    sys.path.insert(0, os.path.abspath(flexop_model))
    import flexop

    name = name or 'tflex_{:g}ms_{}'.format(speed, '_'.join((case, source)) if case else 'inviscid').replace('.', 'p')
    route = os.path.abspath(output) + '/' + name + '/'
    os.makedirs(route, exist_ok=True)
    aircraft = flexop.FLEXOP(name, route, route)
    aircraft.clean()
    aircraft.init_structure(sigma=stiffness, n_elem_multiplier=refinement, n_elem_multiplier_tail=refinement,
                            n_elem_multiplier_fuselage=1, lifting_only=True, wing_only=False)
    aircraft.init_aero(m=m, cs_deflection=0.)
    # the direction of the thrust comes from the fem.h5 file
    aircraft.structure.set_thrust(1.)
    aircraft.generate()
    aero_file, fem_file = route + name + '.aero.h5', route + name + '.fem.h5'

    rho, kinematic_viscosity = atmosphere(altitude)
    velocity = {'u_inf': speed, 'u_inf_direction': [1., 0., 0.]}
    coupled = {
        'print_info': 'off', 'max_iter': 100, 'n_load_steps': 1, 'tolerance': 1e-9, 'relaxation_factor': 0.3,
        'structural_solver': 'NonLinearStatic',
        'structural_solver_settings': {'print_info': 'off', 'max_iterations': 150, 'num_load_steps': 1,
                                       'delta_curved': 0.1, 'min_delta': 1e-8, 'gravity_on': 'on', 'gravity': 9.81},
        'aero_solver': 'StaticUvlm',
        'aero_solver_settings': {'print_info': 'off', 'horseshoe': 'on', 'num_cores': cores, 'rho': rho,
                                 'velocity_field_generator': 'SteadyVelocityField', 'velocity_field_input': velocity}}
    if case:
        tflex_polars.add_polars(aero_file, fem_file, case=case, source=source)
        coupled['correct_forces_method'] = 'PolarCorrection'
        coupled['correct_forces_settings'] = {**tflex_polars.settings, 'kinematic_viscosity': kinematic_viscosity}
    if fuselage:
        body, hidden_wing = tflex_fuselage.fuselage_settings(
            os.path.join(flexop_model, 'aeroelastic_properties/fuselage_geometry.csv'), fem_file, rho,
            kinematic_viscosity, velocity)
        coupled['runtime_generators'] = {'SlenderBodyForces': body}
        if case:
            coupled['correct_forces_settings'].update(hidden_wing)

    limits = {group: (np.radians([-1., 1.]) * (max_flap if 'flap' in group else max_elevon)).tolist()
              for group in control_surfaces}
    config = configobj.ConfigObj()
    config.filename = route + name + '.sharpy'
    config['SHARPy'] = {'case': name, 'route': route, 'write_screen': 'off', 'write_log': 'on', 'log_folder': route,
                        'log_file': name + '.log',
                        'flow': ['BeamLoader', 'AerogridLoader', 'MinimumDragTrim', 'DragDistribution']}
    config['BeamLoader'] = {'unsteady': 'on', 'orientation': algebra.euler2quat(np.array([0., 0., 0.]))}
    config['AerogridLoader'] = {'unsteady': 'on', 'aligned_grid': 'on', 'mstar': 1,
                                'wake_shape_generator': 'StraightWake',
                                'wake_shape_generator_input': {'u_inf': speed, 'u_inf_direction': [1., 0., 0.],
                                                               'dt': aircraft.aero.chord_main_root / m / speed}}
    config['MinimumDragTrim'] = {'solver': 'StaticCoupled', 'solver_settings': coupled,
                                 'control_surfaces': control_surfaces, 'trim_surfaces': ['elevon_1', 'elevon_2'],
                                 'bounds': limits, 'initial_alpha': np.radians(initial[0]),
                                 'initial_thrust': initial[1], **settings}
    config['DragDistribution'] = {'S_ref': 2.54}
    config.write()
    data = sharpy.sharpy_main.main(['', config.filename])
    return data, read_trim(data.output_folder + '/minimumdragtrim/trim.csv')


def read_trim(file):
    """
    Returns:
        dict: Values of the reference and of the optimum, by name
    """
    table = np.genfromtxt(file, delimiter=',', names=True, dtype=None, encoding=None)
    return {row['case']: {name: float(row[name]) for name in table.dtype.names[1:]} for row in table}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('flexop_model')
    parser.add_argument('output')
    parser.add_argument('--speeds', type=float, nargs='+', default=[35., 55.])
    parser.add_argument('--altitude', type=float, default=1000.)
    parser.add_argument('--case', default='clean', choices=['clean', 'ncrit5', 'tripped', ''])
    parser.add_argument('--source', default='nfoil', choices=['nfoil', 'neuralfoil'])
    parser.add_argument('--m', type=int, default=8)
    parser.add_argument('--refinement', type=int, default=1)
    parser.add_argument('--max-flap', type=float, default=8.)
    parser.add_argument('--max-elevon', type=float, default=8.)
    parser.add_argument('--cores', type=int, default=2)
    arguments = vars(parser.parse_args())
    for speed in arguments.pop('speeds'):
        _, trim = run(speed=speed, **arguments)
        print('\n{:g} m/s'.format(speed))
        for case, values in trim.items():
            print('{:>10}: '.format(case) + ', '.join('{} {:.2f}'.format(*value) for value in values.items()))
