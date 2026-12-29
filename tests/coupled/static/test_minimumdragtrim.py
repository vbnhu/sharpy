import os
import shutil
import unittest
from types import SimpleNamespace

import h5py as h5
import numpy as np
import scipy.optimize

import sharpy.aero.utils.trefftz as trefftz
import sharpy.cases.templates.flying_wings as wings
import sharpy.sharpy_main
import sharpy.utils.algebra as algebra
import sharpy.utils.settings as settings_utils
from sharpy.aero.utils.airfoilpolars import FlapPolar, Polar
from sharpy.solvers.minimumdragtrim import MinimumDragTrim, SectionDrag
from sharpy.solvers.staticcoupled import StaticCoupled


class TestMinimumDragTrim(unittest.TestCase):
    """Elastic flying wing with three pairs of flaps. The outer ones trim the reference"""

    route = os.path.abspath(os.path.dirname(os.path.realpath(__file__))) + '/cases_minimumdragtrim/'
    u_inf = 10.
    rho = 1.225
    pairs = {'inner': [0, 3], 'middle': [1, 4], 'outer': [2, 5]}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.route, ignore_errors=True)

    @staticmethod
    def section_drag(deflection, cl):
        """The minimum moves to higher lift with the deflection"""
        return 0.01 + 0.03 * (cl - 0.1 - 2. * deflection) ** 2 + 0.2 * deflection ** 2

    def add_flaps(self, file, polars):
        with h5.File(file, 'r+') as h5file:
            surface = h5file['surface_distribution'][:]
            control_surface = np.full(h5file['chord'].shape, -1)
            for i_surf in (0, 1):
                # from the root to the tip: the elements of the second surface start at the tip
                elements = np.flatnonzero(surface == i_surf)[::1 - 2 * i_surf]
                for i, part in enumerate(np.array_split(elements, 4)[1:]):
                    control_surface[part] = 3 * i_surf + i
            for name, value in (('control_surface', control_surface), ('control_surface_type', np.zeros(6, dtype=int)),
                                ('control_surface_deflection', np.zeros(6)),
                                ('control_surface_chord', np.ones(6, dtype=int))):
                del h5file[name]
                h5file[name] = value
            if polars:
                aoa, deflection = np.linspace(-0.2, 0.2, 41), np.linspace(-0.2, 0.2, 41)
                cl = 2. * np.pi * aoa + 3. * deflection[:, np.newaxis]
                for airfoil in h5file['airfoils']:
                    polar = h5file.create_group('polars/' + airfoil)
                    polar['aoa'], polar['deflection'], polar['reynolds'] = aoa, deflection, np.array([1e6])
                    polar['cl'] = cl[np.newaxis]
                    polar['cd'] = self.section_drag(deflection[:, np.newaxis], cl)[np.newaxis]
                    polar['cm'] = 0. * cl[np.newaxis]

    def run_case(self, name, polars=False, changes=(), **trim_settings):
        """
        Args:
            changes (list): Functions that change the solver before the run

        Returns:
            tuple: Solver, with the state of the last solution, and the files with the trims and all the solutions
        """
        route = self.route + name
        os.makedirs(route, exist_ok=True)
        wing = wings.FlyingWing(M=4, N=20, Mstar_fact=1, u_inf=self.u_inf, alpha=0., aspect_ratio=8, rho=self.rho,
                                b_ref=8., main_chord=1., sweep=12., roll=0., RollNodes=False, n_surfaces=2, route=route,
                                case_name=name)
        wing.clean_test_files()
        wing.update_derived_params()
        wing.generate_aero_file()
        wing.generate_fem_file()
        self.add_flaps(route + '/' + name + '.aero.h5', polars)
        with h5.File(route + '/' + name + '.fem.h5', 'r+') as h5file:
            # the direction of the thrust, and a centre of gravity close to the centre of lift
            h5file['app_forces'][0, 1] = 1.
            h5file['lumped_mass_position'][0] = [0., -0.3, 0.]
        solver_settings = {
            'structural_solver': 'NonLinearStatic',
            'structural_solver_settings': {'gravity_on': 'on', 'gravity': 9.81, 'min_delta': 1e-9},
            'aero_solver': 'StaticUvlm',
            'aero_solver_settings': {'horseshoe': 'on', 'rho': self.rho,
                                     'velocity_field_generator': 'SteadyVelocityField',
                                     'velocity_field_input': {'u_inf': self.u_inf, 'u_inf_direction': [1., 0., 0.]}},
            'tolerance': 1e-9, 'relaxation_factor': 0.}
        if polars:
            solver_settings['correct_forces_method'] = 'PolarCorrection'
            solver_settings['correct_forces_settings'] = {'cd_from_cl': 'on'}
        settings = {
            'SHARPy': {'case': name, 'route': route, 'write_screen': 'off', 'write_log': 'off',
                       'log_folder': route + '/output', 'log_file': name + '.log',
                       'flow': ['BeamLoader', 'AerogridLoader']},
            'BeamLoader': {'orientation': algebra.euler2quat(np.zeros(3))},
            'AerogridLoader': {'aligned_grid': 'on', 'mstar': 1, 'freestream_dir': [1., 0., 0.],
                               'wake_shape_generator': 'StraightWake',
                               'wake_shape_generator_input': {'u_inf': self.u_inf, 'u_inf_direction': [1., 0., 0.],
                                                              'dt': wing.dt}}}
        wing.settings_to_config(settings)
        data = sharpy.sharpy_main.main(['', route + '/' + name + '.sharpy'])

        solver = MinimumDragTrim()
        solver.initialise(data, {
            'print_info': False, 'solver': 'StaticCoupled', 'solver_settings': solver_settings,
            'control_surfaces': self.pairs, 'trim_surfaces': ['outer'], 'initial_alpha': 0.05,
            'initial_thrust': 1., 'angle_tolerance': 1e-4, 'force_tolerance': 1e-3, 'moment_tolerance': 1e-3,
            **trim_settings})
        for change in changes:
            change(solver)
        solver.run()
        tables = [np.genfromtxt(data.output_folder + '/minimumdragtrim/' + file, delimiter=',', names=True,
                                dtype=None, encoding=None) for file in ('trim.csv', 'iterations.csv')]
        return solver, tables

    def test_optimum(self):
        for polars in (False, True):
            with self.subTest(polars=polars):
                solver, (trim, iterations) = self.run_case('polars' if polars else 'inviscid', polars=polars)
                reference, optimum = trim
                self.assertEqual(reference['inner'], 0.)
                self.assertEqual(reference['middle'], 0.)
                for name in ('fx', 'fz', 'my'):
                    np.testing.assert_allclose(trim[name], 0., atol=2e-3)
                np.testing.assert_allclose(trim['thrust'], trim['drag'], rtol=0.03)
                self.assertLess(optimum['drag'], reference['drag'] * (0.99 if polars else 0.999))
                self.assertGreater(min(abs(optimum[name]) for name in ('inner', 'middle', 'outer')), 0.1)

                self.assertTrue(solver.solver.settings['strict_convergence'])

                # the data have the optimum, and the two sides have the same deflections
                deflections = solver.data.aero.data_dict['control_surface_deflection']
                for i, name in enumerate(self.pairs):
                    np.testing.assert_allclose(np.degrees(deflections[self.pairs[name]]), optimum[name])
                y_force = sum(forces[1].sum() for forces in solver.data.aero.timestep_info[-1].forces)
                self.assertAlmostEqual(y_force, 0., delta=0.1)

                # other trimmed solutions of SHARPy have more drag
                x, state = solver.optimum
                n_solutions = len(iterations)
                step = np.radians(2.)
                for direction in ([1., 0.], [0., 1.], [1., 1.], [1., -1.]):
                    for sign in (-1., 1.):
                        start = x.copy()
                        start[1:3] += sign * step * np.array(direction)
                        columns = np.zeros((5, 3))
                        columns[[0, 3, 4], [0, 1, 2]] = 1.
                        for _ in range(3):
                            other = solver.model.x.copy()
                            other[1:3] = start[1:3]
                            residual = solver.model.residual(other)
                            other -= columns.dot(np.linalg.solve(solver.model.jacobian['residual'].T.dot(columns), residual))
                            other_state = solver.evaluate(other)
                            solver.model.move(other, other_state)
                        self.assertLess(np.abs(other_state['residual']).max(), 1e-3)
                        self.assertGreater(other_state['drag'], state['drag'] * (1. + 1e-5))
                self.assertLess(n_solutions, 60)

    def test_model(self):
        """The model gives the drag of another solution"""
        solver, _ = self.run_case('model', polars=True, max_refresh=0)
        x, state = solver.optimum
        solver.model.move(x, state)
        self.assertAlmostEqual(solver.model.drag(x), state['drag'])
        other = x + np.radians([0.5, 2., -2., 1., 0.])
        predicted = solver.model.drag(np.array([x, other]).T)
        self.assertAlmostEqual(predicted[0], state['drag'])
        drag = solver.evaluate(other)['drag']
        self.assertGreater(abs(drag / state['drag'] - 1.), 0.02)
        self.assertAlmostEqual((predicted[1] - state['drag']) / (drag - state['drag']), 1., delta=0.05)

    def test_bounds(self):
        limits = np.radians(0.5)
        bounds = {'inner': [-limits, limits], 'middle': [0., 0.]}
        solver, (trim, _) = self.run_case('bounds', bounds=bounds, max_refresh=0)
        self.assertEqual(trim['middle'][1], 0.)
        self.assertAlmostEqual(trim['inner'][1], -0.5, places=3)
        self.assertLess(trim['drag'][1], trim['drag'][0])

        # the outer flaps cannot trim alone
        bounds['outer'] = [-limits, limits]
        with self.assertRaisesRegex(RuntimeError, 'no trim within the bounds'):
            self.run_case('no_trim', bounds=bounds, max_refresh=0)

    def test_wrong_settings(self):
        for settings in ({'trim_surfaces': []}, {'trim_surfaces': ['tail']}, {'bounds': {'tail': [0., 1.]}},
                         {'initial_deflection': {'tail': 0.}}, {'bounds': {'inner': [0.1, -0.1]}},
                         {'control_surfaces': {'outer': [2, 5], 'inner': [0, 2]}}, {'thrust_nodes': [1]},
                         {'solver': 'StaticUvlm', 'solver_settings': {
                             'velocity_field_input': {'u_inf': 10., 'u_inf_direction': [1., 0., 0.]}}}):
            with self.subTest(settings), self.assertRaises(ValueError):
                self.run_case('wrong', **settings)

    def test_no_equilibrium(self):
        def stop_early(solver):
            solver.solver.settings['max_iter'] = 1

        with self.assertRaisesRegex(RuntimeError, 'no aeroelastic equilibrium'):
            self.run_case('no_equilibrium', changes=[stop_early])

    def test_modal_results(self):
        def add_modes(solver):
            solver.data.structure.timestep_info[-1].modal = {'freq': np.ones(1)}

        solver, _ = self.run_case('modal', changes=[add_modes], max_refresh=0)
        self.assertEqual(solver.data.structure.timestep_info[-1].modal, {'freq': np.ones(1)})


class TestConvergence(unittest.TestCase):

    def test_same_norm(self):
        """Another shape with the same norm of the positions, and a rotation of the lattice only"""
        solver = StaticCoupled()
        solver.settings = {'max_iter': 10, 'tolerance': 1e-9, 'strict_convergence': True,
                           'nonlifting_body_interactions': False}
        solver.print_info = False
        node, chord = np.array([[0., 1., 0.1]]), np.array([[[0., 1.]], [[0., 0.]], [[0., 0.]]])
        down, twisted = node * [1., 1., -1.], chord + [[[0., 0.]], [[0., 0.]], [[0., 0.1]]]
        for i, (pos, zeta, converged) in enumerate(((node, chord, False), (down, chord, False), (down, chord, True),
                                                    (down, twisted, False), (down, twisted, True))):
            with self.subTest(i):
                solver.data = SimpleNamespace(
                    ts=0, structure=SimpleNamespace(timestep_info=[SimpleNamespace(pos=pos)]),
                    aero=SimpleNamespace(timestep_info=[SimpleNamespace(zeta=[zeta])]))
                self.assertEqual(solver.convergence(i, 0), converged)
                self.assertEqual(solver.converged, converged)

        solver.data.aero.timestep_info[0].zeta = [np.nan * twisted]
        self.assertFalse(solver.convergence(5, 0))

    def test_nonlifting_body(self):
        solver = StaticCoupled()
        solver.settings = {'max_iter': 10, 'tolerance': 1e-9, 'strict_convergence': True,
                           'nonlifting_body_interactions': True}
        solver.print_info = False
        for i, (angle, converged) in enumerate(((0., False), (0.1, False), (0.1, True))):
            grid = SimpleNamespace(zeta=[0.15 * np.array([[[0.]], [[np.cos(angle)]], [[np.sin(angle)]]])])
            solver.data = SimpleNamespace(
                ts=0, structure=SimpleNamespace(timestep_info=[SimpleNamespace(pos=np.array([[0., 1., 0.1]]))]),
                aero=SimpleNamespace(timestep_info=[SimpleNamespace(zeta=[np.ones((3, 1, 2))])]),
                nonlifting_body=SimpleNamespace(timestep_info=[grid]))
            self.assertEqual(solver.convergence(i, 0), converged)


class AnalyticTrim(MinimumDragTrim):
    """
    An elevator and flaps, with functions of the variables instead of the aeroelastic solution. The wake has two
    strips.
    """

    def __init__(self, bounds, residual, circulation=None, body=None):
        super().__init__()
        self.functions = residual, circulation or (lambda x: np.zeros(2)), body or (lambda x: 0.)
        self.names = ['elevator'] + ['flap_{}'.format(i) for i in range(1, len(bounds))]
        self.settings = {'control_surfaces': {name: [i] for i, name in enumerate(self.names)},
                         'trim_surfaces': ['elevator'], 'print_info': False}
        settings_utils.to_custom_types(self.settings, self.settings_types, self.settings_default, no_ctype=True)
        self.bounds = np.array(bounds)
        self.steps = np.array([0.0087] * (len(bounds) + 1) + [1.])
        time_step = SimpleNamespace(gamma=[np.zeros((1, 2))])
        self.data = SimpleNamespace(aero=SimpleNamespace(timestep_info=[time_step]),
                                    structure=SimpleNamespace(timestep_info=[time_step]))
        self.postprocessor = SimpleNamespace(aero_settings={'rho': 1.})

    def evaluate(self, x):
        residual, circulation, body = self.functions
        gamma, edges = circulation(x), np.array([[0., 0., 0.], [0., 1., 2.], [0., 0., 0.]])
        induced = gamma.dot(trefftz.wake_influence([edges])).dot(gamma)
        state = {'residual': np.zeros(3), 'circulation': gamma, 'edges': edges, 'induced': induced, 'body': body(x),
                 'drag': induced + body(x)}
        state['residual'] = np.array(residual(x, state['drag']))
        self.history.append((x, state))
        return state

    def write_files(self):
        pass


class TestSearch(unittest.TestCase):
    """Cases with a known optimum"""
    limits = [-0.14, 0.14]

    def test_curved_circulation(self):
        """The derivatives at the start lead to a trim with more drag than the reference"""
        def circulation(x):
            ratio = 0.1 + (x[2] - 0.02) ** 2
            return 10. * np.array([1. + ratio, 1. - ratio])

        solver = AnalyticTrim([self.limits] * 2, lambda x, drag: [x[3] - drag, x[0], x[1]], circulation)
        solver.run()
        self.assertLess(solver.optimum[1]['drag'], solver.reference[1]['drag'])
        minimum = solver.evaluate(np.array([0., 0., 0.02, 0.]))['drag']
        self.assertAlmostEqual(solver.optimum[1]['drag'], minimum, delta=1e-3)

    def test_elevator_with_little_effect(self):
        """The elevator moves four times as far as the flap. The first optimum of the model has more drag"""
        def circulation(x):
            ratio = 0.1 + (x[2] - 0.01) ** 2
            return 10. * np.array([1. + ratio, 1. - ratio])

        solver = AnalyticTrim([self.limits] * 2, lambda x, drag: [x[3] - drag, x[0], x[1] + 4. * x[2]], circulation)
        solver.run()
        self.assertLess(solver.optimum[1]['drag'], solver.reference[1]['drag'])
        minimum = solver.evaluate(np.array([0., -0.04, 0.01, 0.]))['drag']
        self.assertAlmostEqual(solver.optimum[1]['drag'], minimum, delta=1e-3)

    def test_elevator_against_three_flaps(self):
        """The elevator has the largest effect and moves more than each flap"""
        def circulation(x):
            ratio = 0.1 + 30. * (x[2:5].mean() - 0.03) ** 2
            return 10. * np.array([1. + ratio, 1. - ratio])

        solver = AnalyticTrim([self.limits] * 4,
                              lambda x, drag: [x[5] - drag, 100. * x[0], 100. * (x[1] + 0.8 * x[2:5].sum())],
                              circulation, lambda x: 20. * np.ptp(x[2:5]) ** 2)
        solver.run()
        minimum = solver.evaluate(np.array([0., -0.072, 0.03, 0.03, 0.03, 0.]))['drag']
        self.assertAlmostEqual(solver.optimum[1]['drag'], minimum, delta=1e-3)

    def test_optimum_at_the_bound(self):
        """The trims exceed the bound of the elevator several times on the way to the optimum"""
        def elevator(flap):
            return 0.1399 + 0.004 * flap + 0.1 * flap ** 2 + 1.5 * flap ** 3

        solver = AnalyticTrim([self.limits] * 2,
                              lambda x, drag: [x[3] - drag, 1e5 * x[0], 1e5 * (x[1] - elevator(x[2]))],
                              body=lambda x: 20. - 10. * x[2])
        solver.run()
        flap = scipy.optimize.brentq(lambda value: elevator(value) - 0.14, 0., 0.1)
        self.assertAlmostEqual(solver.optimum[0][2], flap, delta=1e-3)
        self.assertLessEqual(solver.optimum[0][1], 0.14 + 2e-6)

    def test_against_all_trims(self):
        """Random functions with one minimum, compared to the trims for all the deflections of the flap"""
        rng = np.random.default_rng(1)
        for i in range(20):
            with self.subTest(i):
                a, b, c, d = rng.uniform(-1., 1., 4)

                def residual(x, drag):
                    return [x[3] - drag, 50. * x[0] - 0.5 + 10. * a * x[2] + 100. * x[0] * x[2],
                            x[1] + 5. * x[0] + 0.5 * b * x[2] + x[1] ** 2 - 0.05]

                def body(x):
                    return 20. + 100. * (x[2] - 0.1 * c) ** 2 + 60. * (x[1] - 0.05 * d) ** 2 + 5. * x[0] * a

                solver = AnalyticTrim([self.limits] * 2, residual, body=body)
                solver.run()
                start, drags = np.zeros(2), []
                for flap in np.linspace(*self.limits, 141):
                    start = scipy.optimize.fsolve(lambda v: residual([v[0], v[1], flap, 0.], 0.)[1:], start)
                    if np.abs(start[1]) <= self.limits[1]:
                        drags.append(body([*start, flap, 0.]))
                self.assertLess(solver.optimum[1]['drag'], min(drags) + 6e-3)
                self.assertLessEqual(solver.optimum[1]['drag'], solver.reference[1]['drag'])

    def test_minimum_between_two_derivative_points(self):
        """The finite differences give no gradient, or one with the wrong sign"""
        for optimum in (0.00435, 0.003, -0.002):
            def circulation(x):
                ratio = 0.1 + 40. * (x[2] - optimum) ** 2
                return 10. * np.array([1. + ratio, 1. - ratio])

            for functions in ({'circulation': circulation}, {'body': lambda x: 20. + 1000. * (x[2] - optimum) ** 2}):
                with self.subTest(optimum=optimum, function=list(functions)):
                    solver = AnalyticTrim([self.limits] * 2, lambda x, drag: [x[3] - drag, x[0], x[1]], **functions)
                    solver.run()
                    minimum = solver.evaluate(np.array([0., 0., optimum, 0.]))['drag']
                    self.assertAlmostEqual(solver.optimum[1]['drag'], minimum, delta=2e-3)
                    self.assertTrue(solver.converged)

    def test_check_at_the_bound_of_the_elevator(self):
        """The check of the optimum keeps the flap that it moves, although the elevator is at its bound"""
        def one_flap(x, drag):
            return [x[3] - drag, x[0], x[1] - 0.1395 - 0.5 * x[2]]

        def two_flaps(x, drag):
            return [x[4] - drag, x[0], x[1] - 0.14 - 0.8 * x[2] - 0.5 * x[3]]

        def drag_of_two_flaps(x):
            return 20. + 1000. * (x[2] - 0.00435) ** 2 + 100. * (x[3] - 0.00435) ** 2

        # the slope is only negative between the start and 0.0009, which is closer than the steps of the derivatives
        # moving one flap back is not enough: the others have to compensate each other along the bound
        def three_groups(x, drag):
            return [x[4] - drag, x[0], x[1] + 0.9 * x[2] + 0.5 * x[3] - 0.14]

        def drag_of_three_groups(x):
            return 20. + 100. * abs(x[2] + 0.0009) + 1500. * (x[3] - 0.00162) ** 2 + 20. * (0.14 - x[1])

        # the cheapest way to compensate the first flap is the one with the least effect
        def four_groups(x, drag):
            return [x[5] - drag, x[0], x[1] - 0.14 - 0.8 * x[2] - 0.6 * x[3] - 0.4 * x[4]]

        def drag_of_four_groups(x):
            return 20. + 1000. * np.dot([0.8, 0.6, 0.04], (np.array(x[2:5]) - 0.00435) ** 2)

        cases = ((2, one_flap, lambda x: 20. + 15. * abs(x[2] - 0.0009), 20.),
                 (3, two_flaps, drag_of_two_flaps,
                  scipy.optimize.minimize_scalar(lambda f: drag_of_two_flaps([0., 0., f, -1.6 * f])).fun),
                 (3, three_groups, drag_of_three_groups, 20.),
                 (4, four_groups, drag_of_four_groups, scipy.optimize.minimize(
                     lambda v: 1e3 * drag_of_four_groups([0., 0., *v]), np.zeros(3), method='SLSQP',
                     constraints={'type': 'ineq', 'fun': lambda v: -np.dot([0.8, 0.6, 0.4], v)}).fun / 1e3))
        for n, residual, body, minimum in cases:
            with self.subTest(residual.__name__):
                solver = AnalyticTrim([self.limits] * n, residual, body=body)
                solver.run()
                self.assertTrue(solver.converged)
                self.assertTrue(solver.is_allowed(solver.optimum))
                # one of the slopes is 100 N/rad, and the smallest step is 5e-4
                self.assertAlmostEqual(solver.optimum[1]['drag'], minimum, delta=1e-2)

    def test_wrong_direction_at_the_bound(self):
        """
        The elevator and the flap start at their bounds. The flap can move, but the derivatives from the finite
        differences say that the elevator would leave its bound
        """
        limit = np.radians(8.)

        def residual(x, drag):
            change = x[2] + limit
            return [x[3] - drag, 100. * x[0], 1000. * (x[1] - limit + 0.02 * change - 3. * change ** 2)]

        solver = AnalyticTrim([[-limit, limit]] * 2, residual, body=lambda x: 20. - 20. * (x[2] + limit))
        solver.settings['initial_deflection'] = {'elevator': limit, 'flap_1': -limit}
        solver.run()
        self.assertTrue(solver.converged)
        self.assertAlmostEqual(solver.optimum[1]['drag'], 20. - 20. * 0.02 / 3., delta=1e-2)

    def test_trial_without_a_trim(self):
        """The first step of the check has no trim. This does not end the search, and the deflections stay small"""
        def residual(x, drag):
            return [x[4] - drag, 100. * x[0], 1000. * (x[1] - 0.14 - 0.8 * x[2] - 0.05 * x[3] - 0.2 * x[3] ** 2)]

        solver = AnalyticTrim([self.limits] * 3, residual, body=lambda x: 20. + 100. * (x[2] ** 2 + x[3] ** 2))
        solver.settings['initial_deflection'] = {'elevator': 0.14}
        solver.run()
        self.assertTrue(solver.converged)
        self.assertAlmostEqual(solver.optimum[1]['drag'], 20., delta=1e-3)
        self.assertLess(max(np.abs(x[1:-1]).max() for x, _ in solver.history), 0.2)

    def test_start_at_the_bound(self):
        """The search starts exactly at a bound that SciPy finds outside after rounding"""
        for limits in ([-0.14, 0.02], [-0.04, 0.11], [-0.01, 0.1]):
            with self.subTest(limits):
                solver = AnalyticTrim([self.limits, limits], lambda x, drag: [x[3] - drag, x[0], x[1]],
                                      body=lambda x: 20. + 10. * x[2])
                solver.settings['initial_deflection'] = {'flap_1': limits[0]}
                solver.run()
                self.assertAlmostEqual(solver.optimum[0][2], limits[0])

    def test_angle_tolerance(self):
        """The last check has steps of the tolerance"""
        solver = AnalyticTrim([self.limits] * 2, lambda x, drag: [x[3] - drag, x[0], x[1]],
                              body=lambda x: 20. + 1e4 * (x[2] - 0.0005) ** 2)
        solver.run()
        self.assertAlmostEqual(solver.optimum[1]['drag'], 20., delta=1e-3)

    def test_solution_that_changes(self):
        """The solution at the same point has another residual and more drag when it is repeated"""
        solver = AnalyticTrim([self.limits] * 2, lambda x, drag: [x[3] - drag, x[0], x[1]],
                              body=lambda x: 20. + 100. * (x[2] - 0.05) ** 2)
        evaluate = solver.evaluate

        def evaluate_with_memory(x):
            repeated = any(np.array_equal(x, other) for other, _ in solver.history)
            state = evaluate(x)
            if repeated:
                state['residual'][0] += 0.03
            return state

        solver.evaluate = evaluate_with_memory
        solver.run()
        self.assertTrue(solver.is_trimmed(solver.optimum[1]))
        self.assertTrue(solver.is_trimmed(solver.history[-1][1]))
        self.assertIs(solver.history[-1][0], solver.optimum[0])
        self.assertAlmostEqual(solver.optimum[1]['drag'], 20., delta=2e-3)

        # more drag when it is repeated
        solver = AnalyticTrim([self.limits] * 2, lambda x, drag: [x[3] - drag, x[0], x[1]], body=lambda x: 20.)
        evaluate = solver.evaluate

        def evaluate_with_more_drag(x):
            repeated = any(np.array_equal(x, other) for other, _ in solver.history)
            state = evaluate(x)
            state['drag'] += 0.005 * repeated
            return state

        solver.evaluate = evaluate_with_more_drag
        with self.assertRaisesRegex(RuntimeError, 'does not give the same optimum'):
            solver.run()

    def test_outside_the_polars(self):
        """The drag falls, but the polars end at 0.05"""
        solver = AnalyticTrim([self.limits] * 2, lambda x, drag: [x[3] - drag, x[0], x[1]],
                              body=lambda x: 20. - 10. * x[2])
        evaluate = solver.evaluate

        def evaluate_in_range(x, end=0.05):
            state = evaluate(x)
            state['in_range'] = float(x[2] <= end)
            return state

        solver.evaluate = evaluate_in_range
        solver.run()
        self.assertEqual(solver.optimum[1]['in_range'], 1.)
        self.assertAlmostEqual(solver.optimum[0][2], 0.05, delta=2e-3)

        solver.evaluate = lambda x: evaluate_in_range(x, -1.)
        with self.assertRaisesRegex(RuntimeError, 'no trim within the bounds'):
            solver.run()

    def test_slow_approach_to_the_bound(self):
        """The first trims exceed the bound of the elevator, by less each time"""
        solver = AnalyticTrim([self.limits] * 2,
                              lambda x, drag: [x[3] - drag, x[0],
                                               1000. * (x[1] - 0.1404 + 0.005 * x[2] - 0.015 * x[2] ** 2)],
                              body=lambda x: 20. + 10. * x[2])
        solver.run()
        self.assertTrue(solver.is_allowed(solver.optimum))
        flap = scipy.optimize.brentq(lambda value: 0.0004 - 0.005 * value + 0.015 * value ** 2, 0.08, 0.14)
        self.assertAlmostEqual(solver.optimum[0][2], flap, delta=3e-3)

    def test_no_effect_on_the_moment(self):
        """Clear errors if the groups cannot trim"""
        solver = AnalyticTrim([[0., 0.], self.limits], lambda x, drag: [x[3] - drag, x[0], x[1] + 0.025])
        with self.assertRaisesRegex(RuntimeError, 'no effect on the pitching moment'):
            solver.run()
        solver = AnalyticTrim([self.limits] * 2, lambda x, drag: [x[3] - drag, x[0], x[2] + 0.025])
        with self.assertRaisesRegex(RuntimeError, 'trim_surfaces cannot trim'):
            solver.run()

        # the lift and the moment are not independent
        for flap in (0., 1.):
            solver = AnalyticTrim([[0., 0.], self.limits],
                                  lambda x, drag: [x[3] - drag, 100. * x[0] + flap * x[2],
                                                   100. * x[0] + flap * x[2] + 100. * x[1]])
            with self.assertRaisesRegex(RuntimeError, 'cannot trim'):
                solver.run()

        def moment(elevator):
            return np.interp(elevator, [0., 0.01, 0.05, 0.1], [0., 0.01, 0.15, 0.])

        solver = AnalyticTrim([self.limits] * 2, lambda x, drag: [x[3] - drag, x[0], moment(x[1]) + x[2] - 0.1])
        with self.assertRaisesRegex(RuntimeError, 'no trim of the reference'):
            solver.run()

    def test_small_travel(self):
        """No solution is outside the bounds of a flap that moves less than the steps"""
        for limits in ([0., 0.0004], [-0.001, 0.0004], [-0.0004, 0.]):
            with self.subTest(limits):
                solver = AnalyticTrim([self.limits, limits], lambda x, drag: [x[3] - drag, x[0], x[1]],
                                      body=lambda x: 20. - 100. * x[2])
                solver.run()
                self.assertAlmostEqual(solver.optimum[0][2], limits[1])
                flaps = np.array([x[2] for x, _ in solver.history])
                self.assertGreaterEqual(flaps.min(), limits[0] - 1e-9)
                self.assertLessEqual(flaps.max(), limits[1] + 1e-9)

    def test_fixed_elevator(self):
        """The flap has to trim, although the elevator has more effect"""
        solver = AnalyticTrim([[0., 0.], self.limits], lambda x, drag: [x[3] - drag, x[0], x[1] + 0.025 - 0.5 * x[2]],
                              body=lambda x: 20. - 10. * x[2])
        solver.run()
        np.testing.assert_allclose(solver.optimum[0][1:3], [0., 0.05], atol=1e-4)

    def test_elevator_at_the_bound(self):
        """A large gain for a small excess over the bound"""
        solver = AnalyticTrim([self.limits] * 2, lambda x, drag: [x[3] - drag, x[0], x[1] - 0.14 - 0.001 * x[2]],
                              body=lambda x: 20. - 10. * x[2])
        solver.run()
        self.assertAlmostEqual(solver.optimum[0][2], 0., delta=2e-3)
        self.assertLessEqual(solver.optimum[0][1], 0.14 + 2e-6)

    def test_derivatives_of_the_residual(self):
        """An update keeps the effect of the thrust, and is left out if the variables could not trim any more"""
        solver = AnalyticTrim([self.limits] * 2, lambda x, drag: [x[3] - drag, x[0], x[1] - 5. * x[1] ** 2])
        x = np.zeros(4)
        model = solver.linearise(x)
        derivatives = model.jacobian['residual'].copy()
        for elevator, is_updated in ((0.02, True), (0.15, False)):
            other = np.array([0., elevator, 0., 30.])
            model.move(other, solver.evaluate(other))
            np.testing.assert_allclose(model.jacobian['residual'][-1], [1., 0., 0.], atol=1e-12)
            self.assertEqual(model.jacobian['residual'][1, 2] < derivatives[1, 2] - 0.01, is_updated)
            model = solver.linearise(x)


class TestSectionDrag(unittest.TestCase):

    def test_against_polars(self):
        """Same drag as the correction of the forces"""
        aoa, deflection = np.radians(np.linspace(-15., 15., 61)), np.radians([-8., -4., -2., 0., 2., 4., 8.])
        cl = 1.4 * np.sin(2. * np.pi * (aoa + 0.5 * deflection[:, np.newaxis] + 0.03) / 1.4)
        polar = FlapPolar()
        polar.initialise({'aoa': aoa, 'deflection': deflection, 'reynolds': np.array([5e5, 1e6]),
                          'cl': np.array([cl, 1.02 * cl]), 'cm': np.zeros((2,) + cl.shape),
                          'cd': np.array([0.01 + 0.02 * (cl - 0.3) ** 2, 0.009 + 0.02 * (cl - 0.2) ** 2])})
        fixed = Polar()
        fixed.initialise(np.column_stack((aoa, 2. * np.pi * aoa, 0.02 + aoa ** 2, 0. * aoa)))
        reynolds = np.array([7e5, 8e5, 9e5])
        section_deflection = np.radians([0., 1., 0.])
        derivative = np.array([[1., 0., 0.]])
        sections = SectionDrag([polar, polar, fixed], reynolds, section_deflection, derivative, None)
        rng = np.random.default_rng(0)
        for _ in range(50):
            cl = rng.uniform(-0.3, 0.9, 3)
            values = np.array([np.radians(rng.uniform(-8., 8.)), section_deflection[1], 0.])
            reference = [polar.get_polar(values[i], reynolds[i]).get_cdcm_from_cl(cl[i])[0] for i in range(2)] + \
                [fixed.get_cdcm_from_cl(cl[2])[0]]
            np.testing.assert_allclose(sections.drag_coefficient(cl, values), reference, rtol=5e-3)

    def test_uneven_lift(self):
        """Lift that is not monotonic, or larger than usual"""
        aoa = np.radians([-4., -2., 0., 2., 4., 6., 8., 10.])
        cl = np.array([-1.8, -0.9, 0., 0.5, 0.4, 0.8, 0.7, 2.])
        cd = np.array([0.08, 0.03, 0.01, 0.02, 0.04, 0.07, 0.11, 0.2])
        polar = Polar()
        polar.initialise(np.column_stack((aoa, cl, cd, 0. * cd)))
        single = FlapPolar()
        single.initialise({'aoa': aoa, 'deflection': np.zeros(1), 'reynolds': np.array([1e6]), 'cl': cl[None, None],
                           'cd': cd[None, None], 'cm': 0. * cd[None, None]})
        sections = SectionDrag([polar, single], np.full(2, 1e6), np.zeros(2), np.ones((1, 2)), None)
        for value in (-1.7, -0.5, 0.1, 0.45, 0.6, 0.75, 1.2, 1.9):
            reference = polar.get_cdcm_from_cl(value)[0]
            np.testing.assert_allclose(sections.drag_coefficient(np.full(2, value), np.zeros(2)), reference, rtol=1e-2)


if __name__ == '__main__':
    unittest.main()
