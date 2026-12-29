import os
import shutil
import types
import unittest

import h5py as h5
import numpy as np

import sharpy.aero.utils.trefftz as trefftz
import sharpy.cases.templates.flying_wings as wings
import sharpy.sharpy_main
import sharpy.utils.algebra as algebra
from sharpy.postproc.dragdistribution import DragDistribution


class TestTrefftz(unittest.TestCase):
    """Analytical results for the forces from the wake"""

    rho = 1.2
    speed = 10.

    def total(self, edges, circulation):
        return sum(strip.sum(axis=1) for strip in trefftz.wake_forces(edges, circulation, self.rho, self.speed))

    @staticmethod
    def elliptic(n_strips, height=0.):
        """Elliptic loading with unit semispan and circulation, with upwards lift"""
        y = np.linspace(-1., 1., n_strips + 1)
        return np.array([y, np.full_like(y, height)]), -np.sqrt(1. - (0.5 * (y[1:] + y[:-1])) ** 2)

    def test_elliptic(self):
        """D = pi / 8 rho gamma^2, L = pi / 4 rho U gamma b, with a first order error in the drag"""
        errors = []
        for n_strips in (100, 200):
            edge, gamma = self.elliptic(n_strips)
            drag, side, lift = self.total([edge], [gamma])
            errors.append(drag / (np.pi / 8. * self.rho) - 1.)
            self.assertAlmostEqual(side, 0.)
            self.assertAlmostEqual(lift / (np.pi / 2. * self.rho * self.speed), 1., places=3)
        self.assertLess(abs(errors[0]), 1e-2)
        self.assertAlmostEqual(errors[1] / errors[0], 0.5, places=1)

    def test_biplane(self):
        """Exact mutual drag factor of two equal wings with elliptic loading and a gap of half their span: 0.2322"""
        edge, gamma = self.elliptic(400)
        single = self.total([edge], [gamma])[0]
        both = self.total([edge, self.elliptic(400, height=1.)[0]], [gamma, gamma])[0]
        self.assertAlmostEqual(both / single / 2. - 1., 0.2322, places=3)

    def test_invariance(self):
        """The drag depends neither on the attitude in the wake plane nor on the order of the nodes"""
        rng = np.random.default_rng(1)
        edges = [np.array([np.linspace(0., 1., 9), rng.random(9)]),
                 np.array([np.linspace(0., -1., 5), rng.random(5) + 2.])]
        gamma = [rng.random(8), rng.random(4)]
        reference = self.total(edges, gamma)

        rotation = np.array([[np.cos(0.7), -np.sin(0.7)], [np.sin(0.7), np.cos(0.7)]])
        rotated = self.total([rotation.dot(edge) for edge in edges], gamma)
        np.testing.assert_allclose(rotated[0], reference[0])
        np.testing.assert_allclose(rotated[1:], rotation.dot(reference[1:]))

        reversed_order = self.total([edge[:, ::-1] for edge in edges], [-g[::-1] for g in gamma])
        np.testing.assert_allclose(reversed_order, reference)

    def test_vertical_fin(self):
        """A vertical surface with the loading of a wing gives a side force and the same drag"""
        edge, gamma = self.elliptic(50)
        drag, _, lift = self.total([edge], [gamma])
        np.testing.assert_allclose(self.total([edge[::-1]], [gamma]), [drag, -lift, 0.], atol=1e-10)

    def test_interaction(self):
        """Elliptic wing with a smaller tail that is close to its wake, against the drag with narrow strips"""
        def solution(n, height):
            wing, gamma_wing = self.elliptic(4 * n)
            tail, gamma_tail = self.elliptic(2 * n)
            edges = [wing, 0.35 * tail + [[0.], [height]]]
            return [np.vstack((0. * edge[0], edge)) for edge in edges], [gamma_wing, -0.3 * gamma_tail]

        def drag(edges, gamma):
            return trefftz.wake_forces([edge[1:] for edge in edges], gamma, self.rho, self.speed,
                                       trefftz.wake_influence(edges))

        def interaction(n, height):
            edges, gamma = solution(n, height)
            alone = sum(self.total([edge[1:]], [circulation])[0] for edge, circulation in zip(edges, gamma))
            return sum(strips[0].sum() for strips in drag(edges, gamma)) - alone

        for height in (0.002, 0.01, 0.3):
            with self.subTest(height):
                self.assertAlmostEqual(interaction(10, height) / interaction(400, height), 1., delta=0.015)

        for height, large in ((0., True), (0.01, False), (0.3, False)):
            with self.subTest('Error', height=height):
                edges, gamma = solution(10, height)
                error = trefftz.interaction_error(edges, gamma, self.rho)
                self.assertEqual(error > 0.01 * sum(strips[0].sum() for strips in drag(edges, gamma)), large)

        with self.subTest('Fin behind a wing in two halves, with the root at the same point of the projection'):
            wing, gamma_wing = self.elliptic(40)
            wing = np.vstack((0. * wing[0], wing))
            fin = np.array([np.full(11, 5.), np.zeros(11), np.linspace(0., 0.5, 11)])
            edges = [wing[:, :21], wing[:, 20:], fin]
            gamma = [gamma_wing[:20], gamma_wing[20:], np.linspace(0.1, 0.01, 10)]
            self.assertLess(trefftz.interaction_error(edges, gamma, self.rho), 1e-10)
            fin_alone = self.total([fin[1:]], gamma[2:])[0]
            self.assertAlmostEqual(sum(strips[0].sum() for strips in drag(edges, gamma)),
                                   self.total([wing[1:]], [gamma_wing])[0] + fin_alone)

        edge, gamma = self.elliptic(40)
        edge = np.vstack((0. * edge[0], edge))
        for offset, connected in (([0., 0., 0.], True), ([0., 1e-4, 0.], True), ([5., 1e-4, 0.], False)):
            with self.subTest('Two halves of a wing', offset=offset):
                halves = [edge[:, :21], edge[:, 20:] + np.array(offset)[:, np.newaxis]]
                midpoint = trefftz.drag_influence([half[1:] for half in halves])
                self.assertEqual(np.array_equal(trefftz.wake_influence(halves), midpoint), connected)

    def test_no_negative_drag(self):
        """There is no circulation with a negative drag for two surfaces that are close to each other"""
        edge = np.array([np.zeros(6), np.arange(6.), np.zeros(6)])
        for side in (0., 0.2, 0.5):
            for height in (0., 0.05, 0.11, 0.2, 1.):
                for slope in (0., 0.3):
                    with self.subTest(side=side, height=height, slope=slope):
                        other = edge + np.array([[5.], [side], [height]])
                        other[2] += slope * edge[1]
                        influence = trefftz.wake_influence([edge, other])
                        eigenvalues = np.linalg.eigvalsh(influence + influence.T)
                        self.assertGreater(eigenvalues[0], -0.02 * eigenvalues[-1])

    def test_negative_part_of_the_drag(self):
        """Wide strips of two surfaces close to each other: the total is positive only because of a third surface"""
        edge = np.array([np.zeros(3), [0., 0.1, 1.], np.zeros(3)])
        edges = [edge, edge + np.array([[5.], [0.], [0.122]]), np.array([[0., 0.], [100., 101.], [0., 0.]])]
        gamma = [np.array([0.3, 1.]), np.array([-0.3, -1.]), np.ones(1)]

        def drag(n):
            strips = trefftz.wake_forces([edge[1:] for edge in edges[:n]], gamma[:n], self.rho, self.speed,
                                         trefftz.wake_influence(edges[:n]))
            return sum(strip[0].sum() for strip in strips)

        self.assertLess(drag(2), 0.)
        self.assertGreater(drag(3), 0.)
        self.assertGreater(trefftz.interaction_error(edges, gamma, self.rho), 0.1 * drag(3))
        # a vortex in the middle of a strip of a connected surface
        connected = [np.array([np.zeros(4), [0., 1., 1.5, 2.], np.zeros(4)]),
                     np.array([[0., 1., 1.5, 2.], [0., 0.5, 0.75, 1.], np.zeros(4)])]
        with np.errstate(all='ignore'):
            self.assertEqual(trefftz.interaction_error(connected, [np.ones(3)] * 2, self.rho), np.inf)

        for i in (0, 2):
            self.assertLess(trefftz.interaction_error(edges[i:i + 1], gamma[i:i + 1], self.rho), 1e-10)

    def test_wind_axes(self):
        np.testing.assert_allclose(trefftz.wind_axes([3., 0., 0.]), np.eye(3))
        flow = np.array([1., 0.2, -0.3])
        axes = trefftz.wind_axes(flow)
        np.testing.assert_allclose(axes[0], flow / np.linalg.norm(flow))
        np.testing.assert_allclose(axes.dot(axes.T), np.eye(3), atol=1e-14)
        self.assertAlmostEqual(np.linalg.det(axes), 1.)
        self.assertGreater(axes[2, 2], 0.)
        self.assertAlmostEqual(axes[1, 2], 0.)
        for flow in ([0., 0., 0.], [0., 0., 1.]):
            with self.assertRaises(ValueError):
                trefftz.wind_axes(flow)


class TestDragDistribution(unittest.TestCase):
    """Postprocessor on small lattices and on solutions of the UVLM"""

    route = os.path.abspath(os.path.dirname(os.path.realpath(__file__))) + '/cases_dragdistribution/'
    alpha = 0.1
    u_inf = 10.
    rho = 1.225
    viscosity = 2e-5

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.route, ignore_errors=True)

    def run_case(self, name, pitch=0., yaw=0., flow=(1., 0., 0.), u_inf=u_inf, rbm_vel_g=(0.,) * 6, mstar=1,
                 flaps=None, body=None, skip_nodes=(), skip_fraction=()):
        """
        Swept and banked wing in two surfaces, and the files of the postprocessor

        With the deflections of a flap on the outer half of each surface, ``StaticCoupled`` corrects the forces with
        polars that have the drag coefficient ``flap_drag``, except at ``skip_nodes``, and adds the forces of a ``body``
        """
        route = self.route + name
        os.makedirs(route, exist_ok=True)
        wing = wings.FlyingWing(M=4, N=20, Mstar_fact=1, u_inf=self.u_inf, alpha=pitch, aspect_ratio=8, rho=self.rho,
                                b_ref=8., main_chord=1., sweep=12., roll=5., RollNodes=True, n_surfaces=2, route=route,
                                case_name=name)
        wing.clean_test_files()
        wing.update_derived_params()
        wing.generate_aero_file()
        wing.generate_fem_file()
        velocity = {'u_inf': u_inf, 'u_inf_direction': list(flow)}
        settings = {
            'SHARPy': {'case': name, 'route': route, 'write_screen': 'off', 'write_log': 'off',
                       'log_folder': route + '/output', 'log_file': name + '.log',
                       'flow': ['BeamLoader', 'AerogridLoader', 'StaticUvlm', 'DragDistribution']},
            'BeamLoader': {'orientation': algebra.euler2quat(np.array([0., pitch, yaw]))},
            'AerogridLoader': {'aligned_grid': 'on', 'mstar': mstar, 'freestream_dir': [1., 0., 0.],
                               'wake_shape_generator': 'StraightWake',
                               'wake_shape_generator_input': {'u_inf': self.u_inf, 'u_inf_direction': list(flow),
                                                              'dt': wing.dt}},
            'StaticUvlm': {'horseshoe': mstar == 1, 'rho': self.rho, 'rbm_vel_g': list(rbm_vel_g),
                           'velocity_field_generator': 'SteadyVelocityField', 'velocity_field_input': velocity},
            'DragDistribution': {'S_ref': 2.}}
        if flaps is not None:
            self.add_flaps(route + '/' + name + '.aero.h5', flaps)
            settings['SHARPy']['flow'][2] = 'StaticCoupled'
            settings['StaticCoupled'] = {
                'structural_solver': 'NonLinearStatic', 'structural_solver_settings': {'gravity_on': 'off'},
                'aero_solver': 'StaticUvlm', 'aero_solver_settings': settings.pop('StaticUvlm'),
                'tolerance': 1e-10, 'relaxation_factor': 0., 'correct_forces_method': 'PolarCorrection',
                'correct_forces_settings': {'cd_from_cl': 'on', 'kinematic_viscosity': self.viscosity,
                                            'skip_nodes': list(skip_nodes), 'skip_fraction': list(skip_fraction)}}
            if body is not None:
                settings['StaticCoupled']['runtime_generators'] = {
                    'SlenderBodyForces': {'rho': self.rho, 'velocity_field_input': velocity, **body}}
        wing.settings_to_config(settings)
        data = sharpy.sharpy_main.main(['', route + '/' + name + '.sharpy'])
        self.data = data
        files = route + '/output/' + name + '/dragdistribution/dragdistribution_{}_ts0.csv'
        return data.aero.timestep_info[-1], {file: np.genfromtxt(files.format(file), delimiter=',', names=True)
                                             for file in ('totals', 'stations', 'wake')}

    def flap_drag(self, deflection, reynolds):
        return 0.01 + 0.05 * deflection + 0.002 * np.log(reynolds / 1e5)

    def add_flaps(self, file, flaps):
        with h5.File(file, 'r+') as h5file:
            surface = h5file['surface_distribution'][:]
            y = h5file['chord'].shape[0] // 2
            control_surface = np.full(h5file['chord'].shape, -1)
            for i_surf, elements in enumerate((np.arange(y // 2, y), np.arange(y, y + y // 2))):
                self.assertTrue(np.all(surface[elements] == i_surf))
                control_surface[elements] = i_surf
            for name, value in (('control_surface', control_surface), ('control_surface_type', [0, 0]),
                                ('control_surface_deflection', flaps), ('control_surface_chord', [1, 1])):
                del h5file[name]
                h5file[name] = value
            aoa, deflection, reynolds = np.linspace(-0.5, 0.5, 11), np.array([-0.1, 0., 0.2]), np.array([1e5, 1e6])
            for airfoil in h5file['airfoils']:
                polar = h5file.create_group('polars/' + airfoil)
                polar['aoa'], polar['deflection'], polar['reynolds'] = aoa, deflection, reynolds
                polar['cl'] = np.tile(2. * np.pi * aoa, (2, 3, 1))
                polar['cd'] = self.flap_drag(deflection[:, np.newaxis], reynolds[:, np.newaxis, np.newaxis]) + 0. * aoa
                polar['cm'] = np.zeros((2, 3, 11))

    @staticmethod
    def rows(table, names=('drag', 'side', 'lift')):
        return np.array([table[name] for name in names]).T

    def test_wing(self):
        flow = np.array([np.cos(self.alpha), 0., np.sin(self.alpha)])
        tstep, tables = self.run_case('pitched', pitch=self.alpha)
        total, wake = self.rows(tables['totals'])[-2:]

        with self.subTest('Forces against the sum over the lattice'):
            np.testing.assert_allclose(total, sum(f[:3].sum(axis=(1, 2)) for f in tstep.forces), atol=1e-8)
            np.testing.assert_allclose(self.rows(tables['totals'])[:-2],
                                       [f[:3].sum(axis=(1, 2)) for f in tstep.forces], atol=1e-8)

        with self.subTest('Wake against lattice'):
            self.assertAlmostEqual(wake[2] / total[2], 1., places=2)
            self.assertAlmostEqual(wake[0] / total[0], 1., delta=0.05)

        with self.subTest('Files'):
            np.testing.assert_allclose(self.rows(tables['totals'], ('cd', 'cy', 'cl'))[-2],
                                       total / (0.5 * self.rho * self.u_inf ** 2 * 2.), atol=1e-8)
            np.testing.assert_allclose(self.rows(tables['stations']).sum(axis=0), total, atol=1e-7)
            np.testing.assert_allclose(self.rows(tables['wake']).sum(axis=0), wake, atol=1e-7)
            span = sum(np.linalg.norm(np.ptp(zeta[1:, 0], axis=1)) for zeta in tstep.zeta)
            self.assertGreater(np.ptp(tables['stations']['z']), 0.5)
            self.assertAlmostEqual(tables['stations']['width'].sum(), span, places=5)

        with self.subTest('Same wing with the flow inclined instead of the body'):
            other = self.rows(self.run_case('inclined', flow=flow)[1]['totals'])[-2:]
            np.testing.assert_allclose(other, [total, wake], rtol=1e-5, atol=1e-6)

        with self.subTest('Same wing that moves through still air'):
            other = self.rows(self.run_case('moving', pitch=self.alpha, u_inf=0.,
                                            rbm_vel_g=(-self.u_inf, 0., 0., 0., 0., 0.))[1]['totals'])[-2:]
            np.testing.assert_allclose(other, [total, wake], rtol=1e-5, atol=1e-6)

    def test_viscous_drag(self):
        """Flaps in opposite directions. The drag of the polars is separate from the one of the UVLM"""
        flaps = [0.1, -0.05]
        tstep, tables = self.run_case('flaps', pitch=self.alpha, flaps=flaps)
        stations, totals = tables['stations'], tables['totals']
        reynolds = self.u_inf * 1. / self.viscosity

        for i_surf, (zeta, deflection) in enumerate(zip(tstep.zeta, flaps)):
            rows = stations[stations['surface'] == i_surf]
            with self.subTest('Deflection of the grid', i_surf=i_surf):
                outer = np.abs(rows['y']) > 0.6 * np.abs(rows['y']).max()
                inner = np.abs(rows['y']) < 0.4 * np.abs(rows['y']).max()
                np.testing.assert_allclose(rows['flap'][outer], deflection)
                np.testing.assert_allclose(rows['flap'][inner], 0.)
                # the last panel turns to the lower side with a positive deflection. The airfoil has no camber
                last, chord = zeta[:, -1] - zeta[:, -2], zeta[:, -2] - zeta[:, 0]
                angle = np.arctan2(chord[2], np.hypot(chord[0], chord[1])) - np.arctan2(last[2], np.hypot(last[0], last[1]))
                np.testing.assert_allclose(angle[outer], deflection, atol=2e-3)
                np.testing.assert_allclose(angle[inner], 0., atol=1e-6)

        with self.subTest('Drag of the sections'):
            np.testing.assert_allclose(stations['reynolds'], reynolds, rtol=2e-3)
            np.testing.assert_allclose(stations['section_cd'], self.flap_drag(stations['flap'], stations['reynolds']),
                                       rtol=1e-6)
            area = 0.
            for zeta in tstep.zeta:
                diagonals = zeta[:, 1:, 1:] - zeta[:, :-1, :-1], zeta[:, 1:, :-1] - zeta[:, :-1, 1:]
                area += 0.5 * np.linalg.norm(np.cross(*diagonals, axis=0), axis=0).sum()
            pressure = 0.5 * self.rho * self.u_inf ** 2
            sections = stations['viscous_drag'] / stations['section_cd'] / pressure
            self.assertAlmostEqual(sections.sum() / area, 1., delta=2e-3)
            np.testing.assert_allclose(stations['in_range'], 1.)

        with self.subTest('Totals'):
            total, wake, viscous, both = self.rows(totals)[-4:]
            np.testing.assert_allclose(total, sum(f[:3].sum(axis=(1, 2)) for f in tstep.forces), atol=1e-8)
            np.testing.assert_allclose(viscous, [stations['viscous_drag'].sum(), 0., 0.], atol=1e-7)
            np.testing.assert_allclose(both, wake + viscous, atol=1e-8)
            self.assertAlmostEqual(wake[0] / total[0], 1., delta=0.05)

        with self.subTest('Forces on the structure'):
            struct_tstep = self.data.structure.timestep_info[-1]
            forces = sum(algebra.crv2rotation(struct_tstep.psi[tuple(self.data.structure.node_master_elem[i])]).dot(force)
                         for i, force in enumerate(struct_tstep.postproc_node['aero_steady_forces'][:, :3]))
            np.testing.assert_allclose(struct_tstep.cga().dot(forces), total + viscous, atol=1e-6)

    def test_body(self):
        """Body along half of the wing, only to check that its forces get to the beam and to the files"""
        body = {'nodes': [0, 1, 2], 'position': [0., 0.5, 1.], 'half_width': [0., 0.1, 0.], 'half_height': [0., 0.1, 0.],
                'drag_area': 0.02, 'drag_area_node': 0}
        reference = self.run_case('no_body', pitch=self.alpha, flaps=[0., 0.])[1]
        tstep, tables = self.run_case('body', pitch=self.alpha, flaps=[0., 0.], body=body, skip_nodes=[0, 2],
                                      skip_fraction=[1., 0.25])
        rows = self.rows(tables['totals'])
        wake, viscous, components, aircraft = rows[-8], rows[-7], rows[-5:-1], rows[-1]
        np.testing.assert_allclose(aircraft, wake + viscous + components.sum(axis=0), atol=1e-8)
        np.testing.assert_allclose(components[3], [0.02 * 0.5 * self.rho * self.u_inf ** 2, 0., 0.], atol=1e-8)
        self.assertTrue(np.all(components[1:3, 0] > 0.))

        with self.subTest('Forces on the structure'):
            struct_tstep = self.data.structure.timestep_info[-1]
            forces = sum(algebra.crv2rotation(struct_tstep.psi[tuple(self.data.structure.node_master_elem[i])]).dot(force)
                         for i, force in enumerate(struct_tstep.steady_applied_forces[:, :3]))
            lattice = sum(f[:3].sum(axis=(1, 2)) for f in tstep.forces)
            np.testing.assert_allclose(struct_tstep.cga().dot(forces), lattice + viscous + components.sum(axis=0),
                                       atol=1e-4)

        with self.subTest('No viscous drag of the wing at the root'):
            drag, reference_drag = (tables_['stations']['viscous_drag'] for tables_ in (tables, reference))
            root = np.abs(tables['stations']['y']) < 1e-6
            self.assertEqual(root.sum(), 2)
            np.testing.assert_allclose(drag[root], 0.)
            distance = np.abs(tables['stations']['y'] - struct_tstep.cga().dot(struct_tstep.pos[2])[1])
            partial = distance == distance.min()
            self.assertEqual(partial.sum(), 1)
            np.testing.assert_allclose(drag[partial], 0.75 * reference_drag[partial], rtol=1e-3)
            np.testing.assert_allclose(drag[~root & ~partial], reference_drag[~root & ~partial], rtol=1e-3)

    def test_body_in_wind_axes(self):
        tstep, struct = self.simple_solution()
        tstep.u_ext[0][2] = 0.75 * self.u_inf
        tstep.postproc_node = {'body_forces': np.array([[4., 0., 3.], [0., 1., 0.], [0., 0., 5.], [5., 0., 0.]])}
        results = self.calculate(tstep, struct, with_body=True)
        np.testing.assert_allclose(results['body_forces'], [[5., 0., 0.], [0., 1., 0.], [3., 0., 4.], [4., 0., -3.]],
                                   atol=1e-12)
        self.assertNotIn('body_forces', self.calculate(tstep, struct))

    def test_viscous_drag_of_another_solver(self):
        """The drag from the polars may remain in the time step from a previous solver"""
        for settings, reference in (({'correct_forces_method': 'PolarCorrection'}, True), ({}, False),
                                    ({'correct_forces_method': 'EfficiencyCorrection'}, False)):
            postprocessor = DragDistribution()
            aero_settings = {'velocity_field_generator': '', 'rho': 1.}
            solver = self.solver({'solver_settings': {**settings, 'aero_solver_settings': aero_settings}})
            self.assertEqual(postprocessor.find_aero_settings({'StaticTrim': solver}), aero_settings)
            self.assertEqual(postprocessor.with_polars, reference)

    def test_sideslip(self):
        """Yawed body against flow from the side. The side force from the wake differs in terms of second order"""
        beta = 0.1
        yawed = self.rows(self.run_case('yawed', yaw=beta, flow=(np.cos(0.05), 0., np.sin(0.05)))[1]['totals'])[-2:]
        turned = algebra.rotation3d_z(-beta).dot([np.cos(0.05), 0., np.sin(0.05)])
        slip = self.rows(self.run_case('slip', flow=turned)[1]['totals'])[-2:]
        np.testing.assert_allclose(slip, yawed, rtol=1e-5, atol=1e-6)
        self.assertLess(yawed[0, 1], -0.4)
        self.assertLess(yawed[1, 1], -0.4)
        np.testing.assert_allclose(yawed[1, 1:], yawed[0, 1:], atol=1e-3 * yawed[0, 2])

    def test_wake_length(self):
        """A finite wake must be long. The drag then tends to that of the horseshoe wake"""
        reference = self.rows(self.run_case('horseshoe', pitch=self.alpha)[1]['totals'])[-1]
        short = self.rows(self.run_case('short', pitch=self.alpha, mstar=4 * 8)[1]['totals'])
        self.assertTrue(np.all(np.isnan(short[-1])) and np.all(np.isfinite(short[:-1])))
        long = self.rows(self.run_case('long', pitch=self.alpha, mstar=4 * 8 * 6)[1]['totals'])[-1]
        np.testing.assert_allclose(long[0], reference[0], rtol=1e-3)

    def test_moving_body(self):
        """The flow relative to a body that moves through still air, without rigid body motion in the solver settings"""
        reference = self.calculate(*self.simple_solution())
        tstep, struct = self.simple_solution()
        cga = algebra.euler2rot(np.array([0.1, 0.2, 0.3]))
        tstep.u_ext[0][:] = 0.
        struct.cga = lambda: cga
        struct.for_vel[:3] = cga.T.dot([-self.u_inf, 0., 0.])
        moving = self.calculate(tstep, struct)
        for name in ('wind_axes', 'total_forces', 'wake_forces'):
            np.testing.assert_allclose(moving[name], reference[name], atol=1e-12)

    def test_reference_flow(self):
        """The wind axes do not follow a gust if the flow velocity is given, and the wake value is withheld"""
        tstep, struct = self.simple_solution()
        tstep.u_ext[0][2] = 1.
        self.assertGreater(self.calculate(tstep, struct)['wind_axes'][0, 2], 0.09)
        results = self.calculate(tstep, struct, flow_velocity=[self.u_inf, 0., 0.])
        np.testing.assert_allclose(results['total_forces'], [0., 0., 6.])
        self.assertIn('uniform', results['wake_warning'])

    def test_unsteady_forces_included(self):
        tstep, struct = self.simple_solution()
        tstep.dynamic_forces[0][:3, 1, 2] = [1., 2., 3.]
        np.testing.assert_allclose(self.calculate(tstep, struct)['total_forces'], [1., 2., 9.])

    def test_unsuitable_wake(self):
        """No drag from the wake if its conditions are not met. The forces on the lattice are still given"""
        self.assertEqual(self.calculate(*self.simple_solution())['wake_warning'], '')
        self.assertTrue(np.all(np.isfinite(self.calculate(*self.simple_solution())['wake_forces'])))

        def gust(tstep, struct): tstep.u_ext[0][2, 0, 0] = 1.
        def flapping(tstep, struct): tstep.zeta_dot[0][2, 1] = 1.
        def rotation(tstep, struct): struct.for_vel[3] = 0.1
        def inclined(tstep, struct): tstep.zeta_star[0][2, 1:] += 0.5
        def reversed_wake(tstep, struct): tstep.zeta_star[0][0] = 2. - tstep.zeta_star[0][0]
        def collapsed(tstep, struct): tstep.zeta_star[0][:, 1:] = tstep.zeta_star[0][:, :1]
        def detached(tstep, struct): tstep.zeta_star[0][2] += 0.01
        def not_finite(tstep, struct): tstep.zeta_star[0][0, -1, -1] = np.nan
        def shed(tstep, struct): tstep.gamma_star[0][1] *= 1.001
        def unsteady(tstep, struct): tstep.dynamic_forces[0][2, 0, :2] = [1., -1.]
        for change, reason in ((gust, 'uniform'), (flapping, 'move'), (rotation, 'rotates'), (inclined, 'parallel'),
                               (reversed_wake, 'parallel'), (collapsed, 'parallel'), (detached, 'trailing edge'),
                               (not_finite, 'parallel'), (shed, 'circulation'), (unsteady, 'unsteady')):
            with self.subTest(change.__name__):
                tstep, struct = self.simple_solution()
                change(tstep, struct)
                results = self.calculate(tstep, struct)
                self.assertIn(reason, results['wake_warning'])
                self.assertTrue(np.all(np.isnan(results['wake_forces'])))
                self.assertTrue(np.all(np.isfinite(results['total_forces'])))

        with self.subTest('acceleration'):
            tstep, struct = self.simple_solution()
            for previous in (types.SimpleNamespace(for_vel=np.array([1., 0., 0., 0., 0., 0.])), None):
                self.assertIn('accelerates', self.calculate(tstep, struct, previous=previous)['wake_warning'])

        with self.subTest('two surfaces with vortices that coincide'):
            tstep, struct = self.simple_solution()
            for name in ('zeta', 'zeta_star', 'gamma', 'gamma_star', 'forces', 'dynamic_forces', 'u_ext', 'zeta_dot'):
                getattr(tstep, name).append(getattr(tstep, name)[0].copy())
            tstep.n_surf = 2
            for grid in (tstep.zeta[1], tstep.zeta_star[1]):
                grid[:2] += np.array([3., 2. / 3.]).reshape(2, 1, 1)
            for gamma in (tstep.gamma, tstep.gamma_star):
                gamma[1] *= -1.
            self.assertIn('coincide', self.calculate(tstep, struct)['wake_warning'])

        for settings, reason in (({'nonlifting_body_interactions': True}, 'nonlifting'),
                                 ({'rbm_vel_g': [0., 0., 0., 0., 0.1, 0.]}, 'rotates')):
            with self.subTest(reason):
                self.assertIn(reason, self.calculate(*self.simple_solution(), aero_settings=settings)['wake_warning'])

    def test_horseshoe(self):
        """Only the first segment of the wake is used"""
        tstep, struct = self.simple_solution()
        tstep.zeta_star[0][:, 2:] = np.nan
        tstep.gamma_star[0][1:] = np.nan
        results = self.calculate(tstep, struct, aero_settings={'horseshoe': True})
        self.assertEqual(results['wake_warning'], '')
        self.assertEqual(results['wake_forces'][0], self.calculate(*self.simple_solution())['wake_forces'][0])

    def test_wake_length_of_banked_wing(self):
        """The length of the wake in spans does not depend on the bank angle"""
        for angle in (0., np.pi / 4., np.pi / 2.):
            with self.subTest(angle):
                tstep, struct = self.simple_solution()
                for grid in tstep.zeta + tstep.zeta_star:
                    grid[1:] = [grid[1] * np.cos(angle), grid[1] * np.sin(angle)]
                tstep.zeta_star[0][0, -1] = 1. + 9.9
                self.assertIn('4.95 spans', self.calculate(tstep, struct)['wake_warning'])
                tstep.zeta_star[0][0, -1] = 1. + 10.1
                self.assertEqual(self.calculate(tstep, struct)['wake_warning'], '')

    def test_no_lift(self):
        """Round-off in the circulation is no reason to withhold the wake value"""
        tstep, struct = self.simple_solution()
        tstep.gamma[0][:] = 1e-16
        tstep.gamma_star[0][:] = -1e-16
        results = self.calculate(tstep, struct)
        self.assertEqual(results['wake_warning'], '')
        self.assertAlmostEqual(results['wake_forces'][0], 0.)

    def test_time_steps(self):
        """After a simulation all time steps but the initial condition, and only the current one during it"""
        os.makedirs(self.route + 'steps', exist_ok=True)
        solutions = [self.simple_solution() for _ in range(3)]
        for i, (tstep, _) in enumerate(solutions):
            tstep.forces[0][2] *= i + 1.
        solvers = {'DynamicCoupled': self.solver({'aero_solver_settings': {'rho': self.rho,
                                                                           'velocity_field_generator': 'x'}})}
        data = types.SimpleNamespace(
            ts=1, output_folder=self.route + 'steps',
            settings={'DragDistribution': {'screen_output': False}},
            aero=types.SimpleNamespace(timestep_info=[solution[0] for solution in solutions]),
            structure=types.SimpleNamespace(timestep_info=[solution[1] for solution in solutions]))

        postprocessor = DragDistribution()
        postprocessor.initialise(data, custom_settings={'screen_output': False},
                                 caller=solvers['DynamicCoupled'])
        postprocessor.run(online=True)
        self.assertEqual({file.split('_ts')[1] for file in os.listdir(postprocessor.folder)}, {'1.csv'})

        postprocessor = DragDistribution()
        postprocessor.initialise(data)
        postprocessor.run(solvers=solvers)
        self.assertFalse(os.path.exists(postprocessor.folder + 'dragdistribution_totals_ts0.csv'))
        for i in (1, 2):
            totals = np.genfromtxt(postprocessor.folder + 'dragdistribution_totals_ts{}.csv'.format(i), delimiter=',',
                                   names=True)
            self.assertAlmostEqual(totals['lift'][-2], 6. * (i + 1.))

        with self.subTest('Steps removed by Cleanup'):
            data.structure.timestep_info[1] = None
            data.aero.timestep_info[2] = None
            postprocessor.run(solvers=solvers)

    def test_aero_settings(self):
        """The settings are those of the last aerodynamic solver before the postprocessor"""
        static = {'rho': 1., 'velocity_field_generator': 'x'}
        dynamic = {'rho': 2., 'velocity_field_generator': 'x'}
        postprocessor = DragDistribution()
        postprocessor.settings = {'velocity_field_generator': 'x'}
        solvers = {'BeamLoader': self.solver({}),
                   'StaticTrim': self.solver({'solver_settings': {'aero_solver_settings': static}}),
                   'DragDistribution': postprocessor}
        self.assertIs(postprocessor.find_aero_settings(solvers), static)
        solvers['DynamicCoupled'] = self.solver({'solver_settings': None, 'aero_solver_settings': dynamic})
        solvers['PlotFlowField'] = self.solver({'velocity_field_generator': 'x'})
        self.assertIs(postprocessor.find_aero_settings(solvers), dynamic)
        postprocessor.caller = self.solver({'aero_solver_settings': static})
        self.assertIs(postprocessor.find_aero_settings(solvers), static)
        postprocessor.caller = self.solver({})
        self.assertRaises(KeyError, postprocessor.find_aero_settings, solvers)
        self.assertRaises(KeyError, DragDistribution().find_aero_settings, None)

    @staticmethod
    def solver(settings):
        return types.SimpleNamespace(settings=settings)

    def simple_solution(self):
        """Lattice of 1 x 3 panels with a long wake of two rows"""
        def grid(x): return np.array(np.meshgrid(x, np.linspace(-1., 1., 4), [0.], indexing='ij'))[..., 0]
        gamma = -np.array([[1., 2., 1.]])
        forces = np.zeros((6, 2, 4))
        forces[2, 0] = [1., 2., 2., 1.]
        u_ext = np.zeros((3, 2, 4))
        u_ext[0] = self.u_inf
        tstep = types.SimpleNamespace(n_surf=1, zeta=[grid([0., 1.])], zeta_star=[grid([1., 2., 20.])], gamma=[gamma],
                                      gamma_star=[np.vstack((gamma, gamma))], forces=[forces],
                                      dynamic_forces=[np.zeros((6, 2, 4))], u_ext=[u_ext],
                                      zeta_dot=[np.zeros((3, 2, 4))])
        return tstep, types.SimpleNamespace(for_vel=np.zeros(6), cga=lambda: np.eye(3))

    def calculate(self, tstep, struct, flow_velocity=(), aero_settings=None, previous='same', with_body=False):
        postprocessor = DragDistribution()
        postprocessor.settings = {'S_ref': 1., 'tolerance': 1e-4, 'min_wake_length': 5., 'max_interaction_error': 0.01,
                                  'flow_velocity': flow_velocity}
        postprocessor.aero_settings = dict({'rho': self.rho}, **(aero_settings or {}))
        postprocessor.with_body = with_body
        return postprocessor.calculate(struct, tstep, struct if previous == 'same' else previous)


if __name__ == '__main__':
    unittest.main()
