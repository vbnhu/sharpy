import types
import unittest
import numpy as np

import sharpy.utils.algebra as algebra
from sharpy.aero.utils.airfoilpolars import FlapPolar, Polar, thin_airfoil_flap
from sharpy.aero.utils.mapping import aero2struct_force_mapping
from sharpy.aero.utils.utils import span_chord
from sharpy.generators.polaraeroforces import PolarCorrection


def linear_polar():
    """Thin airfoil lift, constant drag and constant pitching moment"""
    aoa = np.deg2rad(np.arange(-10., 11.))
    polar = Polar()
    polar.initialise(np.column_stack((aoa, 2. * np.pi * aoa, 0.02 + 0. * aoa, -0.05 + 0. * aoa)))
    return polar


def flap_polar(cd=lambda aoa, deflection, log_reynolds: 0.02 + 0.1 * deflection + 0.001 * log_reynolds + 0.05 * aoa,
               flap_chord=0.25):
    """Lift and pitching moment of a flat plate with a flap from thin airfoil theory"""
    data = {'aoa': np.deg2rad(np.arange(-15., 16.)),
            'deflection': np.deg2rad([-8., -3., 0., 5.]),
            'reynolds': np.array([1e5, 3e5, 1e6])}
    log_reynolds, deflection, aoa = np.meshgrid(np.log(data['reynolds']), data['deflection'], data['aoa'],
                                                indexing='ij')
    aoa_0cl, cm = thin_airfoil_flap(deflection, flap_chord)
    data.update(cl=2. * np.pi * (aoa - aoa_0cl), cd=cd(aoa, deflection, log_reynolds), cm=cm)
    polar = FlapPolar()
    polar.initialise(data)
    return polar, data


class TestPolar(unittest.TestCase):

    def test_scalar_and_array_queries(self):
        polar = linear_polar()
        for aoa in (0.05, np.float64(0.05)):
            np.testing.assert_allclose(polar.get_coefs(aoa), (2. * np.pi * 0.05, 0.02, -0.05))

        cl, cd, cm = polar.get_coefs(np.array([-0.05, 0.05]))
        np.testing.assert_allclose(cl, 2. * np.pi * np.array([-0.05, 0.05]))
        np.testing.assert_allclose(cd, [0.02, 0.02])
        np.testing.assert_allclose(cm, [-0.05, -0.05])

    def test_drag_and_moment_at_zero_lift(self):
        np.testing.assert_allclose(linear_polar().get_cdcm_from_cl(0.), (0.02, -0.05))

    def test_zero_lift_angle(self):
        """It is positive for an airfoil with the trailing edge up"""
        aoa = np.deg2rad(np.arange(-10., 11.))
        for aoa_0cl in np.deg2rad([-3.4, 0., 3.4]):
            with self.subTest(aoa_0cl):
                polar = Polar()
                polar.initialise(np.column_stack((aoa, 2. * np.pi * (aoa - aoa_0cl), 0.02 + 0.1 * aoa, 0. * aoa)))
                self.assertAlmostEqual(polar.aoa_cl0_deg, aoa_0cl)
                for cl in (-0.1, 0., 0.1):
                    self.assertAlmostEqual(polar.get_cdcm_from_cl(cl)[0], 0.02 + 0.1 * (aoa_0cl + cl / 2. / np.pi))
        with self.assertRaisesRegex(RuntimeError, 'sign'):
            Polar().initialise(np.column_stack((aoa, 1. + aoa, aoa, aoa)))


class TestFlapPolar(unittest.TestCase):

    def test_interpolation(self):
        polar, data = flap_polar()
        for deflection, reynolds in ((0., 3e5), (np.deg2rad(2.), 2e5), (np.deg2rad(-8.), 1e5), (np.deg2rad(5.), 1e6)):
            with self.subTest(deflection=deflection, reynolds=reynolds):
                cl, cd, cm = polar.get_polar(deflection, reynolds).get_coefs(0.05)
                aoa_0cl, cm_flap = thin_airfoil_flap(deflection, 0.25)
                self.assertAlmostEqual(cl, 2. * np.pi * (0.05 - aoa_0cl))
                self.assertAlmostEqual(cd, 0.02 + 0.1 * deflection + 0.001 * np.log(reynolds) + 0.05 * 0.05)
                self.assertAlmostEqual(cm, cm_flap)

        with self.subTest('Outside the range'):
            self.assertTrue(polar.in_range(np.deg2rad(5.), 1e6))
            self.assertFalse(polar.in_range(np.deg2rad(5.1), 1e6) or polar.in_range(0., 1.1e6))
            np.testing.assert_allclose(polar.get_polar(0.5, 1e7).table, polar.get_polar(np.deg2rad(5.), 1e6).table)

        with self.subTest('Points without a solution'):
            reference = polar.get_polar(0., 1e6).table
            # one coefficient only: the others remain
            data['cm'][2, 2, 19:21] = np.nan
            data['cl'][2, 2, 28:] = np.nan
            data['cd'][2, 2, 20] = reference[20, 2] = 0.001
            polar.initialise(data)
            np.testing.assert_allclose(polar.get_polar(0., 1e6).table, reference[:28])
            # no jump next to the polar with the gap
            np.testing.assert_allclose(polar.get_polar(-1e-10, 1e6).table, reference[:28], atol=1e-8)
            self.assertEqual(len(polar.get_polar(0., 3e5).table), 31)

        with self.subTest('One Reynolds number'):
            polar.initialise({name: value[:1] if name in ('reynolds', 'cl', 'cd', 'cm') else value
                              for name, value in data.items()})
            self.assertTrue(polar.in_range(0., 1e7))
            self.assertAlmostEqual(polar.get_polar(0., 1e7).get_coefs(0.)[1], 0.02 + 0.001 * np.log(1e5))

        # each polar has zero lift, but not in the range that it shares with the next one
        separate = data['cl'].copy()
        separate[:, 1, 14:] = np.nan
        for change in ({'cl': data['cl'][0]}, {'reynolds': data['reynolds'][::-1]}, {'cl': data['cl'] + 3.},
                       {'cl': np.nan * data['cl']}, {'cl': separate}, {'reynolds': np.array([0., 3e5, 1e6])}):
            with self.assertRaises(RuntimeError):
                polar.initialise({**data, **change})

    def test_thin_airfoil_flap(self):
        """Against the coefficients of the Glauert series"""
        for flap_chord in (0.1, 0.25, 0.5, 1.):
            # slope of the camber line at each angle: -1 on the flap
            theta = (np.arange(200000) + 0.5) * np.pi / 200000
            slope = -1. * (0.5 * (1. - np.cos(theta)) > 1. - flap_chord)
            a1, a2 = (2. * np.mean(slope * np.cos(n * theta)) for n in (1, 2))
            reference = np.mean(slope * (1. - np.cos(theta))), -np.pi / 4. * (a1 - a2)
            np.testing.assert_allclose(thin_airfoil_flap(1., flap_chord), reference, atol=1e-4)


class TestStripArea(unittest.TestCase):

    def test_sweep(self):
        """The area of the strips adds up to the one of the wing"""
        x, y = np.meshgrid(np.linspace(0., 1., 5), np.linspace(0., 3., 7), indexing='ij')
        for sweep in np.deg2rad([0., 30., -45.]):
            zeta = np.array([0.5 * x + np.tan(sweep) * y, y, 0. * y])
            area = 0.
            for i_n in range(7):
                _, span, _, chord = span_chord(i_n, zeta)
                self.assertAlmostEqual(chord, 0.5)
                area += span * chord
            self.assertAlmostEqual(area, 1.5)


class TestPolarCorrection(unittest.TestCase):
    """
    Correction of the forces at one node of a rectangular wing, with the UVLM forces given
    """

    rho = 1.225
    u_inf = 10.
    chord = 0.4
    span = 1.
    n_chord = 4
    n_span = 2
    alpha = np.deg2rad(4.)
    lift_coef = 0.3

    @property
    def force_coef(self):
        # area of the panels that contribute to the node
        return 0.5 * self.rho * self.u_inf ** 2 * self.chord * self.span / self.n_span

    def correct(self, lift_coef=lift_coef, elastic_axis=0.25, moment=0., yaw=0., polar=None, deflection=0., camber=0.,
                full_output=False, **settings):
        """
        Returns the forces and moments of the node in the B frame, for a wing at an angle of attack ``alpha``. The
        UVLM gives a lift and a pitching moment ``moment``. The wing and the flow are rotated together by ``yaw``.
        """
        rot_yaw = algebra.rotation3d_z(yaw)
        cga = rot_yaw.dot(algebra.rotation3d_y(self.alpha))
        cab = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])

        # the grid is shifted by a quarter of a panel
        x = self.chord * (np.linspace(0., 1., self.n_chord + 1) - elastic_axis + 0.25 / self.n_chord)
        zeta_a = np.zeros((3, self.n_chord + 1, self.n_span + 1))
        zeta_a[0] = x[:, None]
        zeta_a[1] = np.linspace(-0.5 * self.span, 0.5 * self.span, self.n_span + 1)
        zeta = np.einsum('ij,jkl->ikl', cga, zeta_a)
        u_ext = np.zeros_like(zeta)
        u_ext += rot_yaw.dot(np.array([self.u_inf, 0., 0.]))[:, None, None]

        lift_g = rot_yaw.dot(np.array([0., 0., lift_coef * self.force_coef]))
        struct_forces = np.zeros((1, 6))
        struct_forces[0, :3] = cab.T.dot(cga.T.dot(lift_g))
        struct_forces[0, 3] = moment

        x_airfoil = 0.5 * (1. - np.cos(np.linspace(0., np.pi, 201)))
        flat_airfoil = np.column_stack((x_airfoil, 4. * camber * x_airfoil * (1. - x_airfoil)))
        aero = types.SimpleNamespace(data_dict={'aero_node': [True],
                                                'airfoil_distribution': np.zeros((1, 3), dtype=int),
                                                'surface_distribution': np.array([0]),
                                                'airfoils': {'0': flat_airfoil}},
                                     struct2aero_mapping=[[{'i_surf': 0, 'i_n': 1}]],
                                     polars=[linear_polar() if polar is None else polar],
                                     dimensions=np.array([[self.n_chord, self.n_span]]))
        structure = types.SimpleNamespace(num_node=1, node_master_elem=np.array([[0, 0]]),
                                          connectivities=np.array([[0, 1, 2]]))
        structural_kstep = types.SimpleNamespace(quat=algebra.rotation2quat(cga),
                                                 pos=np.zeros((1, 3)),
                                                 pos_dot=np.zeros((1, 3)),
                                                 for_vel=np.zeros(6),
                                                 psi=np.tile(algebra.rotation2crv(cab), (1, 3, 1)))

        generator = PolarCorrection()
        generator.initialise(settings, aero=aero, structure=structure, rho=self.rho, output_folder='.')
        generator.write_induced_aoa_of_each_node = lambda *args: None
        aero_kstep = types.SimpleNamespace(zeta=[zeta], u_ext=[u_ext], postproc_node={},
                                           strip_chord=[np.full(3, self.chord)],
                                           strip_deflection=[np.array([0., deflection, 0.])],
                                           strip_flap_chord=[np.full(3, 0.25)])
        forces = generator.generate(aero_kstep=aero_kstep,
                                    structural_kstep=structural_kstep,
                                    struct_forces=struct_forces,
                                    ts=0)[0]
        return (forces, aero_kstep.postproc_node, generator) if full_output else forces

    def test_pitching_moment(self):
        """
        The moment of the polar and the moment of the viscous drag are added once to the UVLM moment. If the lift is
        corrected too, the moment comes from the polar only. The result does not depend on the heading.
        """
        elastic_axis = 0.4
        uvlm_moment = 0.7
        # quarter chord behind and above the node, in stability axes
        arm_x = (0.25 - elastic_axis) * self.chord * np.cos(self.alpha)
        arm_z = -(0.25 - elastic_axis) * self.chord * np.sin(self.alpha)
        polar_moment = (-0.05 * self.chord + 0.02 * arm_z) * self.force_coef
        lift_moment = -arm_x * self.lift_coef * self.force_coef

        for yaw in np.deg2rad([0., 30., 90., 180.]):
            for moment_from_polar in (False, True):
                for correct_lift in (False, True):
                    with self.subTest(yaw=yaw, moment_from_polar=moment_from_polar, correct_lift=correct_lift):
                        if moment_from_polar and correct_lift:
                            reference = polar_moment + lift_moment
                        else:
                            reference = polar_moment + uvlm_moment
                        forces = self.correct(elastic_axis=elastic_axis,
                                              moment=uvlm_moment,
                                              yaw=yaw,
                                              cd_from_cl=True,
                                              correct_lift=correct_lift,
                                              moment_from_polar=moment_from_polar)
                        # x_b points along the span, it is the pitching axis
                        np.testing.assert_allclose(forces[3:], [reference, 0., 0.], atol=1e-10)

    def test_zero_lift_angle_setting_in_degrees(self):
        # zero-lift angle of -2 degrees: the polar has to be evaluated there when the UVLM gives no lift
        polar = linear_polar()
        queries = []
        get_coefs = polar.get_coefs

        def record(aoa):
            queries.append(aoa)
            return get_coefs(aoa)

        polar.get_coefs = record
        self.correct(lift_coef=0., polar=polar, cd_from_cl=False, aoa_cl0=[-2.])
        np.testing.assert_allclose(queries, [np.deg2rad(-2.)])

    def test_flap(self):
        """
        The drag is the one at the deflection, the Reynolds number and the lift of the section. For a polar with the
        lift of the UVLM, it does not depend on the way to find the angle of attack.
        """
        viscosity = 2e-5
        reynolds = self.u_inf * self.chord / viscosity
        for deflection in np.deg2rad([-2., 0., 2.]):
            aoa = self.lift_coef / 2. / np.pi + thin_airfoil_flap(deflection, 0.25)[0]
            cd = 0.02 + 0.1 * deflection + 0.001 * np.log(reynolds) + 0.05 * aoa
            for settings in ({'cd_from_cl': True}, {'cd_from_cl': False}, {'cd_from_cl': False, 'correct_lift': True}):
                with self.subTest(deflection=deflection, **settings):
                    forces, sections, _ = self.correct(polar=flap_polar()[0], deflection=deflection, full_output=True,
                                                       yaw=0.3, kinematic_viscosity=viscosity, **settings)
                    drag = cd * self.force_coef
                    lift = self.lift_coef * self.force_coef
                    # x_b points along the span and y_b to the leading edge
                    np.testing.assert_allclose(
                        forces[:3], [0., lift * np.sin(self.alpha) - drag * np.cos(self.alpha),
                                     lift * np.cos(self.alpha) + drag * np.sin(self.alpha)], atol=1e-12)
                    np.testing.assert_allclose(sections['viscous_drag'][0][:, 1],
                                               drag * np.array([np.cos(0.3), np.sin(0.3), 0.]), atol=1e-12)
                    np.testing.assert_allclose(sections['section_polar'][0][:, 1],
                                               [self.lift_coef, cd, reynolds, deflection, 1.])

    def test_outside_the_range_of_the_flap_polar(self):
        """The drag does not vanish, and the section is marked"""
        polar = flap_polar()[0]
        for case in ({'lift_coef': 3.}, {'deflection': 0.2}, {'kinematic_viscosity': 1e-6}):
            for cd_from_cl in (True, False):
                with self.subTest(cd_from_cl=cd_from_cl, **case):
                    _, sections, generator = self.correct(polar=polar, full_output=True, cd_from_cl=cd_from_cl, **case)
                    self.assertGreater(sections['section_polar'][0][1, 1], 0.02)
                    self.assertEqual(sections['section_polar'][0][4, 1], 0.)
                    self.assertTrue(generator.out_of_range)

    def test_deflection_that_is_not_in_the_polar(self):
        """The corrections for the flap follow the deflection of the polar, also without any deflection in the polar"""
        _, data = flap_polar()
        reynolds_only = FlapPolar()
        reynolds_only.initialise({name: values[:, 2:3] if name in ('cl', 'cd', 'cm') else values
                                  for name, values in {**data, 'deflection': np.zeros(1)}.items()})
        positive_only = FlapPolar()
        positive_only.initialise({name: values[:, 3:] if name in ('cl', 'cd', 'cm') else values
                                  for name, values in {**data, 'deflection': np.deg2rad([5.])}.items()})
        for polar, limit in ((flap_polar()[0], np.deg2rad(5.)), (reynolds_only, 0.), (positive_only, np.deg2rad(5.))):
            for cd_from_cl in (True, False):
                with self.subTest(limit=limit, cd_from_cl=cd_from_cl):
                    results = [self.correct(polar=polar, deflection=deflection, full_output=True, moment=0.7,
                                            cd_from_cl=cd_from_cl, subtract_inviscid_moment=True)
                               for deflection in (limit, 0.2)]
                    np.testing.assert_allclose(results[1][0], results[0][0])
                    self.assertAlmostEqual(results[1][0][3], 0.7, delta=0.04 * self.force_coef * self.chord)
                    # no jump at zero
                    np.testing.assert_allclose(*[self.correct(polar=polar, deflection=deflection, cd_from_cl=cd_from_cl,
                                                              subtract_inviscid_moment=True)
                                                 for deflection in (0., 1e-12)], atol=1e-9)
                    for (_, sections, _), deflection, in_range in zip(results, (limit, 0.2), (1., 0.)):
                        np.testing.assert_allclose(sections['section_polar'][0][3:, 1], (deflection, in_range))

    def test_lift_outside_one_table(self):
        """There is no drag and no moment then, and nothing to subtract"""
        forces, sections, _ = self.correct(lift_coef=3., moment=0.7, camber=0.02, deflection=0.1, cd_from_cl=True,
                                           subtract_inviscid_moment=True, full_output=True)
        self.assertAlmostEqual(forces[3], 0.7)
        np.testing.assert_allclose(sections['section_polar'][0][[1, 3, 4], 1], (0., 0.1, 0.))

    def test_inviscid_moment(self):
        """The UVLM moment includes camber and flap: an inviscid polar with the same moment does not change it"""
        camber = 0.02
        for deflection in np.deg2rad([-3., 0., 4.]):
            polar, data = flap_polar(cd=lambda aoa, *_: 0. * aoa)
            data['cl'] += 4. * np.pi * camber
            data['cm'] -= np.pi * camber
            polar.initialise(data)
            for cd_from_cl in (True, False):
                with self.subTest(deflection=deflection, cd_from_cl=cd_from_cl):
                    moment = self.correct(polar=polar, deflection=deflection, camber=camber, moment=0.7,
                                          cd_from_cl=cd_from_cl, subtract_inviscid_moment=True)[3]
                    self.assertAlmostEqual(moment, 0.7, delta=1e-3 * self.force_coef * self.chord)

    def test_camber_line(self):
        """Zero-lift angle and moment of a parabola and of a flap as camber line, also with few points"""
        generator = PolarCorrection()
        for n_points in (21, 401):
            x = np.linspace(0., 1., n_points)
            parabola = 0.08 * x * (1. - x)
            flap = -np.maximum(x - 0.75, 0.)
            for name, y, reference in (('parabola', parabola, (-0.04, -0.02 * np.pi)),
                                       ('offset at the trailing edge', parabola + 1e-3 * x + 0.1,
                                        (-0.04 + 1e-3, -0.02 * np.pi)),
                                       ('flap', flap, thin_airfoil_flap(1., 0.25))):
                with self.subTest(name, n_points=n_points):
                    aerogrid = types.SimpleNamespace(data_dict={'airfoils': {'0': np.column_stack((2. * x, 2. * y))}})
                    generator.compute_aoa_cl0_from_airfoil_data(aerogrid)
                    generator.compute_inviscid_cm_from_airfoil_data(aerogrid)
                    np.testing.assert_allclose((generator.list_aoa_cl0[0], generator.list_inviscid_cm[0]), reference,
                                               rtol=0.02 if n_points == 21 else 2e-3)

    def test_airfoils_in_alphabetical_order(self):
        """The groups of an h5 file are sorted as text"""
        x = np.linspace(0., 1., 201)
        airfoils = {str(i): np.column_stack((x, 0.01 * i * x * (1. - x))) for i in range(12)}
        aerogrid = types.SimpleNamespace(data_dict={'airfoils': {name: airfoils[name] for name in sorted(airfoils)}})
        generator = PolarCorrection()
        generator.compute_aoa_cl0_from_airfoil_data(aerogrid)
        generator.compute_inviscid_cm_from_airfoil_data(aerogrid)
        for values in (generator.list_aoa_cl0, generator.list_inviscid_cm):
            np.testing.assert_allclose(values, np.arange(12.) * values[1], atol=1e-12)
            self.assertLess(values[1], 0.)


class TestSharedNode(unittest.TestCase):
    """Node that belongs to two surfaces, against the sum of the results of each surface alone"""

    def setUp(self):
        rng = np.random.default_rng(3)
        self.cga = algebra.rotation3d_y(0.05).dot(algebra.rotation3d_z(0.1))
        self.pos = np.array([[0.1, 0.2, 0.3], [0., 1., 0.], [0., 2., 0.], [0., -1., 0.], [0., -2., 0.]])
        self.polars = [flap_polar()[0], flap_polar(cd=lambda aoa, deflection, _: 0.05 - 0.2 * deflection + 0.1 * aoa)[0]]
        x = np.linspace(-0.2, 0.3, 5)
        zeta, cab = [], []
        for side, dihedral in ((1., 0.6), (-1., 0.3)):
            span = side * np.array([0., np.cos(dihedral), side * np.sin(dihedral)])
            # x_b points outboard, z_b to the upper side
            cab.append(np.column_stack((span, np.cross([0., -np.sin(dihedral) * side, np.cos(dihedral)], span),
                                        [0., -np.sin(dihedral) * side, np.cos(dihedral)])))
            grid = self.pos[0][:, None, None] + np.multiply.outer([1., 0., 0.], x[:, None] + 0. * np.arange(3)) + \
                np.multiply.outer(span, 0. * x[:, None] + np.arange(3))
            zeta.append(np.einsum('ij,jkl->ikl', self.cga, grid))
        forces = [np.zeros((6, 5, 3)) for _ in zeta]
        for i_surf in range(2):
            forces[i_surf][:3] = np.multiply.outer(self.cga.dot(cab[i_surf][:, 2]), 3. + rng.random((5, 3)))
        self.structural_kstep = types.SimpleNamespace(
            quat=algebra.rotation2quat(self.cga), pos=self.pos, pos_dot=np.zeros((5, 3)), for_vel=np.zeros(6),
            psi=np.array([np.tile(algebra.rotation2crv(rotation), (3, 1)) for rotation in cab]))
        self.aero_kstep = types.SimpleNamespace(
            zeta=zeta, forces=forces, u_ext=[0. * z + np.array([10., 0., 0.])[:, None, None] for z in zeta],
            postproc_node={}, strip_chord=[np.full(3, 0.5), np.full(3, 0.5)],
            strip_deflection=[np.full(3, 0.05), np.full(3, -0.08)], strip_flap_chord=[np.full(3, 0.25)] * 2)
        self.cgb = self.cga.dot(cab[0])
        self.normals = [self.cga.dot(rotation[:, 2]) for rotation in cab]

    def correct(self, surfaces, node_in_surface=(0, 0), **settings):
        """Forces and moments of the UVLM and after the correction in the G frame"""
        mapping = [{'i_surf': i_surf, 'i_n': node_in_surface[i_surf]} for i_surf in surfaces]
        x = np.linspace(0., 1., 101)
        airfoils = {str(i): np.column_stack((x, 0.1 * (i + 1) * x * (1. - x))) for i in range(2)}
        aero = types.SimpleNamespace(data_dict={'aero_node': [True] + 4 * [False],
                                                'airfoil_distribution': np.array([[0, 0, 0], [1, 1, 1]]),
                                                'surface_distribution': np.array([0, 1]), 'airfoils': airfoils},
                                     struct2aero_mapping=[mapping, [], [], [], []], polars=self.polars)
        structure = types.SimpleNamespace(num_node=5, node_master_elem=np.zeros((5, 2), dtype=int),
                                          connectivities=np.array([[0, 2, 1], [0, 4, 3]]))
        uvlm = aero2struct_force_mapping(self.aero_kstep.forces, aero.struct2aero_mapping, self.aero_kstep.zeta,
                                         self.pos, self.structural_kstep.psi, None, structure.connectivities,
                                         self.cga.T)
        generator = PolarCorrection()
        generator.initialise({'subtract_inviscid_moment': True, **settings}, aero=aero, structure=structure, rho=1.2,
                             output_folder='.')
        corrected = generator.generate(aero_kstep=self.aero_kstep, structural_kstep=self.structural_kstep,
                                       struct_forces=uvlm, ts=0)
        return [forces[0].reshape(2, 3).dot(self.cgb.T) for forces in (uvlm, corrected)]

    def test_shared_node(self):
        for node_in_surface in ((0, 0), (1, 0), (0, 1)):
            for settings in ({'cd_from_cl': True}, {'cd_from_cl': False},
                             {'cd_from_cl': False, 'correct_lift': True, 'moment_from_polar': True}):
                with self.subTest(node_in_surface=node_in_surface, **settings):
                    alone, drag_alone = [], []
                    for i_surf in range(2):
                        alone.append(self.correct([i_surf], node_in_surface, **settings))
                        drag_alone.append(self.aero_kstep.postproc_node['viscous_drag'][i_surf])
                        if settings['cd_from_cl']:
                            # orientation, airfoil and flap of this surface
                            i_n = node_in_surface[i_surf]
                            pressure = 0.5 * 1.2 * 10. ** 2
                            lift_axis = np.cross(np.cross(self.cga[:, 0], self.normals[i_surf]), [1., 0., 0.])
                            cl = alone[-1][0][0].dot(lift_axis) / np.linalg.norm(lift_axis)
                            cl /= pressure * 0.5 * (1. if i_n == 1 else 0.5)
                            cd = self.polars[i_surf].get_polar((0.05, -0.08)[i_surf], 10. * 0.5 / 1.46e-5) \
                                .get_cdcm_from_cl(cl)[0]
                            np.testing.assert_allclose(self.aero_kstep.postproc_node['section_polar'][i_surf][:2, i_n],
                                                       (cl, cd))
                    uvlm, corrected = self.correct([0, 1], node_in_surface, **settings)
                    np.testing.assert_allclose(uvlm, alone[0][0] + alone[1][0], atol=1e-10)
                    np.testing.assert_allclose(corrected, alone[0][1] + alone[1][1], atol=1e-10)
                    drag = self.aero_kstep.postproc_node['viscous_drag']
                    np.testing.assert_allclose(drag, drag_alone, atol=1e-12)
                    if settings['cd_from_cl']:
                        np.testing.assert_allclose(corrected[0] - uvlm[0], np.sum(drag, axis=(0, 2)), atol=1e-10)

    def test_skipped_surface(self):
        for skipped in range(2):
            with self.subTest(skipped=skipped):
                other = self.correct([1 - skipped], cd_from_cl=True)
                uvlm, corrected = self.correct([0, 1], cd_from_cl=True, skip_surfaces=[skipped])
                np.testing.assert_allclose(corrected - uvlm, other[1] - other[0], atol=1e-10)
                np.testing.assert_allclose(self.aero_kstep.postproc_node['viscous_drag'][skipped], 0.)


if __name__ == '__main__':
    unittest.main()
