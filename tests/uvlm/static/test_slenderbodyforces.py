import types
import unittest

import numpy as np

import sharpy.utils.algebra as algebra
from sharpy.generators.slenderbodyforces import SlenderBodyForces, apparent_mass_factor


class TestSlenderBodyForces(unittest.TestCase):
    """Forces of an ellipsoid with the axis along x, with the nose at the first node"""

    rho = 1.2
    speed = 20.
    viscosity = 1.5e-5
    length = 3.
    nodes = [0, 2, 3, 1]    # from the nose to the tail
    node_x = np.array([-1., 2., -0.2, 0.9])

    def generator(self, half_width=0.2, half_height=0.15, flow=(1., 0., 0.), speed=speed, **settings):
        x = 0.5 * self.length * (1. - np.cos(np.linspace(0., np.pi, 401)))
        section = 2. * np.sqrt(x / self.length * (1. - x / self.length))
        generator = SlenderBodyForces()
        generator.initialise({'nodes': self.nodes, 'position': x, 'half_width': half_width * section,
                              'half_height': half_height * section, 'rho': self.rho,
                              'kinematic_viscosity': self.viscosity,
                              'velocity_field_input': {'u_inf': speed, 'u_inf_direction': list(flow)}, **settings})
        return generator

    def structure(self, cga=np.eye(3)):
        n_node = len(self.node_x)
        pos = np.zeros((n_node, 3))
        pos[:, 0] = self.node_x
        # the B frames are not aligned with the A frame
        psi = np.array([[algebra.rotation2crv(algebra.euler2rot([0.3 * i, 0.2, 1.]))] for i in range(n_node)])
        return types.SimpleNamespace(pos=pos, pos_dot=np.zeros((n_node, 3)), psi=psi, for_vel=np.zeros(6),
                                     for_pos=np.zeros(6), cga=lambda: cga, runtime_steady_forces=np.zeros((n_node, 6)))

    def run_generator(self, generator, tstep):
        """
        Returns:
            tuple: Force and moment about the first node of the body from the forces on the beam in the A frame, and the
            components in the G frame
        """
        n_node = len(self.node_x)
        structure = types.SimpleNamespace(node_master_elem=np.array([[i, 0] for i in range(n_node)]))
        aero_tstep = types.SimpleNamespace(postproc_node=dict())
        generator.generate({'data': types.SimpleNamespace(structure=structure, ts=0), 'struct_tstep': tstep,
                            'aero_tstep': aero_tstep, 'fsi_substep': 0})
        np.testing.assert_allclose(tstep.runtime_steady_forces[:, 3:], 0.)
        forces = np.array([algebra.crv2rotation(tstep.psi[i, 0]).dot(force)
                           for i, force in enumerate(tstep.runtime_steady_forces[:, :3])])
        moment = np.cross(tstep.pos - tstep.pos[self.nodes[0]], forces).sum(axis=0)
        components = aero_tstep.postproc_node['body_forces']
        np.testing.assert_allclose(tstep.cga().dot(forces.sum(axis=0)), components.sum(axis=0), atol=1e-10)
        return forces.sum(axis=0), moment, components

    @staticmethod
    def direction(alpha, beta):
        return np.array([np.cos(alpha) * np.cos(beta), np.sin(beta), np.sin(alpha) * np.cos(beta)])

    def test_apparent_mass_factor(self):
        """Values of Lamb and Munk (NACA report 184), and the limits"""
        for fineness, reference in ((2., 0.493), (4., 0.778), (6., 0.873), (9.97, 0.939)):
            self.assertAlmostEqual(apparent_mass_factor(fineness), reference, delta=0.002)
        self.assertAlmostEqual(apparent_mass_factor(1e3), 1., places=4)
        self.assertAlmostEqual(apparent_mass_factor(1. + 1e-3), 0., places=2)
        self.assertEqual(apparent_mass_factor(1.), 0.)

    def test_moment(self):
        """The potential flow gives no force on a closed body, but a moment that turns it across the flow"""
        flow = self.direction(0.1, 0.05)
        _, moment, components = self.run_generator(self.generator(flow=flow, cross_flow_cd=0.), self.structure())
        np.testing.assert_allclose(components[0], 0., atol=1e-10)

        # the width counts for the angle of attack and the height for the sideslip
        factor = self.rho * self.speed ** 2 * flow[0] * apparent_mass_factor(0.5 * self.length / np.sqrt(0.2 * 0.15))
        volume_width, volume_height = (2. / 3. * np.pi * axis ** 2 * self.length for axis in (0.2, 0.15))
        friction = np.cross([0.5 * self.length, 0., 0.], components[2])
        np.testing.assert_allclose(moment - friction, [0., factor * flow[2] * volume_width,
                                                       -factor * flow[1] * volume_height], rtol=1e-3, atol=1e-8)

    def test_drag(self):
        """Drag of the cross-flow and friction"""
        flow = self.direction(0.2, 0.)
        generator = self.generator(half_height=0.2, flow=flow, cross_flow_cd=1.1, drag_area=0.03, drag_area_node=2)
        force, _, components = self.run_generator(generator, self.structure())
        pressure = 0.5 * self.rho * self.speed ** 2

        planform = 0.5 * np.pi * self.length * 0.2
        np.testing.assert_allclose(components[1], [0., 0., 1.1 * pressure * np.sin(0.2) ** 2 * planform], rtol=1e-3,
                                   atol=1e-10)

        # the width counts for a vertical cross-flow, the height for a horizontal one
        wide = dict(half_width=0.25, half_height=0.1, cross_flow_cd=1.1)
        for flow_yz, axis in (([0., 1.], 0.25), ([1., 0.], 0.1)):
            direction = np.append(np.cos(0.2), np.sin(0.2) * np.array(flow_yz))
            _, _, wide_components = self.run_generator(self.generator(flow=direction, **wide), self.structure())
            np.testing.assert_allclose(wide_components[1], np.append(0., flow_yz) * 1.1 * pressure * np.sin(0.2) ** 2 *
                                       0.5 * np.pi * self.length * axis, rtol=1e-3, atol=1e-10)

        eccentricity = np.sqrt(1. - (0.4 / self.length) ** 2)
        area = 2. * np.pi * 0.2 ** 2 * (1. + self.length / 0.4 / eccentricity * np.arcsin(eccentricity))
        self.assertAlmostEqual(generator.wetted_area / area, 1., places=3)
        fineness = self.length / 0.4
        cf = 0.455 / np.log10(self.speed * self.length / self.viscosity) ** 2.58
        cf *= 1. + 60. / fineness ** 3 + fineness / 400.
        np.testing.assert_allclose(components[2], cf * pressure * area * flow, rtol=1e-3)
        np.testing.assert_allclose(components[3], 0.03 * pressure * flow)
        np.testing.assert_allclose(force, components.sum(axis=0), atol=1e-10)

    def test_transition(self):
        """Laminar flow lowers the friction, down to the value of Blasius"""
        friction = [self.run_generator(self.generator(transition=transition), self.structure())[2][2, 0]
                    for transition in (0., 0.3, 1.)]
        self.assertTrue(friction[0] > friction[1] > friction[2])
        reynolds = self.speed * self.length / self.viscosity
        self.assertAlmostEqual(friction[2] / friction[0],
                               1.328 / np.sqrt(reynolds) / (0.455 / np.log10(reynolds) ** 2.58))
        # the flow behind the transition is the one of a plate that is turbulent from the leading edge
        turbulent = 0.455 / np.log10(reynolds) ** 2.58
        front = 0.3 * (1.328 / np.sqrt(0.3 * reynolds) - 0.455 / np.log10(0.3 * reynolds) ** 2.58)
        self.assertAlmostEqual(friction[1] / friction[0], (turbulent + front) / turbulent)

    def test_frames(self):
        """The same relative flow with an inclined body, an inclined flow and a body that moves through still air"""
        alpha, beta = 0.1, 0.05
        flow = self.direction(alpha, beta)
        reference = self.run_generator(self.generator(flow=flow, drag_area=0.01), self.structure())

        cga = algebra.euler2rot(np.array([0.2, -0.1, 0.3]))
        inclined = self.run_generator(self.generator(flow=cga.dot(flow), drag_area=0.01), self.structure(cga))
        tstep = self.structure(cga)
        tstep.for_vel[:3] = -self.speed * flow
        moving = self.run_generator(self.generator(speed=0., drag_area=0.01), tstep)
        tstep = self.structure(cga)
        tstep.pos_dot[:] = -self.speed * flow
        vibrating = self.run_generator(self.generator(speed=0., drag_area=0.01), tstep)
        for case in (inclined, moving, vibrating):
            np.testing.assert_allclose(case[0], reference[0], atol=1e-9)
            np.testing.assert_allclose(case[1], reference[1], atol=1e-9)
            np.testing.assert_allclose(case[2], reference[2].dot(cga.T), atol=1e-9)

    def test_pitch_rate(self):
        """The rotation gives opposite cross-flows at the two ends"""
        tstep = self.structure()
        rate = 1.
        tstep.for_vel[4] = rate
        flow = self.generator().relative_flow(tstep, np.array([[-1., 0., 0.], [1., 0., 0.]]), np.zeros((2, 3)), 0)
        # positive pitch rate: the nose moves up, and the air comes from above there
        np.testing.assert_allclose(flow, [[self.speed, 0., -rate], [self.speed, 0., rate]])

        # the potential flow gives no force, and the moment of the cross-flow at the centre of the body, x = 0.5
        factor = apparent_mass_factor(0.5 * self.length / np.sqrt(0.2 * 0.15)) * self.rho * self.speed
        volume = 2. / 3. * np.pi * 0.2 ** 2 * self.length
        generator = self.generator(cross_flow_cd=0.)
        generator.friction_coefficient = np.zeros_like
        force, moment, _ = self.run_generator(generator, tstep)
        np.testing.assert_allclose(force, 0., atol=1e-10)
        np.testing.assert_allclose(moment, [0., factor * 0.5 * rate * volume, 0.], rtol=1e-3, atol=1e-10)

    def test_bent_body(self):
        """A closed body in potential flow has no force if it is bent, and a moment for the mean angle of attack"""
        n_node = 41
        s = np.linspace(0., self.length, n_node)
        angle = 0.1 * (s / self.length) ** 2
        tstep = self.structure()
        tstep.pos = np.zeros((n_node, 3))
        tstep.pos[1:, 0] = np.cumsum(np.cos(0.5 * (angle[1:] + angle[:-1])) * np.diff(s))
        tstep.pos[1:, 2] = -np.cumsum(np.sin(0.5 * (angle[1:] + angle[:-1])) * np.diff(s))
        tstep.pos_dot = np.zeros((n_node, 3))
        generator = self.generator(cross_flow_cd=0., nodes=list(range(n_node)))
        generator.friction_coefficient = np.zeros_like
        forces, components = generator.calculate(tstep)
        np.testing.assert_allclose(components, 0., atol=1e-10)
        moment = np.cross(tstep.pos, forces).sum(axis=0)
        area = np.pi * 0.2 ** 2 * 4. * s / self.length * (1. - s / self.length)
        reference = self.rho * self.speed ** 2 * generator.apparent_mass * np.sum(area * np.sin(angle) * np.cos(angle)) * s[1]
        np.testing.assert_allclose(moment, [0., reference, 0.], rtol=5e-3, atol=1e-10)

    def test_overhang(self):
        """The ends of the body can be beyond the nodes"""
        flow = self.direction(0.1, 0.05)
        reference = self.run_generator(self.generator(flow=flow), self.structure())
        tstep = self.structure()
        tstep.pos[:, 0] = np.interp(self.node_x, [-1., 2.], [-0.7, 1.5])
        shifted = self.generator(flow=flow)
        shifted.cells['s'] = shifted.cells['s'] - 0.3
        shifted.cells['edges'] = shifted.cells['edges'] - 0.3
        force, moment, _ = self.run_generator(shifted, tstep)
        np.testing.assert_allclose(force, reference[0], atol=1e-10)
        np.testing.assert_allclose(moment, reference[1] - np.cross([0.3, 0., 0.], force), atol=1e-9)

    def test_velocity_field(self):
        """The position of the aircraft counts once in a field that depends on the position"""
        gust = {'u_inf': self.speed, 'u_inf_direction': [1., 0., 0.], 'offset': 0., 'relative_motion': False,
                'gust_shape': '1-cos', 'gust_parameters': {'gust_length': 10., 'gust_intensity': 3.}}
        generator = self.generator(velocity_field_generator='GustVelocityField', velocity_field_input=gust)
        tstep = self.structure()
        for x in (0., -2.5, -5., -12.):
            with self.subTest(x):
                tstep.for_pos[0] = x
                flow = generator.relative_flow(tstep, np.zeros((1, 3)), np.zeros((1, 3)), 0)
                vertical = 1.5 * (1. - np.cos(2. * np.pi * x / 10.)) if -10. <= x <= 0. else 0.
                self.assertAlmostEqual(abs(flow[0, 2]), vertical, places=6)

    def test_no_flow(self):
        force, moment, _ = self.run_generator(self.generator(speed=0.), self.structure())
        np.testing.assert_allclose(np.append(force, moment), 0.)

    def test_folded_body(self):
        tstep = self.structure()
        tstep.pos[2:] = 2. * tstep.pos[1] - tstep.pos[2:]
        with self.assertRaisesRegex(ValueError, 'turns back'):
            self.run_generator(self.generator(), tstep)

    def test_wrong_input(self):
        for settings in ({'nodes': [0]}, {'position': [0., 1.]}, {'position': np.zeros(401)}, {'transition': 1.5},
                         {'half_width': -0.1}, {'half_width': 0.}):
            with self.assertRaises(ValueError):
                self.generator(**settings)


if __name__ == '__main__':
    unittest.main()
