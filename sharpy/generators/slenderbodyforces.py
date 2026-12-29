import numpy as np

import sharpy.utils.algebra as algebra
import sharpy.utils.cout_utils as cout
import sharpy.utils.generator_interface as generator_interface
import sharpy.utils.settings as settings_utils


@generator_interface.generator
class SlenderBodyForces(generator_interface.BaseGenerator):
    r"""
    Aerodynamic forces of a slender body, such as a fuselage, on the beam

    This generator is used in the coupled solvers through the ``runtime_generators`` setting:

    .. python::
        settings['StaticCoupled']['runtime_generators'] = {'SlenderBodyForces': {'nodes': [...], ...}}

    The body has elliptical cross-sections with the half width :math:`a` and the half height :math:`b`. Its axis is the
    line through the beam nodes given in ``nodes``, from the nose to the tail, and it bends with the beam. The height is
    along the :math:`z` axis of the ``A`` frame. With the velocity of the flow relative to the axis divided into the part
    along the axis, :math:`v_t`, and the parts along the height and the width, :math:`v_b` and :math:`v_a`, the forces
    are:

        1. Potential flow (Munk): :math:`\rho k\,\mathrm{d}(v_t (v_b \pi a^2 + v_a \pi b^2))`, with each part in the direction
           of its cross-flow. On a closed body this is a pure moment, also if the body is bent. The factor :math:`k` is
           the one of an ellipsoid of revolution with the same length and maximum cross-section.

        2. Drag of the cross-flow (Allen and Perkins):
           :math:`\rho c |v_n| (v_b a + v_a b)\mathrm{d}s`, with the ``cross_flow_cd`` :math:`c`.

        3. Friction on the wetted area, along the flow: flat plate with the transition at ``transition``, times a form factor.

        4. Drag of other parts, for example an engine or a landing gear, from their ``drag_area`` at one node.

    The components in the ``G`` frame are stored in ``aero_tstep.postproc_node['body_forces']`` in this order, and
    :class:`~sharpy.postproc.dragdistribution.DragDistribution` writes them.

    Note:
        The forces are quasi-steady: the apparent mass times the acceleration of the cross-flow is not included. The effect
        of the body on the lattice and the upwash of the lattice at the body are not included either. The lattice should
        therefore continue through the body, such that it carries the lift there. Its viscous drag inside the body can be
        removed with the settings ``skip_nodes`` and ``skip_fraction`` of
        :class:`~sharpy.generators.polaraeroforces.PolarCorrection`.

        The velocity of the body is the one of the structure. ``rbm_vel_g`` of the static UVLM solver is not seen here:
        use a velocity field instead. If a time-domain solution follows a static one, both coupled solvers need this
        generator. Otherwise, the time-domain solver keeps the forces of the static solution.
    """
    generator_id = 'SlenderBodyForces'
    generator_classification = 'runtime'

    components = ('body_potential', 'body_cross_flow', 'body_friction', 'body_other')

    settings_types = dict()
    settings_default = dict()
    settings_description = dict()

    settings_types['nodes'] = 'list(int)'
    settings_default['nodes'] = []
    settings_description['nodes'] = 'Nodes of the beam along the body, from the nose to the tail'

    settings_types['position'] = 'list(float)'
    settings_default['position'] = []
    settings_description['position'] = 'Distance of the cross-sections from the first node, measured along the axis'

    settings_types['half_width'] = 'list(float)'
    settings_default['half_width'] = []
    settings_description['half_width'] = 'Half width of the cross-sections, linear between them'

    settings_types['half_height'] = 'list(float)'
    settings_default['half_height'] = []
    settings_description['half_height'] = 'Half height of the cross-sections, linear between them'

    settings_types['rho'] = 'float'
    settings_default['rho'] = 1.225
    settings_description['rho'] = 'Air density'

    settings_types['kinematic_viscosity'] = 'float'
    settings_default['kinematic_viscosity'] = 1.46e-5
    settings_description['kinematic_viscosity'] = 'Kinematic viscosity of the air'

    settings_types['velocity_field_generator'] = 'str'
    settings_default['velocity_field_generator'] = 'SteadyVelocityField'
    settings_description['velocity_field_generator'] = 'Velocity field generator, the same as in the UVLM solver'

    settings_types['velocity_field_input'] = 'dict'
    settings_default['velocity_field_input'] = {}
    settings_description['velocity_field_input'] = 'Settings of the velocity field generator'

    settings_types['dt'] = 'float'
    settings_default['dt'] = 0.
    settings_description['dt'] = 'Time step, for a velocity field that depends on time'

    settings_types['transition'] = 'float'
    settings_default['transition'] = 0.
    settings_description['transition'] = 'Transition as a fraction of the length. Turbulent from the nose if zero'

    settings_types['cross_flow_cd'] = 'float'
    settings_default['cross_flow_cd'] = 0.84
    settings_description['cross_flow_cd'] = 'Drag coefficient of the cross-flow: 1.2 for a circular cylinder times ' \
                                            '0.7 for the finite length'

    settings_types['drag_area'] = 'float'
    settings_default['drag_area'] = 0.
    settings_description['drag_area'] = 'Drag of other parts divided by the dynamic pressure'

    settings_types['drag_area_node'] = 'int'
    settings_default['drag_area_node'] = 0
    settings_description['drag_area_node'] = 'Node where the drag of the other parts acts'

    settings_types['n_cells'] = 'int'
    settings_default['n_cells'] = 200
    settings_description['n_cells'] = 'Number of cells for the integration along the body'

    settings_table = settings_utils.SettingsTable()
    __doc__ += settings_table.generate(settings_types, settings_default, settings_description)

    def __init__(self):
        self.settings = None
        self.velocity_generator = None
        self.nodes = None
        self.cells = None
        self.wetted_area = None
        self.length = None
        self.fineness = None
        self.apparent_mass = None

    def initialise(self, in_dict, data=None, restart=False):
        self.settings = in_dict
        settings_utils.to_custom_types(self.settings, self.settings_types, self.settings_default, no_ctype=True)

        self.nodes = np.array(self.settings['nodes'], dtype=int)
        if len(self.nodes) < 2:
            raise ValueError('SlenderBodyForces needs at least two nodes')
        position, half_width, half_height = (np.array(self.settings[name], dtype=float)
                                             for name in ('position', 'half_width', 'half_height'))
        if not (len(position) == len(half_width) == len(half_height) >= 2 and np.all(np.diff(position) > 0.)):
            raise ValueError('SlenderBodyForces needs the width and height at two or more increasing positions')
        if min(half_width.min(), half_height.min()) < 0. or not (half_width * half_height).max() > 0.:
            raise ValueError('SlenderBodyForces needs positive cross-sections')
        if not 0. <= self.settings['transition'] <= 1.:
            raise ValueError('SlenderBodyForces: the transition is a fraction of the length')

        # the cells end at the given cross-sections as well, where the slope changes
        edges = np.unique(np.append(position, np.linspace(position[0], position[-1], self.settings['n_cells'] + 1)))
        a, b = np.interp(edges, position, half_width), np.interp(edges, position, half_height)
        ds = np.diff(edges)
        mean_a, mean_b = 0.5 * (a[1:] + a[:-1]), 0.5 * (b[1:] + b[:-1])
        ratio = np.divide(mean_a - mean_b, mean_a + mean_b, out=np.zeros_like(ds), where=mean_a + mean_b > 0.) ** 2
        perimeter = np.pi * (mean_a + mean_b) * (1. + 3. * ratio / (10. + np.sqrt(4. - 3. * ratio)))
        self.cells = {'edges': edges,
                      's': 0.5 * (edges[1:] + edges[:-1]),
                      'ds': ds,
                      'a': mean_a,
                      'b': mean_b,
                      'area_a': np.pi * a ** 2,
                      'area_b': np.pi * b ** 2,
                      'wetted_area': perimeter * np.sqrt(ds ** 2 + 0.25 * np.diff(a + b) ** 2)}
        self.wetted_area = self.cells['wetted_area'].sum()
        self.length = position[-1] - position[0]
        self.fineness = self.length / (2. * np.sqrt((a * b).max()))
        self.apparent_mass = apparent_mass_factor(self.fineness)

        velocity_generator = generator_interface.generator_from_string(self.settings['velocity_field_generator'])
        self.velocity_generator = velocity_generator()
        self.velocity_generator.initialise(self.settings['velocity_field_input'], restart=restart)

        cout.cout_wrap('Slender body: length {:.4g}, wetted area {:.4g}, apparent mass factor {:.3g}'.format(
            self.length, self.wetted_area, self.apparent_mass), 1)

    def generate(self, params):
        """
        Add the forces to the runtime forces of the structural time step
        """
        data, struct_tstep, aero_tstep = params['data'], params['struct_tstep'], params['aero_tstep']

        forces, components = self.calculate(struct_tstep, data.ts)
        for node, force in zip(self.nodes, forces):
            struct_tstep.runtime_steady_forces[node, :3] += self.rotation_a_to_b(data.structure, struct_tstep,
                                                                                 node).dot(force)
        other = self.other_drag(struct_tstep, data.ts)
        node = self.settings['drag_area_node']
        struct_tstep.runtime_steady_forces[node, :3] += self.rotation_a_to_b(data.structure, struct_tstep,
                                                                             node).dot(other)

        aero_tstep.postproc_node['body_forces'] = np.vstack((components, other)).dot(struct_tstep.cga().T)

    def teardown(self):
        pass

    @staticmethod
    def rotation_a_to_b(structure, struct_tstep, node):
        i_elem, i_node_in_elem = structure.node_master_elem[node]
        return algebra.crv2rotation(struct_tstep.psi[i_elem, i_node_in_elem, :]).T

    def relative_flow(self, struct_tstep, pos, pos_dot, ts):
        """
        Velocity of the flow relative to points of the aircraft

        Args:
            struct_tstep (StructTimeStepInfo): Structural time step
            pos (np.array): Position of the points in the A frame, one per row
            pos_dot (np.array): Velocity of the points relative to the A frame
            ts (int): Time step

        Returns:
            np.array: Velocities in the A frame, one per row
        """
        cga = struct_tstep.cga()
        flow = [np.zeros((3, 1, len(pos)))]
        # as for the lattice, the coordinates do not include the position of the A frame
        self.velocity_generator.generate({'zeta': [pos.dot(cga.T).T.reshape(3, 1, -1)],
                                          'override': True,
                                          'for_pos': struct_tstep.for_pos[:3],
                                          'ts': ts,
                                          'dt': self.settings['dt'],
                                          't': ts * self.settings['dt'],
                                          'is_wake': False}, flow)
        body_velocity = struct_tstep.for_vel[:3] + np.cross(struct_tstep.for_vel[3:], pos) + pos_dot
        return flow[0][:, 0, :].T.dot(cga) - body_velocity

    def calculate(self, struct_tstep, ts=0):
        """
        Forces of the body without the other parts

        Returns:
            tuple: Forces at each node and the sum of each component, both in the A frame
        """
        cells, rho = self.cells, self.settings['rho']
        node_pos, node_pos_dot = struct_tstep.pos[self.nodes], struct_tstep.pos_dot[self.nodes]

        segments = np.diff(node_pos, axis=0)
        lengths = np.linalg.norm(segments, axis=1)
        if not np.all(lengths > 0.):
            raise ValueError('SlenderBodyForces: two nodes of the body have the same position')
        segments /= lengths[:, np.newaxis]
        node_s = np.append(0., np.cumsum(lengths))
        # the direction of the axis is continuous
        node_tangent = np.vstack((segments[0], segments[1:] + segments[:-1], segments[-1]))
        norm = np.linalg.norm(node_tangent, axis=1)
        if norm.min() < 1e-6:
            raise ValueError('SlenderBodyForces: the axis of the body turns back at a node')
        node_tangent /= norm[:, np.newaxis]

        def find_element(s):
            """Element of the axis and position in it. The ends of the body can be outside the nodes"""
            element = np.clip(np.searchsorted(node_s, s) - 1, 0, len(lengths) - 1)
            return element, ((s - node_s[element]) / lengths[element])[:, np.newaxis]

        def cross_section(s):
            """Axes of the cross-section and components of the flow along them"""
            element, weight = find_element(s)
            pos, pos_dot = ((1. - weight) * values[element] + weight * values[element + 1]
                            for values in (node_pos, node_pos_dot))
            weight = np.clip(weight, 0., 1.)
            tangent = (1. - weight) * node_tangent[element] + weight * node_tangent[element + 1]
            tangent /= np.linalg.norm(tangent, axis=1)[:, np.newaxis]
            height = np.array([0., 0., 1.]) - tangent[:, 2:] * tangent
            if np.linalg.norm(height, axis=1).min() < 1e-6:
                raise ValueError('SlenderBodyForces: the body is parallel to the z axis of the A frame')
            height /= np.linalg.norm(height, axis=1)[:, np.newaxis]
            width = np.cross(height, tangent)
            flow = self.relative_flow(struct_tstep, pos, pos_dot, ts)
            return (width, height, flow, *(np.einsum('ij,ij->i', flow, axis)[:, np.newaxis]
                                           for axis in (tangent, width, height)))

        # the potential flow gives the change of the cross-flow momentum along the axis
        width, height, _, axial, v_a, v_b = cross_section(cells['edges'])
        momentum = axial * (v_a * cells['area_b'][:, np.newaxis] * width + v_b * cells['area_a'][:, np.newaxis] * height)

        width, height, flow, _, v_a, v_b = cross_section(cells['s'])
        speed = np.linalg.norm(flow, axis=1)
        cross_flow = (rho * self.settings['cross_flow_cd'] * cells['ds'])[:, np.newaxis] * np.hypot(v_a, v_b) * \
            (v_a * cells['b'][:, np.newaxis] * width + v_b * cells['a'][:, np.newaxis] * height)
        friction = 0.5 * rho * self.friction_coefficient(speed) * cells['wetted_area'] * speed

        components = np.array([rho * self.apparent_mass * np.diff(momentum, axis=0),
                               cross_flow,
                               friction[:, np.newaxis] * flow])
        element, weight = find_element(cells['s'])

        # the two nodes of the element get the same resultant force and moment
        cell_forces = components.sum(axis=0)
        forces = np.zeros((len(self.nodes), 3))
        np.add.at(forces, element, (1. - weight) * cell_forces)
        np.add.at(forces, element + 1, weight * cell_forces)
        return forces, components.sum(axis=1)

    def other_drag(self, struct_tstep, ts=0):
        """
        Drag of the other parts in the A frame
        """
        node = self.settings['drag_area_node']
        flow = self.relative_flow(struct_tstep, struct_tstep.pos[[node]], struct_tstep.pos_dot[[node]], ts)[0]
        return 0.5 * self.settings['rho'] * np.linalg.norm(flow) * flow * self.settings['drag_area']

    def friction_coefficient(self, speed):
        """
        Mean friction coefficient of the wetted area, with the form factor of a body of revolution
        """
        reynolds = np.maximum(speed * self.length / self.settings['kinematic_viscosity'], 1e3)
        transition = self.settings['transition']

        def turbulent(re):
            return 0.455 / np.log10(re) ** 2.58

        cf = turbulent(reynolds)
        if transition > 0.:
            reynolds_transition = np.maximum(transition * reynolds, 1e3)
            cf = cf + transition * (1.328 / np.sqrt(reynolds_transition) - turbulent(reynolds_transition))
        return cf * (1. + 60. / self.fineness ** 3 + self.fineness / 400.)


def apparent_mass_factor(fineness):
    """
    Difference of the apparent mass factors of an ellipsoid of revolution across and along its axis

    Args:
        fineness (float): Length divided by diameter, larger than one
    """
    if fineness <= 1.:
        return 0.
    e = np.sqrt(1. - 1. / fineness ** 2)
    log = np.log((1. + e) / (1. - e))
    alpha = 2. * (1. - e ** 2) / e ** 3 * (0.5 * log - e)
    beta = 1. / e ** 2 - (1. - e ** 2) / (2. * e ** 3) * log
    return beta / (2. - beta) - alpha / (2. - alpha)
