import numpy as np
import os
import sharpy.utils.generator_interface as generator_interface
import sharpy.utils.settings as settings
import sharpy.utils.algebra as algebra
from sharpy.aero.utils.utils import magnitude_and_direction_of_relative_velocity, local_stability_axes, span_chord
from sharpy.aero.utils.airfoilpolars import FlapPolar, thin_airfoil_flap
from sharpy.utils.generate_cases import get_aoacl0_from_camber, get_cm_from_camber
import sharpy.utils.cout_utils as cout


@generator_interface.generator
class PolarCorrection(generator_interface.BaseGenerator):
    r"""
    This generator corrects the aerodynamic forces from UVLM based on the airfoil polars provided by the user in the
    ``aero.h5`` file. Polars are entered for each airfoil, in a table comprising ``AoA (rad), CL, CD, CM``.

    This ``generator_id = 'PolarCorrection'`` and can be used in the coupled solvers through the
    ``correct_forces_method`` setting as:

    .. python::
        settings = dict()  # SHARPy settings
        settings['StaticCoupled']['correct_forces_method'] = 'PolarCorrection'
        settings['StaticCoupled']['correct_forces_settings'] = {'cd_from_cl': 'off',  # recommended settings (default)
                                                                'correct_lift': 'off',
                                                                'moment_from_polar': 'off'}

    These are the steps needed to correct the forces:

        1. The force coming from UVLM is divided into induced drag (parallel to the incoming flow velocity) and lift
          (the remaining force).

    If ``cd_from_cl == 'on'``.
        2. The viscous drag and pitching moment are found at the computed lift coefficient. Then forces and
           moments are updated

    Else, the angle of attack is computed:

            2. The angle of attack is computed based on that lift force and the angle of zero lift computed from the
               airfoil polar and assuming the potential flow lift curve slope of :math:`2 \pi`

        3. The drag force is computed based on the angle of attack and the polars provided by the user

        4. If ``correct_lift == 'on'``, the lift coefficient is also corrected with the polar data. Else, only the
           UVLM results are used.

    The pitching moment is added in a similar manner as the viscous drag. However, if ``moment_from_polar == 'on'``
    and ``correct_lift == 'on'``, the total moment (the one used for the FSI) is computed just from polar data,
    overriding any moment computed in SHARPy. That is, the moment will include the polar pitching moment, and moments
    due to lift and drag computed from the polar data.

    The polars can depend on the flap deflection and the Reynolds number (see the ``polars`` group in the ``aero.h5``
    file). The deflection is then the one that the grid has at each node, and the Reynolds number is based on the local
    velocity and chord. The UVLM includes the inviscid effect of the flap on lift, induced drag and pitching moment:

        * With ``cd_from_cl == 'on'``, the lift coefficient includes the flap. This is recommended to compare the drag
          of different flap deflections.

        * With ``cd_from_cl == 'off'``, the zero-lift angle of attack is corrected with thin airfoil theory for the
          flap.

        * The moment of the polar contains the camber and the flap, which are in the UVLM moment too. Set
          ``subtract_inviscid_moment`` to ``'on'`` to include them once.

    Outside the range of these polars, the values at the limit of the range are used.

    The viscous drag of each node is stored in the ``postproc_node`` dictionary of the aerodynamic time step. The
    ``DragDistribution`` postprocessor writes it next to the drag of the UVLM.

    """
    generator_id = 'PolarCorrection'

    settings_types = dict()
    settings_default = dict()
    settings_description = dict()
    settings_options = dict()

    settings_types['correct_lift'] = 'bool'
    settings_default['correct_lift'] = False
    settings_description['correct_lift'] = 'Correct lift according to the polars'

    settings_types['cd_from_cl'] = 'bool'
    settings_default['cd_from_cl'] = False
    settings_description['cd_from_cl'] = 'Interpolate the C_D for the given C_L, as opposed to getting the C_D from ' \
                                         'the section AoA.'

    settings_types['moment_from_polar'] = 'bool'
    settings_default['moment_from_polar'] = False
    settings_description['moment_from_polar'] = 'If ``correct_lift`` is selected, it will compute the pitching moment ' \
                                                'simply from polar derived data, i.e. the polars Cm and the moments' \
                                                'arising from the lift and drag (derived from the polar) contribution. ' \
                                                'Else, it will add the polar Cm to the moment already computed by ' \
                                                'SHARPy.'    

    settings_types['subtract_inviscid_moment'] = 'bool'
    settings_default['subtract_inviscid_moment'] = False
    settings_description['subtract_inviscid_moment'] = 'Subtract the pitching moment of the camber line and the flap ' \
                                                       '(thin airfoil theory) from the polar Cm, because the UVLM ' \
                                                       'moment includes it. Not used if the moment comes from the ' \
                                                       'polar only.'

    settings_types['kinematic_viscosity'] = 'float'
    settings_default['kinematic_viscosity'] = 1.46e-5
    settings_description['kinematic_viscosity'] = 'Kinematic viscosity of the fluid. Only used if the polars depend ' \
                                                  'on the Reynolds number.'

    settings_types['add_rotation'] = 'bool'
    settings_default['add_rotation'] = False
    settings_description['add_rotation'] = 'Add rotation velocity. Probably needed in steady computations'

    settings_types['rot_vel_g'] = 'list(float)'
    settings_default['rot_vel_g'] = [0., 0., 0.] 
    settings_description['rot_vel_g'] = 'Rotation velocity in G FoR. Only used if add_rotation = True'

    settings_types['centre_rot_g'] = 'list(float)'
    settings_default['centre_rot_g'] = [0., 0., 0.] 
    settings_description['centre_rot_g'] = 'Centre of rotation in G FoR. Only used if add_rotation = True'

    settings_types['skip_surfaces'] = 'list(int)'
    settings_default['skip_surfaces'] = []
    settings_description['skip_surfaces'] = 'Surfaces on which force correction is skipped.'

    settings_types['skip_nodes'] = 'list(int)'
    settings_default['skip_nodes'] = []
    settings_description['skip_nodes'] = 'Nodes at which force correction is skipped, for example inside a fuselage.'

    settings_types['skip_fraction'] = 'list(float)'
    settings_default['skip_fraction'] = []
    settings_description['skip_fraction'] = 'Fraction of the strip at each of the ``skip_nodes`` that is not corrected. ' \
                                            'The whole strips if empty. The strip of a node reaches halfway to its ' \
                                            'neighbours.'

    settings_types['aoa_cl0'] = 'list(float)'
    settings_default['aoa_cl0'] = []
    settings_description['aoa_cl0'] = 'Angle of attack for which zero lift is achieved specified in deg for each airfoil.'
    
    settings_types['write_induced_aoa'] = 'bool'
    settings_default['write_induced_aoa'] = False
    settings_description['write_induced_aoa'] = 'Write induced aoa of each node to txt file.'

    settings_table = settings.SettingsTable()
    __doc__ += settings_table.generate(settings_types, settings_default, settings_description, settings_options,
                                       header_line='This generator takes in the following settings.')

    def __init__(self):
        self.folder = None
        self.cd_from_cl = None
        self.list_aoa_cl0 = None
        self.list_inviscid_cm = None
        self.out_of_range = False
        self.settings = None

        self.aero = None
        self.structure = None
        self.rho = None
        self.vortex_radius = None
        self.n_node = None
        self.strips = None

    def initialise(self, in_dict, **kwargs):
        self.settings = in_dict
        settings.to_custom_types(self.settings, self.settings_types, self.settings_default)

        self.aero = kwargs.get('aero')
        self.structure = kwargs.get('structure')
        self.n_node = self.structure.num_node
        self.rho = kwargs.get('rho')
        self.vortex_radius = kwargs.get('vortex_radius', 1e-6)
        self.list_aoa_cl0 = np.deg2rad(self.settings['aoa_cl0'])  # setting in deg, polars in rad
        self.cd_from_cl = self.settings['cd_from_cl']
        self.folder = kwargs.get('output_folder') + '/aoa_induced/'

        if not self.cd_from_cl and len(self.list_aoa_cl0) == 0:
            # compute aoa for cl0 if not specified in settings
            self.compute_aoa_cl0_from_airfoil_data(self.aero)

        if self.settings['subtract_inviscid_moment']:
            self.compute_inviscid_cm_from_airfoil_data(self.aero)

        self.strips = self.find_strips(self.aero, self.structure)

        skip_nodes, skip_fraction = self.settings['skip_nodes'], self.settings['skip_fraction']
        if len(skip_fraction) not in (0, len(skip_nodes)) or any(not 0. <= value <= 1. for value in skip_fraction):
            raise ValueError('PolarCorrection: skip_fraction needs one value between 0 and 1 for each of the skip_nodes')
        self.corrected_fraction = {node: 1. - value for node, value in
                                   zip(skip_nodes, skip_fraction if len(skip_fraction) else [1.] * len(skip_nodes))}

    def generate(self, **params):
        """
        Keyword Args:
            aero_kstep (:class:`sharpy.utils.datastructures.AeroTimeStepInfo`): Current aerodynamic substep
            structural_kstep (:class:`sharpy.utils.datastructures.StructTimeStepInfo`): Current structural substep
            struct_forces (np.array): Array with the aerodynamic forces mapped on the structure in the B frame of
              reference

        Returns:
            np.array: New corrected structural forces
        """
        aero_kstep = params['aero_kstep']
        structural_kstep = params['structural_kstep']
        struct_forces = params['struct_forces']
        ts = params['ts']

        aerogrid = self.aero
        structure = self.structure
        rho = self.rho
        correct_lift = self.settings['correct_lift']
        moment_from_polar = self.settings['moment_from_polar']
        
        list_aoa_induced = []

        data_dict = aerogrid.data_dict
        if aerogrid.polars is None:
            return struct_forces
        new_struct_forces = np.zeros_like(struct_forces)

        nnode = struct_forces.shape[0]
        all_in_range = True
        # viscous drag in the G frame and data of the section at each spanwise node of the grid
        sections = {name: [np.zeros((n_values, zeta.shape[2])) for zeta in aero_kstep.zeta]
                    for name, n_values in (('viscous_drag', 3), ('section_polar', 5))}

        # Compute induced velocities at the structural points
        cga = algebra.quat2rotation(structural_kstep.quat)
        pos_g = np.array([cga.dot(structural_kstep.pos[inode]) + np.array([0, 0, 0]) for inode in range(nnode)])

        for inode in range(nnode):
            new_struct_forces[inode, :] = struct_forces[inode, :].copy()
            corrected_fraction = self.corrected_fraction.get(inode, 1.)
            if not data_dict['aero_node'][inode] or corrected_fraction == 0.:
                continue

            ielem_master, inode_in_master = structure.node_master_elem[inode]
            cgb_master = cga.dot(algebra.crv2rotation(structural_kstep.psi[ielem_master, inode_in_master, :]))

            # a node may belong to several surfaces, with different orientations, airfoils and flaps
            for i_strip, (isurf, i_n, ielem, inode_in_elem) in enumerate(self.strips[inode]):
                if isurf in self.settings['skip_surfaces']:
                    continue
                iairfoil = data_dict['airfoil_distribution'][ielem, inode_in_elem]
                polar = aerogrid.polars[iairfoil]
                cgb = cga.dot(algebra.crv2rotation(structural_kstep.psi[ielem, inode_in_elem, :]))

                # UVLM forces and moments of this surface at the node in the G frame
                if len(self.strips[inode]) == 1:
                    force_g = cgb_master.dot(struct_forces[inode, :3])
                    moment_g = cgb_master.dot(struct_forces[inode, 3:])
                else:
                    lattice_forces = aero_kstep.forces[isurf][:, :, i_n]
                    arms = aero_kstep.zeta[isurf][:, :, i_n] - pos_g[inode][:, None]
                    force_g = lattice_forces[:3].sum(axis=1)
                    moment_g = (lattice_forces[3:6] + np.cross(arms, lattice_forces[:3], axis=0)).sum(axis=1)

                # computing surface area of panels contributing to force. The chord is the one without deflection
                _, span, dir_chord, _ = span_chord(i_n, aero_kstep.zeta[isurf])
                chord = aero_kstep.strip_chord[isurf][i_n]
                area = span * chord

                # Define the relative velocity and its direction
                urel, dir_urel = magnitude_and_direction_of_relative_velocity(structural_kstep.pos[inode, :],
                                                                              structural_kstep.pos_dot[inode, :],
                                                                              structural_kstep.for_vel[:],
                                                                              cga,
                                                                              aero_kstep.u_ext[isurf][:, :, i_n],
                                                                              self.settings['add_rotation'],
                                                                              self.settings['rot_vel_g'],
                                                                              self.settings['centre_rot_g'],)
                # Coefficient to change from aerodynamic coefficients to forces (and viceversa)
                coef = 0.5 * rho * np.linalg.norm(urel) ** 2 * area

                reynolds = np.linalg.norm(urel) * chord / self.settings['kinematic_viscosity']
                # the deflection that the grid has at this node
                deflection = aero_kstep.strip_deflection[isurf][i_n]
                flap_aoa_0cl, flap_cm = 0., 0.
                in_range = True
                flap_polar = isinstance(polar, FlapPolar)
                if flap_polar:
                    # the deflection of the polar. Without a flap in the grid the chord of the flap is zero
                    polar_deflection = np.clip(deflection, polar.deflection[0], polar.deflection[-1])
                    flap_aoa_0cl, flap_cm = thin_airfoil_flap(polar_deflection, aero_kstep.strip_flap_chord[isurf][i_n])
                    in_range = polar.in_range(deflection, reynolds)
                    polar = polar.get_polar(deflection, reynolds)

                # Stability axes - projects forces in B onto S
                c_bs = local_stability_axes(cgb.T.dot(dir_urel), cgb.T.dot(dir_chord))
                c_gs = cgb.dot(c_bs)
                forces_s = c_gs.T.dot(force_g)
                moment_s = c_gs.T.dot(moment_g)
                uvlm_forces_s, uvlm_moment_s = forces_s.copy(), moment_s.copy()
                # Compute the associated lift
                cl = forces_s[2] / coef

                if self.cd_from_cl:
                    # Compute the drag from the UVLM computed lift
                    cl_polar = np.clip(cl, polar.table[:, 1].min(), polar.table[:, 1].max())
                    lift_in_range = cl_polar == cl
                    # one table gives no drag and no moment outside its range
                    cd, cm = polar.get_cdcm_from_cl(cl_polar if flap_polar else cl)

                else:
                    """
                    Compute L, D, M from polar depending on:
                    ii) Compute the effective angle of attack from potential flow theory or specified it as setting
                    input. The local lift curve slope is 2pi and the zero-lift angle of attack is given by thin 
                    airfoil theory or specified it as setting input. From this, the effective angle of attack is 
                    computed for the section and includes 3D effects.
                    """
                    aoa = cl / 2 / np.pi + self.list_aoa_cl0[iairfoil] + flap_aoa_0cl
                    if i_strip == 0:
                        list_aoa_induced.append(aoa)
                    lift_in_range = polar.table[0, 0] <= aoa <= polar.table[-1, 0]
                    if flap_polar:
                        aoa = np.clip(aoa, polar.table[0, 0], polar.table[-1, 0])
                    # Compute the coefficients associated to that angle of attack
                    cl_polar, cd, cm = polar.get_coefs(aoa)

                    if correct_lift:
                        # Use polar generated CL rather than UVLM computed CL
                        cl = cl_polar

                in_range = bool(in_range and lift_in_range)

                # Recompute the forces based on the coefficients (side force is uncorrected)
                forces_s[0] += cd * coef  # add viscous drag to induced drag from UVLM
                forces_s[2] = cl * coef

                # Pitching moment
                # The panels are shifted by 0.25 of a panel aft from the leading edge
                panel_shift = 0.25 * (aero_kstep.zeta[isurf][:, 1, i_n] - aero_kstep.zeta[isurf][:, 0, i_n])
                ref_point = aero_kstep.zeta[isurf][:, 0, i_n] + 0.25 * chord * dir_chord - panel_shift

                # viscous contribution (pure moment)
                moment_s[1] += cm * coef * chord
                if self.settings['subtract_inviscid_moment'] and (flap_polar or lift_in_range):
                    # the UVLM moment includes the camber line and the flap
                    moment_s[1] -= (self.list_inviscid_cm[iairfoil] + flap_cm) * coef * chord

                # moment due to drag
                arm_s = c_gs.T.dot(ref_point - pos_g[inode])
                moment_polar_drag = algebra.cross3(arm_s, cd * coef * np.array([1., 0, 0]))  # drag along x_s
                moment_s += moment_polar_drag

                # moment due to lift (if corrected)
                if correct_lift and moment_from_polar:
                    # add moment from scratch: cm_polar + cm_drag_polar + cl_lift_polar
                    moment_s = np.zeros(3)
                    moment_s[1] = cm * coef * chord
                    moment_s += moment_polar_drag
                    moment_polar_lift = algebra.cross3(arm_s, forces_s[2] * np.array([0, 0, 1]))
                    moment_s += moment_polar_lift

                # the node keeps the forces of its other surfaces
                c_bs_master = cgb_master.T.dot(c_gs)
                new_struct_forces[inode, 0:3] += corrected_fraction * c_bs_master.dot(forces_s - uvlm_forces_s)
                new_struct_forces[inode, 3:6] += corrected_fraction * c_bs_master.dot(moment_s - uvlm_moment_s)

                sections['viscous_drag'][isurf][:, i_n] = corrected_fraction * cd * coef * dir_urel
                sections['section_polar'][isurf][:, i_n] = cl, cd, reynolds, deflection, in_range
                all_in_range = all_in_range and in_range

        aero_kstep.postproc_node.update(sections)
        if not all_in_range and not self.out_of_range:
            cout.cout_wrap('Some sections are outside the range of the polars', 3)
        self.out_of_range = not all_in_range

        if self.settings['write_induced_aoa']:
            self.write_induced_aoa_of_each_node(ts, list_aoa_induced)

        return new_struct_forces

    def find_strips(self, aerogrid, structure):
        """
        Finds the surfaces of each node, and for each one the element that has the airfoil and the orientation

        Args:
            aerogrid (:class:`~sharpy.aero.models.aerogrid.Aerogrid`): Aerodynamic grid
            structure (:class:`~sharpy.structure.models.beam.Beam`): Beam

        Returns:
            list: Tuples ``(surface, spanwise node in the surface, element, node in the element)`` for each node
        """
        strips = []
        for inode in range(self.n_node):
            strips.append([])
            if not aerogrid.data_dict['aero_node'][inode]:
                continue
            # the master element first, if it belongs to the surface
            elements = [tuple(structure.node_master_elem[inode])]
            elements += [tuple(position) for position in np.argwhere(structure.connectivities == inode)]
            for mapping in aerogrid.struct2aero_mapping[inode]:
                ielem, inode_in_elem = next(position for position in elements if
                                            aerogrid.data_dict['surface_distribution'][position[0]] == mapping['i_surf'])
                strips[-1].append((mapping['i_surf'], mapping['i_n'], ielem, inode_in_elem))
        return strips

    def write_induced_aoa_of_each_node(self,ts, list_aoa_induced):
        '''
        Writes induced aoa of each node to txt file for each timestep. 

        Args:
            ts (int): simulation timestep 
            list_aoa_induced (list(float)): list with induced aoa of each node
        '''
        if ts == 0 and not os.path.exists(self.folder):
            os.makedirs(self.folder)
            
        np.savetxt(self.folder + '/aoa_induced_ts_{}.txt'.format(ts),
                   np.transpose(np.transpose(np.array(list_aoa_induced))),
                   fmt='%10e',
                   delimiter=',',
                   header='aoa_induced',
                   comments='#')
                   

    def compute_aoa_cl0_from_airfoil_data(self, aerogrid):
        """
         Computes the angle of attack for which zero lift is achieved for every airfoil
        """
        self.list_aoa_cl0 = np.zeros(len(aerogrid.data_dict['airfoils']))
        # the keys of the h5 file are in alphabetical order: '10' comes before '2'
        for airfoil, airfoil_coords in aerogrid.data_dict['airfoils'].items():
            self.list_aoa_cl0[int(airfoil)] = get_aoacl0_from_camber(airfoil_coords[:, 0], airfoil_coords[:, 1])

    def compute_inviscid_cm_from_airfoil_data(self, aerogrid):
        """
        Computes the pitching moment coefficient about the quarter chord of the camber line of every airfoil with thin
        airfoil theory. See Abbott, Theory of wing sections, pg 69
        """
        self.list_inviscid_cm = np.zeros(len(aerogrid.data_dict['airfoils']))
        for airfoil, coords in aerogrid.data_dict['airfoils'].items():
            self.list_inviscid_cm[int(airfoil)] = get_cm_from_camber(coords[:, 0], coords[:, 1])


@generator_interface.generator
class EfficiencyCorrection(generator_interface.BaseGenerator):
    """
    The efficiency and constant terms are introduced by means of the array ``airfoil_efficiency`` in the ``aero.h5``

    .. math::
        \mathbf{f}_{struct}^B &= \varepsilon^f_0 \mathbf{f}_{i,struct}^B + \varepsilon^f_1\\
        \mathbf{m}_{struct}^B &= \varepsilon^m_0 \mathbf{m}_{i,struct}^B + \varepsilon^m_1

    Notice that the moment correction is applied on top of the force correction. As a consequence, the aerodynamic
    moments generated by the forces on the vertices are corrected sequentially by both efficiencies.

    See Also:
        The SHARPy case files documentation for a detailed overview on how to include the airfoil efficiencies.

    Returns:
         np.ndarray: corresponding aerodynamic force at the structural node from the force and moment at a grid vertex
    """
    generator_id = 'EfficiencyCorrection'

    settings_types = dict()
    settings_default = dict()

    def __init__(self):
        self.aero = None
        self.structure = None

    def initialise(self, in_dict, **kwargs):
        self.aero = kwargs.get('aero')
        self.structure = kwargs.get('structure')

    def generate(self, **params):
        """
        Keyword Args:
            aero_kstep (:class:`sharpy.utils.datastructures.AeroTimeStepInfo`): Current aerodynamic substep
            structural_kstep (:class:`sharpy.utils.datastructures.StructTimeStepInfo`): Current structural substep
            struct_forces (np.array): Array with the aerodynamic forces mapped on the structure in the B frame of
              reference

        Returns:
            np.array: New corrected structural forces
        """
        struct_forces = params['struct_forces']

        n_node = self.structure.num_node
        n_elem = self.structure.num_elem
        data_dict = self.aero.data_dict
        new_struct_forces = np.zeros_like(struct_forces)

        # load airfoil efficiency (if it exists); else set to one (to avoid multiple ifs in the loops)
        airfoil_efficiency = data_dict['airfoil_efficiency']
        # force efficiency dimensions [n_elem, n_node_elem, 2, [fx, fy, fz]] - all defined in B frame
        force_efficiency = np.zeros((n_elem, 3, 2, 3))
        force_efficiency[:, :, 0, :] = 1.
        force_efficiency[:, :, :, 1] = airfoil_efficiency[:, :, :, 0]
        force_efficiency[:, :, :, 2] = airfoil_efficiency[:, :, :, 1]

        # moment efficiency dimensions [n_elem, n_node_elem, 2, [mx, my, mz]] - all defined in B frame
        moment_efficiency = np.zeros((n_elem, 3, 2, 3))
        moment_efficiency[:, :, 0, :] = 1.
        moment_efficiency[:, :, :, 0] = airfoil_efficiency[:, :, :, 2]

        for inode in range(n_node):
            i_elem, i_local_node = self.structure.node_master_elem[inode]
            new_struct_forces[inode, :] = struct_forces[inode, :].copy()
            new_struct_forces[inode, 0:3] *= force_efficiency[i_elem, i_local_node, 0, :] # element wise multiplication
            new_struct_forces[inode, 0:3] += force_efficiency[i_elem, i_local_node, 1, :]
            new_struct_forces[inode, 3:6] *= moment_efficiency[i_elem, i_local_node, 0, :]
            new_struct_forces[inode, 3:6] += moment_efficiency[i_elem, i_local_node, 1, :]
        return new_struct_forces
