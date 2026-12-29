import os

import numpy as np

import sharpy.aero.utils.trefftz as trefftz
import sharpy.utils.cout_utils as cout
import sharpy.utils.settings as settings_utils
from sharpy.generators.slenderbodyforces import SlenderBodyForces
from sharpy.utils.solver_interface import solver, BaseSolver


@solver
class DragDistribution(BaseSolver):
    r"""
    Lift, drag and side force along the span of the lifting surfaces in wind axes, and the induced drag from the wake

    The forces on the lattice are summed along the chord and projected onto wind axes. This gives the forces at each
    spanwise station of the grid. Drag is along the flow, lift is normal to it in the vertical plane, and the side force
    completes the right-handed set (see :func:`~sharpy.aero.utils.trefftz.wind_axes`). The flow velocity relative to the
    aircraft is the mean over the grid, unless ``flow_velocity`` is given. The mean follows a gust, and with it the wind
    axes: set ``flow_velocity`` to keep them fixed.

    The induced drag is also obtained in a second way, from the circulation at the trailing edge and the shape of the
    wake in a plane normal to the flow (Trefftz plane). Both values use the same circulation. Their difference shows the
    discretisation error of the forces on the lattice, but not the error of the circulation. Therefore, a good agreement
    is no proof of a converged solution: refine the grid, in particular along the span, and compare the change in drag
    of interest.

    The wake value holds for a steady solution with a long, straight wake. It is ``nan``, and the reason is given in the
    output, if one of these conditions is not met within ``tolerance``:

        * the flow relative to the grid is uniform and constant: no gust, rotation, acceleration or moving surfaces,
        * the wake is parallel to the flow, starts at the trailing edge and, unless ``horseshoe`` is on, is longer than
          ``min_wake_length`` spans,
        * the circulation is constant along the wake and there are no unsteady forces,
        * the trailing vortices of one surface do not coincide with those of another one: the error in the drag due to
          their interaction is less than ``max_interaction_error``,
        * there are no interactions with nonlifting bodies, because the vortices inside the body are not available.

    Three files are written to the folder ``dragdistribution`` for each time step:

        * ``<text_file_name>_totals_ts<n>.csv``: forces and coefficients of each surface, their sum, and the wake
          values
        * ``<text_file_name>_stations_ts<n>.csv``: forces at each spanwise station. The position is that of the first
          row of the grid, a quarter of a panel behind the leading edge. The width is seen along the flow.
        * ``<text_file_name>_wake_ts<n>.csv``: edges in the Trefftz plane, circulation and forces of each wake strip

    If the solver corrects the forces with ``PolarCorrection``, the drag of the airfoil polars is written too: its total
    in wind axes (``viscous``), the sum with the wake values (``wake_viscous``), and at each station the viscous drag, the
    lift and drag coefficients of the section, its Reynolds number and flap deflection (rad), and whether the values are
    inside the range of the polars (1) or not (0). The drag coefficient of the aircraft is then the one of
    ``wake_viscous``.

    If the solver uses the runtime generator :class:`~sharpy.generators.slenderbodyforces.SlenderBodyForces`, the forces
    of the body are written in wind axes too, one row for each component, and their sum with the wake values and the
    viscous drag (``aircraft``). Without ``PolarCorrection``, this sum has no profile drag of the wings.

    After a time-domain solution, the first time step is left out: it is the initial condition, which comes from another
    solver or has no solution. With ``quasi_steady`` on, the wake value is that of the steady flow at each instant.

    Note:
        Only the drag from the wake can replace the one on the lattice. The side force and the lift from the wake do not
        include terms of second order in the circulation, because a straight wake carries a small force normal to the
        flow. It does not vanish as the grid is refined. It is usually negligible for the lift of an aircraft, but not
        for a small side force.

        The forces are those of the UVLM. They do not include the forces on nonlifting bodies in the lattice. The viscous
        drag is separate, and a lift corrected with polars is not included. The forces on the lattice also lack those of the
        vertices that the UVLM is told to ignore (``ignore_first_x_nodes_in_force_calculation``), the wake values do
        not. The distributions along the span of the lattice drag and of the wake drag are different by nature (for
        example on swept wings or with several surfaces). Only their totals can be compared.
    """
    solver_id = 'DragDistribution'
    solver_classification = 'post-processor'

    settings_types = dict()
    settings_default = dict()
    settings_description = dict()

    settings_types['text_file_name'] = 'str'
    settings_default['text_file_name'] = 'dragdistribution'
    settings_description['text_file_name'] = 'Text file name'

    settings_types['screen_output'] = 'bool'
    settings_default['screen_output'] = True
    settings_description['screen_output'] = 'Show the totals on screen'

    settings_types['S_ref'] = 'float'
    settings_default['S_ref'] = 1.
    settings_description['S_ref'] = 'Reference area for the coefficients'

    settings_types['flow_velocity'] = 'list(float)'
    settings_default['flow_velocity'] = []
    settings_description['flow_velocity'] = 'Velocity of the flow relative to the aircraft in the ``G`` frame, for ' \
                                            'the wind axes and the coefficients. If empty, the mean over the grid'

    settings_types['tolerance'] = 'float'
    settings_default['tolerance'] = 1e-4
    settings_description['tolerance'] = 'Relative deviation from the conditions for the wake value. The relative ' \
                                        'error in the drag is about twice the one in the circulation'

    settings_types['min_wake_length'] = 'float'
    settings_default['min_wake_length'] = 5.
    settings_description['min_wake_length'] = 'Minimum length of the wake in spans, if it is not a horseshoe wake. ' \
                                              'The error in the drag is of the order of 0.1% for 5 spans and ' \
                                              'decreases with the square of the length'

    settings_types['max_interaction_error'] = 'float'
    settings_default['max_interaction_error'] = 0.01
    settings_description['max_interaction_error'] = 'Maximum error in the drag from the wake due to the interaction ' \
                                                    'of the surfaces, relative to the drag'

    settings_table = settings_utils.SettingsTable()
    __doc__ += settings_table.generate(settings_types, settings_default, settings_description)

    def __init__(self):
        self.settings = None
        self.data = None
        self.folder = None
        self.caller = None
        self.aero_settings = None
        self.with_polars = False
        self.with_body = False

    def initialise(self, data, custom_settings=None, caller=None, restart=False):
        self.data = data
        if custom_settings is None:
            self.settings = data.settings[self.solver_id]
        else:
            self.settings = custom_settings
        settings_utils.to_custom_types(self.settings, self.settings_types, self.settings_default)
        self.caller = caller
        self.folder = data.output_folder + '/dragdistribution/'
        if not os.path.exists(self.folder):
            os.makedirs(self.folder)

    def find_aero_settings(self, solvers):
        """
        Settings of the UVLM solver that gives the solution: the one of the caller, or the last one that has run

        Args:
            solvers (dict): Solvers that have run so far, in this order
        """
        if self.caller is not None:
            solvers = {'caller': self.caller}
        for solver in reversed(list((solvers or {}).values())):
            settings = solver.settings
            # the viscous drag of a previous solver may still be stored in the time step
            self.with_polars = settings.get('correct_forces_method') == 'PolarCorrection'
            self.with_body = 'SlenderBodyForces' in (settings.get('runtime_generators') or {})
            for nested in ('solver_settings', 'aero_solver_settings'):
                if isinstance(settings.get(nested), dict):
                    settings = settings[nested]
                    self.with_polars |= settings.get('correct_forces_method') == 'PolarCorrection'
                    self.with_body |= 'SlenderBodyForces' in (settings.get('runtime_generators') or {})
            if 'velocity_field_generator' in settings and 'rho' in settings:
                return settings
        raise KeyError('DragDistribution needs the solution of StaticUvlm or StepUvlm')

    def run(self, **kwargs):
        online = settings_utils.set_value_or_default(kwargs, 'online', False)
        self.aero_settings = self.find_aero_settings(kwargs.get('solvers'))
        # only the static solver takes the rigid body motion from its settings
        first = 0 if 'rbm_vel_g' in self.aero_settings else 1
        for ts in [self.data.ts] if online else range(first, len(self.data.aero.timestep_info)):
            struct_tstep, aero_tstep = self.data.structure.timestep_info[ts], self.data.aero.timestep_info[ts]
            if struct_tstep is None or aero_tstep is None:
                # removed by Cleanup
                continue
            previous_tstep = self.data.structure.timestep_info[ts - 1] if ts > 0 else None
            results = self.calculate(struct_tstep, aero_tstep, previous_tstep)
            self.write_files(results, ts)
            if self.settings['screen_output']:
                self.print_totals(results, ts)
        return self.data

    def calculate(self, struct_tstep, aero_tstep, previous_tstep=None):
        """
        Forces in wind axes at the stations of the grid and from the wake

        Args:
            struct_tstep (StructTimeStepInfo): Structural time step
            aero_tstep (AeroTimeStepInfo): Aerodynamic time step
            previous_tstep (StructTimeStepInfo): Previous structural time step, to detect an acceleration

        Returns:
            dict: Forces, always in the order drag, side force and lift: ``station_forces`` and ``wake_strip_forces``
            (one array per surface), ``surface_forces``, ``total_forces`` and ``wake_forces``
        """
        surfaces = range(aero_tstep.n_surf)
        # velocity of the grid as in the UVLM
        acceleration = 0.
        if 'rbm_vel_g' in self.aero_settings:
            body_velocity = np.array(self.aero_settings['rbm_vel_g'], dtype=float)
        else:
            body_velocity = np.hstack((struct_tstep.cga().dot(struct_tstep.for_vel[:3]),
                                       struct_tstep.cga().dot(struct_tstep.for_vel[3:])))
            # without FSI substeps, the UVLM uses the velocity of the previous step
            acceleration = np.nan
            if previous_tstep is not None:
                acceleration = np.linalg.norm(struct_tstep.for_vel[:3] - previous_tstep.for_vel[:3])
        grid_flow = np.hstack([u_ext[:3].reshape(3, -1) for u_ext in aero_tstep.u_ext]) - body_velocity[:3, np.newaxis]
        if len(self.settings['flow_velocity']):
            flow = np.array(self.settings['flow_velocity'], dtype=float)
        else:
            flow = grid_flow.mean(axis=1)
        grid_flow -= np.hstack([zeta_dot[:3].reshape(3, -1) for zeta_dot in aero_tstep.zeta_dot])
        axes = trefftz.wind_axes(flow)

        stations = [axes.dot((aero_tstep.forces[i][:3] + aero_tstep.dynamic_forces[i][:3]).sum(axis=1))
                    for i in surfaces]
        # half of the strips on both sides of each station
        widths = []
        for i in surfaces:
            strips = np.linalg.norm(np.diff(axes[1:].dot(aero_tstep.zeta[i][:, 0, :]), axis=1), axis=0)
            widths.append(0.5 * (np.append(strips, 0.) + np.append(0., strips)))

        trailing_edges = [axes.dot(aero_tstep.zeta_star[i][:, 0, :]) for i in surfaces]
        edges = [trailing_edge[1:] for trailing_edge in trailing_edges]
        circulation = [aero_tstep.gamma[i][-1].copy() for i in surfaces]
        warning = self.check_wake(aero_tstep, axes, flow, grid_flow, body_velocity[3:], acceleration, edges)
        if not warning:
            wake_strips = trefftz.wake_forces(edges, circulation, self.aero_settings['rho'], np.linalg.norm(flow),
                                              trefftz.wake_influence(trailing_edges))
            error = trefftz.interaction_error(trailing_edges, circulation, self.aero_settings['rho'])
            # a negative drag does not meet the condition either
            if not error <= self.settings['max_interaction_error'] * sum(strip[0].sum() for strip in wake_strips):
                warning = 'trailing vortices of different surfaces almost coincide'
        if warning:
            wake_strips = [np.full((3, len(gamma)), np.nan) for gamma in circulation]

        polars = dict()
        if self.with_polars and 'viscous_drag' in aero_tstep.postproc_node:
            viscous = [axes.dot(force) for force in aero_tstep.postproc_node['viscous_drag']]
            polars = {'viscous_station_forces': viscous,
                      'viscous_forces': sum(force.sum(axis=1) for force in viscous),
                      'section_polar': aero_tstep.postproc_node['section_polar']}

        body = dict()
        if self.with_body and 'body_forces' in aero_tstep.postproc_node:
            body = {'body_forces': aero_tstep.postproc_node['body_forces'].dot(axes.T)}

        return {**polars,
                **body,
                'speed': np.linalg.norm(flow),
                'wind_axes': axes,
                'station_position': [aero_tstep.zeta[i][:, 0, :].copy() for i in surfaces],
                'station_width': widths,
                'station_forces': stations,
                'surface_forces': np.array([station.sum(axis=1) for station in stations]),
                'total_forces': sum(station.sum(axis=1) for station in stations),
                'wake_trailing_edges': trailing_edges,
                'wake_edges': edges,
                'wake_circulation': circulation,
                'wake_strip_forces': wake_strips,
                'wake_forces': sum(strip.sum(axis=1) for strip in wake_strips),
                'wake_warning': warning}

    def check_wake(self, aero_tstep, axes, flow, grid_flow, rotation, acceleration, edges):
        """
        Reason why the induced drag cannot be obtained from the wake, or an empty string

        The comparisons are written such that ``nan`` does not meet the conditions.
        """
        tolerance = self.settings['tolerance']
        speed = np.linalg.norm(flow)
        corners = np.hstack(edges)
        span = np.linalg.norm(corners[:, :, np.newaxis] - corners[:, np.newaxis, :], axis=0).max()
        horseshoe = self.aero_settings.get('horseshoe', False)

        if self.aero_settings.get('nonlifting_body_interactions', False):
            return 'there are nonlifting bodies'
        if not np.abs(grid_flow - flow[:, np.newaxis]).max() <= tolerance * speed:
            return 'the flow is not uniform or the surfaces move'
        if not np.linalg.norm(rotation) * span <= tolerance * speed:
            return 'the aircraft rotates'
        if not acceleration <= tolerance * speed:
            return 'the aircraft accelerates, or the previous time step is not available'

        gamma_scale = max(max(np.abs(gamma).max() for gamma in aero_tstep.gamma), 1e-6 * speed * span)
        for i_surf in range(aero_tstep.n_surf):
            wake, gamma_wake = aero_tstep.zeta_star[i_surf], aero_tstep.gamma_star[i_surf]
            if horseshoe:
                # the UVLM uses the first segment only
                wake, gamma_wake = wake[:, :2], gamma_wake[:1]
            segments = axes.dot(np.diff(wake, axis=1).reshape(3, -1))
            if not (np.all(segments[0] > 0.) and
                    np.all(np.linalg.norm(segments[1:], axis=0) <= tolerance * segments[0])):
                return 'the wake is not parallel to the flow'
            if not np.abs(wake[:, 0] - aero_tstep.zeta[i_surf][:, -1]).max() <= tolerance * span:
                return 'the wake does not start at the trailing edge. A coupled solution may need a smaller tolerance'
            length = axes[0].dot(wake[:, -1] - wake[:, 0]).min()
            if not (horseshoe or length >= self.settings['min_wake_length'] * span):
                return 'the wake is only {:.3g} spans long'.format(length / span)
            if not np.abs(gamma_wake - aero_tstep.gamma[i_surf][-1]).max() <= tolerance * gamma_scale:
                return 'the circulation changes along the wake'
            unsteady_force = np.linalg.norm(aero_tstep.dynamic_forces[i_surf][:3], axis=0).sum()
            if not unsteady_force <= tolerance * self.aero_settings['rho'] * speed * gamma_scale * span:
                return 'there are unsteady forces'

        return ''

    def write_files(self, results, ts):
        coefficient = 1. / (0.5 * self.aero_settings['rho'] * results['speed'] ** 2 * self.settings['S_ref'])
        name = os.path.join(self.folder, self.settings['text_file_name'] + '_{}_ts' + str(ts) + '.csv')

        def write(file, header, rows):
            with open(name.format(file), 'w') as csv:
                csv.write(header + '\n')
                for label, values in rows:
                    csv.write(label + ''.join(',{:.10e}'.format(value) for value in values) + '\n')
                if results['wake_warning']:
                    csv.write('# no wake values: ' + results['wake_warning'] + '\n')

        totals = [(str(i), force) for i, force in enumerate(results['surface_forces'])]
        totals += [('total', results['total_forces']), ('wake', results['wake_forces'])]
        with_polars = 'viscous_forces' in results
        if with_polars:
            totals += [('viscous', results['viscous_forces']),
                       ('wake_viscous', results['wake_forces'] + results['viscous_forces'])]
        if 'body_forces' in results:
            totals += list(zip(SlenderBodyForces.components, results['body_forces']))
            totals += [('aircraft', results['wake_forces'] + results.get('viscous_forces', 0.) +
                        results['body_forces'].sum(axis=0))]
        write('totals', 'surface,drag,side,lift,cd,cy,cl',
              [(label, np.append(force, force * coefficient)) for label, force in totals])

        surfaces = range(len(results['station_forces']))

        def polar_values(i, j):
            if not with_polars:
                return []
            return np.append(results['viscous_station_forces'][i][0, j], results['section_polar'][i][:, j])

        write('stations', 'surface,station,x,y,z,width,drag,side,lift' +
              ',viscous_drag,section_cl,section_cd,reynolds,flap,in_range' * with_polars,
              [('{},{}'.format(i, j), np.hstack((results['station_position'][i][:, j], results['station_width'][i][j],
                                                 results['station_forces'][i][:, j], polar_values(i, j))))
               for i in surfaces for j in range(results['station_forces'][i].shape[1])])
        write('wake', 'surface,strip,side_1,up_1,side_2,up_2,circulation,drag,side,lift',
              [('{},{}'.format(i, j), np.hstack((results['wake_edges'][i][:, j], results['wake_edges'][i][:, j + 1],
                                                 results['wake_circulation'][i][j],
                                                 results['wake_strip_forces'][i][:, j])))
               for i in surfaces for j in range(len(results['wake_circulation'][i]))])

    @staticmethod
    def print_totals(results, ts):
        cout.cout_wrap('Step {}: drag {:.4g}, side force {:.4g}, lift {:.4g}'.format(ts, *results['total_forces']), 1)
        if results['wake_warning']:
            cout.cout_wrap('No induced drag from the wake: ' + results['wake_warning'], 3)
        else:
            cout.cout_wrap('Induced drag from the wake: {:.4g}'.format(results['wake_forces'][0]), 1)
        if 'viscous_forces' in results:
            cout.cout_wrap('Viscous drag from the polars: {:.4g}'.format(results['viscous_forces'][0]), 1)
        if 'body_forces' in results:
            cout.cout_wrap('Drag of the body: {:.4g}'.format(results['body_forces'][:, 0].sum()), 1)
