import os

import numpy as np
import scipy.optimize

import sharpy.aero.utils.trefftz as trefftz
import sharpy.utils.cout_utils as cout
import sharpy.utils.settings as settings_utils
import sharpy.utils.solver_interface as solver_interface
from sharpy.aero.utils.airfoilpolars import FlapPolar
from sharpy.postproc.dragdistribution import DragDistribution
from sharpy.utils.solver_interface import solver, BaseSolver


class NoTrim(RuntimeError):
    """The aircraft cannot be trimmed close to a point"""


@solver
class MinimumDragTrim(BaseSolver):
    r"""
    Longitudinal trim of an aeroelastic aircraft with the control surface deflections that give the least drag

    The variables are the angle of attack, the deflection of each group of control surfaces, and the thrust. Groups are
    given in ``control_surfaces``, for example a flap on the left wing and its mirror image. The three conditions of
    trim (forces along :math:`x` and :math:`z`, pitching moment) leave as many degrees of freedom as there are groups,
    minus one. They are used to minimise the drag of the aircraft: the induced drag from the wake, the viscous drag if the solver
    has a ``PolarCorrection``, and the drag of a ``SlenderBodyForces``. See
    :class:`~sharpy.postproc.dragdistribution.DragDistribution`.

    The solver, usually :class:`~sharpy.solvers.staticcoupled.StaticCoupled`, gives the aeroelastic equilibrium. The
    optimisation needs few of these solutions:

        1. The solution and its derivatives by finite differences give a model (:class:`DragModel`). In the model, the
           residual forces, the circulation, the wake and the lift of the sections are linear in the variables, but the
           drag is not: it is computed from the circulation and from the polars.

        2. A trim with the initial deflections, to which the ``trim_surfaces`` add the same angle, gives the reference.

        3. The optimum of the model is found with a global search, because the polars can give several minima. The
           solver trims the aircraft there, and the model is moved to the new solution if it has less drag. Otherwise,
           the search is repeated closer to the best solution. This ends when the model finds nothing better.

        4. The derivatives are computed again at the optimum, and step 3 is repeated, until the optimum moves by less
           than ``angle_step``.

        5. The optimum is checked without the model: each group moves in both directions, first by half of
           ``angle_step``, then by smaller steps down to ``angle_tolerance``, and the solver trims the aircraft again with
           the group that has the largest effect on the moment, or with each of the others if that one is at its bound. A
           trim with less drag is the new optimum, and the check goes on from there.

    The solution in the data is the optimum. The reference and the optimum are written to ``trim.csv`` in the folder
    ``minimumdragtrim``, and all the solutions to ``iterations.csv``, with angles in degrees. In these files, ``in_range``
    is 0 if a section is outside the range of its polar. The optimum always has all sections inside. In ``trim.csv``,
    ``converged`` is 0 if step 5 did not end within ``max_iter`` rounds. It is 1 also if the aircraft could not be trimmed
    in some of the directions: ``iterations.csv`` shows the trims.

    The search ends if there is no gain above a tenth of the ``force_tolerance``. The reported optimum never has more
    drag than the reference, apart from this difference, unless the reference is outside the bounds or the polars.

    Note:
        The search is global in the model, but step 5 only shows that the optimum is a local minimum of the solver, in the
        directions that it checks. A change of several groups at the same time can still give less drag.

    Note:
        This solver switches on ``strict_convergence`` in ``StaticCoupled``.

    Note:
        The control surfaces have to be static (type 0), or controlled (type 2) without a deflection set by a controller.

    Note:
        The optimum is no better than the drag model. In particular, the polars are linear between their points, and the
        optimum is often at one of the flap deflections in the data.
    """
    solver_id = 'MinimumDragTrim'
    solver_classification = 'Flight Dynamics'

    settings_types = dict()
    settings_default = dict()
    settings_description = dict()

    settings_types['print_info'] = 'bool'
    settings_default['print_info'] = True
    settings_description['print_info'] = 'Print info to screen'

    settings_types['solver'] = 'str'
    settings_default['solver'] = 'StaticCoupled'
    settings_description['solver'] = 'Solver for the aeroelastic equilibrium'

    settings_types['solver_settings'] = 'dict'
    settings_default['solver_settings'] = dict()
    settings_description['solver_settings'] = 'Solver settings dictionary'

    settings_types['control_surfaces'] = 'dict'
    settings_default['control_surfaces'] = dict()
    settings_description['control_surfaces'] = 'Name of each group and list with the indices of its control surfaces. ' \
                                               'They get the same deflection'

    settings_types['trim_surfaces'] = 'list(str)'
    settings_default['trim_surfaces'] = []
    settings_description['trim_surfaces'] = 'Groups that trim the reference. They move by the same angle'

    settings_types['initial_deflection'] = 'dict'
    settings_default['initial_deflection'] = dict()
    settings_description['initial_deflection'] = 'Deflection of the groups in the reference (rad). Zero if not given'

    settings_types['bounds'] = 'dict'
    settings_default['bounds'] = dict()
    settings_description['bounds'] = 'List with the minimum and the maximum deflection of the groups (rad). A group ' \
                                     'that is not given has the bounds in ``default_bounds``'

    settings_types['default_bounds'] = 'list(float)'
    settings_default['default_bounds'] = [-0.14, 0.14]
    settings_description['default_bounds'] = 'Minimum and maximum deflection (rad)'

    settings_types['thrust_nodes'] = 'list(int)'
    settings_default['thrust_nodes'] = [0]
    settings_description['thrust_nodes'] = 'Nodes at which the thrust is applied, each with the full value, in the ' \
                                           'direction of the forces in the ``fem.h5`` file'

    settings_types['initial_alpha'] = 'float'
    settings_default['initial_alpha'] = 0.
    settings_description['initial_alpha'] = 'Initial angle of attack (rad)'

    settings_types['initial_thrust'] = 'float'
    settings_default['initial_thrust'] = 0.
    settings_description['initial_thrust'] = 'Initial thrust'

    settings_types['angle_step'] = 'float'
    settings_default['angle_step'] = 0.0087
    settings_description['angle_step'] = 'Step of the angles for the derivatives (rad)'

    settings_types['thrust_step'] = 'float'
    settings_default['thrust_step'] = 1.
    settings_description['thrust_step'] = 'Step of the thrust for the derivatives'

    settings_types['force_tolerance'] = 'float'
    settings_default['force_tolerance'] = 0.01
    settings_description['force_tolerance'] = 'Tolerance for the residual forces'

    settings_types['moment_tolerance'] = 'float'
    settings_default['moment_tolerance'] = 0.01
    settings_description['moment_tolerance'] = 'Tolerance for the residual pitching moment'

    settings_types['angle_tolerance'] = 'float'
    settings_default['angle_tolerance'] = 5e-4
    settings_description['angle_tolerance'] = 'Tolerance for the change of the angles between iterations (rad)'

    settings_types['max_iter'] = 'int'
    settings_default['max_iter'] = 30
    settings_description['max_iter'] = 'Maximum number of iterations in steps 2 and 3'

    settings_types['max_refresh'] = 'int'
    settings_default['max_refresh'] = 4
    settings_description['max_refresh'] = 'How often the derivatives can be computed again at the optimum (step 4)'

    settings_table = settings_utils.SettingsTable()
    __doc__ += settings_table.generate(settings_types, settings_default, settings_description)

    drag_names = ('induced', 'viscous', 'body')

    def __init__(self):
        self.data = None
        self.settings = None
        self.solver = None
        self.postprocessor = None
        self.folder = None

        self.names = []
        self.surfaces = []
        self.bounds = None
        self.steps = None

        self.history = []
        self.reference = None
        self.optimum = None
        self.converged = False
        self.model = None

    def initialise(self, data, custom_settings=None, restart=False):
        self.data = data
        self.settings = data.settings[self.solver_id] if custom_settings is None else custom_settings
        settings_utils.to_custom_types(self.settings, self.settings_types, self.settings_default, no_ctype=True)

        self.solver = solver_interface.initialise_solver(self.settings['solver'])
        self.solver.initialise(self.data, self.settings['solver_settings'], restart=restart)
        if not hasattr(self.solver, 'change_trim'):
            raise ValueError('MinimumDragTrim needs a solver that can change the trim, as StaticCoupled')
        if 'strict_convergence' in self.solver.settings:
            self.solver.settings['strict_convergence'] = True
        nodes = np.atleast_1d(self.settings['thrust_nodes'])
        if not np.all(np.any(data.structure.ini_info.steady_applied_forces[nodes, :3], axis=1)):
            raise ValueError('MinimumDragTrim needs a force at each of the thrust_nodes in the fem.h5 file')

        self.names = list(self.settings['control_surfaces'])
        self.surfaces = [np.atleast_1d(self.settings['control_surfaces'][name]).astype(int).tolist()
                         for name in self.names]
        indices = [i for group in self.surfaces for i in group]
        if len(set(indices)) < len(indices):
            raise ValueError('MinimumDragTrim: a control surface is in more than one group')
        if np.any(np.atleast_1d(data.aero.data_dict['control_surface_type'])[indices] == 1):
            raise ValueError('MinimumDragTrim cannot move control surfaces with a prescribed deflection (type 1)')
        for setting in ('trim_surfaces', 'initial_deflection', 'bounds'):
            unknown = set(self.settings[setting]) - set(self.names)
            if unknown:
                raise ValueError('MinimumDragTrim: {} has unknown control surfaces: {}'.format(setting, unknown))
        if not self.settings['trim_surfaces']:
            raise ValueError('MinimumDragTrim needs trim_surfaces')
        bounds = [self.settings['bounds'].get(name, self.settings['default_bounds']) for name in self.names]
        self.bounds = np.array([np.array(limits, dtype=float) for limits in bounds])
        if np.any(self.bounds[:, 0] > self.bounds[:, 1]) or not np.any(self.bounds[:, 0] < self.bounds[:, 1]):
            raise ValueError('MinimumDragTrim: wrong bounds')
        if self.settings['solver_settings'].get('correct_forces_method', '') == 'PolarCorrection' and \
                not self.solver.correct_forces_generator.cd_from_cl:
            raise ValueError('MinimumDragTrim needs cd_from_cl in the settings of PolarCorrection')
        self.steps = np.array([self.settings['angle_step']] * (len(self.names) + 1) + [self.settings['thrust_step']])

        self.postprocessor = DragDistribution()
        self.postprocessor.initialise(data, custom_settings={'screen_output': False}, caller=self.solver)

        self.folder = data.output_folder + '/minimumdragtrim/'
        os.makedirs(self.folder, exist_ok=True)

    def run(self, **kwargs):
        x = np.array([self.settings['initial_alpha']] +
                     [float(self.settings['initial_deflection'].get(name, 0.)) for name in self.names] +
                     [self.settings['initial_thrust']])
        self.history = []

        # results of a modal solver, as in StaticTrim
        modal = getattr(self.data.structure.timestep_info[-1], 'modal', None)

        self.print('Derivatives at the initial point')
        self.model = self.linearise(x)
        self.print('Reference trim')
        self.reference = self.trim_reference()
        self.print('Minimum drag')
        self.optimum = self.minimise_drag()
        for _ in range(self.settings['max_refresh']):
            self.print('Derivatives at the optimum')
            previous = self.optimum[0]
            self.model = self.linearise(previous)
            if not self.is_trimmed(self.model.state):
                self.find_trim(self.model.nearest_trim())
            self.optimum = self.minimise_drag()
            if np.abs(self.optimum[0] - previous)[:-1].max() < self.settings['angle_step']:
                break
        else:
            if self.settings['max_refresh']:
                self.print('The optimum still moves with new derivatives')
        if self.is_allowed(self.reference) and self.reference[1]['drag'] < self.optimum[1]['drag']:
            self.optimum = self.reference
        self.print('Trims close to the optimum')
        self.optimum, self.converged = self.check_minimum(self.optimum)
        if not self.converged:
            self.print('The optimum still moves')
        if self.history[-1][0] is not self.optimum[0]:
            # the data have the last solution
            x, state = self.optimum
            self.model.move(x, state)
            self.optimum = self.find_trim(x)
            if not self.is_allowed(self.optimum) or abs(self.optimum[1]['drag'] - state['drag']) > self.least_gain or \
                    np.abs(self.optimum[0] - x)[:-1].max() > self.settings['angle_tolerance']:
                raise RuntimeError('MinimumDragTrim: the solver does not give the same optimum again')
        if modal is not None:
            self.data.structure.timestep_info[-1].modal = modal

        self.write_files()
        return self.data

    def evaluate(self, x):
        """
        Aeroelastic solution

        Args:
            x (np.array): Angle of attack, deflection of each group and thrust

        Returns:
            dict: State for :class:`DragModel`
        """
        indices = [i for group in self.surfaces for i in group]
        deflections = [value for value, group in zip(x[1:-1], self.surfaces) for _ in group]
        self.solver.change_trim(x[0], x[-1], self.settings['thrust_nodes'], deflections, indices)
        self.solver.run()
        if not getattr(self.solver, 'converged', True):
            raise RuntimeError('MinimumDragTrim: no aeroelastic equilibrium at ' + self.format_point(x))
        forces, moments = self.solver.extract_resultants()

        struct_tstep, aero_tstep = self.data.structure.timestep_info[-1], self.data.aero.timestep_info[-1]
        self.postprocessor.aero_settings = self.postprocessor.find_aero_settings(None)
        results = self.postprocessor.calculate(struct_tstep, aero_tstep)
        if results['wake_warning']:
            raise RuntimeError('MinimumDragTrim needs the induced drag from the wake, but ' + results['wake_warning'])

        state = {'residual': np.array([forces[0], forces[2], moments[1]]),
                 'circulation': np.hstack(results['wake_circulation']),
                 'edges': np.hstack(results['wake_trailing_edges']),
                 'body': results['body_forces'][:, 0].sum() if 'body_forces' in results else 0.}
        state['induced'] = results['wake_forces'][0]
        state['viscous'] = results['viscous_forces'][0] if 'viscous_forces' in results else 0.
        state['drag'] = sum(state[name] for name in self.drag_names)
        if 'viscous_forces' in results:
            cl, cd, reynolds, deflection, in_range = np.hstack(results['section_polar'])
            drag = np.hstack([force[0] for force in results['viscous_station_forces']])
            if np.any(cd[reynolds > 0.] <= 0.):
                raise RuntimeError('MinimumDragTrim: a section is outside its polar and has no viscous drag, at ' +
                                   self.format_point(x))
            state.update(cl=cl, reynolds=reynolds, deflection=deflection,
                         pressure_area=np.divide(drag, cd, out=np.zeros_like(cd), where=cd > 0.),
                         in_range=float(np.all(in_range[reynolds > 0.] > 0.)))
        self.history.append((x, state))
        self.print('  {:3d}: '.format(len(self.history)) + self.format_point(x, state))
        return state

    def linearise(self, x):
        """
        Model with derivatives from finite differences. They stay inside the bounds, except for groups that cannot move,
        because the reference can need them
        """
        state = self.evaluate(x)
        derivatives = []
        for i, step in enumerate(self.steps):
            if 0 < i < len(x) - 1 and np.ptp(self.bounds[i - 1]) > 0.:
                down, up = self.bounds[i - 1] - x[i]
                if step > up:
                    step = -step if step <= -down else max(down, up, key=abs)
            other = x.copy()
            other[i] += step
            derivatives.append({name: (value - state[name]) / step for name, value in self.evaluate(other).items()})
        jacobian = {name: np.array([derivative[name] for derivative in derivatives]) for name in state}
        n_strips = [gamma.shape[1] for gamma in self.data.aero.timestep_info[-1].gamma]
        return DragModel(x, state, jacobian, self.steps, self.bounds, n_strips,
                         self.section_polars() if 'cl' in state else None, self.postprocessor.aero_settings['rho'])

    def section_polars(self):
        """
        Polar at each spanwise node of the grid, in the order of the state
        """
        generator = self.solver.correct_forces_generator
        airfoils = [np.zeros(zeta.shape[2], dtype=int) for zeta in self.data.aero.timestep_info[-1].zeta]
        for strips in generator.strips:
            for i_surf, i_n, i_elem, i_node_in_elem in strips:
                airfoils[i_surf][i_n] = self.data.aero.data_dict['airfoil_distribution'][i_elem, i_node_in_elem]
        return [self.data.aero.polars[i] for i in np.hstack(airfoils)]

    @property
    def least_gain(self):
        """Smallest difference in the drag that counts"""
        return 0.1 * self.settings['force_tolerance']

    def is_trimmed(self, state):
        tolerances = [self.settings['force_tolerance']] * 2 + [self.settings['moment_tolerance']]
        return bool(np.all(np.abs(state['residual']) < tolerances))

    def trim_reference(self):
        """
        Trim with the initial deflections, to which the ``trim_surfaces`` add the same angle

        Returns:
            tuple: Variables and state
        """
        columns = np.zeros((len(self.model.x), 3))
        columns[0, 0] = 1.
        columns[1:-1, 1] = [name in self.settings['trim_surfaces'] for name in self.names]
        columns[-1, 2] = 1.
        if self.model.trim_effect(self.model.jacobian['residual'], columns) < 1e-6:
            raise RuntimeError('MinimumDragTrim: the trim_surfaces cannot trim the aircraft')
        for _ in range(self.settings['max_iter']):
            x = self.model.trim(columns)
            state = self.evaluate(x)
            self.model.move(x, state, columns)
            if self.is_trimmed(state):
                return x, state
        raise RuntimeError('MinimumDragTrim: no trim of the reference in {} iterations, residuals {}'.format(
            self.settings['max_iter'], state['residual']))

    def excess(self, x):
        """Largest distance of a deflection from its bounds"""
        return max(np.max(self.bounds[:, 0] - x[1:-1]), np.max(x[1:-1] - self.bounds[:, 1]), 0.)

    def is_allowed(self, solution):
        """Whether a solution is within the bounds and all its sections are inside their polars"""
        x, state = solution
        return bool(self.excess(x) <= 1e-6 and state.get('in_range', 1.) > 0.)

    def find_trim(self, x, group=None):
        """
        Trim close to a point

        Args:
            x (np.array): Variables
            group (int): Variable of the group that trims. It stays close to its bounds. By default, see
                :func:`DragModel.nearest_trim`

        Returns:
            tuple: Variables and state
        """
        for _ in range(self.settings['max_iter']):
            state = self.evaluate(x)
            self.model.move(x, state)
            if self.is_trimmed(state):
                return x, state
            x = self.model.nearest_trim() if group is None else self.model.trim_with(group)
            if group is not None and self.excess(x) > self.settings['angle_step']:
                break
        raise NoTrim('MinimumDragTrim: no trim in {} iterations, residuals {}'.format(
            self.settings['max_iter'], state['residual']))

    def minimise_drag(self):
        """
        Minimum drag, starting at the trimmed solution of the model

        The aircraft is trimmed close to the optimum of the model. This trim is accepted if it has less drag than the best
        one. If not, the model was wrong at this distance, and the next search is limited to half of it.

        Returns:
            tuple: Variables and state
        """
        model = self.model
        tolerance = self.settings['angle_tolerance']
        best = model.x, model.state
        radius = np.inf
        n_outside, excess = 0, self.excess(model.x)
        for _ in range(self.settings['max_iter']):
            x = model.minimum_drag(radius)
            if self.is_allowed(best):
                change = np.abs(x - best[0])[:-1].max()
                gain = best[1]['drag'] - model.drag(x)
                if min(change, radius) < tolerance or gain < self.least_gain:
                    if radius < tolerance < change:
                        self.print('The model has a better solution, but SHARPy does not confirm it')
                    return best
            others = model.other_deflections()
            try:
                trim = self.find_trim(x)
            except NoTrim:
                trim = None
            is_allowed = trim is not None and self.is_allowed(trim)
            if not self.is_allowed(best) and not is_allowed:
                # the model can need several steps to a trim at a bound
                new_excess = np.inf if trim is None else self.excess(trim[0])
                n_outside = 0 if new_excess < 0.9 * excess else n_outside + 1
                excess = min(excess, new_excess)
                if n_outside == 3:
                    raise RuntimeError('MinimumDragTrim: found no trim within the bounds of the deflections and inside '
                                       'the polars')
            if trim is not None and (not self.is_allowed(best) or
                                     (is_allowed and trim[1]['drag'] < best[1]['drag'])):
                best = trim
                radius *= 2.
            else:
                radius = 0.5 * min(radius, np.abs(x - best[0])[others].max(initial=0.))
                model.move(*best)
        raise RuntimeError('MinimumDragTrim: no minimum in {} iterations'.format(self.settings['max_iter']))

    def check_minimum(self, best):
        """
        Trims on both sides of a solution for each group, without the drag of the model

        Args:
            best (tuple): Variables and state

        Returns:
            tuple: The best solution, and whether the check ended
        """
        tolerance = self.settings['angle_tolerance']
        step = max(0.5 * self.settings['angle_step'], tolerance)
        for _ in range(self.settings['max_iter']):
            start = best
            for i in self.model.other_deflections():
                for change in (step, -step):
                    trim = self.trim_beside(best, i, change, step <= tolerance)
                    if trim is not None and trim[1]['drag'] < best[1]['drag'] - self.least_gain:
                        best = trim
                        break
            if best is start:
                if step <= tolerance:
                    return best, True
                step = max(0.25 * step, tolerance)
        return best, False

    def trim_beside(self, best, i, change, is_last):
        """
        Trim with another deflection of one group, which is not used for the trim

        The change is smaller if a bound is closer. If this is the bound of the group that trims, the others are tried too.

        Args:
            best (tuple): Variables and state of the trim at which the change starts
            i (int): Variable of the group
            change (float): Change of its deflection
            is_last (bool): Try the change also if the group that trims is at its bound and leaves it in the model. The
                derivatives of the model can have the wrong sign for a small change

        Returns:
            tuple: Variables and state of the trim with the least drag, or ``None`` if there is no trim within the bounds
            and the polars
        """
        limits = self.bounds[i - 1] - best[0][i]
        change = np.clip(change, min(limits[0], 0.), max(limits[1], 0.))
        least_change = 0.01 * self.settings['angle_tolerance']
        if abs(change) < least_change:
            return None
        x = best[0].copy()
        x[i] += change
        trims = []
        groups = [j for j in self.model.dependent_deflections() if j != i]
        for j in groups:
            self.model.move(*best)
            direction = self.model.trim_with(j, x) - best[0]
            space = self.bounds[j - 1, int(direction[j] > 0.)] - best[0][j]
            is_free = abs(space) >= abs(direction[j]) and space * direction[j] >= 0.
            fraction = 1. if is_free else max(space / direction[j], 0.)
            if fraction * abs(change) < least_change:
                if not is_last:
                    continue
                fraction = 1.
            for _ in range(3):
                try:
                    trim = self.find_trim(best[0] + fraction * direction, j)
                except NoTrim:
                    trim = None
                if trim is not None and self.is_allowed(trim):
                    trims.append(trim)
                    break
                # the model is not exact, or a section is outside its polar
                fraction *= 0.5
            if trims and is_free and j == groups[0]:
                break
        return min(trims, key=lambda trim: trim[1]['drag'], default=None)

    def print(self, text):
        if self.settings['print_info']:
            cout.cout_wrap(text, 1)

    def format_point(self, x, state=None):
        text = 'alpha {:.3f}, '.format(np.degrees(x[0])) + \
            ', '.join('{} {:.3f}'.format(name, value) for name, value in zip(self.names, np.degrees(x[1:-1]))) + \
            ' deg, thrust {:.3f}'.format(x[-1])
        if state is not None:
            text += ', drag {:.4f}, residuals '.format(state['drag']) + \
                ' '.join('{:.2g}'.format(value) for value in state['residual'])
        return text

    def write_files(self):
        header = ','.join(['alpha'] + self.names + ['thrust', 'drag'] + list(self.drag_names) +
                          ['fx', 'fz', 'my', 'in_range'])

        def row(x, state):
            values = np.hstack((np.degrees(x[:-1]), x[-1], state['drag'], [state[name] for name in self.drag_names],
                                state['residual'], state.get('in_range', 1.)))
            return ''.join(',{:.10e}'.format(value) for value in values)

        with open(self.folder + 'trim.csv', 'w') as file:
            file.write('case,' + header + ',converged\n')
            for name, point, converged in (('reference', self.reference, True),
                                           ('optimum', self.optimum, self.converged)):
                file.write(name + row(*point) + ',{:d}\n'.format(converged))
        with open(self.folder + 'iterations.csv', 'w') as file:
            file.write('solution,' + header + '\n')
            for i, point in enumerate(self.history):
                file.write(str(i + 1) + row(*point) + '\n')

        drag, reference = self.optimum[1]['drag'], self.reference[1]['drag']
        self.print('Reference: ' + self.format_point(*self.reference))
        self.print('Optimum:   ' + self.format_point(*self.optimum))
        self.print('Change of the drag: {:.4f} ({:.2f}%), with {} solutions'.format(
            drag - reference, 100. * (drag / reference - 1.), len(self.history)))

    def teardown(self):
        self.solver.teardown()


class DragModel:
    """
    Residual forces and drag of the aircraft close to a solution

    The residuals, the circulation, the edges of the wake, the lift coefficient and the flap deflection of the sections
    are linear in the variables. The drag follows from them.

    Args:
        x (np.array): Variables: angle of attack, deflections and thrust
        state (dict): Solution at these variables, see :func:`MinimumDragTrim.evaluate`
        jacobian (dict): Derivatives of the state, with the variables along the first axis
        steps (np.array): Steps of the variables for the derivatives
        bounds (np.array): Minimum and maximum of each deflection
        n_strips (list(int)): Number of strips of each surface
        polars (list): Polar of each section, or ``None``
        rho (float): Density
    """

    def __init__(self, x, state, jacobian, steps, bounds, n_strips, polars, rho):
        self.jacobian = jacobian
        self.steps = steps
        self.bounds = bounds
        self.n_strips = n_strips
        self.rho = rho
        self.x = None
        self.state = None
        self.influence = None
        self.edge_gradient = None
        self.offset = 0.
        self.sections = None
        # variables that can move, and typical residuals
        self.can_move = np.hstack((True, np.ptp(bounds, axis=1) > 0., True))
        self.residual_scale = np.linalg.norm((jacobian['residual'] * steps[:, None])[self.can_move], axis=0)
        for name, scale in zip(('force along x', 'force along z', 'pitching moment'), self.residual_scale):
            if scale == 0.:
                raise RuntimeError('MinimumDragTrim: the variables that can move have no effect on the ' + name)
        self.initial_derivatives = jacobian['residual']
        groups = self.dependent_deflections()
        if not len(groups) or \
                self.trim_effect(jacobian['residual'], np.eye(len(x))[:, [0, groups[0], -1]]) < 1e-6:
            raise RuntimeError('MinimumDragTrim: the variables that can move cannot trim the aircraft')
        self.move(x, state)
        if polars is not None:
            used = state['pressure_area'] > 0.
            self.sections = SectionDrag([polars[i] for i in np.flatnonzero(used)], state['reynolds'][used],
                                        state['deflection'][used], jacobian['deflection'][:, used], used)
            self.move(x, state)

    def move(self, x, state, columns=None):
        """
        Move the model to another solution, where it is exact

        The derivatives of the residual with respect to the angles get a secant update (Broyden), because the drag makes
        the residual nonlinear. An update that takes away much of the control over the residual is left out. The other
        derivatives are kept.

        Args:
            x (np.array): Variables
            state (dict): Solution
            columns (np.array): Combinations of variables that also have to keep the control, see :func:`trim`
        """
        if self.x is not None:
            change = (x - self.x) / self.steps
            change[-1] = 0.
            if np.linalg.norm(change) > 1e-2:
                error = state['residual'] - self.residual(x)
                updated = self.jacobian['residual'] + np.outer(change / self.steps, error) / change.dot(change)
                if all(self.trim_effect(updated, used) > 0.5 * self.trim_effect(self.initial_derivatives, used)
                       for used in ([None] if columns is None else [None, columns])):
                    self.jacobian['residual'] = updated
        self.x, self.state = x.copy(), state
        self.influence = self.wake_influence(state['edges'])
        # the wake moves with the wing: small, but it is of first order
        step = 1e-3
        gamma = state['circulation']
        self.edge_gradient = np.array([
            gamma.dot(self.wake_influence(state['edges'] + step * derivative) - self.influence).dot(gamma) / step
            for derivative in self.jacobian['edges']])
        self.offset = 0.
        self.offset = state['drag'] - self.drag(x)

    def trim_effect(self, derivatives, columns=None):
        """
        Smallest change of the residual, in any direction, that a step can give, without dimension. The step is in the
        variables that can move, or in the combinations of variables in the columns
        """
        scaled = derivatives * self.steps[:, None] / self.residual_scale
        return np.linalg.svd(scaled[self.can_move] if columns is None else columns.T.dot(scaled), compute_uv=False)[-1]

    def wake_influence(self, edges):
        parts = np.split(edges, np.cumsum(np.array(self.n_strips) + 1)[:-1], axis=1)
        return self.rho * trefftz.wake_influence(parts)

    def residual(self, x):
        return self.state['residual'] + (x - self.x).dot(self.jacobian['residual'])

    def drag(self, x):
        """
        Drag for one point or for several points in the columns of an array
        """
        dx = (np.asarray(x).T - self.x).T
        gamma = (self.state['circulation'] + dx.T.dot(self.jacobian['circulation'])).T
        drag = self.offset + np.sum(gamma * self.influence.dot(gamma), axis=0) + self.edge_gradient.dot(dx) + \
            self.state['body'] + self.jacobian['body'].dot(dx)
        if self.sections is not None:
            used = self.sections.used
            cl, deflection, pressure_area = ((self.state[name] + dx.T.dot(self.jacobian[name])).T[used]
                                             for name in ('cl', 'deflection', 'pressure_area'))
            drag = drag + np.sum(pressure_area * self.sections.drag_coefficient(cl, deflection), axis=0)
        return drag

    def trim(self, columns, x=None):
        """
        Trim with three combinations of variables

        Args:
            columns (np.array): The three combinations in the columns
            x (np.array): Point at which the trim starts. By default, the solution of the model
        """
        x = self.x if x is None else x
        return x - columns.dot(np.linalg.solve(self.jacobian['residual'].T.dot(columns), self.residual(x)))

    def dependent_deflections(self):
        """
        Groups that can trim together with the angle of attack and the thrust. The first one has the largest effect on
        the moment at constant lift. Groups with a fixed deflection or with little effect are left out.
        """
        derivatives = self.jacobian['residual'].T
        others = derivatives[:, [0, -1]]
        effect = derivatives[:, 1:-1] - others.dot(np.linalg.lstsq(others, derivatives[:, 1:-1], rcond=None)[0])
        effect = np.where(self.can_move[1:-1], np.linalg.norm(effect, axis=0), 0.)
        order = np.argsort(-effect, kind='stable')
        return 1 + order[effect[order] > max(0.01 * effect.max(), 1e-12 * np.abs(derivatives).max())]

    def other_deflections(self):
        return np.setdiff1d(np.arange(1, len(self.x) - 1), self.dependent_deflections()[0])

    def trim_with(self, group, x=None):
        """
        Trim with the angle of attack, the thrust and the group with this index in the variables. See :func:`trim`
        """
        return self.trim(np.eye(len(self.x))[:, [0, group, -1]], x)

    def nearest_trim(self):
        """
        Trim with one group of control surfaces, with the largest effect if the deflection stays within the bounds
        """
        trims = [self.trim_with(i) for i in self.dependent_deflections()]
        for x in trims:
            if np.all(x[1:-1] >= self.bounds[:, 0] - 1e-9) and np.all(x[1:-1] <= self.bounds[:, 1] + 1e-9):
                return x
        return trims[0]

    def minimum_drag(self, radius=np.inf):
        """
        Trim with the least drag

        Args:
            radius (float): Maximum change of the deflections, except for the one that follows from the trim

        Returns:
            np.array: Variables. If there is no trim within the bounds, one that is close to them
        """
        dependent = [0, self.dependent_deflections()[0], len(self.x) - 1]
        centre = np.clip(self.x[1:-1], self.bounds[:, 0], self.bounds[:, 1])
        lower = np.maximum(self.bounds[:, 0], centre - radius)
        upper = np.minimum(self.bounds[:, 1], centre + radius)
        others = self.other_deflections()
        free = others[upper[others - 1] > lower[others - 1]]
        lower, upper = lower[free - 1], upper[free - 1]
        limits = self.bounds[dependent[1] - 1]

        derivatives = self.jacobian['residual'].T
        inverse = np.linalg.inv(derivatives[:, dependent])

        def point(values):
            """All the variables from the free ones, in columns if there are several points"""
            x = np.zeros((len(self.x),) + np.shape(values)[1:])
            x[others] = centre[others - 1].reshape((-1,) + (1,) * (x.ndim - 1))
            x[free] = values
            residual = (self.state['residual'] + derivatives[:, others].dot((x[others].T - self.x[others]).T).T).T
            x[dependent] = (self.x[dependent] - inverse.dot(residual).T).T
            return x

        # excess of the dependent deflection over its bounds, as the distance that the free deflections have to move
        # back. The penalty is larger than any gain within the bounds
        effect = np.abs(inverse.dot(derivatives[:, free])[1]).max(initial=0.)
        penalty = 100. * abs(self.state['drag']) / np.ptp(self.bounds, axis=1).max() / (effect if effect > 0. else 1.)

        def objective(values):
            x = point(values)
            excess = np.maximum(x[dependent[1]] - limits[1], 0.) + np.maximum(limits[0] - x[dependent[1]], 0.)
            return self.drag(x) + penalty * excess

        if not len(free):
            return point(np.zeros(0))
        # not exactly at a bound, because SciPy can find it outside after rounding
        margin = 1e-9 * (upper - lower)
        best = scipy.optimize.differential_evolution(
            objective, list(zip(lower, upper)), x0=np.clip(self.x[free], lower + margin, upper - margin), seed=0,
            popsize=20, maxiter=300, tol=1e-10, atol=1e-7 * abs(self.state['drag']), polish=False, vectorized=True,
            updating='deferred').x
        for size in (2e-3, 2e-4):
            # to the side with more space
            step = np.minimum(size, 0.5 * (upper - lower)) * np.where(best > 0.5 * (lower + upper), -1., 1.)
            polished = scipy.optimize.minimize(
                lambda values: objective(np.clip(values, lower, upper)), best, method='Nelder-Mead',
                options={'xatol': 1e-7, 'fatol': 1e-9 * abs(self.state['drag']), 'maxiter': 2000,
                         'initial_simplex': np.vstack((best, best + np.diag(step)))})
            best = min((best, np.clip(polished.x, lower, upper)), key=objective)
        return point(best)


class SectionDrag:
    """
    Tables of the drag coefficient of sections against lift coefficient and flap deflection, at fixed Reynolds number

    Args:
        polars (list): Polar of each section
        reynolds (np.array): Reynolds number of each section
        deflection (np.array): Flap deflection of each section
        derivative (np.array): Derivatives of the deflections with respect to the variables
        used (np.array): Sections of the model that are in this object
    """
    # points for the lift coefficient, and between two deflections in the data
    n_cl = 501
    n_deflection = 10

    def __init__(self, polars, reynolds, deflection, derivative, used):
        self.used = used
        with_flap = np.abs(derivative).max(axis=0) > 1e-3
        self.tables = []
        self.deflections = []
        self.cl = np.zeros((len(polars), 2))
        for i, polar in enumerate(polars):
            if isinstance(polar, FlapPolar):
                nodes = polar.deflection
                if with_flap[i] and len(nodes) > 1:
                    position = np.linspace(0., len(nodes) - 1, (len(nodes) - 1) * self.n_deflection + 1)
                    points = np.interp(position, np.arange(len(nodes)), nodes)
                else:
                    points = np.clip(deflection[[i]], nodes[0], nodes[-1])
                polars_i = [polar.get_polar(point, reynolds[i]) for point in points]
            else:
                points = np.zeros(1)
                polars_i = [polar]
            self.cl[i] = (min(p.table[:, 1].min() for p in polars_i), max(p.table[:, 1].max() for p in polars_i))
            cl = np.linspace(*self.cl[i], self.n_cl)
            self.deflections.append(points)
            self.tables.append(np.array([self.drag_of_polar(p, cl) for p in polars_i]))

    @staticmethod
    def drag_of_polar(polar, cl):
        """
        Drag coefficient at the first match of the lift coefficient after (or before) zero lift, as in
        :func:`~sharpy.aero.utils.airfoilpolars.Polar.get_cdcm_from_cl`. The ends of the polar are used outside its
        range.
        """
        table = polar.table
        middle = int(np.argmin(np.abs(table[:, 0] - polar.aoa_cl0_deg)))
        cl = np.clip(cl, table[:middle + 1, 1].min(), table[middle:, 1].max())
        above = middle + np.argmax(table[middle:, 1] >= cl[:, None], axis=1)
        below = middle - np.argmax(table[middle::-1, 1] <= cl[:, None], axis=1)
        i = np.where(cl > 0., above, below)
        j = np.clip(np.where(cl > 0., i - 1, i + 1), 0, len(table) - 1)
        difference = table[i, 1] - table[j, 1]
        weight = np.divide(cl - table[j, 1], difference, out=np.ones_like(cl), where=difference != 0.)
        return table[j, 2] + np.clip(weight, 0., 1.) * (table[i, 2] - table[j, 2])

    def drag_coefficient(self, cl, deflection):
        """
        Drag coefficients for arrays with the sections along the first axis
        """
        cd = np.zeros_like(cl)
        for i, (points, table) in enumerate(zip(self.deflections, self.tables)):
            position = (cl[i] - self.cl[i, 0]) / np.ptp(self.cl[i]) * (self.n_cl - 1)
            position = np.clip(position, 0., self.n_cl - 1 - 1e-9)
            i_cl = position.astype(int)
            weight_cl = position - i_cl
            if len(points) == 1:
                weights = ((0, 1.),)
            else:
                value = np.clip(deflection[i], points[0], points[-1])
                j = np.clip(np.searchsorted(points, value, side='right') - 1, 0, len(points) - 2)
                weight = (value - points[j]) / (points[j + 1] - points[j])
                weights = ((j, 1. - weight), (j + 1, weight))
            for k, weight_k in weights:
                cd[i] += weight_k * ((1. - weight_cl) * table[k, i_cl] + weight_cl * table[k, i_cl + 1])
        return cd
