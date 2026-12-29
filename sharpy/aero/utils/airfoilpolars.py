import numpy as np
# import sharpy.utils.algebra as algebra
from sharpy.utils.constants import deg2rad
from scipy.interpolate import interp1d


class Polar:
    """
    Airfoil polar object
    """

    def __init__(self):

        self.cm_interp = None
        self.cd_interp = None
        self.cl_interp = None
        self.table = None
        self.aoa_cl0_deg = None

    def initialise(self, table):
        """
        Initialise polar

        Args:
            table (np.ndarray): 4-column array containing ``aoa`` (rad), ``cl``, ``cd`` and ``cm``

        """
        # Store the table
        if (np.diff(table[:, 0]) > 0.).all():
            self.table = table[~np.isnan(table).any(axis=1), :]
        else:
            raise RuntimeError("ERROR: angles of attack not ordered")

        # Look for aoa where CL=0
        npoints = self.table.shape[0]
        matches = []
        for ipoint in range(npoints - 1):
            if self.table[ipoint, 1] == 0.:
                matches.append(self.table[ipoint, 0])
            elif self.table[ipoint, 1] < 0. and self.table[ipoint + 1, 1] > 0:
                # positive for symmetric airfoils with the trailing edge up
                matches.append(np.interp(0,
                                         self.table[ipoint:ipoint+2, 1],
                                         self.table[ipoint:ipoint+2, 0]))

        if not matches:
            raise RuntimeError("ERROR: the lift coefficient does not change sign in the polar")

        iaoacl0 = 0
        aux = np.abs(matches[0])
        for imin in range(len(matches)):
            if np.abs(matches[imin]) < aux:
                aux = np.abs(matches[imin])
                iaoacl0 = imin
        self.aoa_cl0_deg = matches[iaoacl0]

        self.cl_interp = interp1d(self.table[:, 0], self.table[:, 1])
        self.cd_interp = interp1d(self.table[:, 0], self.table[:, 2])
        self.cm_interp = interp1d(self.table[:, 0], self.table[:, 3])

    def get_coefs(self, aoa_deg):

        cl = self.cl_interp(aoa_deg)
        cd = self.cd_interp(aoa_deg)
        cm = self.cm_interp(aoa_deg)

        if np.ndim(aoa_deg) == 0:
            # interp1d returns zero-dimensional arrays for scalar input
            return cl.item(), cd.item(), cm.item()

        return cl, cd, cm

    def get_aoa_deg_from_cl_2pi(self, cl):

        return cl/2/np.pi/deg2rad + self.aoa_cl0_deg


    def redefine_aoa(self, new_aoa):

        naoa = len(new_aoa)
        # Generate the same polar interpolated at different angles of attack
        # by linear interpolation
        table = np.zeros((naoa, 4))
        table[:, 0] = new_aoa
        for icol in range(1, 4):
            table[:, icol] = np.interp(table[:, 0],
                                       self.table[:, 0],
                                       self.table[:, icol])

        new_polar = Polar()
        new_polar.initialise(table)
        return new_polar

    def get_cdcm_from_cl(self, cl):
        # Computes the cd and cm from cl
        # It provides the first match after (or before) the AOA of CL=0

        cl_max = np.max(self.table[:,1])  
        cl_min = np.min(self.table[:,1])

        if cl_max < cl or cl_min > cl:
            print(("cl = %.2f out of range, forces at this point will not be corrected" % cl))  
            cd = 0.
            cm = 0. 
        else: 
            if cl == 0.:
                cl_new, cd, cm = self.get_coefs(self.aoa_cl0_deg)
            elif cl > 0.:
                dist = np.abs(self.table[:,0] - self.aoa_cl0_deg)
                min_dist = np.min(dist)
                i = np.where(dist == min_dist)[0][0]
                while self.table[i, 1] < cl:
                    i += 1
                cd = np.interp(cl, self.table[i-1:i+1, 1], self.table[i-1:i+1, 2])
                cm = np.interp(cl, self.table[i-1:i+1, 1], self.table[i-1:i+1, 3])
            else:
                dist = np.abs(self.table[:,0] - self.aoa_cl0_deg)
                min_dist = np.min(dist)
                i = np.where(dist == min_dist)[0][0]
                while self.table[i, 1] > cl:
                        i -= 1
                cd = np.interp(cl, self.table[i:i+2, 1], self.table[i:i+2, 2])
                cm = np.interp(cl, self.table[i:i+2, 1], self.table[i:i+2, 3])
        
        return float(cd), float(cm)


class FlapPolar:
    """
    Polars of an airfoil with a trailing edge flap, for several flap deflections and Reynolds numbers

    The deflection is positive if the trailing edge moves to the lower side of the airfoil, as for the control surfaces
    of the aerodynamic grid.
    """

    def __init__(self):
        self.aoa = None
        self.deflection = None
        self.log_reynolds = None
        self.tables = None

    def initialise(self, data):
        """
        Initialise polars

        Args:
            data (dict): ``aoa`` (rad), ``deflection`` (rad) and ``reynolds``: vectors in increasing order. ``cl``,
              ``cd`` and ``cm``: arrays with one value for each Reynolds number, deflection and angle of attack, in this
              order. Points without a solution are ``nan``. They are interpolated between other angles of attack. At
              the ends, the range of angles of attack is the one that all the polars used for the interpolation have.
        """
        self.aoa = np.atleast_1d(data['aoa']).astype(float)
        self.deflection = np.atleast_1d(data['deflection']).astype(float)
        if not (np.atleast_1d(data['reynolds']) > 0.).all():
            raise RuntimeError('ERROR: the Reynolds numbers of the flap polars have to be positive')
        self.log_reynolds = np.log(np.atleast_1d(data['reynolds']).astype(float))
        for name, values in (('aoa', self.aoa), ('deflection', self.deflection), ('reynolds', self.log_reynolds)):
            if not (np.diff(values) > 0.).all():
                raise RuntimeError('ERROR: ' + name + ' of the flap polars not ordered')

        shape = (len(self.log_reynolds), len(self.deflection), len(self.aoa))
        coefs = [np.asarray(data[name], dtype=float) for name in ('cl', 'cd', 'cm')]
        if any(coef.shape != shape for coef in coefs):
            raise RuntimeError('ERROR: the coefficients of the flap polars need the shape (reynolds, deflection, aoa)')
        self.tables = np.stack(coefs, axis=-1)

        for table in self.tables.reshape((-1,) + self.tables.shape[2:]):
            for coef in table.T:
                valid = ~np.isnan(coef)
                if valid.any():
                    gaps = ~valid & (self.aoa > self.aoa[valid][0]) & (self.aoa < self.aoa[valid][-1])
                    coef[gaps] = np.interp(self.aoa[gaps], self.aoa[valid], coef[valid])

        # errors in the data show up here and not during the solution. The lift of all the polars that are used together
        # has to change sign inside their common range
        for i in range(max(len(self.log_reynolds) - 1, 1)):
            for j in range(max(len(self.deflection) - 1, 1)):
                cl = self.tables[i:i + 2, j:j + 2, :, 0].reshape(-1, len(self.aoa))
                cl = cl[:, ~np.isnan(self.tables[i:i + 2, j:j + 2]).any(axis=(0, 1, 3))]
                if cl.shape[1] < 2 or (cl[:, 0] > 0.).any() or (cl[:, -1] <= 0.).any():
                    raise RuntimeError('ERROR: no zero lift in the common range of the polars next to the Reynolds '
                                       'number {:.4g} and the deflection {:.4g}'.format(np.exp(self.log_reynolds[i]),
                                                                                       self.deflection[j]))

    def get_polar(self, deflection, reynolds):
        """
        Polar at a flap deflection and a Reynolds number

        The coefficients at each angle of attack are interpolated linearly in the deflection and in the logarithm of
        the Reynolds number. The nearest values are used outside the range of the data.

        Args:
            deflection (float): Flap deflection in rad
            reynolds (float): Reynolds number

        Returns:
            Polar: Interpolated polar
        """
        table = 0.
        for i, weight_i in self.weights(self.log_reynolds, np.log(reynolds)):
            for j, weight_j in self.weights(self.deflection, deflection):
                table = table + weight_i * weight_j * self.tables[i, j]
        polar = Polar()
        polar.initialise(np.column_stack((self.aoa, table)))
        return polar

    def in_range(self, deflection, reynolds):
        """
        Whether there are data for this flap deflection and Reynolds number. If there is one Reynolds number only, it is
        used for all.
        """
        return bool(self.deflection[0] - 1e-9 <= deflection <= self.deflection[-1] + 1e-9
                    and (len(self.log_reynolds) == 1
                         or self.log_reynolds[0] - 1e-9 <= np.log(reynolds) <= self.log_reynolds[-1] + 1e-9))

    @staticmethod
    def weights(points, value):
        """
        Indices and weights of the points for a linear interpolation. Points without weight are left out.
        """
        value = min(max(value, points[0]), points[-1])
        i = min(max(np.searchsorted(points, value) - 1, 0), max(len(points) - 2, 0))
        if len(points) == 1:
            return [(0, 1.)]
        weight = (value - points[i]) / (points[i + 1] - points[i])
        return [(k, w) for k, w in ((i, 1. - weight), (i + 1, weight)) if w > 0.]


def thin_airfoil_flap(deflection, flap_chord):
    r"""
    Effect of a flap on the zero-lift angle of attack and on the pitching moment about the quarter chord, from thin
    airfoil theory

    .. math:: \Delta\alpha_0 = -\frac{\pi - \theta_h + \sin\theta_h}{\pi}\delta,\quad
        \Delta C_m = -\frac{1}{2}\sin\theta_h (1 - \cos\theta_h)\delta,\quad \cos\theta_h = 2 c_f / c - 1

    Args:
        deflection (float): Flap deflection in rad, positive with the trailing edge down
        flap_chord (float): Chord of the flap divided by the one of the airfoil

    Returns:
        tuple: Change in the zero-lift angle of attack in rad and in the pitching moment coefficient
    """
    theta = np.arccos(2. * flap_chord - 1.)
    return (-(np.pi - theta + np.sin(theta)) / np.pi * deflection,
            -0.5 * np.sin(theta) * (1. - np.cos(theta)) * deflection)


def interpolate(polar1, polar2, coef=0.5):

    all_aoa = np.sort(np.concatenate((polar1.table[:, 0], polar2.table[:, 0]),))

    different_aoa = []
    different_aoa.append(all_aoa[0])
    for iaoa in range(1, len(all_aoa)):
        if not all_aoa[iaoa] == different_aoa[-1]:
            different_aoa.append(all_aoa[iaoa])

    new_polar1 = polar1.redefine_aoa(different_aoa)
    new_polar2 = polar2.redefine_aoa(different_aoa)

    table = (1. - coef)*new_polar1.table + coef*new_polar2.table

    new_polar = Polar()
    new_polar.initialise(table)
    return new_polar
