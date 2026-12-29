# Flap polars of T-Flex

Section polars of the T-Flex (FLEXOP) wing and V-tail for the `PolarCorrection` generator. They depend on the angle of
attack, the flap deflection and the Reynolds number.

## Use

```python
import tflex_polars

# after the aero.h5 and fem.h5 files of the model have been written
tflex_polars.add_polars(aero_file, fem_file, case='clean', source='nfoil')
settings['StaticCoupled']['correct_forces_method'] = 'PolarCorrection'
settings['StaticCoupled']['correct_forces_settings'] = dict(tflex_polars.settings)
```

The `DragDistribution` postprocessor then writes the viscous drag next to the induced drag. `add_polars` assumes the
airfoil indices of the public FLEXOP model (0 wing, 1 tail) and replaces the wing airfoil by nine with the same camber
line, for the thickness that decreases from 10% at the root to 8% at the tip. Write `aero.h5` again before you add another
case or source. The settings contain the viscosity of air at sea level.

### Fuselage

`tflex_fuselage.py` gives the settings of the `SlenderBodyForces` generator for the fuselage of the public FLEXOP model. It
needs the file `fuselage_geometry.csv` of that model, and the model with the tail and without the nonlifting body:

```python
import tflex_fuselage

body, hidden_wing = tflex_fuselage.fuselage_settings(geometry_file, fem_file, rho, kinematic_viscosity,
                                                     velocity_field_input)
settings['StaticCoupled']['runtime_generators'] = {'SlenderBodyForces': body}
settings['StaticCoupled']['correct_forces_settings'].update(hidden_wing)
```

This adds the friction and the pitching moment of the fuselage, and removes the profile drag of the wing and the tail inside it. The
engine, the landing gear, gaps and the interference are not included. Add them as `drag_area` if you know them.

### Minimum drag

`minimum_drag.py` finds the trim of T-Flex with the least drag, with the solver `MinimumDragTrim`. It has 4 pairs of flaps,
2 pairs of elevons and the thrust. The left and the right surfaces of a pair move together:

```
python minimum_drag.py <folder of the FLEXOP model> <output folder> --speeds 35 55 --case clean --source nfoil
```

The result, with the flaps at zero as a reference, is in `minimumdragtrim/trim.csv` in the output folder of each case. If
`converged` is 1, the last check moved one pair at a time to both sides and found no trim with less drag. This does not exclude
a better trim with several pairs moved at the same time. The trims of the check are in `iterations.csv`. Compare the cases and the
sources before you use a flap setting: the optimum depends on the transition.

With `--refinement`, the FLEXOP model also moves the inner end of the elevons (0.22, 0.17 and 0.16 m from the centreline for
1, 2 and 3). A comparison of refinements includes this change of the geometry.

## Data (`tflex_polars.h5`)

| | |
| --- | --- |
| Sections | `w10`, `w09`, `w08`: wing, 10, 9 and 8% thick, 25% flap. `tail`: NACA 0012, 50% flap |
| Flap deflection | -8 to 8 degrees in steps of 1, positive with the trailing edge down |
| Reynolds number | 0.3, 0.45, 0.7, 1.0, 1.4 and 2.0 million |
| Angle of attack | -14 to 12 degrees in steps of 0.5 |
| `clean` | Natural transition (Ncrit 9, smooth surface and calm air), at the hinge at the latest |
| `ncrit5` | Natural transition (Ncrit 5, turbulent air or a less smooth surface), at the hinge at the latest |
| `tripped` | Transition at 5% of the chord on both sides |

The arrays are `<source>/<case>/<section>/cl`, `cd` and `cm`, with the axes Reynolds number, flap deflection and angle of
attack. The angles in the file (`aoa`, `deflection`) are in radians. The moment is about 25% of the chord, positive nose
up, and all coefficients refer to the chord without deflection.

There are two sources. Trust a change in drag only if both sources and all three transition cases agree on its sign.

- `nfoil`: NFoil 2.0 (https://github.com/cayetanomarmur/NFoil), a panel method with an integral boundary layer, with the
  equations of XFOIL. Mean of 200 and 260 panels. More than 99.7% of the points between -6 and 9 degrees have a solution.
  The others are interpolated.
- `neuralfoil`: NeuralFoil 0.4.9 (xlarge), a neural network trained with XFOIL. It is smoother, but has less drag at low
  lift.

NFoil was used with one change. It places the panels with a cubic interpolation, which can fold them over each other at
the sharp nose of the 8% section. The tables use a monotonic interpolation and a finer sampling of the outline
(`spline_curvature`: 5001 points instead of 501, with the constant terms scaled accordingly).

## Wing section

The coordinates (`wing_section.dat`, 10% thick) were read from the vector graphics of Fig. 2.71 in the public FLiPASED
deliverable D5.6, and lightly smoothed. The other sections have the same camber line and a scaled thickness.

## Accuracy

- XFOIL 6.99 was run for the wing and the tail with `clean` and `tripped`. It has a solution for 84 to 96% of the wing
  points between -6 and 9 degrees. At equal lift, the median difference between NFoil and these points is 1 to 2 counts,
  but it is above 12 counts for 10% of the points, mostly where the drag changes quickly. In the range where the wing
  flies (lift coefficient 0.05 to 0.5, flaps up to 4 degrees, Reynolds number from 0.7 million), the median is 0.4 counts,
  and 10% of the points are above 4.6 counts. `ncrit5` was compared with XFOIL at 14 points only, with differences of up
  to 3 counts.
- There is no wind tunnel test of this section to compare with. The sources share the equations of XFOIL, so they are not
  independent of its assumptions.
- Below a lift coefficient of about 0.35 a separation bubble forms on the lower side, at about 1% of the chord. The drag
  then rises quickly. Parts of the wing fly there above about 40 m/s. Flaps with the trailing edge up weaken the bubble,
  and at 40 m/s they also extend the laminar flow on the lower side. Both save profile drag, but most of the saving
  disappears with Ncrit 5, or with transition ahead of the bubble. `tripped` does not show this, because its transition
  point is behind the bubble.
- The two sources differ most in this range: at 9% thickness, a Reynolds number of 1 million and a lift coefficient of
  0.1, they give 116 and 90 counts (`clean`). The bubble depends on the shape of the nose, so check these values with the
  real coordinates of the airfoil, and with a RANS calculation or a test.
- The lift coefficient at a given angle of attack is 0.04 to 0.09 lower than in the public deliverable D3.2. Therefore,
  use `cd_from_cl`, which does not need the angle of attack. The pitching moment is the one of these polars. It changes
  the trim.
- Gaps at the hinge, steps at the edges of the flaps and sweep are not included.
- Oil flow in flight (FLiPASED D3.6) shows transition close to the hinge on the upper side at the wing root. There are no
  measurements on the lower side.
