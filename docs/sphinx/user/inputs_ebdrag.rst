.. _inputs_ebdrag:

Section: EBDrag
~~~~~~~~~~~~~~~

``EBDrag`` represents solid bodies (buildings, structures, terrain features)
by drag source terms, like ``TerrainDrag``, but builds the bodies from an
AMReX EB2 geometry in place of a terrain file. It needs a build with
:cmakeval:`KYNEMA_SGF_ENABLE_EB`. The flow solver itself does not use
embedded boundaries: the bodies enter only through ``EBDragForcing`` and
``EBDragTempForcing``.

On every level, ``EBDrag`` builds the geometry given in the ``eb2`` namespace
and stores the solid fraction of each cell,

.. math::

   b = 1 - \phi_\mathrm{fluid},

in the field ``eb_blank``: 1 inside a body, 0 in the fluid and between 0 and
1 in cut cells. :math:`\phi_\mathrm{fluid}` is the EB2 volume fraction. The
field is written to plot files and can be used for refinement, for example
``tagging.body.type = FieldRefinement`` with ``tagging.body.field_name =
eb_blank``. It is built as each level is made, which includes restart, and
rebuilt after every regrid. It is not written to checkpoint files.

Each level is built on its own, so no EB coarsening is needed and any
refinement ratio works.

``EBDrag`` aborts with mesh mapping: the geometry is built on the uniform
mesh.

**Geometry inputs.** The ``eb2`` inputs are those of AMReX (``box``,
``cylinder``, ``plane``, ``sphere``, ``parser``, ``stl``); see the AMReX
documentation. For example, a solid box:

.. code-block:: none

   eb2.geom_type            = box
   eb2.box_lo               = 405.0 435.0 -100.0
   eb2.box_hi               = 575.0 565.0 150.0
   eb2.box_has_fluid_inside = 0

For ``box``, ``cylinder`` and ``sphere``, set ``*_has_fluid_inside = 0`` for a
solid body. For a ``parser`` function, the body is where the function is
positive. See the AMReX documentation for ``plane`` and ``stl``.

``EBDrag`` aborts when ``eb2.geom_type`` is missing, is ``all_regular`` (no
body), or is ``torus``: AMReX reads no ``torus_has_fluid_inside`` and builds
the torus solid outside the ring. Build a solid torus with ``parser``, for
example

.. code-block:: none

   eb2.geom_type       = parser
   eb2.parser_function = "60.0^2 - (sqrt((x-500.0)^2 + (y-500.0)^2) - 250.0)^2 - (z-200.0)^2"

**Accuracy of the solid fraction.** EB2 keeps one cut plane per cell.

- A body face that cuts a cell once gives the exact solid fraction.
- A body face that lies on cell faces gives exactly 1 and 0.
- Cells along an edge or corner of a box, where two or three faces cut,
  lose part of their solid volume. For a box with 3 to 4 cells across, the
  solid volume is 10.4 % low; on a mesh twice as fine it is 4.2 % low.
- A curved body converges at second order: a sphere with 10 cells per
  radius is 0.5 % low.
- Features thinner than about two cells can cut a cell more than twice. EB2
  then aborts with ``more than 2 cuts not supported``; set
  ``eb2.cover_multiple_cuts = 1`` to cover such cells.

For buildings, place the faces on cell faces where possible.

EBDragForcing
^^^^^^^^^^^^^

Momentum source, active when ``EBDragForcing`` is in
:input_param:`ICNS.source_terms`. It needs ``EBDrag`` in
:input_param:`incflo.physics`. For each component :math:`n`,

.. math::

   S_n = -C\,|\mathbf{u}|\,u_n\,b, \qquad
   C = \min\left(\frac{C_d}{\Delta z\,|\mathbf{u}|},\ \frac{1000}{\Delta z}\right),

with :math:`C_d` = :input_param:`EBDragForcing.drag_coefficient`. For
:math:`|\mathbf{u}| > C_d/1000` this is the linear relaxation
:math:`S_n = -(C_d/\Delta z)\,u_n\,b`. The form is that of the blanked-cell
drag of ``DragForcing``.

The source is explicit: inside a body :math:`u` decays by the factor
:math:`1 - (C_d/\Delta z)\,\Delta t` per step. The run aborts when
:math:`(C_d/\Delta z)\,\Delta t \ge 2`, where :math:`u` would grow without
bound. For :math:`1 < (C_d/\Delta z)\,\Delta t < 2`, :math:`u` changes sign
every step while it decays. The check covers this source alone: other sinks
in the same cells, such as ``DragForcing``, add to the rate.

.. input_param:: EBDragForcing.drag_coefficient

   **type:** Real, optional, default = 10.0

   Drag coefficient :math:`C_d` (m/s). Must be :math:`\ge 0`; a negative
   value aborts.

EBDragTempForcing
^^^^^^^^^^^^^^^^^

Temperature source, active when ``EBDragTempForcing`` is in
``Temperature.source_terms``. It needs ``EBDrag`` in
:input_param:`incflo.physics`. It relaxes the temperature inside the bodies
to a soil temperature :math:`T_0`:

.. math::

   S = -C\,(\theta - T_0)\,b, \qquad
   C = \min\left(\frac{C_d}{\Delta z\,|\mathbf{u}|},\ \frac{10}{\Delta z}\right),

with :math:`C_d` = :input_param:`EBDragTempForcing.drag_coefficient`. The
form is that of the blanked-cell term of ``DragTempForcing``. Unlike the
momentum source, it has no factor :math:`|\mathbf{u}|`, so the relaxation
rate :math:`C` is largest at rest and falls as :math:`1/|\mathbf{u}|`, and
:math:`C_d` has units of m\ :sup:`2`/s\ :sup:`2`. :math:`T_0` is
:input_param:`EBDragTempForcing.soil_temperature`, or, with
:input_param:`EBDragTempForcing.use_idw_soil_temp_model`, the
inverse-distance weighted mean of the point temperatures

.. math::

   T_0 = \frac{\sum_p w_p T_p}{\sum_p w_p}, \qquad
   w_p = \frac{1}{d_p + \epsilon},

with :math:`d_p` the distance from the cell center to point :math:`p` and
:math:`\epsilon` the machine epsilon.

The source is explicit. In a body at rest :math:`C = 10/\Delta z`, and the
run aborts when :math:`(10/\Delta z)\,\Delta t \ge 2`.

.. input_param:: EBDragTempForcing.drag_coefficient

   **type:** Real, optional, default = 1.0

   Coefficient :math:`C_d` (m\ :sup:`2`/s\ :sup:`2`). Must be :math:`\ge 0`.

.. input_param:: EBDragTempForcing.soil_temperature

   **type:** Real, optional, default = 300.0

   Constant soil temperature :math:`T_0` (K). Must be :math:`> 0`. Not used,
   and aborts if set, with
   :input_param:`EBDragTempForcing.use_idw_soil_temp_model`.

.. input_param:: EBDragTempForcing.use_idw_soil_temp_model

   **type:** Boolean, optional, default = false

   Use the inverse-distance weighted soil temperature.

.. input_param:: EBDragTempForcing.idw_x

   **type:** List of reals, required with ``use_idw_soil_temp_model``

   x coordinates (m) of the soil-temperature points. ``idw_x``, ``idw_y``,
   ``idw_z`` and ``idw_temp`` must have the same length of at least 1. Set
   without ``use_idw_soil_temp_model``, they abort.

.. input_param:: EBDragTempForcing.idw_y

   **type:** List of reals, required with ``use_idw_soil_temp_model``

   y coordinates (m) of the soil-temperature points.

.. input_param:: EBDragTempForcing.idw_z

   **type:** List of reals, required with ``use_idw_soil_temp_model``

   z coordinates (m) of the soil-temperature points.

.. input_param:: EBDragTempForcing.idw_temp

   **type:** List of reals, required with ``use_idw_soil_temp_model``

   Temperatures (K) at the points. Each must be :math:`> 0`.

**Inputs not carried over.** ``EBDragForcing.bc_forcing_time_factor``,
``EBDragTempForcing.bc_forcing_time_factor`` and the heat-flux model inputs
``EBDragTempForcing.use_heatflux_model``, ``surface_heatflux``,
``thermal_conductivity`` and ``boundary_layer_height`` of the development
branch are not inputs. Setting any of them aborts.
