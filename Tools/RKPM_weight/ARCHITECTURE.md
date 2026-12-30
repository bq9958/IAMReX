# RKPM weight generation and moving markers

`main.py` reads the configuration and command line, creates the grid and solver,
and selects file output or the single-rank MPMD server. The solver and transport
are selected separately.

## Data flow

```text
geometry file -> rigid transform -> periodic marker coordinates -> local stencils
                                                                    |
initial .id/.lag -> marker order, cell and marker volumes ----------+
                                                                    v
MPMD positions -> current local stencils ----------------------> solver
                                                                    |
                                  files or MPI replies <- moment checks
```

| Module | Responsibility |
| --- | --- |
| `src/SI_generated.py` | Transform the point cloud, calculate marker volumes, and construct offline supports. |
| `src/grid_index.py` | Wrap periodic points, compute minimum-image displacements, snap grid-line coordinates and build the ordered 27 cell indices. |
| `src/mapping.py` | Read, validate and save the marker IDs, coordinates and support records. |
| `src/weight_solver.py` | Parse mesh inputs, prepare batched data and select the RKPM or optional ML backend. |
| `src/window.py` | Evaluate the polynomial basis and modified window functions for RKPM. |
| `src/validation.py` | Check the weight sum and first moment in cell units. |
| `src/error.py` | Evaluate offline interpolation and conservation diagnostics, including torque about the particle centre. |
| `src/visual.py` | Provide optional point-cloud and support plots. |
| `src/mpmd_transport.py` | Exchange positions, weights and stencil indices with the CFD root. |

## Coordinates

The three flags in `geometry.is_periodic` come from the same inputs as the mesh.
File generation wraps world-space points after applying any requested rigid
transform. The CFD process keeps the centre continuous, uses the nearest image
for rigid offsets and sends marker positions within the particle locator's
roundoff bounds. Both transports construct local stencil coordinates using
`prob_lo + (ijk + 0.5) * dx` on the finest level.

At the low x face, a marker in cell zero can use cells −1, 0 and 1.
Keeping the negative index preserves distances for the moment equations and
selects the local ghost cell for interpolation and spreading. AMReX handles
the periodic copies. At a wall the offline generator clips the support.
The moving solver requires a full 27-point stencil, so a particle must stay
far enough from that wall to avoid clipping.

## MPMD wire contract

World rank zero exchanges messages with the final world rank. Each array is
contiguous in marker order, then stencil order, with x, y, z innermost.

| Tag | Direction | MPI type | Contents |
| --- | --- | --- | --- |
| 200 | CFD → Python | INT | Marker count N. Zero ends the service. |
| 201 | CFD → Python | DOUBLE | N × 3 marker positions |
| 202 | Python → CFD | FLOAT | N × 27 weights |
| 203 | Python → CFD | INT | N × 27 × 3 cell indices |

The initial mapping fixes the marker order and volume factors. The server
rebuilds the local indices for the current positions and applies any requested
moment checks to the actual single-precision weights. The CFD root broadcasts
the two reply arrays to its peers for the current coupling step.
