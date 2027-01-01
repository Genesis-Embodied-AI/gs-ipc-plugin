# Genesis IPC Plugin (`gs-ipc-plugin`)

Standalone Incremental Potential Contact (IPC) coupler plugin for
[Genesis World](https://github.com/Genesis-Embodied-AI/genesis-world), providing penetration-free batched cloth and
volumetric tetrahedral FEM simulation, two-way rigid and articulated robot coupling, and releasable cohesive contact
(RCC) adhesion on Quadrants.

- **Replaces:** the scene coupler (`coupler_options`)
- **Genesis World:** `>=1.8.0` (post-[#4262](https://github.com/Genesis-Embodied-AI/genesis-world/pull/4262))

## Features

- **Quadrants Consistent-IPC primitives:** 14-DOP LBVH, edge-face broad phase, PT/EE distance derivatives,
  $C^2$ barrier, lagged friction, directional & screw-motion CCD, and edge-triangle intersection checks.
- **Batched block-sparse Newton-PCG solver:** role-based DOF owners, static + sorted BCOO Hessian bins, and dynamic
  radix sort / prefix sum.
- **Thin shell cloth (`IPCCloth`):** Baraff-Witkin membrane stretch and shear with cubic strain limiting, plus
  quadratic or dihedral-angle hinge bending.
- **Volumetric tetrahedral FEM (`IPCElastic` / `gs.materials.FEM.Elastic`):** Stable Neo-Hookean 3D elasticity with
  analytic SVD-frame PSD Hessian projection and compact boundary surface contact mapping.
- **Two-way rigid & articulated robot coupling:** massless SE(3) contact proxies, KKT tangent maps, screw-motion CCD,
  and joint preconditioning with `RigidSolver`'s island Cholesky factorization via `RIGID_STAGE.CONSTRAINT_SOLVE`.
- **Releasable cohesive contact (RCC) adhesion (`ContactTabular`, `Adhesion`):** per-material-pair friction,
  stiffness, normal/tangential adhesion, per-pair adhesion intensity $\beta$, and single-sided sticky masks.

## Installation

```bash
pip install -e ".[dev]"
```

Requires a version of `genesis-world` that includes the custom coupler plugin API
([#4262](https://github.com/Genesis-Embodied-AI/genesis-world/pull/4262)).

## Usage

Import `IPCCouplerOptions` (and optionally `IPCCloth`, `IPCRigid`, `ContactTabular`, `Adhesion`) from `gs_ipc`
and pass `coupler_options=IPCCouplerOptions(...)` to `gs.Scene`. Importing `gs_ipc` automatically registers
`IPCCoupler` with Genesis World without changing scenes that do not use it.

```python
import genesis as gs
from gs_ipc import Adhesion, ContactTabular, IPCCloth, IPCRigid, IPCCouplerOptions

gs.init(precision="64")

tabular = ContactTabular()
tape, table = tabular.create("tape"), tabular.create("table")
tabular.insert(
    tape,
    table,
    friction_rate=0.5,
    resistance=1e7,
    adhesion=Adhesion(Cn=0.675, Ct=0.675, W=1.0, eta=100.0, bonding_rate=1.0, sticky=(0, 0, 1, 1)),
)

scene = gs.Scene(
    coupler_options=IPCCouplerOptions(contact_tabular=tabular),
)
strip = scene.add_entity(
    gs.morphs.Mesh(file="strip.obj"),
    material=IPCCloth(bending="hinge", contact_element=tape),
)
box = scene.add_entity(
    gs.morphs.Box(size=(0.4, 0.2, 0.05), fixed=True),
    material=IPCRigid(contact_element=table),
)
```

## Tests and examples

```bash
pytest                  # CPU, 64-bit precision
pytest --backend gpu    # GPU (CUDA / AMDGPU), 64-bit precision
pytest --vis            # with the interactive viewer

python examples/objects_falling.py --vis
python examples/robot_grasp_cube.py --vis
python examples/robot_cloth_teleop.py
python examples/momentum.py --vis
python examples/tape_peel.py --vis
python examples/tape_hang.py --vis
python examples/tape_single_sided.py --vis
```

## Limitations

- Requires double precision (`gs.init(precision="64")`); CPU, CUDA, and AMDGPU backends are supported (Apple Metal does
  not support fp64).
- Not differentiable (`is_differentiable = False`).
- Moving rigid coupling requires `RigidOptions` with `constraint_solver=gs.constraint_solver.Newton`,
  `friction_cone=gs.friction_cone.pyramidal`, `use_hibernation=False`, `noslip_iterations=0`, and
  `integrator != gs.integrator.implicitfast` (all of which match Genesis World's defaults).
- External position/geometry changes are prohibited once stepping has started (call `scene.reset()` first).

## References

- Li, M., Ferguson, Z., Schneider, T., Langlois, T., Zorin, D., Panozzo, D., Jiang, C., & Kaufman, D. M. (2020).
  Incremental Potential Contact: Intersection- and Inversion-free, Large-Deformation Dynamics. *ACM Transactions on
  Graphics (SIGGRAPH)*.
- TapeSim releasable cohesive contact (RCC) model ([arXiv:2609.28766](https://arxiv.org/abs/2609.28766)).
