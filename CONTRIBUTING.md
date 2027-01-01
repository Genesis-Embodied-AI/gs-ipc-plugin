# Contributing

This repository follows the rules of Genesis World. Read these documents first:

- [CODING_GUIDELINES.md](https://github.com/Genesis-Embodied-AI/genesis-world/blob/main/CODING_GUIDELINES.md): naming,
  kernels, data access, comments, tests, commits and pull requests.
- [ARCHITECTURE.md](https://github.com/Genesis-Embodied-AI/genesis-world/blob/main/.github/contributing/ARCHITECTURE.md):
  how the scene, the simulator and the solvers fit together.
- [EXAMPLES.md](https://github.com/Genesis-Embodied-AI/genesis-world/blob/main/.github/contributing/EXAMPLES.md): the
  command-line conventions of the example scripts.

## Plugin boundary

- **Never modify `genesis` from the plugin.** Do not monkey-patch functions or attributes of the `genesis` package at
  runtime, and do not change the defaults of built-in classes. Importing `gs_ipc` must not affect any scene that does
  not pass `IPCCouplerOptions`.
- **Add missing engine hooks in `genesis-world` first.** If a feature needs a hook that `genesis-world` does not expose,
  open the PR on [genesis-world](https://github.com/Genesis-Embodied-AI/genesis-world) first, then use it here.
- **Make modules importable before `gs.init()`.** Do not allocate arrays or read `gs.device` at import time.

## Repository layout

```
gs_ipc/
  __init__.py          public API re-exports (imports IPCCoupler to register it)
  options.py           IPCCouplerOptions
  contact.py           ContactTabular, ContactElement, ContactRow, ContactPair, Adhesion
  materials.py         IPCCloth, IPCRigid, and shell constitutive kernels
  utils.py             HandlerGroup and standalone math/mesh helpers
  coupler/             IPCCoupler and role-based systems (FEM, rigid proxy, contact)
  ipc/                 Consistent-IPC geometric primitives (14-DOP LBVH, broad phase, CCD, barrier, friction, adhesion)
  numerics/            batched block-sparse Newton-PCG, BCOO, radix sort, exclusive sum
tests/                 unit and behavioral tests
examples/              runnable example scripts
```

## Running tests and pre-commit

```bash
pip install -e ".[dev]"
pre-commit install

pytest                  # CPU, 64-bit precision
pytest --backend gpu    # CUDA GPU, 64-bit precision
pytest --vis            # with the interactive viewer
```
