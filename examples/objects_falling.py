"""Drop a thin-shell cloth, a dynamic rigid box, and a volumetric tetrahedral FEM sphere onto a ground plane."""

import argparse
import os
import tempfile

import genesis as gs
from genesis.utils.mesh import create_grid
from gs_ipc import IPCCloth, IPCCouplerOptions, IPCElastic


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--vis", action="store_true", help="Show the interactive viewer")
    parser.add_argument("-g", "--gpu", action="store_true", help="Run on GPU instead of CPU")
    parser.add_argument("-s", "--steps", type=int, default=100, help="Number of simulation steps")
    args = parser.parse_args()
    n_steps = args.steps if "PYTEST_VERSION" not in os.environ else 5

    gs.init(backend=gs.gpu if args.gpu else gs.cpu, precision="64", logging_level="info")

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.02,
        ),
        coupler_options=IPCCouplerOptions(
            d_hat=0.01,
            kappa=1e5,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.6, 1.5, 1.0),
            camera_lookat=(0.05, 0.0, 0.22),
        ),
        show_viewer=args.vis,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        cloth_file = os.path.join(tmpdir, "grid20x20.obj")
        create_grid(size=(1.0, 1.0), n_cells=(20, 20)).export(cloth_file)

        scene.add_entity(
            morph=gs.morphs.Mesh(
                pos=(0.0, 0.0, 0.50),
                euler=(20.0, -15.0, 0.0),
                file=cloth_file,
                scale=0.85,
            ),
            material=IPCCloth(
                E=1e5,
                nu=0.499,
                rho=200.0,
                thickness=0.001,
                bending="hinge",
            ),
            surface=gs.surfaces.Plastic(
                color=(0.3, 0.5, 0.8, 1.0),
            ),
        )
        scene.add_entity(
            morph=gs.morphs.Box(
                pos=(-0.15, -0.05, 0.14),
                size=(0.24, 0.24, 0.24),
            ),
            material=gs.materials.Rigid(
                rho=500.0,
            ),
            surface=gs.surfaces.Plastic(
                color=(0.8, 0.3, 0.2, 0.8),
            ),
        )
        scene.add_entity(
            morph=gs.morphs.Sphere(
                pos=(0.18, 0.10, 0.82),
                radius=0.14,
            ),
            material=IPCElastic(
                E=1.5e4,
                nu=0.38,
                rho=1000.0,
            ),
            surface=gs.surfaces.Plastic(
                color=(0.2, 0.8, 0.3, 0.8),
            ),
        )
        scene.build(n_envs=1)

    for _ in range(n_steps):
        scene.step()


if __name__ == "__main__":
    main()
