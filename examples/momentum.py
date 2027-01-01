"""Measure linear momentum conservation during a zero-gravity impact between a rigid box and a volumetric FEM sphere."""

import argparse
import os

import numpy as np
import torch

import genesis as gs
from genesis.utils.misc import qd_to_torch, tensor_to_array
from gs_ipc import IPCCouplerOptions, IPCElastic

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--vis", action="store_true", help="Show the interactive viewer")
    parser.add_argument("-g", "--gpu", action="store_true", help="Run on GPU instead of CPU")
    parser.add_argument("--plot", action="store_true", help="Plot momentum trajectories with matplotlib")
    args = parser.parse_args()

    gs.init(backend=gs.gpu if args.gpu else gs.cpu, precision="64", logging_level="info")

    dt = 0.002
    initial_vel_x = 4.0

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=dt,
            gravity=(0.0, 0.0, 0.0),
        ),
        coupler_options=IPCCouplerOptions(
            d_hat=0.005,
            kappa=1e5,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.5, 1.3, 0.6),
            camera_lookat=(0.2, 0.0, 0.3),
        ),
        show_viewer=args.vis,
    )
    blob = scene.add_entity(
        morph=gs.morphs.Sphere(
            pos=(0.3, 0.0, 0.4),
            radius=0.1,
        ),
        material=IPCElastic(
            E=1.0e5,
            nu=0.45,
            rho=1000.0,
            friction_mu=0.0,
        ),
    )
    rigid_cube = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, 0.4),
            size=(0.1, 0.1, 0.1),
        ),
        material=gs.materials.Rigid(
            rho=1000.0,
            coup_friction=0.0,
        ),
        surface=gs.surfaces.Plastic(
            color=(0.8, 0.2, 0.2, 0.8),
        ),
    )
    scene.build()

    rigid_cube.set_dofs_velocity((initial_vel_x, 0.0, 0.0, 0.0, 0.0, 0.0))

    cube_mass = torch.as_tensor(rigid_cube.get_mass(), dtype=gs.tc_float, device=gs.device)
    nodes_mass = qd_to_torch(scene.sim.coupler._fem_system.nodes_info.mass)
    fem_mass = nodes_mass.sum()
    initial_momentum = float(cube_mass * initial_vel_x)

    gs.logger.info(
        f"Rigid mass: {float(cube_mass):.4f} kg, FEM mass: {float(fem_mass):.4f} kg, "
        f"initial px: {initial_momentum:.4f} kg*m/s."
    )

    n_steps = int(0.25 / dt) if "PYTEST_VERSION" not in os.environ else 10
    fem_prev = blob.get_verts_pos()
    time_hist, rigid_p_hist, fem_p_hist, total_p_hist = [], [], [], []
    max_rel_err = 0.0

    for i_step in range(n_steps):
        scene.step()
        rigid_vel = rigid_cube.get_vel()
        fem_pos = blob.get_verts_pos()
        fem_vel = (fem_pos - fem_prev) / dt
        fem_prev = fem_pos

        p_rigid = cube_mass * rigid_vel
        p_fem = (nodes_mass[:, None] * fem_vel).sum(dim=-2)
        p_total = p_rigid + p_fem

        rel_err = float(
            (p_total - torch.tensor((initial_momentum, 0.0, 0.0), dtype=gs.tc_float, device=gs.device)).norm()
            / initial_momentum
        )
        max_rel_err = max(max_rel_err, rel_err)

        time_hist.append((i_step + 1) * dt)
        rigid_p_hist.append(tensor_to_array(p_rigid))
        fem_p_hist.append(tensor_to_array(p_fem))
        total_p_hist.append(tensor_to_array(p_total))

        if (i_step + 1) % max(1, n_steps // 5) == 0:
            gs.logger.info(
                f"t={(i_step + 1) * dt:.3f}s: rigid px={float(p_rigid[0]):.4f}, "
                f"fem px={float(p_fem[0]):.4f}, total px={float(p_total[0]):.4f} (rel err={rel_err:.2e})"
            )

    gs.logger.info(f"Max relative momentum conservation error: {max_rel_err:.2e}")

    if args.plot and plt is not None and "PYTEST_VERSION" not in os.environ:
        t_arr = np.asarray(time_hist)
        rp = np.stack(rigid_p_hist, axis=0)
        fp = np.stack(fem_p_hist, axis=0)
        tp = np.stack(total_p_hist, axis=0)

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(t_arr, rp[:, 0], label="Rigid px")
        ax.plot(t_arr, fp[:, 0], label="FEM px")
        ax.plot(t_arr, tp[:, 0], "k--", label="Total px")
        ax.axhline(y=initial_momentum, color="tab:green", linestyle=":", label=f"Expected ({initial_momentum:.3f})")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Linear Momentum (kg*m/s)")
        ax.set_title("Zero-Gravity Rigid-FEM Impact Momentum Conservation")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
