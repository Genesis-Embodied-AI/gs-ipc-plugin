"""Grasp and lift a deformable volumetric tetrahedral FEM cube using a Franka Panda robot."""

import argparse
import os

import genesis as gs
from gs_ipc import IPCCouplerOptions, IPCElastic


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--vis", action="store_true", help="Show the interactive viewer")
    parser.add_argument("-g", "--gpu", action="store_true", help="Run on GPU instead of CPU")
    args = parser.parse_args()

    gs.init(backend=gs.gpu if args.gpu else gs.cpu, precision="64", logging_level="info")

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.01,
        ),
        coupler_options=IPCCouplerOptions(
            d_hat=0.005,
            kappa=1e5,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(2.0, 1.0, 1.0),
            camera_lookat=(0.3, 0.0, 0.3),
        ),
        show_viewer=args.vis,
    )
    scene.add_entity(
        morph=gs.morphs.Plane(),
        material=gs.materials.Rigid(
            coup_friction=0.8,
        ),
    )
    franka = scene.add_entity(
        morph=gs.morphs.MJCF(
            file="xml/franka_emika_panda/panda_non_overlap.xml",
        ),
        material=gs.materials.Rigid(
            coup_friction=0.8,
        ),
    )
    scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.65, 0.0, 0.03),
            size=(0.05, 0.05, 0.05),
        ),
        material=IPCElastic(
            E=5.0e4,
            nu=0.45,
            rho=1000.0,
            friction_mu=0.5,
        ),
        surface=gs.surfaces.Plastic(
            color=(0.2, 0.8, 0.2, 0.8),
        ),
    )
    scene.build()

    motors_dof, fingers_dof = slice(0, 7), slice(7, 9)
    end_effector = franka.get_link("hand")

    franka.set_dofs_kp([4500.0, 4500.0, 3500.0, 3500.0, 2000.0, 2000.0, 2000.0, 500.0, 500.0])
    franka.set_dofs_kv([100.0, 100.0], fingers_dof)

    is_pytest = "PYTEST_VERSION" in os.environ
    stages = (
        ([0.65, 0.0, 0.4], 0.04, 150),
        ([0.65, 0.0, 0.25], 0.04, 80),
        ([0.65, 0.0, 0.135], 0.04, 50),
        ([0.65, 0.0, 0.135], 0.0, 15),
        ([0.65, 0.0, 0.35], 0.0, 60),
    )
    qpos_start = franka.inverse_kinematics(link=end_effector, pos=[0.65, 0.0, 0.4], quat=[0.0, 1.0, 0.0, 0.0])
    franka.set_dofs_position(qpos_start)
    franka.control_dofs_position(qpos_start)

    for target_pos, finger_pos, n_steps in stages:
        qpos = franka.inverse_kinematics(link=end_effector, pos=target_pos, quat=[0.0, 1.0, 0.0, 0.0])
        franka.control_dofs_position(qpos[motors_dof], dofs_idx_local=motors_dof)
        franka.control_dofs_position(finger_pos, dofs_idx_local=fingers_dof)
        for _ in range(1 if is_pytest else n_steps):
            scene.step()


if __name__ == "__main__":
    main()
