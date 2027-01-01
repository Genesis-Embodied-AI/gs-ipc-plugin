"""Interactive keyboard teleoperation of a Franka Panda robot manipulating two cloth sheets over rigid cubes.

Keyboard Controls:
    Up / Down       - Move Forward / Backward
    Left / Right    - Move Left / Right
    k / j           - Move Up / Down
    n / m           - Yaw Left / Right
    u / o           - Pitch Up / Down
    l / ;           - Roll Left / Right
    \\               - Reset Target Pose
    Space           - Hold to close gripper, release to open
    Esc             - Quit
"""

import argparse
import os
import tempfile

import numpy as np

import genesis as gs
import genesis.utils.geom as gu
from genesis.utils.mesh import create_grid
from genesis.vis.keybindings import Key, KeyAction, Keybind
from gs_ipc import IPCCloth, IPCCouplerOptions

DELTA_POS = 0.003
DELTA_ROT = 0.02


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-g", "--gpu", action="store_true", help="Run on GPU instead of CPU")
    args = parser.parse_args()

    gs.init(backend=gs.gpu if args.gpu else gs.cpu, precision="64", logging_level="info")

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=0.02,
        ),
        coupler_options=IPCCouplerOptions(
            d_hat=0.002,
            kappa=1e5,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(2.0, -1.0, 1.5),
            camera_lookat=(0.5, 0.0, 0.2),
            camera_fov=40,
        ),
        show_viewer=True,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    franka = scene.add_entity(
        morph=gs.morphs.MJCF(
            pos=(0.0, 0.0, 0.005),
            file="xml/franka_emika_panda/panda_non_overlap.xml",
        ),
        material=gs.materials.Rigid(
            coup_friction=0.8,
        ),
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        cloth_file = os.path.join(tmpdir, "grid20x20.obj")
        create_grid(size=(1.0, 1.0), n_cells=(20, 20)).export(cloth_file)

        for scale, z, color in (
            (0.5, 0.10, (0.3, 0.1, 0.8, 1.0)),
            (0.3, 0.14, (0.3, 0.5, 0.8, 1.0)),
        ):
            scene.add_entity(
                morph=gs.morphs.Mesh(
                    pos=(0.5, 0.0, z),
                    euler=(90.0, 0.0, 0.0),
                    file=cloth_file,
                    scale=scale,
                ),
                material=IPCCloth(
                    E=6e4,
                    nu=0.49,
                    rho=200.0,
                    friction_mu=0.5,
                    thickness=0.001,
                    bending="hinge",
                ),
                surface=gs.surfaces.Plastic(
                    color=color,
                ),
            )

        # 16 fixed rigid cubes uniformly distributed under the cloth (4x4 grid)
        cube_size = 0.05
        cube_height = 0.02501
        grid_spacing = 0.15
        for i in range(4):
            for j in range(4):
                x = (i + 1.7) * grid_spacing
                y = (j - 1.5) * grid_spacing
                scene.add_entity(
                    morph=gs.morphs.Box(
                        pos=(x, y, cube_height),
                        fixed=True,
                        size=(cube_size, cube_size, cube_size),
                    ),
                    material=gs.materials.Rigid(
                        rho=500.0,
                        coup_friction=0.5,
                    ),
                    surface=gs.surfaces.Plastic(
                        color=(0.8, 0.3, 0.2, 0.8),
                    ),
                )

        motor_dofs_idx = slice(0, 7)
        finger_dofs_idx = slice(7, 9)
        ee_link = franka.get_link("hand")

        target_init_pos = np.array([0.5, 0.0, 0.6], dtype=gs.np_float)
        target_init_quat = gu.xyz_to_quat(np.array([0.0, 180.0, 0.0], dtype=gs.np_float), degrees=True)
        target_pos, target_quat = target_init_pos.copy(), target_init_quat.copy()

        scene.build()

    franka.set_dofs_kp(500.0, dofs_idx_local=finger_dofs_idx)
    franka.set_dofs_kv(50.0, dofs_idx_local=finger_dofs_idx)

    qpos = (2.2116, -1.5328, -0.7347, -1.7235, -1.3377, 0.7519, -1.4410, 0.04, 0.04)
    franka.set_qpos(qpos)
    franka.control_dofs_position(qpos)

    if scene.viewer is None:
        gs.logger.warning("Viewer is not active. Keyboard input requires the Genesis viewer.")
        return

    target_ik = scene.draw_debug_frame(
        T=gu.trans_quat_to_T(target_pos, target_quat),
        axis_length=0.15,
        origin_size=0.01,
        axis_radius=0.007,
    )
    scene.viewer.update(force=True)

    gripper_close = np.array(False, dtype=gs.np_bool)
    is_running = True

    def move(dpos_xyz: tuple[float, float, float]):
        target_pos[:] += dpos_xyz

    def rotate(axis_idx: int, delta: float):
        delta_xyz = np.zeros(3, dtype=gs.np_float)
        delta_xyz[axis_idx] = delta
        delta_quat = gu.xyz_to_quat(delta_xyz)
        target_quat[:] = gu.transform_quat_by_quat(target_quat, delta_quat)

    def reset_scene():
        target_pos[:], target_quat[:] = target_init_pos, target_init_quat
        pose = gu.trans_quat_to_T(target_pos, target_quat)
        scene.update_debug_objects((target_ik,), (pose,))
        ik_qpos = franka.inverse_kinematics(
            link=ee_link, pos=target_pos, quat=target_quat, dofs_idx_local=motor_dofs_idx
        )
        franka.control_dofs_position(ik_qpos[motor_dofs_idx], dofs_idx_local=motor_dofs_idx)

    def set_gripper(close: bool):
        gripper_close[()] = close

    def stop():
        nonlocal is_running
        is_running = False

    scene.viewer.register_keybinds(
        Keybind("move_forward", Key.UP, KeyAction.HOLD, callback=move, args=((-DELTA_POS, 0, 0),)),
        Keybind("move_back", Key.DOWN, KeyAction.HOLD, callback=move, args=((DELTA_POS, 0, 0),)),
        Keybind("move_left", Key.LEFT, KeyAction.HOLD, callback=move, args=((0, -DELTA_POS, 0),)),
        Keybind("move_right", Key.RIGHT, KeyAction.HOLD, callback=move, args=((0, DELTA_POS, 0),)),
        Keybind("move_up", Key.K, KeyAction.HOLD, callback=move, args=((0, 0, DELTA_POS),)),
        Keybind("move_down", Key.J, KeyAction.HOLD, callback=move, args=((0, 0, -DELTA_POS),)),
        Keybind("yaw_left", Key.N, KeyAction.HOLD, callback=rotate, args=(2, DELTA_ROT)),
        Keybind("yaw_right", Key.M, KeyAction.HOLD, callback=rotate, args=(2, -DELTA_ROT)),
        Keybind("pitch_up", Key.U, KeyAction.HOLD, callback=rotate, args=(1, DELTA_ROT)),
        Keybind("pitch_down", Key.O, KeyAction.HOLD, callback=rotate, args=(1, -DELTA_ROT)),
        Keybind("roll_left", Key.L, KeyAction.HOLD, callback=rotate, args=(0, DELTA_ROT)),
        Keybind("roll_right", Key.SEMICOLON, KeyAction.HOLD, callback=rotate, args=(0, -DELTA_ROT)),
        Keybind("reset_scene", Key.BACKSLASH, KeyAction.RELEASE, callback=reset_scene),
        Keybind("close_gripper", Key.SPACE, KeyAction.PRESS, callback=set_gripper, args=(True,)),
        Keybind("open_gripper", Key.SPACE, KeyAction.RELEASE, callback=set_gripper, args=(False,)),
        Keybind("quit", Key.ESCAPE, KeyAction.RELEASE, callback=stop),
        overwrite=True,
    )

    try:
        while is_running and scene.viewer.is_alive():
            pose = gu.trans_quat_to_T(target_pos, target_quat)
            scene.update_debug_objects((target_ik,), (pose,))

            ik_qpos = franka.inverse_kinematics(
                link=ee_link, pos=target_pos, quat=target_quat, dofs_idx_local=motor_dofs_idx
            )
            franka.control_dofs_position(ik_qpos[motor_dofs_idx], motor_dofs_idx)

            franka.control_dofs_position(-0.03 if gripper_close[()] else 0.04, dofs_idx_local=finger_dofs_idx)
            scene.step()

            if "PYTEST_VERSION" in os.environ:
                break
    except KeyboardInterrupt:
        gs.logger.info("Simulation interrupted, exiting.")
    finally:
        gs.logger.info("Simulation finished.")


if __name__ == "__main__":
    main()
