import math

import pytest
import torch

import genesis as gs
from genesis.utils.mesh import create_grid
from genesis.utils.misc import qd_to_torch
from gs_ipc import IPCCloth, IPCCouplerOptions, IPCElastic

from .utils.assertions import assert_allclose


@pytest.fixture(scope="session")
def unit_cloth_grid(asset_tmp_path):
    path = asset_tmp_path / "ipc_unit_cloth_10x10.obj"
    create_grid(size=(1.0, 1.0), n_cells=(10, 10)).export(str(path))
    return str(path)


@pytest.mark.parametrize("n_envs", [0, 2])
def test_cloth_corner_drag(n_envs, show_viewer, unit_cloth_grid):
    DT = 0.01
    CLOTH_HALF = 0.25
    BOX_SIZE = 0.05
    GAP = 0.004
    THICKNESS = 0.001
    SCALE = 0.15
    FREQ = 1.0
    N_SETTLE = 25
    N_DRAG = 50

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0.0, 0.0, -9.81),
        ),
        coupler_options=IPCCouplerOptions(
            d_hat=0.005,
            kappa=1e5,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.0, -1.0, 0.4),
            camera_lookat=(-0.2, 0.0, -0.2),
        ),
        show_viewer=show_viewer,
    )
    cloth = scene.add_entity(
        morph=gs.morphs.Mesh(
            pos=(-CLOTH_HALF, 0.0, -CLOTH_HALF),
            euler=(90.0, 0.0, 0.0),
            file=unit_cloth_grid,
            scale=2.0 * CLOTH_HALF,
        ),
        material=IPCCloth(
            E=1e4,
            rho=200.0,
            friction_mu=0.8,
            thickness=THICKNESS,
            bending=None,
        ),
    )

    # Sandwich grip at the top corner near (0, 0, 0)
    boxes = [
        scene.add_entity(
            morph=gs.morphs.Box(
                pos=(-0.5 * BOX_SIZE, y_sign * (0.5 * BOX_SIZE + GAP), -0.5 * BOX_SIZE),
                size=(BOX_SIZE, BOX_SIZE, BOX_SIZE),
            ),
            material=gs.materials.Rigid(
                rho=500.0,
                coup_friction=0.8,
            ),
        )
        for y_sign in (+1.0, -1.0)
    ]

    scene.build(n_envs=n_envs)

    # Clamp the corner between the two boxes and hold orientation fixed
    for y_sign, box in zip((+1.0, -1.0), boxes):
        box.set_dofs_kp(2000.0)
        box.set_dofs_kv(200.0)
        target = box.get_dofs_position().clone()
        target[..., 1] = y_sign * (0.5 * BOX_SIZE + THICKNESS)
        box.control_dofs_position(target)

    corner_idx = int(cloth.get_verts_pos(envs_idx=0 if n_envs else None).norm(dim=-1).argmin())

    # Settle: let the cloth hang while the corner stays held in the grip
    for _ in range(N_SETTLE):
        scene.step()
    assert_allclose(cloth.get_verts_pos(verts_idx_local=corner_idx), 0.0, atol=0.01)

    # Drag the gripped corner along a smooth 3D trajectory
    for i_step in range(N_DRAG):
        theta = (2.0 * math.pi * FREQ) * (i_step * DT)
        x = SCALE / math.sqrt(2.0) * (math.cos(theta) - 1.0)
        dx = -SCALE * math.sqrt(2.0) * math.pi * FREQ * math.sin(theta)
        y = SCALE / math.sqrt(2.0) * math.sin(theta)
        dy = SCALE * math.sqrt(2.0) * math.pi * FREQ * math.cos(theta)
        z = SCALE / math.sqrt(2.0) * (math.cos(theta) - 1.0)
        dz = -SCALE * math.sqrt(2.0) * math.pi * FREQ * math.sin(theta)
        for y_sign, box in zip((+1.0, -1.0), boxes):
            box.control_dofs_position_velocity(
                (x - 0.5 * BOX_SIZE, y + y_sign * (0.5 * BOX_SIZE + THICKNESS), z - 0.5 * BOX_SIZE),
                (dx, dy, dz),
                dofs_idx_local=[0, 1, 2],
            )
        scene.step()
        assert_allclose(cloth.get_verts_pos(verts_idx_local=corner_idx), (x, y, z), atol=0.02)

    assert len(scene.sim.coupler.find_intersections()) == 0


@pytest.mark.parametrize("n_envs", [0, 2])
@pytest.mark.parametrize("E, strain_limit_multiplier", [(1e4, 0.0), (5e4, 0.0), (1e4, 10.0)])
def test_cloth_uniform_biaxial_stretching(E, strain_limit_multiplier, n_envs, show_viewer, unit_cloth_grid):
    DT = 0.01
    CLOTH_HALF = 0.25
    CLOTH_SIDE = 2.0 * CLOTH_HALF
    BOX_SIZE = 0.05
    GAP = 0.004
    THICKNESS = 0.001
    STRETCH_RATIO = 1.08

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0.0, 0.0, 0.0),
        ),
        coupler_options=IPCCouplerOptions(
            d_hat=0.005,
            kappa=max(1e5, 10.0 * E),
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0, -1.2, 0.6),
            camera_lookat=(0.0, 0.0, 0.0),
        ),
        show_viewer=show_viewer,
    )
    cloth = scene.add_entity(
        morph=gs.morphs.Mesh(
            file=unit_cloth_grid,
            scale=CLOTH_SIDE,
        ),
        material=IPCCloth(
            E=E,
            rho=200.0,
            friction_mu=0.9,
            thickness=THICKNESS,
            strain_limit_multiplier=strain_limit_multiplier,
            bending=None,
        ),
    )

    # 8 boxes: 2 per corner forming a sandwich grip above and below the sheet
    boxes = []
    signs = []
    for x_sign, y_sign in ((-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)):
        for z_sign in (+1.0, -1.0):
            boxes.append(
                scene.add_entity(
                    morph=gs.morphs.Box(
                        pos=(
                            x_sign * (CLOTH_HALF - 0.5 * BOX_SIZE),
                            y_sign * (CLOTH_HALF - 0.5 * BOX_SIZE),
                            z_sign * (0.5 * BOX_SIZE + GAP),
                        ),
                        size=(BOX_SIZE, BOX_SIZE, BOX_SIZE),
                    ),
                    material=gs.materials.Rigid(
                        rho=200.0,
                        coup_friction=0.9,
                    ),
                )
            )
            signs.append((x_sign, y_sign, z_sign))

    scene.build(n_envs=n_envs)

    # Clamp each corner sandwich onto the cloth and settle at rest
    for (_, _, z_sign), box in zip(signs, boxes):
        box.set_dofs_kp(5000.0)
        box.set_dofs_kv(500.0)
        target = box.get_dofs_position().clone()
        target[..., 2] = z_sign * (0.5 * BOX_SIZE + THICKNESS)
        box.control_dofs_position(target)

    cloth_positions_0 = cloth.get_verts_pos()
    for _ in range(15):
        scene.step()
    assert_allclose(cloth.get_verts_pos(), cloth_positions_0, atol=5e-3)

    # Pull all 4 corners radially outward to the target uniform biaxial stretch
    for (x_sign, y_sign, z_sign), box in zip(signs, boxes):
        target = box.get_dofs_position().clone()
        target[..., 0] = x_sign * (STRETCH_RATIO * CLOTH_HALF - 0.5 * BOX_SIZE)
        target[..., 1] = y_sign * (STRETCH_RATIO * CLOTH_HALF - 0.5 * BOX_SIZE)
        target[..., 2] = z_sign * (0.5 * BOX_SIZE + THICKNESS)
        box.control_dofs_position(target)

    for _ in range(60):
        scene.step()

    cloth_positions_f = cloth.get_verts_pos()
    # Sheet stays flat in the xy plane and preserves 4-fold reflection symmetry
    assert_allclose(cloth_positions_f[..., 2], 0.0, atol=5e-3)
    grid = cloth_positions_f.reshape((-1, 11, 11, 3))
    assert_allclose(grid[..., 0], -grid.flip(-3)[..., 0], atol=5e-3)
    assert_allclose(grid[..., 1], grid.flip(-3)[..., 1], atol=5e-3)
    assert_allclose(grid[..., 0], grid.flip(-2)[..., 0], atol=5e-3)
    assert_allclose(grid[..., 1], -grid.flip(-2)[..., 1], atol=5e-3)

    # Compute the effective biaxial stretch from the actual outer-edge span and compare to the analytical Baraff-Witkin
    # membrane tension: F_edge = (2 * h * L) * E * (eps + 1.5 * c_sl * eps^2), shared across 4 boxes per edge.
    actual_stretch = (cloth_positions_f[..., 0].amax(dim=-1) - cloth_positions_f[..., 0].amin(dim=-1)).mean() / (
        CLOTH_SIDE
    )
    assert actual_stretch > 1.03

    eps = actual_stretch - 1.0
    expected_force_per_box = (2.0 * THICKNESS * CLOTH_SIDE) * E * (eps + 1.5 * strain_limit_multiplier * eps**2) / 4.0

    # Sum opposing corner forces along x and y across the 4 boxes on each side of the sheet
    applied_forces = qd_to_torch(scene.rigid_solver.dyn_state.dofs.qf_applied, None, transpose=True)
    forces_x = []
    forces_y = []
    for (x_sign, y_sign, _), box in zip(signs, boxes):
        box_force = applied_forces[..., box.dof_start : box.dof_end]
        forces_x.append(x_sign * box_force[..., 0])
        forces_y.append(y_sign * box_force[..., 1])
    mean_force_x = torch.stack(forces_x).mean()
    mean_force_y = torch.stack(forces_y).mean()

    # Corner-grip stress concentration differs slightly from uniform edge traction; verify isotropy and order/scale.
    assert_allclose(mean_force_x, mean_force_y, rtol=0.05)
    assert_allclose(mean_force_x, expected_force_per_box, rtol=0.35)
    assert len(scene.sim.coupler.find_intersections()) == 0


@pytest.mark.parametrize("n_envs", [0, 2])
@pytest.mark.parametrize("E, rho", [(5e3, 200.0), (5e4, 200.0), (5e3, 600.0)])
def test_cloth_gravity_sag(E, rho, n_envs, show_viewer, unit_cloth_grid):
    DT = 0.01
    GRAVITY = 9.81
    CLOTH_SIDE = 0.4
    THICKNESS = 0.001
    SPRING_K = 2e4
    N_STEPS = 80

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0.0, 0.0, -GRAVITY),
        ),
        coupler_options=IPCCouplerOptions(
            kappa=1e4,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0, -0.9, 0.5),
            camera_lookat=(0.0, 0.0, 0.35),
        ),
        show_viewer=show_viewer,
    )
    cloth = scene.add_entity(
        morph=gs.morphs.Mesh(
            pos=(0.0, 0.0, 0.5),
            file=unit_cloth_grid,
            scale=CLOTH_SIDE,
        ),
        material=IPCCloth(
            E=E,
            rho=rho,
            thickness=THICKNESS,
            strain_limit_multiplier=0.0,
        ),
    )
    scene.build(n_envs=n_envs)

    # Pin the 4 corners with stiff vertical/horizontal springs so we can read exact corner reaction forces directly
    n_side = 11
    corners = [0, n_side - 1, (n_side - 1) * n_side, n_side * n_side - 1]
    center = (n_side // 2) * n_side + (n_side // 2)
    corner_targets = cloth.get_verts_pos()[..., corners, :].clone()
    cloth.set_vertex_constraints(
        verts_idx_local=corners,
        target_poss=corner_targets,
        is_soft_constraint=True,
        stiffness=SPRING_K,
    )

    # Verify exact vertical momentum-impulse balance over the run:
    # sum_t F_corners_z * dt - P_z(T) = M * g * T (internal elastic/bending forces cancel identically).
    nodes_mass = qd_to_torch(scene.sim.coupler._fem_system.nodes_info.mass)
    pos_prev = cloth.get_verts_pos()
    reaction_z_sum = torch.zeros(pos_prev.shape[:-2], dtype=gs.tc_float, device=gs.device)
    for _ in range(N_STEPS):
        scene.step()
        pos_cur = cloth.get_verts_pos()
        vel_z = (pos_cur[..., 2] - pos_prev[..., 2]) / DT
        pos_prev = pos_cur
        disp_z = corner_targets[..., 2] - pos_cur[..., corners, 2]
        reaction_z_sum = reaction_z_sum + (SPRING_K * disp_z).sum(dim=-1)

    momentum_z_final = (nodes_mass * vel_z).sum(dim=-1)
    effective_weight = (reaction_z_sum * DT - momentum_z_final) / (N_STEPS * DT)
    # Total analytical weight of the shell: M * g = rho * (2 * thickness) * L^2 * g
    expected_weight = rho * (2.0 * THICKNESS) * (CLOTH_SIDE**2) * GRAVITY
    assert_allclose(effective_weight, expected_weight, rtol=1e-3)

    # Verify the cloth sags strictly downward at the center and preserves the D2 symmetry of the / triangulated grid
    center_sag = 0.5 - pos_prev[..., center, 2]
    assert (center_sag > 0.002).all() and (center_sag < 0.35).all()

    grid = pos_prev.reshape((-1, n_side, n_side, 3))
    assert_allclose(grid[..., 2], grid.flip((-3, -2))[..., 2], atol=1e-6)
    assert_allclose(grid[..., 2], grid.swapaxes(-3, -2)[..., 2], atol=1e-6)
    assert len(scene.sim.coupler.find_intersections()) == 0


@pytest.mark.parametrize("n_envs", [0, 2])
def test_robot_grasp_fem(n_envs, show_viewer):
    DT = 0.01
    BOX_POS = (0.65, 0.0, 0.03)

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0.0, 0.0, -9.81),
        ),
        coupler_options=IPCCouplerOptions(
            d_hat=0.005,
            kappa=1e5,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(2.0, 1.0, 1.0),
            camera_lookat=(0.3, 0.0, 0.3),
        ),
        show_viewer=show_viewer,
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
    cube = scene.add_entity(
        morph=gs.morphs.Box(
            pos=BOX_POS,
            size=(0.05, 0.05, 0.05),
        ),
        material=gs.materials.FEM.Elastic(
            E=5.0e4,
            nu=0.45,
            rho=1000.0,
            friction_mu=0.5,
            model="stable_neohookean",
        ),
    )
    scene.build(n_envs=n_envs)

    motors_dof, fingers_dof = slice(0, 7), slice(7, 9)
    franka.set_dofs_kp([4500.0, 4500.0, 3500.0, 3500.0, 2000.0, 2000.0, 2000.0, 500.0, 500.0])

    pos_0 = cube.get_verts_pos()
    assert_allclose(pos_0.mean(dim=-2), BOX_POS, atol=1e-4)

    qpos_above = [-0.9482, 0.6910, 1.2114, -1.6619, -0.6739, 1.8685, 1.1844, 0.04, 0.04]
    franka.set_dofs_position(qpos_above)
    franka.control_dofs_position(qpos_above)

    # Lower to grasping position, close fingers, and lift the volumetric FEM cube
    stages = (
        ([-0.8757, 0.8824, 1.0523, -1.7619, -0.8831, 2.0903, 1.2924], 0.04, 50),
        ([-0.7711, 1.0502, 0.8850, -1.7182, -1.0210, 2.2350, 1.3489], 0.04, 50),
        ([-0.7711, 1.0502, 0.8850, -1.7182, -1.0210, 2.2350, 1.3489], 0.0, 15),
        ([-0.9488, 0.6916, 1.2123, -1.6627, -0.6750, 1.8683, 1.1855], 0.0, 50),
    )
    for motor_target, finger_pos, n_steps in stages:
        franka.control_dofs_position(motor_target, motors_dof)
        franka.control_dofs_position(finger_pos, fingers_dof)
        for _ in range(n_steps):
            scene.step()

    pos_f = cube.get_verts_pos()
    assert (pos_f[..., 2] - pos_0[..., 2] >= 0.2).all()
    finger_aabb = franka.get_link("right_finger").get_AABB()
    assert (pos_f[..., 2] - finger_aabb[..., None, 0, 2] > 0.0).any(dim=-1).all()
    assert len(scene.sim.coupler.find_intersections()) == 0


@pytest.mark.parametrize("n_envs", [0, 2])
def test_mixed_cloth_volumetric_rigid_collision(n_envs, show_viewer, unit_cloth_grid):
    DT = 0.01

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0.0, 0.0, -9.81),
        ),
        coupler_options=IPCCouplerOptions(
            d_hat=0.005,
            kappa=1e5,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0, -0.9, 0.4),
            camera_lookat=(0.0, 0.0, 0.12),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    # Add volumetric FEM before cloth to also validate mixed entity ordering and surface-to-node remapping
    sphere = scene.add_entity(
        morph=gs.morphs.Sphere(
            pos=(0.0, 0.0, 0.24),
            radius=0.05,
        ),
        material=IPCElastic(
            E=5e4,
            nu=0.35,
            rho=1000.0,
            friction_mu=0.3,
        ),
    )
    cloth = scene.add_entity(
        morph=gs.morphs.Mesh(
            pos=(0.0, 0.0, 0.13),
            file=unit_cloth_grid,
            scale=0.35,
        ),
        material=IPCCloth(
            E=1e4,
            rho=200.0,
            friction_mu=0.3,
            thickness=0.001,
        ),
    )
    box = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, 0.05),
            size=(0.12, 0.12, 0.08),
        ),
        material=gs.materials.Rigid(
            rho=500.0,
            coup_friction=0.3,
        ),
    )
    scene.build(n_envs=n_envs)
    for _ in range(45):
        scene.step()

    sphere_z = sphere.get_verts_pos()[..., 2]
    cloth_z = cloth.get_verts_pos()[..., 2]
    box_z = box.get_pos()[..., 2]

    assert (box_z > 0.03).all()
    assert (cloth_z > 0.0).all()
    assert (sphere_z.amin(dim=-1) > cloth_z.amin(dim=-1)).all()
    assert (sphere_z.amin(dim=-1) > box_z + 0.03).all()
    assert len(scene.sim.coupler.find_intersections()) == 0
