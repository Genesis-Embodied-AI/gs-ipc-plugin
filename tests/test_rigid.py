import math
import xml.etree.ElementTree as ET

import pytest
import torch
import trimesh

import genesis as gs
from genesis.utils.mesh import create_grid
from genesis.utils.misc import qd_to_torch
from gs_ipc import IPCCloth, IPCCouplerOptions, IPCElastic

from .utils.assertions import assert_allclose


@pytest.fixture(scope="session")
def small_cloth_mesh(asset_tmp_path):
    path = asset_tmp_path / "ipc_small_cloth_4x4.obj"
    create_grid(size=(0.2, 0.2), n_cells=(4, 4)).export(str(path))
    return str(path)


@pytest.fixture(scope="session")
def nonconvex_frame_mesh(asset_tmp_path):
    bar_x = trimesh.creation.box(extents=(0.24, 0.08, 0.08))
    bar_x.apply_translation((0.08, 0.0, 0.0))
    bar_y = trimesh.creation.box(extents=(0.08, 0.24, 0.08))
    bar_y.apply_translation((0.0, 0.08, 0.0))
    mesh = trimesh.util.concatenate([bar_x, bar_y])
    path = asset_tmp_path / "ipc_nonconvex_L.obj"
    mesh.export(str(path))
    return str(path)


def _build_two_cube_mjcf(joint_type: str, *, fixed: bool, pos, joint_range, damping):
    mjcf = ET.Element("mujoco", model=f"two_cube_{joint_type}")
    ET.SubElement(mjcf, "compiler", angle="radian")
    worldbody = ET.SubElement(mjcf, "worldbody")
    base = ET.SubElement(worldbody, "body", name="base", pos=f"{pos[0]} {pos[1]} {pos[2]}")
    if not fixed:
        ET.SubElement(base, "freejoint", name="root_free")
    ET.SubElement(base, "geom", name="base_geom", type="box", size="0.05 0.05 0.05", mass="1.0")
    moving = ET.SubElement(base, "body", name="moving", pos="0.12 0 0")
    ET.SubElement(
        moving,
        "joint",
        name="act_joint",
        type="hinge" if joint_type == "revolute" else "slide",
        axis="0 1 0" if joint_type == "revolute" else "1 0 0",
        limited="true",
        range=f"{joint_range[0]} {joint_range[1]}",
        damping=str(damping),
    )
    ET.SubElement(moving, "geom", name="moving_geom", type="box", size="0.05 0.05 0.05", mass="1.0")
    return mjcf


@pytest.fixture(scope="session")
def two_cube_revolute():
    return _build_two_cube_mjcf("revolute", fixed=True, pos=(0.0, 0.0, 0.5), joint_range=(-0.35, 0.35), damping=0.5)


@pytest.fixture(scope="session")
def two_cube_prismatic():
    return _build_two_cube_mjcf("prismatic", fixed=True, pos=(0.0, 0.0, 0.5), joint_range=(-0.12, 0.12), damping=0.5)


@pytest.fixture(scope="session")
def two_cube_free():
    return _build_two_cube_mjcf("revolute", fixed=False, pos=(0.0, 0.0, 0.0), joint_range=(-0.5, 0.5), damping=1.0)


@pytest.fixture(scope="session")
def floating_quadruped():
    mjcf = ET.Element("mujoco", model="floating_quadruped")
    ET.SubElement(mjcf, "compiler", angle="radian")
    worldbody = ET.SubElement(mjcf, "worldbody")
    trunk = ET.SubElement(worldbody, "body", name="trunk", pos="0 0 0.6")
    ET.SubElement(trunk, "freejoint", name="trunk_free")
    ET.SubElement(trunk, "geom", type="box", size="0.16 0.08 0.05", mass="4.0")
    for leg_name, x_sign, y_sign in (("fl", 1, 1), ("fr", 1, -1), ("rl", -1, 1), ("rr", -1, -1)):
        hip = ET.SubElement(trunk, "body", name=f"{leg_name}_hip", pos=f"{0.14 * x_sign} {0.09 * y_sign} 0")
        ET.SubElement(
            hip,
            "joint",
            name=f"{leg_name}_hip_joint",
            type="hinge",
            axis="0 1 0",
            limited="true",
            range="-0.8 0.8",
            damping="0.5",
        )
        ET.SubElement(hip, "geom", type="box", size="0.02 0.02 0.08", pos="0 0 -0.08", mass="0.4")
        calf = ET.SubElement(hip, "body", name=f"{leg_name}_calf", pos="0 0 -0.16")
        ET.SubElement(
            calf,
            "joint",
            name=f"{leg_name}_knee_joint",
            type="hinge",
            axis="0 1 0",
            limited="true",
            range="-1.2 1.2",
            damping="0.5",
        )
        ET.SubElement(calf, "geom", type="box", size="0.015 0.015 0.08", pos="0 0 -0.08", mass="0.3")
    return mjcf


@pytest.fixture(scope="session")
def nonconvex_articulation(nonconvex_frame_mesh):
    robot = ET.Element("robot", name="nonconvex_robot")
    for link_name, mass in (("link_a", "1.5"), ("link_b", "1.0")):
        link = ET.SubElement(robot, "link", name=link_name)
        inertial = ET.SubElement(link, "inertial")
        ET.SubElement(inertial, "mass", value=mass)
        ET.SubElement(inertial, "inertia", ixx="0.01", ixy="0", ixz="0", iyy="0.01", iyz="0", izz="0.01")
        for tag in ("visual", "collision"):
            elem = ET.SubElement(link, tag)
            geom = ET.SubElement(elem, "geometry")
            ET.SubElement(geom, "mesh", filename=nonconvex_frame_mesh)
    joint = ET.SubElement(robot, "joint", name="hinge_ab", type="revolute")
    ET.SubElement(joint, "parent", link="link_a")
    ET.SubElement(joint, "child", link="link_b")
    ET.SubElement(joint, "origin", xyz="0.22 0 0", rpy="0 0 0")
    ET.SubElement(joint, "axis", xyz="0 1 0")
    ET.SubElement(joint, "limit", lower="-0.8", upper="0.8", effort="50", velocity="10")
    ET.SubElement(joint, "dynamics", damping="0.5")
    return robot


@pytest.mark.parametrize("n_envs, n_substeps", [(0, 1), (2, 1), (0, 2), (2, 2)])
def test_objects_freefall(n_envs, n_substeps, show_viewer, small_cloth_mesh):
    DT = 0.002
    GRAVITY = (0.0, 0.0, -9.81)
    NUM_SUBSTEPS = 20

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT * n_substeps,
            gravity=GRAVITY,
        ),
        rigid_options=gs.options.RigidOptions(
            dt=DT,
        ),
        fem_options=gs.options.FEMOptions(
            dt=DT,
        ),
        coupler_options=IPCCouplerOptions(
            kappa=1e4,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0, -2.5, 1.5),
            camera_lookat=(0.0, 0.0, 1.0),
        ),
        show_viewer=show_viewer,
    )
    cloth = scene.add_entity(
        morph=gs.morphs.Mesh(
            pos=(0.0, 0.0, 1.5),
            file=small_cloth_mesh,
        ),
        material=IPCCloth(
            E=1e5,
            rho=200.0,
            thickness=0.001,
        ),
    )
    box = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.5, 0.0, 1.0),
            size=(0.2, 0.2, 0.2),
        ),
        material=gs.materials.Rigid(
            rho=500.0,
        ),
    )
    sphere = scene.add_entity(
        morph=gs.morphs.Sphere(
            pos=(-0.5, 0.0, 1.2),
            radius=0.06,
        ),
        material=gs.materials.FEM.Elastic(
            E=1.0e5,
            nu=0.3,
            rho=1000.0,
            model="stable_neohookean",
        ),
    )
    scene.build(n_envs=n_envs)
    assert scene.sim.substeps == n_substeps

    cloth_p0 = cloth.get_verts_pos()
    box_p0 = box.get_pos()
    sphere_p0 = sphere.get_verts_pos()

    for _ in range(NUM_SUBSTEPS // n_substeps):
        scene.step()

    gravity_t = torch.tensor(GRAVITY, dtype=gs.tc_float, device=gs.device)
    expected_disp = 0.5 * gravity_t * NUM_SUBSTEPS * (NUM_SUBSTEPS + 1) * DT**2
    expected_vel = gravity_t * NUM_SUBSTEPS * DT

    assert_allclose(box.get_pos() - box_p0, expected_disp, atol=1e-6)
    assert_allclose(box.get_vel(), expected_vel, atol=1e-5)
    assert_allclose(cloth.get_verts_pos() - cloth_p0, expected_disp, atol=1e-6)
    assert_allclose(sphere.get_verts_pos() - sphere_p0, expected_disp, atol=1e-6)


@pytest.mark.parametrize("n_envs", [0, 2])
@pytest.mark.parametrize("fem_kind", ["cloth", "elastic"])
def test_ground_clearance_and_sliding(n_envs, fem_kind, show_viewer, small_cloth_mesh):
    DT = 0.01
    THICKNESS = 0.001
    min_clearance = THICKNESS if fem_kind == "cloth" else 0.0

    # Part 1: vertical equilibrium clearance increases monotonically with contact_resistance
    scene_clear = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0.0, 0.0, -9.81),
        ),
        coupler_options=IPCCouplerOptions(
            d_hat=0.01,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.6, -0.8, 0.3),
            camera_lookat=(0.0, 0.0, 0.05),
        ),
        show_viewer=show_viewer,
    )
    scene_clear.add_entity(
        gs.morphs.Plane(),
    )
    if fem_kind == "cloth":
        bodies_clear = [
            scene_clear.add_entity(
                morph=gs.morphs.Mesh(
                    pos=(0.0, y, 0.015),
                    file=small_cloth_mesh,
                ),
                material=IPCCloth(
                    rho=200.0,
                    friction_mu=0.0,
                    contact_resistance=resistance,
                    thickness=THICKNESS,
                ),
            )
            for y, resistance in ((-0.4, 1e2), (0.0, 1e4), (0.4, 1e6))
        ]
    else:
        bodies_clear = [
            scene_clear.add_entity(
                morph=gs.morphs.Box(
                    pos=(0.0, y, 0.04),
                    size=(0.05, 0.05, 0.05),
                ),
                material=IPCElastic(
                    E=5e4,
                    nu=0.35,
                    rho=1000.0,
                    friction_mu=0.0,
                    contact_resistance=resistance,
                ),
            )
            for y, resistance in ((-0.3, 1e3), (0.0, 1e5), (0.3, 1e7))
        ]
    scene_clear.build(n_envs=n_envs)
    for _ in range(40):
        scene_clear.step()

    clearances = torch.stack([body.get_verts_pos()[..., 2].amin(dim=-1) for body in bodies_clear], dim=-1)
    assert (clearances > min_clearance).all()
    assert (torch.diff(clearances, dim=-1) > 1e-4).all()

    # Part 2: tilted-gravity sliding distance strictly decreases as friction_mu increases
    scene_slide = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(4.0, 0.0, -10.0),
        ),
        coupler_options=IPCCouplerOptions(
            d_hat=0.005,
            kappa=1e4 if fem_kind == "cloth" else 1e5,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.8, -1.2, 0.4),
            camera_lookat=(0.4, 0.0, 0.05),
        ),
        show_viewer=show_viewer,
    )
    scene_slide.add_entity(
        gs.morphs.Plane(),
    )
    if fem_kind == "cloth":
        bodies_slide = [
            scene_slide.add_entity(
                morph=gs.morphs.Mesh(
                    pos=(0.0, y, 0.006),
                    file=small_cloth_mesh,
                ),
                material=IPCCloth(
                    rho=200.0,
                    friction_mu=mu,
                    thickness=THICKNESS,
                ),
            )
            for y, mu in ((-0.4, 0.0), (0.0, 0.2), (0.4, 0.6))
        ]
    else:
        bodies_slide = [
            scene_slide.add_entity(
                morph=gs.morphs.Box(
                    pos=(0.0, y, 0.035),
                    size=(0.05, 0.05, 0.05),
                ),
                material=IPCElastic(
                    E=5e4,
                    nu=0.35,
                    rho=1000.0,
                    friction_mu=mu,
                ),
            )
            for y, mu in ((-0.3, 0.0), (0.0, 0.2), (0.3, 0.6))
        ]
    scene_slide.build(n_envs=n_envs)
    for _ in range(40):
        scene_slide.step()

    final_x = torch.stack([body.get_verts_pos()[..., 0].mean(dim=-1) for body in bodies_slide], dim=-1)
    final_z = torch.stack([body.get_verts_pos()[..., 2].amin(dim=-1) for body in bodies_slide], dim=-1)
    assert (final_z > min_clearance).all()
    # Lower friction slides strictly farther along +x; normal clearance stays friction-independent
    assert (torch.diff(final_x.flip(-1), dim=-1) > 0.05).all()
    assert_allclose(torch.diff(final_z, dim=-1), 0.0, atol=5e-4)


@pytest.mark.parametrize("n_envs", [0, 2])
@pytest.mark.parametrize("fem_kind", ["cloth", "elastic"])
def test_momentum_conservation(n_envs, fem_kind, show_viewer, small_cloth_mesh):
    DT = 0.005
    VELOCITY = (2.0, 0.0, 0.0)
    N_STEPS = 45

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0.0, 0.0, 0.0),
        ),
        coupler_options=IPCCouplerOptions(
            d_hat=0.005,
            kappa=1e5,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.2, -0.8, 0.4),
            camera_lookat=(0.15, 0.0, 0.3),
        ),
        show_viewer=show_viewer,
    )
    if fem_kind == "cloth":
        fem = scene.add_entity(
            morph=gs.morphs.Mesh(
                pos=(0.15, 0.0, 0.3),
                euler=(0.0, 90.0, 0.0),
                file=small_cloth_mesh,
            ),
            material=IPCCloth(
                E=1e5,
                rho=500.0,
                friction_mu=0.0,
                thickness=0.002,
                bending="hinge",
            ),
        )
    else:
        fem = scene.add_entity(
            morph=gs.morphs.Sphere(
                pos=(0.15, 0.0, 0.3),
                radius=0.05,
            ),
            material=IPCElastic(
                E=1e5,
                nu=0.3,
                rho=500.0,
                friction_mu=0.0,
            ),
        )
    # Rigid box launched along +x toward the center of the FEM body
    box = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, 0.3),
            size=(0.08, 0.08, 0.08),
        ),
        material=gs.materials.Rigid(
            rho=500.0,
            coup_friction=0.0,
        ),
    )
    scene.build(n_envs=n_envs)
    box.set_dofs_velocity((*VELOCITY, 0.0, 0.0, 0.0))

    box_mass = torch.as_tensor(box.get_mass(), dtype=gs.tc_float, device=gs.device)
    nodes_mass = qd_to_torch(scene.sim.coupler._fem_system.nodes_info.mass)
    velocity_t = torch.tensor(VELOCITY, dtype=gs.tc_float, device=gs.device)
    momentum_0 = box_mass[..., None] * velocity_t

    fem_prev = fem.get_verts_pos()
    total_momentum_history = []
    for _ in range(N_STEPS):
        scene.step()
        box_vel = box.get_vel()
        fem_pos = fem.get_verts_pos()
        fem_vel = (fem_pos - fem_prev) / DT
        fem_prev = fem_pos

        p_rigid = box_mass[..., None] * box_vel
        p_fem = (nodes_mass[:, None] * fem_vel).sum(dim=-2)
        total_momentum_history.append(p_rigid + p_fem)

    # Impact transferred positive x momentum to the FEM body without penetration, conserving total linear momentum
    assert (fem_prev[..., 0].mean(dim=-1) > 0.16).all()
    assert (box.get_vel()[..., 0] < VELOCITY[0] - 0.02).all()
    assert_allclose(total_momentum_history, momentum_0, atol=2e-3)
    assert len(scene.sim.coupler.find_intersections()) == 0


@pytest.mark.parametrize("n_envs", [0, 2])
@pytest.mark.parametrize("model_name", ["floating_quadruped"])
def test_rigid_vs_ipc_parity(n_envs, show_viewer, small_cloth_mesh, xml_path):
    DT = 0.005
    N_STEPS = 30

    def _run(use_ipc: bool):
        scene = gs.Scene(
            sim_options=gs.options.SimOptions(
                dt=DT,
                gravity=(0.0, 0.0, 0.0),
            ),
            rigid_options=gs.options.RigidOptions(
                enable_collision=False,
            ),
            coupler_options=IPCCouplerOptions(kappa=1e4) if use_ipc else gs.options.LegacyCouplerOptions(),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(0.8, -1.0, 0.8),
                camera_lookat=(0.0, 0.0, 0.5),
            ),
            show_viewer=show_viewer,
        )
        robot = scene.add_entity(
            gs.morphs.MJCF(
                file=xml_path,
            ),
        )
        if use_ipc:
            # Isolated witness cloth far from the robot activates the rigid-coupling stage
            scene.add_entity(
                morph=gs.morphs.Mesh(
                    pos=(5.0, 5.0, 2.0),
                    file=small_cloth_mesh,
                ),
                material=IPCCloth(),
            )
        scene.build(n_envs=n_envs)

        act_dofs = list(range(6, robot.n_dofs))
        robot.set_dofs_kp([40.0] * len(act_dofs), dofs_idx_local=act_dofs)
        robot.set_dofs_kv([4.0] * len(act_dofs), dofs_idx_local=act_dofs)

        gen = torch.Generator().manual_seed(42)
        phases = torch.empty(len(act_dofs), dtype=gs.tc_float).uniform_(0.0, 2.0 * math.pi, generator=gen).to(gs.device)
        freqs = torch.empty(len(act_dofs), dtype=gs.tc_float).uniform_(1.0, 3.0, generator=gen).to(gs.device)
        amps = torch.empty(len(act_dofs), dtype=gs.tc_float).uniform_(0.2, 0.5, generator=gen).to(gs.device)

        traces = {
            key: []
            for key in (
                "qpos",
                "dofs_vel",
                "dofs_acc",
                "links_pos",
                "links_quat",
                "links_vel",
                "links_ang",
                "links_acc",
            )
        }
        for i_step in range(N_STEPS):
            t = i_step * DT
            target = amps * torch.sin(2.0 * math.pi * freqs * t + phases)
            robot.control_dofs_position(target, dofs_idx_local=act_dofs)
            scene.step()
            traces["qpos"].append(robot.get_qpos())
            traces["dofs_vel"].append(robot.get_dofs_velocity())
            traces["dofs_acc"].append(scene.rigid_solver.get_dofs_acc())
            traces["links_pos"].append(robot.get_links_pos())
            traces["links_quat"].append(robot.get_links_quat())
            traces["links_vel"].append(robot.get_links_vel())
            traces["links_ang"].append(robot.get_links_ang())
            traces["links_acc"].append(robot.get_links_acc())
        return {k: torch.stack(v, dim=0) for k, v in traces.items()}

    ref = _run(use_ipc=False)
    ipc = _run(use_ipc=True)

    # Active IPCCoupler delegates uncontacted rigid dynamics to RigidSolver through RigidSolverAdapter
    for key in ("qpos", "dofs_vel", "links_pos", "links_quat", "links_vel", "links_ang"):
        assert_allclose(ipc[key], ref[key], atol=1e-4)
    assert_allclose(ipc["dofs_acc"], ref["dofs_acc"], atol=5e-3)
    assert_allclose(ipc["links_acc"], ref["links_acc"], atol=5e-3)


@pytest.mark.parametrize("n_envs", [0, 2])
@pytest.mark.parametrize("model_name", ["two_cube_revolute", "two_cube_prismatic"])
def test_single_joint_tracking_and_bounds(n_envs, model_name, show_viewer, small_cloth_mesh, xml_path):
    DT = 0.01
    FREQ = 1.0
    is_revolute = model_name == "two_cube_revolute"
    SCALE = 0.25 if is_revolute else 0.08

    # Part 1: sinusoidal PD tracking under gravity with active IPCCoupler
    scene_track = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0.0, 0.0, -9.81),
        ),
        coupler_options=IPCCouplerOptions(
            kappa=1e4,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.1, -0.8, 0.6),
            camera_lookat=(0.05, 0.0, 0.5),
        ),
        show_viewer=show_viewer,
    )
    scene_track.add_entity(
        gs.morphs.Plane(),
    )
    robot_track = scene_track.add_entity(
        gs.morphs.MJCF(
            file=xml_path,
        ),
    )
    scene_track.add_entity(
        morph=gs.morphs.Mesh(
            pos=(5.0, 5.0, 2.0),
            file=small_cloth_mesh,
        ),
        material=IPCCloth(),
    )
    scene_track.build(n_envs=n_envs)

    limit = float(robot_track.get_dofs_limit()[1][0])
    robot_track.set_dofs_kp(500.0)
    robot_track.set_dofs_kv(50.0)

    cur_hist, tgt_hist = [], []
    for i_step in range(int(1.0 / (DT * FREQ))):
        t = i_step * DT
        target_pos = SCALE * math.sin(2.0 * math.pi * FREQ * t)
        target_vel = SCALE * (2.0 * math.pi * FREQ) * math.cos(2.0 * math.pi * FREQ * t)
        robot_track.control_dofs_position_velocity(target_pos, target_vel)
        scene_track.step()
        cur_hist.append(robot_track.get_dofs_position()[..., 0])
        tgt_hist.append(target_pos)
    assert_allclose(torch.stack(cur_hist, dim=-1), tgt_hist, atol=0.02)

    # Part 2: zero-gravity bang-bang velocity command driving into both joint bounds vs standalone RigidSolver
    def _run_bang_bang(use_ipc: bool):
        scene = gs.Scene(
            sim_options=gs.options.SimOptions(
                dt=DT,
                gravity=(0.0, 0.0, 0.0),
            ),
            rigid_options=gs.options.RigidOptions(
                enable_collision=False,
            ),
            coupler_options=IPCCouplerOptions(kappa=1e4) if use_ipc else gs.options.LegacyCouplerOptions(),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(0.1, -0.8, 0.6),
                camera_lookat=(0.05, 0.0, 0.5),
            ),
            show_viewer=show_viewer,
        )
        robot = scene.add_entity(
            gs.morphs.MJCF(
                file=xml_path,
            ),
        )
        if use_ipc:
            scene.add_entity(
                morph=gs.morphs.Mesh(
                    pos=(5.0, 5.0, 2.0),
                    file=small_cloth_mesh,
                ),
                material=IPCCloth(),
            )
        scene.build(n_envs=n_envs)
        robot.set_dofs_kv(5.0 if is_revolute else 40.0)

        cmd = 3.0 if is_revolute else 1.0
        q_hist = []
        for i_step in range(60):
            robot.control_dofs_velocity(cmd if i_step < 30 else -cmd)
            scene.step()
            q_hist.append(robot.get_dofs_position()[..., 0])
        return torch.stack(q_hist, dim=-1)

    q_ref = _run_bang_bang(use_ipc=False)
    q_ipc = _run_bang_bang(use_ipc=True)

    # Joint hits both limits without exceeding them and matches standalone RigidSolver
    assert (q_ipc.amax(dim=-1) > 0.85 * limit).all()
    assert (q_ipc.amin(dim=-1) < -0.85 * limit).all()
    assert (q_ipc.abs() <= limit + 2e-2).all()
    assert_allclose(q_ipc, q_ref, atol=5e-4)


@pytest.mark.parametrize("n_envs", [0, 2])
@pytest.mark.parametrize("model_name", ["two_cube_free"])
def test_collision_delegation_stacked_articulations(n_envs, show_viewer, small_cloth_mesh, xml_path):
    DT = 0.01
    N_STEPS = 40

    def _run(use_ipc: bool):
        scene = gs.Scene(
            sim_options=gs.options.SimOptions(
                dt=DT,
                gravity=(0.0, 0.0, -9.81),
            ),
            coupler_options=IPCCouplerOptions(kappa=1e4) if use_ipc else gs.options.LegacyCouplerOptions(),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(0.5, -0.8, 0.4),
                camera_lookat=(0.05, 0.0, 0.15),
            ),
            show_viewer=show_viewer,
        )
        scene.add_entity(
            gs.morphs.Plane(),
        )
        # Three two-cube revolute articulations stacked vertically with permuted order/orientations to flip contact pairs
        robots = [
            scene.add_entity(
                gs.morphs.MJCF(
                    pos=(0.0, 0.0, z),
                    euler=euler,
                    file=xml_path,
                ),
            )
            for z, euler in ((0.06, (0.0, 0.0, 0.0)), (0.18, (0.0, 0.0, 180.0)), (0.30, (0.0, 0.0, 90.0)))
        ]
        if use_ipc:
            scene.add_entity(
                morph=gs.morphs.Mesh(
                    pos=(5.0, 5.0, 2.0),
                    file=small_cloth_mesh,
                ),
                material=IPCCloth(),
            )
        scene.build(n_envs=n_envs)
        for _ in range(N_STEPS):
            scene.step()
        return [robot.get_links_pos() for robot in robots]

    ref_pos = _run(use_ipc=False)
    ipc_pos = _run(use_ipc=True)

    for p_ipc, p_ref in zip(ipc_pos, ref_pos):
        assert (p_ipc[..., 2] > 0.03).all()
        assert_allclose(p_ipc, p_ref, atol=1e-2)


@pytest.mark.parametrize("n_envs", [0, 2])
@pytest.mark.parametrize("model_name", ["nonconvex_articulation"])
def test_nonconvex_mesh_contact_parity(n_envs, show_viewer, small_cloth_mesh, xml_path):
    DT = 0.01
    N_STEPS = 35

    def _run(use_ipc: bool):
        scene = gs.Scene(
            sim_options=gs.options.SimOptions(
                dt=DT,
                gravity=(0.0, 0.0, -9.81),
            ),
            coupler_options=IPCCouplerOptions(kappa=1e4) if use_ipc else gs.options.LegacyCouplerOptions(),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(0.5, -0.8, 0.4),
                camera_lookat=(0.1, 0.0, 0.1),
            ),
            show_viewer=show_viewer,
        )
        scene.add_entity(
            gs.morphs.Plane(),
        )
        robot = scene.add_entity(
            gs.morphs.URDF(
                pos=(0.0, 0.0, 0.14),
                euler=(15.0, -10.0, 0.0),
                file=xml_path,
                convexify=False,
            ),
        )
        if use_ipc:
            scene.add_entity(
                morph=gs.morphs.Mesh(
                    pos=(5.0, 5.0, 2.0),
                    file=small_cloth_mesh,
                ),
                material=IPCCloth(),
            )
        scene.build(n_envs=n_envs)
        for _ in range(N_STEPS):
            scene.step()
        return robot.get_links_pos(), robot.get_links_quat()

    ref_pos, ref_quat = _run(use_ipc=False)
    ipc_pos, ipc_quat = _run(use_ipc=True)

    assert (ipc_pos[..., 2] > 0.02).all()
    assert_allclose(ipc_pos, ref_pos, atol=5e-3)
    assert_allclose(ipc_quat, ref_quat, atol=1e-2)
