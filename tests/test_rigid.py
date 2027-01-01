import math
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import trimesh

import genesis as gs
from genesis.utils.misc import qd_to_numpy, tensor_to_array
from gs_ipc import IPCCloth, IPCElastic, IPCCouplerOptions
from genesis.utils.mesh import create_grid

from .utils.assertions import assert_allclose


@pytest.fixture(scope="session")
def small_cloth_mesh(asset_tmp_path):
    """Small 0.2 m x 0.2 m cloth mesh (4 x 4 cells) used as a witness or test cloth."""
    path = asset_tmp_path / "ipc_small_cloth_4x4.obj"
    create_grid(size=(0.2, 0.2), n_cells=(4, 4)).export(str(path))
    return str(path)


@pytest.fixture(scope="session")
def nonconvex_frame_mesh(asset_tmp_path):
    """Non-convex L-shaped mesh built from two welded boxes (strictly non-convex inner corner)."""
    bar_x = trimesh.creation.box(extents=(0.24, 0.08, 0.08))
    bar_x.apply_translation((0.08, 0.0, 0.0))
    bar_y = trimesh.creation.box(extents=(0.08, 0.24, 0.08))
    bar_y.apply_translation((0.0, 0.08, 0.0))
    mesh = trimesh.util.concatenate([bar_x, bar_y])
    path = asset_tmp_path / "ipc_nonconvex_L.obj"
    mesh.export(str(path))
    return str(path)


def _two_cube_mjcf(joint_type: str, *, fixed: bool, pos=(0.0, 0.0, 0.5), joint_range=(-0.4, 0.4), damping=0.5):
    """Build an MJCF with two 0.1 m cubes joined by a single revolute (hinge) or prismatic (slide) joint."""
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
    return ET.tostring(mjcf, encoding="unicode")


def _floating_quadruped_mjcf():
    """Build a lightweight floating-base articulated quadruped MJCF (6 base DOFs + 8 revolute leg joints)."""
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
    return ET.tostring(mjcf, encoding="unicode")


def _nonconvex_articulation_urdf(mesh_path: str):
    """Build a floating two-link articulated robot using a non-convex collision mesh."""
    robot = ET.Element("robot", name="nonconvex_robot")
    for link_name, mass in (("link_a", "1.5"), ("link_b", "1.0")):
        link = ET.SubElement(robot, "link", name=link_name)
        inertial = ET.SubElement(link, "inertial")
        ET.SubElement(inertial, "mass", value=mass)
        ET.SubElement(inertial, "inertia", ixx="0.01", ixy="0", ixz="0", iyy="0.01", iyz="0", izz="0.01")
        for tag in ("visual", "collision"):
            elem = ET.SubElement(link, tag)
            geom = ET.SubElement(elem, "geometry")
            ET.SubElement(geom, "mesh", filename=mesh_path)
    joint = ET.SubElement(robot, "joint", name="hinge_ab", type="revolute")
    ET.SubElement(joint, "parent", link="link_a")
    ET.SubElement(joint, "child", link="link_b")
    ET.SubElement(joint, "origin", xyz="0.22 0 0", rpy="0 0 0")
    ET.SubElement(joint, "axis", xyz="0 1 0")
    ET.SubElement(joint, "limit", lower="-0.8", upper="0.8", effort="50", velocity="10")
    ET.SubElement(joint, "dynamics", damping="0.5")
    return ET.tostring(robot, encoding="unicode")


def _add_witness_cloth(scene, mesh_path: str, pos=(5.0, 5.0, 2.0)):
    """Add an isolated cloth entity far from the rigid scene so IPCCoupler activates RIGID_STAGE."""
    cloth = scene.add_entity(
        morph=gs.morphs.Mesh(
            file=mesh_path,
            pos=pos,
        ),
        material=IPCCloth(),
    )
    return cloth


@pytest.mark.parametrize("n_envs, n_substeps", [(0, 1), (2, 1), (0, 2), (2, 2)])
def test_objects_freefall(n_envs, n_substeps, show_viewer, small_cloth_mesh):
    """Verify exact semi-implicit Euler freefall kinematics for cloth and dynamic rigid bodies across substeps."""
    DT = 0.002
    GRAVITY = np.array([0.0, 0.0, -9.81], dtype=gs.np_float)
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
        show_viewer=show_viewer,
    )

    cloth = scene.add_entity(
        morph=gs.morphs.Mesh(
            file=small_cloth_mesh,
            pos=(0.0, 0.0, 1.5),
        ),
        material=IPCCloth(
            E=1e5,
            rho=200.0,
            thickness=0.001,
        ),
    )
    box = scene.add_entity(
        morph=gs.morphs.Box(
            size=(0.2, 0.2, 0.2),
            pos=(0.5, 0.0, 1.0),
        ),
        material=gs.materials.Rigid(
            rho=500.0,
        ),
    )
    sphere = scene.add_entity(
        gs.morphs.Sphere(
            radius=0.06,
            pos=(-0.5, 0.0, 1.2),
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

    cloth_p0 = tensor_to_array(cloth.get_verts_pos())
    box_p0 = tensor_to_array(box.get_pos())
    sphere_p0 = tensor_to_array(sphere.get_verts_pos())

    for _ in range(NUM_SUBSTEPS // n_substeps):
        scene.step()

    expected_disp = 0.5 * GRAVITY * NUM_SUBSTEPS * (NUM_SUBSTEPS + 1) * DT**2
    expected_vel = GRAVITY * NUM_SUBSTEPS * DT

    cloth_pf = tensor_to_array(cloth.get_verts_pos())
    box_pf = tensor_to_array(box.get_pos())
    box_vf = tensor_to_array(box.get_vel())
    sphere_pf = tensor_to_array(sphere.get_verts_pos())

    assert_allclose(box_pf - box_p0, expected_disp, atol=1e-6)
    assert_allclose(box_vf, expected_vel, atol=1e-5)
    assert_allclose(cloth_pf - cloth_p0, expected_disp, atol=1e-6)
    assert_allclose(sphere_pf - sphere_p0, expected_disp, atol=1e-6)


@pytest.mark.parametrize("n_envs", [0, 2])
def test_ground_clearance_and_sliding(n_envs, show_viewer, small_cloth_mesh):
    """Verify cloth-ground clearance scales with contact_resistance and sliding distance decreases with friction_mu."""
    DT = 0.01
    THICKNESS = 0.001

    # Part 1: vertical equilibrium clearance increases monotonically with contact_resistance
    scene_clear = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0.0, 0.0, -9.81),
        ),
        coupler_options=IPCCouplerOptions(
            d_hat=0.01,
        ),
        show_viewer=show_viewer,
    )
    scene_clear.add_entity(gs.morphs.Plane())
    cloths_clear = []
    for y, resistance in ((-0.4, 1e2), (0.0, 1e4), (0.4, 1e6)):
        cloths_clear.append(
            scene_clear.add_entity(
                morph=gs.morphs.Mesh(
                    file=small_cloth_mesh,
                    pos=(0.0, y, 0.015),
                ),
                material=IPCCloth(
                    rho=200.0,
                    thickness=THICKNESS,
                    friction_mu=0.0,
                    contact_resistance=resistance,
                ),
            )
        )
    scene_clear.build(n_envs=n_envs)
    for _ in range(40):
        scene_clear.step()

    clearances = np.stack([tensor_to_array(c.get_verts_pos())[..., 2].mean(axis=-1) for c in cloths_clear], axis=-1)
    assert (clearances > THICKNESS).all()
    assert (np.diff(clearances, axis=-1) > 1e-4).all()

    # Part 2: tilted-gravity sliding distance strictly decreases as friction_mu increases
    scene_slide = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(4.0, 0.0, -10.0),
        ),
        coupler_options=IPCCouplerOptions(
            d_hat=0.005,
            kappa=1e4,
        ),
        show_viewer=show_viewer,
    )
    scene_slide.add_entity(gs.morphs.Plane())
    cloths_slide = []
    for y, mu in ((-0.4, 0.0), (0.0, 0.2), (0.4, 0.6)):
        cloths_slide.append(
            scene_slide.add_entity(
                morph=gs.morphs.Mesh(
                    file=small_cloth_mesh,
                    pos=(0.0, y, 0.006),
                ),
                material=IPCCloth(
                    rho=200.0,
                    thickness=THICKNESS,
                    friction_mu=mu,
                ),
            )
        )
    scene_slide.build(n_envs=n_envs)
    for _ in range(40):
        scene_slide.step()

    final_x = np.stack([tensor_to_array(c.get_verts_pos())[..., 0].mean(axis=-1) for c in cloths_slide], axis=-1)
    final_z = np.stack([tensor_to_array(c.get_verts_pos())[..., 2].mean(axis=-1) for c in cloths_slide], axis=-1)
    assert (final_z > THICKNESS).all()
    # Lower friction slides strictly farther along +x; normal clearance stays friction-independent
    assert (np.diff(final_x[..., ::-1], axis=-1) > 0.05).all()
    assert_allclose(np.diff(final_z, axis=-1), 0.0, atol=5e-4)


@pytest.mark.parametrize("n_envs", [0, 2])
@pytest.mark.parametrize("fem_kind", ["cloth", "elastic"])
def test_momentum_conservation(n_envs, fem_kind, show_viewer, small_cloth_mesh):
    """Verify linear momentum conservation during zero-gravity impact between a rigid box and a free FEM body."""
    DT = 0.005
    VELOCITY = np.array([2.0, 0.0, 0.0], dtype=gs.np_float)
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
                file=small_cloth_mesh,
                pos=(0.15, 0.0, 0.3),
                euler=(0.0, 90.0, 0.0),
            ),
            material=IPCCloth(
                E=1e5,
                rho=500.0,
                thickness=0.002,
                friction_mu=0.0,
                bending="hinge",
            ),
        )
    else:
        fem = scene.add_entity(
            gs.morphs.Sphere(
                radius=0.05,
                pos=(0.15, 0.0, 0.3),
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
            size=(0.08, 0.08, 0.08),
            pos=(0.0, 0.0, 0.3),
        ),
        material=gs.materials.Rigid(
            rho=500.0,
            coup_friction=0.0,
        ),
    )

    scene.build(n_envs=n_envs)
    box.set_dofs_velocity((*VELOCITY, 0.0, 0.0, 0.0))

    box_mass = tensor_to_array(box.get_mass())
    nodes_mass = qd_to_numpy(scene.sim.coupler._fem_system.nodes_info.mass)
    momentum_0 = box_mass[..., None] * VELOCITY

    fem_prev = tensor_to_array(fem.get_verts_pos())
    total_momentum_history = []
    for _ in range(N_STEPS):
        scene.step()
        box_vel = tensor_to_array(box.get_vel())
        fem_pos = tensor_to_array(fem.get_verts_pos())
        fem_vel = (fem_pos - fem_prev) / DT
        fem_prev = fem_pos

        p_rigid = box_mass[..., None] * box_vel
        p_fem = np.sum(nodes_mass[:, None] * fem_vel, axis=-2)
        total_momentum_history.append(p_rigid + p_fem)

    # Impact transferred positive x momentum to the FEM body without penetration, conserving total linear momentum
    assert (fem_prev[..., 0].mean(axis=-1) > 0.16).all()
    assert (tensor_to_array(box.get_vel())[..., 0] < VELOCITY[0] - 0.02).all()
    assert_allclose(total_momentum_history, momentum_0, atol=2e-3)
    assert len(scene.sim.coupler.find_intersections()) == 0


@pytest.mark.parametrize("n_envs", [0, 2])
def test_rigid_vs_ipc_parity(n_envs, show_viewer, small_cloth_mesh):
    """Compare all position, velocity, and acceleration quantities of a floating articulated robot vs RigidSolver."""
    DT = 0.005
    N_STEPS = 30
    mjcf = _floating_quadruped_mjcf()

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
            show_viewer=show_viewer,
        )
        robot = scene.add_entity(gs.morphs.MJCF(file=mjcf))
        if use_ipc:
            _add_witness_cloth(scene, small_cloth_mesh)
        scene.build(n_envs=n_envs)

        act_dofs = list(range(6, robot.n_dofs))
        robot.set_dofs_kp([40.0] * len(act_dofs), dofs_idx_local=act_dofs)
        robot.set_dofs_kv([4.0] * len(act_dofs), dofs_idx_local=act_dofs)

        rng = np.random.default_rng(42)
        phases = rng.uniform(0.0, 2.0 * math.pi, size=len(act_dofs))
        freqs = rng.uniform(1.0, 3.0, size=len(act_dofs))
        amps = rng.uniform(0.2, 0.5, size=len(act_dofs))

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
            target = amps * np.sin(2.0 * math.pi * freqs * t + phases)
            robot.control_dofs_position(target, dofs_idx_local=act_dofs)
            scene.step()
            traces["qpos"].append(tensor_to_array(robot.get_qpos()))
            traces["dofs_vel"].append(tensor_to_array(robot.get_dofs_velocity()))
            traces["dofs_acc"].append(tensor_to_array(scene.rigid_solver.get_dofs_acc()))
            traces["links_pos"].append(tensor_to_array(robot.get_links_pos()))
            traces["links_quat"].append(tensor_to_array(robot.get_links_quat()))
            traces["links_vel"].append(tensor_to_array(robot.get_links_vel()))
            traces["links_ang"].append(tensor_to_array(robot.get_links_ang()))
            traces["links_acc"].append(tensor_to_array(robot.get_links_acc()))
        return {k: np.stack(v, axis=0) for k, v in traces.items()}

    ref = _run(use_ipc=False)
    ipc = _run(use_ipc=True)

    # Active IPCCoupler delegates uncontacted rigid dynamics to RigidSolver through RigidSolverAdapter
    for key in ("qpos", "dofs_vel", "links_pos", "links_quat", "links_vel", "links_ang"):
        assert_allclose(ipc[key], ref[key], atol=1e-4)
    assert_allclose(ipc["dofs_acc"], ref["dofs_acc"], atol=5e-3)
    assert_allclose(ipc["links_acc"], ref["links_acc"], atol=5e-3)


@pytest.mark.parametrize("n_envs", [0, 2])
@pytest.mark.parametrize("joint_type", ["revolute", "prismatic"])
def test_single_joint_tracking_and_bounds(n_envs, joint_type, show_viewer, small_cloth_mesh):
    """Validate sinusoidal PD tracking and bang-bang joint limit enforcement under active IPCCoupler."""
    DT = 0.01
    LIMIT = 0.35 if joint_type == "revolute" else 0.12
    FREQ = 1.0
    SCALE = 0.25 if joint_type == "revolute" else 0.08
    mjcf = _two_cube_mjcf(joint_type, fixed=True, pos=(0.0, 0.0, 0.5), joint_range=(-LIMIT, LIMIT), damping=0.5)

    # Part 1: sinusoidal PD tracking under gravity with active IPCCoupler
    scene_track = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0.0, 0.0, -9.81),
        ),
        coupler_options=IPCCouplerOptions(kappa=1e4),
        show_viewer=show_viewer,
    )
    scene_track.add_entity(gs.morphs.Plane())
    robot_track = scene_track.add_entity(gs.morphs.MJCF(file=mjcf))
    _add_witness_cloth(scene_track, small_cloth_mesh)
    scene_track.build(n_envs=n_envs)

    robot_track.set_dofs_kp(500.0)
    robot_track.set_dofs_kv(50.0)

    cur_hist, tgt_hist = [], []
    for i_step in range(int(1.0 / (DT * FREQ))):
        t = i_step * DT
        target_pos = SCALE * math.sin(2.0 * math.pi * FREQ * t)
        target_vel = SCALE * (2.0 * math.pi * FREQ) * math.cos(2.0 * math.pi * FREQ * t)
        robot_track.control_dofs_position_velocity(target_pos, target_vel)
        scene_track.step()
        cur_hist.append(tensor_to_array(robot_track.get_dofs_position()[..., 0]))
        tgt_hist.append(target_pos)
    cur_hist = np.stack(cur_hist, axis=-1)
    tgt_hist = np.asarray(tgt_hist)
    assert_allclose(cur_hist, tgt_hist, atol=0.02)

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
            show_viewer=show_viewer,
        )
        robot = scene.add_entity(gs.morphs.MJCF(file=mjcf))
        if use_ipc:
            _add_witness_cloth(scene, small_cloth_mesh)
        scene.build(n_envs=n_envs)
        robot.set_dofs_kv(5.0 if joint_type == "revolute" else 40.0)

        cmd = 3.0 if joint_type == "revolute" else 1.0
        q_hist = []
        for i_step in range(60):
            robot.control_dofs_velocity(cmd if i_step < 30 else -cmd)
            scene.step()
            q_hist.append(tensor_to_array(robot.get_dofs_position()[..., 0]))
        return np.stack(q_hist, axis=-1)

    q_ref = _run_bang_bang(use_ipc=False)
    q_ipc = _run_bang_bang(use_ipc=True)

    # Joint hits both limits without exceeding them and matches standalone RigidSolver
    assert (q_ipc.max(axis=-1) > 0.85 * LIMIT).all()
    assert (q_ipc.min(axis=-1) < -0.85 * LIMIT).all()
    assert (np.abs(q_ipc) <= LIMIT + 2e-2).all()
    assert_allclose(q_ipc, q_ref, atol=5e-4)


@pytest.mark.parametrize("n_envs", [0, 2])
def test_collision_delegation_stacked_articulations(n_envs, show_viewer, small_cloth_mesh):
    """Verify stacked permuted two-cube articulations resolve rigid-rigid and rigid-ground contacts identically."""
    DT = 0.01
    N_STEPS = 40

    def _run(use_ipc: bool):
        scene = gs.Scene(
            sim_options=gs.options.SimOptions(
                dt=DT,
                gravity=(0.0, 0.0, -9.81),
            ),
            coupler_options=IPCCouplerOptions(kappa=1e4) if use_ipc else gs.options.LegacyCouplerOptions(),
            show_viewer=show_viewer,
        )
        scene.add_entity(gs.morphs.Plane())
        # Three two-cube revolute articulations stacked vertically with permuted order/orientations to flip contact pairs
        robots = []
        for z, euler in ((0.06, (0.0, 0.0, 0.0)), (0.18, (0.0, 0.0, 180.0)), (0.30, (0.0, 0.0, 90.0))):
            mjcf = _two_cube_mjcf("revolute", fixed=False, pos=(0.0, 0.0, z), joint_range=(-0.5, 0.5), damping=1.0)
            robots.append(scene.add_entity(gs.morphs.MJCF(file=mjcf, euler=euler)))
        if use_ipc:
            _add_witness_cloth(scene, small_cloth_mesh)
        scene.build(n_envs=n_envs)
        for _ in range(N_STEPS):
            scene.step()
        return [tensor_to_array(robot.get_links_pos()) for robot in robots]

    ref_pos = _run(use_ipc=False)
    ipc_pos = _run(use_ipc=True)

    for p_ipc, p_ref in zip(ipc_pos, ref_pos):
        assert (p_ipc[..., 2] > 0.03).all()
        assert_allclose(p_ipc, p_ref, atol=1e-2)


@pytest.mark.parametrize("n_envs", [0, 2])
def test_nonconvex_mesh_contact_parity(n_envs, show_viewer, small_cloth_mesh, nonconvex_frame_mesh):
    """Compare non-convex articulated mesh contact on the ground between IPCCoupler and standalone RigidSolver."""
    DT = 0.01
    N_STEPS = 35
    urdf = _nonconvex_articulation_urdf(nonconvex_frame_mesh)

    def _run(use_ipc: bool):
        scene = gs.Scene(
            sim_options=gs.options.SimOptions(
                dt=DT,
                gravity=(0.0, 0.0, -9.81),
            ),
            coupler_options=IPCCouplerOptions(kappa=1e4) if use_ipc else gs.options.LegacyCouplerOptions(),
            show_viewer=show_viewer,
        )
        scene.add_entity(gs.morphs.Plane())
        robot = scene.add_entity(
            gs.morphs.URDF(
                file=urdf,
                pos=(0.0, 0.0, 0.14),
                euler=(15.0, -10.0, 0.0),
                convexify=False,
            )
        )
        if use_ipc:
            _add_witness_cloth(scene, small_cloth_mesh)
        scene.build(n_envs=n_envs)
        for _ in range(N_STEPS):
            scene.step()
        return tensor_to_array(robot.get_links_pos()), tensor_to_array(robot.get_links_quat())

    ref_pos, ref_quat = _run(use_ipc=False)
    ipc_pos, ipc_quat = _run(use_ipc=True)

    assert (ipc_pos[..., 2] > 0.02).all()
    assert_allclose(ipc_pos, ref_pos, atol=5e-3)
    assert_allclose(ipc_quat, ref_quat, atol=1e-2)
