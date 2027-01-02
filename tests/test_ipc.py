import copy
import math
import xml.etree.ElementTree as ET

import pytest
import torch
import trimesh

import quadrants as qd

import genesis as gs
from genesis.engine.couplers import LegacyCoupler
from genesis.utils.mesh import create_grid
from gs_ipc import (
    Adhesion,
    ContactElement,
    ContactRow,
    ContactTabular,
    IPCCloth,
    IPCCoupler,
    IPCCouplerOptions,
    IPCElastic,
    IPCRigid,
)
from gs_ipc.materials import (
    func_isotropic_frame_block,
    func_stable_neohookean_energy,
    func_stable_neohookean_hessian_frame,
    func_stable_neohookean_pk1,
    func_stvk_shell_energy,
    func_stvk_shell_gradient_hessian,
    func_tet_deformation_gradient,
    func_triangle_deformation_gradient,
    func_triangle_gradient_hessian,
)

from .utils.assertions import assert_allclose


@pytest.fixture(scope="session")
def cloth_grid_mesh(asset_tmp_path):
    n_side = 9
    path = asset_tmp_path / "ipc_cloth_grid.obj"
    create_grid(size=(0.4, 0.4), n_cells=(n_side - 1, n_side - 1)).export(str(path))
    corners = [0, n_side - 1, (n_side - 1) * n_side, n_side * n_side - 1]
    center = [(n_side // 2) * n_side + (n_side // 2)]
    return str(path), corners, center


@pytest.fixture(scope="session")
def cloth_strip_mesh(asset_tmp_path):
    path = asset_tmp_path / "ipc_cloth_strip.obj"
    create_grid(size=(0.1, 0.02), n_cells=(10, 2)).export(str(path))
    return str(path)


@pytest.fixture(scope="session")
def parallel_gripper():
    mjcf = ET.Element("mujoco", model="parallel_gripper")
    worldbody = ET.SubElement(mjcf, "worldbody")
    base = ET.SubElement(worldbody, "body", name="base", pos="0 0 0.25")
    for name, x_pos in (("left_finger", -0.10), ("right_finger", 0.10)):
        finger = ET.SubElement(base, "body", name=name, pos=f"{x_pos} 0 0")
        ET.SubElement(
            finger,
            "joint",
            name=f"{name}_slide",
            type="slide",
            axis="1 0 0",
            limited="true",
            range="-0.20 0.20",
            damping="1.0",
        )
        ET.SubElement(
            finger,
            "geom",
            type="box",
            size="0.02 0.14 0.04",
            mass="1.0",
        )
    return mjcf


def test_cloth_ground_contact_and_constraints(show_viewer, cloth_grid_mesh):
    N_STEPS = 30
    CLOTH_A_Z = 0.08
    CLOTH_B_Z = 0.16
    CLOTH_C_Z = 0.35
    ENV1_Z_OFFSET = 0.08
    SOFT_TARGET_OFFSET = (0.0, 0.0, 0.08)

    mesh_path, corners, _ = cloth_grid_mesh

    scene = gs.Scene(
        coupler_options=IPCCouplerOptions(
            kappa=1e4,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.5, -1.5, 0.6),
            camera_lookat=(0.5, 0.0, 0.2),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    cloth_a = scene.add_entity(
        morph=gs.morphs.Mesh(
            pos=(0.0, 0.0, CLOTH_A_Z),
            file=mesh_path,
        ),
        material=IPCCloth(),
    )
    cloth_b = scene.add_entity(
        morph=gs.morphs.Mesh(
            pos=(0.0, 0.0, CLOTH_B_Z),
            file=mesh_path,
        ),
        material=IPCCloth(),
    )
    cloth_c = scene.add_entity(
        morph=gs.morphs.Mesh(
            pos=(1.0, 0.0, CLOTH_C_Z),
            file=mesh_path,
        ),
        material=IPCCloth(),
    )
    scene.build(n_envs=2)

    pos_a1 = cloth_a.get_verts_pos(envs_idx=[1])
    pos_a1[..., 2] += ENV1_Z_OFFSET
    cloth_a.set_verts_pos(pos_a1, envs_idx=[1])
    pos_b1 = cloth_b.get_verts_pos(envs_idx=[1])
    pos_b1[..., 2] += ENV1_Z_OFFSET
    cloth_b.set_verts_pos(pos_b1, envs_idx=[1])

    hard_idx = corners[:2]
    soft_idx = corners[2:3]
    free_idx = corners[3:4]
    init_c = cloth_c.get_verts_pos()
    hard_target = init_c[..., hard_idx, :].clone()
    soft_target = init_c[..., soft_idx, :].clone()
    soft_target[..., 0] += SOFT_TARGET_OFFSET[0]
    soft_target[..., 1] += SOFT_TARGET_OFFSET[1]
    soft_target[..., 2] += SOFT_TARGET_OFFSET[2]
    cloth_c.set_vertex_constraints(
        verts_idx_local=hard_idx,
        target_poss=hard_target,
    )
    cloth_c.set_vertex_constraints(
        verts_idx_local=soft_idx,
        target_poss=soft_target,
        is_soft_constraint=True,
        stiffness=1e4,
    )

    for i_step in range(N_STEPS):
        scene.step()
        if i_step == 9:
            assert (
                cloth_a.get_verts_pos(envs_idx=[1])[..., 2].mean()
                > cloth_a.get_verts_pos(envs_idx=[0])[..., 2].mean() + 0.05
            )

    pos_a = cloth_a.get_verts_pos()
    pos_b = cloth_b.get_verts_pos()
    pos_c = cloth_c.get_verts_pos()

    assert (pos_a[..., 2] > 0.0).all()
    assert (pos_b[..., 2] > pos_a[..., 2]).all()
    assert (pos_a[..., 2] < CLOTH_A_Z - 0.02).all()

    assert_allclose(pos_c[..., hard_idx, :], hard_target, atol=1e-6)
    assert (pos_c[..., free_idx, 2] < CLOTH_C_Z - 0.03).all()
    soft_dist = (pos_c[..., soft_idx, :] - soft_target).norm(dim=-1)
    assert (soft_dist < 0.5 * SOFT_TARGET_OFFSET[2]).all()
    assert len(scene.sim.coupler.find_intersections()) == 0


def test_geometry_change_tracking_and_intersection_check(show_viewer, cloth_grid_mesh, tmp_path):
    N_ENVS = 2
    CLOTH_Z = 0.50
    BOX_Z = 0.25
    ENV1_Z_OFFSET = 0.10

    mesh_path, _, _ = cloth_grid_mesh

    # A cloth with a degenerate triangle is refused when the scene is built
    degenerate_file = str(tmp_path / "degenerate_cloth.obj")
    trimesh.Trimesh(
        [(0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.0, 0.1, 0.0), (0.2, 0.0, 0.0)], [(0, 1, 2), (0, 1, 3)]
    ).export(degenerate_file)
    bad_scene = gs.Scene(coupler_options=IPCCouplerOptions(), show_viewer=False)
    bad_scene.add_entity(morph=gs.morphs.Mesh(file=degenerate_file), material=IPCCloth())
    with pytest.raises(gs.GenesisException, match="positive area"):
        bad_scene.build()

    scene = gs.Scene(
        coupler_options=IPCCouplerOptions(
            kappa=1e4,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.3, -1.2, 0.5),
            camera_lookat=(0.2, 0.0, 0.3),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    scene.add_entity(
        gs.morphs.Box(
            pos=(0.0, 0.0, BOX_Z),
            fixed=True,
            size=(0.2, 0.2, 0.2),
        ),
    )
    cloth = scene.add_entity(
        morph=gs.morphs.Mesh(
            pos=(0.0, 0.0, CLOTH_Z),
            file=mesh_path,
        ),
        material=IPCCloth(),
    )
    scene.build(n_envs=N_ENVS)

    pos_env1 = cloth.get_verts_pos(envs_idx=[1])
    pos_env1[..., 2] += ENV1_Z_OFFSET
    cloth.set_verts_pos(pos_env1, envs_idx=[1])
    for _ in range(3):
        scene.step()
    assert_allclose(
        cloth.get_verts_pos(envs_idx=[1])[..., 2] - cloth.get_verts_pos(envs_idx=[0])[..., 2],
        ENV1_Z_OFFSET,
        atol=1e-4,
    )

    scene.reset(envs_idx=[0])
    pos_env0 = cloth.get_verts_pos(envs_idx=[0])
    pos_env0[..., 2] += 0.05
    cloth.set_verts_pos(pos_env0, envs_idx=[0])
    scene.step()
    assert (cloth.get_verts_pos(envs_idx=[0])[..., 2] > CLOTH_Z + 0.04).all()

    scene.reset()
    intersecting_pos = cloth.get_verts_pos(envs_idx=[0])
    intersecting_pos[..., 2] = BOX_Z
    cloth.set_verts_pos(intersecting_pos, envs_idx=[0])
    with pytest.raises(gs.GenesisException, match="edge-triangle intersection"):
        scene.step()


def test_static_rigid_proxy_cloth_drape(show_viewer, cloth_grid_mesh):
    N_STEPS = 30
    BOX_Z = 0.10
    BOX_HALF = 0.08
    CLOTH_Z = 0.24

    mesh_path, corners, center = cloth_grid_mesh

    scene = gs.Scene(
        coupler_options=IPCCouplerOptions(
            kappa=1e4,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0, -0.9, 0.45),
            camera_lookat=(0.0, 0.0, 0.15),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Box(
            pos=(0.0, 0.0, BOX_Z),
            fixed=True,
            size=(2.0 * BOX_HALF, 2.0 * BOX_HALF, 2.0 * BOX_HALF),
        ),
    )
    cloth = scene.add_entity(
        morph=gs.morphs.Mesh(
            pos=(0.0, 0.0, CLOTH_Z),
            file=mesh_path,
        ),
        material=IPCCloth(
            bending="hinge",
            bending_E=1e6,
        ),
    )
    scene.build(n_envs=2)

    for _ in range(N_STEPS):
        scene.step()

    pos = cloth.get_verts_pos()
    assert torch.isfinite(pos).all()
    # Center rests on top of the static box while outer corners drape below its top face
    assert (pos[:, center, 2] > BOX_Z + BOX_HALF - 5e-3).all()
    assert (pos[:, corners, 2] < BOX_Z + BOX_HALF - 0.02).all()
    assert len(scene.sim.coupler.find_intersections()) == 0


def test_moving_rigid_cloth_two_way_coupling(show_viewer, cloth_grid_mesh):
    N_STEPS = 35
    DT = 1e-2
    GRAVITY = -9.81
    CLOTH_Z = 0.40
    BOX_HALF_Z = 0.06
    BOX_Z = 0.54
    ENV1_BOX_Z = 0.60

    mesh_path, corners, _ = cloth_grid_mesh

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0.0, 0.0, GRAVITY),
        ),
        coupler_options=IPCCouplerOptions(
            kappa=1e4,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0, -1.0, 0.55),
            camera_lookat=(0.0, 0.0, 0.35),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    cloth = scene.add_entity(
        morph=gs.morphs.Mesh(
            pos=(0.0, 0.0, CLOTH_Z),
            file=mesh_path,
        ),
        material=IPCCloth(
            bending="hinge",
            bending_E=1e6,
        ),
    )
    box = scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, BOX_Z),
            size=(2.0 * BOX_HALF_Z, 2.0 * BOX_HALF_Z, 2.0 * BOX_HALF_Z),
        ),
        material=gs.materials.Rigid(
            rho=500.0,
        ),
    )
    scene.build(n_envs=2)

    corner_pos = cloth.get_verts_pos()[..., corners, :].clone()
    cloth.set_vertex_constraints(
        verts_idx_local=corners,
        target_poss=corner_pos,
    )
    box.set_pos([[0.0, 0.0, ENV1_BOX_Z]], envs_idx=[1])

    for _ in range(N_STEPS):
        scene.step()

    box_pos = box.get_pos()
    cloth_pos = cloth.get_verts_pos()
    cloth_min_z = cloth_pos[..., 2].amin(dim=-1)
    box_bottom_z = box_pos[..., 2] - BOX_HALF_Z

    assert_allclose(cloth_pos[..., corners, :], corner_pos, atol=1e-6)
    assert (cloth_min_z < CLOTH_Z - 0.08).all()
    # The cloth holds the box up, clear of the ground that the box reaches in free fall within the run
    ground_clearance = scene.sim.coupler.options.d_hat
    assert (cloth_min_z > ground_clearance).all()
    assert (box_bottom_z > cloth_min_z).all()
    box_pos_0 = box.get_pos(envs_idx=[0])
    box_pos_1 = box.get_pos(envs_idx=[1])
    assert ((box_pos_0[..., 2] - box_pos_1[..., 2]).abs() > 5e-3).all()
    assert len(scene.sim.coupler.find_intersections()) == 0


@pytest.mark.parametrize("model_name", ["parallel_gripper"])
def test_articulated_gripper_cloth_interaction(show_viewer, cloth_grid_mesh, xml_path):
    N_ENVS = 2
    N_STEPS = 30

    mesh_path, _, _ = cloth_grid_mesh

    scene = gs.Scene(
        coupler_options=IPCCouplerOptions(
            kappa=1e4,
        ),
        vis_options=gs.options.VisOptions(
            debug=True,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0, -1.0, 0.45),
            camera_lookat=(0.0, 0.0, 0.28),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    gripper = scene.add_entity(
        gs.morphs.MJCF(
            file=xml_path,
        ),
    )
    cloth = scene.add_entity(
        morph=gs.morphs.Mesh(
            pos=(0.0, 0.0, 0.35),
            euler=(0.0, 90.0, 0.0),
            file=mesh_path,
        ),
        material=IPCCloth(
            bending="hinge",
            bending_E=1e6,
        ),
    )
    scene.build(n_envs=N_ENVS)

    init_cloth = cloth.get_verts_pos(envs_idx=[0])[0]
    top_mask = init_cloth[:, 2] > init_cloth[:, 2].max() - 1e-4
    top_idx = torch.nonzero(top_mask, as_tuple=False)[..., 0].tolist()
    top_target = cloth.get_verts_pos()[:, top_idx, :].clone()
    band_mask = (init_cloth[:, 2] >= 0.20) & (init_cloth[:, 2] <= 0.30) & (init_cloth[:, 1].abs() <= 0.14)
    band_idx = torch.nonzero(band_mask, as_tuple=False)[..., 0].tolist()
    cloth.set_vertex_constraints(
        verts_idx_local=top_idx,
        target_poss=top_target,
    )

    gripper.set_dofs_kp([200.0, 200.0])
    gripper.set_dofs_kv([20.0, 20.0])
    # Env 0 pushes the hanging cloth toward +x with the left finger, and env 1 pushes toward -x with the right finger
    gripper.control_dofs_position([[0.15, 0.08], [-0.08, -0.15]])

    for _ in range(N_STEPS):
        scene.step()

    cloth_pos_0 = cloth.get_verts_pos(envs_idx=[0])
    cloth_pos_1 = cloth.get_verts_pos(envs_idx=[1])
    left_face_x_env0 = gripper.get_link("left_finger").get_pos(envs_idx=[0])[..., 0] + 0.02
    right_face_x_env1 = gripper.get_link("right_finger").get_pos(envs_idx=[1])[..., 0] - 0.02

    assert_allclose(cloth.get_verts_pos()[:, top_idx, :], top_target, atol=1e-6)
    assert cloth_pos_0[:, band_idx, 0].mean() > 0.02
    assert cloth_pos_1[:, band_idx, 0].mean() < -0.02
    assert (cloth_pos_0[:, band_idx, 0] > left_face_x_env0[:, None] - 5e-3).all()
    assert (cloth_pos_1[:, band_idx, 0] < right_face_x_env1[:, None] + 5e-3).all()
    assert len(scene.sim.coupler.find_intersections()) == 0


def test_contact_tabular_resolution(tmp_path):
    tabular = ContactTabular()
    tape, table, wall = (tabular.create(name) for name in ("tape", "table", "wall"))
    adhesion_default = Adhesion(
        Cn=1.0,
    )
    adhesion_tape = Adhesion(
        Cn=0.675,
        Ct=0.5,
        W=1.0,
        eta=100.0,
        bonding_rate=1.0,
        sticky=(0, 0, 1, 1),
    )
    tabular.default_model(friction_rate=0.2, resistance=1e5, adhesion=adhesion_default)
    tabular.insert(table, tape, friction_rate=0.5, resistance=1e7, adhesion=adhesion_tape)
    tabular.insert(tape, wall, friction_rate=0.3, resistance=1e6)
    tabular.insert(table, wall, friction_rate=0.4, resistance=1e6, adhesion=None)

    # The sticky cases follow the order of the pair asked for, whichever order the row was inserted in
    assert tabular.at(table, tape) == (0.5, 1e7, adhesion_tape)
    assert tabular.at(tape, table).adhesion.sticky == (0, 1, 0, 1)
    assert tabular.at(wall, tape) == (0.3, 1e6, adhesion_default)
    assert tabular.at(table, wall).adhesion is None
    assert tabular.at(wall, wall) == (0.2, 1e5, adhesion_default)
    assert tabular.has_adhesion
    # The copies of a tabular resolve as the tabular, inherited adhesions included, and take its handles
    for tabular_copy in (copy.deepcopy(tabular), tabular.model_copy(deep=True)):
        assert tabular_copy.at(wall, tape) == tabular.at(wall, tape)
    # A scene holds the tabular as it was given, whatever later changes its caller makes to it, and a scene exported
    # and loaded back holds the same
    tabular_given = copy.deepcopy(tabular)
    scene = gs.Scene(coupler_options=IPCCouplerOptions(contact_tabular=tabular))
    # A row inheriting the adhesion of the default row follows its later changes
    tabular.default_model(friction_rate=0.2, resistance=1e5)
    assert tabular.at(tape, wall).adhesion is None
    assert tabular.at(tape, table).adhesion is not None
    scene.export(tmp_path / "tabular.gscene")
    assert gs.Scene.load(tmp_path / "tabular.gscene").options.coupler.contact_tabular == tabular_given

    with pytest.raises(gs.GenesisException, match="second and third"):
        tabular.insert(tape, tape, friction_rate=0.1, resistance=1e5, adhesion=Adhesion(Cn=1.0, sticky=(1, 1, 0, 1)))
    with pytest.raises(gs.GenesisException, match="default row must stick"):
        tabular.default_model(friction_rate=0.1, resistance=1e5, adhesion=Adhesion(Cn=1.0, sticky=(0, 0, 1, 1)))
    with pytest.raises(gs.GenesisException, match="default_model"):
        tabular.insert(tabular.default_element, tabular.default_element, friction_rate=0.1, resistance=1e5)
    with pytest.raises(gs.GenesisException, match="another tabular"):
        tabular.insert(tape, ContactTabular().create("other"), friction_rate=0.1, resistance=1e5)
    with pytest.raises(gs.GenesisException, match="another tabular"):
        tabular.at(tape, ContactElement(id=4, name="tape"))
    for friction_rate, resistance in ((-0.1, 1e5), (math.inf, 1e5), (0.1, 0.0), (0.1, math.inf)):
        with pytest.raises(gs.GenesisException, match="friction_rate" if resistance == 1e5 else "resistance"):
            tabular.insert(tape, table, friction_rate=friction_rate, resistance=resistance)
    with pytest.raises(gs.GenesisException, match="default row"):
        ContactTabular(rows=())
    # Assigning the elements or the rows checks them as a whole, and a refused value leaves the tabular as it was
    rows_given = tabular.rows
    row_self_mixed = ContactRow(
        a_id=tape.id,
        b_id=tape.id,
        friction_rate=0.1,
        resistance=1e5,
        adhesion=Adhesion(Cn=1.0, sticky=(1, 1, 0, 1)),
    )
    with pytest.raises(gs.GenesisException, match="second and third"):
        tabular.rows = (*rows_given, row_self_mixed)
    with pytest.raises(gs.GenesisException, match="default row"):
        tabular.rows = tuple(row for row in rows_given if row.b_id > 0)
    with pytest.raises(gs.GenesisException, match="name"):
        tabular.create(4)
    assert tabular.rows == rows_given
    assert tabular.elements_name == ("default", "tape", "table", "wall")
    with pytest.raises(gs.GenesisException, match="sticky"):
        Adhesion(Cn=1.0, sticky=(0, 2, 1, 1))
    with pytest.raises(gs.GenesisException, match="rest_gap_ratio"):
        Adhesion(Cn=1.0, rest_gap_ratio=1.0)
    with pytest.raises(gs.GenesisException, match="Cn"):
        Adhesion(Cn=0.0)


def test_contact_tabular_vs_materials_consistency(show_viewer, cloth_grid_mesh, tol):
    N_STEPS = 20

    mesh_path, _, _ = cloth_grid_mesh
    tabular = ContactTabular()
    cloth_element, elastic_element, box_element, plane_element = (
        tabular.create(name) for name in ("cloth", "elastic", "box", "plane")
    )
    tabular.insert(cloth_element, cloth_element, friction_rate=0.3, resistance=2e4)
    tabular.insert(cloth_element, box_element, friction_rate=0.5 * (0.3 + 0.6), resistance=2e4)
    tabular.insert(cloth_element, plane_element, friction_rate=0.3, resistance=2e4)
    tabular.insert(elastic_element, elastic_element, friction_rate=0.4, resistance=5e4)
    tabular.insert(elastic_element, plane_element, friction_rate=0.4, resistance=5e4)

    cloth_clouds = []
    elastic_clouds = []
    for contact_tabular, plane_material, box_material, cloth_material, elastic_material in (
        (
            None,
            gs.materials.Rigid(),
            gs.materials.Rigid(coup_friction=0.6),
            IPCCloth(friction_mu=0.3, contact_resistance=2e4),
            IPCElastic(E=5e4, nu=0.35, rho=1000.0, friction_mu=0.4, contact_resistance=5e4),
        ),
        (
            tabular,
            IPCRigid(contact_element=plane_element),
            IPCRigid(contact_element=box_element),
            IPCCloth(contact_element=cloth_element),
            IPCElastic(E=5e4, nu=0.35, rho=1000.0, contact_element=elastic_element),
        ),
    ):
        scene = gs.Scene(
            coupler_options=IPCCouplerOptions(
                velocity_tol=1e-8,
                contact_tabular=contact_tabular,
            ),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(-0.15, -0.9, 0.4),
                camera_lookat=(-0.15, 0.0, 0.05),
            ),
            show_viewer=show_viewer,
        )
        scene.add_entity(
            morph=gs.morphs.Plane(),
            material=plane_material,
        )
        scene.add_entity(
            morph=gs.morphs.Box(
                pos=(0.1, 0.0, 0.03),
                fixed=True,
                size=(0.1, 0.1, 0.06),
            ),
            material=box_material,
        )
        cloth = scene.add_entity(
            morph=gs.morphs.Mesh(
                pos=(0.0, 0.0, 0.065),
                file=mesh_path,
            ),
            material=cloth_material,
        )
        elastic = scene.add_entity(
            morph=gs.morphs.Box(
                pos=(-0.4, 0.0, 0.04),
                size=(0.05, 0.05, 0.05),
            ),
            material=elastic_material,
        )
        scene.build(n_envs=2)
        for _ in range(N_STEPS):
            scene.step()
        cloth_clouds.append(cloth.get_verts_pos())
        elastic_clouds.append(elastic.get_verts_pos())
    assert_allclose(cloth_clouds[0], cloth_clouds[1], tol=tol)
    assert_allclose(elastic_clouds[0], elastic_clouds[1], tol=tol)


def test_adhesion_hang_and_fall(show_viewer, cloth_strip_mesh):
    N_STEPS = 30
    BOX_BOTTOM = 0.3
    CONTACT_THICKNESS = 1e-3
    D_HAT = 1e-3

    tabular = ContactTabular()
    strip_sticky, strip_plain, ceiling = (tabular.create(name) for name in ("strip_sticky", "strip_plain", "ceiling"))
    tabular.insert(
        strip_sticky,
        ceiling,
        friction_rate=0.1,
        resistance=1e4,
        adhesion=Adhesion(
            Cn=0.5,
            Ct=0.5,
            W=1.0,
            eta=100.0,
            bonding_rate=1.0,
            beta0=1.0,
        ),
    )
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            gravity=(0.0, 0.0, -9.81),
        ),
        coupler_options=IPCCouplerOptions(
            d_hat=D_HAT,
            contact_tabular=tabular,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.15, -0.8, 0.3),
            camera_lookat=(0.15, 0.0, 0.15),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    strips = []
    for x, element in ((0.0, strip_sticky), (0.3, strip_plain)):
        scene.add_entity(
            morph=gs.morphs.Box(
                pos=(x, 0.0, BOX_BOTTOM + 0.025),
                fixed=True,
                size=(0.14, 0.04, 0.05),
            ),
            material=IPCRigid(
                contact_element=ceiling,
            ),
        )
        strips.append(
            scene.add_entity(
                morph=gs.morphs.Mesh(
                    pos=(x, 0.0, BOX_BOTTOM - CONTACT_THICKNESS - 0.5 * D_HAT),
                    file=cloth_strip_mesh,
                ),
                material=IPCCloth(
                    thickness=CONTACT_THICKNESS,
                    contact_element=element,
                ),
            )
        )
    scene.build(n_envs=2)
    for _ in range(N_STEPS):
        scene.step()

    # The adhesive strip hangs within the contact distance of the box, while the other one falls to the ground
    gaps = BOX_BOTTOM - strips[0].get_verts_pos()[..., 2]
    assert ((gaps > CONTACT_THICKNESS) & (gaps < CONTACT_THICKNESS + D_HAT)).all()
    assert (strips[1].get_verts_pos()[..., 2] < CONTACT_THICKNESS + D_HAT).all()


def test_adhesion_single_sided_incline(show_viewer, cloth_strip_mesh):
    N_STEPS = 20
    DT = 1e-2
    SLOPE = math.radians(30.0)
    GRAVITY = 9.81
    BOX_HALF_HEIGHT = 0.025
    GAP = 1.5e-3

    # The incline descends toward +x, its top face of normal (sin, 0, cos)
    center = torch.tensor((0.0, 0.0, 0.2), dtype=gs.tc_float)
    normal = torch.tensor((math.sin(SLOPE), 0.0, math.cos(SLOPE)), dtype=gs.tc_float)
    downhill = torch.tensor((math.cos(SLOPE), 0.0, -math.sin(SLOPE)), dtype=gs.tc_float)
    downhill_t = downhill.to(gs.device)
    duration = N_STEPS * DT

    # One strip sticks by the face it presses against the incline, the other one by its other face: the strips face up,
    # away from the incline, so that the face they press is their negative one
    sticky_down, sticky_up = (0, 0, 1, 1), (1, 1, 0, 0)
    tabular = ContactTabular()
    strip_down, strip_up, incline = (tabular.create(name) for name in ("strip_down", "strip_up", "incline"))
    for element, sticky in ((strip_down, sticky_down), (strip_up, sticky_up)):
        tabular.insert(
            element,
            incline,
            friction_rate=0.0,
            resistance=1e4,
            adhesion=Adhesion(
                Cn=0.5,
                Ct=0.5,
                W=1.0,
                eta=100.0,
                bonding_rate=1.0,
                beta0=1.0,
                sticky=sticky,
            ),
        )
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
            gravity=(0.0, 0.0, -GRAVITY),
        ),
        coupler_options=IPCCouplerOptions(
            contact_tabular=tabular,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0, -0.8, 0.5),
            camera_lookat=(0.0, 0.0, 0.2),
        ),
        show_viewer=show_viewer,
    )
    scene.add_entity(
        gs.morphs.Plane(),
    )
    scene.add_entity(
        morph=gs.morphs.Box(
            pos=center.tolist(),
            euler=(0.0, math.degrees(SLOPE), 0.0),
            fixed=True,
            size=(0.4, 0.2, 2.0 * BOX_HALF_HEIGHT),
        ),
        material=IPCRigid(
            contact_element=incline,
        ),
    )
    strips = [
        scene.add_entity(
            morph=gs.morphs.Mesh(
                pos=(center + (BOX_HALF_HEIGHT + GAP) * normal - 0.1 * downhill + torch.tensor((0.0, y, 0.0))).tolist(),
                euler=(0.0, math.degrees(SLOPE), 0.0),
                file=cloth_strip_mesh,
            ),
            material=IPCCloth(
                contact_element=element,
            ),
        )
        for y, element in ((-0.05, strip_down), (0.05, strip_up))
    ]
    scene.build(n_envs=2)
    pos_0 = [strip.get_verts_pos() for strip in strips]
    for _ in range(N_STEPS):
        scene.step()

    # A strip sticking by the face it presses holds still, another one slides down as on a frictionless incline
    for strip, pos, sticky in zip(strips, pos_0, (sticky_down, sticky_up)):
        slide = ((strip.get_verts_pos() - pos) @ downhill_t).mean(dim=-1)
        slide_free = 0.5 * GRAVITY * math.sin(SLOPE) * duration**2
        if sticky[2] == 1:
            assert (slide.abs() < 5e-6).all()
        else:
            assert ((slide - slide_free).abs() < 0.1 * slide_free).all()


def test_plugin_registration_and_options_validation(show_viewer, cloth_grid_mesh):
    mesh_path, _, _ = cloth_grid_mesh

    # Importing gs_ipc must not affect scenes that do not request IPCCouplerOptions
    default_scene = gs.Scene(show_viewer=False)
    assert isinstance(default_scene.sim.coupler, LegacyCoupler)

    # Passing IPCCouplerOptions selects IPCCoupler, accepts plain FEM.Cloth and FEM.Elastic, and excludes needs_coup=False
    scene = gs.Scene(
        coupler_options=IPCCouplerOptions(
            kappa=1e4,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.0, -0.8, 0.4),
            camera_lookat=(0.0, 0.0, 0.1),
        ),
        show_viewer=show_viewer,
    )
    assert isinstance(scene.sim.coupler, IPCCoupler)
    scene.add_entity(
        gs.morphs.Plane(),
    )
    scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, 0.04),
            fixed=True,
            size=(0.1, 0.1, 0.08),
        ),
        material=gs.materials.Rigid(
            needs_coup=False,
        ),
    )
    cloth = scene.add_entity(
        morph=gs.morphs.Mesh(
            pos=(0.0, 0.0, 0.08),
            file=mesh_path,
        ),
        material=gs.materials.FEM.Cloth(),
    )
    sphere = scene.add_entity(
        morph=gs.morphs.Sphere(
            pos=(0.4, 0.0, 0.12),
            radius=0.06,
        ),
        material=gs.materials.FEM.Elastic(
            E=5e4,
            nu=0.35,
            rho=1000.0,
        ),
    )
    scene.build(n_envs=0)
    assert not scene.sim.coupler.has_moving_rigid_coupling
    for _ in range(5):
        scene.step()
    assert torch.isfinite(cloth.get_verts_pos()).all()
    assert torch.isfinite(sphere.get_verts_pos()).all()
    assert len(scene.sim.coupler.find_intersections()) == 0

    # Incompatible RigidOptions are refused at build time when moving rigid bodies join the KKT solve
    for rigid_kwargs, match in (
        (dict(integrator=gs.integrator.implicitfast), "integrator"),
        (dict(friction_cone=gs.friction_cone.elliptic), "friction_cone"),
        (dict(constraint_solver=gs.constraint_solver.CG), "constraint_solver"),
        (dict(use_hibernation=True), "use_hibernation"),
        (dict(noslip_iterations=2), "noslip_iterations"),
    ):
        bad_scene = gs.Scene(
            rigid_options=gs.options.RigidOptions(**rigid_kwargs),
            coupler_options=IPCCouplerOptions(),
            show_viewer=False,
        )
        bad_scene.add_entity(gs.morphs.Box(pos=(0.0, 0.0, 0.3), size=(0.1, 0.1, 0.1)))
        bad_scene.add_entity(morph=gs.morphs.Mesh(pos=(0.0, 0.0, 0.1), file=mesh_path), material=IPCCloth())
        with pytest.raises(gs.GenesisException, match=match):
            bad_scene.build()

    # Explicitly requesting a non-SNH constitutive model on FEM.Elastic is rejected
    for bad_model in ("linear", "linear_corotated"):
        bad_scene = gs.Scene(coupler_options=IPCCouplerOptions(), show_viewer=False)
        bad_scene.add_entity(
            morph=gs.morphs.Box(pos=(0.0, 0.0, 0.1), size=(0.05, 0.05, 0.05)),
            material=gs.materials.FEM.Elastic(model=bad_model),
        )
        with pytest.raises(gs.GenesisException, match="stable_neohookean"):
            bad_scene.build()

    # Unsupported FEM materials (e.g. FEM.Muscle) are rejected
    muscle_scene = gs.Scene(coupler_options=IPCCouplerOptions(), show_viewer=False)
    muscle_scene.add_entity(
        morph=gs.morphs.Box(pos=(0.0, 0.0, 0.1), size=(0.05, 0.05, 0.05)),
        material=gs.materials.FEM.Muscle(),
    )
    with pytest.raises(gs.GenesisException, match="FEM.Cloth and FEM.Elastic"):
        muscle_scene.build()

    # Incompatible IPCCloth membrane parameter combinations and out-of-range FEM.Cloth nu are rejected
    with pytest.raises(gs.GenesisException, match="shear_modulus"):
        IPCCloth(model="stvk", shear_modulus=1e3)
    with pytest.raises(gs.GenesisException, match="Poisson-free"):
        IPCCloth(model="baraff_witkin", nu=0.3)
    bad_nu_scene = gs.Scene(coupler_options=IPCCouplerOptions(), show_viewer=False)
    bad_nu_scene.add_entity(
        morph=gs.morphs.Mesh(pos=(0.0, 0.0, 0.1), file=mesh_path),
        material=gs.materials.FEM.Cloth(nu=0.8),
    )
    with pytest.raises(gs.GenesisException, match="nu"):
        bad_nu_scene.build()


@qd.kernel
def _kernel_eval_snh(
    mu: float,
    lam: float,
    pos: qd.types.ndarray(),
    rest_inv: qd.types.ndarray(),
    out_energy: qd.types.ndarray(),
    out_grad: qd.types.ndarray(),
    out_hess: qd.types.ndarray(),
):
    for _ in range(1):
        x0 = qd.Vector([pos[0, 0], pos[0, 1], pos[0, 2]])
        x1 = qd.Vector([pos[1, 0], pos[1, 1], pos[1, 2]])
        x2 = qd.Vector([pos[2, 0], pos[2, 1], pos[2, 2]])
        x3 = qd.Vector([pos[3, 0], pos[3, 1], pos[3, 2]])
        Dm_inv = qd.Matrix(
            [
                [rest_inv[0, 0], rest_inv[0, 1], rest_inv[0, 2]],
                [rest_inv[1, 0], rest_inv[1, 1], rest_inv[1, 2]],
                [rest_inv[2, 0], rest_inv[2, 1], rest_inv[2, 2]],
            ],
            dt=gs.qd_float,
        )
        F = func_tet_deformation_gradient(x0, x1, x2, x3, Dm_inv)
        out_energy[0] = func_stable_neohookean_energy(F, mu, lam)
        P = func_stable_neohookean_pk1(F, mu, lam)
        U, V, Sp, cs, cd = func_stable_neohookean_hessian_frame(F, mu, lam, 1e-15, 12)
        D1, D2, D3 = Dm_inv[0, :], Dm_inv[1, :], Dm_inv[2, :]
        D0 = -(D1 + D2 + D3)
        D_mat = qd.Matrix.cols([D0, D1, D2, D3])
        Y_mat = V.transpose() @ D_mat
        for k in qd.static(range(4)):
            g = P @ D_mat[:, k]
            for r in qd.static(range(3)):
                out_grad[3 * k + r] = g[r]
        for i in qd.static(range(4)):
            for j in qd.static(range(4)):
                K_hat = func_isotropic_frame_block(Sp, cs, cd, Y_mat[:, i], Y_mat[:, j])
                K = U @ K_hat @ U.transpose()
                for r in qd.static(range(3)):
                    for c in qd.static(range(3)):
                        out_hess[3 * i + r, 3 * j + c] = K[r, c]


@pytest.mark.parametrize("E, nu", [(5e4, 0.0), (5e4, 0.35), (1e5, 0.45)])
def test_stable_neohookean_derivatives(E, nu, tol):
    X = torch.tensor(
        ((0.0, 0.0, 0.0), (0.1, 0.02, -0.01), (0.01, 0.12, 0.03), (-0.02, 0.01, 0.09)),
        dtype=gs.tc_float,
        device=gs.device,
    )
    Dm = torch.stack((X[1] - X[0], X[2] - X[0], X[3] - X[0]), dim=-1)
    Dm_inv = torch.linalg.inv(Dm).contiguous()
    mu0 = E / (2.0 * (1.0 + nu))
    lam0 = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = (4.0 / 3.0) * mu0
    lam = lam0 + (5.0 / 6.0) * mu0

    def _eval(pos):
        e = torch.zeros(1, dtype=gs.tc_float, device=gs.device)
        g = torch.zeros(12, dtype=gs.tc_float, device=gs.device)
        H = torch.zeros((12, 12), dtype=gs.tc_float, device=gs.device)
        _kernel_eval_snh(mu, lam, pos, Dm_inv, e, g, H)
        return e[0], g, H

    # Rest state has zero energy and zero gradient
    e_rest, g_rest, H_rest = _eval(X)
    assert_allclose(e_rest, 0.0, tol=tol)
    assert_allclose(g_rest, 0.0, tol=tol)
    eigs_rest = torch.linalg.eigvalsh(H_rest)
    assert eigs_rest.min() >= -1e-12 * torch.clamp(eigs_rest.max(), min=1.0)

    # Moderate tensile deformation where the exact Hessian is PSD: gradient and Hessian match central finite differences
    deform = torch.tensor(
        ((1.02, 0.01, -0.008), (0.005, 1.015, 0.008), (-0.004, 0.006, 1.018)),
        dtype=gs.tc_float,
        device=gs.device,
    )
    x_def = (X @ deform.T).contiguous()
    _, g_def, H_def = _eval(x_def)
    eps = 1e-7
    fd_g = torch.zeros(12, dtype=gs.tc_float, device=gs.device)
    fd_H = torch.zeros((12, 12), dtype=gs.tc_float, device=gs.device)
    for i in range(12):
        xp, xm = x_def.clone(), x_def.clone()
        xp[i // 3, i % 3] += eps
        xm[i // 3, i % 3] -= eps
        ep, gp, _ = _eval(xp)
        em, gm, _ = _eval(xm)
        fd_g[i] = (ep - em) / (2.0 * eps)
        fd_H[:, i] = (gp - gm) / (2.0 * eps)
    assert_allclose(g_def, fd_g, tol=1e-7)
    assert_allclose(H_def, H_def.T, atol=1e-7)
    assert_allclose(H_def, fd_H, tol=1e-5)
    eigs_def = torch.linalg.eigvalsh(H_def)
    assert eigs_def.min() >= -1e-12 * torch.clamp(eigs_def.max(), min=1.0)

    # Inverted tetrahedron: energy and gradient remain finite and projected Hessian stays PSD
    x_inv = X.clone()
    x_inv[3, 2] = -0.05
    e_inv, g_inv, H_inv = _eval(x_inv)
    assert torch.isfinite(e_inv) and torch.isfinite(g_inv).all() and torch.isfinite(H_inv).all()
    assert_allclose(H_inv, H_inv.T, atol=1e-7)
    eigs_inv = torch.linalg.eigvalsh(H_inv)
    assert eigs_inv.min() >= -1e-12 * torch.clamp(eigs_inv.max(), min=1.0)


@qd.kernel
def _kernel_eval_stvk_shell(
    mu: float,
    lam: float,
    strain_limit_stiffness: float,
    pos: qd.types.ndarray(),
    rest_inv: qd.types.ndarray(),
    out_energy: qd.types.ndarray(),
    out_grad: qd.types.ndarray(),
    out_hess: qd.types.ndarray(),
):
    for _ in range(1):
        x0 = qd.Vector([pos[0, 0], pos[0, 1], pos[0, 2]])
        x1 = qd.Vector([pos[1, 0], pos[1, 1], pos[1, 2]])
        x2 = qd.Vector([pos[2, 0], pos[2, 1], pos[2, 2]])
        Dm_inv = qd.Matrix(
            [
                [rest_inv[0, 0], rest_inv[0, 1]],
                [rest_inv[1, 0], rest_inv[1, 1]],
            ],
            dt=gs.qd_float,
        )
        F = func_triangle_deformation_gradient(x0, x1, x2, Dm_inv)
        out_energy[0] = func_stvk_shell_energy(F, mu, lam, strain_limit_stiffness)
        grad_F, hess_F = func_stvk_shell_gradient_hessian(F, mu, lam, strain_limit_stiffness)
        grad, hess = func_triangle_gradient_hessian(Dm_inv, grad_F, hess_F)
        for i in qd.static(range(9)):
            out_grad[i] = grad[i]
            for j in qd.static(range(9)):
                out_hess[i, j] = hess[i, j]


@pytest.mark.parametrize(
    "E, nu, strain_limit_multiplier",
    [(5e4, 0.0, 0.0), (5e4, 0.35, 0.0), (1e5, 0.49, 10.0), (5e4, -0.2, 0.0)],
)
def test_stvk_shell_derivatives(E, nu, strain_limit_multiplier, tol):
    X = torch.tensor(
        ((0.0, 0.0, 0.0), (0.12, 0.01, 0.0), (0.02, 0.11, 0.0)),
        dtype=gs.tc_float,
        device=gs.device,
    )
    Dm = torch.stack((X[1, :2] - X[0, :2], X[2, :2] - X[0, :2]), dim=-1)
    Dm_inv = torch.linalg.inv(Dm).contiguous()
    mu = E / (2.0 * (1.0 + nu))
    lam = E * nu / (1.0 - nu * nu)
    k_sl = strain_limit_multiplier * mu

    def _eval(pos):
        e = torch.zeros(1, dtype=gs.tc_float, device=gs.device)
        g = torch.zeros(9, dtype=gs.tc_float, device=gs.device)
        H = torch.zeros((9, 9), dtype=gs.tc_float, device=gs.device)
        _kernel_eval_stvk_shell(mu, lam, k_sl, pos, Dm_inv, e, g, H)
        return e[0], g, H

    # Rest state has zero energy, zero gradient, and PSD Hessian
    e_rest, g_rest, H_rest = _eval(X)
    assert_allclose(e_rest, 0.0, tol=tol)
    assert_allclose(g_rest, 0.0, tol=tol)
    eigs_rest = torch.linalg.eigvalsh(H_rest)
    assert eigs_rest.min() >= -1e-12 * torch.clamp(eigs_rest.max(), min=1.0)

    # Anisotropic 3D tensile deformation where exact Hessian is PSD: gradient and Hessian match central differences
    deform = torch.tensor(
        ((1.06, 0.02, 0.0), (-0.01, 1.03, 0.0), (0.03, -0.02, 1.0)),
        dtype=gs.tc_float,
        device=gs.device,
    )
    x_def = (X @ deform.T).contiguous()
    _, g_def, H_def = _eval(x_def)
    eps = 1e-7
    fd_g = torch.zeros(9, dtype=gs.tc_float, device=gs.device)
    fd_H = torch.zeros((9, 9), dtype=gs.tc_float, device=gs.device)
    for i in range(9):
        xp, xm = x_def.clone(), x_def.clone()
        xp[i // 3, i % 3] += eps
        xm[i // 3, i % 3] -= eps
        ep, gp, _ = _eval(xp)
        em, gm, _ = _eval(xm)
        fd_g[i] = (ep - em) / (2.0 * eps)
        fd_H[:, i] = (gp - gm) / (2.0 * eps)
    assert_allclose(g_def, fd_g, tol=1e-7)
    assert_allclose(H_def, H_def.T, atol=1e-7)
    assert_allclose(H_def, fd_H, tol=1e-5)
    eigs_def = torch.linalg.eigvalsh(H_def)
    assert eigs_def.min() >= -1e-12 * torch.clamp(eigs_def.max(), min=1.0)

    # Compressed and degenerate triangles: gradient remains accurate and projected Hessian stays symmetric PSD
    for scale_xy in ((0.65, 0.55), (0.8, 0.0)):
        x_comp = X.clone()
        x_comp[:, 0] *= scale_xy[0]
        x_comp[:, 1] *= scale_xy[1]
        e_comp, g_comp, H_comp = _eval(x_comp)
        assert torch.isfinite(e_comp) and torch.isfinite(g_comp).all() and torch.isfinite(H_comp).all()
        assert_allclose(H_comp, H_comp.T, atol=1e-7)
        eigs_comp = torch.linalg.eigvalsh(H_comp)
        assert eigs_comp.min() >= -1e-12 * torch.clamp(eigs_comp.max(), min=1.0)
