import importlib.resources
from importlib import import_module  # type: ignore
from pathlib import Path

import numpy as np
import trimesh
import warp as wp
import yaml
from robot_descriptions._xacro import get_urdf_path
from robot_descriptions.loaders.yourdfpy import load_robot_description
from scipy.spatial.transform import Rotation
from yourdfpy import URDF as YourdfpyURDF
from yourdfpy import Joint, Link
from yourdfpy import Robot as YourdfpyRobot

import jrl2.collision_filtering_data
from jrl2.types import NP_Q_DICT_TYPE, NP_SE3_TYPE

ACTUATED_JOINT_TYPES = ["revolute", "prismatic", "continuous"]


# TODO: replace scipy rotations with numba jitted rotations
def _fk_step_non_batched(joint: Joint, joint_angle: float) -> NP_SE3_TYPE:
    assert joint.type not in ["floating", "planar"], f"Joint type '{joint.type}' is not implemented"
    assert joint.type in (
        "revolute",
        "continuous",
        "prismatic",
        "fixed",
    ), f"Unknown joint type '{joint.type}'"
    assert joint.origin is not None
    parent_T_child_fixed = np.eye(4)

    # joint.origin is a 4x4 transformation matrix
    # Extract translation from the last column
    parent_T_child_fixed[0:3, 3] = joint.origin[0:3, 3]

    # Extract rotation from the 3x3 submatrix
    parent_T_child_fixed[:3, :3] = joint.origin[:3, :3]

    if joint.type in ("revolute", "continuous"):
        assert joint.axis is not None
        joint_rotation = Rotation.from_rotvec(joint_angle * np.array(joint.axis)).as_matrix()
        joint_T = np.eye(4)
        joint_T[:3, :3] = joint_rotation
        return parent_T_child_fixed @ joint_T

    if joint.type == "prismatic":
        assert joint.axis is not None
        joint_T = np.eye(4)
        joint_T[:3, 3] = joint_angle * np.array(joint.axis)
        return parent_T_child_fixed @ joint_T

    if joint.type == "fixed":
        return parent_T_child_fixed

    raise RuntimeError(f"I shouldn't be here {joint.type}")


def _get_successor_links(urdfpy_robot: YourdfpyRobot) -> dict:
    """Maps a Link to a [(Link[parent], Joint, Link[child]), ...] tuple for each successor link. The parent link is the
    link that the joint is attached to, and the child link is the link that the joint is attached to.

    Args:
        urdfpy_robot (YourdfpyRobot): The URDF robot to get the successor links for.

    Returns:
        dict: A dictionary mapping a Link to a [(Link[parent], Joint, Link[child]), ...] tuple for each successor link.
    """
    result = {}
    links_by_name = {link.name: link for link in urdfpy_robot.links}

    for link in urdfpy_robot.links:
        result[link.name] = []

    for joint in urdfpy_robot.joints:
        result[joint.parent].append((links_by_name[joint.parent], joint, links_by_name[joint.child]))
        assert isinstance(
            result[joint.parent], list
        ), f"Expected list for {joint.parent}, got {type(result[joint.parent])}"
        assert isinstance(
            result[joint.parent][0], tuple
        ), f"Expected tuple for {joint.parent} first element, got {type(result[joint.parent][0])}"
        assert isinstance(
            result[joint.parent][0][0], Link
        ), f"Expected Link for {joint.parent} first element first element, got {type(result[joint.parent][0][0])}"
        assert isinstance(
            result[joint.parent][0][1], Joint
        ), f"Expected Joint for {joint.parent} first element second element, got {type(result[joint.parent][0][1])}"
        assert isinstance(
            result[joint.parent][0][2], Link
        ), f"Expected Link for {joint.parent} first element third element, got {type(result[joint.parent][0][2])}"
    return result


class Robot:
    def __init__(
        self,
        name: str,
        yourdfpy_robot: YourdfpyRobot | None = None,
        always_colliding_links: list[tuple[str, str]] = [],
        never_colliding_links: list[tuple[str, str]] = [],
        nominal_q: NP_Q_DICT_TYPE | None = None,
        additional_ignored_geoms: dict[str, list[tuple[str, str]]] = {},
        xacro_args: dict[str, str] | None = None,
        robot_id: str | None = None,
        collision_filtering_stem: str | None = None,
        extra_links: list[tuple[Link, Joint]] | None = None,
    ):
        """Generate a robot class from a URDF file.

        Args:
            name (str): _description_
            yourdfpy_robot (YourdfpyRobot | None, optional): The robot description to load. Can be None, but this should
                                                             only be done by unittests.
            always_colliding_links (list[tuple[str, str]], optional): A list of links on the robot that are always
                                                                      colliding. Every parent/child link pair will be
                                                                      added to this list. This collisions paradoxically
                                                                      will be ignored by the collision checker, because
                                                                      while their meshes may be touching, they are not
                                                                      actually colliding.
            never_colliding_links (list[tuple[str, str]], optional): A list of links on the robot that are will never
                                                                     collide.
            nominal_q (NP_Q_DICT_TYPE | None, optional): The nominal joint positions of the robot. If None, the robot
                                                          will be initialized to the midpoint configuration.
            additional_ignored_geoms (dict[str, list[tuple[str, str]]], optional): A dictionary of additional ignored
                                                                                   geometry pairs.
            xacro_args (dict[str, str] | None, optional): Extra Xacro arguments merged on top of the description-module
                                                          defaults. Only valid when loading from robot_descriptions.
            robot_id (str | None, optional): Override `self.name`. Defaults to `name` with `_description` stripped.
            collision_filtering_stem (str | None, optional): Stem of the collision-filtering YAML. Defaults to the
                                                              description name with `_description` stripped.
            extra_links (list[tuple[Link, Joint]] | None, optional): Additional (link, joint) pairs to attach to the
                                                                     loaded description, e.g. a wrist mounted camera.
                                                                     Each joint's child must be its paired link. Only
                                                                     valid when loading from robot_descriptions.
        """
        if yourdfpy_robot is None:
            assert "_description" in name, f"Name {name} should contain _description"
            assert xacro_args is None or isinstance(
                xacro_args, dict
            ), f"xacro_args must be a dict or None, got {type(xacro_args)}"
            if xacro_args is not None:
                for key, value in xacro_args.items():
                    assert isinstance(key, str) and len(key) > 0, f"xacro_args keys must be non-empty str, got {key!r}"
                    assert isinstance(value, str), f"xacro_args[{key!r}] must be str, got {type(value)}"
            description_stem = name.replace("_description", "")
            if robot_id is None:
                self._name = description_stem
            else:
                assert (
                    isinstance(robot_id, str) and len(robot_id) > 0
                ), f"robot_id must be a non-empty str, got {robot_id!r}"
                self._name = robot_id
            if collision_filtering_stem is None:
                yaml_stem = description_stem
            else:
                assert (
                    isinstance(collision_filtering_stem, str) and len(collision_filtering_stem) > 0
                ), f"collision_filtering_stem must be a non-empty str, got {collision_filtering_stem!r}"
                yaml_stem = collision_filtering_stem
            module = import_module(f"robot_descriptions.{name}")
            if extra_links is None:
                self._yourdfpy_model: YourdfpyURDF = load_robot_description(
                    name, build_collision_scene_graph=True, xacro_args=xacro_args
                )
            else:
                # Parse the description without building any scene graphs, attach the extra links, then build the
                # scene graphs once on the augmented robot.
                base_robot: YourdfpyRobot = load_robot_description(
                    name, build_scene_graph=False, load_meshes=False, xacro_args=xacro_args
                ).robot
                for link, joint in extra_links:
                    existing_link_names = {link_.name for link_ in base_robot.links}
                    assert link.name not in existing_link_names, f"Link {link.name} already exists in {name}"
                    assert joint.name not in {
                        joint_.name for joint_ in base_robot.joints
                    }, f"Joint {joint.name} already exists in {name}"
                    assert joint.child == link.name, f"Joint {joint.name} child {joint.child} != link {link.name}"
                    assert joint.parent in existing_link_names, f"Joint {joint.name} parent {joint.parent} not found"
                    base_robot.links.append(link)
                    base_robot.joints.append(joint)
                self._yourdfpy_model = YourdfpyURDF(
                    robot=base_robot, build_collision_scene_graph=True, mesh_dir=module.PACKAGE_PATH
                )
            self._urdfpy_robot: YourdfpyRobot = self._yourdfpy_model.robot
            # Example:
            # self._urdf_filepath='~/.cache/robot_descriptions/example-robot-data/robots/panda_description/urdf/panda.urdf'
            # self._robot_description_dir='~/.cache/robot_descriptions/example-robot-data/robots/panda_description'
            # self._repository_path='~/.cache/robot_descriptions/example-robot-data'
            self._urdf_filepath = Path(get_urdf_path(module, xacro_args=xacro_args))
            self._robot_description_dir = Path(module.PACKAGE_PATH)
            self._repository_path = Path(module.REPOSITORY_PATH)
            assert self._urdf_filepath.exists(), f"URDF file {self._urdf_filepath} does not exist"
            if extra_links is not None:
                # The description's URDF lacks the extra links. Write the augmented model next to it so that
                # `_urdf_filepath` matches this robot, and relative / package:// mesh paths still resolve.
                self._urdf_filepath = self._urdf_filepath.with_name(f"{self._urdf_filepath.stem}__{self._name}.urdf")
                self._yourdfpy_model.write_xml_file(str(self._urdf_filepath))
            assert (
                self._robot_description_dir.exists()
            ), f"Robot description directory {self._robot_description_dir} does not exist"
            assert self._repository_path.exists(), f"Repository path {self._repository_path} does not exist"

            # Extract collision filtering data
            resource_path = importlib.resources.files(jrl2.collision_filtering_data) / f"{yaml_stem}.yaml"
            with importlib.resources.as_file(resource_path) as file_path:
                with open(file_path, "r") as f:
                    self._collision_filtering_data = yaml.load(f, Loader=yaml.FullLoader)

            self._collision_filtering_data = {
                "collision-always": [
                    self.return_ordered_geometry_name_pair(geom_1, geom_2)
                    for geom_1, geom_2 in self._collision_filtering_data["collision"]["always"]
                ],
                "collision-never": [
                    self.return_ordered_geometry_name_pair(geom_1, geom_2)
                    for geom_1, geom_2 in self._collision_filtering_data["collision"]["never"]
                ],
                "visual-always": [
                    self.return_ordered_geometry_name_pair(geom_1, geom_2)
                    for geom_1, geom_2 in self._collision_filtering_data["visual"]["always"]
                ],
                "visual-never": [
                    self.return_ordered_geometry_name_pair(geom_1, geom_2)
                    for geom_1, geom_2 in self._collision_filtering_data["visual"]["never"]
                ],
            }
            for c_or_v in ["collision", "visual"]:
                if c_or_v not in additional_ignored_geoms:
                    continue
                if "always" in additional_ignored_geoms[c_or_v]:
                    self._collision_filtering_data[f"{c_or_v}-always"].extend(
                        additional_ignored_geoms[c_or_v]["always"]
                    )
                if "never" in additional_ignored_geoms[c_or_v]:
                    self._collision_filtering_data[f"{c_or_v}-never"].extend(additional_ignored_geoms[c_or_v]["never"])

        else:
            assert extra_links is None, "extra_links is only supported when loading from robot_descriptions"
            self._name = name.replace("_description", "")
            self._urdfpy_robot = yourdfpy_robot
            self._yourdfpy_model = YourdfpyURDF(robot=yourdfpy_robot, build_collision_scene_graph=True)
            self._collision_filtering_data = {
                "collision-always": [],
                "collision-never": [],
                "visual-always": [],
                "visual-never": [],
            }

        assert isinstance(
            self._yourdfpy_model, YourdfpyURDF
        ), f"Expected YourdfpyURDF, got {type(self._yourdfpy_model)}"
        assert isinstance(self._urdfpy_robot, YourdfpyRobot), f"Expected YourdfpyRobot, got {type(self._urdfpy_robot)}"

        # Store links and joints by name for easy access
        self._links_by_name: dict[str, Link] = {link.name: link for link in self._urdfpy_robot.links}
        self._joints_by_name: dict[str, Joint] = {joint.name: joint for joint in self._urdfpy_robot.joints}
        # self._successor_links maps a Link to a [(Link[parent], Joint, Link[child]), ...] tuple for every link.
        self._successor_links: dict[str, list[tuple[Link, Joint, Link]]] = _get_successor_links(self._urdfpy_robot)
        self._geometry_cache: dict[str, dict[str, list[tuple[str, trimesh.Trimesh, NP_SE3_TYPE]]]] = {
            "visual": {
                link.name: self._geometries_for_link(link, use_visual=True) for link in self._urdfpy_robot.links
            },
            "collision": {
                link.name: self._geometries_for_link(link, use_visual=False) for link in self._urdfpy_robot.links
            },
        }

        self._hull_planes: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] | None = None
        # warp device name -> RobotCollisionHullsWarp (the hulls uploaded to that device)
        self._warp_hulls: dict = {}

        self._nominal_q = nominal_q
        if self._nominal_q is None:
            self._nominal_q = self.midpoint_configuration

    def _geometries_for_link(self, link: Link, use_visual: bool) -> list[tuple[str, trimesh.Trimesh, NP_SE3_TYPE]]:
        """Load and cache the visual or collision geometries for a link, in the link frame."""
        visual_or_collision = (link.visuals if use_visual else link.collisions) or []
        geometries = []
        box_count = 0
        cylinder_count = 0
        sphere_count = 0
        for visual_or_collision_i in visual_or_collision:
            link_T_mesh = visual_or_collision_i.origin
            geom = visual_or_collision_i.geometry
            if link_T_mesh is None:
                link_T_mesh = np.eye(4)
            else:
                link_T_mesh = np.array(link_T_mesh, copy=True)

            if geom.mesh is not None:
                filename = self._yourdfpy_model._filename_handler(fname=geom.mesh.filename)
                assert Path(filename).exists(), f"File {filename} does not exist"
                geometry = trimesh.load(
                    filename,
                    ignore_broken=True,
                    force="mesh",
                    skip_materials=True,
                )
                if geom.mesh.scale is not None:
                    geometry.apply_scale(geom.mesh.scale)
                name = f"{link.name}::{Path(geom.mesh.filename).name}"
            elif geom.box is not None:
                box_count += 1
                geometry = trimesh.primitives.Box(geom.box.size)
                name = f"{link.name}::box_{box_count}"
            elif geom.cylinder is not None:
                cylinder_count += 1
                geometry = trimesh.primitives.Cylinder(geom.cylinder.radius, geom.cylinder.length)
                name = f"{link.name}::cylinder_{cylinder_count}"
            elif geom.sphere is not None:
                sphere_count += 1
                geometry = trimesh.primitives.Sphere(geom.sphere.radius)
                name = f"{link.name}::sphere_{sphere_count}"
            else:
                raise ValueError(f"Link {link.name} has an unsupported geometry. Geometry: {geom}")
            if geom.mesh is None and visual_or_collision_i.name is not None:
                # a named primitive keeps its name (unnamed ones are numbered: box_1, cylinder_1, ...)
                name = f"{link.name}::{visual_or_collision_i.name}"

            geometries.append((name, geometry, link_T_mesh))
        return geometries

    def geometries_cant_collide(self, geom_1: str, geom_2: str, use_visual: bool) -> bool:
        """Returns whether two links are physically unable of colliding so long as joint limits are respected."""
        return (
            self.return_ordered_geometry_name_pair(geom_1, geom_2)
            in self._collision_filtering_data[f"{'visual' if use_visual else 'collision'}-always"]
            or self.return_ordered_geometry_name_pair(geom_1, geom_2)
            in self._collision_filtering_data[f"{'visual' if use_visual else 'collision'}-never"]
        )

    def assert_valid_configuration(self, q_dict: NP_Q_DICT_TYPE, padding: float | None = None):
        """Assert that a configuration is valid. Note that on hardware, measured joint angles will occasionally be
        slightly outside their bounds. On the Emika Panda for example, the finger joints can measure 0.045 cm, which
        is beyond their specified maximum limit of 0.04 cm.
        """
        assert len(q_dict) == self.num_actuators
        assert set(q_dict.keys()) == set(self.actuated_joint_names)
        for joint_name, joint_angle in q_dict.items():
            lower = self._joints_by_name[joint_name].limit.lower
            upper = self._joints_by_name[joint_name].limit.upper
            if padding is not None:
                lower -= padding
                upper += padding
            assert joint_angle >= lower, f"Angle {joint_name} = {joint_angle:0.4f} not in {(lower, upper)}"
            assert joint_angle <= upper, f"Angle {joint_name} = {joint_angle:0.4f} not in {(lower, upper)}"

    @property
    def name(self) -> str:
        return self._name

    @property
    def nominal_q(self) -> NP_Q_DICT_TYPE:
        return self._nominal_q

    @property
    def actuated_joints(self) -> list[Joint]:
        return [joint for joint in self._urdfpy_robot.joints if joint.type in ACTUATED_JOINT_TYPES]

    @property
    def actuated_joint_names(self) -> list[str]:
        return [joint.name for joint in self.actuated_joints]

    @property
    def urdf_filepath(self) -> Path:
        """The URDF this robot was built from (for a robot with extra links, the augmented URDF written next to the
        description's)."""
        return self._urdf_filepath

    @property
    def link_names(self) -> list[str]:
        return list(self._links_by_name.keys())

    @property
    def links(self) -> list[Link]:
        return list(self._links_by_name.values())

    @property
    def num_actuators(self) -> int:
        return len(self.actuated_joints)

    @property
    def midpoint_configuration(self) -> NP_Q_DICT_TYPE:
        return {joint.name: (joint.limit.lower + joint.limit.upper) / 2.0 for joint in self.actuated_joints}

    @property
    def visual_geometry_names(self) -> list[str]:
        return [name for geoms in self._geometry_cache["visual"].values() for name, _, _ in geoms]

    @property
    def collision_geometry_names(self) -> list[str]:
        return [name for geoms in self._geometry_cache["collision"].values() for name, _, _ in geoms]

    @staticmethod
    def return_ordered_geometry_name_pair(name_1: str, name_2: str) -> tuple[str, str]:
        if name_1 < name_2:
            return name_1, name_2
        else:
            return name_2, name_1

    def sample_random_q_non_batched(self) -> NP_Q_DICT_TYPE:
        return {joint.name: np.random.uniform(joint.limit.lower, joint.limit.upper) for joint in self.actuated_joints}

    def get_all_link_poses_non_batched(
        self, q_dict: NP_Q_DICT_TYPE, root_link_pose: NP_SE3_TYPE = np.eye(4)
    ) -> NP_SE3_TYPE:
        """
        Get the poses of all links in the robot.
        """
        assert len(q_dict) == self.num_actuators
        assert set(q_dict.keys()) == set(self.actuated_joint_names)
        poses = {name: None for name in self._links_by_name.keys()}
        q_dict_full = q_dict.copy()
        q_dict_full.update(
            {joint.name: 0.0 for joint in self._urdfpy_robot.joints if joint.type not in ACTUATED_JOINT_TYPES}
        )

        root_link = self._links_by_name[self._yourdfpy_model.base_link]
        poses[root_link.name] = root_link_pose
        search_queue = []  # (current_link, joint, child_link)
        for parent_link, joint, child_link in self._successor_links[root_link.name]:
            assert parent_link == root_link, f"Parent link is not the root link: {parent_link} != {root_link}"
            search_queue.append((root_link, joint, child_link))

        while len(search_queue) > 0:
            current_link, joint, child_link = search_queue.pop(0)

            # Compute the transformation for this joint
            link_T_successor = _fk_step_non_batched(joint, q_dict_full[joint.name])
            poses[child_link.name] = poses[current_link.name] @ link_T_successor
            for child_link_repeated, next_joint, next_child_link in self._successor_links[child_link.name]:
                assert child_link_repeated == child_link, f"Child link repeated: {child_link_repeated} != {child_link}"
                search_queue.append((child_link_repeated, next_joint, next_child_link))

        # Verify the output
        for link_name, pose in poses.items():
            assert pose is not None, f"Pose is None for link {link_name}"
            assert isinstance(pose, np.ndarray), f"Pose is not a numpy array for link {link_name}"
            assert pose.shape == (4, 4), f"Pose has shape {pose.shape} for link {link_name}"

        return poses

    def get_all_link_geometry_poses_non_batched(
        self, q_dict: NP_Q_DICT_TYPE, use_visual: bool, only_poses: bool = False
    ) -> dict[str, list[tuple[str, trimesh.Trimesh, NP_SE3_TYPE]]]:
        """
        Get the collision or visual geometries for every link in the robot. Note that there can be several geometries
        for each link.


        Returns a dict with the following structure:
            {
                link_A: [
                    (link_A::link_A.stl, trimesh_object, geometry_pose),
                ],
                link_B: [
                    (link_B::link_B.stl, trimesh_object, geometry_pose),
                ],
                link_C: [
                    (link_C::box_0, trimesh_object, geometry_pose),
                    (link_C::box_1, trimesh_object, geometry_pose),
                    (link_C::sphere_0, trimesh_object, geometry_pose),
                ],
                ...
            }

        If only_poses is True:
            1. only the poses of the meshes will be returned
            2. The return type will be dict[str, list[tuple[None, NP_SE3_TYPE]]]
        """
        link_poses = self.get_all_link_poses_non_batched(q_dict)
        cached = self._geometry_cache["visual" if use_visual else "collision"]
        link_meshes = {}
        for link_name, link_pose in link_poses.items():
            link_meshes[link_name] = []
            for name, geometry, link_T_mesh in cached[link_name]:
                mesh_pose = link_pose @ link_T_mesh
                link_meshes[link_name].append((name, None if only_poses else geometry, mesh_pose))
        return link_meshes

    def _collision_hull_planes(self) -> dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
        """For every link, (normals [F, 3], offsets [F], bounds [2, 3]) of each collision geometry's convex hull, in
        the geometry's frame: a point p is inside the hull when normals @ p <= offsets on every face. Built once."""
        if self._hull_planes is None:
            self._hull_planes = {}
            for link_name, geometries in self._geometry_cache["collision"].items():
                self._hull_planes[link_name] = []
                for _, geometry, _ in geometries:
                    hull = geometry.convex_hull
                    normals = np.asarray(hull.face_normals, dtype=np.float64)
                    offsets = np.einsum("fi,fi->f", normals, hull.triangles[:, 0])
                    self._hull_planes[link_name].append((normals, offsets, np.asarray(hull.bounds)))
        return self._hull_planes

    def points_in_collision_hulls(
        self,
        q_dict: NP_Q_DICT_TYPE,
        points: wp.array,
        margin_m: float,
        link_margins_m: dict[str, float] | None = None,
    ) -> wp.array:
        """`(N,)` wp.bool array: which of the `(N,)` wp.vec3 `points` (in the robot's base frame, on a CUDA device) lie
        inside the convex hull of any collision geometry at configuration `q_dict`, with every hull face pushed out by
        `margin_m`, or for the links in `link_margins_m` (link name -> margin) by that link's margin. Runs the warp kernel of jrl2.collisions on warp's current stream for the points' device;
        the hulls are uploaded to that device on the first call. Convert torch tensors with `wp.from_torch(x,
        dtype=wp.vec3)` and the result with `wp.to_torch`."""
        from jrl2.collisions import RobotCollisionHullsWarp

        device = str(points.device)
        if device not in self._warp_hulls:
            self._warp_hulls[device] = RobotCollisionHullsWarp(self, device)
        return self._warp_hulls[device](q_dict, points, margin_m, link_margins_m)

    def __str__(self):
        return f"Robot('{self._name}')"
