"""Collision checking for jrl2 robots.

- SingleSceneCollisionChecker: the robot's links against each other and against obstacles (fcl, through trimesh).
- RobotCollisionHullsWarp (used by Robot.points_in_collision_hulls): which points lie on the robot, as an NVIDIA warp
  GPU kernel with one thread per point. A point is on the robot when it lies inside the convex hull of any collision
  geometry (Robot._collision_hull_planes), with every hull face pushed out by `margin_m`. Pushing the faces out grows
  the hull by at least `margin_m` everywhere (by more near sharp edges and corners). Each thread moves its point into
  each geometry's frame, skips the geometry when the point is outside the hull's bounding box (grown by the margin),
  and otherwise checks the point against that hull's faces. Computed in float32.
"""

from time import time

import fcl
import numpy as np
import trimesh
import warp as wp
from trimesh.collision import ContactData
from trimesh.primitives import Box, Sphere

from jrl2.robot import Robot
from jrl2.types import NP_Q_DICT_TYPE


class SingleSceneCollisionChecker:
    def __init__(self, robot: Robot, use_visual: bool):
        self._robot = robot
        self._use_visual = use_visual
        self._spheres: list[Sphere] = []
        self._boxes: list[Box] = []
        self._collision_manager = trimesh.collision.CollisionManager()
        self._user_ignored_pairs: set[tuple[str, str]] = set()
        self._ignored_pairs: set[tuple[str, str]] = set()

        link_mesh_poses = self._robot.get_all_link_geometry_poses_non_batched(
            robot.midpoint_configuration, use_visual=self._use_visual
        )
        for _, link_trimesh_list in link_mesh_poses.items():
            for mesh_name, link_trimesh_object, link_trimesh_pose in link_trimesh_list:
                self._collision_manager.add_object(
                    mesh=link_trimesh_object,
                    name=mesh_name,
                    transform=link_trimesh_pose,
                )
        self._rebuild_ignored_pairs()

    @property
    def spheres(self) -> list[Sphere]:
        return self._spheres

    @property
    def boxes(self) -> list[Box]:
        return self._boxes

    def check_collisions(
        self,
        q_dict: dict[str, float],
        filter_ignorable: bool = True,
        print_timing: bool = False,
        return_contacts: bool = False,
        q_range_padding: float | None = None,
    ) -> tuple[bool, set[tuple[str, str]], list[ContactData]]:
        """Check for collisions at the given robot configuration.

        Return:
            tuple[bool, set[tuple[str, str]], list[ContactData]]:
                - is_collision: Whether there is a collision
                - col_pairs: Pairwise colliding object names
                - contacts: ContactData objects. Empty if return_contacts is False.
        """
        self._robot.assert_valid_configuration(q_dict, padding=q_range_padding)

        t0 = time()
        link_mesh_poses = self._robot.get_all_link_geometry_poses_non_batched(
            q_dict, use_visual=self._use_visual, only_poses=True
        )
        self._set_transforms(link_mesh_poses)
        t_fk = time()

        is_collision, col_pairs, contacts = self._in_collision_internal(
            return_contacts=return_contacts, filter_ignorable=filter_ignorable
        )
        t_collision = time()
        if print_timing:
            print(f"t_fk, t_collision-check (ms): {1000*(t_fk - t0):0.3f},\t{1000*(t_collision - t_fk):0.3f}")
        return is_collision, col_pairs, contacts

    def add_sphere(self, sphere: Sphere) -> str:
        sphere_name = f"sphere_{len(self._spheres)}"
        self._spheres.append(sphere)
        self._collision_manager.add_object(
            mesh=sphere,
            name=sphere_name,
        )
        return sphere_name

    def add_box(self, box: Box) -> str:
        box_name = f"box_{len(self._boxes)}"
        self._boxes.append(box)
        self._collision_manager.add_object(
            mesh=box,
            name=box_name,
        )
        return box_name

    def ignore_pair(self, name_pair: tuple[str, str]):
        assert len(name_pair) == 2, f"Expected tuple of length 2, got {len(name_pair)}"
        self._user_ignored_pairs.add(self._robot.return_ordered_geometry_name_pair(name_pair[0], name_pair[1]))
        self._rebuild_ignored_pairs()

    def _rebuild_ignored_pairs(self):
        ignored = set(self._user_ignored_pairs)
        names = list(self._collision_manager._objs.keys())
        for i, name_1 in enumerate(names):
            for name_2 in names[i + 1 :]:
                if self._robot.geometries_cant_collide(name_1, name_2, use_visual=self._use_visual):
                    ignored.add(self._robot.return_ordered_geometry_name_pair(name_1, name_2))
        self._ignored_pairs = ignored

    def _set_transforms(self, link_mesh_poses: dict):
        """Set all robot geometry poses. FCL collide reads each object's transform directly."""
        for _, link_trimesh_list in link_mesh_poses.items():
            for mesh_name, _, link_trimesh_pose in link_trimesh_list:
                collision_object = self._collision_manager._objs[mesh_name]["obj"]
                collision_object.setRotation(link_trimesh_pose[:3, :3])
                collision_object.setTranslation(link_trimesh_pose[:3, 3])

    def _in_collision_internal(
        self, return_contacts: bool, filter_ignorable: bool
    ) -> tuple[bool, set[tuple[str, str]], list[ContactData]]:
        """FCL self-collision, inlined from trimesh.CollisionManager.in_collision_internal.

        Ignored pairs (always/never colliding, plus user ignores) are skipped before the
        narrow-phase check. If we are not collecting contact points, FCL is asked for a
        single contact and we stop after the first non-ignored collision.
        """
        # Visualization gets up to 100 contacts per pair. Boolean queries only need one real hit.
        # filter_ignorable=False (e.g. filtering-data generation) still needs every pair.
        collect_all_pairs = return_contacts or not filter_ignorable
        request = fcl.CollisionRequest(
            num_max_contacts=100 if return_contacts else 1,
            enable_contact=return_contacts,
        )
        ignored_pairs = self._ignored_pairs if filter_ignorable else set()
        objects = [(name, data["obj"]) for name, data in self._collision_manager._objs.items()]
        col_pairs: set[tuple[str, str]] = set()
        contacts: list[ContactData] = []

        for i, (name_1, object_1) in enumerate(objects):
            for name_2, object_2 in objects[i + 1 :]:
                name_pair = self._robot.return_ordered_geometry_name_pair(name_1, name_2)
                if name_pair in ignored_pairs:
                    continue

                pair_result = fcl.CollisionResult()
                fcl.collide(object_1, object_2, request, pair_result)
                if not pair_result.is_collision:
                    continue

                col_pairs.add(name_pair)
                if return_contacts:
                    for contact in pair_result.contacts:
                        contacts.append(ContactData(name_pair, contact))
                if not collect_all_pairs:
                    return True, col_pairs, contacts

        return len(col_pairs) > 0, col_pairs, contacts


@wp.kernel
def _points_in_hulls_kernel(
    points: wp.array(dtype=wp.vec3),
    R_world_geometry: wp.array(dtype=wp.mat33),
    t_world_geometry: wp.array(dtype=wp.vec3),
    bounds_lo: wp.array(dtype=wp.vec3),
    bounds_hi: wp.array(dtype=wp.vec3),
    face_start: wp.array(dtype=wp.int32),
    normals: wp.array(dtype=wp.vec3),
    offsets: wp.array(dtype=wp.float32),
    margins: wp.array(dtype=wp.float32),
    inside: wp.array(dtype=wp.bool),
):
    i = wp.tid()
    p = points[i]
    result = int(0)  # noqa: UP018, RUF046 (warp needs int() to make a variable mutable in a loop)
    for g in range(R_world_geometry.shape[0]):
        margin = margins[g]
        local = wp.transpose(R_world_geometry[g]) * (p - t_world_geometry[g])
        lo = bounds_lo[g]
        hi = bounds_hi[g]
        if local[0] < lo[0] - margin or local[1] < lo[1] - margin or local[2] < lo[2] - margin:
            continue
        if local[0] > hi[0] + margin or local[1] > hi[1] + margin or local[2] > hi[2] + margin:
            continue
        in_hull = int(1)  # noqa: UP018, RUF046
        for f in range(face_start[g], face_start[g + 1]):
            if wp.dot(normals[f], local) > offsets[f] + margin:
                in_hull = 0
                break
        if in_hull == 1:
            result = 1
            break
    inside[i] = result == 1


class RobotCollisionHullsWarp:
    """The robot's collision hulls on a CUDA device. Call with a configuration and a warp array of points (in the
    robot's base frame) to get which points are inside any hull, grown by `margin_m` (or, for the links named in
    `link_margins_m`, by that link's margin)."""

    def __init__(self, robot: Robot, device: str):
        assert device.startswith("cuda"), f"device must be a CUDA device, got {device!r}"
        self.robot = robot
        self.device = device
        # (link name, geometry index within the link), in the order the flat arrays below use
        self.geometry_keys: list[tuple[str, int]] = []
        normals, offsets, lo, hi, face_start = [], [], [], [], [0]
        for link_name, geometries in robot._collision_hull_planes().items():
            for geometry_index, (n, o, bounds) in enumerate(geometries):
                self.geometry_keys.append((link_name, geometry_index))
                normals.append(n)
                offsets.append(o)
                lo.append(bounds[0])
                hi.append(bounds[1])
                face_start.append(face_start[-1] + len(n))
        assert len(self.geometry_keys) > 0, f"{robot.name} has no collision geometries"
        self.normals = wp.array(np.concatenate(normals).astype(np.float32), dtype=wp.vec3, device=device)
        self.offsets = wp.array(np.concatenate(offsets).astype(np.float32), dtype=wp.float32, device=device)
        self.bounds_lo = wp.array(np.stack(lo).astype(np.float32), dtype=wp.vec3, device=device)
        self.bounds_hi = wp.array(np.stack(hi).astype(np.float32), dtype=wp.vec3, device=device)
        self.face_start = wp.array(np.asarray(face_start, dtype=np.int32), dtype=wp.int32, device=device)
        self.R_world_geometry = wp.zeros(len(self.geometry_keys), dtype=wp.mat33, device=device)
        self.t_world_geometry = wp.zeros(len(self.geometry_keys), dtype=wp.vec3, device=device)
        self.margins = wp.zeros(len(self.geometry_keys), dtype=wp.float32, device=device)

    def __call__(
        self,
        q_dict: NP_Q_DICT_TYPE,
        points: wp.array,
        margin_m: float,
        link_margins_m: dict[str, float] | None = None,
    ) -> wp.array:
        """`(N,)` wp.bool array: which of the `(N,)` wp.vec3 `points` lie inside any collision hull at `q_dict`. Every
        hull is grown by `margin_m`, except those of the links in `link_margins_m` (link name -> margin), which use
        their own margin. Runs on warp's current stream for the device (wrap the call in `wp.ScopedStream` to choose
        it)."""
        assert points.dtype == wp.vec3, f"points must be a wp.vec3 array, got {points.dtype}"
        assert str(points.device) == self.device, f"points are on {points.device}, the hulls on {self.device}"
        assert margin_m >= 0.0, f"margin_m must be >= 0, got {margin_m}"
        link_margins_m = {} if link_margins_m is None else link_margins_m
        hull_links = {link_name for link_name, _ in self.geometry_keys}
        for link_name, link_margin_m in link_margins_m.items():
            assert link_name in hull_links, f"{link_name!r} has no collision geometry; links: {sorted(hull_links)}"
            assert link_margin_m >= 0.0, f"margin for {link_name!r} must be >= 0, got {link_margin_m}"
        margins = [link_margins_m.get(link_name, margin_m) for link_name, _ in self.geometry_keys]
        self.margins.assign(np.asarray(margins, dtype=np.float32))
        poses = self.robot.get_all_link_geometry_poses_non_batched(q_dict, use_visual=False, only_poses=True)
        T = np.stack([poses[link_name][geometry_index][2] for link_name, geometry_index in self.geometry_keys])
        self.R_world_geometry.assign(T[:, :3, :3].astype(np.float32))
        self.t_world_geometry.assign(T[:, :3, 3].astype(np.float32))
        inside = wp.empty(points.shape[0], dtype=wp.bool, device=self.device)
        if points.shape[0] == 0:
            return inside
        wp.launch(
            _points_in_hulls_kernel,
            dim=points.shape[0],
            inputs=(
                points,
                self.R_world_geometry,
                self.t_world_geometry,
                self.bounds_lo,
                self.bounds_hi,
                self.face_start,
                self.normals,
                self.offsets,
                self.margins,
            ),
            outputs=(inside,),
            device=self.device,
        )
        return inside
