"""Python side of the DDS bridge: thin ctypes wrapper around dds/build/libgo2_dds.so.

Importing this module does not pull in USD or any Isaac package, so it is safe to import
before the simulator starts.
"""

from __future__ import annotations

import ctypes
import os

import numpy as np

NUM_MOTORS = 12

# Unitree SDK motor order, as used in rt/lowcmd and rt/lowstate.
SDK_JOINT_NAMES = [
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
]  # fmt: skip

_DEFAULT_LIB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dds", "build", "libgo2_dds.so")
_F32P = ctypes.POINTER(ctypes.c_float)
_F64P = ctypes.POINTER(ctypes.c_double)


def _ptr(array: np.ndarray):
    return array.ctypes.data_as(_F32P)


class Go2Dds:
    """Receives motor commands (rt/lowcmd) and publishes robot state (rt/lowstate, rt/sportmodestate)."""

    def __init__(self, domain_id: int = 0, interface: str = "lo", lib_path: str = _DEFAULT_LIB):
        if not os.path.isfile(lib_path):
            raise FileNotFoundError(f"{lib_path} not found. Build it: cmake -S go2_twin/dds -B go2_twin/dds/build && "
                                    "cmake --build go2_twin/dds/build")
        self._lib = ctypes.CDLL(lib_path, mode=ctypes.RTLD_LOCAL)
        self._lib.go2dds_init.argtypes = [ctypes.c_int, ctypes.c_char_p]
        self._lib.go2dds_init.restype = ctypes.c_int
        self._lib.go2dds_get_cmd.argtypes = [_F32P] * 5
        self._lib.go2dds_get_cmd.restype = ctypes.c_int
        self._lib.go2dds_set_state.argtypes = [_F32P] * 8 + [ctypes.c_uint32]
        self._lib.go2dds_set_state.restype = None
        self._lib.go2dds_publish_cloud.argtypes = [ctypes.c_char_p, ctypes.c_double, _F32P, ctypes.c_uint32]
        self._lib.go2dds_publish_cloud.restype = None
        self._lib.go2dds_publish_odom.argtypes = [ctypes.c_double] + [_F64P] * 4
        self._lib.go2dds_publish_odom.restype = None
        self._lib.go2dds_take_reset.restype = ctypes.c_int
        if self._lib.go2dds_init(domain_id, interface.encode()) != 0:
            raise RuntimeError(f"DDS init failed (domain {domain_id}, interface {interface!r}).")
        # command buffers, SDK motor order
        self.q = np.zeros(NUM_MOTORS, np.float32)
        self.dq = np.zeros(NUM_MOTORS, np.float32)
        self.kp = np.zeros(NUM_MOTORS, np.float32)
        self.kd = np.zeros(NUM_MOTORS, np.float32)
        self.tau = np.zeros(NUM_MOTORS, np.float32)

    def read_command(self) -> bool:
        """Refresh ``q, dq, kp, kd, tau`` with the newest command. Returns False if no controller is sending."""
        return bool(
            self._lib.go2dds_get_cmd(_ptr(self.q), _ptr(self.dq), _ptr(self.kp), _ptr(self.kd), _ptr(self.tau))
        )

    def publish_state(self, q, dq, tau, quat_wxyz, gyro, acc, pos, vel, time_s: float) -> None:
        """Publish the robot state. Joint arrays are in SDK motor order; see dds/go2_dds.cpp for units and frames."""
        arrays = [np.ascontiguousarray(a, np.float32) for a in (q, dq, tau, quat_wxyz, gyro, acc, pos, vel)]
        self._lib.go2dds_set_state(*[_ptr(a) for a in arrays], ctypes.c_uint32(int(round(time_s * 1000.0)) & 0xFFFFFFFF))

    def publish_cloud(self, points_xyz, stamp_s: float, frame_id: str = "hesai_lidar", intensity=None) -> None:
        """Publish a lidar scan as sensor_msgs/PointCloud2 on rt/lidar_points (ROS 2 topic /lidar_points).

        ``points_xyz`` is (N, 3) [m] in the sensor frame; ``intensity`` is (N,) or None (then 0).
        """
        points_xyz = np.asarray(points_xyz, np.float32)
        xyzi = np.zeros((points_xyz.shape[0], 4), np.float32)
        xyzi[:, :3] = points_xyz
        if intensity is not None:
            xyzi[:, 3] = intensity
        self._lib.go2dds_publish_cloud(frame_id.encode(), float(stamp_s), _ptr(xyzi), xyzi.shape[0])

    def publish_odom(self, pos, quat_xyzw, lin_vel_b, ang_vel_b, stamp_s: float) -> None:
        """Publish nav_msgs/Odometry on rt/odom (ROS 2 topic /odom): base_link in the odom frame."""
        arrays = [np.ascontiguousarray(a, np.float64) for a in (pos, quat_xyzw, lin_vel_b, ang_vel_b)]
        self._lib.go2dds_publish_odom(float(stamp_s), *[a.ctypes.data_as(_F64P) for a in arrays])

    def reset_requested(self) -> bool:
        """True once after the controller asked to put the robot back on its feet (key R, topic rt/twin_reset)."""
        return bool(self._lib.go2dds_take_reset())

    def close(self) -> None:
        self._lib.go2dds_shutdown()
