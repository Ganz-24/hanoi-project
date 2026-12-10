"""ROS2 client using YorkCFR's generated service types; imports are deferred."""

import json
import math

from .config import Configuration, Pose, normalize_gripper_feedback

BRIDGE_PROTOCOL = "kinova-hanoi-cartesian-v1"


class Ros2Backend:
    def __init__(self, config: Configuration | None, namespace: str = "/hanoi_lab"):
        if config is not None and config.profile != "hardware":
            raise ValueError("ROS2 execution requires measured hardware configuration, not simulation geometry.")
        try:
            import rclpy
            from kinova_gen3_interfaces.srv import GetGripper, GetTool, SetGripper, SetTool
            from std_srvs.srv import Trigger
        except ImportError as error:
            raise RuntimeError("Source the lab's ROS2 and built YorkCFR workspaces first. "
                               "Offline commands do not require ROS2.") from error
        self.rclpy = rclpy
        self.config = config
        self.owns_context = not rclpy.ok()
        self.node = None
        self.clients = {}
        self.types = {"get_tool": GetTool, "set_tool": SetTool,
                      "get_gripper": GetGripper, "set_gripper": SetGripper,
                      "bridge_info": Trigger, "stop": Trigger}
        self.namespace = "/" + namespace.strip("/") if namespace.strip("/") else ""
        self.timeout = max(config.timeout_s, config.gripper_timeout_s) + 10 if config else 5
        if self.owns_context:
            rclpy.init(args=[])
        try:
            self.node = rclpy.create_node("hanoi_controller")
            if config is not None:
                info = self._call("bridge_info")
                details = json.loads(info.message)
                if not info.success or details.get("protocol") != BRIDGE_PROTOCOL:
                    raise RuntimeError("The lab bridge is unavailable or faulted.")
                if details.get("config_sha256") != config.fingerprint:
                    raise RuntimeError("Controller and bridge must use exactly the same calibration file.")
        except BaseException:
            self.close()
            raise

    def _call(self, name: str, **fields):
        if name not in self.clients:
            self.clients[name] = self.node.create_client(self.types[name], f"{self.namespace}/{name}")
        client = self.clients[name]
        if not client.wait_for_service(timeout_sec=min(self.timeout, 5.0)):
            raise RuntimeError(f"ROS2 service {self.namespace}/{name} was not found.")
        request = self.types[name].Request()
        for field, value in fields.items():
            setattr(request, field, float(value))
        future = client.call_async(request)
        self.rclpy.spin_until_future_complete(self.node, future, timeout_sec=self.timeout)
        if not future.done():
            future.cancel()  # Cancellation does not stop an already running robot operation.
            raise TimeoutError(f"Service {name} timed out; physical state may have changed.")
        result = future.result()
        if result is None:
            raise RuntimeError(f"Service {name} returned no result.")
        if hasattr(result, "status") and not result.status:
            raise RuntimeError(f"Bridge rejected or failed {name}; inspect its log.")
        return result

    def get_pose(self) -> Pose:
        result = self._call("get_tool")
        pose = Pose(*(float(getattr(result, key)) for key in
                      ("x", "y", "z", "theta_x", "theta_y", "theta_z")))
        if not all(math.isfinite(value) for value in pose.values()):
            raise RuntimeError("Robot returned invalid TCP feedback.")
        return pose

    def get_gripper(self) -> float:
        return normalize_gripper_feedback(float(self._call("get_gripper").value))

    def move_to(self, pose: Pose) -> None:
        self._call("set_tool", **dict(zip(
            ("x", "y", "z", "theta_x", "theta_y", "theta_z"), pose.values())))

    def set_gripper(self, target: float, accepted: tuple[float, float], simulated: float) -> float:
        self._call("set_gripper", value=target)
        return self.get_gripper()

    def stop(self) -> None:
        response = self._call("stop")
        if not response.success:
            raise RuntimeError(f"Robot stop was not acknowledged: {response.message}")

    def close(self) -> None:
        if self.node is not None:
            self.node.destroy_node()
            self.node = None
        if self.owns_context and self.rclpy.ok():
            self.rclpy.shutdown()
