"""A project-specific ROS2 bridge using the YorkCFR service definitions."""

import argparse
import getpass
import json
import math
import os
import threading

from .config import Configuration, Pose
from .kortex_driver import KortexDriver
from .ros2_backend import BRIDGE_PROTOCOL


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Measured hardware JSON calibration")
    parser.add_argument("--ip", required=True, help="Actual robot IP; no connection is made by offline commands")
    parser.add_argument("--username", default="admin")
    parser.add_argument("--namespace", default="/hanoi_lab")
    args = parser.parse_args(argv)
    try:
        config = Configuration.load(args.config)
        if config.profile != "hardware":
            raise ValueError("The bridge refuses simulation geometry.")
        import rclpy
        from rclpy.callback_groups import ReentrantCallbackGroup
        from rclpy.executors import MultiThreadedExecutor
        from rclpy.node import Node
        from kinova_gen3_interfaces.srv import GetGripper, GetTool, SetGripper, SetTool
        from std_srvs.srv import Trigger
    except (ImportError, ValueError, OSError) as error:
        print(f"Cannot start lab bridge: {error}")
        return 2
    password = os.environ.get("KINOVA_PASSWORD") or getpass.getpass("Robot password: ")
    driver = None
    node = None
    executor = None
    rclpy.init(args=[])
    try:
        driver = KortexDriver(config, args.ip, args.username, password)

        class Bridge(Node):
            def __init__(self):
                super().__init__("hanoi_lab_bridge", namespace=args.namespace)
                self.command_lock = threading.Lock()
                group = ReentrantCallbackGroup()
                for service, name, callback in (
                    (GetTool, "get_tool", self.get_tool),
                    (SetTool, "set_tool", self.set_tool),
                    (GetGripper, "get_gripper", self.get_gripper),
                    (SetGripper, "set_gripper", self.set_gripper),
                    (Trigger, "bridge_info", self.info),
                    (Trigger, "stop", self.stop),
                ):
                    self.create_service(service, name, callback, callback_group=group)

            def fail(self, error):
                self.get_logger().error(str(error))
                try:
                    driver.stop()
                except Exception as stop_error:
                    self.get_logger().error(f"Stop request failed: {stop_error}")

            def get_tool(self, request, response):
                try:
                    values = driver.get_pose().values()
                except Exception as error:
                    self.fail(error)
                    values = [math.nan] * 6
                for key, value in zip(("x", "y", "z", "theta_x", "theta_y", "theta_z"), values):
                    setattr(response, key, value)
                return response

            def get_gripper(self, request, response):
                try:
                    response.value = driver.get_gripper()
                except Exception as error:
                    self.fail(error)
                    response.value = math.nan
                return response

            def command(self, operation, response):
                if not self.command_lock.acquire(blocking=False):
                    response.status = False
                    return response
                try:
                    if driver.faulted:
                        raise RuntimeError("Bridge fault is latched; automatic continuation is disabled.")
                    operation()
                    response.status = not driver.faulted
                except Exception as error:
                    self.fail(error)
                    response.status = False
                finally:
                    self.command_lock.release()
                return response

            def set_tool(self, request, response):
                pose = Pose(request.x, request.y, request.z,
                            request.theta_x, request.theta_y, request.theta_z)
                return self.command(lambda: driver.move_to(pose), response)

            def set_gripper(self, request, response):
                return self.command(lambda: driver.set_gripper(request.value), response)

            def info(self, request, response):
                response.success = not driver.faulted
                response.message = json.dumps({"protocol": BRIDGE_PROTOCOL,
                                               "config_sha256": config.fingerprint})
                return response

            def stop(self, request, response):
                try:
                    driver.stop()
                    response.success, response.message = True, "Stop requested; bridge fault latched."
                except Exception as error:
                    response.success, response.message = False, str(error)
                return response

        node = Bridge()
        executor = MultiThreadedExecutor(num_threads=3)
        executor.add_node(node)
        node.get_logger().info("Bridge ready. Connection did not home or move the robot.")
        executor.spin()
    except KeyboardInterrupt:
        pass
    except Exception as error:
        print(f"Lab bridge failed: {error}")
        return 2
    finally:
        if driver is not None:
            try:
                driver.stop()
            except Exception:
                pass
        if executor is not None:
            executor.shutdown(timeout_sec=max(config.timeout_s, config.gripper_timeout_s) + 5)
        if node is not None:
            node.destroy_node()
        if driver is not None:
            driver.close()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
