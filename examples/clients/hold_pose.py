"""Minimal h2r-bench controller: connect, start, then hold one robot pose until the episodes end.

It uses only the Python standard library, so it runs in any environment. It is a protocol
example and a smoke test, not a retargeting method: the hands never touch the object, so the
task is expected to fail. Replace `initial_pose` and `next_targets` with your controller.
A method that vendors the h2r_io loader can use `h2r_io.client` for the same messages.

    python examples/clients/hold_pose.py --socket /tmp/h2r-eval.sock --method hold-pose
"""

import argparse
import json
import socket
import struct

PROTOCOL = "h2r-evaluation-v2"
CONTROL_HZ = 30.0  # This controller's own rate.


def send(stream, message):
    payload = json.dumps(message, allow_nan=False).encode()
    stream.sendall(struct.pack(">I", len(payload)) + payload)  # 4-byte big-endian length + UTF-8 JSON


def receive(stream):
    def read(count):
        data = b""
        while len(data) < count:
            chunk = stream.recv(count - len(data))
            if not chunk:
                raise ConnectionError("Evaluation server closed the connection")
            data += chunk
        return data

    message = json.loads(read(struct.unpack(">I", read(4))[0]))
    if message.get("type") == "error":
        raise RuntimeError(f"Server rejected the request: {message['message']}")
    return message


def initial_pose(hello, height_m):
    """Named targets: each wrist above the table (if any), every other joint at 0 within its range.

    A `pose` joint (a free-floating wrist) takes its world pose [x, y, z, qw, qx, qy, qz]: here above the
    table, unrotated, the hands 0.3 m apart along y in joint order.
    """
    table = hello.get("environment", {}).get("table", {}).get("pos_m")
    center = table or [0.0, 0.0, 0.0]
    poses = [name for name, control in zip(hello["joint_names"], hello["joint_controls"]) if control == "pose"]
    pose = {}
    for name, bounds, limited, control in zip(hello["joint_names"], hello["ctrl_range"], hello["ctrl_limited"],
                                              hello["joint_controls"]):
        if control == "pose":
            offset = 0.3 * (poses.index(name) - (len(poses) - 1) / 2)
            pose[name] = [center[0], center[1] + offset, center[2] + height_m, 1.0, 0.0, 0.0, 0.0]
            continue
        pose[name] = min(max(0.0, bounds[0]), bounds[1]) if limited else 0.0
    return pose


def next_targets(frame, pose, controls):
    """Called once per control period with the episode's latest observation.

    Position joints get positions, pose joints poses; velocity joints (a mobile base) get velocities, here zero.
    """
    return {name: 0.0 if controls[name] == "velocity" else value for name, value in pose.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--socket", required=True, help="Socket path given to evaluate-server")
    parser.add_argument("--method", default="hold-pose", help="Method identity recorded in the rollout")
    parser.add_argument("--case", help="Suite case being evaluated; a real method loads this case's checkpoint")
    parser.add_argument("--height-m", type=float, default=0.35, help="Wrist height above the table")
    args = parser.parse_args()

    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        if hello.get("protocol") != PROTOCOL:
            raise RuntimeError(f"Unsupported protocol: {hello.get('protocol')}")
        pose = initial_pose(hello, args.height_m)
        controls = dict(zip(hello["joint_names"], hello["joint_controls"]))
        send(stream, {
            "type": "start", "task_id": hello["task_id"],
            # The binding must match the task; it records which controller produced the rollout.
            "binding": {"demo_id": hello["demo_id"], "robot_id": hello["robot_id"],
                        "method": args.method, "controller": {"name": "examples/clients/hold_pose.py"}},
            # Declare every body you will read from frames; [] means joint and object states only.
            # The control period is this controller's choice and must be a whole number of hello["dt_s"]
            # physics steps: frames arrive, and commands are due, once per period.
            "requirements": {"bodies": [], "contacts": False, "control_dt_s": 1 / CONTROL_HZ},
            "initial_robot": {e["episode_id"]: pose for e in hello["episodes"]},
        })
        frames = receive(stream)
        while not frames["done"]:
            # Every still-active episode needs a command stamped with its current tick.
            send(stream, {"type": "step", "commands": {
                f["episode_id"]: {"tick": f["tick"], "joint_targets": next_targets(f, pose, controls)}
                for f in frames["episodes"] if not f["done"]}})
            frames = receive(stream)
        for f in frames["episodes"]:
            print(f"episode {f['episode_id']} (seed {f['seed']}): {f.get('reason')} at tick {f['tick']}")


if __name__ == "__main__":
    main()
