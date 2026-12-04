"""Initial contact acceptance and named failures."""
from types import SimpleNamespace

import numpy as np
import pytest

from h2r_bench.evaluation.backends.unisim import PhysicsBatch
from h2r_bench.evaluation.initialization import InitialCollisionError, check_initial_collisions


@pytest.mark.parametrize("other", ["table", "other_hand", "same_hand_finger"])
def test_initial_collisions_include_scene_objects_and_self_collision(other):
    mujoco = pytest.importorskip("mujoco")
    # Both hands are independent moving bodies; this is an enabled self-collision pair.
    joint = '<joint name="other_joint" type="slide" axis="0 0 1"/>' if other != "table" else ""
    xml = f"""<mujoco><worldbody>
      <body name="hand"><joint name="hand_joint" type="slide" axis="0 0 1"/>
        <geom name="hand_collision" type="box" size=".05 .05 .05"/></body>
      <body name="{other}" pos="0 0 .07">{joint}
        <geom name="{other}_collision" type="box" size=".05 .05 .05"/></body>
    </worldbody></mujoco>"""
    if other == "same_hand_finger":
        xml = """<mujoco><worldbody><body name="hand">
          <joint name="hand_joint" type="slide" axis="0 0 1"/>
          <geom name="hand_collision" type="box" size=".05 .05 .05"/>
          <body name="middle" pos="0 0 .035"><joint name="middle_joint"/>
            <geom type="sphere" size=".001" contype="0" conaffinity="0"/>
            <body name="same_hand_finger" pos="0 0 .035"><joint name="finger_joint"/>
              <geom name="same_hand_finger_collision" type="box" size=".05 .05 .05"/>
            </body></body></body></worldbody></mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    physics = PhysicsBatch.__new__(PhysicsBatch)
    physics.model = model
    physics.effective_models = None
    physics.names = physics.scalar_joints = ["hand_joint"]
    physics.pose_joints, physics.width = [], 1
    physics.layout = {"hand_joint": (slice(0, 1), slice(0, 1))}
    physics.q_indices = [0]
    physics.default_qpos = lambda: model.qpos0.copy()
    physics.task = {"initialization": {"max_penetration_m": .02}}
    with pytest.raises(InitialCollisionError) as caught:
        physics.initialization({"hand_joint": 0})
    assert caught.value.diagnostics["threshold_m"] == .02
    (collision,) = caught.value.diagnostics["collisions"]  # Four contact points are one geom pair.
    assert {collision["body_a"], collision["body_b"]} == {"hand", other}
    assert collision["penetration_m"] == pytest.approx(.03)
    physics.task["initialization"]["max_penetration_m"] = .04
    physics.initialization({"hand_joint": 0})
    # Exact boundary uses strict >, rather than rejecting allowed contact.
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    check_initial_collisions(model, data, max(-c.dist for c in data.contact))


def test_all_exceeding_pairs_are_reported_with_deepest_contact():
    model = SimpleNamespace(geom_bodyid=np.array([0, 1, 2]),
        body=lambda i: SimpleNamespace(name=["world", "hand", "object"][i]),
        geom=lambda i: SimpleNamespace(name=["table", "palm", "object_mesh"][i]))
    data = SimpleNamespace(contact=[SimpleNamespace(geom1=a, geom2=b, dist=-depth, pos=np.zeros(3))
                                   for a, b, depth in [(0, 1, .025), (0, 1, .03), (1, 2, .04), (0, 2, .02)]])
    with pytest.raises(InitialCollisionError) as caught:
        check_initial_collisions(model, data, .02)
    assert [c["penetration_m"] for c in caught.value.diagnostics["collisions"]] == [.04, .03]
