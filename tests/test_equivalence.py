import json

import numpy as np

from h2r_bench import equivalence


def test_numbers_are_compared_within_the_tolerance_and_everything_else_exactly():
    assert equivalence.same_text('<geom size="0.1 2e-3" name="a_01"/>', '<geom size="0.10000001 2.0e-3" name="a_01"/>')
    assert not equivalence.same_text('<geom size="0.1"/>', '<geom size="0.101"/>')
    assert not equivalence.same_text('<geom size="0.1"/>', '<body size="0.1"/>')
    assert not equivalence.same_text("1 2", "1 2 3")
    assert equivalence.same_json({"a": [1.0, {"b": "x"}], "n": 3}, {"a": [1.0 + 1e-9, {"b": "x"}], "n": 3})
    assert not equivalence.same_json({"a": 1.0}, {"a": 1.1})
    assert not equivalence.same_json({"a": 1.0}, {"b": 1.0})
    assert not equivalence.same_json({"n": 3}, {"n": 4}) and not equivalence.same_json({"a": "x"}, {"a": "y"})


def demo(path, position, faces="f 1 2 3\n", piece="v 0 0 0\n"):
    (path / "meshes").mkdir(parents=True)
    np.savez(path / "reference.npz", part_pos_m=np.full((2, 1, 3), position, dtype=np.float32), frame=np.arange(2))
    (path / "scene.xml").write_text(f'<mujoco><geom pos="{position} 0 0"/></mujoco>')
    (path / "meshes/part_visual.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\n" + faces)
    (path / "meshes/part_collision_000.obj").write_text(piece)
    (path / "quality.json").write_text(json.dumps({"position": position}))
    from h2r_io.files import file_hashes
    (path / "demo.json").write_text(json.dumps({"files": file_hashes(path)}))
    return path


def test_demos_differing_like_two_machines_are_the_same_and_a_moved_reference_is_not(tmp_path):
    first = demo(tmp_path / "a", 0.5)
    # Last digits, the numbering of vertices in faces and the reports differ between machines.
    assert equivalence.demo_changes(first, demo(tmp_path / "b", 0.50000001, faces="f 3 1 2\n")) == []
    assert equivalence.demo_changes(first, demo(tmp_path / "c", 0.501)) == ["reference.npz", "scene.xml"]
    assert equivalence.demo_changes(first, demo(tmp_path / "d", 0.5, piece="v 0 0 1e-9\n")) == [
        "meshes/part_collision_000.obj"]
