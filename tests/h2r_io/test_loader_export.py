from h2r_bench.loader import check_loader, export_loader


def test_exported_loader_matches_until_it_is_edited(tmp_path):
    copy = export_loader(tmp_path)
    assert copy == tmp_path / "h2r_io" and check_loader(copy) == []
    (copy / "task.py").write_text("# local change\n")
    (copy / "extra.py").write_text("")
    assert check_loader(copy) == ["extra.py", "task.py"]
