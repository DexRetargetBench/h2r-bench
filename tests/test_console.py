"""Commands whose result line is captured by a shell keep library output off stdout."""

import subprocess
import sys

import pytest

# A stand-in for preprocessing or robot preparation: Python, C (buffered stdio), a child process and a
# directly written descriptor all print to fd 1.
NOISY = '''
import ctypes, os, subprocess, sys

def noisy(*_arguments, **_options):
    print("python noise")
    ctypes.CDLL(None).printf(b"c noise\\n")
    subprocess.run([sys.executable, "-c", "print('child noise')"], check=True)
    os.write(1, b"descriptor noise\\n")
    return "/result/path"
'''

COMMANDS = {
    "prepare-suite": "import h2r_bench.suite as module\nmodule.prepare_suite = noisy\n"
                     "module.main(['suite_version=v0.4'])",
    "prepare-robot": "import h2r_bench.robots.model as module\nmodule.prepare_robot = noisy\n"
                     "module.main(['suite_version=v0.4', 'output_root=' + sys.argv[1]])",
    "preprocess-human-demo": "import h2r_bench.preprocess.pipeline as module\nmodule.preprocess_human_demo = noisy\n"
                             "from h2r_bench.preprocess.cli import preprocess\n"
                             "preprocess(['suite_version=v0.4', 'dataset=taco', 'profile=seq_20230930_121'])",
}


def run(script, *arguments):
    return subprocess.run([sys.executable, "-c", script, *map(str, arguments)], capture_output=True, text=True)


@pytest.mark.parametrize("command", COMMANDS)
def test_stdout_holds_only_the_result_line(command, tmp_path):
    pytest.importorskip("hydra")
    result = run(NOISY + COMMANDS[command], tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "/result/path\n"
    for noise in ("python", "c", "child", "descriptor"):
        assert f"{noise} noise" in result.stderr


@pytest.mark.parametrize("module", ["h2r_bench.suite", "h2r_bench.robots.model"])
def test_help_and_a_missing_version_print_the_usage(module):
    pytest.importorskip("hydra")
    script = f"import sys\nfrom {module} import main\nmain(sys.argv[1:])"
    shown = run(script, "--help")
    assert shown.returncode == 0 and "suite_version=<version>" in shown.stdout and not shown.stderr
    missing = run(script, "--cfg", "job")
    assert missing.returncode == 1 and "No suite version given" in missing.stderr
    assert "suite_version=<version>" in missing.stderr and "Traceback" not in missing.stderr


@pytest.mark.parametrize("module", ["h2r_bench.suite", "h2r_bench.robots.model"])
def test_cfg_job_prints_the_configuration_with_the_version_anywhere(module):
    pytest.importorskip("hydra")
    script = f"import sys\nfrom {module} import main\nmain(sys.argv[1:])"
    for arguments in (["--cfg", "job", "suite_version=v0.4"], ["suite_version=v0.4", "--cfg", "job"]):
        shown = run(script, *arguments)
        assert shown.returncode == 0, shown.stderr
        assert "suite_version: v0.4" in shown.stdout
