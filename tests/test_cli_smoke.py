import subprocess
import sys


def test_cli_help():
    cmd = [sys.executable, "-m", "bave", "--help"]
    p = subprocess.run(cmd, capture_output=True, text=True)
    assert p.returncode == 0
    assert "BaVE CLI" in p.stdout or "BaVE CLI" in p.stderr
