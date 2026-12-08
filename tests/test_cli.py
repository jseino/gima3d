"""The command-line interface must report successful verification as success."""
import json

import pytest

from gima3d.cli import main
from gima3d import frozen


@pytest.mark.parametrize("command,function,status,extra", [
    ("verify-input", "verify_input", "verified", []),
    ("export-input", "export_input", "exported", ["--output", "unused.zip"]),
])
def test_successful_input_commands_have_zero_exit(monkeypatch, capsys, command, function, status, extra):
    monkeypatch.setattr(frozen, function, lambda *a, **k: {"status": status})
    assert main([command, "--input-dir", "unused", *extra]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == status


def test_missing_input_exits_with_actionable_message(tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        main(["verify-input", "--input-dir", str(tmp_path / "missing")])
    assert error.value.code == 2
    assert "does not exist" in capsys.readouterr().err
