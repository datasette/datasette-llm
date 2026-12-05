from click.testing import CliRunner
from datasette.cli import cli
import json
import pytest


@pytest.fixture
def llm_user_path(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_USER_PATH", str(tmp_path))
    return tmp_path


def test_datasette_llm_help(llm_user_path):
    result = CliRunner().invoke(cli, ["llm", "--help"])
    assert result.exit_code == 0, result.output
    assert "Usage: cli llm [OPTIONS] COMMAND [ARGS]..." in result.output
    assert "keys" in result.output


def test_datasette_llm_listed_in_datasette_help(llm_user_path):
    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0, result.output
    assert "  llm " in result.output


def test_datasette_llm_keys_set(llm_user_path):
    result = CliRunner().invoke(
        cli, ["llm", "keys", "set", "openai", "--value", "sk-test"]
    )
    assert result.exit_code == 0, result.output
    keys = json.loads((llm_user_path / "keys.json").read_text())
    assert keys["openai"] == "sk-test"


def test_datasette_llm_models_includes_installed_plugins(llm_user_path):
    result = CliRunner().invoke(cli, ["llm", "models"])
    assert result.exit_code == 0, result.output
    # llm-echo is installed in the dev environment
    assert "echo" in result.output
