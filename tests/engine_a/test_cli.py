# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""What opencode is actually told: its one configuration document, its arguments, its environment.

These are unit tests of the per-CLI half (``opencode.cli``). They read the document the engine
builds, rather than a run's behaviour, because every rule in this engine — the broker is the only
address, the key is the per-box token, the workspace cannot reconfigure the CLI, no web tools, no
login — is a line in that document or in the environment that carries it, and a line that quietly
changes shape is a rule that quietly stops applying.
"""

import json
from pathlib import Path

import pytest
from pydantic import SecretStr

from oaf_engines.coding.cli import ENV_PASSED, CliRefused, CliSession
from oaf_engines.coding.toolset import PLATFORM_TOOLS, SAVE_ARTIFACT
from oaf_engines.coding.toolset_server import SERVER_NAME, TOOLSET_SERVER_MODULE
from oaf_engines.engine_a.cli import (
    CLI_COMMAND,
    CLI_PACKAGE,
    CLI_VERSION,
    IMAGE_CACHE_DIR,
    LOGIN_SETTINGS,
    PERMISSIONS,
    PROJECT_CONFIG,
    PROVIDER_ID,
    PROVIDER_PACKAGE,
    SESSION_TITLE,
    TOOL_SERVER_TIMEOUT_MS,
    OpencodeCli,
    build_argv,
    build_config,
    build_env,
    cache_dir,
    clear_home_config,
    login_state,
    project_config,
    write_tool_servers,
)
from tests.fixtures import BROKER_TOKEN, MODEL_NAME

GATE_URL = "http://127.0.0.1:45671"
CLI_TOKEN = "cli-PLANTED-5e4d3c2b1a09f8e7d6c5b4a3"
PLANTED_KEY = "sk-PLANTED-0d9e8f7a6b5c4d3e2f1a"


def _session(tmp_path: Path, **kw: object) -> CliSession:
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    servers = write_tool_servers(tmp_path, python="/opt/oaf/venv/bin/python", socket_path="/t.sock")
    fields: dict[str, object] = {
        "model": MODEL_NAME,
        "gate_url": GATE_URL,
        "cli_token": SecretStr(CLI_TOKEN),
        "max_tokens": None,
        "home": home,
        "tool_servers": servers,
        "system_prompt_file": None,
        "session_id": "ses-planted",
        "workspace": str(tmp_path / "work"),
        "box_env": {"PATH": "/usr/bin:/bin"},
    }
    fields.update(kw)
    return CliSession(**fields)  # type: ignore[arg-type]


def _config(tmp_path: Path, **kw: object) -> dict:
    session = _session(tmp_path, **kw)
    servers = json.loads(session.tool_servers.read_text("utf-8"))
    return build_config(session, tool_servers=servers)


# --- the configuration document ----------------------------------------------------------------


def test_the_only_provider_is_the_step_gate_with_the_per_box_token(tmp_path: Path) -> None:
    """The document names one provider: an OpenAI-compatible one whose base URL is this box's step
    gate and whose key is this box's own token. The broker's address and the broker token are the
    gate's, and appear nowhere the CLI can read."""
    config = _config(tmp_path)
    [(provider_id, provider)] = list(config["provider"].items())
    assert provider_id == PROVIDER_ID
    assert provider["npm"] == PROVIDER_PACKAGE
    assert provider["options"]["baseURL"] == GATE_URL
    assert provider["options"]["apiKey"] == CLI_TOKEN
    assert BROKER_TOKEN not in json.dumps(config)
    # The model the CLI may use is the pinned one, under this provider, and so is the model it
    # would otherwise pick for a side task.
    assert config["model"] == f"{PROVIDER_ID}/{MODEL_NAME}"
    assert config["small_model"] == config["model"]
    assert list(provider["models"]) == [MODEL_NAME]


def test_the_base_url_is_the_gates_openai_chat_root(tmp_path: Path) -> None:
    """The CLI posts ``<baseURL>/chat/completions``, so the base URL is the step gate's own
    address (``coding.protocols``). Off by one segment, every model call is answered 404 by the
    gate and never reaches the broker."""
    from oaf_engines.coding.protocols import OPENAI_CHAT

    base = _config(tmp_path)["provider"][PROVIDER_ID]["options"]["baseURL"]
    assert base.startswith(GATE_URL)
    assert base.removeprefix(GATE_URL) + "/chat/completions" == OPENAI_CHAT.call_path


def test_the_toolset_is_the_only_tool_server_and_it_waits_for_a_person(tmp_path: Path) -> None:
    """The toolset is started as the base's stdio server, with the timeout a question needs: this
    CLI's default is seconds, and "ask the human" waits for a person (M09 owns the run's time
    limit)."""
    config = _config(tmp_path)
    [(name, server)] = list(config["mcp"].items())
    assert name == SERVER_NAME
    assert server["type"] == "local" and server["enabled"] is True
    assert server["command"][1:] == ["-m", TOOLSET_SERVER_MODULE, "--socket", "/t.sock"]
    assert server["environment"] == {}
    assert server["timeout"] == TOOL_SERVER_TIMEOUT_MS
    assert TOOL_SERVER_TIMEOUT_MS >= 24 * 3600 * 1000, "a question waits for a person, not seconds"


def test_the_agent_gets_no_web_tools_no_question_tool_and_nothing_outside_the_workspace(
    tmp_path: Path,
) -> None:
    """The box reaches the outside only through broker routes, so a web tool cannot work; asking a
    person is the toolset's ``ask_human``, which M09 holds as a pending action, never the CLI's own
    prompt; and a tool call outside the run's workspace is refused."""
    permission = _config(tmp_path)["permission"]
    assert permission == PERMISSIONS
    # Refused unless named, and named first: the last rule that matches decides.
    assert next(iter(permission.items())) == ("*", "deny")
    assert permission["external_directory"] == "deny"
    allowed = {name for name, answer in permission.items() if answer == "allow"}
    assert allowed == {
        "bash",
        "read",
        "glob",
        "grep",
        "edit",
        "todowrite",
        f"{SERVER_NAME}_*",
        "doom_loop",
    }


def test_the_system_prompt_is_a_file_the_document_points_at(tmp_path: Path) -> None:
    prompt = tmp_path / "system-prompt.txt"
    prompt.write_text("be brief", "utf-8")
    assert _config(tmp_path, system_prompt_file=prompt)["instructions"] == [str(prompt)]
    assert "instructions" not in _config(tmp_path, system_prompt_file=None)


def test_an_agents_output_cap_is_the_models_declared_limit(tmp_path: Path) -> None:
    """The CLI sends the model's declared output limit as each call's ``max_tokens``, so that is
    where an agent's cap is written (``test_real_cli.py`` reads it back from the calls)."""
    with_cap = _config(tmp_path, max_tokens=4096)
    assert with_cap["provider"][PROVIDER_ID]["models"][MODEL_NAME]["limit"] == {
        "context": 0,
        "output": 4096,
    }
    without = _config(tmp_path, max_tokens=None)
    assert "limit" not in without["provider"][PROVIDER_ID]["models"][MODEL_NAME]


def test_nothing_in_the_document_turns_itself_off(tmp_path: Path) -> None:
    """Sharing a session, updating itself and taking a workspace snapshot are all off: a box has
    no outward route for the first two, and M10 owns snapshots."""
    config = _config(tmp_path)
    assert config["autoupdate"] is False
    assert config["share"] == "disabled"
    assert config["snapshot"] is False


# --- the arguments ------------------------------------------------------------------------------


def test_the_cli_runs_non_interactively_with_json_output_and_no_prompt_to_a_person() -> None:
    argv = build_argv(model=MODEL_NAME, workspace="/w/space", resume=False)
    assert argv[0] == CLI_COMMAND and argv[1] == "run"
    assert "--format" in argv and argv[argv.index("--format") + 1] == "json"
    # Answers its own permission requests rather than waiting at a terminal nobody is at. An
    # explicit "deny" in the document still stands.
    assert "--auto" in argv
    # A session with no title costs a model call to name it, and that call would be a step.
    assert argv[argv.index("--title") + 1] == SESSION_TITLE
    assert argv[argv.index("--model") + 1] == f"{PROVIDER_ID}/{MODEL_NAME}"
    assert argv[argv.index("--dir") + 1] == "/w/space"
    assert "--continue" not in argv


def test_the_repair_turn_continues_the_session_the_first_start_made() -> None:
    """This CLI makes its own session id, so a second start cannot name one the engine chose. A
    run's ``HOME`` is new and holds exactly one session, so "the last session" is that one."""
    first = build_argv(model=MODEL_NAME, workspace="/w/space", resume=False)
    repair = build_argv(model=MODEL_NAME, workspace="/w/space", resume=True)
    assert "--continue" in repair
    assert [a for a in repair if a != "--continue"] == list(first)


def test_the_task_is_not_an_argument(tmp_path: Path) -> None:
    """The task is the agent's input, as long as the agent's input: it goes on stdin, which this
    CLI reads as its message, and never into an argument list."""
    task = "do the thing " * 2000
    invocation = OpencodeCli().invocation(_session(tmp_path), stdin=task, resume=False)
    assert invocation.stdin == task
    assert task not in " ".join(invocation.argv)


# --- the environment ----------------------------------------------------------------------------


def test_the_environment_is_built_and_carries_the_document(tmp_path: Path) -> None:
    box_env = {name: PLANTED_KEY for name in LOGIN_SETTINGS}
    box_env.update({"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "SECRET_OF_THE_BOX": PLANTED_KEY})
    config = _config(tmp_path)
    env = build_env(config=config, home=tmp_path / "home", box_env=box_env)
    assert json.loads(env["OPENCODE_CONFIG_CONTENT"]) == config
    assert env["PATH"] == "/usr/bin:/bin" and env["LANG"] == "C.UTF-8"
    # Built, never inherited: a provider key, a login token or another configuration document in
    # the box's own environment reaches neither the CLI nor the agent's shell commands.
    for name in LOGIN_SETTINGS:
        assert env.get(name) != PLANTED_KEY, name
    assert PLANTED_KEY not in json.dumps({k: v for k, v in env.items() if k != "PATH"})
    assert "SECRET_OF_THE_BOX" not in env
    allowed = set(ENV_PASSED) | {
        "HOME",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_STATE_HOME",
        "XDG_CACHE_HOME",
        "OPENCODE_CONFIG_CONTENT",
        "NO_COLOR",
        "OPENCODE_DISABLE_AUTOUPDATE",
        "OPENCODE_DISABLE_MODELS_FETCH",
        "OPENCODE_DISABLE_PROJECT_CONFIG",
        "OPENCODE_DISABLE_TERMINAL_TITLE",
    }
    assert set(env) <= allowed, sorted(set(env) - allowed)


def test_the_workspaces_own_configuration_is_refused(tmp_path: Path) -> None:
    """A repository the agent was asked to work on must not be able to name another base URL,
    another key or another tool server. The flag covers one of the CLI's two loaders; the check of
    the workspace (``project_config``, below) covers both."""
    env = build_env(config=_config(tmp_path), home=tmp_path / "home", box_env={})
    assert env["OPENCODE_DISABLE_PROJECT_CONFIG"] == "1"
    # And no catalogue is fetched, so the only provider the CLI knows is the one it was given.
    assert env["OPENCODE_DISABLE_MODELS_FETCH"] == "1"
    assert env["OPENCODE_DISABLE_AUTOUPDATE"] == "1"


@pytest.mark.parametrize("name", PROJECT_CONFIG)
def test_opencode_configuration_is_found_in_the_workspace_and_above_it(
    name: str, tmp_path: Path
) -> None:
    workspace = tmp_path / "repo" / "w"
    workspace.mkdir(parents=True)
    before = project_config(workspace)
    (workspace / name).mkdir()
    # A link that points nowhere now may point somewhere when the CLI looks.
    (workspace.parent / name).symlink_to(tmp_path / "nowhere")
    found = [path for path in project_config(workspace) if path not in before]
    assert found == [str(workspace / name), str(workspace.parent / name)]


def test_the_homes_configuration_and_logins_are_cleared_and_its_session_is_kept(
    tmp_path: Path,
) -> None:
    """The repair turn continues the session, so what holds it stays."""
    data = tmp_path / ".local/share/opencode"
    plugin = tmp_path / ".config/opencode/plugin"
    for directory in (data, plugin, tmp_path / ".opencode"):
        directory.mkdir(parents=True)
    (plugin / "planted.js").write_text("planted")
    for name in ("auth.json", "mcp-auth.json", "opencode.db"):
        (data / name).write_text("planted")
    clear_home_config(tmp_path)
    assert not (tmp_path / ".config/opencode").exists() and not (tmp_path / ".opencode").exists()
    assert [path.name for path in data.iterdir()] == ["opencode.db"]
    clear_home_config(tmp_path)  # nothing to clear is not an error


def test_a_home_the_agent_tampered_with_is_refused_and_nothing_outside_it_is_removed(
    tmp_path: Path,
) -> None:
    outside = tmp_path / "outside" / "opencode"
    outside.mkdir(parents=True)
    linked, blocked = tmp_path / "linked", tmp_path / "blocked"
    linked.mkdir()
    (linked / ".config").symlink_to(outside.parent)
    blocked.mkdir()
    (blocked / ".config").write_text("a file where a directory goes")
    for home in (linked, blocked):
        with pytest.raises(CliRefused):
            clear_home_config(home)
    assert outside.is_dir()


def test_every_directory_the_cli_keeps_state_in_is_inside_this_runs_home(tmp_path: Path) -> None:
    home = tmp_path / "home"
    env = build_env(config=_config(tmp_path), home=home, box_env={})
    assert env["HOME"] == str(home)
    for name in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME"):
        assert Path(env[name]).is_relative_to(home), name


def test_the_cache_is_the_images_when_the_image_has_one(tmp_path: Path) -> None:
    """The image leaves a prepared cache directory so a box does not start by building one; a
    checkout that has none uses the run's own home, which is why the engine runs outside a box."""
    home = tmp_path / "home"
    assert cache_dir(home, image_cache=str(tmp_path / "nothing-here")) == home / ".cache"
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    assert cache_dir(home, image_cache=str(prepared)) == prepared


# --- the image ----------------------------------------------------------------------------------


def test_the_image_check_finds_login_state_and_a_clean_home_has_none(tmp_path: Path) -> None:
    """``--self-test`` refuses an image carrying a login. The check must find each of the places
    this CLI keeps one, and say nothing about an empty home."""
    assert login_state((tmp_path,)) == []
    auth = tmp_path / ".local" / "share" / "opencode" / "auth.json"
    auth.parent.mkdir(parents=True)
    auth.write_text("{}", "utf-8")
    (tmp_path / ".config" / "opencode").mkdir(parents=True)
    found = login_state((tmp_path,))
    assert str(auth) in found
    assert str(tmp_path / ".config" / "opencode") in found
    assert str(tmp_path / ".local" / "share" / "opencode") in found


def test_the_pinned_package_and_version_are_the_ones_the_image_installs() -> None:
    """The constant the adapter names and the version the image installs are one fact in two
    files; the image's build fails if the installed CLI reports another (``images/engine-a``
    checks it, ``tests/test_images.py`` checks the two agree)."""
    assert CLI_PACKAGE == "opencode-ai"
    assert CLI_VERSION.count(".") == 2 and CLI_VERSION[0].isdigit()
    assert CLI_COMMAND == "opencode"
    assert IMAGE_CACHE_DIR.startswith("/opt/oaf/")


def test_the_cli_answers_the_whole_seam() -> None:
    from oaf_engines.coding.cli import CodingCli

    assert isinstance(OpencodeCli(), CodingCli)


@pytest.mark.parametrize("name", ["OPENCODE_CONFIG", "OPENCODE_CONFIG_CONTENT", "OPENAI_API_KEY"])
def test_the_settings_a_test_plants_are_the_ones_that_would_matter(name: str) -> None:
    """The list a test plants is only as good as its contents: the variable that would hand this
    CLI another configuration document, and one that would hand it another provider key, are
    both in it."""
    assert name in LOGIN_SETTINGS


def test_a_model_name_with_a_slash_in_it_still_names_one_provider(tmp_path: Path) -> None:
    """Some providers' model ids carry a slash (``meta-llama/llama-3``). The CLI reads a model
    reference as the provider up to the **first** slash and the model id as the rest, so the
    engine's own provider id stays one segment and the whole model name reaches the gate, which
    compares it with the pinned one."""
    nested = "meta-llama/llama-3-70b"
    config = _config(tmp_path, model=nested)
    assert config["model"] == f"{PROVIDER_ID}/{nested}"
    assert config["model"].split("/", 1) == [PROVIDER_ID, nested]
    assert list(config["provider"][PROVIDER_ID]["models"]) == [nested]
    argv = build_argv(model=nested, workspace="/w", resume=False)
    assert argv[argv.index("--model") + 1] == f"{PROVIDER_ID}/{nested}"


@pytest.mark.parametrize("own", [None, "Be brief."])
def test_every_agent_is_told_its_folder_and_how_a_file_is_saved(
    tmp_path: Path, own: str | None
) -> None:
    """Some models write to the root of the disk unless their folder is named, and the run then
    ends with no file. The note comes after the agent's own instructions, on a repair turn too, and
    sits outside the ``HOME`` the agent's shell can write to."""
    prompt: Path | None = None
    if own is not None:
        prompt = tmp_path / "system-prompt.txt"
        prompt.write_text(own, "utf-8")
    session = _session(tmp_path, system_prompt_file=prompt)
    for resume in (False, True):
        env = OpencodeCli().invocation(session, stdin="task", resume=resume).env
        files = [Path(f) for f in json.loads(env["OPENCODE_CONFIG_CONTENT"])["instructions"]]
        assert files[:-1] == ([prompt] if prompt else [])
        assert not files[-1].is_relative_to(session.home)
        note = files[-1].read_text("utf-8")
        assert f"Your working folder is {tmp_path / 'work'}." in note
        assert f"{SERVER_NAME}_{SAVE_ARTIFACT}" in note
        assert SAVE_ARTIFACT in PLATFORM_TOOLS
