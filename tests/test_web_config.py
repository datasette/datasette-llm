import json

import pytest
from datasette.app import Datasette

from datasette_llm import LLM, ModelNotFoundError, web_config


def make_datasette(config=None, **kwargs):
    plugin_config = {"require_keys": False}
    plugin_config.update(config or {})
    ds = Datasette(
        memory=True, config={"plugins": {"datasette-llm": plugin_config}}, **kwargs
    )
    ds.root_enabled = True
    return ds


def root_cookies(ds):
    return {"ds_actor": ds.client.actor_cookie({"id": "root"})}


async def post(ds, data, cookies=None):
    """Submit the form the way a browser would, with every field present."""
    cookies = cookies or root_cookies(ds)
    page = await ds.client.get("/-/llm", cookies=cookies)
    assert page.status_code == 200
    store = web_config.stored(ds)
    fields = [("version", str(store.version))]
    fields.extend(data)
    form = {}
    for name, value in fields:
        form.setdefault(name, []).append(value)
    return await ds.client.post("/-/llm", data=form, cookies=cookies)


@pytest.mark.asyncio
async def test_requires_permission():
    ds = make_datasette()
    await ds.invoke_startup()
    assert (await ds.client.get("/-/llm")).status_code == 403
    cookies = {"ds_actor": ds.client.actor_cookie({"id": "someone"})}
    assert (await ds.client.get("/-/llm", cookies=cookies)).status_code == 403
    assert (await ds.client.post("/-/llm", cookies=cookies)).status_code == 403
    response = await ds.client.get("/-/llm", cookies=root_cookies(ds))
    assert response.status_code == 200
    assert "Manage LLMs" in response.text


@pytest.mark.asyncio
async def test_permission_can_be_granted():
    ds = Datasette(
        memory=True,
        config={"permissions": {"manage-llm-models": {"id": "editor"}}},
    )
    await ds.invoke_startup()
    cookies = {"ds_actor": ds.client.actor_cookie({"id": "editor"})}
    response = await ds.client.get("/-/llm", cookies=cookies)
    assert response.status_code == 200
    menu = await ds.client.get("/", cookies=cookies)
    assert 'href="/-/llm"' in menu.text
    anon_menu = await ds.client.get("/")
    assert 'href="/-/llm"' not in anon_menu.text


@pytest.mark.asyncio
async def test_every_model_except_hidden_ones():
    ds = make_datasette()
    await ds.invoke_startup()
    response = await post(
        ds,
        [
            ("action", "save"),
            ("mode", "all"),
            ("default_model", "echo"),
            ("blocked_models", "gpt-4o"),
            # Ignored: the chosen list only applies to "only these models"
            ("models", "gpt-4.1"),
        ],
    )
    assert response.status_code == 302
    assert web_config.stored(ds).config == {
        "default_model": "echo",
        "blocked_models": ["gpt-4o"],
    }
    llm = LLM(ds)
    assert (await llm.model()).model_id == "echo"
    ids = [m.model_id for m in await llm.models()]
    assert "gpt-4.1" in ids and "gpt-4o" not in ids
    with pytest.raises(ModelNotFoundError):
        await llm.model("gpt-4o")


@pytest.mark.asyncio
async def test_only_chosen_models():
    ds = make_datasette()
    await ds.invoke_startup()
    await post(
        ds,
        [
            ("action", "save"),
            ("mode", "only"),
            ("models", "gpt-4.1"),
            ("models", "echo"),
            ("default_model", "echo"),
            # Ignored: hidden models only apply to "every installed model"
            ("blocked_models", "gpt-4.1"),
        ],
    )
    assert web_config.stored(ds).config == {
        "default_model": "echo",
        "models": ["gpt-4.1", "echo"],
    }
    llm = LLM(ds)
    assert [m.model_id for m in await llm.models()] == ["echo", "gpt-4.1"]


@pytest.mark.asyncio
async def test_only_mode_needs_a_model():
    ds = make_datasette()
    await ds.invoke_startup()
    response = await post(ds, [("action", "save"), ("mode", "only")])
    assert response.status_code == 302
    assert web_config.stored(ds).version == 0


@pytest.mark.asyncio
async def test_purpose_settings():
    ds = make_datasette({"purposes": {"extract": {}}})
    await ds.invoke_startup()
    await post(
        ds,
        [
            ("action", "save"),
            ("mode", "only"),
            ("models", "echo"),
            ("purpose:extract:model", "gpt-4.1-mini"),
            ("purpose:extract:models", "gpt-4.1"),
            ("purpose:extract:blocked_models", "echo"),
        ],
    )
    assert web_config.stored(ds).config["purposes"] == {
        "extract": {
            "model": "gpt-4.1-mini",
            "models": ["gpt-4.1"],
            "blocked_models": ["echo"],
        }
    }
    llm = LLM(ds)
    assert (await llm.model(purpose="extract")).model_id == "gpt-4.1-mini"
    assert [m.model_id for m in await llm.models(purpose="extract")] == [
        "gpt-4.1-mini",
        "gpt-4.1",
    ]
    assert [m.model_id for m in await llm.models()] == ["echo"]


@pytest.mark.asyncio
async def test_yaml_settings_win_and_are_shown_locked():
    ds = make_datasette(
        {
            "default_model": "gpt-4.1",
            "purposes": {"extract": {"models": ["echo"]}},
        }
    )
    await ds.invoke_startup()
    page = await ds.client.get("/-/llm", cookies=root_cookies(ds))
    assert ' name="default_model"' not in page.text
    assert ' name="purpose:extract:model"' in page.text

    extract = page.text.split('data-purpose="extract"', 1)[1].split("</div>", 1)[0]
    assert 'data-models-locked="1"' in extract
    assert "data-yaml-blocked=" in extract
    assert ' name="purpose:extract:models"' not in page.text
    # A crafted form can't override them either
    await post(
        ds,
        [
            ("action", "save"),
            ("default_model", "echo"),
            ("purpose:extract:models", "gpt-4o"),
            ("purpose:extract:model", "echo"),
        ],
    )
    assert web_config.stored(ds).config == {"purposes": {"extract": {"model": "echo"}}}
    llm = LLM(ds)
    assert (await llm.model()).model_id == "gpt-4.1"
    assert (await llm.model(purpose="extract")).model_id == "echo"
    assert "gpt-4o" not in [m.model_id for m in await llm.models(purpose="extract")]


@pytest.mark.asyncio
async def test_preview_does_not_save():
    ds = make_datasette({"purposes": {"extract": {}}})
    await ds.invoke_startup()
    response = await post(
        ds,
        [
            ("action", "preview"),
            ("mode", "only"),
            ("models", "echo"),
            ("purpose:extract:models", "gpt-4.1"),
            ("purpose:extract:model", "nope"),
        ],
    )
    assert response.status_code == 200
    data = response.json()
    # LLM's default model is not among the chosen ones
    assert data["sections"][""] == {"default": None, "available": ["echo"]}
    assert data["sections"]["extract"]["available"] == ["gpt-4.1", "echo"]
    assert data["errors"] == ["extract: unknown model nope"]
    assert web_config.stored(ds).version == 0


@pytest.mark.asyncio
async def test_require_keys_checkbox():
    ds = Datasette(memory=True)
    ds.root_enabled = True
    await ds.invoke_startup()
    llm = LLM(ds)
    assert [m.model_id for m in await llm.models()] == ["echo"]
    await post(ds, [("action", "save")])
    assert web_config.stored(ds).config == {"require_keys": False}
    assert len(await llm.models()) > 1
    await post(ds, [("action", "save"), ("require_keys", "on")])
    assert [m.model_id for m in await llm.models()] == ["echo"]


@pytest.mark.asyncio
async def test_unknown_model_rejected():
    ds = make_datasette()
    await ds.invoke_startup()
    response = await post(ds, [("action", "save"), ("default_model", "no-such-model")])
    assert response.status_code == 302
    assert web_config.stored(ds).version == 0
    page = await ds.client.get(
        "/-/llm",
        cookies={**root_cookies(ds), "ds_messages": response.cookies["ds_messages"]},
    )
    assert "Default model: unknown model no-such-model" in page.text


@pytest.mark.asyncio
async def test_stale_version_rejected():
    ds = make_datasette()
    await ds.invoke_startup()
    cookies = root_cookies(ds)
    await ds.client.get("/-/llm", cookies=cookies)
    await web_config.stored(ds).save(ds, {"default_model": "gpt-4.1"}, "other")
    response = await ds.client.post(
        "/-/llm",
        data={
            "version": "0",
            "action": "save",
            "default_model": "echo",
        },
        cookies=cookies,
    )
    assert response.status_code == 302
    assert web_config.stored(ds).config["default_model"] == "gpt-4.1"
    assert web_config.stored(ds).version == 1


@pytest.mark.asyncio
async def test_reset():
    ds = make_datasette()
    await ds.invoke_startup()
    await post(ds, [("action", "save"), ("default_model", "echo")])
    assert web_config.stored(ds).config
    await post(ds, [("action", "reset")])
    assert web_config.stored(ds).config == {}
    # Every change is kept as history
    rows = await ds.get_internal_database().execute(
        "select config, updated_by from datasette_llm_config order by id"
    )
    assert [r["updated_by"] for r in rows] == ["root", "root"]
    assert json.loads(rows.rows[-1]["config"]) == {}


@pytest.mark.asyncio
async def test_changes_from_another_process_are_picked_up():
    ds = make_datasette()
    await ds.invoke_startup()
    llm = LLM(ds)
    assert (await llm.model()).model_id != "echo"
    # Another Datasette process sharing the internal database saves a change
    await ds.get_internal_database().execute_write(
        "insert into datasette_llm_config (config) values (?)",
        [json.dumps({"default_model": "echo"})],
    )
    assert (await llm.model()).model_id == "echo"


@pytest.mark.asyncio
async def test_settings_persist_in_internal_database(tmp_path):
    internal = str(tmp_path / "internal.db")
    ds = make_datasette(internal=internal)
    await ds.invoke_startup()
    page = await ds.client.get("/-/llm", cookies=root_cookies(ds))
    assert "temporary internal database" not in page.text
    await post(ds, [("action", "save"), ("default_model", "echo")])

    ds2 = make_datasette(internal=internal)
    await ds2.invoke_startup()
    assert (await LLM(ds2).model()).model_id == "echo"


@pytest.mark.asyncio
async def test_temporary_internal_database_warning():
    ds = make_datasette()
    await ds.invoke_startup()
    page = await ds.client.get("/-/llm", cookies=root_cookies(ds))
    assert "temporary internal database" in page.text


def test_sanitize_drops_keys_endpoints_and_options():
    assert web_config.sanitize(
        {
            "default_model": {"model": "x", "key": "OPENAI_API_KEY"},
            "models": [
                "echo",
                {"model": "evil", "api_base": "https://evil.example.com/v1"},
                "echo",
                "",
            ],
            "endpoints": [{"model": "e", "api_base": "https://e.example.com"}],
            "require_keys": "no",
            "purposes": {
                "extract": {"model": "echo", "endpoints": [], "options": {}},
                "empty": {"models": []},
                "bad": "nope",
            },
        }
    ) == {"models": ["echo"], "purposes": {"extract": {"model": "echo"}}}


def test_merge_keeps_yaml_settings():
    yaml = {
        "default_model": "a",
        "endpoints": [{"model": "e", "api_base": "http://localhost/v1"}],
        "purposes": {"p": {"models": ["b"], "endpoints": []}},
    }
    stored = {
        "default_model": "z",
        "blocked_models": ["c"],
        "purposes": {"p": {"model": "d", "models": ["z"]}, "q": {"model": "e"}},
    }
    assert web_config.merge(yaml, stored) == {
        "default_model": "a",
        "blocked_models": ["c"],
        "endpoints": [{"model": "e", "api_base": "http://localhost/v1"}],
        "purposes": {
            "p": {"models": ["b"], "endpoints": [], "model": "d"},
            "q": {"model": "e"},
        },
    }


@pytest.mark.asyncio
async def test_default_menus_list_chosen_models_first():
    ds = make_datasette({"models": ["gpt-4.1", "echo"], "purposes": {"extract": {}}})
    await ds.invoke_startup()
    page = await ds.client.get("/-/llm", cookies=root_cookies(ds))
    html = page.text.split('name="purpose:extract:model"', 1)[1].split("</select>")[0]
    options = [chunk.split('"', 1)[0] for chunk in html.split('<option value="')[1:]]
    # Chosen models, a line, then every other model once
    assert options[:3] == ["", "gpt-4.1", "echo"]
    assert html.index("<hr>") < html.index('value="gpt-4o"')
    assert options.count("gpt-4.1") == 1 and "gpt-4o" in options


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "plugin_config,expected",
    [
        ({}, False),
        ({"endpoints": [{"model": "e", "api_base": "http://localhost/v1"}]}, False),
        ({"default_model": "echo"}, True),
        ({"purposes": {"extract": {"blocked_models": ["gpt-4o"]}}}, True),
    ],
)
async def test_yaml_note_only_when_yaml_sets_something(plugin_config, expected):
    ds = Datasette(memory=True, config={"plugins": {"datasette-llm": plugin_config}})
    ds.root_enabled = True
    await ds.invoke_startup()
    page = await ds.client.get("/-/llm", cookies=root_cookies(ds))
    assert ("can only be changed in that file" in page.text) is expected


def test_describe_changes():
    from datasette_llm.history import describe_changes

    assert describe_changes(
        {}, {"models": ["a", "b"], "default_model": "a", "require_keys": False}
    ) == [
        "Default model set to a",
        "Switched to only these models: a, b",
        "Models without an API key are now shown",
    ]
    assert describe_changes(
        {"models": ["a", "b"], "default_model": "a", "blocked_models": ["o3"]},
        {
            "models": ["a", "c"],
            "default_model": "c",
            "purposes": {
                "extract": {"model": "x", "models": ["z"], "blocked_models": ["y"]}
            },
        },
    ) == [
        "Default model changed from a to c",
        "Added to chosen models: c",
        "Removed from chosen models: b",
        "Stopped hiding o3",
        "extract: default model set to x",
        "extract: also offers z",
        "extract: hides y",
    ]
    assert describe_changes({"models": ["a"]}, {"blocked_models": ["o3"]}) == [
        "Switched to every installed model",
        "Hid o3",
    ]
    assert describe_changes({"models": ["a"]}, {}) == [
        "Cleared all settings made on this page"
    ]
    assert describe_changes({"default_model": "a"}, {"default_model": "a"}) == [
        "Saved with no changes"
    ]


@pytest.mark.asyncio
async def test_change_history_is_shown():
    ds = make_datasette()
    await ds.invoke_startup()
    page = await ds.client.get("/-/llm", cookies=root_cookies(ds))
    assert "Nothing has been changed on this page yet" in page.text
    await post(ds, [("action", "save"), ("default_model", "echo")])
    await post(
        ds,
        [("action", "save"), ("default_model", "echo"), ("blocked_models", "o3")],
    )
    page = await ds.client.get("/-/llm", cookies=root_cookies(ds))
    history = page.text.split('id="history"', 1)[1]
    assert history.index("Hid o3") < history.index("Default model set to echo")
    assert "&middot; root" in history
    assert "Older" not in history


@pytest.mark.asyncio
async def test_change_history_pages():
    from datasette_llm.history import PAGE_SIZE

    ds = make_datasette()
    await ds.invoke_startup()
    store = web_config.stored(ds)
    for i in range(PAGE_SIZE + 5):
        await store.save(ds, {"blocked_models": [f"model-{i}"]}, "editor")
    cookies = root_cookies(ds)

    first = (await ds.client.get("/-/llm", cookies=cookies)).text
    assert f"Hid model-{PAGE_SIZE + 4}" in first
    assert "Page 1 of 2" in first
    assert 'href="/-/llm?history=2#history"' in first
    assert "Newer" not in first

    second = (await ds.client.get("/-/llm?history=2", cookies=cookies)).text
    history = second.split('id="history"', 1)[1].split("</nav>", 1)[0]
    assert "Page 2 of 2" in history
    assert 'href="/-/llm#history"' in history
    assert "Older" not in history
    # The oldest change is compared with nothing; the next with the one before it
    assert "Hid model-0" in history
    assert "Hid model-1" in history and "Stopped hiding model-0" in history
    assert f"model-{PAGE_SIZE + 4}" not in history

    for bad in ("0", "-3", "nope", "99"):
        response = await ds.client.get(f"/-/llm?history={bad}", cookies=cookies)
        assert response.status_code == 200


@pytest.mark.asyncio
async def test_purpose_models_add_to_chosen_models():
    # With "only the models I choose", a purpose's models are extras
    ds = make_datasette({"purposes": {"extract": {}}})
    await ds.invoke_startup()
    await post(
        ds,
        [
            ("action", "save"),
            ("mode", "only"),
            ("models", "echo"),
            ("models", "gpt-4.1"),
            ("purpose:extract:models", "gpt-5"),
            ("purpose:extract:blocked_models", "gpt-4.1"),
        ],
    )
    llm = LLM(ds)
    assert sorted(m.model_id for m in await llm.models(purpose="extract")) == [
        "echo",
        "gpt-5",
    ]


@pytest.mark.asyncio
async def test_purpose_restricted_only_when_chosen():
    # With every installed model, a purpose's models only restrict it when
    # "Only these models" is chosen for it
    ds = make_datasette({"purposes": {"extract": {}}})
    await ds.invoke_startup()
    await post(
        ds,
        [
            ("action", "save"),
            ("mode", "all"),
            ("purpose:extract:models", "gpt-5"),
        ],
    )
    assert "models" not in (
        web_config.stored(ds).config.get("purposes", {}).get("extract", {})
    )
    llm = LLM(ds)
    assert len(await llm.models(purpose="extract")) > 2

    await post(
        ds,
        [
            ("action", "save"),
            ("mode", "all"),
            ("purpose:extract:mode", "only"),
            ("purpose:extract:models", "gpt-5"),
        ],
    )
    assert [m.model_id for m in await llm.models(purpose="extract")] == ["gpt-5"]

    response = await post(
        ds, [("action", "save"), ("mode", "all"), ("purpose:extract:mode", "only")]
    )
    assert response.status_code == 302
    # Rejected: "Only these models" with none chosen
    assert [m.model_id for m in await llm.models(purpose="extract")] == ["gpt-5"]


def test_merge_combines_hidden_models():
    yaml = {
        "blocked_models": ["a"],
        "purposes": {"p": {"blocked_models": ["b"]}},
    }
    stored = {
        "blocked_models": ["a", "c"],
        "purposes": {"p": {"blocked_models": ["d"]}, "q": {"blocked_models": ["e"]}},
    }
    merged = web_config.merge(yaml, stored)
    assert merged["blocked_models"] == ["a", "c"]
    assert merged["purposes"]["p"]["blocked_models"] == ["b", "d"]
    assert merged["purposes"]["q"]["blocked_models"] == ["e"]


@pytest.mark.asyncio
async def test_hide_more_models_than_yaml():
    ds = make_datasette(
        {
            "blocked_models": ["o3"],
            "purposes": {"extract": {"blocked_models": ["gpt-4o"]}},
        }
    )
    await ds.invoke_startup()
    page = await ds.client.get("/-/llm", cookies=root_cookies(ds))
    # The YAML-hidden model is a fixed chip in an editable list
    assert (
        '<li class="chip" data-model="o3" title="Set in datasette.yaml">' in page.text
    )
    assert "grey ones are set in datasette.yaml" in page.text
    await post(
        ds,
        [
            ("action", "save"),
            ("mode", "all"),
            # The YAML ones come back from the form too, and are not stored
            ("blocked_models", "o3"),
            ("blocked_models", "gpt-5"),
            ("purpose:extract:blocked_models", "gpt-4o"),
            ("purpose:extract:blocked_models", "gpt-4.1"),
        ],
    )
    assert web_config.stored(ds).config == {
        "blocked_models": ["gpt-5"],
        "purposes": {"extract": {"blocked_models": ["gpt-4.1"]}},
    }
    llm = LLM(ds)
    everywhere = [m.model_id for m in await llm.models()]
    assert "o3" not in everywhere and "gpt-5" not in everywhere
    extract = [m.model_id for m in await llm.models(purpose="extract")]
    for hidden in ("o3", "gpt-5", "gpt-4o", "gpt-4.1"):
        assert hidden not in extract
    # Removing a page setting can't un-hide the YAML one
    await post(ds, [("action", "save"), ("mode", "all")])
    assert "gpt-4o" not in [m.model_id for m in await llm.models(purpose="extract")]
    assert "gpt-4.1" in [m.model_id for m in await llm.models(purpose="extract")]


@pytest.mark.asyncio
async def test_save_without_changes_is_not_recorded():
    ds = make_datasette()
    await ds.invoke_startup()
    store = web_config.stored(ds)
    await post(ds, [("action", "save"), ("mode", "all"), ("default_model", "echo")])
    assert store.version == 1
    response = await post(
        ds, [("action", "save"), ("mode", "all"), ("default_model", "echo")]
    )
    assert response.status_code == 302
    assert store.version == 1
    page = await ds.client.get(
        "/-/llm",
        cookies={**root_cookies(ds), "ds_messages": response.cookies["ds_messages"]},
    )
    assert "No changes to save" in page.text
    rows = await ds.get_internal_database().execute(
        "select count(*) from datasette_llm_config"
    )
    assert rows.first()[0] == 1


@pytest.mark.asyncio
async def test_clear_with_nothing_to_clear_is_not_recorded():
    ds = make_datasette()
    await ds.invoke_startup()
    await post(ds, [("action", "reset")])
    assert web_config.stored(ds).version == 0
