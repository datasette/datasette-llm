"""The history of settings saved at /-/llm, described in words."""

import json

from . import web_config

PAGE_SIZE = 20


def _diff(old, new):
    old, new = old or [], new or []
    return [m for m in new if m not in old], [m for m in old if m not in new]


def _list_changes(old, new, added_text, removed_text):
    added, removed = _diff(old, new)
    changes = []
    if added:
        changes.append(added_text + ", ".join(added))
    if removed:
        changes.append(removed_text + ", ".join(removed))
    return changes


def _default_change(label, old, new):
    if old == new:
        return []
    if not old:
        return [f"{label} set to {new}"]
    if not new:
        return [f"{label} cleared (was {old})"]
    return [f"{label} changed from {old} to {new}"]


def _global_changes(old, new):
    changes = _default_change(
        "Default model", old.get("default_model"), new.get("default_model")
    )
    old_models, new_models = old.get("models") or [], new.get("models") or []
    if old_models and not new_models:
        changes.append("Switched to every installed model")
    elif new_models and not old_models:
        changes.append("Switched to only these models: " + ", ".join(new_models))
    else:
        changes += _list_changes(
            old_models,
            new_models,
            "Added to chosen models: ",
            "Removed from chosen models: ",
        )
    changes += _list_changes(
        old.get("blocked_models"), new.get("blocked_models"), "Hid ", "Stopped hiding "
    )
    old_keys, new_keys = old.get("require_keys"), new.get("require_keys")
    if old_keys != new_keys and new_keys is not None:
        changes.append(
            "Models without an API key are now " + ("hidden" if new_keys else "shown")
        )
    return changes


def _purpose_changes(name, old, new):
    changes = _default_change(
        f"{name}: default model", old.get("model"), new.get("model")
    )
    changes += _list_changes(
        old.get("models"),
        new.get("models"),
        f"{name}: also offers ",
        f"{name}: no longer also offers ",
    )
    changes += _list_changes(
        old.get("blocked_models"),
        new.get("blocked_models"),
        f"{name}: hides ",
        f"{name}: stopped hiding ",
    )
    return changes


def describe_changes(old, new):
    """Sentences describing the difference between two saved settings."""
    if old and not new:
        return ["Cleared all settings made on this page"]
    changes = _global_changes(old, new)
    old_purposes = old.get("purposes") or {}
    new_purposes = new.get("purposes") or {}
    for name in list(dict.fromkeys([*old_purposes, *new_purposes])):
        changes.extend(
            _purpose_changes(
                name, old_purposes.get(name) or {}, new_purposes.get(name) or {}
            )
        )
    return changes or ["Saved with no changes"]


async def history_page(datasette, page=1):
    """One page of saved changes, newest first."""
    page = max(1, page)
    db = datasette.get_internal_database()
    offset = (page - 1) * PAGE_SIZE
    try:
        total = (await db.execute(f"select count(*) from {web_config.TABLE}")).first()[
            0
        ]
        # One extra row: the version before the oldest one on this page
        rows = (
            await db.execute(
                f"select id, config, updated_at, updated_by from {web_config.TABLE} "
                "order by id desc limit ? offset ?",
                [PAGE_SIZE + 1, offset],
            )
        ).rows
    except Exception as ex:
        if "no such table" in str(ex):
            return {"entries": [], "page": 1, "pages": 1, "total": 0}
        raise

    def config(row):
        try:
            return web_config.sanitize(json.loads(row["config"]))
        except (TypeError, ValueError):
            return {}

    actor_ids = {row["updated_by"] for row in rows if row["updated_by"]}
    actors = {}
    if actor_ids and hasattr(datasette, "actors_from_ids"):
        actors = await datasette.actors_from_ids(actor_ids)

    entries = []
    for index, row in enumerate(rows[:PAGE_SIZE]):
        previous = config(rows[index + 1]) if index + 1 < len(rows) else {}
        actor = actors.get(row["updated_by"]) or {}
        entries.append(
            {
                "version": row["id"],
                "updated_at": row["updated_at"],
                "updated_by": actor.get("username")
                or actor.get("name")
                or row["updated_by"],
                "changes": describe_changes(previous, config(row)),
            }
        )
    pages = max(1, -(-total // PAGE_SIZE))
    return {"entries": entries, "page": page, "pages": pages, "total": total}
