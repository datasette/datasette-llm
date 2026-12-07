from dataclasses import dataclass, field
from urllib.parse import parse_qsl

from datasette import Forbidden, Response

from . import LLM, MANAGE_ACTION, ModelConfigurationError, get_purposes, web_config
from .history import history_page
from .model_lookup import ModelLookup


@dataclass
class CatalogModel:
    model_id: str
    group: str
    installed: bool = True
    endpoint: bool = False
    # "yes", "missing", "not needed", or "" when not installed
    key_status: str = "not needed"


@dataclass
class Section:
    """The settings for every purpose, or for one purpose."""

    key: str  # "" for every purpose, otherwise the purpose name
    description: str | None
    yaml_section: dict
    section: dict  # effective settings
    lookup: ModelLookup | None = None
    error: str | None = None
    locked: dict = field(default_factory=dict)
    default_value: str = ""
    models: list = field(default_factory=list)
    blocked: list = field(default_factory=list)
    # Hidden by datasette.yaml: shown, but can't be un-hidden here
    yaml_blocked: list = field(default_factory=list)
    available: list = field(default_factory=list)
    current_default: str | None = None

    @property
    def purpose(self):
        return self.key or None

    @property
    def default_key(self):
        return "model" if self.key else "default_model"

    @property
    def has_settings(self):
        return bool(self.default_value or self.models or self.blocked)

    def summary(self):
        if self.error:
            return {"error": self.error}
        return {
            "default": self.current_default,
            "available": self.available,
        }


def _group(model):
    if hasattr(model, "endpoint_reference"):
        return "Endpoints from datasette.yaml"
    module = type(model).__module__
    if module.startswith("llm.default_plugins"):
        return "OpenAI"
    name = module.split(".")[0]
    if name.startswith("llm_"):
        name = name[len("llm_") :]
    return name.replace("_", " ").title()


def _purposes(datasette, yaml, stored):
    purposes = {p.name: p.description for p in get_purposes(datasette)}
    for config in (yaml, stored):
        for name in config.get("purposes") or {}:
            purposes.setdefault(name, None)
    return purposes


async def build_page(datasette, stored_config=None):
    """Everything the page shows, for the stored settings or a proposed set."""
    llm = LLM(datasette)
    yaml = web_config.yaml_config(datasette)
    store = web_config.stored(datasette)
    if stored_config is None:
        stored_config = store.config
    effective = web_config.merge(yaml, stored_config)

    sections = [Section("", None, yaml, effective)]
    for name, description in _purposes(datasette, yaml, stored_config).items():
        sections.append(
            Section(
                name,
                description,
                (yaml.get("purposes") or {}).get(name) or {},
                (effective.get("purposes") or {}).get(name) or {},
            )
        )

    catalog = {}
    for section in sections:
        for key in (section.default_key, "models"):
            section.locked[key] = web_config.yaml_sets(section.yaml_section, key)
        # The page can always hide more models, see web_config.merge()
        section.locked["blocked_models"] = False
        try:
            lookup = ModelLookup(effective, section.purpose)
        except ModelConfigurationError as ex:
            section.error = str(ex)
            continue
        section.lookup = lookup
        for model_id, model in lookup.by_id.items():
            if model_id not in catalog:
                catalog[model_id] = CatalogModel(
                    model_id,
                    _group(model),
                    endpoint=hasattr(model, "endpoint_reference"),
                )
        section.models = [
            lookup.ref_id(ref) for ref in section.section.get("models") or []
        ]
        section.blocked = [
            lookup.canonical_id(name)
            for name in section.section.get("blocked_models") or []
        ]
        section.yaml_blocked = [
            lookup.canonical_id(name)
            for name in section.yaml_section.get("blocked_models") or []
        ]
        default = section.section.get(section.default_key)
        section.default_value = lookup.ref_id(default) if default else ""
        section.available = [
            model.model_id
            for model in await llm._available_models(lookup, None, section.purpose)
        ]
        try:
            section.current_default = await llm._resolve_model_id(
                None, section.purpose, None, _lookup=lookup
            )
        except Exception:
            section.current_default = None
        # Settings can name models that are not installed (any more)
        for model_id in [*section.models, *section.blocked, section.default_value]:
            if model_id and model_id not in catalog:
                catalog[model_id] = CatalogModel(
                    model_id, "Not installed", installed=False, key_status=""
                )

    global_lookup = sections[0].lookup
    if global_lookup is not None:
        for entry in catalog.values():
            model = global_lookup.by_id.get(entry.model_id)
            if model is None:
                continue
            if model.needs_key or global_lookup.setting(entry.model_id, "key"):
                has_key = await llm.model_has_key(model, _lookup=global_lookup)
                entry.key_status = "yes" if has_key else "missing"

    groups = {}
    for entry in catalog.values():
        groups.setdefault(entry.group, []).append(entry)
    return {
        "sections": sections,
        "everything": sections[0],
        "purposes": sections[1:],
        "catalog": catalog,
        "groups": groups,
        "store": store,
        "yaml": yaml,
        "require_keys": effective.get("require_keys", True),
        "require_keys_locked": web_config.yaml_sets(yaml, "require_keys"),
        # Whether datasette.yaml sets anything this page would otherwise edit
        "yaml_locks_settings": web_config.yaml_sets(yaml, "require_keys")
        or any(
            any(section.locked.values()) or section.yaml_blocked for section in sections
        ),
    }


def parse_form(pairs, page):
    """Turn the submitted form into settings to store, and any errors."""
    fields = {}
    for name, value in pairs:
        fields.setdefault(name, []).append(value)

    def one(name):
        return (fields.get(name) or [""])[-1]

    errors = []
    catalog = page["catalog"]

    def model_ids(name, label):
        ids = []
        for model_id in fields.get(name) or []:
            if model_id not in catalog:
                errors.append(f"{label}: unknown model {model_id}")
            elif model_id not in ids:
                ids.append(model_id)
        return ids

    def default(name, label):
        model_id = one(name)
        if model_id and model_id not in catalog:
            errors.append(f"{label}: unknown model {model_id}")
            return ""
        return model_id

    new = {}
    if not page["require_keys_locked"]:
        new["require_keys"] = one("require_keys") == "on"

    everything = page["everything"]
    only = one("mode") == "only"
    if not everything.locked["default_model"]:
        value = default("default_model", "Default model")
        if value:
            new["default_model"] = value
    if not everything.locked["models"] and only:
        models = model_ids("models", "Available models")
        if not models:
            errors.append(
                "Choose at least one model, or make every installed model available"
            )
        new["models"] = models
    if not everything.locked["blocked_models"] and not (
        only and not everything.locked["models"]
    ):
        new["blocked_models"] = [
            model_id
            for model_id in model_ids("blocked_models", "Hidden models")
            if model_id not in everything.yaml_blocked
        ]

    # With a global allowlist, a purpose's models are added to it. Without
    # one, a purpose's models replace "every model" for that purpose, so
    # the form only sends them when "Only these models" is chosen.
    if everything.locked["models"]:
        global_allowlist = bool(everything.models)
    else:
        global_allowlist = only
    purposes = {}
    for section in page["purposes"]:
        prefix = f"purpose:{section.key}:"
        target = {}
        if not section.locked["model"]:
            value = default(prefix + "model", section.key)
            if value:
                target["model"] = value
        if not section.locked["models"]:
            if global_allowlist or one(prefix + "mode") == "only":
                target["models"] = model_ids(prefix + "models", section.key)
                if not global_allowlist and not target["models"]:
                    errors.append(
                        f"{section.key}: choose at least one model, "
                        "or let it use every model available above"
                    )
            else:
                target["models"] = []
        if not section.locked["blocked_models"]:
            target["blocked_models"] = [
                model_id
                for model_id in model_ids(prefix + "blocked_models", section.key)
                if model_id not in section.yaml_blocked
            ]
        purposes[section.key] = target
    new["purposes"] = purposes
    return web_config.sanitize(new), errors


async def llm_config_view(datasette, request):
    if not await datasette.allowed(action=MANAGE_ACTION, actor=request.actor):
        raise Forbidden("You do not have permission to manage LLM models")
    store = web_config.stored(datasette)
    await store.refresh(datasette)
    if request.method == "POST":
        return await post(datasette, request)

    page = await build_page(datasette)
    try:
        history_number = int(request.args.get("history") or 1)
    except ValueError:
        history_number = 1
    internal = datasette.get_internal_database()
    return Response.html(
        await datasette.render_template(
            "llm_config.html",
            {
                **page,
                "internal_is_temporary": internal.is_memory or internal.is_temp_disk,
                "history": await history_page(datasette, history_number),
            },
            request=request,
        )
    )


def _redirect(datasette):
    return Response.redirect(datasette.urls.path("/-/llm"))


async def post(datasette, request):
    pairs = parse_qsl(
        (await request.post_body()).decode("utf-8"), keep_blank_values=True
    )
    action = dict(pairs).get("action")
    store = web_config.stored(datasette)
    page = await build_page(datasette)

    if action == "preview":
        # What the page would show if this form were saved
        new, errors = parse_form(pairs, page)
        preview = await build_page(datasette, new)
        return Response.json(
            {
                "errors": errors,
                "sections": {
                    section.key: section.summary() for section in preview["sections"]
                },
            }
        )

    if dict(pairs).get("version") != str(store.version):
        datasette.add_message(
            request,
            "Someone else changed these settings while you were editing. "
            "Your changes were not saved: here are the current settings.",
            datasette.ERROR,
        )
        return _redirect(datasette)

    if action == "reset":
        if not store.config:
            datasette.add_message(request, "There are no settings made here to clear")
            return _redirect(datasette)
        await store.save(datasette, {}, (request.actor or {}).get("id"))
        datasette.add_message(
            request, "Cleared all settings made here. Only datasette.yaml applies now."
        )
        return _redirect(datasette)

    new, errors = parse_form(pairs, page)
    merged = web_config.merge(page["yaml"], new)
    for section in page["sections"]:
        if section.error:
            continue
        try:
            ModelLookup(merged, section.purpose)
        except ModelConfigurationError as ex:
            errors.append(f"{section.key or 'All purposes'}: {ex}")
    if errors:
        for error in errors:
            datasette.add_message(request, error, datasette.ERROR)
        return _redirect(datasette)

    if new == store.config:
        # Nothing to record: don't add an empty entry to the history
        datasette.add_message(request, "No changes to save")
        return _redirect(datasette)

    await store.save(datasette, new, (request.actor or {}).get("id"))
    saved = await build_page(datasette)
    empty = [
        section.key or "all purposes"
        for section in saved["sections"]
        if section.lookup and not section.available
    ]
    datasette.add_message(request, "Saved")
    if empty:
        datasette.add_message(
            request,
            "No models are available for: {}".format(", ".join(empty)),
            datasette.WARNING,
        )
    return _redirect(datasette)
