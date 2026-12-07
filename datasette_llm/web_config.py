"""Model settings edited through the web interface.

Settings saved at /-/llm are stored in Datasette's internal database and
layered over the plugin configuration from datasette.yaml. Anything set in
datasette.yaml wins: the web interface can only fill in what it leaves unset.

Only model choice and availability can be edited this way. Endpoints, key
names and options stay in datasette.yaml, because anyone who could set them
could send an existing API key to a server of their choosing.
"""

import json
import logging

TABLE = "datasette_llm_config"

# Settings the web interface may store, globally and for each purpose.
GLOBAL_KEYS = ("default_model", "models", "blocked_models", "require_keys")
PURPOSE_KEYS = ("model", "models", "blocked_models")
LIST_KEYS = ("models", "blocked_models")

CREATE_TABLE_SQL = f"""
create table if not exists {TABLE} (
    id integer primary key,
    config text not null,
    updated_at text not null default (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    updated_by text
)
"""

logger = logging.getLogger(__name__)


class StoredConfig:
    """The latest saved settings, cached in memory.

    Each save appends a row, so the highest id is both the current version
    and the end of an audit history. The cache lets synchronous code paths
    read the settings; async entry points call refresh() so changes saved
    by another Datasette process are picked up.
    """

    def __init__(self):
        self.version = 0
        self.config = {}
        self.updated_at = None
        self.updated_by = None

    def _set(self, row):
        if row is None:
            self.version, self.config = 0, {}
            self.updated_at = self.updated_by = None
            return
        try:
            config = sanitize(json.loads(row["config"]))
        except (TypeError, ValueError):
            logger.warning("Ignoring invalid stored datasette-llm settings")
            config = {}
        self.version = row["id"]
        self.config = config
        self.updated_at = row["updated_at"]
        self.updated_by = row["updated_by"]

    async def refresh(self, datasette):
        db = datasette.get_internal_database()
        try:
            result = await db.execute(
                f"select id, config, updated_at, updated_by from {TABLE} "
                "order by id desc limit 1"
            )
        except Exception as ex:
            # Before startup has created the table there is nothing stored.
            if "no such table" in str(ex):
                return
            raise
        row = result.first()
        if (row["id"] if row else 0) != self.version:
            self._set(row)

    async def save(self, datasette, config, actor_id):
        config = sanitize(config)
        db = datasette.get_internal_database()

        def write(conn):
            conn.execute(CREATE_TABLE_SQL)
            cursor = conn.execute(
                f"insert into {TABLE} (config, updated_by) values (?, ?)",
                [json.dumps(config), actor_id],
            )
            return conn.execute(
                f"select id, config, updated_at, updated_by from {TABLE} where id = ?",
                [cursor.lastrowid],
            ).fetchone()

        row = await db.execute_write_fn(write)
        self._set(dict(zip(("id", "config", "updated_at", "updated_by"), tuple(row))))


def stored(datasette) -> StoredConfig:
    store = getattr(datasette, "_llm_stored_config", None)
    if store is None:
        store = StoredConfig()
        datasette._llm_stored_config = store
    return store


async def create_table(datasette):
    await datasette.get_internal_database().execute_write(CREATE_TABLE_SQL)
    await stored(datasette).refresh(datasette)


def _string_list(value):
    if not isinstance(value, list):
        return None
    items = []
    for item in value:
        if isinstance(item, str) and item.strip() and item not in items:
            items.append(item)
    return items


def _sanitize_section(section, keys):
    clean = {}
    for key in keys:
        if key not in section:
            continue
        value = section[key]
        if key in LIST_KEYS:
            value = _string_list(value)
            if value:
                clean[key] = value
        elif key == "require_keys":
            if isinstance(value, bool):
                clean[key] = value
        elif isinstance(value, str) and value.strip():
            clean[key] = value
    return clean


def sanitize(config):
    """Keep only the settings the web interface is allowed to store.

    Model references are plain model ID strings: never dictionaries, which
    could carry key names, options or endpoint URLs.
    """
    if not isinstance(config, dict):
        return {}
    clean = _sanitize_section(config, GLOBAL_KEYS)
    purposes = {}
    for name, section in (config.get("purposes") or {}).items():
        if isinstance(name, str) and isinstance(section, dict):
            section = _sanitize_section(section, PURPOSE_KEYS)
            if section:
                purposes[name] = section
    if purposes:
        clean["purposes"] = purposes
    return clean


def yaml_sets(section, key):
    """Whether datasette.yaml sets this key.

    The web interface can't change a key it sets, except that it can hide
    more models than a blocked_models list in datasette.yaml does.
    """
    return section.get(key) is not None


def _apply(target, key, value):
    # Hidden models from both places are combined: hiding a model only
    # takes it away, so it can't undo anything datasette.yaml sets.
    # For every other setting datasette.yaml wins.
    if key == "blocked_models" and yaml_sets(target, key):
        yaml_blocked = list(target[key])
        target[key] = yaml_blocked + [m for m in value if m not in yaml_blocked]
    elif not yaml_sets(target, key):
        target[key] = value


def merge(yaml_config, stored_config):
    """Layer stored settings under datasette.yaml settings."""
    merged = dict(yaml_config)
    for key in GLOBAL_KEYS:
        if key in stored_config:
            _apply(merged, key, stored_config[key])
    stored_purposes = stored_config.get("purposes") or {}
    if stored_purposes:
        purposes = {
            name: dict(section or {})
            for name, section in (yaml_config.get("purposes") or {}).items()
        }
        for name, section in stored_purposes.items():
            target = purposes.setdefault(name, {})
            for key in PURPOSE_KEYS:
                if key in section:
                    _apply(target, key, section[key])
        merged["purposes"] = purposes
    return merged


def yaml_config(datasette):
    return datasette.plugin_config("datasette-llm") or {}


def effective_config(datasette):
    """Plugin configuration with web settings applied, from the cache."""
    return merge(yaml_config(datasette), stored(datasette).config)
