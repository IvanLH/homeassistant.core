"""Service actions for the Google Generative AI Conversation integration."""

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import probatio

from homeassistant.const import CONF_ENTITY_ID, CONF_FILENAME
from homeassistant.core import (
    HomeAssistant,
    ServiceCall,
    ServiceResponse,
    SupportsResponse,
    callback,
    split_entity_id,
)
from homeassistant.helpers import config_validation as cv, service

from .const import (
    CONF_DECISION_MODEL,
    DOMAIN,
    RECOMMENDED_DECISION_MODEL,
    SERVICE_DECIDE,
)
from .decisions import ENTITY_INCLUDE_PARTS, async_decide, format_decision_response

if TYPE_CHECKING:
    from . import GoogleGenerativeAIConfigEntry

CONF_ATTRIBUTES = "attributes"
CONF_CONFIG_ENTRY = "config_entry"
CONF_ENTITIES = "entities"
CONF_ENTITY_OPTIONS = "entity_options"
CONF_INCLUDE = "include"
CONF_INPUT = "input"
CONF_QUESTIONS = "questions"

_INCLUDE_LIST_SCHEMA = probatio.All(
    probatio.EnsureList(),
    [probatio.In(ENTITY_INCLUDE_PARTS)],
)
_ATTRIBUTES_LIST_SCHEMA = probatio.All(
    probatio.EnsureList(),
    [cv.string],
)

ENTITY_OVERRIDE_SCHEMA = probatio.Schema(
    {
        probatio.Optional(CONF_INCLUDE): _INCLUDE_LIST_SCHEMA,
        probatio.Optional(CONF_ATTRIBUTES): _ATTRIBUTES_LIST_SCHEMA,
    }
)

ENTITY_INPUT_SCHEMA = probatio.Any(
    cv.entity_id,
    probatio.Schema(
        {
            probatio.Required(CONF_ENTITY_ID): cv.entity_id,
            probatio.Optional(CONF_INCLUDE): _INCLUDE_LIST_SCHEMA,
            probatio.Optional(CONF_ATTRIBUTES): _ATTRIBUTES_LIST_SCHEMA,
        }
    ),
)

DECIDE_SERVICE_SCHEMA = probatio.Schema(
    {
        probatio.Optional(CONF_CONFIG_ENTRY): cv.string,
        probatio.Required(CONF_INPUT): cv.string,
        probatio.Required(CONF_QUESTIONS): dict,
        probatio.Optional(
            CONF_DECISION_MODEL, default=RECOMMENDED_DECISION_MODEL
        ): cv.string,
        probatio.Optional(CONF_FILENAME): probatio.All(
            probatio.EnsureList(), [cv.string]
        ),
        probatio.Optional(CONF_ENTITIES): probatio.All(
            probatio.EnsureList(), [ENTITY_INPUT_SCHEMA]
        ),
        probatio.Optional(CONF_INCLUDE): _INCLUDE_LIST_SCHEMA,
        probatio.Optional(CONF_ENTITY_OPTIONS): {cv.entity_id: ENTITY_OVERRIDE_SCHEMA},
    }
)


def _resolve_entity_specs(
    entities: Sequence[str | Mapping[str, Any]] | None,
    global_include: Sequence[str] | None,
    entity_options: Mapping[str, Mapping[str, Any]] | None,
) -> list[str | Mapping[str, Any]] | None:
    """Merge flat entities, global include, and per-entity overrides."""
    if not entities:
        return None
    if not global_include and not entity_options:
        return list(entities)

    resolved: list[str | Mapping[str, Any]] = []
    for item in entities:
        if isinstance(item, Mapping):
            resolved.append(item)
            continue

        entity_id = item
        override = (entity_options or {}).get(entity_id)
        if override is not None:
            resolved.append({CONF_ENTITY_ID: entity_id, **override})
            continue

        if global_include:
            domain = split_entity_id(entity_id)[0]
            filtered_include = [
                part
                for part in global_include
                if part != "image" or domain in ("camera", "image")
            ]
            resolved.append(
                {CONF_ENTITY_ID: entity_id, CONF_INCLUDE: filtered_include}
                if filtered_include
                else entity_id
            )
            continue

        resolved.append(entity_id)
    return resolved


@callback
def async_setup_services(hass: HomeAssistant) -> None:
    """Register service actions for Google Generative AI Conversation."""

    async def handle_decide(call: ServiceCall) -> ServiceResponse:
        """Call the Gemini Decisions API."""
        entry: GoogleGenerativeAIConfigEntry = service.async_get_config_entry(
            hass, DOMAIN, call.data.get(CONF_CONFIG_ENTRY)
        )
        entities = _resolve_entity_specs(
            call.data.get(CONF_ENTITIES),
            call.data.get(CONF_INCLUDE),
            call.data.get(CONF_ENTITY_OPTIONS),
        )
        response = await async_decide(
            hass,
            entry.runtime_data,
            model=call.data[CONF_DECISION_MODEL],
            input_text=call.data[CONF_INPUT],
            questions=call.data[CONF_QUESTIONS],
            filenames=call.data.get(CONF_FILENAME),
            entities=entities,
        )
        return format_decision_response(response)

    hass.services.async_register(
        DOMAIN,
        SERVICE_DECIDE,
        handle_decide,
        schema=DECIDE_SERVICE_SCHEMA,
        supports_response=SupportsResponse.ONLY,
    )
