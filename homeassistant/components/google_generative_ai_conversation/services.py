"""Service actions for the Google Generative AI Conversation integration."""

from typing import TYPE_CHECKING

import probatio

from homeassistant.const import CONF_ENTITY_ID, CONF_FILENAME
from homeassistant.core import (
    HomeAssistant,
    ServiceCall,
    ServiceResponse,
    SupportsResponse,
    callback,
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
CONF_INCLUDE = "include"
CONF_INPUT = "input"
CONF_QUESTIONS = "questions"

ENTITY_INPUT_SCHEMA = probatio.Any(
    cv.entity_id,
    probatio.Schema(
        {
            probatio.Required(CONF_ENTITY_ID): cv.entity_id,
            probatio.Optional(CONF_INCLUDE): probatio.All(
                probatio.EnsureList(),
                [probatio.In(ENTITY_INCLUDE_PARTS)],
            ),
            probatio.Optional(CONF_ATTRIBUTES): probatio.All(
                probatio.EnsureList(),
                [cv.string],
            ),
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
    }
)


@callback
def async_setup_services(hass: HomeAssistant) -> None:
    """Register service actions for Google Generative AI Conversation."""

    async def handle_decide(call: ServiceCall) -> ServiceResponse:
        """Call the Gemini Decisions API."""
        entry: GoogleGenerativeAIConfigEntry = service.async_get_config_entry(
            hass, DOMAIN, call.data.get(CONF_CONFIG_ENTRY)
        )
        response = await async_decide(
            hass,
            entry.runtime_data,
            model=call.data[CONF_DECISION_MODEL],
            input_text=call.data[CONF_INPUT],
            questions=call.data[CONF_QUESTIONS],
            filenames=call.data.get(CONF_FILENAME),
            entities=call.data.get(CONF_ENTITIES),
        )
        return format_decision_response(response)

    hass.services.async_register(
        DOMAIN,
        SERVICE_DECIDE,
        handle_decide,
        schema=DECIDE_SERVICE_SCHEMA,
        supports_response=SupportsResponse.ONLY,
    )
