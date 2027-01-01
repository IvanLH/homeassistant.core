"""Binary sensor platform for Google Generative AI Conversation."""

from typing import override

from google.genai import decisions

from homeassistant.components.binary_sensor import BinarySensorEntity
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from . import GoogleGenerativeAIConfigEntry
from .const import CONF_DECISION_TYPE
from .entity import GoogleGenerativeAIDecisionBaseEntity

PARALLEL_UPDATES = 0
NOUL_THRESHOLD = 0.5


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: GoogleGenerativeAIConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up Google Generative AI decision binary sensors."""
    for subentry in config_entry.subentries.values():
        if (
            subentry.subentry_type == "decision"
            and subentry.data.get(CONF_DECISION_TYPE) == "noul"
        ):
            async_add_entities(
                [
                    GoogleGenerativeAIDecisionBinarySensor(
                        config_entry.runtime_data, subentry
                    )
                ],
                config_subentry_id=subentry.subentry_id,
            )


class GoogleGenerativeAIDecisionBinarySensor(
    GoogleGenerativeAIDecisionBaseEntity, BinarySensorEntity
):
    """Binary sensor backed by a Gemini boolean (noul) decision."""

    @override
    def _apply_answer(self, answer: decisions.Answer) -> None:
        """Apply a NoulAnswer to the binary sensor state."""
        if not isinstance(answer, decisions.NoulAnswer):
            self._attr_available = False
            return
        self._attr_is_on = answer.noul >= NOUL_THRESHOLD
        self._attr_extra_state_attributes = {
            "probability": answer.noul,
            "confidence": answer.confidence,
        }
