"""Tests for Google Generative AI Decision entities and subentry flow."""

from datetime import timedelta
from types import MappingProxyType
from unittest.mock import AsyncMock, patch

from google.genai import decisions, interactions
from google.genai.errors import APIError
import pytest
from pytest_homeassistant.common import MockConfigEntry, async_fire_time_changed

from homeassistant.components.google_generative_ai_conversation.const import (
    CONF_DECISION_CRITERIA,
    CONF_DECISION_INPUT_TEMPLATE,
    CONF_DECISION_INSTRUCTIONS,
    CONF_DECISION_MODEL,
    CONF_DECISION_TYPE,
    CONF_INPUT_ENTITIES,
    CONF_MIN_REFRESH_INTERVAL,
    CONF_REFRESH_INTERVAL,
    CONF_WATCHED_ENTITIES,
    DOMAIN,
    RECOMMENDED_DECISION_MODEL,
    SIGNAL_USAGE,
)
from homeassistant.components.google_generative_ai_conversation.entity import TokenUsage
from homeassistant.config_entries import ConfigSubentry
from homeassistant.const import STATE_OFF, STATE_ON, STATE_UNAVAILABLE
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.dispatcher import async_dispatcher_connect
from homeassistant.util import dt as dt_util


async def _add_decision_subentry(
    hass: HomeAssistant,
    config_entry: MockConfigEntry,
    *,
    title: str,
    decision_type: str,
    instructions: str = "Evaluate this",
    input_template: str = "{{ states('sensor.test') }}",
    criteria: object = None,
    watched_entities: list[str] | None = None,
    min_refresh_interval: float | None = None,
    refresh_interval: float | None = None,
) -> ConfigSubentry:
    """Create and attach a decision subentry, then reload the config entry."""
    data: dict[str, object] = {
        CONF_DECISION_MODEL: RECOMMENDED_DECISION_MODEL,
        CONF_DECISION_TYPE: decision_type,
        CONF_DECISION_INSTRUCTIONS: instructions,
        CONF_DECISION_INPUT_TEMPLATE: input_template,
    }
    if criteria is not None:
        data[CONF_DECISION_CRITERIA] = criteria
    if watched_entities is not None:
        data[CONF_WATCHED_ENTITIES] = watched_entities
    if min_refresh_interval is not None:
        data[CONF_MIN_REFRESH_INTERVAL] = min_refresh_interval
    if refresh_interval is not None:
        data[CONF_REFRESH_INTERVAL] = refresh_interval

    subentry = ConfigSubentry(
        data=MappingProxyType(data),
        subentry_type="decision",
        title=title,
        unique_id=None,
    )
    hass.config_entries.async_add_subentry(config_entry, subentry)
    await hass.config_entries.async_reload(config_entry.entry_id)
    await hass.async_block_till_done()
    return subentry


@pytest.mark.usefixtures("mock_init_component")
async def test_noul_binary_sensor(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    entity_registry: er.EntityRegistry,
) -> None:
    """Test noul decision subentry creates a binary sensor and dispatches usage."""
    hass.states.async_set("sensor.test", "package on porch")
    subentry = await _add_decision_subentry(
        hass,
        mock_config_entry,
        title="Porch Package",
        decision_type="noul",
    )

    entity_id = entity_registry.async_get_entity_id(
        "binary_sensor", DOMAIN, subentry.subentry_id
    )
    assert entity_id is not None

    received_usage: list[TokenUsage] = []
    unsub = async_dispatcher_connect(
        hass,
        SIGNAL_USAGE.format(subentry.subentry_id),
        received_usage.append,
    )

    mock_config_entry.runtime_data.aio.decisions.create = AsyncMock(
        return_value=decisions.CreateDecisionResponse(
            answers={
                "decision": decisions.NoulAnswer(
                    type="noul", noul=0.87, confidence=0.92
                )
            },
            usage=interactions.Usage(total_input_tokens=15, total_output_tokens=0),
        )
    )

    await hass.services.async_call(
        "homeassistant",
        "update_entity",
        {"entity_id": entity_id},
        blocking=True,
    )
    unsub()

    state = hass.states.get(entity_id)
    assert state is not None
    assert state.state == STATE_ON
    assert state.attributes["probability"] == 0.87
    assert state.attributes["confidence"] == 0.92
    assert len(received_usage) == 1
    assert received_usage[0].input_tokens == 15

    mock_config_entry.runtime_data.aio.decisions.create = AsyncMock(
        return_value=decisions.CreateDecisionResponse(
            answers={
                "decision": decisions.NoulAnswer(type="noul", noul=0.2, confidence=0.85)
            }
        )
    )
    await hass.services.async_call(
        "homeassistant",
        "update_entity",
        {"entity_id": entity_id},
        blocking=True,
    )
    state = hass.states.get(entity_id)
    assert state is not None
    assert state.state == STATE_OFF


@pytest.mark.usefixtures("mock_init_component")
async def test_choice_sensor(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    entity_registry: er.EntityRegistry,
) -> None:
    """Test choice decision subentry creates a sensor with probabilities."""
    hass.states.async_set("sensor.test", "loud knock")
    subentry = await _add_decision_subentry(
        hass,
        mock_config_entry,
        title="Door Event",
        decision_type="choice",
        criteria={"delivery": "Package drop", "visitor": "Person visiting"},
    )

    entity_id = entity_registry.async_get_entity_id(
        "sensor", DOMAIN, subentry.subentry_id
    )
    assert entity_id is not None

    mock_config_entry.runtime_data.aio.decisions.create = AsyncMock(
        return_value=decisions.CreateDecisionResponse(
            answers={
                "decision": decisions.ChoiceAnswer(
                    type="choice",
                    choice="visitor",
                    confidence=0.91,
                    probabilities={"delivery": 0.09, "visitor": 0.91},
                )
            }
        )
    )

    await hass.services.async_call(
        "homeassistant",
        "update_entity",
        {"entity_id": entity_id},
        blocking=True,
    )

    state = hass.states.get(entity_id)
    assert state is not None
    assert state.state == "visitor"
    assert state.attributes["confidence"] == 0.91
    assert state.attributes["probabilities"] == {"delivery": 0.09, "visitor": 0.91}


@pytest.mark.usefixtures("mock_init_component")
async def test_score_sensor_and_watched_entity(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    entity_registry: er.EntityRegistry,
) -> None:
    """Test score decision sensor refreshes when a watched entity changes state."""
    hass.states.async_set("sensor.test", "normal")
    subentry = await _add_decision_subentry(
        hass,
        mock_config_entry,
        title="Urgency Score",
        decision_type="score",
        criteria=["Low", "Medium", "High"],
        watched_entities=["sensor.test"],
    )

    entity_id = entity_registry.async_get_entity_id(
        "sensor", DOMAIN, subentry.subentry_id
    )
    assert entity_id is not None

    mock_create = AsyncMock(
        return_value=decisions.CreateDecisionResponse(
            answers={
                "decision": decisions.ScoreAnswer(
                    type="score",
                    score=1.756,
                    confidence=0.88,
                    probabilities={"0": 0.05, "1": 0.15, "2": 0.8},
                    legend={"0": "Low", "1": "Medium", "2": "High"},
                )
            }
        )
    )
    mock_config_entry.runtime_data.aio.decisions.create = mock_create

    hass.states.async_set("sensor.test", "urgent smoke")
    await hass.async_block_till_done()

    mock_create.assert_awaited_once()
    state = hass.states.get(entity_id)
    assert state is not None
    assert state.state == "1.76"
    assert state.attributes["legend"] == {"0": "Low", "1": "Medium", "2": "High"}


@pytest.mark.usefixtures("mock_init_component")
async def test_decision_entity_api_error_sets_unavailable(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    entity_registry: er.EntityRegistry,
) -> None:
    """Test API errors mark decision entity unavailable."""
    hass.states.async_set("sensor.test", "hello")
    subentry = await _add_decision_subentry(
        hass,
        mock_config_entry,
        title="Error Test",
        decision_type="noul",
    )

    entity_id = entity_registry.async_get_entity_id(
        "binary_sensor", DOMAIN, subentry.subentry_id
    )
    assert entity_id is not None

    mock_config_entry.runtime_data.aio.decisions.create = AsyncMock(
        side_effect=APIError(500, {"error": {"message": "boom"}})
    )

    await hass.services.async_call(
        "homeassistant",
        "update_entity",
        {"entity_id": entity_id},
        blocking=True,
    )

    state = hass.states.get(entity_id)
    assert state is not None
    assert state.state == STATE_UNAVAILABLE


@pytest.mark.usefixtures("mock_init_component")
async def test_decision_subentry_flow_validation_and_create(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
) -> None:
    """Test creating a decision subentry via the UI flow."""
    result = await hass.config_entries.subentries.async_init(
        (mock_config_entry.entry_id, "decision"),
        context={"source": "user"},
    )
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "set_options"

    invalid = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {
            "name": "Bad Choice",
            CONF_DECISION_MODEL: RECOMMENDED_DECISION_MODEL,
            CONF_DECISION_TYPE: "choice",
            CONF_DECISION_INSTRUCTIONS: "Pick one",
            "triggers": {},
            "payload": {CONF_DECISION_INPUT_TEMPLATE: "hello"},
        },
    )
    assert invalid["type"] is FlowResultType.FORM
    assert invalid["errors"] == {CONF_DECISION_CRITERIA: "criteria_required"}

    created = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {
            "name": "Package Check",
            CONF_DECISION_MODEL: RECOMMENDED_DECISION_MODEL,
            CONF_DECISION_TYPE: "noul",
            CONF_DECISION_INSTRUCTIONS: "Is a package present?",
            "triggers": {},
            "payload": {CONF_DECISION_INPUT_TEMPLATE: "{{ states('sensor.porch') }}"},
        },
    )
    assert created["type"] is FlowResultType.CREATE_ENTRY
    assert created["title"] == "Package Check"
    assert created["data"][CONF_DECISION_TYPE] == "noul"
    assert created["data"][CONF_INPUT_ENTITIES] == []


@pytest.mark.usefixtures("mock_init_component")
async def test_min_refresh_interval_throttles_watched_entity(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    entity_registry: er.EntityRegistry,
) -> None:
    """Test min_refresh_interval skips rapid watched entity state flips."""
    hass.states.async_set("sensor.test", "idle")
    subentry = await _add_decision_subentry(
        hass,
        mock_config_entry,
        title="Throttled Check",
        decision_type="noul",
        watched_entities=["sensor.test"],
        min_refresh_interval=60,
    )
    assert (
        entity_registry.async_get_entity_id(
            "binary_sensor", DOMAIN, subentry.subentry_id
        )
        is not None
    )

    mock_create = AsyncMock(
        return_value=decisions.CreateDecisionResponse(
            answers={
                "decision": decisions.NoulAnswer(type="noul", noul=0.9, confidence=0.9)
            }
        )
    )
    mock_config_entry.runtime_data.aio.decisions.create = mock_create

    hass.states.async_set("sensor.test", "flip1")
    await hass.async_block_till_done()
    hass.states.async_set("sensor.test", "flip2")
    await hass.async_block_till_done()

    mock_create.assert_awaited_once()


@pytest.mark.usefixtures("mock_init_component")
async def test_refresh_interval_timer(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    entity_registry: er.EntityRegistry,
) -> None:
    """Test periodic refresh_interval triggers decision updates."""
    hass.states.async_set("sensor.test", "steady")
    subentry = await _add_decision_subentry(
        hass,
        mock_config_entry,
        title="Periodic Check",
        decision_type="noul",
        refresh_interval=30,
    )
    entity_id = entity_registry.async_get_entity_id(
        "binary_sensor", DOMAIN, subentry.subentry_id
    )
    assert entity_id is not None

    mock_create = AsyncMock(
        return_value=decisions.CreateDecisionResponse(
            answers={
                "decision": decisions.NoulAnswer(type="noul", noul=0.8, confidence=0.85)
            }
        )
    )
    mock_config_entry.runtime_data.aio.decisions.create = mock_create

    async_fire_time_changed(hass, dt_util.utcnow() + timedelta(seconds=31))
    await hass.async_block_till_done()

    mock_create.assert_awaited_once()
    state = hass.states.get(entity_id)
    assert state is not None
    assert state.state == STATE_ON


@pytest.mark.usefixtures("mock_init_component")
async def test_decision_subentry_flow_entity_wizard(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    entity_registry: er.EntityRegistry,
) -> None:
    """Test multi-step wizard configures per-entity parts and attributes."""
    hass.states.async_set("camera.front_porch", "streaming")
    hass.states.async_set(
        "light.porch",
        "on",
        {
            "friendly_name": "Porch Light",
            "brightness": 180,
            "color_temp_kelvin": 2700,
            "icon": "mdi:lightbulb",
        },
    )

    result = await hass.config_entries.subentries.async_init(
        (mock_config_entry.entry_id, "decision"),
        context={"source": "user"},
    )
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "set_options"

    no_input = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {
            "name": "Porch Check",
            CONF_DECISION_MODEL: RECOMMENDED_DECISION_MODEL,
            CONF_DECISION_TYPE: "noul",
            CONF_DECISION_INSTRUCTIONS: "Is everything normal?",
            "triggers": {},
            "payload": {CONF_DECISION_INPUT_TEMPLATE: ""},
        },
    )
    assert no_input["type"] is FlowResultType.FORM
    assert no_input["errors"] == {"base": "input_required"}

    step_camera = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {
            "name": "Porch Check",
            CONF_DECISION_MODEL: RECOMMENDED_DECISION_MODEL,
            CONF_DECISION_TYPE: "noul",
            CONF_DECISION_INSTRUCTIONS: "Is everything normal?",
            "triggers": {
                CONF_WATCHED_ENTITIES: ["camera.front_porch"],
                CONF_MIN_REFRESH_INTERVAL: 15,
            },
            "payload": {
                CONF_DECISION_INPUT_TEMPLATE: "",
                CONF_INPUT_ENTITIES: ["camera.front_porch", "light.porch"],
            },
        },
    )
    assert step_camera["type"] is FlowResultType.FORM
    assert step_camera["step_id"] == "configure_entities"
    assert step_camera["description_placeholders"] == {
        "entity_id": "camera.front_porch",
        "step": "1",
        "total": "2",
    }

    step_light = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {"include": ["image"]},
    )
    assert step_light["type"] is FlowResultType.FORM
    assert step_light["step_id"] == "configure_entities"
    assert step_light["description_placeholders"] == {
        "entity_id": "light.porch",
        "step": "2",
        "total": "2",
    }

    created = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {
            "include": ["state", "last_changed"],
            "attributes": ["brightness"],
        },
    )
    assert created["type"] is FlowResultType.CREATE_ENTRY
    assert created["title"] == "Porch Check"
    assert created["data"][CONF_INPUT_ENTITIES] == [
        {"entity_id": "camera.front_porch", "include": ["image"]},
        {
            "entity_id": "light.porch",
            "include": ["state", "last_changed"],
            "attributes": ["brightness"],
        },
    ]

    await hass.async_block_till_done()
    subentry = next(
        sub
        for sub in mock_config_entry.subentries.values()
        if sub.subentry_type == "decision" and sub.title == "Porch Check"
    )
    entity_id = entity_registry.async_get_entity_id(
        "binary_sensor", DOMAIN, subentry.subentry_id
    )
    assert entity_id is not None

    mock_image = type(
        "_Img", (), {"content": b"\xff\xd8\xff\xe0cam", "content_type": "image/jpeg"}
    )()
    mock_create = AsyncMock(
        return_value=decisions.CreateDecisionResponse(
            answers={
                "decision": decisions.NoulAnswer(
                    type="noul", noul=0.91, confidence=0.94
                )
            }
        )
    )
    mock_config_entry.runtime_data.aio.decisions.create = mock_create

    with patch(
        "homeassistant.components.google_generative_ai_conversation.decisions.camera.async_get_image",
        return_value=mock_image,
    ):
        await hass.services.async_call(
            "homeassistant",
            "update_entity",
            {"entity_id": entity_id},
            blocking=True,
        )

    state = hass.states.get(entity_id)
    assert state is not None
    assert state.state == STATE_ON
    sent_input = mock_create.call_args.kwargs["input"]
    assert isinstance(sent_input[0], interactions.ImageContent)
    assert isinstance(sent_input[1], interactions.TextContent)
    assert '"brightness": 180' in sent_input[1].text
    assert "color_temp_kelvin" not in sent_input[1].text
