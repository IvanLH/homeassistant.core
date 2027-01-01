"""Tests for the Google Generative AI Decisions API helpers and service."""

from pathlib import Path
from unittest.mock import AsyncMock, patch

from google.genai import decisions, interactions
from google.genai._gaos.errors import GenAiError
from google.genai._interactions_errors import APIError as InteractionsAPIError
from google.genai.errors import APIError
import httpx
import pytest
from pytest_homeassistant.common import MockConfigEntry

from homeassistant.components.google_generative_ai_conversation.const import (
    DOMAIN,
    RECOMMENDED_DECISION_MODEL,
    SERVICE_DECIDE,
)
from homeassistant.components.google_generative_ai_conversation.decisions import (
    async_decide,
    format_decision_questions,
    format_decision_response,
)
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError, ServiceValidationError


def test_format_decision_questions_valid() -> None:
    """Test formatting noul, choice, and score questions."""
    formatted = format_decision_questions(
        {
            "is_urgent": {
                "type": "noul",
                "instructions": "Is this urgent?",
                "criteria": {
                    "true_description": "Needs attention now",
                    "false_description": "Can wait",
                },
            },
            "is_home": {
                "type": "noul",
                "instructions": "Is anyone home?",
            },
            "room": {
                "type": "choice",
                "instructions": "Which room?",
                "criteria": {
                    "kitchen": "Near the stove",
                    "porch": "Outside the front door",
                },
            },
            "severity": {
                "type": "score",
                "instructions": "Rate severity.",
                "criteria": ["Low", "Medium", "High"],
            },
        }
    )

    assert formatted == {
        "is_urgent": {
            "type": "noul",
            "instructions": "Is this urgent?",
            "criteria": {
                "true_description": "Needs attention now",
                "false_description": "Can wait",
            },
        },
        "is_home": {
            "type": "noul",
            "instructions": "Is anyone home?",
        },
        "room": {
            "type": "choice",
            "instructions": "Which room?",
            "criteria": {
                "kitchen": "Near the stove",
                "porch": "Outside the front door",
            },
        },
        "severity": {
            "type": "score",
            "instructions": "Rate severity.",
            "criteria": ["Low", "Medium", "High"],
        },
    }


@pytest.mark.parametrize(
    "raw_questions",
    [
        pytest.param({}, id="empty"),
        pytest.param({"q": "not_a_dict"}, id="non_mapping_spec"),
        pytest.param({"q": {"type": "noul", "instructions": "  "}}, id="blank_instr"),
        pytest.param({"q": {"type": "unknown", "instructions": "Test"}}, id="bad_type"),
        pytest.param(
            {"q": {"type": "noul", "instructions": "Test", "criteria": ["bad"]}},
            id="noul_bad_criteria",
        ),
        pytest.param(
            {"q": {"type": "choice", "instructions": "Test", "criteria": {"a": "1"}}},
            id="choice_too_few",
        ),
        pytest.param(
            {"q": {"type": "score", "instructions": "Test", "criteria": ["only_one"]}},
            id="score_too_few",
        ),
        pytest.param(
            {"q": {"type": "score", "instructions": "Test", "criteria": "ab"}},
            id="score_string_criteria",
        ),
    ],
)
def test_format_decision_questions_invalid(raw_questions: dict[str, object]) -> None:
    """Test invalid question definitions raise ServiceValidationError."""
    with pytest.raises(ServiceValidationError):
        format_decision_questions(raw_questions)


def test_format_decision_response() -> None:
    """Test formatting all answer types and token usage."""
    response = decisions.CreateDecisionResponse(
        answers={
            "has_package": decisions.NoulAnswer(
                type="noul", noul=0.92, confidence=0.95
            ),
            "category": decisions.ChoiceAnswer(
                type="choice",
                choice="delivery",
                confidence=0.88,
                probabilities={"delivery": 0.88, "visitor": 0.12},
            ),
            "urgency": decisions.ScoreAnswer(
                type="score",
                score=1.4,
                confidence=0.81,
                probabilities={"0": 0.1, "1": 0.4, "2": 0.5},
                legend={"0": "Low", "1": "Medium", "2": "High"},
            ),
        },
        usage=interactions.Usage(
            total_input_tokens=42,
            total_cached_tokens=5,
            total_output_tokens=0,
        ),
    )

    assert format_decision_response(response) == {
        "answers": {
            "has_package": {
                "type": "noul",
                "noul": 0.92,
                "confidence": 0.95,
            },
            "category": {
                "type": "choice",
                "choice": "delivery",
                "confidence": 0.88,
                "probabilities": {"delivery": 0.88, "visitor": 0.12},
            },
            "urgency": {
                "type": "score",
                "score": 1.4,
                "confidence": 0.81,
                "probabilities": {"0": 0.1, "1": 0.4, "2": 0.5},
                "legend": {"0": "Low", "1": "Medium", "2": "High"},
            },
        },
        "usage": {
            "input_tokens": 42,
            "cached_input_tokens": 5,
            "output_tokens": 0,
        },
    }


@pytest.mark.usefixtures("mock_init_component")
async def test_decide_service_call(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
) -> None:
    """Test calling the decide service with text input."""
    mock_response = decisions.CreateDecisionResponse(
        answers={
            "has_package": decisions.NoulAnswer(type="noul", noul=0.95, confidence=0.97)
        }
    )
    mock_create = AsyncMock(return_value=mock_response)
    mock_config_entry.runtime_data.aio.decisions.create = mock_create

    result = await hass.services.async_call(
        DOMAIN,
        SERVICE_DECIDE,
        {
            "config_entry": mock_config_entry.entry_id,
            "input": "A box is sitting by the door.",
            "questions": {
                "has_package": {
                    "type": "noul",
                    "instructions": "Is there a package?",
                }
            },
        },
        blocking=True,
        return_response=True,
    )

    assert result == {
        "answers": {
            "has_package": {
                "type": "noul",
                "noul": 0.95,
                "confidence": 0.97,
            }
        }
    }
    mock_create.assert_awaited_once_with(
        model=RECOMMENDED_DECISION_MODEL,
        input="A box is sitting by the door.",
        questions={
            "has_package": {
                "type": "noul",
                "instructions": "Is there a package?",
            }
        },
    )


@pytest.mark.usefixtures("mock_init_component")
async def test_async_decide_with_attachment(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    tmp_path: Path,
) -> None:
    """Test async_decide sends multimodal attachment parts when allowed."""
    image_path = tmp_path / "porch.jpg"
    image_path.write_bytes(b"\xff\xd8\xff\xe0fake-jpeg")
    mock_create = AsyncMock(return_value=decisions.CreateDecisionResponse(answers={}))
    mock_config_entry.runtime_data.aio.decisions.create = mock_create

    with patch.object(hass.config, "is_allowed_path", return_value=True):
        await async_decide(
            hass,
            mock_config_entry.runtime_data,
            model=RECOMMENDED_DECISION_MODEL,
            input_text="Check the porch",
            questions={"q": {"type": "noul", "instructions": "Package?"}},
            filenames=[str(image_path)],
        )

    sent_input = mock_create.call_args.kwargs["input"]
    assert isinstance(sent_input, list)
    assert isinstance(sent_input[0], interactions.ImageContent)
    assert isinstance(sent_input[1], interactions.TextContent)
    assert sent_input[1].text == "Check the porch"


@pytest.mark.usefixtures("mock_init_component")
async def test_async_decide_disallowed_path(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
) -> None:
    """Test async_decide rejects paths not in allowlist_external_dirs."""
    with (
        patch.object(hass.config, "is_allowed_path", return_value=False),
        pytest.raises(HomeAssistantError, match="not allowed"),
    ):
        await async_decide(
            hass,
            mock_config_entry.runtime_data,
            model=RECOMMENDED_DECISION_MODEL,
            input_text="Check the porch",
            questions={"q": {"type": "noul", "instructions": "Package?"}},
            filenames=["/secret/file.jpg"],
        )


@pytest.mark.usefixtures("mock_init_component")
async def test_async_decide_blocked_feedback(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
) -> None:
    """Test async_decide raises HomeAssistantError when prompt is blocked."""
    mock_config_entry.runtime_data.aio.decisions.create = AsyncMock(
        return_value=decisions.CreateDecisionResponse(
            prompt_feedback=decisions.PromptFeedback(block_reason="SAFETY")
        )
    )

    with pytest.raises(HomeAssistantError, match="SAFETY"):
        await async_decide(
            hass,
            mock_config_entry.runtime_data,
            model=RECOMMENDED_DECISION_MODEL,
            input_text="Blocked input",
            questions={"q": {"type": "noul", "instructions": "Test?"}},
        )


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(APIError(500, {"error": {"message": "boom"}}), id="api_error"),
        pytest.param(
            InteractionsAPIError(
                "boom",
                httpx.Request("POST", "https://example.com"),
                body=None,
            ),
            id="interactions_error",
        ),
        pytest.param(
            GenAiError(
                "boom",
                httpx.Response(
                    500, request=httpx.Request("POST", "https://example.com")
                ),
            ),
            id="genai_error",
        ),
        pytest.param(ValueError("bad"), id="value_error"),
    ],
)
@pytest.mark.usefixtures("mock_init_component")
async def test_async_decide_api_errors(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    error: Exception,
) -> None:
    """Test SDK and validation errors are wrapped in HomeAssistantError."""
    mock_config_entry.runtime_data.aio.decisions.create = AsyncMock(side_effect=error)

    with pytest.raises(HomeAssistantError):
        await async_decide(
            hass,
            mock_config_entry.runtime_data,
            model=RECOMMENDED_DECISION_MODEL,
            input_text="Input",
            questions={"q": {"type": "noul", "instructions": "Test?"}},
        )


@pytest.mark.usefixtures("mock_init_component")
async def test_decide_service_with_entities(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
) -> None:
    """Test decide service serializes entity state, filtered attrs, and camera image."""
    hass.states.async_set(
        "sensor.porch_temp",
        "72.5",
        {"friendly_name": "Porch Temp", "unit_of_measurement": "°F"},
    )
    hass.states.async_set(
        "light.porch",
        "on",
        {
            "friendly_name": "Porch Light",
            "brightness": 200,
            "color_temp_kelvin": 2700,
            "icon": "mdi:lightbulb",
        },
    )
    hass.states.async_set("camera.front_porch", "streaming")

    mock_image = type(
        "_Img", (), {"content": b"\xff\xd8\xff\xe0cam", "content_type": "image/jpeg"}
    )()
    mock_create = AsyncMock(
        return_value=decisions.CreateDecisionResponse(
            answers={"ok": decisions.NoulAnswer(type="noul", noul=0.9, confidence=0.95)}
        )
    )
    mock_config_entry.runtime_data.aio.decisions.create = mock_create

    with patch(
        "homeassistant.components.google_generative_ai_conversation.decisions.camera.async_get_image",
        return_value=mock_image,
    ) as mock_get_image:
        result = await hass.services.async_call(
            DOMAIN,
            SERVICE_DECIDE,
            {
                "config_entry": mock_config_entry.entry_id,
                "input": "Check the porch.",
                "entities": [
                    "sensor.porch_temp",
                    {
                        "entity_id": "light.porch",
                        "include": ["state", "last_changed"],
                        "attributes": ["brightness"],
                    },
                    "camera.front_porch",
                ],
                "questions": {
                    "ok": {"type": "noul", "instructions": "All good?"},
                },
            },
            blocking=True,
            return_response=True,
        )

    assert result is not None
    mock_get_image.assert_awaited_once_with(hass, "camera.front_porch")
    sent_input = mock_create.call_args.kwargs["input"]
    assert isinstance(sent_input, list)
    assert isinstance(sent_input[0], interactions.TextContent)
    assert '"sensor.porch_temp"' in sent_input[0].text
    assert '"state": "72.5"' in sent_input[0].text
    assert '"unit": "\\u00b0F"' in sent_input[0].text
    assert isinstance(sent_input[1], interactions.TextContent)
    assert '"brightness": 200' in sent_input[1].text
    assert "color_temp_kelvin" not in sent_input[1].text
    assert "last_changed" in sent_input[1].text
    assert isinstance(sent_input[2], interactions.ImageContent)
    assert isinstance(sent_input[3], interactions.TextContent)
    assert sent_input[3].text == "Check the porch."


@pytest.mark.usefixtures("mock_init_component")
async def test_async_decide_entity_attributes_default_filter(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
) -> None:
    """Test include=['attributes'] excludes noisy attributes by default."""
    hass.states.async_set(
        "switch.lamp",
        "on",
        {
            "friendly_name": "Lamp",
            "mode": "auto",
            "icon": "mdi:lamp",
            "entity_picture": "/secret.png",
            "access_token": "tok",
        },
    )
    mock_create = AsyncMock(return_value=decisions.CreateDecisionResponse(answers={}))
    mock_config_entry.runtime_data.aio.decisions.create = mock_create

    await async_decide(
        hass,
        mock_config_entry.runtime_data,
        model=RECOMMENDED_DECISION_MODEL,
        input_text="Check lamp.",
        questions={"q": {"type": "noul", "instructions": "On?"}},
        entities=[{"entity_id": "switch.lamp", "include": ["attributes"]}],
    )

    sent_input = mock_create.call_args.kwargs["input"]
    text = sent_input[0].text
    assert '"mode": "auto"' in text
    assert "access_token" not in text
    assert "entity_picture" not in text
    assert '"icon"' not in text


@pytest.mark.usefixtures("mock_init_component")
async def test_async_decide_image_entity(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
) -> None:
    """Test image.* entity fetches bytes via image.async_get_image."""
    hass.states.async_set("image.doorbell_snapshot", "2027-01-01T00:00:00+00:00")
    mock_img = type(
        "_Img", (), {"content": b"\x89PNGfake", "content_type": "image/png"}
    )()
    mock_create = AsyncMock(return_value=decisions.CreateDecisionResponse(answers={}))
    mock_config_entry.runtime_data.aio.decisions.create = mock_create

    with patch(
        "homeassistant.components.google_generative_ai_conversation.decisions.image.async_get_image",
        return_value=mock_img,
    ) as mock_get_image:
        await async_decide(
            hass,
            mock_config_entry.runtime_data,
            model=RECOMMENDED_DECISION_MODEL,
            input_text="Inspect.",
            questions={"q": {"type": "noul", "instructions": "Person?"}},
            entities=["image.doorbell_snapshot"],
        )

    mock_get_image.assert_awaited_once_with(hass, "image.doorbell_snapshot")
    assert isinstance(
        mock_create.call_args.kwargs["input"][0], interactions.ImageContent
    )


@pytest.mark.usefixtures("mock_init_component")
async def test_async_decide_entity_errors(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
) -> None:
    """Test missing entity and unsupported image part raise errors."""
    with pytest.raises(HomeAssistantError, match="not found"):
        await async_decide(
            hass,
            mock_config_entry.runtime_data,
            model=RECOMMENDED_DECISION_MODEL,
            input_text="Test",
            questions={"q": {"type": "noul", "instructions": "Test?"}},
            entities=["sensor.does_not_exist"],
        )

    hass.states.async_set("sensor.temp", "70")
    with pytest.raises(ServiceValidationError, match="does not support"):
        await async_decide(
            hass,
            mock_config_entry.runtime_data,
            model=RECOMMENDED_DECISION_MODEL,
            input_text="Test",
            questions={"q": {"type": "noul", "instructions": "Test?"}},
            entities=[{"entity_id": "sensor.temp", "include": ["image"]}],
        )


@pytest.mark.usefixtures("mock_init_component")
async def test_decide_service_global_include_and_overrides(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
) -> None:
    """Test flat entities list with global include and entity_options overrides."""
    hass.states.async_set("camera.porch", "streaming")
    hass.states.async_set(
        "sensor.temp",
        "68",
        {"friendly_name": "Temp", "unit_of_measurement": "°F"},
    )
    hass.states.async_set(
        "light.porch",
        "on",
        {"brightness": 120, "color_temp_kelvin": 3000},
    )

    mock_image = type(
        "_Img", (), {"content": b"\xff\xd8\xff\xe0cam", "content_type": "image/jpeg"}
    )()
    mock_create = AsyncMock(
        return_value=decisions.CreateDecisionResponse(
            answers={"ok": decisions.NoulAnswer(type="noul", noul=0.8, confidence=0.9)}
        )
    )
    mock_config_entry.runtime_data.aio.decisions.create = mock_create

    with patch(
        "homeassistant.components.google_generative_ai_conversation.decisions.camera.async_get_image",
        return_value=mock_image,
    ):
        result = await hass.services.async_call(
            DOMAIN,
            SERVICE_DECIDE,
            {
                "config_entry": mock_config_entry.entry_id,
                "input": "Check all.",
                "entities": ["camera.porch", "sensor.temp", "light.porch"],
                "include": ["state", "image"],
                "entity_options": {
                    "light.porch": {
                        "include": ["state"],
                        "attributes": ["brightness"],
                    }
                },
                "questions": {
                    "ok": {"type": "noul", "instructions": "All good?"},
                },
            },
            blocking=True,
            return_response=True,
        )

    assert result is not None
    sent_input = mock_create.call_args.kwargs["input"]
    assert isinstance(sent_input[0], interactions.ImageContent)
    assert isinstance(sent_input[1], interactions.TextContent)
    assert '"camera.porch"' in sent_input[1].text
    assert isinstance(sent_input[2], interactions.TextContent)
    assert '"sensor.temp"' in sent_input[2].text
    assert isinstance(sent_input[3], interactions.TextContent)
    assert '"brightness": 120' in sent_input[3].text
    assert "color_temp_kelvin" not in sent_input[3].text
