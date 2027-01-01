"""Tests for the Interactions API helpers in Google Generative AI Conversation."""

from typing import override
from unittest.mock import MagicMock

from google.genai import interactions
import probatio
import pytest

from homeassistant.components.google_generative_ai_conversation.const import (
    CONF_CHAT_MODEL,
    CONF_DANGEROUS_BLOCK_THRESHOLD,
    CONF_HARASSMENT_BLOCK_THRESHOLD,
    CONF_HATE_BLOCK_THRESHOLD,
    CONF_MAX_TOKENS,
    CONF_SEXUAL_BLOCK_THRESHOLD,
    CONF_TEMPERATURE,
    CONF_THINKING_BUDGET,
    CONF_THINKING_LEVEL,
    CONF_TOP_K,
    CONF_TOP_P,
    RECOMMENDED_CHAT_MODEL,
)
from homeassistant.components.google_generative_ai_conversation.entity import (
    ContentDetails,
    PartDetails,
    TokenUsage,
)
from homeassistant.components.google_generative_ai_conversation.interactions import (
    build_interaction_request,
    format_response_format,
    format_safety_settings,
    format_tools_for_interactions,
    transform_interactions_stream,
)
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import llm


def test_format_tools_for_interactions() -> None:
    """Test formatting LLM tools for Interactions API."""

    class MockTool(llm.Tool):
        name = "test_tool"
        description = "A test tool"
        parameters = probatio.Schema(
            {
                probatio.Required("location"): str,
                probatio.Required("count"): int,
            }
        )

        @override
        async def async_call(
            self,
            hass: HomeAssistant,
            tool_input: llm.ToolInput,
            llm_context: llm.LLMContext,
        ) -> llm.ToolResult:
            return llm.ToolResult(data={})

    formatted = format_tools_for_interactions([MockTool()])
    assert formatted == [
        interactions.Function(
            name="test_tool",
            description="A test tool",
            parameters={
                "type": "object",
                "properties": {
                    "location": {"type": "string"},
                    "count": {"type": "integer"},
                },
                "required": ["location", "count"],
                "additionalProperties": False,
            },
        )
    ]


@pytest.mark.parametrize(
    "tools",
    [
        pytest.param([], id="empty_list"),
        pytest.param(None, id="none"),
    ],
)
def test_format_tools_google_search(tools: list[llm.Tool] | None) -> None:
    """Test formatting Google Search tool for Interactions API."""
    formatted = format_tools_for_interactions(tools, enable_google_search=True)
    assert formatted == [interactions.GoogleSearch()]


def test_format_response_format() -> None:
    """Test formatting response_format for structured output."""
    assert format_response_format(None) is None

    schema = probatio.Schema({probatio.Required("status"): str})
    formatted = format_response_format(schema)
    assert formatted == interactions.TextResponseFormat(
        type="text",
        mime_type="application/json",
        schema_={
            "type": "object",
            "properties": {
                "status": {"type": "string"},
            },
            "required": ["status"],
            "additionalProperties": False,
        },
    )


def test_format_safety_settings() -> None:
    """Test safety settings use lowercase Interactions API enums."""
    assert format_safety_settings(
        {
            CONF_HATE_BLOCK_THRESHOLD: "BLOCK_ONLY_HIGH",
            CONF_HARASSMENT_BLOCK_THRESHOLD: "BLOCK_NONE",
            CONF_DANGEROUS_BLOCK_THRESHOLD: "BLOCK_LOW_AND_ABOVE",
            CONF_SEXUAL_BLOCK_THRESHOLD: "BLOCK_MEDIUM_AND_ABOVE",
        }
    ) == [
        {"type": "hate_speech", "threshold": "block_only_high"},
        {"type": "harassment", "threshold": "block_none"},
        {"type": "dangerous_content", "threshold": "block_low_and_above"},
        {"type": "sexually_explicit", "threshold": "block_medium_and_above"},
    ]


def test_build_interaction_request_defaults() -> None:
    """Test build_interaction_request enforces store=False and default settings."""
    request = build_interaction_request(
        model=RECOMMENDED_CHAT_MODEL,
        input_content="Hello world",
    )
    assert request["store"] is False
    assert request["stream"] is True
    assert request["safety_settings"] == [
        {"type": "hate_speech", "threshold": "block_medium_and_above"},
        {"type": "harassment", "threshold": "block_medium_and_above"},
        {"type": "dangerous_content", "threshold": "block_medium_and_above"},
        {"type": "sexually_explicit", "threshold": "block_medium_and_above"},
    ]


def test_build_interaction_request_full_parameters() -> None:
    """Test build_interaction_request includes supported parameters and omits top_k."""
    options = {
        CONF_CHAT_MODEL: "gemini-3.1-flash-lite",
        CONF_TEMPERATURE: 0.7,
        CONF_TOP_P: 0.9,
        CONF_TOP_K: 40,
        CONF_MAX_TOKENS: 1500,
        CONF_THINKING_LEVEL: "high",
        CONF_HATE_BLOCK_THRESHOLD: "BLOCK_ONLY_HIGH",
    }
    tools = [interactions.GoogleSearch()]
    response_format = interactions.TextResponseFormat(
        type="text", mime_type="application/json", schema_={}
    )

    request = build_interaction_request(
        model="gemini-3.1-flash-lite",
        input_content=[
            {"type": "user_input", "content": [{"type": "text", "text": "Hi"}]}
        ],
        options=options,
        system_instruction="You are a helpful assistant.",
        tools=tools,
        response_format=response_format,
        stream=True,
    )

    assert request["model"] == "gemini-3.1-flash-lite"
    assert request["store"] is False
    assert request["stream"] is True
    assert request["system_instruction"] == "You are a helpful assistant."
    assert request["tools"] == tools
    assert request["response_format"] == response_format
    assert request["safety_settings"][0] == {
        "type": "hate_speech",
        "threshold": "block_only_high",
    }
    assert request["generation_config"] == {
        "temperature": 0.7,
        "top_p": 0.9,
        "max_output_tokens": 1500,
        "thinking_level": "high",
    }


def test_build_interaction_request_omits_sampling_for_newer_models() -> None:
    """Test temperature and top_p are omitted for models that disallow sampling."""
    request = build_interaction_request(
        model="models/gemini-3.6-flash",
        input_content="Hello",
        options={CONF_TEMPERATURE: 0.5, CONF_TOP_P: 0.8, CONF_MAX_TOKENS: 1000},
    )
    assert request["generation_config"] == {"max_output_tokens": 1000}


@pytest.mark.parametrize(
    ("model", "thinking_level", "expected"),
    [
        pytest.param("models/gemini-2.5-flash", "high", None, id="gemini_2_5_omitted"),
        pytest.param(
            "models/gemini-3.1-pro-preview",
            "minimal",
            None,
            id="gemini_3_pro_minimal_omitted",
        ),
        pytest.param(
            "models/gemini-3.1-pro-preview", "low", "low", id="gemini_3_pro_low"
        ),
        pytest.param(
            "models/gemini-3.1-flash-lite",
            "minimal",
            "minimal",
            id="gemini_3_flash_minimal",
        ),
        pytest.param(
            "models/gemini-4-helium", "minimal", "minimal", id="gemini_4_helium_minimal"
        ),
        pytest.param(
            "models/gemini-4-argon",
            "minimal",
            None,
            id="gemini_4_argon_minimal_omitted",
        ),
        pytest.param(
            "models/gemini-4-argon", "medium", "medium", id="gemini_4_argon_medium"
        ),
        pytest.param("models/gemma-4-27b", "minimal", "minimal", id="gemma_4_minimal"),
        pytest.param("models/gemma-4-27b", "high", "high", id="gemma_4_high"),
        pytest.param("models/gemma-4-27b", "low", None, id="gemma_4_low_omitted"),
        pytest.param("models/gemini-3.1-flash-lite", "auto", None, id="auto_omitted"),
    ],
)
def test_build_interaction_request_thinking_level(
    model: str, thinking_level: str, expected: str | None
) -> None:
    """Test thinking_level resolution across model families."""
    request = build_interaction_request(
        model=model,
        input_content="Hello",
        options={CONF_THINKING_LEVEL: thinking_level},
    )
    assert request["generation_config"].get("thinking_level") == expected


def test_build_interaction_request_logs_ignored_thinking_budget(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Test ignoring a non-default thinking_budget is logged at debug level."""
    request = build_interaction_request(
        model="models/gemini-2.5-flash",
        input_content="Hello",
        options={CONF_THINKING_BUDGET: 0},
    )
    assert "thinking_budget" not in request["generation_config"]
    assert "Ignoring thinking_budget for models/gemini-2.5-flash" in caplog.text


def test_format_tools_empty_and_combined() -> None:
    """Test empty tool list, empty schema, and combining tools with Google Search."""
    assert format_tools_for_interactions() == []

    class EmptyTool(llm.Tool):
        name = "ping"
        description = "Ping tool"
        parameters = probatio.Schema({})

        @override
        async def async_call(
            self,
            hass: HomeAssistant,
            tool_input: llm.ToolInput,
            llm_context: llm.LLMContext,
        ) -> llm.ToolResult:
            return llm.ToolResult(data={})

    formatted = format_tools_for_interactions(
        tools=[EmptyTool()],
        enable_google_search=True,
    )
    assert len(formatted) == 2
    assert isinstance(formatted[0], interactions.Function)
    assert formatted[0].parameters is None
    assert isinstance(formatted[1], interactions.GoogleSearch)


def test_format_custom_serializer_forwarding() -> None:
    """Test custom_serializer is forwarded for tools and response_format."""
    seen: list[object] = []

    def _serializer(value: object) -> object:
        seen.append(value)
        return {"type": "string"}

    schema = probatio.Schema({"x": int})

    class CustomTool(llm.Tool):
        name = "custom"
        description = "Custom tool"
        parameters = schema

        @override
        async def async_call(
            self,
            hass: HomeAssistant,
            tool_input: llm.ToolInput,
            llm_context: llm.LLMContext,
        ) -> llm.ToolResult:
            return llm.ToolResult(data={})

    format_tools_for_interactions(tools=[CustomTool()], custom_serializer=_serializer)
    assert seen
    seen.clear()

    format_response_format(schema, custom_serializer=_serializer)
    assert seen


def test_build_interaction_request_defaults_and_stream_false() -> None:
    """Test default_max_tokens fallback, CONF_MAX_TOKENS override, and stream=False."""
    req_default = build_interaction_request(
        model=RECOMMENDED_CHAT_MODEL,
        input_content="Hi",
        default_max_tokens=1234,
        stream=False,
    )
    assert req_default["stream"] is False
    assert req_default["generation_config"]["max_output_tokens"] == 1234

    req_override = build_interaction_request(
        model=RECOMMENDED_CHAT_MODEL,
        input_content="Hi",
        options={CONF_MAX_TOKENS: 999},
        default_max_tokens=1234,
    )
    assert req_override["generation_config"]["max_output_tokens"] == 999



async def _async_iter_events(
    events: list[interactions.InteractionSSEEvent],
):
    """Yield events as an async iterator."""
    for event in events:
        yield event


async def test_transform_interactions_stream_text() -> None:
    """Test streaming plain text deltas and usage reporting."""
    chat_log = MagicMock()
    reported_usage: list[TokenUsage] = []
    usage = interactions.Usage(
        total_input_tokens=10,
        total_cached_tokens=2,
        total_output_tokens=5,
        total_thought_tokens=3,
        total_tool_use_tokens=1,
    )
    events: list[interactions.InteractionSSEEvent] = [
        interactions.StepStart(
            index=0,
            event_type="step.start",
            step=interactions.ModelOutputStep(type="model_output", content=[]),
        ),
        interactions.StepDelta(
            index=0,
            event_type="step.delta",
            delta=interactions.TextDelta(type="text", text="Hello "),
        ),
        interactions.StepDelta(
            index=0,
            event_type="step.delta",
            delta=interactions.TextDelta(type="text", text="world"),
        ),
        interactions.StepStop(
            index=0,
            event_type="step.stop",
            usage=usage,
        ),
    ]

    deltas = [
        delta
        async for delta in transform_interactions_stream(
            chat_log, _async_iter_events(events), reported_usage.append
        )
    ]

    assert deltas == [
        {"role": "assistant"},
        {"content": "Hello "},
        {"content": "world"},
    ]
    chat_log.async_trace.assert_called_once_with(
        {"stats": {"input_tokens": 10, "cached_input_tokens": 2, "output_tokens": 5}}
    )
    assert reported_usage == [
        TokenUsage(
            input_tokens=11,
            cached_input_tokens=2,
            output_tokens=5,
            thought_tokens=3,
        )
    ]


async def test_transform_interactions_stream_thinking_and_signature() -> None:
    """Test streaming thought summaries and preserving thought signature."""
    chat_log = MagicMock()
    events: list[interactions.InteractionSSEEvent] = [
        interactions.StepStart(
            index=0,
            event_type="step.start",
            step=interactions.ThoughtStep(type="thought"),
        ),
        interactions.StepDelta(
            index=0,
            event_type="step.delta",
            delta=interactions.ThoughtSummaryDelta(
                type="thought_summary",
                content=interactions.TextContent(type="text", text="Thinking..."),
            ),
        ),
        interactions.StepDelta(
            index=0,
            event_type="step.delta",
            delta=interactions.ThoughtSignatureDelta(
                type="thought_signature", signature="sig-123"
            ),
        ),
        interactions.StepStop(index=0, event_type="step.stop"),
        interactions.StepStart(
            index=1,
            event_type="step.start",
            step=interactions.ModelOutputStep(type="model_output", content=[]),
        ),
        interactions.StepDelta(
            index=1,
            event_type="step.delta",
            delta=interactions.TextDelta(type="text", text="Done"),
        ),
    ]

    deltas = [
        delta
        async for delta in transform_interactions_stream(
            chat_log, _async_iter_events(events)
        )
    ]

    assert deltas == [
        {"role": "assistant"},
        {"thinking_content": "Thinking..."},
        {"content": "Done"},
        {
            "native": ContentDetails(
                part_details=[
                    PartDetails(
                        part_type="thought",
                        index=0,
                        length=11,
                        thought_signature="sig-123",
                    )
                ]
            )
        },
    ]


async def test_transform_interactions_stream_tool_calls() -> None:
    """Test streaming function call arguments and prepopulated tool args."""
    chat_log = MagicMock()
    events: list[interactions.InteractionSSEEvent] = [
        interactions.StepStart(
            index=0,
            event_type="step.start",
            step=interactions.FunctionCallStep(
                type="function_call", id="call_1", name="get_weather", arguments={}
            ),
        ),
        interactions.StepDelta(
            index=0,
            event_type="step.delta",
            delta=interactions.ArgumentsDelta(
                type="arguments_delta", arguments='{"city": '
            ),
        ),
        interactions.StepDelta(
            index=0,
            event_type="step.delta",
            delta=interactions.ArgumentsDelta(
                type="arguments_delta", arguments='"Paris"}'
            ),
        ),
        interactions.StepStop(index=0, event_type="step.stop"),
        interactions.StepStart(
            index=1,
            event_type="step.start",
            step=interactions.FunctionCallStep(
                type="function_call",
                id="call_2",
                name="get_time",
                arguments={"tz": "UTC"},
            ),
        ),
        interactions.StepStop(index=1, event_type="step.stop"),
    ]

    deltas = [
        delta
        async for delta in transform_interactions_stream(
            chat_log, _async_iter_events(events)
        )
    ]

    assert deltas == [
        {"role": "assistant"},
        {
            "tool_calls": [
                llm.ToolInput(
                    tool_name="get_weather",
                    tool_args={"city": "Paris"},
                    id="call_1",
                )
            ]
        },
        {
            "tool_calls": [
                llm.ToolInput(
                    tool_name="get_time",
                    tool_args={"tz": "UTC"},
                    id="call_2",
                )
            ]
        },
    ]


async def test_transform_interactions_stream_google_search() -> None:
    """Test Google Search call step emits external tool call and signature."""
    chat_log = MagicMock()
    events: list[interactions.InteractionSSEEvent] = [
        interactions.StepStart(
            index=0,
            event_type="step.start",
            step=interactions.GoogleSearchCallStep(
                type="google_search_call",
                id="search_1",
                signature="gs-sig",
                arguments=interactions.GoogleSearchCallArguments(
                    queries=["home assistant"]
                ),
            ),
        ),
        interactions.StepStop(index=0, event_type="step.stop"),
    ]

    deltas = [
        delta
        async for delta in transform_interactions_stream(
            chat_log, _async_iter_events(events)
        )
    ]

    assert deltas == [
        {"role": "assistant"},
        {
            "tool_calls": [
                llm.ToolInput(
                    tool_name="google_search",
                    tool_args={"queries": ["home assistant"]},
                    id="search_1",
                    external=True,
                )
            ]
        },
        {
            "native": ContentDetails(
                part_details=[
                    PartDetails(
                        part_type="google_search_call",
                        index=0,
                        length=0,
                        thought_signature="gs-sig",
                    )
                ]
            )
        },
    ]


@pytest.mark.parametrize(
    ("event", "match"),
    [
        pytest.param(
            interactions.ErrorEvent(
                event_type="error",
                error=interactions.Error(message="quota exceeded"),
            ),
            "quota exceeded",
            id="error_event",
        ),
        pytest.param(
            interactions.InteractionStatusUpdate(
                event_type="interaction.status_update",
                interaction_id="i1",
                status="failed",
            ),
            "Status: failed",
            id="status_update_failed",
        ),
        pytest.param(
            interactions.InteractionCompletedEvent(
                event_type="interaction.completed",
                interaction={"id": "i1", "status": "cancelled"},
            ),
            "Status: cancelled",
            id="completed_cancelled",
        ),
    ],
)
async def test_transform_interactions_stream_errors(
    event: interactions.InteractionSSEEvent, match: str
) -> None:
    """Test stream raises HomeAssistantError on error events and bad statuses."""
    chat_log = MagicMock()
    with pytest.raises(HomeAssistantError, match=match):
        async for _ in transform_interactions_stream(
            chat_log, _async_iter_events([event])
        ):
            pass
