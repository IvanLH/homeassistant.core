"""Tests for the Interactions API helpers in Google Generative AI Conversation."""

from typing import override
from unittest.mock import AsyncMock, MagicMock

from google.genai import interactions
import probatio
import pytest

from homeassistant.components import conversation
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
    convert_chat_log_to_interactions_steps,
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
        {
            "native": ContentDetails(
                part_details=[
                    PartDetails(part_type="function_call", index=0),
                    PartDetails(part_type="function_call", index=1),
                ]
            )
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
                        part_type="native_step",
                        index=0,
                        length=0,
                        native_step={
                            "type": "google_search_call",
                            "id": "search_1",
                            "arguments": {"queries": ["home assistant"]},
                            "signature": "gs-sig",
                        },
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


async def test_transform_interactions_stream_step_delta_metadata_usage() -> None:
    """Test extracting total_usage from StepDelta metadata."""
    chat_log = MagicMock()
    reported_usage: list[TokenUsage] = []

    events: list[interactions.InteractionSSEEvent] = [
        interactions.StepStart(
            index=0,
            step=interactions.ModelOutputStep(),
        ),
        interactions.StepDelta(
            index=0,
            delta=interactions.TextDelta(text="Hello, "),
        ),
        interactions.StepDelta(
            index=0,
            delta=interactions.TextDelta(text="world!"),
            metadata=interactions.StepDeltaMetadata(
                total_usage=interactions.Usage(
                    total_input_tokens=10,
                    total_cached_tokens=0,
                    total_output_tokens=5,
                )
            ),
        ),
        interactions.StepStop(index=0),
        interactions.InteractionCompletedEvent(
            interaction=interactions.InteractionSseEventInteraction(
                id="int_1",
                status="completed",
                created="",
                model="gemini-2.5-flash",
                object="interaction",
                updated="",
            ),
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
        {"content": "Hello, "},
        {"content": "world!"},
    ]
    chat_log.async_trace.assert_called_with(
        {
            "stats": {
                "input_tokens": 10,
                "cached_input_tokens": 0,
                "output_tokens": 5,
            }
        }
    )
    assert reported_usage == [
        TokenUsage(input_tokens=10, cached_input_tokens=0, output_tokens=5)
    ]


async def test_transform_interactions_stream_thought_summary_nested_content() -> None:
    """Test streaming thought summary with nested content text."""
    chat_log = MagicMock()
    events: list[interactions.InteractionSSEEvent] = [
        interactions.StepStart(
            index=0,
            step=interactions.ThoughtStep(),
        ),
        interactions.StepDelta(
            index=0,
            delta=interactions.ThoughtSummaryDelta(
                content=interactions.TextContent(text="Summarized reasoning"),
            ),
        ),
        interactions.StepStop(index=0),
    ]

    deltas = [
        delta
        async for delta in transform_interactions_stream(
            chat_log, _async_iter_events(events)
        )
    ]

    assert deltas == [
        {"role": "assistant"},
        {"thinking_content": "Summarized reasoning"},
    ]


async def test_transform_interactions_stream_gemini_3_flash_userland_tool(
    hass: HomeAssistant,
) -> None:
    """Test replaying recorded gemini-3.8-flash userland tool stream."""
    chat_log = conversation.ChatLog(hass, "test_conversation")
    chat_log.async_add_user_content(
        conversation.UserContent(content="What is the weather in Paris?")
    )

    thought_sig = "thought_sig_weather_123"
    events: list[interactions.InteractionSSEEvent] = [
        interactions.InteractionCreatedEvent(
            interaction=interactions.InteractionSseEventInteraction(
                id="",
                status="in_progress",
                model="gemini-3.8-flash",
                object="interaction",
            )
        ),
        interactions.InteractionStatusUpdate(
            interaction_id="",
            status="in_progress",
        ),
        interactions.StepStart(
            index=0,
            step=interactions.ThoughtStep(),
        ),
        interactions.StepDelta(
            index=0,
            delta=interactions.ThoughtSignatureDelta(signature=thought_sig),
        ),
        interactions.StepStop(index=0),
        interactions.StepStart(
            index=1,
            step=interactions.FunctionCallStep(
                arguments={},
                id="call_647382",
                name="get_weather",
            ),
        ),
        interactions.StepDelta(
            index=1,
            delta=interactions.ArgumentsDelta(arguments='{"location":"Paris"}'),
        ),
        interactions.StepStop(index=1),
        interactions.InteractionCompletedEvent(
            interaction=interactions.InteractionSseEventInteraction(
                id="",
                status="requires_action",
                model="gemini-3.8-flash",
                object="interaction",
            )
        ),
    ]

    chat_log.llm_api = MagicMock()
    chat_log.llm_api.async_call_tool = AsyncMock(
        return_value=llm.ToolResult(data={"temperature": "18°C"})
    )

    contents = [
        c
        async for c in chat_log.async_add_delta_content_stream(
            "test_agent",
            transform_interactions_stream(chat_log, _async_iter_events(events)),
        )
    ]

    assistant_content = next(
        c for c in contents if isinstance(c, conversation.AssistantContent)
    )
    assert assistant_content.tool_calls == [
        llm.ToolInput(
            tool_name="get_weather",
            tool_args={"location": "Paris"},
            id="call_647382",
        )
    ]
    assert assistant_content.native == ContentDetails(
        part_details=[
            PartDetails(
                part_type="thought",
                index=0,
                length=0,
                thought_signature=thought_sig,
            ),
            PartDetails(
                part_type="function_call",
                index=0,
            ),
        ]
    )


async def test_transform_interactions_stream_gemini_3_flash_google_search(
    hass: HomeAssistant,
) -> None:
    """Test replaying recorded gemini-3.8-flash Google Search stream."""
    chat_log = conversation.ChatLog(hass, "test_conversation")
    chat_log.async_add_user_content(
        conversation.UserContent(content="who won Super Bowl LX 2026?")
    )

    search_sig = "search_sig_superbowl_123"
    thought_sig = "thought_sig_superbowl_456"
    events: list[interactions.InteractionSSEEvent] = [
        interactions.InteractionCreatedEvent(
            interaction=interactions.InteractionSseEventInteraction(
                id="",
                status="in_progress",
                model="gemini-3.8-flash",
                object="interaction",
            )
        ),
        interactions.InteractionStatusUpdate(
            interaction_id="",
            status="in_progress",
        ),
        interactions.StepStart(
            index=0,
            step=interactions.GoogleSearchCallStep(
                arguments=interactions.GoogleSearchCallArguments(queries=None),
                id="call_491782",
                signature="",
            ),
        ),
        interactions.StepDelta(
            index=0,
            delta=interactions.GoogleSearchCallDelta(
                arguments=interactions.GoogleSearchCallArguments(
                    queries=[
                        "Super Bowl LX 2026 winner",
                        "Super Bowl LX date location",
                    ]
                ),
                signature=search_sig,
            ),
        ),
        interactions.StepStop(index=0),
        interactions.StepStart(
            index=1,
            step=interactions.GoogleSearchResultStep(
                call_id="call_491782",
                result=[],
                signature="",
            ),
        ),
        interactions.StepDelta(
            index=1,
            delta=interactions.GoogleSearchResultDelta(
                result=[interactions.GoogleSearchResult(search_suggestions="...")],
                signature="res_sig_abc",
            ),
        ),
        interactions.StepStop(index=1),
        interactions.StepStart(
            index=2,
            step=interactions.ThoughtStep(),
        ),
        interactions.StepDelta(
            index=2,
            delta=interactions.ThoughtSignatureDelta(signature=thought_sig),
        ),
        interactions.StepStop(index=2),
        interactions.StepStart(
            index=3,
            step=interactions.ModelOutputStep(),
        ),
        interactions.StepDelta(
            index=3,
            delta=interactions.TextDelta(
                text="The **Seattle Seahawks** won Super Bowl LX on February 8, 2026."
            ),
        ),
        interactions.StepStop(index=3),
        interactions.InteractionCompletedEvent(
            interaction=interactions.InteractionSseEventInteraction(
                id="",
                status="completed",
                model="gemini-3.8-flash",
                object="interaction",
            )
        ),
    ]

    contents = [
        c
        async for c in chat_log.async_add_delta_content_stream(
            "test_agent",
            transform_interactions_stream(chat_log, _async_iter_events(events)),
        )
    ]

    assistant_content = next(
        c for c in contents if isinstance(c, conversation.AssistantContent)
    )
    assert (
        assistant_content.content
        == "The **Seattle Seahawks** won Super Bowl LX on February 8, 2026."
    )
    assert assistant_content.tool_calls == [
        llm.ToolInput(
            tool_name="google_search",
            tool_args={
                "queries": [
                    "Super Bowl LX 2026 winner",
                    "Super Bowl LX date location",
                ]
            },
            id="call_491782",
            external=True,
        )
    ]
    assert assistant_content.native == ContentDetails(
        part_details=[
            PartDetails(
                part_type="native_step",
                index=0,
                length=0,
                native_step={
                    "type": "google_search_call",
                    "id": "call_491782",
                    "arguments": {
                        "queries": [
                            "Super Bowl LX 2026 winner",
                            "Super Bowl LX date location",
                        ]
                    },
                    "signature": search_sig,
                },
            ),
            PartDetails(
                part_type="native_step",
                index=1,
                length=0,
                native_step={
                    "type": "google_search_result",
                    "call_id": "call_491782",
                    "result": [{"search_suggestions": "..."}],
                    "signature": "res_sig_abc",
                },
            ),
            PartDetails(
                part_type="thought",
                index=0,
                length=0,
                thought_signature=thought_sig,
            ),
        ]
    )


async def test_transform_interactions_stream_multi_search_and_thought(
    hass: HomeAssistant,
) -> None:
    """Test streaming multiple Google Searches and thoughts in a single turn."""
    chat_log = conversation.ChatLog(hass, "test_conversation")

    thought_1 = "First thought."
    thought_2 = "Second thought."
    sig_t1 = "sig_thought_1"
    sig_t2 = "sig_thought_2"
    sig_s1 = "sig_search_1"
    sig_s2 = "sig_search_2"
    events: list[interactions.InteractionSSEEvent] = [
        interactions.StepStart(
            index=0,
            step=interactions.ThoughtStep(),
        ),
        interactions.StepDelta(
            index=0,
            delta=interactions.ThoughtSummaryDelta(
                content=interactions.TextContent(text=thought_1),
            ),
        ),
        interactions.StepDelta(
            index=0,
            delta=interactions.ThoughtSignatureDelta(signature=sig_t1),
        ),
        interactions.StepStop(index=0),
        interactions.StepStart(
            index=1,
            step=interactions.GoogleSearchCallStep(
                id="search_1",
                arguments=interactions.GoogleSearchCallArguments(queries=None),
            ),
        ),
        interactions.StepDelta(
            index=1,
            delta=interactions.GoogleSearchCallDelta(
                signature=sig_s1,
                arguments=interactions.GoogleSearchCallArguments(queries=["query 1"]),
            ),
        ),
        interactions.StepStop(index=1),
        interactions.StepStart(
            index=2,
            step=interactions.ThoughtStep(),
        ),
        interactions.StepDelta(
            index=2,
            delta=interactions.ThoughtSummaryDelta(
                content=interactions.TextContent(text=thought_2),
            ),
        ),
        interactions.StepDelta(
            index=2,
            delta=interactions.ThoughtSignatureDelta(signature=sig_t2),
        ),
        interactions.StepStop(index=2),
        interactions.StepStart(
            index=3,
            step=interactions.GoogleSearchCallStep(
                id="search_2",
                arguments=interactions.GoogleSearchCallArguments(queries=None),
            ),
        ),
        interactions.StepDelta(
            index=3,
            delta=interactions.GoogleSearchCallDelta(
                signature=sig_s2,
                arguments=interactions.GoogleSearchCallArguments(queries=["query 2"]),
            ),
        ),
        interactions.StepStop(index=3),
        interactions.StepStart(
            index=4,
            step=interactions.ModelOutputStep(),
        ),
        interactions.StepDelta(
            index=4,
            delta=interactions.TextDelta(text="Final answer."),
        ),
        interactions.StepStop(index=4),
    ]

    contents = [
        c
        async for c in chat_log.async_add_delta_content_stream(
            "test_agent",
            transform_interactions_stream(chat_log, _async_iter_events(events)),
        )
    ]

    assistant_content = next(
        c for c in contents if isinstance(c, conversation.AssistantContent)
    )
    assert assistant_content.content == "Final answer."
    assert assistant_content.thinking_content == f"{thought_1}{thought_2}"
    assert assistant_content.tool_calls is not None
    assert len(assistant_content.tool_calls) == 2
    assert assistant_content.tool_calls[0].tool_args == {"queries": ["query 1"]}
    assert assistant_content.tool_calls[1].tool_args == {"queries": ["query 2"]}
    assert assistant_content.native == ContentDetails(
        part_details=[
            PartDetails(
                part_type="thought",
                index=0,
                length=len(thought_1),
                thought_signature=sig_t1,
            ),
            PartDetails(
                part_type="native_step",
                index=0,
                length=0,
                native_step={
                    "type": "google_search_call",
                    "id": "search_1",
                    "arguments": {"queries": ["query 1"]},
                    "signature": sig_s1,
                },
            ),
            PartDetails(
                part_type="thought",
                index=len(thought_1),
                length=len(thought_2),
                thought_signature=sig_t2,
            ),
            PartDetails(
                part_type="native_step",
                index=1,
                length=0,
                native_step={
                    "type": "google_search_call",
                    "id": "search_2",
                    "arguments": {"queries": ["query 2"]},
                    "signature": sig_s2,
                },
            ),
        ]
    )


async def test_transform_interactions_stream_native_step_url_context(
    hass: HomeAssistant,
) -> None:
    """Test capturing non-HA URL context call and result steps as native_step."""
    chat_log = conversation.ChatLog(hass, "test_conversation")

    events: list[interactions.InteractionSSEEvent] = [
        interactions.StepStart(
            index=0,
            step=interactions.URLContextCallStep(
                id="url_1",
                arguments=interactions.URLContextCallArguments(urls=None),
            ),
        ),
        interactions.StepDelta(
            index=0,
            delta=interactions.URLContextCallDelta(
                arguments=interactions.URLContextCallArguments(
                    urls=["https://example.com"]
                ),
                signature="url_call_sig",
            ),
        ),
        interactions.StepStop(index=0),
        interactions.StepStart(
            index=1,
            step=interactions.URLContextResultStep(
                call_id="url_1",
                result=[],
            ),
        ),
        interactions.StepDelta(
            index=1,
            delta=interactions.URLContextResultDelta(
                result=[
                    interactions.URLContextResult(
                        url="https://example.com",
                        status="success",
                    )
                ],
                signature="url_res_sig",
            ),
        ),
        interactions.StepStop(index=1),
        interactions.StepStart(
            index=2,
            step=interactions.ModelOutputStep(),
        ),
        interactions.StepDelta(
            index=2,
            delta=interactions.TextDelta(text="Summary ready."),
        ),
        interactions.StepStop(index=2),
    ]

    contents = [
        c
        async for c in chat_log.async_add_delta_content_stream(
            "test_agent",
            transform_interactions_stream(chat_log, _async_iter_events(events)),
        )
    ]

    assistant_content = next(
        c for c in contents if isinstance(c, conversation.AssistantContent)
    )
    assert assistant_content.content == "Summary ready."
    assert assistant_content.native == ContentDetails(
        part_details=[
            PartDetails(
                part_type="native_step",
                index=0,
                length=0,
                native_step={
                    "type": "url_context_call",
                    "id": "url_1",
                    "arguments": {"urls": ["https://example.com"]},
                    "signature": "url_call_sig",
                },
            ),
            PartDetails(
                part_type="native_step",
                index=0,
                length=0,
                native_step={
                    "type": "url_context_result",
                    "call_id": "url_1",
                    "result": [{"url": "https://example.com", "status": "success"}],
                    "signature": "url_res_sig",
                },
            ),
        ]
    )


async def test_transform_interactions_stream_invalid_tool_args() -> None:
    """Test invalid and non-dict JSON tool arguments fall back to empty dict."""
    chat_log = MagicMock()
    events: list[interactions.InteractionSSEEvent] = [
        interactions.StepStart(
            index=0,
            step=interactions.FunctionCallStep(id="c1", name="fn_bad", arguments={}),
        ),
        interactions.StepDelta(
            index=0, delta=interactions.ArgumentsDelta(arguments="{not-json")
        ),
        interactions.StepStop(index=0),
        interactions.StepStart(
            index=1,
            step=interactions.FunctionCallStep(id="c2", name="fn_list", arguments={}),
        ),
        interactions.StepDelta(
            index=1, delta=interactions.ArgumentsDelta(arguments="[1, 2]")
        ),
        interactions.StepStop(index=1),
    ]
    deltas = [
        d
        async for d in transform_interactions_stream(
            chat_log, _async_iter_events(events)
        )
    ]
    assert deltas[1] == {
        "tool_calls": [llm.ToolInput(tool_name="fn_bad", tool_args={}, id="c1")]
    }
    assert deltas[2] == {
        "tool_calls": [llm.ToolInput(tool_name="fn_list", tool_args={}, id="c2")]
    }


async def test_transform_interactions_stream_recursive_delta_and_eof_flush() -> None:
    """Test recursive nested dict/list delta merge, empty-string guard, and EOF flush."""
    chat_log = MagicMock()
    events: list[interactions.InteractionSSEEvent] = [
        interactions.StepStart(
            index=0,
            step=interactions.GoogleSearchCallStep(
                id="gs1",
                arguments=interactions.GoogleSearchCallArguments(queries=["first"]),
                signature="sig-keep",
            ),
        ),
        interactions.StepDelta(
            index=0,
            delta=interactions.GoogleSearchCallDelta(
                arguments=interactions.GoogleSearchCallArguments(queries=["second"]),
                signature="",
            ),
        ),
    ]
    deltas = [
        d
        async for d in transform_interactions_stream(
            chat_log, _async_iter_events(events)
        )
    ]
    assert deltas == [
        {"role": "assistant"},
        {
            "tool_calls": [
                llm.ToolInput(
                    tool_name="google_search",
                    tool_args={"queries": ["first", "second"]},
                    id="gs1",
                    external=True,
                )
            ]
        },
        {
            "native": ContentDetails(
                part_details=[
                    PartDetails(
                        part_type="native_step",
                        index=0,
                        length=0,
                        native_step={
                            "type": "google_search_call",
                            "id": "gs1",
                            "arguments": {"queries": ["first", "second"]},
                            "signature": "sig-keep",
                        },
                    )
                ]
            )
        },
    ]


async def test_transform_interactions_stream_error_defers_role_and_wraps() -> None:
    """Test error after InteractionCreatedEvent does not emit role delta."""
    chat_log = MagicMock()
    events: list[interactions.InteractionSSEEvent] = [
        interactions.InteractionCreatedEvent(
            interaction=interactions.InteractionSseEventInteraction(
                id="i1",
                status="in_progress",
                model="gemini-3.8-flash",
                object="interaction",
            )
        ),
        interactions.ErrorEvent(
            event_type="error",
            error=interactions.Error(message="boom"),
        ),
    ]
    collected: list[conversation.AssistantContentDeltaDict] = []

    async def _drain() -> None:
        collected.extend(
            [
                delta
                async for delta in transform_interactions_stream(
                    chat_log, _async_iter_events(events)
                )
            ]
        )

    with pytest.raises(HomeAssistantError, match="boom"):
        await _drain()
    assert collected == []

    class _RaisingStream:
        def __aiter__(self) -> _RaisingStream:
            return self

        async def __anext__(self) -> interactions.InteractionSSEEvent:
            raise ValueError("bad chunk")

    with pytest.raises(HomeAssistantError, match="ValueError"):
        async for _ in transform_interactions_stream(chat_log, _RaisingStream()):
            pass


async def test_transform_interactions_stream_usage_priority_and_partial() -> None:
    """Test StepStop prefers cumulative usage and ignores all-None usage."""
    chat_log = MagicMock()
    reported: list[TokenUsage] = []
    events: list[interactions.InteractionSSEEvent] = [
        interactions.StepStart(index=0, step=interactions.ModelOutputStep()),
        interactions.StepDelta(index=0, delta=interactions.TextDelta(text="Hi")),
        interactions.StepStop(
            index=0,
            step_usage=interactions.Usage(total_input_tokens=1, total_output_tokens=2),
            usage=interactions.Usage(
                total_input_tokens=10, total_cached_tokens=3, total_output_tokens=5
            ),
        ),
        interactions.InteractionStatusUpdate(
            interaction_id="i1",
            status="in_progress",
            usage=interactions.Usage(),
        ),
    ]
    _ = [
        d
        async for d in transform_interactions_stream(
            chat_log, _async_iter_events(events), reported.append
        )
    ]
    assert reported == [
        TokenUsage(input_tokens=10, cached_input_tokens=3, output_tokens=5)
    ]
    chat_log.async_trace.assert_called_once_with(
        {
            "stats": {
                "input_tokens": 10,
                "cached_input_tokens": 3,
                "output_tokens": 5,
            }
        }
    )

    chat_log_partial = MagicMock()
    partial_events: list[interactions.InteractionSSEEvent] = [
        interactions.InteractionStatusUpdate(
            interaction_id="i2",
            status="in_progress",
            usage=interactions.Usage(total_input_tokens=7, total_output_tokens=None),
        ),
    ]
    _ = [
        d
        async for d in transform_interactions_stream(
            chat_log_partial, _async_iter_events(partial_events)
        )
    ]
    chat_log_partial.async_trace.assert_not_called()


async def test_convert_chat_log_to_interactions_steps_simple(
    hass: HomeAssistant,
) -> None:
    """Test converting basic user and assistant conversation history to steps."""
    chat_log = conversation.ChatLog(hass, "test_conversation")
    chat_log.async_add_user_content(conversation.UserContent(content="Hello"))
    chat_log.async_add_assistant_content_without_tools(
        conversation.AssistantContent(
            agent_id="test_agent",
            content="Hello there!",
        )
    )
    chat_log.async_add_user_content(conversation.UserContent(content="How are you?"))

    steps = convert_chat_log_to_interactions_steps(chat_log)

    assert len(steps) == 3
    assert steps[0] == interactions.UserInputStep(
        content=[interactions.TextContent(text="Hello")]
    )
    assert steps[1] == interactions.ModelOutputStep(
        content=[interactions.TextContent(text="Hello there!")]
    )
    assert steps[2] == interactions.UserInputStep(
        content=[interactions.TextContent(text="How are you?")]
    )


async def test_convert_chat_log_to_interactions_steps_google_search_multiturn(
    hass: HomeAssistant,
) -> None:
    """Test converting Google Search conversation turn to steps for multi-turn follow-up."""
    chat_log = conversation.ChatLog(hass, "test_conversation")
    chat_log.async_add_user_content(
        conversation.UserContent(content="who won Super Bowl LX 2026?")
    )

    search_sig = "search_sig_super_bowl_123"
    thought_sig = "thought_sig_super_bowl_456"

    chat_log.async_add_assistant_content_without_tools(
        conversation.AssistantContent(
            agent_id="test_agent",
            content="The **Seattle Seahawks** won Super Bowl LX on February 8, 2026.",
            tool_calls=[
                llm.ToolInput(
                    tool_name="google_search",
                    tool_args={
                        "queries": [
                            "Super Bowl LX 2026 winner",
                            "Super Bowl LX date location",
                        ]
                    },
                    id="call_491782",
                    external=True,
                )
            ],
            native=ContentDetails(
                part_details=[
                    PartDetails(
                        part_type="native_step",
                        index=0,
                        length=0,
                        native_step={
                            "type": "google_search_call",
                            "id": "call_491782",
                            "arguments": {
                                "queries": [
                                    "Super Bowl LX 2026 winner",
                                    "Super Bowl LX date location",
                                ]
                            },
                            "signature": search_sig,
                            "search_type": "web_search",
                        },
                    ),
                    PartDetails(
                        part_type="native_step",
                        index=1,
                        length=0,
                        native_step={
                            "type": "google_search_result",
                            "call_id": "call_491782",
                            "result": [{"search_suggestions": "..."}],
                            "signature": "res_sig_super_bowl_789",
                        },
                    ),
                    PartDetails(
                        part_type="thought",
                        index=0,
                        length=0,
                        thought_signature=thought_sig,
                    ),
                ]
            ),
        )
    )

    chat_log.async_add_user_content(
        conversation.UserContent(content="what is the score")
    )

    steps = convert_chat_log_to_interactions_steps(chat_log)

    assert len(steps) == 6
    assert steps[0] == interactions.UserInputStep(
        content=[interactions.TextContent(text="who won Super Bowl LX 2026?")]
    )
    assert steps[1] == interactions.GoogleSearchCallStep(
        arguments=interactions.GoogleSearchCallArguments(
            queries=[
                "Super Bowl LX 2026 winner",
                "Super Bowl LX date location",
            ]
        ),
        id="call_491782",
        signature=search_sig,
        search_type="web_search",
    )
    assert steps[2] == interactions.GoogleSearchResultStep(
        call_id="call_491782",
        result=[interactions.GoogleSearchResult(search_suggestions="...")],
        signature="res_sig_super_bowl_789",
    )
    assert steps[3] == interactions.ThoughtStep(
        signature=thought_sig,
    )
    assert steps[4] == interactions.ModelOutputStep(
        content=[
            interactions.TextContent(
                text="The **Seattle Seahawks** won Super Bowl LX on February 8, 2026."
            )
        ]
    )
    assert steps[5] == interactions.UserInputStep(
        content=[interactions.TextContent(text="what is the score")]
    )

    request = build_interaction_request(
        model="gemini-3.8-flash",
        input_content=steps,
        stream=True,
    )
    assert request["input"] == steps
    assert request["model"] == "gemini-3.8-flash"
    assert request["store"] is False
    assert request["stream"] is True


async def test_convert_chat_log_to_interactions_steps_userland_tool_multiturn(
    hass: HomeAssistant,
) -> None:
    """Test converting userland tool call and result to steps."""
    chat_log = conversation.ChatLog(hass, "test_conversation")
    chat_log.async_add_user_content(
        conversation.UserContent(content="What is the weather in Paris?")
    )

    thought_sig_1 = "sig_weather_call_1"
    thought_sig_2 = "sig_weather_output_2"
    tool_call_events: list[interactions.InteractionSSEEvent] = [
        interactions.StepStart(index=0, step=interactions.ThoughtStep()),
        interactions.StepDelta(
            index=0,
            delta=interactions.ThoughtSignatureDelta(signature=thought_sig_1),
        ),
        interactions.StepStop(index=0),
        interactions.StepStart(
            index=1,
            step=interactions.FunctionCallStep(
                arguments={},
                id="call_647382",
                name="get_weather",
            ),
        ),
        interactions.StepDelta(
            index=1,
            delta=interactions.ArgumentsDelta(arguments='{"location":"Paris"}'),
        ),
        interactions.StepStop(index=1),
    ]

    chat_log.llm_api = MagicMock()
    chat_log.llm_api.async_call_tool = AsyncMock(
        return_value=llm.ToolResult(data={"temperature": "18°C", "condition": "Sunny"})
    )

    async for _ in chat_log.async_add_delta_content_stream(
        "test_agent",
        transform_interactions_stream(chat_log, _async_iter_events(tool_call_events)),
    ):
        pass

    response_events: list[interactions.InteractionSSEEvent] = [
        interactions.StepStart(index=0, step=interactions.ThoughtStep()),
        interactions.StepDelta(
            index=0,
            delta=interactions.ThoughtSignatureDelta(signature=thought_sig_2),
        ),
        interactions.StepStop(index=0),
        interactions.StepStart(index=1, step=interactions.ModelOutputStep()),
        interactions.StepDelta(
            index=1,
            delta=interactions.TextDelta(
                text="The weather in Paris is sunny and 18°C."
            ),
        ),
        interactions.StepStop(index=1),
    ]

    async for _ in chat_log.async_add_delta_content_stream(
        "test_agent",
        transform_interactions_stream(chat_log, _async_iter_events(response_events)),
    ):
        pass

    chat_log.async_add_user_content(
        conversation.UserContent(content="What should I wear there?")
    )

    steps = convert_chat_log_to_interactions_steps(chat_log)

    assert len(steps) == 7
    assert steps[0] == interactions.UserInputStep(
        content=[interactions.TextContent(text="What is the weather in Paris?")]
    )
    assert steps[1] == interactions.ThoughtStep(signature=thought_sig_1)
    assert steps[2] == interactions.FunctionCallStep(
        arguments={"location": "Paris"},
        id="call_647382",
        name="get_weather",
    )
    assert steps[3] == interactions.FunctionResultStep(
        call_id="call_647382",
        name="get_weather",
        result={"temperature": "18°C", "condition": "Sunny"},
    )
    assert steps[4] == interactions.ThoughtStep(signature=thought_sig_2)
    assert steps[5] == interactions.ModelOutputStep(
        content=[
            interactions.TextContent(text="The weather in Paris is sunny and 18°C.")
        ]
    )
    assert steps[6] == interactions.UserInputStep(
        content=[interactions.TextContent(text="What should I wear there?")]
    )


async def test_convert_chat_log_to_interactions_steps_tool_error(
    hass: HomeAssistant,
) -> None:
    """Test converting tool error result to FunctionResultStep with is_error flag."""
    chat_log = conversation.ChatLog(hass, "test_conversation")
    chat_log.async_add_user_content(
        conversation.UserContent(content="Turn on the living room light")
    )

    events: list[interactions.InteractionSSEEvent] = [
        interactions.StepStart(
            index=0,
            step=interactions.FunctionCallStep(
                arguments={"entity_id": "light.living_room"},
                id="call_999",
                name="turn_on",
            ),
        ),
        interactions.StepStop(index=0),
    ]

    chat_log.llm_api = MagicMock()
    chat_log.llm_api.async_call_tool = AsyncMock(
        return_value=llm.ToolResult(data={"error": "Device unreachable"}, error=True)
    )

    async for _ in chat_log.async_add_delta_content_stream(
        "test_agent",
        transform_interactions_stream(chat_log, _async_iter_events(events)),
    ):
        pass

    steps = convert_chat_log_to_interactions_steps(chat_log)

    assert len(steps) == 3
    assert steps[0] == interactions.UserInputStep(
        content=[interactions.TextContent(text="Turn on the living room light")]
    )
    assert steps[1] == interactions.FunctionCallStep(
        arguments={"entity_id": "light.living_room"},
        id="call_999",
        name="turn_on",
    )
    assert steps[2] == interactions.FunctionResultStep(
        call_id="call_999",
        name="turn_on",
        result={"error": "Device unreachable"},
        is_error=True,
    )


async def test_convert_chat_log_to_interactions_steps_thought_with_signature(
    hass: HomeAssistant,
) -> None:
    """Test converting thinking_content with thought signature to ThoughtStep."""
    chat_log = conversation.ChatLog(hass, "test_conversation")
    chat_log.async_add_user_content(conversation.UserContent(content="What is 2+2?"))

    thought_sig = "thought_sig_calc_123"

    chat_log.async_add_assistant_content_without_tools(
        conversation.AssistantContent(
            agent_id="test_agent",
            thinking_content="Calculating 2+2=4.",
            content="2 + 2 = 4.",
            native=ContentDetails(
                part_details=[
                    PartDetails(
                        part_type="thought",
                        index=0,
                        length=18,
                        thought_signature=thought_sig,
                    )
                ]
            ),
        )
    )

    chat_log.async_add_user_content(
        conversation.UserContent(content="And what is 4+4?")
    )

    steps = convert_chat_log_to_interactions_steps(chat_log)

    assert len(steps) == 4
    assert steps[0] == interactions.UserInputStep(
        content=[interactions.TextContent(text="What is 2+2?")]
    )
    assert steps[1] == interactions.ThoughtStep(
        signature=thought_sig,
        summary=[interactions.TextContent(text="Calculating 2+2=4.")],
    )
    assert steps[2] == interactions.ModelOutputStep(
        content=[interactions.TextContent(text="2 + 2 = 4.")]
    )
    assert steps[3] == interactions.UserInputStep(
        content=[interactions.TextContent(text="And what is 4+4?")]
    )


async def test_convert_chat_log_to_interactions_steps_multi_thought_and_search(
    hass: HomeAssistant,
) -> None:
    """Test converting history with multiple thoughts and searches chronologically."""
    chat_log = conversation.ChatLog(hass, "test_conversation")
    chat_log.async_add_user_content(
        conversation.UserContent(content="What should I wear in Paris?")
    )

    thought_1 = "Checking weather first."
    thought_2 = "Checking clothing recommendations."
    sig_t1 = "sig_thought_1"
    sig_t2 = "sig_thought_2"
    sig_s1 = "sig_search_1"
    sig_s2 = "sig_search_2"

    chat_log.async_add_assistant_content_without_tools(
        conversation.AssistantContent(
            agent_id="test_agent",
            content="Wear a light jacket!",
            thinking_content=f"{thought_1}{thought_2}",
            tool_calls=[
                llm.ToolInput(
                    tool_name="google_search",
                    tool_args={"queries": ["weather in Paris"]},
                    id="search_call_1",
                    external=True,
                ),
                llm.ToolInput(
                    tool_name="google_search",
                    tool_args={"queries": ["what to wear in Paris sunny 18C"]},
                    id="search_call_2",
                    external=True,
                ),
            ],
            native=ContentDetails(
                part_details=[
                    PartDetails(
                        part_type="thought",
                        index=0,
                        length=len(thought_1),
                        thought_signature=sig_t1,
                    ),
                    PartDetails(
                        part_type="native_step",
                        index=0,
                        length=0,
                        native_step={
                            "type": "google_search_call",
                            "id": "search_call_1",
                            "arguments": {"queries": ["weather in Paris"]},
                            "signature": sig_s1,
                            "search_type": "web_search",
                        },
                    ),
                    PartDetails(
                        part_type="thought",
                        index=len(thought_1),
                        length=len(thought_2),
                        thought_signature=sig_t2,
                    ),
                    PartDetails(
                        part_type="native_step",
                        index=1,
                        length=0,
                        native_step={
                            "type": "google_search_call",
                            "id": "search_call_2",
                            "arguments": {
                                "queries": ["what to wear in Paris sunny 18C"]
                            },
                            "signature": sig_s2,
                            "search_type": "web_search",
                        },
                    ),
                ]
            ),
        )
    )

    chat_log.async_add_user_content(
        conversation.UserContent(content="Any umbrella needed?")
    )

    steps = convert_chat_log_to_interactions_steps(chat_log)

    assert len(steps) == 7
    assert steps[0] == interactions.UserInputStep(
        content=[interactions.TextContent(text="What should I wear in Paris?")]
    )
    assert steps[1] == interactions.ThoughtStep(
        signature=sig_t1,
        summary=[interactions.TextContent(text=thought_1)],
    )
    assert steps[2] == interactions.GoogleSearchCallStep(
        id="search_call_1",
        arguments=interactions.GoogleSearchCallArguments(queries=["weather in Paris"]),
        signature=sig_s1,
        search_type="web_search",
    )
    assert steps[3] == interactions.ThoughtStep(
        signature=sig_t2,
        summary=[interactions.TextContent(text=thought_2)],
    )
    assert steps[4] == interactions.GoogleSearchCallStep(
        id="search_call_2",
        arguments=interactions.GoogleSearchCallArguments(
            queries=["what to wear in Paris sunny 18C"]
        ),
        signature=sig_s2,
        search_type="web_search",
    )
    assert steps[5] == interactions.ModelOutputStep(
        content=[interactions.TextContent(text="Wear a light jacket!")]
    )
    assert steps[6] == interactions.UserInputStep(
        content=[interactions.TextContent(text="Any umbrella needed?")]
    )


async def test_convert_chat_log_to_interactions_steps_native_step_roundtrip(
    hass: HomeAssistant,
) -> None:
    """Test replaying non-HA URL context native_step entries back into SDK steps."""
    chat_log = conversation.ChatLog(hass, "test_conversation")
    chat_log.async_add_user_content(
        conversation.UserContent(content="Summarize https://example.com")
    )
    chat_log.async_add_assistant_content_without_tools(
        conversation.AssistantContent(
            agent_id="test_agent",
            content="Summary ready.",
            native=ContentDetails(
                part_details=[
                    PartDetails(
                        part_type="native_step",
                        index=0,
                        length=0,
                        native_step={
                            "type": "url_context_call",
                            "id": "url_1",
                            "arguments": {"urls": ["https://example.com"]},
                            "signature": "url_call_sig",
                        },
                    ),
                    PartDetails(
                        part_type="native_step",
                        index=0,
                        length=0,
                        native_step={
                            "type": "url_context_result",
                            "call_id": "url_1",
                            "result": [
                                {"url": "https://example.com", "status": "success"}
                            ],
                            "signature": "url_res_sig",
                        },
                    ),
                ]
            ),
        )
    )

    steps = convert_chat_log_to_interactions_steps(chat_log)

    assert steps == [
        interactions.UserInputStep(
            content=[interactions.TextContent(text="Summarize https://example.com")]
        ),
        interactions.URLContextCallStep(
            id="url_1",
            arguments=interactions.URLContextCallArguments(
                urls=["https://example.com"]
            ),
            signature="url_call_sig",
        ),
        interactions.URLContextResultStep(
            call_id="url_1",
            result=[
                interactions.URLContextResult(
                    url="https://example.com",
                    status="success",
                )
            ],
            signature="url_res_sig",
        ),
        interactions.ModelOutputStep(
            content=[interactions.TextContent(text="Summary ready.")]
        ),
    ]


async def test_convert_chat_log_to_interactions_steps_mixed_order_and_thoughts(
    hass: HomeAssistant,
) -> None:
    """Test mixed thought/function_call ordering and signature-only thought slicing."""
    chat_log = conversation.ChatLog(hass, "test_conversation")
    chat_log.async_add_user_content(conversation.UserContent(content=""))
    chat_log.content.append(
        conversation.AssistantContent(
            agent_id="test_agent",
            thinking_content="First summary.",
            tool_calls=[
                llm.ToolInput(tool_name="fn_one", tool_args={"a": 1}, id="c1"),
                llm.ToolInput(tool_name="fn_two", tool_args={"b": 2}, id="c2"),
            ],
            native=ContentDetails(
                part_details=[
                    PartDetails(
                        part_type="thought",
                        index=0,
                        length=len("First summary."),
                        thought_signature="sig_1",
                    ),
                    PartDetails(part_type="function_call", index=0),
                    PartDetails(part_type="function_call", index=0),
                    PartDetails(
                        part_type="thought",
                        index=0,
                        length=0,
                        thought_signature="sig_only",
                    ),
                    PartDetails(part_type="function_call", index=1),
                ]
            ),
        )
    )

    steps = convert_chat_log_to_interactions_steps(chat_log)

    assert steps == [
        interactions.UserInputStep(content=[interactions.TextContent(text=" ")]),
        interactions.ThoughtStep(
            signature="sig_1",
            summary=[interactions.TextContent(text="First summary.")],
        ),
        interactions.FunctionCallStep(id="c1", name="fn_one", arguments={"a": 1}),
        interactions.FunctionCallStep(id="c2", name="fn_two", arguments={"b": 2}),
        interactions.ThoughtStep(signature="sig_only", summary=None),
    ]


async def test_convert_chat_log_to_interactions_steps_fallbacks_and_id_isolation(
    hass: HomeAssistant,
) -> None:
    """Test thinking/search fallbacks and non-search native_step id isolation."""
    chat_log = conversation.ChatLog(hass, "test_conversation")
    chat_log.content.append(
        conversation.AssistantContent(
            agent_id="test_agent",
            thinking_content="Fallback thought",
            tool_calls=[
                llm.ToolInput(
                    tool_name="google_search",
                    tool_args={"queries": ["ha"]},
                    id="gs_fallback",
                    external=True,
                ),
                llm.ToolInput(
                    tool_name="user_tool",
                    tool_args={"x": 1},
                    id="shared_id",
                ),
            ],
            native=ContentDetails(
                part_details=[
                    PartDetails(
                        part_type="native_step",
                        index=0,
                        length=0,
                        native_step={
                            "type": "url_context_call",
                            "id": "shared_id",
                            "arguments": {"urls": ["https://example.com"]},
                        },
                    )
                ]
            ),
        )
    )

    steps = convert_chat_log_to_interactions_steps(chat_log)

    assert steps == [
        interactions.URLContextCallStep(
            id="shared_id",
            arguments=interactions.URLContextCallArguments(
                urls=["https://example.com"]
            ),
        ),
        interactions.ThoughtStep(
            summary=[interactions.TextContent(text="Fallback thought")]
        ),
        interactions.GoogleSearchCallStep(
            id="gs_fallback",
            arguments=interactions.GoogleSearchCallArguments(queries=["ha"]),
            search_type="web_search",
        ),
        interactions.FunctionCallStep(
            id="shared_id",
            name="user_tool",
            arguments={"x": 1},
        ),
    ]
