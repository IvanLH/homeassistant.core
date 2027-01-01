"""Interactions API support for the Google Generative AI Conversation integration."""

from collections.abc import AsyncGenerator, AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass, field
import json
from typing import Any, cast

from google.genai import interactions
from google.genai.errors import APIError, ClientError
import probatio

from homeassistant.components import conversation
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import llm

from .const import (
    CONF_DANGEROUS_BLOCK_THRESHOLD,
    CONF_HARASSMENT_BLOCK_THRESHOLD,
    CONF_HATE_BLOCK_THRESHOLD,
    CONF_MAX_TOKENS,
    CONF_SEXUAL_BLOCK_THRESHOLD,
    CONF_TEMPERATURE,
    CONF_THINKING_BUDGET,
    CONF_THINKING_LEVEL,
    CONF_TOP_P,
    LOGGER,
    RECOMMENDED_HARM_BLOCK_THRESHOLD,
    RECOMMENDED_MAX_TOKENS,
    RECOMMENDED_TEMPERATURE,
    RECOMMENDED_THINKING_BUDGET,
    RECOMMENDED_THINKING_LEVEL,
    RECOMMENDED_TOP_P,
)
from .entity import (
    ERROR_GETTING_RESPONSE,
    ContentDetails,
    PartDetails,
    TokenUsage,
    resolve_thinking_level,
    supports_custom_sampling,
)

_SAFETY_SETTING_CATEGORIES: tuple[tuple[str, interactions.HarmCategory], ...] = (
    (CONF_HATE_BLOCK_THRESHOLD, "hate_speech"),
    (CONF_HARASSMENT_BLOCK_THRESHOLD, "harassment"),
    (CONF_DANGEROUS_BLOCK_THRESHOLD, "dangerous_content"),
    (CONF_SEXUAL_BLOCK_THRESHOLD, "sexually_explicit"),
)


def format_tools_for_interactions(
    tools: list[llm.Tool] | None = None,
    *,
    custom_serializer: Callable[[Any], Any] | None = None,
    enable_google_search: bool = False,
) -> list[interactions.Tool]:
    """Format tools for the Gemini Interactions API."""
    formatted_tools: list[interactions.Tool] = []

    if tools:
        serializer = custom_serializer or llm.selector_serializer
        formatted_tools.extend(
            interactions.Function(
                name=tool.name,
                description=tool.description,
                parameters=(
                    probatio.to_openapi(
                        tool.parameters,
                        custom_serializer=serializer,
                    )
                    if tool.parameters.schema
                    else None
                ),
            )
            for tool in tools
        )

    if enable_google_search:
        formatted_tools.append(interactions.GoogleSearch())

    return formatted_tools


def format_response_format(
    structure: probatio.Schema | None,
    *,
    custom_serializer: Callable[[Any], Any] | None = None,
) -> interactions.TextResponseFormat | None:
    """Format structured output response_format for the Gemini Interactions API."""
    if not structure:
        return None

    serializer = custom_serializer or llm.selector_serializer
    return interactions.TextResponseFormat(
        type="text",
        mime_type="application/json",
        schema_=probatio.to_openapi(
            structure,
            custom_serializer=serializer,
        ),
    )


def format_safety_settings(
    options: Mapping[str, Any],
) -> list[interactions.SafetySettingParam]:
    """Format configured safety thresholds for the Interactions API."""
    return [
        {
            "type": harm_category,
            "threshold": cast(
                interactions.Threshold,
                str(options.get(option_key, RECOMMENDED_HARM_BLOCK_THRESHOLD)).lower(),
            ),
        }
        for option_key, harm_category in _SAFETY_SETTING_CATEGORIES
    ]


def build_interaction_request(
    *,
    model: str,
    input_content: (
        str
        | Sequence[interactions.Step]
        | Sequence[interactions.StepParam]
        | Sequence[interactions.Content]
        | Sequence[interactions.ContentParam]
    ),
    options: Mapping[str, Any] | None = None,
    system_instruction: str | None = None,
    tools: Sequence[interactions.Tool] | None = None,
    response_format: (
        interactions.ResponseFormat | Sequence[interactions.ResponseFormat] | None
    ) = None,
    default_max_tokens: int | None = None,
    stream: bool = True,
) -> dict[str, Any]:
    """Build the request dictionary for a Gemini Interactions API call.

    Always sets store=False for stateless conversation handling.
    """
    options = options or {}

    request: dict[str, Any] = {
        "model": model,
        "input": input_content,
        "stream": stream,
        "store": False,
        "safety_settings": format_safety_settings(options),
    }

    if system_instruction:
        request["system_instruction"] = system_instruction

    if tools:
        request["tools"] = tools

    if response_format:
        request["response_format"] = response_format

    generation_config: dict[str, Any] = {
        "max_output_tokens": options.get(
            CONF_MAX_TOKENS,
            default_max_tokens
            if default_max_tokens is not None
            else RECOMMENDED_MAX_TOKENS,
        ),
    }

    if supports_custom_sampling(model):
        generation_config["temperature"] = options.get(
            CONF_TEMPERATURE, RECOMMENDED_TEMPERATURE
        )
        generation_config["top_p"] = options.get(CONF_TOP_P, RECOMMENDED_TOP_P)

    if (
        thinking_level := resolve_thinking_level(
            model, options.get(CONF_THINKING_LEVEL, RECOMMENDED_THINKING_LEVEL)
        )
    ) is not None:
        generation_config["thinking_level"] = thinking_level
    elif (
        options.get(CONF_THINKING_BUDGET, RECOMMENDED_THINKING_BUDGET)
        != RECOMMENDED_THINKING_BUDGET
    ):
        LOGGER.debug(
            "Ignoring thinking_budget for %s: not supported by Interactions API",
            model,
        )

    request["generation_config"] = generation_config

    return request


def _parse_tool_args(args_str: str, args_dict: dict[str, Any] | None) -> dict[str, Any]:
    """Parse tool arguments from JSON string or prepopulated dictionary."""
    if args_str:
        try:
            parsed = json.loads(args_str)
        except json.JSONDecodeError as err:
            LOGGER.error("Error decoding tool args JSON: %s", err)
            return {}
        return parsed if isinstance(parsed, dict) else {}
    if args_dict is not None:
        return args_dict
    return {}


def _extract_usage(
    event: interactions.InteractionSSEEvent,
) -> interactions.Usage | None:
    """Extract token usage from an interactions SSE event, if present."""
    match event:
        case interactions.StepDelta(metadata=metadata) if (
            metadata and metadata.total_usage
        ):
            return metadata.total_usage
        case interactions.StepStop(step_usage=step_usage, usage=stop_usage):
            return step_usage or stop_usage
        case interactions.InteractionStatusUpdate(usage=status_usage) if status_usage:
            return status_usage
        case interactions.InteractionCompletedEvent(interaction=interaction):
            return interaction.usage
    return None


def _trace_usage(chat_log: conversation.ChatLog, usage: interactions.Usage) -> None:
    """Record token usage on the chat log trace."""
    prompt_tokens = usage.total_input_tokens
    output_tokens = usage.total_output_tokens
    if prompt_tokens is None or output_tokens is None:
        return

    chat_log.async_trace(
        {
            "stats": {
                "input_tokens": prompt_tokens,
                "cached_input_tokens": usage.total_cached_tokens or 0,
                "output_tokens": output_tokens,
            }
        }
    )


def _check_event_error(event: interactions.InteractionSSEEvent) -> None:
    """Check for error conditions in an interactions event."""
    match event:
        case interactions.ErrorEvent(error=error_obj):
            message = (
                error_obj.message
                if error_obj and error_obj.message
                else "Unknown error"
            )
            raise HomeAssistantError(f"{ERROR_GETTING_RESPONSE}: {message}")
        case interactions.InteractionStatusUpdate(status=status) if status in (
            "failed",
            "cancelled",
        ):
            raise HomeAssistantError(f"{ERROR_GETTING_RESPONSE} Status: {status}")
        case interactions.InteractionCompletedEvent(interaction=interaction) if (
            interaction.status in ("failed", "cancelled")
        ):
            raise HomeAssistantError(
                f"{ERROR_GETTING_RESPONSE} Status: {interaction.status}"
            )


@dataclass
class _StreamState:
    """State tracked while streaming an interaction."""

    part_details: list[PartDetails] = field(default_factory=list)
    content_index: int = 0
    thinking_content_index: int = 0
    tool_call_index: int = 0

    current_tool_id: str | None = None
    current_tool_name: str | None = None
    current_tool_args_str: str = ""
    current_tool_args_dict: dict[str, Any] | None = None

    current_search_call_id: str | None = None
    current_search_queries: list[str] | None = None
    current_search_signature: str | None = None

    in_thought: bool = False
    current_thought_start: int = 0
    current_thought_length: int = 0
    current_thought_signature: str | None = None

    current_native_step: dict[str, Any] | None = None


def _merge_native_step_delta(
    step_data: dict[str, Any], delta: interactions.StepDeltaData
) -> None:
    """Merge a step delta payload into an accumulated native step dict."""
    delta_data = delta.model_dump(exclude_none=True)
    delta_data.pop("type", None)
    for key, value in delta_data.items():
        existing = step_data.get(key)
        if isinstance(existing, list) and isinstance(value, list):
            existing.extend(value)
        elif isinstance(existing, dict) and isinstance(value, dict):
            existing.update(value)
        else:
            step_data[key] = value


def _flush_active_thought(state: _StreamState) -> None:
    """Flush active thought part to part_details if any."""
    if not state.in_thought:
        return
    if state.current_thought_signature:
        state.part_details.append(
            PartDetails(
                part_type="thought",
                index=state.current_thought_start,
                length=state.current_thought_length,
                thought_signature=state.current_thought_signature,
            )
        )
    state.in_thought = False
    state.current_thought_signature = None
    state.current_thought_length = 0


def _handle_step_start(step: interactions.Step, state: _StreamState) -> None:
    """Handle step start events."""
    _flush_active_thought(state)

    match step:
        case interactions.ModelOutputStep():
            pass
        case interactions.FunctionCallStep(id=call_id, name=name, arguments=args):
            state.current_tool_id = call_id
            state.current_tool_name = name
            state.current_tool_args_str = ""
            state.current_tool_args_dict = (
                args if isinstance(args, dict) and args else None
            )
        case interactions.GoogleSearchCallStep(
            id=call_id, signature=sig, arguments=args
        ):
            state.current_search_call_id = call_id
            state.current_search_signature = sig or None
            state.current_search_queries = (
                list(args.queries)
                if args is not None and args.queries is not None
                else None
            )
        case interactions.ThoughtStep(signature=sig):
            state.in_thought = True
            state.current_thought_start = state.thinking_content_index
            state.current_thought_length = 0
            state.current_thought_signature = sig or None
        case _:
            state.current_native_step = step.model_dump(exclude_none=True)


def _handle_step_delta(
    delta: interactions.StepDeltaData, state: _StreamState
) -> conversation.AssistantContentDeltaDict | None:
    """Handle step delta events."""
    match delta:
        case interactions.TextDelta(text=text) if text:
            _flush_active_thought(state)
            state.content_index += len(text)
            return {"content": text}

        case interactions.ThoughtSummaryDelta(
            content=interactions.TextContent(text=text)
        ) if text:
            if not state.in_thought:
                state.in_thought = True
                state.current_thought_start = state.thinking_content_index
                state.current_thought_length = 0
                state.current_thought_signature = None
            state.current_thought_length += len(text)
            state.thinking_content_index += len(text)
            return {"thinking_content": text}

        case interactions.ThoughtSignatureDelta(signature=sig) if sig:
            if not state.in_thought:
                state.in_thought = True
                state.current_thought_start = state.thinking_content_index
                state.current_thought_length = 0
            state.current_thought_signature = sig

        case interactions.GoogleSearchCallDelta(signature=sig, arguments=args):
            if sig:
                state.current_search_signature = sig
            if args is not None and args.queries is not None:
                state.current_search_queries = list(args.queries)

        case interactions.ArgumentsDelta(arguments=args) if args:
            state.current_tool_args_str += args

        case _:
            if state.current_native_step is not None:
                _merge_native_step_delta(state.current_native_step, delta)

    return None


def _handle_step_stop(
    state: _StreamState,
) -> conversation.AssistantContentDeltaDict | None:
    """Handle step stop events."""
    _flush_active_thought(state)

    if state.current_tool_name:
        tool_args = _parse_tool_args(
            state.current_tool_args_str, state.current_tool_args_dict
        )
        delta: conversation.AssistantContentDeltaDict = {
            "tool_calls": [
                llm.ToolInput(
                    tool_name=state.current_tool_name,
                    tool_args=tool_args,
                    id=state.current_tool_id or "",
                )
            ]
        }
        state.current_tool_id = None
        state.current_tool_name = None
        state.current_tool_args_str = ""
        state.current_tool_args_dict = None
        state.tool_call_index += 1
        return delta

    if state.current_search_call_id:
        search_delta: conversation.AssistantContentDeltaDict = {
            "tool_calls": [
                llm.ToolInput(
                    tool_name="google_search",
                    tool_args={"queries": state.current_search_queries or []},
                    id=state.current_search_call_id,
                    external=True,
                )
            ]
        }
        if state.current_search_signature:
            state.part_details.append(
                PartDetails(
                    part_type="google_search_call",
                    index=state.tool_call_index,
                    length=0,
                    thought_signature=state.current_search_signature,
                )
            )
        state.current_search_call_id = None
        state.current_search_queries = None
        state.current_search_signature = None
        state.tool_call_index += 1
        return search_delta

    if state.current_native_step is not None:
        state.part_details.append(
            PartDetails(
                part_type="native_step",
                index=state.tool_call_index,
                length=0,
                native_step=state.current_native_step,
            )
        )
        state.current_native_step = None

    return None


async def transform_interactions_stream(
    chat_log: conversation.ChatLog,
    result: AsyncIterator[interactions.InteractionSSEEvent],
    usage_callback: Callable[[TokenUsage], None] | None = None,
) -> AsyncGenerator[conversation.AssistantContentDeltaDict]:
    """Transform Gemini Interactions SSE stream into AssistantContentDeltaDict chunks."""
    new_message = True
    state = _StreamState()
    last_usage: interactions.Usage | None = None

    try:
        async for event in result:
            LOGGER.debug("Received interactions event: %s", event)

            if (usage := _extract_usage(event)) is not None:
                last_usage = usage
                _trace_usage(chat_log, usage)

            _check_event_error(event)

            if new_message:
                yield {"role": "assistant"}
                new_message = False

            match event:
                case interactions.StepStart(step=step):
                    _handle_step_start(step, state)
                case interactions.StepDelta(delta=delta):
                    if out_delta := _handle_step_delta(delta, state):
                        yield out_delta
                case interactions.StepStop():
                    if out_delta := _handle_step_stop(state):
                        yield out_delta

        _flush_active_thought(state)
        if state.part_details:
            yield {"native": ContentDetails(part_details=state.part_details)}

    except (APIError, ClientError, ValueError) as err:
        message = err.message if isinstance(err, APIError) else type(err).__name__
        raise HomeAssistantError(f"{ERROR_GETTING_RESPONSE}: {message}") from err
    finally:
        if last_usage is not None and usage_callback is not None:
            usage_callback(TokenUsage.from_interaction_usage(last_usage))
