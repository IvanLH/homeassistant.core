"""Interactions API support for the Google Generative AI Conversation integration."""

import base64
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, cast

from google.genai import interactions
from google.genai._gaos.errors import GenAiError
from google.genai._interactions_errors import APIError as InteractionsAPIError
from google.genai.errors import APIError
from google.genai.types import File
import probatio
from pydantic import TypeAdapter

from homeassistant.components import conversation
from homeassistant.core import HomeAssistant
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
    _validate_tool_results,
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
    speech_config: Sequence[interactions.SpeechConfig]
    | Sequence[interactions.SpeechConfigParam]
    | None = None,
    transcription_config: interactions.TranscriptionConfigParam | None = None,
    include_safety_settings: bool = True,
    stream: bool = True,
) -> dict[str, Any]:
    """Build the request dictionary for a Gemini Interactions API call.

    Always sets store=False for stateless conversation handling.
    """
    if transcription_config is not None and speech_config is not None:
        raise ValueError("Cannot provide both transcription_config and speech_config")

    options = options or {}

    request: dict[str, Any] = {
        "model": model,
        "input": input_content,
        "stream": stream,
        "store": False,
    }

    if include_safety_settings:
        request["safety_settings"] = format_safety_settings(options)

    if system_instruction:
        request["system_instruction"] = system_instruction

    if tools:
        request["tools"] = tools

    if response_format:
        request["response_format"] = response_format

    generation_config: dict[str, Any] = {}

    if transcription_config is not None:
        generation_config["transcription_config"] = transcription_config
    elif speech_config is not None:
        if supports_custom_sampling(model):
            generation_config["temperature"] = options.get(
                CONF_TEMPERATURE, RECOMMENDED_TEMPERATURE
            )
        generation_config["speech_config"] = speech_config
    else:
        generation_config["max_output_tokens"] = options.get(
            CONF_MAX_TOKENS,
            default_max_tokens
            if default_max_tokens is not None
            else RECOMMENDED_MAX_TOKENS,
        )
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


def _has_token_usage(usage: interactions.Usage | None) -> bool:
    """Return True if usage contains at least one non-None token count."""
    return usage is not None and any(
        val is not None
        for val in (
            usage.total_input_tokens,
            usage.total_cached_tokens,
            usage.total_output_tokens,
        )
    )


def _extract_usage(
    event: interactions.InteractionSSEEvent,
) -> interactions.Usage | None:
    """Extract token usage from an interactions SSE event, if present."""
    match event:
        case interactions.StepDelta(metadata=metadata) if metadata and _has_token_usage(
            metadata.total_usage
        ):
            return metadata.total_usage
        case interactions.StepStop(step_usage=step_usage, usage=stop_usage):
            if _has_token_usage(stop_usage):
                return stop_usage
            if _has_token_usage(step_usage):
                return step_usage
        case interactions.InteractionStatusUpdate(usage=status_usage) if (
            _has_token_usage(status_usage)
        ):
            return status_usage
        case interactions.InteractionCompletedEvent(interaction=interaction) if (
            _has_token_usage(interaction.usage)
        ):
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
    thinking_content_index: int = 0
    tool_call_index: int = 0

    current_tool_id: str | None = None
    current_tool_name: str | None = None
    current_tool_args_str: str = ""
    current_tool_args_dict: dict[str, Any] | None = None

    in_thought: bool = False
    current_thought_start: int = 0
    current_thought_length: int = 0
    current_thought_signature: str | None = None

    current_native_step: dict[str, Any] | None = None


def _merge_mapping_recursive(
    target: dict[str, Any], updates: Mapping[str, Any]
) -> None:
    """Recursively merge delta dict updates into target."""
    for key, value in updates.items():
        existing = target.get(key)
        if isinstance(existing, list) and isinstance(value, list):
            existing.extend(value)
        elif isinstance(existing, dict) and isinstance(value, dict):
            _merge_mapping_recursive(existing, value)
        elif isinstance(existing, str) and existing and value == "":
            continue
        else:
            target[key] = value


def _merge_native_step_delta(
    step_data: dict[str, Any], delta: interactions.StepDeltaData
) -> None:
    """Merge a step delta payload into an accumulated native step dict."""
    delta_data = delta.model_dump(exclude_none=True)
    delta_data.pop("type", None)
    _merge_mapping_recursive(step_data, delta_data)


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
        state.part_details.append(
            PartDetails(
                part_type="function_call",
                index=state.tool_call_index,
            )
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

    if state.current_native_step is not None:
        step_data = state.current_native_step
        state.current_native_step = None
        # List order in part_details preserves chronology; index pairs tool calls.
        state.part_details.append(
            PartDetails(
                part_type="native_step",
                index=state.tool_call_index,
                length=0,
                native_step=step_data,
            )
        )
        if step_data.get("type") == "google_search_call" and (
            call_id := step_data.get("id")
        ):
            args = step_data.get("arguments")
            queries = (
                list(args["queries"])
                if isinstance(args, dict) and args.get("queries") is not None
                else []
            )
            state.tool_call_index += 1
            return {
                "tool_calls": [
                    llm.ToolInput(
                        tool_name="google_search",
                        tool_args={"queries": queries},
                        id=call_id,
                        external=True,
                    )
                ]
            }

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

            match event:
                case interactions.StepStart(step=step):
                    if new_message:
                        yield {"role": "assistant"}
                        new_message = False
                    _handle_step_start(step, state)
                case interactions.StepDelta(delta=delta):
                    if new_message:
                        yield {"role": "assistant"}
                        new_message = False
                    if out_delta := _handle_step_delta(delta, state):
                        yield out_delta
                case interactions.StepStop():
                    if out_delta := _handle_step_stop(state):
                        yield out_delta

        if out_delta := _handle_step_stop(state):
            if new_message:
                yield {"role": "assistant"}
                new_message = False
            yield out_delta
        if state.part_details:
            if new_message:
                yield {"role": "assistant"}
            yield {"native": ContentDetails(part_details=state.part_details)}

    except (APIError, InteractionsAPIError, GenAiError, ValueError) as err:
        message = (
            err.message
            if isinstance(err, (APIError, InteractionsAPIError))
            else type(err).__name__
        )
        raise HomeAssistantError(f"{ERROR_GETTING_RESPONSE}: {message}") from err
    finally:
        if last_usage is not None and usage_callback is not None:
            usage_callback(TokenUsage.from_interaction_usage(last_usage))


def _encode_base64_data(data: bytes | str) -> str:
    """Encode raw bytes to ASCII base64, passing through pre-encoded strings."""
    return base64.b64encode(data).decode("ascii") if isinstance(data, bytes) else data


def format_image_content(
    *,
    uri: str | None = None,
    data: bytes | str | None = None,
    file: File | None = None,
    mime_type: str | None = None,
    resolution: str | None = None,
) -> interactions.ImageContent:
    """Format image content for the Gemini Interactions API."""
    if file is not None and uri is not None:
        raise ValueError("Cannot provide both file and uri for image content")

    effective_uri = file.uri if file is not None else uri
    effective_mime_type = (file.mime_type if file is not None else None) or mime_type

    if effective_uri and data:
        raise ValueError("Cannot provide both uri/file and data for image content")
    if not effective_uri and not data:
        raise ValueError("Must provide either uri, file, or data for image content")

    kwargs: dict[str, Any] = {"type": "image"}
    if effective_uri:
        kwargs["uri"] = effective_uri
    if data:
        kwargs["data"] = _encode_base64_data(data)
    if effective_mime_type is not None:
        kwargs["mime_type"] = cast(
            interactions.ImageContentMimeType, effective_mime_type
        )
    if resolution is not None:
        kwargs["resolution"] = cast(interactions.MediaResolution, resolution)

    return interactions.ImageContent(**kwargs)


def format_audio_content(
    *,
    data: bytes | str | None = None,
    uri: str | None = None,
    mime_type: interactions.AudioContentMimeType | str | None = None,
    channels: int | None = None,
    sample_rate: int | None = None,
) -> interactions.AudioContent:
    """Format audio content for the Gemini Interactions API."""
    if uri and data:
        raise ValueError("Cannot provide both uri and data for audio content")
    if not uri and not data:
        raise ValueError("Must provide either uri or data for audio content")

    kwargs: dict[str, Any] = {"type": "audio"}
    if uri:
        kwargs["uri"] = uri
    if data:
        kwargs["data"] = _encode_base64_data(data)
    if mime_type is not None:
        kwargs["mime_type"] = cast(interactions.AudioContentMimeType, mime_type)
    if channels is not None:
        kwargs["channels"] = channels
    if sample_rate is not None:
        kwargs["sample_rate"] = sample_rate

    return interactions.AudioContent(**kwargs)


def format_image_response_format(
    *,
    mime_type: interactions.ImageResponseFormatMimeType | None = None,
    aspect_ratio: interactions.ImageResponseFormatAspectRatio | None = None,
    image_size: interactions.ImageResponseFormatImageSize | None = None,
    delivery: interactions.ImageResponseFormatDelivery | None = None,
) -> interactions.ImageResponseFormat:
    """Format image output response_format for the Gemini Interactions API."""
    kwargs: dict[str, Any] = {"type": "image"}
    if mime_type is not None:
        kwargs["mime_type"] = mime_type
    if aspect_ratio is not None:
        kwargs["aspect_ratio"] = aspect_ratio
    if image_size is not None:
        kwargs["image_size"] = image_size
    if delivery is not None:
        kwargs["delivery"] = delivery
    return interactions.ImageResponseFormat(**kwargs)


def format_audio_response_format(
    *,
    mime_type: interactions.AudioResponseFormatMimeType | None = None,
    delivery: interactions.AudioResponseFormatDelivery | None = None,
    sample_rate: int | None = None,
    bit_rate: int | None = None,
) -> interactions.AudioResponseFormat:
    """Format audio output response_format for the Gemini Interactions API."""
    kwargs: dict[str, Any] = {"type": "audio"}
    if mime_type is not None:
        kwargs["mime_type"] = mime_type
    if delivery is not None:
        kwargs["delivery"] = delivery
    if sample_rate is not None:
        kwargs["sample_rate"] = sample_rate
    if bit_rate is not None:
        kwargs["bit_rate"] = bit_rate
    return interactions.AudioResponseFormat(**kwargs)


def _extract_output_media(
    interaction: interactions.Interaction,
    *,
    top_level: interactions.ImageContent | interactions.AudioContent | None,
    content_type: type[interactions.ImageContent | interactions.AudioContent],
    default_mime: str,
    label: str,
) -> tuple[bytes, str]:
    """Extract raw media bytes and MIME type from an Interaction."""
    saw_uri_only = False
    if top_level is not None:
        if top_level.data:
            return (
                base64.b64decode(top_level.data, validate=True),
                top_level.mime_type or default_mime,
            )
        if top_level.uri:
            saw_uri_only = True

    candidates = (
        part
        for step in (interaction.steps or ())
        if isinstance(step, interactions.ModelOutputStep) and step.content
        for part in step.content
        if isinstance(part, content_type)
    )
    for part in candidates:
        if part.data:
            return (
                base64.b64decode(part.data, validate=True),
                part.mime_type or default_mime,
            )
        if part.uri:
            saw_uri_only = True

    if saw_uri_only:
        raise ValueError(f"Interaction returned a URI-only {label} without data")
    raise ValueError(f"Interaction did not contain {label}")


def extract_output_image(
    interaction: interactions.Interaction,
) -> tuple[bytes, str]:
    """Extract raw image bytes and MIME type from an Interaction."""
    return _extract_output_media(
        interaction,
        top_level=interaction.output_image,
        content_type=interactions.ImageContent,
        default_mime="image/jpeg",
        label="output image",
    )


def extract_output_audio(
    interaction: interactions.Interaction,
) -> tuple[bytes, str]:
    """Extract raw audio bytes and MIME type from an Interaction."""
    return _extract_output_media(
        interaction,
        top_level=interaction.output_audio,
        content_type=interactions.AudioContent,
        default_mime="audio/wav",
        label="output audio",
    )


def _read_attachment_file(path: Path) -> bytes:
    """Read attachment bytes from disk, failing fast if missing or unreadable."""
    try:
        return path.read_bytes()
    except FileNotFoundError as err:
        raise HomeAssistantError(f"Attachment file not found: {path}") from err
    except OSError as err:
        raise HomeAssistantError(
            f"Error reading attachment file {path}: {err}"
        ) from err


def _format_attachment_content(
    raw_data: bytes,
    mime_type: str,
) -> interactions.Content:
    """Format raw attachment data into the appropriate Interactions Content part."""
    normalized_mime = mime_type.split(";", 1)[0].strip().lower()

    if normalized_mime.startswith("image/"):
        return format_image_content(data=raw_data, mime_type=normalized_mime)

    if normalized_mime.startswith("audio/"):
        return format_audio_content(data=raw_data, mime_type=normalized_mime)

    if normalized_mime.startswith("video/"):
        return interactions.VideoContent(
            data=_encode_base64_data(raw_data),
            mime_type=cast(Any, normalized_mime),
        )

    if normalized_mime in ("application/pdf", "text/csv"):
        return interactions.DocumentContent(
            data=_encode_base64_data(raw_data),
            mime_type=cast(Any, normalized_mime),
        )

    if normalized_mime.startswith("text/"):
        return interactions.TextContent(text=raw_data.decode("utf-8", errors="replace"))

    raise HomeAssistantError(f"Unsupported attachment type: {mime_type}")


def _read_and_format_attachment(
    path: Path,
    mime_type: str,
) -> interactions.Content:
    """Read and encode an attachment file in an executor thread."""
    return _format_attachment_content(_read_attachment_file(path), mime_type)


async def async_prepare_attachment_for_interactions(
    hass: HomeAssistant,
    attachment: conversation.Attachment,
) -> interactions.Content:
    """Prepare a single conversation attachment asynchronously for Interactions API."""
    return await hass.async_add_executor_job(
        _read_and_format_attachment, attachment.path, attachment.mime_type
    )


async def async_prepare_chat_log_attachments(
    hass: HomeAssistant,
    chat_log: conversation.ChatLog,
) -> dict[str | Path, interactions.Content]:
    """Prepare all attachments in a chat log asynchronously for Interactions API."""
    prepared: dict[str | Path, interactions.Content] = {}
    for content in chat_log.content:
        if isinstance(content, conversation.UserContent) and content.attachments:
            for attachment in content.attachments:
                if attachment.media_content_id not in prepared:
                    prepared[
                        attachment.media_content_id
                    ] = await async_prepare_attachment_for_interactions(
                        hass, attachment
                    )
    return prepared


def _convert_user_content_step(
    content: conversation.UserContent,
    attachment_cache: dict[str | Path, interactions.Content] | None = None,
) -> interactions.UserInputStep:
    """Convert UserContent into a UserInputStep, including any attachments."""
    step_content: list[interactions.Content] = []

    if content.attachments:
        for attachment in content.attachments:
            cached_part: interactions.Content | None = None
            if attachment_cache is not None:
                cached_part = attachment_cache.get(attachment.media_content_id)
                if cached_part is None:
                    cached_part = attachment_cache.get(attachment.path)

            if cached_part is not None:
                step_content.append(cached_part)
                continue

            raw_data = _read_attachment_file(attachment.path)
            part = _format_attachment_content(raw_data, attachment.mime_type)
            if attachment_cache is not None:
                attachment_cache[attachment.media_content_id] = part
                attachment_cache[attachment.path] = part
            step_content.append(part)

    if content.content:
        step_content.append(interactions.TextContent(text=content.content))
    elif not step_content:
        step_content.append(interactions.TextContent(text=" "))

    return interactions.UserInputStep(content=step_content)


def _create_thought_step(
    detail: PartDetails,
    thinking_content: str | None,
) -> interactions.ThoughtStep:
    """Create a ThoughtStep from PartDetails and thinking content."""
    thought_text = (
        thinking_content[detail.index : detail.index + detail.length]
        if thinking_content and detail.length > 0
        else ""
    )
    summary: list[interactions.ThoughtSummaryContent] | None = (
        [interactions.TextContent(text=thought_text)] if thought_text else None
    )
    return interactions.ThoughtStep(
        signature=detail.thought_signature,
        summary=summary,
    )


def _create_google_search_step(
    tool_call: llm.ToolInput,
    signature: str | None,
) -> interactions.GoogleSearchCallStep:
    """Create a GoogleSearchCallStep from ToolInput."""
    queries = (
        list(tool_call.tool_args["queries"])
        if isinstance(tool_call.tool_args, dict)
        and "queries" in tool_call.tool_args
        and tool_call.tool_args["queries"] is not None
        else None
    )
    return interactions.GoogleSearchCallStep(
        id=tool_call.id,
        arguments=interactions.GoogleSearchCallArguments(queries=queries),
        signature=signature,
        search_type="web_search",
    )


def _create_function_call_step(
    tool_call: llm.ToolInput,
) -> interactions.FunctionCallStep:
    """Create a FunctionCallStep from ToolInput."""
    args = tool_call.tool_args if isinstance(tool_call.tool_args, dict) else {}
    return interactions.FunctionCallStep(
        id=tool_call.id,
        name=tool_call.tool_name,
        arguments=args,
    )


def _find_tool_call(
    tool_calls: list[llm.ToolInput] | None,
    index: int,
    handled_indices: set[int],
) -> tuple[int, llm.ToolInput] | tuple[None, None]:
    """Find matching non-search tool call by index or next available."""
    if not tool_calls:
        return None, None

    if 0 <= index < len(tool_calls) and index not in handled_indices:
        cand = tool_calls[index]
        if cand.tool_name != "google_search":
            handled_indices.add(index)
            return index, cand

    for idx, cand in enumerate(tool_calls):
        if idx not in handled_indices and cand.tool_name != "google_search":
            handled_indices.add(idx)
            return idx, cand

    return None, None


_NATIVE_STEP_ADAPTER: TypeAdapter[interactions.Step] = TypeAdapter(interactions.Step)


def _convert_assistant_content_steps(
    content: conversation.AssistantContent,
) -> list[interactions.Step]:
    """Convert AssistantContent into the corresponding interaction steps."""
    steps: list[interactions.Step] = []
    part_details = (
        content.native.part_details
        if isinstance(content.native, ContentDetails)
        else []
    )
    handled_tool_indices: set[int] = set()
    native_search_call_ids: set[str] = set()

    for detail in part_details:
        match detail.part_type:
            case "thought":
                steps.append(_create_thought_step(detail, content.thinking_content))
            case "function_call":
                _, func_tool = _find_tool_call(
                    content.tool_calls, detail.index, handled_tool_indices
                )
                if func_tool:
                    steps.append(_create_function_call_step(func_tool))
            case "native_step":
                if detail.native_step is not None:
                    native_step = _NATIVE_STEP_ADAPTER.validate_python(
                        detail.native_step
                    )
                    steps.append(native_step)
                    if isinstance(native_step, interactions.GoogleSearchCallStep) and (
                        native_step.id
                    ):
                        native_search_call_ids.add(native_step.id)

    if content.thinking_content and not any(
        isinstance(s, interactions.ThoughtStep) for s in steps
    ):
        fallback_summary: list[interactions.ThoughtSummaryContent] = [
            interactions.TextContent(text=content.thinking_content)
        ]
        steps.append(interactions.ThoughtStep(summary=fallback_summary))

    if content.tool_calls:
        for idx, tool_call in enumerate(content.tool_calls):
            if idx in handled_tool_indices or (
                tool_call.tool_name == "google_search"
                and tool_call.id in native_search_call_ids
            ):
                continue
            if tool_call.tool_name == "google_search":
                steps.append(_create_google_search_step(tool_call, None))
            else:
                steps.append(_create_function_call_step(tool_call))
            handled_tool_indices.add(idx)

    if content.content:
        steps.append(
            interactions.ModelOutputStep(
                content=[interactions.TextContent(text=content.content)]
            )
        )

    return steps


def _convert_tool_result_step(
    content: conversation.ToolResultContent,
) -> interactions.FunctionResultStep:
    """Convert ToolResultContent into a FunctionResultStep."""
    result_data = (
        _validate_tool_results(content.result.data)
        if content.result.data is not None
        else {}
    )
    return interactions.FunctionResultStep(
        call_id=content.tool_call_id,
        result=result_data,
        is_error=True if content.result.error else None,
        name=content.tool_name,
    )


def convert_chat_log_to_interactions_steps(
    chat_log: conversation.ChatLog,
    *,
    prepared_attachments: Mapping[str | Path, interactions.Content] | None = None,
) -> list[interactions.Step]:
    """Convert Home Assistant ChatLog history into a sequence of interaction steps."""
    steps: list[interactions.Step] = []
    attachment_cache: dict[str | Path, interactions.Content] = (
        dict(prepared_attachments) if prepared_attachments else {}
    )

    for content in chat_log.content:
        match content:
            case conversation.UserContent():
                steps.append(_convert_user_content_step(content, attachment_cache))
            case conversation.AssistantContent():
                steps.extend(_convert_assistant_content_steps(content))
            case conversation.ToolResultContent():
                steps.append(_convert_tool_result_step(content))

    return steps
