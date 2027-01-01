"""Conversation support for the Google Generative AI Conversation integration."""

import asyncio
import base64
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from dataclasses import dataclass, replace
import datetime as dt
import mimetypes
from pathlib import Path
import re
import time
from typing import TYPE_CHECKING, Any, Literal, cast, override

from google.genai import Client
from google.genai.errors import APIError, ClientError
from google.genai.interactions import Usage as InteractionUsage
from google.genai.types import (
    AutomaticFunctionCallingConfig,
    Content,
    ContentDict,
    File,
    FileState,
    FunctionDeclaration,
    GenerateContentConfig,
    GenerateContentResponse,
    GenerateContentResponseUsageMetadata,
    GoogleSearch,
    HarmCategory,
    Part,
    PartUnionDict,
    SafetySetting,
    Schema,
    ThinkingConfig,
    ThinkingLevel,
    Tool,
    ToolListUnion,
    UsageMetadata,
)
import probatio

from homeassistant.components import conversation
from homeassistant.config_entries import ConfigSubentry
from homeassistant.core import Event, HomeAssistant, callback
from homeassistant.exceptions import HomeAssistantError, TemplateError
from homeassistant.helpers import device_registry as dr, llm
from homeassistant.helpers.dispatcher import async_dispatcher_send
from homeassistant.helpers.entity import Entity
from homeassistant.helpers.event import (
    EventStateChangedData,
    async_track_state_change_event,
    async_track_time_interval,
)
from homeassistant.helpers.template import Template

from .const import (
    CONF_CHAT_MODEL,
    CONF_DANGEROUS_BLOCK_THRESHOLD,
    CONF_DECISION_CRITERIA,
    CONF_DECISION_INPUT_TEMPLATE,
    CONF_DECISION_INSTRUCTIONS,
    CONF_DECISION_MODEL,
    CONF_DECISION_TYPE,
    CONF_HARASSMENT_BLOCK_THRESHOLD,
    CONF_HATE_BLOCK_THRESHOLD,
    CONF_INPUT_ENTITIES,
    CONF_MAX_TOKENS,
    CONF_MIN_REFRESH_INTERVAL,
    CONF_REFRESH_INTERVAL,
    CONF_SEXUAL_BLOCK_THRESHOLD,
    CONF_TEMPERATURE,
    CONF_THINKING_BUDGET,
    CONF_THINKING_LEVEL,
    CONF_TOP_K,
    CONF_TOP_P,
    CONF_USE_GOOGLE_SEARCH_TOOL,
    CONF_USE_INTERACTIONS_API,
    CONF_WATCHED_ENTITIES,
    DOMAIN,
    FILE_POLLING_INTERVAL_SECONDS,
    LIVE_MODEL,
    LOGGER,
    RECOMMENDED_CHAT_MODEL,
    RECOMMENDED_DECISION_MODEL,
    RECOMMENDED_HARM_BLOCK_THRESHOLD,
    RECOMMENDED_MAX_TOKENS,
    RECOMMENDED_STT_MODEL,
    RECOMMENDED_TEMPERATURE,
    RECOMMENDED_THINKING_BUDGET,
    RECOMMENDED_THINKING_LEVEL,
    RECOMMENDED_TOP_K,
    RECOMMENDED_TOP_P,
    RECOMMENDED_TTS_MODEL,
    RECOMMENDED_USE_INTERACTIONS_API,
    SIGNAL_USAGE,
    TIMEOUT_MILLIS,
)

if TYPE_CHECKING:
    from . import GoogleGenerativeAIConfigEntry

# Max number of back and forth with the LLM to generate a response
MAX_TOOL_ITERATIONS = 10

ERROR_GETTING_RESPONSE = (
    "Sorry, I had a problem getting a response from Google Generative AI."
)


SUPPORTED_SCHEMA_KEYS = {
    # Gemini API does not support all of the OpenAPI schema
    # SoT: https://ai.google.dev/api/caching#Schema
    "type",
    "format",
    "description",
    "nullable",
    "enum",
    "max_items",
    "min_items",
    "properties",
    "required",
    "items",
}


_GEMINI_VERSION = re.compile(r"^gemini-(\d+)(?:\.(\d+))?(?=-|$)")
_GEMINI_TEXT_ALIASES = {
    "gemini-flash-latest",
    "gemini-pro-latest",
    "gemini-flash-lite-latest",
}
_GEMINI_ELEMENTAL_MODELS = {
    "helium",
    "hydrogen",
    "neon",
    "carbon",
    "argon",
}
_NON_TEXT_MODEL_TOKENS = {"tts", "image", "live", "transcribe", "embedding"}


def _gemini_version(name: str) -> tuple[int, int] | None:
    """Parse the numeric Gemini version without confusing 3.10 with 3.1."""
    if match := _GEMINI_VERSION.match(name):
        return int(match[1]), int(match[2] or 0)
    return None


def supports_speech_metadata(model: str) -> bool:
    """Return whether a TTS model accepts per-turn speech metadata like style."""
    version = _gemini_version(model.removeprefix("models/"))
    return version is not None and version >= (3, 8)


def supports_custom_sampling(model: str) -> bool:
    """Keep sampling for older models and omit it for newer Gemini models."""
    name = model.removeprefix("models/")
    if not name.startswith("gemini-"):
        return True
    # These newer families are exceptions to numeric version ordering.
    for stem in ("gemini-3.5-flash-lite", "gemini-3.5-transcribe"):
        if name == stem or name.startswith(f"{stem}-"):
            return False
    if version := _gemini_version(name):
        return version < (3, 6)
    # Preserve sampling behavior for the established older Robotics family.
    stem = "gemini-robotics-er-1.6"
    return name == stem or name.startswith(f"{stem}-")


def supports_voice_library(model: str) -> bool:
    """Return whether a TTS model can use the voices from the voices API."""
    version = _gemini_version(model.removeprefix("models/"))
    return version is not None and version >= (3, 8)


def _gemini_elemental_family(name: str) -> str | None:
    """Return the elemental family for a Gemini 4+ elemental text model."""
    if (version := _gemini_version(name)) is not None:
        if version[0] < 4:
            return None
        tokens = name.split("-")[2:]
    elif name.startswith("gemini-"):
        tokens = name.split("-")[1:]
    else:
        return None
    if (
        tokens
        and tokens[0] in _GEMINI_ELEMENTAL_MODELS
        and not _NON_TEXT_MODEL_TOKENS.intersection(tokens[1:])
    ):
        return tokens[0]
    return None


def _supports_minimal_thinking(name: str) -> bool:
    """Return whether a thinking-level Gemini model supports minimal thinking."""
    if "pro" in name or name in _GEMINI_TEXT_ALIASES:
        return False
    if (elemental_family := _gemini_elemental_family(name)) is not None:
        return elemental_family == "helium"
    version = _gemini_version(name)
    return version is not None and (
        version < (3, 6)
        or (
            version == (3, 6)
            and name.startswith("gemini-3.6-flash")
            and "lite" not in name.split("-")
        )
    )


def _is_thinking_model(model: str) -> bool:
    """Check if the model uses the integration's thinking configuration."""
    name = model.removeprefix("models/")
    # Preserve existing Gemini 2.5/3 handling of non-text models.
    if name.endswith(("tts", "image", "image-preview")):
        return False
    if name in _GEMINI_TEXT_ALIASES:
        return True
    if _gemini_elemental_family(name) is not None:
        return True
    if (version := _gemini_version(name)) is None:
        return False
    if version == (2, 5) or version[0] == 3:
        return True
    # Only extend thinking to ordinary text families, not new specialized APIs.
    tokens = name.split("-")[2:]
    return (
        version[0] > 3
        and bool(tokens)
        and tokens[0] in {"flash", "pro"}
        and not _NON_TEXT_MODEL_TOKENS.intersection(tokens)
    )


def _is_gemini_3_model(model: str) -> bool:
    """Check if the model uses thinking levels rather than numeric budgets."""
    name = model.removeprefix("models/")
    return (
        name in _GEMINI_TEXT_ALIASES
        or _gemini_elemental_family(name) is not None
        or ((version := _gemini_version(name)) is not None and version[0] >= 3)
    )


def _is_gemma_4_model(model: str) -> bool:
    """Check if the model is a Gemma 4 series model."""
    name = model.removeprefix("models/")
    return name.startswith("gemma-4")


def resolve_thinking_level(model: str, thinking_level: str | None) -> str | None:
    """Resolve the effective thinking level string for a model, or None."""
    if not thinking_level or thinking_level == "auto":
        return None
    if _is_gemma_4_model(model):
        # Gemma 4 only supports the minimal and high thinking levels
        return thinking_level if thinking_level in {"minimal", "high"} else None
    if not _is_thinking_model(model) or not _is_gemini_3_model(model):
        return None
    allowed = {"low", "medium", "high"}
    if _supports_minimal_thinking(model.removeprefix("models/")):
        allowed.add("minimal")
    return thinking_level if thinking_level in allowed else None


_THINKING_LEVEL_MAP: dict[str, ThinkingLevel] = {
    "minimal": ThinkingLevel.MINIMAL,
    "low": ThinkingLevel.LOW,
    "medium": ThinkingLevel.MEDIUM,
    "high": ThinkingLevel.HIGH,
}


def _create_thinking_config(
    model: str,
    thinking_budget: int,
    thinking_level: str | None = None,
) -> ThinkingConfig | None:
    """Create a ThinkingConfig based on the model and user configuration.

    Args:
        model: The model name (e.g., "models/gemini-2.5-flash").
        thinking_budget: The user-configured thinking budget:
            -1 = automatic (default behavior),
            0 = disable thinking,
            >0 = custom token budget (Gemini 2.5 only).
        thinking_level: The user-configured thinking level for Gemini 3,
            Gemini 4, and Gemma 4 models: "auto" = automatic (default),
            "minimal", "low", "medium", "high".

    """
    resolved_level = resolve_thinking_level(model, thinking_level)

    if _is_gemma_4_model(model):
        if resolved_level is not None:
            return ThinkingConfig(thinking_level=_THINKING_LEVEL_MAP[resolved_level])
        return None

    if not _is_thinking_model(model):
        return None

    if _is_gemini_3_model(model):
        if resolved_level is not None:
            return ThinkingConfig(
                include_thoughts=True,
                thinking_level=_THINKING_LEVEL_MAP[resolved_level],
            )
        return ThinkingConfig(include_thoughts=True)

    # Gemini 2.5 models use integer thinking_budget
    if thinking_budget == -1:
        return ThinkingConfig(include_thoughts=True)

    name = model.removeprefix("models/")
    if name.startswith("gemini-2.5-pro"):
        # gemini-2.5-pro minimum thinking budget is 128
        if thinking_budget < 128:
            return ThinkingConfig(include_thoughts=True, thinking_budget=128)
        return ThinkingConfig(include_thoughts=True, thinking_budget=thinking_budget)

    if thinking_budget == 0:
        return ThinkingConfig(include_thoughts=False, thinking_budget=0)

    return ThinkingConfig(include_thoughts=True, thinking_budget=thinking_budget)


def _camel_to_snake(name: str) -> str:
    """Convert camel case to snake case."""
    return "".join(["_" + c.lower() if c.isupper() else c for c in name]).lstrip("_")


def _format_schema(
    schema: dict[str, Any], *, allow_undefined_objects: bool = False
) -> Schema:
    """Format the schema to be compatible with Gemini API."""
    if subschemas := schema.get("allOf"):
        for subschema in subschemas:  # Gemini API does not support allOf keys
            if "type" in subschema:  # Fallback to first subschema with 'type' field
                return _format_schema(
                    subschema, allow_undefined_objects=allow_undefined_objects
                )
        return _format_schema(
            subschemas[0], allow_undefined_objects=allow_undefined_objects
        )  # Or, if not found, to any of the subschemas

    result = {}
    for key, val in schema.items():
        key = _camel_to_snake(key)
        if key not in SUPPORTED_SCHEMA_KEYS:
            continue
        if key == "type":
            val = val.upper()
        elif key == "format":
            # Gemini API does not support all formats, see: https://ai.google.dev/api/caching#Schema
            # formats that are not supported are ignored
            if schema.get("type") == "string" and val not in ("enum", "date-time"):
                continue
            if schema.get("type") == "number" and val not in ("float", "double"):
                continue
            if schema.get("type") == "integer" and val not in ("int32", "int64"):
                continue
            if schema.get("type") not in ("string", "number", "integer"):
                continue
        elif key == "enum":
            val = [item for item in val if item is not None]
        elif key == "items":
            val = _format_schema(val, allow_undefined_objects=allow_undefined_objects)
        elif key == "properties":
            val = {
                k: _format_schema(v, allow_undefined_objects=allow_undefined_objects)
                for k, v in val.items()
            }
        result[key] = val

    if result.get("enum") and result.get("type") != "STRING":
        # enum is only allowed for STRING type. This is safe as long as the schema
        # contains probatio.Coerce for the respective type, for example:
        # probatio.All(probatio.Coerce(int), probatio.In([1, 2, 3]))
        result["type"] = "STRING"
        result["enum"] = [str(item) for item in result["enum"]]

    if (
        not allow_undefined_objects
        and result.get("type") == "OBJECT"
        and not result.get("properties")
    ):
        # Gemini only fills an object with undefined properties in the tool calls of
        # normal requests. In structured output it leaves the object empty, and Live
        # models refuse to call the tool.
        # Fallback to JSON string. This will probably fail for most tools that want it,
        # but we don't have a better fallback strategy so far.
        result["properties"] = {"json": {"type": "STRING"}}
        result["required"] = []
    return cast(Schema, result)


def _format_tool(
    tool: llm.Tool,
    custom_serializer: Callable[[Any], Any] | None,
    *,
    allow_undefined_objects: bool = False,
) -> Tool:
    """Format tool specification."""

    if tool.parameters.schema:
        parameters = _format_schema(
            probatio.to_openapi(tool.parameters, custom_serializer=custom_serializer),
            allow_undefined_objects=allow_undefined_objects,
        )
    else:
        parameters = None

    return Tool(
        function_declarations=[
            FunctionDeclaration(
                name=tool.name,
                description=tool.description,
                parameters=parameters,
            )
        ]
    )


def _validate_tool_results(value: Any) -> Any:
    """Recursively convert non-json-serializable types."""
    if isinstance(value, (dt.time, dt.date)):
        return value.isoformat()
    if isinstance(value, list):
        return [_validate_tool_results(item) for item in value]
    if isinstance(value, dict):
        return {k: _validate_tool_results(v) for k, v in value.items()}
    return value


def _create_google_tool_response_parts(
    parts: list[conversation.ToolResultContent],
) -> list[Part]:
    """Create Google tool response parts."""
    return [
        Part.from_function_response(
            name=tool_result.tool_name,
            response=_validate_tool_results(
                {
                    "data": tool_result.result.data,
                    "error": tool_result.result.error,
                }
            ),
        )
        for tool_result in parts
    ]


def _create_google_tool_response_content(
    content: list[conversation.ToolResultContent],
) -> Content:
    """Create a Google tool response content."""
    return Content(
        role="user",
        parts=_create_google_tool_response_parts(content),
    )


@dataclass(slots=True)
class PartDetails:
    """Additional data for a content part."""

    part_type: Literal["text", "thought", "function_call", "native_step"]
    """The part type for which this data is relevant for."""

    index: int
    """Start position or number of the tool."""

    length: int = 0
    """Length of the relevant data."""

    thought_signature: str | None = None
    """Base64 encoded thought signature, if available."""

    native_step: dict[str, Any] | None = None
    """Serialized non-HA interaction step, if available."""


@dataclass(slots=True)
class ContentDetails:
    """Native data for AssistantContent."""

    part_details: list[PartDetails]


def _convert_content(
    content: (
        conversation.UserContent
        | conversation.AssistantContent
        | conversation.SystemContent
    ),
) -> Content:
    """Convert HA content to Google content."""
    if content.role != "assistant":
        return Content(
            role=content.role,
            parts=[Part.from_text(text=content.content or "")],
        )

    # Handle the Assistant content with tool calls.
    assert type(content) is conversation.AssistantContent
    parts: list[Part] = []
    part_details: list[PartDetails] = (
        content.native.part_details
        if isinstance(content.native, ContentDetails)
        else []
    )
    details: PartDetails | None = None

    if content.content:
        index = 0
        for details in part_details:
            if details.part_type == "text":
                if index < details.index:
                    parts.append(
                        Part.from_text(text=content.content[index : details.index])
                    )
                    index = details.index
                parts.append(
                    Part.from_text(
                        text=content.content[index : index + details.length],
                    )
                )
                if details.thought_signature:
                    parts[-1].thought_signature = base64.b64decode(
                        details.thought_signature
                    )
                index += details.length
        if index < len(content.content):
            parts.append(Part.from_text(text=content.content[index:]))

    if content.thinking_content:
        index = 0
        for details in part_details:
            if details.part_type == "thought":
                if index < details.index:
                    parts.append(
                        Part.from_text(
                            text=content.thinking_content[index : details.index]
                        )
                    )
                    parts[-1].thought = True
                    index = details.index
                parts.append(
                    Part.from_text(
                        text=content.thinking_content[index : index + details.length],
                    )
                )
                parts[-1].thought = True
                if details.thought_signature:
                    parts[-1].thought_signature = base64.b64decode(
                        details.thought_signature
                    )
                index += details.length
        if index < len(content.thinking_content):
            parts.append(Part.from_text(text=content.thinking_content[index:]))
            parts[-1].thought = True

    if content.tool_calls:
        for index, tool_call in enumerate(content.tool_calls):
            parts.append(
                Part.from_function_call(
                    name=tool_call.tool_name,
                    args=tool_call.tool_args,
                )
            )
            if details := next(
                (
                    d
                    for d in part_details
                    if d.part_type == "function_call" and d.index == index
                ),
                None,
            ):
                if details.thought_signature:
                    parts[-1].thought_signature = base64.b64decode(
                        details.thought_signature
                    )

    return Content(role="model", parts=parts)


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Token usage reported by a Google Generative AI response."""

    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0

    @classmethod
    def from_generate_content_usage(
        cls, usage: GenerateContentResponseUsageMetadata
    ) -> TokenUsage:
        """Create TokenUsage from generate_content response usage metadata."""
        return cls(
            input_tokens=(
                (usage.prompt_token_count or 0)
                + (usage.tool_use_prompt_token_count or 0)
            ),
            cached_input_tokens=usage.cached_content_token_count or 0,
            output_tokens=usage.candidates_token_count or 0,
            thought_tokens=usage.thoughts_token_count or 0,
        )

    @classmethod
    def from_live_usage(cls, usage: UsageMetadata) -> TokenUsage:
        """Create TokenUsage from Live API usage metadata."""
        return cls(
            input_tokens=(
                (usage.prompt_token_count or 0)
                + (usage.tool_use_prompt_token_count or 0)
            ),
            cached_input_tokens=usage.cached_content_token_count or 0,
            output_tokens=usage.response_token_count or 0,
            thought_tokens=usage.thoughts_token_count or 0,
        )

    @classmethod
    def from_interaction_usage(cls, usage: InteractionUsage) -> TokenUsage:
        """Create TokenUsage from Interactions API usage metadata."""
        return cls(
            input_tokens=(
                (usage.total_input_tokens or 0) + (usage.total_tool_use_tokens or 0)
            ),
            cached_input_tokens=usage.total_cached_tokens or 0,
            output_tokens=usage.total_output_tokens or 0,
            thought_tokens=usage.total_thought_tokens or 0,
        )


_DEFAULT_MODELS: dict[str, str] = {
    "live": LIVE_MODEL,
    "stt": RECOMMENDED_STT_MODEL,
    "tts": RECOMMENDED_TTS_MODEL,
}


def get_default_model(subentry_type: str) -> str:
    """Return the default model for a subentry type."""
    return _DEFAULT_MODELS.get(subentry_type, RECOMMENDED_CHAT_MODEL)


def get_device_info(subentry: ConfigSubentry) -> dr.DeviceInfo:
    """Return the device info for a subentry."""
    return dr.DeviceInfo(
        identifiers={(DOMAIN, subentry.subentry_id)},
        name=subentry.title,
        manufacturer="Google",
        model=subentry.data.get(
            CONF_CHAT_MODEL, get_default_model(subentry.subentry_type)
        ).split("/")[-1],
        entry_type=dr.DeviceEntryType.SERVICE,
    )


async def _transform_stream(
    chat_log: conversation.ChatLog,
    result: AsyncIterator[GenerateContentResponse],
    usage_callback: Callable[[TokenUsage], None] | None = None,
) -> AsyncGenerator[conversation.AssistantContentDeltaDict]:
    new_message = True
    part_details: list[PartDetails] = []
    last_usage: GenerateContentResponseUsageMetadata | None = None
    try:
        async for response in result:
            LOGGER.debug("Received response chunk: %s", response)

            if (usage := response.usage_metadata) is not None:
                last_usage = usage
                chat_log.async_trace(
                    {
                        "stats": {
                            "input_tokens": usage.prompt_token_count,
                            "cached_input_tokens": (
                                usage.cached_content_token_count or 0
                            ),
                            "output_tokens": usage.candidates_token_count,
                        }
                    }
                )

            if new_message:
                if part_details:
                    yield {"native": ContentDetails(part_details=part_details)}
                    part_details = []
                yield {"role": "assistant"}
                new_message = False
                content_index = 0
                thinking_content_index = 0
                tool_call_index = 0

            # According to the API docs, this would mean no
            # candidate is returned, so we can safely throw
            # an error here.
            if response.prompt_feedback or not response.candidates:
                reason = (
                    response.prompt_feedback.block_reason_message
                    if response.prompt_feedback
                    else "unknown"
                )
                raise HomeAssistantError(
                    "The message got blocked due to content"
                    f" violations, reason: {reason}"
                )

            candidate = response.candidates[0]

            if (
                candidate.finish_reason is not None
                and candidate.finish_reason != "STOP"
            ):
                # The message ended due to a content error as explained in: https://ai.google.dev/api/generate-content#FinishReason
                # pylint: disable-next=home-assistant-log-and-raise
                LOGGER.error(
                    "Error in Google Generative AI response: %s, see: https://ai.google.dev/api/generate-content#FinishReason",
                    candidate.finish_reason,
                )
                raise HomeAssistantError(
                    f"{ERROR_GETTING_RESPONSE} Reason: {candidate.finish_reason}"
                )

            response_parts = (
                candidate.content.parts
                if candidate.content is not None and candidate.content.parts is not None
                else []
            )

            for part in response_parts:
                chunk: conversation.AssistantContentDeltaDict = {}

                if part.text:
                    if part.thought:
                        chunk["thinking_content"] = part.text
                        part_type: Literal["thought", "text"] = "thought"
                        part_index = thinking_content_index
                        thinking_content_index += len(part.text)
                    else:
                        chunk["content"] = part.text
                        part_type = "text"
                        part_index = content_index
                        content_index += len(part.text)
                    if part.thought_signature:
                        part_details.append(
                            PartDetails(
                                part_type=part_type,
                                index=part_index,
                                length=len(part.text),
                                thought_signature=base64.b64encode(
                                    part.thought_signature
                                ).decode("utf-8"),
                            )
                        )

                if part.function_call:
                    tool_call = part.function_call
                    tool_name = tool_call.name or ""
                    tool_args = tool_call.args or {}
                    chunk["tool_calls"] = [
                        llm.ToolInput(tool_name=tool_name, tool_args=tool_args)
                    ]
                    if part.thought_signature:
                        part_details.append(
                            PartDetails(
                                part_type="function_call",
                                index=tool_call_index,
                                thought_signature=base64.b64encode(
                                    part.thought_signature
                                ).decode("utf-8"),
                            )
                        )

                yield chunk

        if part_details:
            yield {"native": ContentDetails(part_details=part_details)}

    except (
        APIError,
        ValueError,
    ) as err:
        # pylint: disable-next=home-assistant-log-and-raise
        LOGGER.error("Error sending message: %s %s", type(err), err)
        if isinstance(err, APIError):
            message = err.message
        else:
            message = type(err).__name__
        error = f"{ERROR_GETTING_RESPONSE}: {message}"
        raise HomeAssistantError(error) from err
    finally:
        if last_usage is not None and usage_callback is not None:
            usage_callback(TokenUsage.from_generate_content_usage(last_usage))


class GoogleGenerativeAILLMBaseEntity(Entity):
    """Google Generative AI base entity."""

    def __init__(
        self,
        entry: GoogleGenerativeAIConfigEntry,
        subentry: ConfigSubentry,
    ) -> None:
        """Initialize the agent."""
        self.entry = entry
        self.subentry = subentry
        self.default_model = get_default_model(subentry.subentry_type)
        self._attr_name = subentry.title
        self._genai_client = entry.runtime_data
        self._attr_unique_id = subentry.subentry_id
        self._attr_device_info = get_device_info(subentry)

    @callback
    def _async_report_usage(self, usage: TokenUsage) -> None:
        """Send token usage to the diagnostic sensors of this subentry."""
        async_dispatcher_send(
            self.hass, SIGNAL_USAGE.format(self.subentry.subentry_id), usage
        )

    async def _async_handle_chat_log_via_interactions(
        self,
        chat_log: conversation.ChatLog,
        structure: probatio.Schema | None = None,
        default_max_tokens: int | None = None,
        max_iterations: int = MAX_TOOL_ITERATIONS,
    ) -> None:
        """Generate an answer for the chat log using the Interactions API."""
        from google.genai import interactions  # noqa: PLC0415
        from google.genai._gaos.errors import GenAiError  # noqa: PLC0415
        from google.genai._interactions_errors import APIError as InteractionsAPIError  # noqa: PLC0415

        from .interactions import (  # noqa: PLC0415
            async_prepare_chat_log_attachments,
            build_interaction_request,
            convert_chat_log_to_interactions_steps,
            format_response_format,
            format_tools_for_interactions,
            transform_interactions_stream,
        )

        options = self.subentry.data
        model_name = options.get(CONF_CHAT_MODEL, self.default_model)
        prompt_content = cast(conversation.SystemContent, chat_log.content[0])
        if not prompt_content.content:
            raise HomeAssistantError("Invalid prompt content")
        prompt = prompt_content.content

        tools = format_tools_for_interactions(
            chat_log.llm_api.tools if chat_log.llm_api else None,
            custom_serializer=(
                chat_log.llm_api.custom_serializer if chat_log.llm_api else None
            ),
            enable_google_search=options.get(CONF_USE_GOOGLE_SEARCH_TOOL) is True,
        )
        response_format = format_response_format(
            structure,
            custom_serializer=(
                chat_log.llm_api.custom_serializer if chat_log.llm_api else None
            ),
        )

        supports_system_instruction = (
            "gemma" not in model_name
            and "gemini-2.0-flash-preview-image-generation" not in model_name
        )

        prepared_attachments = await async_prepare_chat_log_attachments(
            self.hass, chat_log
        )

        for _iteration in range(max_iterations):
            steps = convert_chat_log_to_interactions_steps(
                chat_log, prepared_attachments=prepared_attachments
            )
            if not supports_system_instruction:
                steps = [
                    interactions.UserInputStep(
                        content=[interactions.TextContent(text=prompt)]
                    ),
                    interactions.ModelOutputStep(
                        content=[interactions.TextContent(text="Ok")]
                    ),
                    *steps,
                ]

            request = build_interaction_request(
                model=model_name,
                input_content=steps,
                options=options,
                system_instruction=prompt if supports_system_instruction else None,
                tools=tools or None,
                response_format=response_format,
                default_max_tokens=default_max_tokens,
                stream=True,
            )

            try:
                stream = await self._genai_client.aio.interactions.create(**request)
            except (APIError, InteractionsAPIError, GenAiError, ValueError) as err:
                raise HomeAssistantError(ERROR_GETTING_RESPONSE) from err

            has_tool_results = False
            async for content in chat_log.async_add_delta_content_stream(
                self.entity_id,
                transform_interactions_stream(
                    chat_log,
                    stream,
                    self._async_report_usage,
                ),
            ):
                if isinstance(content, conversation.ToolResultContent):
                    has_tool_results = True

            if not chat_log.unresponded_tool_results:
                break

            if not has_tool_results:
                chat_log.async_add_assistant_content_without_tools(
                    conversation.AssistantContent(agent_id=self.entity_id, content="")
                )
                break

    async def _async_handle_chat_log(
        self,
        chat_log: conversation.ChatLog,
        structure: probatio.Schema | None = None,
        default_max_tokens: int | None = None,
        max_iterations: int = MAX_TOOL_ITERATIONS,
    ) -> None:
        """Generate an answer for the chat log."""
        options = self.subentry.data
        if options.get(CONF_USE_INTERACTIONS_API, RECOMMENDED_USE_INTERACTIONS_API):
            await self._async_handle_chat_log_via_interactions(
                chat_log,
                structure=structure,
                default_max_tokens=default_max_tokens,
                max_iterations=max_iterations,
            )
            return

        tools: ToolListUnion | None = None
        if chat_log.llm_api:
            tools = [
                _format_tool(
                    tool,
                    chat_log.llm_api.custom_serializer,
                    allow_undefined_objects=True,
                )
                for tool in chat_log.llm_api.tools
            ]

        # Using search grounding allows the model to retrieve
        # information from the web, however, it may interfere
        # with how the model decides to use some tools, or
        # entities for example weather entity may be
        # disregarded if the model chooses to Google it.
        if options.get(CONF_USE_GOOGLE_SEARCH_TOOL) is True:
            tools = tools or []
            tools.append(Tool(google_search=GoogleSearch()))

        model_name = options.get(CONF_CHAT_MODEL, self.default_model)
        # Avoid INVALID_ARGUMENT Developer instruction is not enabled for <model>
        supports_system_instruction = (
            "gemma" not in model_name
            and "gemini-2.0-flash-preview-image-generation" not in model_name
        )

        prompt_content = cast(
            conversation.SystemContent,
            chat_log.content[0],
        )

        if prompt_content.content:
            prompt = prompt_content.content
        else:
            raise HomeAssistantError("Invalid prompt content")

        messages: list[Content | ContentDict] = []

        # Google groups tool results, we do not. Group them before sending.
        tool_results: list[conversation.ToolResultContent] = []

        for chat_content in chat_log.content[1:-1]:
            if chat_content.role == "tool_result":
                tool_results.append(chat_content)
                continue

            if chat_content.content == "":
                # Skipping is not possible since the number of
                # function calls need to match the number of
                # function responses and skipping one would
                # mean removing the other and hence this would
                # prevent a proper chat log
                chat_content = replace(chat_content, content=" ")

            if tool_results:
                messages.append(_create_google_tool_response_content(tool_results))
                tool_results.clear()

            messages.append(_convert_content(chat_content))

        # The SDK requires the first message to be a user message
        # This is not the case if user used `start_conversation`
        # Workaround from https://github.com/googleapis/python-genai/issues/529#issuecomment-2740964537
        if messages and (
            (isinstance(messages[0], Content) and messages[0].role != "user")
            or (isinstance(messages[0], dict) and messages[0]["role"] != "user")
        ):
            messages.insert(
                0,
                Content(role="user", parts=[Part.from_text(text=" ")]),
            )

        if tool_results:
            messages.append(_create_google_tool_response_content(tool_results))
        generate_content_config = self.create_generate_content_config()
        generate_content_config.tools = tools or None
        generate_content_config.system_instruction = (
            prompt if supports_system_instruction else None
        )
        generate_content_config.automatic_function_calling = (
            AutomaticFunctionCallingConfig(disable=True, maximum_remote_calls=None)
        )
        if structure:
            generate_content_config.response_mime_type = "application/json"
            generate_content_config.response_schema = _format_schema(
                probatio.to_openapi(
                    structure,
                    custom_serializer=(
                        chat_log.llm_api.custom_serializer
                        if chat_log.llm_api
                        else llm.selector_serializer
                    ),
                )
            )

        if not supports_system_instruction:
            messages = [
                Content(role="user", parts=[Part.from_text(text=prompt)]),
                Content(role="model", parts=[Part.from_text(text="Ok")]),
                *messages,
            ]
        chat = self._genai_client.aio.chats.create(
            model=model_name, history=messages, config=generate_content_config
        )
        user_message = chat_log.content[-1]
        assert isinstance(user_message, conversation.UserContent)
        chat_request: list[PartUnionDict] = [user_message.content]
        if user_message.attachments:
            chat_request.extend(
                await async_prepare_files_for_prompt(
                    self.hass,
                    self._genai_client,
                    [(a.path, a.mime_type) for a in user_message.attachments],
                )
            )

        # To prevent infinite loops, we limit the number of iterations
        for _iteration in range(max_iterations):
            try:
                chat_response_generator = await chat.send_message_stream(
                    message=chat_request
                )
            except (
                APIError,
                ClientError,
                ValueError,
            ) as err:
                # pylint: disable-next=home-assistant-log-and-raise
                LOGGER.error("Error sending message: %s %s", type(err), err)
                error = ERROR_GETTING_RESPONSE
                raise HomeAssistantError(error) from err

            chat_request = list(
                _create_google_tool_response_parts(
                    [
                        content
                        async for content in chat_log.async_add_delta_content_stream(
                            self.entity_id,
                            _transform_stream(
                                chat_log,
                                chat_response_generator,
                                self._async_report_usage,
                            ),
                        )
                        if isinstance(content, conversation.ToolResultContent)
                    ]
                )
            )

            if not chat_log.unresponded_tool_results:
                break

            if not chat_request:
                # The model replied to the tool results without any content.
                # A chat only sends the new parts of a turn, so there is
                # nothing to send: end the turn with a silent response.
                chat_log.async_add_assistant_content_without_tools(
                    conversation.AssistantContent(agent_id=self.entity_id, content="")
                )
                break

    def create_generate_content_config(
        self, default_max_tokens: int | None = None
    ) -> GenerateContentConfig:
        """Create the GenerateContentConfig for the LLM."""
        options = self.subentry.data
        model = options.get(CONF_CHAT_MODEL, self.default_model)
        thinking_config = _create_thinking_config(
            model,
            int(options.get(CONF_THINKING_BUDGET, RECOMMENDED_THINKING_BUDGET)),
            options.get(CONF_THINKING_LEVEL, RECOMMENDED_THINKING_LEVEL),
        )

        config = GenerateContentConfig(
            max_output_tokens=options.get(
                CONF_MAX_TOKENS,
                default_max_tokens
                if default_max_tokens is not None
                else RECOMMENDED_MAX_TOKENS,
            ),
            safety_settings=[
                SafetySetting(
                    category=HarmCategory.HARM_CATEGORY_HATE_SPEECH,
                    threshold=options.get(
                        CONF_HATE_BLOCK_THRESHOLD, RECOMMENDED_HARM_BLOCK_THRESHOLD
                    ),
                ),
                SafetySetting(
                    category=HarmCategory.HARM_CATEGORY_HARASSMENT,
                    threshold=options.get(
                        CONF_HARASSMENT_BLOCK_THRESHOLD,
                        RECOMMENDED_HARM_BLOCK_THRESHOLD,
                    ),
                ),
                SafetySetting(
                    category=HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
                    threshold=options.get(
                        CONF_DANGEROUS_BLOCK_THRESHOLD, RECOMMENDED_HARM_BLOCK_THRESHOLD
                    ),
                ),
                SafetySetting(
                    category=HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
                    threshold=options.get(
                        CONF_SEXUAL_BLOCK_THRESHOLD, RECOMMENDED_HARM_BLOCK_THRESHOLD
                    ),
                ),
            ],
            thinking_config=thinking_config,
        )
        if supports_custom_sampling(model):
            config.temperature = options.get(CONF_TEMPERATURE, RECOMMENDED_TEMPERATURE)
            config.top_k = options.get(CONF_TOP_K, RECOMMENDED_TOP_K)
            config.top_p = options.get(CONF_TOP_P, RECOMMENDED_TOP_P)
        return config


async def async_prepare_files_for_prompt(
    hass: HomeAssistant, client: Client, files: list[tuple[Path, str | None]]
) -> list[File]:
    """Upload files so they can be attached to a prompt.

    Caller needs to ensure that the files are allowed.
    """

    def upload_files() -> list[File]:
        prompt_parts: list[File] = []
        for filename, mimetype in files:
            if not filename.exists():
                raise HomeAssistantError(f"`{filename}` does not exist")
            if mimetype is None:
                mimetype = mimetypes.guess_type(filename)[0]
            prompt_parts.append(
                client.files.upload(
                    file=filename,
                    config={
                        "mime_type": mimetype,
                        "display_name": filename.name,
                    },
                )
            )
        return prompt_parts

    async def wait_for_file_processing(uploaded_file: File) -> None:
        """Wait for file processing to complete."""
        first = True
        while uploaded_file.state in (
            FileState.STATE_UNSPECIFIED,
            FileState.PROCESSING,
        ):
            if first:
                first = False
            else:
                LOGGER.debug(
                    "Waiting for file `%s` to be processed, current state: %s",
                    uploaded_file.name,
                    uploaded_file.state,
                )
                await asyncio.sleep(FILE_POLLING_INTERVAL_SECONDS)

            uploaded_file = await client.aio.files.get(
                name=uploaded_file.name or "",
                config={"http_options": {"timeout": TIMEOUT_MILLIS}},
            )

        if uploaded_file.state == FileState.FAILED:
            raise HomeAssistantError(
                f"File `{uploaded_file.name}` processing"
                " failed, reason:"
                f" {uploaded_file.error.message if uploaded_file.error else 'unknown'}"
            )

    prompt_parts = await hass.async_add_executor_job(upload_files)

    tasks = [
        asyncio.create_task(wait_for_file_processing(part))
        for part in prompt_parts
        if part.state != FileState.ACTIVE
    ]
    async with asyncio.timeout(TIMEOUT_MILLIS / 1000):
        await asyncio.gather(*tasks)

    return prompt_parts


DECISION_QUESTION_ID = "decision"


class GoogleGenerativeAIDecisionBaseEntity(Entity):
    """Shared base entity for decision subentries."""

    _attr_has_entity_name = True
    _attr_name = None
    _attr_should_poll = False

    def __init__(self, client: Client, subentry: ConfigSubentry) -> None:
        """Initialize the decision entity."""
        self._client = client
        self._subentry = subentry
        self._attr_unique_id = subentry.subentry_id
        self._attr_device_info = get_device_info(subentry)
        self._decision_type: str = subentry.data[CONF_DECISION_TYPE]
        self._model: str = subentry.data.get(
            CONF_DECISION_MODEL, RECOMMENDED_DECISION_MODEL
        )
        self._instructions: str = subentry.data[CONF_DECISION_INSTRUCTIONS]
        self._criteria: Any = subentry.data.get(CONF_DECISION_CRITERIA)
        self._input_template: str = subentry.data.get(CONF_DECISION_INPUT_TEMPLATE, "")
        self._input_entities: list[str | dict[str, Any]] = list(
            subentry.data.get(CONF_INPUT_ENTITIES) or ()
        )
        self._watched_entities: list[str] = list(
            subentry.data.get(CONF_WATCHED_ENTITIES) or ()
        )
        self._min_refresh_interval = float(
            subentry.data.get(CONF_MIN_REFRESH_INTERVAL) or 0
        )
        self._refresh_interval = float(subentry.data.get(CONF_REFRESH_INTERVAL) or 0)
        self._last_refresh_monotonic: float | None = None
        self._last_answer: Any = None

    @override
    async def async_added_to_hass(self) -> None:
        """Subscribe to watched entity state changes and optional refresh timer."""
        await super().async_added_to_hass()
        if self._watched_entities:
            self.async_on_remove(
                async_track_state_change_event(
                    self.hass,
                    self._watched_entities,
                    self._handle_watched_state_change,
                )
            )
        if self._refresh_interval > 0:
            self.async_on_remove(
                async_track_time_interval(
                    self.hass,
                    self._handle_refresh_timer,
                    dt.timedelta(seconds=self._refresh_interval),
                )
            )

    @callback
    def _handle_watched_state_change(self, event: Event[EventStateChangedData]) -> None:
        """Schedule a decision refresh when a watched entity changes state."""
        now = time.monotonic()
        if (
            self._min_refresh_interval > 0
            and self._last_refresh_monotonic is not None
            and (now - self._last_refresh_monotonic) < self._min_refresh_interval
        ):
            LOGGER.debug(
                "Skipping decision refresh for %s due to min_refresh_interval",
                self.entity_id,
            )
            return
        self._last_refresh_monotonic = now
        self.async_schedule_update_ha_state(force_refresh=True)

    @callback
    def _handle_refresh_timer(self, now: dt.datetime) -> None:
        """Schedule a decision refresh on the configured periodic timer."""
        self._last_refresh_monotonic = time.monotonic()
        self.async_schedule_update_ha_state(force_refresh=True)

    def _build_question_spec(self) -> dict[str, Any]:
        """Build the single-question spec for the Decisions API."""
        spec: dict[str, Any] = {
            "type": self._decision_type,
            "instructions": self._instructions,
        }
        if self._criteria is not None:
            spec["criteria"] = self._criteria
        return spec

    async def async_update(self) -> None:
        """Render the input template and evaluate the decision."""
        from .decisions import async_decide  # noqa: PLC0415

        input_text = ""
        if self._input_template:
            try:
                input_text = str(
                    Template(self._input_template, self.hass).async_render(
                        parse_result=False
                    )
                )
            except TemplateError as err:
                LOGGER.error(
                    "Error rendering decision input template for %s: %s",
                    self.entity_id,
                    err,
                )
                self._attr_available = False
                return

        try:
            response = await async_decide(
                self.hass,
                self._client,
                model=self._model,
                input_text=input_text,
                questions={DECISION_QUESTION_ID: self._build_question_spec()},
                entities=self._input_entities or None,
            )
        except HomeAssistantError as err:
            LOGGER.error("Error updating decision entity %s: %s", self.entity_id, err)
            self._attr_available = False
            return

        if response.usage is not None:
            async_dispatcher_send(
                self.hass,
                SIGNAL_USAGE.format(self._subentry.subentry_id),
                TokenUsage.from_interaction_usage(response.usage),
            )

        answer = (response.answers or {}).get(DECISION_QUESTION_ID)
        if answer is None:
            self._attr_available = False
            return

        self._attr_available = True
        self._last_answer = answer
        self._apply_answer(answer)

    def _apply_answer(self, answer: Any) -> None:
        """Apply the API answer to entity state and attributes."""
        raise NotImplementedError
