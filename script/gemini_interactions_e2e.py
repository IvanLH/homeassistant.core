"""Run live end-to-end scenarios for Google Gemini Interactions API in-process.

Usage:
    GEMINI_API_KEY=... uv run --no-sync python3 -m script.gemini_interactions_e2e
    GEMINI_API_KEY=... uv run --no-sync python3 -m script.gemini_interactions_e2e --scenario conversation_basic
    uv run --no-sync python3 -m script.gemini_interactions_e2e --list
"""

import argparse
import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import asdict, dataclass
import json
import os
import sys
import tempfile
import time
from typing import Any, override

import probatio

from homeassistant.components import ai_task, conversation, stt, tts
from homeassistant.components.google_generative_ai_conversation.const import (
    CONF_CHAT_MODEL,
    CONF_RECOMMENDED,
    CONF_USE_GOOGLE_SEARCH_TOOL,
    CONF_USE_INTERACTIONS_API,
    DEFAULT_AI_TASK_NAME,
    DEFAULT_CONVERSATION_NAME,
    DEFAULT_STT_NAME,
    DEFAULT_TTS_NAME,
    DOMAIN,
    RECOMMENDED_CHAT_MODEL,
    RECOMMENDED_IMAGE_MODEL,
    RECOMMENDED_TTS_MODEL,
)
from homeassistant.config_entries import ConfigEntry, ConfigSubentry
from homeassistant.const import CONF_API_KEY, CONF_LLM_HASS_API, CONF_PROMPT
from homeassistant.core import Context, HomeAssistant
from homeassistant.helpers import entity_registry as er, llm
from homeassistant.setup import async_setup_component

DEFAULT_TRANSCRIBE_MODEL = "models/gemini-3.5-transcribe"
_E2E_LLM_API_ID = "gemini_e2e_tools"


@dataclass(slots=True)
class ScenarioResult:
    """Outcome of a single live E2E scenario."""

    name: str
    passed: bool
    duration_s: float
    detail: str


class _EchoWeatherTool(llm.Tool):
    """Minimal tool registered on the in-process Home Assistant instance."""

    name = "get_e2e_weather"
    description = "Get the current weather for a city."
    parameters = probatio.Schema({probatio.Required("city"): str})

    def __init__(self) -> None:
        """Initialize call tracking."""
        self.calls: list[dict[str, Any]] = []

    @override
    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> llm.ToolResult:
        """Return a deterministic weather payload."""
        self.calls.append(dict(tool_input.tool_args))
        city = str(tool_input.tool_args.get("city", "unknown"))
        return llm.ToolResult(
            data={"city": city, "temperature_c": 19, "condition": "sunny"}
        )


class _E2ELLMAPI(llm.API):
    """Temporary LLM API exposing _EchoWeatherTool."""

    def __init__(self, hass: HomeAssistant, tool: _EchoWeatherTool) -> None:
        """Initialize the test LLM API."""
        super().__init__(hass=hass, id=_E2E_LLM_API_ID, name="Gemini E2E Tools")
        self._tool = tool

    @override
    async def async_get_api_instance(
        self, llm_context: llm.LLMContext
    ) -> llm.APIInstance:
        """Return the API instance with our deterministic weather tool."""
        return llm.APIInstance(
            api=self,
            api_prompt="Use get_e2e_weather when asked about weather.",
            llm_context=llm_context,
            tools=[self._tool],
        )


async def _create_config_entry(
    hass: HomeAssistant,
    api_key: str,
    *,
    chat_model: str,
    tts_model: str,
    stt_model: str,
    image_model: str,
    use_interactions_api: bool,
    enable_google_search: bool = False,
    llm_hass_api: list[str] | None = None,
) -> ConfigEntry:
    """Create and register an in-process Gemini config entry with subentries."""
    subentries = [
        ConfigSubentry(
            data={
                CONF_RECOMMENDED: False,
                CONF_CHAT_MODEL: chat_model,
                CONF_PROMPT: "Answer concisely in one sentence.",
                CONF_USE_INTERACTIONS_API: use_interactions_api,
                CONF_USE_GOOGLE_SEARCH_TOOL: enable_google_search,
                **({CONF_LLM_HASS_API: llm_hass_api} if llm_hass_api else {}),
            },
            subentry_type="conversation",
            title=DEFAULT_CONVERSATION_NAME,
            unique_id=None,
        ),
        ConfigSubentry(
            data={
                CONF_RECOMMENDED: False,
                CONF_CHAT_MODEL: image_model,
                CONF_USE_INTERACTIONS_API: use_interactions_api,
            },
            subentry_type="ai_task_data",
            title=DEFAULT_AI_TASK_NAME,
            unique_id=None,
        ),
        ConfigSubentry(
            data={
                CONF_RECOMMENDED: False,
                CONF_CHAT_MODEL: stt_model,
                CONF_PROMPT: "Transcribe the audio accurately.",
                CONF_USE_INTERACTIONS_API: use_interactions_api,
            },
            subentry_type="stt",
            title=DEFAULT_STT_NAME,
            unique_id=None,
        ),
        ConfigSubentry(
            data={
                CONF_RECOMMENDED: False,
                CONF_CHAT_MODEL: tts_model,
                CONF_USE_INTERACTIONS_API: use_interactions_api,
            },
            subentry_type="tts",
            title=DEFAULT_TTS_NAME,
            unique_id=None,
        ),
    ]

    entry = ConfigEntry(
        version=2,
        minor_version=5,
        domain=DOMAIN,
        title="Gemini E2E",
        data={CONF_API_KEY: api_key},
        options={},
        discovery_keys={},
        source="user",
        unique_id=None,
        subentries_data=[
            {
                "data": dict(sub.data),
                "subentry_type": sub.subentry_type,
                "title": sub.title,
                "unique_id": sub.unique_id,
            }
            for sub in subentries
        ],
    )
    await hass.config_entries.async_add(entry)
    return entry


def _find_entity_id(hass: HomeAssistant, entry_id: str, platform: str) -> str:
    """Locate the first entity_id registered for a platform under entry_id."""
    ent_reg = er.async_get(hass)
    for ent in er.async_entries_for_config_entry(ent_reg, entry_id):
        if ent.entity_id.startswith(f"{platform}."):
            return ent.entity_id
    raise RuntimeError(f"No {platform} entity registered for entry {entry_id}")


def _wav_to_pcm_stream(
    wav_bytes: bytes,
) -> tuple[stt.SpeechMetadata, AsyncIterator[bytes]]:
    """Convert WAV bytes into 16kHz mono 16-bit PCM SpeechMetadata and chunk stream."""
    import subprocess  # noqa: PLC0415

    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-f",
            "s16le",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            "pipe:1",
        ],
        input=wav_bytes,
        capture_output=True,
        check=True,
    )
    frames = proc.stdout
    metadata = stt.SpeechMetadata(
        language="en-US",
        format=stt.AudioFormats.WAV,
        codec=stt.AudioCodecs.PCM,
        bit_rate=stt.AudioBitRates.BITRATE_16,
        sample_rate=stt.AudioSampleRates.SAMPLERATE_16000,
        channel=stt.AudioChannels.CHANNEL_MONO,
    )

    async def _gen() -> AsyncIterator[bytes]:
        chunk_size = 4096
        for idx in range(0, len(frames), chunk_size):
            yield frames[idx : idx + chunk_size]

    return metadata, _gen()


async def _with_hass(
    api_key: str,
    args: argparse.Namespace,
    callback: Callable[[HomeAssistant, ConfigEntry], Awaitable[str]],
    *,
    enable_google_search: bool = False,
    llm_hass_api: list[str] | None = None,
    stt_model: str | None = None,
    ai_task_model: str | None = None,
    register_tool: _EchoWeatherTool | None = None,
) -> str:
    """Spin up a minimal real HomeAssistant instance for a scenario."""
    with tempfile.TemporaryDirectory(prefix="ha_gemini_e2e_") as config_dir:
        from homeassistant import auth, bootstrap, config_entries, loader  # noqa: PLC0415

        hass = HomeAssistant(config_dir)
        hass.config.internal_url = "http://127.0.0.1:8123"
        hass.config_entries = config_entries.ConfigEntries(hass, {})
        loader.async_setup(hass)
        try:
            await bootstrap.async_load_base_functionality(hass)
            hass.auth = await auth.auth_manager_from_config(
                hass, [{"type": "homeassistant"}], []
            )
            await async_setup_component(hass, "homeassistant", {})
            await async_setup_component(hass, "http", {})
            await async_setup_component(hass, "conversation", {})
            await async_setup_component(hass, "ai_task", {})
            await async_setup_component(hass, "stt", {})
            await async_setup_component(hass, "tts", {})
            if register_tool is not None:
                llm.async_register_api(hass, _E2ELLMAPI(hass, register_tool))

            entry = await _create_config_entry(
                hass,
                api_key,
                chat_model=args.model,
                tts_model=args.tts_model,
                stt_model=stt_model or args.model,
                image_model=ai_task_model or args.image_model,
                use_interactions_api=not args.legacy,
                enable_google_search=enable_google_search,
                llm_hass_api=llm_hass_api,
            )
            if entry.state is not config_entries.ConfigEntryState.LOADED:
                raise RuntimeError(
                    f"Failed to set up google_generative_ai_conversation (state={entry.state})"
                )
            await hass.async_block_till_done()
            return await callback(hass, entry)
        finally:
            await hass.async_stop()


async def _scenario_conversation_basic(api_key: str, args: argparse.Namespace) -> str:
    async def _run(hass: HomeAssistant, entry: ConfigEntry) -> str:
        agent_id = _find_entity_id(hass, entry.entry_id, "conversation")
        result = await conversation.async_converse(
            hass,
            text="Reply with the single word PONG.",
            conversation_id=None,
            context=Context(),
            agent_id=agent_id,
        )
        reply = result.response.speech["plain"]["speech"]
        if "pong" not in reply.lower():
            raise AssertionError(f"Expected PONG in reply, got: {reply!r}")
        token_sensors = {
            s.entity_id: s.state
            for s in hass.states.async_all("sensor")
            if "conversation_input_tokens" in s.entity_id
            or "conversation_output_tokens" in s.entity_id
        }
        return f"reply={reply!r}, sensors={token_sensors}"

    return await _with_hass(api_key, args, _run)


async def _scenario_conversation_multiturn(
    api_key: str, args: argparse.Namespace
) -> str:
    async def _run(hass: HomeAssistant, entry: ConfigEntry) -> str:
        agent_id = _find_entity_id(hass, entry.entry_id, "conversation")
        r1 = await conversation.async_converse(
            hass,
            text="Remember the codeword PINEAPPLE. Just reply OK.",
            conversation_id=None,
            context=Context(),
            agent_id=agent_id,
        )
        r2 = await conversation.async_converse(
            hass,
            text="What was the codeword I just asked you to remember?",
            conversation_id=r1.conversation_id,
            context=Context(),
            agent_id=agent_id,
        )
        reply = r2.response.speech["plain"]["speech"]
        if "pineapple" not in reply.lower():
            raise AssertionError(f"Expected PINEAPPLE in follow-up, got: {reply!r}")
        return f"conv_id={r1.conversation_id}, follow_up={reply!r}"

    return await _with_hass(api_key, args, _run)


async def _scenario_conversation_tool(api_key: str, args: argparse.Namespace) -> str:
    tool = _EchoWeatherTool()

    async def _run(hass: HomeAssistant, entry: ConfigEntry) -> str:
        agent_id = _find_entity_id(hass, entry.entry_id, "conversation")
        r1 = await conversation.async_converse(
            hass,
            text="Call get_e2e_weather for Paris and tell me the temperature.",
            conversation_id=None,
            context=Context(),
            agent_id=agent_id,
        )
        reply1 = r1.response.speech["plain"]["speech"]
        if not tool.calls:
            raise AssertionError(f"Tool was not called; reply={reply1!r}")
        r2 = await conversation.async_converse(
            hass,
            text="What city did you check?",
            conversation_id=r1.conversation_id,
            context=Context(),
            agent_id=agent_id,
        )
        reply2 = r2.response.speech["plain"]["speech"]
        if "paris" not in reply2.lower():
            raise AssertionError(f"Expected Paris in follow-up, got: {reply2!r}")
        return f"calls={tool.calls}, reply1={reply1!r}, reply2={reply2!r}"

    return await _with_hass(
        api_key,
        args,
        _run,
        llm_hass_api=[_E2E_LLM_API_ID],
        register_tool=tool,
    )


async def _scenario_conversation_google_search(
    api_key: str, args: argparse.Namespace
) -> str:
    async def _run(hass: HomeAssistant, entry: ConfigEntry) -> str:
        agent_id = _find_entity_id(hass, entry.entry_id, "conversation")
        r1 = await conversation.async_converse(
            hass,
            text="Search the web for the capital of France.",
            conversation_id=None,
            context=Context(),
            agent_id=agent_id,
        )
        reply1 = r1.response.speech["plain"]["speech"]
        r2 = await conversation.async_converse(
            hass,
            text="What river runs through that city?",
            conversation_id=r1.conversation_id,
            context=Context(),
            agent_id=agent_id,
        )
        reply2 = r2.response.speech["plain"]["speech"]
        if "seine" not in reply2.lower():
            raise AssertionError(f"Expected Seine in follow-up, got: {reply2!r}")
        return f"reply1={reply1!r}, reply2={reply2!r}"

    return await _with_hass(api_key, args, _run, enable_google_search=True)


async def _scenario_ai_task_data(api_key: str, args: argparse.Namespace) -> str:
    async def _run(hass: HomeAssistant, entry: ConfigEntry) -> str:
        entity_id = _find_entity_id(hass, entry.entry_id, "ai_task")
        result = await ai_task.async_generate_data(
            hass,
            task_name="e2e_structured",
            entity_id=entity_id,
            instructions="Return the color of a ripe banana.",
            structure=probatio.Schema({probatio.Required("color"): str}),
        )
        if not isinstance(result.data, dict) or "color" not in result.data:
            raise AssertionError(f"Expected structured dict, got: {result.data!r}")
        return f"data={result.data!r}"

    return await _with_hass(api_key, args, _run, ai_task_model=args.model)


async def _scenario_ai_task_image(api_key: str, args: argparse.Namespace) -> str:
    async def _run(hass: HomeAssistant, entry: ConfigEntry) -> str:
        entity_id = _find_entity_id(hass, entry.entry_id, "ai_task")
        entity = hass.data[ai_task.DOMAIN].get_entity(entity_id)
        chat_log = conversation.ChatLog(hass, "e2e_image")
        chat_log.async_add_user_content(
            conversation.UserContent(
                content="A minimalist blue square on a white background."
            )
        )
        result = await entity._async_generate_image(  # noqa: SLF001
            ai_task.GenImageTask(
                name="e2e_image",
                instructions="A minimalist blue square on a white background.",
            ),
            chat_log,
        )
        if not result.image_data:
            raise AssertionError(f"Generated empty image result: {result!r}")
        return f"mime={result.mime_type}, bytes={len(result.image_data)}, model={result.model}"

    return await _with_hass(api_key, args, _run)


async def _scenario_tts_and_stt(
    api_key: str, args: argparse.Namespace, *, stt_model: str | None = None
) -> str:
    async def _run(hass: HomeAssistant, entry: ConfigEntry) -> str:
        tts_entity_id = _find_entity_id(hass, entry.entry_id, "tts")
        stt_entity_id = _find_entity_id(hass, entry.entry_id, "stt")
        tts_entity = hass.data[tts.DOMAIN].get_entity(tts_entity_id)
        stt_entity = hass.data[stt.DOMAIN].get_entity(stt_entity_id)

        ext, audio_bytes = await tts_entity.async_get_tts_audio(
            "Hello from Home Assistant.",
            "en-US",
            dict(tts_entity.default_options),
        )
        if not audio_bytes:
            raise AssertionError("TTS returned empty audio")

        metadata, stream = _wav_to_pcm_stream(audio_bytes)
        speech_result = await stt_entity.async_process_audio_stream(metadata, stream)
        if (
            speech_result.result != stt.SpeechResultState.SUCCESS
            or not speech_result.text
        ):
            raise AssertionError(f"STT failed: {speech_result!r}")
        return (
            f"tts=({ext}, {len(audio_bytes)} bytes), "
            f"stt_model={stt_model or args.model}, text={speech_result.text!r}"
        )

    return await _with_hass(api_key, args, _run, stt_model=stt_model)


SCENARIOS: dict[str, Callable[[str, argparse.Namespace], Awaitable[str]]] = {
    "conversation_basic": _scenario_conversation_basic,
    "conversation_multiturn": _scenario_conversation_multiturn,
    "conversation_tool": _scenario_conversation_tool,
    "conversation_google_search": _scenario_conversation_google_search,
    "ai_task_data": _scenario_ai_task_data,
    "ai_task_image": _scenario_ai_task_image,
    "tts_and_stt": _scenario_tts_and_stt,
    "stt_transcribe": lambda key, a: _scenario_tts_and_stt(
        key, a, stt_model=a.transcribe_model
    ),
}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run live E2E scenarios for Google Gemini Interactions API."
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available scenarios and exit.",
    )
    parser.add_argument(
        "--scenario",
        action="append",
        choices=list(SCENARIOS),
        help="Scenario(s) to run (defaults to all except stt_transcribe).",
    )
    parser.add_argument("--model", default=RECOMMENDED_CHAT_MODEL)
    parser.add_argument("--tts-model", default=RECOMMENDED_TTS_MODEL)
    parser.add_argument("--image-model", default=RECOMMENDED_IMAGE_MODEL)
    parser.add_argument("--transcribe-model", default=DEFAULT_TRANSCRIBE_MODEL)
    parser.add_argument(
        "--legacy",
        action="store_true",
        help="Run scenarios with use_interactions_api=False for comparison.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit results as JSON.",
    )
    return parser.parse_args(argv)


async def _async_main(args: argparse.Namespace) -> int:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        print(
            "GEMINI_API_KEY is not set. Export it in your environment to run live scenarios.",
            file=sys.stderr,
        )
        return 2

    selected = args.scenario or [name for name in SCENARIOS if name != "stt_transcribe"]
    results: list[ScenarioResult] = []
    for name in selected:
        start = time.monotonic()
        try:
            detail = await SCENARIOS[name](api_key, args)
            results.append(
                ScenarioResult(
                    name=name,
                    passed=True,
                    duration_s=round(time.monotonic() - start, 2),
                    detail=detail,
                )
            )
        except Exception as err:  # noqa: BLE001
            results.append(
                ScenarioResult(
                    name=name,
                    passed=False,
                    duration_s=round(time.monotonic() - start, 2),
                    detail=f"{type(err).__name__}: {err}",
                )
            )

    if args.json:
        print(json.dumps([asdict(r) for r in results], indent=2))
    else:
        for res in results:
            status = "PASS" if res.passed else "FAIL"
            print(f"[{status}] {res.name} ({res.duration_s:.2f}s): {res.detail}")

    return 0 if all(r.passed for r in results) else 1


def main(argv: list[str] | None = None) -> int:
    """Entry point for CLI execution."""
    args = _parse_args(argv)
    if args.list:
        for name in SCENARIOS:
            print(name)
        return 0
    return asyncio.run(_async_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
