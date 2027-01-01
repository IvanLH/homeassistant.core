"""Run declarative JSON E2E scenarios for Google Gemini Interactions API in-process.

Usage:
    GEMINI_API_KEY=... uv run --no-sync python3 tests/components/google_generative_ai_conversation/e2e/gemini_interactions_e2e.py
    GEMINI_API_KEY=... uv run --no-sync python3 tests/components/google_generative_ai_conversation/e2e/gemini_interactions_e2e.py --scenario conversation_basic
    uv run --no-sync python3 tests/components/google_generative_ai_conversation/e2e/gemini_interactions_e2e.py --list
"""

import argparse
import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, override

import probatio

from homeassistant import auth, bootstrap, config_entries, loader
from homeassistant.components import ai_task, conversation, stt, tts
from homeassistant.components.google_generative_ai_conversation.const import (  # pylint: disable=home-assistant-component-root-import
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
DEFAULT_SCENARIOS_FILE = Path(__file__).with_name(
    "gemini_interactions_e2e_scenarios.json"
)
_E2E_LLM_API_ID = "gemini_e2e_tools"
_SCHEMA_TYPES: dict[str, type] = {"str": str, "int": int, "float": float, "bool": bool}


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


def load_scenarios(path: Path) -> list[dict[str, Any]]:
    """Load scenario definitions from a JSON file."""
    data = json.loads(path.read_text(encoding="utf-8"))
    scenarios = data.get("scenarios")
    if not isinstance(scenarios, list) or not scenarios:
        raise ValueError(f"No scenarios found in {path}")
    return scenarios


def _check_text_expectations(
    reply: str,
    expect: dict[str, Any],
    tool_calls: list[dict[str, Any]] | None = None,
) -> None:
    """Assert declarative expectations on a text reply and optional tool calls."""
    lower = reply.lower()
    for needle in expect.get("contains_all", []):
        if needle.lower() not in lower:
            raise AssertionError(f"Expected {needle!r} in reply {reply!r}")
    if any_needles := expect.get("contains_any"):
        if not any(n.lower() in lower for n in any_needles):
            raise AssertionError(f"Expected one of {any_needles!r} in reply {reply!r}")
    if expect.get("tool_called") and not tool_calls:
        raise AssertionError(f"Expected tool call, got none (reply={reply!r})")
    if expected_args := expect.get("tool_args_contains"):
        if not any(
            all(
                str(v).lower() in str(call.get(k, "")).lower()
                for k, v in expected_args.items()
            )
            for call in (tool_calls or [])
        ):
            raise AssertionError(
                f"Expected tool args matching {expected_args!r}, got {tool_calls!r}"
            )


def _step_text(step: Any) -> str:
    """Return concatenated text content from an interaction step, if any."""
    content = getattr(step, "content", None)
    if not isinstance(content, list):
        return ""
    return "".join(
        part.text for part in content if isinstance(getattr(part, "text", None), str)
    )


def _summarize_step(step: Any) -> dict[str, Any]:
    """Build a compact summary dict for an interaction step."""
    summary: dict[str, Any] = {"type": getattr(step, "type", type(step).__name__)}
    if hasattr(step, "signature"):
        summary["has_signature"] = bool(step.signature)
    if name := getattr(step, "name", None):
        summary["name"] = name
    return summary


def _step_matches(step: Any, spec: dict[str, Any]) -> bool:
    """Return whether a single interaction step matches a JSON history spec."""
    if getattr(step, "type", None) != spec["type"]:
        return False
    if "has_signature" in spec and (
        bool(getattr(step, "signature", None)) is not bool(spec["has_signature"])
    ):
        return False
    if "name" in spec and getattr(step, "name", None) != spec["name"]:
        return False
    if "contains" in spec and spec["contains"].lower() not in _step_text(step).lower():
        return False
    return True


def _check_history_expectations(
    hass: HomeAssistant,
    conv_id: str,
    expected_history: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Assert the ordered Interaction steps derived from the saved ChatLog."""
    from homeassistant.components.conversation.chat_log import DATA_CHAT_LOGS  # noqa: PLC0415 # pylint: disable=home-assistant-component-root-import
    from homeassistant.components.google_generative_ai_conversation.interactions import (  # noqa: PLC0415 # pylint: disable=home-assistant-component-root-import
        convert_chat_log_to_interactions_steps,
    )

    chat_log = hass.data.get(DATA_CHAT_LOGS, {}).get(conv_id)
    if chat_log is None:
        raise AssertionError(f"No ChatLog found for conversation_id={conv_id!r}")

    steps = convert_chat_log_to_interactions_steps(chat_log)
    summaries = [_summarize_step(step) for step in steps]

    step_idx = 0
    for spec_idx, spec in enumerate(expected_history):
        if step_idx < len(steps) and _step_matches(steps[step_idx], spec):
            step_idx += 1
            continue
        if spec.get("optional"):
            continue
        raise AssertionError(
            f"History mismatch at expected[{spec_idx}]={spec!r} "
            f"(actual step index {step_idx}); actual={summaries!r}"
        )

    if step_idx != len(steps):
        raise AssertionError(
            f"History had {len(steps) - step_idx} unexpected trailing step(s); "
            f"expected={expected_history!r}, actual={summaries!r}"
        )

    return summaries


async def _create_config_entry(
    hass: HomeAssistant,
    api_key: str,
    *,
    chat_model: str,
    tts_model: str,
    stt_model: str,
    ai_task_model: str,
    use_interactions_api: bool,
    enable_google_search: bool = False,
    llm_hass_api: list[str] | None = None,
) -> ConfigEntry:
    """Create and load an in-process Gemini config entry with subentries."""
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
                CONF_CHAT_MODEL: ai_task_model,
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


async def _wav_to_pcm_stream(
    wav_bytes: bytes, language: str
) -> tuple[stt.SpeechMetadata, AsyncIterator[bytes]]:
    """Resample WAV bytes to 16kHz mono 16-bit PCM for STT."""

    def _run_ffmpeg() -> subprocess.CompletedProcess[bytes]:
        return subprocess.run(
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
            timeout=30,
        )

    try:
        proc = await asyncio.to_thread(_run_ffmpeg)
    except subprocess.CalledProcessError as err:
        stderr = err.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed (rc={err.returncode}): {stderr}") from err
    frames = proc.stdout
    metadata = stt.SpeechMetadata(
        language=language,
        format=stt.AudioFormats.WAV,
        codec=stt.AudioCodecs.PCM,
        bit_rate=stt.AudioBitRates.BITRATE_16,
        sample_rate=stt.AudioSampleRates.SAMPLERATE_16000,
        channel=stt.AudioChannels.CHANNEL_MONO,
    )

    async def _gen() -> AsyncIterator[bytes]:
        for idx in range(0, len(frames), 4096):
            yield frames[idx : idx + 4096]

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
                ai_task_model=ai_task_model or args.model,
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


async def _run_conversation(
    api_key: str, args: argparse.Namespace, scenario: dict[str, Any]
) -> str:
    tool = _EchoWeatherTool() if scenario.get("llm_tool") else None

    async def _run(hass: HomeAssistant, entry: ConfigEntry) -> str:
        agent_id = _find_entity_id(hass, entry.entry_id, "conversation")
        conv_id: str | None = None
        replies: list[str] = []
        for turn in scenario["turns"]:
            res = await conversation.async_converse(
                hass,
                text=turn["prompt"],
                conversation_id=conv_id,
                context=Context(),
                agent_id=agent_id,
            )
            conv_id = res.conversation_id
            reply = res.response.speech["plain"]["speech"]
            if res.response.response_type.name == "ERROR":
                raise AssertionError(f"Conversation returned error response: {reply!r}")
            replies.append(reply)
            if expect := turn.get("expect"):
                _check_text_expectations(reply, expect, tool.calls if tool else None)
        history_summary: list[dict[str, Any]] | None = None
        if (
            not args.legacy
            and conv_id is not None
            and (expected_history := scenario.get("expect", {}).get("history"))
        ):
            history_summary = _check_history_expectations(
                hass, conv_id, expected_history
            )
        detail = f"conv_id={conv_id}, replies={replies!r}"
        if tool:
            detail += f", tool_calls={tool.calls!r}"
        if history_summary is not None:
            detail += f", history={history_summary!r}"
        return detail

    return await _with_hass(
        api_key,
        args,
        _run,
        enable_google_search=bool(scenario.get("enable_google_search")),
        llm_hass_api=[_E2E_LLM_API_ID] if tool else None,
        register_tool=tool,
    )


async def _run_ai_task_data(
    api_key: str, args: argparse.Namespace, scenario: dict[str, Any]
) -> str:
    schema_def = scenario.get("schema")
    structure = (
        probatio.Schema(
            {probatio.Required(k): _SCHEMA_TYPES[v] for k, v in schema_def.items()}
        )
        if schema_def
        else None
    )

    async def _run(hass: HomeAssistant, entry: ConfigEntry) -> str:
        entity_id = _find_entity_id(hass, entry.entry_id, "ai_task")
        result = await ai_task.async_generate_data(
            hass,
            task_name=scenario["name"],
            entity_id=entity_id,
            instructions=scenario["prompt"],
            structure=structure,
        )
        expect = scenario.get("expect", {})
        if json_keys := expect.get("json_keys"):
            if not isinstance(result.data, dict):
                raise AssertionError(f"Expected dict, got {result.data!r}")
            for key in json_keys:
                if key not in result.data:
                    raise AssertionError(f"Missing key {key!r} in {result.data!r}")
        if json_contains := expect.get("json_contains_ci"):
            if not isinstance(result.data, dict):
                raise AssertionError(f"Expected dict, got {result.data!r}")
            for key, expected in json_contains.items():
                actual = str(result.data.get(key, "")).lower()
                if str(expected).lower() not in actual:
                    raise AssertionError(f"Expected {expected!r} in {key}={actual!r}")
        return f"data={result.data!r}"

    return await _with_hass(api_key, args, _run, ai_task_model=args.model)


async def _run_ai_task_image(
    api_key: str, args: argparse.Namespace, scenario: dict[str, Any]
) -> str:
    async def _run(hass: HomeAssistant, entry: ConfigEntry) -> str:
        entity_id = _find_entity_id(hass, entry.entry_id, "ai_task")
        entity = hass.data[ai_task.DOMAIN].get_entity(entity_id)
        chat_log = conversation.ChatLog(hass, scenario["name"])
        chat_log.async_add_user_content(
            conversation.UserContent(content=scenario["prompt"])
        )
        # Call directly because media_source is not bootstrapped in-process.
        result = await entity._async_generate_image(
            ai_task.GenImageTask(
                name=scenario["name"],
                instructions=scenario["prompt"],
            ),
            chat_log,
        )
        expect = scenario.get("expect", {})
        if (prefix := expect.get("mime_prefix")) and not result.mime_type.startswith(
            prefix
        ):
            raise AssertionError(
                f"Expected mime starting with {prefix!r}, got {result.mime_type!r}"
            )
        if len(result.image_data) < expect.get("min_bytes", 1):
            raise AssertionError(f"Image too small: {len(result.image_data)} bytes")
        return (
            f"mime={result.mime_type}, bytes={len(result.image_data)}, "
            f"model={result.model}"
        )

    return await _with_hass(api_key, args, _run, ai_task_model=args.image_model)


async def _run_tts_and_stt(
    api_key: str, args: argparse.Namespace, scenario: dict[str, Any]
) -> str:
    stt_model = (
        args.transcribe_model if scenario.get("use_transcribe_model") else args.model
    )
    language = scenario.get("language", "en-US")

    async def _run(hass: HomeAssistant, entry: ConfigEntry) -> str:
        tts_entity = hass.data[tts.DOMAIN].get_entity(
            _find_entity_id(hass, entry.entry_id, "tts")
        )
        stt_entity = hass.data[stt.DOMAIN].get_entity(
            _find_entity_id(hass, entry.entry_id, "stt")
        )
        ext, audio_bytes = await tts_entity.async_get_tts_audio(
            scenario["text"], language, dict(tts_entity.default_options)
        )
        expect = scenario.get("expect", {})
        if (exp_ext := expect.get("tts_ext")) and ext != exp_ext:
            raise AssertionError(f"Expected TTS ext {exp_ext!r}, got {ext!r}")
        if len(audio_bytes) < expect.get("tts_min_bytes", 1):
            raise AssertionError(f"TTS audio too small: {len(audio_bytes)} bytes")

        metadata, stream = await _wav_to_pcm_stream(audio_bytes, language)
        speech_result = await stt_entity.async_process_audio_stream(metadata, stream)
        if (
            speech_result.result != stt.SpeechResultState.SUCCESS
            or not speech_result.text
        ):
            raise AssertionError(f"STT failed: {speech_result!r}")
        lower = speech_result.text.lower()
        for needle in expect.get("transcript_contains_all", []):
            if needle.lower() not in lower:
                raise AssertionError(
                    f"Expected {needle!r} in transcript {speech_result.text!r}"
                )
        return (
            f"tts=({ext}, {len(audio_bytes)} bytes), "
            f"stt_model={stt_model}, text={speech_result.text!r}"
        )

    return await _with_hass(api_key, args, _run, stt_model=stt_model)


_MODE_RUNNERS: dict[
    str, Callable[[str, argparse.Namespace, dict[str, Any]], Awaitable[str]]
] = {
    "conversation": _run_conversation,
    "ai_task_data": _run_ai_task_data,
    "ai_task_image": _run_ai_task_image,
    "tts_and_stt": _run_tts_and_stt,
}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run JSON-defined live E2E scenarios for Gemini Interactions API."
    )
    parser.add_argument(
        "--scenarios-file",
        type=Path,
        default=DEFAULT_SCENARIOS_FILE,
        help="Path to the JSON scenarios file.",
    )
    parser.add_argument("--list", action="store_true", help="List scenarios and exit.")
    parser.add_argument(
        "--scenario",
        action="append",
        help="Scenario name(s) to run (defaults to scenarios with default=true).",
    )
    parser.add_argument("--all", action="store_true", help="Run all scenarios.")
    parser.add_argument("--model", default=RECOMMENDED_CHAT_MODEL)
    parser.add_argument("--tts-model", default=RECOMMENDED_TTS_MODEL)
    parser.add_argument("--image-model", default=RECOMMENDED_IMAGE_MODEL)
    parser.add_argument("--transcribe-model", default=DEFAULT_TRANSCRIBE_MODEL)
    parser.add_argument(
        "--legacy",
        action="store_true",
        help="Run with use_interactions_api=False for comparison.",
    )
    parser.add_argument("--json", action="store_true", help="Emit results as JSON.")
    return parser.parse_args(argv)


async def _async_main(args: argparse.Namespace) -> int:
    scenarios = load_scenarios(args.scenarios_file)
    by_name: dict[str, dict[str, Any]] = {}
    for scenario in scenarios:
        name = scenario["name"]
        if name in by_name:
            sys.stderr.write(f"Duplicate scenario name: {name!r}\n")
            return 2
        by_name[name] = scenario

    if args.list:
        for scenario in scenarios:
            tag = "default" if scenario.get("default", True) else "opt-in"
            sys.stdout.write(
                f"{scenario['name']} [{scenario['mode']}, {tag}] - {scenario.get('description', '')}\n"
            )
        return 0

    if args.scenario:
        unknown = [name for name in args.scenario if name not in by_name]
        if unknown:
            sys.stderr.write(f"Unknown scenario(s): {', '.join(unknown)}\n")
            return 2
        selected = [by_name[name] for name in args.scenario]
    elif args.all:
        selected = scenarios
    else:
        selected = [s for s in scenarios if s.get("default", True)]

    if not selected:
        sys.stderr.write("No scenarios selected.\n")
        return 2

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        sys.stderr.write(
            "GEMINI_API_KEY is not set. Export it in your environment to run live scenarios.\n"
        )
        return 2

    results: list[ScenarioResult] = []
    for scenario in selected:
        start = time.monotonic()
        try:
            detail = await _MODE_RUNNERS[scenario["mode"]](api_key, args, scenario)
            results.append(
                ScenarioResult(
                    name=scenario["name"],
                    passed=True,
                    duration_s=round(time.monotonic() - start, 2),
                    detail=detail,
                )
            )
        except Exception as err:  # noqa: BLE001
            results.append(
                ScenarioResult(
                    name=scenario["name"],
                    passed=False,
                    duration_s=round(time.monotonic() - start, 2),
                    detail=f"{type(err).__name__}: {err}",
                )
            )

    if args.json:
        sys.stdout.write(json.dumps([asdict(r) for r in results], indent=2) + "\n")
    else:
        for res in results:
            status = "PASS" if res.passed else "FAIL"
            sys.stdout.write(
                f"[{status}] {res.name} ({res.duration_s:.2f}s): {res.detail}\n"
            )

    return 0 if all(r.passed for r in results) else 1


def main(argv: list[str] | None = None) -> int:
    """Entry point for CLI execution."""
    return asyncio.run(_async_main(_parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
