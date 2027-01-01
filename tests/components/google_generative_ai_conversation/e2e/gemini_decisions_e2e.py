"""Run declarative JSON E2E scenarios for Gemini Decisions API in-process.

Usage:
    GEMINI_API_KEY=... uv run --no-sync python3 tests/components/google_generative_ai_conversation/e2e/gemini_decisions_e2e.py
    GEMINI_API_KEY=... uv run --no-sync python3 tests/components/google_generative_ai_conversation/e2e/gemini_decisions_e2e.py --scenario decide_choice
    uv run --no-sync python3 tests/components/google_generative_ai_conversation/e2e/gemini_decisions_e2e.py --list
"""

import argparse
import asyncio
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import time
from typing import Any
import zlib

from homeassistant import auth, bootstrap, config_entries, loader
from homeassistant.components.google_generative_ai_conversation.const import (  # pylint: disable=home-assistant-component-root-import
    CONF_DECISION_MODEL,
    DOMAIN,
    RECOMMENDED_DECISION_MODEL,
    SERVICE_DECIDE,
)
from homeassistant.const import CONF_API_KEY
from homeassistant.core import HomeAssistant
from homeassistant.setup import async_setup_component

DEFAULT_SCENARIOS_FILE = Path(__file__).with_name("gemini_decisions_e2e_scenarios.json")


@dataclass(slots=True)
class ScenarioResult:
    """Outcome of a single live E2E scenario."""

    name: str
    passed: bool
    duration_s: float
    detail: str


def _make_solid_png(width: int, height: int, rgb: tuple[int, int, int]) -> bytes:
    """Create a valid solid-color RGB PNG image without external deps."""

    def chunk(chunk_type: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)

    raw_rows = b"".join(b"\x00" + bytes(rgb) * width for _ in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw_rows))
        + chunk(b"IEND", b"")
    )


def _check_answer_expectations(
    question_id: str,
    answer: dict[str, Any],
    expect: dict[str, Any],
) -> None:
    """Assert expectations for a single serialized decision answer."""
    expected_type = expect.get("type")
    if expected_type and answer.get("type") != expected_type:
        raise AssertionError(
            f"{question_id}: expected type {expected_type!r}, got {answer.get('type')!r}"
        )

    if "min_noul" in expect and answer.get("noul", -1.0) < expect["min_noul"]:
        raise AssertionError(
            f"{question_id}: noul {answer.get('noul')} < {expect['min_noul']}"
        )
    if "max_noul" in expect and answer.get("noul", 2.0) > expect["max_noul"]:
        raise AssertionError(
            f"{question_id}: noul {answer.get('noul')} > {expect['max_noul']}"
        )
    if (
        "min_confidence" in expect
        and answer.get("confidence", -1.0) < expect["min_confidence"]
    ):
        raise AssertionError(
            f"{question_id}: confidence {answer.get('confidence')} < {expect['min_confidence']}"
        )
    if "choice_equals" in expect and answer.get("choice") != expect["choice_equals"]:
        raise AssertionError(
            f"{question_id}: expected choice {expect['choice_equals']!r}, "
            f"got {answer.get('choice')!r}"
        )
    if "choice_in" in expect and answer.get("choice") not in expect["choice_in"]:
        raise AssertionError(
            f"{question_id}: expected choice in {expect['choice_in']!r}, "
            f"got {answer.get('choice')!r}"
        )
    if "min_score" in expect and answer.get("score", -1.0) < expect["min_score"]:
        raise AssertionError(
            f"{question_id}: score {answer.get('score')} < {expect['min_score']}"
        )
    if "max_score" in expect and answer.get("score", 999.0) > expect["max_score"]:
        raise AssertionError(
            f"{question_id}: score {answer.get('score')} > {expect['max_score']}"
        )
    if expect.get("has_probabilities") and not answer.get("probabilities"):
        raise AssertionError(f"{question_id}: expected non-empty probabilities")
    if expect.get("has_legend") and not answer.get("legend"):
        raise AssertionError(f"{question_id}: expected non-empty legend")


def _check_expectations(result: dict[str, Any], expect: dict[str, Any]) -> None:
    """Assert scenario-level expectations on the decide service response."""
    if expect.get("usage_has_input_tokens"):
        usage = result.get("usage")
        if not isinstance(usage, dict) or (usage.get("input_tokens") or 0) <= 0:
            raise AssertionError(f"Expected usage.input_tokens > 0, got {usage!r}")

    answers = result.get("answers")
    if not isinstance(answers, dict):
        raise TypeError(f"Expected answers dict, got {answers!r}")

    for question_id, q_expect in (expect.get("answers") or {}).items():
        if question_id not in answers:
            raise AssertionError(
                f"Missing answer {question_id!r}; got {list(answers.keys())}"
            )
        _check_answer_expectations(question_id, answers[question_id], q_expect)


async def _run_scenario(
    hass: HomeAssistant,
    entry_id: str,
    tmpdir: Path,
    scenario: dict[str, Any],
    model: str,
) -> ScenarioResult:
    """Execute one declarative decision scenario against Home Assistant."""
    name = scenario["name"]
    start = time.monotonic()
    try:
        service_data: dict[str, Any] = {
            "config_entry": entry_id,
            CONF_DECISION_MODEL: scenario.get("model", model),
            "input": scenario["input"],
            "questions": scenario["questions"],
        }
        if "image_rgb" in scenario:
            rgb_list = scenario["image_rgb"]
            img_path = tmpdir / f"{name}.png"
            img_path.write_bytes(
                _make_solid_png(64, 64, (rgb_list[0], rgb_list[1], rgb_list[2]))
            )
            service_data["filename"] = [str(img_path)]

        response = await hass.services.async_call(
            DOMAIN,
            SERVICE_DECIDE,
            service_data,
            blocking=True,
            return_response=True,
        )
        if not isinstance(response, dict):
            return ScenarioResult(
                name=name,
                passed=False,
                duration_s=round(time.monotonic() - start, 2),
                detail=f"TypeError: Expected dict response, got {type(response)}",
            )

        _check_expectations(response, scenario.get("expect") or {})
        detail = json.dumps(response.get("answers", {}), sort_keys=True)
        return ScenarioResult(
            name=name,
            passed=True,
            duration_s=round(time.monotonic() - start, 2),
            detail=detail,
        )
    except Exception as err:  # noqa: BLE001
        return ScenarioResult(
            name=name,
            passed=False,
            duration_s=round(time.monotonic() - start, 2),
            detail=f"{type(err).__name__}: {err}",
        )


async def _async_run(
    scenarios: list[dict[str, Any]],
    api_key: str,
    model: str,
) -> list[ScenarioResult]:
    """Boot a minimal in-process Home Assistant instance and run scenarios."""
    with tempfile.TemporaryDirectory(prefix="ha_gemini_decisions_e2e_") as tmpdir:
        tmp_path = Path(tmpdir)
        hass = HomeAssistant(tmpdir)
        hass.config.allowlist_external_dirs.add(tmpdir)
        hass.config_entries = config_entries.ConfigEntries(hass, {})
        loader.async_setup(hass)
        try:
            await bootstrap.async_load_base_functionality(hass)
            hass.auth = await auth.auth_manager_from_config(
                hass, [{"type": "homeassistant"}], []
            )
            await async_setup_component(hass, "homeassistant", {})

            entry = config_entries.ConfigEntry(
                version=2,
                minor_version=5,
                domain=DOMAIN,
                title="E2E Decisions",
                data={CONF_API_KEY: api_key},
                options={},
                discovery_keys={},
                source=config_entries.SOURCE_USER,
                unique_id=None,
                subentries_data=(),
            )
            await hass.config_entries.async_add(entry)
            await hass.async_block_till_done()

            return [
                await _run_scenario(hass, entry.entry_id, tmp_path, scenario, model)
                for scenario in scenarios
            ]
        finally:
            await hass.async_stop()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run live Gemini Decisions API E2E scenarios in-process."
    )
    parser.add_argument(
        "--scenarios-file",
        type=Path,
        default=DEFAULT_SCENARIOS_FILE,
        help="Path to the JSON scenarios file.",
    )
    parser.add_argument(
        "--scenario",
        action="append",
        dest="scenarios",
        help="Run only the named scenario (repeatable).",
    )
    parser.add_argument(
        "--model",
        default=RECOMMENDED_DECISION_MODEL,
        help=f"Decision model to use (default: {RECOMMENDED_DECISION_MODEL}).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available scenarios and exit.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit results as JSON.",
    )
    return parser.parse_args()


def main() -> int:
    """CLI entrypoint."""
    args = _parse_args()
    data = json.loads(args.scenarios_file.read_text(encoding="utf-8"))
    all_scenarios: list[dict[str, Any]] = data["scenarios"]

    if args.list:
        for scenario in all_scenarios:
            sys.stdout.write(f"{scenario['name']}: {scenario.get('description', '')}\n")
        return 0

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        sys.stderr.write("Error: GEMINI_API_KEY environment variable is required.\n")
        return 2

    if args.scenarios:
        known = {s["name"]: s for s in all_scenarios}
        missing = [name for name in args.scenarios if name not in known]
        if missing:
            sys.stderr.write(f"Error: unknown scenario(s): {', '.join(missing)}\n")
            return 2
        selected = [known[name] for name in args.scenarios]
    else:
        selected = [s for s in all_scenarios if s.get("default", True)]

    results = asyncio.run(_async_run(selected, api_key, args.model))

    if args.as_json:
        sys.stdout.write(json.dumps([asdict(r) for r in results], indent=2) + "\n")
    else:
        for result in results:
            status = "PASS" if result.passed else "FAIL"
            sys.stdout.write(
                f"[{status}] {result.name} ({result.duration_s:.2f}s) {result.detail}\n"
            )

    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
