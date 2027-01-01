"""Decisions API support for the Google Generative AI Conversation integration."""

from collections.abc import Mapping, Sequence
import json
import mimetypes
from pathlib import Path
from typing import Any, cast

from google.genai import Client, decisions, interactions
from google.genai._gaos.errors import GenAiError
from google.genai._interactions_errors import APIError as InteractionsAPIError
from google.genai.errors import APIError

from homeassistant.components import camera, image
from homeassistant.core import HomeAssistant, split_entity_id
from homeassistant.exceptions import HomeAssistantError, ServiceValidationError

from .const import DOMAIN
from .interactions import _read_and_format_attachment, format_image_content

MIN_CHOICES = 2
MAX_CHOICES = 255
MIN_SCORE_LEVELS = 2
MAX_SCORE_LEVELS = 255

ENTITY_INCLUDE_PARTS = (
    "state",
    "attributes",
    "last_changed",
    "last_updated",
    "image",
)
_NOISY_ATTRIBUTES = frozenset(
    {
        "access_token",
        "entity_picture",
        "entity_picture_local",
        "icon",
        "supported_features",
    }
)


def _format_noul_question(
    question_id: str, spec: Mapping[str, Any], instructions: str
) -> decisions.NoulQuestionParam:
    """Format a boolean (noul) decision question."""
    question: decisions.NoulQuestionParam = {
        "type": "noul",
        "instructions": instructions,
    }
    if (criteria := spec.get("criteria")) is not None:
        if not isinstance(criteria, Mapping):
            raise ServiceValidationError(
                translation_domain=DOMAIN,
                translation_key="invalid_decision_question",
                translation_placeholders={
                    "question_id": question_id,
                    "reason": "noul criteria must be a mapping",
                },
            )
        noul_criteria: decisions.NoulCriteriaParam = {}
        if "true_description" in criteria:
            noul_criteria["true_description"] = str(criteria["true_description"])
        if "false_description" in criteria:
            noul_criteria["false_description"] = str(criteria["false_description"])
        if noul_criteria:
            question["criteria"] = noul_criteria
    return question


def _format_choice_question(
    question_id: str, spec: Mapping[str, Any], instructions: str
) -> decisions.ChoiceQuestionParam:
    """Format a multiple-choice decision question."""
    criteria = spec.get("criteria")
    if (
        not isinstance(criteria, Mapping)
        or not MIN_CHOICES <= len(criteria) <= MAX_CHOICES
    ):
        raise ServiceValidationError(
            translation_domain=DOMAIN,
            translation_key="invalid_decision_question",
            translation_placeholders={
                "question_id": question_id,
                "reason": (
                    f"choice criteria must be a mapping with "
                    f"{MIN_CHOICES}-{MAX_CHOICES} options"
                ),
            },
        )
    return {
        "type": "choice",
        "instructions": instructions,
        "criteria": {str(key): str(desc) for key, desc in criteria.items()},
    }


def _format_score_question(
    question_id: str, spec: Mapping[str, Any], instructions: str
) -> decisions.ScoreQuestionParam:
    """Format a rubric score decision question."""
    criteria = spec.get("criteria")
    if (
        not isinstance(criteria, Sequence)
        or isinstance(criteria, (str, bytes))
        or not MIN_SCORE_LEVELS <= len(criteria) <= MAX_SCORE_LEVELS
    ):
        raise ServiceValidationError(
            translation_domain=DOMAIN,
            translation_key="invalid_decision_question",
            translation_placeholders={
                "question_id": question_id,
                "reason": (
                    f"score criteria must be a list of "
                    f"{MIN_SCORE_LEVELS}-{MAX_SCORE_LEVELS} rubric descriptions"
                ),
            },
        )
    return {
        "type": "score",
        "instructions": instructions,
        "criteria": [str(item) for item in criteria],
    }


def format_decision_questions(
    raw_questions: Mapping[str, Any],
) -> dict[str, decisions.QuestionParam]:
    """Validate and convert raw question definitions to SDK QuestionParam dicts."""
    if not raw_questions:
        raise ServiceValidationError(
            translation_domain=DOMAIN,
            translation_key="invalid_decision_questions",
        )

    formatted: dict[str, decisions.QuestionParam] = {}
    for question_id, spec in raw_questions.items():
        if not isinstance(spec, Mapping):
            raise ServiceValidationError(
                translation_domain=DOMAIN,
                translation_key="invalid_decision_question",
                translation_placeholders={
                    "question_id": question_id,
                    "reason": "question definition must be a mapping",
                },
            )
        instructions = spec.get("instructions")
        if not isinstance(instructions, str) or not instructions.strip():
            raise ServiceValidationError(
                translation_domain=DOMAIN,
                translation_key="invalid_decision_question",
                translation_placeholders={
                    "question_id": question_id,
                    "reason": "instructions must be a non-empty string",
                },
            )
        question_type = spec.get("type")
        match question_type:
            case "noul":
                formatted[question_id] = _format_noul_question(
                    question_id, spec, instructions
                )
            case "choice":
                formatted[question_id] = _format_choice_question(
                    question_id, spec, instructions
                )
            case "score":
                formatted[question_id] = _format_score_question(
                    question_id, spec, instructions
                )
            case _:
                raise ServiceValidationError(
                    translation_domain=DOMAIN,
                    translation_key="invalid_decision_question",
                    translation_placeholders={
                        "question_id": question_id,
                        "reason": (
                            f"unsupported type {question_type!r}; "
                            "expected 'noul', 'choice', or 'score'"
                        ),
                    },
                )

    return formatted


def format_decision_response(
    response: decisions.CreateDecisionResponse,
) -> dict[str, Any]:
    """Serialize a CreateDecisionResponse into a plain Home Assistant dict."""
    answers: dict[str, Any] = {}
    for question_id, answer in (response.answers or {}).items():
        if isinstance(answer, decisions.NoulAnswer):
            answers[question_id] = {
                "type": "noul",
                "noul": answer.noul,
                "confidence": answer.confidence,
            }
        elif isinstance(answer, decisions.ChoiceAnswer):
            answers[question_id] = {
                "type": "choice",
                "choice": answer.choice,
                "confidence": answer.confidence,
                "probabilities": dict(answer.probabilities or {}),
            }
        elif isinstance(answer, decisions.ScoreAnswer):
            answers[question_id] = {
                "type": "score",
                "score": answer.score,
                "confidence": answer.confidence,
                "probabilities": dict(answer.probabilities or {}),
                "legend": dict(answer.legend or {}),
            }

    result: dict[str, Any] = {"answers": answers}
    if response.usage is not None:
        result["usage"] = {
            "input_tokens": response.usage.total_input_tokens or 0,
            "cached_input_tokens": response.usage.total_cached_tokens or 0,
            "output_tokens": response.usage.total_output_tokens or 0,
        }
    return result


def _read_and_format_attachments(
    filenames: Sequence[str],
) -> list[decisions.DecisionInputContent]:
    """Read and format multiple attachment files in an executor thread."""
    parts: list[decisions.DecisionInputContent] = []
    for filename in filenames:
        path = Path(filename)
        mime_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        part = _read_and_format_attachment(path, mime_type)
        parts.append(cast(decisions.DecisionInputContent, part))
    return parts


async def _format_single_entity_parts(
    hass: HomeAssistant,
    entity_spec: str | Mapping[str, Any],
) -> list[decisions.DecisionInputContent]:
    """Serialize one entity specification into Decisions API input parts."""
    if isinstance(entity_spec, str):
        entity_id = entity_spec
        domain = split_entity_id(entity_id)[0]
        include: set[str] = {"image"} if domain in ("camera", "image") else {"state"}
        attr_filter: list[str] | None = None
    else:
        entity_id = entity_spec["entity_id"]
        domain = split_entity_id(entity_id)[0]
        attr_filter = entity_spec.get("attributes")
        raw_include = entity_spec.get("include")
        if raw_include is not None:
            include = set(raw_include)
        elif attr_filter is not None:
            include = {"attributes"}
        else:
            include = {"image"} if domain in ("camera", "image") else {"state"}
        if attr_filter is not None:
            include.add("attributes")

    state = hass.states.get(entity_id)
    if state is None:
        raise HomeAssistantError(
            translation_domain=DOMAIN,
            translation_key="entity_not_found",
            translation_placeholders={"entity_id": entity_id},
        )

    parts: list[decisions.DecisionInputContent] = []
    if "image" in include:
        img: camera.Image | image.Image
        if domain == "camera":
            img = await camera.async_get_image(hass, entity_id)
        elif domain == "image":
            img = await image.async_get_image(hass, entity_id)
        else:
            raise ServiceValidationError(
                translation_domain=DOMAIN,
                translation_key="invalid_entity_part",
                translation_placeholders={
                    "entity_id": entity_id,
                    "part": "image",
                },
            )
        parts.append(
            cast(
                decisions.DecisionInputContent,
                format_image_content(data=img.content, mime_type=img.content_type),
            )
        )

    text_parts = include - {"image"}
    if text_parts:
        payload: dict[str, Any] = {"entity_id": entity_id}
        if (friendly_name := state.attributes.get("friendly_name")) is not None:
            payload["name"] = friendly_name
        if "state" in text_parts:
            payload["state"] = state.state
            if (unit := state.attributes.get("unit_of_measurement")) is not None:
                payload["unit"] = unit
        if "last_changed" in text_parts:
            payload["last_changed"] = state.last_changed.isoformat()
        if "last_updated" in text_parts:
            payload["last_updated"] = state.last_updated.isoformat()
        if "attributes" in text_parts:
            if attr_filter is not None:
                payload["attributes"] = {
                    key: state.attributes[key]
                    for key in attr_filter
                    if key in state.attributes
                }
            else:
                payload["attributes"] = {
                    key: value
                    for key, value in state.attributes.items()
                    if key not in _NOISY_ATTRIBUTES
                }
        parts.append(interactions.TextContent(text=json.dumps(payload, default=str)))

    return parts


async def async_decide(
    hass: HomeAssistant,
    client: Client,
    *,
    model: str,
    input_text: str,
    questions: Mapping[str, Any],
    filenames: Sequence[str] | None = None,
    entities: Sequence[str | Mapping[str, Any]] | None = None,
) -> decisions.CreateDecisionResponse:
    """Call the Gemini Decisions API with optional local files and entity inputs."""
    formatted_questions = format_decision_questions(questions)

    input_payload: str | list[decisions.DecisionInputContent]
    if filenames or entities:
        parts: list[decisions.DecisionInputContent] = []
        if filenames:
            for filename in filenames:
                if not hass.config.is_allowed_path(filename):
                    raise HomeAssistantError(
                        translation_domain=DOMAIN,
                        translation_key="file_not_allowed",
                        translation_placeholders={"filename": filename},
                    )
            parts.extend(
                await hass.async_add_executor_job(
                    _read_and_format_attachments, filenames
                )
            )
        if entities:
            for entity_spec in entities:
                parts.extend(await _format_single_entity_parts(hass, entity_spec))
        if input_text:
            parts.append(interactions.TextContent(text=input_text))
        input_payload = parts
    else:
        input_payload = input_text

    try:
        response: decisions.CreateDecisionResponse = await client.aio.decisions.create(
            model=model,
            input=input_payload,
            questions=formatted_questions,
        )
    except (APIError, InteractionsAPIError, GenAiError, ValueError) as err:
        raise HomeAssistantError(
            translation_domain=DOMAIN,
            translation_key="decision_api_error",
        ) from err

    if response.prompt_feedback and response.prompt_feedback.block_reason:
        raise HomeAssistantError(
            translation_domain=DOMAIN,
            translation_key="decision_blocked",
            translation_placeholders={
                "reason": str(response.prompt_feedback.block_reason)
            },
        )

    return response
