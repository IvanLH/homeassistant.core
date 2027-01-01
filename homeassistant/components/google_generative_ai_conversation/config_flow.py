"""Config flow for Google Generative AI Conversation integration."""

from collections.abc import Mapping
from functools import partial
import logging
from typing import Any, cast, override

import aiohttp
from google import genai
from google.genai import types
from google.genai.errors import APIError, ClientError
import probatio

from homeassistant import data_entry_flow
from homeassistant.config_entries import (
    SOURCE_REAUTH,
    ConfigEntryState,
    ConfigFlow,
    ConfigFlowResult,
    ConfigSubentryFlow,
    SubentryFlowResult,
)
from homeassistant.const import CONF_API_KEY, CONF_LLM_HASS_API, CONF_NAME, CONF_PROMPT
from homeassistant.core import HomeAssistant, callback, split_entity_id
from homeassistant.helpers import llm
from homeassistant.helpers.field_visibility import ConditionOperator, FieldCondition
from homeassistant.helpers.selector import (
    EntitySelector,
    EntitySelectorConfig,
    NumberSelector,
    NumberSelectorConfig,
    NumberSelectorMode,
    SelectOptionDict,
    SelectSelector,
    SelectSelectorConfig,
    SelectSelectorMode,
    TemplateSelector,
    TextSelector,
    TextSelectorConfig,
)

from . import GoogleGenerativeAIConfigEntry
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
    CONF_RECOMMENDED,
    CONF_REFRESH_INTERVAL,
    CONF_SEXUAL_BLOCK_THRESHOLD,
    CONF_TEMPERATURE,
    CONF_THINKING_BUDGET,
    CONF_THINKING_LEVEL,
    CONF_TOP_K,
    CONF_TOP_P,
    CONF_USE_GOOGLE_SEARCH_TOOL,
    CONF_USE_INTERACTIONS_API,
    CONF_VOICE,
    CONF_WATCHED_ENTITIES,
    DEFAULT_AI_TASK_NAME,
    DEFAULT_CONVERSATION_NAME,
    DEFAULT_DECISION_NAME,
    DEFAULT_LIVE_NAME,
    DEFAULT_STT_NAME,
    DEFAULT_STT_PROMPT,
    DEFAULT_TITLE,
    DEFAULT_TTS_NAME,
    DOMAIN,
    RECOMMENDED_AI_TASK_OPTIONS,
    RECOMMENDED_CHAT_MODEL,
    RECOMMENDED_CONVERSATION_OPTIONS,
    RECOMMENDED_DECISION_MODEL,
    RECOMMENDED_HARM_BLOCK_THRESHOLD,
    RECOMMENDED_LIVE_OPTIONS,
    RECOMMENDED_MAX_TOKENS,
    RECOMMENDED_STT_MODEL,
    RECOMMENDED_STT_OPTIONS,
    RECOMMENDED_TEMPERATURE,
    RECOMMENDED_THINKING_BUDGET,
    RECOMMENDED_THINKING_LEVEL,
    RECOMMENDED_TOP_K,
    RECOMMENDED_TOP_P,
    RECOMMENDED_TTS_MODEL,
    RECOMMENDED_TTS_OPTIONS,
    RECOMMENDED_USE_GOOGLE_SEARCH_TOOL,
    RECOMMENDED_USE_INTERACTIONS_API,
    RECOMMENDED_VOICE,
    TIMEOUT_MILLIS,
    VOICES,
)
from .decisions import _NOISY_ATTRIBUTES, ENTITY_INCLUDE_PARTS

_LOGGER = logging.getLogger(__name__)

STEP_API_DATA_SCHEMA = probatio.Schema(
    {
        probatio.Required(probatio.Secret(CONF_API_KEY)): str,
    }
)


async def validate_input(hass: HomeAssistant, data: dict[str, Any]) -> None:
    """Validate the user input allows us to connect.

    Data has the keys from STEP_USER_DATA_SCHEMA with values provided by the user.
    """
    client = await hass.async_add_executor_job(
        partial(
            genai.Client,
            api_key=data[CONF_API_KEY],
            http_options=types.HttpOptions(api_version="v1beta"),
        )
    )
    try:
        await client.aio.models.list(
            config={
                "http_options": {
                    "timeout": TIMEOUT_MILLIS,
                },
                "query_base": True,
            }
        )
    finally:
        await client.aio.aclose()


class GoogleGenerativeAIConfigFlow(ConfigFlow, domain=DOMAIN):
    """Handle a config flow for Google Generative AI Conversation."""

    VERSION = 2
    MINOR_VERSION = 5

    async def async_step_api(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle the initial step."""
        errors: dict[str, str] = {}
        if user_input is not None:
            self._async_abort_entries_match(user_input)
            try:
                await validate_input(self.hass, user_input)
            except (APIError, TimeoutError, aiohttp.ClientError) as err:
                if isinstance(err, ClientError) and "API_KEY_INVALID" in str(err):
                    errors["base"] = "invalid_auth"
                else:
                    errors["base"] = "cannot_connect"
            except Exception:
                _LOGGER.exception("Unexpected exception")
                errors["base"] = "unknown"
            else:
                if self.source == SOURCE_REAUTH:
                    entry = self._get_reauth_entry()
                    if entry.update_listeners:
                        return self.async_update_and_abort(entry, data=user_input)
                    return self.async_update_reload_and_abort(entry, data=user_input)
                return self.async_create_entry(
                    title=DEFAULT_TITLE,
                    data=user_input,
                    subentries=[
                        {
                            "subentry_type": "conversation",
                            "data": RECOMMENDED_CONVERSATION_OPTIONS,
                            "title": DEFAULT_CONVERSATION_NAME,
                            "unique_id": None,
                        },
                        {
                            "subentry_type": "tts",
                            "data": RECOMMENDED_TTS_OPTIONS,
                            "title": DEFAULT_TTS_NAME,
                            "unique_id": None,
                        },
                        {
                            "subentry_type": "ai_task_data",
                            "data": RECOMMENDED_AI_TASK_OPTIONS,
                            "title": DEFAULT_AI_TASK_NAME,
                            "unique_id": None,
                        },
                        {
                            "subentry_type": "stt",
                            "data": RECOMMENDED_STT_OPTIONS,
                            "title": DEFAULT_STT_NAME,
                            "unique_id": None,
                        },
                        {
                            "subentry_type": "live",
                            "data": RECOMMENDED_LIVE_OPTIONS,
                            "title": DEFAULT_LIVE_NAME,
                            "unique_id": None,
                        },
                    ],
                )
        return self.async_show_form(
            step_id="api",
            data_schema=STEP_API_DATA_SCHEMA,
            description_placeholders={
                "api_key_url": "https://aistudio.google.com/app/apikey"
            },
            errors=errors,
        )

    @override
    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle the initial step."""
        return await self.async_step_api()

    async def async_step_reauth(
        self, entry_data: Mapping[str, Any]
    ) -> ConfigFlowResult:
        """Handle configuration by re-auth."""
        return await self.async_step_reauth_confirm()

    async def async_step_reauth_confirm(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Dialog that informs the user that reauth is required."""
        if user_input is not None:
            return await self.async_step_api()

        reauth_entry = self._get_reauth_entry()
        return self.async_show_form(
            step_id="reauth_confirm",
            description_placeholders={
                "name": reauth_entry.title,
                "api_key": reauth_entry.data.get(CONF_API_KEY, ""),
            },
        )

    @classmethod
    @callback
    @override
    def async_get_supported_subentry_types(
        cls, config_entry: GoogleGenerativeAIConfigEntry
    ) -> dict[str, type[ConfigSubentryFlow]]:
        """Return subentries supported by this integration."""
        return {
            "conversation": LLMSubentryFlowHandler,
            "stt": LLMSubentryFlowHandler,
            "tts": LLMSubentryFlowHandler,
            "ai_task_data": LLMSubentryFlowHandler,
            "live": LLMSubentryFlowHandler,
            "decision": DecisionSubentryFlowHandler,
        }


class LLMSubentryFlowHandler(ConfigSubentryFlow):
    """Flow for managing conversation subentries."""

    @property
    def _genai_client(self) -> genai.Client:
        """Return the Google Generative AI client."""
        return cast(genai.Client, self._get_entry().runtime_data)

    @property
    def _is_new(self) -> bool:
        """Return if this is a new subentry."""
        return self.source == "user"

    async def async_step_set_options(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Set conversation options."""
        # abort if entry is not loaded
        if self._get_entry().state is not ConfigEntryState.LOADED:
            return self.async_abort(reason="entry_not_loaded")

        errors: dict[str, str] = {}

        if user_input is None:
            if self._is_new:
                options: dict[str, Any]
                if self._subentry_type == "tts":
                    options = RECOMMENDED_TTS_OPTIONS.copy()
                elif self._subentry_type == "ai_task_data":
                    options = RECOMMENDED_AI_TASK_OPTIONS.copy()
                elif self._subentry_type == "stt":
                    options = RECOMMENDED_STT_OPTIONS.copy()
                elif self._subentry_type == "live":
                    options = RECOMMENDED_LIVE_OPTIONS.copy()
                else:
                    options = RECOMMENDED_CONVERSATION_OPTIONS.copy()
            else:
                # If this is a reconfiguration, we need to copy the existing options
                # so that we can show the current values in the form.
                options = self._get_reconfigure_subentry().data.copy()
        else:
            if user_input.get(CONF_LLM_HASS_API) is None:
                user_input.pop(CONF_LLM_HASS_API, None)
            # Don't allow to save options that enable the
            # Google Search tool with an Assist API
            if not (
                user_input.get(CONF_LLM_HASS_API)
                and user_input.get(CONF_USE_GOOGLE_SEARCH_TOOL, False) is True
            ):
                if self._is_new:
                    return self.async_create_entry(
                        title=user_input.pop(CONF_NAME),
                        data=user_input,
                    )

                return self.async_update_and_abort(
                    self._get_entry(),
                    self._get_reconfigure_subentry(),
                    data=user_input,
                )
            errors[CONF_USE_GOOGLE_SEARCH_TOOL] = "invalid_google_search_option"

            options = user_input

        schema = await google_generative_ai_config_option_schema(
            self.hass, self._is_new, self._subentry_type, options, self._genai_client
        )
        return self.async_show_form(
            step_id="set_options", data_schema=probatio.Schema(schema), errors=errors
        )

    async_step_reconfigure = async_step_set_options
    async_step_user = async_step_set_options


async def google_generative_ai_config_option_schema(
    hass: HomeAssistant,
    is_new: bool,
    subentry_type: str,
    options: Mapping[str, Any],
    genai_client: genai.Client,
) -> dict:
    """Return a schema for Google Generative AI completion options."""
    hass_apis: list[SelectOptionDict] = [
        SelectOptionDict(
            label=api.name,
            value=api.id,
        )
        for api in llm.async_get_apis(hass)
    ]
    if suggested_llm_apis := options.get(CONF_LLM_HASS_API):
        if isinstance(suggested_llm_apis, str):
            suggested_llm_apis = [suggested_llm_apis]
        known_apis = {api.id for api in llm.async_get_apis(hass)}
        suggested_llm_apis = [api for api in suggested_llm_apis if api in known_apis]

    if is_new:
        if CONF_NAME in options:
            default_name = options[CONF_NAME]
        elif subentry_type == "tts":
            default_name = DEFAULT_TTS_NAME
        elif subentry_type == "ai_task_data":
            default_name = DEFAULT_AI_TASK_NAME
        elif subentry_type == "stt":
            default_name = DEFAULT_STT_NAME
        elif subentry_type == "live":
            default_name = DEFAULT_LIVE_NAME
        else:
            default_name = DEFAULT_CONVERSATION_NAME
        schema: dict[probatio.Required | probatio.Optional, Any] = {
            # Name field is no longer allowed in config flow schemas
            # pylint: disable-next=home-assistant-config-flow-name-field
            probatio.Required(CONF_NAME, default=default_name): str,
        }
    else:
        schema = {}

    if subentry_type in ("conversation", "live"):
        schema.update(
            {
                probatio.Optional(
                    CONF_PROMPT,
                    description={
                        "suggested_value": options.get(
                            CONF_PROMPT, llm.DEFAULT_INSTRUCTIONS_PROMPT
                        )
                    },
                ): TemplateSelector(),
                probatio.Optional(
                    CONF_LLM_HASS_API,
                    description={"suggested_value": suggested_llm_apis},
                ): SelectSelector(
                    SelectSelectorConfig(
                        options=hass_apis, multiple=True, mode=SelectSelectorMode.LIST
                    )
                ),
            }
        )
    elif subentry_type == "stt":
        schema.update(
            {
                probatio.Optional(
                    CONF_PROMPT,
                    description={
                        "suggested_value": options.get(CONF_PROMPT, DEFAULT_STT_PROMPT)
                    },
                ): TemplateSelector(),
            }
        )

    if subentry_type == "live":
        schema[
            probatio.Required(
                CONF_VOICE, default=options.get(CONF_VOICE, RECOMMENDED_VOICE)
            )
        ] = SelectSelector(
            SelectSelectorConfig(
                mode=SelectSelectorMode.DROPDOWN,
                options=[
                    SelectOptionDict(label=voice, value=voice.split(" ", 1)[0].lower())
                    for voice in VOICES
                ],
            )
        )
        return schema

    schema.update(
        {
            probatio.Required(
                CONF_RECOMMENDED, default=options.get(CONF_RECOMMENDED, False)
            ): bool,
        }
    )

    api_models_pager = await genai_client.aio.models.list(config={"query_base": True})
    api_models = [api_model async for api_model in api_models_pager]
    models = [
        SelectOptionDict(
            label=api_model.name.removeprefix("models/"),
            value=api_model.name,
        )
        for api_model in sorted(
            api_models, key=lambda x: (x.name or "").removeprefix("models/")
        )
        if (
            api_model.name
            and ("tts" in api_model.name) == (subentry_type == "tts")
            and "vision" not in api_model.name
            and "decision" not in api_model.name
            and api_model.supported_actions
            and "generateContent" in api_model.supported_actions
        )
    ]

    harm_block_thresholds: list[SelectOptionDict] = [
        SelectOptionDict(
            label="Block none",
            value="BLOCK_NONE",
        ),
        SelectOptionDict(
            label="Block few",
            value="BLOCK_ONLY_HIGH",
        ),
        SelectOptionDict(
            label="Block some",
            value="BLOCK_MEDIUM_AND_ABOVE",
        ),
        SelectOptionDict(
            label="Block most",
            value="BLOCK_LOW_AND_ABOVE",
        ),
    ]
    harm_block_thresholds_selector = SelectSelector(
        SelectSelectorConfig(
            mode=SelectSelectorMode.DROPDOWN, options=harm_block_thresholds
        )
    )

    if subentry_type == "tts":
        default_model = RECOMMENDED_TTS_MODEL
    elif subentry_type == "stt":
        default_model = RECOMMENDED_STT_MODEL
    else:
        default_model = RECOMMENDED_CHAT_MODEL

    not_recommended: FieldCondition = {
        "field": CONF_RECOMMENDED,
        "value": False,
    }
    not_interactions_api: FieldCondition = {
        "field": CONF_USE_INTERACTIONS_API,
        "operator": ConditionOperator.NOT_EQ,
        "value": True,
    }
    non_iapi_visibility: list[FieldCondition] = [not_recommended, not_interactions_api]
    schema[
        data_entry_flow.Optional(
            CONF_USE_INTERACTIONS_API,
            description={
                "suggested_value": options.get(CONF_USE_INTERACTIONS_API),
            },
            default=RECOMMENDED_USE_INTERACTIONS_API,
            visible=not_recommended,
        )
    ] = bool
    schema.update(
        {
            data_entry_flow.Optional(
                CONF_CHAT_MODEL,
                description={"suggested_value": options.get(CONF_CHAT_MODEL)},
                default=default_model,
                visible=not_recommended,
            ): SelectSelector(
                SelectSelectorConfig(mode=SelectSelectorMode.DROPDOWN, options=models)
            ),
            data_entry_flow.Optional(
                CONF_TEMPERATURE,
                description={"suggested_value": options.get(CONF_TEMPERATURE)},
                default=RECOMMENDED_TEMPERATURE,
                visible=not_recommended,
            ): NumberSelector(NumberSelectorConfig(min=0, max=2, step=0.05)),
        }
    )

    if subentry_type != "tts":
        schema.update(
            {
                data_entry_flow.Optional(
                    CONF_TOP_P,
                    description={"suggested_value": options.get(CONF_TOP_P)},
                    default=RECOMMENDED_TOP_P,
                    visible=not_recommended,
                ): NumberSelector(NumberSelectorConfig(min=0, max=1, step=0.05)),
                data_entry_flow.Optional(
                    CONF_TOP_K,
                    description={"suggested_value": options.get(CONF_TOP_K)},
                    default=RECOMMENDED_TOP_K,
                    visible=non_iapi_visibility,
                ): int,
                data_entry_flow.Optional(
                    CONF_MAX_TOKENS,
                    description={"suggested_value": options.get(CONF_MAX_TOKENS)},
                    default=RECOMMENDED_MAX_TOKENS,
                    visible=not_recommended,
                ): int,
                data_entry_flow.Optional(
                    CONF_THINKING_BUDGET,
                    description={"suggested_value": options.get(CONF_THINKING_BUDGET)},
                    default=RECOMMENDED_THINKING_BUDGET,
                    visible=non_iapi_visibility,
                ): probatio.All(
                    NumberSelector(
                        NumberSelectorConfig(
                            min=-1, max=24576, step=1, mode=NumberSelectorMode.BOX
                        )
                    ),
                    probatio.Coerce(int),
                ),
                data_entry_flow.Optional(
                    CONF_THINKING_LEVEL,
                    description={"suggested_value": options.get(CONF_THINKING_LEVEL)},
                    default=RECOMMENDED_THINKING_LEVEL,
                    visible=not_recommended,
                ): SelectSelector(
                    SelectSelectorConfig(
                        mode=SelectSelectorMode.DROPDOWN,
                        translation_key=CONF_THINKING_LEVEL,
                        options=[
                            "auto",
                            "minimal",
                            "low",
                            "medium",
                            "high",
                        ],
                    )
                ),
                data_entry_flow.Optional(
                    CONF_HARASSMENT_BLOCK_THRESHOLD,
                    description={
                        "suggested_value": options.get(CONF_HARASSMENT_BLOCK_THRESHOLD)
                    },
                    default=RECOMMENDED_HARM_BLOCK_THRESHOLD,
                    visible=not_recommended,
                ): harm_block_thresholds_selector,
                data_entry_flow.Optional(
                    CONF_HATE_BLOCK_THRESHOLD,
                    description={
                        "suggested_value": options.get(CONF_HATE_BLOCK_THRESHOLD)
                    },
                    default=RECOMMENDED_HARM_BLOCK_THRESHOLD,
                    visible=not_recommended,
                ): harm_block_thresholds_selector,
                data_entry_flow.Optional(
                    CONF_SEXUAL_BLOCK_THRESHOLD,
                    description={
                        "suggested_value": options.get(CONF_SEXUAL_BLOCK_THRESHOLD)
                    },
                    default=RECOMMENDED_HARM_BLOCK_THRESHOLD,
                    visible=not_recommended,
                ): harm_block_thresholds_selector,
                data_entry_flow.Optional(
                    CONF_DANGEROUS_BLOCK_THRESHOLD,
                    description={
                        "suggested_value": options.get(CONF_DANGEROUS_BLOCK_THRESHOLD)
                    },
                    default=RECOMMENDED_HARM_BLOCK_THRESHOLD,
                    visible=not_recommended,
                ): harm_block_thresholds_selector,
            }
        )
    if subentry_type == "conversation":
        schema.update(
            {
                data_entry_flow.Optional(
                    CONF_USE_GOOGLE_SEARCH_TOOL,
                    description={
                        "suggested_value": options.get(CONF_USE_GOOGLE_SEARCH_TOOL),
                    },
                    default=RECOMMENDED_USE_GOOGLE_SEARCH_TOOL,
                    visible=not_recommended,
                ): bool,
            }
        )

    return schema


SECTION_PAYLOAD = "payload"
SECTION_TRIGGERS = "triggers"


class DecisionSubentryFlowHandler(ConfigSubentryFlow):
    """Flow for managing decision subentries."""

    def __init__(self) -> None:
        """Initialize the decision subentry flow."""
        super().__init__()
        self._pending_data: dict[str, Any] = {}
        self._pending_title: str | None = None
        self._selected_entities: list[str] = []
        self._configured_entities: list[dict[str, Any]] = []
        self._existing_entity_configs: dict[str, dict[str, Any]] = {}

    @property
    def _is_new(self) -> bool:
        """Return if this is a new subentry."""
        return self.source == "user"

    def _finish_flow(self, data: dict[str, Any]) -> SubentryFlowResult:
        """Create or update the decision subentry."""
        if self._is_new:
            return self.async_create_entry(
                title=self._pending_title or DEFAULT_DECISION_NAME,
                data=data,
            )
        return self.async_update_and_abort(
            self._get_entry(),
            self._get_reconfigure_subentry(),
            data=data,
        )

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Add a decision subentry."""
        return await self.async_step_set_options(user_input)

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Reconfigure a decision subentry."""
        return await self.async_step_set_options(user_input)

    async def async_step_set_options(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Configure a decision entity."""
        if self._get_entry().state is not ConfigEntryState.LOADED:
            return self.async_abort(reason="entry_not_loaded")

        options: Mapping[str, Any] = (
            {} if self._is_new else self._get_reconfigure_subentry().data
        )
        existing_input_entities: list[Any] = list(
            options.get(CONF_INPUT_ENTITIES) or ()
        )
        existing_entity_ids = [
            item if isinstance(item, str) else item["entity_id"]
            for item in existing_input_entities
        ]
        errors: dict[str, str] = {}

        if user_input is not None:
            flattened: dict[str, Any] = {
                k: v
                for k, v in user_input.items()
                if k not in (SECTION_PAYLOAD, SECTION_TRIGGERS)
            }
            flattened.update(user_input.get(SECTION_TRIGGERS) or {})
            flattened.update(user_input.get(SECTION_PAYLOAD) or {})

            decision_type = flattened[CONF_DECISION_TYPE]
            input_template = (flattened.get(CONF_DECISION_INPUT_TEMPLATE) or "").strip()
            selected_entities: list[str] = list(
                flattened.get(CONF_INPUT_ENTITIES) or ()
            )
            if decision_type in ("choice", "score") and not flattened.get(
                CONF_DECISION_CRITERIA
            ):
                errors[CONF_DECISION_CRITERIA] = "criteria_required"
            elif not input_template and not selected_entities:
                errors["base"] = "input_required"
            else:
                if self._is_new:
                    self._pending_title = flattened.pop(CONF_NAME)
                if selected_entities:
                    self._pending_data = flattened
                    self._selected_entities = selected_entities
                    self._configured_entities = []
                    self._existing_entity_configs = {
                        item["entity_id"]: dict(item)
                        for item in existing_input_entities
                        if isinstance(item, Mapping)
                    }
                    return await self.async_step_configure_entities()
                flattened[CONF_INPUT_ENTITIES] = []
                return self._finish_flow(flattened)

        schema: dict[Any, Any] = {}
        if self._is_new:
            schema[probatio.Required(CONF_NAME, default=DEFAULT_DECISION_NAME)] = str

        schema.update(
            {
                probatio.Required(
                    CONF_DECISION_MODEL,
                    default=options.get(
                        CONF_DECISION_MODEL, RECOMMENDED_DECISION_MODEL
                    ),
                ): SelectSelector(
                    SelectSelectorConfig(
                        options=[
                            "models/gemini-decision-2",
                            "models/gemini-decision-1",
                        ],
                        custom_value=True,
                        mode=SelectSelectorMode.DROPDOWN,
                    )
                ),
                probatio.Required(
                    CONF_DECISION_TYPE,
                    default=options.get(CONF_DECISION_TYPE, "noul"),
                ): SelectSelector(
                    SelectSelectorConfig(
                        options=["noul", "choice", "score"],
                        translation_key="decision_type",
                        mode=SelectSelectorMode.DROPDOWN,
                    )
                ),
                probatio.Required(
                    CONF_DECISION_INSTRUCTIONS,
                    default=options.get(CONF_DECISION_INSTRUCTIONS, ""),
                ): TextSelector(TextSelectorConfig(multiline=True)),
                probatio.Optional(
                    CONF_DECISION_CRITERIA,
                    description={
                        "suggested_value": options.get(CONF_DECISION_CRITERIA)
                    },
                ): dict,
                probatio.Required(SECTION_TRIGGERS): data_entry_flow.section(
                    probatio.Schema(
                        {
                            probatio.Optional(
                                CONF_WATCHED_ENTITIES,
                                default=options.get(CONF_WATCHED_ENTITIES, []),
                            ): EntitySelector(EntitySelectorConfig(multiple=True)),
                            probatio.Optional(
                                CONF_MIN_REFRESH_INTERVAL,
                                default=options.get(CONF_MIN_REFRESH_INTERVAL, 0),
                            ): NumberSelector(
                                NumberSelectorConfig(
                                    min=0,
                                    mode=NumberSelectorMode.BOX,
                                    unit_of_measurement="s",
                                )
                            ),
                            probatio.Optional(  # pylint: disable=home-assistant-config-flow-polling-field
                                CONF_REFRESH_INTERVAL,
                                default=options.get(CONF_REFRESH_INTERVAL, 0),
                            ): NumberSelector(
                                NumberSelectorConfig(
                                    min=0,
                                    mode=NumberSelectorMode.BOX,
                                    unit_of_measurement="s",
                                )
                            ),
                        }
                    ),
                    {"collapsed": False},
                ),
                probatio.Required(SECTION_PAYLOAD): data_entry_flow.section(
                    probatio.Schema(
                        {
                            probatio.Optional(
                                CONF_INPUT_ENTITIES,
                                default=existing_entity_ids,
                            ): EntitySelector(EntitySelectorConfig(multiple=True)),
                            probatio.Optional(
                                CONF_DECISION_INPUT_TEMPLATE,
                                default=options.get(CONF_DECISION_INPUT_TEMPLATE, ""),
                            ): TemplateSelector(),
                        }
                    ),
                    {"collapsed": False},
                ),
            }
        )

        return self.async_show_form(
            step_id="set_options",
            data_schema=probatio.Schema(schema),
            errors=errors,
        )

    async def async_step_configure_entities(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Select which parts and attributes to include for each chosen entity."""
        entity_id = self._selected_entities[len(self._configured_entities)]

        if user_input is not None:
            entry_cfg: dict[str, Any] = {
                "entity_id": entity_id,
                "include": list(user_input.get("include") or ()),
            }
            if selected_attrs := list(user_input.get("attributes") or ()):
                entry_cfg["attributes"] = selected_attrs
            self._configured_entities.append(entry_cfg)

            if len(self._configured_entities) >= len(self._selected_entities):
                data = {
                    **self._pending_data,
                    CONF_INPUT_ENTITIES: self._configured_entities,
                }
                return self._finish_flow(data)

            entity_id = self._selected_entities[len(self._configured_entities)]

        domain = split_entity_id(entity_id)[0]
        is_media = domain in ("camera", "image")
        allowed_parts = [
            part for part in ENTITY_INCLUDE_PARTS if part != "image" or is_media
        ]
        existing = self._existing_entity_configs.get(entity_id, {})
        default_include = list(
            existing.get("include") or (["image"] if is_media else ["state"])
        )

        state = self.hass.states.get(entity_id)
        attr_options = (
            sorted(key for key in state.attributes if key not in _NOISY_ATTRIBUTES)
            if state is not None
            else []
        )
        default_attrs = list(existing.get("attributes") or ())

        schema = probatio.Schema(
            {
                probatio.Required("include", default=default_include): SelectSelector(
                    SelectSelectorConfig(
                        options=allowed_parts,
                        multiple=True,
                        translation_key="decision_entity_part",
                        mode=SelectSelectorMode.LIST,
                    )
                ),
                probatio.Optional("attributes", default=default_attrs): SelectSelector(
                    SelectSelectorConfig(
                        options=attr_options,
                        multiple=True,
                        custom_value=True,
                        mode=SelectSelectorMode.DROPDOWN,
                    )
                ),
            }
        )

        return self.async_show_form(
            step_id="configure_entities",
            data_schema=schema,
            description_placeholders={
                "entity_id": entity_id,
                "step": str(len(self._configured_entities) + 1),
                "total": str(len(self._selected_entities)),
            },
        )
