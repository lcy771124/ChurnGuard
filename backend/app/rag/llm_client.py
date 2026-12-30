"""Hosted language model client for ChurnGuard."""

import logging
import time

import httpx

from backend.app.rag import config


logger = logging.getLogger(__name__)


class LLMServiceError(RuntimeError):
    """Raised when the hosted language model is unavailable."""

    def __init__(self, message, status_code=None):
        super().__init__(message)
        self.status_code = status_code


class GroqLLMClient:
    """Manage communication with the Groq hosted LLM API."""

    def __init__(self):

        self.provider = config.LLM_PROVIDER
        self.primary_model = config.GROQ_MODEL
        self.fallback_model = config.GROQ_FALLBACK_MODEL

        self.api_url = config.GROQ_API_URL
        self.api_key = config.GROQ_API_KEY

        self.temperature = config.LLM_TEMPERATURE
        self.max_tokens = config.LLM_MAX_TOKENS
        self.timeout = config.LLM_TIMEOUT_SECONDS

        if self.provider.lower() != "groq":
            raise ValueError(
                "Unsupported language model provider."
            )

        if not self.api_key:
            raise ValueError(
                "GROQ_API_KEY is not configured."
            )

        if (
            not self.api_key.isascii()
            or any(char.isspace() for char in self.api_key)
        ):
            raise ValueError(
                "Invalid API key format."
            )

        self.client = httpx.Client(
            timeout=self.timeout,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
        )

    def _request_model(
        self,
        model,
        system_prompt,
        user_prompt
    ):
        """Send a single chat completion request."""

        payload = {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],
            "temperature": self.temperature,
            "max_completion_tokens": self.max_tokens
        }

        start_time = time.perf_counter()

        try:

            response = self.client.post(
                self.api_url,
                json=payload
            )

        except httpx.TimeoutException as error:

            raise LLMServiceError(
                "Language model request timed out."
            ) from error

        except httpx.RequestError as error:

            raise LLMServiceError(
                "Unable to connect to the language model."
            ) from error

        elapsed_seconds = (
            time.perf_counter() - start_time
        )

        if response.status_code != 200:

            raise LLMServiceError(
                f"Language model returned HTTP "
                f"{response.status_code}.",
                status_code=response.status_code
            )

        try:

            data = response.json()

            choice = data["choices"][0]

            answer = choice["message"]["content"]

            finish_reason = choice.get("finish_reason")

            usage = data.get("usage") or {}

        except (
            ValueError,
            KeyError,
            IndexError,
            TypeError,
            AttributeError
        ) as error:

            raise LLMServiceError(
                "Invalid language model response."
            ) from error

        if not isinstance(answer, str) or not answer.strip():

            raise LLMServiceError(
                "The language model returned an empty answer."
            )

        if finish_reason != "stop":

            raise LLMServiceError(
                "The language model response was incomplete."
            )

        return {
            "provider": self.provider,
            "model": data.get("model", model),
            "answer": answer.strip(),
            "finish_reason": finish_reason,
            "response_time_seconds": round(
                elapsed_seconds, 3
            ),
            "usage": {
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get(
                    "completion_tokens"
                ),
                "total_tokens": usage.get("total_tokens")
            }
        }

    def generate(
        self,
        system_prompt,
        user_prompt,
        allow_fallback=True
    ):
        """Generate a response with optional model fallback."""

        if (
            not isinstance(system_prompt, str)
            or not system_prompt.strip()
        ):
            raise ValueError(
                "System prompt cannot be empty."
            )

        if (
            not isinstance(user_prompt, str)
            or not user_prompt.strip()
        ):
            raise ValueError(
                "User prompt cannot be empty."
            )

        start_time = time.perf_counter()

        try:

            result = self._request_model(
                self.primary_model,
                system_prompt,
                user_prompt
            )

            result["fallback_used"] = False

        except LLMServiceError as error:

            retryable_codes = {
                429, 500, 502, 503, 504
            }

            can_fallback = (
                allow_fallback
                and bool(self.fallback_model)
                and self.fallback_model != self.primary_model
                and error.status_code in retryable_codes
            )

            if not can_fallback:
                raise

            logger.warning(
                "Primary model unavailable (HTTP %s). "
                "Attempting fallback model.",
                error.status_code
            )

            result = self._request_model(
                self.fallback_model,
                system_prompt,
                user_prompt
            )

            result["fallback_used"] = True

        result["total_time_seconds"] = round(
            time.perf_counter() - start_time,
            3
        )

        return result

    def get_info(self):
        """Return non-sensitive model configuration."""

        return {
            "provider": self.provider,
            "primary_model": self.primary_model,
            "fallback_model": self.fallback_model,
            "temperature": self.temperature,
            "max_completion_tokens": self.max_tokens,
            "timeout_seconds": self.timeout,
            "api_key_configured": bool(self.api_key)
        }

    def close(self):
        """Release HTTP client resources."""

        self.client.close()
