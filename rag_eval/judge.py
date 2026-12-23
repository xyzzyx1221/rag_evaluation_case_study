import asyncio
import json
import re
import time
from typing import Any, Optional, Type

from groq import Groq
from pydantic import BaseModel

from . import config
from deepeval.models import DeepEvalBaseLLM

THINK_PATTERN = re.compile(r"<think>.*?</think>", re.DOTALL)
FENCE_PATTERN = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)
RETRY_AFTER_PATTERN = re.compile(r"try again in\s+([\d.]+)\s*(ms|s)", re.IGNORECASE)


def retry_hint(exc: Exception) -> Optional[float]:
    match = RETRY_AFTER_PATTERN.search(str(exc))
    if match:
        value = float(match.group(1))
        return value / 1000.0 if match.group(2).lower() == "ms" else value
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is not None:
        retry_after = headers.get("retry-after")
        if retry_after:
            try:
                return float(retry_after)
            except ValueError:
                return None
    return None


class GroqJudge(DeepEvalBaseLLM):
    def __init__(
        self,
        model: str = config.JUDGE_MODEL,
        api_key: str = config.JUDGE_API_KEY,
        temperature: float = config.JUDGE_TEMPERATURE,
        max_retries: int = config.JUDGE_MAX_RETRIES,
        max_wait_seconds: float = config.JUDGE_MAX_WAIT_SECONDS,
    ):
        if not api_key:
            raise ValueError("JUDGE_API_KEY is missing. Add it to the .env file.")
        self._client = Groq(api_key=api_key, max_retries=0, timeout=60.0)
        self.model_name = model
        self.temperature = temperature
        self.max_retries = max_retries
        self.max_wait_seconds = max_wait_seconds
        super().__init__(model)

    def load_model(self) -> Groq:
        return self._client

    def get_model_name(self) -> str:
        return self.model_name

    @staticmethod
    def _retry_hint(exc: Exception) -> Optional[float]:
        return retry_hint(exc)

    def _wait_before_retry(self, exc: Exception, attempt: int) -> None:
        hint = self._retry_hint(exc)
        if hint is not None:
            if hint > self.max_wait_seconds:
                raise RuntimeError(
                    f"Judge rate limit resets in {hint:.0f}s (above the {self.max_wait_seconds:.0f}s wait cap). "
                    "Swap JUDGE_API_KEY in .env and re-run the same command; finished cases are reused."
                )
            time.sleep(hint + 1.0)
            return
        time.sleep(min(2.0 ** attempt, 60.0))

    def _chat(self, prompt: str, json_mode: bool) -> str:
        use_json = json_mode
        last_error: Optional[Exception] = None
        attempt = 0
        while attempt < self.max_retries:
            try:
                request = {
                    "model": self.model_name,
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are a precise evaluator. Follow the requested output format exactly.",
                        },
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": self.temperature,
                    "max_tokens": 2048,
                }
                if use_json:
                    request["response_format"] = {"type": "json_object"}
                response = self._client.chat.completions.create(**request)
                message = response.choices[0].message
                content = (getattr(message, "content", None) or "").strip()
                if not content:
                    content = (
                        getattr(message, "reasoning", None)
                        or getattr(message, "reasoning_content", None)
                        or ""
                    ).strip()
                content = THINK_PATTERN.sub("", content).strip()
                if content:
                    return content
                last_error = ValueError("empty response content")
            except Exception as exc:
                last_error = exc
                message_text = str(exc).lower()
                rate_limited = "rate limit" in message_text or "429" in message_text
                if use_json and not rate_limited and ("response_format" in message_text or "json" in message_text):
                    use_json = False
                    attempt += 1
                    continue
            attempt += 1
            if attempt < self.max_retries:
                self._wait_before_retry(last_error, attempt)
        raise RuntimeError(f"Judge request failed after {self.max_retries} attempts: {last_error}")

    @staticmethod
    def _parse(content: str, schema: Type[BaseModel]) -> BaseModel:
        cleaned = content.strip()
        fence = FENCE_PATTERN.search(cleaned)
        if fence:
            cleaned = fence.group(1).strip()
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start == -1 or end <= start:
                raise
            data = json.loads(cleaned[start : end + 1])
        return schema.model_validate(data)

    def generate(self, prompt: str, schema: Optional[Type[BaseModel]] = None, **kwargs: Any) -> Any:
        content = self._chat(prompt, json_mode=schema is not None)
        if schema is not None:
            return self._parse(content, schema)
        return content

    async def a_generate(
        self, prompt: str, schema: Optional[Type[BaseModel]] = None, **kwargs: Any
    ) -> Any:
        return await asyncio.to_thread(self.generate, prompt, schema)
