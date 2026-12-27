"""The language model connection. Works with any OpenAI-compatible API: Ollama, Gemini, OpenAI and others."""
import threading
import time

from langchain_openai import ChatOpenAI
from openai import APIConnectionError, InternalServerError, RateLimitError

from fraud.config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, LLM_REQUESTS_PER_MINUTE

RETRY = (RateLimitError, APIConnectionError, InternalServerError)


class ChatModel(ChatOpenAI):
    """ChatOpenAI, plus one thing Gemini needs.

    Gemini attaches a "thought signature" to its tool calls and rejects the next request if the
    signature is missing. LangChain drops it, so we remember it by tool call id and put it back.
    """
    signatures: dict = {}

    def _create_chat_result(self, response, generation_info=None):
        for choice in response.model_dump(warnings=False)["choices"] or []:
            for call in choice["message"].get("tool_calls") or []:
                if call.get("extra_content"):
                    self.signatures[call["id"]] = call["extra_content"]
        return super()._create_chat_result(response, generation_info)

    def _get_request_payload(self, input_, *, stop=None, **kwargs):
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        for message in payload.get("messages", []):
            for call in message.get("tool_calls") or []:
                if call["id"] in self.signatures:
                    call["extra_content"] = self.signatures[call["id"]]
        return payload


def chat_model():
    return ChatModel(model=LLM_MODEL, base_url=LLM_BASE_URL, api_key=LLM_API_KEY, temperature=0,
                     timeout=600, max_tokens=1500, max_retries=0)


lock, next_slot = threading.Lock(), 0.0


def call(runnable, messages, waits):
    """Call the model within its request limit. Time spent queueing is added to `waits`, so that it
    can be left out of the measured latency."""
    global next_slot
    for attempt in range(8):
        started = time.perf_counter()
        if LLM_REQUESTS_PER_MINUTE:
            with lock:                              # each request reserves the next free slot
                now = time.perf_counter()
                slot = max(now, next_slot)
                next_slot = slot + 60 / LLM_REQUESTS_PER_MINUTE
            time.sleep(slot - now)
        waits.append(time.perf_counter() - started)
        sent = time.perf_counter()
        try:
            return runnable.invoke(messages)
        except RETRY as error:
            if attempt == 7 or "PerDay" in str(getattr(error, "body", "")):     # waiting will not fix a daily limit
                raise
            time.sleep(min(5 * 2 ** attempt, 60))
            waits.append(time.perf_counter() - sent)    # a failed try is not the model's thinking time
