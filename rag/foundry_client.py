"""Thin wrapper around Foundry Local.

Loads a chat model and an embedding model, starts the local OpenAI-compatible
web service, and exposes simple `chat()` / `embed()` helpers. Based on the
official pattern from Microsoft Learn (Foundry Local + OpenAI SDK).
"""
from __future__ import annotations

import openai
from foundry_local_sdk import Configuration, FoundryLocalManager

from .config import (
    APP_NAME,
    CHAT_MODEL_ALIAS,
    EMBED_MODEL_ALIAS,
    MAX_OUTPUT_TOKENS,
    TEMPERATURE,
)


class FoundryClient:
    """Boots Foundry Local once and talks to it over the OpenAI-compatible endpoint.

    Initialization can take a few minutes on first run (it downloads execution
    providers and the models). Cache this object (e.g. Streamlit's cache_resource)
    so it only happens once per app session.
    """

    def __init__(self, chat_alias: str = CHAT_MODEL_ALIAS, embed_alias: str = EMBED_MODEL_ALIAS):
        # 1. Initialize the SDK (singleton manager).
        config = Configuration(app_name=APP_NAME)
        FoundryLocalManager.initialize(config)
        self.manager = FoundryLocalManager.instance

        # 2. Download & register hardware execution providers (CUDA / DirectML / CPU).
        #    Foundry Local picks the best available acceleration for this machine.
        self.manager.download_and_register_eps()

        # 3. Load the chat model.
        self.chat_model = self.manager.catalog.get_model(chat_alias)
        self.chat_model.download()
        self.chat_model.load()

        # 4. Load the embedding model.
        self.embed_model = self.manager.catalog.get_model(embed_alias)
        self.embed_model.download()
        self.embed_model.load()

        # 5. Start the OpenAI-compatible local REST service and connect a client.
        self.manager.start_web_service()
        base_url = f"{self.manager.urls[0]}/v1"
        self.client = openai.OpenAI(base_url=base_url, api_key="none")  # api key not used locally

    # --- Embeddings ---
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector per input text."""
        resp = self.client.embeddings.create(model=self.embed_model.id, input=texts)
        return [item.embedding for item in resp.data]

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]

    # --- Chat ---
    def chat(self, system_prompt: str, user_prompt: str) -> str:
        """Single-turn chat completion. Returns the assistant's text."""
        resp = self.client.chat.completions.create(
            model=self.chat_model.id,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=TEMPERATURE,
            max_tokens=MAX_OUTPUT_TOKENS,
        )
        return resp.choices[0].message.content
