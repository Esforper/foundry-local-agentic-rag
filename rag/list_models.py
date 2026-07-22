"""Utility: print the models available in your local Foundry catalog.

Run it to discover the exact aliases to put in config.py:
    python -m rag.list_models
"""
from foundry_local_sdk import Configuration, FoundryLocalManager

from .config import APP_NAME


def main() -> None:
    config = Configuration(app_name=APP_NAME)
    FoundryLocalManager.initialize(config)
    manager = FoundryLocalManager.instance
    print("Available models in the local Foundry catalog:\n")
    for model in manager.catalog.list_models():
        print(model)


if __name__ == "__main__":
    main()
