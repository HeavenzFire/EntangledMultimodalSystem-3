# Copyright (c) 2026 Zachary Dakota Hulse. All rights reserved.
"""Local-first application configuration; secrets have no insecure defaults."""
import os
from dotenv import load_dotenv

# Loading a local .env file is local-only; never print or transmit its values.
load_dotenv()

class Config:
    SECRET_KEY = os.getenv("SECRET_KEY")
    DEBUG = os.getenv("DEBUG", "False").lower() == "true"
    AUTH_TOKEN = os.getenv("AUTH_TOKEN")
    SPEECH_SAMPLE_RATE = int(os.getenv("SPEECH_SAMPLE_RATE", "16000"))
    SPEECH_LANGUAGE = os.getenv("SPEECH_LANGUAGE", "en-US")
    MODEL_PATH = os.getenv("MODEL_PATH", "models/")
    MAX_SEQUENCE_LENGTH = int(os.getenv("MAX_SEQUENCE_LENGTH", "150"))
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    LOG_FILE = os.getenv("LOG_FILE", "app.log")
    RADIATION_API_URL = os.getenv("RADIATION_API_URL", "https://api.example.com/radiation")

    @staticmethod
    def init_app(app):
        """Refuse insecure production secret defaults; local dev must configure secrets."""
        if not Config.DEBUG and (not Config.SECRET_KEY or not Config.AUTH_TOKEN):
            raise RuntimeError(
                "SECRET_KEY and AUTH_TOKEN must be provided through a local secret provider"
            )
