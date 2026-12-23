from functools import lru_cache
from typing import Literal

from pydantic import (
    Field,
    SecretStr,
    field_validator,
    model_validator,
)
from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict,
)


class Settings(BaseSettings):
    """
    Настройки приложения.

    Значения загружаются из переменных окружения
    и локального файла .env.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        env_ignore_empty=True,
        extra="ignore",
    )

    app_env: Literal[
        "development",
        "testing",
        "production",
    ] = Field(
        default="development",
        validation_alias="APP_ENV",
    )

    log_level: Literal[
        "DEBUG",
        "INFO",
        "WARNING",
        "ERROR",
        "CRITICAL",
    ] = Field(
        default="INFO",
        validation_alias="LOG_LEVEL",
    )

    telegram_bot_username: str = Field(
        min_length=1,
        validation_alias=(
            "TELEGRAM_BOT_USERNAME"
        ),
    )

    telegram_bot_token: SecretStr = Field(
        validation_alias="TELEGRAM_BOT_TOKEN",
    )

    telegram_channel_id: int = Field(
        validation_alias="TELEGRAM_CHANNEL_ID",
    )

    channel_prod_image_stars: int = Field(default=1, ge=1, le=25000, validation_alias="CHANNEL_PROD_IMAGE_STARS")
    channel_prod_id: int | None = Field(default=None, validation_alias="CHANNEL_PROD_ID")
    channel_prod_vip_id: int | None = Field(default=None, validation_alias="CHANNEL_PROD_VIP_ID")
    auto_publication_enabled: bool = Field(default=False, validation_alias="AUTO_PUBLICATION_ENABLED")

    @model_validator(mode="after")
    def validate_auto_publication(self) -> "Settings":
        """При включении нужны два разных канала; ручной канал не меняется."""
        channels = (self.channel_prod_id, self.channel_prod_vip_id)
        for channel in channels:
            if channel is not None and not str(channel).startswith("-100"):
                raise ValueError("CHANNEL_PROD_ID и CHANNEL_PROD_VIP_ID должны начинаться с -100")
        if self.auto_publication_enabled and (None in channels or channels[0] == channels[1]):
            raise ValueError("Для AUTO_PUBLICATION_ENABLED нужны два разных production-канала")
        return self

    db_host: str = Field(
        default="127.0.0.1",
        min_length=1,
        validation_alias="DB_HOST",
    )

    db_port: int = Field(
        default=5432,
        ge=1,
        le=65535,
        validation_alias="DB_PORT",
    )

    db_name: str = Field(
        min_length=1,
        validation_alias="DB_NAME",
    )

    db_user: str = Field(
        min_length=1,
        validation_alias="DB_USER",
    )

    db_password: SecretStr = Field(
        validation_alias="DB_PASSWORD",
    )

    db_schema: str = Field(
        default="top3_news",
        pattern=r"^[a-z_][a-z0-9_]*$",
        validation_alias="DB_SCHEMA",
    )

    openai_api_key: SecretStr | None = Field(
        default=None,
        validation_alias="OPENAI_API_KEY",
    )

    openai_ranking_model: str = Field(
        default="gpt-6.2-sol",
        min_length=1,
        max_length=128,
        validation_alias=(
            "OPENAI_RANKING_MODEL"
        ),
    )

    openai_generation_model: str = Field(
        default="gpt-6.2-sol",
        min_length=1,
        max_length=128,
        validation_alias=(
            "OPENAI_GENERATION_MODEL"
        ),
    )

    openai_image_model: str = Field(
        default="gpt-image-2.5-flare",
        min_length=1,
        max_length=128,
        validation_alias=(
            "OPENAI_IMAGE_MODEL"
        ),
    )

    openai_image_size: str = Field(
        default="1024x1024",
        min_length=3,
        max_length=32,
        pattern=(
            r"^[1-9][0-9]*x[1-9][0-9]*$"
        ),
        validation_alias=(
            "OPENAI_IMAGE_SIZE"
        ),
    )

    openai_ranking_timeout_seconds: float = Field(
        default=600.0,
        gt=0,
        le=1800,
        validation_alias=(
            "OPENAI_RANKING_TIMEOUT_SECONDS"
        ),
    )

    openai_timeout_seconds: float = Field(
        default=60.0,
        gt=0,
        le=300,
        validation_alias=(
            "OPENAI_TIMEOUT_SECONDS"
        ),
    )

    openai_max_retries: int = Field(
        default=2,
        ge=0,
        le=10,
        validation_alias=(
            "OPENAI_MAX_RETRIES"
        ),
    )

    @field_validator(
        "telegram_channel_id"
    )
    @classmethod
    def validate_telegram_channel_id(
        cls,
        value: int,
    ) -> int:
        """Проверяет полный Bot API ID канала."""

        if not str(value).startswith("-100"):
            raise ValueError(
                "TELEGRAM_CHANNEL_ID "
                "должен начинаться с -100"
            )

        return value

    @field_validator(
        "openai_ranking_model",
        "openai_generation_model",
        "openai_image_model",
    )
    @classmethod
    def validate_openai_model_name(
        cls,
        value: str,
    ) -> str:
        """Нормализует название OpenAI-модели."""

        normalized_value = value.strip()

        if not normalized_value:
            raise ValueError(
                "Название OpenAI-модели "
                "не может быть пустым."
            )

        return normalized_value

    @field_validator(
        "openai_image_size"
    )
    @classmethod
    def validate_openai_image_size(
        cls,
        value: str,
    ) -> str:
        """Нормализует размер Image API."""

        return value.strip()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Возвращает единый экземпляр настроек.
    """

    return Settings()
