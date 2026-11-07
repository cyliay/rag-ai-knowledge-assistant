from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine, URL
from sqlalchemy.orm import Session

import app.main as main_module
import app.services.groq_provider as groq_provider
from app.database import Base, get_db
from app.services.llm import (
    LLMAnswer,
    LLMConfigurationError,
    LLMProviderError,
    LLMRateLimitError,
    LLMTimeoutError,
)


class FakeLLMService:
    def __init__(self) -> None:
        self.error: Exception | None = None
        self.calls: list[str] = []
        self.closed = False

    def ask(self, question: str) -> LLMAnswer:
        self.calls.append(question)
        if self.error is not None:
            raise self.error
        return LLMAnswer(
            answer="A mocked answer.",
            provider="groq",
            model="openai/gpt-oss-120b",
        )

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def engine(tmp_path) -> Iterator[Engine]:
    database_url = URL.create(
        "sqlite+pysqlite",
        database=str(tmp_path / "ask-tests.db"),
    )
    test_engine = create_engine(
        database_url,
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(bind=test_engine)
    try:
        yield test_engine
    finally:
        test_engine.dispose()


@pytest.fixture
def ask_client(
    engine: Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[TestClient, FakeLLMService]]:
    service = FakeLLMService()
    monkeypatch.setattr(main_module, "get_engine", lambda: engine)
    monkeypatch.setattr(main_module, "create_llm_service", lambda: service)

    def override_get_db() -> Iterator[Session]:
        with Session(engine) as session:
            yield session

    main_module.app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(main_module.app) as client:
            yield client, service
    finally:
        main_module.app.dependency_overrides.clear()
    assert service.closed


def test_ask_returns_structured_answer(
    ask_client: tuple[TestClient, FakeLLMService],
) -> None:
    client, service = ask_client

    response = client.post("/ask", json={"question": "  What is the assistant?  "})

    assert response.status_code == 200
    assert response.json() == {
        "answer": "A mocked answer.",
        "provider": "groq",
        "model": "openai/gpt-oss-120b",
    }
    assert service.calls == ["What is the assistant?"]


@pytest.mark.parametrize(
    "question",
    ["", "   ", "x" * 4001],
)
def test_ask_rejects_invalid_question(
    ask_client: tuple[TestClient, FakeLLMService],
    question: str,
) -> None:
    client, service = ask_client

    response = client.post("/ask", json={"question": question})

    assert response.status_code == 422
    assert service.calls == []


@pytest.mark.parametrize(
    ("error", "status_code", "detail"),
    [
        (
            LLMRateLimitError(),
            429,
            "LLM provider is rate limited. Please try again later.",
        ),
        (LLMTimeoutError(), 504, "LLM provider request timed out."),
        (LLMConfigurationError(), 503, "LLM service is not configured."),
        (LLMProviderError(), 502, "LLM provider request failed."),
    ],
)
def test_ask_maps_service_errors_without_exposing_details(
    ask_client: tuple[TestClient, FakeLLMService],
    error: Exception,
    status_code: int,
    detail: str,
) -> None:
    client, service = ask_client
    service.error = error

    response = client.post("/ask", json={"question": "Please answer."})

    assert response.status_code == status_code
    assert response.json() == {"detail": detail}


def test_groq_service_reuses_configured_client_and_closes_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completion_response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="Mocked Groq answer.")
            )
        ]
    )
    completions = SimpleNamespace(create=Mock(return_value=completion_response))
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=completions),
        close=Mock(),
    )
    groq_constructor = Mock(return_value=fake_client)
    monkeypatch.setattr(groq_provider, "Groq", groq_constructor)

    service = groq_provider.GroqLLMService(
        api_key="test-key",
        model="openai/gpt-oss-120b",
    )
    first_answer = service.ask("First question")
    second_answer = service.ask("Second question")
    service.close()

    assert first_answer.answer == "Mocked Groq answer."
    assert second_answer.answer == "Mocked Groq answer."
    groq_constructor.assert_called_once_with(
        api_key="test-key",
        timeout=groq_provider.REQUEST_TIMEOUT_SECONDS,
        max_retries=0,
    )
    assert completions.create.call_count == 2
    fake_client.close.assert_called_once_with()


def test_groq_service_translates_rate_limit_without_exposing_details(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeRateLimitError(Exception):
        pass

    monkeypatch.setattr(groq_provider, "RateLimitError", FakeRateLimitError)
    completions = SimpleNamespace(
        create=Mock(side_effect=FakeRateLimitError("sensitive upstream detail"))
    )
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=completions),
        close=Mock(),
    )
    monkeypatch.setattr(groq_provider, "Groq", Mock(return_value=fake_client))
    service = groq_provider.GroqLLMService(
        api_key="test-key",
        model="openai/gpt-oss-120b",
    )

    with pytest.raises(LLMRateLimitError) as error:
        service.ask("Question")

    assert str(error.value) == ""
    service.close()


def test_groq_service_logs_sanitized_provider_failure(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    class FakeAPIError(Exception):
        status_code = 429
        code = "rate_limit_exceeded"

    completions = SimpleNamespace(
        create=Mock(side_effect=FakeAPIError("secret response body"))
    )
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=completions),
        close=Mock(),
    )
    monkeypatch.setattr(groq_provider, "APIError", FakeAPIError)
    monkeypatch.setattr(groq_provider, "Groq", Mock(return_value=fake_client))
    service = groq_provider.GroqLLMService("test-key", "test-model")

    with caplog.at_level("ERROR", logger=groq_provider.logger.name):
        with pytest.raises(LLMProviderError):
            service.ask("Question")

    assert "exception_type=FakeAPIError" in caplog.text
    assert "status_code=429" in caplog.text
    assert "provider_error_code=rate_limit_exceeded" in caplog.text
    assert "secret response body" not in caplog.text
    service.close()


def test_groq_service_distinguishes_empty_model_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.services.llm import LLMInvalidOutputError

    completion_response = SimpleNamespace(choices=[])
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=Mock(return_value=completion_response))
        ),
        close=Mock(),
    )
    monkeypatch.setattr(groq_provider, "Groq", Mock(return_value=fake_client))
    service = groq_provider.GroqLLMService("test-key", "test-model")

    with pytest.raises(LLMInvalidOutputError):
        service.ask("Question")

    service.close()


def test_missing_groq_configuration_does_not_disable_existing_endpoints(
    engine: Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(main_module, "get_engine", lambda: engine)

    def missing_configuration():
        raise LLMConfigurationError

    def override_get_db() -> Iterator[Session]:
        with Session(engine) as session:
            yield session

    monkeypatch.setattr(
        main_module,
        "create_llm_service",
        missing_configuration,
    )
    main_module.app.dependency_overrides[get_db] = override_get_db

    try:
        with TestClient(main_module.app) as client:
            assert client.get("/").status_code == 200
            assert client.get("/health").status_code == 200
            assert client.get("/documents").status_code == 200
            response = client.post("/ask", json={"question": "Hello"})
    finally:
        main_module.app.dependency_overrides.clear()

    assert response.status_code == 503
    assert response.json() == {"detail": "LLM service is not configured."}


def test_llm_factory_requires_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.services.llm import create_llm_service

    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    with pytest.raises(LLMConfigurationError):
        create_llm_service()
