"""Temperature handling for models that accept only the provider default."""

import dspy
from dspy.lm15 import Config, Message, Request
import pytest

from evolution.core.models import (
    BudgetedLM,
    CallBudget,
    ModelFactory,
    RoleSpec,
    effective_temperature,
    fixed_temperature_model,
    lm_kwargs,
)


@pytest.mark.parametrize("model", [
    "openai/gpt-5", "openai/gpt-5.4-mini", "openai/gpt-5.5", "gpt-6-luna",
    "openai/gpt-6.3-astra", "openai/gpt-6.1-sol-healthcare", "openai/gpt-7", "openai/o3",
    "o4-mini", "openai/o1-2024-12-17",
])
def test_fixed_temperature_models(model):
    assert fixed_temperature_model(model)
    assert effective_temperature(model, 0.0) is None
    assert "temperature" not in lm_kwargs(model, temperature=0.0, timeout=60)


@pytest.mark.parametrize("model", [
    "openai/gpt-4.1", "openai/gpt-4o-mini", "openai/gpt-5-chat", "openai/gpt-5.1-chat",
    "xai/grok-4.7", "gemini/gemini-3-pro", "openai/qwen/qwen4-35b-a3b", "ollama/qwen4:35b",
])
def test_sampling_models_keep_temperature(model):
    assert not fixed_temperature_model(model)
    assert lm_kwargs(model, temperature=0.0) == {"temperature": 0.0}


def test_factory_drops_temperature_and_reports_it():
    factory = ModelFactory(roles={
        "judge": RoleSpec("openai/gpt-6-luna", temperature=0.0),
        "task": RoleSpec("openai/gpt-4.1", temperature=0.0),
    })
    assert "temperature" not in factory.kwargs_for("judge")
    assert factory.kwargs_for("task")["temperature"] == 0.0
    roles = factory.describe()["roles"]
    assert roles["judge"]["temperature"] is None
    assert roles["task"]["temperature"] == 0.0


def test_runtime_rejection_drops_temperature_and_retries(monkeypatch):
    seen = []

    def fake_call(self, *args, **kwargs):
        seen.append(self.kwargs.get("temperature"))
        if self.kwargs.get("temperature") is not None:
            raise RuntimeError("Unsupported parameter: 'temperature' is not supported with this model.")
        return ["ok"]

    monkeypatch.setattr(dspy.LM, "__call__", fake_call)
    budget = CallBudget()
    lm = BudgetedLM("openai/some-future-model", role="judge", budget=budget, temperature=0.0)
    assert lm("hi") == ["ok"]
    assert seen == [0.0, None]
    assert lm.dropped_temperature
    assert budget.snapshot()["failures"] == {}
    assert lm("again") == ["ok"]  # stays dropped; no further rejection
    assert seen == [0.0, None, None]


def test_unrelated_errors_still_raise(monkeypatch):
    def fake_call(self, *args, **kwargs):
        raise RuntimeError("rate limited")

    monkeypatch.setattr(dspy.LM, "__call__", fake_call)
    budget = CallBudget()
    lm = BudgetedLM("openai/gpt-4.1", role="judge", budget=budget, temperature=0.0)
    with pytest.raises(RuntimeError, match="rate limited"):
        lm("hi")
    assert budget.snapshot()["failures"] == {"judge": {"RuntimeError": 1}}
    assert lm.kwargs.get("temperature") == 0.0


def test_concurrent_calls_all_retry_after_one_drops_temperature(monkeypatch):
    import threading

    both_sent = threading.Barrier(2, timeout=5)

    def fake_call(self, *args, **kwargs):
        if self.kwargs.get("temperature") is None:
            return ["ok"]
        both_sent.wait()  # both calls are in flight with the rejected setting
        raise RuntimeError("Unsupported parameter: 'temperature' is not supported with this model.")

    monkeypatch.setattr(dspy.LM, "__call__", fake_call)
    budget = CallBudget()
    lm = BudgetedLM("openai/some-future-model", role="judge", budget=budget, temperature=0.0)
    results = []
    threads = [threading.Thread(target=lambda: results.append(lm("hi"))) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results == [["ok"], ["ok"]]
    assert budget.snapshot()["failures"] == {}

def _request(temperature):
    return Request("openai/some-future-model", Message.user("hi"), config=Config(temperature=temperature))


def _reject_if_temperature(request):
    if request.config.temperature is not None:
        raise RuntimeError("Unsupported parameter: 'temperature' is not supported with this model.")
    return ["ok"]


def test_request_carried_temperature_is_stripped_on_retry(monkeypatch):
    """dspy.Predict passes a Request whose config holds the temperature."""
    seen = []

    def fake_call(self, prompt=None, **kwargs):
        seen.append(prompt.config.temperature)
        return _reject_if_temperature(prompt)

    monkeypatch.setattr(dspy.LM, "__call__", fake_call)
    budget = CallBudget()
    lm = BudgetedLM("openai/some-future-model", role="judge", budget=budget, temperature=0.0)
    assert lm(_request(0.0)) == ["ok"]
    assert seen == [0.0, None]
    assert budget.snapshot()["failures"] == {}


def test_request_carried_temperature_is_stripped_on_async_retry(monkeypatch):
    import asyncio

    seen = []

    async def fake_acall(self, prompt=None, **kwargs):
        seen.append(prompt.config.temperature)
        return _reject_if_temperature(prompt)

    monkeypatch.setattr(dspy.LM, "acall", fake_acall)
    lm = BudgetedLM("openai/some-future-model", role="judge", budget=CallBudget(), temperature=0.0)
    assert asyncio.run(lm.acall(_request(0.0))) == ["ok"]
    assert seen == [0.0, None]


def test_concurrent_request_calls_all_retry(monkeypatch):
    import threading

    both_sent = threading.Barrier(2, timeout=5)

    def fake_call(self, prompt=None, **kwargs):
        if prompt.config.temperature is not None:
            both_sent.wait()
        return _reject_if_temperature(prompt)

    monkeypatch.setattr(dspy.LM, "__call__", fake_call)
    lm = BudgetedLM("openai/some-future-model", role="judge", budget=CallBudget(), temperature=0.0)
    results = []
    threads = [threading.Thread(target=lambda: results.append(lm(_request(0.0)))) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results == [["ok"], ["ok"]]


def test_request_without_temperature_does_not_trigger_retry(monkeypatch):
    def fake_call(self, prompt=None, **kwargs):
        raise RuntimeError("Unsupported parameter: 'temperature' is not supported with this model.")

    monkeypatch.setattr(dspy.LM, "__call__", fake_call)
    lm = BudgetedLM("openai/some-future-model", role="judge", budget=CallBudget(), temperature=0.0)
    with pytest.raises(RuntimeError):
        lm(_request(None))
