from types import SimpleNamespace

import httpx
import openai

from llm import Settings, answer_from_context, is_retryable, one_line_summary

SETTINGS = Settings(base_url="http://proxy", api_key="k", model="terra")


class FakeChat:
    def __init__(self, reply="  an answer  "):
        self.kwargs = None
        self.reply = reply
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.reply))])


def test_answer_sends_question_and_numbered_context():
    fake = FakeChat()
    answer, used = answer_from_context("What is it?", ["alpha", "beta"], settings=SETTINGS, client=fake)
    user = fake.kwargs["messages"][-1]["content"]
    assert "[1] alpha" in user and "[2] beta" in user and "What is it?" in user
    assert "temperature" not in fake.kwargs
    assert fake.kwargs["model"] == "terra"
    assert answer == "an answer"
    assert used == []


def test_answer_reports_which_passages_were_used():
    fake = FakeChat(reply="Refunds within 45 days.\nUsed: 2, 3")
    answer, used = answer_from_context("q", ["a", "b", "c"], settings=SETTINGS, client=fake)
    assert answer == "Refunds within 45 days."
    assert used == [2, 3]
    assert "Used:" in fake.kwargs["messages"][0]["content"]


def test_answer_ignores_used_numbers_outside_the_context():
    fake = FakeChat(reply="Answer.\nUsed: 1, 9")
    assert answer_from_context("q", ["a", "b"], settings=SETTINGS, client=fake) == ("Answer.", [1])


def test_answer_prompt_has_exact_not_yet_sentence():
    fake = FakeChat()
    answer_from_context("q", ["c"], settings=SETTINGS, client=fake)
    assert "I don't have that in the documents yet." in fake.kwargs["messages"][0]["content"]


def test_one_line_summary_uses_short_max_tokens():
    fake = FakeChat()
    one_line_summary("some text", settings=SETTINGS, client=fake)
    assert fake.kwargs["max_tokens"] == 60


def _response(status):
    return httpx.Response(status, request=httpx.Request("POST", "http://x"))


def test_is_retryable_rejects_auth_and_bad_request():
    assert not is_retryable(openai.AuthenticationError("no", response=_response(401), body=None))
    assert not is_retryable(openai.BadRequestError("bad", response=_response(400), body=None))


def test_is_retryable_accepts_timeout():
    assert is_retryable(openai.APITimeoutError(request=httpx.Request("POST", "http://x")))
