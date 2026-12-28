"""Настройки поддерживаемых провайдеров LLM.

Profile хранит имя провайдера, URL API, модель, имя переменной окружения
с ключом и версию промпта. Фиксированные профили — Groq и Gemini; в
предусмотренной резервной цепочке Groq является основным провайдером.

1. header() формирует идентификатор конфигурации для отдельного журнала,
   client() создаёт HTTP-клиент с таймаутом и авторизацией из окружения.
2. profile_keys_ready() проверяет наличие и допустимый формат ключей,
   legacy_allowed() ограничивает ручное указание HTTPS API.
3. payload_for() формирует запрос с версией промпта и параметрами профиля.
   explain() строит итоговое объяснение из подтверждённых фактов Python.

Оператор явно подтверждает бесплатный проект. Наличие ключа не доказывает
текущий тариф, доступность API или остаток квоты. Секреты не выводятся.
"""

import os
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

import httpx

from app.model import prompt
from app.rules import Action, Facts

V2 = (
    "Перед выбором действия:\n"
    "1. Отдельно проверь каждый комментарий. «Покупатель сообщил, что "
    "рассчитался целиком» — заявление о полной оплате даже без "
    "подтверждения, при расхождении с банком или нулевом покрываемом "
    "остатке. Скопируй ID такого комментария в payment_claim_id и "
    "source_ids независимо от действия.\n"
    "2. Долг определяй по client_debt_minor, покрытие — по "
    "uncovered_minor. Факторинг не доказывает оплату клиентом. Не "
    "утверждай поступление или покрытие без подтверждения.\n"
    "3. При uncovered_minor > 0, подтверждённых документах и заявлении "
    "о полной оплате выбери verify_payment до проверки due.\n"
    "4. Проверь четыре поля и допустимость всех ссылок.\n"
    "\n"
)


@dataclass(frozen=True)
class Profile:
    name: str
    url: str
    model: str
    env: str
    version: str

    def header(self) -> dict[str, str]:
        return dict(
            mode="live",
            provider=self.name,
            model=self.model,
            endpoint=sha256(self.url.encode()).hexdigest(),
            prompt_version=self.version,
        )

    def client(self) -> httpx.Client:
        return httpx.Client(
            base_url=self.url,
            timeout=60,
            headers={"Authorization": "Bearer " + os.environ[self.env]},
        )


GROQ = Profile(
    "groq",
    "https://api.groq.com/openai/v1/",
    "openai/gpt-oss-120b",
    "GROQ_API_KEY",
    "groq-v2",
)
GEMINI = Profile(
    "gemini",
    "https://generativelanguage.googleapis.com/v1beta/openai/",
    "gemini-3-flash-preview",
    "OPENAI_API_KEY",
    "gemini-v1",
)
PROFILES = {p.name: p for p in (GROQ, GEMINI)}


def profile_keys_ready(backup: bool, profile: Profile) -> bool:
    key = os.getenv(profile.env, "")
    if not key.isascii() or not key.isprintable() or " " in key or not key:
        return False
    if os.getenv(GEMINI.env) == os.getenv(GROQ.env):
        return False
    return not backup or (
        profile == GROQ and profile_keys_ready(False, GEMINI)
    )


def legacy_allowed(url: httpx.URL, model: str) -> bool:
    return bool(
        url.scheme == "https"
        and url.host
        and url.host.rstrip(".").lower()
        not in {httpx.URL(p.url).host for p in PROFILES.values()}
        and model not in {p.model for p in PROFILES.values()}
        and not url.userinfo
        and not url.query
        and not url.fragment
    )


def payload_for(f: Facts, header: dict[str, str]) -> dict[str, Any]:
    body = prompt(f, header["model"])
    if "provider" in header:
        profile = PROFILES.get(header["provider"])
        if not profile or header != profile.header():
            raise ValueError("Unexpected provider configuration")
        if profile == GROQ:
            system = body["messages"][0]
            system["content"] = system["content"].replace(
                "Приоритет:", V2 + "Приоритет:", 1
            )
            body["max_completion_tokens"] = 2048
    return body


def explain(f: Facts, claim: str | None) -> str:
    reason = {
        Action.NO_URGENCY: (
            "Собственные средства покрыты, долг клиента остаётся."
            if (f.client_debt_minor or 0) > 0
            else "Положительного долга клиента нет."
        ),
        Action.REQUEST_DOCUMENTS: "Получение документов не подтверждено.",
        Action.CONTACT_CLIENT: "Срок наступил, долг клиента остаётся.",
        Action.WAIT: "Срок оплаты ещё не наступил.",
        Action.VERIFY_PAYMENT: "Банк не подтверждает полную оплату.",
    }[f.action(claim)]
    if claim:
        reason = (
            "Модель отметила заявление о полной оплате в комментарии. "
            + reason
        )
    return reason
