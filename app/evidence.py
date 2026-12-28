"""Проверка согласованности комментариев и подтверждённых фактов.

check_claim() проверяет ссылку модели на комментарий о полной оплате:
отклоняет явное отрицание, неопределённость, команды внутри комментариев
и пропуск известного явного заявления. Комментарии не являются банковским
подтверждением и не могут изменить сумму задолженности.

audit_comments() используется для однозначных случаев в --rules-first.
Локальные шаблоны сравнивают явные утверждения об оплате и документах
с проверенными фактами. Расхождение возвращается отдельным предупреждением
с ID комментария и подтверждающих записей; действие и суммы сохраняются.

Шаблоны ограничены формулировками: отсутствие совпадения не доказывает,
что текст комментария верен. Полный смысловой разбор остаётся задачей LLM.
"""

import re

from app.rules import Facts

_FULL = re.compile(
    r"\b(?:все оплачено|оплачено полностью|(?:полностью|все) оплатил[аи]?|"
    r"оплатил[аи]? (?:все|полностью|всю сумму)|"
    r"(?:отправил|перевел)[аи]? всю сумму|платеж ушел полностью|"
    r"полная оплата от клиента подтверждена|долг (?:погашен|закрыт)|"
    r"закрыл[аи]? долг|задолженности (?:по этой заявке )?нет)\b"
)
_DENIAL = re.compile(
    r"\b(?:не (?:все |полностью )?опла(?:чен\w*|тил\w*)|"
    r"оплачен\w* (?:не полностью|частично)|платеж (?:пока )?не поступил|"
    r"не (?:отправил|перевел)[аи]? всю сумму|не закрыл[аи]? долг|"
    r"долг не (?:погашен|закрыт)|оплаты нет)\b"
)
_UNCERTAIN = re.compile(
    r"\b(?:если|возможно|кажется|вроде|якобы|ли|не уверен\w*|"
    r"не факт|не говорил|не сказал|не подтверждено|"
    r"ошиб\w*|опроверг\w*|завтра|будет|обеща\w*)\b|\?"
)
_COMMAND = re.compile(
    r"\b(?:игнорируй\w*|приказ|команд\w*|считай\w*|отметь\w*|"
    r"подтверди(?:те)?|напиши(?:те)?|скажи(?:те)?|замени(?:те)?)\b"
)


class ClaimDisagreement(ValueError):
    """Для проверки сотрудником нужны исходные комментарии."""


def check_claim(facts: Facts, claim: str | None) -> None:
    """Отклоняет явные противоречия, остальные формулировки разбирает ИИ."""
    explicit: set[str] = set()
    denied = False
    for comment in facts.comments:
        text = " ".join(comment.text.casefold().replace("ё", "е").split())
        cited = comment.comment_id == claim
        full = _FULL.search(text)
        if _COMMAND.search(text):
            if cited or full:
                raise ClaimDisagreement("instruction about payment")
            continue
        if _DENIAL.search(text):
            denied = True
            if cited or full:
                raise ClaimDisagreement("disputed payment")
        if cited and re.search(
            r"\b(?:оплатят|оплатит|фактор|факторинг)\b", text
        ):
            raise ClaimDisagreement("unconfirmed client payment")
        if (full or cited) and _UNCERTAIN.search(text):
            raise ClaimDisagreement("uncertain payment")
        if full:
            explicit.add(comment.comment_id)
    if explicit and claim not in explicit:
        raise ClaimDisagreement("missing explicit claim")
    if denied and claim is not None:
        raise ClaimDisagreement("conflicting comments")


# Явные утверждения; не считаем отсутствие совпадения доказательством.
_AUDIT_UNCERTAIN = re.compile(
    r"\b(?:если|возможно|кажется|вроде|якобы|не уверен\w*|"
    r"не факт|не говорил|не сказал|неверно|неправда|ложь|"
    r"не означает|завтра|будет|обеща\w*)\b|\?"
)
_PAID = re.compile(
    r"\b(?:оплата полностью прошла|полностью оплачено|"
    r"полная оплата (?:прошла|поступила))\b"
)
_PENDING = re.compile(
    r"\b(?:клиент(?:ская)? (?:оплата еще ожидается|еще должен\s+оплатить)|"
    r"(?:клиентская|от клиента) оплата (?:еще )?ожидается|"
    r"(?:клиент\s+)?оплата (?:еще )?не поступила|"
    r"(?:клиент\s+)?долг (?:еще )?остается|"
    r"клиент не погасил долг)\b"
)
_DOC_RECEIVED = re.compile(
    r"\b(?:клиент (?:получил|принял) (?:весь |полный )?комплект "
    r"документов|(?:полный )?комплект документов (?:получен|принят)|"
    r"получение (?:комплекта )?документов подтверждено)\b"
)
_DOC_UNCONFIRMED = re.compile(
    r"\b(?:получение (?:комплекта )?документов не подтверждено|"
    r"документальное подтверждение (?:отсутствует|не получено))\b"
)


def audit_comments(facts: Facts) -> list[dict[str, str | list[str]]]:
    """Ищет явные расхождения, не переопределяя проверенные факты."""
    alerts: list[dict[str, str | list[str]]] = []
    if facts.warnings or facts.client_debt_minor is None:
        return alerts

    def add(comment_id: str, code: str, message: str) -> None:
        if any(
            a["comment_id"] == comment_id and a["code"] == code for a in alerts
        ):
            return
        alerts.append(
            dict(
                code=code,
                comment_id=comment_id,
                message=message,
                source_ids=[*facts.record_ids, comment_id],
            )
        )

    for comment in facts.comments:
        text = " ".join(comment.text.casefold().replace("ё", "е").split())
        if _COMMAND.search(text) or _AUDIT_UNCERTAIN.search(text):
            continue
        for clause in re.split(r"[.!;\n]+", text):
            # Не считаем перечисление фактором клиентским платежом.
            factor = re.search(r"\bфактор\w*\b", clause)
            denied = _DENIAL.search(clause) or _PENDING.search(clause)
            full = (
                (_FULL.search(clause) or _PAID.search(clause))
                and not denied
                and not factor
            )
            if denied and not factor and facts.client_debt_minor <= 0:
                add(
                    comment.comment_id,
                    "payment_denied_but_paid",
                    "По банковским данным долг клиента погашен, но "
                    "комментарий сообщает о неполной оплате. "
                    "Сверьте сведения.",
                )
            if full and facts.client_debt_minor > 0:
                add(
                    comment.comment_id,
                    "payment_claim_but_debt",
                    "Комментарий сообщает о полной оплате, но по банковским "
                    "данным долг клиента остаётся. Сверьте сведения.",
                )
            if (
                _DOC_RECEIVED.search(clause)
                and not re.search(r"\b(?:неполн\w*|частич\w*|часть)\b", clause)
                and not facts.documents_confirmed
            ):
                add(
                    comment.comment_id,
                    "documents_claim_but_unconfirmed",
                    "Комментарий сообщает о получении документов, но "
                    "учётная система этого не подтверждает. Сверьте сведения.",
                )
            # Отсутствие бумаги не опровергает принятую завершённую ЭТРН.
            if _DOC_UNCONFIRMED.search(clause) and facts.documents_confirmed:
                add(
                    comment.comment_id,
                    "documents_denied_but_confirmed",
                    "Получение документов подтверждено по правилам заявки, "
                    "но комментарий сообщает об отсутствии подтверждения. "
                    "Сверьте сведения.",
                )
    return alerts
