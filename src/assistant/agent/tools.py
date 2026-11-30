"""Инструменты агента. Требование FR-6."""

import re
from collections.abc import Callable

from assistant.graphrag.search import global_search, local_search
from assistant.infra.erp_client import ErpClient, ErpNotFound, ErpRejected
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import KnowledgeBase

WAREHOUSES = ["Москва", "Санкт-Петербург", "Казань", "Новосибирск"]
_PART_PATTERN = re.compile(r"P-\d{4}[A-Z]?")

_PART_SCHEMA = {"type": "string", "description": "Номер детали, например P-1042B"}
_WAREHOUSE_SCHEMA = {"type": "string", "enum": WAREHOUSES}
_QUESTION_SCHEMA = {"type": "string", "description": "Вопрос пользователя"}


def _tool_schema(name: str, description: str, properties: dict, required: list[str]) -> dict:
    """Описывает функцию в формате function calling."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


TOOL_SCHEMAS: list[dict] = [
    _tool_schema(
        "search_knowledge",
        "Ищет конкретные факты о модели, коде ошибки, детали и замене в графе знаний.",
        {"question": _QUESTION_SCHEMA},
        ["question"],
    ),
    _tool_schema(
        "summarize_topic",
        "Отвечает на обзорные вопросы по сводкам сообществ графа знаний.",
        {"question": _QUESTION_SCHEMA},
        ["question"],
    ),
    _tool_schema(
        "check_stock",
        "Проверяет остаток детали на указанном складе ERP.",
        {"part_id": _PART_SCHEMA, "warehouse": _WAREHOUSE_SCHEMA},
        ["part_id", "warehouse"],
    ),
    _tool_schema(
        "get_price",
        "Получает цену детали и признак снятия с производства из ERP.",
        {"part_id": _PART_SCHEMA},
        ["part_id"],
    ),
    _tool_schema(
        "create_service_order",
        "Создаёт сервисный заказ в ERP. Вызывать только после подтверждения пользователем.",
        {
            "part_id": _PART_SCHEMA,
            "warehouse": _WAREHOUSE_SCHEMA,
            "qty": {"type": "integer", "minimum": 1},
            "model": {"type": "string", "description": "Модель оборудования, например AR-210"},
        },
        ["part_id", "warehouse", "qty", "model"],
    ),
]


def build_tools(kb: KnowledgeBase, llm: LLMClient, erp: ErpClient) -> dict[str, Callable[..., dict]]:
    """Собирает инструменты поиска и ERP с проверкой аргументов.

    Отсутствующие данные (ErpNotFound) и отказ ERP (ErpRejected) превращаются в
    словари с ошибкой. ErpUnavailable передаётся агенту для повторных попыток.
    """

    def valid_part(part_id: str) -> bool:
        return isinstance(part_id, str) and _PART_PATTERN.fullmatch(part_id) is not None

    def valid_warehouse(warehouse: str) -> bool:
        return isinstance(warehouse, str) and warehouse in WAREHOUSES

    def erp_error(exc: ErpNotFound | ErpRejected) -> dict:
        if isinstance(exc, ErpNotFound):
            return {"error": f"Данных нет в ERP: {exc}"}
        return {"error": f"ERP отклонила запрос: {exc}"}

    def search_knowledge(question: str) -> dict:
        if not isinstance(question, str) or not question.strip():
            return {"error": "Вопрос не указан"}
        answer = local_search(question, kb, llm)
        return {
            "answer": answer.text,
            "facts": answer.facts,
            "sources": answer.sources,
            "refused": answer.refused,
        }

    def summarize_topic(question: str) -> dict:
        if not isinstance(question, str) or not question.strip():
            return {"error": "Вопрос не указан"}
        answer = global_search(question, kb, llm)
        return {
            "answer": answer.text,
            "sources": answer.sources,
            "refused": answer.refused,
        }

    def check_stock(part_id: str, warehouse: str) -> dict:
        if not valid_part(part_id):
            return {"error": "Некорректный номер детали"}
        if not valid_warehouse(warehouse):
            return {"error": "Неизвестный склад"}
        try:
            return erp.get_stock(part_id, warehouse)
        except (ErpNotFound, ErpRejected) as exc:
            return erp_error(exc)

    def get_price(part_id: str) -> dict:
        if not valid_part(part_id):
            return {"error": "Некорректный номер детали"}
        try:
            return erp.get_price(part_id)
        except (ErpNotFound, ErpRejected) as exc:
            return erp_error(exc)

    def create_service_order(part_id: str, warehouse: str, qty: int, model: str) -> dict:
        if not valid_part(part_id):
            return {"error": "Некорректный номер детали"}
        if not valid_warehouse(warehouse):
            return {"error": "Неизвестный склад"}
        if type(qty) is not int or qty <= 0:
            return {"error": "Количество должно быть положительным целым числом"}
        if not isinstance(model, str) or not model.strip():
            return {"error": "Не указана модель оборудования"}
        try:
            return erp.create_order(part_id, warehouse, qty, model)
        except (ErpNotFound, ErpRejected) as exc:
            return erp_error(exc)

    return {
        "search_knowledge": search_knowledge,
        "summarize_topic": summarize_topic,
        "check_stock": check_stock,
        "get_price": get_price,
        "create_service_order": create_service_order,
    }
