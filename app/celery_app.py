"""Celery application. Broker + result backend both on Redis DB index 1
(REDIS_URL), kept separate from the crawler service which uses index 0.
"""
from celery import Celery

from app.config import settings

celery_app = Celery(
    "deep_research",
    broker=settings.redis_url,
    backend=settings.redis_url,
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    task_track_started=True,
    # Jobs can take minutes; keep retries low and surface failures explicitly.
    task_acks_late=True,
    worker_max_tasks_per_child=50,
    # Hard ceiling so a wedged LLM/retrieval call can't pin a worker forever.
    task_time_limit=60 * 15,
    task_soft_time_limit=60 * 12,
)

# Ensure the task module is imported so the task registers with the worker.
celery_app.autodiscover_tasks(["app"])
import app.tasks  # noqa: E402,F401
