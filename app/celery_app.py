"""Celery application. Broker + result backend both on Redis DB index 1
(REDIS_URL), kept separate from the crawler service which uses index 0.
"""
import os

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
    # Surface failures explicitly; do not silently retry a half-finished run.
    task_acks_late=True,
    # scientist-mode runs a heavy GPU pipeline that spawns subprocesses and can
    # leak memory; recycle the worker process after each task.
    worker_max_tasks_per_child=int(os.getenv("CELERY_MAX_TASKS_PER_CHILD", "1")),
    # scientist-mode jobs run for hours (RAG jobs finish in minutes). Ceiling is
    # generous but bounded so a wedged run can't pin a worker forever.
    task_time_limit=int(os.getenv("CELERY_TASK_TIME_LIMIT", str(60 * 60 * 8))),
    task_soft_time_limit=int(os.getenv("CELERY_TASK_SOFT_TIME_LIMIT", str(60 * 60 * 7))),
)

# Ensure the task module is imported so the task registers with the worker.
celery_app.autodiscover_tasks(["app"])
import app.tasks  # noqa: E402,F401
