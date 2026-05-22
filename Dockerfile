FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    WATCH_NAMESPACE=hse-llm-project \
    LOG_TO_FILE=true \
    LOG_FILE_PATH=/tmp/llmdeployment-vllm-controller.log \
    LOG_FILE_MAX_BYTES=10485760 \
    LOG_FILE_BACKUP_COUNT=3 \
    USER=llmdeployment \
    LOGNAME=llmdeployment

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY controller.py /app/controller.py

USER 65532:65532

EXPOSE 9090

ENTRYPOINT ["/bin/sh", "-c", "kopf run --standalone --namespace ${WATCH_NAMESPACE} /app/controller.py"]
