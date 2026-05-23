# CRD LLMDeployment vLLM

[HSE-LLM-PROJECT-2026/CRD-LLMDeployment-vllm](https://github.com/HSE-LLM-PROJECT-2026/CRD-LLMDeployment-vllm)

## Описание

Kubernetes operator на `kopf` и CRD-ресурсы для запуска LLM-сервисов в runtime-кластерах. Через `LLMDeployment` описывается модель и параметры запуска, через `TrafficRoute` — логический маршрут и распределение трафика.

## Основные возможности

- CRD `LLMDeployment` для декларативного запуска модели
- CRD `TrafficRoute` для маршрутизации трафика
- reconcile в Kubernetes Deployment и Service
- поддержка CPU/GPU режимов
- обработка create/update/delete lifecycle событий
- runtime checks и status updates для deployment

## Структура проекта

- `controller.py` — код kopf-оператора
- `crd-definition.yaml` — описание CRD `LLMDeployment`
- `trafficroute-crd-definition.yaml` — описание CRD `TrafficRoute`
- `deploy/` — runtime-манифесты, RBAC и deploy-скрипты
- `example-deployment*.yaml` — примеры LLMDeployment
- `scripts/` — smoke-проверки
- `requirements.txt` — зависимости Python

## Быстрый старт локально

```bash
pip install -r requirements.txt
python controller.py
```

Обычно оператор запускается внутри Kubernetes, поэтому локальный запуск нужен в основном для отладки.

## Деплой в Kubernetes

```bash
cd deploy
./deploy-from-scratch.sh
```

Полная пересборка и переустановка:

```bash
cd deploy
./rebuild-delete-deploy.sh
```

## Пример CRD

```bash
kubectl apply -f example-deployment-smollm2-cpu.yaml
kubectl get llmdeployments.llm.platform -n hse-llm-project
```

## Автор

Igor Malysh
