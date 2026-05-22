# CRD LLMDeployment vLLM

## Описание

Kubernetes-оператор на `kopf` и CRD-ресурсы для управления runtime-деплойментами моделей (`LLMDeployment`) и маршрутами (`TrafficRoute`).

## Основные возможности

- reconcile `LLMDeployment` в Deployment/Service объекты
- reconcile `TrafficRoute` в routing-ресурсы
- обработка create/update/delete lifecycle событий
- поддержка GPU/CPU режимов для inference workload

## Структура проекта

- `controller.py` - код оператора
- `crd-definition.yaml` - CRD `LLMDeployment`
- `trafficroute-crd-definition.yaml` - CRD `TrafficRoute`
- `deploy/` - runtime, build/deploy/delete скрипты
- `scripts/` - smoke и служебные проверки

## Быстрый старт

1. Установить зависимости:
   `pip install -r requirements.txt`
2. Запустить оператор локально:
   `python controller.py`

## Деплой в кластер

- `deploy/deploy-from-scratch.sh`
- `deploy/rebuild-delete-deploy.sh`
- `deploy/delete-all.sh`
