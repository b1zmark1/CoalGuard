# CoalGuard API (FastAPI + SQLite)

Запуск (локально)
1) Создай venv: `python -m venv venv && venv\Scripts\activate` (или `source venv/bin/activate`).
2) Установи зависимости: `pip install -r backend/requirements.txt`.
3) (Опционально) подключи модель из MLflow: выставь `MLFLOW_RUN_ID=<run_id>` и `MODEL_THRESHOLD=0.5` (или свой порог), при необходимости `MLFLOW_ARTIFACT_PATH=cat_model`.
4) Запусти сервер: `uvicorn backend.main:app --reload`.
5) Swagger: `http://127.0.0.1:8000/docs`.

База: `backend/db.sqlite3` создается автоматически на старте, с демо-данными.

Основные endpoints
- `GET /stacks` — список штабелей с флагом риска 3 суток.
- `GET /forecast?stack_id=` — календарь рисков (агрегирует по датам, возвращает риск и список stack_id).
- `GET /climate?stack_id=` — таймсерии температуры/погоды для выбранного штабеля.
- `GET /metrics` — Recall/Precision/F1 по штабелям.
- `POST /predict` — инференс CatBoost из MLflow (нужен `MLFLOW_RUN_ID`), принимает JSON с `features` словарем.
- `GET /users`, `POST /users` — управление пользователями (простые CRUD операции).
- `POST /upload` — прием CSV (UploadFile), запись истории загрузок.
- `GET /upload/history` — история загрузок.
- `GET /health` — проверка живости.

Интеграция с фронтом
- В `frontend/app.js` замените демо-массивы вызовами этих endpoints.
- Для загрузок используйте `POST /upload` (multipart/form-data) и затем `GET /upload/history`.
- Графики и метрики могут брать данные из `/metrics`, календарь — из `/forecast`, таблица штабелей — `/stacks`, график климата — `/climate`.
