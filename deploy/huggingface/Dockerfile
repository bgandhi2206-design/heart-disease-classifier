FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860

RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user api.py main.py predict.py run.py ./
COPY --chown=user src ./src
COPY --chown=user web ./web
COPY --chown=user data ./data
COPY --chown=user models ./models
COPY --chown=user outputs ./outputs

USER user
EXPOSE 7860

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "7860"]
