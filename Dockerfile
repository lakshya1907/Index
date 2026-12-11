FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY requirements.txt .
COPY requirements/ requirements/
RUN pip install -r requirements.txt

COPY . .

# Run as an unprivileged user; uploads is the only directory the app writes to.
RUN useradd --create-home --uid 10001 index && mkdir -p uploads && chown index uploads
USER index

EXPOSE 8000 8001
# Default: the platform (migrate, then serve on $PORT, 8001 locally), so any host that
# runs the image gets the platform. The original console runs from the same image with
# `uvicorn main:app --port 8000` (the `api` service in docker-compose.yml).
CMD ["scripts/start-platform.sh"]
