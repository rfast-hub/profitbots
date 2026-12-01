FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml ./
COPY evolab ./evolab
RUN pip install --no-cache-dir .
ENV PYTHONUNBUFFERED=1
VOLUME /app/data
CMD ["evolab", "-c", "config.yaml", "run"]
