# prompt_versioning — multi-stage production Dockerfile
FROM python:3.12-slim AS builder
WORKDIR /build
COPY requirements.txt .
RUN pip install --no-cache-dir --target=/wheels -r requirements.txt

FROM python:3.12-slim AS runtime
WORKDIR /app
RUN groupadd -r appgroup && useradd -r -g appgroup appuser
COPY --from=builder /wheels /usr/local/lib/python3.12/site-packages
# The repository root is the `prompt_versioning` package, so it goes in a folder of that name.
COPY . ./prompt_versioning/
RUN chown -R appuser:appgroup /app
USER appuser
CMD ["python", "-m", "prompt_versioning.examples.prompt_registry.main"]
