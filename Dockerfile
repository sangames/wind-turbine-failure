FROM python:3.13-slim
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
COPY models ./models
RUN pip install --no-cache-dir -e . && useradd --create-home app
USER app
EXPOSE 8000
CMD ["uvicorn", "turbine.api:app", "--host", "0.0.0.0", "--port", "8000"]
