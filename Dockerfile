FROM python:3.11-slim
WORKDIR /lab
# Fail quickly on DNS errors instead of retrying for several minutes.
ENV PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_DEFAULT_TIMEOUT=15 PIP_RETRIES=2
COPY requirements*.txt ./
RUN pip install --no-cache-dir -r requirements-model.txt
COPY app ./app
CMD ["uvicorn","app.main:app","--host","0.0.0.0","--port","8000"]
