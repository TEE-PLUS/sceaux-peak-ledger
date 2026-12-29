FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /bin/

WORKDIR /app

COPY requirements.txt .

RUN uv pip install --system --no-cache --torch-backend cpu -r requirements.txt

COPY . .

ENV STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
EXPOSE 8501

CMD ["python", "-m", "streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
