# 사용법은 README의 "도커로 실행"을 보세요.
FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends chromium fonts-nanum && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements-lock.txt .
RUN pip install --no-cache-dir -r requirements-lock.txt
COPY . .
RUN useradd --create-home analyst && chown -R analyst /app
USER analyst
ENV PYTHONUTF8=1 REPORT_BROWSER=/usr/bin/chromium
CMD ["python", "run_all.py"]
