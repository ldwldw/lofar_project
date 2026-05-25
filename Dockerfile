FROM python:3.10-slim

ENV MPLBACKEND=Agg

WORKDIR /app

# 系统依赖（必须）
RUN apt-get update && apt-get install -y \
    gcc g++ \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["python", "main.py"]
