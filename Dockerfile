# ---------- Builder Stage ----------
FROM python:3.12-slim AS builder

# Install build tools for numpy, pandas, scikit-learn
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential gcc g++ \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements and build wheels
COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip wheel --no-cache-dir --no-deps -r requirements.txt -w /wheels

# ---------- Final Stage ----------
FROM python:3.12-slim

# Minimal runtime deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install prebuilt wheels
COPY --from=builder /wheels /wheels
RUN pip install --no-cache-dir /wheels/*

# Copy application code
COPY . .

# Expose FastAPI port
EXPOSE 8000

# Run JSON-only FastAPI API
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
