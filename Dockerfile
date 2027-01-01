FROM python:3.12-slim AS base
WORKDIR /app
# PyTorch's build for the CPU: the server has no GPU, and the CUDA build is gigabytes bigger.
RUN pip install --no-cache-dir torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
ENV HOST=0.0.0.0

# The completions API: docker build --target server -t mvgpt-server .
FROM base AS server
COPY serve/requirements-server.txt .
RUN pip install --no-cache-dir -r requirements-server.txt
# The server, and the tokenizer from the package, at the path it imports it by.
COPY mvgpt/__init__.py mvgpt/tokenizer.py mvgpt/sampling.py mvgpt/
COPY serve/server.py .
EXPOSE 8000
CMD ["python", "server.py"]

# The Gradio app. It's the last stage, so it's what docker build makes without a --target.
FROM base AS app
COPY serve/requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt
COPY mvgpt/__init__.py mvgpt/tokenizer.py mvgpt/sampling.py mvgpt/
COPY serve/app.py .
EXPOSE 7860
CMD ["python", "app.py"]
