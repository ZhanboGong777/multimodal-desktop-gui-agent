FROM debian:bookworm-slim
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    python3-venv python3-tk xvfb xauth xdotool openbox tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/week8 && /opt/week8/bin/pip install --no-cache-dir \
    mss Pillow PyAutoGUI PyYAML pydantic pytesseract opencv-python-headless
RUN /opt/week8/bin/pip install --no-cache-dir openai
ENV PATH="/opt/week8/bin:${PATH}" PYTHONPATH=/repo/src PYTHONDONTWRITEBYTECODE=1
WORKDIR /repo
