FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
RUN apt-get update && apt-get install -y --no-install-recommends curl jq ripgrep tmux && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir mcp==2.4.1 jsonschema==4.26.0 bm25s==0.3.17 PyStemmer==3.2.1 numpy==2.5.5 PyYAML==6.0.5
COPY memory_server.py tools.yaml /opt/lifetrail/
RUN printf '#!/bin/sh\nexec /usr/local/bin/python3 /opt/lifetrail/memory_server.py "$@"\n' > /usr/local/bin/lifetrail-memory && chmod +x /usr/local/bin/lifetrail-memory
COPY current_time records.jsonl /memory/
WORKDIR /app
