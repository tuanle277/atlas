FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY atlas ./atlas
COPY apps ./apps
COPY configs ./configs
COPY examples ./examples

RUN pip install --no-cache-dir -e .

ENV ATLAS_ENV=paper
EXPOSE 9108

CMD ["python", "-m", "apps.paper_trader"]
