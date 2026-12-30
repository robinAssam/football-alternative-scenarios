# The page and its API in one image, as it runs on Render. To try it:
#   docker build -t scenarios . && docker run -p 8000:8000 scenarios

FROM node:24-slim AS page
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

# The full Python image has git, which installing pitch-control needs.
FROM python:3.12 AS server
WORKDIR /app
RUN python -m venv /app/.venv
COPY pyproject.toml README.md requirements-server.txt ./
COPY src/ src/
RUN /app/.venv/bin/pip install --no-cache-dir -r requirements-server.txt

FROM python:3.12-slim
WORKDIR /app
COPY --from=server /app /app
COPY data/sample/ data/sample/
COPY data/tracked/ data/tracked/
COPY data/clips/ data/clips/
COPY --from=page /web/dist web/dist
RUN useradd --no-create-home app
USER app
# One thread for the maths: a small server has less than one core.
ENV PATH="/app/.venv/bin:$PATH" OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp
# Render says which port to use. "exec" lets the server hear the signal to stop.
CMD ["sh", "-c", "exec uvicorn football_no_options.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
