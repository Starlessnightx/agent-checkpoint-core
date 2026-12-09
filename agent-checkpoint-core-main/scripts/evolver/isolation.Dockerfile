FROM docker:27-cli AS docker-cli
FROM python:3.12-slim
COPY --from=docker-cli /usr/local/bin/docker /usr/local/bin/docker
WORKDIR /opt/mini-evolver
COPY pyproject.toml README.md LICENSE.md ./
COPY src/ src/
RUN pip install --no-cache-dir '.[harbor]'
