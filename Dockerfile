FROM python:3.10-slim

ARG RUN_ID
WORKDIR /5

COPY . .

RUN echo "Downloading model for Run ID: ${RUN_ID}" > model_info.txt

COPY . .

CMD ["echo", "Succeeded"]