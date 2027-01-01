FROM node:22-slim AS web
WORKDIR /web
COPY web/package.json ./
RUN npm install --no-fund --no-audit
COPY web ./
RUN npm run build

FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY quantenv ./quantenv
COPY server ./server
COPY data ./data
COPY --from=web /web/dist ./web/dist
USER nobody
ENV HOME=/tmp PORT=8000 PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["python", "-m", "server.app"]
