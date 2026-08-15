FROM python:3.11-slim AS runtime
WORKDIR /station
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

FROM runtime AS demo-builder
RUN pip install --no-cache-dir --no-deps onnx==1.18.0
COPY tools/build_demo_model.py .
RUN python build_demo_model.py /demo/panel-reference.onnx

FROM runtime
COPY --from=demo-builder /demo/panel-reference.onnx /station/demo/panel-reference.onnx
COPY station/ ./station/
COPY web/ ./web/
EXPOSE 8000
CMD ["uvicorn","station.server:app","--host","0.0.0.0","--port","8000"]
