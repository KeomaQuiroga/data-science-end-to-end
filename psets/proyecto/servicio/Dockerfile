# docker build -f servicio/Dockerfile -t m5-pronostico .
# docker run --rm -p 8000:8000 m5-pronostico
FROM python:3.11-slim
WORKDIR /app
COPY servicio/requirements.txt servicio/requirements.txt
RUN pip install --no-cache-dir -r servicio/requirements.txt
COPY modelado/pipeline_proyecto.py modelado/
COPY servicio/api.py servicio/deriva.py servicio/modelo.joblib servicio/modelo_version.txt servicio/referencia_deriva.json servicio/
EXPOSE 8000
CMD ["uvicorn", "servicio.api:app", "--host", "0.0.0.0", "--port", "8000"]
