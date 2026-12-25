FROM python:3.12-slim

WORKDIR app/

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY model/ ./model/
COPY src/ ./src/

EXPOSE 8000

ENTRYPOINT ["uvicorn", "src.app:app"]
CMD ["--host", "0.0.0.0", "--port", "8000"]
