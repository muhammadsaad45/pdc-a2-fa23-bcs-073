FROM python:3.12-slim
WORKDIR /srv
# CPU-only PyTorch keeps the image around 1 GB (GPU wheels are several GB)
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY app/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app/app.py .
# the model changes on every deploy, so copy it last (fast rebuilds and pushes)
COPY model/ model/
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
