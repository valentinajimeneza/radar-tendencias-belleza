FROM python:3.10-slim

# lightgbm necesita la librería OpenMP del sistema
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces corre el contenedor con el usuario 1000 (plantilla oficial de Spaces con Docker)
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH
WORKDIR $HOME/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# Solo lo que la app necesita: el código, el módulo de señales y los datos ya puntuados
COPY --chown=user app.py tendencias.py ./
COPY --chown=user datos_app/ ./datos_app/

# Render (y otros servicios) indican el puerto en la variable PORT; sin ella se usa el 8501
EXPOSE 8501
CMD streamlit run app.py --server.port=${PORT:-8501} --server.address=0.0.0.0 --server.headless=true \
    --client.toolbarMode=viewer --browser.gatherUsageStats=false "--theme.primaryColor=#B4235A"
