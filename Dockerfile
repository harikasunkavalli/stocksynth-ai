# StockSynth AI - one container serving the API and the built website (CPU only).
# Works on Render (free plan, 512 MB), Hugging Face Spaces and any Docker host.
# PyTorch is NOT installed: the trained VAE is sampled with NumPy from saved_models/vae_numpy.npz
# (exported from vae.pt by `python -m training.export_vae_numpy`), which keeps memory low.
# Build the website first (npm run build in frontend/) so frontend/dist exists; deploy/make_site.ps1 does both.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PORT=10000 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2

RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY --chown=user backend/requirements-deploy.txt backend/
RUN pip install -r backend/requirements-deploy.txt

COPY --chown=user backend/app backend/app
COPY --chown=user backend/training backend/training
COPY --chown=user backend/saved_models backend/saved_models
COPY --chown=user backend/datasets backend/datasets
COPY --chown=user frontend/dist frontend/dist

USER user
EXPOSE 10000
# One worker: the news-source rate limit is kept in memory, and one process keeps memory low.
CMD ["sh", "-c", "python -m uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port ${PORT:-10000} --workers 1"]
