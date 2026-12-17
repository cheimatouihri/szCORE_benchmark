# SzCORE benchmark image of our Detach-ROCKET Ensemble (Shou et al. 2025): majority vote of the 5 fold models, from SzCORE's template.Dockerfile.
# build (from algorithms/shou2025_rocket/): docker build --platform linux/amd64 -f szcore/docker/Dockerfile -t <image> .
# run: docker run -v <edf dir>:/data -v <out dir>:/output -e INPUT=<file.edf> -e OUTPUT=<file.tsv> <image>
FROM python:3.10-slim AS deps

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp NUMBA_CACHE_DIR=/tmp/numba MPLCONFIGDIR=/tmp/mpl
WORKDIR /app

RUN adduser --disabled-password --gecos "" --home /nonexistent --shell /sbin/nologin --no-create-home --uid 10001 appuser

# the versions of requirements.txt that prediction needs; torch without CUDA
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu torch==2.5.1+cpu \
        numpy==1.24.3 scikit-learn==1.5.2 scipy==1.13.1 pandas==2.2.3 sktime==0.34.0 numba mne==1.9.0 joblib \
        matplotlib epilepsy2bids==0.0.7

FROM deps
COPY upstream/detach_rocket upstream/detach_rocket
COPY szcore/szcore_predict.py algo/szcore_predict.py
COPY szcore/docker/main.py algo/__main__.py
RUN touch algo/__init__.py
COPY models/detach_ensemble_1208_092456_split_*.pkl models/

USER appuser
VOLUME ["/data"]
VOLUME ["/output"]
ENV INPUT="" OUTPUT=""
CMD ["sh", "-c", "python3 -m algo \"/data/${INPUT}\" \"/output/${OUTPUT}\""]
