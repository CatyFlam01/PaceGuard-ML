FROM apache/airflow:2.10.5-python3.11 AS dependencies
USER root
RUN mkdir -p /opt/paceguard/.state /opt/paceguard/data /opt/ml \
    && chown -R airflow:0 /opt/paceguard /opt/ml \
    && apt-get update && apt-get install -y --no-install-recommends libgomp1 && apt-get clean
USER airflow
WORKDIR /opt/paceguard
# PyCaret, Flask and MLflow have their own Python, separate from the scheduler.
COPY --chown=airflow:0 requirements.txt .
RUN python -m venv /opt/ml \
    && /opt/ml/bin/python -m pip install --no-cache-dir -r requirements.txt \
    && /opt/ml/bin/python -m pip check

FROM dependencies AS application
ENV AIRFLOW__CORE__LOAD_EXAMPLES=False AIRFLOW__CORE__DAGS_FOLDER=/opt/paceguard/dags \
    AIRFLOW__CORE__EXECUTOR=SequentialExecutor AIRFLOW__CORE__DAGS_ARE_PAUSED_AT_CREATION=False \
    ML_PYTHON=/opt/ml/bin/python STATE_DIR=/opt/paceguard/.state \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
COPY --chown=airflow:0 app.py run.py ./
COPY --chown=airflow:0 pipeline/ pipeline/
COPY --chown=airflow:0 dags/ dags/
COPY --chown=airflow:0 scripts/ scripts/

FROM application AS validation
ENV AIRFLOW_HOME=/tmp/airflow STATE_DIR=/tmp/paceguard
# Read-only prepared observations and ephemeral runtime state. No data in output layers.
RUN --mount=type=bind,source=data,target=/opt/paceguard/data \
    --mount=type=tmpfs,target=/tmp \
    airflow db migrate && python scripts/check_airflow.py /opt/paceguard/airflow.json

FROM scratch AS evidence
COPY --from=validation /opt/paceguard/airflow.json /airflow.json

FROM application AS runtime
