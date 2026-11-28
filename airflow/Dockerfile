
FROM apache/airflow:3.4.0

USER airflow

COPY airflow/requirements.txt /tmp/requirements-ml.txt

RUN pip install --no-cache-dir \
    "apache-airflow==3.4.0" \
    -r /tmp/requirements-ml.txt
