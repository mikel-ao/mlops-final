FROM apache/airflow:3.4.0

# Lo que necesitan las tareas. Se repite apache-airflow==3.4.0 para que pip no lo cambie.
# scikit-learn y mlflow: MISMAS versiones que la API, que carga el modelo.
# La imagen oficial ya trae el driver de PostgreSQL (backend de Airflow y base monitoring).
RUN pip install --no-cache-dir \
    "apache-airflow==3.4.0" \
    pandas pyarrow requests scipy \
    "scikit-learn==1.9.1" \
    "mlflow==3.18.0"
