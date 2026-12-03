# Práctica final · NYC taxi: entrenar, desplegar y monitorizar solo

Un año de taxis amarillos de Nueva York (2023) llega **mes a mes**. El sistema, sin intervención:

1. **Ingesta** el mes (con un drift simulado) y envía una muestra de viajes a la API, como si fueran pasajeros.
2. **Monitoriza** calidad del dato, data drift y rendimiento real del modelo.
3. Si hace falta, **reentrena** (limpieza → train → registro en MLflow).
4. **Despliega**: duelo champion / challenger, alias `@best` y recarga de la API.

Y el código se despliega con **GitHub Actions** (CI en GitHub, CD en la VM con un runner self-hosted).

## Arquitectura (todo en contenedores, en la VM)

| Servicio | Papel | Persistencia |
|---|---|---|
| `postgres` | 3 bases: `airflow` (metadatos), `mlflow` (backend), `monitoring` (predicciones y métricas) | volumen `pg_data` |
| `minio` (+ `minio-init`) | Artefactos de MLflow (bucket `mlflow`) | volumen `minio_data` |
| `mlflow` | Tracking + Model Registry. Backend en PostgreSQL, artefactos en MinIO | — (sin estado) |
| `airflow` | Los 4 DAGs | `./dags`, `./src`, `./data` (bind) · `airflow_logs` |
| `api` | FastAPI: sirve `nyc-taxi-prediction@best` y apunta cada predicción | — (sin estado) |
| `grafana` | Dashboard sobre la base `monitoring` | `grafana_data` · provisioning en `./grafana` |

Webs (por el túnel SSH): Airflow `:8080` · MLflow `:5000` · API `:9696/docs` · Grafana `:3000` · MinIO `:9001`.

```bash
ssh -N -L 8080:localhost:8080 -L 5001:localhost:5000 -L 9696:localhost:9696 \
       -L 3000:localhost:3000 -L 9001:localhost:9001 ubuntu@192.168.252.2
```

## Los 4 DAGs

| DAG | Se lanza | Tareas |
|---|---|---|
| `nyc_ingesta` | `@monthly`, catchup 2023, de uno en uno | periodo → recibir_mes → simular_trafico → lanzar_monitorizacion (espera) |
| `nyc_monitorizacion` | por la ingesta | periodo → calcular_metricas → decidir → lanzar_entrenamiento (espera) / sin_reentrenar |
| `nyc_entrenamiento` | por la monitorización | periodo → limpiar → entrenar_y_registrar → lanzar_despliegue (espera) |
| `nyc_despliegue` | por el entrenamiento | duelo → recargar_api → registrar_evento |

Cada DAG lanza el siguiente con `TriggerDagRunOperator(wait_for_completion=True)`: el mes de ingesta no termina hasta que termina toda su cadena, así que con `max_active_runs=1` **los meses nunca se solapan**.

## Reglas de decisión (src/mlops/config.py)

| Comprobación | Regla | Si falla |
|---|---|---|
| Calidad del dato | nulos ≤ 5 %, zonas fuera de 1–265 ≤ 1 %, fechas de otro mes ≤ 5 %, ≥ 1000 filas | `quality_alert`: alerta y **no se reentrena** |
| Sin modelo | no existe `@best` | `bootstrap`: se entrena el primero |
| Rendimiento | RMSE real / RMSE de referencia > 1,10 | `retrain_performance` |
| Data drift | Jensen-Shannon > 0,15 (**Evidently**, `ValueDrift`) en zona de recogida, de destino o predicción | `retrain_drift` |
| Promoción | el challenger debe mejorar al champion ≥ 1 % sobre los mismos datos | si no, `rejected` y `@best` no cambia |

## Escenario de drift simulado

| Mes | Qué se simula | Qué debería pasar |
|---|---|---|
| julio → | **Concept drift**: los viajes que salen del centro de Manhattan tardan ×1,5 | el drift de datos no lo ve; el **rendimiento** sí → reentrena |
| octubre | **Data drift**: un 30 % de los viajes sale de JFK / LaGuardia | drift de la zona de recogida y peor RMSE → reentrena |
| noviembre | **Incidente de calidad**: un 10 % de las zonas de recogida llegan vacías | alerta de calidad, **no** reentrena |

## Puesta en marcha (VM)

```bash
# 0. Mac: la VM necesita más memoria (7 contenedores)
multipass stop mlops && multipass set local.mlops.memory=6G && multipass start mlops

# 1. VM: código y datos
git clone https://github.com/<tu-usuario>/mlops-final.git ~/mlops-final
cd ~/mlops-final
cp .env.example .env              # y cambia las contraseñas
./scripts/descargar_2023.sh       # 12 parquet en data/raw

# 2. VM: levantar todo
docker compose up -d --build
docker compose ps                 # 6 servicios Up (minio-init termina y sale)

# 3. Arrancar el año: activar la ingesta
docker compose exec airflow airflow dags unpause nyc_ingesta
```

A partir de aquí todo va solo. Para seguirlo: Airflow (las ejecuciones), MLflow (versiones y alias; en el experimento `nyc-taxi-monitoring`, un run por mes con el informe HTML de Evidently) y Grafana (dashboard **NYC taxi · monitorización del modelo**).

## CI/CD con GitHub

`.github/workflows/pipeline.yml`:

- **ci** (cada push y pull request, en GitHub): `ruff`, `pytest` (limpieza, calidad, drift, reglas de decisión, API con `TestClient`, los DAGs se importan sin errores) y `docker compose build`.
- **cd** (push a `main`, en la VM): `git reset --hard origin/main`, `docker compose up -d --build` y prueba de humo de MLflow y la API.

**Runner self-hosted en la VM** (una vez): en GitHub, *Settings → Actions → Runners → New self-hosted runner → Linux · ARM64*, y ejecuta en la VM los comandos que te muestra (`./config.sh --url … --token …`). Después, para que arranque solo: `sudo ./svc.sh install && sudo ./svc.sh start`. El usuario del runner tiene que estar en el grupo `docker`.

El runner se conecta a GitHub (no al revés): no hace falta abrir puertos de la VM.

## Tests en local

```bash
pip install "apache-airflow==3.4.0" --constraint \
  "https://raw.githubusercontent.com/apache/airflow/constraints-3.4.0/constraints-3.11.txt"
pip install -r requirements-dev.txt
export AIRFLOW_HOME=/tmp/airflow && airflow db migrate
ruff check . && pytest -q
```

## Problemas típicos

| Síntoma | Causa | Solución |
|---|---|---|
| contenedores que se reinician o tareas que mueren sin error | falta memoria | VM a 6 GB o más; bajar `TRAFFIC_SAMPLE` |
| las bases de datos no existen | `init.sql` solo corre con `pg_data` vacío | `docker compose down`, `docker volume rm <proyecto>_pg_data`, `up` |
| `registrar` / API con 403 de MLflow | Host `mlflow` no permitido | `--allowed-hosts` (ya en `docker/mlflow.dockerfile`) |
| la cadena se queda esperando | un DAG de la cadena está pausado | `airflow dags unpause nyc_monitorizacion` (y los otros dos) |
| `Permission denied` en `data/` | Airflow sin tu UID | `AIRFLOW_UID=1000` en `.env` |
| **`docker compose down -v`** | borra todos los volúmenes | sin `-v`, salvo que quieras empezar de cero |
