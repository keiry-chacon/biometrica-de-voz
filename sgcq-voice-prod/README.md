# SGCQ Voice Biometrics — Production System

Sistema de autenticación biométrica por voz **de grado producción** para el SGCQ
(Sistema de Gestión y Control de Quirófanos). Independiente del navegador,
basado en redes neuronales modernas (ECAPA-TDNN), con todas las piezas que un
sistema clínico real necesita.

---

## Qué hace y por qué es distinto del prototipo

| | Prototipo navegador | Producción (este sistema) |
|---|---|---|
| Embeddings | Promedio temporal de MFCC (~18d) | **ECAPA-TDNN preentrenado, 192d** |
| Decisión | Coseno > umbral fijo 0.75 | **Coseno + PLDA score-normalization + EER calibrado** |
| Liveness | Ninguno | **AASIST anti-spoofing + challenge-response acústico** |
| Storage | IndexedDB en cliente | **PostgreSQL cifrado + audit log inmutable** |
| Audio crudo | En el cliente, se descarta | **Nunca sale del cliente. Solo viaja el embedding cifrado** |
| Disponibilidad | Una sola pestaña | **Servicio HA: FastAPI + Redis + workers + healthchecks** |
| Modelo | Estático | **A/B testing entre versiones + drift monitoring** |
| Cumplimiento | No | **Ley 8968 CR + HIPAA-ready: pseudonimización, logs firmados, derecho al olvido** |

---

## Arquitectura

```
┌──────────────────────────────────────────────────────────────────┐
│  CLIENTE (PWA o app nativa)                                      │
│  ─────────────────                                                │
│  1. Captura audio                                                 │
│  2. VAD + normalización local                                     │
│  3. Extrae embedding con modelo ONNX in-device                    │
│  4. Cifra embedding con clave de sesión                           │
│  5. Envía solo el embedding cifrado por mTLS                      │
└────────────────────────────┬─────────────────────────────────────┘
                             │ HTTPS + mTLS + JWT
┌────────────────────────────▼─────────────────────────────────────┐
│  API GATEWAY (FastAPI + Uvicorn detrás de Nginx)                 │
│  ─────────────────                                                │
│  - Rate limiting por usuario/IP                                   │
│  - JWT validation                                                 │
│  - Request tracing (OpenTelemetry)                                │
└────────────────────────────┬─────────────────────────────────────┘
                             │
            ┌────────────────┼────────────────┐
            ▼                ▼                ▼
   ┌─────────────┐  ┌──────────────┐  ┌──────────────┐
   │ Enrollment  │  │ Verification │  │  Anti-spoof  │
   │   Service   │  │   Service    │  │    Worker    │
   └──────┬──────┘  └───────┬──────┘  └───────┬──────┘
          │                 │                  │
          └─────────┬───────┴──────────────────┘
                    ▼
   ┌────────────────────────────────────────────┐
   │  Model Registry (MLflow)                    │
   │  - ECAPA-TDNN v2.3 (speaker embeddings)     │
   │  - AASIST v1.1 (anti-spoofing)              │
   │  - PLDA backend                             │
   └────────────────────────────────────────────┘
                    │
                    ▼
   ┌────────────────────────────────────────────┐
   │  PostgreSQL (cifrado at-rest, pgcrypto)     │
   │  - voice_templates (embeddings cifrados)    │
   │  - users (pseudonimizados)                  │
   │  - audit_log (append-only, hash chain)      │
   │  - decision_log (cada auth, para EER)       │
   └────────────────────────────────────────────┘
```

---

## Componentes

### 1. Modelo de embeddings: ECAPA-TDNN
- Arquitectura SOTA en speaker verification (VoxCeleb1-O EER < 1%)
- Preentrenado en VoxCeleb2 (2.7M utterances, 6112 hablantes)
- Fine-tuning opcional sobre voces del hospital
- Exportado a ONNX para inferencia rápida en cliente o servidor

### 2. PLDA Backend
- Probabilistic Linear Discriminant Analysis
- Calibra los scores coseno a log-likelihood ratios reales
- Permite umbral calibrado por EER (Equal Error Rate)

### 3. Anti-spoofing (AASIST)
- Detecta replay attacks, voice synthesis, deepfakes
- Modelo entrenado en ASVspoof 2019 LA + PA
- Score independiente del de speaker verification
- Decisión final fusiona ambos (max-fusion conservadora)

### 4. Challenge-Response
- El servidor genera frase aleatoria + tono inaudible (>17 kHz)
- El cliente debe replicar ambos en la misma grabación
- ASR valida la frase
- Análisis espectral valida que el tono fue capturado en vivo

### 5. Persistencia segura
- Embeddings cifrados con AES-256-GCM (clave por usuario derivada via HKDF)
- Master key en KMS (AWS KMS / GCP KMS / HashiCorp Vault)
- Soft delete + hard delete por derecho al olvido
- Audit log con hash-chain (cada entrada hashea la anterior)

---

## Estructura de archivos

```
sgcq-voice-prod/
├── app/
│   ├── api/                # Endpoints FastAPI
│   │   ├── enrollment.py
│   │   ├── verification.py
│   │   ├── admin.py
│   │   └── health.py
│   ├── core/               # Núcleo: config, seguridad, logging
│   │   ├── config.py
│   │   ├── security.py
│   │   ├── crypto.py
│   │   └── audit.py
│   ├── models/             # Wrappers de los modelos ML
│   │   ├── ecapa_tdnn.py
│   │   ├── aasist.py
│   │   ├── plda.py
│   │   └── registry.py
│   ├── services/           # Lógica de negocio
│   │   ├── enrollment_service.py
│   │   ├── verification_service.py
│   │   ├── liveness_service.py
│   │   └── decision_engine.py
│   ├── schemas/            # Pydantic models (request/response)
│   │   └── voice.py
│   ├── db/                 # SQLAlchemy + repos
│   │   ├── models.py
│   │   ├── session.py
│   │   └── repositories.py
│   ├── utils/              # DSP, conversores, helpers
│   │   ├── audio.py
│   │   └── vad.py
│   └── training/           # Scripts de entrenamiento/fine-tuning
│       ├── finetune_ecapa.py
│       ├── train_plda.py
│       └── calibrate_threshold.py
├── deployment/
│   ├── Dockerfile
│   ├── docker-compose.yml
│   └── kubernetes/
│       ├── deployment.yaml
│       └── secrets.yaml
├── tests/
└── docs/
    ├── ARCHITECTURE.md
    ├── SECURITY.md
    └── COMPLIANCE.md
```

---

## Cómo desplegar

```bash
# Local (desarrollo)
docker compose up --build

# Producción (Kubernetes)
kubectl apply -f deployment/kubernetes/
```

## Operación

- Métricas: Prometheus en `/metrics`
- Logs: structured JSON a stdout (capturado por loki/datadog)
- Tracing: OpenTelemetry → Tempo/Jaeger
- Modelo nuevo: `mlflow models register` → blue/green deploy
