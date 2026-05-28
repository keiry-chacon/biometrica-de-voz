# Arquitectura del Sistema

## Principios de diseño

1. **El audio nunca sale del dispositivo del cliente.** Solo viajan
   embeddings cifrados. Esto reduce dramáticamente la superficie de ataque
   y los requisitos de cumplimiento (no almacenamos voz).

2. **Decisión explicable, no opaca.** El motor de decisión aplica reglas
   en orden y reporta cuál falló. La auditoría debe responder *por qué*
   se aceptó o rechazó una autenticación, no solo el resultado.

3. **Defensa en profundidad.** Múltiples capas independientes:
   coincidencia de voz + anti-spoofing + liveness ultrasónico + frase
   desafío + verificación de rol. Cualquier falla aislada NO compromete
   el sistema.

4. **Modelos versionados y reemplazables.** ECAPA, AASIST y PLDA viven en
   MLflow. Blue/green deploy. Rollback en menos de 30 segundos sin
   downtime del API.

5. **Cumplimiento integrado.** Ley 8968 CR (Protección de la Persona
   frente al tratamiento de sus datos personales) + HIPAA-ready.
   Pseudonimización, consentimiento explícito, audit log inmutable,
   derecho al olvido.

## Flujo de autenticación

```
   Cliente (PWA/app)                    API                       BD
   ─────────────────                    ───                       ──
        │ 1. POST /v1/auth/challenge ──────►│
        │                                   │ create challenge
        │                                   │   - phrase
        │                                   │   - ultrasonic freq
        │◄── challenge_id, phrase, freq ────│
        │                                   │
        │ usuario lee la frase mientras
        │ el dispositivo emite el tono
        │ ultrasónico
        │
        │ 2. POST /v1/auth/verify ─────────►│
        │   (audio 48kHz + asr_transcript)  │
        │                                   │
        │                                   │ — verificar liveness ultrasónico
        │                                   │ — downsample a 16kHz
        │                                   │ — VAD
        │                                   │ — AASIST anti-spoof
        │                                   │ — ECAPA embedding
        │                                   │ — PLDA + AS-norm vs centroide
        │                                   │ — ASR match
        │                                   │ — decision engine
        │                                   │
        │                                   │── insert decision_log ──►│
        │                                   │── append audit_log    ──►│
        │                                   │                          │
        │◄── accepted, confidence, reasons  │                          │
```

## Componentes

### Modelos ML

| Modelo | Función | Métricas |
|--------|---------|----------|
| ECAPA-TDNN | Speaker embedding (192d) | VoxCeleb1-O EER < 1% |
| AASIST | Anti-spoofing | ASVspoof19 EER < 1.5% |
| PLDA + AS-Norm | Score calibration | mejora 25-35% sobre coseno |
| Ultrasonic challenge | Liveness | replay→detected at SNR>12dB |

### Persistencia

- **PostgreSQL 16.** Tablas: `users`, `voice_templates`, `decision_log`,
  `audit_log`, `challenges`.
- **Redis.** Challenges efímeros, rate-limit sliding-window.
- **MLflow.** Registry de modelos y métricas.
- **Almacenamiento de artifacts.** S3/GCS/MinIO. NUNCA audio crudo.

### Cifrado de embeddings

Envelope encryption con AES-256-GCM:

```
master_key (KMS) ──HKDF(info="user:{id}")──► DEK_user
                                                │
            ┌───────────────────────────────────┤
            │                                   │
            ▼                                   ▼
   encrypt(embedding,                  decrypt(blob,
           DEK_user,                           DEK_user,
           aad=user_id,                        aad=user_id)
           nonce=random_96bit)
            │
            ▼
   EncryptedBlob { ciphertext, nonce, aad, kms_key_id }
            │
            ▼
   stored in voice_templates.encrypted_centroid (JSONB)
```

Cambiar el AAD (user_id) hace fallar el descifrado: imposible "prestar"
un template entre usuarios sin detección.

### Audit log

Append-only enforced por trigger SQL. Cada entrada contiene:

```json
{
  "sequence": 12345,
  "timestamp": "2026-05-27T15:23:11.435Z",
  "actor": "user-pseudonym-abc",
  "action": "verification.success",
  "target": "template-uuid",
  "outcome": "accepted",
  "payload": { /* scores, request_id, etc */ },
  "prev_hash": "sha256-del-anterior",
  "entry_hash": "sha256-de-este",
  "hmac": "hmac-sha256-firmado"
}
```

Verificable end-to-end vía `GET /v1/admin/audit/verify`. Cualquier
modificación posterior se detecta.

## Despliegue

### Local
```
cd deployment && docker compose up --build
```

### Producción (Kubernetes)
- 3 replicas mínimo (HPA hasta 12)
- PodDisruptionBudget mínimo 2
- NetworkPolicy default-deny
- mTLS obligatorio (terminado en Nginx/Envoy)
- Secrets via Vault + External Secrets Operator

## Observabilidad

- **Métricas Prometheus** en `/metrics`. Series clave:
  `sgcq_voice_requests_total`, `sgcq_voice_request_duration_seconds`.
- **Tracing OpenTelemetry** → Tempo/Jaeger.
- **Logs JSON estructurados** (structlog) → Loki/Datadog.
- **Alertas críticas**:
  - rate de `verification.failed` > 30% en 5 min → posible ataque
  - `antispoof.spoof_detected` > 10/h → posible campaña de spoofing
  - `audit_log` chain broken → incidente de integridad
