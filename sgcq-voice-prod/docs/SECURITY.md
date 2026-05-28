# Modelo de Amenazas y Controles de Seguridad

## Amenazas consideradas

### A1. Replay attack (grabación previa de voz legítima)
**Defensas:**
- Challenge-response: frase aleatoria por sesión, expira en 30s.
- Tono ultrasónico aleatorio (17.5–20 kHz) emitido por el cliente, debe
  aparecer en la grabación con SNR > 12 dB.
- ASR valida que la frase emitida coincide con la requerida.

Para superar las 3 capas el atacante necesitaría: (a) grabar la voz
legítima diciendo *esa* frase exacta, (b) reproducirla mientras el
dispositivo emite *ese* tono ultrasónico nuevo. Inviable sin
comprometer el dispositivo.

### A2. Synthesis / Voice cloning (deepfake)
**Defensas:**
- AASIST anti-spoofing entrenado en ASVspoof 2019 LA + PA.
- Score combinado conservadoramente: rechaza si AASIST < 0.85, incluso
  con speaker score alto.
- Detección de drift: si una clase de spoofing nueva aumenta, el
  monitoreo de `antispoof.spoof_detected` dispara investigación.

### A3. Database breach
**Defensas:**
- Embeddings cifrados con AES-256-GCM por usuario (envelope encryption).
- DEK derivada con HKDF + user_id; nunca se persiste.
- Master key en KMS (Vault transit / AWS KMS). El equipo de operaciones
  *no* tiene acceso plaintext a la master key.
- `audit_log` append-only por trigger SQL.

Un dump de la BD sin acceso al KMS es **inútil** para reconstruir voces.

### A4. MITM en transit
**Defensas:**
- mTLS obligatorio (`SGCQ_REQUIRE_MTLS=true`).
- Cert pinning recomendado en clientes nativos.
- JWT con expiración corta (15 min) y JWKS rotables.

### A5. Brute force de templates
**Defensas:**
- Rate limit Redis sliding-window por user_id (30 intentos/min default,
  configurable). Tras N rechazos consecutivos, suspender al usuario y
  alertar.
- Cada decisión queda en `decision_log` con scores: detección de
  patrones de impostor sostenidos.

### A6. Token theft / cookie hijack
**Defensas:**
- JWT corto + refresh con MFA externo.
- `client_cert_subject` registrado por decisión: un token sin el cert
  emparejado no progresa.

### A7. Side-channel temporales en crypto
**Defensas:**
- `secrets.compare_digest` para comparaciones.
- AES-GCM (constant-time en implementaciones modernas).

### A8. Privilege escalation
**Defensas:**
- Container no-root (uid 10001), filesystem read-only, capabilities
  dropped, seccompProfile=RuntimeDefault.
- NetworkPolicy default-deny; explicit egress allowlist.
- ServiceAccount con privilegios mínimos.

## Inventario de claves

| Clave | Uso | Almacén | Rotación |
|-------|-----|---------|----------|
| Master KMS key | Cifrado de embeddings (envelope) | Vault transit | 12 meses |
| Audit signing key | HMAC del audit log | Vault | 12 meses, overlapping |
| JWT signing key | Firma de access tokens | Vault, vía JWKS | 90 días |
| mTLS CA | Emisión de certs cliente | PKI interna | 5 años |
| Cliente certs | Auth de dispositivo | PKI interna | 1 año, auto-renovación |

## Procedimientos de incidente

### Sospecha de compromiso de un template
1. Soft-delete del template (`is_active = false`).
2. Forzar re-enrollment con sesión nueva (frase + tono).
3. Auditar `decision_log` del usuario en las últimas 72h.
4. Si hay aceptaciones sospechosas → notificar al usuario + admin de
   seguridad clínica.

### Sospecha de compromiso de master key
1. Generar nueva master key en KMS.
2. Job de batch: por cada template activo, descifrar con la vieja y
   re-cifrar con la nueva. Auditar la operación.
3. Revocar la vieja.

### Audit log chain rota
1. **Detener escrituras al log temporalmente** (mover app a modo
   read-only).
2. Identificar `sequence` donde se rompió: `verify_chain` reporta los
   índices.
3. Investigar (acceso DBA, restore de backup contaminado, intrusión).
4. *Nunca* reescribir entries para "arreglar" la cadena; eso es
   precisamente lo que queremos prevenir.
5. Recuperar de backup anterior a la ruptura.
