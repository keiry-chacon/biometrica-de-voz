# Cumplimiento: Ley 8968 CR + HIPAA-ready

## Marco legal aplicable en Costa Rica

**Ley N° 8968** — Protección de la Persona frente al tratamiento de sus
datos personales (2011), reglamentada por el Decreto Ejecutivo 37554-JP.

Los datos biométricos son **datos sensibles** (Art. 9). Su tratamiento
requiere:

1. **Consentimiento expreso, libre, informado, inequívoco** del titular.
2. **Finalidad determinada, lícita y específica.** No se pueden usar
   biométricos para fines distintos de los declarados.
3. **Proporcionalidad.** Solo los datos estrictamente necesarios.
4. **Derecho de acceso, rectificación, cancelación, oposición** (ARCO).
5. **Notificación a la PRODHAB** del fichero/base de datos.
6. **Medidas de seguridad técnicas y organizativas.**

## Cómo este sistema cumple

### Consentimiento (Art. 5 + 9)
- Endpoint `/v1/enrollment/consent` requiere el hash del documento de
  consentimiento firmado por el usuario.
- `User.consent_granted` y `User.consent_document_hash` quedan
  registrados. Sin consentimiento, el enrollment se rechaza.
- Auditado en `audit_log` (acción `consent.granted`).

### Minimización (Art. 6)
- Solo se guarda el embedding (192 floats), nunca audio.
- No hay nombre, cédula, ni otra PII directa. Solo `external_id` =
  HMAC del identificador real del expediente. El mapeo plain ↔ HMAC
  vive en el módulo de Personal del SGCQ, separado.
- Embeddings cifrados; un dump de BD no permite reconstruir voces.

### Derechos ARCO (Art. 7)
- **Acceso**: el usuario puede consultar qué decisiones se han tomado
  con su biométrico (`/v1/admin/users/{id}/decisions`, admin-mediado).
- **Rectificación**: re-enrollment desactiva el template anterior.
- **Cancelación**: `DELETE /v1/admin/users/{id}` con motivo
  "user_request" → hard-delete del payload cifrado (queda un *tombstone*
  en metadatos). El audit log preserva el evento sin recuperar el dato.
- **Oposición**: revocación de consentimiento desactiva el usuario.

### Finalidad limitada
- El sistema autentica para una operación clínica específica
  (`surgery_session_id`). No se reutiliza para vigilancia, marketing,
  perfilado, ni nada distinto al uso autorizado.

### Notificación y registro
- El sistema produce reportes para inscripción del fichero en
  **PRODHAB** (Agencia de Protección de Datos de los Habitantes).
- Política de retención: `retain_decisions_days = 2555` (7 años,
  requerimiento clínico documental). Configurable.

### Medidas técnicas
- Cifrado at-rest (PostgreSQL TDE + cifrado aplicativo de payloads
  sensibles).
- Cifrado in-transit (TLS 1.3 + mTLS).
- Control de acceso por rol (JWT + mTLS + roles).
- Audit log inmutable con hash-chain.
- Monitoreo continuo + alertas.

### Medidas organizativas
- DPO (Data Protection Officer) designado.
- Política de retención y purga documentada.
- Capacitación del personal clínico sobre el uso del sistema.
- DPIA (Data Protection Impact Assessment) realizada antes de puesta en
  producción.

## Alineación con HIPAA (si aplica para colaboración internacional)

| Salvaguarda HIPAA | Cómo se cumple |
|-------------------|----------------|
| Access Control (164.312(a)) | mTLS + JWT + RBAC, audit log |
| Audit Controls (164.312(b)) | `audit_log` append-only firmado |
| Integrity (164.312(c)) | Hash chain + HMAC del audit log |
| Transmission Security (164.312(e)) | TLS 1.3 + mTLS, no envío de audio |
| Encryption (164.312(a)(2)(iv)) | AES-256-GCM + KMS |
| Person/Entity Authentication (164.312(d)) | El sistema **es** la autenticación |

## Lo que el sistema NO hace (intencional)

- **No identifica 1:N** por default. Funciona como verificación 1:1
  (usuario dice quién es, validamos). Identificación 1:N estaría
  marcada como tratamiento sensible adicional y requeriría DPIA propia.
- **No comparte embeddings** con terceros, ni siquiera entre instalaciones
  hospitalarias. Cada deployment tiene su propio KMS y sus propios
  templates; no son interoperables sin re-enrollment.
- **No infiere atributos sensibles** (género, edad, salud) del embedding.
  Estaría legalmente fuera de la finalidad declarada.

## Reportes para PRODHAB

El comando `python -m app.tools.compliance_report --range YYYY-MM-YYYY-MM`
(roadmap; no incluido en MVP) genera:

- Inventario de titulares cuyos datos se trataron.
- Conteo de operaciones por tipo (enrollment, verification, deletion).
- Lista de incidentes registrados en el período.
- Verificación de integridad del audit log.
