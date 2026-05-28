import io
import wave
import requests
import sounddevice as sd
import numpy as np

API_URL = "http://localhost:8000"
SAMPLE_RATE = 48000
TOKEN = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiJ0ZXN0LXVzZXItMDAxIiwicm9sZSI6IlNVUkciLCJpYXQiOjE3Nzk5MTk5MDQsImV4cCI6MTc3OTkyMDgwNCwiaXNzIjoic2djcS1pZHAifQ.JZi_w0ZHn-8-YC0Z9IGdJQ5Z20tcXhUoBFTHoHhDhtk"

HEADERS = {"Authorization": f"Bearer {TOKEN}"}

def record(seconds, prompt):
    print(f"\n>>> {prompt}")
    print(f"    Grabando {seconds}s... (HABLA AHORA)")
    audio = sd.rec(int(seconds * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype="int16")
    sd.wait()
    print("    OK, grabacion terminada.")
    return audio.flatten()

def wav_bytes(audio, sr=SAMPLE_RATE):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(audio.tobytes())
    return buf.getvalue()

print("=" * 50)
print("PRUEBA SGCQ VOICE BIOMETRICS")
print("=" * 50)

# 1. Consentimiento
print("\n[1/4] Registrando consentimiento...")
r = requests.post(f"{API_URL}/v1/enrollment/consent",
                  headers=HEADERS,
                  json={"consent_document_hash": "a" * 64})
print(f"      Status: {r.status_code}")

# 2. Enrollment
print("\n[2/4] ENROLLMENT - Vamos a grabar 3 muestras de tu voz")
input("      Presiona Enter cuando estes lista...")

samples = []
frases = [
    "hola, este es mi primer registro de voz para el sistema",
    "estoy probando el sistema biometrico de quirofano",
    "esta es la tercera muestra de mi voz para identificacion",
]
for i, frase in enumerate(frases, 1):
    print(f"\nMuestra {i}/3 - Deci: '{frase}'")
    input("      Presiona Enter para empezar a grabar...")
    audio = record(4, "")
    samples.append(("audio_files", (f"sample_{i}.wav", wav_bytes(audio), "audio/wav")))

print("\n      Enviando audios al servidor (puede tardar 10-30 segundos)...")
r = requests.post(f"{API_URL}/v1/enrollment/upload",
                  headers=HEADERS,
                  files=samples,
                  data={"role_code": "SURG"})
print(f"      Status: {r.status_code}")
try:
    print(f"      Respuesta: {r.json()}")
except:
    print(f"      Respuesta: {r.text}")

if r.status_code != 200:
    print("\nERROR en enrollment. No podemos seguir.")
    exit()

# 3. Challenge
print("\n[3/4] Pidiendo challenge al servidor...")
r = requests.post(f"{API_URL}/v1/auth/challenge", headers=HEADERS)
ch = r.json()
print(f"      Frase a decir: '{ch['text']}'")

# 4. Verificacion
print("\n[4/4] VERIFICACION - Vamos a grabar tu voz diciendo esa frase")
input("      Presiona Enter cuando estes lista...")
audio = record(4, f"Deci AHORA: '{ch['text']}'")

print("\n      Enviando para verificar...")
r = requests.post(f"{API_URL}/v1/auth/verify",
                  headers=HEADERS,
                  files={"audio": ("verify.wav", wav_bytes(audio), "audio/wav")},
                  data={
                      "challenge_id": ch["challenge_id"],
                      "asr_transcript": ch["text"],
                      "asr_confidence": "0.95",
                      "sample_rate": str(SAMPLE_RATE),
                      "criticality": "standard"
                  })

result = r.json()
print("\n" + "=" * 50)
print("RESULTADO:")
print("=" * 50)
print(f"  Status HTTP : {r.status_code}")
print(f"  ACEPTADO    : {result.get('accepted')}")
print(f"  Confianza   : {result.get('confidence')}")
print(f"  Outcome     : {result.get('outcome')}")
print(f"  Razones     :")
for razon in result.get("reasons", []):
    print(f"    - {razon}")
