import io
import wave
import requests
import sounddevice as sd
import numpy as np

API_URL = "http://localhost:8000"
SAMPLE_RATE = 48000
TOKEN = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiJ0ZXN0LXVzZXItMDAxIiwicm9sZSI6IlNVUkciLCJpYXQiOjE3Nzk5MjAwOTIsImV4cCI6MTc3OTkyMDk5MiwiaXNzIjoic2djcS1pZHAifQ.O28lppHD-AAu9KoElGCCEGZxuEA_qKJgGE6iKZI_qI0"

HEADERS = {"Authorization": f"Bearer {TOKEN}"}

def record_with_tone(seconds, tone_freq, tone_phase):
    """Graba audio del microfono Y reproduce el tono ultrasonico simultaneamente."""
    print(f"    Grabando {seconds}s con tono ultrasonico a {tone_freq:.0f} Hz...")
    n_samples = int(seconds * SAMPLE_RATE)
    t = np.arange(n_samples) / SAMPLE_RATE
    tone = (0.3 * np.sin(2 * np.pi * tone_freq * t + tone_phase)).astype(np.float32)

    # Grabar y reproducir al mismo tiempo
    recording = sd.playrec(tone, samplerate=SAMPLE_RATE, channels=1, dtype="float32")
    sd.wait()
    audio_int16 = (recording.flatten() * 32767).clip(-32768, 32767).astype(np.int16)
    print("    OK, grabacion terminada.")
    return audio_int16

def wav_bytes(audio, sr=SAMPLE_RATE):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(audio.tobytes())
    return buf.getvalue()

print("=" * 50)
print("PRUEBA SGCQ VOICE BIOMETRICS - CON TONO ULTRASONICO")
print("=" * 50)

# Challenge (asumimos enrollment ya hecho)
print("\n[1/2] Pidiendo challenge al servidor...")
r = requests.post(f"{API_URL}/v1/auth/challenge", headers=HEADERS)
if r.status_code != 200:
    print(f"ERROR: {r.status_code} - {r.text}")
    exit()
ch = r.json()
print(f"      Frase a decir: '{ch['text']}'")
print(f"      Tono ultrasonico: {ch['ultrasonic_freq_hz']:.0f} Hz (no lo vas a oir)")

# Verificacion CON tono
print(f"\n[2/2] VERIFICACION - Vamos a grabar 4 segundos")
print(f"      Tu computadora va a emitir un tono ultrasonico (inaudible) por los parlantes")
print(f"      al mismo tiempo que el microfono te graba diciendo la frase")
input(f"      Presiona Enter cuando estes lista...")
print(f"\n>>> Deci AHORA: '{ch['text']}'")
audio = record_with_tone(4, ch["ultrasonic_freq_hz"], ch["ultrasonic_phase"])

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
