"""Civciv TV ses denemesi: aynı cümleleri farklı açık kaynak modellerle üretir.

Kullanım: python tools/ses_deneme.py <motor> <cikti_klasoru>
motor: chatterbox | omnivoice | voxcpm2
Her dosya tepe seviyesi -1 dBFS'e çekilip 16 bit WAV olarak yazılır
(eski üretimde ses 1.0 sınırını aşıp cızırdıyordu).
"""
import os, sys, time
import numpy as np, soundfile as sf

MOTOR, CIKTI = sys.argv[1], sys.argv[2]
os.makedirs(CIKTI, exist_ok=True)
REF = "ref/puck_neseli.wav"
CUMLELER = {
    "giris": "Merhaba arkadaşlar! Ben Civciv. Bugün birlikte renkleri öğreneceğiz!",
    "elma": "Bak, bu bir elma. Elma kırmızı! Hadi birlikte söyleyelim: Kırmızı!",
}


def yaz(ad, wav, sr):
    wav = np.asarray(wav, dtype=np.float32).squeeze()
    tepe = float(np.max(np.abs(wav))) or 1.0
    wav = wav * (10 ** (-1 / 20) / tepe)          # -1 dBFS
    yol = os.path.join(CIKTI, f"{MOTOR}_{ad}.wav")
    sf.write(yol, wav, sr, subtype="PCM_16")
    print(f"{yol}: {len(wav) / sr:.2f} sn (ham tepe {tepe:.2f})", flush=True)


t0 = time.time()
if MOTOR == "chatterbox":
    import torch
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    torch.manual_seed(7)
    try:
        m = ChatterboxMultilingualTTS.from_pretrained(device="cpu", t3_model="v3")
    except TypeError:
        m = ChatterboxMultilingualTTS.from_pretrained(device="cpu")
    for k, t in CUMLELER.items():   # varsayılana yakın, abartısız ayar
        w = m.generate(t, language_id="tr", audio_prompt_path=REF,
                       exaggeration=0.5, cfg_weight=0.5, temperature=0.7)
        yaz(f"puck_{k}", w.numpy(), m.sr)

elif MOTOR == "omnivoice":
    import torch
    from omnivoice import OmniVoice
    m = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cpu", dtype=torch.float32)
    for k, t in CUMLELER.items():
        yaz(f"puck_{k}", m.generate(text=t, ref_audio=REF)[0], 24000)
        yaz(f"cocuk_{k}", m.generate(text=t, instruct="female, child, high pitch")[0], 24000)

elif MOTOR == "voxcpm2":
    import torch
    from voxcpm import VoxCPM
    torch.manual_seed(42)
    m = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)
    sr = m.tts_model.sample_rate
    for k, t in CUMLELER.items():
        yaz(f"puck_{k}", m.generate(text=t, reference_wav_path=REF, cfg_value=2.0,
                                    inference_timesteps=10), sr)
        yaz(f"cocuk_{k}", m.generate(text="(A cheerful little child with a bright, happy voice)" + t,
                                     cfg_value=2.0, inference_timesteps=10), sr)
else:
    sys.exit(f"bilinmeyen motor: {MOTOR}")
print(f"toplam {time.time() - t0:.0f} sn")
