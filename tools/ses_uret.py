"""Civciv TV ses üretici (VoxCPM2, Apache-2.0 lisanslı, açık kaynak).

GitHub Actions üzerinde çalışır. istek/<ad>.json dosyasını okur ve
ses/<ad>/<anahtar>.wav dosyalarını üretir.

Varsayılan ses: 12 Aralık 2026 denemesinde seçilen "Puck yavaş" ayarı
(ref/puck_neseli.wav örneği, neşeli ve yavaş konuşma tarifi).

istek biçimi (yalnızca "satirlar" zorunlu):
{
  "ref": "ref/puck_neseli.wav",           # örnek ses (kopyalanacak ses)
  "seed": 42,
  "ayar": {"onek": "(cheerful and excited, speaking slowly and clearly)",
           "cfg_value": 2.0, "inference_timesteps": 16},
  "satirlar": [{"anahtar": "merhaba", "metin": "Merhaba arkadaşlar!"}],
  "varyantlar": [{"ad": "a", "ref": "...", "onek": "..."}]   # isteğe bağlı
}
Eski Chatterbox ayarları (exaggeration, cfg_weight, temperature) yok sayılır.
Her dosya tepe seviyesi -1 dBFS'e çekilip 16 bit WAV olarak yazılır
(eski üretimde ses 1.0 sınırını aşıp cızırdıyordu).
"""
import json, os, sys, time
import numpy as np, soundfile as sf, torch
from voxcpm import VoxCPM

AYARLAR = ("onek", "cfg_value", "inference_timesteps")
ESKI = ("exaggeration", "cfg_weight", "temperature")

istek_yolu = sys.argv[1]
ad = os.path.splitext(os.path.basename(istek_yolu))[0]
istek = json.load(open(istek_yolu, encoding="utf-8"))
cikti = os.path.join("ses", ad)
os.makedirs(cikti, exist_ok=True)

t0 = time.time()
model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)
sr = model.tts_model.sample_rate
print(f"model yüklendi: {time.time() - t0:.0f} sn", flush=True)

ayar = {"onek": "(cheerful and excited, speaking slowly and clearly)",
        "cfg_value": 2.0, "inference_timesteps": 16}
ayar.update({k: v for k, v in istek.get("ayar", {}).items() if k in AYARLAR})
if any(k in ESKI for k in istek.get("ayar", {})):
    print("uyari: eski Chatterbox ayarlari yok sayildi", flush=True)
seed = istek.get("seed", 42)
varyantlar = istek.get("varyantlar") or [{"ad": ""}]
rapor = []
for v in varyantlar:
    a = dict(ayar); a.update({k: v[k] for k in AYARLAR if k in v})
    onek = a.pop("onek")
    ref = v.get("ref", istek.get("ref", "ref/puck_neseli.wav"))
    for s in istek["satirlar"]:
        dosya = os.path.join(cikti, (v["ad"] + "_" if v["ad"] else "") + s["anahtar"] + ".wav")
        t1 = time.time()
        torch.manual_seed(seed)
        wav = np.asarray(model.generate(text=onek + s["metin"], reference_wav_path=ref, **a),
                         dtype=np.float32).squeeze()
        tepe = float(np.max(np.abs(wav))) or 1.0
        wav = wav * (10 ** (-1 / 20) / tepe)          # tepe -1 dBFS: 1.0 sınırını aşıp cızırdamasın
        sf.write(dosya, wav, sr, subtype="PCM_16")
        sure = len(wav) / sr
        rapor.append({"dosya": dosya, "metin": s["metin"], "sure": round(sure, 2), "uretim_sn": round(time.time() - t1, 1)})
        print(f"{dosya}: {sure:.2f} sn ses, {time.time() - t1:.0f} sn sürdü", flush=True)
json.dump(rapor, open(os.path.join(cikti, "rapor.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"toplam {time.time() - t0:.0f} sn")
