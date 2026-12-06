"""Civciv TV ses üretici (Chatterbox Multilingual, MIT lisanslı, açık kaynak).

GitHub Actions üzerinde çalışır. istek/<ad>.json dosyasını okur ve
ses/<ad>/<anahtar>.wav dosyalarını üretir.

istek biçimi:
{
  "ref": "ref/jenerik_sesi.wav",          # örnek ses (kopyalanacak ses)
  "ayar": {"exaggeration": 0.6, "cfg_weight": 0.5, "temperature": 0.8},
  "satirlar": [{"anahtar": "merhaba", "metin": "Merhaba arkadaşlar!"}],
  "varyantlar": [{"ad": "a", "ref": "...", "exaggeration": 0.5}]   # isteğe bağlı
}
"""
import json, os, sys, time
import torch, torchaudio as ta
from chatterbox.mtl_tts import ChatterboxMultilingualTTS

istek_yolu = sys.argv[1]
ad = os.path.splitext(os.path.basename(istek_yolu))[0]
istek = json.load(open(istek_yolu, encoding="utf-8"))
cikti = os.path.join("ses", ad)
os.makedirs(cikti, exist_ok=True)

torch.manual_seed(istek.get("seed", 7))
t0 = time.time()
try:
    model = ChatterboxMultilingualTTS.from_pretrained(device="cpu", t3_model=istek.get("model", "v3"))
except TypeError:
    print("uyari: t3_model desteklenmiyor, varsayilan model kullaniliyor", flush=True)
    model = ChatterboxMultilingualTTS.from_pretrained(device="cpu")
print(f"model yüklendi: {time.time() - t0:.0f} sn", flush=True)

ayar = {"exaggeration": 0.6, "cfg_weight": 0.5, "temperature": 0.8}
ayar.update(istek.get("ayar", {}))
varyantlar = istek.get("varyantlar") or [{"ad": "", "ref": istek["ref"]}]
rapor = []
for v in varyantlar:
    a = dict(ayar); a.update({k: v[k] for k in ("exaggeration", "cfg_weight", "temperature") if k in v})
    for s in istek["satirlar"]:
        dosya = os.path.join(cikti, (v["ad"] + "_" if v["ad"] else "") + s["anahtar"] + ".wav")
        t1 = time.time()
        wav = model.generate(s["metin"], language_id="tr", audio_prompt_path=v.get("ref", istek.get("ref")), **a)
        ta.save(dosya, wav, model.sr)
        sure = wav.shape[-1] / model.sr
        rapor.append({"dosya": dosya, "metin": s["metin"], "sure": round(sure, 2), "uretim_sn": round(time.time() - t1, 1)})
        print(f"{dosya}: {sure:.2f} sn ses, {time.time() - t1:.0f} sn sürdü", flush=True)
json.dump(rapor, open(os.path.join(cikti, "rapor.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"toplam {time.time() - t0:.0f} sn")
