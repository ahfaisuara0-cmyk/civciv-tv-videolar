"""Üretilen sesleri konuşma tanımayla (Whisper small, sherpa-onnx) metne karşı kontrol eder.

Kullanım: python3 ses_kontrol.py istek/<ad>.json ses/<ad> [model_klasoru]
Çıktı: her satır için benzerlik puanı; puanı düşük olanları 'tekrar.json' olarak yazar.
Model: https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-small.tar.bz2
"""
import difflib, json, os, re, sys
import numpy as np, sherpa_onnx, soundfile as sf

ist, klasor = sys.argv[1], sys.argv[2]
M = sys.argv[3] if len(sys.argv) > 3 else "sherpa-onnx-whisper-small"
rec = sherpa_onnx.OfflineRecognizer.from_whisper(
    encoder=f"{M}/small-encoder.int8.onnx", decoder=f"{M}/small-decoder.int8.onnx",
    tokens=f"{M}/small-tokens.txt", language="tr", task="transcribe", num_threads=2)
SAYI = {"1": "bir", "2": "iki", "3": "üç", "4": "dört", "5": "beş", "6": "altı", "7": "yedi", "8": "sekiz", "9": "dokuz", "10": "on"}


def norm(t):
    t = t.replace("I", "ı").replace("İ", "i").lower()
    t = re.sub(r"\d+", lambda m: SAYI.get(m.group(), m.group()), t)
    t = re.sub(r"[^a-zçğıöşü ]", " ", t)
    return re.sub(r"\s+", "", t)   # boşluksuz karşılaştır (Civ Civ = Civciv)


istek = json.load(open(ist, encoding="utf-8"))
kotu = []
for s in istek["satirlar"]:
    p = os.path.join(klasor, s["anahtar"] + ".wav")
    if not os.path.exists(p):
        kotu.append(s); print(f"EKSİK {s['anahtar']}"); continue
    x, sr = sf.read(p, dtype="float32")
    st = rec.create_stream(); st.accept_waveform(sr, x); rec.decode_stream(st)
    duyulan = st.result.text.strip()
    puan = difflib.SequenceMatcher(None, norm(s["metin"]), norm(duyulan)).ratio()
    esik = 0.75 if len(norm(s["metin"])) > 14 else 0.6
    durum = "TAMAM" if puan >= esik else "TEKRAR"
    if durum == "TEKRAR": kotu.append(s)
    print(f"{durum} {puan:.2f} {s['anahtar']} | {s['metin']} -> {duyulan}")
json.dump({**{k: v for k, v in istek.items() if k != "satirlar"}, "satirlar": kotu},
          open(os.path.join(klasor, "tekrar.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"{len(kotu)} satır tekrar üretilmeli")
