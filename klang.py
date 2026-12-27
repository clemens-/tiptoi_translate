#!/usr/bin/env python3
"""Trennt Sprache von Geräuschen und Musik, damit nur die Sprache ersetzt wird.

Jede Spur bekommt eine Art (gespeichert in 03_transcripts/{buch}/klang.json, von Hand änderbar):
  klang     keine übersetzbare Sprache (Geräusch, Lachen, Lied) → Original bleibt
  sprache   Sprache ohne hörbaren Hintergrund                   → nur die neue Stimme
  gemischt  Sprache mit Geräusch oder Musik                     → neue Stimme auf dem Original-Hintergrund

Whisper erfindet zu Geräuschen Text ("Das war's für heute", "Rrrrr"), der Text allein reicht deshalb nicht.
Den Hintergrund liefert ein Demucs-Modell (Dialog/Effekte/Musik, MIT, 54 MB):
https://github.com/ZFTurbo/MVSEP-CDX23-Cinematic-Sound-Demixing
"""
import hashlib
import json
import re
import subprocess
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

VERSION     = 2        # erhöhen, wenn sich die Mischung ändert → gemischte Spuren entstehen neu
SR          = 22050    # Tiptoi-Format
VAD_SR      = 16000
VAD_FRAME   = 512
HINTERGRUND = -35      # dB unter der Sprache: leiser gilt als still
MIN_DAUER   = 0.3      # s Hintergrund, ab der er zählt
MAX_TEMPO   = 1.25     # so viel schneller darf die neue Stimme höchstens werden

MODELL_URL = ("https://github.com/ZFTurbo/MVSEP-CDX23-Cinematic-Sound-Demixing/releases/download/"
              "v.1.0.0/97d170e1-dbb4db15.th")
MODELL_SHA = "dbb4db154df7e45a5cb72d1659c48937e757f6d6b0eef8ca4199e6e38f8d8f37"

# ─── Text: erfunden oder nur ein Laut? ────────────────────────────────────────

_ERFUNDEN = re.compile(
    r"das war'?s für heute|bis zum nächsten mal|(vielen dank|danke) für'?s? (zuschauen|zuhören|zusehen)"
    r"|untertitel (im auftrag|von|der)|\.\.\.\s*\w+\s*\.\.\.", re.I)
_LAUT = re.compile(
    r"(.)\1{3,}.*|(ha|he|hi|ho|hä|hm|mh|mm)+h*|h+[aeiouäöü]+h*|[aeouäöü]+h+|m+h*|m*h+m*|a+u+a?|w[ua]+f+|mi+au+|mu+h+"
    r"|hu+ch|hach|hmpf|oink|wack|wup|hup|fuh|m[öä]+c?k?h?|blech|klapp|be+p|pie*p|quak|gack|zsch|g?r{3,}|z{3,}|puh|lachen|applaus",
    re.I)


def nur_laut(text: str) -> bool:
    """True, wenn der Text nur aus Lauten besteht ("Rrrrr", "Hahaha!", "Wuff wuff")."""
    worte = re.findall(r"\w+", text)
    return all(_LAUT.fullmatch(w) for w in worte)


def ist_klang(text: str, anteil: float, spitze: float, dauer: float) -> bool:
    """anteil = Anteil der Spur mit Sprache, spitze = höchste Sprach-Wahrscheinlichkeit (Silero VAD)."""
    if not text.strip() or spitze < 0.5 or _ERFUNDEN.search(text) or nur_laut(text):
        return True
    return anteil < 0.05 and len(text) / dauer < 5   # fast keine Sprache, kaum Text: Lied oder Geräusch


# ─── Messen ───────────────────────────────────────────────────────────────────

_vad = None


def _lade(datei: Path, sr: int) -> np.ndarray:
    from faster_whisper.audio import decode_audio
    return decode_audio(str(datei), sampling_rate=sr)


def _sprach_wk(audio16: np.ndarray) -> np.ndarray:
    global _vad
    if _vad is None:
        from faster_whisper.vad import get_vad_model
        _vad = get_vad_model()
    return np.asarray(_vad(np.pad(audio16, (0, -len(audio16) % VAD_FRAME)).astype(np.float32))).ravel()


def _pegel(audio16: np.ndarray) -> np.ndarray:
    fenster = np.pad(audio16, (0, -len(audio16) % VAD_FRAME)).reshape(-1, VAD_FRAME)
    return 20 * np.log10(np.sqrt((fenster ** 2).mean(1)) + 1e-6)


def _bereiche(wk: np.ndarray, luecke: float = 0.35, rand: float = 0.15) -> list[list[float]]:
    """Sprachbereiche in Sekunden, kurze Pausen geschlossen, mit etwas Rand."""
    s = VAD_FRAME / VAD_SR
    out: list[list[float]] = []
    for i in np.flatnonzero(wk > 0.35):
        a, b = max(0.0, i * s - rand), min((i + 1) * s + rand, len(wk) * s)
        if out and a - out[-1][1] < luecke:
            out[-1][1] = b
        else:
            out.append([a, b])
    return [[round(float(a), 3), round(float(b), 3)] for a, b in out]


def _messen(datei: Path) -> dict:
    audio = _lade(datei, VAD_SR)
    wk, db = _sprach_wk(audio), _pegel(audio)
    n = min(len(wk), len(db))
    wk, db = wk[:n], db[:n]
    sprache = wk > 0.5
    # Frames mit Abstand zur Sprache, sonst zählt der Nachhall als Hintergrund
    fern = np.convolve(wk > 0.15, np.ones(7), "same") == 0
    laut = float(np.percentile(db[sprache], 75)) if sprache.any() else 0.0
    return {
        "dauer":   round(len(audio) / VAD_SR, 2),
        "anteil":  round(float(sprache.mean()), 3) if n else 0.0,
        "spitze":  round(float(wk.max()), 2) if n else 0.0,
        "still":   round(float(np.percentile(db, 5)) - laut, 1) if n else 0.0,   # leiseste Stelle unter der Sprache
        "geraeusch": round(float((fern & (db > laut + HINTERGRUND)).sum()) * VAD_FRAME / VAD_SR, 2),
    }


def einordnen(oggs: list[Path], text_von, cache: Path, kerne: int) -> dict[str, dict]:
    """Art jeder Spur. Vorhandene Einträge in cache bleiben, auch von Hand geänderte."""
    daten = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    neu = [o for o in oggs if o.stem not in daten]
    if neu:
        _sprach_wk(np.zeros(VAD_FRAME, np.float32))   # Modell einmal laden, bevor die Threads es teilen
        with ThreadPoolExecutor(kerne) as pool:
            for ogg, m in zip(neu, pool.map(_messen, neu)):
                if ist_klang(text_von(ogg.stem), m["anteil"], m["spitze"], max(m["dauer"], 0.1)):
                    art = "klang"
                # Nie still, auch nicht zwischen den Wörtern: vermutlich Musik darunter → trennen, dann nachsehen
                elif m["geraeusch"] >= MIN_DAUER or m["still"] > HINTERGRUND:
                    art = "gemischt"
                else:
                    art = "sprache"
                daten[ogg.stem] = {"art": art, **m}
        sichern(daten, cache)
    return daten


def sichern(daten: dict, cache: Path) -> None:
    tmp = cache.with_name(cache.name + ".tmp")
    tmp.write_text(json.dumps(daten, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(cache)


# ─── Trennen ──────────────────────────────────────────────────────────────────

def _modell(threads: int):
    import torch
    from fractions import Fraction
    from demucs.htdemucs import HTDemucs

    datei = Path.home() / ".cache" / "tiptoi" / MODELL_URL.rsplit("/", 1)[1]
    if not datei.exists():
        print("  Lade Trennmodell (54 MB) ...", flush=True)
        with urllib.request.urlopen(MODELL_URL, timeout=120) as r:
            inhalt = r.read()
        if hashlib.sha256(inhalt).hexdigest() != MODELL_SHA:
            raise RuntimeError("Trennmodell: Prüfsumme stimmt nicht")
        datei.parent.mkdir(parents=True, exist_ok=True)
        tmp = datei.with_suffix(".part")
        tmp.write_bytes(inhalt)
        tmp.replace(datei)
    torch.set_num_threads(threads)
    with torch.serialization.safe_globals([HTDemucs, Fraction]):   # kein beliebiger Code aus der Datei
        paket = torch.load(datei, map_location="cpu", weights_only=True)
    modell = HTDemucs(*paket["args"], **paket["kwargs"])
    modell.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in paket["state"].items()})
    modell.use_train_segment = False   # kurze Spuren nicht auf 8,7 s auffüllen
    return modell.eval()


def trennen(oggs: list[Path], daten: dict, ordner: Path, cache: Path, threads: int) -> None:
    """Legt für jede gemischte Spur den Hintergrund (Original minus Stimme) in ordner ab."""
    offen = [o for o in oggs if daten[o.stem]["art"] == "gemischt" and "bereiche" not in daten[o.stem]]
    if not offen:
        return
    import soundfile as sf
    import torch
    from demucs.apply import apply_model

    minuten = sum(daten[o.stem]["dauer"] for o in offen) / 60
    print(f"  {len(offen)} Spuren ({minuten:.0f} min Ton) werden in Stimme und Hintergrund getrennt, "
          "das dauert ohne Grafikkarte ein Mehrfaches davon ...", flush=True)
    modell = _modell(threads)
    ordner.mkdir(parents=True, exist_ok=True)
    for i, ogg in enumerate(offen, 1):
        eintrag = daten[ogg.stem]
        audio = _lade(ogg, 44100)
        with torch.no_grad():
            stimme = apply_model(modell, torch.from_numpy(audio)[None, None].repeat(1, 2, 1),
                                 shifts=0, overlap=0.1)[0, modell.sources.index("speech")].mean(0).numpy()
        tmp = ordner / f"{ogg.stem}.wav"
        dialog16, rest = _umrechnen(stimme, 44100, VAD_SR), audio - stimme
        wk = _sprach_wk(dialog16)
        n = min(len(wk), len(_pegel(dialog16)))
        db_stimme, db_rest = _pegel(dialog16)[:n], _pegel(_umrechnen(rest, 44100, VAD_SR))[:n]
        aktiv = wk[:n] > 0.5
        laut = float(np.percentile(db_stimme[aktiv], 75)) if aktiv.any() else -25.0
        hoerbar = float((db_rest > laut + HINTERGRUND).sum()) * VAD_FRAME / VAD_SR
        original_wk = _sprach_wk(_lade(ogg, VAD_SR))[:n]
        eintrag["bereiche"] = _bereiche(np.maximum(wk[:n], original_wk))
        eintrag["pegel"] = round(laut, 1)
        if hoerbar < MIN_DAUER and eintrag["geraeusch"] < MIN_DAUER or not eintrag["bereiche"]:
            eintrag["art"] = "sprache"      # doch kein Hintergrund
        else:
            sf.write(tmp, _umrechnen(rest, 44100, SR), SR, subtype="PCM_16")
        sichern(daten, cache)
        if i % 10 == 0 or i == len(offen):
            print(f"  Getrennt: {i}/{len(offen)}", flush=True)


def _umrechnen(audio: np.ndarray, von: int, nach: int) -> np.ndarray:
    from math import gcd
    from scipy.signal import resample_poly
    g = gcd(von, nach)
    return resample_poly(audio, nach // g, von // g).astype(np.float32)


# ─── Mischen ──────────────────────────────────────────────────────────────────

def _stuecke(tts: np.ndarray, pause: float = 0.3) -> list[np.ndarray]:
    """Neue Stimme an den Sprechpausen zerlegen, Stille am Rand entfernen."""
    f = SR // 50
    n = len(tts) // f
    laut = np.sqrt((tts[:n * f].reshape(-1, f) ** 2).mean(1)) > 0.004
    idx = np.flatnonzero(laut)
    if not len(idx):
        return []
    grenzen = np.flatnonzero(np.diff(idx) * f / SR > pause)
    anfang = [idx[0], *idx[grenzen + 1]]
    ende   = [*idx[grenzen], idx[-1]]
    return [tts[max(0, a - 2) * f:(e + 4) * f] for a, e in zip(anfang, ende)]


def platzieren(laengen: list[float], bereiche: list[list[float]], pause: float = 0.15) -> list[float]:
    """Startzeiten der Stücke: gleicher Fortschritt wie die Sprache im Original, gern am Anfang eines Bereichs."""
    gesamt, neu = sum(b - a for a, b in bereiche), sum(laengen)
    starts, fertig, frei = [], 0.0, 0.0
    for laenge in laengen:
        rest = fertig / neu * gesamt
        for a, b in bereiche:
            if rest < b - a:
                break
            rest -= b - a
        ziel = a + min(rest, b - a)
        nah = min((x for x, _ in bereiche), key=lambda x: abs(x - ziel))
        if abs(nah - ziel) < 1.0:
            ziel = nah
        start = max(ziel, frei)
        starts.append(start)
        frei = start + laenge + pause
        fertig += laenge
    # Hinten übergelaufen? Dann rücken die Stücke, soweit Platz ist, nach vorne
    grenze = max(bereiche[-1][1], 0.0)
    for i in range(len(starts) - 1, -1, -1):
        starts[i] = max(min(starts[i], grenze - laengen[i]), 0.0)
        grenze = starts[i] - pause
    for i in range(1, len(starts)):   # passt nicht alles hinein: lieber länger als übereinander
        starts[i] = max(starts[i], starts[i - 1] + laengen[i - 1] + pause)
    return starts


def _ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-nostdin", "-y", *args], check=True, capture_output=True)


def _rauschsperre(bett: np.ndarray, stimme_db: float) -> np.ndarray:
    """Stellt den Hintergrund stumm, wo er nur aus Trennresten besteht (Rauschen, leise deutsche Stimme).
    Im Original ist es dort oft völlig still, deshalb wären die Reste in den Sprechpausen hörbar."""
    f = SR // 50   # 20 ms
    n = -(-len(bett) // f)
    leistung = (np.pad(bett, (0, n * f - len(bett))).reshape(n, f) ** 2).mean(1)
    db = 10 * np.log10(np.convolve(leistung, np.ones(10) / 10, "same") + 1e-12)
    auf = db > stimme_db + HINTERGRUND
    kern = np.ones(25)                                      # 0,25 s vor und nach jedem Geräusch offen lassen
    offen = (np.convolve(auf, kern, "same") > 0).astype(np.float32)
    weich = np.convolve(np.pad(offen, 5, "edge"), np.ones(11) / 11, "valid")
    return bett * np.interp(np.arange(len(bett)) / f, np.arange(n) + 0.5, weich).astype(np.float32)


def mischen(original: Path, hintergrund: Path, stimme: Path, ziel: Path, eintrag: dict,
            max_bytes: int | None = None) -> None:
    """Original außerhalb der Sprache, darunter nur der Hintergrund, darüber die neue Stimme."""
    import soundfile as sf

    bereiche = eintrag["bereiche"]
    orig, bett = _lade(original, SR), _rauschsperre(_lade(hintergrund, SR), eintrag["pegel"])
    n = min(len(orig), len(bett))
    maske = np.zeros(n, np.float32)
    for a, b in bereiche:
        maske[int(a * SR):int(b * SR)] = 1
    k = int(0.04 * SR)   # weiche Übergänge
    maske = np.convolve(np.pad(maske, k, "edge"), np.ones(k) / k, "same")[k:k + n]
    ton = orig[:n] * (1 - maske) + bett[:n] * maske

    with tempfile.TemporaryDirectory() as tmp:
        stuecke = _stuecke(_lade(stimme, SR))
        if not stuecke:
            raise ValueError("neue Stimme ist leer")
        platz = bereiche[-1][1] - bereiche[0][0]
        lang = sum(len(s) for s in stuecke) / SR + 0.15 * (len(stuecke) - 1)
        tempo = min(MAX_TEMPO, lang / platz)
        if tempo > 1.02:
            sf.write(f"{tmp}/a.wav", np.concatenate(
                [np.concatenate([s, np.zeros(int(0.5 * SR), np.float32)]) for s in stuecke]), SR)
            _ffmpeg("-i", f"{tmp}/a.wav", "-af", f"atempo={tempo:.3f}", f"{tmp}/b.wav")
            stuecke = _stuecke(_lade(Path(f"{tmp}/b.wav"), SR))
        rms = _pegel(_umrechnen(np.concatenate(stuecke), SR, VAD_SR))
        gain = 10 ** (np.clip(eintrag["pegel"] - np.percentile(rms[rms > -45], 75), -12, 12) / 20) \
            if (rms > -45).any() else 1.0
        starts = platzieren([len(s) / SR for s in stuecke], bereiche)
        ende = max(int(s * SR) + len(t) for s, t in zip(starts, stuecke))
        ton = np.pad(ton, (0, max(0, ende - len(ton))))
        for start, stueck in zip(starts, stuecke):
            p = int(start * SR)
            ton[p:p + len(stueck)] += stueck * gain
        spitze = float(np.abs(ton).max())
        if spitze > 0.98:
            ton *= 0.98 / spitze
        sf.write(f"{tmp}/mix.wav", ton, SR, subtype="PCM_16")
        # Gleich passend kodieren: der Patcher würde sonst alles beschleunigen, auch die Musik
        for q in (["-q:a", "4"], ["-q:a", "3"], ["-q:a", "2"], ["-q:a", "1"], ["-q:a", "0"], ["-b:a", "20k"], ["-b:a", "16k"]):
            _ffmpeg("-i", f"{tmp}/mix.wav", "-c:a", "libvorbis", "-ac", "1", "-ar", str(SR), *q, f"{tmp}/mix.ogg")
            daten = Path(f"{tmp}/mix.ogg").read_bytes()
            if not max_bytes or len(daten) <= max_bytes:
                break
    teil = ziel.with_name(ziel.name + ".part")
    teil.write_bytes(daten)
    teil.replace(ziel)
