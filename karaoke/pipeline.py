"""Karaoke Maker pipeline: song -> stems -> timed lyrics -> karaoke video.

Run as:  python -m karaoke.pipeline song.mp3 [--background file] [--lyrics-file txt]
Progress is printed as lines starting with "@@" followed by JSON, for the app window.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from .subtitles import build_ass

APP_DIR = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "KaraokeMaker"
CACHE = APP_DIR / "cache"
SR = 44100
ALIGN_SR = 16000
MAX_LINE_CHARS = 36
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
NOWIN = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def emit(stage, progress=None, msg="", **extra):
    print("@@" + json.dumps({"stage": stage, "progress": progress, "msg": msg, **extra}), flush=True)


def device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def free_gpu():
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def decode(path, sr, channels):
    """Decode any audio file to float32 samples, shape (channels, n)."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-vn",
           "-f", "f32le", "-ac", str(channels), "-ar", str(sr), "-"]
    res = subprocess.run(cmd, capture_output=True, creationflags=NOWIN)
    if res.returncode or not res.stdout:
        raise RuntimeError("Could not read audio: " + res.stderr.decode("utf-8", "replace").strip())
    return np.frombuffer(res.stdout, np.float32).reshape(-1, channels).T.copy()


# ---------------------------------------------------------------- vocals
def separate(audio, work, model_name):
    voc_path, inst_path = work / "vocals.wav", work / "instrumental.wav"
    if voc_path.exists() and inst_path.exists():
        emit("separate", 1.0, "Vocals already separated (cached)")
        return
    emit("separate", None, "Removing vocals...")
    import soundfile as sf
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    wav = torch.from_numpy(decode(audio, SR, 2))
    model = get_model(model_name)
    model.eval()
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    with torch.no_grad():
        stems = apply_model(model, ((wav - mean) / std)[None], device=device(),
                            split=True, overlap=0.25, progress=False)[0]
    stems = stems.cpu() * std + mean
    vi = model.sources.index("vocals")
    vocals = stems[vi]
    inst = sum(stems[i] for i in range(len(model.sources)) if i != vi)
    for path, data in ((voc_path, vocals), (inst_path, inst)):
        tmp = path.with_suffix(".tmp.wav")
        sf.write(str(tmp), data.clamp(-1, 1).T.numpy(), SR, subtype="PCM_16")
        tmp.replace(path)
    del model, stems
    free_gpu()
    emit("separate", 1.0, "Vocals removed")


# ---------------------------------------------------------------- lyrics text
def transcribe(work, language, model_name):
    """Returns [{"start", "end", "text"}] for each sung phrase Whisper hears."""
    cache = work / f"segments_{model_name}_{language or 'auto'}.json"
    if cache.exists():
        emit("transcribe", 1.0, "Lyrics already transcribed (cached)")
        return json.loads(cache.read_text("utf-8"))
    emit("transcribe", None, "Listening to the lyrics...")
    import soundfile as sf
    import whisper
    dev = device()
    model = whisper.load_model(model_name, device=dev)
    result = model.transcribe(str(work / "vocals.wav"), language=language or None,
                              condition_on_previous_text=False, fp16=dev == "cuda", verbose=None)
    del model
    free_gpu()
    vocals, sr = sf.read(str(work / "vocals.wav"), dtype="float32", always_2d=True)
    vocals = vocals.mean(1)
    segments, repeats = [], 0
    for seg in result["segments"]:
        text = seg["text"].strip()
        part = vocals[int(seg["start"] * sr):int(seg["end"] * sr)]
        loud = float(np.sqrt((part ** 2).mean())) if len(part) else 0.0
        repeats = repeats + 1 if segments and segments[-1]["text"] == text else 0
        # Drop text invented over silence, and endless repeats of one line.
        if not text or loud < 0.003 or repeats >= 4:
            continue
        segments.append({"start": round(seg["start"], 2), "end": round(seg["end"], 2), "text": text})
    cache.write_text(json.dumps(segments, ensure_ascii=False), "utf-8")
    emit("transcribe", 1.0, f"Heard {len(segments)} lines ({result.get('language', '?')})")
    return segments


def split_long(line):
    """Break a line that would not fit on screen, near its middle."""
    words = line.split()
    if len(line) <= MAX_LINE_CHARS or len(words) < 2:
        return [" ".join(words)] if words else []
    best, best_diff = 1, 10 ** 9
    for i in range(1, len(words)):
        diff = abs(len(" ".join(words[:i])) - len(" ".join(words[i:])))
        if diff < best_diff:
            best, best_diff = i, diff
    return split_long(" ".join(words[:best])) + split_long(" ".join(words[best:]))


def prepare_lines(raw_lines, windows=None):
    """Clean and split lines. Returns (lines, windows) with one window per line (or None)."""
    lines, wins = [], []
    for i, raw in enumerate(raw_lines):
        raw = raw.strip()
        if not raw or re.fullmatch(r"[\[(].*[\])]", raw):   # skip "[Chorus]" style markers
            continue
        for part in split_long(raw):
            lines.append(part)
            wins.append(windows[i] if windows else None)
    return lines, wins


def blocks_from_segments(segments):
    """Group heard phrases into passages separated by pauses; each phrase gets its passage's time span."""
    windows, start = [], 0
    for i in range(1, len(segments) + 1):
        if i == len(segments) or segments[i]["start"] - segments[i - 1]["end"] > 2.0:
            span = (segments[start]["start"], segments[i - 1]["end"])
            windows.extend([span] * (i - start))
            start = i
    return windows


# ---------------------------------------------------------------- timing
def emissions(wav, model, dev):
    """Run the acoustic model over long audio in overlapping windows.

    Each window gets 2 s of context on both sides that is then thrown away,
    so frame k of the result is always at k * 20 ms.
    """
    import torch
    hop, chunk, margin = 320, 30 * ALIGN_SR, 2 * ALIGN_SR
    n = wav.shape[1]
    out = []
    with torch.inference_mode():
        for i in range(0, n, chunk):
            s, e = max(0, i - margin), min(n, i + chunk + margin)
            piece = wav[:, s:e]
            if piece.shape[1] < 4000:
                piece = torch.nn.functional.pad(piece, (0, 4000 - piece.shape[1]))
            em, _ = model(piece.to(dev))
            em = em[0].float().cpu()
            skip = (i - s) // hop
            out.append(em[skip:skip + chunk // hop])
            emit("align", min(0.9, (i + chunk) / n * 0.9), "Timing the words...")
    return torch.cat(out, 0)


def tighten(letters):
    """A word whose letters straddle a long pause is pulled to the side holding most of it."""
    while len(letters) > 1:
        gaps = [letters[k + 1][0] - letters[k][1] for k in range(len(letters) - 1)]
        k = max(range(len(gaps)), key=gaps.__getitem__)
        if gaps[k] <= 1.5:
            break
        letters = letters[k + 1:] if len(letters) - (k + 1) >= k + 1 else letters[:k + 1]
    return letters[0][0], letters[-1][1]


def align(work, lines, windows):
    """Forced alignment: find when each word of `lines` is sung in the vocal stem.

    windows[i] is an approximate (start, end) in seconds of the passage holding line i,
    or None to search the whole song.
    """
    emit("align", 0.0, "Timing the words...")
    import torch
    import torchaudio
    import torchaudio.functional as F
    from unidecode import unidecode

    dev = device()
    bundle = torchaudio.pipelines.MMS_FA
    model = bundle.get_model(with_star=False).to(dev).eval()
    vocab = bundle.get_dict(star=None)
    wav = torch.from_numpy(decode(work / "vocals.wav", ALIGN_SR, 1))
    em = emissions(wav, model, dev)
    del model
    free_gpu()
    em = torch.log_softmax(em, dim=-1)
    total, sec = em.shape[0], 0.02

    groups = []                      # consecutive lines sharing a window are aligned together
    for li, win in enumerate(windows):
        if groups and groups[-1][0] == win:
            groups[-1][1].append(li)
        else:
            groups.append((win, [li]))

    timed = []
    for win, idxs in groups:
        words, tokens = [], []       # words: [line index, text, first token, token count]
        for li in idxs:
            for word in lines[li].split():
                ids = [vocab[c] for c in unidecode(word).lower() if c in vocab and c != "-"]
                words.append([li, word, len(tokens), len(ids)])
                tokens.extend(ids)
        spans, f0 = [], 0
        if tokens:
            f1 = total
            if win:
                f0, f1 = max(0, int((win[0] - 1.5) / sec)), min(total, int((win[1] + 1.5) / sec) + 1)
            while f1 - f0 < len(tokens) * 2 and (f0 > 0 or f1 < total):
                f0, f1 = max(0, f0 - 50), min(total, f1 + 50)
            if f1 - f0 < len(tokens) * 2:
                raise RuntimeError("The lyrics are far too long for this song. Check that they belong to it.")
            path, scores = F.forced_align(em[None, f0:f1], torch.tensor([tokens], dtype=torch.int32), blank=0)
            spans = F.merge_tokens(path[0], scores[0].exp())
        for li, text, first, count in words:
            if count:
                start, end = tighten([((sp.start + f0) * sec, (sp.end + f0) * sec)
                                      for sp in spans[first:first + count]])
                timed.append({"line": li, "text": text, "start": start, "end": end})
            else:                    # digits / symbols only: placed between neighbours below
                timed.append({"line": li, "text": text, "start": None, "end": None})
    if not any(w["start"] is not None for w in timed):
        raise RuntimeError("No usable lyrics text to align.")

    for k, w in enumerate(timed):
        if w["start"] is None:
            prev_end = next((timed[j]["end"] for j in range(k - 1, -1, -1) if timed[j]["end"] is not None), 0.0)
            nxt = next((x["start"] for x in timed[k + 1:] if x["start"] is not None), prev_end + 0.4)
            w["start"], w["end"] = prev_end, max(prev_end + 0.05, min(nxt, prev_end + 0.6))
    prev_end = 0.0                   # keep everything in order where windows overlap
    for w in timed:
        w["start"] = max(w["start"], prev_end)
        w["end"] = prev_end = max(w["end"], w["start"] + 0.05)

    out = []
    for w in timed:
        word = {"text": w["text"], "start": round(w["start"], 3), "end": round(w["end"], 3)}
        # A new screen line starts with each lyric line, and wherever the singer pauses for long.
        if out and out[-1][0] == w["line"] and word["start"] - out[-1][1][-1]["end"] < 4.0:
            out[-1][1].append(word)
        else:
            out.append((w["line"], [word]))
    emit("align", 1.0, f"Timed {len(timed)} words")
    return [ws for _, ws in out]


# ---------------------------------------------------------------- video
def has_nvenc():
    cmd = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=256x256:d=0.2",
           "-c:v", "h264_nvenc", "-f", "null", "-"]
    return subprocess.run(cmd, capture_output=True, creationflags=NOWIN).returncode == 0


VIZ = (1280, 720)          # effects are drawn at this size, then scaled up to 1080p
RING_SIZE = 500            # the spectrum ring is drawn in a square this big
RING_SRC = (720, 256)      # size of the straight spectrum that gets bent into the ring


def write_ring_maps(work, r0=112, r1=247):
    """Lookup tables that bend a straight bar spectrum into a mirrored ring (for ffmpeg's remap),
    plus a rainbow wheel used to colour it."""
    import colorsys
    sw, sh = RING_SRC
    c = (RING_SIZE - 1) / 2
    yy, xx = np.mgrid[0:RING_SIZE, 0:RING_SIZE]
    dx, dy = xx - c, yy - c
    angle = np.abs(np.arctan2(dx, -dy)) / np.pi            # 0 at the top, 1 at the bottom, mirrored
    frac = (np.hypot(dx, dy) - r0) / (r1 - r0)             # 0 at the inner edge, 1 at the outer
    xs = np.clip(angle * (sw - 1), 0, sw - 1)
    ys = 2 + (1 - np.clip(frac, 0, 1)) * (sh - 1)
    ys[(frac < 0) | (frac > 1)] = 0                        # row 0 of the padded spectrum is black
    for name, data in (("ring_x.pgm", xs), ("ring_y.pgm", ys)):
        with open(work / name, "wb") as f:
            f.write(b"P5\n%d %d\n65535\n" % (RING_SIZE, RING_SIZE))
            f.write(np.round(data).astype(">u2").tobytes())
    wheel = np.array([colorsys.hsv_to_rgb(h / 255, 0.85, 1.0) for h in range(256)])
    rgb = (wheel[np.round(angle * 255).astype(int)] * 255).astype(np.uint8)
    with open(work / "ring_c.ppm", "wb") as f:
        f.write(b"P6\n%d %d\n255\n" % (RING_SIZE, RING_SIZE))
        f.write(rgb.tobytes())


def write_pulse(work, duration, fps=30):
    """Per-frame bass hits of the music, written as ffmpeg commands (colour split + flash)."""
    import soundfile as sf
    x, sr = sf.read(str(work / "instrumental.wav"), dtype="float32", always_2d=True)
    x = np.pad(x.mean(1), (0, 2048))
    n = int(duration * fps)
    starts = (np.arange(n) * sr / fps).astype(int)
    window = np.hanning(2048).astype(np.float32)
    energy = np.empty(n, np.float32)
    for a in range(0, n, 512):                             # in batches to keep memory small
        idx = starts[a:a + 512, None] + np.arange(2048)[None, :]
        energy[a:a + 512] = np.abs(np.fft.rfft(x[idx] * window, axis=1))[:, 1:8].sum(1)   # below ~150 Hz
    lo, hi = np.percentile(energy, 50), np.percentile(energy, 98)
    hit = np.clip((energy - lo) / max(hi - lo, 1e-6), 0, 1) ** 1.5
    level, lines, last = 0.0, [], None
    for i, h in enumerate(hit):
        level = max(float(h), level * 0.8)                 # instant attack, quick fade
        shift, flash = round(level * 26), round(level * 0.13, 3)
        if (shift, flash) != last:
            lines.append(f"{i / fps:.3f} rgbashift@rgb rh {shift}, rgbashift@rgb bh {-shift}, "
                         f"eq@kick brightness {flash};")
            last = (shift, flash)
    (work / "pulse.cmd").write_text("\n".join(lines) + "\n", "ascii")


def render(work, background, guide, output, visualizer=True, limit=None):
    import soundfile as sf
    duration = min(sf.info(str(work / "instrumental.wav")).duration, limit or 1e9)
    emit("render", 0.0, "Rendering video...")

    fit = "scale=1920:1080:force_original_aspect_ratio=increase,crop=1920:1080,setsar=1,fps=30"
    dim = "colorchannelmixer=rr=0.6:gg=0.6:bb=0.6"
    if background is None:
        if visualizer:
            bg = ["-f", "lavfi", "-i", "gradients=s=1920x1080:r=30:n=4:type=spiral:speed=0.02:"
                                       "c0=0x1a0633:c1=0x04243d:c2=0x2b0638:c3=0x071a3a"]
        else:
            bg = ["-f", "lavfi", "-i", "gradients=s=1920x1080:r=30:c0=0x231446:c1=0x0a2d50:"
                                       "x0=0:y0=0:x1=1920:y1=1080:speed=0.01"]
        base = "[0:v]null"
    elif Path(background).suffix.lower() in IMAGE_EXT:
        bg = ["-loop", "1", "-framerate", "30", "-i", str(background)]
        base = f"[0:v]{fit},{dim}"
    else:
        bg = ["-stream_loop", "-1", "-i", str(background)]
        base = f"[0:v]{fit},{dim}"

    audio_in = ["-i", "instrumental.wav"]
    if guide > 0:
        audio_in += ["-i", "vocals.wav"]
    music = "[1:a]"
    if visualizer:
        # Spectrum bars bent into a ring, a stereo scope inside it, colours cycling,
        # and a colour-split + flash on every bass hit. Lyrics are drawn on top, untouched.
        write_ring_maps(work)
        write_pulse(work, duration)
        m = 3 if guide > 0 else 2
        loop = ["-loop", "1", "-framerate", "30", "-i"]
        audio_in += loop + ["ring_x.pgm"] + loop + ["ring_y.pgm"] + loop + ["ring_c.ppm"]
        music = "[amain]"
        vw, vh = VIZ
        rx, ry = vw // 2 - RING_SIZE // 2, 40
        scope = 160
        vf = (
            "[1:a]asplit=6[amain][acqt][avec][akal][aw1][aw2];"
            # rainbow spectrum ring
            f"[acqt]showcqt=s={RING_SRC[0]}x{RING_SRC[1]}:r=30:axis=0:sono_h=0:bar_g=3:bar_v=130:count=3:"
            f"basefreq=30:endfreq=9000,format=gbrp,pad={RING_SRC[0]}:{RING_SRC[1] + 2}:0:2:black[spec];"
            f"[spec][{m}:v][{m + 1}:v]remap,format=gbrp[ring0];"
            f"[{m + 2}:v]format=gbrp[wheel];"
            "[ring0][wheel]blend=all_mode=multiply,format=gbrp[ring];"
            # stereo scope in the middle of the ring
            f"[avec]avectorscope=s={scope}x{scope}:r=30:zoom=1.6:draw=line:scale=cbrt:rc=10:gc=45:bc=24:rf=40:gf=40:bf=40,"
            "format=gbrp[vec];"
            # waveform strips along the top and bottom edges
            f"[aw1]showwaves=s={vw}x50:r=30:mode=cline:scale=sqrt:colors=0xff3df2,format=gbrp[w1];"
            f"[aw2]showwaves=s={vw}x50:r=30:mode=cline:scale=sqrt:colors=0x21e6ff,format=gbrp[w2];"
            f"color=c=black:s={vw}x{vh}:r=30,format=gbrp[blk];"
            f"[blk][ring]overlay=x={rx}:y={ry}:format=gbrp[f1];"
            f"[f1][vec]overlay=x={vw // 2 - scope // 2}:y={ry + RING_SIZE // 2 - scope // 2}:format=gbrp[f2];"
            "[f2][w1]overlay=x=0:y=0:format=gbrp[f3];"
            f"[f3][w2]overlay=x=0:y={vh - 50}:format=gbrp,split[fg][fgb];"
            "[fgb]gblur=sigma=9[glow];[fg][glow]blend=all_mode=screen[neon];"
            # full-screen kaleidoscope made from a long-trail scope, mirrored four ways
            f"[akal]avectorscope=s={vw // 4}x{vh // 4}:r=30:zoom=3:draw=line:scale=cbrt:rf=12:gf=10:bf=8:"
            "rc=45:gc=10:bc=70,split[k1][k2];[k2]hflip[k3];[k1][k3]hstack,split[k4][k5];[k5]vflip[k6];"
            f"[k4][k6]vstack,gblur=sigma=4,scale={vw}:{vh},format=gbrp,lutrgb=r=val*0.42:g=val*0.42:b=val*0.42[kal];"
            "[kal][neon]blend=all_mode=screen,hue=H=2*PI*t/9,scale=1920:1080:flags=bicubic,format=gbrp[viz];"
            f"{base},format=gbrp[bgv];"
            "[bgv][viz]blend=all_mode=screen,sendcmd=f=pulse.cmd,rgbashift@rgb=rh=0:bh=0,"
            "eq@kick=brightness=0,format=yuv420p,ass=lyrics.ass[v]"
        )
    else:
        vf = f"{base},format=yuv420p,ass=lyrics.ass[v]"
    if guide > 0:
        af = f"[2:a]volume={guide / 100:.2f}[g];{music}[g]amix=inputs=2:normalize=0[a]"
    else:
        af = f"{music}anull[a]"

    codec = (["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "24", "-b:v", "0",
              "-maxrate", "8M", "-bufsize", "16M"]
             if has_nvenc() else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-maxrate", "8M", "-bufsize", "16M"])
    cmd = (["ffmpeg", "-y", "-v", "error", "-nostdin", "-progress", "pipe:1", "-nostats"]
           + bg + audio_in
           + ["-filter_complex", vf + ";" + af, "-map", "[v]", "-map", "[a]", "-t", f"{duration:.3f}"]
           + codec + ["-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
                      "-movflags", "+faststart", str(output)])
    log = work / "ffmpeg.log"
    with open(log, "w", encoding="utf-8", errors="replace") as err:
        proc = subprocess.Popen(cmd, cwd=str(work), stdout=subprocess.PIPE, stderr=err,
                                text=True, creationflags=NOWIN)
        for line in proc.stdout:
            if line.startswith("out_time_us="):
                try:
                    emit("render", min(1.0, int(line.split("=")[1]) / 1e6 / duration), "Rendering video...")
                except ValueError:
                    pass
        proc.wait()
    if proc.returncode:
        raise RuntimeError("Video rendering failed:\n" + log.read_text("utf-8", "replace")[-1500:])
    emit("render", 1.0, "Video rendered")


# ---------------------------------------------------------------- online helpers
def download(url):
    """Download a video's audio as MP3 into Music\\Karaoke and return its path."""
    emit("download", None, "Downloading the song...")
    folder = Path.home() / "Music" / "Karaoke"
    folder.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "yt_dlp", "-q", "--no-warnings", "--no-playlist", "--windows-filenames",
           "-x", "--audio-format", "mp3", "--audio-quality", "0",
           "-o", str(folder / "%(title)s.%(ext)s"), "--print", "after_move:filepath", url]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                         env=dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1"), creationflags=NOWIN)
    lines = [ln for ln in res.stdout.splitlines() if ln.strip()]
    if res.returncode or not lines or not Path(lines[-1]).exists():
        raise RuntimeError("Could not download from that link: " + (res.stderr.strip()[-400:] or "unknown error"))
    emit("download", 1.0, "Song downloaded", path=lines[-1])
    return Path(lines[-1])


def fetch_lyrics(name, duration):
    """Look the song up on lrclib.net by its file name ("Artist - Title"). Returns text or None."""
    import urllib.parse
    import urllib.request
    name = re.sub(r"[\[(][^\])]*[\])]", " ", name)          # drop "(Official Video)" and the like
    name = re.sub(r"\s+", " ", name).strip(" -")
    if not name:
        return None
    if " - " in name:
        artist, track = name.split(" - ", 1)
        params = {"artist_name": artist.strip(), "track_name": track.strip()}
    else:
        params = {"q": name}
    emit("transcribe", None, "Looking up the lyrics online...")
    req = urllib.request.Request("https://lrclib.net/api/search?" + urllib.parse.urlencode(params),
                                 headers={"User-Agent": "KaraokeMaker/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            found = json.load(resp)
    except Exception:
        return None
    found = [d for d in found if (d.get("plainLyrics") or "").strip() and not d.get("instrumental")]
    if not found:
        return None
    best = min(found, key=lambda d: abs((d.get("duration") or 0) - duration))
    return best["plainLyrics"]


# ---------------------------------------------------------------- main
def run(args):
    if re.match(r"https?://", args.audio.strip()):
        audio = download(args.audio.strip())
    else:
        audio = Path(args.audio).resolve()
    if not audio.exists():
        raise RuntimeError(f"File not found: {audio}")
    background = Path(args.background).resolve() if args.background else None
    if background and not background.exists():
        raise RuntimeError(f"File not found: {background}")
    output = Path(args.output).resolve() if args.output else audio.with_name(audio.stem + " (karaoke).mp4")

    demucs_model = "htdemucs" if args.fast else "htdemucs_ft"
    digest = hashlib.sha1(audio.read_bytes()).hexdigest()[:16]
    work = CACHE / f"{digest}_{demucs_model}"
    work.mkdir(parents=True, exist_ok=True)

    separate(audio, work, demucs_model)

    pasted = Path(args.lyrics_file).read_text("utf-8-sig") if args.lyrics_file else ""
    if not pasted.strip() and args.online_lyrics:
        import soundfile as sf
        pasted = fetch_lyrics(audio.stem, sf.info(str(work / "instrumental.wav")).duration) or ""
        if pasted.strip():
            emit("lyrics", None, "", text=pasted.strip())
            emit("transcribe", 1.0, "Lyrics found online")
    if pasted.strip():
        lines, windows = prepare_lines(pasted.splitlines())
    else:
        segments = transcribe(work, args.language, args.whisper_model)
        if not segments:
            raise RuntimeError("No singing was detected in this file.")
        lines, windows = prepare_lines([seg["text"] for seg in segments], blocks_from_segments(segments))
        emit("lyrics", None, "", text="\n".join(lines))
    if not lines:
        raise RuntimeError("The lyrics are empty.")

    timed = align(work, lines, windows)
    (work / "timing.json").write_text(json.dumps(timed, ensure_ascii=False, indent=1), "utf-8")
    (work / "lyrics.ass").write_text(build_ass(timed, audio.stem), "utf-8")

    render(work, background, args.guide, output, not args.no_visualizer)
    emit("done", 1.0, "Done", output=str(output))


def main():
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description="Make a karaoke video from a song.")
    p.add_argument("audio", help="song file, or a YouTube link")
    p.add_argument("--background", help="video or image to show behind the lyrics")
    p.add_argument("--lyrics-file", help="text file with the lyrics (otherwise they are transcribed)")
    p.add_argument("--online-lyrics", action="store_true",
                   help="when no lyrics are given, look them up on lrclib.net before transcribing")
    p.add_argument("--language", help="language code for transcription, e.g. en, pl (default: detect)")
    p.add_argument("--guide", type=int, default=0, help="keep the original vocals at this volume, 0-100")
    p.add_argument("--no-visualizer", action="store_true", help="plain video without music-reactive effects")
    p.add_argument("--output")
    p.add_argument("--fast", action="store_true", help="quicker, slightly less clean vocal removal")
    p.add_argument("--whisper-model", default="large-v3")
    args = p.parse_args()
    try:
        run(args)
    except Exception as exc:  # reported to the app window as a readable message
        import traceback
        traceback.print_exc()
        emit("error", None, str(exc))
        sys.exit(1)


if __name__ == "__main__":
    main()
