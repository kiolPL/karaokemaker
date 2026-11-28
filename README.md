# Karaoke Maker

Turn any song into a karaoke video, fully offline on your own PC.

Give it an MP3 (or a YouTube link) and, optionally, a background video or image. It removes the vocals, finds out exactly when every word is sung, and renders a 1080p MP4 with the lyrics filling in word by word.

## Features

- **Vocal removal** – the singer is taken out of the mix; optionally keep a quiet guide vocal.
- **Word-level timing** – each word lights up when it is sung.
- **Lyrics three ways** – paste them yourself for exact words, let the program look them up online ([lrclib.net](https://lrclib.net)), or have them transcribed from the song.
- **YouTube links** – paste a link instead of choosing a file; the audio is saved to `Music\Karaoke`.
- **Backgrounds** – your own video (looped to the song length), an image, or an animated gradient.
- **Visualizer** – music-reactive spectrum ring, stereo scope, kaleidoscope, waveform strips and bass-hit flashes (can be turned off).
- **Fast re-runs** – vocal separation is cached, so fixing a word in the lyrics and rendering again takes seconds.

## Requirements

- Windows 10 or 11
- [Python 3.12](https://www.python.org/downloads/) (the `py` launcher must be installed)
- [ffmpeg](https://ffmpeg.org/) on `PATH` – e.g. `winget install Gyan.FFmpeg`
- An NVIDIA GPU is strongly recommended (it also works on CPU, just much slower)
- About 10 GB of free disk space for the components downloaded on first run

## Installation

```bat
git clone https://github.com/kiolPL/karaokemaker.git
cd karaokemaker
install.bat
```

`install.bat` creates a private Python environment in `%LOCALAPPDATA%\KaraokeMaker`, so the project folder can be moved freely. Running `Karaoke Maker.bat` for the first time also runs the installer automatically.

## Usage

Double-click **`Karaoke Maker.bat`**, then:

1. Choose a song file, or paste a YouTube link.
2. Optionally choose a background video or image.
3. Optionally paste the lyrics. Lines like `[Chorus]` are ignored.
4. Click **Create karaoke**.

The video is saved next to the song as `<song name> (karaoke).mp4`. If the lyrics were found or transcribed automatically, they appear in the lyrics box afterwards – correct any wrong words and click the button again.

Online lookup works best when the file or video title has the form `Artist - Title`.

### Command line

```bat
%LOCALAPPDATA%\KaraokeMaker\venv\Scripts\python.exe -m karaoke.pipeline "song.mp3" [options]
```

| Option | Meaning |
| --- | --- |
| `--background FILE` | video or image shown behind the lyrics |
| `--lyrics-file FILE` | text file with the lyrics |
| `--online-lyrics` | look the lyrics up online when none are given |
| `--language CODE` | language for transcription, e.g. `en`, `pl` (default: detect) |
| `--guide 0-100` | keep the original vocals at this volume |
| `--no-visualizer` | plain background without effects |
| `--fast` | quicker, slightly less clean vocal removal |
| `--output FILE` | where to write the video |

The song argument can also be a YouTube URL.

## How it works

1. **Separation** – [Demucs](https://github.com/facebookresearch/demucs) splits the song into a vocal track and an instrumental.
2. **Lyrics** – pasted text, an online lookup, or a transcription of the vocal track with [Whisper](https://github.com/openai/whisper).
3. **Timing** – forced alignment with torchaudio's [MMS_FA](https://pytorch.org/audio/stable/tutorials/forced_alignment_for_multilingual_data_tutorial.html) pipeline matches every word of the lyrics to the vocal track.
4. **Rendering** – an ASS subtitle file with karaoke fill is burned into the video by ffmpeg, together with the visualizer filters.

## Limitations

- Latin and Cyrillic scripts align well; Chinese, Japanese and Korean are unreliable.
- Very fast rap may highlight less precisely than slower singing.
- Automatic transcription mishears some sung words – paste the lyrics when accuracy matters.

## Third-party components

This project downloads and uses third-party models and libraries, each under its own license. Note in particular that the MMS forced-alignment model weights are released under **CC BY-NC 4.0** (non-commercial use). Only download and process material you have the right to use.

## License

The code in this repository is released under the [MIT License](LICENSE). Third-party models and libraries keep their own licenses (see above).
