"""Karaoke Maker - desktop window. Runs karaoke.pipeline in a separate process."""
import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path
from tkinter import filedialog

import customtkinter as ctk

HERE = Path(__file__).resolve().parent
APP_DIR = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "KaraokeMaker"
NOWIN = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0

LANGUAGES = {"Detect automatically": "", "English": "en", "Polish": "pl", "Spanish": "es",
             "German": "de", "French": "fr", "Italian": "it", "Portuguese": "pt",
             "Dutch": "nl", "Swedish": "sv", "Czech": "cs", "Ukrainian": "uk", "Russian": "ru"}

# Share of the overall progress bar taken by each stage: (start, size).
STAGES = {"download": (0.0, 0.0), "separate": (0.0, 0.35), "transcribe": (0.35, 0.2), "align": (0.55, 0.15), "render": (0.7, 0.3)}

AUDIO_TYPES = [("Audio", "*.mp3 *.wav *.flac *.m4a *.ogg *.opus *.aac"), ("All files", "*.*")]
BG_TYPES = [("Video or image", "*.mp4 *.mov *.mkv *.webm *.avi *.gif *.png *.jpg *.jpeg *.webp *.bmp"),
            ("All files", "*.*")]


class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        self.title("Karaoke Maker")
        self.geometry("760x810")
        self.minsize(640, 600)

        self.audio = ctk.StringVar()
        self.link = ctk.StringVar()
        self.online = ctk.BooleanVar(value=True)
        self.visualizer = ctk.BooleanVar(value=True)
        self.background = ctk.StringVar()
        self.language = ctk.StringVar(value="Detect automatically")
        self.guide = ctk.IntVar(value=0)
        self.fast = ctk.BooleanVar(value=False)
        self.proc = None
        self.events = queue.Queue()
        self.output = None
        self.log_tail = []

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(3, weight=1)
        pad = {"padx": 18, "pady": (10, 0)}

        self._file_row(0, "Song", self.audio, "Choose the song (MP3)...", self.pick_audio, pad)
        self._file_row(1, "YouTube link", self.link, "...or paste a YouTube link instead of choosing a file",
                       None, pad, clearable=True)
        self._file_row(2, "Background", self.background, "Optional video or image - empty for a plain background",
                       self.pick_background, pad, clearable=True)

        box = ctk.CTkFrame(self, fg_color="transparent")
        box.grid(row=3, column=0, sticky="nsew", **pad)
        box.grid_columnconfigure(0, weight=1)
        box.grid_rowconfigure(1, weight=1)
        ctk.CTkLabel(box, text="Lyrics  -  paste them for exact words, or leave empty to have them found "
                               "automatically", anchor="w").grid(row=0, column=0, sticky="ew")
        self.lyrics = ctk.CTkTextbox(box, wrap="word", font=ctk.CTkFont(size=14))
        self.lyrics.grid(row=1, column=0, sticky="nsew", pady=(4, 0))

        opts = ctk.CTkFrame(self, fg_color="transparent")
        opts.grid(row=4, column=0, sticky="ew", **pad)
        opts.grid_columnconfigure(3, weight=1)
        ctk.CTkLabel(opts, text="Language (when heard)").grid(row=0, column=0, padx=(0, 8))
        ctk.CTkOptionMenu(opts, variable=self.language, values=list(LANGUAGES), width=190).grid(row=0, column=1)
        ctk.CTkLabel(opts, text="Original vocals").grid(row=0, column=2, padx=(24, 8))
        ctk.CTkSlider(opts, from_=0, to=60, number_of_steps=12, variable=self.guide,
                      command=lambda _=None: self._guide_text()).grid(row=0, column=3, sticky="ew")
        self.guide_label = ctk.CTkLabel(opts, text="off", width=44)
        self.guide_label.grid(row=0, column=4, padx=(8, 0))
        ctk.CTkCheckBox(opts, text="Faster, slightly less clean vocal removal",
                        variable=self.fast).grid(row=1, column=0, columnspan=5, sticky="w", pady=(10, 0))
        ctk.CTkCheckBox(opts, text="When the lyrics box is empty, look the lyrics up online (lrclib.net) "
                                   "before listening for them",
                        variable=self.online).grid(row=2, column=0, columnspan=5, sticky="w", pady=(8, 0))
        ctk.CTkCheckBox(opts, text="Visualizer effects that react to the music (slower to render)",
                        variable=self.visualizer).grid(row=3, column=0, columnspan=5, sticky="w", pady=(8, 0))

        self.start_btn = ctk.CTkButton(self, text="Create karaoke", height=44,
                                       font=ctk.CTkFont(size=16, weight="bold"), command=self.toggle)
        self.start_btn.grid(row=5, column=0, sticky="ew", padx=18, pady=(16, 0))

        self.bar = ctk.CTkProgressBar(self)
        self.bar.set(0)
        self.bar.grid(row=6, column=0, sticky="ew", padx=18, pady=(14, 0))
        status = ctk.CTkFrame(self, fg_color="transparent")
        status.grid(row=7, column=0, sticky="ew", padx=18, pady=(6, 16))
        status.grid_columnconfigure(0, weight=1)
        self.status = ctk.CTkLabel(status, text="Ready", anchor="w", justify="left", wraplength=520)
        self.status.grid(row=0, column=0, sticky="ew")
        self.open_btn = ctk.CTkButton(status, text="Play", width=70, command=self.open_output)
        self.folder_btn = ctk.CTkButton(status, text="Show in folder", width=110, fg_color="gray30",
                                        command=self.show_output)

        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(100, self.poll)

    # ----- layout helpers
    def _file_row(self, row, label, var, placeholder, command, pad, clearable=False):
        frame = ctk.CTkFrame(self, fg_color="transparent")
        frame.grid(row=row, column=0, sticky="ew", **pad)
        frame.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(frame, text=label, width=84, anchor="w").grid(row=0, column=0)
        ctk.CTkEntry(frame, textvariable=var, placeholder_text=placeholder).grid(row=0, column=1, sticky="ew")
        if command:
            ctk.CTkButton(frame, text="Browse", width=80, command=command).grid(row=0, column=2, padx=(8, 0))
        if clearable:
            ctk.CTkButton(frame, text="Clear", width=60, fg_color="gray30",
                          command=lambda: var.set("")).grid(row=0, column=3, padx=(8, 0))

    def _guide_text(self):
        v = self.guide.get()
        self.guide_label.configure(text=f"{v}%" if v else "off")

    def pick_audio(self):
        path = filedialog.askopenfilename(title="Choose the song", filetypes=AUDIO_TYPES)
        if path:
            self.audio.set(path)

    def pick_background(self):
        path = filedialog.askopenfilename(title="Choose a background video or image", filetypes=BG_TYPES)
        if path:
            self.background.set(path)

    # ----- running the pipeline
    def toggle(self):
        if self.proc:
            self.cancel()
        else:
            self.start()

    def start(self):
        audio = self.audio.get().strip().strip('"')
        background = self.background.get().strip().strip('"')
        link = self.link.get().strip()
        if link:
            if not link.lower().startswith(("http://", "https://")):
                self.set_status("The YouTube link should start with https://", error=True)
                return
            audio = link
        elif not audio or not Path(audio).is_file():
            self.set_status("Choose a song file or paste a YouTube link first.", error=True)
            return
        if background and not Path(background).is_file():
            self.set_status("The background file does not exist.", error=True)
            return

        exe = Path(sys.executable).with_name("python.exe")
        cmd = [str(exe if exe.exists() else sys.executable), "-u", "-m", "karaoke.pipeline", audio,
               "--guide", str(self.guide.get())]
        if background:
            cmd += ["--background", background]
        text = self.lyrics.get("1.0", "end").strip()
        if text:
            APP_DIR.mkdir(parents=True, exist_ok=True)
            lyrics_file = APP_DIR / "pasted_lyrics.txt"
            lyrics_file.write_text(text, "utf-8")
            cmd += ["--lyrics-file", str(lyrics_file)]
        code = LANGUAGES.get(self.language.get(), "")
        if code:
            cmd += ["--language", code]
        if self.fast.get():
            cmd.append("--fast")
        if self.online.get():
            cmd.append("--online-lyrics")
        if not self.visualizer.get():
            cmd.append("--no-visualizer")

        self.output = None
        self.log_tail = []
        self.open_btn.grid_forget()
        self.folder_btn.grid_forget()
        self.bar.set(0)
        self.set_status("Starting...  (the first run downloads extra components, a few GB)")
        self.start_btn.configure(text="Cancel", fg_color="#a33", hover_color="#822")
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
        self.proc = subprocess.Popen(cmd, cwd=str(HERE), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, encoding="utf-8", errors="replace", env=env,
                                     creationflags=NOWIN)
        threading.Thread(target=self.reader, args=(self.proc,), daemon=True).start()

    def reader(self, proc):
        for line in proc.stdout:
            self.events.put((proc, "line", line.rstrip("\n")))
        self.events.put((proc, "exit", proc.wait()))

    def cancel(self):
        proc, self.proc = self.proc, None
        if proc and proc.poll() is None:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True,
                           creationflags=NOWIN)
        self.finish("Cancelled.")

    def finish(self, text, error=False):
        self.proc = None
        self.bar.stop()
        self.bar.configure(mode="determinate")
        self.start_btn.configure(text="Create karaoke", fg_color=("#3B8ED0", "#1F6AA5"),
                                 hover_color=("#36719F", "#144870"))
        self.set_status(text, error)

    def poll(self):
        try:
            while True:
                proc, kind, value = self.events.get_nowait()
                if proc is not self.proc:
                    continue
                if kind == "line":
                    self.on_line(value)
                elif value == 0 and self.output:
                    self.bar.set(1)
                    self.finish(f"Done:  {self.output}")
                    self.open_btn.grid(row=0, column=1, padx=(8, 0))
                    self.folder_btn.grid(row=0, column=2, padx=(8, 0))
                else:
                    detail = self.error_msg or "\n".join(self.log_tail[-3:]) or f"exit code {value}"
                    self.finish("Failed: " + detail, error=True)
        except queue.Empty:
            pass
        self.after(100, self.poll)

    error_msg = ""

    def on_line(self, line):
        if not line.startswith("@@"):
            self.log_tail = (self.log_tail + [line])[-20:]
            return
        ev = json.loads(line[2:])
        stage, progress = ev["stage"], ev.get("progress")
        if stage == "lyrics":
            self.lyrics.delete("1.0", "end")
            self.lyrics.insert("1.0", ev["text"])
        elif stage == "done":
            self.output = ev["output"]
        elif stage == "error":
            self.error_msg = ev["msg"]
        elif stage in STAGES:
            self.error_msg = ""
            if stage == "download" and ev.get("path"):    # from now on work with the downloaded file
                self.audio.set(ev["path"])
                self.link.set("")
            base, size = STAGES[stage]
            if progress is None:
                if self.bar.cget("mode") != "indeterminate":
                    self.bar.configure(mode="indeterminate")
                    self.bar.start()
            else:
                self.bar.stop()
                self.bar.configure(mode="determinate")
                self.bar.set(base + size * progress)
            self.set_status(ev["msg"])

    def set_status(self, text, error=False):
        self.status.configure(text=text, text_color="#ff7070" if error else ("gray10", "gray90"))

    def open_output(self):
        if self.output and Path(self.output).exists():
            os.startfile(self.output)

    def show_output(self):
        if self.output and Path(self.output).exists():
            subprocess.Popen(["explorer", "/select,", str(Path(self.output))])

    def on_close(self):
        if self.proc and self.proc.poll() is None:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.proc.pid)], capture_output=True,
                           creationflags=NOWIN)
        self.destroy()


if __name__ == "__main__":
    App().mainloop()
