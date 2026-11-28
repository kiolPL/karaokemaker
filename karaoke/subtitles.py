"""Turns timed lyric lines into an ASS subtitle file with karaoke fill."""

LEAD = 3.0          # how early a line appears before it is sung
GAP = 6.0           # a silence this long counts as a break (countdown shown)
ROW_Y = (800, 930)  # vertical centre of the two lyric rows (1080p canvas)

HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Lyric,Arial,76,&H0030C8FF,&H00FFFFFF,&H00101010,&H80000000,-1,0,0,0,100,100,0,0,1,4,2,5,40,40,40,1
Style: Dots,Arial,60,&H0030C8FF,&H00FFFFFF,&H00101010,&H80000000,-1,0,0,0,100,100,0,0,1,3,1,5,40,40,40,1
Style: Title,Arial,70,&H00FFFFFF,&H00FFFFFF,&H00101010,&H80000000,-1,0,0,0,100,100,0,0,1,4,2,5,40,40,40,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def _ts(t):
    cs = max(0, round(t * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def _clean(text):
    return text.replace("\\", "").replace("{", "(").replace("}", ")")


def _event(start, end, style, text):
    return f"Dialogue: 0,{_ts(start)},{_ts(end)},{style},,0,0,0,,{text}\n"


def build_ass(lines, title=""):
    """lines: [[{"text", "start", "end"}, ...], ...] in song order."""
    lines = [ln for ln in lines if ln]
    out = [HEADER]
    if not lines:
        return HEADER

    first = lines[0][0]["start"]
    if title and first > 3.5:
        out.append(_event(0.4, min(5.0, first - 1.5), "Title",
                          "{\\fad(400,400)\\pos(960,480)}" + _clean(title)))

    last_hide = [0.0, 0.0]
    prev_end = 0.0
    row = 1
    for i, words in enumerate(lines):
        start, end = words[0]["start"], words[-1]["end"]
        after_break = start - prev_end >= GAP
        row = 0 if after_break or i == 0 else 1 - row
        show = min(start, max(last_hide[row], start - (LEAD + 0.5 if after_break else LEAD), 0.0))
        if i + 1 < len(lines):
            nxt = lines[i + 1][0]["start"]
            hide = max(end + 0.3, min(nxt, end + 1.5))
        else:
            hide = end + 1.5
        last_hide[row] = hide
        prev_end = end

        if after_break and start >= LEAD:
            out.append(_event(start - LEAD, start, "Dots",
                              "{\\fad(150,0)\\pos(960,%d)}{\\kf100}● {\\kf100}● {\\kf100}●"
                              % (ROW_Y[0] - 120)))

        cursor = round(show * 100)
        parts = ["{\\fad(200,150)\\pos(960,%d)}" % ROW_Y[row]]
        for j, w in enumerate(words):
            ws = max(cursor, round(w["start"] * 100))
            if j + 1 < len(words):
                nxt_start = words[j + 1]["start"]
                fill_end = nxt_start if nxt_start - w["end"] < 0.8 else w["end"] + 0.4
            else:
                fill_end = max(w["end"], w["start"] + 0.3)
            we = max(ws + 5, round(fill_end * 100))
            if ws > cursor:
                parts.append("{\\k%d}" % (ws - cursor))
            parts.append("{\\kf%d}%s" % (we - ws, _clean(w["text"]) + (" " if j + 1 < len(words) else "")))
            cursor = we
        out.append(_event(show, max(hide, cursor / 100 + 0.2), "Lyric", "".join(parts)))
    return "".join(out)
