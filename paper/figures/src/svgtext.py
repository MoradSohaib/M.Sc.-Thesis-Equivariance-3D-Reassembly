"""Text and math for hand-written SVG figures, set in Latin Modern like the paper.

`rich(x, y, s, ...)` returns an SVG <text> element. In `s`, plain text is set in LM Roman 10, and math between
dollar signs follows a small subset of TeX: letters are math italic, \\b{..} is bold upright (\\mathbf),
\\bi{..} bold italic (\\boldsymbol), \\r{..} upright (\\mathrm), \\c{..} calligraphic (\\mathcal), \\t{..} text
inside math, _ and ^ take one
character or a {group}, and \\, \\; \\quad are spaces. Relations, binary operators and punctuation get TeX's
spacing. Every run is placed with absolute coordinates from the fonts' own advance widths (read with fontTools),
so the result looks the same in any SVG renderer, and kerning is switched off for that reason.
"""
import re
from xml.sax.saxutils import escape, unescape

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.ttLib import TTFont

LM = "/usr/share/texmf/fonts/opentype/public/lm/"
MATH_FILE = "/usr/share/texmf/fonts/opentype/public/lm-math/latinmodern-math.otf"
TEXT_FAMILY = "'LM Roman 10', 'Latin Modern Roman', serif"
MATH_FAMILY = "'Latin Modern Math', serif"


class Metrics:
    def __init__(self, path):
        font = TTFont(path, lazy=True)
        self.font = font
        self.upm = font["head"].unitsPerEm
        self.cmap = font.getBestCmap()
        self.hmtx = font["hmtx"].metrics
        self.missing = self.hmtx[".notdef"][0] if ".notdef" in self.hmtx else self.upm // 2
        self._glyphs, self._paths = None, {}

    def outline(self, ch):
        """(glyph name, SVG path data in font units with y up) of a character."""
        name = self.cmap.get(ord(ch), ".notdef")
        if name not in self._paths:
            if self._glyphs is None:
                self._glyphs = self.font.getGlyphSet()
            pen = SVGPathPen(self._glyphs)
            self._glyphs[name].draw(pen)
            self._paths[name] = pen.getCommands()
        return name, self._paths[name]

    def width(self, s, size):
        total = 0
        for ch in s:
            glyph = self.cmap.get(ord(ch))
            total += self.hmtx[glyph][0] if glyph in self.hmtx else self.missing
        return total * size / self.upm


FONTS = {
    "rm": Metrics(LM + "lmroman10-regular.otf"),
    "it": Metrics(LM + "lmroman10-italic.otf"),
    "bf": Metrics(LM + "lmroman10-bold.otf"),
    "bfit": Metrics(LM + "lmroman10-bolditalic.otf"),
    "math": Metrics(MATH_FILE),
}
STYLE = {"rm": "", "it": ' font-style="italic"', "bf": ' font-weight="bold"',
         "bfit": ' font-style="italic" font-weight="bold"'}

GREEK = "αβγδεζηθικλμνξοπρςστυφχψω"
REL = set("=←→∈≤≥<>∝≈↦:")
BIN = set("+−⊙×·∘")
PUNCT = set(",;")
OPEN = set("([⟨")
CLOSE = set(")]⟩")
OPS = set("∑∏")
SCRIPT = 0.7
SUP_UP, SUB_DOWN, SUB_DOWN_WITH_SUP = 0.36, 0.16, 0.24


def math_char(ch, mode):
    """The Unicode math alphanumeric for a character in a mode (it, b, bi, r)."""
    o = ord(ch)
    if mode == "r":
        return ch
    if "a" <= ch <= "z":
        i = o - ord("a")
        if mode == "it":
            return "ℎ" if ch == "h" else chr(0x1D44E + i)
        return chr((0x1D41A if mode == "b" else 0x1D482) + i)
    if "A" <= ch <= "Z":
        i = o - ord("A")
        if mode == "c":
            holes = {"B": 0x212C, "E": 0x2130, "F": 0x2131, "H": 0x210B, "I": 0x2110, "L": 0x2112, "M": 0x2133,
                     "R": 0x211B}
            return chr(holes.get(ch, 0x1D49C + i))
        return chr({"it": 0x1D434, "b": 0x1D400, "bi": 0x1D468}[mode] + i)
    if "0" <= ch <= "9":
        return chr(0x1D7CE + o - ord("0")) if mode in ("b", "bi") else ch
    if ch in GREEK:
        i = GREEK.index(ch)
        return chr({"it": 0x1D6FC, "b": 0x1D6C2, "bi": 0x1D736}[mode] + i)
    return ch


def parse(s, i=0, mode="it", stop=None):
    """Atoms of a math string: dicts with kind (char/text/space/group) and optional sub/sup."""
    atoms = []
    while i < len(s):
        ch = s[i]
        if ch == stop:
            return atoms, i + 1
        if ch == " ":
            i += 1
            continue
        if ch in "_^":
            key = "sub" if ch == "_" else "sup"
            if s[i + 1] == "{":
                group, i = parse(s, i + 2, mode, "}")
            else:
                group, i = parse(s[i + 1], 0, mode)[0], i + 2
            if not atoms:
                atoms.append({"kind": "group", "atoms": [], "cls": "ord"})
            atoms[-1][key] = group
            continue
        if ch == "'":
            prime = [{"kind": "char", "text": "′", "cls": "ord"}]
            if atoms:
                atoms[-1]["sup"] = atoms[-1].get("sup", []) + prime
            i += 1
            continue
        if ch == "\\":
            j = i + 1
            if not s[j].isalpha():
                width = {",": 3 / 18, ";": 5 / 18, ":": 4 / 18, "!": -3 / 18, " ": 1 / 3}[s[j]]
                atoms.append({"kind": "space", "em": width})
                i = j + 1
                continue
            while j < len(s) and s[j].isalpha():
                j += 1
            name = s[i + 1:j]
            if name == "quad":
                atoms.append({"kind": "space", "em": 1.0})
                i = j
                continue
            if name in ("min", "max", "argmin", "log", "exp", "cos", "sin"):
                atoms.append({"kind": "char", "text": name, "cls": "op"})
                i = j
                continue
            assert s[j] == "{", f"\\{name} needs a group in {s!r}"
            if name == "t":
                end = s.index("}", j)
                atoms.append({"kind": "text", "text": s[j + 1:end], "cls": "ord"})
                i = end + 1
                continue
            group, i = parse(s, j + 1, {"b": "b", "bi": "bi", "r": "r", "c": "c"}[name], "}")
            atoms.append({"kind": "group", "atoms": group, "cls": "ord"})
            continue
        if ch == "{":
            group, i = parse(s, i + 1, mode, "}")
            atoms.append({"kind": "group", "atoms": group, "cls": "ord"})
            continue
        cls = ("rel" if ch in REL else "bin" if ch in BIN else "punct" if ch in PUNCT else
               "open" if ch in OPEN else "close" if ch in CLOSE else "op" if ch in OPS else "ord")
        atoms.append({"kind": "char", "text": math_char(ch, mode), "cls": cls,
                      "italic": mode == "it" and (ch.isalpha() or ch in GREEK)})
        i += 1
    return atoms, i


def spacing(left, right, script):
    """TeX's inter-atom space in em (text style); in scripts only the thin spaces around operators."""
    if left is None or right is None:
        return 0.0
    if left == "op" and right == "open":
        return 0.0
    if left == "op" or right == "op":
        return 3 / 18 if "rel" not in (left, right) or script else 5 / 18
    if script:
        return 0.0
    if "rel" in (left, right):
        return 5 / 18 if left != right else 0.0
    if "bin" in (left, right):
        return 4 / 18
    if left == "punct":
        return 3 / 18
    return 0.0


def layout(atoms, size, script=False):
    """Runs (x, dy, text, font, size) relative to the start and baseline, and the total width."""
    runs, x, prev = [], 0.0, None
    for n, atom in enumerate(atoms):
        if atom["kind"] == "space":
            x += atom["em"] * size
            continue
        cls = atom["cls"]
        if cls == "bin" and (prev in (None, "bin", "rel", "open", "punct", "op")):
            cls = "ord"
        x += spacing(prev, cls, script) * size
        if atom["kind"] == "char":
            runs.append((x, 0.0, atom["text"], "math", size))
            width = FONTS["math"].width(atom["text"], size)
        elif atom["kind"] == "text":
            runs.append((x, 0.0, atom["text"], "rm", size))
            width = FONTS["rm"].width(atom["text"], size)
        else:
            inner, width = layout(atom["atoms"], size, script)
            runs += [(x + rx, dy, t, f, sz) for rx, dy, t, f, sz in inner]
        base_end = x + width
        script_width = 0.0
        if "sup" in atom:
            sup, w = layout(atom["sup"], size * SCRIPT, True)
            kern = 0.06 * size if atom.get("italic") else 0.0
            runs += [(base_end + kern + rx, dy - SUP_UP * size, t, f, sz) for rx, dy, t, f, sz in sup]
            script_width = max(script_width, w + kern)
        if "sub" in atom:
            sub, w = layout(atom["sub"], size * SCRIPT, True)
            down = SUB_DOWN_WITH_SUP if "sup" in atom else SUB_DOWN
            kern = -0.02 * size if atom.get("italic") else 0.0
            runs += [(base_end + kern + rx, dy + down * size, t, f, sz) for rx, dy, t, f, sz in sub]
            script_width = max(script_width, w + kern)
        x = base_end + script_width
        prev = cls
    return runs, x


def segments(s, size, weight="normal", style="normal"):
    """Runs of a line mixing text and $math$, and its width."""
    runs, x = [], 0.0
    text_font = {("normal", "normal"): "rm", ("normal", "italic"): "it", ("bold", "normal"): "bf",
                 ("bold", "italic"): "bfit"}[(weight, style)]
    for n, part in enumerate(s.split("$")):
        if not part:
            continue
        if n % 2:
            inner, w = layout(parse(part)[0], size)
            runs += [(x + rx, dy, t, f, sz) for rx, dy, t, f, sz in inner]
        else:
            runs.append((x, 0.0, part, text_font, size))
            w = FONTS[text_font].width(part, size)
        x += w
    return runs, x


def width(s, size=7.0, weight="normal", style="normal"):
    return segments(s, size, weight, style)[1]


def rich(x, y, s, size=7.0, anchor="start", fill="#1a1a1a", weight="normal", style="normal", extra=""):
    """An SVG <text> for a line with text and $math$; anchor is start, middle or end."""
    runs, total = segments(s, size, weight, style)
    x0 = x - {"start": 0.0, "middle": total / 2, "end": total}[anchor]
    spans = []
    for rx, dy, text, font, sz in runs:
        family = MATH_FAMILY if font == "math" else TEXT_FAMILY
        attrs = "" if font == "math" else STYLE[font]
        spans.append(f'<tspan x="{x0 + rx:.2f}" y="{y + dy:.2f}" font-family="{family}" '
                     f'font-size="{sz:.2f}"{attrs}>{escape(text)}</tspan>')
    return f'<text fill="{fill}"{extra}>' + "".join(spans) + "</text>"


TSPAN = re.compile(r'<tspan x="([-\d.]+)" y="([-\d.]+)" font-family="([^"]+)" font-size="([\d.]+)"([^>]*)>(.*?)</tspan>')


def outline(svg):
    """The SVG with every text run replaced by glyph outlines (shared <defs>), so that no font is needed: the PDF
    made from it embeds no fonts, and it looks the same in every viewer."""
    defs, used = [], set()

    def font_key(family, attrs):
        if "Math" in family:
            return "math"
        bold, italic = 'font-weight="bold"' in attrs, 'font-style="italic"' in attrs
        return {(False, False): "rm", (False, True): "it", (True, False): "bf", (True, True): "bfit"}[(bold, italic)]

    def glyph_runs(match):
        x, y, family, size, attrs, text = match.groups()
        x, y, size = float(x), float(y), float(size)
        key = font_key(family, attrs)
        metrics = FONTS[key]
        scale = size / metrics.upm
        out = []
        for ch in unescape(text):
            name, d = metrics.outline(ch)
            gid = f"g-{key}-{re.sub(r'[^A-Za-z0-9_.-]', '_', name)}"
            if d and gid not in used:
                used.add(gid)
                defs.append(f'<path id="{gid}" d="{d}"/>')
            if d:
                out.append(f'<use href="#{gid}" transform="translate({x:.2f},{y:.2f}) scale({scale:.6f},{-scale:.6f})"/>')
            x += metrics.hmtx.get(name, (metrics.missing, 0))[0] * scale
        return "".join(out)

    body = TSPAN.sub(glyph_runs, svg)
    body = re.sub(r"<text( [^>]*)>", lambda m: f"<g{m.group(1)}>", body).replace("</text>", "</g>")
    head_end = body.index(">", body.index("<svg")) + 1
    return body[:head_end] + "\n<defs>" + "".join(defs) + "</defs>" + body[head_end:]
