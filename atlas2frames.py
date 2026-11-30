#!/usr/bin/env python3
"""
atlas2frames.py - Rebuild Adobe Animate texture-atlas animations into
frame-by-frame PNGs.  One file: GUI + command line.

    python atlas2frames.py                      # no arguments -> opens the GUI
    python atlas2frames.py <folder> -o out      # command line
    python atlas2frames.py <folder> --list      # show what was found

Input : a folder containing Animation.json + spritemap1.json/png, spritemap2.json/png ...
        (or any parent folder; every Animation.json found below it is processed)
Output: <out>/<library folders>/<Name>/<Name>0000.png ...   (e.g. Hypno Sprites/AIdle/AIdle0000.png)

Requires: pip install pillow numpy      (GUI also needs: pip install PyQt6)
"""
import argparse
import json
import math
import re
import sys
from bisect import bisect_right
from collections import namedtuple
from pathlib import Path

import numpy as np
from PIL import Image

# Long-form key names (non-optimized exports) -> short names used internally.
LONG = {
    "ANIMATION": "AN", "SYMBOL_DICTIONARY": "SD", "Symbols": "S", "SYMBOL_name": "SN",
    "TIMELINE": "TL", "LAYERS": "L", "Layer_name": "LN", "Layer_type": "LT",
    "Clipped_by": "Clpb", "FRAMES": "FR", "index": "I", "duration": "DU",
    "elements": "E", "SYMBOL_Instance": "SI", "ATLAS_SPRITE_instance": "ASI",
    "Matrix3D": "M3D", "symbolType": "ST", "firstFrame": "FF", "loop": "LP",
    "transformationPoint": "TRP", "Instance_Name": "IN", "color": "C",
    "name": "N", "STAGE_INSTANCE": "STI", "metadata": "MD", "framerate": "FRT",
    # some exports spell these differently
    "Frames": "FR", "Clipped_by": "Clpb",
    # long-form colour effects
    "mode": "M", "alphaMultiplier": "AM", "brightness": "BRT",
    "tintColor": "TC", "tintMultiplier": "TM",
    "redMultiplier": "RM", "greenMultiplier": "GM", "blueMultiplier": "BM",
    "redOffset": "RO", "greenOffset": "GO", "blueOffset": "BO", "alphaOffset": "AO",
}

# Long-form string values -> the short codes used internally.
VALUES = {
    "ST": {"graphic": "G", "movieclip": "MC", "button": "B"},
    "LP": {"loop": "LP", "playonce": "PO", "singleframe": "SF"},
    "M": {"alpha": "CA", "brightness": "CBRT", "tint": "T", "advanced": "AD"},
}


def normalize(o):
    if isinstance(o, dict):
        out = {}
        for k, v in o.items():
            k = LONG.get(k, k)
            v = normalize(v)
            if isinstance(v, str) and k in VALUES:
                v = VALUES[k].get(v.lower(), v)
            out[k] = v
        return out
    if isinstance(o, list):
        return [normalize(v) for v in o]
    return o


def load_json(p):
    with open(p, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def parse_matrix(m):
    if m is None:
        return np.eye(3)
    if isinstance(m, dict):  # long-form Matrix3D
        a, b, c, d = m.get("m00", 1), m.get("m01", 0), m.get("m10", 0), m.get("m11", 1)
        tx, ty = m.get("m30", 0), m.get("m31", 0)
    elif len(m) == 16:       # column-major 4x4
        a, b, c, d, tx, ty = m[0], m[1], m[4], m[5], m[12], m[13]
    else:                    # [a b c d tx ty]
        a, b, c, d, tx, ty = m[:6]
    return np.array([[a, c, tx], [b, d, ty], [0, 0, 1]], dtype=float)


IDENT_FX = ((1.0, 1.0, 1.0, 1.0), (0.0, 0.0, 0.0, 0.0))


def parse_fx(c):
    """Colour effect -> (multipliers RGBA 0..1, offsets RGBA 0..255)."""
    if not c:
        return IDENT_FX
    mode = c.get("M")
    if mode in ("CA", "AA"):
        return ((1, 1, 1, c.get("AM", 1)), (0, 0, 0, 0))
    if mode in ("CBRA", "CBRT"):
        b = c.get("BRT", 0)
        if b >= 0:
            return ((1 - b,) * 3 + (1,), (255 * b,) * 3 + (0,))
        return ((1 + b,) * 3 + (1,), (0, 0, 0, 0))
    if mode == "T":
        tc = c.get("TC", "#000000").lstrip("#")
        tm = c.get("TM", 0)
        r, g, b = (int(tc[i:i + 2], 16) for i in (0, 2, 4))
        return ((1 - tm,) * 3 + (1,), (r * tm, g * tm, b * tm, 0))
    if mode == "AD":
        return ((c.get("RM", 1), c.get("GM", 1), c.get("BM", 1), c.get("AM", 1)),
                (c.get("RO", 0), c.get("GO", 0), c.get("BO", 0), c.get("AO", 0)))
    return IDENT_FX


def combine_fx(parent, child):
    if parent == IDENT_FX:
        return child
    if child == IDENT_FX:
        return parent
    mp, ap = np.array(parent[0]), np.array(parent[1])
    mc, ac = np.array(child[0]), np.array(child[1])
    return (tuple(mc * mp), tuple(ac * mp + ap))


def apply_fx(tile, fx):
    mul, add = np.array(fx[0], np.float32), np.array(fx[1], np.float32)
    arr = np.asarray(tile).astype(np.float32) * mul + add
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")


class Atlas:
    def __init__(self, folder, rot_cw=False):
        self.folder = Path(folder)
        data = normalize(load_json(self.folder / "Animation.json"))
        self.an = data.get("AN", {})
        self.symbols = {s["SN"]: s for s in data.get("SD", {}).get("S", [])}
        self.fps = data.get("MD", {}).get("FRT", 24)
        self.sprites = {}
        self._starts = {}
        self._len = {}
        self.warned = set()
        for jf in sorted(self.folder.glob("spritemap*.json")):
            png = jf.with_suffix(".png")
            if not png.exists():
                print(f"  ! missing {png.name}", file=sys.stderr)
                continue
            sheet = Image.open(png).convert("RGBA")
            for entry in load_json(jf)["ATLAS"]["SPRITES"]:
                s = entry["SPRITE"]
                crop = sheet.crop((s["x"], s["y"], s["x"] + s["w"], s["y"] + s["h"]))
                if s.get("rotated"):
                    # Animate stores rotated sprites turned 90 deg clockwise; undo that.
                    crop = crop.transpose(Image.ROTATE_270 if rot_cw else Image.ROTATE_90)
                self.sprites[s["name"]] = crop
        if not self.sprites:
            raise SystemExit(f"No spritemap*.json found in {self.folder}")

    def warn(self, key, msg):
        if key not in self.warned:
            self.warned.add(key)
            print(f"  ! {msg}", file=sys.stderr)

    # ---- timelines ------------------------------------------------------
    def main_timeline(self):
        if "TL" in self.an:
            return self.an["TL"]
        sym = self.symbols.get(self.an.get("SN"))
        if sym:
            return sym["TL"]
        raise SystemExit("Could not locate the main timeline in Animation.json")

    
    def tl_len(self, tl):
        k = id(tl)

        if k not in self._len:
            ends = (
                f.get("I", 0) + f.get("DU", 1)
                for layer in tl.get("L", [])
                if not self.is_helper_layer(layer)
                for f in layer.get("FR", [])
            )
            self._len[k] = max(ends, default=1)

        return max(1, self._len[k])


    def frame_at(self, layer, t):
        frs = layer.get("FR", [])
        if not frs:
            return None
        starts = self._starts.get(id(layer))
        if starts is None:
            starts = self._starts[id(layer)] = [f["I"] for f in frs]
        i = bisect_right(starts, t) - 1
        if i < 0:
            return None
        f = frs[i]
        return f if t < f["I"] + f["DU"] else None

    def labels(self, tl):
        out = []
        for layer in tl["L"]:
            for f in layer.get("FR", []):
                if f.get("N"):
                    out.append((f["N"], f["I"], f["I"] + f["DU"]))
        return sorted(out, key=lambda x: x[1])

    # ---- flattening -----------------------------------------------------
    def collect(self, tl, t, M, fx, out, depth=0):
        """Append (sprite_name, 3x3 matrix, fx) draws for timeline tl at time t."""
        if depth > 32:
            return
        for layer in reversed(tl["L"]):  # first layer = top, so draw last
            if self.is_helper_layer(layer):
                continue
            if layer.get("LT") in ("Clp", "Clipper"):
                self.warn("mask", "mask layers found: masks are NOT applied (clipped art drawn unmasked)")
                continue
            frame = self.frame_at(layer, t)
            if not frame:
                continue
            for e in frame.get("E", []):
                if "ASI" in e:
                    a = e["ASI"]
                    matrix = a.get("MX", a.get("M3D"))
                    out.append((a["N"], M @ parse_matrix(matrix), fx))
                elif "SI" in e:
                    si = e["SI"]
                    sym = self.symbols.get(si["SN"])
                    if not sym:
                        self.warn("sym:" + si["SN"], f"missing symbol {si['SN']}")
                        continue
                    stl = sym["TL"]
                    n = self.tl_len(stl)
                    st, ff, lp = si.get("ST", "G"), si.get("FF", 0), si.get("LP", "LP")
                    local = t - frame["I"]
                    if st == "G":
                        if lp == "SF":
                            sf = ff
                        elif lp == "PO":
                            sf = min(ff + local, n - 1)
                        else:
                            sf = (ff + local) % n
                    else:  # movie clip / button: loops on the parent's clock
                        sf = t % n
                    
                    self.collect(
                        stl,
                        sf,
                        M @ parse_matrix(si.get("MX", si.get("M3D"))),
                        combine_fx(fx, parse_fx(si.get("C"))),
                        out,
                        depth + 1,
                    )


    def draws_bounds(self, draws):
        xs, ys = [], []
        for name, M, _ in draws:
            spr = self.sprites.get(name)
            if spr is None:
                self.warn("spr:" + name, f"sprite '{name}' not found in spritemaps")
                continue
            w, h = spr.size
            for px, py in ((0, 0), (w, 0), (0, h), (w, h)):
                v = M @ np.array([px, py, 1.0])
                xs.append(v[0]); ys.append(v[1])
        if not xs:
            return None
        return min(xs), min(ys), max(xs), max(ys)

    # ---- rasterising ----------------------------------------------------
    def render(self, draws, W, H, ox, oy, scale):
        canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        S = np.array([[scale, 0, -ox], [0, scale, -oy], [0, 0, 1.0]])
        for name, M, fx in draws:
            spr = self.sprites.get(name)
            if spr is None:
                continue
            F = S @ M
            w, h = spr.size
            pts = [F @ np.array([px, py, 1.0]) for px, py in ((0, 0), (w, 0), (0, h), (w, h))]
            x0 = max(int(math.floor(min(p[0] for p in pts))), 0)
            y0 = max(int(math.floor(min(p[1] for p in pts))), 0)
            x1 = min(int(math.ceil(max(p[0] for p in pts))), W)
            y1 = min(int(math.ceil(max(p[1] for p in pts))), H)
            if x1 <= x0 or y1 <= y0:
                continue
            try:
                inv = np.linalg.inv(F)
            except np.linalg.LinAlgError:
                continue  # collapsed (zero-scale) sprite
            data = (inv[0, 0], inv[0, 1], inv[0, 0] * x0 + inv[0, 1] * y0 + inv[0, 2],
                    inv[1, 0], inv[1, 1], inv[1, 0] * x0 + inv[1, 1] * y0 + inv[1, 2])
            tile = spr.transform((x1 - x0, y1 - y0), Image.AFFINE, data, resample=Image.BICUBIC)
            if fx != IDENT_FX:
                tile = apply_fx(tile, fx)
            canvas.alpha_composite(tile, (x0, y0))
        return canvas

    def is_helper_layer(self, layer):
        return (
            layer.get("LN", "").strip().casefold()
            == "makingsurethisisallincluded".casefold()
        )

def safe(name):
    parts = str(name).replace("\\", "/").split("/")
    if parts and parts[0].casefold() == "_export":
        parts = parts[1:]

    safe_parts = [
        re.sub(r"[^A-Za-z0-9 _-]+", "_", part).strip(" _")
        for part in parts
    ]
    safe_parts = [part for part in safe_parts if part and part not in (".", "..")]
    return "/".join(safe_parts) or "anim"


# ---------------------------------------------------------------------------
# Discovery / export
# ---------------------------------------------------------------------------
Anim = namedtuple("Anim", "name tl start end placement default")

_GENERIC = re.compile(r"^(symbol|bitmap)\s*\d+(\s+copy(\s+\d+)?)?$", re.I)
_HELPER_FOLDERS = ("_misc", "_bta_stuff", "duplicate")


def find_atlases(root):
    """Every folder at or below `root` that holds an Animation.json."""
    return sorted({p.parent for p in Path(root).rglob("Animation.json")})


def main_placements(atlas, main):
    """First main-timeline placement (matrix, fx) of every symbol used there."""
    candidates = {}
    multi = set()
    for layer in main.get("L", []):
        for frame in layer.get("FR", []):
            for element in frame.get("E", []):
                si = element.get("SI")
                if not si:
                    continue
                candidates.setdefault(si["SN"], []).append((
                    parse_matrix(si.get("MX", si.get("M3D"))),
                    parse_fx(si.get("C")),
                ))

    placements = {}
    for symbol_name, cands in candidates.items():
        unique = []
        for matrix, fx in cands:
            if not any(
                np.allclose(matrix, existing_matrix) and fx == existing_fx
                for existing_matrix, existing_fx in unique
            ):
                unique.append((matrix, fx))
        if len(unique) > 1:
            multi.add(symbol_name)
        placements[symbol_name] = unique[0]
    return placements, multi


def placements_are_stage_layout(placements, limit=1000):
    """True when the main timeline just scatters the animations across the stage.

    In those files (e.g. goldp1) every symbol sits at an arbitrary stage position,
    so applying the placement makes each animation land somewhere different and
    blows up any shared canvas. Small offsets (e.g. GF's tweaks) are not a layout.
    """
    xs = [m[0][0, 2] for m in placements.values()]
    ys = [m[0][1, 2] for m in placements.values()]
    if not xs:
        return False
    return max(max(xs) - min(xs), max(ys) - min(ys)) > limit


_PART = re.compile(r"^(.*\S)\s+(body first|body|head alt|head)$", re.I)


def _looks_like_animation(name):
    """Heuristic: library-folder symbol that is a real animation, not a loose part."""
    parts = name.replace("\\", "/").split("/")
    if _GENERIC.match(parts[-1].strip()):
        return False
    return not parts[0].casefold().startswith(_HELPER_FOLDERS)


def discover(atlas, symbol=None, whole=False, everything=True, placement="auto"):
    """List every animation an atlas can export, as Anim tuples.

    Nothing is dropped: library-folder symbols, root-level symbols, main-timeline
    frame labels and the main timeline itself are all returned. `Anim.default` marks
    the ones that are probably what you want (real animations rather than loose parts);
    front ends tick those by default.

    symbol -> only that symbol;  whole -> only the main timeline;
    everything=False -> only the entries with default=True.
    placement: "use" applies each symbol's main-timeline position/scale, "ignore"
    draws every animation at its own origin, "auto" ignores them only when the main
    timeline is just a stage layout (see placements_are_stage_layout).
    """
    main = atlas.main_timeline()
    placements, multi = main_placements(atlas, main)
    if placement == "auto":
        placement = "ignore" if placements_are_stage_layout(placements) else "use"
    if placement == "ignore":
        placements = {}
    else:
        for name in sorted(multi):
            atlas.warn("placement:" + name, f"symbol '{name}' has multiple "
                       "main-timeline placements; using the first")
    ident = (np.eye(3), IDENT_FX)
    main_name = atlas.an.get("SN") or "main"

    def sym_anim(name, default):
        tl = atlas.symbols[name]["TL"]
        return Anim(name, tl, 0, atlas.tl_len(tl), placements.get(name, ident), default)

    if symbol:
        if symbol not in atlas.symbols:
            raise SystemExit(f"Symbol '{symbol}' not found. "
                             f"Available: {', '.join(atlas.symbols)}")
        return [sym_anim(symbol, True)]
    if whole:
        return [Anim(main_name, main, 0, atlas.tl_len(main), ident, True)]

    in_main = {
        e["SI"]["SN"]
        for layer in main.get("L", [])
        for frame in layer.get("FR", [])
        for e in frame.get("E", [])
        if "SI" in e
    }
    lib, root = [], []
    for name, sym in sorted(atlas.symbols.items(), key=lambda kv: kv[0].casefold()):
        if not isinstance(sym.get("TL"), dict):
            continue
        if "/" in name.replace("\\", "/"):
            lib.append(sym_anim(name, _looks_like_animation(name)))
        else:
            root.append(name)

    # Root-level symbols (GF-style): only the ones the main timeline plays directly
    # are ticked, and only when the library has no real animations of its own.
    have_lib = any(a.default for a in lib)
    root_anims = [sym_anim(n, (not have_lib) and n in in_main and not _GENERIC.match(n))
                  for n in root]

    # "X body" / "X head" / "X body first" pieces of an existing "X" are loose parts.
    names = {a.name.casefold() for a in lib}

    def is_part(a):
        m = _PART.match(a.name)
        return bool(m) and m.group(1).casefold() in names

    lib = [a._replace(default=False) if is_part(a) else a for a in lib]

    anims = lib + root_anims
    have_syms = any(a.default for a in anims)

    labels = atlas.labels(main)
    seen = {}
    for label, start, end in labels:
        seen[label] = seen.get(label, 0) + 1
        nm = label if seen[label] == 1 else f"{label}_{seen[label]}"
        anims.append(Anim(f"Frame labels/{nm}", main, start, end, ident,
                          not have_syms))
    have_any = any(a.default for a in anims)
    anims.append(Anim(f"Main timeline/{main_name}", main, 0, atlas.tl_len(main), ident,
                      not have_any))

    # Un-foldered entries first, then folders; stable otherwise.
    anims.sort(key=lambda a: ("/" in safe(a.name), safe(a.name).casefold()))
    return anims if everything else [a for a in anims if a.default]


def filter_anims(anims, terms):
    if not terms:
        return anims
    return [
        a for a in anims
        if any(t.casefold() in a.name.casefold() or t.casefold() in safe(a.name).casefold()
               for t in terms)
    ]


def build_draws(atlas, anim):
    """Draw list for every frame of one animation."""
    matrix, fx = anim.placement
    frames = []
    for t in range(anim.start, anim.end):
        draws = []
        atlas.collect(anim.tl, t, matrix, fx, draws)
        frames.append(draws)
    return frames


def union_bounds(bs):
    bs = [b for b in bs if b]
    if not bs:
        return None
    return (min(b[0] for b in bs), min(b[1] for b in bs),
            max(b[2] for b in bs), max(b[3] for b in bs))


def canvas_for(b, scale, pad):
    """(W, H, ox, oy) of the output canvas for bounds b."""
    ox = math.floor(b[0] * scale) - pad
    oy = math.floor(b[1] * scale) - pad
    right = math.ceil(b[2] * scale) + pad
    bottom = math.ceil(b[3] * scale) + pad
    return max(1, right - ox), max(1, bottom - oy), ox, oy


def export_anims(atlas, anims, outdir, *, scale=1.0, pad=2, global_bounds=True,
                 keep_folders=True, apng=False, sheet=False, fps=None,
                 progress=None, cancelled=None, log=print):
    """Render and save the given animations; returns the number of frames written.

    Layout: <outdir>/<library folders>/<Name>/<Name>0000.png ...
    progress(done, total) and cancelled() are optional callbacks for UIs.
    """
    outdir = Path(outdir)
    fps = fps or atlas.fps or 24
    flat = {a.name: build_draws(atlas, a) for a in anims}
    bounds = {n: [atlas.draws_bounds(d) for d in fr] for n, fr in flat.items()}
    gb = union_bounds([b for bl in bounds.values() for b in bl]) if global_bounds else None
    total = sum(len(f) for f in flat.values())
    done = 0
    used = set()
    outdir.mkdir(parents=True, exist_ok=True)

    for a in anims:
        if cancelled and cancelled():
            log("Cancelled.")
            break
        n = a.name
        b = gb or union_bounds(bounds[n])
        if not b:
            log(f"  - {safe(n)}: empty, skipped")
            done += len(flat[n])
            continue
        W, H, ox, oy = canvas_for(b, scale, pad)

        parts = safe(n).split("/")
        base, parents = parts[-1], (parts[:-1] if keep_folders else [])
        cand, k = base, 2
        while "/".join((*parents, cand)).casefold() in used:
            cand, k = f"{base}_{k}", k + 1
        used.add("/".join((*parents, cand)).casefold())
        fd = outdir.joinpath(*parents, cand)
        fd.mkdir(parents=True, exist_ok=True)

        frames, stopped = [], False
        for i, draws in enumerate(flat[n]):
            if cancelled and cancelled():
                stopped = True
                break
            img = atlas.render(draws, W, H, ox, oy, scale)
            img.save(fd / f"{cand}{i:04d}.png")
            if apng or sheet:
                frames.append(img)
            done += 1
            if progress:
                progress(done, total)
        if stopped:
            log("Cancelled.")
            break

        if apng and frames:
            frames[0].save(fd / f"{cand}.apng", save_all=True, append_images=frames[1:],
                           duration=round(1000 / fps), loop=0, disposal=1)
        if sheet and frames:
            cols = math.ceil(math.sqrt(len(frames)))
            rows = math.ceil(len(frames) / cols)
            img = Image.new("RGBA", (cols * W, rows * H), (0, 0, 0, 0))
            meta = {"name": cand, "fps": fps, "cell": [W, H], "frames": []}
            for i, fr in enumerate(frames):
                x, y = (i % cols) * W, (i // cols) * H
                img.alpha_composite(fr, (x, y))
                meta["frames"].append({"index": i, "x": x, "y": y, "w": W, "h": H})
            img.save(fd / f"{cand}_sheet.png")
            with open(fd / f"{cand}_sheet.json", "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)
        log(f"  + {'/'.join((*parents, cand))}: {len(flat[n])} frames ({W}x{H})")
    return done


def process(folder, outdir, args):
    print(f"\n== {folder}")
    atlas = Atlas(folder, rot_cw=args.rot_cw)
    anims = discover(atlas, symbol=args.symbol, whole=args.whole,
                     everything=args.all or bool(args.only),
                     placement=args.placement)
    anims = filter_anims(anims, args.only)

    if args.list:
        for a in anims:
            mark = " " if a.default else "-"
            print(f" {mark} {safe(a.name):40s} frames {a.start}-{a.end - 1} "
                  f"({a.end - a.start} frames)")
        if not args.all and not args.only and not (args.symbol or args.whole):
            extra = len(discover(atlas)) - len(anims)
            if extra:
                print(f"  ({extra} more helper/part entries hidden; use --all to include them)")
        return

    export_anims(atlas, anims, outdir, scale=args.scale, pad=args.pad,
                 global_bounds=args.global_bounds, keep_folders=not args.flat,
                 apng=args.apng, sheet=args.sheet, fps=args.fps)



def _build_gui(initial=None):
    import traceback

    from PyQt6.QtCore import QObject, QSettings, Qt, QThread, QTimer, QUrl, pyqtSignal
    from PyQt6.QtGui import QBrush, QColor, QDesktopServices, QImage, QPainter, QPixmap
    from PyQt6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox,
                                 QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
                                 QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox,
                                 QPlainTextEdit, QProgressBar, QPushButton, QSlider,
                                 QScrollArea, QSpinBox, QSplitter, QStyleFactory, QToolButton, QTreeWidget,
                                 QTreeWidgetItem, QVBoxLayout, QWidget)

    IDX = Qt.ItemDataRole.UserRole
    BACKGROUNDS = ["Checkerboard", "Dark", "Light", "Green screen", "Magenta"]


    class Preview(QWidget):
        """Shows one frame over a selectable background, scaled to fit."""

        def __init__(self):
            super().__init__()
            self.setMinimumSize(160, 160)
            self.pix = None
            self.bg = "Checkerboard"
            tile = QPixmap(16, 16)
            tile.fill(QColor(200, 200, 200))
            p = QPainter(tile)
            p.fillRect(0, 0, 8, 8, QColor(150, 150, 150))
            p.fillRect(8, 8, 8, 8, QColor(150, 150, 150))
            p.end()
            self.tile = tile

        def set_image(self, pil_img):
            if pil_img is None:
                self.pix = None
            else:
                data = pil_img.tobytes("raw", "RGBA")
                qi = QImage(data, pil_img.width, pil_img.height, 4 * pil_img.width,
                            QImage.Format.Format_RGBA8888).copy()
                self.pix = QPixmap.fromImage(qi)
            self.update()

        def set_background(self, name):
            self.bg = name
            self.update()

        def paintEvent(self, _):
            p = QPainter(self)
            colors = {"Dark": "#202020", "Light": "#f0f0f0",
                      "Green screen": "#00b140", "Magenta": "#ff00ff"}
            if self.bg in colors:
                p.fillRect(self.rect(), QColor(colors[self.bg]))
            else:
                p.fillRect(self.rect(), QBrush(self.tile))
            if self.pix:
                p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
                area = self.rect().adjusted(6, 6, -6, -6)
                k = min(area.width() / self.pix.width(), area.height() / self.pix.height(), 4.0)
                w, h = int(self.pix.width() * k), int(self.pix.height() * k)
                p.drawPixmap(area.center().x() - w // 2, area.center().y() - h // 2, w, h, self.pix)
            p.end()


    class ExportWorker(QObject):
        log = pyqtSignal(str)
        progress = pyqtSignal(int, int)
        finished = pyqtSignal(int, str)  # frames written, error text ('' if ok)

        def __init__(self, atlas, anims, outdir, opts):
            super().__init__()
            self.atlas, self.anims, self.outdir, self.opts = atlas, anims, outdir, opts
            self._cancel = False

        def cancel(self):
            self._cancel = True

        def run(self):
            try:
                n = export_anims(
                    self.atlas, self.anims, self.outdir,
                    progress=lambda d, t: self.progress.emit(d, t),
                    cancelled=lambda: self._cancel,
                    log=self.log.emit, **self.opts)
                self.finished.emit(n, "")
            except Exception:
                self.finished.emit(0, traceback.format_exc())


    class MainWindow(QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("Atlas to Frames")
            avail = QApplication.primaryScreen().availableGeometry()
            self.resize(min(1100, int(avail.width() * 0.9)), min(740, int(avail.height() * 0.85)))
            self.setMinimumSize(640, 440)
            self.setAcceptDrops(True)
            self.settings = QSettings("atlas2frames", "gui")

            self.atlas = None
            self.atlas_folders = []
            self.anims = []
            self.draws, self.bounds = {}, {}      # lazy caches, keyed by anim index
            self.frame_cache = {}
            self.canvas = None
            self.cur = None                       # anim index being previewed
            self.thread = self.worker = None
            self._rot = None
            self.timer = QTimer(self, timeout=self.next_frame)

            self.build_ui()
            self.load_settings()
            self.statusBar().showMessage("Choose an atlas folder (or drop one onto the window).")

        # ---- UI ---------------------------------------------------------------
        def build_ui(self):
            self.path_edit = QLineEdit()
            self.path_edit.setPlaceholderText("Folder containing Animation.json + spritemap*.json/png")
            self.path_edit.editingFinished.connect(self.path_edited)
            browse = QPushButton("Browse…")
            browse.clicked.connect(self.browse_atlas)
            self.atlas_combo = QComboBox()
            self.atlas_combo.setVisible(False)
            self.atlas_combo.currentIndexChanged.connect(lambda _: self.reload_atlas())

            top = QHBoxLayout()
            top.addWidget(QLabel("Atlas:"))
            top.addWidget(self.path_edit, 1)
            top.addWidget(browse)

            self.filter = QLineEdit()
            self.filter.setPlaceholderText("Filter animations…")
            self.filter.setClearButtonEnabled(True)
            self.filter.textChanged.connect(self.apply_filter)
            self.tree = QTreeWidget()
            self._tree_style = QStyleFactory.create("Fusion")   # native style may hide item checkboxes on macOS
            if self._tree_style is not None:
                self.tree.setStyle(self._tree_style)
            self.tree.setHeaderLabels(["Animation", "Frames"])
            self.tree.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
            self.tree.header().setStretchLastSection(False)
            self.tree.header().setSectionResizeMode(0, self.tree.header().ResizeMode.Stretch)
            self.tree.currentItemChanged.connect(self.current_changed)
            self.tree.itemChanged.connect(self.items_changed)
            btns = {}
            row = QHBoxLayout()
            for text, fn in (("All", lambda: self.set_all(True)), ("None", lambda: self.set_all(False)),
                             ("Invert", self.invert), ("Defaults", self.recommended)):
                b = QPushButton(text)
                b.clicked.connect(fn)
                row.addWidget(b)
            row.addStretch(1)
            self.count_label = QLabel("")
            lrow = QHBoxLayout()
            lrow.addWidget(self.count_label)
            lrow.addStretch(1)
            self.expand_btn = QPushButton("Expand / collapse")
            self.expand_btn.clicked.connect(self.toggle_expand)
            lrow.addWidget(self.expand_btn)

            left = QWidget()
            lv = QVBoxLayout(left)
            lv.setContentsMargins(0, 0, 0, 0)
            lv.addWidget(self.atlas_combo)
            lv.addWidget(self.filter)
            lv.addWidget(self.tree, 1)
            lv.addLayout(row)
            lv.addLayout(lrow)

            self.preview = Preview()
            self.play_btn = QToolButton()
            self.play_btn.setText("Pause")
            self.play_btn.clicked.connect(self.toggle_play)
            self.slider = QSlider(Qt.Orientation.Horizontal)
            self.slider.setMinimumWidth(80)
            self.slider.valueChanged.connect(self.show_frame)
            self.frame_label = QLabel("–")
            self.fps_spin = QSpinBox()
            self.fps_spin.setRange(1, 240)
            self.fps_spin.setValue(24)
            self.fps_spin.setSuffix(" fps")
            self.fps_spin.valueChanged.connect(self.fps_changed)
            self.bg_combo = QComboBox()
            self.bg_combo.addItems(BACKGROUNDS)
            self.bg_combo.currentTextChanged.connect(self.preview.set_background)
            ctl = QHBoxLayout()
            ctl.addWidget(self.play_btn)
            ctl.addWidget(self.slider, 1)
            ctl.addWidget(self.frame_label)
            ctl.addWidget(self.fps_spin)
            ctl.addWidget(self.bg_combo)

            self.scale_spin = QDoubleSpinBox()
            self.scale_spin.setRange(0.05, 16)
            self.scale_spin.setSingleStep(0.25)
            self.scale_spin.setValue(1.0)
            self.scale_spin.valueChanged.connect(self.options_changed)
            self.pad_spin = QSpinBox()
            self.pad_spin.setRange(0, 512)
            self.pad_spin.setValue(2)
            self.pad_spin.valueChanged.connect(self.options_changed)
            self.place_combo = QComboBox()
            self.place_combo.addItems(["Auto", "Use main-timeline offsets", "Ignore offsets (own origin)"])
            self.place_combo.currentIndexChanged.connect(lambda _: self.reload_atlas(keep=True))
            self.global_cb = QCheckBox("Same canvas size for all (keeps character anchored)")
            self.global_cb.setChecked(True)
            self.global_cb.toggled.connect(self.options_changed)
            self.folders_cb = QCheckBox("Mirror library folders (Hypno Sprites/AIdle/…)")
            self.folders_cb.setChecked(True)
            self.rot_cb = QCheckBox("Flip rotated-sprite direction")
            self.rot_cb.toggled.connect(lambda _: self.reload_atlas(keep=True))
            self.apng_cb = QCheckBox("Also save animated PNG (.apng)")
            self.sheet_cb = QCheckBox("Also save sprite sheet + JSON")
            self.open_cb = QCheckBox("Open folder when done")
            self.open_cb.setChecked(True)

            opts = QGroupBox("Options")
            form = QFormLayout(opts)
            form.addRow("Scale:", self.scale_spin)
            form.addRow("Padding:", self.pad_spin)
            form.addRow("Positioning:", self.place_combo)
            for w in (self.global_cb, self.folders_cb, self.rot_cb, self.apng_cb,
                      self.sheet_cb, self.open_cb):
                form.addRow(w)

            self.out_edit = QLineEdit()
            out_btn = QPushButton("Browse…")
            out_btn.clicked.connect(self.browse_out)
            out_row = QHBoxLayout()
            out_row.addWidget(QLabel("Output:"))
            out_row.addWidget(self.out_edit, 1)
            out_row.addWidget(out_btn)

            self.export_btn = QPushButton("Export selected")
            self.export_btn.setDefault(True)
            self.export_btn.setEnabled(False)
            self.export_btn.clicked.connect(self.start_export)
            self.cancel_btn = QPushButton("Cancel")
            self.cancel_btn.setEnabled(False)
            self.cancel_btn.clicked.connect(self.cancel_export)
            self.bar = QProgressBar()
            run_row = QHBoxLayout()
            run_row.addWidget(self.bar, 1)
            run_row.addWidget(self.cancel_btn)
            run_row.addWidget(self.export_btn)

            self.log = QPlainTextEdit()
            self.log.setReadOnly(True)
            self.log.setMaximumHeight(70)
            self.log.setPlaceholderText("Log")

            right = QWidget()
            rv = QVBoxLayout(right)
            rv.setContentsMargins(0, 0, 0, 0)
            rv.addWidget(self.preview, 1)
            rv.addLayout(ctl)
            scroll = QScrollArea()
            scroll.setWidget(opts)
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QScrollArea.Shape.NoFrame)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            scroll.setMinimumHeight(110)
            rv.addWidget(scroll)

            split = QSplitter()
            split.addWidget(left)
            split.addWidget(right)
            split.setStretchFactor(0, 2)
            split.setStretchFactor(1, 3)

            central = QWidget()
            v = QVBoxLayout(central)
            v.addLayout(top)
            v.addWidget(split, 1)
            v.addLayout(out_row)
            v.addLayout(run_row)
            v.addWidget(self.log)
            self.setCentralWidget(central)

        # ---- settings -----------------------------------------------------------
        def load_settings(self):
            s = self.settings
            self.out_edit.setText(s.value("out", "", str))
            self.scale_spin.setValue(float(s.value("scale", 1.0)))
            self.pad_spin.setValue(int(s.value("pad", 2)))
            for key, cb, default in (("global", self.global_cb, True), ("folders", self.folders_cb, True),
                                     ("apng", self.apng_cb, False), ("sheet", self.sheet_cb, False),
                                     ("open", self.open_cb, True)):
                cb.setChecked(s.value(key, default, bool))
            self.bg_combo.setCurrentText(s.value("bg", BACKGROUNDS[0], str))
            last = s.value("atlas", "", str)
            if last and Path(last).exists():
                self.path_edit.setText(last)
                QTimer.singleShot(0, lambda: self.open_path(last))

        def closeEvent(self, e):
            self.cancel_export()
            if self.thread:
                self.thread.wait(5000)
            s = self.settings
            s.setValue("out", self.out_edit.text())
            s.setValue("scale", self.scale_spin.value())
            s.setValue("pad", self.pad_spin.value())
            for key, cb in (("global", self.global_cb), ("folders", self.folders_cb),
                            ("apng", self.apng_cb), ("sheet", self.sheet_cb), ("open", self.open_cb)):
                s.setValue(key, cb.isChecked())
            s.setValue("bg", self.bg_combo.currentText())
            s.setValue("atlas", self.path_edit.text())
            super().closeEvent(e)

        def dragEnterEvent(self, e):
            if e.mimeData().hasUrls():
                e.acceptProposedAction()

        def dropEvent(self, e):
            urls = e.mimeData().urls()
            if urls:
                self.open_path(urls[0].toLocalFile())

        # ---- loading --------------------------------------------------------------
        def browse_atlas(self):
            d = QFileDialog.getExistingDirectory(self, "Choose atlas folder", self.path_edit.text())
            if d:
                self.open_path(d)

        def path_edited(self):
            text = self.path_edit.text().strip().strip('"')
            if text and (not self.atlas_folders or str(Path(text)) != getattr(self, "_root", "")):
                self.open_path(text)

        def open_path(self, text):
            text = text.strip().strip('"')
            if not text:
                return
            p = Path(text)
            if p.is_file():
                p = p.parent
            if not p.is_dir():
                self.statusBar().showMessage(f"Not a folder: {p}")
                return
            found = find_atlases(p)
            if not found:
                QMessageBox.warning(self, "No atlas found", f"No Animation.json found under\n{p}")
                return
            self.path_edit.setText(str(p))
            self._root = str(p)
            self.atlas_folders = found
            self.atlas_combo.blockSignals(True)
            self.atlas_combo.clear()
            for f in found:
                self.atlas_combo.addItem(str(f.relative_to(p)) if f != p else f.name, str(f))
            self.atlas_combo.blockSignals(False)
            self.atlas_combo.setVisible(len(found) > 1)
            if not self.out_edit.text():
                self.out_edit.setText(str(p / "export"))
            self.atlas = None
            self.reload_atlas()

        def reload_atlas(self, keep=False):
            if not self.atlas_folders:
                return
            ticked = {self.anims[i].name for i in self.checked_indices()} if keep and self.anims else None
            folder = self.atlas_folders[max(0, self.atlas_combo.currentIndex())]
            self.stop_preview()
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                if self.atlas is None or self.atlas.folder != folder \
                        or self._rot != self.rot_cb.isChecked():
                    self.atlas = Atlas(folder, rot_cw=self.rot_cb.isChecked())
                    self._rot = self.rot_cb.isChecked()
                    self.fps_spin.setValue(int(self.atlas.fps or 24))
                self.anims = discover(self.atlas, placement=["auto", "use", "ignore"][
                    self.place_combo.currentIndex()])
            except (Exception, SystemExit) as ex:
                self.atlas, self.anims = None, []
                QMessageBox.critical(self, "Could not load atlas", str(ex))
            finally:
                QApplication.restoreOverrideCursor()
            self.draws.clear()
            self.bounds.clear()
            self.frame_cache.clear()
            self.fill_tree(ticked)
            if self.atlas:
                self.statusBar().showMessage(f"{len(self.anims)} animation(s) found in {folder}")

        def fill_tree(self, ticked=None):
            self.tree.blockSignals(True)
            self.tree.clear()
            folders = {}
            for i, a in enumerate(self.anims):
                parts = safe(a.name).split("/")
                parent = self.tree.invisibleRootItem()
                for k in range(len(parts) - 1):
                    key = tuple(parts[:k + 1])
                    if key not in folders:
                        it = QTreeWidgetItem(parent, [parts[k], ""])
                        it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable
                                    | Qt.ItemFlag.ItemIsAutoTristate)
                        it.setCheckState(0, Qt.CheckState.Unchecked)
                        it.setExpanded(True)
                        folders[key] = it
                    parent = folders[key]
                leaf = QTreeWidgetItem(parent, [parts[-1], str(a.end - a.start)])
                leaf.setFlags(leaf.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                on = a.default if ticked is None else a.name in ticked
                leaf.setCheckState(0, Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
                leaf.setData(0, IDX, i)
                leaf.setTextAlignment(1, Qt.AlignmentFlag.AlignRight)
            self.tree.blockSignals(False)
            self.apply_filter()
            self.update_count()
            first = next((l for l in self.leaves() if l.checkState(0) == Qt.CheckState.Checked),
                         next(iter(self.leaves()), None))
            if first:
                self.tree.setCurrentItem(first)
            else:
                self.current_changed(None)

        # ---- tree helpers ---------------------------------------------------------
        def leaves(self, root=None):
            root = root or self.tree.invisibleRootItem()
            for i in range(root.childCount()):
                c = root.child(i)
                if c.childCount():
                    yield from self.leaves(c)
                else:
                    yield c

        def checked_indices(self):
            return [l.data(0, IDX) for l in self.leaves() if l.checkState(0) == Qt.CheckState.Checked]

        def _bulk(self, fn):
            self.tree.blockSignals(True)
            for l in self.leaves():
                if not l.isHidden():
                    l.setCheckState(0, fn(l))
            self.tree.blockSignals(False)
            self.tree.viewport().update()
            self.items_changed()

        def set_all(self, state):
            self._bulk(lambda l: Qt.CheckState.Checked if state else Qt.CheckState.Unchecked)

        def invert(self):
            self._bulk(lambda l: Qt.CheckState.Unchecked if l.checkState(0) == Qt.CheckState.Checked
                       else Qt.CheckState.Checked)

        def recommended(self):
            self._bulk(lambda l: Qt.CheckState.Checked if self.anims[l.data(0, IDX)].default
                       else Qt.CheckState.Unchecked)

        def toggle_expand(self):
            root = self.tree.invisibleRootItem()
            tops = [root.child(i) for i in range(root.childCount()) if root.child(i).childCount()]
            expand = not all(t.isExpanded() for t in tops)
            for t in tops:
                t.setExpanded(expand)

        def apply_filter(self):
            term = self.filter.text().strip().casefold()

            def visit(item):
                if not item.childCount():
                    vis = not term or term in self.full_name(item).casefold()
                    item.setHidden(not vis)
                    return vis
                vis = any([visit(item.child(i)) for i in range(item.childCount())])
                item.setHidden(not vis)
                if term and vis:
                    item.setExpanded(True)
                return vis

            root = self.tree.invisibleRootItem()
            for i in range(root.childCount()):
                visit(root.child(i))

        @staticmethod
        def full_name(item):
            parts = []
            while item is not None:
                parts.append(item.text(0))
                item = item.parent()
            return "/".join(reversed(parts))

        def items_changed(self, *_):
            self.update_count()
            self.refresh_canvas()
            self.show_frame()

        def update_count(self):
            idx = self.checked_indices()
            frames = sum(self.anims[i].end - self.anims[i].start for i in idx)
            self.count_label.setText(f"{len(idx)} of {len(self.anims)} selected · {frames} frames")
            self.export_btn.setEnabled(bool(idx) and self.thread is None)

        # ---- preview --------------------------------------------------------------
        def get_draws(self, i):
            if i not in self.draws:
                QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
                try:
                    self.draws[i] = build_draws(self.atlas, self.anims[i])
                    self.bounds[i] = [self.atlas.draws_bounds(d) for d in self.draws[i]]
                finally:
                    QApplication.restoreOverrideCursor()
            return self.draws[i]

        def current_changed(self, item, _=None):
            self.cur = item.data(0, IDX) if item is not None else None
            self.frame_cache.clear()
            if self.cur is None:
                self.stop_preview()
                self.preview.set_image(None)
                self.slider.setRange(0, 0)
                self.frame_label.setText("–")
                return
            n = len(self.get_draws(self.cur))
            self.slider.blockSignals(True)
            self.slider.setRange(0, max(0, n - 1))
            self.slider.setValue(0)
            self.slider.blockSignals(False)
            self.refresh_canvas()
            self.show_frame()
            self.start_preview()

        def refresh_canvas(self):
            self.frame_cache.clear()
            self.canvas = None
            if self.cur is None or self.atlas is None:
                return
            self.get_draws(self.cur)
            if self.global_cb.isChecked():
                idx = set(self.checked_indices()) | {self.cur}
                for i in idx:
                    self.get_draws(i)
                b = union_bounds([x for i in idx for x in self.bounds[i]])
            else:
                b = union_bounds(self.bounds[self.cur])
            if b:
                self.canvas = canvas_for(b, self.scale_spin.value(), self.pad_spin.value())

        def show_frame(self, *_):
            if self.cur is None or self.canvas is None:
                self.preview.set_image(None)
                return
            i = self.slider.value()
            key = (self.cur, i)
            if key not in self.frame_cache:
                W, H, ox, oy = self.canvas
                self.frame_cache[key] = self.atlas.render(
                    self.draws[self.cur][i], W, H, ox, oy, self.scale_spin.value())
            self.preview.set_image(self.frame_cache[key])
            self.frame_label.setText(f"{i + 1}/{self.slider.maximum() + 1}  ·  "
                                     f"{self.canvas[0]}×{self.canvas[1]}")

        def options_changed(self, *_):
            self.refresh_canvas()
            self.show_frame()

        def next_frame(self):
            if self.slider.maximum() > 0:
                self.slider.setValue((self.slider.value() + 1) % (self.slider.maximum() + 1))

        def start_preview(self):
            self.timer.start(max(1, round(1000 / self.fps_spin.value())))
            self.play_btn.setText("Pause")

        def stop_preview(self):
            self.timer.stop()
            self.play_btn.setText("Play")

        def toggle_play(self):
            self.stop_preview() if self.timer.isActive() else self.start_preview()

        def fps_changed(self, v):
            if self.timer.isActive():
                self.timer.start(max(1, round(1000 / v)))

        # ---- export ---------------------------------------------------------------
        def browse_out(self):
            d = QFileDialog.getExistingDirectory(self, "Output folder", self.out_edit.text())
            if d:
                self.out_edit.setText(d)

        def start_export(self):
            idx = self.checked_indices()
            out = self.out_edit.text().strip()
            if not idx or self.atlas is None:
                return
            if not out:
                QMessageBox.information(self, "Output folder", "Choose an output folder first.")
                return
            anims = [self.anims[i] for i in idx]
            opts = dict(scale=self.scale_spin.value(), pad=self.pad_spin.value(),
                        global_bounds=self.global_cb.isChecked(),
                        keep_folders=self.folders_cb.isChecked(),
                        apng=self.apng_cb.isChecked(), sheet=self.sheet_cb.isChecked(),
                        fps=self.fps_spin.value())
            self.log.clear()
            self.log.appendPlainText(f"Exporting {len(anims)} animation(s) to {out}")
            self.bar.setValue(0)
            self.set_busy(True)
            self.worker = ExportWorker(self.atlas, anims, Path(out), opts)
            self.thread = QThread()
            self.worker.moveToThread(self.thread)
            self.thread.started.connect(self.worker.run)
            self.worker.log.connect(self.log.appendPlainText)
            self.worker.progress.connect(self.on_progress)
            self.worker.finished.connect(self.on_finished)
            self.thread.start()

        def on_progress(self, done, total):
            self.bar.setMaximum(total)
            self.bar.setValue(done)

        def on_finished(self, n, err):
            self.thread.quit()
            self.thread.wait()
            cancelled = self.worker._cancel
            self.thread = self.worker = None
            self.set_busy(False)
            if err:
                self.log.appendPlainText(err)
                QMessageBox.critical(self, "Export failed", err.strip().splitlines()[-1])
                return
            self.log.appendPlainText(f"{'Stopped after' if cancelled else 'Done:'} {n} frames written.")
            self.statusBar().showMessage(f"{n} frames written to {self.out_edit.text()}")
            if not cancelled and self.open_cb.isChecked():
                QDesktopServices.openUrl(QUrl.fromLocalFile(self.out_edit.text()))

        def cancel_export(self):
            if self.worker:
                self.worker.cancel()

        def set_busy(self, busy):
            self.export_btn.setEnabled(not busy and bool(self.checked_indices()))
            self.cancel_btn.setEnabled(busy)
            self.tree.setEnabled(not busy)


    app = QApplication.instance() or QApplication(sys.argv[:1])
    win = MainWindow()
    win.show()
    if initial:
        win.open_path(initial)
    return win, app



def run_gui(initial=None):
    """Open the PyQt6 window (needs: pip install PyQt6)."""
    try:
        import PyQt6  # noqa: F401
    except ImportError:
        raise SystemExit("The GUI needs PyQt6:  pip install PyQt6")
    win, app = _build_gui(initial)
    sys.exit(app.exec())


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(
        description="Rebuild Animate texture-atlas animations into frame PNGs. "
                    "Run with no arguments to open the GUI.")
    ap.add_argument("input", nargs="?",
                    help="atlas folder, or a parent folder to search recursively")
    ap.add_argument("-o", "--out", default="out", help="output folder (default: out)")
    ap.add_argument("--gui", action="store_true", help="open the GUI (optionally on `input`)")
    ap.add_argument("--list", action="store_true", help="list animations and exit")
    ap.add_argument("--all", action="store_true",
                    help="also export helper/part symbols (Symbol N, _MISC/..., labels, whole timeline)")
    ap.add_argument("--only", nargs="+",
                    help="only animations whose name contains one of these (searches everything)")
    ap.add_argument("--whole", action="store_true", help="export the whole main timeline as one animation")
    ap.add_argument("--symbol", help="export a specific symbol's timeline by name")
    ap.add_argument("--frames", action="store_true", help=argparse.SUPPRESS)  # legacy no-op
    ap.add_argument("--scale", type=float, default=1.0, help="output scale (default 1.0)")
    ap.add_argument("--pad", type=int, default=2, help="padding around frames in px (default 2)")
    ap.add_argument("--flat", action="store_true", help="don't mirror library folders in the output")
    ap.add_argument("--apng", action="store_true", help="also write an animated PNG per animation")
    ap.add_argument("--sheet", action="store_true", help="also write a sprite sheet + JSON per animation")
    ap.add_argument("--fps", type=int, help="fps for --apng / --sheet (default: from the atlas)")
    bounds = ap.add_mutually_exclusive_group()
    bounds.add_argument("--global-bounds", dest="global_bounds", action="store_true",
                        help="use one cell size/origin for all animations (default)")
    bounds.add_argument("--local-bounds", "--no-global-bounds", dest="global_bounds",
                        action="store_false",
                        help="fit each animation to its own bounds (may require offsets)")
    ap.set_defaults(global_bounds=True)
    ap.add_argument("--placement", choices=["auto", "use", "ignore"], default="auto",
                    help="apply each symbol's main-timeline position? 'auto' ignores it when the "
                         "main timeline is just a stage layout (default)")
    ap.add_argument("--rot-cw", action="store_true",
                    help="flip the un-rotation direction if rotated sprites come out sideways")
    args = ap.parse_args(argv)

    if args.gui or not argv or not args.input:
        if argv and not args.gui and not args.input:
            ap.error("an input folder is required for command-line use (or run with no arguments for the GUI)")
        return run_gui(args.input)

    root = Path(args.input)
    found = find_atlases(root)
    if not found:
        raise SystemExit("No Animation.json found under that path.")
    out = Path(args.out)
    for folder in found:
        sub = out
        if len(found) > 1:
            rel = folder.relative_to(root).parts
            # drop a trailing 'atlas' folder so you get e.g. out/goldp1/
            rel = rel[:-1] if rel and rel[-1].lower() == "atlas" and len(rel) > 1 else rel
            sub = out / "_".join(rel) if rel else out
        process(folder, sub, args)


if __name__ == "__main__":
    main()
