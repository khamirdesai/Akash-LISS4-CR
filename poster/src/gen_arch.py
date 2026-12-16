"""Vector architecture figure for the poster: (a) the released cascade on one tile, (b) inside FusionNet.
Units: 1 = 0.01 in. Width 3400 (34 in). Every image is a real output of the released weights (arch_tile.py)."""
import json, os

H_A = 470            # row (a) height
B0 = 500             # top of panel (b)
BH = 640             # panel (b) height
W = 3400
H = B0 + BH + 4
r = json.load(open(os.path.join(os.path.dirname(__file__), "img2", "arch.json")))

INK, INK2, INK3 = "#1b1726", "#4a4558", "#7b7689"
OURS, OURS_SOFT, PANEL = "#5b2d9e", "#e6dcf4", "#f8f6fb"
ENC, ENC_S = "#dbe6f6", "#4f7cc2"
AUX, AUX_S = "#f8e3c4", "#c8771d"
TER = "#3c8a5e"
SERIF, SANS = "Plex Serif, MathX", "Inst, MathX"
o = []
a = o.append


def T(x, y, s, size=34, w=400, fill=INK, anchor="middle", font=SANS, italic=False, extra=""):
    st = ' font-style="italic"' if italic else ""
    a(f'<text x="{x}" y="{y}" font-family="{font}" font-size="{size}" font-weight="{w}" fill="{fill}" text-anchor="{anchor}"{st} {extra}>{s}</text>')


def img(x, y, w, h, name, stroke=None, sw=6, tag=None, tagfill="rgba(27,23,38,0.84)"):
    a(f'<image href="img2/arch_{name}.jpg" x="{x}" y="{y}" width="{w}" height="{h}" preserveAspectRatio="xMidYMid slice"/>')
    if stroke:
        a(f'<rect x="{x + sw / 2}" y="{y + sw / 2}" width="{w - sw}" height="{h - sw}" fill="none" stroke="{stroke}" stroke-width="{sw}"/>')
    if tag:
        tw = len(tag) * 17 + 26
        a(f'<rect x="{x + 10}" y="{y + h - 52}" width="{tw}" height="42" rx="7" fill="{tagfill}"/>')
        T(x + 10 + tw / 2, y + h - 21, tag, 29, 700, "#fff")


def arrow(d, color=INK2, sw=4.5, dash=None, head=True):
    ds = f' stroke-dasharray="{dash}"' if dash else ""
    mk = f' marker-end="url(#ah{color[1:]})"' if head else ""
    a(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}" stroke-linejoin="round" stroke-linecap="round"{ds}{mk}/>')


def box(x, y, w, h, fill="#fff", stroke=OURS, sw=5, rx=18, dash=None):
    ds = f' stroke-dasharray="{dash}"' if dash else ""
    a(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{ds}/>')


a(f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 {W} {H}">')
a("<defs>")
for c in (INK2, OURS, ENC_S, AUX_S):
    a(f'<marker id="ah{c[1:]}" viewBox="0 0 10 10" refX="8.6" refY="5" markerWidth="5.2" markerHeight="5.2" orient="auto-start-reverse">'
      f'<path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>')
a("</defs>")

# ============================== (a) the released cascade ==============================
S, Y = 330, 70                       # main image size and top
yc = Y + S / 2
T(0, 46, "(a)", 44, 700, OURS, "start", SERIF)
T(78, 46, "The released cascade on one benchmark tile", 44, 700, INK, "start", SERIF)

img(0, Y, S, S, "cloudy", tag="cloudy input x")
T(S / 2, Y + S + 46, "LISS-IV G/R/NIR · 5.8 m", 31, 400, INK2)
aw = 150
img(370, Y, aw, aw, "radar", AUX_S, 6, tag="radar", tagfill="#c8771d")
img(370, Y + S - aw, aw, aw, "hillshade", TER, 6, tag="terrain", tagfill="#3c8a5e")

FX, FW = 600, 410                     # FusionNet box
box(FX, Y, FW, S, OURS_SOFT, OURS, 6)
arrow(f"M{S + 4},{yc} H{FX - 10}", INK2)
arrow(f"M{370 + aw},{Y + aw / 2} C{560},{Y + aw / 2} {560},{yc - 40} {FX - 10},{yc - 40}", AUX_S)
arrow(f"M{370 + aw},{Y + S - aw / 2} C{560},{Y + S - aw / 2} {560},{yc + 40} {FX - 10},{yc + 40}", TER)
T(FX + FW / 2, Y + 72, "FusionNet", 52, 700, OURS, font=SERIF)
T(FX + FW / 2, Y + 114, "stage 1 · learned", 31, 400, INK2)
# mini U: encoder bars down, decoder bars up
bx = FX + 58
for k, hh in enumerate([118, 96, 74, 58, 58, 74, 96, 118]):
    col, st = (ENC, ENC_S) if k < 4 else (OURS_SOFT, OURS)
    a(f'<rect x="{bx + k * 38}" y="{Y + 140 + (118 - hh) / 2}" width="28" height="{hh}" rx="5" fill="{col}" stroke="{st}" stroke-width="3"/>')
a(f'<rect x="{bx + 3 * 38 - 6}" y="{Y + 268}" width="{2 * 38 + 18}" height="20" rx="5" fill="{AUX}" stroke="{AUX_S}" stroke-width="3"/>')
T(FX + FW / 2, Y + S - 14, "detail in (b) ↓", 30, 400, OURS)

GX = 1250                              # identity gate
arrow(f"M{FX + FW + 6},{yc} H{GX - 72}", INK2)
a(f'<circle cx="{GX}" cy="{yc}" r="62" fill="#fff" stroke="{INK2}" stroke-width="5"/>')
T(GX, yc + 20, "g", 64, 400, INK, font=SERIF, italic=True)
T(GX, Y + 24, "identity gate", 34, 700, INK)
T(GX, yc + 118, "ŷ = g ⊙ f + (1 − g) ⊙ x", 34, 400, INK, font=SERIF, italic=True)
T(GX, yc + 160, "clear pixels come back bit-exact", 29, 400, INK2)

SX = 1490                              # stage-1 output
arrow(f"M{GX + 64},{yc} H{SX - 10}", INK2)
img(SX, Y, S, S, "stage1", tag=f"stage 1 · {r['stage1']:.1f} dB")

DX, DW = SX + S + 70, 430              # DehazeNet2
arrow(f"M{SX + S + 6},{yc} H{DX - 10}", INK2)
box(DX, Y + 30, DW, S - 60, OURS_SOFT, OURS, 6)
T(DX + DW / 2, Y + 96, "DehazeNet2", 48, 700, OURS, font=SERIF)
T(DX + DW / 2, Y + 136, "stage 2 · physical, learned", 30, 400, INK2)
T(DX + DW / 2, Y + 196, "I = tR + (1 − t)A", 38, 400, INK, font=SERIF, italic=True)
T(DX + DW / 2, Y + 240, "per-band t from one depth τ", 29, 400, INK2)
T(DX + DW / 2, Y + 276, "and one Ångström exponent", 29, 400, INK2)

LX, LW = DX + DW + 60, 200             # level match
arrow(f"M{DX + DW + 6},{yc} H{LX - 10}", INK2)
box(LX, yc - 72, LW, 144, "#fff", INK2, 5)
T(LX + LW / 2, yc - 8, "level", 38, 700, INK, font=SERIF)
T(LX + LW / 2, yc + 38, "match", 38, 700, INK, font=SERIF)

OX, OS = LX + LW + 60, 380             # output
arrow(f"M{LX + LW + 6},{yc} H{OX - 10}", INK2)
img(OX, Y - 25, OS, OS, "final", OURS, 10, tag="dehazed, level-matched", tagfill=OURS)
T(OX + OS / 2, Y - 42, "cloud-free output", 40, 700, OURS, font=SERIF)

RX, RS = OX + OS + 70, 196             # trust + target
arrow(f"M{OX + OS + 8},{Y + 70} H{RX - 10}", OURS, 4.5)
img(RX, Y - 25, RS, RS, "trust", INK3, 3, tag="trust map")
img(RX, Y - 25 + OS - RS, RS, RS, "target", INK3, 3, tag="exact target")
lg = [("#e9e6ee", f"observed {r['observed'] * 100:.0f}%"), (OURS, f"reconstructed {r['recon'] * 100:.0f}%"), ("#b8324a", f"extrapolated {r['extra'] * 100:.0f}%")]
lx = W - 1135
T(lx, Y + OS + 22, "trust map", 30, 700, INK, "start")
lx += 160
for c, lab in lg:
    a(f'<rect x="{lx}" y="{Y + OS - 2}" width="30" height="30" rx="5" fill="{c}" stroke="{INK3}" stroke-width="1.5"/>')
    T(lx + 42, Y + OS + 22, lab, 29, 400, INK2, "start")
    lx += 42 + len(lab) * 15.5 + 36

# zoom lines from FusionNet box to panel (b)
a(f'<path d="M{FX},{Y + S} L40,{B0}" stroke="{OURS}" stroke-width="2.5" stroke-dasharray="3 9" stroke-linecap="round" fill="none"/>')
a(f'<path d="M{FX + FW},{Y + S} L{2330},{B0}" stroke="{OURS}" stroke-width="2.5" stroke-dasharray="3 9" stroke-linecap="round" fill="none"/>')

# ============================== (b) inside FusionNet ==============================
box(2, B0, W - 4, BH, PANEL, "#cdbfe6", 4, 26)
T(40, B0 + 62, "(b)", 44, 700, OURS, "start", SERIF)
T(118, B0 + 62, "Inside FusionNet, stage 1", 44, 700, INK, "start", SERIF)
T(668, B0 + 62, "· release checkpoint", 31, 400, INK3, "start")
EY = B0 + 282                     # encoder lane centre
AY = B0 + 540                     # aux lane centre
SKY = B0 + 118                    # encoder-skip lane

# inputs
T(70, EY - 22, "x, c, ref., DEM", 33, 700, INK, "start")
T(70, EY + 22, "10 ch, dense fusion", 29, 400, INK2, "start")
T(70, AY - 8, "radar, DEM, ref.", 33, 700, AUX_S, "start")
T(70, AY + 34, "8 ch", 29, 400, INK2, "start")

EX = [440, 610, 780, 950]; EH = [250, 208, 170, 140]; BW = 118
DXs = [2050, 2220, 2390]; DH = [170, 208, 250]
arrow(f"M{372},{EY} H{EX[0] - 10}", ENC_S)
for k, (x, hh, lab, sc) in enumerate(zip(EX, EH, ["96", "192", "384", "768"], ["/4", "/8", "/16", "/32"])):
    box(x, EY - hh / 2, BW, hh, ENC, ENC_S, 4, 14)
    T(x + BW / 2, EY - 4, lab, 38, 700, "#2d5a9a")
    T(x + BW / 2, EY + 36, sc, 30, 400, "#2d5a9a")
    if k < 3:
        arrow(f"M{x + BW + 4},{EY} H{EX[k + 1] - 8}", ENC_S)
T((EX[0] + EX[-1] + BW) / 2, EY + EH[0] / 2 + 46, "ConvNeXt-Small encoder", 33, 700, "#2d5a9a")

# cross-modal attention
CX, CW, CH = 1170, 330, 190
arrow(f"M{EX[-1] + BW + 4},{EY} H{CX - 10}", ENC_S)
T((EX[-1] + BW + CX) / 2, EY - 18, "Q", 32, 700, "#2d5a9a")
box(CX, EY - CH / 2, CW, CH, "#fff", OURS, 6)
T(CX + CW / 2, EY - 28, "cross-modal", 38, 700, OURS)
T(CX + CW / 2, EY + 16, "attention", 38, 700, OURS)
T(CX + CW / 2, EY + 60, "8 heads", 30, 400, INK2)

# FFC x6
FX0 = CX + CW + 90
arrow(f"M{CX + CW + 4},{EY} H{FX0 - 12}", INK2)
for k in range(6):
    a(f'<rect x="{FX0 + k * 46}" y="{EY - 105}" width="30" height="210" rx="7" fill="{OURS_SOFT}" stroke="{OURS}" stroke-width="3.5"/>')
FX1 = FX0 + 5 * 46 + 30
T((FX0 + FX1) / 2, EY + 160, "FFC ×6", 36, 700, OURS)
T((FX0 + FX1) / 2, EY + 200, "image-wide context", 29, 400, INK2)

# decoder
arrow(f"M{FX1 + 6},{EY} H{DXs[0] - 10}", INK2)
for k, (x, hh, lab, sc) in enumerate(zip(DXs, DH, ["384", "192", "96"], ["/16", "/8", "/4"])):
    box(x, EY - hh / 2, BW, hh, OURS_SOFT, OURS, 4, 14)
    T(x + BW / 2, EY - 4, lab, 38, 700, OURS)
    T(x + BW / 2, EY + 36, sc, 30, 400, OURS)
    if k < 2:
        arrow(f"M{x + BW + 4},{EY} H{DXs[k + 1] - 8}", OURS)
T((DXs[0] + DXs[-1] + BW) / 2, B0 + 62, "U-Net decoder", 33, 700, OURS)

# encoder skips (concatenated): encoder 96/192/384 -> decoder 96/192/384
for k, (e, d) in enumerate([(EX[0], DXs[2]), (EX[1], DXs[1]), (EX[2], DXs[0])]):
    yl = SKY + k * 30
    xs, xd = e + BW / 2 - 18 + k * 0, d + BW / 2 + 18
    ys, yd = EY - EH[k] / 2, EY - DH[2 - k] / 2
    arrow(f"M{xs},{ys - 4} V{yl + 18} Q{xs},{yl} {xs + 18},{yl} H{xd - 18} Q{xd},{yl} {xd},{yl + 18} V{yd - 10}", ENC_S, 4)
a(f'<rect x="{(EX[0] + DXs[2]) / 2 + 60 - 260}" y="{SKY - 26}" width="520" height="44" fill="{PANEL}"/>')
T((EX[0] + DXs[2]) / 2 + 60, SKY + 10, "encoder skips, concatenated", 30, 400, "#2d5a9a")

# aux stem (trapezoid) and K, V
s0, s1 = 440, 1068
a(f'<path d="M{s0},{AY - 46} L{s1},{AY - 30} L{s1},{AY + 30} L{s0},{AY + 46} Z" fill="{AUX}" stroke="{AUX_S}" stroke-width="4" stroke-linejoin="round"/>')
arrow(f"M{372},{AY} H{s0 - 10}", AUX_S)
T((s0 + s1) / 2, AY + 12, "aux stem   96 → 768", 33, 700, "#9a5a12")
arrow(f"M{s1 + 4},{AY} H{CX + CW / 2} V{EY + CH / 2 + 10}", AUX_S)
T(CX + CW / 2 + 22, AY - 70, "K, V", 32, 700, "#9a5a12", "start")
# aux skips (added) to the decoder
arrow(f"M{CX + CW / 2 + 40},{AY + 46} H{DXs[-1] + BW / 2}", AUX_S, 3.5, "14 10", head=False)
for k, d in enumerate(DXs):
    arrow(f"M{d + BW / 2},{AY + 46} V{EY + DH[k] / 2 + 10}", AUX_S, 3.5, "14 10")
T(FX0 + 140, AY + 84, "aux skips, added", 30, 400, "#9a5a12")
a(f'<path d="M{s1 + 4},{AY + 30} Q{s1 + 60},{AY + 46} {CX + CW / 2 + 40},{AY + 46}" fill="none" stroke="{AUX_S}" stroke-width="3.5" stroke-dasharray="14 10"/>')

# heads and outputs
HX = DXs[-1] + BW + 70
arrow(f"M{DXs[-1] + BW + 4},{EY} H{HX - 10}", OURS)
box(HX, EY - 110, 76, 220, "#fff", OURS, 5, 14)
T(HX + 38, EY, "heads", 32, 700, OURS, extra=f'transform="rotate(-90 {HX + 38} {EY})" dominant-baseline="middle"')
IX, IS = HX + 190, 190
img(IX, EY - IS - 30, IS, IS, "stage1", INK3, 2)
img(IX, EY + 30, IS, IS, "gate", INK3, 2)
arrow(f"M{HX + 80},{EY - 50} C{HX + 140},{EY - 50} {HX + 130},{EY - 30 - IS / 2} {IX - 10},{EY - 30 - IS / 2}", OURS)
arrow(f"M{HX + 80},{EY + 50} C{HX + 140},{EY + 50} {HX + 130},{EY + 30 + IS / 2} {IX - 10},{EY + 30 + IS / 2}", OURS)
T(IX + IS + 34, EY - 30 - IS / 2 - 4, "reconstruction f", 34, 700, INK, "start")
T(IX + IS + 34, EY - 30 - IS / 2 + 38, "3 bands, full resolution", 29, 400, INK2, "start")
T(IX + IS + 34, EY + 30 + IS / 2 - 4, "cloud map", 34, 700, INK, "start")
T(IX + IS + 34, EY + 30 + IS / 2 + 38, "supervised head → gate g", 29, 400, INK2, "start")
a("</svg>")
open(os.path.join(os.path.dirname(__file__), "img2", "arch.svg"), "w").write("\n".join(o))
print("ok", W, H)
