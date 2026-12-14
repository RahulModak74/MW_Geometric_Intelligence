#!/usr/bin/env python3
"""Stamp the MW* tagline 'Think Manifolds, not PDEs' on the cover (page 1) of a book PDF, top right beside the logo.
Usage: python3 stamp_tagline.py in.pdf out.pdf      (in == out is allowed)"""
import io, os, sys, tempfile
from fontTools.ttLib import TTFont
from pypdf import PdfReader, PdfWriter
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont as RLFont
from reportlab.pdfgen import canvas

TAG = "Think Manifolds, not PDEs"
H = os.path.dirname(os.path.abspath(__file__))


def font():
    ttf = os.path.join(tempfile.gettempdir(), "fira-sans-800.ttf")
    if not os.path.exists(ttf):
        f = TTFont(os.path.join(H, "fira-sans-800.woff2")); f.flavor = None; f.save(ttf)
    pdfmetrics.registerFont(RLFont("Fira800", ttf)); return "Fira800"


def stamp(src, dst):
    r = PdfReader(src); w = PdfWriter(); w.append(r)
    pw, ph = float(r.pages[0].mediabox.width), float(r.pages[0].mediabox.height)
    buf = io.BytesIO(); c = canvas.Canvas(buf, pagesize=(pw, ph)); f = font()
    size = 17; tw = pdfmetrics.stringWidth(TAG, f, size); padx, pady = 11, 7
    x1 = pw - 62; x0 = x1 - tw - 2 * padx; yb = ph - 112
    c.setFillColorRGB(0.89, 0.64, 0.25)                                  # amber, as the cover chips
    c.roundRect(x0, yb, x1 - x0, size + 2 * pady, 6, stroke=0, fill=1)
    c.setFillColorRGB(0.04, 0.08, 0.23); c.setFont(f, size)
    c.drawString(x0 + padx, yb + pady + 3.5, TAG)
    c.save(); buf.seek(0)
    w.pages[0].merge_page(PdfReader(buf).pages[0])
    out = io.BytesIO(); w.write(out); open(dst, "wb").write(out.getvalue())


if __name__ == "__main__":
    stamp(sys.argv[1], sys.argv[2])
