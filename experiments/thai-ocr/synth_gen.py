"""Strictly synthetic Thai+English receipt/slip/delivery OCR line-crop generator (Synth V4.2).

Every string is invented from templates and random numbers; no real receipts, values,
amounts, dates or IDs are referenced. Rendering uses PangoCairo through ctypes under
WSL/Linux. Native libraries are loaded lazily by _load_native_libs() only when a render
function runs, so importing the pure-Python planning helpers works on Windows.

Usage (WSL, from the repo root):
  python3 experiments/thai-ocr/synth_gen.py --out .tmp/paddle_rec_ft/synth_data_v4_2
"""
from __future__ import annotations

import argparse
import ctypes
import math
import os
import random
import re
import time
from pathlib import Path
from types import SimpleNamespace

MONO_POOL = (
    "DejaVu Sans Mono",
    "Liberation Mono",
    "Noto Sans Mono",
    "Cousine",
    "FreeMono",
)
FONT_POOL = (
    "Noto Sans Thai",
    "Noto Sans Thai UI",
    "Sarabun",
    "Kanit",
    "Prompt",
    "IBM Plex Sans Thai",
    "IBM Plex Sans Thai Looped",
    "Mitr",
    "Bai Jamjuree",
    "Krub",
    "Chakra Petch",
    "Tahoma",
)
CAT_WEIGHTS = (0.20, 0.19, 0.20, 0.16, 0.15, 0.10)
THAI_MONTHS = (
    "ม.ค.", "ก.พ.", "มี.ค.", "เม.ย.", "พ.ค.", "มิ.ย.",
    "ก.ค.", "ส.ค.", "ก.ย.", "ต.ค.", "พ.ย.", "ธ.ค.",
)
PANGO_SCALE = 1024
CAIRO_FORMAT_ARGB32 = 0

_NATIVE = None
_VALID_CHARS = None


def is_pure_ascii(s: str) -> bool:
    """True when every character of s is ASCII."""
    return s.isascii()


def fmt_money(rng: random.Random, zero_bias: float = 0.0) -> str:
    """Return a synthetic money string: '0.00N' with probability zero_bias, else 'N.NN'."""
    if zero_bias > 0.0 and rng.random() < min(1.0, zero_bias):
        return f"0.00{rng.randint(1, 9)}"
    whole = rng.randint(0, 999)
    if rng.random() < 0.35:
        whole = rng.randint(0, 9)
    return f"{whole}.{rng.randint(0, 99):02d}"


def _gen_cat0(rng: random.Random) -> str:
    """Money/prices: 0.00N, N.NN, q @ unit total, ฿ amount, digit strings, promo words."""
    r = rng.random()
    if r < 0.34:
        return fmt_money(rng, zero_bias=0.55)
    if r < 0.50:
        qty = rng.randint(1, 6)
        unit = f"{rng.randint(5, 80)}.{rng.randint(0, 99):02d}"
        whole_c, frac_c = divmod(round(float(unit) * 100) * qty, 100)
        return f"{qty} @ {unit} {whole_c}.{frac_c:02d}"
    if r < 0.64:
        return f"฿ {fmt_money(rng)}"
    if r < 0.78:
        zeros = "0" * rng.randint(1, 3)
        return zeros + str(rng.randint(1, 999999)).zfill(rng.randint(3, 6))
    promo = rng.choice(("PROMO", "SALE", "SAVE", "FREE", "NEW", "ALL", "VAT 7%", "TOTAL", "QTY", "PRICE"))
    if rng.random() < 0.4:
        return f"{promo} {fmt_money(rng)}"
    return promo


def _gen_cat1(rng: random.Random) -> str:
    """7-Eleven headers/IDs and English n-ending vs Thai ท contrast."""
    if rng.random() < 0.46:
        r = rng.random()
        if r < 0.52:
            return "7-Eleven"
        if r < 0.72:
            return "สาขา 7-Eleven"
        if r < 0.88:
            return f"7-Eleven {rng.randint(10000, 99999)}"
        return rng.choice(("7-Eleven สาขา", "7-Eleven Shop", "7-Eleven.co.th"))
    r = rng.random()
    if r < 0.55:
        prefix = rng.choice(("TID#", "R#", "POS#", "TAX#"))
        return f"{prefix}{rng.randint(1, 999999)}"
    if r < 0.78:
        return rng.choice((
            "Chicken", "Bacon", "Coupon", "Season", "Frozen", "Station",
            "Seven", "Noodle", "Onion", "Lemon", "American", "Plain",
        ))
    return rng.choice(("บาท", "ทุก", "ที่", "ทอน", "ทั้งหมด", "ทรู", "ทันที", "ท้ายใบเสร็จ"))


def _gen_cat2(rng: random.Random) -> str:
    """Net-units line, condensed ู vs ุ, เ vs L contrast, Thai/EN payment phrases."""
    if rng.random() < 0.12:
        n = rng.randint(1, 12)
        if rng.random() < 0.5:
            return f"ยอดสุทธิ {n} ชิ้น"
        return f"ยอดสุทธิ {n} ชิ้น {fmt_money(rng)}"
    r = rng.random()
    if r < 0.30:
        return rng.choice((
            "ทรูวอลเล็ท7App", "ทรูวอลเล็ท", "คูปอง", "มูลค่า", "สุทธิ",
            "ส่วนลด", "ชำระแล้ว", "ยอดรวม", "ทรูมันนี่", "วันหมดอายุ",
        ))
    if r < 0.58:
        return rng.choice((
            "วอลเล็ท", "เมมเบอร์", "Wallet", "ALL", "LINE", "LINE Pay",
            "TrueMoney Wallet", "Rabbit LINE Pay", "MEMMBER", "WALLET",
        ))
    return rng.choice((
        "ชำระด้วย", "ช่องทางชำระเงิน", "การชำระเงิน", "พร้อมเพย์", "บัตรเครดิต",
        "เงินสด", "ชำระเงิน", "Payment Method", "ช่องทาง", "รหัสชำระเงิน",
    ))


def _gen_cat3(rng: random.Random) -> str:
    """Thai tall marks, food/retail items with modifiers, branch/place names."""
    r = rng.random()
    if r < 0.24:
        return rng.choice(("ที่", "ซื้อ", "สิทธิ์", "ชิ้น", "พื้นที่", "ใช้สิทธิ์", "ซื้อครบ", "ที่จอด"))
    if r < 0.72:
        item = rng.choice((
            "ข้าวผัด", "ก๋วยเตี๋ยว", "ไก่ทอด", "ชาเขียว", "กาแฟ", "นมสด", "ขนมปัง",
            "บะหมี่", "สุกี้", "ข้าวมันไก่", "หมูกรอบ", "ไข่ต้ม", "ลาบ", "ส้มตำ",
        ))
        mod = rng.choice(("", "เย็น", "ร้อน", "พิเศษ", "จานเล็ก", "ถ้วย", "อบ", "ลดน้ำตาล"))
        return f"{item}{mod}" if mod else item
    if r < 0.88:
        return rng.choice(("สาขา", "สาขาที่", "ซอย", "ถนน", "หมู่", "ตึก", "ชั้น", "จุดรับอาหาร"))
    return rng.choice((
        "กรุงเทพ", "เชียงใหม่", "ภูเก็ต", "ขอนแก่น", "หาดใหญ่", "ระยอง",
        "สาขาสุขุมวิท", "สาขาเซ็นทรัล",
    ))


def _gen_cat4(rng: random.Random) -> str:
    """Thai/EN dates, bank slip labels, masked account patterns."""
    r = rng.random()
    if r < 0.30:
        day = rng.randint(1, 28)
        month = rng.choice(THAI_MONTHS)
        yy = rng.randint(10, 30)
        hh = rng.randint(0, 23)
        mm = rng.randint(0, 59)
        return f"{day:02d} {month} {yy:02d} {hh:02d}:{mm:02d} น."
    if r < 0.48:
        return f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/{rng.randint(2000, 2030)}"
    if r < 0.72:
        return rng.choice((
            "วันที่/เวลา", "จำนวนเงิน", "รหัสอ้างอิง", "เลขที่รายการ", "บัญชีต้นทาง",
            "บัญชีปลายทาง", "ธนาคาร", "ค่าธรรมเนียม", "เวลาโอน", "บันทึกช่วยจำ",
        ))
    return f"xxx-x-x{rng.randint(1000, 9999)}-x"


def _gen_cat5(rng: random.Random) -> str:
    """LINE MAN UI strings (old & Dec-2026) and whole-baht items."""
    r = rng.random()
    if r < 0.14:
        return "Order details"
    if r < 0.24:
        return "< Order details"
    if r < 0.34:
        return "Call restaurant"
    if r < 0.44:
        return "Low-cost delivery"
    if r < 0.54:
        return "Payment Method"
    if r < 0.66:
        return f"Order No. LMF-{rng.randint(100000, 999999)}"
    if r < 0.84:
        item = rng.choice(("ข้าวผัด", "ไก่ทอด", "ก๋วยเตี๋ยว", "ชาเขียว", "กาแฟ", "สุกี้", "ข้าวมันไก่", "ส้มตำ"))
        return f"{item} {rng.randint(20, 250)}"
    return rng.choice((
        "Order total", "Delivery fee", "Discount", "Restaurant", "Rider", "Cancel order",
        "Help", "Order history", "Chat with rider", "Confirm order",
    ))


_GENERATORS = (_gen_cat0, _gen_cat1, _gen_cat2, _gen_cat3, _gen_cat4, _gen_cat5)


def gen_string(rng: random.Random, cat: int) -> str:
    """Generate one synthetic text line for category cat (0..5)."""
    if not 0 <= cat < len(_GENERATORS):
        raise ValueError(f"cat must be 0..{len(_GENERATORS) - 1}, got {cat}")
    return _GENERATORS[cat](rng)


def plan_text_params(rng: random.Random, cat: int, txt: str) -> dict:
    """Choose font/size/scale/letter-spacing/pad for a synthetic text crop.

    Strict invariant: ls_pango > 0 only for single-token pure-ASCII text; every
    multi-word or non-ASCII string gets ls_pango == 0.
    """
    ascii_only = is_pure_ascii(txt)
    mono_prob = 0.40 if cat == 0 else (0.22 if cat == 1 else 0.0)
    if ascii_only and rng.random() < mono_prob:
        font = rng.choice(MONO_POOL)
    else:
        font = rng.choice(FONT_POOL)
    font_pt = rng.uniform(17.0, 29.0)
    if "7-Eleven" in txt:
        lo, hi = 0.78, 1.24
    elif cat == 0:
        lo, hi = 0.80, 1.24
    elif cat == 2:
        lo, hi = 0.88, 1.34
    else:
        lo, hi = 0.90, 1.32
    x_scale = rng.uniform(lo, hi)
    single_token = bool(txt) and not any(ch.isspace() for ch in txt)
    if ascii_only and single_token:
        ls_pango = rng.uniform(0.10, 2.40)
    else:
        ls_pango = 0.0
    pad = rng.randint(4, 12)
    return {
        "font": font,
        "font_pt": font_pt,
        "x_scale": x_scale,
        "ls_pango": ls_pango,
        "pad": pad,
    }


def plan_chevron_params(rng: random.Random) -> dict:
    """Plan a synthetic '<' (82%) or '>' (18%) UI chevron crop."""
    ch = "<" if rng.random() < 0.82 else ">"
    if rng.random() < 0.80:
        dst_h = rng.randint(36, 68)
        ar = rng.uniform(0.70, 1.12)
        dst_w = max(24, round(dst_h * ar))
        return {
            "char": ch,
            "text": ch,
            "mode": "drawn",
            "dst_h": dst_h,
            "ar": ar,
            "dst_w": dst_w,
            "chev_h": round(dst_h * rng.uniform(0.42, 0.62)),
            "chev_w": round(dst_w * rng.uniform(0.34, 0.54)),
            "cx": round(dst_w * rng.uniform(0.46, 0.54), 1),
            "cy": round(dst_h * rng.uniform(0.46, 0.54), 1),
            "stroke_w": round(rng.uniform(2.2, 5.2), 2),
            "cap": rng.choice((0, 1, 2)),
            "join": rng.choice((0, 1, 2)),
        }
    return {
        "char": ch,
        "text": ch,
        "mode": "font",
        "font": rng.choice(FONT_POOL),
        "font_pt": rng.uniform(26.0, 46.0),
        "x_scale": rng.uniform(0.82, 1.20),
        "pad": rng.randint(3, 10),
    }


def _load_native_libs():
    """Load Cairo/Pango/Fontconfig/GObject lazily; raises on non-Linux hosts."""
    global _NATIVE
    if _NATIVE is not None:
        return _NATIVE
    if os.name != "posix":
        raise RuntimeError(
            "PangoCairo rendering requires WSL/Linux with Cairo, Pango and fontconfig; "
            "pure-Python planning helpers are available on Windows"
        )

    def _open(*names):
        last = None
        for name in names:
            try:
                return ctypes.CDLL(name)
            except OSError as exc:
                last = exc
        raise OSError(f"cannot load native library {names[0]}: {last}")

    cairo = _open("libcairo.so.2", "libcairo.so")
    pango = _open("libpango-1.0.so.0", "libpango-1.0.so")
    pangocairo = _open("libpangocairo-1.0.so.0", "libpangocairo-1.0.so")
    fontconfig = _open("libfontconfig.so.1", "libfontconfig.so")
    gobject = _open("libgobject-2.0.so.0", "libgobject-2.0.so")

    c_void_p = ctypes.c_void_p
    c_char_p = ctypes.c_char_p
    c_int = ctypes.c_int
    c_double = ctypes.c_double
    c_int_p = ctypes.POINTER(c_int)

    cairo.cairo_image_surface_create.argtypes = [c_int, c_int, c_int]
    cairo.cairo_image_surface_create.restype = c_void_p
    cairo.cairo_create.argtypes = [c_void_p]
    cairo.cairo_create.restype = c_void_p
    cairo.cairo_destroy.argtypes = [c_void_p]
    cairo.cairo_surface_destroy.argtypes = [c_void_p]
    cairo.cairo_set_source_rgb.argtypes = [c_void_p, c_double, c_double, c_double]
    cairo.cairo_paint.argtypes = [c_void_p]
    cairo.cairo_surface_write_to_png.argtypes = [c_void_p, c_char_p]
    cairo.cairo_surface_write_to_png.restype = c_int
    cairo.cairo_save.argtypes = [c_void_p]
    cairo.cairo_restore.argtypes = [c_void_p]
    cairo.cairo_translate.argtypes = [c_void_p, c_double, c_double]
    cairo.cairo_scale.argtypes = [c_void_p, c_double, c_double]
    cairo.cairo_move_to.argtypes = [c_void_p, c_double, c_double]
    cairo.cairo_line_to.argtypes = [c_void_p, c_double, c_double]
    cairo.cairo_new_path.argtypes = [c_void_p]
    cairo.cairo_stroke.argtypes = [c_void_p]
    cairo.cairo_set_line_width.argtypes = [c_void_p, c_double]
    cairo.cairo_set_line_cap.argtypes = [c_void_p, c_int]
    cairo.cairo_set_line_join.argtypes = [c_void_p, c_int]

    pango.pango_font_description_new.restype = c_void_p
    pango.pango_font_description_free.argtypes = [c_void_p]
    pango.pango_font_description_set_family.argtypes = [c_void_p, c_char_p]
    pango.pango_font_description_set_absolute_size.argtypes = [c_void_p, c_double]
    pango.pango_font_description_set_weight.argtypes = [c_void_p, c_int]
    pango.pango_layout_set_font_description.argtypes = [c_void_p, c_void_p]
    pango.pango_layout_set_text.argtypes = [c_void_p, c_char_p, c_int]
    pango.pango_layout_get_pixel_size.argtypes = [c_void_p, c_int_p, c_int_p]
    pango.pango_layout_set_attributes.argtypes = [c_void_p, c_void_p]
    pango.pango_attr_list_new.restype = c_void_p
    pango.pango_attr_list_unref.argtypes = [c_void_p]
    pango.pango_attr_letter_spacing_new.argtypes = [c_int]
    pango.pango_attr_letter_spacing_new.restype = c_void_p
    pango.pango_attr_list_insert.argtypes = [c_void_p, c_void_p]

    pangocairo.pango_cairo_create_layout.argtypes = [c_void_p]
    pangocairo.pango_cairo_create_layout.restype = c_void_p
    pangocairo.pango_cairo_show_layout.argtypes = [c_void_p, c_void_p]

    gobject.g_object_unref.argtypes = [c_void_p]

    try:
        fontconfig.FcInit()
    except Exception:
        pass

    _NATIVE = SimpleNamespace(
        cairo=cairo,
        pango=pango,
        pangocairo=pangocairo,
        fontconfig=fontconfig,
        gobject=gobject,
    )
    return _NATIVE


def _make_layout(libs, cr, txt: str, font: str, font_pt: float, weight: int = 400, ls: float = 0.0):
    pango = libs.pango
    layout = libs.pangocairo.pango_cairo_create_layout(cr)
    try:
        fd = pango.pango_font_description_new()
        try:
            pango.pango_font_description_set_family(fd, font.encode("utf-8"))
            pango.pango_font_description_set_absolute_size(fd, float(font_pt) * PANGO_SCALE)
            pango.pango_font_description_set_weight(fd, int(weight))
            pango.pango_layout_set_font_description(layout, fd)
        finally:
            pango.pango_font_description_free(fd)
        pango.pango_layout_set_text(layout, txt.encode("utf-8"), -1)
        if ls > 0.0:
            attrs = pango.pango_attr_list_new()
            try:
                attr = pango.pango_attr_letter_spacing_new(int(round(ls * PANGO_SCALE)))
                pango.pango_attr_list_insert(attrs, attr)
                pango.pango_layout_set_attributes(layout, attrs)
            finally:
                pango.pango_attr_list_unref(attrs)
        w = ctypes.c_int(0)
        h = ctypes.c_int(0)
        pango.pango_layout_get_pixel_size(layout, ctypes.byref(w), ctypes.byref(h))
        return layout, max(1, w.value), max(1, h.value)
    except BaseException:
        libs.gobject.g_object_unref(layout)
        raise


def _measure_layout(libs, txt: str, font: str, font_pt: float, ls: float = 0.0, weight: int = 400):
    cairo = libs.cairo
    surface = cairo.cairo_image_surface_create(CAIRO_FORMAT_ARGB32, 1, 1)
    cr = None
    layout = None
    try:
        cr = cairo.cairo_create(surface)
        layout, w, h = _make_layout(libs, cr, txt, font, font_pt, weight=weight, ls=ls)
        return w, h
    finally:
        if layout:
            libs.gobject.g_object_unref(layout)
        if cr:
            cairo.cairo_destroy(cr)
        if surface:
            cairo.cairo_surface_destroy(surface)


def _new_surface_and_cr(libs, width: int, height: int, bg: tuple[float, float, float]):
    surface = libs.cairo.cairo_image_surface_create(CAIRO_FORMAT_ARGB32, int(width), int(height))
    if not surface:
        raise RuntimeError("cairo_image_surface_create failed")
    cr = None
    try:
        cr = libs.cairo.cairo_create(surface)
        if not cr:
            raise RuntimeError("cairo_create failed")
        libs.cairo.cairo_set_source_rgb(cr, *bg)
        libs.cairo.cairo_paint(cr)
    except BaseException:
        if cr:
            libs.cairo.cairo_destroy(cr)
        libs.cairo.cairo_surface_destroy(surface)
        raise
    return surface, cr


def _clamp_rgb(rgb):
    return tuple(max(0.0, min(1.0, float(c))) for c in rgb)


def render_crop(rng: random.Random, txt: str, cat: int, out_path, params: dict | None = None) -> dict:
    """Render one text crop to PNG; returns the params used (plus crop size)."""
    libs = _load_native_libs()
    p = params if params is not None else plan_text_params(rng, cat, txt)
    if " " in txt or not is_pure_ascii(txt):
        p = dict(p)
        p["ls_pango"] = 0.0
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tint = rng.uniform(0.90, 0.99)
    bg = _clamp_rgb((tint, tint * rng.uniform(0.97, 1.0), tint * rng.uniform(0.92, 1.0)))
    ink = rng.uniform(0.03, 0.22)
    ink_rgb = _clamp_rgb((ink, ink * rng.uniform(0.9, 1.05), ink * rng.uniform(0.9, 1.15)))

    cairo = libs.cairo
    surface = cr = layout = None
    try:
        lw, lh = _measure_layout(libs, txt, p["font"], p["font_pt"], ls=p["ls_pango"])
        pad = int(p.get("pad", 6))
        x_scale = float(p["x_scale"])
        cw = max(8, int(math.ceil(lw * x_scale)) + 2 * pad)
        ch = max(8, int(math.ceil(lh)) + 2 * pad)

        surface, cr = _new_surface_and_cr(libs, cw, ch, bg)
        layout, _, _ = _make_layout(libs, cr, txt, p["font"], p["font_pt"], ls=p["ls_pango"])
        cairo.cairo_set_source_rgb(cr, *ink_rgb)
        cairo.cairo_save(cr)
        cairo.cairo_translate(cr, pad, pad)
        cairo.cairo_scale(cr, x_scale, 1.0)
        cairo.cairo_move_to(cr, 0.0, 0.0)
        libs.pangocairo.pango_cairo_show_layout(cr, layout)
        cairo.cairo_restore(cr)
        status = cairo.cairo_surface_write_to_png(surface, str(out_path).encode("utf-8"))
    finally:
        if layout:
            libs.gobject.g_object_unref(layout)
        if cr:
            cairo.cairo_destroy(cr)
        if surface:
            cairo.cairo_surface_destroy(surface)
    if status != 0:
        raise RuntimeError(f"cairo PNG write failed ({status}) for {out_path.name}")
    result = dict(p)
    result["crop"] = (cw, ch)
    return result


def render_chevron_crop(rng: random.Random, spec: dict, out_path) -> dict:
    """Render one synthetic UI chevron crop ('<' or '>') to PNG."""
    libs = _load_native_libs()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tint = rng.uniform(0.94, 1.0)
    bg = (tint, tint, tint)
    ink = rng.uniform(0.18, 0.62)
    ink_rgb = (ink, ink, ink)
    cairo = libs.cairo
    ch = spec["char"]

    if spec["mode"] == "drawn":
        w = int(spec["dst_w"])
        h = int(spec["dst_h"])
        surface = cr = None
        try:
            surface, cr = _new_surface_and_cr(libs, w, h, bg)
            cairo.cairo_set_source_rgb(cr, *ink_rgb)
            cairo.cairo_set_line_width(cr, float(spec["stroke_w"]))
            cairo.cairo_set_line_cap(cr, int(spec["cap"]))
            cairo.cairo_set_line_join(cr, int(spec["join"]))
            cx, cy = float(spec["cx"]), float(spec["cy"])
            hw = float(spec["chev_w"]) / 2.0
            hh = float(spec["chev_h"]) / 2.0
            if ch == "<":
                pts = ((cx + hw, cy - hh), (cx - hw, cy), (cx + hw, cy + hh))
            else:
                pts = ((cx - hw, cy - hh), (cx + hw, cy), (cx - hw, cy + hh))
            cairo.cairo_new_path(cr)
            cairo.cairo_move_to(cr, pts[0][0], pts[0][1])
            cairo.cairo_line_to(cr, pts[1][0], pts[1][1])
            cairo.cairo_line_to(cr, pts[2][0], pts[2][1])
            cairo.cairo_stroke(cr)
            status = cairo.cairo_surface_write_to_png(surface, str(out_path).encode("utf-8"))
        finally:
            if cr:
                cairo.cairo_destroy(cr)
            if surface:
                cairo.cairo_surface_destroy(surface)
        if status != 0:
            raise RuntimeError(f"cairo PNG write failed ({status}) for {out_path.name}")
        result = dict(spec)
        result["crop"] = (w, h)
        return result

    pad = int(spec.get("pad", 6))
    x_scale = float(spec.get("x_scale", 1.0))
    surface = cr = layout = None
    try:
        lw, lh = _measure_layout(libs, ch, spec["font"], spec["font_pt"], weight=600)
        cw = max(8, int(math.ceil(lw * x_scale)) + 2 * pad)
        ch_h = max(8, int(math.ceil(lh)) + 2 * pad)
        surface, cr = _new_surface_and_cr(libs, cw, ch_h, bg)
        layout, _, _ = _make_layout(libs, cr, ch, spec["font"], spec["font_pt"], weight=600)
        cairo.cairo_set_source_rgb(cr, *ink_rgb)
        cairo.cairo_save(cr)
        cairo.cairo_translate(cr, pad, pad)
        cairo.cairo_scale(cr, x_scale, 1.0)
        cairo.cairo_move_to(cr, 0.0, 0.0)
        libs.pangocairo.pango_cairo_show_layout(cr, layout)
        cairo.cairo_restore(cr)
        status = cairo.cairo_surface_write_to_png(surface, str(out_path).encode("utf-8"))
    finally:
        if layout:
            libs.gobject.g_object_unref(layout)
        if cr:
            cairo.cairo_destroy(cr)
        if surface:
            cairo.cairo_surface_destroy(surface)
    if status != 0:
        raise RuntimeError(f"cairo PNG write failed ({status}) for {out_path.name}")
    result = dict(spec)
    result["crop"] = (cw, ch_h)
    return result


def _load_valid_chars(dict_path: Path) -> set[str]:
    chars = {line for line in Path(dict_path).read_text(encoding="utf-8").splitlines() if line}
    chars.add(" ")
    return chars


def _filter_valid_chars(txt: str, valid_chars) -> str:
    if not valid_chars:
        return txt
    filtered = "".join(ch for ch in txt if ch in valid_chars)
    if filtered:
        return filtered
    fallback = sorted(ch for ch in valid_chars if ch != " ")
    return fallback[0] if fallback else ""


def _init_worker(valid_chars):
    global _VALID_CHARS
    _VALID_CHARS = frozenset(valid_chars) if valid_chars else None


def _render_task(task):
    kind, path, seed = task
    rng = random.Random(seed)
    if kind == "text":
        cat = rng.choices(range(len(_GENERATORS)), weights=CAT_WEIGHTS, k=1)[0]
        txt = _filter_valid_chars(gen_string(rng, cat), _VALID_CHARS)
        render_crop(rng, txt, cat, path)
        return txt
    spec = plan_chevron_params(rng)
    render_chevron_crop(rng, spec, path)
    return spec["char"]


def _run_tasks(tasks, workers: int, list_path: Path, base_dir: Path, valid_chars=None) -> list[str]:
    global _VALID_CHARS
    _VALID_CHARS = frozenset(valid_chars) if valid_chars else None
    if workers <= 1 or len(tasks) <= 1:
        labels = [_render_task(task) for task in tasks]
    else:
        import multiprocessing as mp

        chunksize = max(1, len(tasks) // (workers * 8))
        chars = sorted(_VALID_CHARS) if _VALID_CHARS else []
        with mp.Pool(processes=workers, initializer=_init_worker, initargs=(chars,)) as pool:
            labels = pool.map(_render_task, tasks, chunksize=chunksize)
    with open(list_path, "w", encoding="utf-8", newline="\n") as f:
        for task, label in zip(tasks, labels):
            rel = Path(task[1]).relative_to(base_dir).as_posix()
            f.write(f"{rel}\t{label}\n")
    return labels


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Synthetic Thai+English OCR line-crop generator (Synth V4.2)")
    parser.add_argument("--out", default=".tmp/paddle_rec_ft/synth_data_v4_2")
    parser.add_argument("--train", type=int, default=21000)
    parser.add_argument("--val", type=int, default=1550)
    parser.add_argument("--chev-train", type=int, default=500)
    parser.add_argument("--chev-val", type=int, default=40)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261242)
    parser.add_argument("--dict", default="bin/PaddleOCR-src/ppocr/utils/dict/ppocrv5_th_dict.txt")
    args = parser.parse_args(argv)

    if args.workers < 1:
        parser.error("--workers must be >= 1")
    for name in ("train", "val", "chev_train", "chev_val"):
        if getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be >= 0")

    out = Path(args.out)
    (out / "train").mkdir(parents=True, exist_ok=True)
    (out / "val").mkdir(parents=True, exist_ok=True)
    master = random.Random(args.seed)

    def next_seed() -> int:
        return master.randrange(0, 1 << 62)

    train_tasks = [("text", str(out / "train" / f"t_{i:06d}.png"), next_seed()) for i in range(args.train)]
    train_tasks += [("chev", str(out / "train" / f"tc_{i:05d}.png"), next_seed()) for i in range(args.chev_train)]
    val_tasks = [("text", str(out / "val" / f"v_{i:06d}.png"), next_seed()) for i in range(args.val)]
    val_tasks += [("chev", str(out / "val" / f"vc_{i:05d}.png"), next_seed()) for i in range(args.chev_val)]

    dict_path = Path(args.dict)
    valid_chars = _load_valid_chars(dict_path) if dict_path.is_file() else None

    t0 = time.time()
    train_labels = _run_tasks(
        train_tasks, args.workers, out / "train_list.txt", out, valid_chars=valid_chars
    )
    val_labels = _run_tasks(
        val_tasks, args.workers, out / "val_list.txt", out, valid_chars=valid_chars
    )

    if valid_chars is not None:
        text_labels = [
            label
            for task, label in (*zip(train_tasks, train_labels), *zip(val_tasks, val_labels))
            if task[0] == "text"
        ]
        used = {ch for label in text_labels for ch in label}
        missing = used - valid_chars
        print(f"dict coverage: used_chars={len(used)} missing_chars={len(missing)}")
        if missing:
            raise RuntimeError(f"dict coverage check failed: missing_chars={len(missing)}")
    else:
        print(f"dict coverage: dict file not found ({dict_path})")
    print(
        f"written train={len(train_labels)} val={len(val_labels)} "
        f"dir={out} secs={time.time() - t0:.1f}"
    )


if __name__ == "__main__":
    main()
