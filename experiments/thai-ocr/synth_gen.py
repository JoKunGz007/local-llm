"""Strictly synthetic Thai+English receipt/slip/delivery OCR line-crop generator (Synth V4.2).

Every string is invented from templates and random numbers; no real receipts, values,
amounts, dates or IDs are referenced. The recipe matches the V4.2 reference generator
that produced the D-037 checkpoint (`.tmp/paddle_rec_ft/_ref_gen_synth_v4_2.py`).
Rendering uses PangoCairo through ctypes under WSL/Linux. Native libraries are loaded
lazily by _load_native_libs() only when a render function runs, so importing the
pure-Python planning helpers works on Windows.

Usage (WSL, from the repo root):
  python3 experiments/thai-ocr/synth_gen.py --out .tmp/paddle_rec_ft/synth_data_v4_2
"""
from __future__ import annotations

import argparse
import ctypes
import os
import random
import time
from pathlib import Path
from types import SimpleNamespace

CAIRO_FORMAT_ARGB32 = 0
CAIRO_LINE_CAP_BUTT = 0
CAIRO_LINE_CAP_ROUND = 1
CAIRO_LINE_CAP_SQUARE = 2
CAIRO_LINE_JOIN_MITER = 0
CAIRO_LINE_JOIN_ROUND = 1

FONTS = [
    ("Noto Sans Thai", 4),
    ("Noto Sans Thai Medium", 2),
    ("Sarabun", 3),
    ("Sarabun Medium", 2),
    ("Sarabun SemiBold", 2),
    ("IBM Plex Sans Thai", 4),
    ("IBM Plex Sans Thai Medium", 2),
    ("Prompt", 3),
    ("Prompt Medium", 2),
    ("Kanit", 3),
    ("Kanit Light", 1),
    ("Chakra Petch", 2),
    ("Mitr", 2),
    ("Krub", 2),
    ("Leelawadee UI", 3),
    ("Leelawadee UI Bold", 2),
    ("Tahoma", 3),
    ("Tahoma Bold", 1),
]
FONT_POOL = [f for f, w in FONTS for _ in range(w)]

MONO_FONTS = [
    ("Consolas", 3),
    ("Courier New", 3),
    ("Courier New Bold", 2),
    ("DejaVu Sans Mono", 3),
    ("Ubuntu Mono", 2),
]
MONO_POOL = [f for f, w in MONO_FONTS for _ in range(w)]

CAT_WEIGHTS = (22, 20, 22, 13, 16, 10)
CAT_POOL = [c for c, w in enumerate(CAT_WEIGHTS) for _ in range(w)]

THAI_MONTHS = ["ม.ค.", "ก.พ.", "มี.ค.", "เม.ย.", "พ.ค.", "มิ.ย.", "ก.ค.", "ส.ค.", "ก.ย.", "ต.ค.", "พ.ย.", "ธ.ค."]
ENG_MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]

THAI_ITEMS = [
    "น้ำดื่ม", "น้ำแข็ง", "น้ำแร่", "น้ำอัดลม", "น้ำส้มคั้น", "น้ำมะพร้าว", "น้ำเต้าหู้",
    "กาแฟเย็น", "อเมริกาโน่", "ลาเต้เย็น", "คาปูชิโน่", "ชาเขียว", "ชาไทย", "ชานมไข่มุก",
    "นมสด", "นมจืด", "นมเปรี้ยว", "โยเกิร์ต", "นมถั่วเหลือง", "ช็อกโกแลต", "โกโก้เย็น",
    "ขนมปัง", "ขนมปังปิ้ง", "แซนด์วิช", "เบอร์เกอร์", "ฮอทดอก", "ครัวซองต์", "เค้กกล้วยหอม",
    "ซาลาเปาหมูสับ", "ขนมจีบกุ้ง", "ไส้กรอกชีส", "ไส้กรอกรมควัน", "ลูกชิ้นปิ้ง", "หมูปิ้ง",
    "ข้าวผัดกุ้ง", "ข้าวผัดหมู", "ข้าวกะเพราไก่", "ข้าวไข่เจียว", "ข้าวเหนียวหมูย่าง",
    "ข้าวต้มปลา", "โจ๊กหมู", "ก๋วยเตี๋ยวเนื้อ", "บะหมี่เกี๊ยว", "ผัดไทยกุ้งสด", "ส้มตำไทย",
    "ไก่ทอดกรอบ", "ปีกไก่ทอด", "นักเก็ตไก่", "สลัดผัก", "ผลไม้รวม", "มะม่วงน้ำดอกไม้",
    "มันฝรั่งทอด", "สาหร่ายอบกรอบ", "ถั่วลิสงอบ", "เมล็ดทานตะวัน", "บิสกิต", "เวเฟอร์",
    "ลูกอมมิ้นท์", "หมากฝรั่ง", "เยลลี่ผลไม้", "ไอศกรีมวานิลลา", "บะหมี่กึ่งสำเร็จรูป",
    "ปลากระป๋อง", "ไข่ไก่สด", "ไข่ต้มยางมะตูม", "เต้าหู้ไข่", "ซอสปรุงรส", "น้ำปลาแท้",
    "กระดาษทิชชู่", "ทิชชู่เปียก", "สบู่เหลว", "ยาสีฟัน", "แปรงสีฟัน", "แชมพูสระผม",
    "ผงซักฟอก", "น้ำยาล้างจาน", "ถุงพลาสติก", "ถุงผ้า", "หน้ากากอนามัย", "แอลกอฮอล์เจล",
    "แบตเตอรี่", "สายชาร์จ", "ปากกาลูกลื่น", "สมุดบันทึก", "ร่มพับ", "เสื้อกันฝน",
]
THAI_MODS = [
    "เล็ก", "กลาง", "ใหญ่", "พิเศษ", "ธรรมดา", "เย็น", "ร้อน", "ปั่น", "หวานน้อย", "ไม่หวาน",
    "เผ็ดน้อย", "ไม่เผ็ด", "เพิ่มไข่ดาว", "เพิ่มชีส", "รสเผ็ด", "รสดั้งเดิม", "รสชีส",
    "สูตรไม่มีน้ำตาล", "แพ็คคู่", "กล่องละ", "ขวดเล็ก", "กระป๋อง", "ซองเล็ก", "พรีเมี่ยม",
]
THAI_PLACES = [
    "สุขุมวิท", "พระราม", "ลาดพร้าว", "รัชดา", "พหลโยธิน", "สีลม", "สาทร", "อโศก",
    "บางนา", "รังสิต", "ปทุมวัน", "พญาไท", "จตุจักร", "ห้วยขวาง", "บางกะปิ", "ดอนเมือง",
    "ตลาดนัด", "ซอย", "ถนน", "หมู่บ้าน", "อาคาร", "เซ็นเตอร์", "มาร์เก็ต", "พลาซ่า",
    "สเตชั่น", "ปาร์ค", "วิลล่า", "ทาวเวอร์", "คาเฟ่", "เบเกอรี่", "คอฟฟี่", "คิทเช่น",
]
ENG_WORDS_N = [
    "7-Eleven", "Seven-Eleven", "Eleven", "Coupon", "Chicken", "Green", "Lemon", "Melon",
    "Bacon", "Ramen", "Salmon", "Onion", "Bean", "Bun", "Can", "Plan", "Scan", "Sign",
    "Login", "Main", "Clean", "Open", "Discount", "Payment", "Transaction", "Transfer",
    "Reference", "Account", "Balance", "Delivery", "Kitchen", "Station", "Garden", "Modern",
    "Option", "Promotion", "Version", "Member", "Point", "Bonus", "Combo", "Promo",
    "Order", "Booking", "Menu", "Total", "Subtotal", "Receipt", "Invoice", "Change",
    "Cash", "Wallet", "TrueMoney", "PromptPay", "Mastercard", "Visa", "LINE MAN", "CP ALL",
    "ALL Member", "VAT INCLUDED", "E-Coupon", "M-Stamp", "ShopeePay", "LINE Pay", "Alipay",
    "WeChat Pay", "Credit Card", "Debit Card", "Credit/Debit", "QR PromptPay", "K PLUS",
    "SCB EASY", "Krungthai NEXT", "7-App", "7App", "ZERO", "MONO", "CHOCO", "COCOA",
    "NOODLE", "ORANGE", "COFFEE", "DONUT", "PORK", "CORN", "CORNER", "STORE", "SHOP",
]
PAYMENT_PHRASES = [
    "เงินสด", "ทรูมันนี่", "ทรูมันนี่ วอลเล็ท", "ทรูมันนี่วอลเล็ท", "ทรูวอลเล็ท",
    "ทรูวอลเล็ท7App", "ทรูมันนี่วอลเล็ท7App", "ทรูวอลเล็ท 7App", "ทรูวอลเล็ท7-App",
    "พร้อมเพย์", "คิวอาร์ พร้อมเพย์", "คิวอาร์พร้อมเพย์", "พร้อมเพย์7App", "พร้อมเพย์QR",
    "บัตรเครดิต", "บัตรเดบิต", "บัตรเครดิต/เดบิต", "บัตรเครดิตVISA", "บัตรเดบิตVISA",
    "บัตรสมาชิก", "ออลล์ เมมเบอร์", "ออลล์เมมเบอร์", "ออลล์เมมเบอร์7App", "เมมเบอร์7App",
    "ชำระด้วย", "ชำระเงิน", "ยอดชำระ", "รับเงิน", "เงินทอน", "ส่วนลด", "ส่วนลดท้ายบิล",
    "ส่วนลดสมาชิก", "ส่วนลดโปรโมชั่น", "คูปองส่วนลด", "คูปองเงินสด", "คูปอง7App", "คูปอง 7-App",
    "รวมเงิน", "ยอดรวม", "ยอดสุทธิ", "สุทธิ", "ราคารวม", "จำนวนชิ้น", "รายการสินค้า",
    "ภาษีมูลค่าเพิ่ม", "ใบเสร็จรับเงิน", "ใบกำกับภาษีอย่างย่อ", "ใบเสร็จรับเงิน/ใบกำกับภาษี",
    "เลขที่ใบเสร็จ", "เลขที่ใบเสร็จ:", "สาขา", "สาขา:", "รหัสร้าน:", "รหัสสาขา",
    "TrueMoney", "TrueMoney Wallet", "TrueMoney-Wallet", "QR PromptPay", "PromptPay",
    "Credit Card", "Debit Card", "Credit/Debit", "Cash", "ALL Member", "M-Stamp",
    "E-Coupon", "ShopeePay", "LINE Pay", "Rabbit LINE Pay", "VISA", "Mastercard",
    "ชำระ TrueMoney", "ทรูมันนี่ Wallet", "ทรูวอลเล็ท Wallet", "QR พร้อมเพย์", "ชำระพร้อมเพย์",
    "ชำระเงินสด", "ส่วนลด ALL Member", "Pay by TrueMoney", "Pay by PromptPay", "Pay by Cash",
    "Pay by Card", "Pay by LINE Pay", "Pay by K PLUS", "7-Eleven", "7-Eleven สาขา",
    "วอลเล็ท", "เซเว่น", "เซเว่นอีเลฟเว่น", "เครดิต/เดบิต", "เงินสด/โอน",
]
BANK_SLIP_LABELS = [
    "จำนวนเงิน", "จำนวน:", "ค่าธรรมเนียม", "ค่าธรรมเนียม:", "วันที่ทำรายการ",
    "วันที่/เวลา", "วัน/เวลา", "วันที่/เวลาทำรายการ", "วัน/เวลาทำรายการ", "เวลาทำรายการ",
    "วันที่ / เวลา", "วัน / เวลา", "เข้า/ออก", "รับ/จ่าย", "โอน/ชำระ", "เครดิต/เดบิต",
    "รหัสอ้างอิง", "เลขที่รายการ:", "ไปยัง", "จาก", "บันทึกช่วยจำ", "บันทึกช่วยจำ:",
    "โอนเงินสำเร็จ", "ทำรายการสำเร็จ", "รายการสำเร็จ", "ชำระเงินสำเร็จ", "จ่ายบิลสำเร็จ",
    "ยอดเงินคงเหลือ", "เงินเข้า", "เงินออก", "ถอนเงิน", "โอนเงิน", "ชำระค่าสินค้า",
    "บัญชีออมทรัพย์", "หมายเลขพร้อมเพย์", "ชื่อบัญชี", "เลขที่บัญชี", "บัญชี/บัตร",
    "ช่องทาง/สาขา", "รายละเอียด/หมายเหตุ", "ยอดเงินเข้าบัญชี", "ยอดเงินออกจากบัญชี",
]
THAI_SARA_E_CONTRAST = [
    "วอลเล็ท", "ทรูวอลเล็ท", "ทรูวอลเล็ท7App", "ทรูมันนี่วอลเล็ท", "ทรูมันนี่วอลเล็ท7App",
    "เมมเบอร์", "ออลล์เมมเบอร์", "เซเว่น", "เครดิต", "เดบิต", "เงินสด", "ใบเสร็จ",
    "เลขที่ใบเสร็จ", "เสร็จสิ้น", "เครื่องดื่ม", "เบเกอรี่", "เพิ่มเติม", "เริ่มต้น",
    "เวลา", "วันที่/เวลา", "วัน/เวลา", "เพย์", "พร้อมเพย์", "เลมอน", "เมลอน", "เนยสด",
    "เค้ก", "เจลลี่", "เชอร์รี่", "เมนู", "เส้นเล็ก", "เย็นตาโฟ", "เทริยากิ", "เดลิเวอรี่",
    "Wallet", "Eleven", "ALL", "LINE", "Total", "Subtotal", "Small", "Large", "Label",
    "7App", "7-App", "7-Eleven", "ALL Member", "CP ALL", "LINE MAN", "LINE Pay",
]
THAI_UU_VS_U_CONTRAST = [
    "ทรู", "ทรูวอลเล็ท", "ทรูมันนี่", "ทรูวอลเล็ท7App", "ทรูมันนี่วอลเล็ท", "ทรูมันนี่วอลเล็ท7App",
    "คูปอง", "คูปองส่วนลด", "คูปองเงินสด", "คูปอง7App", "มูลค่า", "ภาษีมูลค่าเพิ่ม",
    "หมูสับ", "หมูย่าง", "หมูกรอบ", "ลูกชิ้น", "ลูกอม", "เต้าหู้", "แพ็คคู่", "สูตรไม่มีน้ำตาล",
    "ลูกค้า", "ข้อมูล", "รูปแบบ", "ผู้ซื้อ", "ผู้ขาย", "ผู้รับเงิน", "ตู้เย็น", "ดูใบกำกับ",
    "สุทธิ", "ยอดสุทธิ", "ถุงพลาสติก", "ถุงผ้า", "กุ้งสด", "ปรุงรส", "ทุกวัน", "ทุกคน",
    "สุขุมวิท", "ปทุมวัน", "จตุจักร", "จุฬา", "ชุดสุดคุ้ม", "สุดคุ้ม", "จุดรับสินค้า",
    "รุ่นใหม่", "อุ่นร้อน", "ตุ๋น", "นุ่ม", "ชุ่มฉ่ำ", "ตุลาคม", "กุมภาพันธ์",
]
THAI_TALL_MARKS = [
    "ที่หนึ่ง", "ที่เป็น", "ที่อยู่", "พื้นที่", "วันที่", "เลขที่", "เลขที่ใบเสร็จ",
    "ซื้อสินค้า", "สิทธิ์พิเศษ", "ฟรีค่าส่ง", "มีส่วนลด", "ผู้ซื้อ", "ผู้ขาย", "ผู้รับเงิน",
    "ชื่อร้านค้า", "ตั้งค่า", "ทั้งหมด", "ทั้งสิ้น", "ชิ้นละ", "ขึ้นไป", "เริ่มต้น", "เพิ่มเติม",
    "เสร็จสิ้น", "สำเร็จรูป", "เครื่องดื่ม", "เบเกอรี่", "โปรโมชั่น", "คูปองสิทธิ์",
    "มื้อเที่ยง", "มื้อเย็น", "ปิ้งย่าง", "ต้มยำกุ้ง", "เนื้อย่าง", "หมูกรอบ", "ไข่เป็ด",
    "น้ำจิ้มสุกี้", "น้ำผึ้งมะนาว", "ผัดซีอิ๊ว", "ราดหน้าหมู", "แกงเขียวหวาน", "พะแนงไก่",
]


def is_pure_ascii(s: str) -> bool:
    """True when every character of s is ASCII."""
    return all(ord(c) < 128 for c in s)


def fmt_money(rng: random.Random, zero_bias: float = 0.0) -> str:
    """Return a synthetic money string; '0.00' with probability zero_bias."""
    if rng.random() < zero_bias:
        return "0.00"
    r = rng.random()
    if r < 0.25:
        v = rng.choice([0, 1, 2, 5, 7, 9, 10, 12, 15, 18, 20, 25, 29, 30, 35, 39, 40, 45, 49, 50, 55, 59, 60, 65, 69, 75, 79, 85, 89, 95, 99])
        c = rng.choice([0, 0, 0, 0, 25, 50, 75])
        return f"{v}.{c:02d}"
    elif r < 0.70:
        v = rng.randint(1, 999)
        c = rng.choice([0, 0, 0, 25, 50, 75, rng.randint(0, 99)])
        return f"{v}.{c:02d}"
    else:
        v = rng.randint(1000, 25000)
        c = rng.choice([0, 0, 25, 50, rng.randint(0, 99)])
        return f"{v:,}.{c:02d}" if rng.random() < 0.8 else f"{v}.{c:02d}"


def gen_string(rng: random.Random, cat: int) -> str:
    """Generate one synthetic text line for category cat (0..5), matching V4.2."""
    if cat == 0:
        sub = rng.random()
        if sub < 0.30:
            suf = rng.choice(["N", "N", "N", "N", "B", "M", "V", "T", "E", ""])
            return f"0.00{suf}"
        elif sub < 0.52:
            amt = fmt_money(rng, zero_bias=0.35)
            suf = rng.choice(["N", "N", "N", "", "", "B", " บาท"])
            sign = rng.choice(["", "", "", "-"])
            return f"{sign}{amt}{suf}"
        elif sub < 0.66:
            q = rng.randint(1, 9)
            unit = fmt_money(rng, zero_bias=0.25)
            tot = fmt_money(rng, zero_bias=0.35)
            suf = rng.choice(["N", "N", ""])
            if rng.random() < 0.5:
                return f"{q} @ {unit} {tot}{suf}"
            return f"{q}  {tot}{suf}"
        elif sub < 0.80:
            amt = fmt_money(rng, zero_bias=0.25)
            return rng.choice([f"฿ {amt}", f"฿{amt}", f"-฿ {amt}", f"- {amt}", f"+{amt}", f"THB {amt}"])
        elif sub < 0.90:
            n = rng.randint(4, 12)
            zeros = rng.randint(1, min(6, n - 1))
            rest = "".join(str(rng.randint(0, 9)) for _ in range(n - zeros))
            return ("0" * zeros) + rest
        else:
            w = rng.choice(["OPEN", "ORDER", "PROMO", "COUPON", "COMBO", "ZERO", "BONUS", "NOODLE", "CHOCO", "COCOA", "MONO", "OPTION", "POINT", "ONLINE"])
            if rng.random() < 0.5:
                return f"{w} {fmt_money(rng, zero_bias=0.4)}N"
            return w

    elif cat == 1:
        sub = rng.random()
        if sub < 0.46:
            # V4.2: boosted 7-Eleven header share (52% standalone "7-Eleven" matching real box)
            br = f"{rng.randint(0, 99999):05d}"
            if rng.random() < 0.52:
                return "7-Eleven"
            return rng.choice([
                "สาขา 7-Eleven",
                f"7-Eleven {br}",
                f"7-Eleven สาขา {br}",
                f"7-Eleven สาขา{rng.choice(THAI_PLACES)}",
                f"7-Eleven ({br})",
                "Seven-Eleven",
            ])
        elif sub < 0.62:
            d10 = "".join(str(rng.randint(0, 9)) for _ in range(rng.randint(6, 10)))
            return rng.choice([
                f"TID#{d10}",
                f"R#{d10}",
                f"E{d10}{rng.randint(100,999)}",
                f"POS#{rng.randint(1,19):02d}",
                f"TAX#0107542{rng.randint(100000,999999)}",
                f"B/N {rng.randint(10000,99999)}",
                f"INV#{rng.randint(100000,999999)}",
                f"VAT {rng.choice(['7%', 'INCLUDED'])}",
                f"CP ALL {rng.randint(1000,9999)}",
            ])
        elif sub < 0.82:
            ew = rng.choice(ENG_WORDS_N)
            if rng.random() < 0.50:
                return ew
            elif rng.random() < 0.75:
                return f"{ew} {rng.choice(THAI_TALL_MARKS)}"
            else:
                return f"{ew} {rng.randint(1,999)}"
        else:
            tw = rng.choice(["ท่าน", "ทัน", "ทำ", "ทุก", "ทอง", "ท้าย", "ทาง", "ไทย", "ทรู", "ทอน", "ที่", "เท่า", "เท", "ทรูมันนี่", "วอลเล็ท"])
            ew = rng.choice(["7-Eleven", "Seven", "Eleven", "Green", "Coupon", "Lemon", "Open", "Main", "Scan", "Plan", "7App"])
            return rng.choice([f"{tw} {ew}", f"{ew} {tw}", f"{tw}7App", f"{tw}{rng.choice(THAI_MODS)}"])

    elif cat == 2:
        sub = rng.random()
        if sub < 0.12:
            q = rng.randint(1, 25)
            amt = fmt_money(rng, zero_bias=0.05)
            return rng.choice([
                f"ยอดสุทธิ {q} ชิ้น",
                f"ยอดสุทธิ {q} ชิ้น {amt}",
                f"ยอดสุทธิ {q} ชิ้น",
                f"ยอดสุทธิ {amt}",
                f"ยอดรวม {amt}",
                f"รวม {q} ชิ้น",
                f"รวม {q} ชิ้น {amt}",
                f"จำนวน {q} ชิ้น",
                f"ส่วนลด -{amt}",
                f"ส่วนลดท้ายบิล -{amt}",
            ])
        elif sub < 0.40:
            w = rng.choice(THAI_UU_VS_U_CONTRAST)
            r = rng.random()
            if r < 0.45:
                return w
            elif r < 0.75:
                return f"{w} {fmt_money(rng, zero_bias=0.10)}"
            return f"{w}{rng.choice(['7App', ' 7App', ' ' + rng.choice(THAI_UU_VS_U_CONTRAST)])}"
        elif sub < 0.66:
            w = rng.choice(THAI_SARA_E_CONTRAST)
            r = rng.random()
            if r < 0.45:
                return w
            elif r < 0.78:
                return f"{w}{rng.choice(['7App', '7-App', ' ALL', ' Wallet', ' ' + fmt_money(rng)])}"
            return f"{w} {rng.choice(THAI_SARA_E_CONTRAST)}"
        else:
            p = rng.choice(PAYMENT_PHRASES)
            r = rng.random()
            if r < 0.45:
                return p
            elif r < 0.75:
                amt = fmt_money(rng, zero_bias=0.15)
                sign = "-" if "ส่วนลด" in p or "คูปอง" in p else ""
                return f"{p} {sign}{amt}"
            else:
                q = rng.randint(1, 25)
                return rng.choice([f"{p} {q} ชิ้น", f"รวม {q} ชิ้น", f"{p} {q}", f"{p}: {fmt_money(rng)}"])

    elif cat == 3:
        sub = rng.random()
        if sub < 0.30:
            w1 = rng.choice(THAI_TALL_MARKS)
            w2 = rng.choice(THAI_ITEMS + THAI_MODS)
            return rng.choice([w1, f"{w1} {w2}", f"{w1}{rng.choice(['', ':', ' '])}{rng.randint(10, 9999)}"])
        elif sub < 0.65:
            item = rng.choice(THAI_ITEMS)
            mod = rng.choice(THAI_MODS) if rng.random() < 0.5 else ""
            base = f"{item}{mod}" if rng.random() < 0.6 else f"{item} {mod}".strip()
            if rng.random() < 0.55:
                q = rng.randint(1, 5)
                amt = fmt_money(rng, zero_bias=0.25)
                suf = rng.choice(["N", "", ""])
                cand = f"{q} {base} {amt}{suf}"
                return cand if len(cand) <= 25 else f"{q} {item} {amt}{suf}"
            return base
        else:
            p1 = rng.choice(THAI_PLACES)
            p2 = rng.choice(THAI_PLACES)
            num = rng.randint(1, 999)
            return rng.choice([
                f"สาขา{p1} {num}",
                f"ร้าน{rng.choice(THAI_ITEMS)} {p1}",
                f"{p1} {p2}",
                f"ซอย{p1} {num}",
            ])

    elif cat == 4:
        sub = rng.random()
        d = rng.randint(1, 28)
        m = rng.choice(THAI_MONTHS)
        em = rng.choice(ENG_MONTHS)
        yy = rng.choice([67, 68, 69, 70])
        yyyy = 2500 + yy
        hh = rng.randint(0, 23)
        mm = rng.randint(0, 59)
        if sub < 0.30:
            return rng.choice([
                f"{d} {m} {yy} {hh:02d}:{mm:02d} น.",
                f"{d:02d} {m} {yyyy} - {hh:02d}:{mm:02d}",
                f"{d} {m} {yyyy} {hh:02d}:{mm:02d}",
                f"{d:02d}/{rng.randint(1,12):02d}/{yy} {hh:02d}:{mm:02d}",
                f"{d:02d}/{rng.randint(1,12):02d}/{yyyy}",
                f"{d:02d} {em} {rng.choice([24,25,26])} {hh:02d}:{mm:02d}",
                f"{d:02d} {em} {rng.choice([25,26])}, {hh:02d}:{mm:02d}",
            ])
        elif sub < 0.65:
            lbl = rng.choice(BANK_SLIP_LABELS)
            r2 = rng.random()
            if r2 < 0.45:
                return lbl
            elif r2 < 0.75 and ("วัน" in lbl or "เวลา" in lbl):
                return rng.choice([
                    f"{lbl} {d:02d}/{rng.randint(1,12):02d}/{yyyy} {hh:02d}:{mm:02d}",
                    f"{lbl} {d:02d}/{rng.randint(1,12):02d}/{yy} {hh:02d}:{mm:02d}",
                    f"{lbl} {d} {m} {yy} {hh:02d}:{mm:02d}",
                ])
            return f"{lbl} {fmt_money(rng)} บาท"
        else:
            d4 = f"{rng.randint(0, 9999):04d}"
            return rng.choice([
                f"xxx-x-x{d4}-x",
                f"x-{d4}",
                f"xxx-{d4}-x",
                f"*{d4}",
                f"0{rng.randint(6,9)}{rng.randint(10,99)}-xxx-{d4}",
                f"{fmt_money(rng)} บาท",
            ])

    else:
        if not 0 <= cat <= 5:
            raise ValueError(f"cat must be 0..5, got {cat}")
        sub = rng.random()
        d = rng.randint(1, 28)
        em = rng.choice(ENG_MONTHS)
        hh = rng.randint(0, 23)
        mm = rng.randint(0, 59)
        if sub < 0.55:
            p1 = rng.randint(40, 350)
            p2 = p1 + rng.randint(10, 60)
            return rng.choice([
                "LINE MAN", "Menu", "Order summary", "Order details", "< Order details", "> Order details",
                "Call restaurant", "Low-cost delivery", "Payment Method", "Reorder", "Booking ID",
                "Delivery fee", "Small order fee", "Service fee", "Subtotal", "Total",
                "Discount", "Coupon", "Completed", "Delivered", "Order again",
                "Payment Method K PLUS", "Payment Method SCB EASY", "Payment Method TrueMoney",
                f"{d} {em} {rng.choice([25,26])}, {hh:02d}:{mm:02d}",
                f"Order No. LMF-26{rng.randint(1,12):02d}{d:02d}-{rng.randint(100000, 999999)}",
                f"LM-{rng.randint(100000000, 999999999)}",
                f"{rng.randint(1,5)}x {rng.choice(THAI_ITEMS)}",
                f"{rng.randint(1,5)} {rng.choice(THAI_ITEMS)} ฿{p1}",
                f"{rng.randint(1,3)} {rng.choice(THAI_ITEMS)} ฿{p2} ฿{p1}",
            ])
        else:
            lbl = rng.choice(["Food", "Delivery fee", "Low-cost delivery", "Discount", "Coupon", "Total", "Pay by PromptPay", "Pay by Cash"])
            sign = "-" if lbl in ("Discount", "Coupon") else ""
            return f"{lbl} {sign}฿{fmt_money(rng)}" if rng.random() < 0.5 else f"{lbl} {sign}{fmt_money(rng)}"


def pick_colors(rng: random.Random) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Pick (fg, bg) RGB colors: 72% light neutral, 12% tinted, 8% colored, 8% dark."""
    r = rng.random()
    if r < 0.72:
        b = rng.randint(238, 255)
        bg = (b, b, max(230, b - rng.randint(0, 6)))
        f = rng.randint(0, 75)
        return (f, f, f), bg
    elif r < 0.84:
        bg = rng.choice([
            (235, 245, 238), (234, 242, 252), (242, 244, 247), (252, 248, 234), (246, 240, 250),
        ])
        f = rng.randint(15, 70)
        return (f, f, f), bg
    elif r < 0.92:
        bg = (rng.randint(242, 255), rng.randint(242, 255), rng.randint(242, 255))
        fg = rng.choice([
            (15, 130, 65), (195, 35, 35), (25, 90, 180), (78, 42, 132), (80, 80, 85),
        ])
        return fg, bg
    else:
        b = rng.randint(18, 45)
        bg = (b, b, b + rng.randint(0, 6))
        f = rng.randint(220, 255)
        return (f, f, f), bg


def plan_text_params(rng: random.Random, cat: int, txt: str) -> dict:
    """Choose font/size/scale/letter-spacing/pad/colors for a synthetic text crop.

    Strict invariant: ls_pango > 0 only for single-token pure-ASCII text in cat 0/1
    (or the standalone 7-Eleven header); every multi-word, non-ASCII or cat >= 2
    string gets ls_pango == 0.
    """
    ascii_only = is_pure_ascii(txt)
    single_token = " " not in txt
    if cat == 0 and ascii_only and rng.random() < 0.40:
        font = rng.choice(MONO_POOL)
    elif cat == 1 and ascii_only and rng.random() < 0.22:
        font = rng.choice(MONO_POOL)
    else:
        font = rng.choice(FONT_POOL)

    font_pt = rng.randint(17, 29)
    ls_pango = 0
    if cat == 0:
        x_scale = rng.uniform(0.80, 1.24)
        if ascii_only and single_token and rng.random() < 0.65:
            ls_pango = int(rng.uniform(0, 2600))
        pad = (rng.randint(2, 6), rng.randint(1, 4), rng.randint(1, 5), rng.randint(1, 5))
    elif cat == 1:
        if txt == "7-Eleven":
            # Match real 7-Eleven standalone box ar 3.17..3.54
            x_scale = rng.uniform(0.78, 1.24)
            if rng.random() < 0.25:
                ls_pango = int(rng.uniform(0, 1400))
        else:
            x_scale = rng.uniform(0.90, 1.30)
            if ascii_only and single_token and rng.random() < 0.35:
                ls_pango = int(rng.uniform(0, 1800))
        pad = (rng.randint(2, 6), rng.randint(1, 4), rng.randint(1, 5), rng.randint(1, 5))
    elif cat == 2:
        x_scale = rng.uniform(0.88, 1.34)
        pad = (rng.randint(2, 6), rng.randint(0, 4), rng.randint(1, 5), rng.randint(1, 5))
    else:
        x_scale = rng.uniform(0.92, 1.32)
        pad = (rng.randint(2, 6), rng.randint(1, 4), rng.randint(1, 5), rng.randint(1, 5))

    fg, bg = pick_colors(rng)
    return {
        "font": font,
        "font_pt": font_pt,
        "x_scale": x_scale,
        "ls_pango": ls_pango,
        "pad": pad,
        "fg": fg,
        "bg": bg,
    }


def plan_chevron_params(rng: random.Random) -> dict:
    """Plan a synthetic '<' (82%) or '>' (18%) UI chevron crop (drawn 80%, font 20%)."""
    direction = "<" if rng.random() < 0.82 else ">"
    fg, bg = pick_colors(rng)
    if rng.random() < 0.80:
        dst_h = rng.randint(36, 68)
        ar = rng.uniform(0.70, 1.12)
        dst_w = max(24, int(round(dst_h * ar)))
        pad_v = rng.uniform(0.14, 0.30) * dst_h
        chev_h = max(12.0, dst_h - 2.0 * pad_v)
        chev_w = chev_h * rng.uniform(0.36, 0.62)
        cx = dst_w * rng.uniform(0.38, 0.62)
        cy = dst_h * rng.uniform(0.44, 0.56)
        stroke_w = rng.uniform(2.0, 5.2) * (dst_h / 52.0)
        cap = rng.choice([
            CAIRO_LINE_CAP_ROUND, CAIRO_LINE_CAP_ROUND, CAIRO_LINE_CAP_ROUND,
            CAIRO_LINE_CAP_SQUARE, CAIRO_LINE_CAP_BUTT,
        ])
        join = rng.choice([
            CAIRO_LINE_JOIN_ROUND, CAIRO_LINE_JOIN_ROUND, CAIRO_LINE_JOIN_ROUND,
            CAIRO_LINE_JOIN_MITER,
        ])
        return {
            "char": direction,
            "text": direction,
            "mode": "drawn",
            "dst_h": dst_h,
            "ar": ar,
            "dst_w": dst_w,
            "chev_h": chev_h,
            "chev_w": chev_w,
            "cx": cx,
            "cy": cy,
            "stroke_w": stroke_w,
            "cap": cap,
            "join": join,
            "fg": fg,
            "bg": bg,
        }
    font = rng.choice(FONT_POOL)
    font_pt = rng.randint(20, 34)
    x_scale = rng.uniform(0.85, 1.20)
    pad = (rng.randint(4, 12), rng.randint(4, 12), rng.randint(6, 14), rng.randint(6, 14))
    return {
        "char": direction,
        "text": direction,
        "mode": "font",
        "font": font,
        "font_pt": font_pt,
        "x_scale": x_scale,
        "ls_pango": 0,
        "pad": pad,
        "fg": fg,
        "bg": bg,
    }


class PangoRectangle(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_int),
        ("y", ctypes.c_int),
        ("width", ctypes.c_int),
        ("height", ctypes.c_int),
    ]


_NATIVE = None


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
    rect_p = ctypes.POINTER(PangoRectangle)

    cairo.cairo_image_surface_create.argtypes = [c_int, c_int, c_int]
    cairo.cairo_image_surface_create.restype = c_void_p
    cairo.cairo_surface_flush.argtypes = [c_void_p]
    cairo.cairo_create.argtypes = [c_void_p]
    cairo.cairo_create.restype = c_void_p
    cairo.cairo_set_source_rgb.argtypes = [c_void_p, c_double, c_double, c_double]
    cairo.cairo_set_source_surface.argtypes = [c_void_p, c_void_p, c_double, c_double]
    cairo.cairo_paint.argtypes = [c_void_p]
    cairo.cairo_move_to.argtypes = [c_void_p, c_double, c_double]
    cairo.cairo_line_to.argtypes = [c_void_p, c_double, c_double]
    cairo.cairo_set_line_width.argtypes = [c_void_p, c_double]
    cairo.cairo_set_line_cap.argtypes = [c_void_p, c_int]
    cairo.cairo_set_line_join.argtypes = [c_void_p, c_int]
    cairo.cairo_stroke.argtypes = [c_void_p]
    cairo.cairo_scale.argtypes = [c_void_p, c_double, c_double]
    cairo.cairo_surface_write_to_png.argtypes = [c_void_p, c_char_p]
    cairo.cairo_surface_write_to_png.restype = c_int
    cairo.cairo_destroy.argtypes = [c_void_p]
    cairo.cairo_surface_destroy.argtypes = [c_void_p]

    pango.pango_font_description_from_string.argtypes = [c_char_p]
    pango.pango_font_description_from_string.restype = c_void_p
    pango.pango_font_description_free.argtypes = [c_void_p]
    pango.pango_layout_set_font_description.argtypes = [c_void_p, c_void_p]
    pango.pango_layout_set_text.argtypes = [c_void_p, c_char_p, c_int]
    pango.pango_layout_get_pixel_extents.argtypes = [c_void_p, rect_p, rect_p]
    pango.pango_layout_get_pixel_size.argtypes = [c_void_p, c_int_p, c_int_p]
    pango.pango_attr_list_new.restype = c_void_p
    pango.pango_attr_list_unref.argtypes = [c_void_p]
    pango.pango_attr_list_insert.argtypes = [c_void_p, c_void_p]
    pango.pango_attr_letter_spacing_new.argtypes = [c_int]
    pango.pango_attr_letter_spacing_new.restype = c_void_p
    pango.pango_layout_set_attributes.argtypes = [c_void_p, c_void_p]

    pangocairo.pango_cairo_create_layout.argtypes = [c_void_p]
    pangocairo.pango_cairo_create_layout.restype = c_void_p
    pangocairo.pango_cairo_show_layout.argtypes = [c_void_p, c_void_p]

    gobject.g_object_unref.argtypes = [c_void_p]

    fontconfig.FcConfigGetCurrent.argtypes = []
    fontconfig.FcConfigGetCurrent.restype = c_void_p
    fontconfig.FcConfigAppFontAddDir.argtypes = [c_void_p, c_char_p]
    fontconfig.FcConfigAppFontAddDir.restype = c_int
    cfg = fontconfig.FcConfigGetCurrent()
    repo_root = Path(__file__).resolve().parents[2]
    font_dirs = (repo_root / "models" / "fonts-thai", Path("/mnt/c/Windows/Fonts"))
    if cfg:
        for font_dir in font_dirs:
            if font_dir.is_dir():
                fontconfig.FcConfigAppFontAddDir(cfg, str(font_dir).encode("utf-8"))

    _NATIVE = SimpleNamespace(
        cairo=cairo,
        pango=pango,
        pangocairo=pangocairo,
        fontconfig=fontconfig,
        gobject=gobject,
    )
    return _NATIVE


def _apply_letter_spacing(libs, layout, letter_spacing_pango: int):
    if letter_spacing_pango <= 0:
        return None
    pango = libs.pango
    alist = pango.pango_attr_list_new()
    if not alist:
        raise RuntimeError("pango_attr_list_new failed")
    try:
        attr = pango.pango_attr_letter_spacing_new(int(letter_spacing_pango))
        if not attr:
            raise RuntimeError("pango_attr_letter_spacing_new failed")
        pango.pango_attr_list_insert(alist, attr)
        pango.pango_layout_set_attributes(layout, alist)
    except BaseException:
        pango.pango_attr_list_unref(alist)
        raise
    return alist


def compute_ink_crop_geometry(
    ink_x: int,
    ink_y: int,
    ink_w: int,
    ink_h: int,
    logical_x: int,
    logical_y: int,
    logical_w: int,
    logical_h: int,
    x_scale: float,
    pad: tuple[int, int, int, int],
) -> dict:
    """Pure-Python V4.2 tight-ink crop math (mirrors render_crop in the reference)."""
    margin = 16
    raw_w = max(ink_w, logical_w) + margin * 2
    raw_h = max(ink_h, logical_h) + margin * 2
    off_x = margin - min(ink_x, logical_x)
    off_y = margin - min(ink_y, logical_y)
    x0 = max(0, off_x + ink_x - 1)
    y0 = max(0, off_y + ink_y - 1)
    x1 = min(raw_w, off_x + ink_x + ink_w + 2)
    y1 = min(raw_h, off_y + ink_y + ink_h + 2)
    crop_w = max(2, x1 - x0)
    crop_h = max(2, y1 - y0)
    pad_top, pad_bot, pad_l, pad_r = pad
    dst_w = max(8, int(round(crop_w * x_scale)) + pad_l + pad_r)
    dst_h = max(8, crop_h + pad_top + pad_bot)
    return {
        "margin": margin,
        "raw_w": raw_w,
        "raw_h": raw_h,
        "off_x": off_x,
        "off_y": off_y,
        "x0": x0,
        "y0": y0,
        "x1": x1,
        "y1": y1,
        "crop_w": crop_w,
        "crop_h": crop_h,
        "dst_w": dst_w,
        "dst_h": dst_h,
    }


def render_crop(txt: str, params: dict, out_path) -> dict | None:
    """Render one text crop with tight ink-extent cropping; returns params + crop size."""
    libs = _load_native_libs()
    cairo = libs.cairo
    pango = libs.pango
    pangocairo = libs.pangocairo
    gobject = libs.gobject
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    font_family = params["font"]
    font_pt = params["font_pt"]
    x_scale = float(params["x_scale"])
    ls_pango = int(params["ls_pango"])
    pad = tuple(int(v) for v in params["pad"])
    if len(pad) != 4:
        raise ValueError(f"pad must be a 4-tuple, got {pad!r}")
    fg = tuple(params["fg"])
    bg = tuple(params["bg"])
    tb = txt.encode("utf-8")

    tmp_surf = tmp_cr = layout = fdesc = None
    alist1 = alist2 = None
    src_surf = src_cr = dst_surf = dst_cr = None
    try:
        tmp_surf = cairo.cairo_image_surface_create(CAIRO_FORMAT_ARGB32, 8, 8)
        if not tmp_surf:
            raise RuntimeError("cairo_image_surface_create failed")
        tmp_cr = cairo.cairo_create(tmp_surf)
        if not tmp_cr:
            raise RuntimeError("cairo_create failed")
        layout = pangocairo.pango_cairo_create_layout(tmp_cr)
        if not layout:
            raise RuntimeError("pango_cairo_create_layout failed")
        fdesc = pango.pango_font_description_from_string(
            f"{font_family} {font_pt}".encode("utf-8")
        )
        if not fdesc:
            raise RuntimeError(f"pango_font_description_from_string failed for {font_family!r}")
        pango.pango_layout_set_font_description(layout, fdesc)
        pango.pango_layout_set_text(layout, tb, len(tb))
        alist1 = _apply_letter_spacing(libs, layout, ls_pango)
        ink = PangoRectangle()
        logical = PangoRectangle()
        pango.pango_layout_get_pixel_extents(layout, ctypes.byref(ink), ctypes.byref(logical))
        if alist1:
            pango.pango_attr_list_unref(alist1)
            alist1 = None
        gobject.g_object_unref(layout)
        layout = None
        cairo.cairo_destroy(tmp_cr)
        tmp_cr = None
        cairo.cairo_surface_destroy(tmp_surf)
        tmp_surf = None

        if ink.width <= 1 or ink.height <= 1:
            return None

        geom = compute_ink_crop_geometry(
            ink.x, ink.y, ink.width, ink.height,
            logical.x, logical.y, logical.width, logical.height,
            x_scale, pad,
        )
        pad_top, pad_bot, pad_l, pad_r = pad

        src_surf = cairo.cairo_image_surface_create(
            CAIRO_FORMAT_ARGB32, geom["raw_w"], geom["raw_h"]
        )
        if not src_surf:
            raise RuntimeError("cairo_image_surface_create failed (src)")
        src_cr = cairo.cairo_create(src_surf)
        if not src_cr:
            raise RuntimeError("cairo_create failed (src)")
        cairo.cairo_set_source_rgb(src_cr, bg[0] / 255.0, bg[1] / 255.0, bg[2] / 255.0)
        cairo.cairo_paint(src_cr)
        cairo.cairo_set_source_rgb(src_cr, fg[0] / 255.0, fg[1] / 255.0, fg[2] / 255.0)
        cairo.cairo_move_to(src_cr, float(geom["off_x"]), float(geom["off_y"]))

        layout = pangocairo.pango_cairo_create_layout(src_cr)
        if not layout:
            raise RuntimeError("pango_cairo_create_layout failed (src)")
        pango.pango_layout_set_font_description(layout, fdesc)
        pango.pango_layout_set_text(layout, tb, len(tb))
        alist2 = _apply_letter_spacing(libs, layout, ls_pango)
        pangocairo.pango_cairo_show_layout(src_cr, layout)
        cairo.cairo_surface_flush(src_surf)

        dst_surf = cairo.cairo_image_surface_create(
            CAIRO_FORMAT_ARGB32, geom["dst_w"], geom["dst_h"]
        )
        if not dst_surf:
            raise RuntimeError("cairo_image_surface_create failed (dst)")
        dst_cr = cairo.cairo_create(dst_surf)
        if not dst_cr:
            raise RuntimeError("cairo_create failed (dst)")
        cairo.cairo_set_source_rgb(dst_cr, bg[0] / 255.0, bg[1] / 255.0, bg[2] / 255.0)
        cairo.cairo_paint(dst_cr)
        cairo.cairo_scale(dst_cr, x_scale, 1.0)
        cairo.cairo_set_source_surface(
            dst_cr,
            src_surf,
            (pad_l / x_scale) - geom["x0"],
            float(pad_top - geom["y0"]),
        )
        cairo.cairo_paint(dst_cr)
        status = cairo.cairo_surface_write_to_png(dst_surf, str(out_path).encode("utf-8"))
    finally:
        if alist1:
            pango.pango_attr_list_unref(alist1)
        if alist2:
            pango.pango_attr_list_unref(alist2)
        if layout:
            gobject.g_object_unref(layout)
        if fdesc:
            pango.pango_font_description_free(fdesc)
        if dst_cr:
            cairo.cairo_destroy(dst_cr)
        if dst_surf:
            cairo.cairo_surface_destroy(dst_surf)
        if src_cr:
            cairo.cairo_destroy(src_cr)
        if src_surf:
            cairo.cairo_surface_destroy(src_surf)
        if tmp_cr:
            cairo.cairo_destroy(tmp_cr)
        if tmp_surf:
            cairo.cairo_surface_destroy(tmp_surf)

    if status != 0:
        raise RuntimeError(f"cairo PNG write failed ({status}) for {out_path.name}")
    result = dict(params)
    result["crop"] = (geom["dst_w"], geom["dst_h"])
    return result


def render_chevron_crop(spec: dict, out_path) -> dict | None:
    """Render one synthetic UI chevron crop ('<' or '>') to PNG."""
    out_path = Path(out_path)
    if spec["mode"] == "font":
        params = {
            "font": spec["font"],
            "font_pt": spec["font_pt"],
            "x_scale": spec["x_scale"],
            "ls_pango": spec.get("ls_pango", 0),
            "pad": spec["pad"],
            "fg": spec["fg"],
            "bg": spec["bg"],
        }
        res = render_crop(spec["char"], params, out_path)
        if res is None:
            return None
        result = dict(spec)
        result["crop"] = res["crop"]
        return result

    libs = _load_native_libs()
    cairo = libs.cairo
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fg = spec["fg"]
    bg = spec["bg"]
    dst_w = int(spec["dst_w"])
    dst_h = int(spec["dst_h"])
    surface = cr = None
    try:
        surface = cairo.cairo_image_surface_create(CAIRO_FORMAT_ARGB32, dst_w, dst_h)
        if not surface:
            raise RuntimeError("cairo_image_surface_create failed")
        cr = cairo.cairo_create(surface)
        if not cr:
            raise RuntimeError("cairo_create failed")
        cairo.cairo_set_source_rgb(cr, bg[0] / 255.0, bg[1] / 255.0, bg[2] / 255.0)
        cairo.cairo_paint(cr)
        cairo.cairo_set_source_rgb(cr, fg[0] / 255.0, fg[1] / 255.0, fg[2] / 255.0)
        cairo.cairo_set_line_width(cr, float(spec["stroke_w"]))
        cairo.cairo_set_line_cap(cr, int(spec["cap"]))
        cairo.cairo_set_line_join(cr, int(spec["join"]))
        cx = float(spec["cx"])
        cy = float(spec["cy"])
        hw = float(spec["chev_w"]) / 2.0
        hh = float(spec["chev_h"]) / 2.0
        if spec["char"] == "<":
            cairo.cairo_move_to(cr, cx + hw, cy - hh)
            cairo.cairo_line_to(cr, cx - hw, cy)
            cairo.cairo_line_to(cr, cx + hw, cy + hh)
        else:
            cairo.cairo_move_to(cr, cx - hw, cy - hh)
            cairo.cairo_line_to(cr, cx + hw, cy)
            cairo.cairo_line_to(cr, cx - hw, cy + hh)
        cairo.cairo_stroke(cr)
        cairo.cairo_surface_flush(surface)
        status = cairo.cairo_surface_write_to_png(surface, str(out_path).encode("utf-8"))
    finally:
        if cr:
            cairo.cairo_destroy(cr)
        if surface:
            cairo.cairo_surface_destroy(surface)
    if status != 0:
        raise RuntimeError(f"cairo PNG write failed ({status}) for {out_path.name}")
    result = dict(spec)
    result["crop"] = (dst_w, dst_h)
    return result


def _load_valid_chars(dict_path: Path) -> set[str]:
    chars = set()
    for line in Path(dict_path).read_text(encoding="utf-8").splitlines():
        if line:
            chars.add(line[0])
    chars.add(" ")
    return chars


def _plan_split_tasks(
    out_root: Path,
    split_name: str,
    count: int,
    n_chev: int,
    seed: int,
    valid_chars: set[str] | None,
) -> list[tuple]:
    """Plan all crops for one split in V4.2 order (chevrons first, then text)."""
    if n_chev > count:
        raise ValueError(f"chevron count {n_chev} exceeds split size {count}")
    rng = random.Random(seed)
    tasks: list[tuple] = []
    idx = 0
    img_dir = out_root / split_name
    for _ in range(n_chev):
        spec = plan_chevron_params(rng)
        tasks.append(("chev", img_dir / f"{idx:06d}.png", spec))
        idx += 1

    attempts = 0
    max_attempts = max(count, 1) * 5
    while idx < count and attempts < max_attempts:
        attempts += 1
        cat = rng.choice(CAT_POOL)
        txt = " ".join(gen_string(rng, cat).split())
        if not txt or len(txt) > 25:
            continue
        if valid_chars is not None and any(ch not in valid_chars for ch in txt):
            continue
        params = plan_text_params(rng, cat, txt)
        tasks.append(("text", img_dir / f"{idx:06d}.png", txt, params))
        idx += 1
    return tasks


def _render_task(task: tuple):
    if task[0] == "text":
        _, path, txt, params = task
        res = render_crop(txt, params, path)
        return txt if res is not None else None
    _, path, spec = task
    res = render_chevron_crop(spec, path)
    return spec["char"] if res is not None else None


def _run_tasks(
    tasks: list[tuple],
    workers: int,
    out_root: Path,
    split_name: str,
    list_path: Path,
) -> list[str | None]:
    if workers <= 1 or len(tasks) <= 1:
        labels = [_render_task(task) for task in tasks]
    else:
        import multiprocessing as mp

        chunksize = max(1, len(tasks) // (workers * 8))
        with mp.Pool(processes=workers) as pool:
            labels = pool.map(_render_task, tasks, chunksize=chunksize)
    lines = []
    for task, label in zip(tasks, labels):
        if label is None:
            continue
        rel = Path(task[1]).relative_to(out_root).as_posix()
        lines.append(f"{rel}\t{label}")
    with open(list_path, "w", encoding="utf-8", newline="\n") as f:
        if lines:
            f.write("\n".join(lines) + "\n")
    return labels


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Synthetic Thai+English OCR line-crop generator (Synth V4.2)"
    )
    parser.add_argument("--out", default=".tmp/paddle_rec_ft/synth_data_v4_2")
    parser.add_argument("--train", type=int, default=21000, help="total train crops incl. chevrons")
    parser.add_argument("--val", type=int, default=1550, help="total val crops incl. chevrons")
    parser.add_argument("--chev-train", type=int, default=500)
    parser.add_argument("--chev-val", type=int, default=40)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261242)
    parser.add_argument(
        "--dict", default="bin/PaddleOCR-src/ppocr/utils/dict/ppocrv5_th_dict.txt"
    )
    parser.add_argument(
        "--allow-no-dict",
        action="store_true",
        help="allow running without --dict (disables character-set filtering)",
    )
    args = parser.parse_args(argv)

    if args.workers < 1:
        parser.error("--workers must be >= 1")
    for name in ("train", "val", "chev_train", "chev_val"):
        if getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be >= 0")
    if args.chev_train > args.train:
        parser.error("--chev-train must be <= --train")
    if args.chev_val > args.val:
        parser.error("--chev-val must be <= --val")

    out_root = Path(args.out)
    (out_root / "train").mkdir(parents=True, exist_ok=True)
    (out_root / "val").mkdir(parents=True, exist_ok=True)

    dict_path = Path(args.dict)
    if dict_path.is_file():
        valid_chars = _load_valid_chars(dict_path)
        print(f"Loaded dict ({len(valid_chars)} chars incl. space). Output: {out_root}")
    elif args.allow_no_dict:
        valid_chars = None
        print(f"Dict not found ({dict_path}); skipping char filter (--allow-no-dict). Output: {out_root}")
    else:
        parser.error(
            f"--dict file not found: {dict_path} (run from repo root or pass --allow-no-dict)"
        )

    t0 = time.time()
    rendered_counts: dict[str, int] = {}
    for split_name, total, n_chev, split_seed in (
        ("train", args.train, args.chev_train, args.seed),
        ("val", args.val, args.chev_val, args.seed + 1),
    ):
        tasks = _plan_split_tasks(out_root, split_name, total, n_chev, split_seed, valid_chars)
        labels = _run_tasks(
            tasks, args.workers, out_root, split_name, out_root / f"{split_name}_list.txt"
        )
        n_text = sum(1 for t in tasks if t[0] == "text")
        n_rendered = sum(1 for label in labels if label is not None)
        rendered_counts[split_name] = n_rendered
        print(
            f"[{split_name}] planned={len(tasks)} (text={n_text}, chev={len(tasks) - n_text}) "
            f"rendered={n_rendered} list={out_root / f'{split_name}_list.txt'}"
        )
    print(
        f"written train={rendered_counts['train']} val={rendered_counts['val']} "
        f"dir={out_root} secs={time.time() - t0:.1f}"
    )


if __name__ == "__main__":
    main()
