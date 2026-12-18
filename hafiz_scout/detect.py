"""Python port of the Hafiz detection engine (same rules and tests as the Forge app's src/detect). Returns masked findings only."""
from __future__ import annotations

import hashlib
import re

_INVISIBLE = re.compile("[‎‏‪-‮⁦-⁩؜ـ​﻿]")
_DIGITS = {**{0x0660 + i: str(i) for i in range(10)}, **{0x06F0 + i: str(i) for i in range(10)}}

TYPES = {
    "sa_national_id": ("high", "Saudi National ID", "رقم الهوية الوطنية السعودية"),
    "sa_iqama": ("high", "Saudi Iqama (resident ID)", "رقم الإقامة"),
    "ae_emirates_id": ("high", "UAE Emirates ID", "رقم الهوية الإماراتية"),
    "iban": ("high", "Bank account (IBAN)", "رقم حساب بنكي (آيبان)"),
    "payment_card": ("high", "Payment card number", "رقم بطاقة دفع"),
    "phone": ("medium", "Mobile phone number", "رقم جوال"),
    "email": ("medium", "Personal email address", "بريد إلكتروني"),
}
RANK = {"none": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}
IBAN_LENGTHS = {"SA": 24, "AE": 23, "QA": 29, "KW": 30, "BH": 22, "OM": 23, "JO": 30, "EG": 29, "LB": 28, "IQ": 23, "PS": 29, "TR": 26,
                "GB": 22, "DE": 22, "FR": 27, "NL": 18, "IE": 22, "CH": 21, "PK": 24}

DIGIT_RUN = re.compile(r"(?<![\dA-Za-z])(?<![A-Za-z0-9][\-./])\d(?:[ \-.]?\d){8,22}(?![\dA-Za-z])(?![\-./][A-Za-z0-9])")
IBAN_RE = re.compile(r"\b([A-Z]{2}\d{2}(?: ?[A-Z0-9]){10,30})\b")
SA_MOBILE = re.compile(r"(?<![\d+])(?:(?:\+|00)966[ \-]?|0)5\d(?:[ \-]?\d){7}(?!\d)")
GCC_PHONE = re.compile(r"(?<![\d+])(?:\+|00)(?:971|974|965|973|968)[ \-]?\d(?:[ \-]?\d){6,8}(?!\d)")
EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,24}\b")
ROLE = re.compile(r"^(info|support|sales|hello|contact|admin|noreply|no-reply|help|team|hr|jobs|careers|billing|press|media)@", re.I)
SENSITIVE = re.compile("|".join([
    "diagnos(?:is|ed)", "patient", "medical record", "prescription", "HIV", "pregnan", "disabilit", "mental health", "credit score", "SIMAH",
    "loan default", "religio", "criminal record", "conviction", "genetic", "ethnic", "تشخيص", "مريض", "ملف طبي", "وصفة طبية", "حامل",
    "إعاقة", "الصحة النفسية", "سمة", "تعثر", "الديانة", "المذهب", "سوابق", "صحيفة جنائية", "وراثي", "العرق"]), re.I)


def normalize(text: str) -> str:
    return _INVISIBLE.sub("", str(text or "")).translate(_DIGITS).replace(" ", " ")


def digits_only(s: str) -> str:
    return re.sub(r"\D", "", str(s))


def luhn(d: str) -> bool:
    if not d.isdigit():
        return False
    total, double = 0, False
    for ch in reversed(d):
        n = int(ch)
        if double:
            n = n * 2 - 9 if n > 4 else n * 2
        total += n
        double = not double
    return total % 10 == 0


def saudi_id_kind(d: str):
    if re.fullmatch(r"[12]\d{9}", d) and luhn(d):
        return "sa_national_id" if d[0] == "1" else "sa_iqama"
    return None


def is_emirates_id(d: str) -> bool:
    return bool(re.fullmatch(r"784(19|20)\d{10}", d)) and luhn(d)


def is_payment_card(d: str) -> bool:
    return bool(re.fullmatch(r"\d{13,19}", d) and re.match(r"(4|5[1-5]|2[2-7]|3[47]|6|9)", d)) and luhn(d) and len(set(d)) > 1


def is_iban(raw: str) -> bool:
    iban = re.sub(r"\s+", "", raw).upper()
    if IBAN_LENGTHS.get(iban[:2]) != len(iban) or not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]+", iban):
        return False
    moved = iban[4:] + iban[:4]
    return int("".join(str(int(c, 36)) for c in moved)) % 97 == 1


def mask(kind: str, value: str) -> str:
    if kind == "email":
        user, domain = value.split("@", 1)
        return f"{user[:1]}***@{domain}"
    if kind == "iban":
        c = re.sub(r"\s+", "", value)
        return f"{c[:4]} **** **** {c[-4:]}"
    d = digits_only(value)
    if kind == "phone":
        return f"{'+' if value.strip().startswith('+') else ''}{d[:4]}****{d[-2:]}"
    if kind == "payment_card":
        return f"{d[:4]} **** **** {d[-4:]}"
    return f"{d[:1]}{'*' * max(len(d) - 3, 3)}{d[-2:]}"


def fingerprint(value: str, salt: str = "") -> str:
    base = digits_only(value) or value.lower()
    return hashlib.sha256(f"{salt}|{base}".encode()).hexdigest()[:16]


def scan_text(text: str, salt: str = "", ignore_role_mailboxes: bool = True) -> dict:
    src = normalize(text)
    findings, spans, seen, taken = [], [], set(), []

    def add(kind, value, start, end):
        if any(start < b and end > a for a, b in taken):
            return
        taken.append((start, end))
        spans.append((start, end, f"[{mask(kind, value)}]"))
        fp = fingerprint(value, salt)
        if (kind, fp) in seen:
            return
        seen.add((kind, fp))
        sev, en, ar = TYPES[kind]
        findings.append({"type": kind, "label_en": en, "label_ar": ar, "severity": sev, "masked": mask(kind, value), "fp": fp, "_at": (start, end)})

    for m in IBAN_RE.finditer(src.upper()):
        raw = re.sub(r"\s+", "", m.group(1))
        if is_iban(raw):
            add("iban", raw, m.start(), m.end())
    for m in DIGIT_RUN.finditer(src):
        d = digits_only(m.group())
        kind = saudi_id_kind(d) if len(d) == 10 and not re.search(r"[.\-]", m.group()) else None
        if kind:
            add(kind, d, m.start(), m.end())
        elif len(d) == 15 and is_emirates_id(d):
            add("ae_emirates_id", d, m.start(), m.end())
        elif is_payment_card(d):
            add("payment_card", d, m.start(), m.end())
    for rx in (SA_MOBILE, GCC_PHONE):
        for m in rx.finditer(src):
            add("phone", m.group(), m.start(), m.end())
    for m in EMAIL.finditer(src):
        if not (ignore_role_mailboxes and ROLE.match(m.group())):
            add("email", m.group(), m.start(), m.end())

    def context(start, end):
        a, b = max(0, start - 40), min(len(src), end + 40)
        out, i = "", a
        for s, e, masked in sorted(spans):
            if e <= a or s >= b:
                continue
            out += src[i:max(i, s)] + masked
            i = max(i, e)
        out += src[i:b]
        out = re.sub(r"\d(?:[ \-]?\d){5,}", lambda m: re.sub(r"\d", "•", m.group()), out)
        return re.sub(r"\s+", " ", out).strip()

    for f in findings:
        f["context"] = context(*f.pop("_at"))
    counts: dict = {}
    for f in findings:
        counts[f["type"]] = counts.get(f["type"], 0) + 1
    risk = max((f["severity"] for f in findings), key=lambda s: RANK[s], default="none")
    if SENSITIVE.search(src):
        counts["sensitive_context"] = 1
        risk = ("critical" if risk == "high" else "high") if findings else "low"
    return {"risk": risk, "counts": counts, "findings": findings[:200]}
