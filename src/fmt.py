"""Rapor cümleleri için Türkçe sayı biçimleri (ondalık virgül, binlik nokta)."""


def pct(x: float) -> str:
    return f"%{100 * x:.1f}".replace(".", ",")


def num(x: float) -> str:
    return f"{x:,.0f}".replace(",", ".")


def dec(x: float, digits: int = 2) -> str:
    text = f"{x:.{digits}f}"
    if float(text) == 0:
        text = f"{0:.{digits}f}"  # "-0,00" yazmamak için
    return text.replace(".", ",")
