"""Hedefi ele veren özellikleri bulan kontroller (veri sızıntısı).

Üç katman:
1. exact_relations: a, a*b ya da a/b hedefi tam olarak veriyor mu (ör. gelir / doluluk).
2. monotone_relations: tek bir sayısal özellik hedefin tekdüze bir dönüşümü mü
   (ör. log(y), y + 500, y^2, -y); Spearman |rho| eşiği.
3. categorical_relations: bir kategorik özelliğin grupları hedefin varyansını
   neredeyse tamamen açıklıyor mu (ör. fiyatın metin olarak kopyası).
Gerçek bir özellik bu eşiklerin hiçbirine yaklaşmaz; eşikler testlerde
bilinen sızıntılarla sınanır.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def exact_relations(df: pd.DataFrame, target: pd.Series, cols: list[str],
                    tol: float = 0.01, min_share: float = 0.5) -> list[tuple]:
    logs = {c: np.log(df[c].where(df[c] > 0)) for c in cols}
    logs["1"] = pd.Series(0.0, index=df.index)
    ly = np.log(target)
    found = []
    names = list(logs)
    for i, a in enumerate(names):
        for b in names:
            for sign in (1, -1):
                if a == b or (sign == 1 and names.index(b) < i):
                    continue  # a*b ile b*a aynı; a/b ile b/a farklı
                r = (logs[a] + sign * logs[b] - ly).dropna()
                if len(r) < 1000:
                    continue
                share = ((r - r.median()).abs() < tol).mean()
                if share >= min_share:
                    found.append(("tam", a, "*" if sign == 1 else "/", b, round(float(share), 3)))
    return found


def monotone_relations(df: pd.DataFrame, target: pd.Series, cols: list[str],
                       threshold: float = 0.98) -> list[tuple]:
    rho = df[cols].corrwith(target, method="spearman")
    return [("tekdüze", c, round(float(r), 3)) for c, r in rho.items()
            if pd.notna(r) and abs(r) >= threshold]


def categorical_relations(df: pd.DataFrame, target: pd.Series, cols: list[str],
                          threshold: float = 0.9) -> list[tuple]:
    ly = np.log(target)
    total = ((ly - ly.mean()) ** 2).sum()
    found = []
    for c in cols:
        means = ly.groupby(df[c].astype(str)).transform("mean")
        eta2 = ((means - ly.mean()) ** 2).sum() / total
        if eta2 >= threshold:
            found.append(("kategorik", c, round(float(eta2), 3)))
    return found


def find_leaks(df: pd.DataFrame, target: pd.Series, numeric: list[str],
               categorical: list[str]) -> list[tuple]:
    return (exact_relations(df, target, numeric)
            + monotone_relations(df, target, numeric)
            + categorical_relations(df, target, categorical))
