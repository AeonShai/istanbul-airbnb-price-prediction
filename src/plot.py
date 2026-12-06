"""Şekilleri kaynak satırıyla kaydetme (Inside Airbnb görsellerde atıf istiyor)."""
SOURCE = "Kaynak: Inside Airbnb, İstanbul, 25 Eylül 2026 (CC BY 4.0); analiz bu çalışmaya aittir."


def save(fig, path, dpi: int = 200) -> None:
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.text(0.01, 0.01, SOURCE, fontsize=6.5, color="#666666", ha="left", va="bottom")
    fig.savefig(path, dpi=dpi)
