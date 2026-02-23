"""分析結果をグラフで可視化し、フィードバック用に保存する。"""
import json
import pandas as pd
from pathlib import Path


def plot_choice_distribution(
    df: pd.DataFrame,
    column: str,
    output_path: str | Path,
    title: str | None = None,
    counts: pd.Series | dict[str, int] | None = None,
) -> None:
    """
    集計結果（分類ごとの件数）を円グラフで描いてPNGで保存する。
    counts を渡した場合は意味単位のカテゴリ集計として描画し、
    渡さない場合は df[column] の value_counts でそのまま描画する。
    """
    import matplotlib.pyplot as plt
    import matplotlib_fontja

    if counts is not None:
        if isinstance(counts, dict):
            counts = pd.Series(counts)
        else:
            counts = counts.copy()
    else:
        counts = df[column].value_counts()

    if counts.empty:
        return

    # 大きい順にソートし、「その他」があれば最後に回す。その後、並びを逆にして円グラフは昇順表示にする
    counts = counts.sort_values(ascending=False)
    if "その他" in counts.index:
        others = counts["その他"]
        counts = counts.drop("その他")
        counts = pd.concat([counts, pd.Series({"その他": others})])
    counts = counts.iloc[::-1]

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.pie(
        counts.values,
        labels=counts.index.astype(str),
        autopct="%1.1f%%",
        startangle=90,
    )
    ax.set_title(title or column)
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=120)
    plt.close()


def save_summary_report(
    summary_text: str,
    output_path: str | Path,
    title: str = "自由記述の分析結果",
) -> None:
    """LLMの要約テキストをテキストファイルで保存（フィードバック用）。"""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f"# {title}\n\n")
        f.write(summary_text)


def save_opinion_units(
    units: list[str] | list[tuple[str, str]],
    output_path: str | Path,
    title: str = "意見単位",
) -> None:
    """意見単位のリストをMarkdownで保存する。タプル (本文, ラベル) の場合はラベルを付けて出力。"""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f"# {title}\n\n")
        for i, item in enumerate(units, 1):
            if isinstance(item, tuple):
                text, label = item
                f.write(f"{i}. **[{label}]** {text}\n")
            else:
                f.write(f"{i}. {item}\n")


def save_processing_stats(stats: dict, output_path: str | Path) -> None:
    """処理したデータ数などの統計をJSONで出力フォルダに保存する。"""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
