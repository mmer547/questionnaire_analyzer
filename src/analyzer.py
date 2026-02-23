"""アンケートデータをLLMで分析する。コンテキスト対策のためチャンク分割処理を行う。"""
import re
import pandas as pd
from collections import Counter

from .llm import LLMClient

# 1回のLLM呼び出しあたりの件数（コンテキストウィンドウ対策）
CHUNK_SIZE = 10

# 「カテゴリ名: 数」のパース用
_CATEGORY_PATTERN = re.compile(r"^(.+?)\s*[：:]\s*(\d+)\s*$", re.MULTILINE)


def _parse_category_counts(raw: str) -> dict[str, int]:
    found = _CATEGORY_PATTERN.findall(raw)
    return {name.strip(): int(n) for name, n in found} if found else {}


def _parse_opinion_unit_lines(raw: str) -> list[str]:
    units = []
    for line in raw.strip().splitlines():
        line = line.strip()
        if re.match(r"^\d+[\.\)．）]\s*", line):
            line = re.sub(r"^\d+[\.\)．）]\s*", "", line)
        if line.startswith("- "):
            line = line[2:]
        if line.startswith("・"):
            line = line[1:].strip()
        if line:
            units.append(line)
    return units


def _consolidate_categories(counts: dict[str, int], max_categories: int) -> dict[str, int]:
    """件数で降順ソートし、上位 (max_categories - 1) を残し、残りを「その他」にまとめる。"""
    if len(counts) <= max_categories:
        return counts
    sorted_items = sorted(counts.items(), key=lambda x: -x[1])
    top = dict(sorted_items[: max_categories - 1])
    other_count = sum(n for _, n in sorted_items[max_categories - 1 :])
    top["その他"] = other_count
    return top


def categorize_by_meaning(
    responses: list[str],
    llm: LLMClient,
    max_responses: int = 1000,
    chunk_size: int = CHUNK_SIZE,
    max_categories: int | None = None,
) -> dict[str, int]:
    """
    回答リストをLLMで意味単位のカテゴリに分類し、カテゴリ名ごとの件数を返す。
    チャンクごとにLLMを呼び出し、同名カテゴリの件数を合算する。
    max_categories を指定した場合、件数が多い順にその数まで残し、残りは「その他」にまとめる。
    パースに失敗したチャンクは元の回答の Counter で補う。
    """
    if not responses:
        return {}
    samples = [str(r).strip() for r in responses if str(r).strip()][:max_responses]
    if not samples:
        return {}

    merged: Counter = Counter()
    for i in range(0, len(samples), chunk_size):
        chunk = samples[i : i + chunk_size]
        lines = "\n".join(f"- {s}" for s in chunk)
        prompt = f"""以下はアンケートの回答です。意味が同じ・近いもの同士でカテゴリに分け、各カテゴリ名と回答数だけを次の形式で出力してください。
カテゴリ名は5〜8語程度の中立的な表現にしてください。感情評価（良い・悪い・満足・不満など）は含めず、話題の対象を示す表現にしてください。この形式以外は書かず、1行に「カテゴリ名: 数」のみ書いてください。

形式の例:
受付対応のスピードと丁寧さ: 5
オンライン予約画面の分かりやすさ: 2
待ち時間と混雑状況に関する指摘: 3

回答:
{lines}
"""
        raw_out = llm.generate(prompt)
        part = _parse_category_counts(raw_out)
        if part:
            merged.update(part)
        else:
            merged.update(Counter(chunk))

    result = dict(merged)
    if max_categories is not None and max_categories >= 1 and len(result) > max_categories:
        result = _consolidate_categories(result, max_categories)
    return result


# 意見単位分割の指示文（ユーザー指定）
OPINION_UNIT_INSTRUCTION = """以下の自由記述を、意味的に独立した意見単位に分割してください。
解釈や評価は行わず、元の表現をできるだけ保持してください。"""


def split_into_opinion_units(
    responses: list[str],
    llm: LLMClient,
    max_responses: int = 1000,
    chunk_size: int = CHUNK_SIZE,
) -> list[str]:
    """
    自由記述のリストをLLMで意味的に独立した意見単位に分割する。
    チャンクごとにLLMを呼び出し、得た意見単位を順に連結する。
    解釈・評価は行わず元の表現を保持する。戻り値は意見単位の文字列のリスト。
    """
    if not responses:
        return []
    samples = [str(r).strip() for r in responses if str(r).strip()][:max_responses]
    if not samples:
        return []

    all_units: list[str] = []
    for i in range(0, len(samples), chunk_size):
        chunk = samples[i : i + chunk_size]
        text_block = "\n".join(f"- {s}" for s in chunk)
        prompt = f"""{OPINION_UNIT_INSTRUCTION}

出力は、1行に1つの意見単位のみを書いてください。番号や記号は付けないでください。

自由記述:
{text_block}
"""
        raw = llm.generate(prompt)
        units = _parse_opinion_unit_lines(raw)
        if units:
            all_units.extend(units)
        else:
            all_units.extend(chunk)
    return all_units if all_units else samples


# ラベル付けの指示文（5〜8語・中立的・話題の対象のみ）
LABEL_INSTRUCTION = """各意見に対して、5〜8語程度の中立的なラベルを付けてください。
感情評価（良い・悪い・満足・不満など）は含めず、話題の対象を示す表現にしてください。"""


def label_opinion_units(
    units: list[str],
    llm: LLMClient,
    batch_size: int = CHUNK_SIZE,
) -> list[tuple[str, str]]:
    """
    意見単位のリストに、5〜8語程度の中立的なラベルを付与する。
    チャンク（batch_size）ごとにLLMを呼び出し、結果を連結する。
    戻り値は (意見本文, ラベル) のタプルのリスト。パース失敗時はラベルを空文字にする。
    """
    if not units:
        return []
    result: list[tuple[str, str]] = []
    for i in range(0, len(units), batch_size):
        batch = units[i : i + batch_size]
        numbered = "\n".join(f"{j+1}. {u}" for j, u in enumerate(batch))
        prompt = f"""{LABEL_INSTRUCTION}

出力は、入力と同じ順序で、1行に1つのラベルのみを書いてください。番号や記号は付けないでください。

意見:
{numbered}
"""
        raw = llm.generate(prompt)
        labels: list[str] = []
        for line in raw.strip().splitlines():
            line = line.strip()
            if re.match(r"^\d+[\.\)．）]\s*", line):
                line = re.sub(r"^\d+[\.\)．）]\s*", "", line)
            if line.startswith("- "):
                line = line[2:]
            if line.startswith("・"):
                line = line[1:].strip()
            if line:
                labels.append(line[:80])
            else:
                labels.append("")
        while len(labels) < len(batch):
            labels.append("")
        for u, label in zip(batch, labels[: len(batch)]):
            result.append((u, label.strip() or "（ラベルなし）"))
    return result


def analyze_free_text(
    df: pd.DataFrame,
    llm: LLMClient,
    text_columns: list[str] | None = None,
    max_samples: int = 500,
    chunk_size: int = CHUNK_SIZE,
) -> str:
    """
    指定した列の自由記述をチャンクごとに要約し、最後に全体を1つにまとめる（Map-Reduce）。
    text_columns が None の場合は、object型の列をすべて対象にする。
    """
    if text_columns is None:
        text_columns = [c for c in df.columns if df[c].dtype == object]
    if not text_columns:
        return "分析対象の自由記述列がありません。"

    parts: list[str] = []
    for col in text_columns:
        vals = df[col].dropna().astype(str).str.strip()
        vals = vals[vals != ""]
        for v in vals.head(max_samples).tolist():
            parts.append(f"- {v}")

    if not parts:
        return "有効な自由記述回答がありません。"

    # Map: チャンクごとに要約を取得
    summaries: list[str] = []
    for i in range(0, len(parts), chunk_size):
        chunk = parts[i : i + chunk_size]
        text_block = "\n".join(chunk)
        prompt = f"""以下はアンケートの自由記述回答の一部です。傾向・共通点・特記事項を簡潔に2〜3行でまとめてください。

{text_block}
"""
        summaries.append(llm.generate(prompt))

    # Reduce: 要約を1つに統合
    if len(summaries) == 1:
        return summaries[0].strip()
    combined = "\n\n".join(f"[{j+1}]\n{s}" for j, s in enumerate(summaries))
    prompt = f"""以下は、アンケート自由記述を複数ブロックに分けて得た要約です。これらを統合し、全体の傾向・共通点・特記事項を簡潔に3行以内でまとめてください。

{combined}
"""
    return llm.generate(prompt).strip()
