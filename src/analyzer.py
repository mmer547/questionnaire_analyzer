"""アンケートデータをLLMで分析する。"""
import re
import pandas as pd
from .llm import LLMClient


def categorize_by_meaning(
    responses: list[str],
    llm: LLMClient,
    max_responses: int = 100,
) -> dict[str, int]:
    """
    回答リストをLLMで意味単位のカテゴリに分類し、カテゴリ名ごとの件数を返す。
    パースに失敗した場合は元の回答の value_counts に近い形で返す。
    """
    if not responses:
        return {}
    samples = [str(r).strip() for r in responses if str(r).strip()][:max_responses]
    if not samples:
        return {}

    lines = "\n".join(f"- {s}" for s in samples)
    prompt = f"""以下はアンケートの回答です。意味が同じ・近いもの同士でカテゴリに分け、各カテゴリ名と回答数だけを次の形式で出力してください。
カテゴリ名は5〜8語程度の中立的な表現にしてください。感情評価（良い・悪い・満足・不満など）は含めず、話題の対象を示す表現にしてください。この形式以外は書かず、1行に「カテゴリ名: 数」のみ書いてください。

形式の例:
受付対応のスピードと丁寧さ: 5
オンライン予約画面の分かりやすさ: 2
待ち時間と混雑状況に関する指摘: 3

回答:
{lines}
"""
    raw = llm.generate(prompt)
    # 「カテゴリ名: 数」または「カテゴリ名：数」を抽出（全角・半角コロン対応）
    pattern = re.compile(r"^(.+?)\s*[：:]\s*(\d+)\s*$", re.MULTILINE)
    found = pattern.findall(raw)
    if found:
        return {name.strip(): int(n) for name, n in found}

    # パース失敗時: 元の回答をそのまま集計して返す（意味単位ではないがフォールバック）
    from collections import Counter
    return dict(Counter(samples))


# 意見単位分割の指示文（ユーザー指定）
OPINION_UNIT_INSTRUCTION = """以下の自由記述を、意味的に独立した意見単位に分割してください。
解釈や評価は行わず、元の表現をできるだけ保持してください。"""


def split_into_opinion_units(
    responses: list[str],
    llm: LLMClient,
    max_responses: int = 100,
) -> list[str]:
    """
    自由記述のリストをLLMで意味的に独立した意見単位に分割する。
    解釈・評価は行わず元の表現を保持する。戻り値は意見単位の文字列のリスト。
    """
    if not responses:
        return []
    samples = [str(r).strip() for r in responses if str(r).strip()][:max_responses]
    if not samples:
        return []

    text_block = "\n".join(f"- {s}" for s in samples)
    prompt = f"""{OPINION_UNIT_INSTRUCTION}

出力は、1行に1つの意見単位のみを書いてください。番号や記号は付けないでください。

自由記述:
{text_block}
"""
    raw = llm.generate(prompt)
    # 空行で区切るか、1行1単位として抽出（番号・箇条書き記号を除去）
    units = []
    for line in raw.strip().splitlines():
        line = line.strip()
        # 行頭の番号や "- " "・" などを除去
        if re.match(r"^\d+[\.\)．）]\s*", line):
            line = re.sub(r"^\d+[\.\)．）]\s*", "", line)
        if line.startswith("- "):
            line = line[2:]
        if line.startswith("・"):
            line = line[1:].strip()
        if line:
            units.append(line)
    return units if units else samples  # パースできなければ元の回答をそのまま返す


# ラベル付けの指示文（5〜8語・中立的・話題の対象のみ）
LABEL_INSTRUCTION = """各意見に対して、5〜8語程度の中立的なラベルを付けてください。
感情評価（良い・悪い・満足・不満など）は含めず、話題の対象を示す表現にしてください。"""


def label_opinion_units(
    units: list[str],
    llm: LLMClient,
    batch_size: int = 30,
) -> list[tuple[str, str]]:
    """
    意見単位のリストに、5〜8語程度の中立的なラベルを付与する。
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
                labels.append(line[:80])  # 長すぎるラベルを打ち切り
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
    max_samples: int = 50,
) -> str:
    """
    指定した列の自由記述をまとめてLLMに渡し、要約・傾向を1文で返す。
    text_columns が None の場合は、object型の列をすべて対象にする。
    """
    if text_columns is None:
        text_columns = [c for c in df.columns if df[c].dtype == object]
    if not text_columns:
        return "分析対象の自由記述列がありません。"

    # 非空の回答を集める（最大 max_samples 件）
    parts = []
    for col in text_columns:
        vals = df[col].dropna().astype(str).str.strip()
        vals = vals[vals != ""]
        for v in vals.head(max_samples).tolist():
            parts.append(f"- {v}")

    if not parts:
        return "有効な自由記述回答がありません。"

    text_block = "\n".join(parts[: max_samples * 2])  # 上限で打ち切り
    prompt = f"""以下はアンケートの自由記述回答の一部です。傾向・共通点・特記事項を簡潔に3行以内でまとめてください。

{text_block}
"""
    return llm.generate(prompt)
