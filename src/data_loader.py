"""Excelからアンケート回答を読み込む。"""
import pandas as pd
from pathlib import Path


def load_questionnaire(excel_path: str | Path, sheet_name: str | int = 0) -> pd.DataFrame:
    """
    エクセルファイルを読み、1シート目（または指定シート）をDataFrameで返す。
    1行目をヘッダ、2行目以降を回答として扱う。
    """
    path = Path(excel_path)
    if not path.exists():
        raise FileNotFoundError(f"ファイルが見つかりません: {path}")
    df = pd.read_excel(path, sheet_name=sheet_name, header=0)
    return df
