"""
アンケート分析のエントリポイント。
Excelを読み込み、LLMで自由記述を分析し、グラフとレポートを出力する。
"""
import argparse
from pathlib import Path

from src import (
    load_questionnaire,
    analyze_free_text,
    categorize_by_meaning,
    split_into_opinion_units,
    label_opinion_units,
    plot_choice_distribution,
    save_summary_report,
    save_opinion_units,
    save_processing_stats,
    OpenAIClient,
)


def main():
    parser = argparse.ArgumentParser(description="アンケートExcelを分析し、結果をグラフ・レポートで出力")
    parser.add_argument("excel", type=str, help="アンケートが記載されたExcelファイルのパス")
    parser.add_argument("-o", "--output-dir", type=str, default="output", help="出力フォルダ（既定: output）")
    parser.add_argument("--sheet", default=0, help="シート名または0始まりのインデックス（既定: 0）")
    parser.add_argument("--model", type=str, default="gemma3:27b", help="LLMモデル名")
    parser.add_argument("--api-base", type=str, default="http://localhost:11434/v1", help="OpenAI互換APIのベースURL（既定: ローカル）")
    parser.add_argument("--no-llm", action="store_true", help="LLM分析をスキップし、集計グラフのみ出力")
    parser.add_argument("--choice-cols", type=str, nargs="*", help="選択式として棒グラフにする列名（省略時は全列のうちユニーク数が少ない列を自動判定）")
    parser.add_argument("--max-categories", type=int, default=None, metavar="N", help="カテゴリ数の上限。超過分は件数少ない順に「その他」にまとめる（省略時は制限なし）")
    parser.add_argument("--text-cols", type=str, nargs="*", help="自由記述としてLLMに渡す列名（省略時はobject型の列すべて）")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Excel読み込み
    df = load_questionnaire(args.excel, sheet_name=args.sheet)
    print(f"読み込み: {len(df)} 行, {len(df.columns)} 列")

    # グラフ用の列
    choice_cols = args.choice_cols
    if choice_cols is None:
        choice_cols = [
            c for c in df.columns
            if 2 <= df[c].nunique() <= 20 and df[c].notna().any()
        ]

    # 処理件数集計（output に出力する用）
    processing_stats = {"choice_columns": {}, "text_columns": {}}

    # LLMを使う場合: 意味単位でカテゴリ分けしてから円グラフ出力
    if not args.no_llm:
        llm = OpenAIClient(model=args.model, base_url=args.api_base)
        for col in choice_cols:
            if col not in df.columns:
                continue
            responses = df[col].dropna().astype(str).str.strip()
            responses = responses[responses != ""].tolist()
            if not responses:
                continue
            n = len(responses)
            category_counts = categorize_by_meaning(responses, llm, max_categories=args.max_categories)
            processing_stats["choice_columns"][col] = {"responses_processed": n}
            if not category_counts:
                continue
            out_path = out_dir / f"chart_{col}.png".replace(" ", "_")
            plot_choice_distribution(df, col, out_path, counts=category_counts)
            print(f"グラフ保存（意味単位カテゴリ）: {out_path}")
        text_cols = args.text_cols
        if text_cols is None:
            text_cols = [c for c in df.columns if df[c].dtype == object]
        for col in text_cols:
            if col not in df.columns:
                continue
            safe_name = col.replace(" ", "_")
            responses = df[col].dropna().astype(str).str.strip()
            responses = responses[responses != ""].tolist()
            n_responses = len(responses)
            col_stats = {"responses_processed": n_responses, "opinion_units": 0, "labeled_units": 0, "summary_responses_used": 0}
            if responses:
                units = split_into_opinion_units(responses, llm)
                n_units = len(units)
                labeled = label_opinion_units(units, llm)
                col_stats["opinion_units"] = n_units
                col_stats["labeled_units"] = len(labeled)
                units_path = out_dir / f"opinion_units_{safe_name}.md"
                save_opinion_units(labeled, units_path, title=f"意見単位（{col}）")
                print(f"意見単位保存: {units_path}")
            summary = analyze_free_text(df, llm, text_columns=[col])
            col_stats["summary_responses_used"] = min(n_responses, 500)
            processing_stats["text_columns"][col] = col_stats
            report_path = out_dir / f"summary_free_text_{safe_name}.md"
            save_summary_report(summary, report_path, title=f"自由記述の分析結果（{col}）")
            print(f"レポート保存: {report_path}")
            print(f"--- 自由記述の要約（{col}） ---")
            print(summary)
        stats_path = out_dir / "processing_stats.json"
        save_processing_stats(processing_stats, stats_path)
        print(f"処理件数出力: {stats_path}")
    else:
        # --no-llm: 生の回答の集計で円グラフのみ出力
        for col in choice_cols:
            if col not in df.columns:
                continue
            out_path = out_dir / f"chart_{col}.png".replace(" ", "_")
            plot_choice_distribution(df, col, out_path)
            print(f"グラフ保存: {out_path}")
        print("LLM分析はスキップしました（--no-llm）")


if __name__ == "__main__":
    main()
