# アンケート分析（OpenAI互換API + 可視化）

Excelに並んだアンケート回答を読み込み、OpenAI互換API（ローカルLLMやクラウドAPI）で自由記述を分析し、グラフとレポートでフィードバックするプログラムです。

## 前提

- **OpenAI互換API** が利用できること（例: Ollama の `/v1` エンドポイント、LiteLLM、LocalAI など）。既定の `--api-base` は `http://localhost:11434/v1`
- Excelは1行目をヘッダ、2行目以降を回答行とする

## セットアップ

```bash
pip install -r requirements.txt
```

## 使い方

```bash
# 基本（Excelを指定すると選択式は自動でグラフ化、自由記述はLLMで要約）
python main.py アンケート.xlsx

# 出力先を指定
python main.py アンケート.xlsx -o results

# LLMを使わず集計グラフだけ
python main.py アンケート.xlsx --no-llm

# モデル指定・グラフにしたい列を指定
python main.py アンケート.xlsx --model llama3.2 --choice-cols 満足度 性別
```

## LLMの差し替え

別のLLMを使う場合は、`--api-base` でエンドポイントを指定するか、`src/llm/base.py` の `LLMClient` を実装したクラスを新規作成し、`main.py` で `OpenAIClient` の代わりにそのクラスを渡すように変更してください。

## 出力

- `output/chart_<列名>.png` … 選択式の分布グラフ
- `output/summary_free_text.md` … 自由記述のLLM要約（フィードバック用）

要件が変わったら、この最小実装をベースに拡張できます。
