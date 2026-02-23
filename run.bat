@echo off
cd /d "%~dp0"
python main.py example/data.xlsx --choice-cols question_1 --text-cols question_1 --max-categories 10
python main.py example/data.xlsx --choice-cols question_2 --text-cols question_2 --max-categories 10