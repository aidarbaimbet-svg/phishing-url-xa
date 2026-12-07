# Прототип: проверка URL на фишинг (Random Forest + SHAP)

1. Установка: `pip install -r requirements.txt`
2. Скачайте набор данных (например, Kaggle "Phishing Site URLs" или PhiUSIIL) в эту папку.
3. Обучение (реальные метрики появятся в консоли, metrics.json и PNG-файлах):
   `python train.py --csv phishing_site_urls.csv --url-col URL --label-col Label --phish-label bad`
   Для PhiUSIIL проверьте в описании набора, какое значение метки означает фишинг, и укажите его в `--phish-label`.
   Для быстрой пробы добавьте `--max-rows 50000`.
4. Интерфейс: `streamlit run app.py`, затем сделайте скриншот для слайда «Реализация».

Что уже заложено: удаление точных дубликатов URL, разбиение train/test по доменам, 26 лексических признаков,
метрики accuracy/precision/recall/F1/ROC-AUC, матрица ошибок, SHAP-объяснение для каждого URL.
Не сделано: кросс-тест между наборами, XGBoost, устойчивость SHAP, тест понимания — это план на следующий этап.
