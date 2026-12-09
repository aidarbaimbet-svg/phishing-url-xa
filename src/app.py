"""Прототип: проверка URL без открытия сайта + объяснение SHAP.   Запуск: streamlit run app.py"""
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from features import extract

st.set_page_config(page_title="Phishing URL Detection · XAI", page_icon="🎣")
st.title("Проверка URL на фишинг")
st.caption("Прототип дипломного проекта: Random Forest + SHAP. Сайт по ссылке не открывается.")


@st.cache_resource
def load():
    here = Path(__file__).resolve().parent
    for p in (here.parent / "model" / "model.joblib", here / "model.joblib", here / "results" / "model.joblib", Path("model.joblib"), Path("results/model.joblib")):
        if p.exists():
            bundle = joblib.load(p)
            break
    else:
        raise FileNotFoundError("model.joblib")
    import shap
    return bundle, shap.TreeExplainer(bundle["model"])


try:
    bundle, explainer = load()
except FileNotFoundError:
    st.error("Не найден model.joblib. Положите его рядом с app.py или в папку results/ (его создаёт train_models.py).")
    st.stop()
except ImportError as e:
    st.error(f"Ошибка импорта: {e!r}")
    st.stop()
except Exception as e:
    st.error(f"Не удалось загрузить модель: {e!r}")
    st.stop()

url = st.text_input("Вставьте URL", "http://secure-login.example-bank.verify-account.xyz/update?id=123")
if st.button("Проверить") and url.strip():
    x = pd.DataFrame([extract(url)])[bundle["columns"]]
    p = float(bundle["model"].predict_proba(x)[0, 1])
    (st.error if p >= 0.5 else st.success)(
        f"{'Похоже на фишинг' if p >= 0.5 else 'Похоже на легитимный'} · вероятность фишинга {p:.1%}")
    sv = explainer.shap_values(x)
    sv = sv[1][0] if isinstance(sv, list) else (sv[0, :, 1] if np.ndim(sv) == 3 else sv[0])
    s = pd.Series(sv, index=bundle["columns"])
    top = s.reindex(s.abs().sort_values(ascending=False).head(10).index).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(top.index, top.values, color=["#C8321A" if v > 0 else "#16182B" for v in top.values])
    ax.set_xlabel("вклад в вероятность фишинга (SHAP)")
    ax.set_title("Какие признаки повлияли на решение")
    plt.tight_layout()
    st.pyplot(fig)
    st.caption("Красные — повышают оценку фишинга, тёмные — снижают.")
    with st.expander("Значения признаков"):
        st.dataframe(x.T.rename(columns={0: "значение"}))
m = bundle["metrics"]
st.sidebar.header("Метрики модели (тест)")
for k in ("accuracy", "precision", "recall", "f1", "roc_auc"):
    st.sidebar.metric(k, f"{m[k]:.3f}")
st.sidebar.caption("Разбиение по доменам, дубликаты URL удалены.")
