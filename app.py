"""Сравнение двух выборок прогнозов цены жилья"""

from io import BytesIO
from math import ceil, floor, log10
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

EXAMPLES = Path(__file__).resolve().parent / "examples"
GROUPS = ["Базовая", "Новая"]
COLORS = ["#2764C7", "#DF712F"]
COLOR = alt.Color(
    "group:N", title=None, scale=alt.Scale(domain=GROUPS, range=COLORS),
    legend=alt.Legend(orient="top", symbolType="circle"),
)


def read_predictions(upload, example):
    raw = upload.getvalue() if upload is not None else (EXAMPLES / example).read_bytes()
    header = raw.split(b"\n", 1)[0]
    frame = pd.read_csv(BytesIO(raw), sep=";" if b";" in header else ",", encoding="utf-8-sig")
    frame.columns = frame.columns.str.strip()
    if "prediction" not in frame.columns:
        raise ValueError("В CSV нужен столбец prediction")

    text = frame["prediction"].astype("string").str.replace(",", ".", regex=False)
    values = pd.to_numeric(text, errors="coerce").dropna().astype(float)
    values = values[np.isfinite(values)]
    if values.empty:
        raise ValueError("В столбце prediction нет числовых прогнозов")
    return values, len(frame) - len(values)


def histogram(samples):
    prices = pd.concat(samples.values(), ignore_index=True)
    left = min(0.0, prices.min())
    # Общие границы. Все высокие цены попадают в последний интервал.
    width = (prices.quantile(0.95) - left) / 12
    if width <= 0:
        width = max(prices.max() - left, 1) / 12
    unit = 10 ** floor(log10(width))
    step = ceil(width / unit) * unit
    edges = left + step * np.arange(13)
    rows = []
    for name, series in samples.items():
        counts, _ = np.histogram(series, bins=np.append(edges, np.inf))
        for i, count in enumerate(counts):
            label = f"{edges[i]:g}" if i < 12 else f"{edges[i]:g}+"
            rows.append(dict(group=name, start=label, share=count / len(series), count=int(count)))

    return alt.Chart(pd.DataFrame(rows)).mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
        x=alt.X("start:N", sort=None, title="Нижняя граница цены", axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("group:N", sort=GROUPS),
        y=alt.Y("share:Q", title="Доля объявлений", axis=alt.Axis(format=".0%")),
        color=COLOR,
        tooltip=[
            alt.Tooltip("group:N", title="Выборка"),
            alt.Tooltip("start:N", title="Цена от"),
            alt.Tooltip("count:Q", title="Объявления"),
            alt.Tooltip("share:Q", title="Доля", format=".1%"),
        ],
    ).properties(height=260)


def quantiles(samples):
    rows = [
        dict(group=name, level=f"{q:.0%}", price=series.quantile(q))
        for name, series in samples.items()
        for q in (0.1, 0.25, 0.5, 0.75, 0.9)
    ]
    return alt.Chart(pd.DataFrame(rows)).mark_bar(cornerRadiusEnd=3).encode(
        y=alt.Y("level:N", sort=None, title=None),
        yOffset=alt.YOffset("group:N", sort=GROUPS),
        x=alt.X("price:Q", title="Цена"),
        color=COLOR,
        tooltip=[
            alt.Tooltip("group:N", title="Выборка"),
            alt.Tooltip("level:N", title="Квантиль"),
            alt.Tooltip("price:Q", title="Цена", format=".2f"),
        ],
    ).properties(height=260)


def amount(value):
    return f"{value:,.2f}".replace(",", " ").replace(".", ",")


def main():
    st.set_page_config(page_title="Прогнозы цен на жилье", layout="wide")
    heading, controls = st.columns([3, 1], vertical_alignment="center")
    heading.title("Прогнозы цен на жилье")
    with controls.popover("Загрузить CSV", icon=":material/upload_file:", width="stretch"):
        st.caption("Нужен столбец prediction. Для пустых полей используются примеры")
        uploads = [
            st.file_uploader(f"{name} выборка", type="csv", key=key)
            for name, key in zip(GROUPS, ["base", "new"])
        ]

    if not any(uploads):
        st.caption("Inside Airbnb. Пример сравнения жилья по числу гостей")
    else:
        st.caption("Сравнение распределений прогнозов по двум выборкам")

    samples = {}
    cards = st.columns(2)
    for i, (name, upload) in enumerate(zip(GROUPS, uploads)):
        filename = ["base.csv", "new.csv"][i]
        try:
            prices, skipped = read_predictions(upload, filename)
        except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError):
            st.error(f"{name} выборка. Проверьте формат и кодировку")
            st.stop()
        except ValueError as error:
            st.error(f"{name} выборка. {error}")
            st.stop()
        samples[name] = prices
        example_label = ["Пример, до 2 гостей", "Пример, от 3 гостей"][i]
        with cards[i].container(border=True):
            st.markdown(f"**:{['blue', 'orange'][i]}[●] {name} выборка**")
            st.caption(upload.name if upload is not None else example_label)
            count, median, mean = st.columns(3)
            count.metric("Объекты", len(prices))
            median.metric("Медиана", amount(prices.median()))
            mean.metric("Среднее", amount(prices.mean()))
            if skipped:
                st.warning(f"Пропущено некорректных значений: {skipped}")

    left, right = st.columns([3, 2])
    with left.container(border=True):
        st.subheader("Распределение прогнозов")
        st.altair_chart(histogram(samples), width="stretch")
        st.caption("Столбцы показывают долю объектов. Последний интервал включает все цены от указанной границы")
    with right.container(border=True):
        st.subheader("Квантили цены")
        st.altair_chart(quantiles(samples), width="stretch")
        st.caption("Отметка 50% соответствует медиане. У 90% объектов цена не выше значения на последней строке")


if __name__ == "__main__":
    main()
