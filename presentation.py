import streamlit as st


def render_slides(markdown_text: str, height: int, theme: str, transition: str, plugins: list):
    """Показывает презентацию через reveal.js с запасным Markdown-режимом."""
    config = {
        "transition": transition,
        "controls": True,
        "progress": True,
        "center": True,
        "slideNumber": True,
        "hash": True,
        "width": 1280,
        "height": 720,
        "margin": 0.04,
    }

    try:
        from streamlit_reveal_slides import slides

        slides(
            markdown_text,
            height=height,
            theme=theme,
            config={**config, "plugins": plugins},
            markdown_props={"data-separator-vertical": "^--$"},
        )
    except Exception:
        try:
            import reveal_slides as rs

            rs.slides(
                markdown_text,
                height=height,
                theme=theme,
                config={**config, "plugins": plugins},
                markdown_props={"data-separator-vertical": "^--$"},
            )
        except Exception:
            st.warning("Пакет streamlit-reveal-slides не найден. Ниже показана Markdown-версия презентации.")
            st.markdown(markdown_text, unsafe_allow_html=True)


def presentation_page():
    # Фиксированные настройки: в интерфейсе не показываются служебные элементы,
    # чтобы страница выглядела как готовая презентация, а не как редактор.
    theme = "white"
    height = 720
    transition = "slide"
    plugins = []

    presentation_markdown = """
<style>
.reveal { font-family: Arial, Helvetica, sans-serif; color: #111827; }
.reveal .slides section { text-align: left; }
.reveal h1, .reveal h2, .reveal h3 { color: #0f172a; font-weight: 800; line-height: 1.08; }
.reveal h1 { font-size: 2.25em; }
.reveal h2 { font-size: 1.75em; margin-bottom: 0.45em; }
.reveal p, .reveal li { font-size: 0.78em; line-height: 1.35; }
.reveal ul { margin-left: 1em; }
.reveal code { color: #1d4ed8; background: #eff6ff; padding: 0.06em 0.25em; border-radius: 0.25em; }
.slide-card { background: #ffffff; border: 1px solid #e5e7eb; border-radius: 22px; padding: 28px 34px; box-shadow: 0 18px 45px rgba(15, 23, 42, 0.10); }
.title-slide { background: linear-gradient(135deg, #dbeafe 0%, #ffffff 45%, #dcfce7 100%); border-radius: 26px; padding: 46px 52px; min-height: 520px; box-shadow: 0 20px 60px rgba(15,23,42,.12); }
.subtitle { color: #475569; font-size: 0.9em; margin-top: 18px; }
.badge { display: inline-block; background: #2563eb; color: white; padding: 8px 14px; border-radius: 999px; font-size: .55em; font-weight: 700; margin: 8px 8px 8px 0; }
.grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 22px; margin-top: 18px; }
.grid-3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 18px; margin-top: 18px; }
.kpi { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 18px; padding: 18px 20px; min-height: 120px; }
.kpi b { color: #1d4ed8; font-size: 1.15em; }
.note { background: #ecfdf5; border-left: 6px solid #10b981; border-radius: 16px; padding: 18px 22px; margin-top: 20px; color: #064e3b; }
.warn { background: #fff7ed; border-left: 6px solid #f97316; border-radius: 16px; padding: 18px 22px; margin-top: 20px; color: #7c2d12; }
</style>

<div class="title-slide">

# Прогнозирование стоимости страховых выплат

### ML-приложение для задачи регрессии на данных `Workers Compensation`

<div class="subtitle">
Талипов Рашид Дамирович · группа 5297<br>
Финансово-страховая аналитика · Streamlit · Scikit-learn
</div>

<span class="badge">Regression</span>
<span class="badge">Streamlit</span>
<span class="badge">Workers Compensation</span>

</div>

---

<div class="slide-card">

## Цель проекта

Разработать модель машинного обучения, которая прогнозирует итоговую стоимость страхового возмещения.

<div class="grid-2">
<div class="kpi"><b>Что предсказываем</b><br><code>UltimateIncurredClaimCost</code></div>
<div class="kpi"><b>На основе чего</b><br>характеристики работника, условия занятости и начальная оценка случая</div>
</div>

<div class="note">Проект относится к прикладной аналитике для страхования, банков и финтеха.</div>

</div>

---

<div class="slide-card">

## Бизнес-задача

Страховой компании важно заранее оценить возможный размер выплаты.

<div class="grid-3">
<div class="kpi"><b>Резервы</b><br>планирование будущих обязательств</div>
<div class="kpi"><b>Риски</b><br>выявление дорогих страховых случаев</div>
<div class="kpi"><b>Решения</b><br>поддержка экспертов и аналитиков</div>
</div>

<div class="warn">Начальная оценка случая может заметно отличаться от итоговой выплаты, поэтому требуется модель прогноза.</div>

</div>

---

<div class="slide-card">

## Датасет

Используется набор данных `Workers Compensation` из `OpenML`.

<div class="grid-2">
<div class="kpi"><b>Объем</b><br>около 100 000 страховых случаев</div>
<div class="kpi"><b>Целевая переменная</b><br><code>UltimateIncurredClaimCost</code></div>
</div>

**Основные признаки:** `Age`, `Gender`, `MaritalStatus`, `WeeklyPay`, `InitialCaseEstimate`, `ClaimDescription`, `DateTimeOfAccident`, `DateReported`.

</div>

---

<div class="slide-card">

## Предобработка данных

<div class="grid-2">
<div class="kpi"><b>Дата и время</b><br>созданы признаки <code>AccidentMonth</code>, <code>AccidentDayOfWeek</code>, <code>AccidentYear</code>, <code>ReportingDelay</code></div>
<div class="kpi"><b>Категории</b><br>категориальные признаки кодируются через <code>OneHotEncoder</code></div>
<div class="kpi"><b>Числа</b><br>пропуски заполняются медианой, признаки масштабируются</div>
<div class="kpi"><b>Разделение</b><br>обучающая и тестовая выборки: 80/20</div>
</div>

</div>

---

<div class="slide-card">

## Модели машинного обучения

<div class="grid-2">
<div class="kpi"><b>Linear Regression</b><br>простая базовая модель</div>
<div class="kpi"><b>Ridge Regression</b><br>линейная модель с регуляризацией</div>
<div class="kpi"><b>Random Forest Regressor</b><br>ансамблевая нелинейная модель</div>
<div class="kpi"><b>XGBoost Regressor</b><br>градиентный бустинг, если установлен</div>
</div>

</div>

---

<div class="slide-card">

## Метрики оценки

<div class="grid-2">
<div class="kpi"><b>MAE</b><br>средняя абсолютная ошибка</div>
<div class="kpi"><b>MSE</b><br>средняя квадратичная ошибка</div>
<div class="kpi"><b>RMSE</b><br>ошибка в исходных единицах измерения</div>
<div class="kpi"><b>R² Score</b><br>доля объясненной вариации целевой переменной</div>
</div>

<div class="note">Чем ниже MAE/RMSE и выше R², тем лучше качество модели.</div>

</div>

---

<div class="slide-card">

## Интерпретация результатов

Приложение показывает не только итоговые метрики, но и диагностические графики.

<div class="grid-3">
<div class="kpi"><b>Predicted vs Actual</b><br>насколько близки прогнозы к реальным значениям</div>
<div class="kpi"><b>Residuals</b><br>анализ ошибок модели</div>
<div class="kpi"><b>Feature Importance</b><br>вклад признаков в прогноз</div>
</div>

</div>

---

<div class="slide-card">

## Интерфейс Streamlit

Приложение состоит из двух страниц и использует `st.navigation` и `st.Page`.

<div class="grid-2">
<div class="kpi"><b>Анализ и модель</b><br>загрузка данных, обучение моделей, метрики, графики, форма прогноза</div>
<div class="kpi"><b>Презентация</b><br>краткая защита проекта в формате слайдов</div>
</div>

<div class="note">Интерактивная форма позволяет получить прогноз для нового страхового случая.</div>

</div>

---

<div class="slide-card">

## Практическая ценность

<div class="grid-3">
<div class="kpi"><b>Для страхования</b><br>оценка будущих выплат</div>
<div class="kpi"><b>Для банка</b><br>риск-аналитика и прогнозирование финансовых потерь</div>
<div class="kpi"><b>Для портфолио</b><br>полный ML-проект с веб-интерфейсом</div>
</div>

</div>

---

<div class="slide-card">

## Итоги

- реализован полный цикл работы с данными;
- выполнена предобработка и feature engineering;
- обучены несколько регрессионных моделей;
- добавлены метрики, графики и важность признаков;
- создано многостраничное приложение на `Streamlit`.

<div class="note">Проект подходит как учебная ВКР-работа по направлению ИИ в экономике, управлении и финансах.</div>

</div>

---

<div class="slide-card">

## Возможные улучшения

<div class="grid-2">
<div class="kpi"><b>Модели</b><br>подбор гиперпараметров и кросс-валидация</div>
<div class="kpi"><b>Данные</b><br>добавление внешних финансовых и отраслевых признаков</div>
<div class="kpi"><b>Интерфейс</b><br>экспорт результатов и сохранение модели</div>
<div class="kpi"><b>MLOps</b><br>логирование экспериментов через ClearML или MLflow</div>
</div>

</div>

---

<div class="title-slide">

# Спасибо за внимание

### Проект: прогнозирование стоимости страховых выплат

<span class="badge">Machine Learning</span>
<span class="badge">Risk Analytics</span>
<span class="badge">Streamlit App</span>

</div>
"""

    render_slides(presentation_markdown, height=height, theme=theme, transition=transition, plugins=plugins)

    with st.expander("Показать текст презентации"):
        st.markdown(presentation_markdown, unsafe_allow_html=True)


presentation_page()
