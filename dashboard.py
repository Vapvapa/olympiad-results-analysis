import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from scipy.stats import pearsonr, mannwhitneyu, kruskal
from matplotlib.colors import LinearSegmentedColormap, to_hex

# Настройки страницы и фирменная цветовая палитра проекта
st.set_page_config(page_title="Аналитика онлайн-олимпиады", layout="wide")

color_navy = '#16325C'
color_mint = '#73C8B9'
color_lilac = '#AF8EC1'
color_plum = '#7C5A8E'
color_gray = '#9AA5B1'

# Фирменные градиенты для заливки таблиц
cmap_mint = LinearSegmentedColormap.from_list("mint", ["#FFFFFF", color_mint])
cmap_lilac = LinearSegmentedColormap.from_list("lilac", ["#FFFFFF", color_lilac])


def style_gradient_safe(s: pd.Series, cmap, vmin=None, vmax=None) -> list:
    """Градиентная заливка числовых столбцов с защитой от пропусков и нулевого разброса."""
    s_valid = s.dropna()
    if s_valid.empty:
        return [''] * len(s)
    low = s_valid.min() if vmin is None else vmin
    high = s_valid.max() if vmax is None else vmax

    styles = []
    for val in s:
        if pd.isna(val):
            styles.append(f'color: {color_gray}')
        elif high == low:
            styles.append(f'background-color: #FFFFFF; color: {color_navy}')
        else:
            norm_val = np.clip((val - low) / (high - low), 0, 1)
            styles.append(f'background-color: {to_hex(cmap(norm_val))}; color: {color_navy}')
    return styles


def style_fipi_difficulty(s: pd.Series) -> list:
    """Цветовая индикация уровней сложности по порогам ФИПИ."""
    styles = []
    for val in s:
        text = str(val)
        if 'Базовый' in text:
            styles.append(f'background-color: {color_mint}; color: {color_navy}; font-weight: bold')
        elif 'Повышенный' in text:
            styles.append(f'background-color: {color_lilac}; color: {color_navy}; font-weight: bold')
        elif 'Высокий' in text:
            styles.append(f'background-color: {color_navy}; color: #FFFFFF; font-weight: bold')
        elif 'Ниже норматива' in text:
            styles.append(f'background-color: {color_plum}; color: #FFFFFF; font-weight: bold')
        else:
            styles.append(f'color: {color_gray}')
    return styles


@st.cache_data
def load_data() -> pd.DataFrame:
    """
    Загружает очищенный датасет olympiad_results_cleaned.csv,
    восстанавливает типы данных и рассчитывает длительность сессии в минутах.
    """
    df = pd.read_csv('olympiad_results_cleaned.csv')

    df['start_time'] = pd.to_datetime(df['start_time'])
    df['end_time'] = pd.to_datetime(df['end_time'])
    df['total_time_min'] = df['session_duration_sec'] / 60.0

    score_order = ['Низкий (0-4)', 'Средний (5-8)', 'Высокий (9-12)']
    df['score_level'] = pd.Categorical(df['score_level'], categories=score_order, ordered=True)

    return df


df = load_data()


def make_score_distribution_fig(sub_df: pd.DataFrame, full_df: pd.DataFrame, label: str) -> go.Figure:
    """Создаёт единообразный график распределения баллов для дашборда и HTML-отчёта."""
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=full_df['total_score'],
        histnorm='probability density',
        xbins=dict(start=-0.5, end=12.5, size=1),
        name='Вся выборка',
        marker_color='#CBD5E1',
        marker_line=dict(color=color_gray, width=1.1),
        opacity=0.65
    ))
    fig.add_trace(go.Histogram(
        x=sub_df['total_score'],
        histnorm='probability density',
        xbins=dict(start=-0.5, end=12.5, size=1),
        name=label,
        marker_color=color_mint,
        marker_line=dict(color=color_navy, width=1.2),
        opacity=0.80
    ))
    fig.update_layout(
        barmode='overlay',
        plot_bgcolor='#FFFFFF',
        paper_bgcolor='#FFFFFF',
        font=dict(family='Segoe UI, Arial, sans-serif', color=color_navy, size=12),
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
        xaxis=dict(
            title='Итоговый балл (0–12)',
            dtick=1,
            showgrid=True,
            gridcolor='rgba(154, 165, 177, 0.25)',
            zeroline=False
        ),
        yaxis=dict(
            title='Доля участников',
            showgrid=True,
            gridcolor='rgba(154, 165, 177, 0.25)',
            zeroline=False
        ),
        height=370,
        margin=dict(l=40, r=20, t=40, b=40)
    )
    return fig


def make_tasks_solvability_fig(sub_df: pd.DataFrame, full_df: pd.DataFrame, label: str) -> go.Figure:
    """Создаёт единообразный график решаемости по 12 заданиям для дашборда и HTML-отчёта."""
    tasks = [f"№{i}" for i in range(1, 13)]
    all_rates = [full_df[f'Task_{i}_correct'].dropna().mean() * 100 for i in range(1, 13)]
    curr_rates = [sub_df[f'Task_{i}_correct'].dropna().mean() * 100 for i in range(1, 13)]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=tasks,
        y=all_rates,
        mode='lines+markers',
        name='Вся выборка',
        line=dict(color=color_gray, dash='dash', width=2),
        marker=dict(color=color_gray, size=6)
    ))
    fig.add_trace(go.Scatter(
        x=tasks,
        y=curr_rates,
        mode='lines+markers',
        name=label,
        line=dict(color=color_navy, width=3),
        marker=dict(color=color_mint, size=9, line=dict(color=color_navy, width=1.5))
    ))
    fig.update_layout(
        plot_bgcolor='#FFFFFF',
        paper_bgcolor='#FFFFFF',
        font=dict(family='Segoe UI, Arial, sans-serif', color=color_navy, size=12),
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
        xaxis=dict(
            title='Номер задания',
            showgrid=True,
            gridcolor='rgba(154, 165, 177, 0.25)'
        ),
        yaxis=dict(
            title='Верных ответов (%)',
            range=[10, 80],
            showgrid=True,
            gridcolor='rgba(154, 165, 177, 0.25)'
        ),
        height=370,
        margin=dict(l=40, r=20, t=40, b=40)
    )
    return fig


def build_html_report(region_name: str, sub_df: pd.DataFrame, full_df: pd.DataFrame) -> str:
    """
    Формирует автономный HTML-отчёт по выбранному срезу/региону
    в фирменном оформлении с полным набором таблиц и встроенными графиками.
    """
    all_mean = full_df['total_score'].mean()
    reg_mean = sub_df['total_score'].mean()
    reg_med = sub_df['total_score'].median()
    reg_iqr = sub_df['total_score'].quantile(0.75) - sub_df['total_score'].quantile(0.25)

    all_high = (full_df['score_level'] == 'Высокий (9-12)').mean() * 100
    reg_high = (sub_df['score_level'] == 'Высокий (9-12)').mean() * 100

    schools_unique = sub_df[['region', 'school_number']].drop_duplicates().shape[0]
    med_per_school = sub_df.groupby(['region', 'school_number'], observed=True)['total_score'].count().median()

    reg_ranks = full_df.groupby('region', observed=True)['total_score'].mean().sort_values(ascending=False)
    if region_name != "Все регионы" and region_name in reg_ranks.index:
        rank_num = list(reg_ranks.index).index(region_name) + 1
        rank_str = f"; {rank_num}-е место из {len(reg_ranks)} регионов"
    else:
        rank_str = ""

    # 1. Таблица результатов по классам
    all_grade_means = full_df.groupby('grade')['total_score'].mean()
    grade_rows = []
    for gr, grp in sub_df.groupby('grade'):
        g_mean = grp['total_score'].mean()
        delta = g_mean - all_grade_means.get(gr, all_mean)
        g_iqr = grp['total_score'].quantile(0.75) - grp['total_score'].quantile(0.25)
        share = len(grp) / len(sub_df) * 100
        n_sch = grp[['region', 'school_number']].drop_duplicates().shape[0]
        grade_rows.append({
            'Класс': int(gr),
            'Ср. балл региона': f"{g_mean:.2f}",
            'Δ к выборке (б.)': f"{delta:+.2f}",
            'Медиана': f"{grp['total_score'].median():.1f}",
            'IQR': f"{g_iqr:.1f}",
            'Участников': len(grp),
            'Доля (%)': f"{share:.1f}",
            'Школ': n_sch
        })
    grade_tbl = pd.DataFrame(grade_rows)

    # Агрегация по школам для трёх топов
    def format_parallels(grades_series: pd.Series) -> str:
        uniq = sorted(grades_series.unique().tolist())
        if len(uniq) == 7:
            return "7"
        return f"{len(uniq)} ({', '.join(map(str, uniq))})"

    sch_agg = (
        sub_df.groupby(['region', 'school_number'], observed=True)
        .agg(
            mean_score=('total_score', 'mean'),
            med_score=('total_score', 'median'),
            cnt=('total_score', 'count'),
            parallels=('grade', format_parallels)
        )
        .reset_index()
    )
    if region_name == "Все регионы":
        sch_agg['Школа'] = sch_agg['region'] + ", Школа №" + sch_agg['school_number'].astype(str)
    else:
        sch_agg['Школа'] = "Школа №" + sch_agg['school_number'].astype(str)

    def prepare_school_top(df_sorted: pd.DataFrame) -> pd.DataFrame:
        res = df_sorted.head(5).copy()
        res['Средний балл'] = res['mean_score'].map(lambda x: f"{x:.2f}")
        res['Медианный балл'] = res['med_score'].map(lambda x: f"{x:.1f}")
        res['Участников (чел.)'] = res['cnt']
        res['Параллелей (классов)'] = res['parallels']
        return res[['Школа', 'Средний балл', 'Медианный балл', 'Участников (чел.)', 'Параллелей (классов)']]

    sch_top_max = prepare_school_top(sch_agg.sort_values(['mean_score', 'cnt'], ascending=[False, False]))
    sch_top_min = prepare_school_top(sch_agg.sort_values(['mean_score', 'cnt'], ascending=[True, False]))
    sch_top_cnt = prepare_school_top(sch_agg.sort_values(['cnt', 'mean_score'], ascending=[False, False]))

    # Топ-5 участников
    task_cols = [f'Task_{i}_correct' for i in range(1, 13)]
    stu_sub = sub_df.copy()
    stu_sub['solved_cnt'] = stu_sub[task_cols].fillna(0).sum(axis=1).astype(int)
    stu_sorted = stu_sub.sort_values(['total_score', 'session_duration_sec'], ascending=[False, True]).head(5)
    stu_rows = []
    for _, r in stu_sorted.iterrows():
        sch_label = (
            f"{r['region']}, Школа №{r['school_number']}"
            if region_name == "Все регионы"
            else f"Школа №{r['school_number']}"
        )
        stu_rows.append({
            'ID участника': r['student_id'],
            'Школа': sch_label,
            'Класс': int(r['grade']),
            'Итоговый балл': int(r['total_score']),
            'Решено заданий': r['solved_cnt'],
            'Время (мин)': f"{r['total_time_min']:.1f}"
        })
    stu_tbl = pd.DataFrame(stu_rows)

    # Генерация HTML-блоков графиков Plotly
    fig1_html = pio.to_html(
        make_score_distribution_fig(sub_df, full_df, region_name),
        full_html=False,
        include_plotlyjs='cdn'
    )
    fig2_html = pio.to_html(
        make_tasks_solvability_fig(sub_df, full_df, region_name),
        full_html=False,
        include_plotlyjs=False
    )

    html = f"""
    <!DOCTYPE html>
    <html lang="ru">
    <head>
        <meta charset="UTF-8">
        <title>Отчёт: {region_name}</title>
        <style>
            body {{
                font-family: 'Segoe UI', Roboto, Arial, sans-serif;
                color: {color_navy};
                background-color: #F4F6F9;
                margin: 0;
                padding: 24px 16px;
                line-height: 1.55;
            }}
            .container {{
                max-width: 1060px;
                margin: 0 auto;
                background: #FFFFFF;
                padding: 32px 36px;
                border-radius: 12px;
                box-shadow: 0 4px 20px rgba(22, 50, 92, 0.08);
            }}
            h1 {{
                margin-top: 0;
                font-size: 26px;
                color: {color_navy};
                border-bottom: 2px solid {color_mint};
                padding-bottom: 10px;
            }}
            h3 {{
                margin-top: 30px;
                margin-bottom: 12px;
                font-size: 18px;
                color: {color_navy};
            }}
            .summary-card {{
                background: #F8FAFC;
                border-left: 5px solid {color_mint};
                border-radius: 8px;
                padding: 18px 22px;
                margin: 20px 0 28px 0;
            }}
            .summary-title {{
                font-weight: 700;
                font-size: 15px;
                letter-spacing: 0.4px;
                text-transform: uppercase;
                color: {color_navy};
                margin-bottom: 10px;
            }}
            .summary-card ul {{
                margin: 0;
                padding-left: 20px;
            }}
            .summary-card li {{
                margin-bottom: 6px;
                font-size: 14.5px;
            }}
            table {{
                border-collapse: collapse;
                width: 100%;
                margin: 12px 0 24px 0;
                font-size: 14px;
                border-radius: 8px;
                overflow: hidden;
                box-shadow: 0 1px 4px rgba(22, 50, 92, 0.06);
            }}
            th {{
                background-color: {color_navy};
                color: #FFFFFF;
                font-weight: 600;
                padding: 11px 10px;
                text-align: center;
                border: 1px solid {color_navy};
            }}
            td {{
                padding: 9px 10px;
                text-align: center;
                border: 1px solid #E2E8F0;
                color: {color_navy};
            }}
            tr:nth-child(even) td {{
                background-color: #F8FAFC;
            }}
            tr:hover td {{
                background-color: rgba(115, 200, 185, 0.14);
            }}
            .charts-grid {{
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 20px;
                margin-top: 24px;
            }}
            .chart-box {{
                background: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-radius: 8px;
                padding: 12px;
            }}
            .chart-title {{
                font-weight: 600;
                font-size: 15px;
                text-align: center;
                margin-bottom: 6px;
                color: {color_navy};
            }}
            @media (max-width: 820px) {{
                .charts-grid {{
                    grid-template-columns: 1fr;
                }}
            }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Отчёт: {region_name}</h1>
            <div class="summary-card">
                <div class="summary-title">РЕГИОНАЛЬНЫЙ МИНИ-ОТЧЁТ: {region_name.upper()}</div>
                <ul>
                    <li>Охват аудитории: {len(sub_df)} чел. ({len(sub_df)/len(full_df)*100:.1f}% от всей выборки), {schools_unique} школ (медиана {med_per_school:.1f} уч. на школу).</li>
                    <li>Результативность: средний балл = {reg_mean:.2f} ({reg_mean - all_mean:+.2f} б. к среднему по выборке {all_mean:.2f}{rank_str}), медиана = {reg_med:.1f} (IQR = {reg_iqr:.1f}).</li>
                    <li>Доля высоких результатов (9–12 б.): {reg_high:.1f}% (по всей выборке {all_high:.1f}%).</li>
                    <li>Среднее время прохождения олимпиады: {sub_df['total_time_min'].mean():.1f} мин.</li>
                </ul>
            </div>

            <h3>Результаты по классам ({region_name}):</h3>
            {grade_tbl.to_html(index=False, border=0)}

            <h3>Топ-5 школ региона по максимальному среднему баллу ({region_name}):</h3>
            {sch_top_max.to_html(index=False, border=0)}

            <h3>Топ-5 школ региона по минимальному среднему баллу ({region_name}):</h3>
            {sch_top_min.to_html(index=False, border=0)}

            <h3>Топ-5 школ региона по количеству участников ({region_name}):</h3>
            {sch_top_cnt.to_html(index=False, border=0)}

            <h3>Топ-5 участников региона ({region_name}):</h3>
            {stu_tbl.to_html(index=False, border=0)}

            <h3>Визуализация результатов ({region_name}):</h3>
            <div class="charts-grid">
                <div class="chart-box">
                    <div class="chart-title">Распределение итоговых баллов</div>
                    {fig1_html}
                </div>
                <div class="chart-box">
                    <div class="chart-title">Решаемость по 12 заданиям (%)</div>
                    {fig2_html}
                </div>
            </div>
        </div>
    </body>
    </html>
    """
    return html

# Боковая панель: интерактивные фильтры для сегментации аудитории
st.sidebar.header("Фильтры дашборда")
regions = ["Все регионы"] + sorted(df['region'].dropna().unique().tolist())
selected_region = st.sidebar.selectbox("Регион:", regions)

stages = ["Все ступени"] + sorted(df['school_stage'].dropna().unique().tolist())
selected_stage = st.sidebar.selectbox("Ступень обучения:", stages)

grades = sorted(df['grade'].unique().tolist())
selected_grades = st.sidebar.multiselect("Классы:", grades, default=grades)

devices = sorted(df['device_type'].unique().tolist())
selected_devices = st.sidebar.multiselect("Устройства:", devices, default=devices)

# Фильтрация датафрейма по выбранным параметрам
filtered_df = df[df['grade'].isin(selected_grades) & df['device_type'].isin(selected_devices)]
if selected_region != "Все регионы":
    filtered_df = filtered_df[filtered_df['region'] == selected_region]
if selected_stage != "Все ступени":
    filtered_df = filtered_df[filtered_df['school_stage'] == selected_stage]

if filtered_df.empty:
    st.warning("По выбранным фильтрам нет данных. Измените параметры на боковой панели.")
    st.stop()

# Боковая панель: блок автоматической выгрузки мини-отчёта в HTML
st.sidebar.divider()
st.sidebar.subheader("Автоматизация отчётности")
html_report = build_html_report(selected_region, filtered_df, df)
st.sidebar.download_button(
    label="Скачать мини-отчёт (HTML)",
    data=html_report.encode('utf-8'),
    file_name=f"report_{selected_region.replace(' ', '').replace('-', '')}.html",
    mime="text/html"
)

# Заголовок дашборда и расчёт ключевых метрик (KPI)
st.title(f"Аналитика онлайн-олимпиады: {selected_region}")
all_mean = df['total_score'].mean()
curr_mean = filtered_df['total_score'].mean()
all_high = (df['score_level'] == 'Высокий (9-12)').mean() * 100
curr_high = (filtered_df['score_level'] == 'Высокий (9-12)').mean() * 100

reg_ranks = df.groupby('region', observed=True)['total_score'].mean().sort_values(ascending=False)
rank_text = (
    f"{list(reg_ranks.index).index(selected_region) + 1}-е место из {len(reg_ranks)}"
    if selected_region != "Все регионы"
    else "Все 10 регионов"
)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Участников", f"{len(filtered_df):,}".replace(',', ' '), f"{len(filtered_df)/len(df)*100:.1f}% от выборки")
col2.metric("Средний балл", f"{curr_mean:.2f}", f"{curr_mean - all_mean:+.2f} к общей выборке")
col3.metric("Высокий уровень (9–12 б.)", f"{curr_high:.1f}%", f"{curr_high - all_high:+.1f}% к общей выборке")
col4.metric("Среднее время / Рейтинг", f"{filtered_df['total_time_min'].mean():.1f} мин", rank_text)

if selected_region != "Все регионы":
    med_stu_per_school = filtered_df.groupby('school_number')['total_score'].count().median()
    st.info(
        f"Автосводка по региону {selected_region}: охват — {len(filtered_df)} учеников из {filtered_df['school_number'].nunique()} школ "
        f"(медиана {med_stu_per_school:.1f} уч./шк.). "
        f"Средний балл составляет {curr_mean:.2f} ({rank_text}), медиана — {filtered_df['total_score'].median():.1f}."
    )

# Разделение аналитики на 4 тематические вкладки
tab1, tab2, tab3, tab4 = st.tabs([
    "Сложность заданий",
    "Аудитория, школы и лидеры",
    "География",
    "Гипотезы и выводы для бизнеса"
])

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Распределение итоговых баллов")
        fig_hist = make_score_distribution_fig(filtered_df, df, selected_region)
        st.plotly_chart(fig_hist, use_container_width=True)
    with c2:
        st.subheader("Решаемость по 12 заданиям (%)")
        fig_tasks = make_tasks_solvability_fig(filtered_df, df, selected_region)
        st.plotly_chart(fig_tasks, use_container_width=True)

    st.subheader("Сводка по сложности и дискриминативности заданий (пороги ФИПИ и r_pb)")
    calc_total = filtered_df[[f'Task_{i}_correct' for i in range(1, 13)]].fillna(0).sum(axis=1)
    task_rows = []
    for i in range(1, 13):
        c_col, t_col = f'Task_{i}_correct', f'Task_{i}_time_spent'
        att = filtered_df[filtered_df[c_col].notna()]
        rate_att = att[c_col].mean() * 100 if len(att) > 0 else np.nan
        rate_tot = filtered_df[c_col].fillna(0).mean() * 100
        if rate_tot >= 60:
            fipi = 'Базовый (≥60%)'
        elif rate_tot >= 40:
            fipi = 'Повышенный [40–60%)'
        elif rate_tot >= 20:
            fipi = 'Высокий [20–40%)'
        else:
            fipi = 'Ниже норматива (<20%)'
        full_sc = filtered_df[c_col].fillna(0)
        rest_sc = calc_total - full_sc
        r_pb = pearsonr(full_sc, rest_sc)[0] if full_sc.std() > 0 and rest_sc.std() > 0 else np.nan
        valid_time = att.loc[att[t_col].notna() & (att[t_col] > 0), t_col]
        task_rows.append({
            "Задание": f"Задание {i}",
            "Приступили (чел.)": len(att),
            "Решаемость от приступивших (%)": round(rate_att, 1),
            "Общая решаемость (%)": round(rate_tot, 1),
            "Сложность (ФИПИ)": fipi,
            "Дискриминативность (r_pb)": round(r_pb, 2),
            "Медианное время (сек)": round(valid_time.median(), 1) if not valid_time.empty else np.nan
        })

    tasks_df_show = pd.DataFrame(task_rows)
    styled_tasks = (
        tasks_df_show.style
        .format({
            "Решаемость от приступивших (%)": "{:.1f}",
            "Общая решаемость (%)": "{:.1f}",
            "Дискриминативность (r_pb)": "{:.2f}",
            "Медианное время (сек)": "{:.1f}"
        }, na_rep="-")
        .apply(style_gradient_safe, cmap=cmap_mint, subset=["Приступили (чел.)", "Решаемость от приступивших (%)", "Общая решаемость (%)"])
        .apply(style_gradient_safe, cmap=cmap_lilac, subset=["Медианное время (сек)"])
        .apply(style_fipi_difficulty, subset=["Сложность (ФИПИ)"])
    )
    st.dataframe(styled_tasks, use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Результаты по классам (параллелям)")
    grade_df = (
        filtered_df.groupby('grade')
        .agg(
            Участников=('total_score', 'count'),
            Средний_балл=('total_score', 'mean'),
            Медиана=('total_score', 'median'),
            Среднее_время_мин=('total_time_min', 'mean')
        )
        .reset_index()
    )
    grade_df['Средний_балл'] = grade_df['Средний_балл'].round(2)
    grade_df['Среднее_время_мин'] = grade_df['Среднее_время_мин'].round(1)
    styled_grades = (
        grade_df.style
        .format({"Средний_балл": "{:.2f}", "Медиана": "{:.1f}", "Среднее_время_мин": "{:.1f}"})
        .apply(style_gradient_safe, cmap=cmap_mint, subset=["Участников", "Среднее_время_мин"])
        .apply(style_gradient_safe, cmap=cmap_lilac, subset=["Средний_балл", "Медиана"])
    )
    st.dataframe(styled_grades, hide_index=True, use_container_width=True)

    col_s1, col_s2 = st.columns(2)
    sch_df = (
        filtered_df.groupby(['region', 'school_number'], observed=True)
        .agg(
            Участников=('total_score', 'count'),
            Средний_балл=('total_score', 'mean'),
            Медиана=('total_score', 'median')
        )
        .reset_index()
    )
    sch_df['Школа'] = "Школа №" + sch_df['school_number'].astype(str)
    sch_df['Средний_балл'] = sch_df['Средний_балл'].round(2)

    with col_s1:
        st.subheader("Топ-10 школ по среднему баллу")
        top_sch = sch_df.sort_values(['Средний_балл', 'Участников'], ascending=[False, False])[
            ['region', 'Школа', 'Средний_балл', 'Медиана', 'Участников']
        ].head(10)
        styled_sch = (
            top_sch.style
            .format({"Средний_балл": "{:.2f}", "Медиана": "{:.1f}"})
            .apply(style_gradient_safe, cmap=cmap_lilac, subset=["Средний_балл", "Медиана"])
            .apply(style_gradient_safe, cmap=cmap_mint, subset=["Участников"])
        )
        st.dataframe(styled_sch, hide_index=True, use_container_width=True)

    with col_s2:
        st.subheader("Топ-10 участников")
        top_stu = filtered_df.sort_values(['total_score', 'session_duration_sec'], ascending=[False, True])[
            ['student_id', 'region', 'school_number', 'grade', 'total_score', 'total_time_min']
        ].head(10).copy()
        top_stu['total_time_min'] = top_stu['total_time_min'].round(1)
        styled_stu = (
            top_stu.style
            .format({"total_time_min": "{:.1f}"})
            .apply(style_gradient_safe, cmap=cmap_lilac, subset=["total_score"])
            .apply(style_gradient_safe, cmap=cmap_mint, subset=["total_time_min"])
        )
        st.dataframe(styled_stu, hide_index=True, use_container_width=True)

with tab3:
    st.subheader("География участников и средний балл по городам")
    city_coords = {
        'Москва': (55.7558, 37.6173), 'Санкт-Петербург': (59.9343, 30.3351),
        'Новосибирск': (55.0084, 82.9357), 'Екатеринбург': (56.8389, 60.6057),
        'Казань': (55.7961, 49.1064), 'Краснодар': (45.0355, 38.9753),
        'Ростов-на-Дону': (47.2357, 39.7015), 'Уфа': (54.7388, 55.9721),
        'Пермь': (58.0105, 56.2502), 'Воронеж': (51.6608, 39.2003)
    }
    reg_map = (
        df.groupby('region', observed=True)
        .agg(Участников=('total_score', 'count'), Средний_балл=('total_score', 'mean'))
        .reset_index()
    )
    reg_map['lat'] = reg_map['region'].map(lambda x: city_coords.get(x, (None, None))[0])
    reg_map['lon'] = reg_map['region'].map(lambda x: city_coords.get(x, (None, None))[1])
    fig_map = px.scatter_geo(
        reg_map, lat='lat', lon='lon', size='Участников', color='Средний_балл',
        text='region', hover_name='region',
        color_continuous_scale=[color_mint, color_lilac, color_navy], size_max=25
    )
    fig_map.update_geos(
        scope='world', projection_type='mercator',
        lonaxis_range=[25, 88], lataxis_range=[43, 63],
        showcountries=True, landcolor='#F4F6F9'
    )
    fig_map.update_traces(textposition='top center', textfont=dict(color=color_navy, size=11))
    fig_map.update_layout(height=460, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig_map, use_container_width=True)

with tab4:
    st.subheader("Проверка статистических гипотез (по всей очищенной выборке)")
    g_basic = df[df['school_stage'] == 'Основная школа (5-9)']['total_score']
    g_high = df[df['school_stage'] == 'Старшая школа (10-11)']['total_score']
    _, p_stage = mannwhitneyu(g_basic, g_high, alternative='two-sided')
    dev_groups = [grp['total_score'].values for _, grp in df.groupby('device_type', observed=True)]
    _, p_dev = kruskal(*dev_groups)
    reg_groups = [grp['total_score'].values for _, grp in df.groupby('region', observed=True)]
    _, p_reg = kruskal(*reg_groups)
    hyp_df = pd.DataFrame([
        {
            "Гипотеза": "Различие баллов между основной (5–9) и старшей (10–11) школой",
            "Критерий": "Манна-Уитни",
            "p-value": "< 0.001" if p_stage < 0.001 else f"{p_stage:.4f}",
            "Вывод": "Значимо (старшие решают лучше: 6.41 vs 5.19)"
        },
        {
            "Гипотеза": "Влияние типа устройства (desktop, mobile, tablet) на балл",
            "Критерий": "Краскела-Уоллиса",
            "p-value": f"{p_dev:.4f}",
            "Вывод": "Незначимо (платформа одинаково удобна на всех устройствах)"
        },
        {
            "Гипотеза": "Различие средних баллов между 10 регионами",
            "Критерий": "Краскела-Уоллиса",
            "p-value": f"{p_reg:.4f}",
            "Вывод": "Незначимо (разброс 5.38–5.73 в пределах статистического шума)"
        }
    ])
    st.table(hyp_df)
    st.subheader("Рекомендации для продуктовой и образовательной команд")
    st.markdown("""
1. Образовательной команде (порядок заданий): перенести доступные задачи (№5, №8, №4) в начало варианта, а сложные (№1–№3 и №9, решаемость 29.8%–37.8%) — во вторую половину, чтобы снизить стартовый стресс участников.
2. Методистам (аудит контента): проверить формулировки заданий №1–№3 и №9, а также причину прямой связи времени и решаемости (ρ = 0.99: на сложные задачи тратят 64 сек, на лёгкие — 81 сек).
3. Продуктовой и технической командам: тип устройства и одиночные обрывы связи не снижают балл, однако выявлена нетипичная регулярность таймеров (IQR = 33–34 сек по всем задачам, идентичное среднее время 14.1 мин во всех классах) — требуется аудит логирования времени на бэкенде.
""")
