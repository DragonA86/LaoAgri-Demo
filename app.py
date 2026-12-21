"""LaoAgri public teaching demo. All records are generated in memory."""

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="LaoAgri Demo", page_icon="🌱", layout="wide")
GREEN = "#16866d"
# Schematic tile positions only. No GPS coordinates.
tiles = {
    "Phongsaly": (2, 8),
    "Luang Namtha": (1, 7),
    "Oudomxay": (2, 7),
    "Bokeo": (0, 6),
    "Luang Prabang": (3, 6),
    "Huaphanh": (4, 7),
    "Xayabury": (1, 5),
    "Xieng Khouang": (4, 6),
    "Vientiane Province": (2, 5),
    "Xaysomboun": (3, 5),
    "Vientiane Capital": (2, 4),
    "Bolikhamxay": (4, 4),
    "Khammouane": (5, 3),
    "Savannakhet": (5, 2),
    "Salavan": (6, 1),
    "Sekong": (7, 1),
    "Champasak": (6, 0),
    "Attapeu": (7, 0),
}
features = ["Temperature", "Rainfall", "Soil pH", "Dry months"]


def rules(t, r, p, m):
    # Smooth illustrative curves, deliberately independent of research models.
    scores = {}
    for species, center in [("Arabica", 19), ("Robusta", 25)]:
        penalties = np.column_stack(
            [
                0.9 * (t - center) ** 2,
                ((r - 2100) / 230) ** 2,
                9 * (p - 5.6) ** 2,
                4 * np.maximum(m - 3, 0),
            ]
        )
        scores[species] = np.clip(100 - penalties.sum(axis=1), 0, 100)
        scores[species + " limit"] = np.array(features)[penalties.argmax(axis=1)]
    return scores


@st.cache_data
def sample():
    rng = np.random.default_rng(86)
    n = 18 * 36
    province = np.repeat(list(tiles), 36)
    x, y = np.repeat(list(tiles.values()), 36, axis=0).T
    i = np.arange(n)
    t = rng.integers(150, 311, n) / 10
    p = rng.integers(45, 71, n) / 10
    r = rng.integers(110, 341, n) * 10
    m = rng.integers(1, 8, n)
    df = pd.DataFrame(
        {
            "Sample": [f"DEMO-{j+1:03}" for j in i],
            "Province": province,
            "Temperature": t,
            "Rainfall": r,
            "Soil pH": p,
            "Dry months": m,
            "X": x * 8 + i % 6,
            "Y": y * 8 + (i // 6) % 6,
            **rules(t, r, p, m),
        }
    )
    df["Spread"] = np.ptp(
        [rules(t, r, p, m + delta)["Robusta"] for delta in [-1, 0, 1]], axis=0
    )
    df["Source"] = "Synthetic demo only"
    return df


df = sample()
st.markdown(
    """<style>
.block-container{max-width:1180px;padding-top:3rem}
[data-testid="stMetric"]{background:#13856711;border-top:3px solid #189675;border-radius:6px;padding:14px}
h1,h2,h3{line-height:1.5!important;letter-spacing:0!important}
</style>""",
    unsafe_allow_html=True,
)
st.sidebar.title("LaoAgri  /  Demo")
pages = [
    "ພາບລວມ",
    "ແຜນທີ່ຈຳລອງ",
    "ທົດລອງປັບຄ່າ",
    "ປຽບທຽບກາເຟ",
    "ຄວາມສ່ຽງ",
    "ອະທິບາຍ ML",
    "ວິທີການ ແລະ CSV",
]
page = pages.index(st.sidebar.radio("ເມນູ", pages))
crop = st.sidebar.radio(
    "Coffee", ["Robusta", "Arabica"], horizontal=True, disabled=page in [2, 3, 4, 6]
)
area = st.sidebar.selectbox("ແຂວງ", ["All", *tiles], disabled=page == 2)
sub = df if area == "All" else df[df.Province == area]
st.caption("LAO PDR    /    COFFEE LAB    /    SYNTHETIC DEMO")
st.title(pages[page] if page else "ສຳຫຼວດກາເຟລາວ")
st.warning(
    "ຂໍ້ມູນ ແລະ ສູດຈຳລອງສຳລັບຮຽນຮູ້ • ຫ້າມໃຊ້ຕັດສິນໃຈປູກຈິງ. Synthetic examples only."
)


def pair(row):
    for c, k in zip(st.columns(2), ["Arabica", "Robusta"]):
        c.metric(k, f"{row[k]:.1f} / 100")
        c.caption("ປັດໄຈທີ່ຫັກຄະແນນຫຼາຍສຸດ · " + row[k + " limit"])
    st.caption("ຄະແນນສະແດງຜົນຂອງສູດສົມມຸດ. ບໍ່ແມ່ນການຄາດຄະເນຜົນຜະລິດ.")


if page == 0:
    a, b, c = st.columns(3)
    a.metric("ຈຸດຈຳລອງ", len(sub))
    b.metric("ແຂວງ", sub.Province.nunique())
    c.metric(crop + " · Median", f"{sub[crop].median():.1f}")
    st.subheader("ການແຈກຢາຍຄະແນນ · " + area)
    st.plotly_chart(
        px.histogram(sub, x=crop, nbins=20, color_discrete_sequence=[GREEN])
    )
    st.info(
        "ລອງເປີດ “ທົດລອງປັບຄ່າ” ແລ້ວປ່ຽນອຸນຫະພູມຈາກ 19 ເປັນ 25°C. ຄະແນນໃດປ່ຽນແນວໃດ?"
    )
elif page == 1:
    st.caption("ແຜນຜັງຈຳລອງ • ແຕ່ລະກຸ່ມມີ 36 ຕົວຢ່າງ. ຕຳແໜ່ງບໍ່ແມ່ນ GPS.")
    fig = px.scatter(
        sub,
        x="X",
        y="Y",
        color=crop,
        custom_data=["Sample", "Province"],
        range_color=[0, 100],
        height=650,
        color_continuous_scale=["#934327", "#edb763", "#e8df98", "#46b496", "#005746"],
    )
    fig.update_traces(
        marker_symbol="square",
        marker_size=8 if area == "All" else 42,
        hovertemplate="%{customdata[1]} · %{customdata[0]}<br>%{marker.color:.1f}<extra></extra>",
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x")
    fig.update_layout(margin=dict(t=10, b=10))
    event = st.plotly_chart(
        fig, on_select="rerun", selection_mode="points", key=area + crop
    )
    if event.selection.points:
        row = sub[sub.Sample == event.selection.points[-1]["customdata"][0]].iloc[0]
        st.write(row.Province, row.Sample)
        pair(row)
elif page == 2:
    a, b = st.columns(2)
    t = a.slider("Temperature °C", 15.0, 31.0, 19.0, 0.1)
    r = b.slider("Rainfall mm/year", 1100, 3400, 2100, 10)
    p = a.slider("Soil pH", 4.5, 7.0, 5.6, 0.1)
    m = b.slider("Dry months", 1, 7, 3)
    pair(pd.DataFrame(rules(t, r, p, m)).iloc[0])
    temp = np.arange(15, 31.1, 0.2)
    lines = pd.DataFrame(
        rules(temp, np.full_like(temp, r), np.full_like(temp, p), np.full_like(temp, m))
    )
    lines["°C"] = temp
    st.plotly_chart(
        px.line(
            lines,
            x="°C",
            y=["Arabica", "Robusta"],
            color_discrete_sequence=[GREEN, "#cc7833"],
        ).add_vline(x=t, line_dash="dot")
    )
elif page == 3:
    key = st.selectbox("Sample ID", sub.Sample.tolist())
    row = sub[sub.Sample == key].iloc[0]
    pair(row)
    st.dataframe(sub.loc[sub.Sample == key, ["Province", *features]], hide_index=True)
elif page == 4:
    st.write("Robusta · ປ່ຽນຈຳນວນເດືອນແລ້ງ ±1 ແລ້ວວັດຜົນຕ່າງສູງສຸດກັບຕ່ຳສຸດ (Spread).")
    st.metric("Mean spread", f"{sub.Spread.mean():.2f}")
    st.dataframe(
        sub[["Sample", "Province", "Dry months", "Robusta", "Spread"]].sort_values(
            "Spread", ascending=False
        ),
        hide_index=True,
    )
elif page == 5:
    st.write(
        "Linear SHAP · ຝຶກ Linear Regression ຈາກ 648 ຕົວຢ່າງຈຳລອງ. ຄ່າບວກດຶງຄະແນນ ML ຂຶ້ນ ຄ່າລົບດຶງລົງ."
    )
    X = df[features].to_numpy()
    y = df[crop].to_numpy()
    centered = X - X.mean(axis=0)
    coef = np.linalg.lstsq(centered, y - y.mean(), rcond=None)[0]
    shap = pd.DataFrame(centered * coef, columns=features)
    key = st.selectbox("Sample ID", sub.Sample.tolist())
    idx = df.index[df.Sample == key][0]
    local = shap.loc[idx]
    st.write(
        f"Base {y.mean():.2f} + SHAP ({local.sum():+.2f}) = ML {y.mean()+local.sum():.2f} · Rule {y[idx]:.2f}"
    )
    st.plotly_chart(
        px.bar(
            x=local.values,
            y=features,
            orientation="h",
            labels={"x": "SHAP points", "y": ""},
            color_discrete_sequence=[GREEN],
        )
    )
    st.dataframe(
        pd.DataFrame(
            {
                "Feature": features,
                "Mean |SHAP| in selection": shap.loc[sub.index].abs().mean().values,
                "Local SHAP": local.values,
            }
        )
    )
    st.caption(
        "Independent-feature linear explanation using the full synthetic sample as background. The fitted prediction can exceed 0–100."
    )
else:
    st.write("ລະບົບສ້າງ 36 ຕົວຢ່າງຕໍ່ແຂວງດ້ວຍການສຸ່ມ. ຊື່ແຂວງໃຊ້ສຳລັບທົດລອງຕົວກອງ.")
    st.code(
        "score = clip(100 - 0.9*(T-center)^2 - ((rain-2100)/230)^2\n             - 9*(pH-5.6)^2 - 4*max(months-3,0), 0, 100)"
    )
    st.caption(
        "Illustrative centers • Arabica 19°C • Robusta 25°C. All coefficients are teaching assumptions."
    )
    export = sub.drop(columns=["X", "Y"])
    st.dataframe(export.head(10), hide_index=True)
    st.download_button(
        "Download synthetic CSV",
        export.to_csv(index=False).encode("utf-8-sig"),
        "LaoAgri_synthetic.csv",
        "text/csv",
    )
