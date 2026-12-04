from pathlib import Path
import json
import streamlit as st
import pandas as pd
import plotly.express as px
from src.data_loader import load_dataset, FEATURE_COLUMNS
from src.modeling import run_experiment
from src.predict import load_model, predict_one

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "dataset.csv"
RESULTS_PATH = ROOT / "models" / "results.json"

st.set_page_config(page_title="Financial Risk Analyzer", page_icon="📊", layout="wide")
st.title("Financial Risk Analyzer")
st.caption("Exploração de dados, experimentação de modelos e classificação de registros empresariais")
st.warning("Limite metodológico: a base contém rótulos de status por empresa. Esta aplicação classifica registros rotulados; não deve ser interpretada como previsão garantida de falência futura.")

@st.cache_data
def get_data(path):
    return load_dataset(path)

try:
    df = get_data(str(DATA_PATH))
except Exception as exc:
    st.error(f"Não foi possível carregar a base: {exc}")
    st.stop()

eda_tab, experiment_tab, prediction_tab, about_tab = st.tabs(["Exploração", "Treinamento e avaliação", "Classificação de um registro", "Sobre os dados"])

with eda_tab:
    st.subheader("Visão geral da base")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Registros", f"{len(df):,}".replace(",", "."))
    c2.metric("Empresas", f"{df.company_name.nunique():,}".replace(",", "."))
    c3.metric("Atributos", len(FEATURE_COLUMNS))
    c4.metric("Período", f"{df.year.min()}–{df.year.max()}")
    counts = df.status_label.value_counts().rename_axis("Status").reset_index(name="Registros")
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(px.pie(counts, names="Status", values="Registros", title="Distribuição das classes", hole=.4), use_container_width=True)
    with col2:
        yearly = df.groupby(["year", "status_label"]).size().reset_index(name="Registros")
        st.plotly_chart(px.line(yearly, x="year", y="Registros", color="status_label", markers=True, title="Registros por ano"), use_container_width=True)
    selected = st.selectbox("Atributo para visualizar", FEATURE_COLUMNS)
    st.plotly_chart(px.histogram(df, x=selected, color="status_label", marginal="box", title=f"Distribuição de {selected}"), use_container_width=True)
    st.dataframe(df.head(20), use_container_width=True)

with experiment_tab:
    st.subheader("Experimento reproduzível")
    st.write("A divisão é feita por empresa para impedir que registros da mesma empresa apareçam em partições diferentes. O limiar de classificação é escolhido na validação; o teste fica reservado para avaliação final.")
    seed = st.number_input("Semente aleatória", min_value=0, max_value=999999, value=42, step=1)
    if st.button("Treinar e avaliar modelos", type="primary"):
        with st.spinner("Treinando os modelos. Isso pode levar alguns minutos..."):
            try:
                result = run_experiment(df, output_dir=ROOT / "models", seed=int(seed))
                st.success("Experimento concluído. Resultados calculados no conjunto de teste.")
                st.json(result["split"])
                st.session_state["experiment_result"] = result
            except Exception as exc:
                st.error(f"Falha no experimento: {exc}")
    result = st.session_state.get("experiment_result")
    if result is None and RESULTS_PATH.exists():
        try:
            result = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        except Exception:
            result = None
    if result:
        rows = []
        for model, metrics in result["results"].items():
            rows.append({"Modelo": model, "Precision": metrics["precision"], "Recall": metrics["recall"], "F1": metrics["f1"], "ROC-AUC": metrics["roc_auc"], "PR-AUC": metrics["pr_auc"], "Limiar": metrics["threshold"]})
        st.dataframe(pd.DataFrame(rows).set_index("Modelo").style.format("{:.4f}"), use_container_width=True)
        st.caption("A classe positiva é failed. PR-AUC deve ser interpretada considerando a prevalência da classe positiva.")
        for model, metrics in result["results"].items():
            with st.expander(f"Matriz de confusão — {model}"):
                cm = metrics["confusion_matrix"]
                st.dataframe(pd.DataFrame(cm, index=["Real alive", "Real failed"], columns=["Previsto alive", "Previsto failed"]))
        st.json(result["versions"])
        st.info(result["warning"])
    else:
        st.info("Ainda não há experimento salvo. Clique em Treinar e avaliar modelos.")

with prediction_tab:
    st.subheader("Classificar um registro")
    model_files = sorted((ROOT / "models").glob("*.joblib")) if (ROOT / "models").exists() else []
    if not model_files:
        st.info("Treine os modelos na aba anterior antes de realizar uma classificação.")
    else:
        chosen = st.selectbox("Modelo treinado", model_files, format_func=lambda p: p.stem)
        st.caption("Informe os 18 atributos conforme a definição e a escala da base original. Não invente valores para uso real.")
        medians = df[FEATURE_COLUMNS].median(numeric_only=True)
        with st.form("prediction_form"):
            values = {}
            cols = st.columns(3)
            for i, feature in enumerate(FEATURE_COLUMNS):
                with cols[i % 3]:
                    values[feature] = st.number_input(feature, value=float(medians[feature]), format="%.6f")
            submitted = st.form_submit_button("Calcular probabilidades")
        if submitted:
            try:
                model = load_model(chosen)
                output = predict_one(model, values)
                st.metric("Probabilidade estimada de classe failed", f"{output['probability_failed']:.2%}")
                st.metric("Probabilidade estimada de classe alive", f"{output['probability_alive']:.2%}")
                st.warning("Resultado estatístico do modelo para a classificação aprendida na base. Não constitui diagnóstico, recomendação ou decisão financeira.")
            except Exception as exc:
                st.error(f"Não foi possível classificar o registro: {exc}")

with about_tab:
    st.subheader("Descrição e limitações")
    st.markdown("""
    - Variável-alvo: `status_label` (`alive` = 0; `failed` = 1).
    - Variáveis de entrada: `X1` a `X18`.
    - `company_name` é usado somente para agrupar a divisão e não entra como atributo preditor.
    - `year` não entra como atributo preditor nesta versão.
    - O significado individual de X1–X18 precisa ser confirmado na documentação da fonte.
    - A origem exata, autoria, licença e versão da publicação Kaggle precisam ser registradas no artigo.
    - Como os rótulos são constantes por empresa nesta cópia, o experimento mede classificação de registros rotulados, não uma previsão prospectiva de falência em horizonte futuro.
    """)
    st.write("Distribuição de rótulos por empresa:")
    st.write(df.groupby("company_name").status_label.nunique().value_counts().rename("Quantidade de empresas"))
