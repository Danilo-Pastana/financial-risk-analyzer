# Financial Risk Analyzer

Aplicação acadêmica para exploração de uma base empresarial e comparação experimental de classificadores. O projeto inclui Dummy Classifier, Regressão Logística, Random Forest e XGBoost, quando instalado.

> **Limitação científica importante:** na cópia atual do dataset, `status_label` é constante para todos os registros de cada `company_name`. Portanto, esta versão realiza **classificação de registros com rótulos existentes**. Ela não demonstra previsão prospectiva de falência em um ano futuro. Não descreva o resultado como previsão temporal sem definir e validar outro protocolo e uma variável-alvo adequada.

## Estrutura

```text
financial-risk-dashboard/
├── app.py                    # Interface Streamlit
├── train.py                  # Execução do experimento pelo terminal
├── data/dataset.csv          # Base utilizada
├── src/
│   ├── data_loader.py        # Leitura e validação
│   ├── modeling.py           # Divisão por empresa, modelos e métricas
│   ├── predict.py            # Carregamento e inferência
│   └── evaluate.py           # Leitura dos resultados
├── tests/                    # Testes automatizados
├── models/                   # Artefatos gerados localmente
├── requirements.txt
└── iniciar_dashboard.bat
```

## Requisitos

Python 3.10 ou superior. No Windows, execute `iniciar_dashboard.bat`. Alternativamente:

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Executar experimento

```bash
python train.py --data data/dataset.csv --seed 42
```

O experimento divide os dados por `company_name`, evitando que a mesma empresa apareça simultaneamente em treino, validação e teste. O pipeline ajusta imputação e padronização somente durante `fit` no conjunto de treino. O limiar é escolhido na validação por F1 e aplicado uma única vez ao conjunto de teste. Métricas e matrizes de confusão são gravadas em `models/results.json`; modelos treinados são gravados em `models/`.

Modelos comparados: Dummy (baseline), Regressão Logística, Random Forest e XGBoost. Se XGBoost não estiver instalado, o código avisa e executa os demais modelos.

## Métricas

Para a classe positiva `failed` (1), são calculadas Precision, Recall, F1, ROC-AUC e PR-AUC, além de Accuracy e matriz de confusão. Acurácia não deve ser usada isoladamente em uma base desbalanceada. PR-AUC é especialmente relevante, mas deve ser interpretada em relação à prevalência da classe positiva.

## Dados e reprodutibilidade

Colunas esperadas: `company_name`, `status_label`, `year` e `X1` a `X18`. Os atributos `X1`–`X18` são mantidos com os nomes da fonte; não atribua significado financeiro específico sem documentação. `company_name` é utilizado apenas para agrupamento, e `year` não é usado como preditor nesta implementação.

A fonte informada pelo estudante é Kaggle. Antes da versão final do artigo, registre o link exato da publicação, autor, data de acesso, licença, descrição e versão do dataset. Confirme também a correspondência da cópia baixada com a fonte acadêmica original.

## Testes

```bash
pytest -q
```

## Interpretação responsável

As probabilidades são saídas de modelos treinados em dados históricos e dependem da qualidade, representatividade e definição dos rótulos. Não são garantias de falência nem recomendações financeiras. Os resultados só devem ser reportados depois de executar o experimento e revisar o protocolo.
