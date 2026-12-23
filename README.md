# Previsão de Churn de Clientes — Telco Customer Churn

Projeto de análise de dados e classificação supervisionada para estimar a probabilidade de cancelamento (churn) a partir do conjunto educacional **Telco Customer Churn**. O CSV é obtido de uma cópia pública versionada no Hugging Face, com licença declarada CC BY 4.0 e atribuição registrada. O desenvolvimento é feito em Python, Pandas e Scikit-learn, com preparação de variáveis, comparação de modelos, validação estratificada e avaliação orientada à classe positiva.

> **Escopo e integridade dos resultados:** o repositório contém código reproduzível, testes, documentação, modelo serializado e relatórios gerados pela execução automatizada. O CSV bruto permanece fora do Git. As métricas abaixo foram calculadas sobre o conjunto de teste reservado, separado antes da seleção do modelo; não são resultados de produção nem estimativas de desempenho em uma operadora real.

## Objetivo analítico

Construir um classificador que atribua a cada registro uma probabilidade estimada de churn e avaliar sua capacidade de identificar a classe Yes. A finalidade é demonstrar um processo de ciência de dados aplicado à retenção de clientes, não automatizar decisões comerciais nem afirmar que as relações observadas são causais.

## Fonte e escopo dos dados

**Fonte para execução automatizada:** [labatt28/telco-customer-churn-raw — Hugging Face](https://huggingface.co/datasets/labatt28/telco-customer-churn-raw), revisão `8e0cfde`, com licença CC BY 4.0 informada no cartão do dataset. A fonte histórica do conjunto de referência é [Telco Customer Churn — Kaggle (BlastChar)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).

O arquivo de referência é WA_Fn-UseC_-Telco-Customer-Churn.csv. A página do Kaggle descreve 7.043 linhas e 21 colunas. Cada linha representa um cliente do conjunto de dados; Churn indica se o cliente saiu no período documentado. As variáveis cobrem perfil demográfico, serviços contratados, tempo de relacionamento, contrato, forma de pagamento e valores cobrados.

A base é um conjunto de referência para aprendizado e demonstração. Não representa necessariamente clientes, contratos, preços ou comportamento de uma operadora brasileira ou de uma empresa real. Consulte os termos e a atribuição de autoria indicados na página de origem; este repositório não reivindica propriedade sobre o dataset.

## Perguntas de negócio

- Qual proporção dos registros pertence à classe Churn = Yes?
- Quais características de contrato, relacionamento e serviços aparecem associadas ao churn no conjunto de referência?
- Qual modelo oferece melhor compromisso entre precisão e revocação da classe Yes na validação?
- Quantos falsos negativos e falsos positivos ocorrem no conjunto de teste?
- Como a escolha do limiar de classificação altera a quantidade de clientes sinalizados?

## Método analítico

As escolhas do fluxo seguem o problema de negócio e as limitações da base: o identificador do cliente não é uma variável explicativa; o conjunto de teste fica isolado até a avaliação final; e a comparação prioriza average precision porque o interesse está em identificar a classe minoritária sem depender de um único limiar. O pipeline mantém imputação, codificação e classificação no mesmo objeto para que cada etapa seja ajustada apenas com os dados de treino.


1. **Ingestão e auditoria:** validação das colunas esperadas, identificadores duplicados, classes do alvo e campos ausentes.
2. **Tratamento:** conversão numérica de TotalCharges; os valores ausentes só são imputados como zero quando a auditoria confirma tenure = 0 em todas essas linhas. As demais variáveis são imputadas dentro dos pipelines do Scikit-learn.
3. **Prevenção de vazamento:** customerID é excluído das variáveis preditoras. Pré-processamento e modelo ficam dentro de um único Pipeline com ColumnTransformer, ajustado exclusivamente no conjunto de treinamento em cada fold.
4. **Particionamento:** separação treino/teste estratificada, com semente fixa e reserva de teste mantida fora da seleção do modelo.
5. **Comparação:** classificador ingênuo de referência, regressão logística balanceada e Random Forest com pesos de classe. A seleção do candidato usa validação cruzada estratificada no conjunto de treino, com average precision como métrica principal.
6. **Avaliação final:** o modelo escolhido é ajustado no treino completo e avaliado uma única vez no conjunto de teste reservado.
7. **Entrega:** métricas, predições com probabilidades, curva precisão-revocação, relatório de qualidade e modelo serializado são gravados em diretórios locais.

## Métricas

A classe positiva é Churn = Yes. São calculados:

- **Precision:** entre os clientes sinalizados como churn, qual fração realmente pertence à classe Yes.
- **Recall:** qual fração dos churns reais foi identificada.
- **F1-score:** média harmônica entre precisão e recall.
- **Average Precision (AP):** resumo da curva precisão-revocação; métrica principal para comparação de modelos no treino.
- **ROC-AUC:** capacidade de ranqueamento em diferentes limiares.
- **Matriz de confusão:** explicita verdadeiros positivos, falsos positivos, verdadeiros negativos e falsos negativos.
- **Brier score:** erro quadrático das probabilidades estimadas; menor é melhor.

A acurácia é apresentada como métrica complementar, não como único critério, porque a classe No é majoritária nessa base. O limiar padrão de 0,50 é usado na avaliação inicial e não é otimizado no conjunto de teste. A escolha de um limiar operacional exige custos de contato, capacidade da equipe e custo de falsos positivos/falsos negativos; esses custos não estão presentes no dataset.

## Estrutura do repositório

~~~text
.
├── .github/workflows/ci.yml
├── data/raw/README.md
├── docs/
│   ├── data_dictionary.md
│   └── methodology.md
├── models/README.md
├── reports/README.md
├── scripts/
│   ├── 01_baixar_dataset.py
│   └── 02_treinar_modelo.py
├── src/churn/
│   ├── __init__.py
│   ├── data.py
│   └── modeling.py
├── tests/
│   ├── test_data.py
│   └── test_modeling.py
├── .gitignore
├── pyproject.toml
└── requirements.txt
~~~

## Como executar

Recomendado: Python 3.11 ou superior.

~~~bash
git clone https://github.com/dosjonny160-glitch/Previs-o-de-Churn-de-Clientes.git
cd Previs-o-de-Churn-de-Clientes

python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts/01_baixar_dataset.py
python scripts/02_treinar_modelo.py

pip install pytest ruff
ruff check src scripts tests
PYTHONPATH=src pytest -q
~~~

### Download e licença

O script baixa o CSV por HTTPS da revisão fixada no Hugging Face, sem exigir token ou credenciais. A procedência, a revisão, a licença declarada, a data de coleta e o hash SHA-256 ficam registrados em `data/raw/manifesto_telco.json`. O arquivo bruto permanece local e não é versionado; os relatórios e resultados gerados pelo modelo são publicados pelo workflow automatizado. Consulte `data/attribution.md` para atribuição e procedência.

## Resultados publicados — avaliação em holdout

A execução publicada selecionou regressão logística com base em average precision na validação cruzada do conjunto de treino. O conjunto de teste reservado contém 1.761 registros e prevalência de churn de 26,52%. Com limiar de decisão 0,50, os resultados foram:

| Métrica | Resultado |
|---|---:|
| Accuracy | 75,01% |
| Precision — churn Yes | 51,88% |
| Recall — churn Yes | 79,66% |
| F1 — churn Yes | 62,84% |
| Average precision | 63,59% |
| ROC-AUC | 84,61% |
| Brier score | 0,1656 |

A matriz de confusão (linhas = classe real No/Yes; colunas = classe prevista No/Yes) é `[[949, 345], [95, 372]]`. O recall relativamente alto vem acompanhado de falsos positivos; portanto, o limiar de 0,50 não deve ser tratado como decisão operacional ótima. A escolha do limiar exigiria custos de contato e retenção que não existem nesta base.

Arquivos de evidência: [métricas](reports/metrics.json) · [relatório por classe](reports/classification_report.json) · [validação cruzada](reports/cross_validation.csv) · [predições do holdout](reports/holdout_predictions.csv) · [importância das variáveis](reports/feature_importance.csv) · [qualidade dos dados](reports/data_quality.json).

## Artefatos publicados

| Caminho | Conteúdo |
|---|---|
| reports/data_quality.json | Auditoria de colunas, linhas, duplicatas e valores ausentes. |
| reports/cross_validation.csv | Métricas médias e desvios por modelo nos folds de treino. |
| reports/metrics.json | Métricas do modelo escolhido no conjunto de teste reservado. |
| reports/classification_report.json | Precisão, recall e F1 por classe. |
| reports/holdout_predictions.csv | Identificador, alvo real, probabilidade e classe prevista no holdout. |
| reports/precision_recall_curve.csv | Pontos da curva precisão-revocação no holdout. |
| models/churn_model.joblib | Pipeline completo ajustado, incluindo pré-processamento. |

Os relatórios e o modelo listados acima estão versionados no repositório como resultado da execução automatizada. O CSV bruto permanece local, conforme a política de dados do projeto.

## Limitações e uso responsável

- O conjunto é histórico e de referência. Não assegura desempenho em clientes, mercados ou períodos diferentes.
- As variáveis podem conter associações estatísticas, não efeitos causais.
- A identificação de uma classe Yes não significa que um cliente necessariamente cancelará no futuro.
- A métrica ideal depende do custo operacional de falsos positivos e falsos negativos.
- A base não fornece custos de retenção, receita futura ou resultado de campanhas; portanto, não é possível calcular ROI de ações com este dataset isoladamente.
- Atributos demográficos exigem análise cuidadosa de equidade. O desempenho deve ser avaliado por subgrupos antes de qualquer uso real.
- O modelo não deve ser usado para negar serviços, impor preços ou tomar decisões automatizadas de alto impacto.

## Documentação técnica

- [Metodologia](docs/methodology.md)
- [Dicionário de dados](docs/data_dictionary.md)
- [Scikit-learn — pipelines e prevenção de vazamento](https://scikit-learn.org/stable/modules/compose.html)
- [Scikit-learn — métricas de classificação](https://scikit-learn.org/stable/modules/model_evaluation.html)
