# Metodologia analítica e de modelagem

## 1. Definição do problema

O problema é uma classificação binária supervisionada. A variável alvo é Churn: Yes (1) indica que o registro está marcado como cancelado no período descrito pela base; No (0) indica que não está marcado como cancelado. O objetivo técnico é estimar a probabilidade da classe positiva a partir dos atributos disponíveis.

O dataset é um exemplo histórico para estudo. A variável alvo não deve ser reinterpretada como uma previsão futura para uma empresa real sem dados com corte temporal, validação externa e governança próprios.

## 2. Unidade de análise e identificador

Cada linha representa um cliente no arquivo. customerID serve para rastreabilidade, verificação de duplicidade e associação das predições com os registros, mas não é preditor. Usar identificadores como variáveis pode induzir padrões espúrios e prejudicar a generalização.

## 3. Auditoria e tratamento

- Conferir existência das 21 colunas esperadas, identificadores únicos e rótulos válidos em Churn.
- Converter SeniorCitizen, tenure e MonthlyCharges para tipo numérico.
- Converter TotalCharges de texto para numérico.
- No arquivo de referência, TotalCharges pode conter campos em branco. A implementação só os converte para zero quando todas as linhas afetadas têm tenure igual a zero; qualquer outra situação gera erro para revisão, em vez de imputação silenciosa.
- Valores ausentes nas demais colunas são tratados dentro de cada pipeline: mediana para variáveis numéricas e valor mais frequente para categóricas.
- Variáveis categóricas são transformadas por OneHotEncoder com tratamento para categorias não vistas.
- Variáveis numéricas são padronizadas por StandardScaler.

## 4. Prevenção de data leakage

O pré-processamento é parte de um Pipeline do Scikit-learn, combinado por ColumnTransformer. Em cada fold, imputadores, escalonador e codificador são ajustados apenas na porção de treinamento daquele fold. Isso evita que estatísticas do conjunto de validação ou teste influenciem a preparação. O identificador customerID e a variável alvo Churn não entram em X.

## 5. Particionamento e seleção de modelo

- Reserva de teste: 25% dos registros.
- Estratificação: preserva a proporção de cada classe no treino e no teste.
- Semente aleatória: 42 para reprodutibilidade.
- Validação cruzada: StratifiedKFold embaralhado, até cinco folds, apenas no conjunto de treinamento.
- Candidatos: DummyClassifier com estratégia prior, LogisticRegression com class_weight balanced e RandomForestClassifier com class_weight balanced_subsample.
- Critério de seleção: maior média de Average Precision na validação cruzada dos modelos treináveis; o DummyClassifier é baseline e não pode ser selecionado como campeão.
- Avaliação final: somente depois da escolha, ajustar o melhor candidato em todo o treino e avaliar uma vez no teste reservado.

A estratégia evita selecionar o melhor algoritmo com base no teste. A reserva de teste não é reutilizada para otimização de hiperparâmetros, seleção de variáveis ou escolha do limiar.

## 6. Métricas

A classe positiva é churn = Yes. São calculadas precisão, recall, F1, average precision, ROC-AUC, acurácia complementar, Brier score e matriz de confusão. Average Precision é a métrica principal de comparação no treino porque resume a curva precisão-revocação e permite observar o compromisso entre identificação de churn e falsos alarmes.

O limiar aplicado à classe prevista é 0,50. Ele é um ponto de partida técnico, não uma decisão ótima de negócio. Um limiar operacional deveria ser escolhido com base em custos de contato, capacidade de atendimento, valor do cliente e custos de falsos positivos e falsos negativos, por meio de validação própria sem consultar o holdout final.

## 7. Interpretação e comunicação

- Precision mede a proporção de previsões de churn que são realmente positivas.
- Recall mede a proporção de churns reais detectados.
- F1 resume precisão e recall em uma média harmônica.
- Average Precision sumariza a curva precisão-revocação.
- ROC-AUC mede ordenação das classes em diferentes limiares.
- Brier score avalia erro quadrático das probabilidades e deve ser interpretado junto à calibração.
- A matriz de confusão explicita os tipos de acerto e erro na amostra de teste.

A importância de variáveis da Random Forest é baseada em impureza e não representa efeito causal. Coeficientes da regressão logística dependem da codificação e da escala adotadas. Nenhuma dessas medidas prova que alterar um atributo mudaria o churn.

## 8. Limitações e governança

O conjunto não contém custos de campanhas, margem, receita futura nem histórico temporal completo para desenhar uma validação prospectiva. Não é adequado para estimar retorno financeiro de campanhas sem essas informações adicionais.

Antes de qualquer uso operacional, o modelo precisaria de avaliação temporal, validação em dados recentes e representativos, calibração, monitoramento de drift, auditoria de desempenho por subgrupos e revisão de políticas de uso. Atributos demográficos devem ser avaliados com cuidado. O classificador não deve negar serviços, impor preços ou executar decisões de alto impacto de forma automatizada.

## 9. Reprodutibilidade

As etapas são executadas pelos scripts numerados na pasta scripts/. A semente padrão é 42. A versão dos pacotes é limitada em requirements.txt e os testes de preparação são executados no GitHub Actions. Os artefatos reais são gravados em reports/ e models/ após baixar e validar a fonte original.
