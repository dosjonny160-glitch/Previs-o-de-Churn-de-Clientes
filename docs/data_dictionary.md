# Dicionário de dados — Telco Customer Churn

A fonte principal é o dataset Telco Customer Churn publicado no Kaggle por BlastChar. O arquivo de referência possui 7.043 registros e 21 colunas. Cada linha representa um cliente do conjunto. A página da fonte descreve os campos e o alvo Churn.

| Campo | Tipo esperado | Descrição operacional |
|---|---|---|
| customerID | texto | Identificador do registro/cliente. Usado para rastrear resultados, nunca como preditor. |
| gender | categórico | Categoria de gênero registrada na amostra. |
| SeniorCitizen | inteiro/categórico binário | Indicador binário de cliente classificado como SeniorCitizen na base. |
| Partner | categórico | Indica se há parceiro(a), segundo a base. |
| Dependents | categórico | Indica dependentes segundo a base. |
| tenure | inteiro | Tempo de relacionamento em meses. |
| PhoneService | categórico | Indica serviço telefônico. |
| MultipleLines | categórico | Indica múltiplas linhas ou ausência de serviço telefônico. |
| InternetService | categórico | Categoria de serviço de internet (DSL, Fiber optic ou No). |
| OnlineSecurity | categórico | Serviço de segurança online ou ausência de serviço de internet. |
| OnlineBackup | categórico | Serviço de backup online ou ausência de serviço de internet. |
| DeviceProtection | categórico | Proteção de dispositivo ou ausência de serviço de internet. |
| TechSupport | categórico | Suporte técnico ou ausência de serviço de internet. |
| StreamingTV | categórico | Serviço de streaming de TV ou ausência de serviço de internet. |
| StreamingMovies | categórico | Serviço de streaming de filmes ou ausência de serviço de internet. |
| Contract | categórico | Modalidade de contrato (mês a mês, um ano ou dois anos). |
| PaperlessBilling | categórico | Indica faturamento sem papel. |
| PaymentMethod | categórico | Forma de pagamento registrada. |
| MonthlyCharges | decimal | Valor de cobrança mensal no contexto da amostra. |
| TotalCharges | decimal/texto na origem | Total de cobranças acumuladas; a origem pode conter campos vazios. |
| Churn | categórico binário | Alvo: Yes (1) e No (0). |

## Convenções de tratamento

- customerID é removido da matriz de preditores depois da verificação de unicidade.
- Churn é convertido de Yes/No para 1/0.
- SeniorCitizen, tenure e MonthlyCharges são convertidos para numérico.
- TotalCharges é convertido para numérico; campos vazios são tratados como zero somente quando tenure = 0 nas observações afetadas.
- Categorias como No phone service e No internet service são mantidas como níveis explícitos; não são transformadas em valor ausente.
- Colunas categóricas ausentes são imputadas pelo valor mais frequente no pipeline.
- Atributos com nomes e significado do dataset são mantidos em inglês para facilitar correspondência com a fonte original.

## Observação sobre o escopo

Os nomes e descrições representam a semântica fornecida pela página do conjunto. Não devem ser extrapolados para definições regulatórias de idade, gênero, valor faturado ou comportamento de clientes de uma empresa real.
