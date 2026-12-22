# Artefatos de modelo

O script de treinamento grava churn_model.joblib nesta pasta após selecionar o algoritmo pela average precision medida na validação cruzada do conjunto de treino e reestimá-lo no treino completo. O pacote serializado contém o pipeline de pré-processamento e o classificador. Por segurança e reprodutibilidade, o artefato não é versionado por padrão; guarde junto com ele as métricas, a versão dos pacotes, a origem e a data da coleta.

Não carregue modelos serializados de fontes desconhecidas. O formato joblib/pickle pode executar código ao ser desserializado.
