# Rainfall Prediction Classifier

Projeto final de Machine Learning: classificador que prevê se vai chover hoje na região de Melbourne (Austrália) a partir de dados históricos de clima do Australian Bureau of Meteorology.

## Visão geral

- **Dados:** dataset `weatherAUS` (2008–2017), filtrado para a região de Melbourne (Melbourne, Melbourne Airport, Watsonia).
- **Engenharia de atributos:** criação da feature `Season` a partir da data, renomeação das colunas de chuva para evitar *data leakage*.
- **Pré-processamento:** `StandardScaler` para variáveis numéricas e `OneHotEncoder` para categóricas, combinados em um `ColumnTransformer`.
- **Modelos:** `RandomForestClassifier` e `LogisticRegression`, ambos otimizados com `GridSearchCV` e validação cruzada estratificada.
- **Avaliação:** acurácia, classification report, matriz de confusão e importância das variáveis.

## Resultados

| Modelo | Acurácia (teste) | Recall (chuva) |
|--------|------------------|----------------|
| Random Forest | ~0.84 | ~0.51 |
| Logistic Regression | ~0.83 | ~0.51 |

A variável mais relevante para prever chuva é a **umidade às 15h (Humidity3pm)**. O dataset é desbalanceado (~76% sem chuva / ~24% com chuva), então o foco da análise vai além da acurácia, observando precisão e recall da classe "chuva".

## Como executar

```bash
pip install numpy pandas matplotlib scikit-learn seaborn
jupyter notebook FinalProject_AUSWeather.ipynb
```

## Stack

Python · pandas · scikit-learn · matplotlib · seaborn
