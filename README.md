# 💳 Detecção de Fraude em Cartão de Crédito

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ThiagoSameshima/deteccao-fraude-cartao/blob/main/deteccao_fraude_cartao.ipynb)

Projeto do desafio da DIO: treinar e comparar modelos que detectam fraude em transações reais de cartão de crédito, onde **a fraude é rara e a acurácia engana**. O pipeline completo (explorar → preparar → treinar → avaliar → ajustar → explicar) está em um único notebook, com todas as saídas salvas:

📓 **[deteccao_fraude_cartao.ipynb](deteccao_fraude_cartao.ipynb)**

---

## 1. O problema e por que o desbalanceamento muda a avaliação

A base ([creditcard.csv](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv)) tem 284.807 transações de cartões europeus em dois dias de setembro de 2013. `Time` marca o momento, `Amount` o valor, `Class` a resposta (1 = fraude) e `V1`–`V28` são componentes de PCA que anonimizam os dados.

Só **492 transações (0,17%) são fraude**, cerca de 1 para cada 580 normais.

![Distribuição das classes](imagens/01_distribuicao_classes.png)

Um "modelo" que responde **"não é fraude" para tudo** tem **99,83% de acurácia** e não encontra nenhuma fraude. Rodei esse modelo no notebook (`DummyClassifier`) para mostrar a armadilha. Por isso toda a avaliação olha para a **classe fraude**:

| Métrica | Pergunta que responde | Erro que penaliza |
|---|---|---|
| **Recall** | Das fraudes reais, quantas o modelo pegou? | Fraude que passa (prejuízo) |
| **Precisão** | Do que foi marcado como fraude, quanto era fraude mesmo? | Falso alarme (cliente bloqueado à toa) |
| **F1** | Equilíbrio entre as duas | — |
| **PR-AUC** | Qualidade da ordenação por risco, em todos os limiares | — |

A **curva ROC** também engana aqui: o denominador da taxa de falsos positivos são ~57 mil transações normais, então qualquer modelo razoável parece excelente. Pela ROC, o Random Forest (AUC 0,943) seria o *pior* modelo. Pela curva **precisão-recall** ele empata com o XGBoost entre os melhores (AP 0,82, contra 0,70 da Regressão Logística):

![ROC vs PR](imagens/04_roc_vs_pr.png)

## 2. Preparação dos dados

1. **Leitura direto do link** com `pd.read_csv(URL)`. O CSV (~150 MB) **não** está no repositório.
2. **Remoção de 1.081 linhas duplicadas**, para que cópias idênticas não caiam ao mesmo tempo no treino e no teste. Restaram 283.726 linhas e 473 fraudes.
3. **`Amount_log = np.log1p(Amount)`**, porque o valor é muito assimétrico.
4. **`Hora` = hora do dia derivada de `Time`**. `Time` são segundos desde o início da coleta e não generaliza; a hora sim, e as fraudes são proporcionalmente mais comuns de madrugada.
5. **`train_test_split(..., test_size=0.2, stratify=y)`**: treino com 378 fraudes e teste com 95, os dois com 0,167% de fraude.
6. **`StandardScaler` ajustado só no treino**. Na etapa de ajuste ele vai para dentro de um `Pipeline`, que é reajustado a cada fold da validação cruzada.

![Amount e hora](imagens/02_amount_hora.png)

## 3. Comparação dos modelos

Conjunto de teste: **56.746 transações, 95 fraudes**. Métricas da classe fraude (tabela completa em [resultados/comparacao_modelos.csv](resultados/comparacao_modelos.csv)):

| Modelo | Limiar | Recall | Precisão | F1 | PR-AUC | Fraudes pegas | Falsos alarmes |
|---|---|---|---|---|---|---|---|
| Dummy (sempre "normal") | – | 0,000 | 0,000 | 0,000 | – | 0 | 0 |
| Regressão Logística (baseline) | 0,5 | 0,589 | 0,849 | 0,696 | 0,696 | 56 | 10 |
| Pipeline Regressão Logística | 0,3 | 0,642 | 0,836 | 0,726 | 0,696 | 61 | 12 |
| Regressão Logística (`class_weight='balanced'`) | 0,5 | 0,874 | 0,055 | 0,103 | 0,681 | 83 | 1.434 |
| GridSearch Reg. Logística (escolhida pelo recall) | 0,5 | 0,874 | 0,055 | 0,104 | 0,678 | 83 | 1.423 |
| Random Forest (`balanced`) | 0,5 | 0,726 | 0,958 | 0,826 | 0,817 | 69 | 3 |
| Pipeline Random Forest | 0,3 | **0,800** | 0,927 | **0,859** | 0,817 | 76 | 6 |
| XGBoost (`scale_pos_weight`) | 0,5 | 0,789 | 0,852 | 0,820 | 0,819 | 75 | 13 |
| **XGBoost ajustado (GridSearch)** | **0,365** | 0,758 | **0,960** | 0,847 | 0,820 | 72 | **3** |
| Extra Trees (`balanced`) | 0,5 | 0,747 | 0,947 | 0,835 | 0,803 | 71 | 4 |
| HistGradientBoosting (`balanced`) | 0,5 | 0,811 | 0,412 | 0,546 | 0,716 | 77 | 110 |

![Comparação geral](imagens/09_comparacao_geral.png)

**Undersampling × oversampling.** A regra da Expert é testar, então testei. A reamostragem fica dentro de um `Pipeline` do `imbalanced-learn` e só é aplicada ao treino:

| Algoritmo | Estratégia | Recall | Precisão | F1 | Falsos alarmes |
|---|---|---|---|---|---|
| Reg. Logística | sem reamostragem | 0,589 | 0,849 | 0,696 | 10 |
| Reg. Logística | undersampling | 0,874 | 0,050 | 0,094 | 1.584 |
| Reg. Logística | oversampling | 0,874 | 0,055 | 0,104 | 1.416 |
| Reg. Logística | SMOTE | 0,874 | 0,052 | 0,098 | 1.510 |
| XGBoost | sem reamostragem | 0,705 | 0,957 | 0,812 | 3 |
| XGBoost | undersampling | 0,863 | 0,049 | 0,093 | 1.582 |
| XGBoost | oversampling | 0,779 | 0,861 | 0,818 | 12 |
| XGBoost | SMOTE | 0,811 | 0,558 | 0,661 | 61 |

![Reamostragem](imagens/08_reamostragem.png)

**O que aprendi com a comparação**

- **A acurácia não separa os modelos.** Todos ficam entre 97% e 99,96%, inclusive o Dummy.
- **Os modelos de árvore vencem a Regressão Logística** no equilíbrio entre recall e precisão (PR-AUC ≈ 0,82 contra ≈ 0,70).
- **Peso de classe e reamostragem compram recall pagando em precisão.** Na Regressão Logística, as quatro estratégias dão o mesmo recall (0,87), sempre com 1.400 a 1.600 falsos alarmes. O **undersampling** descarta 99,8% dos exemplos normais e derruba a precisão até no XGBoost. O **oversampling** foi o único que aumentou o recall do XGBoost sem destruir a precisão.
- **Escolher hiperparâmetros só pelo recall** (`refit='recall'`) faz o GridSearch preferir sempre o maior peso para a fraude, e o resultado são ~1.400 falsos alarmes.

## 4. Limiar de decisão e o que o SHAP mostrou

### Limiar

- **Regressão Logística:** baixar o limiar de 0,5 para 0,3, como a Expert faz, levou o recall de 0,589 para 0,642 (+5 fraudes, +2 falsos alarmes).
- **Random Forest:** com 0,3 o recall foi de 0,726 para **0,800** (+7 fraudes, +3 falsos alarmes). Foi o maior ganho de limiar do projeto.
- **XGBoost ajustado:** **limiar escolhido = 0,365**. Não escolhi esse valor olhando o teste. Usei probabilidades *out-of-fold* do treino (`cross_val_predict`, 5 folds) e peguei o limiar que maximiza o **F2**, uma variação do F1 que dá o dobro de peso ao recall, porque perder uma fraude costuma custar mais que um falso alarme. No teste, ele pega 72 de 95 fraudes com só **3 falsos alarmes em 56 mil transações**. As probabilidades desse modelo saem muito polarizadas (perto de 0 ou de 1), então qualquer limiar entre 0,1 e 0,9 dá quase o mesmo resultado.

![Limiar XGBoost](imagens/06_limiar_xgboost.png)

> Se a prioridade absoluta for recall, o **Random Forest com limiar 0,3** pega 4 fraudes a mais (76), ao custo de 3 falsos alarmes extras. Com só 95 fraudes no teste, cada fraude vale ~1 ponto de recall, então diferenças de 2 a 4 fraudes entre os melhores modelos estão dentro da variação esperada.

### SHAP

![SHAP beeswarm](imagens/11_shap_beeswarm.png)

- **V14 é, de longe, o principal sinal.** Valores muito negativos empurram fortemente para fraude. Depois vêm **V4** (alto → fraude), **V12** e **V10** (baixos → fraude) e **V11** (alto → fraude). A importância nativa do Random Forest e do XGBoost aponta as mesmas variáveis ([imagens/10_importancia_variaveis.png](imagens/10_importancia_variaveis.png)).
- `Amount_log` e `Hora` pesam pouco. O valor da transação, sozinho, diz pouco sobre fraude.
- **Uma fraude detectada** (probabilidade 1,00): só o V14 = −8,9 somou +7 em *log-odds*, seguido de V12, V10 e V4.
- **Uma fraude que escapou** (probabilidade 0,36): tinha V4 alto, mas V14 só moderadamente negativo e V12 perto de zero. Nos sinais mais fortes ela parecia uma transação normal.

| Fraude detectada | Fraude que escapou |
|---|---|
| ![waterfall TP](imagens/13_shap_waterfall_fraude.png) | ![waterfall FN](imagens/14_shap_waterfall_fraude_perdida.png) |

Como V1–V28 vêm de PCA, não dá para dizer o que "V14" significa no negócio. Mesmo assim, o SHAP permite auditar cada alerta e mostrar ao analista quais sinais levaram ao bloqueio.

## 5. O que mudei em relação ao que a Expert fez

| Expert | Neste projeto | Por quê |
|---|---|---|
| Usa a base como veio | **Removi 1.081 duplicatas** | Evita que a mesma transação apareça no treino e no teste |
| `Amount` → log | log + **hora do dia** no lugar de `Time` bruto | `Time` só conta segundos desde o início da coleta |
| Limiar 0,5 → 0,3 fixo | Testei 0,3 e também **escolhi o limiar por validação cruzada (máx. F2)** | Escolher o limiar olhando o teste é vazamento |
| GridSearch pelo recall | Fiz pelo recall na Reg. Logística e mostrei o efeito colateral. No XGBoost, **hiperparâmetros pelo PR-AUC e limiar separado** | O peso de classe só desloca o ponto de corte; recall a 0,5 mistura duas decisões |
| Sugestão: RF no Pipeline com limiar | ✅ Feito: limiares 0,5 / 0,4 / 0,3 / 0,2 | Foi o melhor F1 do projeto (0,859) |
| Sugestão: under × oversampling | ✅ Undersampling, oversampling e SMOTE em Reg. Logística e XGBoost | Ver tabela acima |
| Sugestão: ampliar o GridSearch | ✅ 24 combinações no XGBoost (árvores, profundidade, *learning rate*, `scale_pos_weight`) | — |
| Sugestão: variáveis de tempo | ✅ `n_trans_60s`, `delta_t_anterior`, `media_valor_10min`, `razao_valor_media` | Ganho irrelevante: sem ID do cartão não dá para ver o comportamento individual |
| Sugestão: outros modelos | ✅ Extra Trees e HistGradientBoosting | — |
| Explicação | Além da importância e do beeswarm, **waterfall de uma fraude detectada e de uma que escapou** | Entender o erro é tão útil quanto entender o acerto |

## Estrutura do repositório

```
├── deteccao_fraude_cartao.ipynb   # notebook completo, com saídas
├── requirements.txt               # dependências
├── resultados/
│   └── comparacao_modelos.csv     # métricas de todos os experimentos
└── imagens/                       # gráficos gerados pelo notebook (usados neste README)
```

## Como executar

**Google Colab:** clique no botão "Abrir no Colab" no topo e use *Ambiente de execução → Executar tudo*. As bibliotecas que faltarem são instaladas na primeira célula.

**Localmente:**

```bash
git clone https://github.com/ThiagoSameshima/deteccao-fraude-cartao.git
cd deteccao-fraude-cartao
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook deteccao_fraude_cartao.ipynb
```

O notebook baixa o dataset pela URL e roda do início ao fim em ~5 minutos num notebook com 12 núcleos.

**Ambiente usado:** Python 3.12, pandas 3.1, scikit-learn 1.10, XGBoost 3.4, imbalanced-learn 0.14, SHAP 0.54.

## Próximos passos

- Validação temporal: treinar no 1º dia e testar no 2º.
- Calibrar as probabilidades e definir o limiar pelo custo financeiro (valor médio da fraude × custo de um falso alarme).
- Testar LightGBM e CatBoost.
