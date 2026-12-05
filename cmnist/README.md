# Colored MNIST, fase final (Pessoa B)

Fishr treinado sobre 5 divisões do treino (`true`, `random`, `erm_errors`, `eiil`, `fishr_ei`),
3 níveis de ruído nas etiquetas (0.05, 0.10, 0.25) e 10 seeds. Tudo corre no ambiente principal
(`environment.yml`, torch atual); não é preciso o ambiente antigo do Fishr nem o BackPACK.

## Correr, por ordem

```
conda activate taac-fishr-ei
python cmnist/reference.py            # 1. ERM de referência -> data/cmnist/ref_{ruído}_{seed}.npz (39 modelos)
python cmnist/select_inference.py     # 2. escolhe passos e lr do EIIL e do Fishr-EI -> results/cmnist/inference_hparams.json
python cmnist/run_grid.py             # 3. grelha 5 x 3 x 10 -> results/raw/cmnist.csv
python cmnist/xai.py                  # 4. contrafactual de cor e árvore substituta -> results/cmnist/xai.csv e results/xai/cmnist_xai.csv
python cmnist/figures.py              # 5. figuras e tabela -> results/figures/cmnist_*
```

O `run_grid.py` retoma onde parou e não refaz células que já estão no CSV (`--overwrite` para refazer).
Antes da primeira corrida, `results/raw/cmnist.csv` não pode ter as linhas do Checkpoint 2
(estão em `results/cmnist/checkpoint2_sweep.csv`). O MNIST é lido de `~/datasets/mnist`
(o mesmo sítio que o script oficial) ou de `$MNIST_ROOT`.

Smoke test rápido (segundos, resultados sem significado):
`--steps 3` no `reference.py` e `--fishr-steps 3` nos outros dois.

## Protocolo

- **Dados**: os do script oficial do Fishr (setup do IRM): ambientes de treino com ruído de cor
  0.2 e 0.1, teste com 0.9, imagens 14x14 com 2 canais. Gerados por `common.make_data(ruído, seed)`,
  determinístico: as 5 divisões de um par (ruído, seed) usam exatamente os mesmos exemplos, por isso
  as comparações por seed são emparelhadas. A mesma seed dá trocas de etiqueta encaixadas entre
  níveis de ruído.
- **Validação**: 10% de cada ambiente de treino (`is_val`). O Fishr e o ERM de referência treinam nos
  outros 90%.
- **Fishr**: hiperparâmetros do artigo (hidden 390, lr 4.9e-4, L2 1.1e-3, λ 91257, annealing 190,
  501 passos), ciclo de treino igual ao script oficial. O gradiente por exemplo da última camada usa
  a forma fechada (p − y)·[z, 1]; difere do BackPACK em 3e-8 (verificado). `train_acc` é sobre todos os
  exemplos de treino juntos, igual para todas as divisões.
- **ERM de referência**: mesmo MLP e calendário, sem penalização, nos ambientes verdadeiros (como no
  EIIL). Treino 0.869 / teste 0.155 a ruído 0.25, seed 0 (artigo: 86.4 / 14.0).
- **EIIL**: reimplementado em `splits.py` igual a `split_data_opt` do repo `ecreager/eiil`
  (maximiza a penalização IRMv1 com o ERM fixo; a derivada em relação à escala sai em forma fechada).
- **Pureza da partição**: `partition_purity(divisão, true_env)` do `shared/fishr_ei.py`, nos exemplos de
  treino, como no resto do grupo (coluna `partition_purity` de `results/raw/cmnist.csv`). Atenção: no
  CMNIST os dois ambientes do benchmark diferem só no ruído de cor (0.2 vs 0.1) e são quase
  indistinguíveis exemplo a exemplo, por isso qualquer divisão inferida fica perto de 0.5–0.55 nesta
  medida. A pureza contra os grupos *cor concorda / discorda da etiqueta* (a divisão ideal para a
  invariância) está em `results/cmnist/split_stats.csv` (`purity_color_group`) e na figura
  `cmnist_purity_color_vs_noise`. `cmnist/migrate_common_format.py` converteu a grelha já corrida para
  esta definição e para `setting` numérico (0.05 / 0.1 / 0.25), sem voltar a treinar.
- **Colapso**: divisão com menos de 5% do treino num grupo. Treina-se e reporta-se na mesma, marcada em
  `results/cmnist/split_stats.csv`; não se remove a seed.

## Regra de escolha dos hiperparâmetros da inferência (EIIL e Fishr-EI)

Só se usa a validação e só as seeds de seleção 100, 101 e 102, que não entram na grelha. Nem o teste
nem os ambientes verdadeiros entram na escolha.

1. Para cada candidato (passos × lr), infere-se a divisão sobre treino + validação, treina-se o Fishr
   no treino e mede-se a exatidão em cada grupo da validação.
2. Critério: **pior exatidão de grupo na validação**, sobre os grupos de todas as partições obtidas
   sem etiquetas de ambiente para esse método (os dois grupos de cada candidato e os acertos/erros do
   ERM de referência). Grupos com menos de 5% da validação não contam.
3. Candidatos que colapsam (grupo com menos de 5% do treino) não podem ser escolhidos.
4. Escolhe-se, por ruído e por método, o candidato com melhor média nas 3 seeds; empate → menos passos.

Candidatos por defeito: EIIL passos {1000, 10000} × lr {1e-3, 1e-2} (10000 e 1e-3 são os do repo
oficial). O Fishr-EI do `shared/fishr_ei.py` é uma procura combinatória que converge sozinha e ignora
o lr, por isso não tem hiperparâmetros a escolher: corre com um só candidato (100 passos máx.).

Porquê este critério: a exatidão média na validação favorece modelos que usam a cor (a cor prevê
80–90% do treino), e a pior exatidão só nos grupos do próprio candidato favorece divisões quase
aleatórias, cujos grupos são fáceis. Medir todos os modelos também nos grupos de erro do ERM, que não
precisam de etiquetas de ambiente, penaliza quem depende da cor.

## Ficheiros

| Ficheiro | Conteúdo |
|---|---|
| `common.py` | dados, MLP, Fishr em forma fechada, constantes (ruídos, seeds, hiperparâmetros) |
| `reference.py` | ERM de referência e `.npz` com `grads`, `logits`, `pred`, `y`, `true_env`, `group`, `is_val` |
| `splits.py` | as 5 divisões, EIIL, pureza; chama `shared/fishr_ei.py` |
| `select_inference.py` | regra acima |
| `run_grid.py` | grelha final e predições para o XAI |
| `xai.py` | contrafactual de cor (fração de predições que mudam) e árvore de profundidade 2 sobre (cor, dígito < 5) |
| `figures.py` | exatidão de teste e pureza vs ruído (IC a 95%), tabela com G |
| `random_envs.py` | Checkpoint 2: Fishr oficial com ambientes baralhados |

Resultados do Checkpoint 2: `results/cmnist/fishr_reproduction.md` e `results/cmnist/checkpoint2_sweep.csv`
(métodos com outros nomes; já não está em `results/raw/` para não se misturar com a grelha final).
