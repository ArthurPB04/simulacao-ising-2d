# Simulacao do modelo de Ising 2D

Este projeto reproduz os graficos de magnetizacao por sitio do modelo de Ising 2D
no estilo do artigo anexado, usando Monte Carlo com algoritmo de Metropolis.

## Modelo

- Hamiltoniana: `E = -J sum_<ij> s_i s_j - H sum_i s_i`
- Spins: `s_i = +/-1`
- Constantes: `J = 1`, `k_B = 1`
- Contorno: periodico
- Parametro de ordem: `|m| = |sum_i s_i / N|`
- Temperatura critica teorica para `H = 0`: `k_B T_c / J = 2.269185`

## Saidas principais

- `output/graficos/figura1_H0_L100_L120.png`: redes `100 x 100` e `120 x 120`, `H/J = 0`
- `output/graficos/figura2_H0.5_H1.0_L100.png`: rede `100 x 100`, `H/J = 0.5` e `1.0`
- `output/graficos/figura3_H1.5_H2.0_L100.png`: rede `100 x 100`, `H/J = 1.5` e `2.0`
- `output/graficos/figura_resumo_campos_L100.png`: comparacao das curvas em uma figura
- `output/dados/ising_todos_resultados.csv`: tabela completa com medias, erro padrao e energia
- `output/texto/secao_simulacoes.md`: texto curto sugerido para a secao de simulacoes

As mesmas figuras tambem foram salvas em PDF dentro de `output/graficos`.

## Como rerodar

```powershell
& "C:\Users\Guilherme\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" simulacao_ising2d.py --output output --workers 6
```

Para um teste rapido:

```powershell
& "C:\Users\Guilherme\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" simulacao_ising2d.py --quick --output output_quick --workers 6
```

Os defaults finais usam `350` varreduras de equilibrio e `550` de amostragem por temperatura,
medindo a cada `5` varreduras.
