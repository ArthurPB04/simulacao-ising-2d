# Secao sugerida: simulacoes computacionais

Foi simulado o modelo de Ising bidimensional em uma rede quadrada L x L, com spins s_i = +/-1,
condicoes periodicas de contorno e interacao apenas entre primeiros vizinhos. A Hamiltoniana usada foi

E = -J sum_<ij> s_i s_j - H sum_i s_i,

com J = 1 e k_B = 1. A atualizacao foi feita pelo algoritmo de Metropolis. Para uma tentativa de inversao
de spin, usou-se Delta E = 2 s_i (J sum_nn s_j + H), aceitando a inversao com probabilidade
min(1, exp(-Delta E / T)).

O parametro de ordem escolhido foi a magnetizacao por sitio em modulo,

|m| = |(1/N) sum_i s_i|.

Foram descartadas 350 varreduras de equilibrio para cada temperatura e, em seguida,
foram usadas 550 varreduras de amostragem, registrando uma medida a cada
5 varreduras. A semente pseudoaleatoria foi 20260704.

Para H/J = 0, as redes 100 x 100 e 120 x 120 mostram queda abrupta da magnetizacao perto da
temperatura critica exata de Onsager, k_B T_c/J = 2.269185. Pela maior inclinacao numerica
da curva da rede 100 x 100, a transicao aparece em torno de k_B T/J ~= 2.30. A diferenca em relacao
ao valor exato e esperada em simulacoes finitas e com tempo de Monte Carlo limitado.

Para H/J = 0.5, 1.0, 1.5 e 2.0, a magnetizacao decai de forma continua e cada vez mais suave com a
temperatura. O campo externo quebra explicitamente a simetria s -> -s e elimina a singularidade de segunda
ordem observada no caso H = 0.
