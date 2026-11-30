---
title: "Como escolher compile buckets no vLLM-TorchTPU: um guia prático com TPU gratuita do Colab"
published: false
description: "Por que a TPU faz padding nas suas requisições, como medir o custo disso e como escolher buckets melhores com 30 linhas de Python. Inclui o erro que deixou minha primeira tentativa duas vezes mais lenta."
tags: tpu, vllm, llm, python
---

<!-- Imagens: depois que o repositório existir, troque docs/img/... por https://raw.githubusercontent.com/<USUARIO>/vllm-torchtpu-workload-buckets/main/docs/img/... -->

Quando você serve um modelo de linguagem numa TPU, toda requisição é discretamente **arredondada para cima** até um tamanho fixo antes de rodar. Um prompt de 70 tokens vira um passo de 128. Esses tamanhos fixos se chamam *compile buckets*, e o vLLM-TorchTPU escolhe por você: 16, 32, 64 e assim por diante até 2048. Ninguém perguntou como é o *seu* tráfego.

Neste guia você vai medir quanto esses buckets custam numa TPU de verdade, escolher buckets melhores com um otimizador curto e ver onde isso dá errado. Tudo roda numa **TPU v5e-1 gratuita do Colab**, sem créditos de nuvem.

**O que você vai aprender**

- por que a TPU precisa de buckets e quanto o padding custa
- como medir o tempo de cada bucket
- como escolher buckets com programação dinâmica
- o erro que deixou minha primeira tentativa **84% mais lenta**, e a correção
- quando buckets customizados valem a pena e quando não valem

**O que você precisa:** uma conta Google (para o Colab) e Python básico. Não precisa de experiência com TPU.

## O plano

![Quatro passos: medir o tempo de passo de cada bucket, amostrar tamanhos de passo das cargas, escolher buckets com programação dinâmica, servir e comparar](https://raw.githubusercontent.com/ahirtonlopes/vllm-torchtpu-workload-buckets/main/docs/img/p2_process.png)

## 1. Por que existem buckets

A TPU executa programas compilados pelo XLA para um *formato de tensor específico*. Um formato novo exige uma nova compilação, que leva de segundos a minutos. Um servidor não pode fazer isso no meio de uma requisição, então o vLLM-TorchTPU compila um conjunto pequeno de formatos na partida e arredonda cada passo do escalonador para o mais próximo.

![Um prompt de 70 tokens arredondado para um bucket de 128, com 58 posições desperdiçadas](https://raw.githubusercontent.com/ahirtonlopes/vllm-torchtpu-workload-buckets/main/docs/img/p2_padding_diagram.png)

A troca:

| mais buckets | menos buckets |
|---|---|
| menos padding por passo | mais padding por passo |
| partida mais lenta, mais memória de compilação | partida mais rápida, menos memória |

O conjunto padrão dobra de 16 até `max_num_batched_tokens`. Ele não depende da sua carga.

> **Duas palavras que aparecem muito.** *Prefill* é o passo que lê o prompt inteiro. *Decode* é cada passo seguinte, que produz mais um token. Uma requisição é um prefill seguido de vários decodes.

## 2. Preparação

O notebook `notebooks/01_buckets_colab_v5e1.ipynb` faz tudo abaixo. Abra no Colab, troque o runtime para **TPU v5e-1** e rode em ordem. Ele instala o `vllm-torchtpu==0.33.0` num virtualenv Python 3.12 (o log do servidor das minhas rodadas mostrou o engine vLLM 0.33.0) e imprime as versões instaladas. Usei o `Qwen/Qwen3-0.6B`, um modelo pequeno que sobe rápido, com:

```bash
vllm serve Qwen/Qwen3-0.6B --max-model-len 4096 --max-num-batched-tokens 2048 --no-enable-prefix-caching
```

Os prompts são ids de token aleatórios, únicos por requisição, então cache nunca ajuda, e cada requisição gera 8 tokens (1 passo de prefill e 7 de decode).

Cada configuração reinicia o servidor, faz um aquecimento descartado e depois três repetições; todo número abaixo é a mediana das três. O tempo até o primeiro token (TTFT) é medido uma requisição por vez, a vazão com 8 requisições simultâneas.

Testei três tipos de tráfego, com 60 requisições separadas cada (o otimizador treina com outra amostra):

| carga | tamanho do prompt (tokens) |
|---|---|
| chat | curto, mediana de uns 80 |
| RAG | em torno de 1.400 |
| extração de documentos | em torno de 1.700 (sintética, veja Limites) |

## 3. Passo 1: meça quanto cada bucket custa

Envie um prompt que enche exatamente cada bucket, um por vez, e tome a mediana do tempo até o primeiro token.

![Tempo de passo de cada bucket padrão: 6,6 ms com 16 tokens, 8,4 ms com 256, 27,6 ms com 2048](https://raw.githubusercontent.com/ahirtonlopes/vllm-torchtpu-workload-buckets/main/docs/img/p2_bucket_time.png)

Esta é a observação central. De 16 a 256 tokens o tempo varia menos de 2 ms. De 256 a 2048 ele triplica. Contar *tokens* de padding superestima o custo na faixa pequena, que é justamente onde moram os prompts curtos e os passos de decode. (A leitura de 32 fica acima da de 64; trato como ruído.)

**Ponto de checagem:** o notebook imprime uma linha por bucket, `bucket 16: 6.6 ms`, ... Você deve ver um começo plano e um fim íngreme.

## 4. Passo 2: escolha buckets com programação dinâmica

A ideia em palavras simples: dado o custo de cada tamanho candidato e uma amostra de tamanhos reais de passo, escolher K buckets que deixam o custo total esperado o menor possível. É o problema clássico de "dividir uma lista ordenada em K grupos".

<details>
<summary>O otimizador (cerca de 25 linhas de Python)</summary>

```python
def optimize(lengths, k, cost, step=16, maxb=2048):
    cand = list(range(step, maxb + 1, step)); n = len(cand)
    pref = [0] * (maxb + 1)                     # quantos passos são <= cada tamanho
    for L in lengths: pref[min(L, maxb)] += 1
    for i in range(1, maxb + 1): pref[i] += pref[i - 1]
    c = [cost(b) for b in cand]
    dp = [[float("inf")] * n for _ in range(k + 1)]
    par = [[-1] * n for _ in range(k + 1)]
    for j in range(n): dp[1][j] = c[j] * pref[cand[j]]
    for kk in range(2, k + 1):
        for j in range(n):
            for i in range(j):
                v = dp[kk - 1][i] + c[j] * (pref[cand[j]] - pref[cand[i]])
                if v < dp[kk][j]: dp[kk][j], par[kk][j] = v, i
    out, j = [], n - 1
    for kk in range(k, 0, -1): out.append(cand[j]); j = par[kk][j]
    return sorted(out)
```

</details>

`cost(b)` é o tempo medido no Passo 1, interpolado entre os buckets medidos. Passe o resultado ao servidor:

```bash
vllm serve Qwen/Qwen3-0.6B ... --compilation-config '{"compile_sizes": [16, 1024, 1232, ...]}'
```

## 5. Passo 3: o erro

Meu primeiro otimizador só via os **tamanhos dos prompts**. Para a carga RAG ele escolheu `[928, 1104, 1280, 1424, 1568, 1712, 1856, 2048]`: nenhum bucket pequeno, porque nenhum prompt é pequeno. O tempo até o primeiro token melhorou. Depois olhei a latência total.

![Para onde vai o tempo de uma requisição RAG: o otimizador só de prompts deixa os sete passos de decode bem mais lentos](https://raw.githubusercontent.com/ahirtonlopes/vllm-torchtpu-workload-buckets/main/docs/img/p2_prefill_decode.png)

![Com um otimizador só de prompts, o TTFT do RAG cai de 25 para 22 ms mas a latência total sobe de 44 para 80 ms](https://raw.githubusercontent.com/ahirtonlopes/vllm-torchtpu-workload-buckets/main/docs/img/p2_decode_trap.png)

O motivo: depois do prompt, cada token gerado é um passo de decode com poucos tokens, e ele é arredondado para o **menor** bucket. Com 928 como o menor, cada passo de decode custou uns 15 ms em vez de 7.

**A correção:** treinar o otimizador no que o servidor realmente escalona. Para cada requisição acrescentei à amostra 7 passos de decode de lote 4. O resultado do RAG agora mantém um bucket de 16 tokens:

```
rag  [16, 1024, 1232, 1392, 1536, 1696, 1856, 2048]
doc  [16, 1440, 1536, 1648, 1744, 1840, 1936, 2048]
chat [16, 64, 128, 208, 320, 512, 944, 2048]
```

![Os buckets padrão, os só de prompt e os que enxergam o decode sobre uma carga RAG amostrada](https://raw.githubusercontent.com/ahirtonlopes/vllm-torchtpu-workload-buckets/main/docs/img/p2_bucket_sets.png)

A lição vale além de TPUs: **otimize a requisição inteira, não só a parte em que você estava pensando.**

## 6. Resultados

Comparação na carga RAG, contra as duas opções embutidas. `TPU_TOKEN_BUCKET_EXTRA=384,768,1536` adiciona três buckets; `TPU_TOKEN_BUCKET_LINEAR=1` adiciona quatro (mais sobre isso adiante).

![Resultados do RAG: os 8 buckets escolhidos chegam a 20,8 ms até o primeiro token contra 25,3 ms do padrão, empatando com o LINEAR de 12 buckets](https://raw.githubusercontent.com/ahirtonlopes/vllm-torchtpu-workload-buckets/main/docs/img/p2_rag_options.png)

| configuração (buckets) | TTFT ms | latência ms | req/s (8 simultâneas) | partida s | compilação s |
|---|---|---|---|---|---|
| padrão (8) | 25,3 | 43,5 | 57,3 | 310 | 202 |
| EXTRA (11) | 21,7 | 40,7 | 58,2 | 315 | 261 |
| LINEAR (12) | 21,2 | 39,2 | 59,3 | 340 | 286 |
| **escolhidos (8)** | **20,8** | 39,8 | 58,6 | 215 | 175 |

- **RAG:** 18% mais rápido até o primeiro token e 8,5% menos latência que o padrão, dentro do ruído do LINEAR, com 8 buckets em vez de 12. As faixas de TTFT entre repetições não se sobrepõem (0,0204 a 0,0211 s contra 0,0252 a 0,0254 s).
- **Extração de documentos:** cerca de 6,6% mais rápido até o primeiro token; vazão dentro do ruído.
- **Chat:** nenhuma diferença distinguível do ruído entre execuções (a vazão do próprio padrão varia de 123 a 154 req/s).

### O preço de ajustar para uma carga só

![Prompts curtos de chat: 8,7 ms com os buckets padrão, 14,2 ms com buckets ajustados para RAG, 17,8 ms com buckets ajustados para documentos](https://raw.githubusercontent.com/ahirtonlopes/vllm-torchtpu-workload-buckets/main/docs/img/p2_chat_tradeoff.png)

Buckets ajustados para prompts longos fazem os prompts curtos caírem no menor bucket grande. A vazão no chat caiu 17% com os buckets de RAG e 29% com os de documentos. Se o seu tráfego é misto, "melhor para uma carga" é uma regressão para outra.

## 7. Vale a pena?

- **Seu tráfego é dominado por uma faixa de tamanho de prompt** (um sistema de RAG, um pipeline de documentos): vale tentar, e custa uma rodada de notebook de 45 minutos.
- **Seu tráfego é misto, ou na maior parte curto:** mantenha o padrão, ou acrescente alguns buckets com `TPU_TOKEN_BUCKET_EXTRA` e meça.
- **Sempre** inclua os passos de decode ao otimizar, e sempre meça de novo no seu modelo: o meu é minúsculo e os ganhos são de milissegundos.

## 8. Onde a documentação e o código divergem

- `TPU_TOKEN_BUCKET_LINEAR=1` é documentado como usar buckets lineares *em vez dos* exponenciais. O log do servidor mostra `[16, 32, 64, 128, 256, 512, 768, 1024, 1280, 1536, 1792, 2048]`: ele **adiciona** 768, 1280, 1536 e 1792 aos oito padrões.
- Com `compile_sizes` definido pelo usuário, o servidor não imprime a linha `Using token paddings` que imprime nos outros casos, então não dá para confirmar pelo log quais buckets estão ativos. Meus números de padding e latência batem com os buckets pedidos, mas é evidência indireta.
- Não abri esses pontos no upstream; os passos para reproduzir são os comandos acima.

## 9. Limites

- **A distribuição de documentos é sintética** (média de 1.700 tokens). As primeiras páginas reais de artigos científicos brasileiros do meu projeto companheiro têm mediana perto de 1.250, então os buckets ajustados para documentos miram uma distribuição diferente da real.
- As distribuições de tamanho de passo são **suposições amostradas**, não traços de um escalonador em execução, e o termo de decode (7 passos, lote 4) também é suposição.
- Um modelo pequeno num chip pequeno. A **memória** de compilação não foi medida, e não sei explicar por que as configurações otimizadas partiram mais rápido (185 a 225 s) que as outras (310 a 340 s); meu palpite é cache de compilação.
- Sem perfil do XProf neste projeto. Os tempos de passo vêm de medição direta.

## 10. Reproduza

Código, notebook e resultados brutos: https://github.com/ahirtonlopes/vllm-torchtpu-workload-buckets. Abra `notebooks/01_buckets_colab_v5e1.ipynb` no Colab com runtime **TPU v5e-1** e rode de cima a baixo (cerca de 45 minutos; cada configuração reinicia o servidor). Os resultados brutos estão em `results/`, e `tools/make_figures.py` refaz todos os gráficos deste artigo.

## Glossário

- **Compile bucket:** número fixo de tokens para o qual o servidor foi compilado. Cada passo é arredondado para o bucket mais próximo acima.
- **Padding:** as posições não usadas de um passo arredondado.
- **Prefill / decode:** ler o prompt / produzir cada token seguinte.
- **TTFT:** tempo até o primeiro token, quanto o usuário espera antes de ver algo.
- **XLA:** o compilador que transforma o modelo num programa de TPU para um formato específico.

*#TorchTPUSprint*
