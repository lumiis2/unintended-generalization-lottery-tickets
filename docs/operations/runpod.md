# Runpod — contexto e operação do projeto

Última atualização: 2026-10-03.

Este documento registra como o Runpod se encaixa no projeto. Ele não contém
credenciais, IDs privados ou detalhes de cobrança. A infraestrutura do laboratório
será documentada separadamente quando suas instruções estiverem disponíveis.

## Papel no projeto

O computador local será usado para desenvolvimento leve, organização, análise de
resultados e testes unitários. Treinamento, inferência em escala, coleta de ativações
e intervenções mecanísticas em LLMs serão executados em GPUs remotas, inicialmente
via Runpod ou pela infraestrutura do laboratório.

O código experimental deve continuar independente do provedor. Configuração de
hardware, caminhos de storage e launchers pertencem à camada de execução, não à
lógica científica.

## Estado do onboarding do agente

Seguindo o guia oficial `https://docs.runpod.io/agent-setup.md`:

- Skills oficiais instaladas globalmente em `~/.agents/skills`.
- Marketplace oficial registrado no Codex como `runpod`.
- Plugin `runpod@runpod` 1.4.0: instalado e habilitado.
- MCP do Runpod: registrado e habilitado em `https://mcp.getrunpod.io/`; login OAuth
  concluído com sucesso em 2026-10-02. O comando `codex mcp list` ainda exibe
  `Auth: Unknown`, portanto falta confirmar uma chamada real em uma nova sessão.
- `runpodctl`, Flash SDK e API keys: não instalados/configurados, conforme orientação
  do guia; devem ser adicionados apenas quando uma tarefa concreta exigir.

O instalador atual encontrou oito skills: `runpod`, `runpod-mcp`, `runpodctl`,
`flash`, `runpod-usage`, `companion-clis`, `runpod-migrate` e `runpod-templates`.

### Conexão com o workspace do grupo

**[Verificado em 2026-10-03, somente leitura]** O MCP autenticado retornou os mesmos
três Pods e o mesmo network volume de 300 GB visíveis no console do workspace do
grupo. Isso confirma que o Codex está conectado ao workspace correto, e não à conta
pessoal vazia observada anteriormente. Nenhum recurso foi criado ou modificado.

O billing do workspace reportou USD 61.52 no mês corrente até a consulta. Esse valor
é gasto acumulado, não saldo/crédito restante. O saldo exibido no console deve ser
tratado separadamente.

**[Segurança]** A leitura de Pods pode devolver variáveis de ambiente. Nunca registrar
seus valores em logs ou documentos. Alguns recursos do grupo usam credenciais em texto
direto; preferir Runpod Secrets e rotacionar credenciais expostas quando coordenado
com seus proprietários.

## Princípios operacionais

- Escrever sempre **Runpod**, e não a grafia antiga “RunPod”.
- Nunca versionar API keys, tokens de Hugging Face, chaves SSH ou arquivos `.env`.
- O OAuth do MCP é suficiente para operações simples pelo Codex. Para CLI, SSH e
  transferência de arquivos, usar uma `RUNPOD_API_KEY` configurada com segurança;
  OAuth do MCP não autentica automaticamente essas ferramentas.
- Não criar, iniciar, redimensionar ou apagar Pods sem uma tarefa explícita e sem
  confirmar GPU, storage e impacto de custo.
- Manter datasets, checkpoints e resultados importantes em storage persistente;
  o filesystem efêmero do Pod não é fonte de verdade.
- Salvar resultados incrementalmente para sobreviver a interrupções e preempções.
- Registrar imagem/container, versões CUDA/PyTorch, tipo de GPU, VRAM, seed, commit,
  config e duração de cada execução.
- Separar cache de modelos, datasets imutáveis, checkpoints e resultados finais.
- Tornar jobs retomáveis a partir de checkpoints e idempotentes quando possível.

## Política de custo e prevenção de gastos acidentais

Estas regras são obrigatórias para este projeto, salvo autorização explícita da
pesquisadora para uma exceção.

### Antes de criar ou iniciar um Pod

- Declarar, no chat e no registro do experimento: objetivo, GPU/região, preço por
  hora consultado no momento, horas máximas, custo máximo aproximado, disco/volume e
  critério de interrupção.
- Obter aprovação explícita antes de qualquer ação que possa iniciar cobrança de GPU.
  Criar, iniciar, reiniciar ou redimensionar um Pod conta como ação cobrável.
- Fazer primeiro o menor smoke test capaz de validar modelo, VRAM, ambiente e comando;
  não usar a execução científica completa para descobrir erro de instalação.
- Preferir a GPU mais barata que preserve o protocolo. Não trocar para uma GPU mais
  cara apenas para reduzir tempo sem comparar custo total e justificar a escolha.
- Dar ao recurso um nome rastreável, por exemplo `spar-sl-qwen7b-seed47`, nunca um
  nome genérico automático.

### Durante a execução

- Verificar, nos primeiros minutos, logs de GPU/VRAM, modelo, commit, config, batch
  size, checkpoints e avanço real de geração ou treino. Um Pod marcado como
  “Running” não prova que o experimento está funcionando.
- Definir e monitorar um prazo de saúde: se o processo não avançar, houver erro de
  configuração, ou a estimativa exceder o orçamento, parar o Pod antes de depurar.
- Executar processos desacoplados da sessão SSH e salvar checkpoints/logs
  incrementalmente em storage persistente; perda de conexão local não deve manter
  uma GPU ociosa ou destruir progresso.
- Nunca deixar um Pod ligado apenas para “ver depois”. A GPU continua sendo cobrada
  mesmo quando o programa terminou ou está ocioso.

### Ao terminar, falhar ou pausar

- Confirmar que logs, métricas, manifestos e checkpoints necessários foram copiados
  para Network Volume, storage externo ou outro local persistente antes de encerrar.
- Parar o Pod imediatamente após a coleta/validação dos artefatos. Para eliminar
  cobrança futura de GPU e disco de container, excluir o Pod quando ele não for mais
  necessário; preservar somente volumes deliberadamente escolhidos.
- Conferir no console que o recurso está parado/excluído e que o custo de GPU é
  `USD 0.00/h`. Volumes e discos persistentes podem continuar cobrando mesmo sem GPU.
- Registrar hora de início/fim, tipo de GPU, custo estimado/observado, motivo de
  parada, commit/config e localização dos artefatos.

### Papel do agente

- O agente deve informar custo estimado e pedir aprovação antes de qualquer Pod
  cobrável; não deve inferir autorização a partir de uma conversa sobre possibilidades.
- O agente deve confirmar em logs o início correto e, ao final, confirmar o
  desligamento/estado do recurso. Em caso de erro, deve priorizar parar o recurso e
  preservar os artefatos antes de diagnosticar.
- O laboratório é a opção padrão para execuções longas sem necessidade de hardware
  específico; Runpod é usado quando disponibilidade, velocidade de iteração ou GPU
  específica justificarem seu custo.

## Requisitos para um experimento remoto

Antes de lançar um job, a configuração deve declarar:

- experimento e condição (`W0`, `WT`, `WS` ou `WC`);
- modelo e revisão exata;
- GPU mínima e memória esperada;
- imagem/container e dependências travadas;
- dataset e hash/versão;
- seeds de dados, treino e avaliação;
- diretórios persistentes de input, cache, checkpoints e output;
- frequência de checkpoints;
- orçamento ou limite operacional;
- comando de retomada;
- critério de sucesso e arquivos esperados.

## Estrutura sugerida no repositório

```text
configs/
  compute/
    local.yaml
    runpod.yaml.example
    lab.yaml.example
scripts/
  launch/
    runpod/
    lab/
results/
  <experiment_id>/
    manifest.json
    metrics/
    samples/
    checkpoints/
```

Arquivos reais com IDs de volume, endpoints ou caminhos pessoais devem permanecer
fora do Git. Somente exemplos sanitizados serão versionados.

## Decisões pendentes

- Pods persistentes versus jobs efêmeros para cada fase do projeto;
- GPU e VRAM mínimas para Qwen2.5-7B e Gemma-2-9B;
- container-base e estratégia de lock de dependências;
- uso de network volume e política de backup;
- orçamento e regras para desligamento de recursos ociosos;
- transferência de artefatos entre Runpod e infraestrutura do laboratório;
- escolha do sistema definitivo de tracking de experimentos.

## Snapshot de compute para reprodução de SL (2026-10-03)

Preços e disponibilidade mudam; consultar novamente imediatamente antes de criar um
Pod. Na leitura do catálogo para um Pod Secure com uma GPU: A40 48 GB custava
USD 0.49/h (alta disponibilidade), RTX 4090 24 GB USD 0.74/h (alta), L40S 48 GB
USD 1.09/h (média), e A100 80 GB USD 1.59/h (baixa/média conforme variante).

Para a reprodução Qwen2.5-7B com QLoRA/Unsloth, a RTX 4090 Secure é a candidata
inicial de melhor custo/tempo, desde que o protocolo auditado caiba de modo estável
em 24 GB. A A40 oferece 48 GB e menor preço por hora, mas provavelmente maior tempo
de execução. L40S/A100 devem ser usados quando VRAM, batch maior ou redução de tempo
justificar o custo. Community Cloud é mais barato, mas menos apropriado para uma
primeira execução longa sem validar preempção e persistência.

Usar Pod de batch, não Serverless: clonar o GitHub, manter cache/checkpoints/resultados
em network volume, executar de forma desacoplada da sessão SSH, monitorar logs e
encerrar o Pod assim que os artefatos forem verificados. O volume é ligado à região;
a escolha de GPU/região precisa ser feita junto com a escolha de storage.

## Fonte

- Guia oficial de onboarding: https://docs.runpod.io/agent-setup.md
- Documentação principal: https://docs.runpod.io/

O guia solicita feedback por meio do MCP de documentação do Runpod. Esse MCP não
está conectado nesta sessão; portanto, nenhum feedback pôde ser enviado. Ele pode ser
conectado em `https://docs.runpod.io/mcp` para permitir feedback em sessões futuras.
