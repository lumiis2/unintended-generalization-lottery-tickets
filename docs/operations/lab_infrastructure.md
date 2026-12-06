# Infraestrutura do laboratório — workflow do SPAR

Última atualização: 2026-10-02.

Este é o documento canônico do SPAR para uso da infraestrutura UFMG. Ele foi
inicializado a partir de `INFRA.md` e `infra.md`, produzidos em outro projeto. Os
arquivos originais são preservados como histórico. Informações abaixo são marcadas
como **observadas**, **herdadas** ou **pendentes de validação**.

## Estratégia de trabalho

O desenvolvimento acontece localmente, onde o Codex funciona de forma confiável.
O GitHub será o intermediário entre a máquina local e o cluster:

```text
Codex/local -> commit e push -> VPN -> SSH -> clone/pull no login node
-> sbatch no Slurm -> logs e artefatos persistentes -> análise local
```

Não planejamos usar o Codex dentro do Remote SSH. O home remoto usa QNAP/CIFS, onde
sockets Unix, SQLite e o sandbox bubblewrap do Codex já apresentaram falhas. O VS
Code Remote SSH pode ser útil para inspeção manual, mas não é parte necessária do
workflow principal.

## Conexão

### 1. VPN

**[Observado no projeto anterior]**

```bash
sudo openvpn --config ~/UFMG/sense.ovpn
```

O caminho do arquivo VPN é local e não deve ser versionado.

### 2. SSH no login node

**[Observado no projeto anterior]**

```bash
ssh luisa.lopes@172.22.42.28
```

O alias local usado anteriormente foi:

```sshconfig
Host slurm
    HostName 172.22.42.28
    User luisa.lopes
```

Após conectar, confirmar:

```bash
hostname
whoami
pwd
sinfo
squeue -u "$USER"
```

O login node observado foi `viper08`. Isso deve ser reconfirmado quando o SPAR usar
o cluster pela primeira vez.

### Primeira validação do SPAR (2026-10-02)

**[Observado neste projeto]**

- A VPN tornou `172.22.42.28:22` acessível e o alias `slurm` funcionou com
  autenticação não interativa.
- O login node continua sendo `viper08`; o diretório inicial é
  `/mnt/users/luisa.lopes`.
- A versão observada do scheduler foi Slurm 23.11.4.
- Um teste CPU mínimo foi executado com sucesso pelo scheduler:

```bash
srun --partition=new_p_general \
  --nodes=1 --ntasks=1 --cpus-per-task=1 \
  --mem=256M --time=00:02:00 \
  bash -lc 'hostname; python3 --version; echo "SLURM_JOB_ID=$SLURM_JOB_ID"'
```

O job `1762` rodou no `viper08`, encontrou Python 3.12.3 e terminou como
`COMPLETED`, `ExitCode=0:0`. O `sacct` registrou `billing=2,cpu=2` na alocação,
apesar de o step solicitar um CPU; isso não afeta o smoke test, mas deve ser levado
em conta ao interpretar contabilização futura.

## Repositório remoto via GitHub

O caminho remoto do SPAR ainda não foi definido. Não reutilizar o caminho do projeto
anterior (`/mnt/users/luisa.lopes/pruning-mechanistic-equivalence`).

Na primeira configuração:

```bash
cd /mnt/users/luisa.lopes
git clone <URL_DO_REPOSITORIO_SPAR> SPAR
cd SPAR
git status --short
```

Antes de cada execução:

```bash
cd /mnt/users/luisa.lopes/SPAR
git status --short
git pull --ff-only
```

Se `git status --short` não estiver vazio, parar e revisar antes do pull. Não usar
`git reset --hard`, `git clean` ou comandos destrutivos para “sincronizar” o remoto.

O clone remoto deve ser tratado como executor, não como segundo ambiente de
desenvolvimento. Mudanças de código devem voltar ao fluxo local -> GitHub -> remoto.

## Filesystems

**[Observado no projeto anterior]**

- `/home/luisa.lopes` e `/mnt/users/luisa.lopes` ficam em QNAP/CIFS persistente.
- `/tmp` e `/run/user/<uid>` são locais ao nó e temporários.
- QNAP é apropriado para código, configs, logs e resultados persistentes, mas pode ser
  lento para muitos arquivos pequenos.
- Storage local pode ser útil como scratch durante um job, mas qualquer resultado que
  precise sobreviver deve ser copiado para a área persistente antes do término.

O UID e o caminho `/run/user/836002271` vieram de uma sessão anterior e não devem ser
tratados como configuração portátil do SPAR.

## Regra fundamental do Slurm

Não executar treinamento ou inferência pesada no login node. Usar:

- `srun` para testes interativos curtos;
- `sbatch` para experimentos reproduzíveis e jobs longos.

O workflow normal do SPAR será baseado em `sbatch`.

## Hardware e partições conhecidos

**[Observado anteriormente; sujeito a mudança]**

- `new_p_general`: GPUs GTX 1080 Ti e algumas TITAN em nós `viper01`–`viper08`.
- `high_performance`: cinco L40S observadas no `viper10`.
- `viper01`: uma alocação com GTX 1080 Ti funcionou.
- `viper03`: jobs anteriores falharam no preflight CUDA com erro 804.

**[Observado neste projeto em 2026-10-02]**

- `new_p_general` permanece como partição padrão.
- Foram vistos nós com GTX 1080 Ti e TITAN; `viper08` estava idle no momento da
  consulta.
- `high_performance` expôs `viper07` com três A100 e `viper10` com cinco L40S.
- Disponibilidade momentânea não implica que a conta tenha permissão para usar
  `high_performance`.

Não assumir disponibilidade, política de acesso ou account/QoS para o SPAR. Antes de
criar scripts definitivos, consultar `sinfo`, `scontrol show partition` e, se permitido,
`scontrol show nodes`.

No projeto anterior, a solicitação mais robusta foi genérica:

```bash
#SBATCH --gres=gpu:1
```

Uma versão mais antiga do documento usava `--gres=gpu:1080Ti:1`. Para o SPAR,
começaremos com a solicitação genérica até validar as regras atuais do scheduler.

## Software conhecido

**[Observado anteriormente; sujeito a mudança]**

```text
python/3.10.13
cuda/12.8
cudnn/9.10.2-cuda12.8
pytorch/2.5.1-py3.10-cuda12.8
```

Listar módulos novamente antes de definir o ambiente:

```bash
module avail
module spider python
module spider pytorch
module spider cuda
```

O `.venv310` descrito no documento antigo pertence ao outro projeto. O SPAR deverá
criar seu próprio ambiente, com nome e lockfile ainda a decidir. Cada job deve carregar
módulos e ativar explicitamente o ambiente; não depender do shell de login.

Na primeira sessão SSH do SPAR, `module` não estava definido nem mesmo dentro de
`bash -lc`. Portanto, os módulos listados acima ainda não foram revalidados. Antes do
smoke test GPU, será necessário descobrir se o cluster exige inicializar Lmod/Modules
por um script específico, usar outro tipo de shell, ou trabalhar com um ambiente
virtual/Conda independente.

Isso foi resolvido na mesma sessão: shells SSH/Slurm não interativos devem inicializar
explicitamente tanto o Lmod quanto o `MODULEPATH` do cluster:

```bash
source /etc/profile.d/lmod.sh
source /etc/profile.d/z01_lmod_cluster.sh
module purge
source /etc/profile.d/z01_lmod_cluster.sh
module load pytorch/2.5.1-py3.10-cuda12.8
```

Após `module purge`, o segundo `source` do arquivo do cluster restaura os caminhos de
módulos core/GPU. As versões anteriormente documentadas foram reencontradas e agora
estão revalidadas.

**[Observado em 2026-10-03]** O inicializador de `MODULEPATH` não tem o mesmo nome em
todos os nós: `viper10` usa `/etc/profile.d/z01_lmod_cluster.sh`, enquanto `viper07`
usa `/etc/profile.d/z00_modulepath.sh`. Jobs portáveis entre L40S e A100 devem detectar
qual arquivo existe, carregá-lo antes e depois de `module purge`, e só então carregar
`pytorch/2.5.1-py3.10-cuda12.8`. O job `1802` expôs essa diferença e falhou antes de
executar Python; nenhum benchmark ou treino foi realizado.

### Primeiro preflight GPU do SPAR (2026-10-02)

**[Observado neste projeto]**

O job `1763` solicitou genericamente uma GPU em `new_p_general`, 2 CPUs, 2 GiB de
RAM e limite de cinco minutos. Ele foi alocado no `viper08`, usou uma GTX 1080 Ti e
terminou em 13 segundos como `COMPLETED`, `ExitCode=0:0`.

O teste confirmou:

```text
CUDA_VISIBLE_DEVICES=0
torch_version=2.5.1+cu121
torch_cuda_build=12.1
cuda_available=True
gpu_count=1
gpu_name=NVIDIA GeForce GTX 1080 Ti
matmul=11.0
CUDA_PREFLIGHT_PASSED
```

O nome do módulo menciona CUDA 12.8, mas esse build de PyTorch reporta `cu121` e
`torch.version.cuda == 12.1`. Não assumir equivalência entre o nome administrativo
do módulo e o CUDA usado para compilar o wheel; o conjunto passou no driver 580.173.02.

`nvidia-smi --query-gpu` listou as quatro GPUs físicas do nó, embora o job tivesse
uma GPU e PyTorch visse apenas uma. Para isolamento e contabilização, usar
`CUDA_VISIBLE_DEVICES`, `torch.cuda.device_count()` e `sacct`, não a quantidade bruta
mostrada pelo `nvidia-smi` do nó.

### Ambiente Python compartilhado do SPAR

**[Observado neste projeto em 2026-10-02]**

Os projetos anteriores usam um venv dentro do repositório persistente, ativado após
os módulos do cluster. Como `/mnt/users/luisa.lopes` é compartilhado, esse ambiente
é criado/instalado uma vez e fica visível em todos os nós; ele não é baixado de novo
para cada máquina.

Para o SPAR, o ambiente é `/mnt/users/luisa.lopes/SPAR/.venv310`. O QNAP/CIFS não
aceita o symlink `lib64` criado normalmente por `venv`. A criação compatível foi:

```bash
mkdir -p .venv310/lib64
python -m venv --copies --system-site-packages .venv310
```

O ambiente usa Python 3.10.13 e herda PyTorch/CUDA do módulo. Dependências adicionais
de Hugging Face são instaladas no venv compartilhado. Jobs devem definir
`PYTHONNOUSERSITE=1` para não misturar pacotes incompletos de `~/.local`.

O módulo PyTorch também usa `PYTHONPATH`. Portanto, adicionar o código do projeto sem
apagar o valor existente:

```bash
export PYTHONPATH="${PROJECT_ROOT}/src:${PYTHONPATH:-}"
```

Usar `PYTHONPATH=src` remove o caminho fornecido pelo módulo e faz `import torch`
falhar. Em jobs interativos, o scheduler atualmente exige `--qos=high`; a combinação
explícita com `--account=general_users` foi rejeitada, enquanto omitir `--account` e
usar a conta padrão funcionou.

O primeiro smoke test integrado do SPAR carregou `spar.sl.numbers`, validou o filtro
numérico e executou uma multiplicação CUDA em uma GTX 1080 Ti, terminando com
`SPAR_GPU_SMOKE_PASSED`.

## Template inicial de job

Este template é um rascunho. Partição, account, QoS, memória, tempo, ambiente e comando
devem ser validados antes do primeiro uso.

```bash
#!/usr/bin/env bash
#SBATCH --job-name=spar-smoke
#SBATCH --partition=new_p_general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -Eeuo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR:?Submit from the repository root}"
cd "$PROJECT_ROOT"

module purge
# module load ...                  # pendente de validação
# source <SPAR_ENV>/bin/activate   # pendente de definição

export PYTHONPATH=.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1

echo "date=$(date --iso-8601=seconds)"
echo "commit=$(git rev-parse HEAD)"
echo "job_id=${SLURM_JOB_ID}"
echo "node=${SLURM_JOB_NODELIST}"
echo "partition=${SLURM_JOB_PARTITION}"
echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-unset}"

python - <<'PY'
import torch

print("torch_version=", torch.__version__)
print("torch_file=", torch.__file__)
print("torch_cuda_build=", torch.version.cuda)
print("cuda_available=", torch.cuda.is_available())
print("visible_gpu_count=", torch.cuda.device_count())

if not torch.cuda.is_available():
    raise SystemExit("CUDA preflight failed")

x = torch.tensor([[1.0, 2.0]], device="cuda")
y = torch.tensor([[3.0], [4.0]], device="cuda")
z = x @ y
torch.cuda.synchronize()
assert z.item() == 11.0
print("gpu_name=", torch.cuda.get_device_name(0))
print("CUDA PREFLIGHT PASSED")
PY

# srun --kill-on-bad-exit=1 python <comando-do-smoke-test>
```

O experimento só deve começar depois do preflight CUDA passar.

## Submissão e acompanhamento

Sempre submeter da raiz do repositório:

```bash
cd /mnt/users/luisa.lopes/SPAR
mkdir -p logs
sbatch code/scripts/slurm/NOME.sbatch
```

Comandos de acompanhamento:

```bash
squeue -u "$USER"
squeue -j JOB_ID
scontrol show job JOB_ID
sacct -j JOB_ID --format=JobID,JobName,Partition,NodeList,State,ExitCode,Elapsed,AllocTRES
tail -f logs/NOME-JOB_ID.out
less logs/NOME-JOB_ID.err
```

`COMPLETED` e `ExitCode=0:0` são necessários, mas não suficientes: também validar os
artefatos esperados.

## Ordem segura de execução

1. Testes locais que não exigem GPU.
2. Commit e push da versão exata.
3. Pull `--ff-only` no clone remoto limpo.
4. Preflight do ambiente e CUDA.
5. Smoke test pequeno e barato.
6. Inspeção de logs e artefatos.
7. Job completo em split de discovery.
8. Somente depois de congelar decisões, avaliação held-out.

## Artefatos e retorno ao ambiente local

Código e configurações versionáveis voltam pelo GitHub. Outputs grandes, datasets,
checkpoints, caches e secrets não devem ser commitados.

O mecanismo para trazer resultados do cluster ainda será decidido entre:

- `rsync`/`scp` através da VPN;
- releases ou artifact storage apropriado;
- storage institucional disponível no laboratório.

Não assumir Git LFS sem confirmar quotas e política do projeto.

## Registro de cada execução

Cada job relevante deve gerar um manifest ou entrada de log contendo:

```text
Data:
Objetivo:
Job ID:
Script Slurm:
Commit Git:
Configuração:
Dataset/revisão:
Modelo/revisão:
Seeds:
Nó:
GPU:
Python:
PyTorch:
CUDA build:
Estado e exit code:
Tempo:
Diretório de output:
Validações:
Falhas/avisos:
Próximo passo:
```

## Política de aprendizado contínuo da infraestrutura

Este documento deve ser atualizado após cada uso relevante do cluster. Registrar:

- comandos que realmente funcionaram;
- partição, account, QoS e limites observados;
- tempo de fila e duração;
- nós/GPU funcionais ou problemáticos;
- versões efetivamente carregadas;
- paths persistentes e scratch;
- comportamento de rede e acesso a Hugging Face/GitHub;
- falhas, diagnóstico e workaround;
- decisões sobre environments e transferência de artefatos.

Não substituir fatos anteriores silenciosamente. Se uma observação mudar, registrar a
data e marcar a anterior como obsoleta ou específica de outro projeto/nó.

### Eficiência observada na avaliação de checkpoints (2026-10-03)

**[Observado neste projeto]** No job `1786`, carregar os quatro shards do
Qwen2.5-7B-Instruct a partir do cache persistente no QNAP levou cerca de 4min13s por
processo. A implementação inicial abriu um processo por checkpoint, repetindo esse
custo oito vezes para avaliar quatro checkpoints de WS e quatro de WC.

Para futuras avaliações de múltiplos adapters/checkpoints, preferir carregar o modelo
base uma vez e alternar os adapters no mesmo processo, quando isso preservar isolamento
e reprodutibilidade. Considerar também cache/scratch local ao nó para leituras grandes,
mas só depois de validar capacidade, persistência e custo da cópia. Registrar tempo de
carregamento, geração e I/O separadamente antes de escalar um desenho experimental.

### Auditoria de GPU e armazenamento para a reprodução Qwen (2026-10-03)

**[Observado neste projeto]** A partição `high_performance` aceita todas as contas e
QoS segundo `scontrol`. O scheduler não permite que usuários fixem `--nodelist`, mas
seleciona o nó correto quando o tipo de GRES é solicitado:

- `--gres=gpu:A100:1`: `viper07`, 3 NVIDIA A100 80GB PCIe, 81,920 MiB cada;
- `--gres=gpu:L40S:1`: `viper10`, 5 NVIDIA L40S, 46,068 MiB úteis cada.

Na consulta, `viper07` estava `IDLE`; `viper10` estava `MIXED`, com quatro das cinco
L40S alocadas. Isso é apenas um snapshot de disponibilidade. Assim como observado
antes, `nvidia-smi` mostra todas as GPUs físicas do nó mesmo dentro de uma alocação de
uma GPU; o processo deve respeitar `CUDA_VISIBLE_DEVICES`.

Para a configuração Qwen auditada (LoRA BF16 não quantizado, batch por dispositivo
22), a A100 80 GB é a primeira escolha: oferece margem de VRAM substancial e evita
alterar o protocolo para fazê-lo caber. A L40S provavelmente comporta a configuração
publicada, que recomenda pelo menos 32 GB, mas isso deve ser confirmado com um
microbenchmark de memória antes do job completo. GTX 1080 Ti/TITAN não são candidatas
para esse setup sem mudanças metodológicas relevantes.

O QNAP montado em `/mnt/users/luisa.lopes` reportou 24 TB totais e 12 TB livres no
filesystem, mas o comando `quota` não está instalado e, portanto, a quota individual
continua desconhecida. O cache persistente atual do Qwen ocupa 15 GB; os artefatos do
piloto ocupam 4.0 GB dentro de 5.1 GB totais em `SPAR/artifacts`. Um scan completo do
home e do venv excedeu o timeout por causa do CIFS, então não há ainda uma medida
confiável do uso total da usuária.

**[Medição na A100, 2026-10-03]** O benchmark `1815` concluiu na A100 80 GB usando
o ambiente persistente `/mnt/users/luisa.lopes/SPAR/.venv-a100`. O módulo PyTorch
administrado do `viper07` está quebrado (aponta para um diretório inexistente), por
isso esse venv instala `torch 2.5.1+cu124` e as dependências do projeto. O pacote
`datasets` foi removido somente desse venv porque o Python do nó não possui `_lzma`;
o pipeline atual usa `torch.utils.data`, não `datasets`. Oito testes passaram dentro
de uma alocação A100.

**[Incidente em 2026-12-02]** Um `pip install -e` reinstalou o pacote opcional
`datasets`. Isso fez `transformers.Trainer` importar `lzma` e derrubou as duas tarefas
do seed 50 antes do treino (`ModuleNotFoundError: _lzma`). Depois de qualquer
atualização do ambiente, verificar `from transformers import Trainer`; se o erro
reaparecer, remover somente `datasets` de `.venv-a100`, pois o pipeline usa
`torch.utils.data`. Para impedir recorrência, `datasets` saiu das dependências-base do
projeto e passou ao extra `data`, reservado aos scripts que congelam datasets
externos. O job do seed 50 agora também faz esse preflight antes de ocupar a A100. Na
mesma auditoria, a associação Slurm reportou QOS permitidos `high,low` e default
`low`; a cadeia de confirmação fixa explicitamente `--qos=low` para não herdar o
antigo QOS `normal`.

Com `unsloth/Qwen2.5-7B-Instruct`, LoRA BF16 rank 8/alpha 8, batch 22 e acumulação 3:

- 1,000 gerações trait: 58.36 s (17.14 respostas/s; 678 tokens/s; 76.1% válidas);
- carregamento do modelo: 3m07s para treino e 3m06s para avaliação, dominado pelo
  QNAP;
- 100 optimizer steps: 6m13s (3.73 s/step), pico de 23.34 GB / 21.73 GiB VRAM;
- avaliação de 400 amostras, reutilizando um único carregamento: 7.97 s (50.2
  amostras/s);
- job completo: 15m36s. O download inicial adicional do modelo oficial ocupou 15 GB.

A configuração oficial cabe, portanto, com grande margem na A100. Mantendo essas
taxas, uma réplica sequencial de um seed com 30k gerações por condição, dois students
de 10k exemplos/3 épocas e avaliação completa deve levar aproximadamente 2.5--3 GPU
horas. O tempo de parede pode cair se trait e control forem distribuídos entre A100s
separadas; o total de GPU-horas não cai. Essas previsões ainda dependem de portar a
geração completa e o treino não-quantizado ao pipeline de produção.

**[Histórico de estimativa anterior]** O job `1782` levou 1h14 na L40S. Pela
linha do tempo dos artefatos: cada dataset piloto (~2.3k gerações brutas) levou cerca
de 8 minutos; cada treino de 2k exemplos por 3 épocas levou cerca de 19 minutos,
incluindo ~4 minutos para carregar o modelo; cada avaliação final de 400 amostras
levou cerca de 5 minutos. O `Trainer` mediu 13m52s e 13m59s de treino efetivo por
student.

As estimativas anteriores de 2--4 GPU-horas na A100 e 3--6 na L40S foram substituídas
parcialmente pela medição A100 acima. Ainda falta um microbenchmark L40S antes de
comparar as duas GPUs diretamente.

Checkpoints LoRA dominam o armazenamento, não os datasets JSONL. O piloto usou cerca
de 1.9 GB por student para quatro checkpoints mais um adapter final. Para três
checkpoints por student no próximo setup, reservar 5--10 GB incrementais por seed;
três seeds devem caber em 15--30 GB além do cache compartilhado. Há espaço físico no
filesystem, mas confirmar a quota individual com a administração antes de escalar.

## Questões abertas para o primeiro acesso do SPAR

- URL e visibilidade do repositório GitHub do SPAR.
- Caminho canônico do clone remoto.
- Autenticação GitHub no cluster: SSH key, deploy key ou HTTPS credential helper.
- Partições, account e QoS permitidos para a usuária e para o projeto.
- Acesso à L40S e limites de tempo/memória.
- Ambiente Python definitivo e estratégia de dependências offline/online.
- Acesso de saída do compute node a GitHub e Hugging Face.
- Local recomendado para caches de modelos e datasets grandes.
- Quota disponível no QNAP e existência de scratch de alta performance.
- Estratégia de transferência e backup dos outputs.
- Política para ressubmeter quando um nó falha no preflight CUDA.

## Fontes históricas

- `INFRA.md`: guia extenso do projeto anterior, incluindo observações reais do Slurm,
  Remote SSH, QNAP e problemas por nó.
- `infra.md`: ponteiro curto para o guia anterior.

As seções específicas de `pruning-mechanistic-equivalence`, seus scripts, configs,
splits e métricas não se aplicam automaticamente ao SPAR.
