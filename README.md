# Detecção e Medição de Toras de Madeira (`timber_log_test`)

Projeto em Python para **detecção, contagem e estimativa de diâmetro (em pixels)** de toras de madeira em imagens de pilhas, utilizando um modelo **YOLO** (`ultralytics`) com pesos pré-treinados em `weights/best.pt`.

Ao final da execução, o pipeline gera:
- **Imagens anotadas** com as caixas delimitadoras, confiança e contagem total de toras (`data/results/imagens_rotuladas/`).
- **Planilha de métricas por imagem** (`data/results/metrics.csv`).
- **Gráfico de distribuição de diâmetros** (`data/results/distribuicao_geral.png`).

---

## Estrutura do Projeto

```text
timber_log_test/
├── main.py                 # Script principal do pipeline de inferência e métricas
├── requirements.txt        # Dependências Python do projeto
├── weights/
│   └── best.pt             # Pesos do modelo YOLO treinado
├── src/
│   ├── inference.py        # Configuração e execução da predição com YOLO
│   └── utils.py            # Parsing de argumentos (--path) e plotagem de histogramas
└── data/
    ├── test_images/        # Padrão recomendado para armazenar imagens
    └── results/            # Resultados gerados pela execução
        ├── imagens_rotuladas/
        ├── metrics.csv
        └── distribuicao_geral.png
```

---

## Pré-requisitos e Instalação

### 1. Clonar o repositório

Abra o PowerShell na pasta onde deseja baixar o projeto e execute os comandos abaixo para clonar o repositório e entrar na pasta dele:

```powershell
# Baixa o código do repositório no GitHub 
git clone https://github.com/JhemersonLincon/timber.git

# Entra na pasta do projeto recém-baixada 
cd timber
```

### 2. Configurar o ambiente no Windows (PowerShell)

Para esta etapa, **é preciso estar dentro da pasta do projeto que foi aberta com o `cd timber`** no passo anterior:

```powershell
# Cria um ambiente virtual isolado
python -m venv .venv

# Ativa o ambiente virtual 
.\.venv\Scripts\Activate.ps1

# Atualiza o gerenciador de pacotes pip
python -m pip install --upgrade pip

# Instala todas as bibliotecas necessárias 
pip install -r requirements.txt
```

---

## Como Testar Novas Imagens Tiradas

### 1. Prepare a pasta com as novas fotos

Antes de rodar o código, **dentro da pasta do projeto (`timber/`)**, crie uma nova pasta dentro de `data/` (por exemplo, `data/novas_imagens/`) e copie para ela as fotos tiradas.

Boas práticas para as imagens de entrada:
- Coloque **apenas arquivos de imagem** dentro da pasta (sem subpastas ou arquivos auxiliares).
- Utilize **nomes únicos** para cada arquivo (as saídas rotuladas são salvas como `<nome_do_arquivo>.jpg`; arquivos com o mesmo nome e extensões diferentes sobrescreverão um ao outro).

### 2. Execute o script apontando para a nova pasta

Para executar os comandos abaixo, **é preciso estar na raiz do projeto (`timber/`, aberta com o `cd`)** e ter o ambiente virtual ativado (`.venv` visível no início da linha do terminal). O parâmetro `--path` espera um **caminho relativo à raiz do projeto**:

```powershell
# Executa a detecção usando as imagens da pasta data/novas_imagens
python main.py --path data/novas_imagens
```

Se as suas imagens estiverem na pasta padrão (`data/test_images/`), não é necessário passar `--path`:

```powershell
# Executa a detecção usando a pasta padrão data/test_images/
python main.py
```

### 3. Inspecione os resultados gerados

Durante a execução, o terminal exibe o progresso imagem a imagem:

```text
[1/10] foto_01.jpg | toras=185 | diâmetro médio=112.4 px
```

Ao concluir, verifique os arquivos em `data/results/`:
- **`data/results/imagens_rotuladas/*.jpg`**: confira visualmente se as toras foram detectadas corretamente e se há falsos positivos ou toras não detectadas. A contagem aparece no canto superior esquerdo (`Toras: <N>`).
- **`data/results/metrics.csv`**: contém uma linha por imagem com as colunas:
  - `caminho_imagem`
  - `caminho_imagem_rotulada`
  - `num_toras`
  - `diametro_medio_px`
  - `diametro_mediana_px`
  - `diametro_q1_px`
  - `diametro_q3_px`
- **`data/results/distribuicao_geral.png`**: gráfico com dois histogramas — distribuição do diâmetro médio por imagem e distribuição geral de todas as toras detectadas (com linhas de Média, Mediana, Q1 e Q3).

---

## Cuidados e Dicas para Novas Capturas

- **Ângulo da foto:** fotografe o mais **frontal/perpendicular** possível à face da pilha. O diâmetro é calculado como `(largura + altura) / 2` da caixa delimitadora; ângulos muito inclinados distorcem a proporção.
- **Unidade de medida:** todos os valores de diâmetro são em **pixels (`px`)**, variando conforme a resolução da câmera e a distância até a pilha.
- **Backup de resultados anteriores:** a pasta de saída `data/results/` é fixa. Antes de rodar um novo teste, salve ou mova os arquivos anteriores de `data/results/` se quiser preservá-los (especialmente `metrics.csv`, `distribuicao_geral.png` e `imagens_rotuladas/`).
- **Imagens sem toras detectadas:** o pipeline atual assume que as imagens contêm toras detectáveis. Evite incluir fotos vazias ou sem toras visíveis no lote de teste para não gerar erro ou valores nulos no histograma.
- **Ajuste de sensibilidade (opcional):** os parâmetros do modelo ficam em `src/inference.py`:
  - `imgsz=640` — resolução de inferência
  - `conf=0.4` — limiar mínimo de confiança
  - `max_det=1680` — número máximo de detecções por imagem
  - `batch=4` — tamanho do lote
  Caso novas imagens tenham muitas toras pequenas ou iluminação muito distinta, você pode ajustar `conf` ou `imgsz` em `src/inference.py`.
