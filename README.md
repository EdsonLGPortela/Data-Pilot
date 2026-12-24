# Data Pilot

O Data Pilot é uma aplicação de análise de vendas que combina um dashboard interativo com uma interface de perguntas sobre indicadores. O projeto busca facilitar a leitura dos dados de vendas e a consulta de métricas sem delegar os cálculos ao modelo de IA.

> **Python calcula. Streamlit apresenta. IA interpreta.**

## Funcionalidades

### Preparação dos dados

A camada de dados lê `data/raw/sales.csv` com pandas e valida as colunas obrigatórias, datas, valores numéricos e status. Os status são normalizados e aceitos como `concluido` ou `cancelado`. Linhas duplicadas idênticas são removidas; pedidos com o mesmo identificador e dados conflitantes são rejeitados. A receita é calculada para pedidos concluídos; pedidos cancelados recebem receita zero. Receitas não finitas após a multiplicação também são rejeitadas.

O dataset contém dados fictícios e é utilizado para fins educacionais e de demonstração.

A função `process_sales_data` permite salvar os dados tratados em `data/processed/sales_clean.csv`. Esse CSV gerado é ignorado pelo Git. O dashboard carrega e trata os dados chamando `load_sales_data`.

### Dashboard

A página **Painel** apresenta seis indicadores:

- **Receita total:** soma da coluna de receita.
- **Quantidade de pedidos:** identificadores distintos, incluindo pedidos cancelados.
- **Ticket médio:** receita total dividida pela quantidade de pedidos concluídos; zero quando não há pedidos concluídos.
- **Clientes únicos:** identificadores distintos de clientes registrados.
- **Taxa de cancelamento:** pedidos cancelados distintos divididos pelo total de pedidos distintos, em porcentagem.
- **Receita média por cliente:** receita de pedidos concluídos dividida pelo número de clientes distintos com pelo menos um pedido concluído; zero quando não há clientes elegíveis.

O filtro de categorias é carregado a partir dos dados e atualiza os indicadores e o gráfico sem modificar o DataFrame original. O gráfico Plotly agrupa a receita por mês e ordena os meses cronologicamente.

### Converse com os dados

A página **Converse com os dados** permite enviar perguntas em português. O histórico é mantido em `st.session_state` durante a sessão da aplicação. Para perguntas sobre indicadores numéricos, o agente disponibiliza estas ferramentas Python:

- `calculate_total_revenue`
- `count_orders`
- `calculate_average_ticket`
- `calculate_average_revenue_per_customer`
- `count_unique_customers`
- `calculate_cancellation_rate`

As ferramentas possuem schemas sem parâmetros. O agente associa explicitamente cada nome de ferramenta à função Python correspondente, valida os argumentos recebidos e devolve os resultados numéricos em JSON.

## Demonstração visual

### Dashboard geral

![Dashboard geral com indicadores e receita mensal](docs/images/dashboard-geral.webp.png)

### Dashboard filtrado por categoria

Exemplos do painel com categorias selecionadas:

![Dashboard com várias categorias selecionadas](docs/images/dashboard-categorias.webp.png)

![Dashboard filtrado para a categoria Eletrônicos](docs/images/dashboard-filtro.webp.png)

### Conversa com o agente

![Conversa com o agente sobre indicadores de vendas](docs/images/conversa-agente.webp.png)

## Arquitetura

### Fluxo do dashboard

```mermaid
flowchart LR
    CSV["CSV de vendas"] --> Pandas["Pandas: leitura e validação"]
    Pandas --> Metrics["Métricas calculadas em Python"]
    Metrics --> Streamlit["Streamlit: painel e filtros"]
    Pandas --> Charts["Plotly: receita mensal"]
    Charts --> Streamlit
```

### Fluxo da conversa

```mermaid
flowchart LR
    User["Usuário"] --> UI["Streamlit"]
    UI --> Agent["Agente Python"]
    Agent <--> OpenRouter["OpenRouter"]
    Agent --> Tools["Ferramentas Python autorizadas"]
    Tools --> Results["Resultados numéricos"]
    Results --> Agent
    Agent --> Answer["Resposta"]
    Answer --> UI
```

O DataFrame tratado é mantido na aplicação e passado às funções Python. **O DataFrame completo não é enviado ao modelo.** Quando uma ferramenta é executada, o resultado numérico calculado localmente é enviado ao modelo para ajudar a formular a resposta.

### Responsabilidades das camadas

- **Dados (`src/data/`):** leitura, validação, limpeza e persistência opcional dos dados tratados.
- **Métricas (`src/metrics/`):** funções Python independentes para calcular os seis indicadores.
- **Dashboard (`app.py` e `src/dashboard/`):** navegação, apresentação, filtro por categoria e construção do gráfico mensal.
- **Agente (`src/agent/`):** comunicação com o OpenRouter, instruções do assistente, definição das ferramentas autorizadas e execução controlada do ciclo de chamadas.
- **Configuração (`src/config.py`):** leitura das variáveis de ambiente e valores padrão da integração.

## Tecnologias utilizadas

As dependências declaradas em `pyproject.toml` são:

| Tecnologia | Uso |
| --- | --- |
| Python | Linguagem da aplicação |
| pandas | Leitura, validação e manipulação dos dados |
| Streamlit | Interface web e dashboard |
| Plotly | Gráfico mensal de receita |
| OpenAI Python SDK | Cliente compatível com a API Chat Completions do OpenRouter |
| python-dotenv | Leitura de variáveis locais a partir do `.env` |
| pytest | Testes automatizados; dependência de desenvolvimento |
| Poetry | Gerenciamento do ambiente e das dependências |

## Estrutura do projeto

```text
.
├── app.py
├── data/
│   ├── raw/
│   │   └── sales.csv
│   └── processed/
│       └── .gitkeep
├── src/
│   ├── agent/
│   │   ├── assistant.py
│   │   ├── openrouter_client.py
│   │   └── tools.py
│   ├── dashboard/
│   │   ├── charts.py
│   │   └── filters.py
│   ├── data/
│   │   └── data_loader.py
│   ├── metrics/
│   │   └── sales_metrics.py
│   └── config.py
├── tests/
│   ├── test_agent_tools.py
│   ├── test_app_chat.py
│   ├── test_assistant.py
│   ├── test_data_loader.py
│   ├── test_dashboard_average_revenue.py
│   ├── test_dashboard_charts.py
│   ├── test_dashboard_filters.py
│   ├── test_openrouter_client.py
│   └── test_sales_metrics.py
├── .env.example
├── .gitignore
├── poetry.lock
└── pyproject.toml
```

## Pré-requisitos

- Python **3.11 ou outra versão compatível com `requires-python = ">=3.11,<4.0"`**.
- Poetry.
- Uma chave de API do OpenRouter para usar a página de conversa. O dashboard não precisa fazer chamadas ao OpenRouter.

## Instalação

### PowerShell

1. Clone o repositório usando o endereço fornecido após sua publicação:

   ```powershell
   git clone URL_DO_REPOSITORIO
   Set-Location data-pilot
   ```

   Substitua `URL_DO_REPOSITORIO` pelo endereço de clone do repositório.

2. Instale as dependências declaradas no Poetry:

   ```powershell
   poetry install
   ```

3. Crie o arquivo local de configuração e abra-o para edição:

   ```powershell
   Copy-Item .env.example .env
   notepad .env
   ```

4. Preencha `OPENROUTER_API_KEY` no `.env` local. Não compartilhe esse arquivo nem o publique no GitHub.

### Outros sistemas

Em shells como Bash, os comandos equivalentes são:

```bash
git clone URL_DO_REPOSITORIO
cd data-pilot
poetry install
cp .env.example .env
```

Depois, edite `.env` com seu editor local e configure a chave. Substitua `URL_DO_REPOSITORIO` pelo endereço de clone do repositório.

## Configuração

O arquivo `.env.example` contém os nomes e valores padrão. A configuração também está centralizada em `src/config.py`.

| Variável | Valor padrão | Descrição |
| --- | --- | --- |
| `OPENROUTER_API_KEY` | vazio no exemplo | Chave necessária para enviar perguntas ao OpenRouter. Deve ser configurada localmente. |
| `OPENROUTER_BASE_URL` | `https://openrouter.ai/api/v1` | URL base da API. |
| `OPENROUTER_MODEL` | `openrouter/free` | Modelo solicitado pelo cliente. |

Variáveis já definidas no ambiente do processo têm precedência sobre valores do `.env`.

## Execução

Na raiz do projeto, inicie a aplicação:

```powershell
poetry run streamlit run app.py
```

O Streamlit exibirá o endereço local para abrir no navegador; por padrão, costuma ser `http://localhost:8501`.

## Testes

Execute todos os testes automatizados com:

```powershell
poetry run python -m pytest -q
```

Os testes usam dados controlados e mocks para testar a integração com o cliente sem depender de uma chave real ou fazer chamadas ao OpenRouter.

## Privacidade e segurança

- As perguntas e o histórico da conversa são enviados ao OpenRouter para gerar respostas.
- Não inclua informações sensíveis nas perguntas sem avaliar se o envio a um serviço externo é apropriado.
- O DataFrame completo não é enviado ao modelo. As ferramentas Python executam localmente e retornam indicadores numéricos ao fluxo da conversa.
- Mantenha a chave de API somente no `.env` local. O `.gitignore` exclui `.env` do Git; nunca publique a chave no GitHub.
- Este projeto não documenta políticas de retenção ou uso de dados do OpenRouter.

## Limitações e melhorias futuras

### Limitações atuais

- As ferramentas do agente consultam somente os seis indicadores agregados e não aceitam parâmetros. Perguntas que dependam de filtrar a conversa por categoria, período ou outra dimensão não são calculadas por essas ferramentas; o filtro por categoria está disponível no dashboard.
- O histórico existe em `st.session_state` e não é persistido em um banco de dados.
- O assistente recebe instruções para usar os resultados das ferramentas, mas a resposta em linguagem natural do modelo não é validada automaticamente contra esses resultados.
- A conversa depende da configuração, disponibilidade e compatibilidade do modelo selecionado com chamadas de ferramentas.

### Possíveis melhorias futuras

- Adicionar filtros controlados e parâmetros às ferramentas, com testes para cada regra.
- Definir uma política de limite ou resumo do histórico da conversa.
- Validar ou estruturar a resposta final para tornar explícita a origem dos indicadores.
- Avaliar e definir uma licença adequada para o código do projeto antes de uma publicação pública.

## Sobre o projeto

O Data Pilot é um projeto de aprendizado e desenvolvimento que demonstra uma separação prática entre preparação de dados, cálculos em Python, apresentação em Streamlit e interpretação de resultados com um modelo de linguagem.
