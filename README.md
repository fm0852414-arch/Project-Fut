# Football Vision AI — Match Performance Intelligence

MVP de análise exploratória de futebol com interface responsiva, API Python e pipeline de visão computacional.

## O que está incluído
- Dashboard com indicadores calculados a partir das tarefas reais da sessão.
- Upload de vídeo e captura de segmentos de streams autorizados.
- Detecção de pessoas e classe `sports ball` quando reconhecida pelo modelo YOLO.
- Rastreamento ByteTrack com IDs temporários.
- Lista de jogadores/IDs e heatmap agregado das posições observadas.
- Relatório JSON e exportação CSV dos jogadores rastreados.
- Interpretação opcional de relatório com Gemini.
- Quadro tático manual com marcadores arrastáveis, equipes A/B, bola e exportação PNG.
- Interface responsiva para desktop e celular.

## Estrutura
```text
football-vision-pro/
├── frontend/index.html
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py
│   │   ├── vision.py
│   │   ├── jobs.py
│   │   └── gemini.py
│   └── requirements.txt
├── uploads/
├── .env.example
├── .gitignore
└── README.md
```

## Executar localmente
Requisitos: Python 3.10+, pip e FFmpeg no PATH (necessário para captura de stream).

```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS/Termux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```
Acesse `http://127.0.0.1:8000`; documentação da API em `/docs`.

### Android / Acode
Extraia o ZIP e abra a pasta `football-vision-pro` no Acode para editar. Acode é um editor de código e não executa sozinho o backend FastAPI; para testar a aplicação completa, execute o backend via Termux ou hospede-o em um servidor Python.

## Publicar no GitHub
1. Crie um repositório e envie o conteúdo da pasta do projeto.
2. Não envie vídeos, `.env`, ambientes virtuais ou chaves de API.
3. GitHub Pages hospeda somente arquivos estáticos. O painel pode ser publicado como demonstração visual, mas upload, análise YOLO, endpoints e Gemini precisam de backend Python acessível.
4. Se frontend e backend forem hospedados em domínios diferentes, configure CORS e a URL base da API antes de publicar. Esta versão espera frontend e backend na mesma origem.

## Gemini
Crie uma chave no Google AI Studio e informe na seção Inteligência Artificial. A chave é mantida somente na memória do processo e desaparece ao reiniciar o servidor. Não publique a API aberta na internet.

## Variáveis de ambiente
Veja `.env.example`. O carregamento automático de `.env` não está ativado; exporte as variáveis no ambiente do servidor:
- `YOLO_MODEL=yolo11n.pt`
- `FRAME_INTERVAL_SECONDS=0.5`
- `MAX_UPLOAD_MB=1200`
- `GEMINI_MODEL=gemini-2.5-flash`

## Limitações e interpretação dos dados
- IDs ByteTrack são temporários e não identificam civilmente atletas nem garantem o mesmo jogador durante toda a partida.
- Agrupamento por cor é heurístico e exige validação visual.
- A detecção da bola depende da classe `sports ball` e pode falhar em imagens distantes ou com oclusão.
- Heatmaps e posições são coordenadas normalizadas da imagem, não coordenadas métricas do campo.
- Passe, interceptação, chute, pressão, posse, distância percorrida, velocidade e aceleração não são classificados/medidos com confiabilidade nesta versão.
- Captura ao vivo grava um segmento e analisa depois; não é inferência contínua em tempo real.
- Tarefas são armazenadas em memória e desaparecem quando o processo reinicia.
- O quadro tático é manual e não sincroniza automaticamente com o tracking do vídeo.

## Escopo desta versão
Este é um protótipo para testes e demonstração, não um SaaS comercial pronto. Não inclui contas de clubes, permissões, faturamento, banco persistente, isolamento multi-tenant ou infraestrutura de produção. Use apenas vídeos e streams com autorização de uso. Antes de expor o backend publicamente, implemente autenticação, controle de acesso, proteção SSRF/allowlist para streams, rate limiting, gestão de segredos e armazenamento seguro.
