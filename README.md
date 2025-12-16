# summariser

Summarise text from a local file or HTTPS URL using an agentic loop (summarise → critique → revise) powered by the OpenAI Agents SDK.

Repo: https://github.com/ohnotnow/summariser

## Features

- Accepts a local file path, `file://...`, or `https://...`
- Built-in styles: `concise`, `eli5`, `expert`
- Custom style files via `--style-file` (plain text)
- Critique loop improves the summary until it passes (or hits `--max-iterations`)

## Requirements

- An OpenAI API key available as `OPENAI_API_KEY` (via environment variable or a local `.env` file)
- Python (this project targets `>=3.14`, but `uv` can manage this for you)

## Install

This project uses [`uv`](https://github.com/astral-sh/uv) for fast, reproducible installs.

### macOS / Linux

Install `uv`:

`curl -LsSf https://astral.sh/uv/install.sh | sh`

Clone and sync:

`git clone https://github.com/ohnotnow/summariser.git && cd summariser && uv sync`

### Windows (PowerShell)

Install `uv`:

`powershell -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 | iex"`

Clone and sync:

`git clone https://github.com/ohnotnow/summariser.git; cd summariser; uv sync`

## Quickstart

Set your API key (recommended: use a `.env` file):

- Create `.env` (from the included `.env.example`) and paste your key:
  - macOS/Linux: `cp .env.example .env`
  - Windows (PowerShell): `Copy-Item .env.example .env`
- Then edit `.env` so it contains: `OPENAI_API_KEY=...`

Alternatively you can use an environment variable:

- macOS/Linux: `export OPENAI_API_KEY="..."`
- Windows (PowerShell): `$env:OPENAI_API_KEY="..."`

Run:

`uv run python main.py https://example.com/article --style concise`

Or summarise a local file:

`uv run python main.py ./notes.txt --style eli5`

## Styles

### Built-in styles

- `--style concise`
- `--style eli5`
- `--style expert`

You can also pass ad-hoc instructions:

`uv run python main.py <source> --style "Write in the style of release notes with headings and bullets."`

### Style files (your own style library)

Put your style instructions in a plain text file and pass it with `--style-file`:

`uv run python main.py <source> --style-file ./styles/my_voice.txt`

Example `./styles/my_voice.txt`:

- Short paragraphs, no hype
- Prefer bullets for key points
- Include a 1–2 sentence “so what?” at the end
- Call out assumptions/unknowns explicitly

## Notes / limitations

- HTML extraction uses BeautifulSoup; very complex pages may still contain boilerplate.
- Non-text content (e.g. PDFs) isn’t supported right now.
- For large inputs, use `--max-chars` to control how much source text is sent.

## License

MIT — see `LICENSE`.
