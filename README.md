
# summariser

CLI summariser built with the OpenAI Agents SDK.

## Usage

Run with `uv` (recommended):

`uv run python main.py <source> --style concise`

Where `<source>` is a local file path, `file://...`, or `https://...`.

Styles:
- `concise`
- `eli5`
- `expert`

You can also pass custom instructions via `--style "..."`.
