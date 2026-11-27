"""Turn the Markdown that Gemini writes into safe HTML or plain text."""

from markdown_it import MarkdownIt

# html=False escapes any raw HTML in the text. Images are disabled so model output
# cannot make the browser fetch a remote address.
_markdown = (
    MarkdownIt("commonmark", {"html": False, "breaks": True})
    .enable(["table", "strikethrough"])
    .disable("image")
)


def _single_line(html: str) -> str:
    # A blank line would end the HTML block inside st.markdown. The character
    # reference keeps line breaks in code blocks without adding raw newlines.
    return html.strip().replace("\n", "&#10;")


def markdown_to_html(value: str) -> str:
    """Render paragraphs, lists, bold and other Markdown as HTML."""
    return _single_line(_markdown.render(str(value)))


def markdown_to_inline_html(value: str) -> str:
    """Render one line, such as a title, without wrapping it in a paragraph."""
    return _single_line(_markdown.renderInline(str(value)))


def markdown_to_plain_text(value: str) -> str:
    """Remove formatting symbols where rich text cannot be shown, such as dropdowns."""
    parts = []
    for token in _markdown.parseInline(str(value)):
        for child in token.children or []:
            if child.type in ("text", "code_inline"):
                parts.append(child.content)
            elif child.type in ("softbreak", "hardbreak"):
                parts.append(" ")
    # A leading heading marker is block syntax, so inline parsing leaves it in place.
    return "".join(parts).lstrip("#").strip()
