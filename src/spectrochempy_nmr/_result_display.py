"""Small text and HTML renderers for native NMR result summaries."""

from html import escape

from spectrochempy.utils.print import DisplayItem, DisplaySection, _render_sections


def _dataset_summary(output):
    if output is None:
        return "Not produced"
    units = f"{output.units:~P}" if output.units is not None else "units not specified"
    return f"NDDataset — shape {output.shape}, {units}"


def _result_text(title, summary, outputs, diagnostics, provenance=()):
    lines = [title]
    for fields in (summary, outputs, diagnostics, provenance):
        lines.extend(f"  {key}: {value}" for key, value in fields)
    return "\n".join(lines)


def _result_html(title, summary, outputs, diagnostics, provenance=()):
    sections = [
        DisplaySection(
            role,
            heading,
            [
                # Explicit escaping also supports older Core renderers, whose
                # field items interpret values as HTML. Inline alignment works
                # in notebooks and standalone docs without global Core CSS.
                DisplayItem(
                    "html",
                    '<div class="scp-output section" style="display:grid;'
                    "grid-template-columns:minmax(0,1fr) auto minmax(0,1.4fr);"
                    'gap:0.5em;overflow-wrap:anywhere">'
                    f'<div class="attr-name">{escape(key)}</div><div>:</div>'
                    f'<div class="attr-value">{escape(value)}</div></div>',
                )
                for key, value in fields
            ],
        )
        for role, heading, fields in (
            ("summary", "", summary),
            ("data", "Outputs", outputs),
            ("data", "Diagnostics", diagnostics),
            ("data", "Provenance", provenance),
        )
        if fields
    ]
    return (
        '<div class="scp-output"><details open>'
        f"<summary>{escape(title)}</summary>"
        f"{_render_sections(sections)}</details></div>"
    )
