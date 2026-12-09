"""Keep gallery script display separate from notebook and HTML outputs."""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = sorted((ROOT / "examples").rglob("plot_*.py"))
FOOTER = (
    "# %%\n\n"
    "# sphinx_gallery_start_ignore\n"
    'if __name__ == "__main__":\n'
    "    scp.show()\n"
    "# sphinx_gallery_end_ignore\n"
)


@pytest.mark.parametrize("example", EXAMPLES, ids=lambda p: p.stem)
def test_gallery_display_is_guarded_in_separate_final_cell(example):
    source = example.read_text(encoding="utf-8")
    assert source.endswith(FOOTER)
    tree = ast.parse(source)
    assert any(
        isinstance(node, ast.Import)
        and any(
            alias.name == "spectrochempy" and alias.asname == "scp"
            for alias in node.names
        )
        for node in tree.body
    )
    show_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "scp"
        and node.func.attr == "show"
    ]
    assert show_calls == [tree.body[-1].body[0].value]


def test_gallery_notebook_preserves_result_before_hidden_footer(tmp_path):
    parser = pytest.importorskip("sphinx_gallery.py_source_parser")
    gallery = pytest.importorskip("sphinx_gallery.gen_gallery")
    rendering = pytest.importorskip("sphinx_gallery.gen_rst")
    notebook = pytest.importorskip("sphinx_gallery.notebook")
    example = ROOT / "examples/analysis/nmr/plot_analyze_cosy_2d.py"
    _, blocks = parser.split_code_and_text_blocks(str(example))[:2]
    conf = {**gallery.DEFAULT_GALLERY_CONF, "remove_config_comments": True}
    cleaned, _ = rendering._clean_script_blocks(
        conf, parser, blocks, [""] * len(blocks)
    )
    result = notebook.jupyter_notebook(cleaned, conf, str(tmp_path))
    code_cells = [
        "".join(cell["source"])
        for cell in result["cells"]
        if cell["cell_type"] == "code"
    ]
    assert code_cells[-1].strip().endswith("area")
    assert not any("scp.show()" in cell for cell in code_cells)
    assert "scp.show()" in example.read_text(encoding="utf-8")
