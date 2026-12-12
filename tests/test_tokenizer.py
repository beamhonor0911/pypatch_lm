"""Tests for the Python-aware lexeme tokenizer."""

from pypatch_lm.py_tokenizer import (
    DEDENT_TOKEN,
    INDENT_TOKEN,
    PythonLexemeTokenizer,
    lex_python,
)


def test_lex_python_tracks_indentation_blocks() -> None:
    snippet = "def add(a, b):\n    if a > 0:\n        return a + b\n    return b\n"
    tokens = lex_python(snippet)
    assert tokens.count(INDENT_TOKEN) == 2
    assert tokens.count(DEDENT_TOKEN) == 2
    assert "def" in tokens
    assert "return" in tokens


def test_lex_fallback_handles_unterminated_string() -> None:
    broken = "def broken():\n    x = 'unterminated\n    return x"
    tokens = lex_python(broken)
    assert "def" in tokens
    assert INDENT_TOKEN in tokens
    assert "return" in tokens


def test_tokenizer_roundtrip_and_persistence(tmp_path) -> None:
    code = "def double(x):\n    return x * 2\n"
    tok = PythonLexemeTokenizer(max_vocab_size=128).fit([code])

    ids = tok.encode(code, add_bos=True, add_eos=True)
    assert ids[0] == tok.bos_id
    assert ids[-1] == tok.eos_id

    decoded = tok.decode(ids)
    ns: dict[str, object] = {}
    exec(decoded, ns)
    assert ns["double"](7) == 14  # type: ignore[operator]

    save_path = tmp_path / "tok.json"
    tok.save(save_path)
    loaded = PythonLexemeTokenizer.load(save_path)
    assert loaded.token_to_id == tok.token_to_id
    assert loaded.decode(ids) == decoded
