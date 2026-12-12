"""Python-aware lexeme tokenizer built on the standard library tokenize module."""

from __future__ import annotations

import io
import json
import re
import tokenize
from collections import Counter
from pathlib import Path
from typing import Iterable

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"
SEP_TOKEN = "<sep>"
INDENT_TOKEN = "<indent>"
DEDENT_TOKEN = "<dedent>"
NL_TOKEN = "<nl>"

SPECIAL_TOKENS: tuple[str, ...] = (
    PAD_TOKEN,
    UNK_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    SEP_TOKEN,
    INDENT_TOKEN,
    DEDENT_TOKEN,
    NL_TOKEN,
)

# Fallback regex captures identifiers, numbers, quoted strings, operators, and newlines.
_FALLBACK_PATTERN = re.compile(
    r"""
    \r?\n
    |[ \t]+
    |\#[^\r\n]*
    |\"\"\"[\s\S]*?\"\"\"
    |\'\'\'[\s\S]*?\'\'\'
    |\"(?:\\.|[^\"\\\n])*\"
    |\'(?:\\.|[^\'\\\n])*\'
    |[A-Za-z_][A-Za-z0-9_]*
    |\d+(?:\.\d+)?
    |==|!=|<=|>=|->|\*\*|//|\+=|-=|\*=|/=
    |[^\s]
    """,
    re.VERBOSE,
)

_NO_SPACE_BEFORE = {"(", ")", "[", "]", "{", "}", ",", ":", ".", ";"}
_NO_SPACE_AFTER = {"(", "[", "{", ".", "@"}
_ATTACH_AROUND = {"."}


def lex_python(source: str) -> list[str]:
    """Tokenize Python text into lexemes while preserving indentation structure."""
    if not source:
        return []

    tokens: list[str] = []
    try:
        reader = io.StringIO(source).readline
        for tok in tokenize.generate_tokens(reader):
            tok_type = tok.type
            if tok_type in (tokenize.ENCODING, tokenize.ENDMARKER):
                continue
            if tok_type == tokenize.INDENT:
                tokens.append(INDENT_TOKEN)
            elif tok_type == tokenize.DEDENT:
                tokens.append(DEDENT_TOKEN)
            elif tok_type in (tokenize.NEWLINE, tokenize.NL):
                tokens.append(NL_TOKEN)
            else:
                text = tok.string.strip()
                if text:
                    tokens.append(text)
        return tokens
    except (tokenize.TokenError, IndentationError):
        return _lex_fallback(source)


def _lex_fallback(source: str) -> list[str]:
    """Best-effort indentation-aware lexer for syntactically incomplete snippets."""
    tokens: list[str] = []
    indent_stack = [0]

    for line in source.splitlines(keepends=True):
        stripped = line.lstrip(" \t")
        has_nl = stripped.endswith(("\n", "\r"))
        body = stripped.rstrip("\r\n")

        if body:
            leading_spaces = len(line) - len(stripped)
            # Expand tabs to 4 spaces for consistent indentation tracking.
            leading_spaces += line[:leading_spaces].count("\t") * 3
            if leading_spaces > indent_stack[-1]:
                indent_stack.append(leading_spaces)
                tokens.append(INDENT_TOKEN)
            else:
                while len(indent_stack) > 1 and leading_spaces < indent_stack[-1]:
                    indent_stack.pop()
                    tokens.append(DEDENT_TOKEN)

            for match in _FALLBACK_PATTERN.finditer(body):
                piece = match.group(0)
                if not piece.isspace():
                    tokens.append(piece)

        if has_nl:
            tokens.append(NL_TOKEN)

    while len(indent_stack) > 1:
        indent_stack.pop()
        tokens.append(DEDENT_TOKEN)

    return tokens


def reconstruct_python(tokens: Iterable[str]) -> str:
    """Reassemble a stream of lexeme tokens back into readable Python code."""
    lines: list[str] = []
    current_line: list[str] = []
    indent_level = 0
    prev_tok: str | None = None

    def flush_line() -> None:
        nonlocal current_line, prev_tok
        prefix = "    " * indent_level if current_line else ""
        lines.append(prefix + "".join(current_line))
        current_line = []
        prev_tok = None

    for tok in tokens:
        if tok in (PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN):
            continue
        if tok == SEP_TOKEN:
            if current_line:
                flush_line()
            lines.append("")
            continue
        if tok == INDENT_TOKEN:
            indent_level += 1
            continue
        if tok == DEDENT_TOKEN:
            indent_level = max(0, indent_level - 1)
            continue
        if tok == NL_TOKEN:
            flush_line()
            continue

        if not current_line:
            current_line.append(tok)
        else:
            needs_space = _needs_space(prev_tok, tok)
            current_line.append((" " + tok) if needs_space else tok)
        prev_tok = tok

    if current_line:
        flush_line()

    return "\n".join(lines).strip()


def _needs_space(prev_tok: str | None, curr_tok: str) -> bool:
    if prev_tok is None:
        return False
    if prev_tok in _ATTACH_AROUND or curr_tok in _ATTACH_AROUND:
        return False
    if curr_tok in _NO_SPACE_BEFORE:
        # Keep space before '(' after keywords like return/if/while/assert/and/or/not/in.
        if curr_tok == "(" and prev_tok in {
            "return",
            "if",
            "elif",
            "while",
            "assert",
            "and",
            "or",
            "not",
            "in",
            "yield",
            "=",
            "==",
            "!=",
        }:
            return True
        return False
    if prev_tok in _NO_SPACE_AFTER:
        return False
    return True


class PythonLexemeTokenizer:
    """Vocabulary and encoder/decoder for Python repair sequences."""

    def __init__(self, max_vocab_size: int = 768) -> None:
        if max_vocab_size < len(SPECIAL_TOKENS):
            raise ValueError("max_vocab_size must exceed the number of special tokens.")
        self.max_vocab_size = max_vocab_size
        self.token_to_id: dict[str, int] = {
            tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)
        }
        self.id_to_token: dict[int, str] = {
            idx: tok for tok, idx in self.token_to_id.items()
        }

    @property
    def pad_id(self) -> int:
        return self.token_to_id[PAD_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.token_to_id[UNK_TOKEN]

    @property
    def bos_id(self) -> int:
        return self.token_to_id[BOS_TOKEN]

    @property
    def eos_id(self) -> int:
        return self.token_to_id[EOS_TOKEN]

    @property
    def sep_id(self) -> int:
        return self.token_to_id[SEP_TOKEN]

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    def fit(self, texts: Iterable[str]) -> "PythonLexemeTokenizer":
        """Populate the vocabulary from training texts ordered by frequency."""
        counts: Counter[str] = Counter()
        for text in texts:
            counts.update(lex_python(text))

        self.token_to_id = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}
        budget = self.max_vocab_size - len(SPECIAL_TOKENS)
        for token, _freq in counts.most_common(budget):
            if token not in self.token_to_id:
                self.token_to_id[token] = len(self.token_to_id)

        self.id_to_token = {idx: tok for tok, idx in self.token_to_id.items()}
        return self

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        """Convert text into token IDs."""
        ids: list[int] = []
        if add_bos:
            ids.append(self.bos_id)
        for tok in lex_python(text):
            ids.append(self.token_to_id.get(tok, self.unk_id))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: Iterable[int], stop_at_eos: bool = True) -> str:
        """Convert token IDs back into Python source text."""
        tokens: list[str] = []
        for idx in ids:
            tok = self.id_to_token.get(int(idx), UNK_TOKEN)
            if stop_at_eos and tok == EOS_TOKEN:
                break
            tokens.append(tok)
        return reconstruct_python(tokens)

    def save(self, path: str | Path) -> None:
        """Persist vocabulary and settings to JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "max_vocab_size": self.max_vocab_size,
            "tokens": [self.id_to_token[i] for i in range(self.vocab_size)],
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "PythonLexemeTokenizer":
        """Restore a tokenizer from a saved JSON file."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        tok = cls(max_vocab_size=int(payload["max_vocab_size"]))
        tokens = list(payload["tokens"])
        tok.token_to_id = {token: i for i, token in enumerate(tokens)}
        tok.id_to_token = {i: token for i, token in enumerate(tokens)}
        return tok
