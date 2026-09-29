
## API Reference

### Factory Functions

#### `bytetok.get_tokenizer(pattern="gpt4o", *, custom_pattern=None)`

Create a `RegexTokenizer` with a built-in or custom regex pattern.

- **pattern** (`str`) -- Name of a built-in pattern. Ignored when `custom_pattern` is set. Default: `"gpt4o"`.
- **custom_pattern** (`str | None`) -- A custom regex pattern string. Overrides `pattern` when provided.
- **Returns:** `Tokenizer`
- **Raises:** `PatternError` if the custom pattern is invalid regex.

```python
# built-in pattern
tokenizer = bytetok.get_tokenizer("llama3")

# custom pattern
tokenizer = bytetok.get_tokenizer(custom_pattern=r"'s|'t|'re|'ve|'m|'ll|'d| ?\w+")
```

#### `bytetok.from_pretrained(model_path)`

Load a previously saved tokenizer from a `.model` file. The tokenizer type is auto-detected from the file header.

- **model_path** (`str`) -- Path to the `.model` file.
- **Returns:** `Tokenizer` (either `BasicTokenizer` or `RegexTokenizer` depending on what was saved).
- **Raises:** `ModelLoadError` if the file does not exist, has the wrong extension, contains an unknown tokenizer type, or has a version mismatch.

```python
tokenizer = bytetok.from_pretrained("my_tokenizer.model")
```

#### `bytetok.get_strategy(name="none-raise", allowed_subset=None)`

Create a special token handling strategy for use with `encode()`.

- **name** (`"all" | "none" | "none-raise" | "custom"`) -- Strategy name.
- **allowed_subset** (`set[str] | None`) -- Required when `name="custom"`. The set of special token strings to allow.
- **Returns:** `SpecialTokenStrategy`
- **Raises:** `StrategyError` if the name is unknown or `"custom"` is used without `allowed_subset`.

```python
strategy = bytetok.get_strategy("all")
strategy = bytetok.get_strategy("custom", allowed_subset={"<|endoftext|>"})
```

#### `bytetok.list_patterns()`

Return the names of all available built-in regex patterns.

- **Returns:** `list[str]`

```python
bytetok.list_patterns()
# ['GPT2', 'GPT4', 'GPT4O', 'LLAMA3', 'QWEN2', 'DEEPSEEK_CODER', 'DEEPSEEK_LLM']
```

#### `bytetok.get_pattern(name)`

Get the regex pattern string for a specific built-in pattern by name.

- **name** (`str`) -- Name of the built-in pattern (case-insensitive).
- **Returns:** `str` -- The regex pattern string.
- **Raises:** `PatternError` if the pattern name is unknown.

```python
# get a specific pattern string
pattern_str = bytetok.get_pattern("llama3")

# use it to create a tokenizer
tokenizer = bytetok.RegexTokenizer(pattern=pattern_str)
```

#### `bytetok.list_strategies()`

Return the names of all available special token strategies.

- **Returns:** `list[str]`

```python
bytetok.list_strategies()
# ['all', 'none', 'none-raise', 'custom']
```

---

### Tokenizer Classes

All tokenizers inherit from the abstract base class `Tokenizer`. The two concrete implementations are `BasicTokenizer` and `RegexTokenizer`.

> The `BasicTokenizer` serves as a documentation for the simplest implementation of a BPE tokenizer. It is **not recommended** for actual use because `decode()` reconstructs text by decoding a raw byte stream as UTF-8 with replacement (`errors="replace"`), which can lose information for invalid UTF-8 byte sequences (e.g. broken multi-byte codepoints become `�`).
>
> All ByteTok's factory methods default to `RegexTokenizer`. For custom extensions or implementations, always inherit from `RegexTokenizer`.

#### `Tokenizer` (abstract base class)

Manages vocabulary, byte pair merges, and serialization. You **do not** instantiate this directly; use `RegexTokenizer` or the factory functions instead.

##### Attributes

| Attribute      | Type                        | Description                                     |
| -------------- | --------------------------- | ----------------------------------------------- |
| `merges`       | `dict[tuple[int,int], int]` | Byte pair -> merged token ID mapping.           |
| `vocab`        | `dict[int, bytes]`          | Token ID -> byte sequence mapping.              |
| `pat`          | `str`                       | Regex pattern used for text splitting (if any). |
| `special_toks` | `dict[str, int]`            | Special token string -> token ID mapping.       |

##### `train(text, vocab_size, verbose=False, show_progress=True)`

Train the tokenizer by learning byte pair merges from the input.

- **text** (`str | list[str]`) -- Training corpus. Lists are concatenated.
- **vocab_size** (`int`) -- Target vocabulary size. Must be > 256.
- **verbose** (`bool`) -- Log each merge operation. Default: `False`.
- **show_progress** (`bool`) -- Display a progress bar during training. Default: `True`.
- **Raises:** `VocabularyError` if `vocab_size <= 256`. `TrainingError` if the input is empty.

##### `encode(text, strategy=None)`

Encode text into a list of integer token IDs.

- **text** (`str`) -- Text to encode.
- **strategy** (`SpecialTokenStrategy | None`) -- How to handle special tokens. `None` means no special token handling.
- **Returns:** `list[int]`

##### `encode_batch(texts, strategy=None, show_progress=True)`

Encode multiple texts in parallel via Rust/Rayon and return a list of token ID lists.

- **texts** (`list[str]`) -- Texts to encode.
- **strategy** (`SpecialTokenStrategy | None`) -- How to handle special tokens. `None` means no special token handling.
- **show_progress** (`bool`) -- Display a progress bar. Default: `True`.
- **Returns:** `list[list[int]]`
- **Raises:** `TrainingError` if the tokenizer has not been trained yet. `TokenizationError` if encoding fails.

```python
results = tokenizer.encode_batch(["Hello world", "foo bar"])
# [[...], [...]]
```

##### `decode(tokens, errors=None)`

Decode a list of token IDs back into text.

- **tokens** (`list[int]`) -- Token IDs to decode.
- **errors** (`str | None`) -- How to handle invalid UTF-8 — `"strict"` or `"replace"`. Default: `"replace"`.
- **Returns:** `str`
- **Raises:** `VocabularyError` if a token ID is not in the vocabulary (RegexTokenizer).

##### `decode_batch(token_batch, errors=None, show_progress=True)`

Decode multiple token sequences in parallel via Rust/Rayon.

- **token_batch** (`list[list[int]]`) -- List of token ID sequences to decode.
- **errors** (`str | None`) -- How to handle invalid UTF-8 — `"strict"` or `"replace"`. Default: `"replace"`.
- **show_progress** (`bool`) -- Display a progress bar. Default: `True`.
- **Returns:** `list[str]`
- **Raises:** `TrainingError` if the tokenizer has not been trained yet. `VocabularyError` if any token ID is not in the vocabulary.

```python
texts = tokenizer.decode_batch([[464, 995], [8479]])
# ["Hello", "world"]
```

##### `save(file_prefix)`

Save the trained tokenizer to disk. Creates two files:

- `<file_prefix>.model` -- Binary merge mappings (used by `load()` / `from_pretrained()`).
- `<file_prefix>.vocab` -- Human-readable token representations.

Parameters:

- **file_prefix** (`str`) -- Path prefix for the output files.
- **Raises:** `TrainingError` if the tokenizer has not been trained yet.

```python
tokenizer.save("models/my_tok")
# creates models/my_tok.model and models/my_tok.vocab
```

##### `load(model_filename)`

Load tokenizer state from a `.model` file. Restores merges, special tokens, and rebuilds the vocabulary.

- **model_filename** (`str`) -- Path to the `.model` file.
- **Raises:** `ModelLoadError` on missing file, wrong extension, version mismatch, or type mismatch.

```python
tokenizer = bytetok.RegexTokenizer()
tokenizer.load("models/my_tok.model")
```

##### `set_special_tokens(special_toks)`

Replace the full set of special tokens with user-assigned IDs. Must be called **after** training. To extend existing tokens, pass the merged dict.

- **special_toks** (`dict[str, int]`) -- Dictionary mapping token strings to integer IDs.
- **Raises:** `TrainingError` if called before training. `SpecialTokenError` if any two entries share the same ID. `VocabularyError` if any ID collides with the BPE vocabulary (IDs must be ≥ `256 + len(merges)`).

```python
tok.train(text, vocab_size=1000)

# assign custom IDs to special tokens
tok.set_special_tokens({"<|endoftext|>": 15005, "<|pad|>": 13005})

# extend with additional special tokens
tok.set_special_tokens({**tok.special_toks, "<|start|>": 20000})

# encode with special token awareness
strategy = bytetok.get_strategy("all")
tokens = tok.encode("Hello<|endoftext|>", strategy=strategy)
text = tok.decode(tokens)
```

---

#### `BasicTokenizer()`

Tokenizer that operates directly on raw byte sequences without any regex splitting. Does not support special token strategies.

```python
tok = bytetok.BasicTokenizer()
tok.train("Hello world", vocab_size=300)
tokens = tok.encode("Hello")
text = tok.decode(tokens)
```

All methods are inherited from `Tokenizer`. The `strategy` parameter on `encode()` is accepted but ignored.

It is recommended not to use this class. Use `RegexTokenizer` instead.

---

#### `RegexTokenizer(pattern=None)`

Tokenizer that splits text with a regex pattern before applying BPE. Supports special token registration and strategies.

- **pattern** (`str | None`) -- Regex pattern for text splitting. Defaults to the `gpt4o` pattern when `None`.

```python
tok = bytetok.RegexTokenizer()                     # default gpt4o pattern
tok = bytetok.RegexTokenizer(pattern=r"\w+|\S")    # custom pattern
```

All methods are inherited from `Tokenizer`, including `set_special_tokens()`, `encode_batch()`, and `decode_batch()`.

---

### TokenPattern

`TokenPattern` is a `str` enum containing pre-defined regex patterns sourced from popular tokenizer implementations.

#### `TokenPattern.get(name)`

Look up a pattern by name (case-insensitive).

- **name** (`str`) -- Pattern name.
- **Returns:** `str` -- The regex pattern string.
- **Raises:** `PatternError` if the name is unknown.

```python
pattern = bytetok.TokenPattern.get("gpt4o")
```

#### Available Patterns

- `gpt2`
- `gpt4`
- `gpt4o`
- `llama3`
- `qwen2`
- `qwen35`
- `glm4`
- `kimi-k2`
- `deepseek-coder`
- `deepseek-llm`

---

### Special Token Strategies

Strategies control how special tokens are recognised during `encode()` and `encode_batch()`. Pass a strategy instance as the `strategy` parameter.

#### `SpecialTokenStrategy` (abstract base class)

Base class. Subclass this to implement custom strategies.

##### `handle(text, special_toks)`

- **text** (`str`) -- The text being encoded.
- **special_toks** (`dict[str, int]`) -- All registered special tokens.
- **Returns:** `dict[str, int]` -- The subset of special tokens to apply.

#### `AllowAllStrategy`

Allows all registered special tokens to be recognised during encoding.

#### `AllowNoneStrategy`

Silently ignores all special tokens. They are treated as regular text.

#### `AllowNoneRaiseStrategy`

Raises `SpecialTokenError` if any registered special token is found in the input text.

#### `AllowCustomStrategy(allowed_subset)`

Allows only a specified subset of special tokens.

- **allowed_subset** (`set[str]`) -- The special token strings to allow.

```python
# via factory (recommended)
strategy = bytetok.get_strategy("custom", allowed_subset={"<|endoftext|>"})

# or instantiate directly
strategy = bytetok.AllowCustomStrategy({"<|endoftext|>"})
```

---

### Progress Indicators

Training, batch encoding, and batch decoding operations display a terminal progress bar by default to provide real-time visibility into long-running operations. The progress bar is rendered on the Rust side via `indicatif`.

All methods that accept a `show_progress` parameter:

| Method          | Default |
| --------------- | ------- |
| `train()`       | `True`  |
| `encode_batch()`| `True`  |
| `decode_batch()` | `True`  |

Set `show_progress=False` to suppress the progress bar in CI pipelines or when logging to a file.

```python
# silent training
tok.train(text, vocab_size=5000, show_progress=False)

# silent batch encode
tokens = tok.encode_batch(texts, show_progress=False)
```

---

### Exceptions

All exceptions inherit from `ByteTokError` (importable from `bytetok.errors`).

| Exception           | Raised when                                                              |
| ------------------- | ------------------------------------------------------------------------ |
| `ByteTokError`      | Base exception for all bytetok errors.                                   |
| `VocabularyError`   | `vocab_size <= 256` during training, or unknown token ID during decode.  |
| `TrainingError`     | Training input is empty or too short.                                    |
| `ModelLoadError`    | Loading a `.model` file fails (missing, wrong format, version mismatch). |
| `PatternError`      | A regex pattern fails to compile.                                        |
| `SpecialTokenError` | Special token handling fails (e.g. `AllowNoneRaiseStrategy` finds one).  |
| `StrategyError`     | Unknown strategy name or missing `allowed_subset` for custom strategy.   |
| `TokenizationError` | General tokenization failure.                                            |

```python
from bytetok.errors import ModelLoadError

try:
    tok = bytetok.from_pretrained("missing.model")
except ModelLoadError as e:
    print(e)
```

---

### Model File Format

`save()` produces two files:

**`.model`** -- Machine-readable format used by `load()` and `from_pretrained()`:

```text
ByteTok <version>
type regex
re <pattern>
---
<n_special_tokens>
<special_token_string> <token_id>
...
---
<tok_a> <tok_b> <merged_tok>
...
```

**`.vocab`** -- Human-readable vocabulary for inspection:

```text
ST [256] <|endoftext|>
[0] \u0000
...
[258] [he][llo] -> hello
```

---
