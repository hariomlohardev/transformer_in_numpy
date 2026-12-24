from tokenizers import Tokenizer

tok = Tokenizer.from_file("tokenizer_assets/practical/tokenizer.json")


def test_tok():
    # encode
    enc = tok.encode("Hello  world\n  café 😊")
    print(enc.ids) # [12, 45, ...]
    print(enc.tokens)

    # decode - must be reversible
    decoded = tok.decode(enc.ids)
    assert decoded == "Hello  world\n  café 😊"

    # also test: save/reload gives same IDs
    tok2 = Tokenizer.from_file("tokenizer_assets/practical/tokenizer.json")
    assert tok.encode("test").ids == tok2.encode("test").ids
