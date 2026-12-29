import tiktoken

enc = tiktoken.get_encoding("gpt2") # bpe

class Tokenizer():
    def __init__(self, enc):
        self.enc = enc
        self.vocab_size = self.env.n_vocab

    def encode(self, text_str):
        ids = enc.encode_ordinary(text_str)
        ids.append(enc.eot_token)
        out = {'ids': ids, 'len': len(ids)}
        return out

    def decode(self, encoding):
        ids = encoding['ids'][:-1]
        text = self.enc.decode(ids)


def process(ex):
    ids = enc.encode_ordinary(ex["text"])
    ids.append(enc.eot_token)
    out = {'ids': ids, 'len': len(ids)}
    return out
