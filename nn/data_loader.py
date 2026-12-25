import numpy as np
from tokenizers import Tokenizer

class Data:
    def __init__(self,conf , path_to_tokenizer = r"tokenizer_assets\practical\tokenizer.json"):
        self.conf = conf

        self.tok = Tokenizer.from_file(path_to_tokenizer)

        with open(conf.train_path, "r") as f:
            train_txt = f.read()
        with open(conf.val_path, "r") as f:
            val_txt = f.read()
        with open(conf.test_path, "r") as f:
            test_txt = f.read()

        train_enc = self.encode(train_txt)
        val_enc = self.encode(val_txt)
        test_enc = self.encode(test_txt)

        self.train = self._build(train_enc)
        self.val = self._build(val_enc)
        self.test = self._build(test_enc)


    def _build(self,enc):
        stride = self.conf.block_size // 2
        block_size = self.conf.block_size

        x = []
        y = []
        for i in range(0, len(enc) - self.conf.block_size , stride):
            x.append(enc[i : i + block_size])
            y.append(enc[i + 1 : i + block_size + 1])

        return np.array(x), np.array(y)


    def iter_batches(self, split: str = "train", shuffle: bool = True, drop_last: bool = False):
        x, y = getattr(self, split)
        n = len(x)
        indices = np.arange(n)

        if shuffle:
            np.random.shuffle(indices)

        batch_size = self.conf.B
        limit = (n // batch_size) * batch_size if drop_last else n

        for start in range(0, limit, batch_size):
            batch_idx = indices[start : start + batch_size]
            yield x[batch_idx], y[batch_idx]


    def encode(self,string:str):
        return self.tok.encode(string).ids

    def decode(self , ids):
        return self.tok.decode(ids)
    
        