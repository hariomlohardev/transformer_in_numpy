import numpy as np
import matplotlib.pyplot as plt

from dataclasses import dataclass

from nn.base import Base
from nn.layers import Linear ,Embedding
from nn.block import DecoderBlock
from nn.norm import LayerNorm 
from nn.loss import CrossEntropy
from nn.optim import AdamW
from nn.data_loader import Data
from nn.utils import softmax


@dataclass
class Config:
    
    EPOCH = 100

    B : int = 64
    VOCAB_SIZE : int = 512
    block_size : int = 32
    T : int = block_size

    LR = 1e-3

    n_block : int = 2
    emb_d : int = 64
    n_head : int = 4


    train_path = r"data\splits\train.txt"
    val_path = r"data\splits\val.txt"
    test_path = r"data\splits\test.txt"


    dtype : np.dtype = np.float32
    assert emb_d % n_head == 0


class Model(Base):
    def __init__(self,conf:Config):
        super().__init__()
        self.conf = conf

        self.wpe = Embedding(conf.VOCAB_SIZE ,conf.emb_d , dtype=conf.dtype)

        self.blocks = [DecoderBlock(conf.emb_d , conf.n_head, block_size=conf.block_size, dtype = conf.dtype) for _ in range(conf.n_block)]

        self.layernorm = LayerNorm(emb_d=conf.emb_d , dtype=conf.dtype)
        self.fc = Linear(conf.emb_d , conf.VOCAB_SIZE , bias=False , dtype=conf.dtype)

        self.fc.weights.data = self.wpe.linear.weights.data.T
        self.fc.weights.grad = self.wpe.linear.weights.grad.T


    def generate(model ,inp:str,data:Data, max_token = 10):

        idx = data.encode(inp)
        idx = np.array(idx).reshape(1,-1)

        for _ in range(max_token):

            logits = model(idx[:,-model.conf.T:])
            prob = softmax(logits)
            next_id = prob.argmax(axis=-1)[:, -1:]

            idx = np.concatenate([idx, next_id], axis=-1)

        out = idx.squeeze(0).tolist()
        return data.decode(out)


        
        

    def forward(self, ids):
        max_id = ids.max().item()

        if max_id >= self.conf.VOCAB_SIZE:
            raise ValueError(
                f"please provide correct ids your max {max_id} but the VOCAB_SIZE is {self.conf.VOCAB_SIZE}"
            )

        wpe = self.wpe(ids)
        z = wpe
        for block in self.blocks:
            z = block(z)

        layernorm = self.layernorm(z)
        logits = self.fc(layernorm)
        return logits


    def backward(self,dL):

        dlayer_norm = self.fc.backward(dL)

        dz = self.layernorm.backward(dlayer_norm)

        for block in reversed(self.blocks):
            dz = block.backward(dz)

        self.wpe.backward(dz)

    def parameters(self):
        blocks_parm = [param for block in self.blocks for param in block.parameters()]
        return [*self.wpe.parameters() , *blocks_parm , *self.layernorm.parameters() , *self.fc.parameters() ]



data  = Data(conf=Config())

model = Model(conf=Config())
loss_fn = CrossEntropy(model=model)
opt = AdamW(model.parameters() , lr =1e-2)


def grad_cliping(parms):
    grads = []
    for p in parms:
        grads.append((p.grad**2).sum())

    G = np.sqrt(sum(grads))

    c = min(np.array(1),1/(G))

    for p in parms:
        p.grad = c * p.grad

    return G , c


def train_epoch(model, data, loss_fn, opt):
    ls = []
    n = 0
    for xs,ys in data.iter_batches():
        opt.zero_grad()
        logits = model(xs)
        loss = loss_fn(logits , ys)
        ls.append(loss)
        n += 1
        loss_fn.backward()
        grad_cliping(model.parameters())
        opt.step()
    return sum(ls)/n

def val_epoch(model, data, loss_fn):
    ls = []
    n = 0
    for xs,ys in data.iter_batches("val"):
        logits = model(xs)
        loss = loss_fn(logits , ys)
        ls.append(loss)
        n += 1
    return sum(ls)/n


INP_TXT = """SEBASTIAN:
Bate, I beseech you, widow Dido."""

print("Before training output of model")
print(model.generate(INP_TXT,data,max_token=15))


for i in range(1):
    train_loss = train_epoch(model,data,loss_fn,opt)
    val_loss = val_epoch(model,data,loss_fn)
    print(f"""Epoch : {i+1}\nTrain Loss : {train_loss}\nVal Loss \n""")

    if i % 5 == 0:
        print("generated sample")
        print(model.generate(INP_TXT,data,max_token=200))
        print("\n")


