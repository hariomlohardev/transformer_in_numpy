import numpy as np 
from utils.func import softmax


def _attention(k, q, v,mask=None):
    """Attention Calculation ..    """


    scores = q @ k.transpose(0,2,1) # (B,T,emb_d) @ (B,emb_d,T) ---> (B,T,T)

    if mask is not None:
        scores = np.where(mask == 0 , float("-inf") , scores)
    
    wei = softmax(scores)

    out = wei @ v # (B, T, T)@ (B, T, emb_d)
    return out
