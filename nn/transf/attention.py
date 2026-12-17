import numpy as np 
from nn.utils.softmax import softmax


def _attention(k, q, v,mask=None):
    """Attention Calculation ..    """


    scores = q @ k.transpose(0,2,1) # (B,T,emb_d) @ (B,emb_d,T) ---> (B,T,T)

    if mask is not None:
        scores = np.where(mask == 0 , float("-inf") , scores)
    
    wei = softmax(scores)

    out = wei @ v # (B, T, T)@ (B, T, emb_d)
    return out



class Head(Base):
    def __init__(self, emb_d ,Dh,bias=False):
        super().__init__()
        self.Dh = Dh
        self.key = Linear(emb_d , Dh , bias=bias)
        self.query = Linear(emb_d , Dh , bias=bias)
        self.value = Linear(emb_d , Dh , bias=bias)

        self.proj = Linear(Dh , emb_d , bias=bias)

        self.cache = []

    def forward(self, x, masked=True):
        B,T,emb_d = x.shape


        k = self.key(x)   # (B, T, emb_d) @ (emb_d,Dh) ---> (B, T, Dh)
        q = self.query(x) # (B, T, emb_d) @ (emb_d,Dh) ---> (B, T, Dh)
        v = self.value(x) # (B, T, emb_d) @ (emb_d,Dh) ---> (B, T, Dh)

        if masked:
            mask = np.tril(np.ones((T,T)))
        else:
            mask = None

        wei , (scores, qk_masked) = Head._attention(k,q,v,Dh=self.Dh , mask=mask) # (B,T,Dh)

        self.cache.append((k , q, v, scores, mask))
        out = self.proj(wei) # (B,T,Dh) @ (Dh,emb_d) ---> (B,T,emb_d)
        return out



    @staticmethod
    def _attention(k, q, v,Dh,mask=None):
        """Attention Calculation ..   """
        
        qk_t = q @ k.transpose(0,2,1) # (B,T,Dh) @ (B,Dh,T) ---> (B,T,T)
        qk_scal = qk_t * Dh ** -0.5   # (B,T,T)

        if mask is not None:
            qk_masked = np.where(mask == 0 , float("-inf") , qk_scal) # (B,T,T)

        else:
            qk_masked = qk_scal
        
        scores = softmax(qk_masked) # (B,T,T)

        wei = scores @ v # (B, T, T) @ (B, T, Dh) ---> (B,T,Dh)
        
        chache = (scores, qk_masked)
        
        return wei , chache
    


    def backward(self, dL):
        # dL (B,T,emb_d)

        k , q, v, scores, mask = self.cache.pop()

        dwei = self.proj.backward(dL) # (B,T,emb_d) @ (emb_d,Dh) ---> (B,T,Dh)

        dv = scores.transpose(0,2,1) @ dwei # (B,T,T) @ (B,T,Dh) ---> (B,T,Dh)
        dscores = dwei @ v.transpose(0,2,1) # (B,T,Dh) @ (B,Dh,T) ---> (B,T,T)

        dqk_masked = scores * (dscores - np.sum(dscores * scores, axis=-1, keepdims=True)) # (B,T,T) @ (B,T,T) ---> (B,T,T)
         
        if mask is not None:
            dqk_masked = np.where(mask == 0, 0, dqk_masked)

        dqk_t = dqk_masked * self.Dh ** -0.5 # (B,T,T)

        dq = dqk_t @ k # (B,T,T) @ (B,T,Dh) ---> (B,T,Dh)
        dk = dqk_t.transpose(0,2,1) @ q  # (B,T,T) @ (B,T,Dh)



        dx = self.key.backward(dk)
        dx += self.query.backward(dq)
        dx += self.value.backward(dv)
        return dx