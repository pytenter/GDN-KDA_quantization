from dataclasses import dataclass
import torch,numpy as np
@dataclass
class Linear:
    mean: np.ndarray
    std: np.ndarray
    w: np.ndarray
    b: np.ndarray

    @staticmethod
    def design(x,mean,std):
        return np.clip((np.where(np.isfinite(x),x,mean)-mean)/std,-12.,12.)

    def predict(self,x):
        z=self.design(x,self.mean,self.std)@self.w+self.b
        return 1/(1+np.exp(-np.clip(z,-40,40)))

    def serialize(self):
        return {k:x.tolist() for k,x in vars(self).items()}

    @classmethod
    def restore(cls,state):
        return cls(**{k:np.asarray(state[k],np.float32) for k in ("mean","std","w","b")})


def standard(x):
    n=np.isfinite(x)
    safe=np.where(n,x,0.)
    count=n.sum(0).clip(1)
    mean=(safe.sum(0)/count).astype(np.float32)
    var=(np.where(n,(x-mean)**2,0.).sum(0)/count)**.5
    return mean,np.maximum(var,1e-5).astype(np.float32)


def fit(x,y,seed,epochs=31):
    """Small multi-output logistic probe with independent seeded minibatch updates."""
    mu,sc=standard(x)
    features=torch.from_numpy(Linear.design(x,mu,sc).astype(np.float32))
    labels=torch.as_tensor(y,dtype=torch.float32)
    torch.manual_seed(seed)
    net=torch.nn.Linear(features.shape[1],labels.shape[1])
    optimizer=torch.optim.AdamW(net.parameters(),lr=.017,weight_decay=.12)
    binary=torch.nn.BCEWithLogitsLoss()
    generator=torch.Generator().manual_seed(seed+911)
    for _ in range(epochs):
        for ix in torch.randperm(len(features),generator=generator).split(192):
            optimizer.zero_grad(set_to_none=True)
            value=binary(net(features[ix]),labels[ix])
            value.backward()
            optimizer.step()
    return Linear(mu,sc,net.weight.detach().numpy().T.copy(),net.bias.detach().numpy().copy())

