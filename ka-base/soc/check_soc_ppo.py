import torch
from soc_ppo import objective
def test():
    cur=torch.tensor([[0.,0.,0.,0.,0.],[0.,0.,0.,0.,0.]],requires_grad=True)
    old= -torch.log(torch.tensor([[.4,.9,1.2,1.4,4.]]*2))
    ref=torch.tensor([[0.,0.,0.,0.,0.]]*2)
    mask=torch.ones_like(cur,dtype=torch.bool)
    adv=torch.tensor([[1.],[-1.]])
    value,_,_,_=objective(cur,old,ref,adv,mask)
    value.sum().backward()
    assert torch.allclose(cur.grad,torch.tensor([[-.4,-.9,-1.2,0.,0.],[0.,.9,1.2,1.4,0.]]))
    cur.grad=None
    loss,_,_,kl=objective(cur,old,ref+1.e6,adv,mask)
    loss.sum().backward()
    assert torch.isfinite(cur.grad).all() and kl.max()<=10.
    print('SOC_PPO_OK')
if __name__=='__main__':test()
