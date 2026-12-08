import pytest
torch = pytest.importorskip("torch")
from scripts.dpo_reference_first import reference_first_class

class ToyTrainer:
    def __init__(self):self.events=[]
    def compute_reference_log_probs(self, model, batch):
        self.events.append('reference')
        return torch.tensor([.4]),torch.tensor([.1])
    def get_batch_loss_metrics(self, model, batch, train_eval='train'):
        self.events.append('policy')
        policy_chosen=model*batch['chosen'];policy_rejected=model*batch['rejected']
        chosen,rejected=self.compute_reference_log_probs(model,batch)
        loss=-torch.nn.functional.logsigmoid(.1*((policy_chosen-policy_rejected)-(chosen-rejected))).mean()
        return loss,{}

def test_order_change_preserves_loss_gradient_and_single_reference_call():
    original=ToyTrainer();reordered=reference_first_class(ToyTrainer)()
    a=torch.tensor([.7],requires_grad=True);b=a.detach().clone().requires_grad_(True)
    batch={'chosen':torch.tensor([2.]),'rejected':torch.tensor([.5])}
    loss_a,_=original.get_batch_loss_metrics(a,batch);loss_b,_=reordered.get_batch_loss_metrics(b,batch)
    loss_a.backward();loss_b.backward()
    assert torch.equal(loss_a,loss_b) and torch.equal(a.grad,b.grad)
    assert original.events==['policy','reference']
    assert reordered.events==['reference','policy']
    assert not hasattr(reordered,'_reference_first_cache')

def test_reference_cache_is_removed_after_failed_policy_forward():
    class Failed(ToyTrainer):
        def get_batch_loss_metrics(self,*args,**kwargs):raise RuntimeError('policy failed')
    trainer=reference_first_class(Failed)()
    with pytest.raises(RuntimeError):trainer.get_batch_loss_metrics(None,{})
    assert not hasattr(trainer,'_reference_first_cache')

