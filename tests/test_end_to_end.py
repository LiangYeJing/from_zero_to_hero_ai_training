import json
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from ai_training.common import Recorder,load_gpt
from ai_training.inference import generate,cached_forward
from ai_training.distill import kd_loss,epoch as kd_epoch
from ai_training.rl import rollout,epoch as rl_epoch
from ai_training.evaluation import replay,scan
from transformer_chapter.models import GPTLanguageModel
from transformer_chapter.models.vit import VisionTransformer
from transformer_chapter.data import ByteBPETokenizer


def small():
    return GPTLanguageModel(261,d_model=16,num_heads=4,num_layers=1,ffn_dim=32,block_size=8,dropout=0.).eval()


def test_decode_consistency():
    torch.manual_seed(7); model=small(); draft=small(); heads=nn.ModuleList([nn.Linear(16,261),nn.Linear(16,261)]).eval(); ids=torch.tensor([[2,12,24]])
    logits,cache=cached_forward(model,ids[:,:2]); next_logits,_=cached_forward(model,ids[:,2:],cache)
    assert torch.allclose(next_logits,model(ids)[:,-1:],atol=2e-6)
    expected,_=generate(model,ids,12)
    for mode in ('cache','draft','mtp'):
        actual,_=generate(model,ids,12,mode=mode,draft=draft,heads=heads,k=3)
        assert torch.equal(expected,actual)


def test_kd_and_rl_updates():
    teacher=small().requires_grad_(False); student=small(); heads=nn.ModuleList([nn.Linear(16,261)]); x=torch.randint(5,260,(4,6)); y=torch.randint(5,260,(4,6)); loader=DataLoader(TensorDataset(x,y),batch_size=2)
    opt=torch.optim.AdamW(list(student.parameters())+list(heads.parameters()),lr=.001); args=SimpleNamespace(device='cpu',alpha=.5,temperature=2.,mtp_weight=.2,prompt_tokens=2,response_tokens=2,beta=.01)
    assert kd_epoch(student,teacher,heads,loader,args,opt)['ce']>0
    assert all(p.grad is None for p in teacher.parameters())
    assert heads[0].weight.grad is not None
    assert 0<=rl_epoch(student,teacher,loader,args,opt)['reward']<=1


def test_record_and_replay(tmp_path):
    model=small(); tok=ByteBPETokenizer(); opt=torch.optim.Adam(model.parameters()); run=tmp_path/'07_distillation/artifacts/wikitext2/draft_gpt/run'; run.mkdir(parents=True)
    cfg={'task':'causal_language_modeling','model':'draft_gpt','dataset':'wikitext2','block_size':8}; rec=Recorder(run,cfg,tok,{})
    for i in (1,2): rec.save(i,model,opt,{'loss':float(i)},{'loss':3.-i})
    rec.finish({'loss':1.}); assert len(scan(tmp_path))==2
    assert len((run/'history.jsonl').read_text().splitlines())==2
    assert (run/'checkpoints/epoch_0001.pt').exists(); loaded,_,ck=load_gpt(run/'best.pt'); assert ck['epoch']==2
    data=tmp_path/'data'; data.mkdir(); (data/'validation.jsonl').write_text(json.dumps({'sample_id':'1','modality':'text','payload':{'text':'hello world '*8}})+'\n')
    assert replay(run/'best.pt',data,None,'validation',2,'cpu')['loss']>0


def test_vit():
    m=VisionTransformer(10,d_model=16,num_heads=4,num_layers=1,ffn_dim=32)
    assert m(torch.randn(2,3,32,32)).shape==(2,10)
