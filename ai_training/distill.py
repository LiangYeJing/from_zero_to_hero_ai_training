"""07：同一 tokenizer 的 logits 蒸馏，以及可选的多 token 预测辅助头。"""
import argparse, math, time
import torch
from torch import nn
import torch.nn.functional as F
from transformer_chapter.models import GPTLanguageModel
from . import ROOT, DATA
from .common import load_gpt, lm_loaders, new_run, Recorder, load_checkpoint, set_seed, fingerprint, evaluate_language_model


def kd_loss(student,teacher,targets,temperature,alpha):
    ce=F.cross_entropy(student.flatten(0,1),targets.flatten())
    # KL(teacher || student)，T² 修正温度改变造成的梯度尺度。
    kd=F.kl_div(F.log_softmax(student.float()/temperature,-1),F.softmax(teacher.float()/temperature,-1),reduction='sum') / targets.numel() * temperature**2
    return (1-alpha)*ce+alpha*kd,ce,kd


def epoch(student,teacher,heads,loader,a,opt=None):
    student.train(opt is not None); heads.train(opt is not None); teacher.eval(); sums={'loss':0.,'ce':0.,'kd':0.,'mtp_loss':0.,'objective':0.}; count=0; start=time.perf_counter()
    for x,y in loader:
        x,y=x.to(a.device),y.to(a.device)
        with torch.no_grad(): t=teacher(x)
        with torch.set_grad_enabled(opt is not None):
            h=student.hidden_states(x); logits=student.lm_head(h); loss,ce,kd=kd_loss(logits,t,y,a.temperature,a.alpha)
            # 第 j 个辅助头预测 t+j+2；尾部没有真实标签的位置不参与损失。
            auxiliary=[F.cross_entropy(head(h[:,:-(j+1)]).flatten(0,1),y[:,j+1:].reshape(-1)) for j,head in enumerate(heads)]
            mtp=torch.stack(auxiliary).mean() if auxiliary else loss.new_zeros(())
            loss=loss+a.mtp_weight*mtp
            if opt is not None:
                opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(list(student.parameters())+list(heads.parameters()),1.); opt.step()
        n=y.numel(); count+=n
        for k,v in {'loss':ce,'ce':ce,'kd':kd,'mtp_loss':mtp,'objective':loss}.items(): sums[k]+=v.item()*n
    result={k:v/count for k,v in sums.items()}; result.update(perplexity=math.exp(min(result['ce'],80)),seconds=time.perf_counter()-start,tokens=count); return result


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--teacher',required=True); p.add_argument('--data-dir',default=str(DATA/'wikitext2')); p.add_argument('--output',default=str(ROOT/'07_distillation/artifacts')); p.add_argument('--d-model',type=int,default=64); p.add_argument('--num-heads',type=int,default=4); p.add_argument('--num-layers',type=int,default=2); p.add_argument('--ffn-dim',type=int,default=128); p.add_argument('--epochs',type=int,default=5); p.add_argument('--batch-size',type=int,default=16); p.add_argument('--learning-rate',type=float,default=3e-4); p.add_argument('--alpha',type=float,default=.5); p.add_argument('--temperature',type=float,default=2.); p.add_argument('--mtp-heads',type=int,default=2); p.add_argument('--mtp-weight',type=float,default=.25); p.add_argument('--max-blocks',type=int,default=0); p.add_argument('--seed',type=int,default=42); p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); a=p.parse_args()
    if not 0<=a.alpha<=1 or a.temperature<=0 or min(a.epochs,a.batch_size,a.num_heads,a.d_model,a.num_layers,a.ffn_dim)<1 or a.d_model%a.num_heads or a.mtp_heads<0 or a.mtp_weight<0 or a.learning_rate<=0: p.error('参数非法')
    set_seed(a.seed); teacher,tok,_=load_gpt(a.teacher,a.device); teacher.requires_grad_(False)
    cfg={**teacher.model_config,'d_model':a.d_model,'num_heads':a.num_heads,'num_layers':a.num_layers,'ffn_dim':a.ffn_dim}
    if a.mtp_heads>=cfg['block_size']: p.error('MTP 头数必须小于 block size')
    student=GPTLanguageModel(**cfg).to(a.device); heads=nn.ModuleList(nn.Linear(a.d_model,tok.vocab_size,bias=False) for _ in range(a.mtp_heads)).to(a.device)
    loaders,hashes=lm_loaders(a.data_dir,tok,student.block_size,a.batch_size,a.seed,a.max_blocks)
    run=new_run(a.output,'wikitext2','draft_gpt'); config={**vars(a),'dataset':'wikitext2','model':'draft_gpt','task':'causal_language_modeling','model_config':cfg,'teacher_sha256':fingerprint(a.teacher),'teacher_parameters':sum(p.numel() for p in teacher.parameters()),'student_parameters':sum(p.numel() for p in student.parameters()),'mtp_parameters':sum(p.numel() for p in heads.parameters()),'selection':'next-token CE'}
    rec=Recorder(run,config,tok,hashes); opt=torch.optim.AdamW(list(student.parameters())+list(heads.parameters()),lr=a.learning_rate)
    for e in range(1,a.epochs+1): rec.save(e,student,opt,epoch(student,teacher,heads,loaders['train'],a,opt),epoch(student,teacher,heads,loaders['validation'],a),{'mtp_state':heads.state_dict(),'mtp_heads':a.mtp_heads})
    student.load_state_dict(load_checkpoint(run/'best.pt')['model_state']); rec.finish(evaluate_language_model(student,loaders['test'],device=a.device))
if __name__=='__main__': main()
