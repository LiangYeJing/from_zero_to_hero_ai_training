"""06：基于真实语料续写的 REINFORCE；奖励是可验证的 token 匹配，不是人类偏好。"""
import argparse, time, copy
import torch
import torch.nn.functional as F
from . import ROOT, DATA
from .common import load_gpt, lm_loaders, new_run, Recorder, load_checkpoint, set_seed, fingerprint, evaluate_language_model


def rollout(model, reference, prefix, target, *, sample):
    # 固定长度任务：不提前截断 EOS，奖励按真实目标位置逐个匹配。
    seq=prefix; log_probs=[]; kl=[]; tokens=[]
    for _ in range(target.size(1)):
        logp=F.log_softmax(model(seq)[:,-1].float(),dim=-1)
        with torch.no_grad(): ref=F.log_softmax(reference(seq)[:,-1].float(),dim=-1)
        action=torch.multinomial(logp.exp(),1) if sample else logp.argmax(-1,keepdim=True)
        log_probs.append(logp.gather(1,action).squeeze(1))
        kl.append((logp.exp()*(logp-ref)).sum(-1))
        tokens.append(action); seq=torch.cat([seq,action],dim=1)
    reward=(torch.cat(tokens,1)==target).float().mean(1)
    return reward,torch.stack(log_probs,1).sum(1),torch.stack(kl,1).mean(1)


def epoch(model, ref, loader, args, opt=None):
    # eval() 关闭 dropout，使采样策略与计算 log probability 一致；eval 不会禁用梯度。
    model.eval(); ref.eval(); sums={'loss':0.,'reward':0.,'kl':0.,'policy_loss':0.}; count=0; start=time.perf_counter()
    for x,y in loader:
        x=x.to(args.device); y=y.to(args.device)
        prefix=x[:,:args.prompt_tokens]; target=y[:,args.prompt_tokens-1:args.prompt_tokens-1+args.response_tokens]
        with torch.no_grad(): baseline,_,_=rollout(model,ref,prefix,target,sample=False)
        with torch.set_grad_enabled(opt is not None):
            reward,logp,kl=rollout(model,ref,prefix,target,sample=opt is not None)
            pg=-((reward-baseline).detach()*logp).mean()
            objective=pg+args.beta*kl.mean()
            if opt is not None:
                opt.zero_grad(set_to_none=True); objective.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
        n=len(x); count+=n
        for k,v in {'loss':1-reward.mean().item(),'reward':reward.mean().item(),'kl':kl.mean().item(),'policy_loss':objective.item()}.items(): sums[k]+=n*v
    return {**{k:v/count for k,v in sums.items()},'seconds':time.perf_counter()-start,'samples':count}


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--checkpoint',required=True); p.add_argument('--data-dir',default=str(DATA/'wikitext2')); p.add_argument('--output',default=str(ROOT/'06_reinforcement_learning/artifacts'))
    p.add_argument('--epochs',type=int,default=3); p.add_argument('--batch-size',type=int,default=8); p.add_argument('--prompt-tokens',type=int,default=16); p.add_argument('--response-tokens',type=int,default=4); p.add_argument('--max-blocks',type=int,default=0); p.add_argument('--beta',type=float,default=.02); p.add_argument('--learning-rate',type=float,default=1e-5); p.add_argument('--seed',type=int,default=42); p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); a=p.parse_args()
    if min(a.epochs,a.prompt_tokens,a.response_tokens,a.batch_size)<1 or a.beta<0 or a.learning_rate<=0: p.error('参数非法')
    set_seed(a.seed); model,tok,_=load_gpt(a.checkpoint,a.device); ref=copy.deepcopy(model).requires_grad_(False).eval()
    if a.prompt_tokens+a.response_tokens>model.block_size: p.error('prompt + response 超过上下文长度')
    loaders,hashes=lm_loaders(a.data_dir,tok,a.prompt_tokens+a.response_tokens,a.batch_size,a.seed,a.max_blocks)
    run=new_run(a.output,'wikitext2','reinforce'); cfg={**vars(a),'dataset':'wikitext2','model':'reinforce','task':'continuation_rl','model_config':model.model_config,'parent_sha256':fingerprint(a.checkpoint),'selection':'1 - greedy token-match reward','reward':'exact positional token match'}
    rec=Recorder(run,cfg,tok,hashes); opt=torch.optim.AdamW(model.parameters(),lr=a.learning_rate)
    for e in range(1,a.epochs+1): rec.save(e,model,opt,epoch(model,ref,loaders['train'],a,opt),epoch(model,ref,loaders['validation'],a))
    model.load_state_dict(load_checkpoint(run/'best.pt')['model_state']); test=epoch(model,ref,loaders['test'],a); rec.finish(test)
if __name__=='__main__': main()
