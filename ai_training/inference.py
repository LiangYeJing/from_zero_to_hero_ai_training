"""08：相同 target 模型下比较逐 token、KV Cache、draft/MTP 贪心投机解码。"""
import argparse, math, time
import torch
from torch import nn
from . import ROOT
from .common import load_gpt, new_run, write_json, fingerprint


def greedy(logits, model):
    # 与第四章一致：禁止生成控制 token，EOS 除外。
    logits=logits.clone()
    for i in (model.pad_id,1,2,4):
        if i<logits.size(-1): logits[...,i]=float('-inf')
    return logits.argmax(-1)


@torch.inference_mode()
def cached_forward(model, ids, cache=None):
    """复用第四章投影权重；缓存每一层历史 K/V。仅 eval 模式可用。"""
    if model.training: raise ValueError('KV cache 要求 eval 模式')
    offset=0 if cache is None else cache[0][0].size(-2)
    n=ids.size(1)
    if offset+n>model.block_size: raise ValueError('窗口超限，须重新 prefill')
    x=model.token_embedding(ids)*math.sqrt(model.token_embedding.embedding_dim)
    x=x+model.position_encoding.encoding[:,offset:offset+n].to(x.dtype)
    new_cache=[]
    for i,layer in enumerate(model.layers):
        norm=layer.norm_attention(x); attn=layer.attention
        q=attn._split_heads(attn.q_proj(norm)); k=attn._split_heads(attn.k_proj(norm)); v=attn._split_heads(attn.v_proj(norm))
        if cache is not None:
            k=torch.cat([cache[i][0],k],dim=-2); v=torch.cat([cache[i][1],v],dim=-2)
        scores=q@k.transpose(-2,-1)/math.sqrt(attn.head_dim)
        mask=torch.arange(offset+n,device=ids.device)[None,:]>torch.arange(offset,offset+n,device=ids.device)[:,None]
        weights=scores.masked_fill(mask,torch.finfo(scores.dtype).min).softmax(-1)
        context=(weights@v).transpose(1,2).contiguous().view(ids.size(0),n,attn.d_model)
        x=x+attn.out_proj(context); x=x+layer.feed_forward(layer.norm_ffn(x)); new_cache.append((k,v))
    return model.lm_head(model.final_norm(x)),new_cache


@torch.inference_mode()
def generate(target, ids, n, *, mode='greedy', draft=None, heads=None, k=4):
    if ids.ndim!=2 or ids.size(0)!=1 or ids.size(1)<1 or n<0 or k<1: raise ValueError('仅支持非空单序列，n>=0, k>=1')
    if mode not in ('greedy','cache','draft','mtp'): raise ValueError('未知模式')
    if mode in ('draft','mtp') and draft is None: raise ValueError('缺少 draft 模型')
    if mode=='mtp' and not heads: raise ValueError('缺少 MTP 头')
    target.eval(); seq=ids.clone(); initial=ids.size(1); calls=0; proposals=accepted=draft_calls=0; cache=None
    while seq.size(1)-initial<n:
        ctx=seq[:,-target.block_size:]; left=n-(seq.size(1)-initial)
        # 超过上下文后重建 cache，因为第四章的滑窗会重置绝对位置编码。
        if mode=='cache':
            if cache is None or cache[0][0].size(-2)>=target.block_size:
                logits,cache=cached_forward(target,ctx)
            else: logits,cache=cached_forward(target,ctx[:,-1:],cache)
            calls+=1; out=greedy(logits[:,-1],target).view(1,1)
        elif mode=='greedy' or ctx.size(1)>=target.block_size or left==1:
            out=greedy(target(ctx)[:,-1],target).view(1,1); calls+=1
        else:
            # 一次 target forward 验证候选；不能跨越窗口边界，否则位置编码语义改变。
            count=min(k,left,target.block_size-ctx.size(1))
            dctx=seq[:,-draft.block_size:]; guess=[]
            if mode=='draft':
                for _ in range(count):
                    token=greedy(draft(dctx[:,-draft.block_size:])[:,-1],draft).view(1,1); draft_calls+=1; guess.append(token); dctx=torch.cat([dctx,token],1)
                    if token.item()==target.eos_id: break
            else:
                h=draft.hidden_states(dctx)[:,-1]; draft_calls+=1
                guess=[greedy(draft.lm_head(h),draft).view(1,1)]
                guess.extend(greedy(head(h),draft).view(1,1) for head in list(heads)[:count-1])
            cand=torch.cat(guess,1); proposals+=cand.numel()
            logits=target(torch.cat([ctx,cand],1)); calls+=1
            verified=greedy(logits[:,ctx.size(1)-1:ctx.size(1)-1+cand.size(1)],target)
            tokens=[]; mismatch=False
            for j in range(cand.size(1)):
                truth=verified[:,j:j+1]; tokens.append(truth)
                if not torch.equal(truth,cand[:,j:j+1]): mismatch=True; break
                accepted+=1
                if truth.item()==target.eos_id: break
            if not mismatch and len(tokens)==cand.size(1) and len(tokens)<left and tokens[-1].item()!=target.eos_id:
                tokens.append(greedy(logits[:,-1],target).view(1,1))
            out=torch.cat(tokens,1)
        seq=torch.cat([seq,out],1)
        if out[0,-1].item()==target.eos_id: break
    return seq,{'generated_tokens':seq.size(1)-initial,'target_forwards':calls,'draft_forwards':draft_calls,'proposed':proposals,'accepted':accepted,'acceptance_rate':accepted/proposals if proposals else None}


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--target',required=True); p.add_argument('--draft'); p.add_argument('--prompt',action='append',default=None); p.add_argument('--max-new-tokens',type=int,default=64); p.add_argument('--k',type=int,default=4); p.add_argument('--repeats',type=int,default=3); p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); p.add_argument('--output',default=str(ROOT/'08_inference/artifacts')); a=p.parse_args()
    if min(a.repeats,a.max_new_tokens,a.k)<1: p.error('参数必须为正')
    model,tok,_=load_gpt(a.target,a.device); draft=heads=None; modes=['greedy','cache']
    if a.draft:
        draft,dtok,ck=load_gpt(a.draft,a.device)
        if tok.id_to_bytes!=dtok.id_to_bytes or tok.merges!=dtok.merges or model.eos_id!=draft.eos_id: p.error('target 和 draft 必须使用同一 tokenizer 与 EOS')
        modes.append('draft')
        if ck.get('mtp_heads',0):
            heads=nn.ModuleList(nn.Linear(draft.model_config['d_model'],tok.vocab_size,bias=False) for _ in range(ck['mtp_heads'])).to(a.device).eval(); heads.load_state_dict(ck['mtp_state']); modes.append('mtp')
    def sync():
        if a.device.startswith('cuda'): torch.cuda.synchronize(torch.device(a.device))
    rows=[]
    for prompt in a.prompt or ['The history of','Artificial intelligence']:
        ids=torch.tensor([tok.encode(prompt,add_bos=True)],device=a.device); reference,_=generate(model,ids,a.max_new_tokens)
        for mode in modes:
            # 预热不计入延迟；单请求端到端计时包含草稿和验证。
            generate(model,ids,a.max_new_tokens,mode=mode,draft=draft,heads=heads,k=a.k)
            times=[]
            for _ in range(a.repeats):
                sync(); start=time.perf_counter(); out,stats=generate(model,ids,a.max_new_tokens,mode=mode,draft=draft,heads=heads,k=a.k); sync(); times.append(time.perf_counter()-start)
            elapsed=sum(times)/len(times); row={'prompt':prompt,'mode':mode,**stats,'seconds':elapsed,'tokens_per_second':stats['generated_tokens']/max(elapsed,1e-9),'exact_match':torch.equal(reference,out),'token_ids':out[0,ids.size(1):].tolist(),'text':tok.decode(out[0].tolist())}; rows.append(row); print(row)
    run=new_run(a.output,'wikitext2','benchmark'); write_json(run/'benchmark.json',{'config':vars(a),'target_sha256':fingerprint(a.target),'draft_sha256':fingerprint(a.draft) if a.draft else None,'results':rows})
    if not all(r['exact_match'] for r in rows): raise SystemExit('解码一致性验证失败；请查看 benchmark.json，不应报告加速结论。')
if __name__=='__main__': main()
