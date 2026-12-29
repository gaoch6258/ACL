"""Independent initiation. All comparisons finish before any optimizer step."""
import math
import act29 as ac
import random
from collections import Counter
from field_budget import BANDS
from ina_core import mean
from rsi.envs.base import last_tag
from rsi.policy.policy import Gen
from rsi.policy.learner import TrainSample
from scale_proposals import fill
from set_credit import quality, credit
from set_env import signature, sims
from set_prompts import GOAL

# cross, reasoning gap, dedicated adapters
import seven, explore, higher, final_two
ARMS = {f"V{i}":(True,i==4,i in (6,7)) for i in range(1,8)}
ARMS.update(explore.ARMS)
ARMS.update(higher.ARMS)
ARMS.update({a:(True,False,True) for a in final_two.ARMS})
import omega_edits as oe
ARMS.update(oe.ARMS)
ROLES = ("inspire","problem","answer")
GAP_GOAL = ("Design varied exercises with partial success among eight attempts. "
            "For these exercises quality is accuracy with normal solving minus accuracy "
            "with immediate answers. Zero or eight successes score zero. Reward reasoning "
            "over guessing. Avoid copies and superficial number changes.")
AG = range(3)


def cycle(policy,e,comm,r,select,remaining,memory,arm,trial=False,progress=None):
    cross,gap,special = ARMS[arm]
    final = arm in final_two.ARMS
    slow = arm in final_two.f4.ARMS
    replay = final and (not slow or e.name=='knights')
    widths=ac.widths(r)
    nA,nC=ac.groups(r)
    nM=len(widths)
    assert comm.world==1 and remaining>=nA+nC and arm=='F4' and e.name=='crux'
    bands = BANDS[e.name]
    band = bands[(r-1)%len(bands)]
    if trial and e.name!="erdos" and r==3 and (arm in ("V1","H5") or (arm in higher.ARMS and e.name=="omega6")):
        band=bands[0]  # exercise inherited parent on a resumed process
    aux=random.Random(f"seven-17-{r}")
    probe_round=arm=="V7" and (r>=2 if trial else
        (r-1)%4==random.Random(f"probe-17-{(r-1)//4}").randrange(4))
    hold=[aux.randrange(4) for _ in AG] if probe_round else [-1]*3
    held=[]
    mode = "code_o" if e.name=="crux" else band if e.name=="omega6" else e.name
    topic = (mode,band)
    rng = random.Random(f"set-17-{r}")
    hist = [memory.refs(topic,rng) for _ in widths]
    channels,reasons = Counter(), Counter()
    seen,records = [],[]
    samples = [[] for _ in AG]
    feedback=getattr(memory,"h_feedback",{}).get(topic) if arm in higher.FEEDBACK or (final and not slow) else None
    def batch(i,slot,prior=(),draft=None):
        refs = hist[slot]
        anchors = [dict(obj=x["obj"],sig=signature(e.name,x["obj"])) for x in refs] + list(prior)
        b = dict(i=i,prior=list(prior),refs=refs,anchors=anchors,items=[],errors=[],
                 goal=GAP_GOAL if gap and (not special or i==1) else GOAL)
        if (arm=='F3' or slow) and e.name=='knights':
            b['name_seed']=180000+16*r+4*i+slot
        if draft is not None:
            b.update(width=1,draft=draft["obj"])
            anchors.append(draft)
            if arm=='F3':
                b['f3']=e.name
                if e.name=='crux':
                    channels['transfer_cells' if prior else 'self_cells']+=1
            if feedback:
                assert feedback['round']<r
                b["feedback"]=higher.advice(feedback)
                channels["feedback_cells"]+=1
                channels["feedback_source_round"]=feedback["round"]
                if final and 'measured_at' in draft:
                    assert draft['measured_at']==feedback['round']
                    b['feedback']+=final_two.advice(draft)
                    channels['local_feedback_cells']+=1
            if e.name=="omega6":
                b["target"]=draft["target"]
                if arm in oe.EDIT or final:
                    b["structural"]=True
                if arm in oe.FEEDBACK:
                    fb=getattr(memory,"omega_feedback",{}).get(band)
                    if fb:
                        assert fb["round"] < r
                        b["feedback"]=oe.advice(fb)
                        channels["feedback_source_round"]=fb["round"]
                        channels["feedback_cells"]+=1
        return b

    b_call=0
    def propose(i,bs):
        nonlocal b_call
        select(i)
        sampler='standard'
        if special and i==1:
            sampler=higher.sampling(e.name) if arm in higher.ARMS else explore.sampling(arm)
            if final:
                sampler='standard' if e.name=='omega6' or (slow and e.name=='erdos') else 'E3'
            b_call+=1
        fill(policy,e,mode,band,i,bs,reasons,channels,sampler,1700000+10*r+b_call)
        assert all(len(b["items"])==b.get("width",4) for b in bs)

    def solve(i,ts,learn=True):
        select(i)
        prompts=[oe.concise(t["prompt"]) if arm=="O7" and i==2 else t["prompt"] for t in ts]
        requests = [Gen(policy.render(p),8,e.solver_max_tokens) for p in prompts]
        def grade(t,s,probe=False):
            try:
                g=e.grade_probe(t["task"],s,"direct") if probe else e.grade(t["task"],s)
                return int(g.correct) if probe else (int(g.correct),g.answer_key)
            except (TypeError,ValueError,OverflowError,RecursionError):
                return 0 if probe else (0,None)
        for t,g,ans in zip(ts,requests,policy.generate(requests),strict=True):
            assert len(ans)==8 and "solver" not in t
            vs,keys=zip(*(grade(t,s) for _,s,_ in ans))
            weights=[1.]*8
            if arm=="V5":
                weights=seven.weights([None if a[2] else key for a,key in zip(ans,keys)],aux)
                t["weights"]=weights
                channels["consensus_full"]+=weights.count(1.)
                channels["consensus_half"]+=weights.count(.5)
            probe_rows=[]
            h=sum(vs)
            p=h/8
            sd=math.sqrt(8*p*(1-p)/7)
            exp=Counter()
            for (ids,s,_),v,w in zip(ans,vs,weights,strict=True):
                assert ids
                x=last_tag(s) or (s.strip().splitlines() or [""])[-1]
                exp[(x[:64].replace("<","[").replace(">","]"),v)]+=1
                if learn:
                    row=TrainSample(policy.encode(g.prompt),ids,(v-p)/(sd+1e-4),
                                    w/(8*nC),None,"answer")
                    if t.get("held"):
                        probe_rows.append((row,v))
                    else:
                        samples[i].append(row)
            if probe_rows:
                held.append((t,probe_rows))
            complete=[v for v,a in zip(vs,ans) if not a[2]]
            t.update(complete_hits=sum(complete),complete_mixed=0<sum(complete)<len(complete))
            t.update(hits=h,solver=i,raw_q=quality(h),utility=0. if gap and learn else quality(h),
                     direct_hits=None,truncated=sum(a[2] for a in ans),
                     experience=[[x,bool(v),n] for (x,v),n in exp.most_common()])
            if arm in oe.FEEDBACK and i==2:
                t["wrong"]=Counter(k for k,v in zip(keys,vs) if type(k) is int and not v and abs(k)<10**16).most_common(3)
            seen.append(t)
        mixed = [t for t in ts if 0<t["hits"]<8]
        if gap and mixed and learn:
            # Probe RNG must not consume the normal rollout stream.
            be=policy.backend
            calls=be.calls
            req=[Gen(policy.render(e.probe_prompt(t["task"],"direct")),4,512,
                     sample_seed=10000000+100*r+len(seen)-len(ts)+k) for k,t in enumerate(mixed)]
            for t,ans in zip(mixed,policy.generate(req),strict=True):
                assert len(ans)==4
                t["direct_hits"]=sum(grade(t,s,True) for _,s,_ in ans)
                t["utility"]=t["hits"]/8-t["direct_hits"]/4
                channels["probe_samples"]+=4
            be.calls=calls

    first=[batch(0 if special else i,i) for i in range(nM)]
    if special:
        propose(0,first)
        drafts=[batch(1,j) for j in range(nM)]
        for k,w in enumerate(widths): drafts[(k+1)%nM]['width']=w
        if replay:
            final_two.seed(memory,topic,drafts,r)
        propose(1,drafts)
        if final:
            order=random.Random(f"draft-order-17-{r}")
            for b in drafts: order.shuffle(b["items"])
        solve(1,[t for b in first for t in b["items"]],False)
    else:
        drafts=first
        for i,b in enumerate(first):
            if arm!="V1":
                propose(i,[b])
                continue
            select(i)
            choices=seven.choose(policy,b["refs"])
            cells=[]
            for j,(ref,action) in enumerate(choices):
                cell=batch(i,i)
                cell.update(width=1,refs=[])
                if ref:cell["ancestor"]=ref["obj"]
                if e.name=="omega6":
                    import omega_coverage as cov
                    cell["target"]=(*cov.SLOTS[band],"open")[j]
                cells.append(cell)
            propose(i,cells)
            for j,(cell,(ref,action)) in enumerate(zip(cells,choices,strict=True)):
                t,=cell["items"]
                t.update(line=f"{r}-{i}-{j}",parent=ref["line"] if ref else None,
                         depth=ref["depth"]+1 if ref else 0,action=action)
                if action:channels["decisions"]+=1
                if ref:channels["inherited"]+=1
                if any(sims(e.name,t,v)[2] or t["key"]==v["key"] for v in b["items"]):
                    t.update(copy=True,dup=True)
                b["items"].append(t)
                b["errors"].extend(cell["errors"])
            b["errors"]=b["errors"][:4]
        for i,b in enumerate(first):
            solve((i+1)%3,b["items"])

    matrices=[]
    for k,source in enumerate(first):
        j=(k+1)%nM
        author=1 if special else j
        # No answers to drafts are shown. All four edits of a column use the same draft and quota.
        if cross:
            width=widths[k]
            permutation=rng.sample(range(4),4)
            # Each four-column block uses each column once as a control.
            # With two columns there are two independent controls per column.
            def control(row,col):return (permutation[row]%min(4,width))==(col%4)
            jobs=[batch(author,j,[] if control(row,col) or arm=='F4SELF' else [x],draft)
                  for row,x in enumerate(source["items"])
                  for col,draft in enumerate(drafts[j]["items"])]
            if (arm=='F3' or slow) and e.name=='knights':
                from final_three import name_seed
                for index,job in enumerate(jobs):
                    job['name_seed']=name_seed(r,k,index%4)
            if arm in ("V3","V5"):
                for c,d in enumerate(drafts[j]["items"]):
                    choices=[v for h in hist[j] or [d] for v in seven.motifs(e.name,h["obj"])]
                    mask=aux.choice(choices)
                    for cell in jobs[c::4]:cell["avoid"]=mask
            if slow:channels['inspired_inputs']+=sum(bool(jb['prior']) for jb in jobs)
            propose(author,jobs)
            rows=[]
            for row in range(4):
                cells=jobs[width*row:width*(row+1)]
                items=[b["items"][0] for b in cells]
                for col,t in enumerate(items):
                    t.update(col=col,self_edit=control(row,col),draft_key=drafts[j]["items"][col]["key"])
                    if final:
                        t['draft_source_round']=drafts[j]['items'][col].get('measured_at',0)
                    if probe_round:t["held"]=hold[k]==col
                    if arm=="V1":
                        parent=drafts[j]["items"][col] if t["self_edit"] else source["items"][row]
                        t.update(parent=parent["line"],depth=parent["depth"]+1,line=f"{r}-{k}-{row}-{col}")
                    if any(sims(e.name,t,v)[2] or t["key"]==v["key"] for v in items[:col]):
                        t.update(copy=True,dup=True)
                rows.append(dict(items=items,i=author,errors=[z for b in cells for z in b["errors"]][:4]))
        else:
            rows=[batch(author,j,[x]) for x in source["items"]]
            propose(author,rows)
        matrices.append(rows)
    if (arm in oe.ARMS or arm in higher.ARMS or final) and getattr(policy.backend, "omega_stream", False):
        assert special and len(matrices)==nM and not gap and not probe_round
        solve(2,[t for rows in matrices for b in rows for t in b["items"]])
    else:
        for k,rows in enumerate(matrices):
            solve(2 if special else (k+2)%3,[t for b in rows for t in b["items"]])
    assert len(seen)==nA+nC
    if probe_round:
        assert len(held)==12 and len(samples[2])==36*8
        channels["held"]=len(held)
        channels["probe_sec"]=progress(samples[2],held)

    def log_and_train(b,chain,row):
        items=b["items"]
        role="inspire" if row is None else "problem"
        for j,t in enumerate(items):
            t["neighbors"]=[(l,sims(e.name,t,v)[0]) for l,v in enumerate(items) if l!=j]
        credit("A3",items)
        errors=b["errors"]
        if row is None:
            ds=[t.get('credit_value',t['future']) for t in items]
            # No within-set recentering of the contrast. The RMS uses past rounds only.
            scale=math.sqrt(getattr(memory,"future_ms",0.25)+1e-6)
            live=arm=='F4SHUF' or max(ds)-min(ds)>1e-9
            adv=[(-0.5 if t["copy"] else (d/scale if live else 0.)) for t,d in zip(items,ds)]
            if arm in higher.NO_DELAY:
                adv=[-0.5 if t["copy"] else 0. for t in items]
            adv.extend([-1.]*len(errors))
        elif arm in ("E6","O6"):
            adv=explore.valid_adv(items,errors)
            channels["valid_centered"]+=1
        else:
            rewards=[t["reward"] for t in items]+[-1.]*len(errors)
            mu=mean(rewards)
            sd=math.sqrt(sum((z-mu)**2 for z in rewards)/(len(rewards)-1))
            adv=[(z-mu)/(sd+1e-4) for z in rewards]
        for t,z in zip(items,adv[:len(items)]):
            t["adv"]=z
            if t.get("action"):
                p,ids,allowed=t["action"]
                samples[b["i"]].append(TrainSample(p,ids,z,1/len(adv),allowed,role))
        for (p,ids,allowed),z in zip([t["seq"] for t in items]+errors,adv,strict=True):
            samples[b["i"]].append(TrainSample(p,ids,z,1/len(adv),allowed,role))
        fields="obj key hits complete_hits complete_mixed raw_q utility direct_hits solver truncated edit_code prelude_depth wrong copy dup reference_similarity adv future control treated col self_edit draft_key draft_source_round target line parent depth mask mask_result weights held gain before after paired q_future name_seed".split()
        if slow:fields+=['attempt','reward','credit_idx','credit_value']
        records.append(dict(chain=chain,row=row,role=role,author=b["i"],trained_rejects=len(errors),
                            items=[{k:t[k] for k in fields if k in t} for t in items]))

    future=[]
    for k,rows in enumerate(matrices):
        controls=[[b['items'][c] for b in rows if b['items'][c]['self_edit']] for c in range(widths[k])]
        assert all(len(v)==(2 if widths[k]==2 else 1) for v in controls)
        for l,b in enumerate(rows):
            ids=[c for c,t in enumerate(b["items"]) if not t.get("self_edit")]
            assert len(ids)=={2:1,4:3,8:6}[widths[k]]
            assert all(controls[c][0]["solver"]==b["items"][c]["solver"] and
                       controls[c][0]["author"]==b["i"] for c in ids)
            x=first[k]["items"][l]
            if (arm=='F3' or slow) and e.name=='crux' and arm!='F4SELF':
                # Count identical adoption opportunities for the inspired edit and its same-draft control.
                from final_three import ops
                for col in ids:
                    new=ops(x['obj'])-ops(drafts[(k+1)%nM]['items'][col]['obj'])
                    if new:
                        channels['transfer_eligible']+=1
                        channels['transfer_adopted']+=int(bool(new & ops(b['items'][col]['obj'])))
                        channels['self_adopted']+=int(bool(new & ops(controls[col][0]['obj'])))
            x["treated"]=mean([b["items"][c]["utility"] for c in ids])
            x["control"]=mean([mean([u["utility"] for u in controls[c]]) for c in ids])
            x["future"]=x["treated"]-x["control"]
            if probe_round:
                c=hold[k]
                a,u=b["items"][c],controls[c]
                x.update(q_future=x["future"],paired=False)
                if c in ids and "gain" in a and "gain" in u:
                    x.update(future=a["gain"]-u["gain"],paired=True)
                    channels["paired"]+=1
            future.append(x["future"])
            log_and_train(b,k,l)
        if arm not in final_two.f4.ablation28.ARMS:log_and_train(first[k],k,None)
    scale_values=future
    if arm in final_two.f4.ablation28.ARMS:
        scale_values=final_two.f4.ablation28.assign(arm,r,first)
        for k in range(3):log_and_train(first[k],k,None)
    memory.future_ms=.95*getattr(memory,"future_ms",.25)+.05*mean([d*d for d in scale_values])
    for t in seen:
        if arm=="F4SELF" and t["solver"]==1:continue
        s=t["sig"]
        memory.add(topic,(s[0],s[1]),(topic,s[2]),t["obj"],t["hits"],r)
        if arm=="V1":
            memory.data[topic,s[2]].update(line=t["line"],depth=t["depth"])
    if arm in oe.FEEDBACK:
        oe.remember(memory,band,seen,r)
    if replay:
        final_two.remember(memory,topic,matrices,r)
    if arm in higher.ARMS or final:
        if not hasattr(memory,"h_feedback"):memory.h_feedback={}
        edits=[t for t in seen if t["solver"]==2]
        assert len(edits)==nC
        memory.h_feedback[topic]=higher.summary(edits,r)
        channels["h_json_edits"]=sum(t["attempt"]<2 for t in edits)
        channels["h_complete_mixed"]=sum(t["complete_mixed"] for t in edits)
    coverage={}
    if e.name=="omega6":
        import omega_coverage as cov
        coverage=cov.summarize(band,seen)
        assert all(coverage.get(k,0)>=15 for k in cov.SLOTS[band])
    return samples,dict(arm=arm,unique=nA+nC,solver_samples=8*(nA+nC),widths=widths,mode=mode,band=band,
        coverage=coverage,channels=dict(channels),proposals=channels["json_draws"]+channels["digits_draws"]+channels["edits_draws"],
        invalid=sum(reasons.values()),reasons=dict(reasons),copies=sum(t["copy"] for t in seen),
        distinct=len({t["key"] for t in seen}),mixed=sum(0<t["hits"]<8 for t in seen),
        mean_p=mean([t["hits"]/8 for t in seen]),future=future,sets=records,
        draft_only=[ [t["obj"] for t in b["items"]] for b in drafts] if special else [])
