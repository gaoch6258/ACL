"""Read only evidence from this work directory. Never accept an old launch stamp."""
from pathlib import Path
import final_two, final_three as f3
import json,sys,os,math,hashlib
from rsi.train.local_ckpt import latest,sha

def load(p):
    return json.loads(p.read_text())

def verify(out,n):
    ck=out/"ckpt"
    local=Path(os.environ["RSI_NODE_CACHE"])/"ckpt"/(ck/"RUN_ID").read_text().strip()
    name=f"round-{n:06d}.pt"
    assert latest(ck)==latest(local)==name
    digest=(ck/(name+".sha256")).read_text()
    assert digest==sha(ck/name)==sha(local/name)
    return digest

def check_omega_scores(scores):
    from omega_coverage import SLOTS
    for split in ('test_in','test_out'):
        total=scores[split]
        assert total['total']==32
        parts=[scores[family+'_'+split] for family in SLOTS]
        for key in ('total','correct','truncated'):
            assert sum(x[key] for x in parts)==total[key], (split,key)

def check(out,bench,arm,*,inline_round=None):
    meta=load(out/"config.json")
    cfg=meta["config"]
    assert meta["arm"]==arm and cfg["env"]["name"]==bench
    inline=inline_round is not None
    if inline:
        assert out.name=='formal' and (arm in final_two.ARMS or (bench=='erdos' and arm in ('H0','H0F','H1','H5')))
        assert inline_round in (3,10) and meta['acceptance_rounds']==[3,10] and not meta['trial_required']
    assert cfg["run"]["eval_limit"]==(0 if inline else 32) and cfg["policy"]["prefix_caching"] is False
    for f,digest in meta["sources"].items():
        # d49f2f3 trial: only the post-run validator changed. Keep every training source pinned.
        if (bench=='omega6' and arm in ('H0','H1','H5') and f=='native_check.py'
            and digest=='a35667c7d5df513f4a75249c6c4ee79242e7a27ff8720da1ba3aa6a9ca2d8a58'):
            assert Path(f).resolve()==Path(__file__).resolve()
            continue
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==digest
    if not inline:assert load(out/"resume.json")["questions"]==60
    assert load(out/"zero.json")
    cap=load(out/"capacity.json")
    u=meta["train_max_seqs"]
    assert u==24 or (u==8 and ((arm=="F4ND" and bench=="erdos") or (bench=="knights" and arm in ("F4ND","F4IMM","F4SHUF"))) and cap["blocks"]==2112 and meta["rollout"]=="bounded-u8")
    assert cap["max_num_seqs"]==meta["eval_max_seqs"]==u and cap["blocks"]*.98>=cap["required"]
    graph_h=bench=="erdos" and arm.startswith("H")
    rounds=inline_round if inline else (10 if graph_h else 3)
    groups=60*rounds
    rows=[load(out/"rounds"/f"round-{n:06d}.json") for n in range(1,rounds+1)]
    roles=set()
    for i,row in enumerate(rows,1):
        assert row["questions"]==60*i and row["solver_samples"]==480 and row["arm"]==arm
        assert row["train_preemptions"]==0 and len(row["future"])==12
        assert row["distinct"]>=4
        for j,update in enumerate(row["ranks"][0]["updates"]):
            for role,norm in update["roles"].items():
                if meta["special"]:
                    assert role==("inspire","problem","answer")[j]
                assert math.isfinite(norm)
                if norm>0:
                    roles.add(role)
    expected={"inspire","answer","problem"}
    if arm=="H2":expected.remove("problem")
    assert roles==expected,roles
    c=[row["channels"] for row in rows]
    assert all(math.isfinite(d) for row in rows for d in row["future"])
    assert all(len(row["ranks"][0]["updates"])==3 for row in rows)
    assert all(any(row["ranks"][0]["updates"][i]["norm"]>0 for row in rows) for i in range(3) if not (arm=="H2" and i==1))
    if arm.startswith('E'):
        from explore import sampling
        mode=sampling(arm)
        assert mode==meta['sampling']
        for row,channels in zip(rows,c):
            edits=[t for batch in row['sets'] if batch['role']=='problem' for t in batch['items']]
            assert len(edits)==48
            if mode=='E3':
                assert channels['vd_samples']>0 and channels['vd_calls']>0
                assert len({v for k,v in channels.items() if k.startswith('vd_mask_')})==4
            if mode=='E2': assert channels['hot_samples']>0
            if arm in ('E4','E5'):
                assert channels.get('probe_samples',0)==4*sum(0<t['hits']<8 for t in edits)
                for t in edits:
                    assert t['utility']==(t['hits']/8-t['direct_hits']/4 if 0<t['hits']<8 else 0.)
            if arm=='E6':
                assert channels['valid_centered']==12
                assert all(abs(sum(t['adv'] for t in batch['items']))<1e-7 for batch in row['sets'] if batch['role']=='problem')
        if arm in ('E4','E5'): assert sum(x.get('probe_samples',0) for x in c)>0
    if arm=="V1":assert c[2]["decisions"]==12
    if arm in ("V3","V5"):
        assert all(sum(v for k,v in a.items() if k.startswith("mask_"))==48 for a in c)
    if arm=="V5":
        assert all(a["consensus_half"]+a["consensus_full"]==480 for a in c)
        assert any(a["consensus_full"] and a["consensus_half"] for a in c)
    if arm=="V7":
        assert all(a["held"]==12 and a["probe_sec"]>0 for a in c[1:])
        assert any(a.get("paired",0)>0 for a in c),"no mixed transfer pairs"
        assert any(t.get("paired") and abs(t["future"])>0 for row in rows for b in row["sets"] for t in b["items"])
    evaluations=[json.loads(x) for x in (out/"evals.jsonl").read_text().splitlines()]
    assert [x["questions"] for x in evaluations]==([0] if inline else [0,groups])
    assert all(x["eval_preemptions"]==0 and x["eval_max_seqs"]==u for x in evaluations)
    assert set(evaluations[-1]["agents"])==set("C" if meta["special"] else "ABC")
    total=sum(row["ranks"][0]["sec"] for row in rows)
    qph=groups*3600/total
    # A cold-start lower bound. Include all proposal retries, probes and optimization.
    floor=dict(crux=360,knights=480,erdos=360,omega6=240)[bench]
    extra={}
    if arm in final_two.ARMS:
        from final_two import check_early
        assert inline and meta['size'] in (4,8)
        extra.update(check_early(meta,rows,evaluations))
        if arm in f3.ARMS:
            assert f3.config(arm,bench,meta['size'])==meta['f3']
            extra.update(f3.check(rows,bench))
        if meta['size']==8:
            floor=dict(crux=250,knights=320,erdos=240,omega6=160)[bench]
    if arm.startswith("H"):
        from higher import active,sampling,NO_DELAY,FEEDBACK
        assert meta["sampling"]==sampling(bench)
        if graph_h:
            from field_budget import BANDS
            if not inline:assert meta['trial_groups']==groups
            assert meta['sampling']=='E3'
            assert cap['blocks']==meta['kv_blocks']==6400 and cap['max_model_len']==4096
            assert all(x['agents']['C']['total']==(296 if inline else 32) for x in evaluations)
            assert all(r['cuda_peak_allocated']>0 and r['cuda_peak_reserved']>0 for r in rows)
            assert [tuple(r['band']) for r in rows]==(list(BANDS['erdos'])+[BANDS['erdos'][0]])[:rounds]
            assert all(not ch.get('feedback_cells') for ch in c[:9])
            if rounds==10:
                assert c[9].get('feedback_cells',0)==(48 if arm in FEEDBACK else 0)
                if arm in FEEDBACK:assert c[9]['feedback_source_round']==1
            if arm not in NO_DELAY:
                assert any(t['adv'] and not t['copy'] for r in rows for b in r['sets']
                           if b['role']=='inspire' for t in b['items'])
        if bench=='omega6' or graph_h:
            assert meta['h_start']==0 and 'fork' not in meta and meta['rollout']=='bounded-u24'
            if not graph_h:
                for x in evaluations:check_omega_scores(x['agents']['C'])
            for row in rows:
                assert [v['groups'] for v in row['stream']]==[12,48]
                assert all(v['peak']==24 and v['tokens']>0 and v['sec']>0 for v in row['stream'])
                assert sum(v['refills'] for v in row['stream'])>0
        edits=0
        for i,row in enumerate(rows,1):
            ch=row['channels']
            updates=row['ranks'][0]['updates']
            mask=active(arm,i,True)
            assert row['h_active']==list(mask)
            for j,u in enumerate(updates):
                assert (not u.get('frozen',False))==mask[j]
                if not mask[j]:assert u['norm']==0 and str(j) in row['h_frozen']
            assert len([b for b in row['sets'] if b['role']=='inspire'])==3
            if arm in NO_DELAY:
                assert all(t['adv']==(-0.5 if t['copy'] else 0.) for b in row['sets'] if b['role']=='inspire' for t in b['items'])
            if arm=='H4': assert math.isfinite(updates[1]['local']['stage_kl'])
            if not graph_h and arm=='H5' and i==3: assert ch['feedback_cells']==48 and ch['feedback_source_round']==1
            if meta['sampling']=='E3':
                assert ch['vd_samples']>0 and ch['vd_calls']>0
                assert len({v for k,v in ch.items() if k.startswith("vd_mask_")})==4
            edits+=ch['h_json_edits']
        if meta['sampling']=='E3':assert edits>=5*rounds, ('too few nonfallback edits',edits)
        assert sum(ch['h_complete_mixed'] for ch in c)>0
        extra=dict(mode=meta['sampling'],json_edits=edits,zero=load(out/'zero.json'))
    if arm.startswith("O"):
        from omega_release import BASE_QPH, digest
        from omega_edits import EDIT
        assert bench=="omega6" and meta["trial_required"]
        floor=max(floor,1.10*BASE_QPH[arm])
        refills=0
        for row in rows:
            assert row["edit_loss"]=="choice"
            assert [v["groups"] for v in row["stream"]]==[12,48]
            for v in row["stream"]:
                assert v["peak"]==24 and v["tokens"]>0 and v["sec"]>0
                refills+=v["refills"]
            if arm in EDIT:
                ch=row["channels"]
                assert ch["edits_masked"]==ch["edits_draws"]==96
        assert refills>0
        extra=dict(trial_meta=digest(meta),refills=refills)
    if graph_h:
        extra.update(groups=groups,sources=meta['sources'],feedback=c[-1].get('feedback_cells',0),
                     peak_bytes=max(r['cuda_peak_reserved'] for r in rows))
    if u==8:
        assert (bench=="erdos" and arm=="F4ND" and floor==360) or (bench=="knights" and arm in ("F4ND","F4IMM","F4SHUF") and floor==480)
        assert all(len(r["stream"])==2 and all(v["peak"]==8 for v in r["stream"]) for r in rows)
        # Keep the absolute U24 reference visible. Also require the measured
        # per-lane generation throughput of the R1 A100 reference (about 27 tok/s).
        streams=[v for r in rows for v in r["stream"]]
        lane_tps=sum(v["tokens"] for v in streams)/sum(v["sec"] for v in streams)/u
        extra.update(u24_reference_qph=floor,meets_u24_reference=qph>=floor,
                     lane_tokens_s=lane_tps,acceptance_profile="4090-u8")
        assert math.isfinite(lane_tps) and lane_tps>=27, lane_tps
        floor=floor*u/24
    print("INA_THROUGHPUT",qph,floor,flush=True)
    assert math.isfinite(qph) and qph>=floor,(qph,floor)
    digest=verify(out,rounds)
    return dict(arm=arm,bench=bench,roles=sorted(roles),trial_qph=qph,min_qph=floor,
                trial_sha256=digest,capacity=cap,preemptions=0,**extra)

if __name__=="__main__":
    path,bench,arm=sys.argv[1:]
    assert __debug__
    d=Path(path)
    if d.name=="trial":
        report=check(d,bench,arm)
        print(json.dumps(report))
        (d/"PASS.json").write_text(json.dumps(report))
    elif d.name=="formal":
        assert load(d/"DONE")==dict(round=500,questions=30000)
        print(verify(d,500))
    else: raise ValueError(d)
