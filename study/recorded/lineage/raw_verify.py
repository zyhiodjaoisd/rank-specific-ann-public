"""Optional raw-log audit. Inputs are private and must be supplied separately."""
import argparse,sys,random
from witnesses import *
def joined(raw,job,source,logs):
    sys.path.insert(0,str(source/'rebuild'))
    import readers as rd
    report={}
    witness={}
    for study in ('nemo','t09'):
        prompts,meta,paths=rd.prepare(raw,job,study)
        for tag in (['nemo'] if study=='nemo' else ['qwen','gemma']):
            f=logs[tag]
            rd.verify(f,rd.PIN['responses'][tag])
            records=rd.logs(f,tag,prompts)
            seq=list(prompts)
            if tag=='nemo':
                seq=[h for j in range(0,len(seq),2) for h in sorted(seq[j:j+2])]
            else:
                seq.sort();random.Random(1412).shuffle(seq)
            checks=[]
            for h,i,arm,refs,ids,group in meta:
                rec=records[h]
                need(key(prompts[h][1])==h==rec['sha'],'prompt join')
                refs=refs[:1] if tag=='nemo' else refs
                w=encode(rec['pred'],refs)
                measure=[rd.stats(rec['pred'],a) for a in refs]
                best=max(range(len(refs)),key=lambda j:measure[j]['f1'])
                r=measure[best]
                expected=[int(r[k]) for k in ('npred','ngold','overlap','veto','em')]
                fields,f1,idx,em=features(w)
                need(fields==expected and abs(f1-r['f1'])<1e-10 and idx==best and em==max(a['em'] for a in measure),'raw and token scores differ')
                checks.append((i,arm,h,ids,w))
            if tag=='nemo':checks.sort(key=lambda x:(x[0],x[1]))
            witness[tag]=[x[-1] for x in checks]
            report[tag]=dict(sha256=sha(f),records=len(records),prompt_set=key(''.join(sorted(prompts))),
                   aliases=sum(len(w)-2 for w in witness[tag]),secondary_winners=sum(features(w)[2]>0 for w in witness[tag]),
                   planned_order=list(records)==seq,ordered_paths=digest([k for item in checks for k in [len(item[3]),*item[3]]]),
                   normalized=key(json.dumps(witness[tag],separators=(',',':'))),
                   caps=sum(r.get('reason')=='length' for r in records.values()),
                   record_digests=sum('digest' in r for r in records.values()))
            print('PASS raw',tag,len(records),'records, best alias and all score fields',flush=True)
    return witness,report
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['source','raw','job','nemo','qwen','gemma']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    witness,report=joined(a.raw,a.job,a.source,{n:getattr(a,n) for n in ('nemo','qwen','gemma')})
    here=Path(__file__).resolve().parent
    need(witness==json.loads((here/'tokens.json').read_bytes()),'per-response evidence')
    need(report==json.loads((here/'readers.json').read_bytes())['logs'],'provenance mismatch')
    print('PASS 1716 original responses, no fresh generation')
