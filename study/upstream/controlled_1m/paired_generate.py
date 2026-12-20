from core import *
check()
d=p/'paired'
for a,b in [('build_scan','build'),('reference','reference'),('expand_all','expand'),('structure','structure'),('check_graph','check')]:
    s=(p/f'{a}.py').read_text(encoding='utf-8-sig')
    assert 'from core import *' in s
    s=s.replace('from core import *','from paired_core import *')
    if b in ['build','reference','structure','check']:
        s=s.replace('from paired_core import *','from paired_core import *\nassert seed!=11')
    if b=='reference':
        s=s.replace("kit/'sensitivity/main_0.npz'","kit/f'sensitivity/main_{seed}.npz'").replace("kit/'sensitivity/main_input.npz')['rd']","kit/f'sensitivity/main_{seed}.npz')['raw']")
        assert s.count('main_{seed}')==2
    if b=='expand':
        s=s.replace("x=='pq' or","x in ('pq','E_low') or").replace("prior=np.load(kit/'sensitivity/main_input.npz')","hist=np.load(kit/f'sensitivity/main_{seed}.npz');prior=dict(rd=hist['raw'],rg=hist['graph'])")
        assert 'E_low' in s and 'main_{seed}' in s
    (p/f'paired_{b}.py').write_text(s,encoding='utf8')
for z in (23,37):
    h=np.load(kit/f'sensitivity/main_{z}.npz')
    assert h['raw'].shape==(1200,15) and h['graph'].shape==(1200,15)
    assert np.array_equal(np.sort(np.random.default_rng(z).choice(1000000,65536,replace=False)),h['training'])
assert shutil.disk_usage(d).free>26*2**30
log("ready")
