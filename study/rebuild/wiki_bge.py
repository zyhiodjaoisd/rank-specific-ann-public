"""Re-encode every BGE query and passage with the controlled FP32 batching."""
import sys
from pathlib import Path
from shared import check, verify, save_array, read, HERE
from encode import np, embed, torch

def run(root):
    pin=read(HERE/'extension_pins.json')
    source=root/'external2/tokens.npy'
    cal=root/'wiki/bge_cal.npy'
    verify(source,pin['external2']['tokens.npy'])
    verify(cal,pin['wiki']['bge_cal.npy'])
    tokens=np.load(source,mmap_mode='r')
    v=np.empty((103024,384),np.float32)
    with torch.inference_mode():
        v[:1024]=embed(np.load(cal))
        v[1024:3024]=embed(tokens[100000:])
        for i in range(0,100000,10000):
            v[3024+i:3024+i+10000]=embed(tokens[i:i+10000])
            print('wiki BGE',i+10000,flush=True)
    save_array(root/'wiki/bge.npy',v,pin['wiki']['bge.npy'])
    print('PASS 103024 BGE rows')

if __name__=='__main__':run(Path(sys.argv[2]))
