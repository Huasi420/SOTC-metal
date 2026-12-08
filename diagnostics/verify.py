import numpy as np,sys,json
from pathlib import Path
from PIL import Image
def hashes(words):
 h=np.full(words.shape[0],2166136261,dtype='<u4')
 for column in words.T:h=(h^column)*np.uint32(16777619)
 return h
def inspect(d):
 checks={}
 for r in d.glob('*.gpu-rows'):
  key=r.stem; raws=list(d.glob(key+'-*.raw')) or list(d.glob(key+'.raw'))
  f=raws[0]; hr=np.fromfile(r,'<u4'); height=len(hr); arr=np.fromfile(f,'<u4').reshape(height,-1)
  if 'R16G16B16A16' in f.name:
   channels=arr.view('<u2').reshape(height,-1,4).astype('uint32')
   arr=channels[:,:,0]^(channels[:,:,1]<<8)^(channels[:,:,2]<<16)
  result={'rows':height,'row_mismatches':int(np.count_nonzero(hashes(arr)!=hr)),'distinct_words':int(np.unique(arr).size)}
  if key in ('depth','color'):
   y,x=np.indices(arr.shape);expected=(13*x+71*y).astype('uint32') if key=='color' else np.where((x^y)&1,.75,.25).astype('<f4').view('<u4')
   result['wrong_pixels']=int(np.count_nonzero(arr!=expected))
   Image.fromarray(np.uint8((arr.view('<f4') if key=='depth' else arr/arr.max())*255)).save(d/(key+'.png'))
  checks[key]=result
 (d/'readback-results.json').write_text(json.dumps(checks,indent=2));print(checks)
if __name__=='__main__':inspect(Path(sys.argv[1]))
