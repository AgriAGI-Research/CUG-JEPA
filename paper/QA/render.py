import hashlib,shutil,re,json,csv,sys,os
from pathlib import Path
from collections import Counter,defaultdict
a=Path('output/analysis/2026-11-17_main_supplement_audit')
paper=Path('github-release/CUG-JEPA/paper')
s=paper/'source'
fig=Path('docs/2026-12-22 fix/Figures')
r=fig/'08_r3_batch_overlap'
q=r/'QA'
tex=r/'source'
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
rows=lambda f:list(csv.DictReader(f.open(encoding='utf-8-sig',newline='')))

import subprocess
from PIL import Image,ImageDraw
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ras=q/'pages'
ras.mkdir(exist_ok=True)
args=[shutil.which('pdftoppm'),'-r','108','-png','-q']
def chunk(x):
 start,end=x
 subprocess.run(args+['-f',str(start),'-l',str(end),str(q/'main.pdf'),str(ras/'page')],check=True)
with ThreadPoolExecutor(max_workers=4) as ex:list(ex.map(chunk,[(1,5),(6,10),(11,15),(16,21)]))
def contact(start,n,cols,w,fn):
 h=int(w*792/612)
 sheet=Image.new('RGB',(cols*(w+6),((n+cols-1)//cols)*(h+20)),(218,224,230))
 draw=ImageDraw.Draw(sheet)
 for k in range(n):
  name=ras/f'page-{start+k:02}.png'
  with Image.open(name) as im:
   im.thumbnail((w,h),Image.Resampling.LANCZOS)
   x=(k%cols)*(w+6);y=(k//cols)*(h+20)
   draw.text((x+6,y+2),str(start+k),fill='#1f3745')
   sheet.paste(im,(x+3,y+17))
 sheet.save(q/fn)
contact(1,12,4,308,'main.png')
contact(13,9,3,332,'appendix.png')
print('raster pages',len(list(ras.glob('page-*.png'))))
