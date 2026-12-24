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
base=q.resolve()
engine=Path('tmp/tectonic-0.17.0/tectonic.exe').resolve()
if not engine.is_file():engine=Path(shutil.which('tectonic'))
proc=subprocess.run([str(engine),'--untrusted','--only-cached','--keep-intermediates','--keep-logs','--outdir',str(base),'main.tex'],cwd=tex,env=dict(os.environ,FONTCONFIG_FILE=str(base/'fonts.conf')),stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
(base/'tectonic.txt').write_bytes(proc.stdout)
if proc.returncode:
 print(proc.stdout.decode('utf8','replace')[-1500:])
 proc.check_returncode()
import pypdfium2 as pf
orig=pf.PdfDocument(paper/'CUG-JEPA.pdf')
pdf=pf.PdfDocument(q/'main.pdf')
print('pages',len(pdf))
print('final log issues',[l[:140] for l in (q/'main.log').read_text('utf8',errors='replace').splitlines() if re.search('Underfull|Overfull|^!|undefined|Missing character|multiply defined|LaTeX Warning|Package .* Warning',l)])
for i in range(len(pdf)):
 txt=pdf[i].get_textpage().get_text_bounded().replace('\r\n',' ')
 ref=orig[i].get_textpage().get_text_bounded().replace('\r\n',' ') if i<len(orig) else ''
 if txt!=ref or i==9:print(i+1,len(txt)-len(ref),txt[260:294],txt[-75:])
