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

import pypdfium2 as pdf, pdfplumber
from PIL import Image,ImageChops
from pypdf import PdfReader
from zipfile import ZipFile,ZIP_DEFLATED
raw=q/'main.pdf'
pdfname='CUG-JEPA_r3_batch_overlap.pdf'
zipname='CUG-JEPA_r3_Overleaf.zip'
doc=pdf.PdfDocument(raw)
assert len(doc)==len(PdfReader(raw).pages)==21
text=[page.get_textpage().get_text_bounded().replace('\r\n',' ').replace('\x02','') for page in doc]
assert not any('disjoint' in s1.lower() or '??' in s1 or 'deduplicated' in s1.lower() for s1 in text)
for i,t in enumerate(text,1):
 print(i, t[-6:], re.findall(r'(?:Figure|Table) [A-Z]?\d+:',t))
 assert t.rstrip().endswith(' '+str(i))
for i,terms in {1:['Six of its 90','41.1%','51.1%'],2:['shares six tasks'],6:['423 distinct tasks','84 new tasks','147 runs','4,410'],7:['Six of the 90','two per shape','Additional'],8:['230/540','214/540','507 distinct tasks','0.8833'],10:['CONCLUSION','REFERENCES'],15:['360 total','Six of 90']}.items():
 for word in terms:
  if word.lower().replace(' ','') not in text[i-1].lower().replace(' ',''): raise AssertionError((i,word))
alltext=' '.join(text)
figs=re.findall(r'Figure ([A-Z]?\d+):',alltext)
tables=re.findall(r'Table ([A-Z]?\d+):',alltext)
print('figs,tables',figs,tables)
assert len(figs)==5 and len(tables)==10
log=(q/'main.log').read_text('utf8',errors='replace')
bib=(q/'main.bbl').read_text('utf8')
issues=[l for l in log.splitlines() if re.search(r'Overfull|^!|undefined|Missing character|multiply defined|LaTeX Warning|Package .* Warning',l)]
assert not issues and bib.count(r'\bibitem')==23
assert not re.search(r'(?i)error|warning', (q/'main.blg').read_text('utf8'))
assert len({p.read_bytes() for p in tex.rglob('*.pdf')})==5
orig=(q/'originals.sha256').read_text(encoding='utf8').splitlines()
for row in orig:
 digest,name=row.split('  ',1)
 assert sha(Path(name))==digest,name
differences=[p.relative_to(tex).as_posix() for p in tex.rglob('*') if p.is_file() and sha(p)!=sha(s/p.relative_to(tex))]
assert differences==['main.tex']
base=pdf.PdfDocument(paper/'CUG-JEPA.pdf')
diffpages=[];boxcheck=[]
for i in range(21):
 current=doc[i];prev=base[i]
 assert current.get_size()==prev.get_size()
 def render(p):return p.render(scale=1.5).to_pil().convert('RGB')
 im=render(current)
 if ImageChops.difference(im,render(prev)).getbbox():diffpages.append(i+1)
 box=im.convert('L').point(lambda i:255 if i<156 else 0).getbbox()
 w,h=im.size
 boxcheck.append([i+1,*box])
 assert box[0]>w*.04 and box[1]>h*.02 and box[2]<w*.96 and box[3]<h*.98,(i,box)
print('pixel changes',diffpages)
print('issues',issues,'bib',bib.count(r'\bibitem'),'hashes',len(orig))
print('p10',text[9][260:520])
(q/'pages.txt').write_text('\n\n'.join(text),encoding='utf8')
data=dict(pages=len(doc),figure_captions=figs,table_captions=tables,bibliography_entries=bib.count(r'\bibitem'),overfull=log.count('Overfull'),underfull=log.count('Underfull'),other_issues=issues,original_files_unchanged=len(orig),changed_source=differences,changed_render_108dpi=diffpages,ink_bounds_108dpi=boxcheck,reference_pdf_sha256=sha(paper/'CUG-JEPA.pdf'),r3_pdf_sha256=sha(raw))
(q/'verification.json').write_text(json.dumps(data,indent=2),encoding='utf8')

import tempfile, subprocess
assert sha(q/'main.pdf')==data['r3_pdf_sha256']
assert not (r/pdfname).exists() and not (r/zipname).exists()
manifest={f.relative_to(tex).as_posix():f for f in tex.rglob('*') if f.is_file()}
assert 'main.tex' in manifest and len(manifest)==17
assert all(f.suffix in ['.tex','.bib','.sty','.bst','.dtx','.pdf'] for f in manifest.values())
with ZipFile(q/zipname,'w',compression=ZIP_DEFLATED,compresslevel=9) as z:
 for arc,f in sorted(manifest.items()):z.write(f,arc)
with tempfile.TemporaryDirectory(dir=q,prefix='rebuild-') as tmp:
 folder=Path(tmp).resolve()
 assert folder.parent==q.resolve()
 with ZipFile(q/zipname) as z:
  assert z.testzip() is None and set(z.namelist())==set(manifest)
  z.extractall(folder)
 for arc,f in manifest.items():assert sha(folder/arc)==sha(f)
 engine=Path('tmp/tectonic-0.17.0/tectonic.exe').resolve()
 if not engine.is_file():engine=Path(shutil.which('tectonic'))
 check=subprocess.run([str(engine),'--untrusted','--only-cached','main.tex'],cwd=folder,env=dict(os.environ,FONTCONFIG_FILE=str((q/'fonts.conf').resolve())),stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
 (q/'source_zip_rebuild.log').write_bytes(check.stdout)
 check.check_returncode()
 with pdf.PdfDocument(folder/'main.pdf') as redoc:
  assert len(redoc)==21
  for i in range(21):
   assert redoc[i].get_textpage().get_text_bounded()==doc[i].get_textpage().get_text_bounded()
   assert ImageChops.difference(render(redoc[i]),render(doc[i])).getbbox() is None,(i,'diff')
  print('Unpacked source matches on all pages')
shutil.copyfile(q/'main.pdf',r/pdfname)
shutil.copyfile(q/zipname,r/zipname)
data.update(zip_rebuild_matched_pages=21,overleaf_sources=len(manifest),zip_sha256=sha(r/zipname))
(q/'verification.json').write_text(json.dumps(data,indent=2),encoding='utf8')
(r/'SHA256SUMS').write_text(''.join(f'{sha(f)}  {f.name}\n' for f in [r/pdfname,r/zipname]),encoding='utf8')
print((r/'SHA256SUMS').read_text('utf8'))
