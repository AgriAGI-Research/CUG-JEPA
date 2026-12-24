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

import difflib
before=(s/'main.tex').read_text(encoding='utf8')
lines=before.splitlines(keepends=True)
def tail(i,second,text):
 prev=lines[i-1]
 assert prev.count(second)==1, (i,second)
 lines[i-1]=prev.split(second)[0]+text+'\n'
def sub(i,original,text):
 assert lines[i-1].count(original)==1, (i,original)
 lines[i-1]=lines[i-1].replace(original,text)
tail(55,'Under the primary continual visual-stream protocol',r"""On the primary PushObj stream with three unseen shapes and five seeds, CUG-JEPA performs one gradient update per feedback step and achieves 42.9\% success versus 37.3\% for naive persistent AdaJEPA, a gain of 5.6 percentage points. The ranking reverses on an additional batch (41.1\% versus 51.1\%). Six of its 90 start--goal state pairs also occur in the primary batch. The observed advantage thus varies across task batches.""")
sub(71,'A deduplicated aggregate evaluation over an expanded task set retains a gain of 3.0 percentage points, although improvements are not consistent across all task batches.',r"""The ranking reverses on an additional batch that shares six tasks with the primary batch. Across all episodes, the gain falls to 3.0 percentage points.""")
tail(203,'We separately evaluate',r"""We identify a task by its object shape and the exact physical states at the start and goal. The 450 primary episodes cover 423 distinct tasks. For each of the four core methods, we evaluate 90 additional episodes (30 per shape) with evaluation seed 100 and a common task order across methods. To select this batch, we excluded tasks sampled by seeds 100 and 200. Six of the 90 additional tasks (two per shape) also appear in the primary runs with seeds 300, 400 or 500. The additional batch therefore contributes 84 new tasks. Counting each run once gives 147 runs (135 primary and 12 additional) and 4,410 episodes, including repeated tasks. We report matched reruns separately.""")
tail(224,r'  \caption{Primary five-seed evaluation.',r"""  \caption{PushObj results. \textbf{(a)} Five-seed primary results (450 episodes per method). \textbf{(b)} Differences from naive persistent AdaJEPA with 95\% bootstrap intervals over 15 shape--seed clusters. None of eight contrasts is significant after Holm correction. \textbf{(c)} Success by shape, seed and batch. Six of the 90 additional start--goal state pairs also occur in the primary batch (two per shape). \textbf{(d)} Descriptive block gains, restricted mean delay to first success and throughput at 100 MPC steps.}""")
tail(237,'The aggregate gain does not arise uniformly',r"""On I, small tee and square, CUG-JEPA reaches 37.3\%, 56.0\% and 35.3\% success, respectively, versus 35.3\%, 50.7\% and 26.0\% for naive persistent AdaJEPA. Gains across the five seeds range from $+1.1$ to $+11.1$ points. The ranking reverses on the partially overlapping additional batch (Figure~\ref{fig:end-to-end-results}c). CUG-JEPA succeeds in 37/90 episodes (41.1\%) and persistent AdaJEPA in 46/90 (51.1\%). Across both batches, each of the four core methods contributes 540 episodes covering 507 distinct tasks. CUG-JEPA achieves 230/540 (42.6\%) versus 214/540 (39.6\%) for persistent AdaJEPA. The difference falls to $+3.0$ points (95\% interval $[-2.0,+7.8]$ over 18 paired streams, Holm $p=0.8833$ across three contrasts).""")
sub(271,'The disjoint task batch demonstrates substantial task-sampling sensitivity, and the present method ladder is not a complete factorial ablation with matched effective update strength.',r"""The reversal on the additional batch illustrates sensitivity to task sampling. Since both batches use seed 100 and share six tasks, we do not treat the additional batch as an independent replication. The method ladder lacks a complete factorial ablation with matched effective update strength.""")
sub(277,'Experiments show that the framework improves overall control success on the primary continual visual stream and retains a positive gain in aggregated results over the expanded task set, although not every task batch benefits.',r"""CUG-JEPA scores 5.6 points above naive persistent AdaJEPA on the primary stream and 10.0 points below it on the partially overlapping additional batch. Across all episodes, the difference is $+3.0$ points.""")
sub(464,r'Ada, UG, UG+KP, CUG; 3 shapes $\times$ 5 seeds $\times$ 30 episodes $=$ 60 runs / 1,800 episodes',r'Ada, UG, UG+KP, CUG. 4 methods $\times$ 3 shapes $\times$ 5 seeds $=$ 60 runs of 30 episodes (1,800 total)')
sub(466,'75 runs / 2,250 episodes; 135 runs / 4,050 episodes including the core matrix','75 runs (2,250 episodes), giving 135 primary runs (4,050 episodes) with the core matrix')
sub(466,'heteroscedastic; 75','heteroscedastic. 75')
lines[465]+=r"""\addlinespace[2pt]
  Additional task batch & 4 core methods $\times$ 3 shapes at seed 100. 12 runs of 30 episodes (360 total) & Assess sensitivity to task sampling. Six of 90 tasks recur in the primary batch \\
"""
sub(470,r'8 methods $\times$ 3 seeds $\times$ 200 tasks $=$ 24 runs / 4,800 episodes',r'8 methods $\times$ 3 seeds $=$ 24 runs of 200 episodes (4,800 total)')
after=''.join(lines)
assert 'disjoint' not in after.lower()
assert len(after.splitlines())==len(before.splitlines())+2
(tex/'main.tex').write_text(after,encoding='utf8',newline='\n')
(q/'main.diff').write_text(''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile='r2/main.tex',tofile='r3/main.tex',n=0)),encoding='utf8')
print('changed locations', [l for l in (q/'main.diff').read_text('utf8').splitlines() if l.startswith('@@')])
