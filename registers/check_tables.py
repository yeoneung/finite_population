"""Check the stored results of the two finite-register simulations.

Run python -B check_tables.py, optionally followed by the baseline directory.
With a baseline directory, the input hashes are also checked against simulation.json.
"""
import csv
import json
import sys
from pathlib import Path

if not __debug__:
    raise RuntimeError("Run with checks enabled.")
p=Path(__file__).resolve().parent
inputs=(p/'group_B_inputs.txt').read_text('ascii').splitlines()
assert len(inputs)==len(set(inputs))==64
if (p/'register_inputs.txt').is_file():
    assert inputs==(p/'register_inputs.txt').read_text('ascii').splitlines()
if len(sys.argv)>1:
    assert inputs==json.loads((Path(sys.argv[1])/'simulation.json').read_text())['noise_sha256'][64:]
reg=list(csv.DictReader((p/'registers.csv').read_text().splitlines()))
old=list(csv.DictReader((p/'finite_memory.csv').read_text().splitlines()))
assert len(reg)==76 and len(old)==22
d={(x['case'],int(x['steps']),x['rule'],x['bits']):x for x in reg}
assert len(d)==len(reg)
key=['delivery','loss','energy','u4','u5']
err=0.
for row in old:
 if row['bits']=='time_cap':continue
 k=('full','') if row['bits']=='full' else ('fixed',row['bits'])
 other=d['baseline',int(row['steps']),*k]
 err=max(err,*[abs(float(row[c])-float(other[c])) for c in key])
assert err<1e-12
print("Matched 100 reference means. Maximum difference",err)
delims=[0.,0.]
for x in reg:
 if x['rule']=='full': continue
 assert int(x['eligible'])==64 and float(x['max_peak'])<=float(x['bound'])+1e-12
 if x['steps']=='1024':
  near=d[x['case'],512,x['rule'],x['bits']]
  for j,c in enumerate(['delivery','max_peak']):delims[j]=max(delims[j],abs(float(x[c])-float(near[c])))
  if x['bits']in ('3','8'): print(*(x[k]for k in ['case','rule','bits','delivery','loss','energy','max_peak','bound','delivery_gain','sd_gain','wins','losses']))
print('mesh changes',delims)
assert delims[0]<.00007 and delims[1]<.0034
def series(case,rule,b,names):
 row=d[case,1024,rule,b]
 return [round(float(row[c]),5)for c in names.split()]
assert series('baseline','fixed','3','delivery energy loss')==[.43908,.43973,.20425]
assert series('baseline','time','3','delivery energy loss delivery_gain sd_gain wins')==[.52415,.64006,.18017,.08507,.01626,64]
assert series('baseline','time','8','delivery_gain sd_gain wins losses max_peak')==[.00157,.00131,56,7,.02623]
assert series('baseline','fixed','8','max_peak')==[.04772]
assert series('exact','fixed','8','delivery max_peak')==[.55899,.04731]
assert series('exact','time','8','delivery max_peak')==[.56082,.03111]
assert series('exact','full','','delivery')==[.56302]
print('All checks of the reported values passed.')
for name in ['delivery','energy','loss']:
 print(name,'percentage change at three bits',100*(float(d['baseline',1024,'time','3'][name])/float(d['baseline',1024,'fixed','3'][name])-1))
