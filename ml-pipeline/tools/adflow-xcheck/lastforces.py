"""Last force values of every lift-matching step in an ADflow log: python3 lastforces.py file.log"""
import re,sys
a=None; last=None
def out():
    if last: print('alpha %s  cl %.5f  cd %.2f  cm %.5f  rho-res %.1e'%(a,last[1],last[2]*1e4,-last[3],last[0]))
for l in open(sys.argv[1],errors='replace'):
    if l.startswith('-> Alpha'): out(); last=None; a=l.split()[-1]
    n=re.findall(r'[-+]?\d\.\d+E[-+]\d+',l)
    if re.match(r'\s+1\s+\d+\s+\d+',l) and len(n)>=5: last=[float(x) for x in n[-6:-2]] if len(n)>=6 else last
out()
