import itertools as it
import math
from fractions import Fraction as F
import numpy as np
import sympy as sp
from scipy.linalg import expm
from scipy.optimize import linear_sum_assignment, milp, Bounds, LinearConstraint
from scipy.sparse import lil_matrix

# B04: evaluate order statistic from exact exponential race and tail-overlap formula.
def unimodal(a):
 q=max(range(len(a)),key=a.__getitem__)
 return all(a[j]<a[j+1] for j in range(q)) and all(a[j]>a[j+1] for j in range(q,len(a)-1))
def B(a,d):
 pairs=[(a[j] if 0<=j<len(a) else 0,a[j+d] if 0<=j+d<len(a) else 0) for j in range(-d,len(a))]
 den=sum(max(x,y) for x,y in pairs)
 diff=sum(((x>y)-(x<y))*max(x,y) for x,y in pairs)
 assert diff==sum(((x>y)-(x<y))*min(x,y) for x,y in pairs)
 return F(diff,den)
def peaks(a,n):
 p=[0]*n
 for s in range(-(len(a)-1),n):
  w=[a[t-s] if 0<=t-s<len(a) else 0 for t in range(n)]
  mx=max(w); assert w.count(mx)==1;p[w.index(mx)]+=mx
 return p
count=0
# all strict unimodal sequences have distinct values on each wing; enumerate using peak and subsets.
for peak in range(1,7):
 for mask in range(1<<(peak-1)):
  left=[v for v in range(1,peak) if mask>>(v-1)&1]
  for mask2 in range(1<<(peak-1)):
   right=[v for v in range(peak-1,0,-1) if mask2>>(v-1)&1];a=tuple(left+[peak]+right)
   if not 2<=len(a)<=8:continue
   assert unimodal(a);count+=1;m=len(a)-1;q=a.index(peak)
   assert (all(B(a,d)==0 for d in range(m,0,-2)))==(a==a[::-1])
   for n in (2,3,5,7):assert peaks(a,n)==[peak+sum(a[q+1:])]+[peak]*(n-2)+[peak+sum(a[:q])]
print('B04',count,'strict unimodal cases PASS', [str(B((1,4,7,3,2),d)) for d in (1,2,4)],peaks((1,4,7,3,2),7))
# Non-unimodal counterexample to using parity-selected lags without the strict shape restriction.
found=None
for m in range(2,6):
 for a in it.product(range(1,5),repeat=m+1):
  if a!=a[::-1] and all(B(a,d)==0 for d in range(m,0,-2)):
   found=a;break
 if found:break
print('B04 outside-class example',found,'all-lag differences',[str(B(found,d)) for d in range(1,len(found))])

