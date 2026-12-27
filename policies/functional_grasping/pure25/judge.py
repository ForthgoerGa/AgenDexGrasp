import numpy as np
def valid_frame(contacts,links,role,lo,hi):
 if role['status']=='unscored_role':return None
 sign=role['axis'][0]
 total=green=0.
 for digit,x,f,dist in contacts:
  if digit==-2:return False
  if sign*x<=role['protected_max_m'] and (dist<=0 or f>1e-6):return False
  total+=f
  if digit>=0 and sign*x>=role['grip_min_m']:green+=f
 if not (green>1e-5 and green*3>=total*2):return False
 return not np.any((links[:,0]*sign<=role['protected_max_m']) & (links>=lo-.009).all(1) & (links<=hi+.009).all(1))
def score(frames,role,lo,hi):
 if role['status']=='unscored_role':return None
 prev=-2
 streak=0
 for tick,contacts,links in frames:
  if tick!=prev+1:streak=0
  prev=tick
  streak=streak+1 if valid_frame(contacts,links,role,lo,hi) else 0
  if streak>=121:return True
 return False
if __name__=='__main__':
 a=np.array([.1,.02,.02])
 role=dict(axis=[1,0,0],grip_min_m=.02,protected_max_m=-.02,status='unit')
 def test(n=121,x=.06,red=False,obstruct=False,other=0,gap=False):
  c=[[1,x,2,0],[-1,0,other,0]]+([[2,-.04,.001,0]] if red else [])
  u=np.array([[-.04 if obstruct else .04,0,0]])
  return score([(i+int(gap and i>30),c,u) for i in range(n)],role,-a,a)
 assert test() and test(other=1) and not test(other=1.01)
 assert not any((test(120),test(x=-.05),test(red=True),test(obstruct=True),test(gap=True)))
 assert score([],dict(status='unscored_role'),-a,a) is None
 print('tests passed')
